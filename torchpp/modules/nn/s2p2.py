# Adapted from EasyTPP (https://github.com/ant-research/EasyTemporalPointProcess), Copyright 2022 The EasyTPP Authors,
# Apache License 2.0; modified for TorchPP. See THIRD_PARTY_NOTICES.md.
"""State-space point process encoder and head (S2P2; Chang et al., NeurIPS 2025).

A stack of latent linear Hawkes (LLH) layers. Layer ``l`` holds a complex diagonal state
``x_l in C^P`` that decays between events with the layer's eigenvalues ``Lambda`` (negative
real part),

    x_l(t) = exp(Lambda (t - t_i)) * x_l(t_i+),

and jumps at an event by an impulse ``E m_i`` (``m_i`` the event-type embedding) plus, for
layers above the first, ``B u``, with ``u`` the right-limit output of the layer below. A layer's
output is ``act(2 Re(C x) + D * norm(u)) + u``. With ``input_dependent=True`` the eigenvalues of the
interval after an event are scaled by ``softplus(W norm(u) + b)`` (input-dependent dynamics).

:class:`S2P2Encoder` emits, per event, the right-limit states of all layers (and, with input-dependent
dynamics, the interval's rates). :class:`S2P2Head` evolves them in closed form to the query time,
runs the stack on the left-limit states and applies ``softplus_beta(W u(t))``. Over the history the
states are computed with a parallel scan.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchpp.modules.nn.encoder import _CT_LSTM_STATE_BOUND, _inter_event_deltas, SequenceEncoder
from torchpp.modules.nn.heads import _CTLSTM_INTENSITY_MAX, _interval_trapezoid, IntensityHead, ScaledSoftplus
from torchpp.utils.event_data import BatchedMVEventData


def hippo_eigendecomposition(P: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Imaginary parts of the diagonalised HiPPO-LegS matrix and its eigenvectors.

    Returns ``(imag, V)`` with ``imag`` of shape ``(P,)`` (float64) and ``V`` of shape ``(P, P)``
    (complex128); the real part of every eigenvalue is ``-1/2``.
    """
    n = torch.arange(P, dtype=torch.float64)
    m = torch.sqrt(1 + 2 * n)
    a = -(torch.tril(m[:, None] * m[None, :]) - torch.diag(n))
    r = torch.sqrt(n + 0.5)
    s = a + r[:, None] * r[None, :]
    imag, v = torch.linalg.eigh(s.to(torch.complex128) * -1j)
    return imag, v


def _complex(w: torch.Tensor) -> torch.Tensor:
    """``(..., 2)`` real storage to a complex tensor ``(...)``."""
    return torch.complex(w[..., 0], w[..., 1])


def _real_pair(z: torch.Tensor) -> torch.Tensor:
    """Complex tensor ``(...)`` to ``(..., 2)`` real."""
    return torch.stack([z.real, z.imag], dim=-1)


def _xavier_normal(*shape: int) -> torch.Tensor:
    return nn.init.xavier_normal_(torch.zeros(*shape))


def _scan_decay(decay: torch.Tensor, drive: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    """States of ``x_i = decay_i * x_{i-1} + drive_i`` from ``x_{-1} = x0`` by a log-step parallel scan.

    ``decay``, ``drive``: ``(B, N, P)`` complex, ``x0``: ``(B, P)``; returns ``(B, N, P)``.
    """
    a, b = decay, drive
    b = torch.cat([(a[:, :1] * x0.unsqueeze(1) + b[:, :1]), b[:, 1:]], dim=1)
    n = a.shape[1]
    k = 1
    while k < n:
        b = torch.cat([b[:, :k], a[:, k:] * b[:, :-k] + b[:, k:]], dim=1)
        a = torch.cat([a[:, :k], a[:, k:] * a[:, :-k]], dim=1)
        k *= 2
    return b


class S2P2Layer(nn.Module):
    """One latent linear Hawkes layer.

    Args:
        state_dim: State width ``P`` (complex).
        hidden_dim: Width ``H`` of the residual stream.
        is_first: The first layer has no input ``u`` (no ``B``, no ``D``).
        input_dependent: Input-dependent decay rates.
        act_func: ``"full_glu"`` (linear to ``2H`` and GLU) or ``"gelu"``.
        dropout: Dropout inside the activation block.
        pre_norm: Layer-normalise the input before it enters ``B``, ``D`` and the rate network.
        post_norm: Layer-normalise the output.
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        *,
        is_first: bool,
        input_dependent: bool = False,
        act_func: str = "full_glu",
        dropout: float = 0.0,
        pre_norm: bool = True,
        post_norm: bool = False,
    ) -> None:
        super().__init__()
        P, H = state_dim, hidden_dim
        self.P, self.H = P, H
        self.is_first = is_first
        self.input_dependent = input_dependent
        self.pre_norm = pre_norm
        self.post_norm = post_norm
        if act_func == "full_glu":
            self.act = nn.Sequential(nn.Linear(H, 2 * H), nn.Dropout(dropout), nn.GLU(), nn.Dropout(dropout))
        elif act_func == "gelu":
            self.act = nn.Sequential(nn.GELU(), nn.Dropout(dropout))
        else:
            raise ValueError(f"act_func must be 'full_glu' or 'gelu', got '{act_func}'.")
        self.norm = nn.LayerNorm(H)

        imag, v = hippo_eigendecomposition(P)
        v = v.to(torch.complex64)
        vh = v.conj().T
        self.log_neg_real = nn.Parameter(torch.full((P,), math.log(0.5)))
        self.imag = nn.Parameter(imag.to(torch.float32))
        self.initial_state = nn.Parameter(torch.randn(P, 2) * 1e-3)
        if not is_first:
            self.B = nn.Parameter(_real_pair(vh @ _xavier_normal(P, H).to(torch.complex64)))
            self.D = nn.Parameter(torch.randn(H))
        self.C = nn.Parameter(_real_pair(_xavier_normal(H, P).to(torch.complex64) @ v))
        self.E = nn.Parameter(_real_pair(vh @ _xavier_normal(P, H).to(torch.complex64)))
        if input_dependent:
            self.delta_net = nn.Linear(H, P)
            with torch.no_grad():
                nn.init.xavier_normal_(self.delta_net.weight)
                ones = torch.ones(P)
                self.delta_net.bias.copy_(ones + torch.log(-torch.expm1(-ones)))

    @property
    def eigenvalues(self) -> torch.Tensor:
        """Continuous-time eigenvalues ``Lambda`` of the state, ``(P,)`` complex with negative real part."""
        return torch.complex(-self.log_neg_real.exp(), self.imag)

    def _prime(self, u: torch.Tensor) -> torch.Tensor:
        return self.norm(u) if self.pre_norm else u

    def rates(self, u: Optional[torch.Tensor]) -> torch.Tensor:
        """Decay rates of the interval after an event whose right-limit input is ``u`` (``None`` for the first layer).

        ``(..., H) -> (..., P)`` complex; ``(P,)`` when the dynamics do not depend on the input.
        """
        lam = self.eigenvalues
        if not self.input_dependent:
            return lam
        if u is None:
            return F.softplus(self.delta_net.bias) * lam
        return F.softplus(self.delta_net(self._prime(u))).to(lam.dtype) * lam

    def impulse(self, mark_emb: torch.Tensor, u: Optional[torch.Tensor]) -> torch.Tensor:
        """State jump at an event: ``E m (+ B norm(u))``. ``(..., H) -> (..., P)`` complex."""
        E = _complex(self.E)
        imp = torch.einsum("ph,...h->...p", E, mark_emb.to(E.dtype))
        if u is not None:
            B = _complex(self.B)
            imp = imp + torch.einsum("ph,...h->...p", B, self._prime(u).to(B.dtype))
        return imp

    def readout(self, x: torch.Tensor, u: Optional[torch.Tensor]) -> torch.Tensor:
        """Layer output for state ``x`` ``(..., P)`` and input ``u`` ``(..., H)``: ``act(2 Re(C x) + D norm(u)) + u``."""
        C = _complex(self.C)
        y = 2 * torch.einsum("hp,...p->...h", C, x.to(C.dtype)).real
        if u is not None:
            y = y + self._prime(u) * self.D
        out = self.act(y) + (u if u is not None else 0.0)
        return self.norm(out) if self.post_norm else out


class S2P2Encoder(SequenceEncoder):
    """Stack of latent linear Hawkes layers; position ``l`` of the output is the right-limit state after event ``l``.

    The output has width ``n_layers * state_dim * 2`` (real and imaginary parts of every layer's
    state), doubled with ``input_dependent=True`` to carry the decay rates of the interval after the
    event. The states are computed in the model's scaled time with a parallel scan.

    Args:
        num_event_types: Number of event types.
        hidden_dim: Width ``H`` of the residual stream and the event-type embedding.
        state_dim: Width ``P`` of each layer's complex state.
        n_layers: Number of layers.
        input_dependent: Input-dependent decay rates.
        act_func: ``"full_glu"`` or ``"gelu"``.
        dropout: Dropout inside the activation blocks.
        pre_norm: Layer-normalise the input of each layer above the first.
        post_norm: Layer-normalise each layer's output.
        has_origin: Emit the initial state as position 0.
    """

    causal = True

    def __init__(
        self,
        num_event_types: int,
        hidden_dim: int = 32,
        state_dim: int = 32,
        n_layers: int = 2,
        input_dependent: bool = False,
        act_func: str = "full_glu",
        dropout: float = 0.0,
        pre_norm: bool = True,
        post_norm: bool = False,
        has_origin: bool = False,
    ) -> None:
        if n_layers < 1:
            raise ValueError(f"n_layers must be at least 1, got {n_layers}.")
        width = n_layers * state_dim * 2 * (2 if input_dependent else 1)
        super().__init__(n_embd=width, num_event_types=num_event_types)
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.n_layers = n_layers
        self.input_dependent = bool(input_dependent)
        self.has_origin = bool(has_origin)
        self.prepends_origin = self.has_origin
        self.mark_emb = nn.Embedding(num_event_types + 1, hidden_dim)
        self.layers = nn.ModuleList(
            [
                S2P2Layer(
                    state_dim, hidden_dim, is_first=i == 0, input_dependent=input_dependent, act_func=act_func,
                    dropout=dropout, pre_norm=pre_norm, post_norm=post_norm,
                )
                for i in range(n_layers)
            ]
        )

    def forward(self, ts: BatchedMVEventData) -> torch.Tensor:
        B, L = ts.time_points.shape
        w = self.mark_emb.weight
        dt = _inter_event_deltas(ts).to(w.dtype)  # (B, L)
        emb = self.mark_emb(ts.event_types_idx_safe)  # (B, L, H)
        u = None  # right-limit input of the current layer, (B, L+1, H), position 0 is the origin
        states, rates = [], []
        for layer in self.layers:
            x0 = _complex(layer.initial_state).unsqueeze(0).expand(B, -1)  # (B, P)
            lam = layer.rates(u)  # (P,) or (B, L+1, P)
            lam_events = lam if lam.dim() == 1 else lam[:, :L]
            decay = torch.exp(lam_events * dt.unsqueeze(-1))  # (B, L, P)
            drive = layer.impulse(emb, None if u is None else u[:, 1:])  # (B, L, P)
            x = torch.cat([x0.unsqueeze(1), _scan_decay(decay, drive, x0) if L else x0.new_zeros(B, 0, layer.P)], dim=1)
            states.append(x)
            rates.append(lam.expand(B, L + 1, -1) if lam.dim() == 1 else lam)
            u = layer.readout(x, u)
        parts = [_real_pair(torch.stack(states, dim=2)).flatten(2)]  # (B, L+1, n_layers * P * 2)
        if self.input_dependent:
            parts.append(_real_pair(torch.stack(rates, dim=2)).flatten(2))
        out = torch.nan_to_num(torch.cat(parts, dim=-1), nan=0.0, posinf=_CT_LSTM_STATE_BOUND, neginf=-_CT_LSTM_STATE_BOUND)
        return out if self.has_origin else out[:, 1:]

    def features(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Output of the stack ``tau`` after the event that left the state ``params``.

        Args:
            params: Right-limit states as emitted by :meth:`forward`, ``(..., n_embd)``.
            tau: Time since the event in scaled time, ``(...)``.

        Returns:
            ``(..., hidden_dim)``: every layer's state is decayed in closed form to ``tau`` and the
            layers are applied to the left limits.
        """
        nl, P = self.n_layers, self.state_dim
        lead = params.shape[:-1]
        x = _complex(params[..., : nl * P * 2].reshape(*lead, nl, P, 2))
        lam = _complex(params[..., nl * P * 2 :].reshape(*lead, nl, P, 2)) if self.input_dependent else None
        tau = tau.to(params.dtype).unsqueeze(-1)  # (..., 1)
        u = None
        for i, layer in enumerate(self.layers):
            rate = layer.eigenvalues if lam is None else lam[..., i, :]
            u = layer.readout(x[..., i, :] * torch.exp(rate * tau), u)
        return u


class S2P2Head(IntensityHead):
    """Read the S2P2 intensity off the evolved state: ``lambda(tau) = softplus_beta(W u(tau))``.

    The parameters are the encoder's right-limit states. The stack is the encoder's
    :meth:`S2P2Encoder.features`, so the head must be bound to its encoder with :meth:`bind`
    before use. The reference is not a submodule: the encoder's weights appear once in a state dict.

    Args:
        n_in: Width of the encoder output.
        hidden_dim: Width of the stack output ``u``.
        num_event_types: Number of event types.
        bias: Bias of the readout.
    """

    def __init__(self, n_in: int, hidden_dim: int, num_event_types: int, bias: bool = True):
        super().__init__(n_in, num_event_types)
        self.linear = nn.Linear(hidden_dim, num_event_types, bias=bias)
        self.softplus = ScaledSoftplus(num_event_types)

    def bind(self, encoder: S2P2Encoder) -> "S2P2Head":
        """Attach the encoder whose stack evolves the state; returns ``self``."""
        self.__dict__["_encoder"] = encoder
        return self

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        encoder = self.__dict__.get("_encoder")
        if encoder is None:
            raise RuntimeError("S2P2Head is not bound to an encoder; call bind(encoder) first.")
        u = encoder.features(params, tau).to(self.linear.weight.dtype)
        return self.softplus(self.linear(u)).clamp(max=_CTLSTM_INTENSITY_MAX)

    def default_ci_config(self):
        return _interval_trapezoid(n_points=20)

# ContTimeLSTMCell and GRUEncoder are adapted from EasyTPP (https://github.com/ant-research/EasyTemporalPointProcess),
# Copyright 2022 The EasyTPP Authors, Apache License 2.0; modified for TorchPP. See THIRD_PARTY_NOTICES.md.
"""Abstract base class for sequence encoders used by neural TPPs.

Any encoder that maps a :class:`~torchpp.utils.event_data.BatchedMVEventData`
history to a dense context embedding can be plugged into
:class:`~torchpp.tpp.neural.NeuralTPP` by subclassing
:class:`SequenceEncoder`.

Contract
--------
- ``n_embd``           — dimensionality of the output embedding vectors.
- ``num_event_types``  — number of distinct event types the encoder was built for.
- ``forward(ts)``      — maps a batched event sequence to ``(B, L, n_embd)``
                         context embeddings, where ``B`` is the batch size and
                         ``L`` is the (padded) sequence length.

The output at position ``l`` should encode the history up to and including
event ``l`` (i.e. causal / auto-regressive context), so that the TPP head can
read off parameters valid in the interval *after* event ``l``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn as nn

from torchpp.modules.covariates import CovariateEncoder
from torchpp.utils.event_data import BatchedMVEventData
from torchpp.utils.init_record import records_init
from torchpp.utils.math import rk4_evolve

# Finite bound for CT-LSTM right-limit states: far above healthy values (O(tens)) yet small
# enough that ``c - c_bar`` in the decay ``c_bar + (c - c_bar)·exp(-δ·Δt)`` stays finite
# (mapping inf to the largest float would make it ``inf - inf``).
_CT_LSTM_STATE_BOUND = 1e30


class SequenceEncoder(nn.Module, ABC):
    """Abstract base class for history encoders in neural TPPs.

    Subclasses implement :meth:`forward`, which maps a batch of shape ``(B, L)`` to context
    embeddings of shape ``(B, L, n_embd)``, or ``(B, L + 1, n_embd)`` when the encoder prepends
    an origin token (then :attr:`prepends_origin` is ``True``).

    Origin protocol: an encoder built with ``has_origin=True`` handles the model's origin
    (``<bos>``) token. :attr:`prepends_origin` says whether the origin is an extra output column
    (the default for encoders that take ``has_origin``) or is consumed inside the encoder, as in
    :class:`~torchpp.modules.nn.attnhp.AttNHPEncoder` (``has_origin=True``, ``prepends_origin=False``).
    Encoders without an origin column keep both ``False``.

    Args:
        n_embd: Dimensionality of the output context embedding.
        num_event_types: Number of distinct event types the encoder handles.
    """

    _tpp_recorded = True  # constructor arguments are recorded for checkpoints
    has_origin: bool = False
    prepends_origin: bool = False
    # True if the output at position k depends only on the events at positions <= k and on
    # events with the same time as event k. Evaluation then encodes each sequence once for all
    # its next-event histories.
    causal: bool = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        records_init(cls)


    def __init__(self, n_embd: int, num_event_types: int) -> None:
        super().__init__()
        self._n_embd = n_embd
        self._num_event_types = num_event_types

    @property
    def n_embd(self) -> int:
        """Output embedding dimensionality."""
        return self._n_embd

    @property
    def num_event_types(self) -> int:
        """Number of distinct event types."""
        return self._num_event_types

    @abstractmethod
    def forward(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Encode event history into context embeddings.

        Args:
            ts: Batched event sequences of shape ``(B, L)``.

        Returns:
            Context tensor of shape ``(B, L, n_embd)``.  Position ``l``
            should reflect the history up to and including event ``l``.
        """


def _inter_event_deltas(ts: BatchedMVEventData) -> torch.Tensor:
    """Per-position inter-event time ``dt_l = t_l - t_{l-1}`` (``dt_0 = t_0``).

    Shape ``(B, L)``, non-negative.  Padding positions are left as-is; they are
    never selected as the causal column of a real event downstream.
    """
    tp = ts.time_points  # (B, L)
    if tp.shape[1] == 0:
        return tp
    prev = torch.cat([torch.zeros_like(tp[:, :1]), tp[:, :-1]], dim=1)  # (B, L)
    return (tp - prev).clamp(min=0.0)


class GRUEncoder(SequenceEncoder):
    """Recurrent history encoder used by IntensityFree (Shchur et al., 2020).

    At each step the GRU consumes the
    concatenation of ``log(dt + eps)`` and the event-type embedding, and the
    hidden state after step ``l`` is the causal context for predicting the
    distribution of the next inter-event time.

    Args:
        covariates: Optional encoder of static covariates. The initial hidden state of layer
            ``k`` is ``h0_k = tanh(W_k z + b_k)`` with ``z`` the encoded covariates of the
            sequence (zeros when it has none). ``W`` and ``b`` start at zero, so a fresh model
            equals the covariate-free one. With ``has_origin`` the origin column is the
            ``h0`` of the last layer.
    """

    causal = True

    def __init__(
        self,
        num_event_types: int,
        n_embd: int = 32,
        num_layers: int = 2,
        dropout: float = 0.0,
        eps: float = 1e-8,
        has_origin: bool = False,
        covariates: Optional[CovariateEncoder] = None,
    ) -> None:
        super().__init__(n_embd=n_embd, num_event_types=num_event_types)
        self.eps = eps
        # has_origin: emit the initial state (zeros, or the covariate h0) as position 0, so head(position 0)
        # = the head biases = the before-any-event prior (without covariates).  No new parameter (deterministic
        # zeros -> no RNG draw), so the has_origin=False path is unaffected.
        self.has_origin = bool(has_origin)
        self.prepends_origin = self.has_origin
        # +1 row for the padding type (event_types_idx_safe maps padding -> 0).
        self.type_emb = nn.Embedding(num_event_types + 1, n_embd)
        self.rnn = nn.GRU(
            input_size=1 + n_embd,
            hidden_size=n_embd,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.num_layers = int(num_layers)
        self.covariates = covariates
        if covariates is not None:
            # Zero-initialised without an RNG draw, so the other parameters keep their seeded values.
            self.h0_weight = nn.Parameter(torch.zeros(self.num_layers * n_embd, covariates.out_dim))
            self.h0_bias = nn.Parameter(torch.zeros(self.num_layers * n_embd))

    def _initial_state(self, ts: BatchedMVEventData) -> Optional[torch.Tensor]:
        """``(num_layers, B, n_embd)`` covariate-conditioned initial hidden state, or ``None``."""
        if self.covariates is None:
            return None
        B = ts.time_points.shape[0]
        z = self.covariates(ts.covariates, B, self.h0_weight.device, self.h0_weight.dtype)
        h0 = torch.tanh(z @ self.h0_weight.t() + self.h0_bias)  # (B, num_layers * n_embd)
        return h0.view(B, self.num_layers, self.n_embd).transpose(0, 1).contiguous()

    def forward(self, ts: BatchedMVEventData) -> torch.Tensor:
        B, L = ts.time_points.shape
        w = self.type_emb.weight
        h_init = self._initial_state(ts)
        if L == 0:
            n0 = 1 if self.has_origin else 0
            out = torch.zeros(B, n0, self.n_embd, device=w.device, dtype=w.dtype)
            if n0 and h_init is not None:
                out = h_init[-1].unsqueeze(1)
            return out
        param_dtype = w.dtype
        dt = _inter_event_deltas(ts).to(param_dtype)  # (B, L)
        log_dt = torch.log(dt + self.eps).unsqueeze(-1)  # (B, L, 1)
        type_emb = self.type_emb(ts.event_types_idx_safe)  # (B, L, n_embd)
        rnn_in = torch.cat([log_dt, type_emb], dim=-1)  # (B, L, 1 + n_embd)
        context, _ = self.rnn(rnn_in, h_init)  # (B, L, n_embd)
        context = torch.nan_to_num(context, nan=0.0)
        if self.has_origin:
            if h_init is None:
                h0 = torch.zeros(B, 1, self.n_embd, device=context.device, dtype=context.dtype)
            else:
                h0 = h_init[-1].unsqueeze(1)
            context = torch.cat([h0, context], dim=1)  # (B, L+1, n_embd)
        return context


class ContTimeLSTMCell(nn.Module):
    """Continuous-time LSTM cell of the Neural Hawkes Process (Mei & Eisner, 2017).

    Produces the right-limit state
    ``(c, c_bar, delta, o)`` after an event, and decays it continuously between
    events via ``c(t) = c_bar + (c - c_bar) * exp(-delta * dt)``,
    ``h(t) = o * tanh(c(t))``.
    """

    def __init__(self, hidden_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.linear_layer = nn.Linear(2 * hidden_dim, 7 * hidden_dim, bias=bias)
        self.softplus = nn.Softplus()

    def forward(self, x_i, hidden_ti_minus, ct_ti_minus, c_bar_im1):
        x_i_ = torch.cat((x_i, hidden_ti_minus), dim=-1)
        i_i, i_bar_i, f_i, f_bar_i, z_i, o_i, delta_i = self.linear_layer(x_i_).chunk(7, dim=-1)
        i_i = torch.sigmoid(i_i)
        i_bar_i = torch.sigmoid(i_bar_i)
        f_i = torch.sigmoid(f_i)
        f_bar_i = torch.sigmoid(f_bar_i)
        z_i = torch.tanh(z_i)
        o_i = torch.sigmoid(o_i)
        delta_i = self.softplus(delta_i)
        c_i = f_i * ct_ti_minus + i_i * z_i
        c_bar_i = f_bar_i * c_bar_im1 + i_bar_i * z_i
        return c_i, c_bar_i, delta_i, o_i

    @staticmethod
    def decay(c_i, c_bar_i, delta_i, o_i, dtime):
        """Continuous decay of the cell/hidden state over ``dtime`` (Eq. 7)."""
        c_t = c_bar_i + (c_i - c_bar_i) * torch.exp(-delta_i * dtime)
        h_t = o_i * torch.tanh(c_t)
        return c_t, h_t


class ContTimeLSTMEncoder(SequenceEncoder):
    """Neural Hawkes Process encoder: a continuous-time LSTM over the history.

    Runs the CT-LSTM recurrence and emits, at each position ``l``, the
    **right-limit** state ``(c, c_bar, delta, o)`` *after* event ``l``: the state
    that governs the intensity in the interval following event ``l``.  Output
    dimensionality is therefore ``n_embd = 4 * hidden_dim``; the NHP model decays
    this state to a query time and applies its own intensity head.

    With ``has_origin=True`` the first output column is the state at the origin, time 0.
    With ``bos_event=True`` (the default) it is the right-limit state of a ``<bos>`` event
    (type embedding row ``num_event_types``) fed to the cell from the zero state at time 0,
    as in Mei & Eisner's reference code, so the intensity on ``[0, t_1]`` is the readout of a
    decaying state and the first event's update starts from the decayed ``<bos>`` state. With
    ``bos_event=False`` the first column is the all-zero state: the intensity is constant on
    ``[0, t_1]`` and the embedding row of ``<bos>`` is unused. Checkpoints saved before the
    ``<bos>`` step existed load with ``bos_event=False``.

    Args:
        num_event_types: Number of event types.
        hidden_dim: Width ``H`` of the cell state.
        bias: Bias of the cell's linear layer.
        has_origin: Emit a column for the origin, time 0, before the first event.
        bos_event: With ``has_origin``, run the ``<bos>`` event through the cell at time 0.
            Without ``has_origin`` it has no effect.
    """

    causal = True
    _args_missing_in_old_checkpoints = {"bos_event": False}

    def __init__(
        self,
        num_event_types: int,
        hidden_dim: int = 32,
        bias: bool = True,
        has_origin: bool = False,
        bos_event: bool = True,
    ) -> None:
        super().__init__(n_embd=4 * hidden_dim, num_event_types=num_event_types)
        self.hidden_dim = hidden_dim
        self.has_origin = bool(has_origin)
        self.bos_event = bool(bos_event) and self.has_origin
        self.prepends_origin = self.has_origin
        self.type_emb = nn.Embedding(num_event_types + 1, hidden_dim)
        self.cell = ContTimeLSTMCell(hidden_dim, bias=bias)

    def _bos_state(self, B: int, zeros: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Right-limit state ``(c, c_bar, delta, o)`` after the ``<bos>`` event at time 0."""
        emb = self.type_emb.weight[self.num_event_types].unsqueeze(0).expand(B, -1)
        return self.cell(emb, zeros, zeros, zeros)

    def forward(self, ts: BatchedMVEventData) -> torch.Tensor:
        B, L = ts.time_points.shape
        H = self.hidden_dim
        dev = self.type_emb.weight.device
        dtype = self.type_emb.weight.dtype
        zeros = torch.zeros(B, H, device=dev, dtype=dtype)
        if self.bos_event:
            c, c_bar, delta, o = self._bos_state(B, zeros)
            origin = torch.cat((c, c_bar, delta, o), dim=-1).unsqueeze(1)  # (B, 1, 4H)
        else:
            c = c_bar = delta = o = zeros
            origin = torch.zeros(B, 1, 4 * H, device=dev, dtype=dtype)
        if L == 0:
            return origin if self.has_origin else torch.zeros(B, 0, 4 * H, device=dev, dtype=dtype)
        dt = _inter_event_deltas(ts).to(dtype)  # (B, L)
        emb = self.type_emb(ts.event_types_idx_safe)  # (B, L, H)
        states = []
        for i in range(L):
            c_d, h_d = self.cell.decay(c, c_bar, delta, o, dt[:, i].unsqueeze(-1))
            c, c_bar, delta, o = self.cell(emb[:, i, :], h_d, c_d, c_bar)
            states.append(torch.cat((c, c_bar, delta, o), dim=-1))  # (B, 4H)
        out = torch.stack(states, dim=1)  # (B, L, 4H)
        if self.has_origin:
            out = torch.cat([origin, out], dim=1)  # (B, L+1, 4H)
        # Finite-clamp the states (NaN -> 0, +-inf -> +-bound) so the downstream decay
        # ``c_bar + (c - c_bar)·exp(-δ·Δt)`` stays finite.  A bare nan_to_num maps
        # +inf -> the largest float, and ``c - c_bar`` then overflows to inf; a real
        # finite bound keeps the difference representable.  No effect on healthy
        # (finite, in-range) states.
        return torch.nan_to_num(out, nan=0.0, posinf=_CT_LSTM_STATE_BOUND, neginf=-_CT_LSTM_STATE_BOUND)


class ODEDynamics(nn.Module):
    """Autonomous vector field ``f(h) = tanh(MLP(h))`` on the hidden state.

    The last linear layer is zero-initialised, so ``f`` vanishes at initialisation and the
    state is constant between events. The tanh output bounds ``|dh/ds|`` by 1 per component.

    Args:
        hidden_dim: State width ``H``.
        func_hidden: Width of the hidden layers of the MLP.
        func_layers: Number of hidden layers (at least 1).
    """

    def __init__(self, hidden_dim: int, func_hidden: int = 64, func_layers: int = 2) -> None:
        super().__init__()
        if func_layers < 1:
            raise ValueError(f"func_layers must be at least 1, got {func_layers}.")
        layers: list[nn.Module] = []
        width = hidden_dim
        for _ in range(func_layers):
            layers += [nn.Linear(width, func_hidden), nn.Tanh()]
            width = func_hidden
        last = nn.Linear(width, hidden_dim)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """``(..., H) -> (..., H)``."""
        return torch.tanh(self.net(h))


class ODEEncoder(SequenceEncoder):
    """Neural-ODE history encoder: a latent state that flows between events and jumps at events.

    Between events the state follows ``dh/ds = f(h)`` (RK4, see :func:`~torchpp.utils.math.rk4_evolve`);
    at an event a GRU cell updates it with the event-type embedding. Position ``l`` of the output
    is the **right-limit** state after event ``l`` (width ``hidden_dim``), the state that governs
    the interval after that event. The dynamics ignore absolute time. Step sizes are in the
    model's scaled time; intervals longer than ``max_step * max_steps`` use coarser steps.

    Args:
        num_event_types: Number of event types.
        hidden_dim: State width.
        func_hidden: Hidden width of the dynamics MLP.
        func_layers: Hidden layers of the dynamics MLP.
        max_step: Target RK4 step in scaled time.
        max_steps: Cap on RK4 steps per interval.
        has_origin: Emit the zero initial state as position 0.
    """

    causal = True

    def __init__(
        self,
        num_event_types: int,
        hidden_dim: int = 32,
        func_hidden: int = 64,
        func_layers: int = 2,
        max_step: float = 0.25,
        max_steps: int = 32,
        has_origin: bool = False,
    ) -> None:
        super().__init__(n_embd=hidden_dim, num_event_types=num_event_types)
        if max_step <= 0 or max_steps < 1:
            raise ValueError(f"Need max_step > 0 and max_steps >= 1, got {max_step}, {max_steps}.")
        self.hidden_dim = hidden_dim
        self.max_step = float(max_step)
        self.max_steps = int(max_steps)
        self.has_origin = bool(has_origin)
        self.prepends_origin = self.has_origin
        self.type_emb = nn.Embedding(num_event_types + 1, hidden_dim)
        self.dynamics = ODEDynamics(hidden_dim, func_hidden, func_layers)
        self.jump = nn.GRUCell(hidden_dim, hidden_dim)

    def evolve(self, h: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Flow the state ``h`` of shape ``(..., H)`` forward by ``tau`` of shape ``(...)`` (scaled time).

        The single flow used by the encoder between events and by the intensity head within an interval.
        """
        return rk4_evolve(self.dynamics, h, tau, max_step=self.max_step, max_steps=self.max_steps)

    def forward(self, ts: BatchedMVEventData) -> torch.Tensor:
        B, L = ts.time_points.shape
        H = self.hidden_dim
        w = self.type_emb.weight
        if L == 0:
            n0 = 1 if self.has_origin else 0
            return torch.zeros(B, n0, H, device=w.device, dtype=w.dtype)
        dt = _inter_event_deltas(ts).to(w.dtype)  # (B, L)
        emb = self.type_emb(ts.event_types_idx_safe)  # (B, L, H)
        h = torch.zeros(B, H, device=w.device, dtype=w.dtype)
        states = []
        for i in range(L):
            h_minus = self.evolve(h, dt[:, i])
            h = self.jump(emb[:, i, :], h_minus)
            states.append(h)
        out = torch.nan_to_num(torch.stack(states, dim=1), nan=0.0, posinf=_CT_LSTM_STATE_BOUND, neginf=-_CT_LSTM_STATE_BOUND)
        if self.has_origin:
            out = torch.cat([torch.zeros(B, 1, H, device=w.device, dtype=w.dtype), out], dim=1)
        return out

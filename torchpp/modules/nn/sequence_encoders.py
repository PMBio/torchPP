"""Causal :class:`~torchpp.modules.nn.encoder.SequenceEncoder` wrappers of the linear-cost backbones.

* :class:`MambaEncoder`: event-type embeddings through a :class:`~torchpp.modules.nn.backbones.MambaBackbone`.
  With ``delta_mode="time"`` the step size of the state-space layers is the inter-event time (Mamba Hawkes
  Process; Dai et al., 2024).
* :class:`LocalAttentionEncoder`: event-type plus sinusoidal time embeddings through a causal
  :class:`~torchpp.modules.nn.backbones.LocalAttentionBackbone`.

Position ``l`` of the output encodes the events up to and including event ``l``. With ``has_origin`` a zero
column is prepended as position 0 (the before-any-event state, like :class:`~torchpp.modules.nn.encoder.GRUEncoder`).
"""

from __future__ import annotations


import torch
import torch.nn as nn

from torchpp.modules.nn.backbones import LocalAttentionBackbone, MambaBackbone
from torchpp.modules.nn.encoder import SequenceEncoder, _inter_event_deltas
from torchpp.modules.time_encoding import interleave_sin_cos, sinusoidal_div_term
from torchpp.utils.event_data import BatchedMVEventData


class _SinusoidalTime(nn.Module):
    """Sinusoidal embedding of event times followed by a linear map, ``(B, L) -> (B, L, n_embd)`` in the parameter dtype."""

    def __init__(self, n_embd: int, max_wavelen: float = 10000.0) -> None:
        super().__init__()
        if n_embd % 2 != 0:
            raise ValueError(f"n_embd must be even, got {n_embd}.")
        self.register_buffer("div_term", sinusoidal_div_term(n_embd, max_wavelen))
        self.linear = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        angle = t.unsqueeze(-1).to(self.linear.weight.dtype) * self.div_term.to(self.linear.weight.dtype)
        return self.linear(interleave_sin_cos(angle))


def _with_origin(out: torch.Tensor, has_origin: bool) -> torch.Tensor:
    if not has_origin:
        return out
    return torch.cat([torch.zeros_like(out[:, :1]), out], dim=1)


class MambaEncoder(SequenceEncoder):
    """Causal selective state-space history encoder (Mamba; Mamba Hawkes Process).

    Args:
        num_event_types: Number of event types.
        n_embd: Width of the embeddings and of the output.
        n_layers: Number of Mamba layers.
        d_state, d_conv, expand: Mamba sizes, see :class:`~torchpp.modules.nn.backbones.MambaBlock`.
        delta_mode: ``"time"`` (step size = inter-event time, as in the Mamba Hawkes Process),
            ``"selective"`` (input-dependent step size; the encoder then adds ``Linear(log dt)`` to the
            embedding so that the history is not time-blind) or ``"time_selective"``.
        zoh: Zero-order-hold input discretisation.
        delta_floor: ``"learned"`` (default) adds a learned positive floor to the step size so that simultaneous events
            (``dt = 0``) still enter the state; ``"none"`` is the paper's step size, which ignores them
            (see :class:`~torchpp.modules.nn.backbones.MambaBlock`).
        dropout: Dropout on the residual branches.
        has_origin: Prepend a zero origin column.
    """

    causal = True

    def __init__(
        self,
        num_event_types: int,
        n_embd: int = 32,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        delta_mode: str = "time",
        zoh: bool = True,
        delta_floor: str = "learned",
        dropout: float = 0.0,
        has_origin: bool = False,
    ) -> None:
        super().__init__(n_embd=n_embd, num_event_types=num_event_types)
        self.has_origin = bool(has_origin)
        self.prepends_origin = self.has_origin
        self.delta_mode = delta_mode
        self.type_emb = nn.Embedding(num_event_types + 1, n_embd)
        self.log_dt = nn.Linear(1, n_embd) if delta_mode == "selective" else None
        self.backbone = MambaBackbone(
            n_embd, n_layers, d_state=d_state, d_conv=d_conv, expand=expand, delta_mode=delta_mode, zoh=zoh,
            delta_floor=delta_floor, dropout=dropout,
        )

    def forward(self, ts: BatchedMVEventData) -> torch.Tensor:
        """``ts`` of shape ``(B, L)`` -> ``(B, L, n_embd)`` (``(B, L + 1, n_embd)`` with an origin)."""
        w = self.type_emb.weight
        B, L = ts.time_points.shape
        if L == 0:
            return torch.zeros(B, 1 if self.has_origin else 0, self.n_embd, device=w.device, dtype=w.dtype)
        mask = ts.event_mask
        dt = _inter_event_deltas(ts).to(w.dtype)  # (B, L), internal time
        x = self.type_emb(ts.event_types_idx_safe)
        if self.log_dt is not None:
            x = x + self.log_dt(torch.log(dt + 1e-8).unsqueeze(-1))
        return _with_origin(self.backbone(x, mask, dt), self.has_origin)


class LocalAttentionEncoder(SequenceEncoder):
    """Causal sliding-window attention encoder: each event attends to the ``window`` events before it.

    Args:
        num_event_types: Number of event types.
        n_embd: Width (even; it is also the width of the sinusoidal time embedding).
        n_layers: Number of layers.
        n_heads: Attention heads.
        window: Number of preceding events each position attends to (besides itself).
        dropout: Dropout.
        has_origin: Prepend a zero origin column.
    """

    causal = True

    def __init__(
        self,
        num_event_types: int,
        n_embd: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        window: int = 32,
        dropout: float = 0.0,
        has_origin: bool = False,
    ) -> None:
        super().__init__(n_embd=n_embd, num_event_types=num_event_types)
        self.has_origin = bool(has_origin)
        self.prepends_origin = self.has_origin
        self.type_emb = nn.Embedding(num_event_types + 1, n_embd)
        self.time_emb = _SinusoidalTime(n_embd)
        self.backbone = LocalAttentionBackbone(n_embd, n_layers, n_heads, window=window, dropout=dropout)

    def forward(self, ts: BatchedMVEventData) -> torch.Tensor:
        """``ts`` of shape ``(B, L)`` -> ``(B, L, n_embd)`` (``(B, L + 1, n_embd)`` with an origin)."""
        w = self.type_emb.weight
        B, L = ts.time_points.shape
        if L == 0:
            return torch.zeros(B, 1 if self.has_origin else 0, self.n_embd, device=w.device, dtype=w.dtype)
        x = self.type_emb(ts.event_types_idx_safe) + self.time_emb(ts.time_points)
        return _with_origin(self.backbone(x, ts.event_mask), self.has_origin)

# Adapted from EasyTPP (https://github.com/ant-research/EasyTemporalPointProcess), Copyright 2022 The EasyTPP Authors,
# Apache License 2.0; modified for TorchPP. See THIRD_PARTY_NOTICES.md.
"""Attentive Neural Hawkes Network encoder and head (ANHN; Xue et al., IJCNN 2021).

The encoder is an LSTM over the event-type embeddings; its output ``r_j`` summarises the events up
to ``j``. The intensity in the interval after event ``i`` is a Hawkes-type sum over the events
``j <= i`` with learned, history-dependent weights and decay rates,

    s_i(t) = mu_i + sum_{j<=i} a_ij * r_j * exp(-delta_ij * (t - t_j)),   t >= t_i,
    lambda(t) = softplus_beta(W s_i(t) + b),

with ``mu_i = sigmoid(W_mu r_i)``, ``a_ij`` the multi-head attention weight of ``r_i`` over
``r_1..r_i`` (summed over heads) and ``delta_ij = softplus(W_delta [r_j ; r_i])``. The states of an
interval depend on every event ``j <= i`` individually, so the head keeps ``O(L^2 H)`` pairwise
terms per sequence of ``L`` events.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from torchpp.modules.nn.encoder import _CT_LSTM_STATE_BOUND, SequenceEncoder
from torchpp.modules.nn.heads import _CTLSTM_INTENSITY_MAX, _interval_trapezoid, IntensityHead, ScaledSoftplus
from torchpp.utils.event_data import BatchedMVEventData


class ANHNEncoder(SequenceEncoder):
    """LSTM over the event-type embeddings; the output at position ``l`` summarises events ``0..l``.

    The encoder does not see event times: they enter through the decay in :class:`ANHNHead`.

    Args:
        num_event_types: Number of event types.
        hidden_dim: Embedding and LSTM width.
    """

    causal = True

    def __init__(self, num_event_types: int, hidden_dim: int = 32) -> None:
        super().__init__(n_embd=hidden_dim, num_event_types=num_event_types)
        self.hidden_dim = hidden_dim
        self.type_emb = nn.Embedding(num_event_types + 1, hidden_dim)
        self.rnn = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, ts: BatchedMVEventData) -> torch.Tensor:
        if ts.time_points.shape[1] == 0:
            return self.type_emb.weight.new_zeros(ts.time_points.shape[0], 0, self.hidden_dim)
        out, _ = self.rnn(self.type_emb(ts.event_types_idx_safe))
        return out  # (B, L, H)


class ANHNHead(IntensityHead):
    """Attentive Hawkes readout over the encoder outputs of all events up to an interval.

    The parameters are the encoder outputs ``r`` themselves. The intensity needs the event times,
    so it is evaluated through :meth:`pair_terms` and :meth:`intensity_from_terms`; the
    ``(params, tau)`` form of :meth:`IntensityHead.intensity` is not available.

    Args:
        n_in: Encoder output width ``H``.
        num_event_types: Number of event types.
        n_heads: Attention heads (divides ``n_in``); their weights are summed.
        dropout: Dropout on the attention weights (training only).
    """

    def __init__(self, n_in: int, num_event_types: int, n_heads: int = 2, dropout: float = 0.0):
        super().__init__(n_in, num_event_types)
        if n_in % n_heads:
            raise ValueError(f"n_heads={n_heads} must divide the encoder width {n_in}.")
        self.n_heads = n_heads
        self.base = nn.Linear(n_in, n_in)
        self.query = nn.Linear(n_in, n_in)
        self.key = nn.Linear(n_in, n_in)
        self.delta = nn.Linear(2 * n_in, n_in)
        self.drop = nn.Dropout(dropout)
        self.linear = nn.Linear(n_in, num_event_types)
        self.softplus = ScaledSoftplus(num_event_types)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h

    def pair_terms(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Baseline, amplitudes and decay rates of the interval after each event.

        Args:
            r: Encoder outputs of ``L`` events, ``(B, L, H)``.

        Returns:
            ``mu`` ``(B, L, H)``, ``alpha`` ``(B, L, L, H)`` and ``delta`` ``(B, L, L, H)``; entry
            ``[b, i, j]`` belongs to the interval after event ``i`` and event ``j``. ``alpha`` is zero
            for ``j > i``.
        """
        B, L, H = r.shape
        nh, dk = self.n_heads, H // self.n_heads
        mu = torch.sigmoid(self.base(r))
        q = self.query(r).view(B, L, nh, dk).transpose(1, 2)
        k = self.key(r).view(B, L, nh, dk).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(dk)  # (B, nh, L, L)
        future = torch.triu(torch.ones(L, L, dtype=torch.bool, device=r.device), diagonal=1)
        att = self.drop(torch.softmax(scores.masked_fill(future, -1e9), dim=-1)).sum(dim=1)  # (B, L, L)
        alpha = att.unsqueeze(-1) * r.unsqueeze(1)
        w_past, w_now = self.delta.weight[:, :H], self.delta.weight[:, H:]
        delta = torch.nn.functional.softplus(
            (r @ w_past.T).unsqueeze(1) + (r @ w_now.T).unsqueeze(2) + self.delta.bias
        )
        return mu, alpha, delta

    def intensity_from_terms(
        self, mu: torch.Tensor, alpha: torch.Tensor, delta: torch.Tensor, elapsed: torch.Tensor
    ) -> torch.Tensor:
        """Intensity from the terms of one interval each.

        Args:
            mu: ``(..., H)``.
            alpha, delta: ``(..., L, H)``.
            elapsed: ``t - t_j`` for each event ``j``, ``(..., L)``; negative values (events after the
                query) are clamped to zero and carry no weight because their ``alpha`` is zero.

        Returns:
            ``(..., D)``.
        """
        decay = torch.exp(-delta * elapsed.clamp(min=0.0).to(delta.dtype).unsqueeze(-1))
        state = mu + (alpha * decay).sum(dim=-2)
        state = torch.nan_to_num(state, nan=0.0, posinf=_CT_LSTM_STATE_BOUND, neginf=-_CT_LSTM_STATE_BOUND)
        return self.softplus(self.linear(state)).clamp(max=_CTLSTM_INTENSITY_MAX)

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("ANHNHead needs the event times; use ANHNProcess.")

    def default_ci_config(self):
        return _interval_trapezoid(n_points=20)

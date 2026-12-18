# Adapted from EventFlow (https://github.com/GavinKerrigan/eventflow), Copyright (c) 2026 Gavin Kerrigan, MIT License;
# modified for TorchPP. See THIRD_PARTY_NOTICES.md.
"""EventFlow: non-autoregressive flow matching for unmarked TPPs (Kerrigan, Nelson, Smyth; AISTATS 2026).

Implements the method following the authors' code (github.com/GavinKerrigan/eventflow, MIT
licence, see THIRD_PARTY_NOTICES.md). A sequence on
``[0, T]`` is generated in two stages: an event count ``n``, then ``n`` sorted reference times
``~ N(0, 1)`` that a learned velocity field transports to event times along straight paths. Times
are normalised to ``[-1, 1]`` by ``t / T * 2 - 1``.

* Unconditional: ``n`` is drawn from the empirical training count distribution; the velocity field
  is a transformer encoder over the current state.
* Forecasting: given the history up to ``T0``, the window ``(T0, T0 + horizon)`` is generated. The
  velocity field is an encoder-decoder (history encoder, cross-attending decoder over the state);
  the count ``p(n | H)`` is a categorical over ``0..n_max`` from a separate, smaller encoder,
  trained with a one-hot BCE plus an optimal-transport smoothness penalty.

Module names mirror the reference implementation, so its state dicts load unchanged
(:meth:`EventFlow.load_reference_state_dict`). The model is unmarked (``D = 1``) and belongs to
the generative family (:class:`~torchpp.tpp.base_tpp.GenerativeTPP`).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .base_tpp import GenerativeTPP
from ..utils.event_data import BatchedMVEventData, MVEventData, TokenRoles

COUNT_DECODES = ("argmax_plus_one", "argmax", "sample")
COUNT_POOLS = ("padded_mean", "masked_mean")
TRAIN_TARGETS = ("both", "flow", "count")


# ---------------------------------------------------------------------------- network (reference)
class _Sinusoidal(nn.Module):
    """Sinusoidal features of a scalar (reference ``SinusoidalEmbedding``, scale 1)."""

    def __init__(self, size: int):
        super().__init__()
        half = size // 2
        freqs = torch.exp(-math.log(10000.0) / (half - 1) * torch.arange(half, dtype=torch.float32))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        emb = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


def _embedding(d: int) -> nn.Sequential:
    return nn.Sequential(_Sinusoidal(d), nn.Linear(d, d))


def _attention(q: Tensor, k: Tensor, v: Tensor, key_mask: Tensor, dropout: nn.Module) -> Tensor:
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    scores = scores.masked_fill(~key_mask, -1e9)
    return dropout(torch.softmax(scores, dim=-1)) @ v


class _MultiHeadAttention(nn.Module):
    """Q/K/V projections without an output projection (reference ``output_linear=False``)."""

    def __init__(self, n_heads: int, d: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads, self.d_k = n_heads, d // n_heads
        self.linears = nn.ModuleList(nn.Linear(d, d) for _ in range(3))
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, key_mask: Tensor) -> Tensor:
        B = query.size(0)
        q, k, v = (lin(x).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
                   for lin, x in zip(self.linears, (query, key, value)))
        x = _attention(q, k, v, key_mask[:, None, None, :], self.dropout)
        return x.transpose(1, 2).reshape(B, -1, self.n_heads * self.d_k)


class _Sublayer(nn.Module):
    """Pre-norm residual: ``x + dropout(f(norm(x)))``."""

    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, f) -> Tensor:
        return x + self.dropout(f(self.norm(x)))


class _FeedForward(nn.Module):
    def __init__(self, d: int, d_ff: int, dropout: float):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(d, d_ff), nn.Linear(d_ff, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_2(self.dropout(torch.relu(self.w_1(x))))


class _RefLayerNorm(nn.Module):
    """Final stack norm of the reference: unbiased std, ``eps`` added to the std."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.a_2, self.b_2, self.eps = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d)), eps

    def forward(self, x: Tensor) -> Tensor:
        return self.a_2 * (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + self.eps) + self.b_2


class _EncoderLayer(nn.Module):
    # The reference passes ``dropout`` positionally into ``use_residual``, so its encoder residual
    # dropout is the default 0.1 whatever the configured dropout.
    def __init__(self, d: int, d_ff: int, n_heads: int, dropout: float):
        super().__init__()
        self.self_attn = _MultiHeadAttention(n_heads, d)
        self.feed_forward = _FeedForward(d, d_ff, dropout)
        self.sublayer = nn.ModuleList(_Sublayer(d, 0.1) for _ in range(2))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        x = self.sublayer[0](x, lambda y: self.self_attn(y, y, y, mask))
        return self.sublayer[1](x, self.feed_forward)


class _DecoderLayer(nn.Module):
    def __init__(self, d: int, d_ff: int, n_heads: int, dropout: float):
        super().__init__()
        self.self_attn = _MultiHeadAttention(n_heads, d)
        self.src_attn = _MultiHeadAttention(n_heads, d)
        self.feed_forward = _FeedForward(d, d_ff, dropout)
        self.sublayer = nn.ModuleList(_Sublayer(d, dropout) for _ in range(3))

    def forward(self, x: Tensor, memory: Tensor, src_mask: Tensor, tgt_mask: Tensor) -> Tensor:
        x = self.sublayer[0](x, lambda y: self.self_attn(y, y, y, tgt_mask))
        x = self.sublayer[1](x, lambda y: self.src_attn(y, memory, memory, src_mask))
        return self.sublayer[2](x, self.feed_forward)


class _Encoder(nn.Module):
    def __init__(self, n_layers: int, d: int, d_ff: int, n_heads: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(_EncoderLayer(d, d_ff, n_heads, dropout) for _ in range(n_layers))
        self.norm = _RefLayerNorm(d)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class _Decoder(nn.Module):
    def __init__(self, n_layers: int, d: int, d_ff: int, n_heads: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(_DecoderLayer(d, d_ff, n_heads, dropout) for _ in range(n_layers))
        self.norm = _RefLayerNorm(d)

    def forward(self, x: Tensor, memory: Tensor, src_mask: Tensor, tgt_mask: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class _EncoderDecoder(nn.Module):
    def __init__(self, encoder: _Encoder, decoder: _Decoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder


def _positions(mask: Tensor, dtype=None) -> Tensor:
    m = mask.to(dtype or torch.get_default_dtype())
    return m.cumsum(-1) * m


class _PointNet(nn.Module):
    """Encoder over a point set with flow-time, value and position embeddings (``PointDataModel``)."""

    def __init__(self, encoder: _Encoder, d: int):
        super().__init__()
        self.time_mlp, self.pos_mlp, self.input_mlp1 = _embedding(d), _embedding(d), _embedding(d)
        self.transformer = encoder
        self.final = nn.Linear(d, 1)

    def embed(self, x: Tensor, mask: Tensor, s: Tensor) -> Tensor:
        h = self.input_mlp1(x) + self.time_mlp(s)[:, None, :] + self.pos_mlp(_positions(mask, x.dtype))
        return self.transformer(h, mask) * mask[..., None]

    def forward(self, x: Tensor, mask: Tensor, s: Tensor) -> Tensor:
        return self.final(self.embed(x, mask, s)).squeeze(-1)


class _ForecastNet(nn.Module):
    """History encoder + state decoder (``PredictionPointDataModel``). ``h`` (the normalised window
    start) is appended to the history as a final event."""

    def __init__(self, transformer: _EncoderDecoder, d: int):
        super().__init__()
        self.time_mlp, self.pos_mlp, self.input_mlp1 = _embedding(d), _embedding(d), _embedding(d)
        self.transformer = transformer
        self.final = nn.Linear(d, 1)

    def forward(self, x: Tensor, mask: Tensor, x_cond: Tensor, cond_mask: Tensor, s: Tensor,
                h: Tensor) -> Tensor:
        x_cond, cond_mask = _append_window_token(x_cond, cond_mask, h)
        tgt = self.input_mlp1(x) + self.time_mlp(s)[:, None, :] + self.pos_mlp(_positions(mask, x.dtype))
        src = self.input_mlp1(x_cond) + self.pos_mlp(_positions(cond_mask, x_cond.dtype))
        memory = self.transformer.encoder(src, cond_mask)
        out = self.transformer.decoder(tgt, memory, cond_mask, mask)
        return self.final(out).squeeze(-1)


class _SkipConnection(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin1, self.lin2 = nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.lin2(torch.relu(self.lin1(x)))


class _CountNet(nn.Module):
    """Categorical ``p(n | H)`` over ``0..n_max`` (``N_PointClassifier``)."""

    def __init__(self, encoder: _PointNet, d: int, n_max: int):
        super().__init__()
        self.encoder = encoder
        self.fin = nn.Sequential(_SkipConnection(d), nn.Linear(d, n_max + 1))

    def forward(self, x_cond: Tensor, cond_mask: Tensor, h: Tensor, pool_width: Optional[int]) -> Tensor:
        x_cond, cond_mask = _append_window_token(x_cond, cond_mask, h)
        B = x_cond.shape[0]
        emb = self.encoder.embed(x_cond, cond_mask, x_cond.new_zeros(B))
        width = cond_mask.sum(-1, keepdim=True).float() if pool_width is None else float(pool_width)
        return self.fin(emb.sum(-2) / width)


def _append_window_token(x: Tensor, mask: Tensor, h: Tensor) -> Tuple[Tensor, Tensor]:
    """Insert ``h`` right after the last real entry (position-equivalent to the reference's append
    after the padding, since padded keys are masked and positions count real entries only)."""
    B, L = x.shape
    n = mask.sum(-1)
    x = torch.cat([x * mask, x.new_zeros(B, 1)], -1)
    mask = torch.cat([mask, mask.new_zeros(B, 1)], -1)
    rows = torch.arange(B, device=x.device)
    x[rows, n] = h.to(x.dtype)
    mask[rows, n] = True
    return x, mask


# ---------------------------------------------------------------------------- helpers
def _left_align(values: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]:
    """Gather the masked entries of each row to the front (order kept); width = max row count."""
    order = torch.sort((~mask).to(torch.int8), dim=-1, stable=True).indices
    width = int(mask.sum(-1).max().item()) if mask.numel() else 0
    order = order[:, :width]
    m = torch.gather(mask, 1, order)
    return torch.gather(values, 1, order) * m, m


def _count_mask(n: Tensor, width: Optional[int] = None) -> Tensor:
    width = int(n.max().item()) if width is None else width
    return torch.arange(width, device=n.device)[None, :] < n[:, None]


# ---------------------------------------------------------------------------- model
class EventFlow(GenerativeTPP):
    """EventFlow for unmarked TPPs on ``[0, t_max]``.

    Args:
        t_max: support end ``T`` (the dataset's ``t_max``); times are normalised by ``t / T * 2 - 1``.
        horizon: forecast window ``ΔT``. ``None`` gives the unconditional model.
        n_max: largest event count (the longest training sequence). Sets the count head's classes
            (forecasting) or the empirical count histogram's support (unconditional).
        d_model: velocity transformer width.
        d_ff: velocity transformer feed-forward width.
        n_heads: velocity transformer heads.
        n_layers: velocity transformer layers.
        dropout: velocity transformer dropout.
        count_d_model: count encoder width (default: ``d_model``).
        count_d_ff: count encoder feed-forward width (default: ``d_ff``).
        count_n_heads: count encoder heads (default: ``n_heads``).
        count_n_layers: count encoder layers (default: ``n_layers // 2``).
        count_dropout: count encoder dropout (default: ``dropout``).
        alpha: OT-regulariser weight; the penalty is ``alpha / n_max**2 * mean_k p(k) (n - k)**2``.
        sigma: interpolant noise std (reference: 1e-5 forecasting, 1e-9 unconditional).
        num_steps: Euler steps (NFEs) of the sampler.
        count_decode: ``"argmax_plus_one"`` (reference code), ``"argmax"`` or ``"sample"`` (paper).
        count_pool: ``"padded_mean"`` (reference: mean over the padded batch width) or
            ``"masked_mean"`` (over the history and window token only).
        train_target: ``"both"``, ``"flow"`` or ``"count"``: which network(s) :meth:`loss` trains.
            The reference trains the two separately.
    """

    def __init__(
        self,
        *,
        t_max: float,
        horizon: Optional[float] = None,
        n_max: int = 1000,
        d_model: int = 512,
        d_ff: int = 2048,
        n_heads: int = 8,
        n_layers: int = 6,
        dropout: float = 0.1,
        count_d_model: Optional[int] = None,
        count_d_ff: Optional[int] = None,
        count_n_heads: Optional[int] = None,
        count_n_layers: Optional[int] = None,
        count_dropout: Optional[float] = None,
        alpha: float = 1.0,
        sigma: Optional[float] = None,
        num_steps: int = 25,
        count_decode: str = "argmax_plus_one",
        count_pool: str = "padded_mean",
        train_target: str = "both",
        num_event_types: int = 1,
        seed: Optional[int] = 42,
        terminating: bool = False,
        token_roles: Optional[TokenRoles] = None,
    ):
        self._check_generative_config(
            "EventFlow",
            terminating=terminating,
            num_event_types=num_event_types,
            unmarked_message="EventFlow is unmarked (num_event_types = 1).",
        )
        if count_decode not in COUNT_DECODES:
            raise ValueError(f"count_decode must be one of {COUNT_DECODES}, got {count_decode!r}")
        if count_pool not in COUNT_POOLS:
            raise ValueError(f"count_pool must be one of {COUNT_POOLS}, got {count_pool!r}")
        if train_target not in TRAIN_TARGETS:
            raise ValueError(f"train_target must be one of {TRAIN_TARGETS}, got {train_target!r}")
        if horizon is not None and not 0 < 2 * horizon < t_max:
            raise ValueError(f"need 0 < 2 * horizon < t_max, got horizon={horizon}, t_max={t_max}")
        # The model's time unit: normalise(t) = t / time_scale - 1 with time_scale = T / 2.
        super().__init__(D=1, seed=seed, terminating=False, time_scale=t_max / 2.0, token_roles=token_roles)
        self.t_max, self.horizon, self.n_max = float(t_max), horizon, int(n_max)
        self.forecasting = horizon is not None
        self.alpha = alpha
        self.sigma = (1e-5 if self.forecasting else 1e-9) if sigma is None else sigma
        self.num_steps = num_steps
        self.count_decode, self.count_pool, self.train_target = count_decode, count_pool, train_target

        if self.forecasting:
            self.flow_net = _ForecastNet(_EncoderDecoder(
                _Encoder(n_layers, d_model, d_ff, n_heads, dropout),
                _Decoder(n_layers, d_model, d_ff, n_heads, dropout)), d_model)
            cd = count_d_model or d_model
            c_enc = _Encoder(count_n_layers or n_layers // 2, cd, count_d_ff or d_ff, count_n_heads or n_heads,
                             dropout if count_dropout is None else count_dropout)
            self.count_net = _CountNet(_PointNet(c_enc, cd), cd, self.n_max)
        else:
            self.flow_net = _PointNet(_Encoder(n_layers, d_model, d_ff, n_heads, dropout), d_model)
            self.count_net = None
            self.register_buffer("count_hist", torch.zeros(self.n_max + 1, dtype=torch.float64))

    # ------------------------------------------------------------------ normalisation
    def normalize(self, t: Tensor) -> Tensor:
        return t / self.t_max * 2.0 - 1.0

    def unnormalize(self, z: Tensor) -> Tensor:
        return (z + 1.0) / 2.0 * self.t_max

    @staticmethod
    def _prior(mask: Tensor, rng: Optional[torch.Generator] = None) -> Tensor:
        """Sorted ``N(0, 1)`` reference times on the (left-aligned) mask; zeros elsewhere."""
        z = torch.randn(mask.shape, generator=rng, device="cpu" if rng is not None else mask.device)
        z = z.to(mask.device).masked_fill(~mask, float("inf")).sort(-1).values
        return z.masked_fill(~mask, 0.0)

    # ------------------------------------------------------------------ data splits
    def _split(self, times: Tensor, mask: Tensor, T0: Tensor):
        """History ``t <= T0`` and target ``T0 < t < T0 + horizon`` (both left-aligned, native units)."""
        cond = mask & (times <= T0[:, None])
        pred = mask & (times > T0[:, None]) & (times < T0[:, None] + self.horizon)
        x_cond, cond = _left_align(times, cond)
        x_pred, pred = _left_align(times, pred)
        return x_cond, cond, x_pred, pred

    def _count_logits(self, x_cond: Tensor, cond: Tensor, T0: Tensor, pool_width: Optional[int]) -> Tensor:
        width = pool_width if self.count_pool == "padded_mean" else None
        return self.count_net(self.normalize(x_cond) * cond, cond, self.normalize(T0), width)

    # ------------------------------------------------------------------ objective
    def _generative_loss(self, ts: BatchedMVEventData) -> Tensor:
        """Flow-matching MSE (+ count loss when forecasting), ``(B,)``.

        Per-sequence terms are scaled so that ``loss(ts).sum() / ts.real_counts.sum()`` (the
        trainer's reduction) equals the reference batch objective: summed squared error over the
        target events divided by their total count, plus the batch-mean count loss.
        """
        times, mask = ts.time_points.to(self.time_scale.dtype), ts.event_mask
        B, dev = times.shape[0], times.device
        n_total = ts.real_counts.sum().clamp_min(1).to(times.dtype)
        if not self.forecasting:
            if self.training:
                with torch.no_grad():
                    n = ts.real_counts.clamp(max=self.n_max).to(dev)
                    self.count_hist += torch.bincount(n, minlength=self.n_max + 1).to(self.count_hist)
            x1, m = _left_align(self.normalize(times), mask)
            sse = self._flow_sse(x1, m, lambda xt, s: self.flow_net(xt, m, s))
            return sse * n_total / m.sum().clamp_min(1e-9)

        T0 = self.horizon + torch.rand(B, device=dev, dtype=times.dtype) * (self.t_max - 2 * self.horizon)
        x_cond, cond, x_pred, pred = self._split(times, mask, T0)
        out = times.new_zeros(B)
        if self.train_target in ("both", "flow"):
            xc, h = self.normalize(x_cond) * cond, self.normalize(T0)
            x1 = self.normalize(x_pred - T0[:, None]) * pred
            sse = self._flow_sse(x1, pred, lambda xt, s: self.flow_net(xt, pred, xc, cond, s, h))
            out = out + sse * n_total / pred.sum().clamp_min(1e-9)
        if self.train_target in ("both", "count"):
            # Reference pool width: the padded batch (max length + 1 columns) plus the window token.
            logits = self._count_logits(x_cond, cond, T0, int(ts.real_counts.max()) + 2)
            out = out + self.count_loss(logits, pred.sum(-1)) * n_total / B
        return out

    def _flow_sse(self, x1: Tensor, mask: Tensor, velocity) -> Tensor:
        x0 = self._prior(mask)
        s = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
        xt = s[:, None] * x1 + (1 - s[:, None]) * x0 + self.sigma * torch.randn_like(x0)
        v = velocity(xt * mask, s)
        return (((x1 - x0) - v) ** 2 * mask).sum(-1)

    def count_loss(self, logits: Tensor, n: Tensor) -> Tensor:
        """Per-sequence one-hot BCE + ``alpha / n_max**2`` OT penalty (each a mean over classes)."""
        n = n.clamp(max=self.n_max)
        k = torch.arange(logits.shape[-1], device=logits.device)
        onehot = (k[None, :] == n[:, None]).to(logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, onehot, reduction="none").mean(-1)
        ot = (torch.softmax(logits, -1) * (n[:, None] - k[None, :]).to(logits.dtype) ** 2).mean(-1)
        return bce + self.alpha / self.n_max ** 2 * ot

    # ------------------------------------------------------------------ count model
    @staticmethod
    def _inference_pool_width(cond: Tensor) -> int:
        # Reference eval: history truncated to max(history count, 1) + 1 columns, plus the window token.
        return max(cond.shape[1], 1) + 2

    @torch.no_grad()
    def count_log_probs(self, times: Tensor, mask: Tensor, T0: Tensor, pool_width: Optional[int] = None) -> Tensor:
        """``log p(n | H_{T0})`` over ``n = 0..n_max``, ``(B, n_max + 1)``. History = ``t <= T0``.

        ``pool_width`` overrides the ``padded_mean`` denominator (the reference's MARE evaluation
        uses the full padded batch width, ``max length + 2``)."""
        if not self.forecasting:
            raise RuntimeError("count_log_probs needs a forecasting model (horizon set).")
        x_cond, cond, _, _ = self._split(times.to(self.time_scale.dtype), mask, T0.to(self.time_scale.dtype))
        width = self._inference_pool_width(cond) if pool_width is None else pool_width
        return torch.log_softmax(self._count_logits(x_cond, cond, T0.to(self.time_scale.dtype), width), -1)

    def decode_counts(self, logp: Tensor, rng: Optional[torch.Generator] = None) -> Tensor:
        """Counts from ``log p(n | H)`` per ``count_decode``."""
        if self.count_decode == "sample":
            p = logp.exp().cpu() if rng is not None else logp.exp()
            return torch.multinomial(p, 1, generator=rng).squeeze(-1).to(logp.device)
        n = logp.argmax(-1)
        return n + 1 if self.count_decode == "argmax_plus_one" else n

    # ------------------------------------------------------------------ sampling
    def _euler(self, mask: Tensor, velocity, num_steps: Optional[int], rng) -> Tensor:
        z = self._prior(mask, rng)
        K = num_steps or self.num_steps
        s = z.new_zeros(z.shape[0])
        for _ in range(K):
            z = z + velocity(z * mask, s) * mask / K
            s = s + 1.0 / K
        return z

    @torch.no_grad()
    def forecast(self, times: Tensor, mask: Tensor, T0: Tensor, num_steps: Optional[int] = None,
                 n: Optional[Tensor] = None, rng: Optional[torch.Generator] = None,
                 sort: bool = True) -> Tuple[Tensor, Tensor]:
        """Forecast ``(T0, T0 + horizon)`` given the events ``t <= T0`` of each row.

        ``times``/``mask``: ``(B, L)`` padded sequences (events after ``T0`` are ignored). ``n``:
        optional ``(B,)`` counts (e.g. the true ones); else decoded from ``p(n | H)``. Returns
        ``(times, mask)`` of the forecasts, ``(B, max n)``, native units. Times are not clipped.
        """
        if not self.forecasting:
            raise RuntimeError("forecast needs a forecasting model (horizon set).")
        times, T0 = times.to(self.time_scale.dtype), T0.to(self.time_scale.dtype)
        x_cond, cond, _, _ = self._split(times, mask, T0)
        if n is None:
            n = self.decode_counts(self._count_logits(x_cond, cond, T0, self._inference_pool_width(cond)), rng)
        m = _count_mask(n.to(times.device))
        xc, h = self.normalize(x_cond) * cond, self.normalize(T0)
        z = self._euler(m, lambda zt, s: self.flow_net(zt, m, xc, cond, s, h), num_steps, rng)
        out = self.unnormalize(z) + T0[:, None]
        return self._finish(out, m, sort)

    @torch.no_grad()
    def generate(self, num_samples: int, num_steps: Optional[int] = None, n: Optional[Tensor] = None,
                 rng: Optional[torch.Generator] = None, sort: bool = True) -> Tuple[Tensor, Tensor]:
        """Unconditional sequences on ``[0, t_max]``; ``n`` defaults to draws from the training count
        histogram accumulated by :meth:`loss` (or set via :meth:`set_count_distribution`)."""
        if self.forecasting:
            raise RuntimeError("generate needs an unconditional model (horizon=None).")
        dev = self.time_scale.device
        if n is None:
            if self.count_hist.sum() <= 0:
                raise RuntimeError("No count distribution: train the model or call set_count_distribution.")
            n = torch.multinomial(self.count_hist.float().cpu(), num_samples, replacement=True, generator=rng)
        m = _count_mask(n.to(dev))
        z = self._euler(m, lambda zt, s: self.flow_net(zt, m, s), num_steps, rng)
        return self._finish(self.unnormalize(z), m, sort)

    def set_count_distribution(self, counts: Tensor) -> None:
        """Set the unconditional count histogram from the training sequence lengths."""
        self.count_hist.zero_()
        self.count_hist += torch.bincount(counts.long().clamp(max=self.n_max).cpu(),
                                          minlength=self.n_max + 1).to(self.count_hist)

    @staticmethod
    def _finish(out: Tensor, m: Tensor, sort: bool) -> Tuple[Tensor, Tensor]:
        if sort:
            out = out.masked_fill(~m, float("inf")).sort(-1).values
        return out.masked_fill(~m, 0.0), m

    def _history_mode(self) -> str:
        return "required" if self.forecasting else "none"

    @staticmethod
    def _generator(rng) -> Optional[torch.Generator]:
        """``None``, a CPU generator seeded from an ``int``, or the given generator."""
        if rng is None or isinstance(rng, torch.Generator):
            return rng
        return torch.Generator().manual_seed(int(rng))

    def _draw_events(self, history: Optional[MVEventData], start: Optional[float], rng) -> Tuple[Tensor, float]:
        """Unconditional: one sequence on ``[0, t_max]``. Forecasting: the window ``(start, start + horizon)``
        after the events of ``history`` up to ``start``."""
        gen = self._generator(rng)
        if not self.forecasting:
            t, m = self.generate(1, rng=gen)
            return t[0, m[0]].cpu(), self.t_max
        dev = self.time_scale.device
        hist = history.time_points.to(dev, torch.float32)
        t, m = self.forecast(hist[None], torch.ones_like(hist, dtype=torch.bool)[None],
                             torch.tensor([start], device=dev), rng=gen)
        return t[0, m[0]].cpu(), start + self.horizon

    # ------------------------------------------------------------------ reference checkpoints
    def load_reference_state_dict(self, flow_state: Optional[dict] = None,
                                  count_state: Optional[dict] = None) -> None:
        """Load the reference Lightning state dicts (``FlowMatching``/``ConditionalFlowMatching`` for
        the flow, ``NPoint`` for the count model); their networks live under ``model.``."""
        for net, sd in ((self.flow_net, flow_state), (self.count_net, count_state)):
            if sd is None:
                continue
            sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")} or sd
            net.load_state_dict(sd, strict=True)

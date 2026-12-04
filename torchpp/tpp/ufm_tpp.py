"""UFM-TPP: unified flow matching for marked, fixed-count event forecasting (Shou, 2025).

Implements the method of X. Shou, "Unified Flow Matching for Long Horizon Event Forecasting",
arXiv:2508.04843 (2025), from the paper alone: no reference code was used, and the model has not been
checked against the published numbers. A sequence is split into a context ``S_c`` (the first ``c`` events)
and a target of the next ``N`` events. A GRU encodes the context into ``h_c``. The ``N`` future
(inter-event time, mark) pairs are treated as i.i.d. given ``h_c`` (paper Eq. 1) and generated jointly
by two flows:

* inter-event times: straight path ``x(t) = (1 - t) x0 + t x1`` from ``x0 ~ Exp(lambda)`` (Eq. 2),
  regressed with the velocity ``x1 - x0`` (Eq. 4);
* marks: mixture path, ``y(t) = y1`` with probability ``t`` and a uniform draw otherwise (Eq. 3),
  trained with a cross-entropy on the clean mark (Eq. 5).

The loss is ``L_time + alpha L_mark`` (Eq. 6). Sampling is Algorithm 1: ``steps`` midpoint (RK2) steps for
the times and the discrete update of Eq. 8 for the marks. The model is marked (``D`` event types) and
belongs to the generative family (:class:`~torchpp.tpp.base_tpp.GenerativeTPP`). Its sampler returns exactly
``n_forecast`` events per draw, so it forecasts a fixed number of events, not a time window.

Choices not fixed by the paper:

* Denoiser: a shared MLP trunk (``denoiser_layers`` layers of width ``denoiser_width``, SiLU) on
  ``[h_c || TimeEmbed(x(t)) || MarkEmbed(y(t)) || SinEmb(t)]`` with two heads (scalar velocity, ``D`` logits).
  Context encoder: one GRU on ``[MarkEmbed(y_i) || TimeEmbed(x_i)]``; ``TimeEmbed(x) = Linear(log1p x)`` plus
  sinusoidal features of ``log1p x``. About 44-47 K parameters at the defaults for 3 to 22 event types (the paper reports 150-155 K).
* Cross-event interaction: none. The denoiser sees one future event at a time, so all ``N`` events
  have the same marginal given ``h_c`` and the horizon dependence comes only from summing inter-event
  times. ``position_embedding=True`` adds the embedded index ``i - c`` of the event; this is a deviation
  from the paper and off by default.
* Base rate: ``lambda = 1 / mean(context inter-event times)`` per sequence, clamped to
  ``[1e-3, 1e3]`` in standardised units (``base_rate="context"``), or a float used for every sequence.
* Mark base distribution: uniform over the ``D`` types.
* Sampler: the logits of Eq. 8 come from the first (non-midpoint) evaluation, and the mark is not
  updated at the midpoint, as in Algorithm 1. ``eps_time = 1e-6`` (standardised units) clamps the times and
  ``eps_prob = 1e-8`` the mark probabilities; ``steps = 10`` by default. ``steps < 1`` raises.
* Training windows: per sequence and step a cut ``c`` is drawn uniformly from
  ``[min_context, n - N]``; sequences with fewer than ``min_context + N`` events contribute 0 to the loss.
  Forecasts (:meth:`UFMTPP.forecast_n`) condition on all events given.
* Point forecasts: :func:`UFMTPP.forecast_n` returns the samples; the reproduction metrics module
  ``torchpp.evaluation.protocols.fixed_count`` averages samples for times and takes a majority vote for marks.
* Inter-event times are measured from ``t_0 = 0``: the first context gap is ``t_1`` itself. The first
  forecast gap is measured from the last context event ``t_c``, and absolute times are ``t_c + cumsum(x)``.
* Units: inter-event times are divided by ``iet_scale`` (the training mean inter-event time) inside
  the networks, so ``lambda`` is on the order of 1 for every dataset. The public interface is in native
  units. The paper is silent on this.
* Forecast from a cut after the last event: the first gap is conditioned to end after ``start`` (the
  draw is repeated until it does), so all ``N`` events lie after ``start``.
* Not in the paper: one flow time ``t ~ U[0, 1]`` is shared by the ``N`` events of a sequence (the
  expectation of Eqs. 4 and 5 is over ``t``, the sum over events), the per-sequence loss is divided by
  ``N``, and ``window_end`` of the base-class sampler is ``+inf``: ``sample(..., t_max=...)`` truncates
  and never raises. :func:`~torchpp.evaluation.forecast.forecast_samples` windows are scored through
  :func:`~torchpp.tpp.fixed_count_forecast_samples`, which marks a window whose ``N`` events all fall inside the horizon as
  capped.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ._fixed_count import FixedCountTPP
from ..utils.event_data import BatchedMVEventData, TokenRoles

__all__ = ["UFMTPP"]


# ---------------------------------------------------------------------------- network
def _sinusoid(v: Tensor, dim: int, max_freq: float = 1000.0) -> Tensor:
    """Sine/cosine features ``(..., dim)`` of a scalar, frequencies geometric from 1 to ``max_freq``."""
    half = dim // 2
    freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), half, device=v.device, dtype=v.dtype))
    ang = v.unsqueeze(-1) * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class _TimeEmbed(nn.Module):
    """``Linear(log1p x)`` plus sinusoidal features of ``log1p x``; ``x >= 0`` in standardised units."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.linear = nn.Linear(1, dim)

    def forward(self, x: Tensor) -> Tensor:
        z = torch.log1p(x.clamp_min(0.0))
        return self.linear(z.unsqueeze(-1)) + _sinusoid(z, self.dim, 100.0)


class _Denoiser(nn.Module):
    """Velocity and clean-mark logits of one future event given ``h_c`` and its noisy state."""

    def __init__(self, num_types: int, hidden: int, embed: int, width: int, layers: int, n_positions: Optional[int]):
        super().__init__()
        self.embed = embed
        self.time_embed = _TimeEmbed(embed)
        self.mark_embed = nn.Embedding(num_types, embed)
        self.pos_embed = None if n_positions is None else nn.Embedding(n_positions, embed)
        dims = [hidden + 3 * embed + (0 if n_positions is None else embed)] + [width] * layers
        mlp: List[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            mlp += [nn.Linear(a, b), nn.SiLU()]
        self.trunk = nn.Sequential(*mlp)
        self.velocity = nn.Linear(width, 1)
        self.logits = nn.Linear(width, num_types)

    def forward(self, h: Tensor, x: Tensor, y: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        """``h (B, d)``, noisy times ``x (B, N)``, noisy marks ``y (B, N)`` (long), flow time ``t (B,)``.

        Returns the velocity ``(B, N)`` and the clean-mark logits ``(B, N, D)``.
        """
        B, N = x.shape
        parts = [
            h[:, None, :].expand(B, N, -1),
            self.time_embed(x),
            self.mark_embed(y),
            _sinusoid(t, self.embed, 1000.0)[:, None, :].expand(B, N, -1),
        ]
        if self.pos_embed is not None:
            parts.append(self.pos_embed(torch.arange(N, device=x.device))[None].expand(B, N, -1))
        z = self.trunk(torch.cat(parts, dim=-1))
        return self.velocity(z).squeeze(-1), self.logits(z)


# ---------------------------------------------------------------------------- paths
def time_path(x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
    """Eq. 2: ``(1 - t) x0 + t x1`` for ``x0, x1 (B, N)`` and ``t (B,)``. The target velocity ``x1 - x0`` does not depend on ``t``."""
    return (1.0 - t)[:, None] * x0 + t[:, None] * x1


def mark_path(y0: Tensor, y1: Tensor, t: Tensor, u: Tensor) -> Tensor:
    """Eq. 3 as a sample: the clean mark ``y1`` where ``u < t`` and the noise mark ``y0`` otherwise.

    ``u`` is uniform on ``[0, 1)`` with the shape of ``y1 (B, N)``, so the clean mark is kept with probability ``t``.
    """
    return torch.where(u < t[:, None], y1, y0)


# ---------------------------------------------------------------------------- model
class UFMTPP(FixedCountTPP):
    """Unified flow matching TPP (Shou, 2025): marked, non-autoregressive, fixed-count forecasting.

    Args:
        num_event_types: Number of event types ``D`` (``M`` in the paper).
        n_forecast: Number of future events ``N`` generated per draw and used as the training target.
        steps: Flow steps ``S`` of the sampler (``>= 1``).
        embed_dim: Width of the mark, time and flow-time embeddings (even).
        hidden_size: GRU hidden size (the dimension of ``h_c``).
        denoiser_width: Width of the denoiser trunk.
        denoiser_layers: Hidden layers of the denoiser trunk.
        alpha: Weight of the mark loss in ``L_time + alpha L_mark`` (Eq. 6).
        base_rate: ``"context"`` (``lambda = 1 / mean context inter-event time``) or a float ``lambda`` in
            standardised units.
        iet_scale: Native-unit scale of the inter-event times (the training mean); the networks see
            ``x / iet_scale``.
        eps_time: Lower clamp of times in the sampler (standardised units).
        eps_prob: Lower clamp of the mark probabilities of Eq. 8.
        position_embedding: Deviation from the paper: embed the index of the future event in the denoiser.
        min_context: Smallest context length drawn in training.
        time_scale: Accepted for API compatibility; unused (the model works in native units).
    """

    def __init__(
        self,
        *,
        num_event_types: int,
        n_forecast: int = 20,
        steps: int = 10,
        embed_dim: int = 32,
        hidden_size: int = 64,
        denoiser_width: int = 64,
        denoiser_layers: int = 3,
        alpha: float = 1.0,
        base_rate: Union[str, float] = "context",
        iet_scale: float = 1.0,
        eps_time: float = 1e-6,
        eps_prob: float = 1e-8,
        position_embedding: bool = False,
        min_context: int = 1,
        time_scale: float = 1.0,
        seed: Optional[int] = 42,
        terminating: bool = False,
        token_roles: Optional[TokenRoles] = None,
    ):
        if steps < 1:
            raise ValueError(f"steps must be at least 1, got {steps}.")
        if embed_dim % 2:
            raise ValueError("embed_dim must be even.")
        if isinstance(base_rate, str) and base_rate != "context":
            raise ValueError("base_rate must be 'context' or a positive float.")
        if not isinstance(base_rate, str) and not base_rate > 0:
            raise ValueError("base_rate must be 'context' or a positive float.")
        super().__init__(
            "UFMTPP", num_event_types=num_event_types, n_forecast=n_forecast, iet_scale=iet_scale,
            min_context=min_context, time_scale=time_scale, seed=seed, terminating=terminating, token_roles=token_roles,
        )
        self.steps, self.alpha = int(steps), float(alpha)
        self.base_rate = base_rate if isinstance(base_rate, str) else float(base_rate)
        self.eps_time, self.eps_prob = float(eps_time), float(eps_prob)
        self.position_embedding = bool(position_embedding)
        self.context_time_embed = _TimeEmbed(embed_dim)
        self.context_mark_embed = nn.Embedding(num_event_types, embed_dim)
        self.encoder = nn.GRU(2 * embed_dim, hidden_size, batch_first=True)
        self.denoiser = _Denoiser(
            num_event_types, hidden_size, embed_dim, denoiser_width, denoiser_layers,
            self.n_forecast if self.position_embedding else None,
        )

    # ------------------------------------------------------------------ data plumbing
    def _encode(self, gaps: Tensor, types: Tensor, c: Tensor) -> Tensor:
        """Context code ``h_c`` ``(B, d)``: the GRU state after the first ``c[b]`` events of row ``b``."""
        z = torch.cat([self.context_mark_embed(types), self.context_time_embed(gaps)], dim=-1)
        out, _ = self.encoder(z)
        return out[torch.arange(len(c), device=out.device), c.clamp(max=out.shape[1]) - 1]

    def _rate(self, gaps: Tensor, c: Tensor) -> Tensor:
        """Base rate ``lambda`` ``(B,)`` in standardised units."""
        if self.base_rate != "context":
            return torch.full((len(c),), float(self.base_rate), device=gaps.device, dtype=gaps.dtype)
        in_ctx = torch.arange(gaps.shape[1], device=gaps.device)[None] < c[:, None]
        mean = (gaps * in_ctx).sum(-1) / c.to(gaps.dtype)
        return (1.0 / mean.clamp_min(1e-12)).clamp(1e-3, 1e3)

    # ------------------------------------------------------------------ training
    def _flow_losses(
        self, h: Tensor, x1: Tensor, y1: Tensor, valid: Tensor, x0: Tensor, y0: Tensor, t: Tensor, u: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Per-sequence ``(L_time, L_mark)``, each summed over the ``N`` events (Eqs. 4 and 5), zero if not ``valid``.

        Args:
            h: Context codes ``(B, d)``.
            x1, y1: Target standardised inter-event times ``(B, N)`` and marks ``(B, N)`` (long).
            valid: ``(B,)`` bool, rows that have a full target.
            x0, y0: Noise times ``(B, N)`` and noise marks ``(B, N)`` (long, uniform over the types).
            t: Flow time ``(B,)``.
            u: ``(B, N)`` uniform draws deciding where the noisy mark equals the clean mark (:func:`mark_path`).
        """
        xt, yt = time_path(x0, x1, t), mark_path(y0, y1, t, u)
        v, logits = self.denoiser(h, xt, yt, t)
        w = valid.to(x1.dtype)
        l_time = ((v - (x1 - x0)) ** 2).sum(-1) * w
        l_mark = F.cross_entropy(logits.reshape(-1, self.D), y1.reshape(-1), reduction="none").reshape(y1.shape).sum(-1) * w
        return l_time, l_mark

    def _generative_loss(self, ts: BatchedMVEventData) -> Tensor:
        """Per-sequence ``(L_time + alpha L_mark) / N``, shape ``(B,)``.

        A random cut ``c`` splits each sequence into a context of ``c`` events and a target of the next
        ``n_forecast``; sequences with fewer than ``min_context + n_forecast`` events contribute 0.
        """
        N = self.n_forecast
        dev = self.time_scale.device
        times = ts.time_points.to(dev, torch.float64)
        types = ts.event_types.to(dev).clamp_min(0)
        n = ts.real_counts.to(dev)
        B, L = times.shape
        valid = n >= self.min_context + N
        span = (n - N - self.min_context + 1).clamp_min(1)
        c = self.min_context + (torch.rand(B, device=dev) * span).long().clamp(max=span - 1)
        gaps = self._gaps(times)
        h = self._encode(gaps, types, c)
        idx = (c[:, None] + torch.arange(N, device=dev)[None]).clamp(max=L - 1)
        x1, y1 = gaps.gather(1, idx), types.gather(1, idx)
        lam = self._rate(gaps, c)
        x0 = torch.empty_like(x1).exponential_() / lam[:, None]
        y0 = torch.randint(0, self.D, y1.shape, device=dev)
        t = torch.rand(B, device=dev)
        u = torch.rand(y1.shape, device=dev)
        l_time, l_mark = self._flow_losses(h, x1, y1, valid, x0, y0, t, u)
        return (l_time + self.alpha * l_mark) / N

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def _integrate(self, h: Tensor, lam: Tensor, n: int, gen: Optional[torch.Generator]) -> Tuple[Tensor, Tensor]:
        """Algorithm 1: ``(x (B, n), y (B, n))``, standardised inter-event times and marks, from context codes ``h``."""
        B = h.shape[0]
        x = torch.empty(B, n, device=h.device, dtype=h.dtype).exponential_(generator=gen) / lam[:, None]
        y = torch.randint(0, self.D, (B, n), device=h.device, generator=gen)
        dt = 1.0 / self.steps
        for s in range(self.steps):
            t = s * dt
            tt = torch.full((B,), t, device=h.device, dtype=h.dtype)
            v0, logits0 = self.denoiser(h, x, y, tt)
            x_mid = (x + 0.5 * dt * v0).clamp_min(self.eps_time)
            v_mid, _ = self.denoiser(h, x_mid, y, tt + 0.5 * dt)
            x = (x + dt * v_mid).clamp_min(self.eps_time)
            one = F.one_hot(y, self.D).to(h.dtype)
            p_new = (one + dt * (logits0.softmax(-1) - one) / (1.0 - t)).clamp_min(self.eps_prob)
            y = torch.multinomial(p_new.reshape(-1, self.D), 1, generator=gen).reshape(B, n)
        return x, y

    @torch.no_grad()
    def _sample_gaps(self, gaps, types, c, num_samples, n, gen):
        h = self._encode(gaps, types, c)
        lam = self._rate(gaps, c)
        return self._integrate(h.repeat_interleave(num_samples, 0), lam.repeat_interleave(num_samples, 0), n, gen)

    def _check_forecast_length(self, n: int) -> None:
        if self.position_embedding and n > self.n_forecast:
            raise ValueError(f"n={n} exceeds n_forecast={self.n_forecast}, the position embedding's range.")

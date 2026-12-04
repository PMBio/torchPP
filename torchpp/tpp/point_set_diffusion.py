"""Point Set Diffusion for unmarked temporal point processes.

Implements D. Luedke, E. Rabasseda Raventos, M. Kollovieh, S. Guennemann, "Unlocking Point
Processes through Point Set Diffusion" (ICLR 2025, arXiv:2410.22493) on a window ``[0, T]``.
It is written from the paper, not adapted from the authors' public code
(davecasp/point-set-diffusion, which has no licence), and has not been checked against published
numbers.

Forward process (Sec. 3.1): ``X_t = thin(X_0, abar_t) + PPP(bbar_t * lambda_eps)`` with
``bbar_t = 1 - abar_t`` and a homogeneous noise intensity whose expected count equals the mean
training count (Sec. 3.2). Reverse process (Eqs. 7-10, Algorithm 2): the network predicts
``X_0`` from ``X_t``; a per-point classifier decides which points of ``X_t`` belong to ``X_0`` and a
count head plus a Gaussian mixture generate the points of ``X_0 \\ X_t``. ``X_{t-1}`` is then drawn
from the posterior ``q(X_{t-1} | X_0, X_t)``. Training is unconditional (``L_BCE + L_NLL``);
forecasting conditions at sampling time with the mask of Algorithm 1: the known region
``C = [0, start)`` is replaced at every step by the forward-noised history, the forecast is
``[start, T]``.

Set encoder: pre-LN Transformer without positional encoding and with a key-padding mask, so
the output is permutation-equivariant and padding-invariant. ``backbone="mamba"`` or ``"local_attention"``
replaces it by a bidirectional linear-cost backbone over the time-sorted points (padding-invariant, not
permutation-equivariant). Every token carries a sinusoidal
embedding of the diffusion step and of the set size ``n = |X_t|``. A learned token that is always
present keeps the encoder defined for an empty ``X_t``.

Choices not fixed by the paper
------------------------------
* Steps ``T = 100`` and the cosine ``abar`` schedule of Nichol & Dhariwal (the schedule of
  :mod:`torchpp.tpp.add_thin`), ``abar_T = 0`` exactly. ``alphas`` overrides the schedule.
* Noise intensity ``lambda_eps = mean_count / T``, homogeneous on ``[0, T]``; the expected count
  is constant through the chain.
* Count head ``n_theta``: ``"poisson"`` (default) draws the number of generated points from
  ``Poisson(K)`` and their locations i.i.d. from the mixture truncated to ``[0, T]``, so the
  NLL is that of an inhomogeneous Poisson process with intensity ``K * mixture``;
  ``"categorical"`` is a softmax over ``0..n_max``. A Poisson count cannot represent a
  fixed-count process; the categorical head can. ``K = mean_count * softplus(.)``.
* 16 mixture components, a two-layer ReLU head, a three-layer ReLU classifier, width 32,
  2 Transformer layers with 4 heads and feed-forward width 64. Pooling is the masked mean over
  all tokens including the learned token. The NLL is taken in ``u = t / T`` (the constant
  Jacobian ``1 / T`` per point is omitted).
* Loss weights ``L_BCE + L_NLL``, both summed over points and divided by ``n_max`` per
  sequence; ``t`` is uniform on ``{1..T}``.
* History for forecasting is the events with ``time < start`` (strict), the protocol of
  :func:`torchpp.evaluation.protocols.unmarked.forecast_windows_editpp`. ``GenerativeTPP.sample``
  keeps ``<= start`` for display only. A history event exactly at ``start`` is therefore not
  conditioned on. With ``forecast_samples(cut="event")`` the cut is an event time, so the forecast
  ignores the most recent history event; use the default ``cut="uniform_time"`` for window
  metrics. The forecast extends to ``T``; ``sample(t_max=...)`` cuts it.
  Every event must lie in ``[0, T]``; ``loss`` raises otherwise.
* Model selection uses the generic validation loss, not the paper's sample-based early stopping.

Deviations from the PDF (arXiv v1) that the code follows:
the product in Eq. 4 runs to ``t`` (printed ``n``); Eq. 9 is read through its result Eq. 10; the
value returned by Algorithm 2 is ``X_0``, the set after the last step (printed ``X_{t-1}``).

The helpers ``Points``, ``pack``, ``thin``, ``superpose``, ``hpp``, ``cosine_betas``,
``NyquistFrequencyEmbedding`` and ``MixtureIntensity.mass`` come from
:mod:`torchpp.tpp.add_thin`.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .base_tpp import GenerativeTPP
from ..modules.nn.backbones import LocalAttentionBackbone, MambaBackbone
from ..modules.point_sets import (
    MixtureIntensity,
    NyquistFrequencyEmbedding,
    Points,
    _seeded,
    cosine_betas,
    hpp,
    pack,
    superpose,
    thin,
)
from ..utils.event_data import BatchedMVEventData, MVEventData, TokenRoles


def alpha_bar_schedule(steps: int) -> Tensor:
    """Cumulative keep probabilities ``abar_0 .. abar_T`` ``(steps + 1,)``: cosine schedule, ``abar_0 = 1``, ``abar_T = 0``."""
    alpha_bar = torch.cat([torch.ones(1), torch.cumprod(1 - cosine_betas(steps), 0)])
    alpha_bar[-1] = 0.0
    return alpha_bar


def posterior_keep_probabilities(alpha_bar: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
    """Reverse-step keep probabilities at step ``t`` (long ``(B,)``, values ``1..T``).

    Returns ``(data, noise)``: a data point not yet in ``X_t`` joins ``X_{t-1}`` with probability
    ``(abar_{t-1} - abar_t) / (1 - abar_t)`` (Eq. 8); a noise point of ``X_t`` stays with
    ``bbar_{t-1} / bbar_t`` (Eq. 10).
    """
    a_t, a_prev = alpha_bar[t], alpha_bar[t - 1]
    data = (a_prev - a_t) / (1 - a_t).clamp(min=1e-12)
    noise = (1 - a_prev) / (1 - a_t).clamp(min=1e-12)
    return data, noise


class SetParams(NamedTuple):
    """Output of :class:`SetHead`: mixture on ``[0, 1]`` and the count law, all per sequence."""

    w: Tensor  # (B, K) mixture weights
    mu: Tensor  # (B, K) in (0, 1)
    sigma: Tensor  # (B, K) > 0
    count: Tensor  # (B,) Poisson rate, or (B, n_max + 1) logits


class SetHead(nn.Module):
    """Distribution of the removed points ``X_0 \\ X_t`` on ``u = t / T in [0, 1]``.

    Input is the conditioning vector ``(B, 3 * dim)`` (pooled set, step and size embeddings).
    """

    def __init__(self, dim: int, n_components: int, count_head: str, n_max: int, count_scale: float):
        super().__init__()
        if count_head not in ("poisson", "categorical"):
            raise ValueError(f"count_head must be 'poisson' or 'categorical', got {count_head!r}.")
        self.n_components, self.count_head, self.n_max, self.count_scale = n_components, count_head, n_max, count_scale
        n_count = 1 if count_head == "poisson" else n_max + 1
        self.mlp = nn.Sequential(nn.Linear(3 * dim, dim), nn.ReLU(), nn.Linear(dim, 3 * n_components + n_count))

    def params(self, cond: Tensor) -> SetParams:
        out = self.mlp(cond)
        K = self.n_components
        w, mu, sigma = out[:, :K], out[:, K : 2 * K], out[:, 2 * K : 3 * K]
        count = out[:, 3 * K :]
        count = self.count_scale * F.softplus(count[:, 0]) if self.count_head == "poisson" else count
        return SetParams(F.softmax(w, -1), mu.sigmoid(), F.softplus(sigma) + 1e-3, count)

    def log_likelihood(self, u: Tensor, mask: Tensor, p: SetParams) -> Tensor:
        """Log-likelihood of the removed points ``u`` ``(B, L)`` (masked), count law plus truncated-mixture density."""
        comp = torch.distributions.Normal(p.mu[:, None], p.sigma[:, None]).log_prob(u[..., None])
        mass = MixtureIntensity.mass(p.w, p.mu, p.sigma).clamp(min=1e-12)
        log_q = torch.logsumexp(torch.log(p.w.clamp(min=1e-30))[:, None] + comp, -1) - torch.log(mass)[:, None]
        m = mask.sum(-1)
        if self.count_head == "poisson":
            rate = p.count.clamp(min=torch.finfo(p.count.dtype).tiny)
            count = torch.xlogy(m, rate) - p.count - torch.lgamma(m + 1.0)
        else:
            count = F.log_softmax(p.count, -1).gather(1, m.clamp(max=self.n_max)[:, None]).squeeze(1)
        return count + (log_q * mask).sum(-1)

    @torch.no_grad()
    def sample(self, p: SetParams) -> Tuple[Tensor, Tensor]:
        """Draws a count, then i.i.d. locations from the mixture truncated to ``[0, 1]`` (inverse-CDF truncated normals). Returns padded ``(u, mask)``."""
        if self.count_head == "poisson":
            counts = torch.poisson(p.count).long()
        else:
            counts = torch.multinomial(F.softmax(p.count, -1), 1).squeeze(1)
        width = int(counts.max().item()) if counts.numel() else 0
        B = counts.shape[0]
        if width == 0:
            return p.mu.new_zeros(B, 0), torch.zeros(B, 0, dtype=torch.bool, device=counts.device)
        normal = torch.distributions.Normal(p.mu, p.sigma)
        comp_mass = normal.cdf(torch.ones_like(p.mu)) - normal.cdf(torch.zeros_like(p.mu))
        k = torch.multinomial(p.w * comp_mass + 1e-12, width, replacement=True)
        mu, sigma = p.mu.gather(1, k), p.sigma.gather(1, k)
        # Truncated normal by inverse CDF in float64: exact for any sigma, no rejection loop.
        norm = torch.distributions.Normal(torch.zeros((), dtype=torch.float64, device=mu.device), 1.0)
        lo = norm.cdf((0.0 - mu.double()) / sigma.double())
        hi = norm.cdf((1.0 - mu.double()) / sigma.double())
        q = lo + torch.rand_like(lo) * (hi - lo)
        z = norm.icdf(q.clamp(min=torch.finfo(torch.float64).tiny, max=1.0 - torch.finfo(torch.float64).eps))
        u = (mu.double() + sigma.double() * z).clamp(0.0, 1.0).to(mu.dtype)
        mask = torch.arange(width, device=counts.device)[None, :] < counts[:, None]
        return u * mask, mask


class PointSetDiffusion(GenerativeTPP):
    """Point Set Diffusion for unmarked event sequences on ``[0, max_time]``.

    Args:
        max_time: the window end ``T`` (native units); every event must lie in ``[0, T]``.
        n_max: longest training sequence; divides the loss and bounds the categorical count head.
        mean_count: mean number of events per training sequence; the noise intensity is
            ``mean_count / T``.
        steps: number of diffusion steps ``T_steps``.
        hidden_dims: width of the embeddings and hidden layers.
        encoder_layers: Transformer encoder layers.
        n_heads: attention heads.
        ff_dims: feed-forward width of the Transformer.
        classifier_layers: linear layers of the point classifier.
        mix_components: Gaussian components for the removed points.
        count_head: ``"poisson"`` or ``"categorical"`` (see the module docstring).
        backbone: the set encoder. ``"transformer"`` (default; permutation-equivariant, quadratic in the set
            size), ``"mamba"`` (bidirectional selective state-space layers over the time-sorted points) or
            ``"local_attention"`` (bidirectional sliding-window attention over the time-sorted points). The
            last two are linear in the set size and use the order of the points, which is by time.
        window: attention window of ``backbone="local_attention"`` (points on each side).
        alphas: optional per-step keep probabilities ``alpha_1..alpha_T`` replacing the cosine
            schedule (``abar`` is their cumulative product).
            The sampler starts from pure noise, so ``prod(alphas)`` should be 0 (the paper requires
            ``abar_T = 0``); otherwise the prior does not match the forward process.
        time_scale: accepted for API compatibility; the model works in native units.

    Randomness comes from the global torch RNG.
    """

    def __init__(
        self,
        *,
        max_time: float,
        n_max: int,
        mean_count: float,
        num_event_types: int = 1,
        steps: int = 100,
        hidden_dims: int = 32,
        encoder_layers: int = 2,
        n_heads: int = 4,
        ff_dims: int = 64,
        classifier_layers: int = 3,
        mix_components: int = 16,
        count_head: str = "poisson",
        backbone: str = "transformer",
        window: int = 16,
        alphas: Optional[Sequence[float]] = None,
        time_scale: float = 1.0,
        seed: Optional[int] = 42,
        terminating: bool = False,
        token_roles: Optional[TokenRoles] = None,
    ):
        self._check_generative_config("PointSetDiffusion", terminating=terminating, num_event_types=num_event_types)
        if not mean_count > 0:
            raise ValueError(f"mean_count must be positive, got {mean_count}.")
        if backbone not in ("transformer", "mamba", "local_attention"):
            raise ValueError(f"backbone must be 'transformer', 'mamba' or 'local_attention', got '{backbone}'.")
        super().__init__(D=1, seed=seed, terminating=False, time_scale=time_scale, token_roles=token_roles)
        self.T, self.n_max = float(max_time), int(n_max)
        if alphas is None:
            alpha_bar = alpha_bar_schedule(steps)
        else:
            alpha_bar = torch.cat([torch.ones(1), torch.cumprod(torch.as_tensor(alphas, dtype=torch.float32), 0)])
        self.steps = len(alpha_bar) - 1
        self.noise_rate = float(mean_count) / self.T
        self.register_buffer("alpha_bar", alpha_bar)

        d = hidden_dims
        self.time_encoder = NyquistFrequencyEmbedding(d, self.T)
        self.step_encoder = nn.Sequential(
            NyquistFrequencyEmbedding(d, self.steps), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)
        )
        self.size_encoder = nn.Sequential(
            NyquistFrequencyEmbedding(d, 2 * self.n_max + 2), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)
        )
        self.empty_token = nn.Parameter(torch.randn(d) * 0.02)
        self.token_proj = nn.Linear(3 * d, d)
        self.backbone = backbone
        if backbone == "transformer":
            layer = nn.TransformerEncoderLayer(
                d, n_heads, ff_dims, dropout=0.0, batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, encoder_layers, enable_nested_tensor=False)
        elif backbone == "mamba":
            self.encoder = MambaBackbone(d, encoder_layers, delta_mode="selective", bidirectional=True)
        else:
            self.encoder = LocalAttentionBackbone(d, encoder_layers, n_heads, window=window, bidirectional=True)
        mods: List[nn.Module] = [nn.Linear(4 * d, d), nn.ReLU()]
        for _ in range(classifier_layers - 2):
            mods += [nn.Linear(d, d), nn.ReLU()]
        mods.append(nn.Linear(d, 1))
        self.classifier = nn.Sequential(*mods)
        self.head = SetHead(d, mix_components, count_head, self.n_max, float(mean_count))

    # ------------------------------------------------------------------ network
    def _embed(self, t: Tensor, x: Points) -> Tuple[Tensor, Tensor]:
        """Returns ``(h, cond)``: per-point features ``(B, L, d)`` and ``cond = [pooled | step | size]`` ``(B, 3d)``."""
        B, L = x.time.shape
        step_emb = self.step_encoder(t.to(self.alpha_bar.dtype))
        size_emb = self.size_encoder(x.mask.sum(-1).to(self.alpha_bar.dtype))
        feat = torch.cat([self.empty_token.expand(B, 1, -1), self.time_encoder(x.time)], dim=1)
        tok = self.token_proj(
            torch.cat([feat, step_emb[:, None].expand(B, L + 1, -1), size_emb[:, None].expand(B, L + 1, -1)], -1)
        )
        valid = torch.cat([torch.ones_like(x.mask[:, :1]), x.mask], dim=1)
        if self.backbone == "transformer":
            h = self.encoder(tok, src_key_padding_mask=~valid)
        else:
            h = self.encoder(tok, valid)
        pooled = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        return h[:, 1:], torch.cat([pooled, step_emb, size_emb], dim=-1)

    def _classify(self, h: Tensor, cond: Tensor) -> Tensor:
        return self.classifier(torch.cat([h, cond[:, None].expand(-1, h.shape[1], -1)], -1)).squeeze(-1)

    # ------------------------------------------------------------------ training
    def _points(self, ts: BatchedMVEventData) -> Points:
        mask = F.pad(ts.event_mask, (0, 1))
        time = F.pad(ts.time_points.to(self.alpha_bar.dtype), (0, 1)) * mask
        if bool((time > self.T * (1 + 1e-6)).any()):
            raise ValueError(f"PointSetDiffusion has the window [0, {self.T:g}]; found events beyond it.")
        return pack(time, mask, self.T)

    def _noise(self, x_0: Points, t: Tensor) -> Tuple[Points, Points]:
        """Returns ``(X_t, X_0 \\ X_t)``; ``t`` is a long ``(B,)`` with values ``0..T``. ``X_t.kept`` flags the data points."""
        kept, removed = thin(x_0, self.alpha_bar[t], self.T)
        noise = hpp(self.noise_rate * (1 - self.alpha_bar[t]), self.T)
        return superpose(kept, noise, self.T), removed

    def _loss_terms(self, x_0: Points, t: Optional[Tensor] = None) -> Tensor:
        if t is None:
            t = torch.randint(1, self.steps + 1, (len(x_0),), device=x_0.time.device)
        x_t, removed = self._noise(x_0, t)
        h, cond = self._embed(t, x_t)
        bce = F.binary_cross_entropy_with_logits(self._classify(h, cond), x_t.kept.float(), reduction="none")
        bce = (bce * x_t.mask).sum(-1)
        nll = -self.head.log_likelihood(removed.time / self.T, removed.mask, self.head.params(cond))
        return (bce + nll) / self.n_max

    def _generative_loss(self, ts: BatchedMVEventData) -> Tensor:
        """Per-sequence ``(BCE over the points of X_t + NLL of X_0 \\ X_t) / n_max`` at a uniform random step, ``(B,)``."""
        return self._loss_terms(self._points(ts))

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def _denoise(self, t: Tensor, x_t: Points) -> Tuple[Tensor, Points]:
        """Draws ``X_0`` given ``X_t``: returns the points of ``X_t`` classified as data ``(B, L)`` and the sampled ``X_0 \\ X_t``."""
        h, cond = self._embed(t, x_t)
        keep = torch.bernoulli(self._classify(h, cond).sigmoid()).bool() & x_t.mask
        u, mask = self.head.sample(self.head.params(cond))
        return keep, pack(u * self.T, mask, self.T)

    @torch.no_grad()
    def _reverse_step(self, t: Tensor, x_t: Points, keep: Tensor, sampled: Points) -> Points:
        """``X_{t-1} ~ q(. | X_0, X_t)`` for ``X_0 = classified + sampled``: Eqs. 8 and 10."""
        classified = pack(x_t.time * keep, keep, self.T)
        rest = x_t.mask & ~keep
        rejected = pack(x_t.time * rest, rest, self.T)
        p_data, p_noise = posterior_keep_probabilities(self.alpha_bar, t)
        new_data, _ = thin(sampled, p_data, self.T)
        old_noise, _ = thin(rejected, p_noise, self.T)
        return superpose(superpose(classified, new_data, self.T), old_noise, self.T)

    @torch.no_grad()
    def _reverse(self, n_samples: int, known: Optional[Points] = None, starts: Optional[Tensor] = None) -> Points:
        """Algorithm 2 (``known=None``) or Algorithm 1 with the known region ``[0, starts)`` (``known`` holds its points).

        Returns the final ``X_0`` as :class:`Points`; with ``known`` the points before ``starts``
        are the history itself and the points from ``starts`` on are the forecast.
        """
        device = self.alpha_bar.device
        x = hpp(torch.full((n_samples,), self.noise_rate, device=device), self.T)
        for step in range(self.steps, 0, -1):
            t = torch.full((n_samples,), step, device=device, dtype=torch.long)
            keep, sampled = self._denoise(t, x)
            x = self._reverse_step(t, x, keep, sampled)
            if known is not None:
                a_prev = self.alpha_bar[step - 1].expand(n_samples)
                noised = superpose(thin(known, a_prev, self.T)[0], hpp(self.noise_rate * (1 - a_prev), self.T), self.T)
                gen = x.mask & (x.time >= starts[:, None])
                old = noised.mask & (noised.time < starts[:, None])
                x = pack(torch.cat([x.time, noised.time], 1), torch.cat([gen, old], 1), self.T)
        return Points(x.time, x.mask, x.tau)

    def _known_points(self, histories: Sequence[Tensor], starts: Tensor) -> Points:
        device = self.alpha_bar.device
        L = max(1, max(len(h) for h in histories))
        time = torch.zeros(len(histories), L, device=device, dtype=self.alpha_bar.dtype)
        mask = torch.zeros(len(histories), L, dtype=torch.bool, device=device)
        for i, h in enumerate(histories):
            h = torch.as_tensor(h, dtype=time.dtype, device=device)
            h = h[h < starts[i]]
            time[i, : len(h)], mask[i, : len(h)] = h, True
        return pack(time, mask, self.T)

    @torch.no_grad()
    def generate(self, n_samples: int, batch_size: Optional[int] = None, rng=None) -> List[Tensor]:
        """Unconditional samples on ``[0, T]`` (Algorithm 2): a list of sorted 1-D time tensors."""
        batch_size = batch_size or n_samples
        out: List[Tensor] = []
        with _seeded(rng):
            for i in range(0, n_samples, batch_size):
                out += self._reverse(min(batch_size, n_samples - i)).to_list()
        return out

    @torch.no_grad()
    def forecast(self, histories: Sequence[Tensor], starts: Union[Tensor, Sequence[float]], rng=None) -> List[Tensor]:
        """Samples the events in ``[s, T]`` given the history events with ``time < s`` (Algorithm 1).

        Args:
            histories: one 1-D tensor of history event times per forecast (native units).
            starts: forecast start ``s`` per history, each in ``[0, T]``.
        Returns a list of sorted 1-D tensors of absolute event times in ``[s, T]``.
        """
        device = self.alpha_bar.device
        starts = torch.as_tensor(starts, dtype=self.alpha_bar.dtype, device=device).reshape(-1)
        if bool(((starts < 0) | (starts > self.T)).any()):
            raise ValueError(f"forecast starts must lie in [0, {self.T:g}].")
        known = self._known_points(histories, starts)
        with _seeded(rng):
            x = self._reverse(len(histories), known, starts)
        return [t[t >= s] for t, s in zip(x.to_list(), starts)]

    def _history_mode(self) -> str:
        return "optional"

    def _draw_events(self, history: Optional[MVEventData], start: Optional[float], rng) -> Tuple[Tensor, float]:
        """Unconditional: a sequence on ``[0, T]``. With history: the events in ``[start, T]`` given the events before ``start``."""
        if history is None:
            return self.generate(1, rng=rng)[0], self.T
        if start > self.T:
            raise ValueError(f"start={start:g} lies beyond the window end {self.T:g}.")
        hist_t = history.time_points.to(self.alpha_bar.device)
        return self.forecast([hist_t], [start], rng=rng)[0], self.T

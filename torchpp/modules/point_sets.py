"""Building blocks of the point-set diffusion models: padded event sets and the noising primitives.

:class:`Points` is a padded batch of event sets on ``[0, T]``; :func:`pack`, :func:`thin`,
:func:`superpose` and :func:`hpp` are the forward-process operations (thinning, superposition with a
homogeneous Poisson process); :func:`cosine_betas` is the noise schedule; :class:`MixtureIntensity`
is the Gaussian-mixture intensity that re-adds thinned events; :func:`_seeded` runs a block under a
fixed global seed. Used by :class:`~torchpp.tpp.add_thin.AddThin` and
:class:`~torchpp.tpp.point_set_diffusion.PointSetDiffusion`.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchpp.modules.time_encoding import NyquistEmbedding


def cosine_betas(steps: int, max_beta: float = 0.999) -> Tensor:
    """Cosine schedule of Nichol & Dhariwal (GLIDE), as discretised by the reference."""

    def alpha_bar(s: float) -> float:
        return math.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2

    return torch.tensor([min(1 - alpha_bar((i + 1) / steps) / alpha_bar(i / steps), max_beta) for i in range(steps)])


class NyquistFrequencyEmbedding(NyquistEmbedding):
    """Sine/cosine features with frequencies from 1/8 to (T/2)/(2 phi) cycles over ``[0, T]``."""

    def __init__(self, dim: int, timesteps: float):
        assert dim % 2 == 0
        super().__init__(dim, max_rate=timesteps, period=timesteps)


class MixtureIntensity(nn.Module):
    """Intensity ``lambda(u) = K sum_k w_k N(u; mu_k, sigma_k)`` on ``u = t / T in [0, 1]``.

    ``K = (sum_k softplus(v_k)) (|x_n| + 1)``, ``w = softplus(v) / sum softplus(v)``,
    ``mu = sigmoid(.)``, ``sigma = exp(-|.|)``; the compensator integrates over ``[0, 1]``.
    """

    def __init__(self, n_components: int, embedding_size: int):
        super().__init__()
        self.n_components = n_components
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size, embedding_size), nn.ReLU(), nn.Linear(embedding_size, 3 * n_components)
        )
        self.rejection_multiple = 2  # grows when too few draws land in [0, 1]; persists like the reference

    def parameters_for(self, event_emb: Tensor, dif_emb: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Returns ``(w, mu, sigma, K)``, each ``(B, H)`` except ``K`` ``(B,)``; ``w`` sums to 1."""
        n_events = mask.sum(-1)
        seq_emb = event_emb.sum(1) / n_events.clamp(min=1)[:, None]
        loc, scale, weight = self.mlp(torch.cat([seq_emb, dif_emb], dim=-1)).split(self.n_components, dim=-1)
        weight = F.softplus(weight)
        K = weight.sum(-1) * (n_events + 1)
        # contiguous() keeps the elementwise kernels, hence the samples, bit-identical to the reference
        return weight / weight.sum(-1, keepdim=True), loc.contiguous().sigmoid(), torch.exp(-scale.abs()), K

    @staticmethod
    def mass(w: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
        """Mixture probability mass on ``[0, 1]``, ``(B,)``."""
        normal = torch.distributions.Normal(mu, sigma)
        return (w * (normal.cdf(torch.ones_like(mu)) - normal.cdf(torch.zeros_like(mu)))).sum(-1)

    def log_likelihood(self, u: Tensor, mask: Tensor, event_emb: Tensor, dif_emb: Tensor, x_n_mask: Tensor) -> Tensor:
        """Poisson-process log-likelihood of the events ``u`` (``(B, L)``, masked) on ``[0, 1]``.

        Weights are clamped at machine epsilon inside the logarithm (as ``Categorical(probs=w)`` does), so
        an underflowed softplus weight gives a zero gradient instead of NaN.
        """
        w, mu, sigma, K = self.parameters_for(event_emb, dif_emb, x_n_mask)
        comp = torch.distributions.Normal(mu[:, None, :], sigma[:, None, :]).log_prob(u[..., None])
        log_density = torch.logsumexp(torch.log(w.clamp(min=torch.finfo(w.dtype).eps))[:, None, :] + comp, dim=-1)
        log_intensity = ((log_density + torch.log(K)[:, None]) * mask).sum(-1)
        return log_intensity - K * self.mass(w, mu, sigma)

    @torch.no_grad()
    def sample(self, event_emb: Tensor, dif_emb: Tensor, x_n_mask: Tensor) -> Tuple[Tensor, Tensor]:
        """Draws events on ``[0, 1]``: a Poisson count, then i.i.d. times from the truncated mixture.

        Rejection sampling with the reference's draw order, so a fixed seed reproduces its samples.
        Returns padded ``(u, mask)``.
        """
        w, mu, sigma, K = self.parameters_for(event_emb, dif_emb, x_n_mask)
        density = torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(probs=w[:, None]),
            torch.distributions.Normal(mu[:, None], sigma[:, None]),
        )
        counts = torch.poisson(K * self.mass(w, mu, sigma)).long()
        max_len = int(counts.max().item())
        cols = torch.arange(max_len, device=counts.device)
        while True:
            u = density.sample(((max_len + 1) * self.rejection_multiple,)).squeeze(-1).T
            inside = (u <= 1) & (u >= 0)
            order = torch.argsort(inside.int(), dim=-1, descending=True, stable=True)
            u = u.gather(1, order)[:, :max_len]
            mask = (cols[None, :] < counts[:, None]) & inside.gather(1, order)[:, :max_len]
            if bool((mask.sum(-1) == counts).all()):
                return u * mask, mask
            self.rejection_multiple += 1


@dataclass
class Points:
    """Padded batch of event sets on ``[0, T]``: sorted, real events first, one padding column."""

    time: Tensor  # (B, L)
    mask: Tensor  # (B, L) bool
    tau: Tensor  # (B, L) inter-event times, 0 at padding
    kept: Optional[Tensor] = None  # (B, L) bool: event survived from x_0 (training targets)

    def __len__(self) -> int:
        return self.time.shape[0]

    def to_list(self) -> List[Tensor]:
        return [t[m] for t, m in zip(self.time, self.mask)]


def pack(time: Tensor, mask: Tensor, T: float, kept: Optional[Tensor] = None) -> Points:
    """Sorts each row, trims padding to at most ``max count + 1`` columns and recomputes ``tau``.

    Column counts follow the reference exactly: they set the shape, hence the random draws, of
    the next thinning.
    """
    time = torch.where(mask, time, torch.full_like(time, 2 * T))
    order = torch.argsort(time, dim=-1)
    mask = mask.gather(1, order)
    time = time.gather(1, order) * mask
    if kept is not None:
        kept = kept.gather(1, order)
    L = int(mask.sum(-1).max().item()) + 1 if mask.numel() else 1
    time, mask = time[:, :L], mask[:, :L]
    if kept is not None:
        kept = kept[:, :L]
    if time.shape[1] == 0:
        return Points(time, mask, time.clone(), kept)
    time_tau = torch.where(mask, time, torch.full_like(time, T))
    tau = torch.diff(time_tau, prepend=torch.zeros_like(time_tau[:, :1]), dim=-1) * mask
    return Points(time, mask, tau, kept)


def thin(x: Points, keep_prob: Tensor, T: float) -> Tuple[Points, Points]:
    """Independent thinning; ``keep_prob`` is per sequence ``(B,)`` or per event ``(B, L)``."""
    if keep_prob.dim() == 1:
        keep_prob = keep_prob[:, None].repeat(1, x.time.shape[1])
    keep = torch.bernoulli(keep_prob).bool()
    keep_mask, rem_mask = x.mask & keep, x.mask & ~keep
    kept = x.kept
    return (
        pack(x.time * keep_mask, keep_mask, T, None if kept is None else kept & keep_mask),
        pack(x.time * rem_mask, rem_mask, T, None if kept is None else kept & rem_mask),
    )


def superpose(a: Points, b: Points, T: float) -> Points:
    """Union of two batches; events of ``a`` are flagged ``kept`` unless ``a`` already carries flags."""
    kept_a = torch.ones_like(a.mask) if a.kept is None else a.kept
    kept = torch.cat([kept_a, torch.zeros_like(b.mask)], dim=-1)
    return pack(torch.cat([a.time, b.time], -1), torch.cat([a.mask, b.mask], -1), T, kept)


def hpp(rate: Tensor, T: float) -> Points:
    """Homogeneous Poisson process on ``[0, T]`` with per-sequence ``rate`` ``(B,)``."""
    counts = torch.poisson(T * rate)
    L = int(counts.max().item()) + 1
    time = torch.rand(rate.shape[0], L, device=rate.device) * T
    mask = torch.arange(L, device=rate.device)[None, :] < counts[:, None]
    return pack(time * mask, mask, T)


@contextlib.contextmanager
def _seeded(rng):
    """Runs the block under a fixed global seed (``int`` or ``torch.Generator``), restoring the RNG after."""
    if rng is None:
        yield
        return
    if isinstance(rng, torch.Generator):
        rng = int(torch.randint(0, 2**62, (1,), generator=rng))
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(int(rng))
        for d in devices:
            torch.cuda.default_generators[d].manual_seed(int(rng))
        yield

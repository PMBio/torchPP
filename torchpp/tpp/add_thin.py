# Adapted from Add-Thin (https://github.com/davecasp/add-thin), Copyright (c) 2023 davecasp, MIT License;
# modified for TorchPP. See THIRD_PARTY_NOTICES.md.
"""Add-Thin: diffusion for unmarked temporal point processes.

Implements Lüdke et al., "Add and Thin: Diffusion for Temporal Point Processes" (NeurIPS 2023),
following the authors' code (github.com/davecasp/add-thin, MIT licence, see THIRD_PARTY_NOTICES.md). The forward process thins the data
with probability ``1 - alpha_bar[n]`` and superposes a homogeneous Poisson process of rate
``1 - alpha_bar[n]``. The reverse step predicts the clean sequence from the noisy one: a classifier
picks the noisy events that belong to it, and a mixture-of-Gaussians intensity re-adds the events
that were thinned away. Sequences live on ``[0, T]``; forecasting maps the window
``[s, s + W]`` onto ``[0, T]`` and conditions on a GRU embedding of the history up to ``s`` (training windows use events with ``t < s``,
sampling keeps events with ``t <= s``).

Times are kept in native units, as in the reference: the HPP rate 1 is per native time unit and
``time_scale`` is accepted for API compatibility but unused. The model is unmarked (``D = 1``)
and belongs to the generative family (:class:`~torchpp.tpp.base_tpp.GenerativeTPP`).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .base_tpp import GenerativeTPP
from ..modules.point_sets import (  # noqa: F401  (also importable from here)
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


class CNNSeqEmb(nn.Module):
    """Residual dilated 1D-CNN with circular padding over the event axis.

    Sequences shorter than ``min_len`` are zero-padded to it before the convolutions.
    """

    dilations = (1, 4, 8, 16, 32, 64)
    min_len = 30

    def __init__(self, layers: int, dim: int, kernel_size: int):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size, padding="same", padding_mode="circular", dilation=self.dilations[i]),
                nn.GroupNorm(8, dim),
            )
            for i in range(layers)
        )
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        B, L, d = x.shape
        if L < self.min_len:
            x = torch.cat([x, x.new_zeros(B, self.min_len - L, d)], dim=1)
        x = x.transpose(1, 2)
        for layer in self.layers:
            x = x + F.relu(layer(x))
        return self.linear(x.transpose(1, 2)[:, :L])


class PointClassifier(nn.Module):
    """MLP predicting, per noisy event, whether it belongs to the clean sequence."""

    def __init__(self, hidden_dims: int, layers: int):
        super().__init__()
        mods: List[nn.Module] = [nn.Linear(3 * hidden_dims, hidden_dims), nn.ReLU()]
        for _ in range(layers - 1):
            mods += [nn.Linear(hidden_dims, hidden_dims), nn.ReLU()]
        mods.append(nn.Linear(hidden_dims, 1))
        self.model = nn.Sequential(*mods)

    def forward(self, dif_emb: Tensor, time_emb: Tensor, event_emb: Tensor) -> Tensor:
        L = time_emb.shape[1]
        x = torch.cat([time_emb, event_emb, dif_emb.unsqueeze(1).expand(-1, L, -1)], dim=-1)
        return self.model(x).squeeze(-1)


class AddThin(GenerativeTPP):
    """Add-Thin diffusion model for unmarked event sequences on ``[0, max_time]``.

    Args:
        max_time: the observation horizon ``T`` of the dataset (native units).
        n_max: longest training sequence; divides the loss, as in the reference.
        steps: number of diffusion steps ``N``.
        hidden_dims: width of every embedding and hidden layer.
        encoder_layer: CNN layers (dilations 1, 4, 8, ...).
        classifier_layer: hidden layers of the point classifier.
        mix_components: Gaussian components of the intensity.
        kernel_size: CNN kernel size.
        forecast_window: ``None`` for unconditional generation; otherwise the forecast window
            ``W`` and the model is conditioned on a GRU history embedding.
        min_history: training/eval windows need more than this many history events (reference: 5).
        min_future: training/eval windows need more than this many future events (reference: 1).
        time_scale: accepted for API compatibility; unused (the model works in native units).

    Randomness comes from the global torch RNG, as in the reference.
    """

    def __init__(
        self,
        *,
        max_time: float,
        n_max: int,
        num_event_types: int = 1,
        steps: int = 100,
        hidden_dims: int = 32,
        encoder_layer: int = 3,
        classifier_layer: int = 1,
        mix_components: int = 8,
        kernel_size: int = 5,
        forecast_window: Optional[float] = None,
        min_history: int = 5,
        min_future: int = 1,
        time_scale: float = 1.0,
        seed: Optional[int] = 42,
        terminating: bool = False,
        token_roles: Optional[TokenRoles] = None,
    ):
        self._check_generative_config("AddThin", terminating=terminating, num_event_types=num_event_types)
        super().__init__(D=1, seed=seed, terminating=False, time_scale=time_scale, token_roles=token_roles)
        self.T = float(max_time)
        self.n_max = int(n_max)
        self.steps = steps
        self.forecast_window = None if forecast_window is None else float(forecast_window)
        self.min_history, self.min_future = min_history, min_future

        beta = cosine_betas(steps)
        alpha = 1 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        self.register_buffer("alpha_bar", alpha_bar)
        # Posterior probabilities, indexed by n - 1 (code step n = paper step n + 1).
        self.register_buffer("alpha_x0_kept", (alpha_bar[:-1] - alpha_bar[1:]) / (1 - alpha_bar[1:]))
        self.register_buffer("alpha_xn_kept", ((alpha - alpha_bar) / (1 - alpha_bar))[1:])
        self.register_buffer("add_remove", (1 - alpha_bar)[:-1] * beta[1:])

        d = hidden_dims
        if self.forecast_window is not None:
            self.history_encoder = nn.GRU(input_size=d, hidden_size=d, batch_first=True)
            self.history_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU())
        self.time_encoder = NyquistFrequencyEmbedding(d // 2, self.T)
        self.diffusion_time_encoder = nn.Sequential(
            NyquistFrequencyEmbedding(d, steps), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)
        )
        self.sequence_encoder = CNNSeqEmb(encoder_layer, d, kernel_size)
        self.classifier = PointClassifier(d, classifier_layer)
        self.mixture = MixtureIntensity(mix_components, 2 * d)

    # ------------------------------------------------------------------ network
    def _embed_times(self, x: Points) -> Tensor:
        B, L = x.time.shape
        return self.time_encoder(torch.stack([x.time, x.tau], dim=-1)).reshape(B, L, -1)

    def _history_embedding(self, history: Points) -> Tensor:
        out = self.history_encoder(self._embed_times(history))[0]
        last = (history.mask.sum(-1).long() - 1).clamp(min=0)
        return out[torch.arange(len(history), device=out.device), last]

    def _embed(self, n: Tensor, x_n: Points, history: Optional[Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        dif_emb = self.diffusion_time_encoder(n.float())
        if history is not None:
            dif_emb = self.history_mlp(torch.cat([history, dif_emb], dim=-1))
        time_emb = self._embed_times(x_n)
        event_emb = self.sequence_encoder(time_emb) * x_n.mask[..., None]
        return dif_emb, time_emb, event_emb

    # ------------------------------------------------------------------ data plumbing
    def _points(self, ts: BatchedMVEventData) -> Points:
        # One trailing padding column, as in the reference collate.
        mask = F.pad(ts.event_mask, (0, 1))
        time = F.pad(ts.time_points.to(self.alpha_bar.dtype), (0, 1)) * mask
        return pack(time, mask, self.T)

    def _windows(self, x: Points, start: Optional[Tensor] = None) -> Tuple[Points, Points, Tensor, Tensor]:
        """Splits into history ``t < s`` and future ``s <= t < s + W`` (rescaled to ``[0, T]``).

        ``s ~ U[W, T - W]`` unless given. Returns ``(history, future, s, valid)`` where history and
        future hold only the ``valid`` rows (enough history and future events).
        """
        W, T = self.forecast_window, self.T
        if start is None:
            start = torch.rand(len(x), device=x.time.device) * (T - 2 * W) + W
        hist = x.mask & (x.time < start[:, None])
        fut = x.mask & (x.time < (start + W)[:, None]) & ~hist
        valid = (fut.sum(-1) > self.min_future) & (hist.sum(-1) > self.min_history)
        history = pack((x.time * hist)[valid], hist[valid], T)
        fut_time = (x.time - start[:, None]) / W * T
        future = pack((fut_time * fut)[valid], fut[valid], T)
        return history, future, start, valid

    # ------------------------------------------------------------------ training
    def _noise(self, x_0: Points, n: Tensor) -> Tuple[Points, Points]:
        """Returns ``(x_n, x_0 \\ x_n)``: thinned data plus HPP events, and the removed data events."""
        kept, removed = thin(x_0, self.alpha_bar[n], self.T)
        return superpose(kept, hpp(1 - self.alpha_bar[n], self.T), self.T), removed

    def _loss_terms(self, x_0: Points, history: Optional[Tensor]) -> Tensor:
        n = torch.randint(0, self.steps, (len(x_0),), device=x_0.time.device)
        x_n, x_0_removed = self._noise(x_0, n)
        dif_emb, time_emb, event_emb = self._embed(n, x_n, history)
        logits = self.classifier(dif_emb, time_emb, event_emb)
        bce = (F.binary_cross_entropy_with_logits(logits, x_n.kept.float(), reduction="none") * x_n.mask).sum(-1)
        log_like = self.mixture.log_likelihood(
            x_0_removed.time / self.T, x_0_removed.mask, event_emb, dif_emb, x_n.mask
        )
        return (bce - log_like) / self.n_max

    def _generative_loss(self, ts: BatchedMVEventData) -> Tensor:
        """Per-sequence ``(BCE - log-likelihood of the removed events) / n_max``, shape ``(B,)``.

        The reference objective is the mean over sequences. The values are scaled by
        ``max(real_counts.sum(), 1) / B`` so that the trainer's reduction, ``loss.sum()`` over the batch's
        event count, equals that mean. In forecast mode each sequence gets a random window; rows
        without enough history or future events contribute 0 (the reference drops them, so the
        scale is ``real_counts.sum()`` over the number of valid rows).
        """
        x = self._points(ts)
        n_events = ts.real_counts.sum().clamp_min(1).to(x.time.dtype)
        if self.forecast_window is None:
            return self._loss_terms(x, None) * (n_events / len(x))
        history, future, _, valid = self._windows(x)
        out = torch.zeros(len(x), device=x.time.device)
        if bool(valid.any()):
            terms = self._loss_terms(future, self._history_embedding(history))
            out = out.masked_scatter(valid, terms * (n_events / valid.sum()))
        return out

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def _predict_x0(self, n: Tensor, x_n: Points, history: Optional[Tensor]) -> Tuple[Points, Points, Points, Points]:
        """Returns ``(x_0, classified, sampled, rejected)``: kept events of ``x_n`` plus re-added ones."""
        dif_emb, time_emb, event_emb = self._embed(n, x_n, history)
        u, mask = self.mixture.sample(event_emb, dif_emb, x_n.mask)
        sampled = pack(u * self.T, mask, self.T)
        logits = self.classifier(dif_emb, time_emb, event_emb)
        classified, rejected = thin(Points(x_n.time, x_n.mask, x_n.tau), logits.sigmoid(), self.T)
        return superpose(classified, sampled, self.T), classified, sampled, rejected

    @torch.no_grad()
    def _posterior_step(self, n: Tensor, x_n: Points, history: Optional[Tensor]) -> Points:
        _, classified, sampled, rejected = self._predict_x0(n, x_n, history)
        c, _ = thin(sampled, self.alpha_x0_kept[n - 1], self.T)
        d = hpp(self.add_remove[n - 1], self.T)
        e, _ = thin(rejected, self.alpha_xn_kept[n - 1], self.T)
        return superpose(superpose(superpose(classified, d, self.T), e, self.T), c, self.T)

    @torch.no_grad()
    def _reverse(self, n_samples: int, history: Optional[Tensor]) -> Points:
        device = self.alpha_bar.device
        x = hpp(torch.ones(n_samples, device=device), self.T)
        for step in range(self.steps - 1, 0, -1):
            x = self._posterior_step(torch.full((n_samples,), step, device=device, dtype=torch.long), x, history)
        x_0, *_ = self._predict_x0(torch.zeros(n_samples, device=device, dtype=torch.long), x, history)
        return Points(x_0.time, x_0.mask, x_0.tau)

    @torch.no_grad()
    def generate(self, n_samples: int, batch_size: Optional[int] = None, rng=None) -> List[Tensor]:
        """Unconditional samples on ``[0, T]``, a list of sorted 1-D time tensors."""
        if self.forecast_window is not None:
            raise RuntimeError("A forecasting AddThin needs a history; use forecast().")
        batch_size = batch_size or max(n_samples, 1)
        out: List[Tensor] = []
        with _seeded(rng):
            for i in range(0, n_samples, batch_size):
                out += self._reverse(min(batch_size, n_samples - i), None).to_list()
        return out

    @torch.no_grad()
    def forecast(self, histories: Sequence[Tensor], starts: Union[Tensor, Sequence[float]], rng=None) -> List[Tensor]:
        """Samples the events in ``[s, s + W]`` given the history events up to each start ``s``.

        Args:
            histories: one 1-D tensor of history event times per forecast (events at or before its start).
            starts: forecast start ``s`` per history.
        Returns a list of 1-D tensors of absolute event times.
        """
        if self.forecast_window is None:
            raise RuntimeError("This AddThin was built without forecast_window.")
        device = self.alpha_bar.device
        starts = torch.as_tensor(starts, dtype=self.alpha_bar.dtype, device=device).reshape(-1)
        if len(histories) == 0:
            return []
        L = max(1, max(len(h) for h in histories))
        time = torch.zeros(len(histories), L, device=device)
        mask = torch.zeros(len(histories), L, dtype=torch.bool, device=device)
        for i, h in enumerate(histories):
            h = torch.as_tensor(h, dtype=time.dtype, device=device)
            time[i, : len(h)], mask[i, : len(h)] = h, True
        with _seeded(rng):
            x = self._reverse(len(histories), self._history_embedding(pack(time, mask, self.T)))
        W = self.forecast_window
        return [t / self.T * W + s for t, s in zip(x.to_list(), starts)]

    def _history_mode(self) -> str:
        return "none" if self.forecast_window is None else "required"

    def _draw_events(self, history: Optional[MVEventData], start: Optional[float], rng) -> Tuple[Tensor, float]:
        """Unconditional: a sequence on ``[0, T]``. Forecasting: the window ``[start, start + W]`` given
        the events of ``history`` up to ``start``."""
        # The rejection sampler grows this count when draws miss [0, 1] and keeps it; resetting it makes
        # a seeded draw independent of the earlier ones. It changes the shape of the draws, not their law.
        self.mixture.rejection_multiple = 2
        if self.forecast_window is None:
            return self.generate(1, rng=rng)[0], self.T
        hist_t = history.time_points.to(self.alpha_bar.device)
        hist_t = hist_t[hist_t <= start]
        if hist_t.numel() == 0:
            raise ValueError("A forecasting AddThin needs at least one history event up to the start.")
        return self.forecast([hist_t], [start], rng=rng)[0], start + self.forecast_window

"""Diffusion TPP: non-autoregressive diffusion over the embeddings of the next ``K`` events (HoTPP's diffusion).

Adapted from the HoTPP benchmark (https://github.com/ivan-chai/hotpp-benchmark, Apache License 2.0;
``hotpp/losses/diffusion.py``, ``hotpp/losses/next_k.py``, ``hotpp/nn/denoiser/gru_denoiser.py`` and the method
config ``experiments/methods/diffusion_gru.yaml``, commit a3431c76088924182464d5531d1be1bc6b524098) and from
Zhou et al., "Non-autoregressive diffusion-based temporal point processes for continuous-time long-term event
prediction" (Expert Systems with Applications, 2025), the paper that config cites. The Apache-2.0 LICENSE of
that repository carries no copyright line; credit goes to Ivan Karpukhin and the HoTPP contributors. See
``THIRD_PARTY_NOTICES.md``. The code is a PyTorch re-implementation of the loss definitions, not a copy of the
Lightning modules.

The model is a marked generative TPP (:class:`~torchpp.tpp.base_tpp.GenerativeTPP`) next to
:class:`~torchpp.tpp.ufm_tpp.UFMTPP` and shares its constructor conventions (``num_event_types``,
``n_forecast``, ``iet_scale``, ``seed``): it generates a fixed number ``K = n_forecast`` of next events jointly
given the history, and has no intensity, density or likelihood. UFM-TPP is the same kind of model with an
independence assumption: its denoiser sees one future event at a time, this one denoises the ``K`` embeddings
together with a bidirectional GRU.

A GRU reads the history over ``(log1p(gap), type embedding)``, where ``gap`` is the inter-event time divided by
``iet_scale`` (0 for the first event of a sequence). The state after event ``i`` conditions a denoiser that turns
Gaussian noise into the embeddings of events ``i+1 .. i+K``; a linear decoder maps each embedding to a gap and type
logits. The event embedding is ``[log1p(gap), type embedding]`` (width ``1 + hidden_size``) and is shared with the
history GRU, as HoTPP shares the sequence-encoder embedder.

Forward process with ``alpha_s = alpha`` for ``s = 1 .. N`` (``N = generation_steps``), ``alpha_0 = 1`` and
``abar_s = prod_{u<=s} alpha_u``: ``x_s = sqrt(abar_s) x_0 + sqrt(1 - abar_s) eps``. Reverse step ``s -> s-1`` with the
denoiser output ``r``: mean ``sqrt(abar_s) (1 - abar_{s-1}) / (1 - abar_s) x_s + sqrt(abar_{s-1}) (1 - alpha_s) /
(1 - abar_s) r`` and variance ``(1 - alpha_s)(1 - abar_{s-1}) / (1 - abar_s)``; at ``s = 1`` the output is exactly
``r``.

Loss (every position with ``K`` later events, one denoising step ``s ~ U{1..N}`` per window, one window of the batch
forced to ``s = 1``): ``diffusion`` = mean squared error between ``r`` and the clean embeddings (the embeddings are
detached for ``s > detach_embeddings_from_step``), ``decoder_timestamps`` = mean absolute error of the decoded gap in
units of ``iet_scale``, ``decoder_labels`` = cross-entropy, and ``embedder_regularizer`` = ``abar_N *
mean(x_0^2)``. The terms are weighted by scaling their gradients, so the loss of a window is their plain sum.
:meth:`DiffusionTPP.loss` returns the sum over the windows of each sequence; ``loss(ts).sum()`` divided by the
number of windows is HoTPP's batch loss. The trainer minimises ``loss(ts).sum()`` divided by the number of events
(``real_counts``), which is HoTPP's batch loss times ``n_windows / n_events``: about ``(n - K) / n`` of HoTPP's scale
for sequences of ``n`` events, which matters when a learning rate is carried over from HoTPP configs. Sampling runs the reverse process, decodes the gaps (clipped at 0) and takes
the arg-max type of every event, so the times are non-decreasing.

Remaining deviations from HoTPP: the embedder is ``log1p`` of the gap plus a type embedding (no batch norm on the
numeric part, and its full width is used as the embedding size, while HoTPP's ``Embedder.output_size`` as read counts
the categorical widths only); the decoder is a linear layer on the denoiser output (HoTPP's ``Head`` with
``hidden_dims: []``) and decodes straight to ``(gap, type logits)`` instead of routing through ``NextItemLoss``; the
gap loss is a plain MAE (no ``smoothing``); no ``loss_step`` and the first window event uses the zero gap; the
bidirectional GRU denoiser takes ``hidden_size`` as its size, and the conditioning state initialises its hidden state
as in HoTPP's ``GRUDenoiser``. Defaults follow ``diffusion_gru.yaml``. Not in HoTPP: gaps are standardised by
``iet_scale``, and the draws of a forecast come from the generator seeded by ``rng`` (the global generator for
``None``).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ._fixed_count import FixedCountTPP
from ..utils.event_data import BatchedMVEventData, TokenRoles

__all__ = ["DiffusionTPP"]


class _ScaleGradient(torch.autograd.Function):
    """Identity in the forward pass; the gradient is multiplied by ``weight`` (HoTPP's ``ScaleGradient``)."""

    @staticmethod
    def forward(ctx, src, weight):
        ctx.weight = weight
        return src.view_as(src)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.weight, None


class DiffusionTPP(FixedCountTPP):
    """Diffusion TPP: jointly generates the next ``n_forecast`` events from a history (HoTPP's diffusion, GRU denoiser).

    Args:
        num_event_types: Number of event types ``D``.
        n_forecast: Number of future events ``K`` generated per draw and used as the training target.
        hidden_size: GRU, embedding and denoiser width.
        num_layers: Layers of the history GRU and the denoiser GRU.
        generation_steps: Number of denoising steps ``N``.
        alpha: ``1 -`` the corruption noise level of each step, in ``(0, 1)``.
        detach_embeddings_from_step: The reconstruction target is detached for steps above this value; ``None``
            never detaches.
        detach_decoder: Do not propagate the decoder loss into the denoiser and embeddings.
        diffusion_loss_weight: Gradient weight of the denoising term.
        decoder_loss_weight: Gradient weight of the gap and type terms.
        embedder_regularizer: Gradient weight of the embedder regulariser.
        clamp_from_step: From this step on (inclusive, counted down) the type part of the reconstruction is
            snapped to the nearest type embedding; ``None`` disables it.
        max_time_delta: Gaps are clipped at this value in the loss, native units; ``None`` for no clipping.
        categorical_noise: Std of Gaussian noise added to type embeddings while training.
        prediction: ``"sample"`` starts from Gaussian noise and adds the reverse-step noise; ``"mode"`` starts from
            zeros and is deterministic.
        iet_scale: Native-unit scale of the inter-event times (the training mean); the networks see ``gap / iet_scale``.
        min_context: Smallest number of events before a training window.
        time_scale: Accepted for API compatibility; unused (the model works in native units).
        seed: Seed of the weight initialisation.
        terminating: Must be False.
        token_roles: As for :class:`~torchpp.tpp.base_tpp.GenerativeTPP`.
    """

    _first_gap_from_origin = False

    def __init__(
        self,
        *,
        num_event_types: int,
        n_forecast: int = 20,
        hidden_size: int = 32,
        num_layers: int = 1,
        generation_steps: int = 15,
        alpha: float = 0.5,
        detach_embeddings_from_step: Optional[int] = 1,
        detach_decoder: bool = False,
        diffusion_loss_weight: float = 1.0,
        decoder_loss_weight: float = 1.0,
        embedder_regularizer: float = 1.0,
        clamp_from_step: Optional[int] = None,
        max_time_delta: Optional[float] = None,
        categorical_noise: float = 0.1,
        prediction: str = "sample",
        iet_scale: float = 1.0,
        min_context: int = 1,
        time_scale: float = 1.0,
        seed: Optional[int] = 42,
        terminating: bool = False,
        token_roles: Optional[TokenRoles] = None,
    ):
        if hidden_size < 1 or num_layers < 1:
            raise ValueError("hidden_size and num_layers must be at least 1.")
        if generation_steps < 1 or not 0 < alpha < 1:
            raise ValueError("generation_steps must be >= 1 and alpha in (0, 1).")
        if prediction not in ("sample", "mode"):
            raise ValueError("prediction must be 'sample' or 'mode'.")
        super().__init__(
            "DiffusionTPP", num_event_types=num_event_types, n_forecast=n_forecast, iet_scale=iet_scale,
            min_context=min_context, time_scale=time_scale, seed=seed, terminating=terminating, token_roles=token_roles,
        )
        self.hidden_size, self.num_layers = int(hidden_size), int(num_layers)
        self.generation_steps, self.prediction = int(generation_steps), prediction
        self.detach_embeddings_from_step, self.detach_decoder = detach_embeddings_from_step, bool(detach_decoder)
        self.w_diffusion, self.w_decoder = float(diffusion_loss_weight), float(decoder_loss_weight)
        self.w_regularizer = float(embedder_regularizer)
        self.clamp_from_step = clamp_from_step
        self.max_time_delta = None if max_time_delta is None else float(max_time_delta)
        self.categorical_noise = float(categorical_noise)
        self.dim = 1 + self.hidden_size
        a = torch.full((1 + self.generation_steps,), float(alpha))
        if not 0 < float(a[1]) < 1:
            raise ValueError(f"alpha={alpha} is not in (0, 1) at the precision of the schedule buffer.")
        a[0] = 1.0
        self.register_buffer("alpha", a)
        self.register_buffer("alpha_prods", a.cumprod(0))
        self.emb = nn.Embedding(num_event_types, self.hidden_size)
        self.rnn = nn.GRU(self.dim, self.hidden_size, num_layers=self.num_layers, batch_first=True)
        self.step_emb = nn.Embedding(self.generation_steps + 1, self.dim)
        self.denoiser_rnn = nn.GRU(
            self.dim, self.hidden_size, num_layers=self.num_layers, batch_first=True, bidirectional=True
        )
        self.denoiser_out = nn.Linear(self.hidden_size, self.dim)
        self.decoder = nn.Linear(self.dim, 1 + num_event_types)

    # ------------------------------------------------------------------ network
    def _embed(self, gaps: Tensor, types: Tensor) -> Tensor:
        """Event embedding ``(..., 1 + hidden_size)``: ``log1p(gap)`` and the type embedding (noised in training)."""
        e = self.emb(types)
        if self.training and self.categorical_noise > 0:
            e = e + torch.randn_like(e) * self.categorical_noise
        return torch.cat([torch.log1p(gaps)[..., None], e], dim=-1)

    def _encode(self, gaps: Tensor, types: Tensor) -> Tensor:
        """Hidden state after every event, ``(B, L, hidden_size)``; causal, so right padding does not leak."""
        return self.rnn(self._embed(gaps, types))[0]

    def _denoise(self, x: Tensor, cond: Tensor, steps: Tensor) -> Tensor:
        """Denoiser output ``(B, K, dim)`` for noisy embeddings ``x`` ``(B, K, dim)``, state ``cond``
        ``(B, hidden_size)`` and per-row steps ``(B,)``."""
        layers = 2 * self.rnn.num_layers
        h0 = cond[None].expand(layers, *cond.shape).contiguous()
        out = self.denoiser_rnn(x + self.step_emb(steps)[:, None, :], h0)[0]
        out = out.reshape(*out.shape[:2], 2, self.hidden_size).sum(2)
        return self.denoiser_out(out)

    def _clamp(self, x: Tensor) -> Tensor:
        """Snap the type part of ``x`` to the nearest type embedding; the time part is kept."""
        centroids = self.emb.weight[None].expand(x.shape[0], -1, -1)
        idx = torch.cdist(x[..., 1:], centroids).argmin(-1)
        return torch.cat([x[..., :1], self.emb(idx)], dim=-1)

    def _corrupt(self, x0: Tensor, steps: Tensor, noise: Tensor) -> Tensor:
        ab = self.alpha_prods[steps][:, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def _reverse_step(self, x: Tensor, cond: Tensor, step: int, noise: Optional[Tensor] = None) -> Tensor:
        """One step ``step -> step - 1`` (``step >= 1``); ``noise`` ``(B, K, dim)`` is drawn when sampling."""
        steps = torch.full((x.shape[0],), step, dtype=torch.long, device=x.device)
        r = self._denoise(x, cond, steps)
        if self.clamp_from_step is not None and step <= self.clamp_from_step:
            r = self._clamp(r)
        ab, ab_prev, a = self.alpha_prods[step], self.alpha_prods[step - 1], self.alpha[step]
        den = 1 - ab
        out = ab.sqrt() * (1 - ab_prev) / den * x + ab_prev.sqrt() * (1 - a) / den * r
        if self.prediction == "sample":
            noise = torch.randn_like(x) if noise is None else noise
            out = out + noise * ((1 - a) * (1 - ab_prev) / den).sqrt()
        return out

    # ------------------------------------------------------------------ training
    def _window_losses(
        self, cond: Tensor, gaps: Tensor, y: Tensor, steps: Optional[Tensor] = None, noise: Optional[Tensor] = None
    ):
        """Loss terms of ``V`` windows, each ``(V,)`` (a mean over the window's events and widths).

        Args:
            cond: History states ``(V, hidden_size)``.
            gaps, y: Standardised gaps and types ``(V, K + 1)`` of the events ``i .. i + K`` of each window; the
                first column is not predicted and its gap is unused.
            steps: Denoising steps ``(V,)``, drawn when omitted (one window forced to step 1).
            noise: ``(V, K, dim)``, drawn when omitted.

        Returns:
            Dict of the unweighted terms ``diffusion``, ``decoder_timestamps``, ``decoder_labels`` and
            ``embedder_regularizer``, with the gradient weights applied to the backward pass.
        """
        V = cond.shape[0]
        if self.max_time_delta is not None:
            gaps = gaps.clamp(max=self.max_time_delta / self.iet_scale)
        x0 = self._embed(gaps, y)[:, 1:]  # (V, K, dim)
        if steps is None:
            steps = torch.randint(1, self.generation_steps + 1, (V,), device=cond.device)
            steps[int(torch.randint(V, (1,)))] = 1  # at least one window at step 1
        if noise is None:
            noise = torch.randn_like(x0)
        r = self._denoise(self._corrupt(x0, steps, noise), cond, steps)
        if self.detach_embeddings_from_step is None:
            target = x0
        else:
            target = torch.where(steps[:, None, None] > self.detach_embeddings_from_step, x0.detach(), x0)
        dec = self.decoder(r.detach() if self.detach_decoder else r)  # (V, K, 1 + D)
        gap = (dec[..., 0] - gaps[:, 1:]).abs().mean(-1)
        ce = F.cross_entropy(dec[..., 1:].reshape(-1, self.D), y[:, 1:].reshape(-1), reduction="none").reshape(V, -1).mean(-1)
        reg = self.alpha_prods[self.generation_steps] * x0.square().mean((-1, -2))
        return {
            "diffusion": _ScaleGradient.apply((r - target).square().mean((-1, -2)), self.w_diffusion),
            "decoder_timestamps": _ScaleGradient.apply(gap, self.w_decoder),
            "decoder_labels": _ScaleGradient.apply(ce, self.w_decoder),
            "embedder_regularizer": _ScaleGradient.apply(reg, self.w_regularizer),
        }

    def _generative_loss(self, ts: BatchedMVEventData) -> Tensor:
        """Per-sequence sum of the window losses, ``(B,)``; sequences without a window contribute 0."""
        K = self.n_forecast
        dev = self.time_scale.device
        times = ts.time_points.to(dev, torch.float64)
        types = ts.event_types.to(dev).clamp_min(0)
        n = ts.real_counts.to(dev)
        B, L = times.shape
        gaps = self._gaps(times)
        h = self._encode(gaps, types)  # (B, L, hidden_size)
        pos = torch.arange(L, device=dev)[None]
        valid = (pos + K < n[:, None]) & (pos >= self.min_context - 1)  # (B, L): all K later events exist
        if not bool(valid.any()):
            return h.sum(dim=(1, 2)) * 0
        idx = (torch.arange(L, device=dev)[:, None] + torch.arange(K + 1, device=dev)[None, :]).clamp(max=L - 1)
        terms = self._window_losses(h[valid], gaps[:, idx][valid], types[:, idx][valid])
        rows = torch.arange(B, device=dev)[:, None].expand(B, L)[valid]
        return torch.zeros(B, device=dev, dtype=h.dtype).index_add(0, rows, sum(terms.values()))

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def _sample_gaps(self, gaps, types, c, num_samples, n, gen) -> Tuple[Tensor, Tensor]:
        was = self.training
        self.eval()
        try:
            h = self._encode(gaps, types)
            cond = h[torch.arange(len(c), device=h.device), c.clamp(max=h.shape[1]) - 1]
            cond = cond.repeat_interleave(num_samples, 0)
            shape = (cond.shape[0], n, self.dim)
            if self.prediction == "sample":
                x = torch.randn(shape, device=cond.device, dtype=cond.dtype, generator=gen)
            else:
                x = torch.zeros(shape, device=cond.device, dtype=cond.dtype)
            for step in range(self.generation_steps, 0, -1):
                noise = None
                if self.prediction == "sample":
                    noise = torch.randn(shape, device=cond.device, dtype=cond.dtype, generator=gen)
                x = self._reverse_step(x, cond, step, noise)
            dec = self.decoder(x)
        finally:
            self.train(was)
        return dec[..., 0].clamp(min=0), dec[..., 1:].argmax(-1)

    def _check_forecast_length(self, n: int) -> None:
        if n != self.n_forecast:
            raise ValueError(f"DiffusionTPP generates n_forecast={self.n_forecast} events per draw, got n={n}.")

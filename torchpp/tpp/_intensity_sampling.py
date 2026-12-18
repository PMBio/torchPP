"""Private mixin of :class:`~torchpp.tpp.base_tpp.IntensityBasedTPP`: sampling."""

import warnings
from typing import List, Optional, Tuple

import torch

from ..utils.event_data import MVEventData, BatchedMVEventData
from ..utils.math import right_limit
from .base_tpp import SamplingConfig, _THINNING_SCAN_CHUNK, _THINNING_MAX_WINDOWS
from ._grid_mixin import _IntensityGridMixin


_THINNING_WINDOW_MASS_FACTOR = 2.0  # largest expected-point count of the bound in a window, in units of ``events``
_THINNING_MAX_HALVINGS = 200  # window halvings per bound computation


class _IntensitySamplingMixin:
    """Samplers of an intensity-based model: inverse-CDF inversion and Ogata thinning.

    Private methods only; ``AutoregressiveTPP.sample`` runs :meth:`_sample_scaled`. A model overrides
    ``_sample_inversion`` / ``_sample_thinning`` (or ``_inverse_marginal_cumulative_intensity``) for a closed-form sampler.

    Ogata thinning draws each next event by proposing candidate times from a dominating homogeneous process of rate
    ``lam_bar >= sum_d lambda_d`` over a forward window and accepting a candidate with probability
    ``lambda_sum / lam_bar``; a rejected candidate advances the search. Like ``sample`` it works on a single
    sequence (batch of one). The sup-scan window and point count are the ``SamplingConfig`` fields
    ``thinning_sup_points``, ``thinning_window_events`` and ``thinning_global_window_events``."""

    def _resolve_inversion_method(self, cfg: SamplingConfig) -> str:
        """Resolve ``SamplingConfig.inversion_method`` to a concrete path.

        ``"auto"``: ``grid`` for a
        numerical CI, else ``closed_form`` when the model overrides
        :meth:`_inverse_marginal_cumulative_intensity`, else ``newton``.
        """
        if cfg.inversion_method != "auto":
            return cfg.inversion_method
        if self.ci_config.mode != "closed_form":
            return "grid"
        overridden = type(self)._inverse_marginal_cumulative_intensity is not _IntensityGridMixin._inverse_marginal_cumulative_intensity
        return "closed_form" if overridden else "newton"

    def _grid_inversion_density(self, cfg: SamplingConfig) -> float:
        """Points/unit-time for the grid inverter (default ``ci_config.n_points / 0.1``)."""
        if cfg.grid_density is not None:
            return float(cfg.grid_density)
        return float(self.ci_config.n_points) / 0.1

    def _sample_scaled(
        self,
        ts: MVEventData,
        num_steps: int,
        rng: Optional[torch.Generator | int],
        cfg: SamplingConfig,
        t_max: Optional[float],
    ) -> Tuple[MVEventData, List[torch.Tensor], List[torch.Tensor]]:
        """Run the sampler :attr:`SamplingConfig.mode` selects: Ogata thinning or inverse-CDF inversion."""
        if cfg.mode == "thinning":
            return self._sample_thinning(ts, num_steps=num_steps, rng=rng, cfg=cfg, t_max=t_max)
        return self._sample_inversion(ts, num_steps=num_steps, rng=rng, cfg=cfg, t_max=t_max)

    def _sample_inversion(
        self,
        ts: MVEventData,
        num_steps: int,
        rng: Optional[torch.Generator | int],
        cfg: SamplingConfig,
        t_max: Optional[float] = None,
    ) -> Tuple[MVEventData, List[float], List[torch.Tensor]]:
        """Inverse-CDF sampling loop (the ``inversion`` mode of :meth:`sample`); ``t_max`` in scaled units."""
        return self._rollout(
            ts, num_steps, rng, lambda _ts, batched, rng_: self._invert_next_event(batched, rng_, cfg, t_max)
        )

    def _invert_next_event(
        self,
        batched: BatchedMVEventData,
        rng: Optional[torch.Generator],
        cfg: SamplingConfig,
        t_max: Optional[float],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Draw one event by inverting the next-event CDF; ``None`` when no further event occurs or it lies past ``t_max``.

        Random draws, in order: the uniform of the time inversion, the jitter when the inversion
        lands before the forecast origin, then the type (:meth:`_draw_thinning_type`); a draw past
        ``t_max`` returns before the type draw.
        """
        device = batched.time_points.device
        u = torch.rand(size=(), generator=rng, device=device)

        # CI is tracked in absolute time to simplify the likelihood integral.
        # We search for delta such that:
        # CDF(delta) = 1 - exp(- (CI(t_last + delta) - CI(t_last)) ) = u
        # CI(t_last + delta) - CI(t_last) = -log(1-u)
        # Invert CDF to get new event time. The offset with t_last is handled in the inversion implementation.
        t_star = self._inverse_CDF(u.unsqueeze(0), batched)  # (1,)
        if not bool(torch.isfinite(t_star).all()):
            return None  # the draw falls in the mass at infinity: no further event occurs

        # Ensure the sampled time is after the forecast origin (important for terminating
        # processes where _inverse_CDF may not properly account for reduced marginal intensity).
        # The jitter (``cfg.inversion_jitter``) is a fallback; thinning handles the
        # reduced terminating-mode marginal exactly.
        origin = self._forecast_origin(batched)
        if t_star.item() < origin.item():
            t_star = origin + torch.rand(size=(), generator=rng, device=device) * cfg.inversion_jitter
        if t_max is not None and t_star.item() > t_max:
            return None  # next event lies beyond the time limit

        # Only predictable types can be drawn: context types are read-only.
        lam_vec = self._zero_context_cols(self._intensity_scaled(t_star, batched)[0])  # (D,) scaled
        type_idx, dist = self._draw_thinning_type(lam_vec, batched, rng, device, cfg)
        if type_idx is None:
            return None
        return t_star, type_idx, dist

    def _sample_thinning(
        self,
        ts: MVEventData,
        num_steps: int,
        rng: Optional[torch.Generator | int],
        cfg: SamplingConfig,
        t_max: Optional[float] = None,
    ) -> Tuple[MVEventData, List[torch.Tensor], List[torch.Tensor]]:
        """Draw up to ``num_steps`` events by Ogata thinning, stopping past ``t_max`` (scaled units).

        rng handling mirrors the inversion path: an ``int`` seeds a device
        ``Generator`` (deterministic), ``None`` falls through to the global RNG.
        """

        def draw(_ts, batched, rng_):
            drawn = self._thin_next_event(batched, rng_, cfg, batched.time_points.device)
            if drawn is None:
                return None  # no acceptance within max_attempts (or no remaining type)
            if t_max is not None and drawn[0].item() > t_max:
                return None  # next event lies beyond the time limit
            return drawn

        return self._rollout(ts, num_steps, rng, draw)

    def _intensity_breakpoints(self, batched: BatchedMVEventData, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        """Times in ``(lo, hi]`` where a piecewise-linear baseline or kernel changes slope.  ``(K,)``.

        Collected from the ``baseline`` / ``kernel`` modules' :meth:`breakpoints` (absolute knots
        for a baseline; lag knots placed after every real event for a kernel), each with its
        right limit.  Between these times the intensity of such a model is linear (or constant)
        in ``t``, so a scan over them and the window edges finds its supremum.
        """
        dtype = lo.dtype
        found = []
        baseline = getattr(self, "baseline", None)
        if baseline is not None and baseline.breakpoints() is not None:
            found.append(baseline.breakpoints().to(dtype).flatten())
        kernel = getattr(self, "kernel", None)
        if kernel is not None and kernel.breakpoints() is not None:
            events = batched.time_points[0][batched.event_mask[0]].to(dtype)  # (N,) real events
            found.append((events.unsqueeze(1) + kernel.breakpoints().to(dtype).unsqueeze(0)).flatten())
        if not found:
            return torch.empty(0, dtype=dtype, device=lo.device)
        pts = torch.cat(found)
        pts = pts[(pts > lo) & (pts <= hi)]
        pts = torch.cat([pts, right_limit(pts, self._time_compare_dtype(batched))])
        return torch.unique(pts[pts <= hi])

    def _thinning_upper_bound(
        self, batched: BatchedMVEventData, t: torch.Tensor, cfg: SamplingConfig
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dominating rate λ̄ and the window ``[t, t+W]`` it bounds.

        Scans the predictable Σ_d λ_d over the window via the multi-query ``intensity``
        primitive (which also applies termination masking) and returns ``max ×
        upper_bound_slack``.  The scan points are the right limit ``t⁺`` (an event at ``t``
        jumps there), a grid clustered near ``t``, the window end, and the knots of
        piecewise-linear baselines and kernels (:meth:`_intensity_breakpoints`): for the
        spline and piecewise models the scan therefore contains the exact supremum.  For
        other models it is a grid estimate; a violation detected at a candidate raises the
        bound (see :meth:`_thin_next_event`).  ``W`` scales with the local rate so a handful
        of expected events span it (``global_sup`` uses a wider window).
        """
        t_rl = right_limit(t, self._time_compare_dtype(batched))
        lam_here = self._predictable_sum(self._intensity_scaled(t_rl, batched)).clamp(min=cfg.degenerate_floor)  # (1,)
        events = (
            cfg.thinning_global_window_events if cfg.upper_bound == "global_sup" else cfg.thinning_window_events
        )
        W = events / lam_here  # (1,)
        # Square the spacing so points concentrate near t (the sup of a decaying
        # post-event intensity sits just after t) while still covering the window.
        frac = torch.linspace(0.0, 1.0, cfg.thinning_sup_points, device=t.device, dtype=t.dtype) ** 2  # (P,)

        def scan(width: torch.Tensor) -> torch.Tensor:
            query = torch.cat([t_rl + width * frac, self._intensity_breakpoints(batched, t_rl, t + width)])
            sup = torch.zeros((), dtype=torch.float64, device=t.device)
            for chunk in query.split(_THINNING_SCAN_CHUNK):
                lam = self._predictable_sum(self._intensity_scaled(chunk.unsqueeze(0), batched)).max()
                sup = torch.maximum(sup, lam.to(torch.float64))
            return sup

        # A rate that grows after ``t`` makes the sup over the window far exceed the local rate,
        # so proposals pack too densely to be accepted.  Halve the window until it holds about
        # ``events`` expected points of the bound (a constant rate gives exactly ``events``).
        sup = scan(W)
        for _ in range(_THINNING_MAX_HALVINGS):
            if (sup * W <= _THINNING_WINDOW_MASS_FACTOR * events).item():
                break
            W = W / 2.0
            sup = scan(W)
        return sup * cfg.upper_bound_slack, t + W

    def _thin_next_event(
        self,
        batched: BatchedMVEventData,
        rng: Optional[torch.Generator],
        cfg: SamplingConfig,
        device: torch.device,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Propose/accept one event after the forecast origin.

        Returns ``(t_star (1,), type_idx (1,), dist (D,))``, or ``None`` if no type remains or
        no candidate is accepted within ``max_attempts`` proposals (with a warning).  Moving to
        the next window does not count as an attempt.

        The draw is exact when the bound dominates the intensity.  A candidate whose intensity
        exceeds the bound ``λ̄`` shows that it does not: the bound is raised to
        ``max(2λ̄, slack · λ(candidate))`` and the current window is proposed again from its
        start with fresh randomness, so no proposal made under the violated bound is kept.  A
        violation between the scanned points that no candidate probes goes undetected.  The first
        violation of a draw is reported with a warning, since the bound then did not dominate.
        """
        t = self._forecast_origin(batched).to(torch.float64)  # (1,) current search position
        lam_bar, window_end = self._thinning_upper_bound(batched, t, cfg)
        win_start = t
        attempts, windows, violated = 0, 0, False

        def next_window():
            nonlocal t, win_start, lam_bar, window_end, windows
            t = win_start = window_end
            lam_bar, window_end = self._thinning_upper_bound(batched, t, cfg)
            windows += 1

        while attempts < cfg.max_attempts and windows < _THINNING_MAX_WINDOWS:
            if lam_bar.item() <= cfg.degenerate_floor:
                next_window()  # intensity ~0 across the window
                continue
            u1 = torch.rand(size=(), generator=rng, device=device)
            t_cand = t - torch.log(u1) / lam_bar  # Δ ~ Exp(λ̄); (1,)
            if (t_cand > window_end).item():
                next_window()  # left the window where λ̄ dominates
                continue

            attempts += 1
            lam_vec = self._zero_context_cols(self._intensity_scaled(t_cand, batched)[0])  # (D,) predictable
            lam_sum = lam_vec.sum()
            if (lam_sum > lam_bar).item():
                if not violated:
                    violated = True
                    warnings.warn(
                        "Thinning bound exceeded by the intensity; the bound was raised, but the draw is exact "
                        "only if the bound dominates the intensity (raise SamplingConfig.upper_bound_slack or "
                        "thinning_sup_points).",
                        stacklevel=4,
                    )
                lam_bar = torch.maximum(2.0 * lam_bar, lam_sum.to(torch.float64) * cfg.upper_bound_slack)
                t = win_start  # the bound did not dominate: propose the window again
                continue
            u2 = torch.rand(size=(), generator=rng, device=device)
            if (u2 * lam_bar <= lam_sum).item():  # accept w.p. λ_sum/λ̄
                type_idx, dist = self._draw_thinning_type(lam_vec, batched, rng, device, cfg)
                if type_idx is None:
                    return None
                return t_cand, type_idx, dist
            t = t_cand  # reject: the stream continues after this point
        warnings.warn(
            f"Thinning stopped without an event after {attempts} proposals and {windows} windows "
            "(SamplingConfig.max_attempts); the sampled sequence ends early.",
            stacklevel=4,
        )
        return None

    def _draw_thinning_type(
        self,
        lam_vec: torch.Tensor,
        batched: BatchedMVEventData,
        rng: Optional[torch.Generator],
        device: torch.device,
        cfg: SamplingConfig,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Draw the accepted event's type from λ/λ_sum.

        Shared by both samplers.  ``lam_vec`` has the context types zeroed.  When
        λ_sum ≤ ``degenerate_floor`` (or NaN) the type is drawn uniformly over the
        predictable types — the remaining ones for a terminating process.  Returns
        ``(None, None)`` when no type can be drawn.
        """
        lam_sum = float(lam_vec.sum().item())
        if lam_sum <= cfg.degenerate_floor or lam_sum != lam_sum:  # degenerate or NaN
            allowed = self.predictable_mask.clone()
            if self.terminating:
                allowed = allowed & self._get_termination_mask(batched)[0]  # (D,)
            remaining = torch.where(allowed)[0]
            if remaining.numel() == 0:
                return None, None
            pick = torch.randint(high=remaining.numel(), size=(1,), generator=rng, device=device)
            type_idx = remaining[pick]
            dist = allowed.to(lam_vec.dtype) / allowed.sum()
        else:
            dist = lam_vec / lam_sum
            type_idx = torch.multinomial(dist, num_samples=1, generator=rng)
        return type_idx, dist

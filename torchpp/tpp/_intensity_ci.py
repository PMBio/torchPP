"""Private mixin of :class:`~torchpp.tpp.base_tpp.IntensityBasedTPP`: cumulative intensity."""


from dataclasses import replace
from typing import Optional, Tuple

import torch

from ..utils.event_data import BatchedMVEventData
from ..utils.math import numerical_integration, right_limit
from ..utils.validation import is_validating
from .base_tpp import CIConfig, _RULE_TO_METHOD


class _CumulativeIntensityMixin:
    """Cumulative intensity of an intensity-based model: the closed form, the global and the per-interval quadrature, and the ``CIConfig`` plumbing.

    Private methods only; :class:`~torchpp.tpp.base_tpp.IntensityBasedTPP` holds the public ``cumulative_intensity``,
    ``ci_config`` and ``use_ci``.
    A model overrides ``_closed_form_ci``, ``_interval_ci`` or ``_interval_intensities`` as methods."""

    def _time_compare_dtype(self, ts: BatchedMVEventData) -> torch.dtype:
        """Precision at which the model compares query and event times.

        Right limits (:func:`right_limit`) are taken at this precision so that a query
        just after an event is still after it once the model casts the times.
        """
        return ts.time_points.dtype

    def _effective_T(self, T: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-type upper integration limit ``min(T, t_term_d)``. Shape ``(B, D)``.

        For terminating processes a type stops accruing intensity at its termination
        time; non-terminating reduces to ``T`` broadcast across all types.
        """
        if self.terminating:
            termination_times = self._get_termination_times(ts)  # (B, D)
            return torch.minimum(T.unsqueeze(1).expand_as(termination_times), termination_times)  # (B, D)
        return T.unsqueeze(1).expand(T.shape[0], self.D)  # (B, D)

    def _closed_form_ci(
        self, ts: BatchedMVEventData, T_low: Optional[torch.Tensor], T: torch.Tensor
    ) -> torch.Tensor:
        """Closed-form Λ over ``[T_low or 0, T]`` — the ``mode="closed_form"`` path.

        The full ``[0, T]`` integral is ``Σ _interval_ci`` (intervals start at events, so
        the per-interval heads see the correct relative origin; ``_active_interval_mask``
        zeroes post-termination intervals per type; ``Σ`` telescopes to the global Λ(T)).
        Windowing recurses for the lower limit — ``Λ(T) − Λ(T_low)`` — rather than clipping
        the interval grid: a mid-interval ``T_low`` would shift a relative-time head's
        origin.  The subtraction is exact for an analytic closed form (no quadrature error),
        so there is no cancellation concern.  Efficient for neural closed-form heads
        (``_interval_ci`` is ``O(L)``).  Hawkes/Baseline override this with the ``O(N·D)``
        global module CI (they provide no per-interval closed form).
        """
        lo, hi = self._interval_bounds(ts, None, T)  # (B, L+1), intervals start at events
        ci = self._closed_interval_ci(ts, lo, hi).sum(dim=1)  # (B, D)
        if T_low is not None:
            ci = ci - self._closed_form_ci(ts, None, T_low)
        return ci  # (B, D)

    def _numerical_cumulative_intensity(
        self,
        T: torch.Tensor,
        ts: BatchedMVEventData,
        T_low: Optional[torch.Tensor] = None,
        method: Optional[str] = None,
        num_points: Optional[int] = None,
    ):
        """Global (whole-window) numerical CI Λ_d(T) — the ``placement="global"`` path.

        Internal: reached via ``cumulative_intensity`` dispatch (the model's ``CIConfig``
        selects the path); not part of the public API.

        Integrates ``self.intensity`` over ``[T_low or 0, T]`` directly (no
        ``CI(T) − CI(T_low)`` subtraction).  ``method``/``num_points`` default to the
        instance ``ci_config``'s rule/n_points; the dispatcher passes them explicitly.

        For terminating processes the finite per-type termination times are inserted
        as exact grid knots (``extra_knots``) and ``effective_t_end`` carries the
        per-type upper limits ``min(T, t_term_d)``; the trapezoid uses cumulative
        prefix sums to read each type's integral from one shared evaluation pass.

        Args:
            T: End times. Shape: (B,)
            ts: Historical events. Shape: (B, L)
            T_low: Optional start times. Shape: (B,)
            method: One of ``"trapezoidal"``, ``"mc_trapezoidal"``, ``"monte_carlo"``.
            num_points: Number of grid points over the window.
        """
        method = method if method is not None else _RULE_TO_METHOD[self.ci_config.rule]
        num_points = num_points if num_points is not None else self.ci_config.n_points
        t_start = torch.zeros_like(T) if T_low is None else T_low

        extra_knots = None
        effective_t_end = None

        if self.terminating:
            termination_times = self._get_termination_times(ts)  # (B, D), inf for unterminated
            T_exp = T.unsqueeze(1).expand_as(termination_times)  # (B, D)

            # Per-type upper limits: min(T, t_term_d).  For unterminated types
            # (inf) this reduces to T, matching the standard behaviour.
            effective_t_end = self._effective_T(T, ts)  # (B, D)

            # Only pass finite termination times that fall inside (t_start, T)
            # as extra knots; out-of-range ones are irrelevant for accuracy.
            t_start_exp = t_start.unsqueeze(1).expand_as(termination_times)
            in_range = (
                torch.isfinite(termination_times) & (termination_times > t_start_exp) & (termination_times < T_exp)
            )
            # Replace out-of-range entries with t_end so they merge harmlessly.
            extra_knots = torch.where(in_range, termination_times, T_exp)  # (B, D)

        intensity_func = self._intensity_scaled
        if method != "monte_carlo":
            # The first node is the window start; evaluate it at the right limit so a window
            # starting at an event integrates the post-jump intensity.
            event_dtype = self._time_compare_dtype(ts)

            def intensity_func(t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
                t = torch.cat([right_limit(t[:, :1], event_dtype), t[:, 1:]], dim=1)
                return self._intensity_scaled(t, ts)

        return numerical_integration(
            intensity_func,
            t_start=t_start,
            t_end=T,
            ts=ts,
            method=method,
            num_points=num_points,
            rng=None,
            extra_knots=extra_knots,
            effective_t_end=effective_t_end,
        )

    def _interval_ci(self, ts: BatchedMVEventData, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        """Closed-form ∫λ_d over ``[t_lo_i, t_hi_i]`` within interval ``i``.

        Parallel in shape to ``_interval_intensities``: the per-interval analytic
        integral, history held constant at ``H_i`` within interval ``i``.  The default
        derives it from the model's global analytic CI as ``Λ(hi_i) − Λ(lo_i)``: no
        event lies strictly inside an inter-event interval, so the history seen on
        ``[lo_i, hi_i]`` is exactly ``H_i`` and the difference is the genuine
        per-interval integral.  Summing over ``i`` telescopes to the global closed-form
        Λ(T) — the trust-chain anchor (gate test ``Σ _interval_ci ≡ global closed form``).
        A model without an analytic closed form routes through numerical quadrature
        instead (``CIConfig`` ``mode="numerical"``).

        Closed-form families override this (neural: causal param-gather; classical:
        baseline+kernel module per-interval CI).  A model without a closed form leaves
        it unimplemented and uses a numerical ``CIConfig`` instead.

        Args:
            ts: Historical events. Shape: (B, L)
            t_lo: Per-interval lower bounds. Shape: (B, L+1) or (B, L+1, D)
            t_hi: Per-interval upper bounds. Same shape as ``t_lo``.

        Returns:
            Per-interval integrals. Shape: (B, L+1, D).
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no closed-form _interval_ci; use a numerical CIConfig."
        )

    def _default_ci_config(self) -> CIConfig:
        """Per-family default CIConfig.

        The safe majority is closed-form; families that integrate numerically override this
        to declare their placement/rule/n_points explicitly (fail-loud: a numerical model
        that forgets hits ``closed_form`` and its missing ``_interval_ci`` raises).
        :func:`~torchpp.training.create_model` applies ``arch.ci`` (and its default
        ``n_points`` for numerical models) by assigning ``self.ci_config`` after construction."""
        return CIConfig(mode="closed_form")

    def _interval_bounds(
        self, ts: BatchedMVEventData, T_low: Optional[torch.Tensor], T: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The L+1 inter-event interval bounds, clipped to ``[T_low or 0, T]``.

        Returns ``(lo, hi)`` of shape ``(B, L+1)``.  Interval ``i`` is ``[t_{i-1}, t_i]``
        (with ``t_{-1}=0``, ``t_L=T``); padding positions push to ``+inf`` so they clip
        to zero width, so intervals outside the window contribute 0.
        """
        B, L = ts.time_points.shape
        dtype, device = T.dtype, T.device
        a = torch.zeros_like(T) if T_low is None else T_low.to(dtype)  # (B,)
        tp = ts.time_points.to(dtype)  # (B, L) padded
        inf = torch.full_like(tp, float("inf"))
        tp_real = torch.where(ts.event_mask, tp, inf)  # padding -> +inf (clips out)

        zeros = torch.zeros(B, 1, dtype=dtype, device=device)
        lo = torch.cat([zeros, tp_real], dim=1)  # (B, L+1): [0, t_0, ..., t_{L-1}]
        hi = torch.cat([tp_real, T.unsqueeze(1)], dim=1)  # (B, L+1): [t_0, ..., t_{L-1}, T]

        a_e, T_e = a.unsqueeze(1), T.unsqueeze(1)
        lo = lo.clamp(min=a_e).clamp(max=T_e)
        hi = hi.clamp(min=a_e).clamp(max=T_e)
        hi = torch.maximum(hi, lo)  # no negative width after clipping
        return lo, hi

    def _interval_quadrature_grid(
        self, lo: torch.Tensor, hi: torch.Tensor, cfg: CIConfig
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-interval quadrature nodes + weights for the structured numerical path.

        ``lo``/``hi`` are ``(B, L+1)``; returns ``nodes`` ``(B, L+1, P)`` absolute times
        and ``weights`` ``(B, L+1, P)`` (already × interval width).  Zero-width intervals
        produce zero weight, so clipped/padding intervals contribute nothing.
        """
        B, R = lo.shape
        device, dtype = lo.device, lo.dtype
        P = max(int(cfg.n_points), 2)
        width = (hi - lo).unsqueeze(-1)  # (B, R, 1)

        if cfg.rule == "trapezoidal":
            frac = torch.linspace(0.0, 1.0, P, device=device, dtype=dtype).expand(B, R, P)
            wbase = torch.ones(P, device=device, dtype=dtype)
            wbase[0] = wbase[-1] = 0.5
            weights = wbase * (width / (P - 1))  # (B, R, P)
        elif cfg.rule == "mc":
            frac = torch.rand(B, R, P, device=device, dtype=dtype)
            weights = (width / P).expand(B, R, P)
        elif cfg.rule == "mc_trapezoidal":
            interior = torch.rand(B, R, P - 2, device=device, dtype=dtype)
            ends = torch.zeros(B, R, 1, device=device, dtype=dtype)
            frac = torch.cat([ends, interior, ends + 1.0], dim=-1)
            frac, _ = frac.sort(dim=-1)  # sorted random nodes incl. endpoints
            seg = (frac[..., 1:] - frac[..., :-1]) * width  # (B, R, P-1) sub-widths
            weights = torch.zeros(B, R, P, device=device, dtype=dtype)
            weights[..., :-1] = weights[..., :-1] + 0.5 * seg
            weights[..., 1:] = weights[..., 1:] + 0.5 * seg
        else:
            raise ValueError(f"Unknown CIConfig.rule {cfg.rule!r}.")

        nodes = lo.unsqueeze(-1) + width * frac  # (B, R, P)
        if cfg.rule != "mc":
            nodes[..., -1] = hi  # exact right endpoint: lo + width may round past an event at hi
        return nodes, weights

    def _active_interval_mask(self, ts: BatchedMVEventData, lo: torch.Tensor) -> torch.Tensor:
        """``(B, L+1, D)`` bool: interval ``i`` is active for type ``d`` iff it starts
        before type ``d``'s termination.

        A termination time is the first occurrence of that type — itself an event time,
        i.e. an interval *boundary* — so a terminating type contributes over whole
        intervals (those starting before its terminating event) and is zero thereafter.
        No partial-interval handling is needed.  Non-terminating ⇒ ``t_term = inf`` ⇒
        all-active.
        """
        t_term = self._get_termination_times(ts)  # (B, D); inf where not (yet) terminated
        return lo.unsqueeze(-1) < t_term.unsqueeze(1)  # (B, L+1, D)

    def _numerical_interval_ci(
        self, T: torch.Tensor, ts: BatchedMVEventData, T_low: Optional[torch.Tensor], cfg: CIConfig
    ) -> torch.Tensor:
        """Event-knotted per-interval numerical CI (the ``placement="interval"`` path).

        One self-contained path: build the L+1 inter-event interval grid (P nodes per
        interval, ``cfg.rule``), evaluate the structured intensity hook with its
        per-interval conditioning, integrate ``λ·w`` within each interval, and
        sum.  Termination is whole-interval masking (see ``_active_interval_mask``) —
        no cross-branch to the global path.  ``chunk_size`` bounds peak memory by
        accumulating over the node axis (eval/forecast, ``no_grad``).
        """
        lo, hi = self._interval_bounds(ts, T_low, T)  # (B, L+1) each
        # A forecast window [T_low, T] with T_low at or after the last event covers only the
        # final interval. The default hook conditions each query on its own history, so the
        # empty intervals are skipped; a positional hook indexes interval state by position and
        # always sees all of them.
        skip_empty = (
            T_low is not None
            and not self._interval_hook_is_positional
            and bool((T_low >= self._last_event_time(ts).to(T_low.dtype)).all())
        )
        return self._quadrature_interval_ci(ts, lo, hi, cfg, skip_empty=skip_empty).sum(dim=1)  # (B, D)

    def _per_interval_ci(
        self, ts: BatchedMVEventData, lo: torch.Tensor, hi: torch.Tensor, cfg: CIConfig
    ) -> torch.Tensor:
        """Λ of each interval ``[lo_i, hi_i]`` ``(B, L+1, D)`` under ``cfg``: the closed form or the event-knotted quadrature.

        The one per-interval computation behind the likelihood (:meth:`_closed_form_ci`,
        :meth:`_numerical_interval_ci`) and single-pass evaluation. Termination masking is applied.
        """
        if cfg.mode == "closed_form":
            return self._closed_interval_ci(ts, lo, hi)
        return self._quadrature_interval_ci(ts, lo, hi, cfg)

    def _closed_interval_ci(self, ts: BatchedMVEventData, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        """``_interval_ci`` with post-termination intervals zeroed per type.  ``(B, L+1, D)``."""
        ci = self._interval_ci(ts, lo, hi)  # (B, L+1, D), history H_i
        if self.terminating:
            ci = ci * self._active_interval_mask(ts, lo)
        return ci

    def _quadrature_interval_ci(
        self,
        ts: BatchedMVEventData,
        lo: torch.Tensor,
        hi: torch.Tensor,
        cfg: CIConfig,
        *,
        skip_empty: bool = False,
    ) -> torch.Tensor:
        """Event-knotted quadrature of each interval ``(B, L+1, D)``, termination masked.

        ``P`` nodes per interval (``cfg.rule``), the structured intensity hook with its
        per-interval conditioning, ``λ·w`` summed within each interval.  ``chunk_size`` bounds
        peak memory by accumulating over the node axis (eval/forecast, ``no_grad``).  With
        ``skip_empty`` the intervals of zero width in every row are not evaluated (they
        contribute exactly zero).
        """
        nodes, weights = self._interval_quadrature_grid(lo, hi, cfg)  # (B, L+1, P) each
        if cfg.rule != "mc" and not self._interval_hook_includes_left_event:
            # The first node sits on the interval's left endpoint (an event): evaluate the
            # post-jump right limit, so the trapezoid integrates the intensity on the interval.
            nodes[..., 0] = right_limit(nodes[..., 0], self._time_compare_dtype(ts))
        keep = None
        full_shape = (*lo.shape, self.D)
        if skip_empty:
            active = (hi > lo).any(dim=0)  # (L+1,)
            if not bool(active.any()):
                return torch.zeros(full_shape, dtype=weights.dtype, device=weights.device)
            keep = active.nonzero().squeeze(1)
            nodes, weights = nodes[:, keep], weights[:, keep]
        P = nodes.shape[2]
        chunk = cfg.chunk_size or P
        contrib = None
        for c0 in range(0, P, chunk):
            c1 = min(c0 + chunk, P)
            lam = self._interval_intensities(nodes[..., c0:c1], ts)  # (B, L+1, pc, D)
            part = (lam * weights[..., c0:c1].unsqueeze(-1)).sum(dim=2)  # (B, L+1, D)
            contrib = part if contrib is None else contrib + part
        if keep is not None:  # empty intervals contribute exactly zero
            contrib = torch.zeros(full_shape, dtype=contrib.dtype, device=contrib.device).index_copy(1, keep, contrib)
        if self.terminating:
            contrib = contrib * self._active_interval_mask(ts, lo)  # zero post-termination intervals
        return contrib

    def _ci_uses_interval_route(self, cfg: CIConfig) -> bool:
        """Whether Λ under ``cfg`` is a sum of per-interval terms (:meth:`_per_interval_ci` reads it per interval).

        True for numerical interval placement, and for closed form when the model provides
        ``_interval_ci`` (Hawkes and Baseline models give a global closed form instead).
        """
        if cfg.mode == "closed_form":
            return type(self)._interval_ci is not _CumulativeIntensityMixin._interval_ci
        return cfg.placement == "interval"

    def _cumulative_intensity_scaled(
        self,
        T: torch.Tensor,
        ts: BatchedMVEventData,
        T_low: Optional[torch.Tensor] = None,
        ci_config: Optional[CIConfig] = None,
    ):
        """Scaled-core cumulative intensity: the CIConfig dispatch on scaled inputs.

        Returns Λ over ``[T_low or 0, T]`` in internal units.  Λ is dimensionless, so
        the public :meth:`cumulative_intensity` shell only normalises the inputs and
        adds no output conversion.  Internal callers (likelihood, grids, inversion)
        use this core directly.
        """
        # Check legality of T:
        if T.shape[0] != ts.time_points.shape[0]:
            raise ValueError(f"T must have one entry per sequence: got {T.shape[0]} for a batch of {ts.time_points.shape[0]}.")
        if is_validating() and not bool((T >= 0.0).all()):
            raise ValueError("Cumulative intensity is only defined for T >= 0.")

        if T_low is not None:
            if T_low.shape[0] != ts.time_points.shape[0]:
                raise ValueError("T_low must have one entry per sequence.")
            if is_validating() and (not bool((T_low >= 0.0).all()) or not bool((T >= T_low).all())):
                raise ValueError("Cumulative intensity requires 0 <= T_low <= T.")

        cfg = ci_config if ci_config is not None else self.ci_config

        if cfg.mode == "closed_form":
            return self._closed_form_ci(ts, T_low, T)

        if cfg.placement == "global":
            return self._numerical_cumulative_intensity(
                T, ts, T_low=T_low, method=_RULE_TO_METHOD[cfg.rule], num_points=cfg.n_points
            )
        return self._numerical_interval_ci(T, ts, T_low, cfg)

    def _predictive_ci_config(self) -> CIConfig:
        """The active CIConfig with a deterministic rule, so predictive queries are reproducible.

        A Monte-Carlo training rule (``mc`` / ``mc_trapezoidal``) is replaced by the
        trapezoid; closed-form and trapezoidal configs are returned unchanged.
        """
        cfg = self.ci_config
        if cfg.mode == "numerical" and cfg.rule != "trapezoidal":
            return replace(cfg, rule="trapezoidal")
        return cfg

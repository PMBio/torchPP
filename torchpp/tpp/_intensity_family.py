"""The intensity-based family: ``IntensityBasedTPP`` (re-exported by ``torchpp.tpp.base_tpp``)."""

import inspect
from contextlib import contextmanager
from typing import Iterator, Mapping, Optional

import torch

from ..utils.event_data import TokenRoles, BatchedMVEventData
from ..utils.validation import is_validating
from .base_tpp import CIConfig, SamplingConfig, AutoregressiveTPP, _SNAP_ATOL_DENSITY, _SNAP_ATOL_CDF
from ._contract import _checked_entry
from .objectives import OBJECTIVES, ObjectiveSpec
from ._intensity_ci import _CumulativeIntensityMixin
from ._grid_mixin import _IntensityGridMixin
from ._intensity_sampling import _IntensitySamplingMixin


class IntensityBasedTPP(_CumulativeIntensityMixin, _IntensityGridMixin, _IntensitySamplingMixin, AutoregressiveTPP):
    """Intensity-based TPP family: the likelihood is realized through λ and Λ.

    A model of this family is defined by its intensity λ_d(t) — the instantaneous
    rate of a type-``d`` event given the history.  The base turns that into the
    autoregressive likelihood (log-λ at events minus the survival integral Λ),
    sampling, and the predictive contract.

    Required hook:
        ``_intensities_at_queries(query_times, ts)`` — the raw
        ``(B, Q) → (B, Q, D)`` intensity primitive (before termination masking).
        Enforced at subclass creation.

    Cumulative intensity Λ = ∫λ is selected by the instance :class:`CIConfig`:
        * ``mode="closed_form"`` sums the per-interval analytic integral
          (override ``_interval_ci`` or ``_closed_form_ci``);
        * ``mode="numerical"`` integrates the primitive by quadrature — the
          default for models with no closed form.

    Optional overrides: ``_event_intensities`` (a cheaper positive-term path) and
    ``_inverse_marginal_cumulative_intensity`` (a closed-form CDF inverse; else the
    sampler falls back to bracketed Newton or a grid inverse per
    :class:`SamplingConfig`).  ``intensity`` applies termination masking on top of
    the primitive automatically.
    """

    _defines_contract = "all"

    #: False for intensities that are piecewise constant in time; ``score_matching`` refuses them.
    _smooth_in_time: bool = True

    def _objective_table(self) -> Mapping[str, ObjectiveSpec]:
        """The registered objectives (:func:`~torchpp.tpp.objectives.register_objective`)."""
        return OBJECTIVES


    #: True when ``_interval_intensities`` already conditions interval ``i`` on the history
    #: including the event at its left endpoint (e.g. a decayed per-interval state), so the
    #: first quadrature node needs no right-limit shift.
    _interval_hook_includes_left_event: bool = False

    #: True when ``_interval_intensities`` reads interval state by position (column ``i`` of its
    #: nodes belongs to interval ``i`` of the history), so it must see every interval. The default
    #: hook conditions each query on its own history, which lets a forecast window skip the empty
    #: intervals before its start. A class that defines the hook in its own body is positional unless it
    #: declares the flag itself; so is a class that inherits an overridden hook with no flag declared.
    _interval_hook_is_positional: bool = False

    def __init_subclass__(cls, **kwargs):
        """Require every concrete model to implement the intensity primitive.

        ``_intensities_at_queries`` is the single intensity hook; the base
        default only raises.  This guard rejects a concrete subclass that never
        overrides it, surfacing the omission at class-creation time instead of a
        bare ``NotImplementedError`` at first use.  Abstract intermediate bases
        (e.g. ``_EncoderIntensityTPP``) are skipped — ``inspect.isabstract``
        scans manually during class creation, before ``__abstractmethods__`` is set.
        """
        super().__init_subclass__(**kwargs)
        if "_interval_hook_is_positional" not in cls.__dict__:
            declared_by = next(k for k in cls.__mro__ if "_interval_hook_is_positional" in k.__dict__)
            overridden = cls._interval_intensities is not IntensityBasedTPP._interval_intensities
            if "_interval_intensities" in cls.__dict__ or (declared_by is IntensityBasedTPP and overridden):
                cls._interval_hook_is_positional = True
        if inspect.isabstract(cls):
            return
        if cls._intensities_at_queries is IntensityBasedTPP._intensities_at_queries:
            raise TypeError(
                f"{cls.__name__} must implement _intensities_at_queries "
                "(the raw (B, Q) -> (B, Q, D) intensity primitive)."
            )

    def __init__(
        self,
        D: int,
        *,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        """
        Initialize the temporal point process.

        Args:
            D: Number of event types (dimensions)
            seed: Random seed for reproducibility
            terminating: If True, each event type can only occur once (first occurrence data).
                After an event type occurs, its intensity becomes zero and it cannot occur again.
            time_scale: Time-unit scale s; the core computes in scaled units t/s. Default 1.0 (no-op).
            token_roles: :class:`~torchpp.utils.event_data.TokenRoles` of the data (origin
                regime, context and ignored types). ``None`` means no origin, every type
                predictable.
            ci_config: Cumulative-intensity scheme.  ``None`` (default) falls back to the
                family default via :meth:`_default_ci_config`; an explicit value overrides it.
            sampling_config: Draw scheme.  ``None`` (default) falls back to the family
                default via :meth:`_default_sampling_config`; an explicit value overrides it.
        """
        super().__init__(
            D=D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            sampling_config=sampling_config,
        )
        # Active CIConfig override (set here, by ``use_ci``, or by direct assignment).
        # ``None`` lets the ``ci_config`` property derive the per-family default from
        # :meth:`_default_ci_config`.  (The SamplingConfig override + plumbing live on the
        # root ``TemporalPointProcess``; only ``ci_config`` is intensity-specific.)
        self._ci_config_override: Optional[CIConfig] = ci_config

    # =========================================================================
    # Intensity Functions (Must be implemented by subclasses)
    # =========================================================================

    # -- Intensity access (the multi-query primitive) ------------------------
    #
    # Two hooks of increasing structure; a model overrides whichever fits:
    #   _intensities_at_queries (B,Q)   -> (B,Q,D)       flat — arbitrary times (required)
    #   _interval_intensities  (B,R,P)  -> (B,R,P,D)     structured — per interval
    #
    # The flat hook is the single required primitive; the __init_subclass__ guard
    # rejects a concrete model that does not override it.  The structured hook
    # always terminates by flattening into the flat hook, so it is a pure
    # fast-path seam, never required.  Both return RAW intensities (no termination
    # masking) — masking is applied by the public ``intensity``.  A single-query
    # need is served by ``_intensities_at_queries(t.unsqueeze(1), ts).squeeze(1)``.
    #
    # Conditioning contract: the tie-break at an exact event time is
    # strictly-before / left-limit — an event never contributes to its own
    # intensity (the standard TPP convention).  Every model's flat override
    # must honour this; the classical and neural causal lookups already do.

    @property
    def ci_config(self) -> CIConfig:
        """Active CIConfig: explicit override if set, else the per-family default."""
        return self._ci_config_override if self._ci_config_override is not None else self._default_ci_config()

    @ci_config.setter
    def ci_config(self, cfg: Optional[CIConfig]) -> None:
        self._ci_config_override = cfg

    @contextmanager
    def use_ci(self, cfg: CIConfig) -> Iterator[None]:
        """Temporarily force a CIConfig for a block (eval / forecast / diagnostic sweep).

        Resolution is call-arg > this context > instance default, so wrapping an
        evaluation loop in ``with model.use_ci(cfg):`` redirects every CI call inside
        without touching model internals.
        """
        prev = self._ci_config_override
        self._ci_config_override = cfg
        try:
            yield
        finally:
            self._ci_config_override = prev

    def _intensities_at_queries(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Raw intensity at Q arbitrary query times per sequence (the intensity primitive).

        The single required hook.  A single-query evaluation is served by
        ``_intensities_at_queries(t.unsqueeze(1), ts).squeeze(1)``.

        Args:
            query_times: Absolute query times. Shape: (B, Q)
            ts: Historical events. Shape: (B, L)

        Returns:
            Raw intensities at each query. Shape: (B, Q, D)
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _intensities_at_queries."
        )

    def _interval_intensities(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Raw intensity at P query times within each of R intervals (the structured primitive).

        ``query_times[b, i, :]`` are the P **absolute** times in interval ``i`` for
        sequence ``b``; the model reads event times from ``ts`` to know the history
        ``H_i`` conditioning each row.  Default: flatten the (R, P) grid into
        the flat hook and reshape back — always correct (each query conditions on
        its own strictly-before history), so the structured hook is a pure
        speed/seam optimisation that neural models override with interval-state
        reuse / batch-folding.

        Args:
            query_times: Absolute times per interval. Shape: (B, R, P)
            ts: Historical events. Shape: (B, L)

        Returns:
            Raw intensities. Shape: (B, R, P, D)
        """
        B, R, P = query_times.shape
        lam = self._intensities_at_queries(query_times.reshape(B, R * P), ts)  # (B, R*P, D)
        return lam.reshape(B, R, P, self.D)  # (B, R, P, D)

    def _sequence_intensities(
        self,
        ts: BatchedMVEventData,
    ) -> torch.Tensor:
        """
        Compute intensities for **all** event types at every observed event position.

        This is the P=1 structured case: position ``l`` is the right endpoint
        ``t_l`` of interval ``I_l``, conditioned on ``H_l`` (events strictly before
        ``t_l``) — i.e. ``λ(t_l⁻ | H_l)``, the left-limit, for free.  The default
        routes through ``_interval_intensities`` so a model's structured fast-path
        is reused here; it equals evaluating ``_intensities_at_queries``
        at the event times.  Override directly for a cheaper all-positions pass.

        This method is the building block for ``_event_intensities``.  It returns
        raw intensities for every type without any gathering or masking.

        Args:
            ts: Batched event sequences. Shape: (B, L)

        Returns:
            Intensities for all event types at each position.
            Shape: (B, L, D).  Padding positions may contain arbitrary values.
        """
        B, L = ts.time_points.shape
        device = ts.time_points.device

        if L == 0:
            return torch.zeros(B, 0, self.D, device=device)

        # Right endpoints of intervals I_0..I_{L-1} are the event times themselves.
        query = ts.time_points.unsqueeze(-1)  # (B, L, 1) — P=1
        return self._interval_intensities(query, ts).squeeze(2)  # (B, L, D)

    def _event_intensities(
        self,
        ts: BatchedMVEventData,
    ) -> torch.Tensor:
        """
        Compute the intensity of the *observed* event type at each position.

        Default implementation calls ``_sequence_intensities`` to get all-type
        intensities ``(B, L, D)`` and then gathers the correct event type.
        Override this method directly for models that can compute the ``(B, L)``
        result more efficiently without the ``(B, L, D)`` intermediate.

        This is the hook feeding the positive likelihood term
        (``_event_log_intensity_sum``), which applies ``log`` and ``clamp`` itself.
        Subclasses must return raw (linear-space) intensities — no logging or clamping here.

        Args:
            ts: Batched event sequences. Shape: (B, L)

        Returns:
            Intensity of the observed event type at each position.
            Shape: (B, L).  Padding positions may contain arbitrary values.
        """
        B, L = ts.time_points.shape
        device = ts.time_points.device

        if L == 0:
            return torch.zeros(B, 0, device=device)

        lam_all = self._sequence_intensities(ts)  # (B, L, D)
        et = ts.event_types_idx_safe.unsqueeze(-1)  # (B, L, 1)
        return lam_all.gather(2, et).squeeze(-1)  # (B, L)

    def _intensity_scaled(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Scaled-core intensity: the leaf/flat hook dispatch + termination masking.

        Operates on already-scaled inputs (``t`` and ``ts`` in internal units) and
        returns the scaled rate.  The public :meth:`intensity` shell wraps this with
        the unit conversion; every internal caller (numerical CI, grids, inversion,
        sampling) uses this core directly to avoid double-converting.
        """
        if is_validating() and not bool((t >= 0.0).all()):
            raise ValueError("Intensity is only defined for t >= 0.")

        if t.dim() == 1:
            # (B,) single query — route through the flat primitive at Q=1, then mask.
            intensities = self._intensities_at_queries(t.unsqueeze(1), ts).squeeze(1)  # (B, D)
            if self.terminating:
                mask = self._get_termination_mask(ts, t=t)  # (B, D)
                intensities = intensities.masked_fill(~mask, 0.0)  # an overflow (inf) masks to 0, not NaN
            return intensities

        # (B, Q) multi-query — route through the flat primitive and mask per query.
        intensities = self._intensities_at_queries(t, ts)  # (B, Q, D)
        if self.terminating:
            mask = self._terminated_mask(t, ts)  # (B, Q, D)
            intensities = intensities.masked_fill(~mask, 0.0)
        return intensities

    @_checked_entry
    def intensity(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """
        Compute the intensity function λ_d(t) for each event type d.

        The intensity function represents the instantaneous rate of events of each
        type conditional on the history of events up to time t.

        For terminating processes, the intensity is zero for event types that have
        already occurred (strictly before time t).

        Subclasses should override _intensities_at_queries() instead of this method to
        ensure termination is properly handled.

        Args:
            t: Query times. Shape ``(B,)`` for one time per sequence, or ``(B, Q)`` for
                Q times per sequence (routed through the flat multi-query primitive).
            ts: Historical events (batched, padded sequences). Shape: (batch_size, seq_len)

        Returns:
            Intensity values. Shape ``(B, D)`` for ``(B,)`` input, ``(B, Q, D)`` for
            ``(B, Q)`` input.  For terminating processes, intensities are zero for
            already-occurred types (per query time).

        Mathematical definition:
            λ_d(t) = lim_{dt→0} P(event of type d in [t, t+dt] | H_t) / dt
            where H_t is the history of events up to time t.
            For terminating processes: λ_d(t) = 0 if d has occurred at time t' < t.
        """
        # Native shell: normalise the query and history to internal units, run the
        # scaled core, then de-normalise the rate (λ is per-unit-time → ÷ s).
        return self._intensity_scaled(self._to_internal(t, ts), self._scaled_ts(ts)) / self.time_scale

    # =========================================================================
    # Cumulative Intensity Functions. If analytical solution is not provided, numerical integration will be used
    # =========================================================================


    # =========================================================================
    # Cumulative-intensity construction
    # =========================================================================


    @_checked_entry
    def cumulative_intensity(
        self,
        T: torch.Tensor,
        ts: BatchedMVEventData,
        T_low: Optional[torch.Tensor] = None,
        ci_config: Optional[CIConfig] = None,
    ):
        """Cumulative intensity Λ_d(T) (or over ``[T_low, T]``), dispatched by CIConfig.

        Single entry for both the survival term and point-CI queries.  The scheme is
        resolved call-arg > active ``use_ci`` context > instance default.

        Args:
            T: End times. Shape: (B,)
            ts: Historical events. Shape: (B, L)
            T_low: Optional start times. Shape: (B,)
            ci_config: Force a specific CIConfig for this call (else the instance/context one).
        """
        # Native shell: normalise the integration limits and history to internal units
        # and run the scaled core.  Λ = ∫λ dt is dimensionless (λ ~ 1/time, dt ~ time),
        # so there is NO output conversion.
        # T and T_low are mapped exactly like the event times, so the T >= T_low and
        # T >= t_last invariants of the native inputs survive the conversion.
        T_low_s = None if T_low is None else self._to_internal(T_low.to(T.dtype), ts)
        return self._cumulative_intensity_scaled(
            self._to_internal(T, ts), self._scaled_ts(ts), T_low=T_low_s, ci_config=ci_config
        )

    # ========================================================================
    # Intensity Grid (Pre-computed intensity with fast CI lookup)
    # ========================================================================


    # ========================================================================
    # CDF/CI Inversion (Override for analytical solution)
    # ========================================================================
    # These run in scaled units: they take a scaled ``ts`` (fed by the ``time_*``
    # shells or the samplers), use the scaled cores, and return a scaled time.  The
    # public ``time_quantile`` shell multiplies the result by ``s``.


    # =========================================================================
    # Likelihood
    # =========================================================================

    def _event_log_intensity_sum(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Σ_i log λ_{m_i}(t_i) over valid events — the positive log-likelihood term.  ``(B,)``.

        Delegates the raw per-event intensity to ``_event_intensities`` (override *that*
        to speed up the positive term).  Padding, empty sequences, and the
        terminating-repeat impossibility (log p = −inf) are handled here so subclasses
        supply only raw λ.
        """
        B = ts.time_points.shape[0]
        L = ts.time_points.shape[1]
        device = ts.time_points.device

        if L == 0:
            return torch.zeros(B, device=device)

        valid_events = ts.event_mask  # (B, L)
        # Role/origin mask: score only predictable-typed real events, and — under the
        # no-origin (condition-on-first) regime — drop the earliest real event.  Shared
        # with the −log s Jacobian count (``_scored_mask``).
        scored = self._scored_mask(ts)  # (B, L)

        # --- core: get λ_{m_i}(t_i) for every i, from the subclass hook ---
        lam = self._event_intensities(ts)  # (B, L) — raw, before masking
        # Catch a broken parameterization (NaN / negative λ) at the source rather
        # than silently clamping it; an actual structurally-zero λ is fine and is
        # floored to finfo.tiny inside log() below. Guard is debug-only: a
        # per-element .all() check on a GPU tensor forces a host sync every step,
        # which is too costly during training.
        if __debug__ and not lam.is_cuda:
            valid_lam = lam[valid_events]
            assert torch.isfinite(valid_lam).all() and (valid_lam >= 0).all(), (
                "intensity at observed events must be finite and non-negative"
            )
        # Floor only inside log(): finfo.tiny keeps log() finite for a literally
        # zero intensity (log(tiny) ≈ −87 f32 / −708 f64). Clamp the log() argument
        # only — `lam` itself stays unclamped so the survival integral Λ=∫λ is not
        # fed a spurious positive rate.  Mirrors utils/evaluation.py.
        log_lam = torch.log(lam.clamp(min=torch.finfo(lam.dtype).tiny))  # (B, L)

        # Zero out padding and context (non-predictable) positions
        log_lam = log_lam.masked_fill(~scored, 0.0)  # (B, L)
        log_positive = log_lam.sum(dim=1)  # (B,)

        # Sequences with no scorable (predictable) events contribute 0 to the positive term.
        no_events = scored.sum(dim=1) == 0  # (B,)
        log_positive = log_positive.masked_fill(no_events, 0.0)

        # Terminating: a repeated type makes the event impossible (log p = -inf).
        if self.terminating:
            has_repeated = self._has_repeated_event_types(ts)  # (B,)
            log_positive = log_positive.masked_fill(has_repeated, float("-inf"))

        return log_positive

    def _likelihood_scaled(self, ts: BatchedMVEventData, T: torch.Tensor) -> torch.Tensor:
        """Scaled-core log-likelihood on already-scaled inputs.  ``(B,)``.

            log L_scaled = ∑ᵢ log λ_{m_i}(τᵢ) − ∑_d Λ_d(T)   (all in internal units)

        The positive term reads raw λ at the observed events (a leaf bypass, not the
        public ``intensity``); the negative term is the dimensionless Λ.  The public
        :meth:`likelihood` shell converts to native units by subtracting ``n·log s``
        (one density-factor Jacobian per event).
        """
        log_positive = self._event_log_intensity_sum(ts)  # (B,)  Σ_i log λ_{m_i}(t_i)
        # No-origin (condition-on-first): survival starts at the first event t₁ (same scaled
        # units as the CI), so the no-history zeros column never integrates the [0, t₁] gap
        # (a head whose transform maps 0 → nonzero rate would otherwise inject spurious mass).
        # With an origin (<bos> at t=0) the [0, t₁] gap is real and integrated from 0
        # (``_observation_start`` is None).
        T_low = self._observation_start(ts)
        ci = self._cumulative_intensity_scaled(T=T, ts=ts, T_low=T_low)  # (B, D)
        # Survival over predictable type-columns only: context types do not compete
        # in Σ_d Λ_d.  ``_predictable_sum`` zeroes (not multiplies) the excluded columns
        # so a spurious inf/nan cannot leak in; a no-op under the default all-True mask.
        log_negative = -self._predictable_sum(ci)  # (B,)  −Σ_{d predictable} Λ_d(T)
        return log_positive + log_negative

    def _log_prob_events(self, ts_scaled: BatchedMVEventData, T_scaled: torch.Tensor) -> torch.Tensor:
        """Autoregressive per-event conditional: the scaled λ/Λ log-likelihood ``(B,)``."""
        return self._likelihood_scaled(ts_scaled, T_scaled)

    # =========================================================================
    # Predictive contract realization — via λ/Λ
    # =========================================================================


    def _windowed_total_ci(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Σ_{d predictable} Λ_d over ``[origin, t]``.  ``(B,)`` → ``(B,)``; ``(B, Q)`` → ``(B, Q)``.

        The survival total feeding ``survival_time`` / ``cdf_time`` / ``density_joint``:
        context (non-predictable) type-columns are zeroed before the sum, mirroring the
        likelihood's ``_likelihood_scaled`` (context types do not compete in Σ_d Λ_d).
        The default all-True ``predictable_mask`` zeroes nothing.

        The window starts at the forecast origin (``T_obs``, at least the last event) and
        uses :meth:`_predictive_ci_config`.  The ``(B,)`` path is one validated
        ``cumulative_intensity`` call; the ``(B, Q)`` path loops it over the query axis.
        """
        origin = self._forecast_origin(ts)  # (B,)
        cfg = self._predictive_ci_config()
        if t.dim() == 1:
            ci = self.cumulative_intensity(t, ts, T_low=origin, ci_config=cfg)  # (B, D)
            return self._predictable_sum(ci)  # (B,)
        Q = t.shape[1]
        cols = [
            self._predictable_sum(self.cumulative_intensity(t[:, q], ts, T_low=origin, ci_config=cfg))
            for q in range(Q)
        ]
        return torch.stack(cols, dim=1)  # (B, Q)

    @_checked_entry
    def density_joint(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(t, m | H) = λ_m(t)·S(t) — the intensity family's rooted joint density.

        ``(B,[Q,]D)``.  ``log=False`` returns the raw λ·exp(−ΣΛ) (as ``PDF``);
        ``log=True`` floors λ at ``finfo.tiny`` inside the log (matching the likelihood /
        eval log-accumulation), so ``exp(log)`` and the linear form agree except at a
        structurally-zero intensity.
        """
        t, at_inf = self._finite_queries(t, ts)
        t = self._prep_query_time(t, ts, atol=_SNAP_ATOL_DENSITY)  # density snap tolerance
        lam = self.intensity(t, ts)  # (B,[Q,]D)
        total_ci = self._windowed_total_ci(t, ts)  # (B,[Q])
        if log:
            tiny = torch.finfo(lam.dtype).tiny
            out = torch.log(lam.clamp(min=tiny)) - total_ci.unsqueeze(-1)
            return out.masked_fill(at_inf.unsqueeze(-1), float("-inf")) if at_inf is not None else out
        out = lam * torch.exp(-total_ci).unsqueeze(-1)
        return out.masked_fill(at_inf.unsqueeze(-1), 0.0) if at_inf is not None else out

    @_checked_entry
    def survival_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """S(t) = exp(−Σ_d Λ_d(t_last → t)).  ``(B,[Q])``.  ``log=False`` == ``1 − CDF``."""
        t, at_inf = self._finite_queries(t, ts)
        t = self._prep_query_time(t, ts, atol=_SNAP_ATOL_CDF)  # CDF snap tolerance
        total_ci = self._windowed_total_ci(t, ts)  # (B,[Q])
        if at_inf is not None:
            # S(∞) = 1 for a row with no possible next event, else 0.
            done = self._no_next_event(ts)
            s_inf = (done.unsqueeze(1) if total_ci.dim() == 2 else done).expand_as(total_ci)
            total_ci = torch.where(at_inf, torch.where(s_inf, 0.0, float("inf")).to(total_ci.dtype), total_ci)
        return -total_ci if log else torch.exp(-total_ci)


    @_checked_entry
    def cdf_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """P(t_next < t | H) = 1 − S(t).  ``(B,[Q])``.  ``log=False`` equals ``CDF``."""
        cdf = 1.0 - self.survival_time(t, ts, log=False)
        return torch.log(cdf.clamp(min=torch.finfo(cdf.dtype).tiny)) if log else cdf

    @_checked_entry
    def prob_mark(self, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(m | H) — the time-integrated mark marginal (grid).  ``(B, D)``.

        A row of a terminating process in which every predictable type has occurred has no next event;
        its probabilities are all zero (``log=True`` gives the log of the dtype's smallest positive value).
        """
        # Native shell: the grid runs in scaled units; the mark distribution is
        # dimensionless (a normalised probability), so there is no output conversion.
        p = self._marginal_class_distribution(self._scaled_ts(ts))  # (B, D), linear
        return torch.log(p.clamp(min=torch.finfo(p.dtype).tiny)) if log else p

    @_checked_entry
    @torch.no_grad()  # point estimate from grid inversion / bisection: no gradient
    def time_mean(self, ts: BatchedMVEventData) -> torch.Tensor:
        """E[t_next | H] — the grid survival-integral mean.  ``(B,)``."""
        # Native shell: scaled-grid mean × s (a time).
        return self._mean_next_event_time(self._scaled_ts(ts)) * self.time_scale

    @_checked_entry
    @torch.no_grad()  # point estimate from grid inversion / bisection: no gradient
    def time_quantile(self, u, ts: BatchedMVEventData) -> torch.Tensor:
        """Inverse time CDF (median = ``u=0.5``).  ``(B,)``.  ``u`` is a scalar or ``(B,)``."""
        if not torch.is_tensor(u):
            u = torch.full((ts.time_points.shape[0],), float(u), device=ts.time_points.device, dtype=torch.float64)
        elif u.dim() == 0:
            u = u.to(device=ts.time_points.device, dtype=torch.float64).expand(ts.time_points.shape[0])
        # Native shell: invert on the scaled batch (u is dimensionless), then × s.
        return self._inverse_CDF(u, self._scaled_ts(ts)) * self.time_scale


    def _zero_context_cols(self, x: torch.Tensor) -> torch.Tensor:
        """Zero the trailing type-D context (non-predictable) columns of ``x``.

        The single role-masking primitive: context/``<bos>`` types contribute neither
        to the survival Σ_d Λ_d nor to the grid mark marginal.  Uses ``masked_fill``
        (not a multiply) so a spurious inf/nan in a context column is zeroed outright
        rather than turned into a nan; the ``(D,)`` role mask broadcasts over any
        leading dims.  A no-op under the default all-True mask.
        """
        return x.masked_fill(~self.predictable_mask, 0.0)

    def _predictable_sum(self, x: torch.Tensor) -> torch.Tensor:
        """Sum over the trailing type dimension with context columns zeroed.

        The shared survival/inversion total behind ``_likelihood_scaled``,
        ``_windowed_total_ci``, the Newton ``ci_func`` / ``intensity_func`` closures,
        and the ``_inverse_CDF`` offset.  Equals
        ``x.masked_fill(~predictable_mask, 0).sum(dim=1)``.
        """
        return self._zero_context_cols(x).sum(dim=-1)


    # =========================================================================
    # Sampling
    # =========================================================================


    # =========================================================================
    # Ogata thinning sampler
    # =========================================================================
    #
    # Draws each next event by proposing candidate times from a dominating
    # homogeneous process of rate λ̄ ≥ Σ_d λ_d over a forward window and accepting
    # a candidate with probability λ_sum/λ̄; a rejected candidate advances the
    # search (standard Ogata).  Like ``sample`` this operates on a single sequence
    # (batch-of-1).  The sup-scan window / point count are ``SamplingConfig`` fields
    # (``thinning_sup_points`` / ``thinning_window_events`` / ``thinning_global_window_events``).

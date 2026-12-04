"""Abstract base classes for temporal point processes.

Defines the family-agnostic contract and the model-family bases that realize it:

* :class:`TemporalPointProcess` — the root contract every family shares: the
  predictive ``density_*`` / ``prob_*`` / ``time_*`` methods, ``likelihood`` and
  ``sample``, termination helpers, and the native/scaled time-unit shell.
* :class:`AutoregressiveTPP` — the shared next-event likelihood factorization
  ``Σ_i log p(event_i | H_i) + log S(T)``; a family supplies the per-event
  conditional and inherits ``likelihood`` / ``loss``.
* :class:`IntensityBasedTPP` — the intensity harness (λ / Λ), with
  ``_intensities_at_queries`` as the single required primitive and
  :class:`CIConfig` selecting closed-form vs numerical Λ.
* :class:`DensityBasedTPP` — the inter-event-density family (``p(t)`` + mark
  head), rooting the same contract without an intensity.

Tunable numerics live on the :class:`CIConfig` / :class:`SamplingConfig` value
objects; only stability guards remain as module constants.
"""

import inspect
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Literal, Mapping, NamedTuple, Optional, Tuple
import torch
import torch.nn as nn

from ..utils.event_data import (
    TokenRoles,
    extend_T_obs,
    single_batch,
    MVEventData,
    BatchedMVEventData,
    termination_times as _termination_times,
    termination_mask as _termination_mask,
    terminated_query_mask as _terminated_query_mask,
    has_repeated_event_types as _has_repeated_event_types_fn,
    scored_event_mask as _scored_event_mask,
)
from ..utils.init_record import record_init
from ..utils.cache_scope import cache_scope, cached, drop_since, step_mark
from ..utils.validation import is_validating
from ._contract import (  # noqa: F401  (_CONTRACT_METHODS is re-exported)
    _CONTRACT_METHODS,
    _check_contract_overrides,
    _checked_entry,
    _scoped_entry,
    _seeded_constructor,
)
from .objectives import OBJECTIVES, ObjectiveSpec, validate_objective

__all__ = [
    "CIConfig",
    "SamplingConfig",
    "Sample",
    "TemporalPointProcess",
    "AutoregressiveTPP",
    "IntensityBasedTPP",
    "DensityBasedTPP",
    "GenerativeTPP",
]


# Map the public quadrature-rule names (CIConfig.rule) onto the numerical_integration
# method names. "mc" is the pure Monte-Carlo estimator (utils.math "monte_carlo").
_RULE_TO_METHOD = {"trapezoidal": "trapezoidal", "mc_trapezoidal": "mc_trapezoidal", "mc": "monte_carlo"}

# ---------------------------------------------------------------------------
# Numerical-STABILITY constants (guards, not tuning knobs).  The tunable
# grid / quantile / thinning / jitter numerics live on CIConfig / SamplingConfig
# (overridable via use_ci / use_sampling); these are stability guards deliberately
# NOT exposed — changing them risks divide-by-zero / log(0) / branch breakage.
# ---------------------------------------------------------------------------
_THINNING_SCAN_CHUNK = 512  # intensity queries per call in the thinning bound scan
_THINNING_MAX_WINDOWS = 10_000  # window moves before thinning gives up (defective laws)

# Query-time snap tolerance: a predictive query within this of t_last is snapped
# onto t_last.  Densities and CDF/survival use different tolerances.
_SNAP_ATOL_DENSITY = 1e-8  # density / PDF / joint queries
_SNAP_ATOL_CDF = 1e-6  # CDF / survival queries

# Divisor floor guarding grid interpolation / normalisation against divide-by-zero.
_DIV_FLOOR = 1e-12

# Build the inversion grid slightly past the requested quantile (safety margin).
_GRID_TARGET_CDF_MARGIN = 0.001

# Sentinel for "argument not supplied → resolve from the config" where ``None`` already
# carries a distinct meaning (e.g. ``target_cdf=None`` disables the CDF stop condition).
_USE_CI_DEFAULT: Any = object()


@dataclass(frozen=True)
class CIConfig:
    """How to compute the cumulative intensity Λ = ∫λ.

    A value object, not model state: the closed-form vs numerical choice and the
    numerical sub-choices live here rather than in control flow.  Resolution order
    is call-arg > active ``use_ci`` context > instance default (no global state).

    Attributes:
        mode: ``"closed_form"`` (analytic ``_interval_ci``) or
            ``"numerical"`` (quadrature on the intensity hooks).
        placement: numerical only — ``"interval"`` (event-knotted, P points per
            inter-event interval; events are nodes, so the trapezoid stays second-order
            accurate across the intensity jumps; default) or ``"global"`` (M uniform
            points over the whole window; fixed budget, cheap for long sequences, the
            natural choice for an event-free forecast horizon — first-order accurate
            when events fall inside the window).  The first node of an interval or
            window evaluates the right limit λ(t⁺), so a window starting at an event
            integrates the post-jump intensity.
        rule: numerical only — ``"trapezoidal"`` (deterministic linspace),
            ``"mc"`` (uniform-random mean×width) or ``"mc_trapezoidal"`` (sorted
            random + trapezoid weights).  **Default ``mc_trapezoidal``.**  WARNING:
            fixed ``trapezoidal`` nodes let a flexible-intensity neural head learn to
            hide intensity spikes between the nodes and evade the survival penalty
            during training — use ``mc``/``mc_trapezoidal``
            for those.
        n_points: per interval (``interval``) or total (``global``).
        chunk_size: eval/forecast memory knob, ``no_grad`` only (relevant to AttNHP,
            whose nodes fold through an attention encoder).  ``None`` = off.

    The ``grid_*`` fields tune the pre-computed **intensity grid**
    (:meth:`IntensityBasedTPP._build_intensity_grid` and its growth variant), used by
    predictive/eval integrals and grid-based inversion.  Raise ``grid_num_points`` /
    ``grid_points_per_unit_time`` for higher precision.

        grid_num_points: fixed grid-point count when a ``T_max`` bounds the window.
        grid_points_per_unit_time: grid density (points / unit scaled-time) when the
            grid grows to a target CDF instead.
        grid_target_cdf: stop growing the grid once the CDF reaches this.
        grid_chunk_duration: scaled-time span of each grid-growth chunk.
        grid_max_chunks: safety cap on the number of growth chunks.
    """

    mode: Literal["closed_form", "numerical"] = "numerical"
    placement: Literal["interval", "global"] = "interval"
    rule: Literal["trapezoidal", "mc", "mc_trapezoidal"] = "mc_trapezoidal"
    n_points: int = 100
    chunk_size: Optional[int] = None
    # Intensity-grid construction (predictive / eval integrals + grid inversion).
    grid_num_points: int = 200
    grid_points_per_unit_time: float = 200.0
    grid_target_cdf: float = 0.999
    grid_chunk_duration: float = 0.1
    grid_max_chunks: int = 100


@dataclass(frozen=True)
class SamplingConfig:
    """How to draw events from the process.

    Value object mirroring :class:`CIConfig`: the draw scheme and its numeric knobs
    live here rather than as magic constants inside ``sample``/inversion code.
    Resolution order is call-arg > active ``use_sampling`` context > instance default.
    The default is ``inversion`` with ``inversion_method="auto"``.

    Attributes:
        mode: ``"inversion"`` (inverse-CDF sampling, the default) or
            ``"thinning"`` (Ogata).
        inversion_method: ``"auto"`` picks per model (``closed_form`` where a
            closed-form inverter is overridden, ``newton`` for closed-form CI,
            ``grid`` for numerical CI); the other values force a path.
        newton_tol / newton_max_iters: bracketed-Newton convergence controls
            (``invert_CI`` defaults).
        bracket_width: initial Newton bracket width above ``t_last`` (a wider bracket
            shifts the Newton iterate within ``newton_tol``).
        grid_density: points/unit-time for the grid inverter.  ``None`` derives
            ``ci_config.n_points / 0.1``.
        quantile_cap: upper cap on the target CDF of a quantile / inverse-CDF draw (the
            grid is built just past it, so float32 uniform draws are never clipped).
        upper_bound / upper_bound_slack / max_attempts: Ogata-thinning knobs;
            unused by ``inversion``.  The bound is the sup of the intensity over a forward
            window (scanned from the right limit, including the knots of piecewise-linear
            models) times ``upper_bound_slack``; the window is shortened until it holds a few expected
            proposals.  A candidate whose intensity exceeds the bound raises it and the window is
            proposed again.  The draw is exact when the bound dominates the intensity.
            ``max_attempts`` counts proposals.
        degenerate_floor: ``λ_sum ≤ floor`` ⇒ uniform type fallback.
        inversion_jitter: post-``t_last`` jitter when an inverse-CDF draw lands ``< t_last``.
        quantile_* : the density-family inverse-CDF search
            (:meth:`DensityBasedTPP.time_quantile`) — bracket-doubling iters, bisection
            iters, and the initial bracket width above ``t_last``.
        thinning_* : Ogata sup-scan window — grid points and the forward window size (in
            expected events at the local rate) for ``interval_sup`` / ``global_sup``.
    """

    mode: Literal["inversion", "thinning"] = "inversion"
    # inversion-only
    inversion_method: Literal["auto", "closed_form", "newton", "grid"] = "auto"
    newton_tol: float = 1e-6
    newton_max_iters: int = 50
    bracket_width: float = 0.1
    grid_density: Optional[float] = None
    quantile_cap: float = 1.0 - 1e-9
    inversion_jitter: float = 0.1
    # density-family inverse-CDF search (time_quantile)
    quantile_bracket_grow_iters: int = 64
    quantile_bisection_iters: int = 60
    quantile_init_bracket_width: float = 1.0
    # thinning-only (Ogata)
    upper_bound: Literal["interval_sup", "global_sup"] = "interval_sup"
    upper_bound_slack: float = 1.5
    max_attempts: int = 10_000
    thinning_sup_points: int = 64
    thinning_window_events: float = 10.0
    thinning_global_window_events: float = 50.0
    # shared
    degenerate_floor: float = 1e-12


class Sample(NamedTuple):
    """Result of :meth:`TemporalPointProcess.sample`; unpacks as ``sequence, times, mark_probs``."""

    sequence: MVEventData
    """The history followed by the sampled events; ``T_obs`` is the last sampled time."""
    times: List[torch.Tensor]
    """Absolute time of each sampled event, native units, one ``(1,)`` tensor per event."""
    mark_probs: List[torch.Tensor]
    """Mark distribution ``(D,)`` at each sampled time."""


class TemporalPointProcess(nn.Module, ABC):
    """Abstract root for all temporal point processes — the family-agnostic contract.

    Subclassed by the model families: ``IntensityBasedTPP`` (the intensity harness,
    below) and ``DensityBasedTPP`` (inter-event density).  It holds what every family shares — the event-type count ``D``, the
    ``seed``, the ``SamplingConfig``, the ``terminating`` flag — and
    defines the universal predictive/likelihood/sampling contract right here:
    the abstract ``likelihood`` / ``sample`` plus the ``density_*`` / ``prob_*`` /
    ``time_*`` methods, with the mark-axis identities as fallbacks each family base
    overrides for the subset it roots.  Each family *realizes* the contract (intensity
    via λ/Λ, density via the inter-event density + mark head).

    The public methods are defined only on the family bases.  Each checks its input,
    converts native times to internal units, opens one cache scope and calls a hook that
    works in internal units; a model implements hooks only (``_intensities_at_queries``,
    ``_closed_form_ci``, ``_sample_inversion``, ``_regularization``; density family:
    ``_log_density_time_given_mark``, ``_log_prob_mark``, ``_time_mean_scaled``, ``_draw_next``, …).
    Defining a public method on a model raises ``TypeError``; the full hook table is in
    ``docs/extending.md``.  Value checks on the inputs follow :func:`torchpp.validation`.
    """

    _tpp_recorded = True  # constructor arguments are recorded for checkpoints

    _defines_contract = "all"

    likelihood_kind: Literal["exact", "none"] = "exact"
    """``"exact"``: :meth:`likelihood` is the exact log-likelihood and the trainer reports ``-loss`` per event as a
    log-likelihood. ``"none"``: the model has no likelihood and is trained and evaluated on its :meth:`loss` and on
    samples; likelihood-based evaluation refuses it."""

    @property
    def conditions_on_history(self) -> bool:
        """Whether :meth:`sample` conditions on the events of the ``ts`` it is given (``False`` for a model that
        generates whole sequences from scratch)."""
        return True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _check_contract_overrides(cls)
        init = cls.__dict__.get("__init__")
        if init is not None and not getattr(init, "_tpp_seeded", False):
            cls.__init__ = record_init(_seeded_constructor(init))

    def __init__(
        self,
        D: int,
        *,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
        )
        self.D = D
        self.seed = seed
        self.terminating = terminating
        roles = token_roles if token_roles is not None else TokenRoles()
        if not isinstance(roles, TokenRoles):
            raise TypeError(f"token_roles must be a TokenRoles, got {type(roles).__name__}.")
        self._has_origin = roles.has_origin
        self._ignored_types = roles.ignored_types
        # Time-unit scale s: the model owns time normalisation.  The public contract
        # works in native units; the computational core works in scaled units t/s.
        # Default 1.0 makes the shell a no-op.  A scalar float buffer, so it is in
        # state_dict and moves with .to(device).
        self.register_buffer("time_scale", torch.tensor(float(time_scale)))
        # True = predictable (scored and integrated), False = context type. This buffer is the
        # stored form of ``token_roles.context_types``; building it consumes no RNG.
        self.register_buffer("predictable_mask", roles.predictable_mask(D))
        # Active SamplingConfig override (set here, by ``use_sampling``, or by direct
        # assignment); ``None`` lets the ``sampling_config`` property derive the family
        # default via :meth:`_default_sampling_config`.  Sampling is universal, so the
        # override + its resolution plumbing live on the root (CIConfig, being an
        # intensity-realization knob, stays on ``IntensityBasedTPP``).
        self._sampling_config_override: Optional[SamplingConfig] = sampling_config

    @property
    def token_roles(self) -> TokenRoles:
        """The model's :class:`TokenRoles` (origin regime, context and ignored types)."""
        context = (~self.predictable_mask).nonzero(as_tuple=True)[0].tolist()
        return TokenRoles(has_origin=self._has_origin, context_types=context, ignored_types=self._ignored_types)

    @token_roles.setter
    def token_roles(self, roles: TokenRoles) -> None:
        self._has_origin = roles.has_origin
        self._ignored_types = roles.ignored_types
        self.predictable_mask.copy_(roles.predictable_mask(self.D).to(self.predictable_mask.device))

    @property
    def has_origin(self) -> bool:
        """Whether time 0 is a meaningful origin (``token_roles.has_origin``)."""
        return self._has_origin

    @has_origin.setter
    def has_origin(self, value: bool) -> None:
        self._has_origin = bool(value)

    # =========================================================================
    # Time-unit shell — scaled core, native shell
    # =========================================================================
    # The public contract methods accept/return native-unit times; the entire
    # computational machinery operates in scaled units t/s.  These helpers do the
    # normalise-in / de-normalise-out at the boundary; with s = 1 they are no-ops.

    def _scaled_ts(self, ts: BatchedMVEventData) -> BatchedMVEventData:
        """The event batch in internal (scaled) time units: every time field ÷ s.

        Inside a cache scope the same ``ts`` object maps to the same scaled object, so
        values cached on the scaled batch are shared by every query of one public call.
        """
        return cached(self, "scaled", ts, lambda: ts.rescale_time(1.0 / float(self.time_scale)))

    @contextmanager
    def conditioned_on(self, ts) -> Iterator[None]:
        """Share one computation of the history ``ts`` across several public calls.

        Inside the block, every query on the same ``ts`` object reuses the encoder
        output (neural models) and other batch-dependent intermediates::

            with model.conditioned_on(batch):
                p = model.density_joint(t, batch)
                m = model.time_mean(batch)

        Outputs are identical with or without the block in ``eval()`` mode (or for any deterministic
        forward pass); it only saves computation. In ``train()`` mode with dropout, calls in the block
        share one dropout draw, where calls outside it draw fresh masks. Editing
        or reassigning the batch's times, types, ``T_obs`` or covariates, switching
        ``train()``/``eval()``, updating weights or buffers, or changing the grad mode inside
        the block recomputes rather than reusing a stale value.
        """
        with cache_scope():
            yield

    def _to_internal_time(self, ts: MVEventData) -> MVEventData:
        """Single-sequence history in scaled units (for the samplers)."""
        return ts.rescale_time(1.0 / float(self.time_scale))

    def _to_internal(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Native time(s) ``t`` (queries, ``T``, ``T_low``) in internal units.

        Rounded exactly as :meth:`_scaled_ts` rounds the event times of ``ts`` (same
        factor, same dtype), so a native time equal to an event time maps to the same
        internal value.  Otherwise a tied event can look strictly earlier than its target.
        The result keeps ``t``'s dtype; its resolution is that of the data.
        """
        factor = 1.0 / float(self.time_scale)
        if factor == 1.0:
            return t
        return (t.to(ts.time_points.dtype) * factor).to(t.dtype)

    def _to_native_sample(self, out_ts: MVEventData, time_samples: list):
        """De-scale a sampler's returned sequence and absolute sample times back to native units."""
        s = self.time_scale
        if float(s) == 1.0:
            return out_ts, time_samples
        T_obs = getattr(out_ts, "T_obs", None)
        out_ts = MVEventData(
            out_ts.time_points * s,
            out_ts.event_types,
            covariates=out_ts.covariates,
            T_obs=None if T_obs is None else float(T_obs) * float(s),
        )
        return out_ts, [t * s for t in time_samples]

    # =========================================================================
    # SamplingConfig plumbing (resolution order: call-arg > use_sampling > default)
    # =========================================================================

    def _default_sampling_config(self) -> SamplingConfig:
        """Per-family default SamplingConfig.

        The default is the ``inversion`` sampler; a family whose
        natural sampler is thinning may override this."""
        return SamplingConfig()

    @property
    def sampling_config(self) -> SamplingConfig:
        """Active SamplingConfig: explicit override if set, else the per-family default."""
        return self._sampling_config_override if self._sampling_config_override is not None else self._default_sampling_config()

    @sampling_config.setter
    def sampling_config(self, cfg: Optional[SamplingConfig]) -> None:
        self._sampling_config_override = cfg

    @contextmanager
    def use_sampling(self, cfg: SamplingConfig) -> Iterator[None]:
        """Temporarily force a SamplingConfig for a block (the sampling twin of ``use_ci``).

        Resolution is call-arg > this context > instance default, so wrapping a draw
        loop in ``with model.use_sampling(cfg):`` redirects every ``sample`` /
        inversion call inside without touching model internals.
        """
        prev = self._sampling_config_override
        self._sampling_config_override = cfg
        try:
            yield
        finally:
            self._sampling_config_override = prev

    # =========================================================================
    # Universal predictive / likelihood / sampling contract
    # =========================================================================
    #
    # The next-event decomposition, named uniformly: ``density_*`` for the
    # continuous time axis, ``prob_*`` for the discrete mark axis.  Every method
    # takes ``log: bool = True`` (log-space is the implemented primitive; ``log=False``
    # returns the ``exp``) and accepts time queries of shape ``(B,)`` or ``(B, Q)``.
    #
    # Only ``likelihood`` and ``sample`` are hard-universal (abstract).  The rest are
    # fallbacks expressing the decomposition identities; each *family base* overrides
    # the subset it roots and inherits the others.  ``density_joint`` is the
    # hub: rooted by the intensity family (λ_m·S) or derived exactly (p(t)·p(m|t)).

    @abstractmethod
    def likelihood(
        self, ts: BatchedMVEventData, T: Optional[torch.Tensor] = None, *, log: bool = True
    ) -> torch.Tensor:
        """Log-likelihood of each sequence over its observation window.

        Args:
            ts: Batched event sequences.
            T: End of the observation window per sequence, ``(B,)``. Defaults to ``ts.T_obs``.
            log: Return the log-likelihood (default) or its ``exp``.

        Returns:
            ``(B,)`` tensor: the summed log-likelihood of each sequence, in native time units.
        """
        raise NotImplementedError

    @abstractmethod
    def loss(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-sequence training objective ``(B,)`` that the trainer minimises — abstract.

        The root makes no assumption about *how* a model trains.
        :class:`AutoregressiveTPP` defines it as ``-likelihood`` (the intensity/density
        families); models with another training objective override it directly.  The trainer sums/normalises this per event
        and adds :meth:`regularization`.
        """
        raise NotImplementedError

    @_scoped_entry
    def regularization(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Scalar training penalty added to the reduced :meth:`loss` (``0`` by default).

        Receives ``ts`` so an override can scale the penalty to the batch (e.g. by
        sequence length or event count).  Kept separate from :meth:`loss` so it is not
        normalised per event.  Models with a regulariser (e.g. spline smoothness)
        override this.
        """
        return self._regularization(ts)

    def _regularization(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Hook behind :meth:`regularization`; ``0`` unless a model adds a penalty."""
        return self.time_scale.new_zeros(())

    @abstractmethod
    def sample(self, ts=None, num_steps: int = 1, rng=None, sampling_config=None, t_max=None) -> "Sample":
        """Generate events by sampling from the process; returns a :class:`Sample`.

        ``ts`` is the conditioning history to roll forward from.  ``None`` (or an empty
        history) means *unconditional* generation, which is only defined for a model that
        learned the first-event distribution (``has_origin=True``); a condition-on-first
        model (``has_origin=False``) must be seeded with a non-empty history — see
        :meth:`_resolve_sample_history`.
        """
        raise NotImplementedError

    @staticmethod
    def _single_sequence(ts, role: str, hint: str = ""):
        """``ts`` as one ``MVEventData``: a one-row batch is unwrapped, a larger one raises ``ValueError``.

        ``role`` completes ``"sample() <role>; got a batch of N."`` and ``hint`` is appended to it.
        Anything else (``None``, an ``MVEventData``) is returned unchanged.
        """
        if isinstance(ts, BatchedMVEventData):
            if ts.time_points.shape[0] != 1:
                raise ValueError(f"sample() {role}; got a batch of {ts.time_points.shape[0]}.{hint}")
            return ts.to_sequences()[0]
        return ts

    def _resolve_sample_history(self, ts: Optional[MVEventData]) -> MVEventData:
        """Validate + normalise the sampling seed history.

        Unconditional generation (``ts`` is ``None`` or empty) draws the first event from
        the model's learned "before any event" state, which exists only for
        ``has_origin=True``.  For a ``has_origin=False`` (condition-on-first) model that
        state is untrained — sampling from it would silently emit an uncalibrated first
        event — so an empty seed is rejected.  To sample such a model unconditionally, draw
        a seed (e.g. from the empirical first-event distribution) and pass it in as ``ts``.

        Returns a concrete (possibly empty) :class:`MVEventData` on the model's device to
        roll forward from.
        """
        ts = self._single_sequence(
            ts, "rolls one sequence forward", hint=" Pass an MVEventData or a one-row batch."
        )
        is_empty = ts is None or ts.time_points.numel() == 0
        if is_empty and not self.has_origin:
            raise ValueError(
                "Unconditional sampling (ts=None or an empty history) is undefined for a "
                "condition-on-first model (has_origin=False): it never learned p(first event). "
                "Pass a non-empty history to condition on — e.g. draw a seed from the "
                "empirical first-event distribution and pass it in as ts."
            )
        if ts is None:
            dev = self.time_scale.device
            ts = MVEventData(
                torch.zeros(0, dtype=torch.float64, device=dev),
                torch.zeros(0, dtype=torch.long, device=dev),
            )
        return ts

    # -- density_joint hub + exact mark-axis fallbacks ----------------------

    @_checked_entry
    def density_joint(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(t, m | H) — the joint next-event density over (time, mark).  ``(B,[Q,]D)``.

        Fallback (for families rooting the pair): ``p(t)·p(m|t)``.  The intensity
        family roots this directly as ``λ_m(t)·S(t)``.
        """
        lt = self.density_time(t, ts, log=True)  # (B,[Q])
        lc = self.prob_mark_given_time(t, ts, log=True)  # (B,[Q,]D)
        lj = lt.unsqueeze(-1) + lc
        return lj if log else lj.exp()

    @_checked_entry
    def density_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(t | H) = Σ_m p(t, m | H) — the time-marginal density.  ``(B,[Q])``. Exact."""
        if log:
            return torch.logsumexp(self.density_joint(t, ts, log=True), dim=-1)
        return self.density_joint(t, ts, log=False).sum(dim=-1)

    @_checked_entry
    def prob_mark_given_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(m | t, H) = p(t, m) / p(t) — the conditional mark distribution.  ``(B,[Q,]D)``. Exact."""
        lr = self.density_joint(t, ts, log=True) - self.density_time(t, ts, log=True).unsqueeze(-1)
        return lr if log else lr.exp()

    @_checked_entry
    def density_time_given_mark(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(t | m, H) = p(t, m) / p(m) — the mark-conditional time density.  ``(B,[Q,]D)``."""
        lj = self.density_joint(t, ts, log=True)  # (B,[Q,]D)
        lpm = self.prob_mark(ts, log=True)  # (B, D)
        lr = lj - (lpm.unsqueeze(1) if lj.dim() == 3 else lpm)
        return lr if log else lr.exp()

    # -- integrated quantities (family-specific; overridden by every family) --

    @_checked_entry
    def prob_mark(self, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(m | H) — the mark marginal, integrated over the next-event time.  ``(B, D)``."""
        raise NotImplementedError(f"{type(self).__name__} must implement prob_mark.")

    @_checked_entry
    def survival_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """S(t) = P(t_next ≥ t | H) — the survival function.  ``(B,[Q])``."""
        raise NotImplementedError(f"{type(self).__name__} must implement survival_time.")

    @_checked_entry
    def cdf_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """P(t_next < t | H) = 1 − S(t) — the time CDF.  ``(B,[Q])``."""
        raise NotImplementedError(f"{type(self).__name__} must implement cdf_time.")

    @_checked_entry
    def time_mean(self, ts: BatchedMVEventData) -> torch.Tensor:
        """E[t_next | H] — the expected next-event time.  ``(B,)``."""
        raise NotImplementedError(f"{type(self).__name__} must implement time_mean.")

    @_checked_entry
    def time_quantile(self, u, ts: BatchedMVEventData) -> torch.Tensor:
        """Inverse time CDF: t such that P(t_next < t | H) = u (median = ``u=0.5``).  ``(B,)``."""
        raise NotImplementedError(f"{type(self).__name__} must implement time_quantile.")

    # =========================================================================
    # Termination helpers (delegate to data-level free functions)
    # =========================================================================
    # The model carries the ``terminating``/``D`` config; the computation is a pure
    # function of the event data (in ``utils/event_data.py``).  Kept as methods so
    # every family and the existing call-sites reach them uniformly via ``self``.

    def _get_termination_mask(self, ts: BatchedMVEventData, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Boolean ``(B, D)``: True where a type has NOT occurred (before ``t`` if given)."""
        return _termination_mask(ts, self.D, self.terminating, t=t)

    def _terminated_mask(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-query termination mask ``(B, Q, D)`` — the multi-query analogue."""
        return _terminated_query_mask(query_times, ts, self.D, self.terminating)

    def _get_termination_times(self, ts: BatchedMVEventData) -> torch.Tensor:
        """First-occurrence time per type (``inf`` where a type never occurred).  ``(B, D)``."""
        return _termination_times(ts, self.D, self.terminating)

    def _has_repeated_event_types(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Boolean ``(B,)``: True where a sequence repeats a PREDICTABLE event type.

        Context/``<bos>`` types are outside the competing-risks set, so a repeated
        context type is not the impossible-event case and never trips the terminating
        ``-inf`` gate.  Under the default all-True ``predictable_mask`` this is every
        type (inert).
        """
        return _has_repeated_event_types_fn(ts, self.D, self.predictable_mask)

    # =========================================================================
    # Role/origin mask
    # =========================================================================

    def _scored_mask(self, ts: BatchedMVEventData) -> torch.Tensor:
        """``(B, L)`` bool: the scored events (see :func:`~torchpp.utils.event_data.scored_event_mask`)."""
        return _scored_event_mask(ts, self.predictable_mask, self.has_origin)


class AutoregressiveTPP(TemporalPointProcess):
    """Autoregressive TPP whose likelihood factorizes over events.

        log L = Σ_i log p(event_i | H_i) + log S(T)

    Both model families are autoregressive in this sense — the intensity family via
    ``λ_m·S`` and the density family via ``p·S`` — so they share one likelihood
    skeleton here.  A subclass supplies the per-event conditional through
    :meth:`_log_prob_events` (in scaled units); :meth:`likelihood` and the default
    :meth:`loss` (= ``−likelihood``) are derived from it.
    """

    _defines_contract = "all"

    def __init_subclass__(cls, **kwargs):
        """Fail-fast root-sufficiency guard for the AR next-event decomposition.

        The joint ``p(t, m)`` factors three equivalent ways; a concrete autoregressive
        family must root one of them, else the fallbacks recurse forever.  All three are
        accepted (privileging one would be arbitrary):

        * ``density_joint`` directly;
        * time-first ``p(t)·p(m | t)`` — ``{density_time, prob_mark_given_time}``;
        * mark-first ``p(m)·p(t | m)`` — ``{prob_mark, density_time_given_mark}``.

        Rejected at class-definition time (mirrors the intensity-hook guard on
        ``IntensityBasedTPP``).  Lives here, not on the root, so a non-autoregressive model
        that provides its own ``likelihood`` is not forced into any decomposition.  Abstract intermediate bases are skipped.
        """
        super().__init_subclass__(**kwargs)
        if inspect.isabstract(cls):
            return
        root = TemporalPointProcess
        roots_joint = cls.density_joint is not root.density_joint
        roots_time_first = (
            cls.density_time is not root.density_time
            and cls.prob_mark_given_time is not root.prob_mark_given_time
        )
        roots_mark_first = (
            cls.prob_mark is not root.prob_mark
            and cls.density_time_given_mark is not root.density_time_given_mark
        )
        if not (roots_joint or roots_time_first or roots_mark_first):
            raise TypeError(
                f"{cls.__name__} must root the next-event joint density: either "
                "density_joint, or a full factor pair — {density_time, prob_mark_given_time} "
                "(time-first) or {prob_mark, density_time_given_mark} (mark-first)."
            )

    def _last_event_time(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Padding-aware time of the last observed (real) event per sequence.  ``(B,)`` (0 for empty).

        Unlike ``ts.last_event_time`` this uses ``real_counts`` (the event mask), so a batch padded
        with dummy timestamps still measures the inter-event time from the true last event —
        keeping the density contract padding-invariant.
        """
        tp = ts.time_points  # (B, L)
        B = tp.shape[0]
        if tp.shape[1] == 0:
            return torch.zeros(B, dtype=tp.dtype, device=tp.device)
        tp0 = torch.cat([torch.zeros(B, 1, dtype=tp.dtype, device=tp.device), tp], dim=1)  # (B, L+1)
        return tp0.gather(1, ts.real_counts.unsqueeze(1)).squeeze(1)  # (B,) = t at index real_counts-1

    def _forecast_origin(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Start of the forecast window: the end of observation ``T_obs``.  ``(B,)``.

        Equals the last event time unless the history was observed beyond it; the
        predictive contract and the samplers then condition on no event in
        ``(t_last, T_obs]``.
        """
        return torch.maximum(ts.T_obs.to(ts.time_points.dtype), self._last_event_time(ts))

    @abstractmethod
    def _log_prob_events(self, ts_scaled: BatchedMVEventData, T_scaled: torch.Tensor) -> torch.Tensor:
        """Scaled-unit autoregressive log-density ``Σ_i log p(event_i | H_i) + log S(T | H_last)`` ``(B,)``, in SCALED units (the native-unit −log s Jacobian is applied by ``likelihood``)."""
        raise NotImplementedError

    @_checked_entry
    def num_scored_events(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Number of scored events per sequence ``(B,)``.

        These are the events whose density enters :meth:`likelihood`: real events of
        predictable types, excluding the first event (and events tied with it) when the
        model has no origin. Divide a summed log-likelihood by this count to get the
        per-event log-likelihood that training, validation and evaluation report.
        """
        return self._scored_mask(ts).sum(dim=1)

    @_checked_entry
    def likelihood(
        self, ts: BatchedMVEventData, T: Optional[torch.Tensor] = None, *, log: bool = True
    ) -> torch.Tensor:
        """Log-likelihood of each sequence over its observation window.

        For each sequence this is the sum over scored events of the log-density of the next
        event given its history, plus the log-survival of the censored tail after the last
        event:

        ``Σ_{i scored} log p(t_i, m_i | H_i) + log S(T | H_N)``.

        Scored events are the real events of predictable types; without an origin the first
        event (and events tied with it) is conditioned on instead (:meth:`num_scored_events`).
        Values are in native time units. Divide by :meth:`num_scored_events` for the
        per-event log-likelihood that training and evaluation report.

        Args:
            ts: Batched event sequences, padded to ``(B, L)``.
            T: End of the observation window per sequence, ``(B,)``; must be at or after the last
                event. Defaults to ``ts.T_obs``.
            log: Return the log-likelihood (default) or its ``exp``, which underflows for long
                sequences.

        Returns:
            ``(B,)`` tensor of summed log-likelihoods.

        Raises:
            ValueError: If ``T`` lies before a sequence's last event.
        """
        if T is None:
            T = ts.T_obs
        if is_validating() and not bool((T >= self._last_event_time(ts)).all()):
            raise ValueError("Likelihood is only defined for T >= the last event time.")
        s = self.time_scale
        ts_s = self._scaled_ts(ts)
        log_lik = self._log_prob_events(ts_s, self._to_internal(T, ts))  # (B,)
        n_events = self._scored_mask(ts).sum(dim=1).to(log_lik.dtype)  # (B,)
        log_lik = log_lik - n_events * torch.log(s)
        return log_lik if log else torch.exp(log_lik)

    # -- training objective ---------------------------------------------------

    _objective: str = "mle"
    _objective_kwargs: dict = {}
    _force_mle: bool = False

    def _objective_table(self) -> Mapping[str, ObjectiveSpec]:
        """The objectives other than ``"mle"`` this model offers, by name; the family decides which."""
        return {}

    def _objective_spec(self, name: str) -> Optional[ObjectiveSpec]:
        """The :class:`~torchpp.tpp.objectives.ObjectiveSpec` of ``name``; ``None`` for ``"mle"`` and unknown names."""
        return self._objective_table().get(name)

    @contextmanager
    def likelihood_objective(self) -> Iterator[None]:
        """Within the block :meth:`loss` is the negative log-likelihood whatever objective is set."""
        prev, self._force_mle = self._force_mle, True
        try:
            yield
        finally:
            self._force_mle = prev

    @property
    def objective(self) -> str:
        """Name of the training objective behind :meth:`loss` (``"mle"`` unless :meth:`set_objective` chose another)."""
        return self._objective

    def set_objective(self, name: str = "mle", **kwargs) -> None:
        """Select the training objective that :meth:`loss` returns.

        ``"mle"`` (default) is the negative log-likelihood. Intensity-based models also offer
        ``"nce"`` and ``"score_matching"``, which avoid the cumulative intensity (see
        :mod:`torchpp.tpp.objectives` for their definitions and options);
        :class:`~torchpp.tpp.neural.QuantileTPP` offers ``"crps"``. Validation and test metrics
        (:meth:`likelihood`) are unaffected.

        Args:
            name: Objective name.
            **kwargs: Objective options; ``"mle"`` takes none.

        Raises:
            ValueError: For an unknown name or unknown options.
        """
        table = self._objective_table()
        owner = None if table is OBJECTIVES else type(self).__name__
        self._objective_kwargs = validate_objective(name, kwargs, table, owner=owner, model=self)
        self._objective = name

    @_checked_entry
    def loss(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-sequence training objective ``(B,)``: ``-likelihood`` unless :meth:`set_objective` chose another."""
        if self._objective == "mle" or self._force_mle:
            return -self.likelihood(ts)
        return self._objective_table()[self._objective].fn(self, ts, **self._objective_kwargs)

    # -- query times ------------------------------------------------------------

    def _prep_query_time(self, t: torch.Tensor, ts: BatchedMVEventData, atol: float) -> torch.Tensor:
        """Cast to double, snap near-origin queries onto the forecast origin, check ``t ≥ origin``.

        Shared by the density/survival methods; ``atol`` is the near-boundary snap
        tolerance (densities and CDF/survival use different values).  Queries start at
        the forecast origin (``T_obs``, at least the last event).  Handles ``(B,)`` and
        ``(B, Q)`` queries.
        """
        t = t.double()
        mx = self._forecast_origin(ts).double()  # (B,)
        mx_b = mx.unsqueeze(1) if t.dim() == 2 else mx
        close = torch.abs(t - mx_b) < atol
        t = torch.where(close, mx_b.expand_as(t), t)
        if is_validating() and not bool((t >= mx_b).all()):
            raise ValueError("Predictive densities are only defined for t >= T_obs (the last event by default).")
        return t

    # -- sampling ---------------------------------------------------------------

    @_scoped_entry
    @torch.no_grad()
    def sample(
        self,
        ts: Optional[MVEventData] = None,
        num_steps: int = 1,
        rng: Optional[torch.Generator | int] = None,
        sampling_config: Optional[SamplingConfig] = None,
        t_max: Optional[float] = None,
    ) -> Sample:
        """
        Generate new events by sampling from the temporal point process.

        The draw scheme is set by :class:`SamplingConfig` (resolution order call-arg
        > ``use_sampling`` context > instance default).  The intensity family draws by
        inverse-CDF sampling (default) or Ogata thinning; the density family draws each
        event directly from its density and mark head.

        For terminating processes, sampling stops when all event types have occurred.

        Args:
            ts: Initial event history (single sequence, not batched)
            num_steps: Number of events to generate (for terminating: min(num_steps, remaining types))
            rng: Random number generator or seed for reproducibility
            sampling_config: Optional per-call SamplingConfig override.
            t_max: Optional stop time in native units.  Sampling ends when the next event
                would fall strictly after ``t_max``; that event is discarded, so every
                returned event has time ``<= t_max``.  ``num_steps`` remains a cap.  ``None``
                applies no time limit.  With the same ``rng`` the result equals the unlimited
                draw cut at ``t_max``.

        Returns:
            :class:`Sample` ``(sequence, times, mark_probs)``: the history with the sampled
            events appended, their absolute times (native units) and the mark distribution
            at each sampled time. Fewer than ``num_steps`` events are returned when a
            terminating process has used up its types or the next event has no finite time.
        """
        # Resolve the config (call-arg > active context > instance default) and keep it active
        # so the samplers, which read self.sampling_config, honour a per-call override.  The
        # draw runs in scaled time; the returned event times are converted back (× s).
        ts = self._resolve_sample_history(ts)
        cfg = sampling_config if sampling_config is not None else self.sampling_config
        ts_internal = self._to_internal_time(ts)
        t_max_internal = None if t_max is None else float(t_max) / float(self.time_scale)
        with self.use_sampling(cfg):
            out_ts, times, dists = self._sample_scaled(
                ts_internal, num_steps=num_steps, rng=rng, cfg=cfg, t_max=t_max_internal
            )
        out_ts, times = self._to_native_sample(out_ts, times)
        return Sample(out_ts, times, dists)

    def _sample_scaled(
        self,
        ts: MVEventData,
        num_steps: int,
        rng: Optional[torch.Generator | int],
        cfg: SamplingConfig,
        t_max: Optional[float],
    ) -> Tuple[MVEventData, List[torch.Tensor], List[torch.Tensor]]:
        """Draw the events in scaled time (``t_max`` too): the family's sampler; returns ``(sequence, times, mark_probs)``."""
        raise NotImplementedError

    def _rollout(
        self,
        ts: MVEventData,
        num_steps: int,
        rng: Optional[torch.Generator | int],
        draw: Callable[[MVEventData, BatchedMVEventData, Optional[torch.Generator]], Optional[tuple]],
        *,
        cast_times: bool = False,
    ) -> Tuple[MVEventData, List[torch.Tensor], List[torch.Tensor]]:
        """Append up to ``num_steps`` events, each drawn by ``draw(ts, batched, rng)`` (scaled time).

        ``draw`` returns ``(t (1,), type_idx (1,), mark_probs (D,))`` for the next event after
        the current history ``ts`` (``batched`` is its batch-of-1 view), or ``None`` to stop (no
        event can occur, or it would fall past the caller's time limit).  The loop also stops
        once a terminating process has used up its types.  An ``int`` ``rng`` seeds a device
        generator; ``None`` falls through to the global RNG, so repeated calls draw fresh samples
        (a fresh default-seeded ``torch.Generator()`` would replay one trajectory).  With
        ``cast_times`` the time appended to the history is cast to the history's dtype (the
        returned ``times`` keep the drawn dtype); otherwise the history takes the promoted dtype.
        """
        if isinstance(rng, int):
            rng = torch.Generator(device=ts.time_points.device).manual_seed(rng)
        T_obs = getattr(ts, "T_obs", None)
        time_samples: List[torch.Tensor] = []
        dist_samples: List[torch.Tensor] = []
        mark = step_mark()  # forget each step's history once the next step starts
        for _ in range(num_steps):
            drop_since(mark)
            batched = single_batch(ts)
            if self.terminating and self._get_termination_mask(batched)[0].sum().item() == 0:
                break  # all types have occurred
            drawn = draw(ts, batched, rng)
            if drawn is None:
                break
            t_next, type_idx, dist = drawn
            time_samples.append(t_next)
            dist_samples.append(dist)
            t_new = t_next.reshape(1)
            new_time_points = torch.cat([ts.time_points, t_new.to(ts.time_points.dtype) if cast_times else t_new], dim=0)
            ts = MVEventData(
                new_time_points,
                torch.cat([ts.event_types, type_idx.reshape(1)], dim=0),
                covariates=ts.covariates,
                T_obs=extend_T_obs(T_obs, new_time_points),
            )
        return ts, time_samples, dist_samples


    def _observation_start(self, ts: BatchedMVEventData) -> Optional[torch.Tensor]:
        """Start ``(B,)`` of each sequence's observation window ``[start, T]``, in the units of ``ts``; ``None`` with an origin.

        A model with an origin (``<bos>`` at time 0) observes from 0 (``None``). A condition-on-first
        model observes from its first event (0 for an empty row), so the likelihood, the noise window
        of NCE and the type counts all share one window. Reads only ``time_points`` and ``event_mask``,
        so it serves native and scaled batches.
        """
        if self.has_origin or ts.time_points.shape[1] == 0:
            return None
        # Real events are front-loaded and time-sorted: the first event where the row has one, else 0.
        # An empty row then carries only the survival over [0, T] and never start > T.
        first = ts.time_points[:, 0]
        return torch.where(ts.event_mask[:, 0], first, torch.zeros_like(first))

    def _finite_queries(self, t: torch.Tensor, ts: BatchedMVEventData):
        """Replace ``+inf`` queries by the forecast origin; returns ``(t, mask of +inf)`` (mask ``None`` if none)."""
        at_inf = torch.isposinf(t)
        if not bool(at_inf.any()):
            return t, None
        origin = self._forecast_origin(ts).to(t.dtype)
        origin = origin.unsqueeze(1).expand_as(t) if t.dim() == 2 else origin
        return torch.where(at_inf, origin, t), at_inf

    def _no_next_event(self, ts: BatchedMVEventData) -> torch.Tensor:
        """``(B,)`` bool: terminating rows in which every predictable type has occurred."""
        if not self.terminating:
            return torch.zeros(ts.time_points.shape[0], dtype=torch.bool, device=ts.time_points.device)
        active = self._get_termination_mask(ts) & self.predictable_mask  # (B, D)
        return ~active.any(dim=-1)


# The families live in private modules that import this one for the shared base and the config
# objects; they are re-exported here, so ``torchpp.tpp.base_tpp`` stays the import path.
from ._intensity_family import IntensityBasedTPP  # noqa: E402
from ._density_family import DensityBasedTPP  # noqa: E402
from ._generative_family import GenerativeTPP  # noqa: E402

TemporalPointProcess.__init__ = _seeded_constructor(TemporalPointProcess.__init__)

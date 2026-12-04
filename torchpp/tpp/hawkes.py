"""Hawkes processes: a baseline plus kernels triggered by past events.

``HawkesProcess`` sums a baseline module and a kernel module,
:math:`\\lambda_d(t) = \\mu_d(t) + \\sum_{t_i < t} \\phi_{d,m_i}(t - t_i)`, so the cumulative
intensity is closed-form when both modules have one. ``InhibitiveHawkesProcess`` lets the
kernels be negative and applies a positivity map to the sum (numerical cumulative intensity).
The concrete classes pair one baseline (constant, log-linear, spline, piecewise) with one kernel
(exponential, spline, piecewise, MLP); ``baseline_values``, ``kernel_values`` and
``branching_matrix`` read a fitted model in native units.
"""
from typing import Optional, Tuple
import warnings

import torch
import torch.nn.functional as F

from . import _inspection
from .base_tpp import CIConfig, IntensityBasedTPP, SamplingConfig
from ..utils.event_data import BatchedMVEventData, DatasetStats, TokenRoles
from ..modules.covariates import CovariateBaseline, CovariateEncoder
from ..modules.structure_penalty import StructurePenalty, penalty_value
from ..modules.intensity import (
    BaselineIntensityModule,
    KernelIntensityModule,
    ConstantBaselineParams,
    ConstantBaselineModule,
    LogLinearBaselineParams,
    LogLinearBaselineModule,
    SplineBaselineParams,
    SplineBaselineModule,
    PiecewiseConstantBaselineParams,
    PiecewiseConstantBaselineModule,
    ExpKernelParams,
    ExpKernelModule,
    SplineKernelParams,
    SplineKernelModule,
    PiecewiseConstantKernelParams,
    PiecewiseConstantKernelModule,
    MLPKernelModule,
    MLPSplineKernelModule,
    LowRankExpKernelModule,
    LowRankExpKernelParams,
)

# ---------------------------------------------------------------------------
# Links (positivity maps of the inhibitive models)
# ---------------------------------------------------------------------------

#: Valid ``link`` names for inhibitive Hawkes processes.
VALID_LINKS: list[str] = ["softplus", "relu", "exp"]


def _link_arg(link, clamping_fn):
    """``link``, or the deprecated ``clamping_fn`` when that is given."""
    if clamping_fn is None:
        return link
    warnings.warn("`clamping_fn` is deprecated; use `link`.", DeprecationWarning, stacklevel=3)
    return clamping_fn


def resolve_link(name: str):
    """Return the callable corresponding to a link name.

    Args:
        name: One of ``"softplus"``, ``"relu"``, ``"exp"``.

    Returns:
        A callable ``f: Tensor → Tensor`` that maps any real input to ℝ≥0.

    Raises:
        ValueError: For unknown names.
    """
    name = name.lower()
    if name == "softplus":
        return F.softplus
    elif name == "relu":
        return F.relu
    elif name == "exp":
        return torch.exp
    else:
        raise ValueError(f"Unknown link '{name}'. Valid choices: {VALID_LINKS}")


def _link_name(link) -> Optional[str]:
    """Name of a link given as a string or one of the registered callables (``None`` if additive)."""
    if link is None or isinstance(link, str):
        return None if link is None else link.lower()
    for name in VALID_LINKS:
        if resolve_link(name) is link:
            return name
    return getattr(link, "__name__", "custom")


def _kernel_seed(seed: Optional[int]) -> Optional[int]:
    """Seed of the kernel module: one after the baseline's, so the two draw different weights."""
    return seed + 1 if seed is not None else None


class HawkesProcess(IntensityBasedTPP):
    """Hawkes process built from a baseline module and a kernel module.

    .. math::
        \\lambda_d(t) = g\\Big(\\mu_d(t) + \\sum_{t_i < t} \\phi_{d,m_i}(t - t_i)\\Big)

    With ``link=None`` (``g`` the identity) the process is additive: the kernels must be
    non-negative and the cumulative intensity is closed-form when both modules have one.
    With a link (``"softplus"``, ``"relu"``, ``"exp"`` or a callable) the kernels may be
    negative (inhibition); the link makes the sum positive, and the cumulative intensity is
    integrated numerically.

    The named classes below pair one baseline with one kernel; any other pairing is
    ``HawkesProcess(baseline, kernel, D, link=...)``.

    Args:
        baseline: Baseline module (history-free part).
        kernel: Kernel module (the effect of past events).
        D: Number of event types.
        link: Positivity map applied to the sum, or ``None`` for an additive process.
    """

    _defines_contract = ("baseline_values", "kernel_values", "branching_matrix")

    def __init__(
        self,
        baseline: BaselineIntensityModule,
        kernel: KernelIntensityModule,
        D: int,
        *,
        link=None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )
        self.baseline = baseline
        self.kernel = kernel
        self.link_name = _link_name(link)
        self.link_fn = resolve_link(link) if isinstance(link, str) else link
        self.structure_penalty: Optional[StructurePenalty] = None

        if self.baseline.D != D or self.kernel.D != D:
            raise ValueError(f"baseline (D={self.baseline.D}) and kernel (D={self.kernel.D}) must both have D={D}.")
        if self.link_fn is None:
            for name, module in (("baseline", baseline), ("kernel", kernel)):
                if not getattr(module, "constrained", True):
                    raise ValueError(
                        f"An additive HawkesProcess (link=None) needs a non-negative {name}; "
                        f"{type(module).__name__} is unconstrained. Pass link='softplus' (or another link)."
                    )

    @property
    def is_additive(self) -> bool:
        """True without a link: λ is the plain sum of baseline and kernel terms."""
        return self.link_fn is None

    def _apply_link(self, raw: torch.Tensor) -> torch.Tensor:
        return raw if self.link_fn is None else self.link_fn(raw)

    def _default_ci_config(self) -> CIConfig:
        """Closed form for additive processes. With a link the clamped sum may kink inside an
        interval, so it is integrated over the whole window (global placement)."""
        if self.is_additive:
            return super()._default_ci_config()
        return CIConfig("numerical", "global", "mc_trapezoidal", n_points=100)

    def baseline_values(self, t) -> torch.Tensor:
        """Baseline ``μ_d(t)`` at native times ``t`` ``(Q,)``.  ``(Q, D)``.

        A rate in native units for additive processes; with a link, the pre-link term
        (``λ_d = link(μ_d + Σ φ) / time_scale``).
        """
        return _inspection.baseline_values(self, t, rate_scale=self.is_additive)

    def kernel_values(self, dt) -> torch.Tensor:
        """Kernel ``φ_{d,j}(Δt)`` at native lags ``dt`` ``(Q,)``.  ``(Q, D, D)``, ``[q, target d, source j]``.

        Additive: the rate added to type ``d`` at lag ``Δt`` after a type-``j`` event (the layout
        of the exponential kernel's ``alpha``). With a link: the signed pre-link term.
        """
        return _inspection.kernel_values(self, dt, rate_scale=self.is_additive)

    def branching_matrix(self, t_max=None) -> torch.Tensor:
        """``∫_0^∞ φ_{d,j}`` over native lags.  ``(D, D)``, ``[target, source]``.

        Additive: the expected number of type-``d`` events triggered by one type-``j`` event.
        With a link: the signed integral of the pre-link term, not an offspring count. Kernels
        without a closed-form integral need ``t_max`` (native units).
        """
        return _inspection.branching_matrix(self, rate_scale=self.is_additive, t_max=t_max)

    @property
    def _smooth_in_time(self) -> bool:
        """Smooth only if both the baseline and the kernel module are."""
        baseline, kernel = self._modules.get("baseline"), self._modules.get("kernel")
        return all(m is None or m.smooth_in_time for m in (baseline, kernel))

    def transform_params(self) -> Tuple[torch.Tensor, ...]:
        """Constrained parameters ``(*baseline_params, *kernel_params)``."""
        return (*self.baseline.transform_params(), *self.kernel.transform_params())

    def set_structure_penalty(
        self,
        kind: Optional[str],
        lam: float = 0.0,
        *,
        groups: str = "source",
        exclude_diagonal: bool = False,
    ) -> None:
        """Penalise the excitation matrix (:meth:`branching_matrix`, ``(D, D)`` ``[target, source]``) in training.

        ``lam * penalty(A)`` is added to the per-scored-event loss, so ``lam`` is comparable across
        dataset sizes; the penalty acts on the kernel integral in internal time units (the native
        :meth:`branching_matrix` for additive processes), so it does not depend on the time unit.
        It works with AdamW and L-BFGS (as a differentiable term) and needs the kernel integral in
        closed form (exponential, low-rank exponential, spline, piecewise kernels). It is not
        used by :func:`~torchpp.training.fit_hawkes_em`.

        Args:
            kind: ``"l1"``, ``"group"``, ``"nuclear"`` (see
                :mod:`torchpp.modules.structure_penalty`), or ``None`` to remove the penalty.
            lam: Strength; ``0`` leaves training bit-identical to an unpenalised model.
            groups: ``"source"`` (columns) or ``"target"`` (rows) groups for ``"group"``.
            exclude_diagonal: Leave self-excitation out of the penalty.
        """
        if kind is None or lam == 0:
            self.structure_penalty = None if kind is None else StructurePenalty(kind, 0.0, groups, exclude_diagonal)
            return
        spec = StructurePenalty(kind, float(lam), groups, exclude_diagonal)
        try:
            self._excitation_matrix()
        except (ValueError, NotImplementedError) as err:
            raise ValueError(
                f"{type(self.kernel).__name__} has no closed-form kernel integral (or it cannot be formed), "
                f"so its excitation matrix cannot be penalised: {err}"
            ) from err
        self.structure_penalty = spec

    def _excitation_matrix(self) -> torch.Tensor:
        """Matrix the structure penalty acts on, ``(D, D)`` ``[target, source]``, differentiable.

        The kernel integral in internal time units: ``alpha`` for exponential kernels, otherwise
        :meth:`branching_matrix` (divided by ``time_scale`` for pre-link kernels, whose native
        integral scales with the time unit). For additive processes this is the native
        :meth:`branching_matrix`.
        """
        if isinstance(self.kernel, ExpKernelModule):
            return self.kernel.transform_params()[0]
        A = _inspection.branching_matrix(self, rate_scale=self.is_additive)
        return A if self.is_additive else A / self.time_scale.to(A.dtype)

    def _regularization(self, ts: BatchedMVEventData) -> torch.Tensor:
        spec = self.structure_penalty
        if spec is None or spec.lam == 0:
            return super()._regularization(ts)
        A = self._excitation_matrix()
        return spec.lam * penalty_value(A, spec)

    def _intensities_at_queries(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """``λ`` at ``(B, Q)`` query times from the modules' batched forms.  ``(B, Q, D)``."""
        raw = self.baseline.intensities_at_queries(query_times, ts) + self.kernel.intensities_at_queries(
            query_times, ts
        )
        return self._apply_link(raw)

    def _event_intensities(self, ts: BatchedMVEventData) -> torch.Tensor:
        """``λ_{m_i}(t_i)`` at every observed event.  ``(B, L)``; masking is done by the caller."""
        return self._apply_link(self.baseline.event_intensities(ts) + self.kernel.event_intensities(ts))

    def _require_additive(self, what: str) -> None:
        if not self.is_additive:
            raise NotImplementedError(
                f"{type(self).__name__} applies a link ({self.link_name}); {what} has no closed form. "
                "Use a numerical CIConfig."
            )

    def _closed_form_ci(self, ts: BatchedMVEventData, T_low, T: torch.Tensor) -> torch.Tensor:
        """Closed-form Λ over ``[T_low or 0, T]`` from the modules' global cumulative intensity.

        One ``O(N·D)`` pass per end time; termination folds into the per-type end times.
        """
        self._require_additive("the cumulative intensity")

        def total(t):
            eff = self._effective_T(t, ts)  # (B, D)
            return self.baseline.cumulative_intensity(eff, ts) + self.kernel.cumulative_intensity(eff, ts)

        ci = total(T)
        if T_low is not None:
            ci = ci - total(T_low)
        return ci

    def _interval_ci(self, ts: BatchedMVEventData, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        """Λ over every interval ``[t_lo_i, t_hi_i]`` at once.  ``(B, L+1)`` bounds -> ``(B, L+1, D)``.

        ``Λ(hi) − Λ(lo)`` from the modules' batched cumulative intensity. No event lies strictly
        inside an inter-event interval, so the difference is the integral over the interval.
        """
        self._require_additive("the per-interval cumulative intensity")
        kernel_ci = self.kernel.interval_cumulative_intensity(t_lo, t_hi, ts)
        return self.baseline.cumulative_intensity_at(t_hi, ts) - self.baseline.cumulative_intensity_at(
            t_lo, ts
        ) + kernel_ci


class InhibitiveHawkesProcess(HawkesProcess):
    """Hawkes process with a link: ``λ_d(t) = link(μ_d(t) + Σ φ_{d,m_i}(t − t_i))``.

    The kernels may be negative (inhibition). Kept as a named base for the inhibitive models;
    equivalent to ``HawkesProcess(baseline, kernel, D, link=link)``.

    Args:
        baseline: Baseline module.
        kernel: Kernel module.
        D: Number of event types.
        link: Positivity map, a name (``"softplus"``, ``"relu"``, ``"exp"``) or a callable.
        clamping_fn: Deprecated name of ``link``.
    """

    def __init__(
        self,
        baseline: BaselineIntensityModule,
        kernel: KernelIntensityModule,
        D: int,
        *,
        link="softplus",
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        clamping_fn=None,
    ):
        super().__init__(
            baseline,
            kernel,
            D,
            link=_link_arg(link, clamping_fn),
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class ConstBaselineExpKernelHawkesProcess(HawkesProcess):
    """Hawkes process with a constant baseline and an exponential kernel.

    .. math::
        \\lambda_d(t) = \\mu_d + \\sum_{i:\\, t_i < t} \\alpha_{d,m_i}\\,\\beta_{d,m_i}\\,
        e^{-\\beta_{d,m_i}(t - t_i)}

    :math:`\\mu_d > 0` is the background rate of type :math:`d`; :math:`\\alpha_{d,j} \\ge 0`
    is the expected number of type-:math:`d` events triggered by one type-:math:`j` event, and
    :math:`1/\\beta_{d,j}` how long that effect lasts. The cumulative intensity is closed-form.

    Parameters (internal time unit): ``baseline.mu`` ``(D,)``, ``kernel.log_alpha`` and
    ``kernel.log_beta`` ``(D, D)``, indexed ``[target, source]`` and stored unconstrained. Read
    them in native units with :meth:`baseline_values`, :meth:`kernel_values` and
    :meth:`branching_matrix` (which equals :math:`\\alpha`).

    Args:
        D: Number of event types.
        baseline_params: Initial baseline parameters; random (or data-driven) if ``None``.
        kernel_params: Initial kernel parameters; random (or data-driven) if ``None``.
        seed: Seed for the parameter initialisation.
        terminating: Each event type occurs at most once per sequence.
        dataset_stats: Statistics of the training data for a data-driven initialisation.
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_params: Optional[ConstantBaselineParams] = None,
        kernel_params: Optional[ExpKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        kernel_seed = _kernel_seed(seed)
        baseline = ConstantBaselineModule(D, baseline_params, seed=seed, dataset_stats=dataset_stats)
        kernel = ExpKernelModule(D, kernel_params, kernel_seed, dataset_stats=dataset_stats)

        super().__init__(
            baseline,
            kernel,
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class LogLinearBaselineExpKernelHawkesProcess(HawkesProcess):
    """
    Hawkes process with log-linear baseline and exponential kernel.

    This version uses the HawkesProcess base class with LogLinearBaselineModule and ExpKernelModule.
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_params: Optional[LogLinearBaselineParams] = None,
        kernel_params: Optional[ExpKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        """
        Initialize exponential kernel Hawkes process with a linear function baseline intensity

        Args:
            D: Number of event types
            baseline_params: If None, initialized randomly.
            kernel_params: If None, initialized randomly.
            seed: Random seed
            terminating: If True, each event type can only occur once
            dataset_stats: Optional empirical statistics for data-driven init.
        """
        kernel_seed = _kernel_seed(seed)
        baseline = LogLinearBaselineModule(baseline_params, D, seed, dataset_stats=dataset_stats)
        kernel = ExpKernelModule(D, kernel_params, kernel_seed, dataset_stats=dataset_stats)

        super().__init__(
            baseline,
            kernel,
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class PiecewiseBaselineExpKernelHawkesProcess(HawkesProcess):
    """Hawkes process with piecewise-constant baseline and exponential kernel.

    More flexible than constant baseline; simpler than spline (no slopes).
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_num_knots: int,
        baseline_delta_t: torch.Tensor | float,
        baseline_params: Optional[PiecewiseConstantBaselineParams] = None,
        kernel_params: Optional[ExpKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        kernel_seed = _kernel_seed(seed)
        baseline = PiecewiseConstantBaselineModule(
            D, num_knots=baseline_num_knots, delta_t=baseline_delta_t, params=baseline_params, seed=seed, dataset_stats=dataset_stats
        )
        kernel = ExpKernelModule(D, kernel_params, kernel_seed, dataset_stats=dataset_stats)
        super().__init__(
            baseline,
            kernel,
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class SplineBaselineExpKernelHawkesProcess(HawkesProcess):
    """
    Hawkes process with spline-based baseline intensity and exponential kernel.

    This version uses the HawkesProcess base class with SplineBaselineModule and ExpKernelModule.
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_num_knots: int,
        baseline_delta_t: torch.Tensor | float,
        baseline_params: Optional[SplineBaselineParams] = None,
        kernel_params: Optional[ExpKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        """
        Initialize spline-based baseline exponential kernel Hawkes process.

        Args:
            D: Number of event types
            baseline_num_knots: Number of spline-baseline knots.
            baseline_delta_t: Spacing between baseline knots (float for uniform, or a tensor of
                ``baseline_num_knots`` entries whose cumsum gives the knots; the first entry must be 0).
            baseline_params: Spline-baseline parameters. If None, initialized randomly.
            kernel_params: Exponential-kernel parameters. If None, initialized randomly.
            seed: Random seed
            terminating: If True, each event type can only occur once
            dataset_stats: Optional empirical statistics for data-driven init.
        """
        kernel_seed = _kernel_seed(seed)
        baseline = SplineBaselineModule(
            D, num_knots=baseline_num_knots, delta_t=baseline_delta_t, params=baseline_params, seed=seed, dataset_stats=dataset_stats
        )
        kernel = ExpKernelModule(D, kernel_params, kernel_seed, dataset_stats=dataset_stats)

        super().__init__(
            baseline,
            kernel,
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class ConstBaselinePiecewiseKernelHawkesProcess(HawkesProcess):
    """Hawkes process with constant baseline and piecewise-constant kernel.

    The kernel function is a step function over elapsed time Δt, with one
    step function per (receiver, trigger) pair.  Constant baseline provides
    a spontaneous event rate.

    Cumulative intensity is computed analytically.
    """

    def __init__(
        self,
        D: int,
        *,
        kernel_num_knots: int,
        kernel_delta_t: torch.Tensor | float,
        baseline_params: Optional[ConstantBaselineParams] = None,
        kernel_params: Optional[PiecewiseConstantKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        kernel_seed = _kernel_seed(seed)
        baseline = ConstantBaselineModule(D, baseline_params, seed=seed, dataset_stats=dataset_stats)
        kernel = PiecewiseConstantKernelModule(
            D,
            num_knots=kernel_num_knots,
            delta_t=kernel_delta_t,
            params=kernel_params,
            seed=kernel_seed,
            dataset_stats=dataset_stats,
        )
        super().__init__(
            baseline,
            kernel,
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class ConstBaselineSplineKernelHawkesProcess(HawkesProcess):
    """
    Hawkes process with constant baseline and spline kernel.

    The kernel function is a linear spline over elapsed time Δt, with one
    spline per (receiver, trigger) pair. Knot heights are positive (softplus).
    The constant baseline provides a spontaneous event rate.

    Cumulative intensity is computed analytically via LinearSpline.integrate.
    """

    def __init__(
        self,
        D: int,
        *,
        kernel_num_knots: int,
        kernel_delta_t: torch.Tensor | float,
        baseline_params: Optional[ConstantBaselineParams] = None,
        kernel_params: Optional[SplineKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        """
        Initialize constant baseline spline kernel Hawkes process.

        Args:
            D: Number of event types
            kernel_num_knots: Number of spline knots for the kernel (on Δt axis)
            kernel_delta_t: Knot specification for the kernel (float/scalar for uniform spacing,
                or a 1-D tensor of the K-1 gaps between knots; the first knot is at 0).
            baseline_params: Constant baseline parameters. If None, initialized randomly.
            kernel_params: Spline kernel parameters. If None, initialized randomly.
            seed: Random seed
            terminating: If True, each event type can only occur once
            dataset_stats: Optional empirical statistics for data-driven init.
        """
        kernel_seed = _kernel_seed(seed)
        baseline = ConstantBaselineModule(D, baseline_params, seed=seed, dataset_stats=dataset_stats)
        kernel = SplineKernelModule(
            D,
            num_knots=kernel_num_knots,
            delta_t=kernel_delta_t,
            params=kernel_params,
            seed=kernel_seed,
            dataset_stats=dataset_stats,
        )

        super().__init__(
            baseline,
            kernel,
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class SplineBaselineSplineKernelHawkesProcess(HawkesProcess):
    """Hawkes process with a linear-spline baseline and linear-spline kernels.

    .. math:: \\lambda_d(t) = \\mu_d(t) + \\sum_{i:\\, t_i < t} \\phi_{d,m_i}(t - t_i)

    :math:`\\mu_d(t)` is a non-negative linear spline over absolute time with
    ``baseline_num_knots`` equally spaced knots; each kernel :math:`\\phi_{d,j}(\\Delta t)` is a
    non-negative linear spline over the elapsed time with ``kernel_num_knots`` knots starting
    at 0, and zero after its last knot. Both are integrated in closed form. The kernels can take
    any shape (delayed, multi-modal), unlike the exponential kernel.

    Args:
        D: Number of event types.
        baseline_num_knots: Number of baseline knots.
        kernel_num_knots: Number of kernel knots.
        baseline_delta_t: Baseline knot spacing in the internal time unit.
        kernel_delta_t: The ``kernel_num_knots - 1`` kernel knot gaps (or one spacing) in the
            internal time unit.
        baseline_params: Initial baseline heights; random (or data-driven) if ``None``.
        kernel_params: Initial kernel heights; random (or data-driven) if ``None``.
        seed: Seed for the parameter initialisation.
        terminating: Each event type occurs at most once per sequence.
        dataset_stats: Statistics of the training data for a data-driven initialisation.
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_num_knots: int,
        kernel_num_knots: int,
        baseline_delta_t: torch.Tensor | float,
        kernel_delta_t: torch.Tensor | float,
        baseline_params: Optional[SplineBaselineParams] = None,
        kernel_params: Optional[SplineKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        kernel_seed = _kernel_seed(seed)
        baseline = SplineBaselineModule(
            D,
            num_knots=baseline_num_knots,
            delta_t=baseline_delta_t,
            params=baseline_params,
            seed=seed,
            dataset_stats=dataset_stats,
        )
        kernel = SplineKernelModule(
            D,
            num_knots=kernel_num_knots,
            delta_t=kernel_delta_t,
            params=kernel_params,
            seed=kernel_seed,
            dataset_stats=dataset_stats,
        )
        super().__init__(
            baseline,
            kernel,
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class InhibitiveConstBaselineExpKernelHawkesProcess(InhibitiveHawkesProcess):
    """
    Inhibitive Hawkes process with constant baseline and unconstrained exponential kernel.

    Total intensity: λ(t) = link(μ + kernel(t))

    Both baseline μ and kernel α are unconstrained; the clamping function is applied
    only to the final combined intensity, avoiding gradient attenuation from nested
    positivity constraints.

    Kernel α can be negative (inhibition) or positive (excitation).
    Numerical integration is always used for cumulative intensity.
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_params: Optional[ConstantBaselineParams] = None,
        kernel_params: Optional[ExpKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        link: str = "softplus",
        clamping_fn: Optional[str] = None,
        constrain_kernel: bool = False,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        """
        Args:
            D: Number of event types
            baseline_params: Constant baseline parameters. If None, initialized randomly.
            kernel_params: Kernel parameters. If None, initialized randomly.
            seed: Random seed
            terminating: If True, each event type can only occur once
            link: Positivity function applied to the raw intensity sum.
                One of "softplus" (default), "relu", "exp".
            clamping_fn: Deprecated name of ``link``.
            constrain_kernel: If True, kernel alpha is constrained positive (excitation only).
                Useful as a debug/sanity-check mode to compare against analytical Hawkes.
            dataset_stats: Optional empirical statistics for data-driven init.
        """
        link = _link_arg(link, clamping_fn)
        kernel_seed = _kernel_seed(seed)
        baseline = ConstantBaselineModule(
            D,
            baseline_params,
            seed=seed,
            constrained=link.lower() == "relu",
            dataset_stats=dataset_stats,
        )
        kernel = ExpKernelModule(
            D, kernel_params, kernel_seed, constrained=constrain_kernel, dataset_stats=dataset_stats
        )
        super().__init__(
            baseline,
            kernel,
            D,
            link=resolve_link(link),
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class InhibitiveSplineBaselineExpKernelHawkesProcess(InhibitiveHawkesProcess):
    """
    Inhibitive Hawkes process with spline baseline and unconstrained exponential kernel.

    Total intensity: λ(t) = link(spline(t) + kernel(t))

    Both the spline heights and kernel α are unconstrained; the clamping function
    is applied only to the combined intensity.

    Kernel α can be negative (inhibition) or positive (excitation).
    Numerical integration is always used for cumulative intensity.
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_num_knots: int,
        baseline_delta_t: torch.Tensor | float,
        baseline_params: Optional[SplineBaselineParams] = None,
        kernel_params: Optional[ExpKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        link: str = "softplus",
        clamping_fn: Optional[str] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        """
        Args:
            D: Number of event types
            baseline_num_knots: Number of knots for the spline baseline
            baseline_delta_t: Spacing between knots (float for uniform, or a tensor of ``baseline_num_knots``
                entries whose cumsum gives the knots; the first entry must be 0)
            baseline_params: Spline baseline parameters. If None, initialized randomly.
            kernel_params: Kernel parameters. If None, initialized randomly.
            seed: Random seed
            terminating: If True, each event type can only occur once
            link: Positivity function applied to the raw intensity sum.
                One of "softplus" (default), "relu", "exp".
            clamping_fn: Deprecated name of ``link``.
            dataset_stats: Optional empirical statistics for data-driven init.
        """
        link = _link_arg(link, clamping_fn)
        kernel_seed = _kernel_seed(seed)
        baseline = SplineBaselineModule(
            D,
            num_knots=baseline_num_knots,
            delta_t=baseline_delta_t,
            params=baseline_params,
            seed=seed,
            constrained=link.lower() == "relu",
            dataset_stats=dataset_stats,
        )
        kernel = ExpKernelModule(D, kernel_params, kernel_seed, constrained=False, dataset_stats=dataset_stats)
        super().__init__(
            baseline,
            kernel,
            D,
            link=resolve_link(link),
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class InhibitiveSplineBaselineSplineKernelHawkesProcess(InhibitiveHawkesProcess):
    """
    Inhibitive Hawkes process with spline baseline and unconstrained spline kernel.

    Total intensity: λ(t) = link(spline(t) + kernel(t))

    Both the spline heights and kernel α are unconstrained; the clamping function
    is applied only to the combined intensity.

    Kernel α can be negative (inhibition) or positive (excitation).
    Numerical integration is always used for cumulative intensity.
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_num_knots: int,
        kernel_num_knots: int,
        baseline_delta_t: torch.Tensor | float,
        kernel_delta_t: torch.Tensor | float,
        baseline_params: Optional[SplineBaselineParams] = None,
        kernel_params: Optional[SplineKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        link: str = "softplus",
        clamping_fn: Optional[str] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        """
        Args:
            D: Number of event types
            baseline_num_knots: Number of spline baseline knots.
            kernel_num_knots: Number of spline kernel knots.
            baseline_delta_t: Baseline knot spacing in the internal time unit (float for uniform,
                tensor of ``baseline_num_knots`` entries for variable spacing: the knots sit at
                its cumsum, so the first entry must be 0).
            kernel_delta_t: Kernel knot gaps in the internal time unit.
            baseline_params: Spline baseline parameters. If None, initialized randomly.
            kernel_params: Kernel parameters. If None, initialized randomly.
            seed: Random seed
            terminating: If True, each event type can only occur once
            link: Positivity function applied to the raw intensity sum.
                One of "softplus" (default), "relu", "exp".
            clamping_fn: Deprecated name of ``link``.
            dataset_stats: Optional empirical statistics for data-driven init.
        """
        link = _link_arg(link, clamping_fn)
        kernel_seed = _kernel_seed(seed)
        baseline = SplineBaselineModule(
            D,
            num_knots=baseline_num_knots,
            delta_t=baseline_delta_t,
            params=baseline_params,
            seed=seed,
            constrained=link.lower() == "relu",
            dataset_stats=dataset_stats,
        )
        kernel = SplineKernelModule(
            D,
            num_knots=kernel_num_knots,
            delta_t=kernel_delta_t,
            params=kernel_params,
            seed=kernel_seed,
            constrained=False,
            dataset_stats=dataset_stats,
        )
        super().__init__(
            baseline,
            kernel,
            D,
            link=resolve_link(link),
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class InhibitiveSplineBaselineMLPKernelHawkesProcess(InhibitiveHawkesProcess):
    """Inhibitive Hawkes process with spline baseline and MLP kernel (experimental).

    Intensity: ``λ(t) = softplus(spline_baseline(t) + Σ_j MLP(emb(k_j), Δt_j))``

    The spline baseline is unconstrained (can go negative before softplus).
    The MLP kernel uses a learned event-type embedding and sinusoidal
    time encoding fed through an MLP, allowing arbitrary excitation and
    inhibition patterns.

    Cumulative intensity is always numerical.

    Args:
        D: Number of event types.
        baseline_num_knots: Number of spline baseline knots.
        baseline_delta_t: Baseline knot spacing in the internal time unit (float for uniform,
            tensor of ``baseline_num_knots`` entries for variable spacing: the knots sit at
            its cumsum, so the first entry must be 0).
        baseline_params: Optional spline baseline init params.
        seed: Random seed.
        link: Positivity function (``"softplus"``, ``"relu"``, ``"exp"``).
        clamping_fn: Deprecated name of ``link``.
        terminating: If True, each event type can occur at most once.
        dataset_stats: Empirical statistics for data-driven initialisation.
        kernel_emb_dim: Event-type embedding dimension in the neural kernel.
        kernel_time_emb_dim: Sinusoidal time encoding dimension.
        kernel_n_hidden: Width of hidden layers in the kernel MLP.
        kernel_n_layers: Number of hidden layers in the kernel MLP.
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_num_knots: int,
        baseline_delta_t: torch.Tensor | float,
        baseline_params: Optional[SplineBaselineParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        link: str = "softplus",
        clamping_fn: Optional[str] = None,
        dataset_stats: Optional[DatasetStats] = None,
        kernel_emb_dim: int = 32,
        kernel_time_emb_dim: int = 32,
        kernel_n_hidden: int = 64,
        kernel_n_layers: int = 2,
    ):
        link = _link_arg(link, clamping_fn)
        kernel_seed = _kernel_seed(seed)
        baseline = SplineBaselineModule(
            D,
            num_knots=baseline_num_knots,
            delta_t=baseline_delta_t,
            params=baseline_params,
            seed=seed,
            constrained=link.lower() == "relu",
            dataset_stats=dataset_stats,
        )
        kernel = MLPKernelModule(
            D,
            emb_dim=kernel_emb_dim,
            time_embd_dim=kernel_time_emb_dim,
            n_hidden=kernel_n_hidden,
            n_mlp_layers=kernel_n_layers,
            seed=kernel_seed,
        )
        super().__init__(
            baseline,
            kernel,
            D,
            link=resolve_link(link),
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )

    def _default_ci_config(self) -> CIConfig:
        """Softplus(baseline + neural kernel) is smooth within an interval and jumps only at
        events → event-knotted per-interval numerical compensator (not the family global default)."""
        return CIConfig("numerical", "interval", "mc_trapezoidal", n_points=100)


class InhibitiveSplineBaselineMLPSplineKernelHawkesProcess(InhibitiveHawkesProcess):
    """Inhibitive Hawkes process with spline baseline and MLP-predicted spline kernel (experimental).

    Intensity::

        λ(t) = softplus(spline_baseline(t) + Σ_j spline(Δt_j; MLP(emb(k_j))))

    For each past event of type ``k``, an MLP maps a learned event-type
    embedding to per-receiver spline knot heights.  This gives the temporal
    flexibility of a spline kernel without the ``O(D² × K)`` parameter cost:
    parameters scale as ``O(D × emb + MLP)``.

    The kernel has **analytical cumulative intensity** via
    ``LinearSpline.integrate``, so each past event's CI contribution is
    computed in closed form.  Because the kernel sum + baseline can be
    negative, the whole thing is wrapped in a softplus (hence
    InhibitiveHawkesProcess), and the top-level CI is numerical.

    Args:
        D: Number of event types.
        baseline_num_knots: Number of spline baseline knots.
        baseline_delta_t: Baseline knot spacing in the internal time unit.
        kernel_num_knots: Number of spline kernel knots.
        kernel_delta_t: Kernel knot gaps in the internal time unit.
        baseline_params: Optional baseline init.
        seed: Random seed.
        link: Positivity function (``"softplus"``, ``"relu"``, ``"exp"``).
        clamping_fn: Deprecated name of ``link``.
        terminating: If True, each event type can occur at most once.
        dataset_stats: Empirical statistics for data-driven initialisation.
        kernel_emb_dim: Event-type embedding dimension in the kernel MLP.
        kernel_n_hidden: Width of hidden layers in the kernel MLP.
        kernel_n_layers: Number of hidden layers in the kernel MLP.
    """

    def __init__(
        self,
        D: int,
        *,
        baseline_num_knots: int,
        baseline_delta_t: torch.Tensor | float,
        kernel_num_knots: int,
        kernel_delta_t: torch.Tensor | float,
        baseline_params: Optional[SplineBaselineParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        link: str = "softplus",
        clamping_fn: Optional[str] = None,
        dataset_stats: Optional[DatasetStats] = None,
        kernel_emb_dim: int = 32,
        kernel_n_hidden: int = 64,
        kernel_n_layers: int = 2,
    ):
        link = _link_arg(link, clamping_fn)
        kernel_seed = _kernel_seed(seed)
        baseline = SplineBaselineModule(
            D,
            num_knots=baseline_num_knots,
            delta_t=baseline_delta_t,
            params=baseline_params,
            seed=seed,
            constrained=link.lower() == "relu",
            dataset_stats=dataset_stats,
        )
        kernel = MLPSplineKernelModule(
            D,
            num_knots=kernel_num_knots,
            delta_t=kernel_delta_t,
            emb_dim=kernel_emb_dim,
            n_hidden=kernel_n_hidden,
            n_mlp_layers=kernel_n_layers,
            seed=kernel_seed,
        )
        super().__init__(
            baseline,
            kernel,
            D,
            link=resolve_link(link),
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )

    def _default_ci_config(self) -> CIConfig:
        """Softplus(baseline + neural-spline kernel) is smooth within an interval, jumps only at
        events → event-knotted per-interval numerical compensator (not the family global default)."""
        return CIConfig("numerical", "interval", "mc_trapezoidal", n_points=100)


class CovConstBaselineExpKernelHawkesProcess(HawkesProcess):
    """Hawkes process with a covariate-scaled constant baseline and an exponential kernel.

    .. math::
        \\lambda_d(t \\mid x) = \\mu_d\\,e^{x^\\top \\beta_d} + \\sum_{i:\\, t_i < t}
        \\alpha_{d,m_i}\\,\\beta^{\\mathrm{k}}_{d,m_i}\\,e^{-\\beta^{\\mathrm{k}}_{d,m_i}(t - t_i)}

    ``x`` is the encoded covariate vector of the sequence; without covariates it is 0 and the
    process equals :class:`ConstBaselineExpKernelHawkesProcess`. The covariates act on the
    baseline only, so the cumulative intensity stays closed-form.

    Args:
        D: Number of event types.
        covariates: Encoder of the covariates (also holds the standardisation buffers).
        baseline_params: As in :class:`ConstBaselineExpKernelHawkesProcess`.
        kernel_params: As in :class:`ConstBaselineExpKernelHawkesProcess`.
        seed: As in :class:`ConstBaselineExpKernelHawkesProcess`.
        terminating: As in :class:`ConstBaselineExpKernelHawkesProcess`.
        dataset_stats: As in :class:`ConstBaselineExpKernelHawkesProcess`.
    """

    def __init__(
        self,
        D: int,
        *,
        covariates: CovariateEncoder,
        baseline_params: Optional[ConstantBaselineParams] = None,
        kernel_params: Optional[ExpKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        kernel_seed = _kernel_seed(seed)
        base = ConstantBaselineModule(D, baseline_params, seed=seed, dataset_stats=dataset_stats)
        kernel = ExpKernelModule(D, kernel_params, kernel_seed, dataset_stats=dataset_stats)
        super().__init__(
            CovariateBaseline(base, covariates),
            kernel,
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )


class LowRankExpKernelHawkesProcess(HawkesProcess):
    """Hawkes process with a constant baseline and a non-negative low-rank exponential kernel.

    .. math::
        \\lambda_d(t) = \\mu_d + \\sum_{i:\\, t_i < t} (UV^\\top)_{d,m_i}\\,\\beta\\,e^{-\\beta(t - t_i)}

    For many event types: the branching matrix :math:`\\alpha = UV^\\top` is never formed, so
    memory is :math:`O(Dr)` and the event intensities cost :math:`O(Nr)` per sequence
    (see :class:`~torchpp.modules.intensity.LowRankExpKernelModule`). One decay rate :math:`\\beta`
    is shared by all type pairs.

    Parameters (internal time unit): ``baseline.mu`` ``(D,)``, ``kernel.log_U``, ``kernel.log_V``
    ``(D, rank)``, ``kernel.log_beta`` scalar. :meth:`branching_factors` returns ``(U, V)``;
    :meth:`branching_matrix` materialises ``UV^T`` only for ``D <= kernel.max_dense_types``.

    Args:
        D: Number of event types.
        rank: Number of factors.
        baseline_params: Initial baseline parameters; random (or data-driven) if ``None``.
        kernel_params: Initial factors and decay; random (or data-driven) if ``None``.
        seed: Seed for the parameter initialisation.
        terminating: Each event type occurs at most once per sequence.
        dataset_stats: Statistics of the training data for a data-driven initialisation.
    """

    def __init__(
        self,
        D: int,
        *,
        rank: int = 8,
        baseline_params: Optional[ConstantBaselineParams] = None,
        kernel_params: Optional[LowRankExpKernelParams] = None,
        seed: Optional[int] = None,
        terminating: bool = False,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats: Optional[DatasetStats] = None,
    ):
        kernel_seed = _kernel_seed(seed)
        baseline = ConstantBaselineModule(D, baseline_params, seed=seed, dataset_stats=dataset_stats)
        kernel = LowRankExpKernelModule(D, rank, kernel_params, kernel_seed, dataset_stats=dataset_stats)
        super().__init__(
            baseline,
            kernel,
            D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )

    def branching_factors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Non-negative factors ``(U, V)``, each ``(D, rank)``, with ``branching_matrix() = U @ V.T``."""
        return self.kernel.branching_factors()

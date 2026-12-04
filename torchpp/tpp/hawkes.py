"""Hawkes processes: a baseline plus kernels triggered by past events.

``HawkesProcess`` sums a baseline module and a kernel module,
:math:`\\lambda_d(t) = g\\big(\\mu_d(t) + \\sum_{t_i < t} \\phi_{d,m_i}(t - t_i)\\big)`. Without a link
(``g`` the identity) the kernels are non-negative and the cumulative intensity is closed-form when
both modules have one; with a link (``"softplus"``, ``"relu"``, ``"exp"``) the kernels may be
negative and the cumulative intensity is numerical. A named model is a pairing of one baseline
(constant, log-linear, spline, piecewise) with one kernel (exponential, spline, piecewise, MLP,
low-rank) that :func:`~torchpp.training.model_factory.create_model` builds from its ``model_type``;
``baseline_values``, ``kernel_values`` and ``branching_matrix`` read a fitted model in native units.
"""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from . import _inspection
from .base_tpp import CIConfig, IntensityBasedTPP, SamplingConfig
from ..utils.event_data import BatchedMVEventData, TokenRoles
from ..modules.structure_penalty import StructurePenalty, penalty_value
from ..modules.intensity import BaselineIntensityModule, ExpKernelModule, KernelIntensityModule

# ---------------------------------------------------------------------------
# Links (positivity maps of the inhibitive models)
# ---------------------------------------------------------------------------

#: Valid ``link`` names for inhibitive Hawkes processes.
VALID_LINKS: list[str] = ["softplus", "relu", "exp"]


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


class HawkesProcess(IntensityBasedTPP):
    """Hawkes process built from a baseline module and a kernel module.

    .. math::
        \\lambda_d(t) = g\\Big(\\mu_d(t) + \\sum_{t_i < t} \\phi_{d,m_i}(t - t_i)\\Big)

    With ``link=None`` (``g`` the identity) the process is additive: the kernels must be
    non-negative and the cumulative intensity is closed-form when both modules have one.
    With a link (``"softplus"``, ``"relu"``, ``"exp"`` or a callable) the kernels may be
    negative (inhibition); the link makes the sum positive, and the cumulative intensity is
    integrated numerically.

    Any pairing of a baseline and a kernel is ``HawkesProcess(baseline, kernel, D, link=...)``;
    :func:`~torchpp.training.model_factory.create_model` builds the registered pairings.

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

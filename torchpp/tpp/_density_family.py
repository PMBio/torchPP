"""The inter-event-density family: ``DensityBasedTPP`` (re-exported by ``torchpp.tpp.base_tpp``)."""

from abc import abstractmethod
from typing import List, Optional, Tuple

import torch

from ..utils.event_data import TokenRoles, MVEventData, BatchedMVEventData
from ..utils.validation import is_validating
from ..utils.math import _log1mexp
from .base_tpp import SamplingConfig, AutoregressiveTPP, _SNAP_ATOL_DENSITY, _SNAP_ATOL_CDF
from ._contract import _checked_entry


class DensityBasedTPP(AutoregressiveTPP):
    """Root for inter-event-time density models — the native density realization.

    Realizes the contract directly from a **mark-conditional** inter-event-time density
    ``p(t | m, H)`` and a history-conditioned mark head ``p(m | H)``, with **no derived
    hazard on the contract path**.  This is the density family's natural factorisation —
    the dual of the intensity family's ``p(t)·p(m|t)`` — so its marginals fall out by a
    finite **sum over marks**, no time integration::

        p(t, m | H) = p(m | H) · p(t | m, H)                    (joint)
        p(t | H)    = Σ_m p(m | H) · p(t | m, H)                (time marginal — a sum, not an integral)
        p(m | t, H) = p(m | H) · p(t | m, H) / p(t | H)         (mark | time)
        S(t | H)    = Σ_m p(m | H) · S(t | m, H)

    A concrete model roots the family by implementing the per-mark density hooks
    (``_log_prob_mark`` / ``_log_density_time_given_mark`` / ``_log_survival_time_given_mark`` /
    ``_event_log_density_sum`` / ``_draw_next`` / ``_time_mean_scaled``); everything else is derived
    here.  The independent-mark model (mark ⟂ time given history, IFTPP Appendix F.2) is the
    special case ``p(t | m, H) = f(τ)`` for every ``m``: :class:`IntensityFreeProcess` roots
    the per-mark hooks with that broadcast form (plus its terminating reshaping), and then
    ``p(m | t) = p(m)``, ``p(t | m) = p(t)`` fall out of the identities above.  Unlike
    :class:`IntensityBasedTPP` there is no intensity / cumulative intensity — a subclass may
    expose a diagnostic hazard off the contract path, but nothing here depends on it.
    """

    _defines_contract = "all"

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
        # Defined so that ``__init_subclass__`` wraps a constructor for this family (argument
        # recording and seeding); it only forwards to the root.
        # The SamplingConfig override + resolution plumbing live on the root
        # ``TemporalPointProcess`` (sampling is universal); forward the override up.
        super().__init__(
            D=D,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            sampling_config=sampling_config,
        )

    # =========================================================================
    # Density hooks (concrete model roots the family)
    # =========================================================================

    @abstractmethod
    def _log_density_time_given_mark(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """log p(t | m, H), τ = t − t_last per query, one density per mark.  ``t`` is ``(B,)``
        or ``(B, Q)``; returns ``(B,[Q,]D)``.  (Independent-mark models return the same density
        broadcast over the ``D`` axis.)"""
        raise NotImplementedError

    @abstractmethod
    def _log_survival_time_given_mark(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """log S(t | m, H) = log P(t_next ≥ t | m, H), one survival per mark.  ``(B,[Q,]D)``."""
        raise NotImplementedError

    @abstractmethod
    def _log_prob_mark(self, ts: BatchedMVEventData) -> torch.Tensor:
        """log p(m | H) for the next event.  ``(B, D)``."""
        raise NotImplementedError

    @abstractmethod
    def _event_log_density_sum(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Σ_i [log p(m_i | H_i) + log p(t_i | m_i, H_i)] over valid events.  ``(B,)``.

        Padding / empty-sequence handling and the terminating repeated-type
        impossibility (log p = −inf) are the concrete model's responsibility, mirroring
        :meth:`IntensityBasedTPP._event_log_intensity_sum`.
        """
        raise NotImplementedError

    @abstractmethod
    def _draw_next(self, ts_current: MVEventData, rng):
        """Draw the next event from the current history.

        Returns ``(t_next, type_idx, dist)`` — ``t_next`` a ``(1,)`` absolute-time
        tensor, ``type_idx`` a ``(1,)`` long tensor, ``dist`` the ``(D,)`` mark
        distribution — or ``None`` when no draw is possible (terminating, no type left).
        """
        raise NotImplementedError

    @abstractmethod
    def _time_mean_scaled(self, ts: BatchedMVEventData) -> torch.Tensor:
        """E[t_next | H] on a scaled history, in scaled units.  ``(B,)``."""
        raise NotImplementedError

    def _hazard_scaled(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Optional diagnostic hazard ``λ_d(t)`` in scaled units, behind :meth:`intensity`."""
        raise NotImplementedError(f"{type(self).__name__} has no diagnostic hazard (intensity).")

    # =========================================================================
    # Realized contract
    # =========================================================================

    def _origin_log_survival(self, ts: BatchedMVEventData) -> Tuple[torch.Tensor, torch.Tensor]:
        """Log survival to the forecast origin: per mark ``(B, D)`` and marginal ``(B,)``.

        Zero where the origin is the last event; the predictive contract divides by these
        to condition on no event in ``(t_last, T_obs]``.
        """
        origin = self._forecast_origin(ts).double()
        B = origin.shape[0]
        zeros_m = torch.zeros(B, self.D, dtype=torch.float64, device=origin.device)
        zeros = torch.zeros(B, dtype=torch.float64, device=origin.device)
        censored = origin > self._last_event_time(ts).double()  # (B,)
        if not bool(censored.any()):
            return zeros_m, zeros
        lsgm = self._log_survival_time_given_mark(origin, ts).double()  # (B, D)
        ls = self._log_survival_marginal(origin, ts).double()  # (B,)
        return torch.where(censored.unsqueeze(1), lsgm, zeros_m), torch.where(censored, ls, zeros)

    def _conditional_log_survival(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """log S(t | H, no event before the origin); ``t`` already prepped.  ``(B,[Q])``."""
        ls = self._log_survival_marginal(t, ts)
        _, ls0 = self._origin_log_survival(ts)
        return ls - (ls0.unsqueeze(1) if ls.dim() == 2 else ls0).to(ls.dtype)

    def _log_density_joint(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """log p(t, m | H) = log p(m | H) + log p(t | m, H); ``t`` already prepped.  ``(B,[Q,]D)``."""
        lptm = self._log_density_time_given_mark(t, ts)  # (B,[Q,]D)
        lm = self._log_prob_mark(ts)  # (B, D)
        return lptm + (lm.unsqueeze(1) if lptm.dim() == 3 else lm)

    def _log_survival_marginal(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """log S(t | H) = log Σ_m p(m | H)·S(t | m, H).  ``(B,[Q])``.  (``t`` need not be prepped.)

        A degenerate mark law (``Σ_m p(m | H) = 0`` — e.g. a fully terminated history) means no
        next event can occur, so the survival is 1 for all t (``log S = 0``) rather than the
        empty-sum ``−inf``.
        """
        lsgm = self._log_survival_time_given_mark(t, ts)  # (B,[Q,]D)
        lm = self._log_prob_mark(ts)  # (B, D)
        ls = torch.logsumexp(lsgm + (lm.unsqueeze(1) if lsgm.dim() == 3 else lm), dim=-1)  # (B,[Q])
        no_next = torch.isneginf(torch.logsumexp(lm, dim=-1))  # (B,) — no mark can still occur
        return torch.where(no_next.unsqueeze(1) if ls.dim() == 2 else no_next, torch.zeros_like(ls), ls)

    # Time-unit shell: the density core works in scaled units.  Query
    # and history are normalised to ``t/s`` on entry; a per-unit-time density is
    # de-normalised by ``− log s`` (log space), while marks / survival / CDF are
    # dimensionless (no conversion).  With ``s = 1`` these are no-ops.

    def _log_survival_with_limit(self, ls: torch.Tensor, at_inf, ts: BatchedMVEventData) -> torch.Tensor:
        """Set ``log S(∞)``: 0 for a row with no possible next event, ``-inf`` otherwise."""
        if at_inf is None:
            return ls
        done = self._no_next_event(ts)
        done = (done.unsqueeze(1) if ls.dim() == 2 else done).expand_as(ls)
        return torch.where(at_inf, torch.where(done, 0.0, float("-inf")).to(ls.dtype), ls)

    @_checked_entry
    def time_mean(self, ts: BatchedMVEventData) -> torch.Tensor:
        """E[t_next | H].  ``(B,)``."""
        return self._time_mean_scaled(self._scaled_ts(ts)) * self.time_scale

    @_checked_entry
    def intensity(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Diagnostic hazard ``λ_d(t)`` for plotting; not used by the likelihood, predictions or sampling."""
        if is_validating() and not bool((t >= 0.0).all()):
            raise ValueError("Intensity is only defined for t >= 0.")
        s = self.time_scale
        return self._hazard_scaled(self._to_internal(t, ts), self._scaled_ts(ts)) / s  # rate per native time unit

    @_checked_entry
    def density_joint(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(t, m | H) = p(m | H) · p(t | m, H).  ``(B,[Q,]D)``."""
        s = self.time_scale
        t, ts = self._to_internal(t, ts), self._scaled_ts(ts)
        t = self._prep_query_time(t, ts, atol=_SNAP_ATOL_DENSITY)
        lj = self._log_density_joint(t, ts)
        _, ls0 = self._origin_log_survival(ts)
        lj = lj - (ls0.view(-1, *([1] * (lj.dim() - 1)))).to(lj.dtype) - torch.log(s)  # condition; density → ÷ s
        return lj if log else lj.exp()

    @_checked_entry
    def density_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(t | H) = Σ_m p(m | H)·p(t | m, H) — mark-marginal, a finite sum (no integration).  ``(B,[Q])``."""
        s = self.time_scale
        t, ts = self._to_internal(t, ts), self._scaled_ts(ts)
        t = self._prep_query_time(t, ts, atol=_SNAP_ATOL_DENSITY)
        lt = torch.logsumexp(self._log_density_joint(t, ts), dim=-1)
        _, ls0 = self._origin_log_survival(ts)
        lt = lt - (ls0.unsqueeze(1) if lt.dim() == 2 else ls0).to(lt.dtype) - torch.log(s)  # condition; ÷ s
        return lt if log else lt.exp()

    @_checked_entry
    def survival_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """S(t) = Σ_m p(m | H)·S(t | m, H).  ``(B,[Q])``."""
        t, ts = self._to_internal(t, ts), self._scaled_ts(ts)
        t, at_inf = self._finite_queries(t, ts)
        t = self._prep_query_time(t, ts, atol=_SNAP_ATOL_CDF)
        ls = self._log_survival_with_limit(self._conditional_log_survival(t, ts), at_inf, ts)  # dimensionless
        return ls if log else ls.exp()

    @_checked_entry
    def cdf_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """P(t_next < t | H) = 1 − S(t).  ``(B,[Q])``."""
        t, ts = self._to_internal(t, ts), self._scaled_ts(ts)
        t, at_inf = self._finite_queries(t, ts)
        t = self._prep_query_time(t, ts, atol=_SNAP_ATOL_CDF)
        ls = self._log_survival_with_limit(self._conditional_log_survival(t, ts), at_inf, ts)  # dimensionless
        if not log:
            return -torch.expm1(ls)  # 1 − exp(log S), stable
        return _log1mexp(ls)

    @_checked_entry
    def prob_mark(self, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(m | H) (given no event before the forecast origin).  ``(B, D)``."""
        ts = self._scaled_ts(ts)
        lp = self._log_prob_mark(ts)  # dimensionless
        lsgm0, ls0 = self._origin_log_survival(ts)
        lp = lp + (lsgm0 - ls0.unsqueeze(1)).to(lp.dtype)  # p(m)·S_m(origin) / S(origin)
        return lp if log else lp.exp()

    @_checked_entry
    def prob_mark_given_time(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(m | t, H) = p(t, m | H) / p(t | H).  ``(B,[Q,]D)``.

        For an independent-mark model this reduces to ``p(m | H)`` (the per-mark densities
        are equal, so they cancel); the general form is kept so a time-dependent mark falls
        out automatically.
        """
        t, ts = self._to_internal(t, ts), self._scaled_ts(ts)
        t = self._prep_query_time(t, ts, atol=_SNAP_ATOL_DENSITY)
        lj = self._log_density_joint(t, ts)  # (B,[Q,]D) — the ÷s cancels in the ratio
        lt = torch.logsumexp(lj, dim=-1, keepdim=True)  # (B,[Q,]1) = log p(t | H)
        # A degenerate joint (no next event, all −inf) gives −inf − −inf = nan; define zero mass.
        lr = torch.where(torch.isneginf(lt).expand_as(lj), lj, lj - lt)
        return lr if log else lr.exp()

    @_checked_entry
    def density_time_given_mark(self, t: torch.Tensor, ts: BatchedMVEventData, *, log: bool = True) -> torch.Tensor:
        """p(t | m, H) — the rooted per-mark inter-event density.  ``(B,[Q,]D)``."""
        s = self.time_scale
        t, ts = self._to_internal(t, ts), self._scaled_ts(ts)
        t = self._prep_query_time(t, ts, atol=_SNAP_ATOL_DENSITY)
        lr = self._log_density_time_given_mark(t, ts)
        lsgm0, _ = self._origin_log_survival(ts)
        lr = lr - (lsgm0.unsqueeze(1) if lr.dim() == 3 else lsgm0).to(lr.dtype) - torch.log(s)  # condition; ÷ s
        return lr if log else lr.exp()

    def _log_prob_events(self, ts_scaled: BatchedMVEventData, T_scaled: torch.Tensor) -> torch.Tensor:
        """Autoregressive per-event conditional: observed-event density sum + censoring survival ``(B,)``."""
        return self._event_log_density_sum(ts_scaled) + self._log_survival_marginal(T_scaled, ts_scaled)

    @_checked_entry
    @torch.no_grad()  # point estimate from grid inversion / bisection: no gradient
    def time_quantile(self, u, ts: BatchedMVEventData) -> torch.Tensor:
        """Inverse time CDF via bisection over ``[origin, hi]`` (median = ``u=0.5``).  ``(B,)``.

        The density-family quantile: grow ``hi`` until the CDF at ``hi`` reaches ``max(u)``
        (capped), then bisect.  ``u`` is a scalar or ``(B,)`` and is capped at
        ``SamplingConfig.quantile_cap`` so ``u → 1`` cannot grow the bracket without bound.
        """
        s = self.time_scale
        return self._quantile_scaled(u, self._scaled_ts(ts)) * s

    def _quantile_scaled(self, u, ts: BatchedMVEventData) -> torch.Tensor:
        """:meth:`time_quantile` on a scaled history, in scaled units."""
        cfg = self.sampling_config
        device = ts.time_points.device
        origin = self._forecast_origin(ts).double()  # (B,) T_obs, at least the last real event
        B = origin.shape[0]
        if not torch.is_tensor(u):
            u = torch.full((B,), float(u), device=device, dtype=torch.float64)
        u = u.to(device=device, dtype=torch.float64).clamp(max=cfg.quantile_cap)

        def cdf(t: torch.Tensor) -> torch.Tensor:
            t = self._prep_query_time(t, ts, atol=_SNAP_ATOL_CDF)
            return -torch.expm1(self._conditional_log_survival(t, ts))

        lo = origin.clone()
        hi = origin + cfg.quantile_init_bracket_width
        for _ in range(cfg.quantile_bracket_grow_iters):  # grow the bracket until it covers the largest requested quantile
            need = cdf(hi) < u
            if not bool(need.any()):
                break
            hi = torch.where(need, origin + (hi - origin) * 2.0, hi)
        # A defective / saturated survival (CDF never reaches u — e.g. a fully terminated
        # history, or mass at infinity) has no finite quantile: report +inf rather than the
        # meaningless grown-bracket endpoint (~1e19).  Callers (eval) drop non-finite predictions.
        unreached = cdf(hi) < u  # (B,)
        for _ in range(cfg.quantile_bisection_iters):  # bisection
            mid = 0.5 * (lo + hi)
            go_right = cdf(mid) < u
            lo = torch.where(go_right, mid, lo)
            hi = torch.where(go_right, hi, mid)
        result = 0.5 * (lo + hi)
        return torch.where(unreached, torch.full_like(result, float("inf")), result)

    # =========================================================================
    # Sampling — direct draw from the density + mark head
    # =========================================================================

    def _sample_scaled(
        self,
        ts: MVEventData,
        num_steps: int,
        rng: Optional[torch.Generator | int],
        cfg: SamplingConfig,
        t_max: Optional[float],
    ) -> Tuple[MVEventData, List[torch.Tensor], List[torch.Tensor]]:
        """Draw each next event directly from the density and mark head; ``t_max`` in scaled units.

        The per-event density is parameterised in scaled time (the log-normal mixture is fit on
        ``tau / time_scale``), so the draw runs on a scaled history; :meth:`sample` de-scales the
        returned times.
        """

        def draw(_ts, batched, rng_):
            if bool((self._forecast_origin(batched) > self._last_event_time(batched)).any()):
                drawn = self._draw_after_origin(batched, rng_)  # observed beyond the last event
            else:
                drawn = self._draw_next(_ts, rng_)
            if drawn is None:
                return None
            if t_max is not None and drawn[0].item() > t_max:
                return None  # next event lies beyond the time limit
            return drawn

        return self._rollout(ts, num_steps, rng, draw, cast_times=True)

    def _draw_after_origin(self, batched: BatchedMVEventData, rng):
        """Draw the next event given no event before the forecast origin (scaled units).

        Inverse-CDF on the conditional time law, then the mark from ``p(m | t, H)``.
        Returns ``None`` when the draw falls in the mass at infinity or no mark can occur.
        """
        device = batched.time_points.device
        u = torch.rand(1, generator=rng, device=device, dtype=torch.float64)
        t_next = self._quantile_scaled(u, batched)  # (1,)
        if not bool(torch.isfinite(t_next).all()):
            return None
        t = self._prep_query_time(t_next, batched, atol=_SNAP_ATOL_DENSITY)
        lj = self._log_density_joint(t, batched)[0]  # (D,)
        if bool(torch.isneginf(lj).all()):
            return None
        probs = torch.softmax(lj, dim=-1)
        type_idx = torch.multinomial(probs, num_samples=1, generator=rng)
        return t_next, type_idx, probs

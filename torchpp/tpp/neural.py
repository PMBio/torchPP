"""
Neural Temporal Point Processes.

A neural sequence encoder maps the event history to the parameters of the intensity
on each inter-event interval (closed-form or numerically integrated).
``IntensityFreeProcess`` instead models the inter-event-time density directly.

Class hierarchy
---------------
NeuralTPP
    Any :class:`~torchpp.modules.nn.encoder.SequenceEncoder` plus any
    :class:`~torchpp.modules.nn.heads.IntensityHead`; implements every intensity hook once.
    The named models are fixed encoder/head pairs: ``NeuralPoissonProcess``,
    ``NeuralLogLinearProcess``, ``NeuralSplineProcess``, ``NeuralPiecewiseConstantProcess``,
    ``NeuralMLPProcess``, ``THPProcess``, ``SAHPProcess`` (transformer encoder), ``NHPProcess``
    (continuous-time LSTM encoder) and ``RMTPPProcess`` (GRU encoder).

AttNHPProcess
    Its attention depends on the query time, so the intensity cannot be written as a head of
    a per-event state; it implements the intensity hooks itself.

IntensityFreeProcess
    Models the inter-event-time density directly (a ``DensityBasedTPP``).

Both families share a private encoder mixin (``_NeuralEncoderMixin``): the encoder, the
per-call parameter cache and the causal lookup of the parameters valid at a query time.

Parameter layout
----------------
``_full_params(ts)`` returns a tensor of shape ``(B, L+1, ...)``:
  - Column 0        : the no-history column. For an encoder with an origin
                      (``prepends_origin``) it is the encoder's state at time 0 (a processed ``<bos>``
                      event, or a zero or initial state); otherwise zeros (no learned prior)
  - Column 1..L     : parameters predicted from encoder context positions 0..L-1
                      (``prepends_origin``: the encoder emits all L+1 columns itself)

When computing intensities at event position l, we use column l.  With an origin the first
real event is scored with column 0, which governs ``[0, t_1]``; without an origin the
first event is conditioned on (dropped), so column 0 is never scored; it is integrated only for a
row without events (the survival over ``[0, T_obs]``).

Causal conventions
------------------
Encoder context: position q encodes all events with time <= time[q],
INCLUDING simultaneous events.  This gives each position full context
from its own time point backward.

Intensity queries: ``_get_params_at_time`` counts the number of real events
with time strictly less than ``t`` in each sequence and uses that as the
column index into ``full_params``.  This gives the correct causal context
for any query time, including within simultaneous event blocks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Optional

import torch

from ..utils.cache_scope import cache_scope, cached
from ..utils.event_data import BatchedMVEventData, MVEventData, TokenRoles, single_batch
from .base_tpp import CIConfig, DensityBasedTPP, IntensityBasedTPP, SamplingConfig
from .objectives import ObjectiveSpec
from ..modules.nn.encoder import SequenceEncoder, ContTimeLSTMEncoder, ODEEncoder
from ..modules.nn.attnhp import AttNHPEncoder
from ..modules.nn.s2p2 import S2P2Encoder, S2P2Head
from ..modules.nn.anhn import ANHNEncoder, ANHNHead
from ..modules.nn.rq_quantile import RQSplineQuantileDistribution, rq_spline_params
from ..modules.nn.sequence_encoders import LocalAttentionEncoder, MambaEncoder
from ..modules.nn.lognormal_mixture import (
    LogNormalMixtureDistribution,
    clamp_preserve_gradients,
)

from ..modules.nn.transformer import TransformerConfig, TransformerEncoder
from ..modules.nn.heads import (
    CTLSTMHead,
    FullyNNHead,
    IntensityHead,
    LogLinearHead,
    MLPHead,
    ODEHead,
    PiecewiseConstantHead,
    PoissonHead,
    RMTPPHead,
    SAHPHead,
    ScaledSoftplus,
    SplineHead,
    THPHead,
)


# ---------------------------------------------------------------------------
# Numerical constants (IntensityFree density realization; value-preserving)
# ---------------------------------------------------------------------------

# Inter-event time floor: tau = t - t_last is clamped to this before the
# log-normal mixture log_prob / log_survival (guards log(0) as tau -> 0).
_MIN_INTER_EVENT_TIME = 1e-8

# Log-scale clamp bounds for the log-normal mixture (Shchur et al., 2020).
_LOG_SCALE_MIN = -5.0
_LOG_SCALE_MAX = 3.0



# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


def _resolve_transformer_config(config: Optional[TransformerConfig], D: Optional[int]) -> TransformerConfig:
    """``config`` as given, or a default ``TransformerConfig`` for ``D`` event types."""
    if config is None:
        if D is None:
            raise TypeError("Pass `config` (a TransformerConfig) or `D` (the number of event types).")
        return TransformerConfig(num_event_types=D)
    if D is not None and D != config.num_event_types:
        raise ValueError(f"D={D} does not match config.num_event_types={config.num_event_types}.")
    return config


def _gather_cols(full: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
    """``full[b, col[b, m], ...]``: pick one history column per row.  ``(B, N, ...), (B, M) -> (B, M, ...)``.

    Column ``k`` of a ``(B, L+1, ...)`` tensor is the state after ``k`` events (column 0: none).
    """
    B, M = col.shape
    trailing = full.shape[2:]
    return full.gather(1, col.view(B, M, *([1] * len(trailing))).expand(B, M, *trailing))


def _interval_starts(tp: torch.Tensor) -> torch.Tensor:
    """Left endpoints of the ``L+1`` inter-event intervals: ``[0, t_1, ..., t_L]``.  ``(B, L) -> (B, L+1)``."""
    return torch.cat([torch.zeros(tp.shape[0], 1, device=tp.device, dtype=tp.dtype), tp], dim=1)


class _NeuralEncoderMixin(ABC):
    """Encoder plumbing shared by the intensity and density neural families.

    A standalone mixin (not a base class in its own right): it owns a
    :class:`~torchpp.modules.nn.encoder.SequenceEncoder`, the per-batch parameter
    cache, and the causal parameter-lookup machinery, and forwards construction to
    whatever concrete family base follows it in the MRO (``IntensityBasedTPP`` for
    :class:`_EncoderIntensityTPP`, ``DensityBasedTPP`` for
    :class:`IntensityFreeProcess`).  Inherits :class:`abc.ABC` only so the
    ``_get_params`` hook registers as abstract.

    See module docstring for parameter layout and causal conventions.

    Caching
    -------
    Inside a public call (or ``with model.conditioned_on(ts)``) the full params
    ``(B, L+1, ...)`` of a batch are computed once and reused by every query on
    that batch (:mod:`torchpp.utils.cache_scope`).
    """

    def __init__(
        self,
        encoder: SequenceEncoder,
        *,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        # Forward to whichever family base follows the mixin in the MRO
        # (IntensityBasedTPP or DensityBasedTPP); only the intensity family has a CIConfig.
        family_kw = {"ci_config": ci_config} if ci_config is not None else {}
        super().__init__(
            D=encoder.num_event_types,
            seed=seed,
            terminating=terminating,
            time_scale=time_scale,
            token_roles=token_roles,
            sampling_config=sampling_config,
            **family_kw,
        )
        self.encoder = encoder
        self._check_origin_encoder()

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    def _encode(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Run the encoder and return ``(B, L, n_embd)`` context embeddings."""
        return self.encoder(ts)

    def _event_starts(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Start of the interval that ends at each event (last event strictly before it, else 0).  ``(B, L)``."""
        return _interval_starts(ts.time_points).gather(1, ts.causal_indices)

    def _event_params(self, ts: BatchedMVEventData) -> tuple[torch.Tensor, torch.Tensor]:
        """Head parameters and ``tau`` at every event: ``(B, L, ...)`` and ``(B, L)``.

        Event ``l`` uses the column of the events strictly before it (simultaneous events
        share a column); ``tau`` is measured from the last of those events.
        """
        params = _gather_cols(self._full_params_cached(ts), ts.causal_indices)
        return params, ts.time_points - self._event_starts(ts)

    # ------------------------------------------------------------------
    # Subclass contract
    # ------------------------------------------------------------------

    @abstractmethod
    def _get_params(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Project the encoder context to the head's parameters.

        The parameters are the head's own — intensity params for the intensity
        family, mixture + mark-logit params for the density family — so the mixin
        stays family-neutral.

        Args:
            ts: Batched event data, shape (B, L, ...).

        Returns:
            Parameter tensor, shape (B, L, D) / (B, L, 2, D) / (B, L, D, K).
        """

    # Whether the zeros no-history column gives a usable intensity. Heads that map zero
    # parameters to a zero intensity need an origin encoder when the model has an origin.
    _zero_params_have_intensity: bool = True

    def _check_origin_encoder(self) -> None:
        """Raise if the model has an origin, its encoder has none, and the head cannot score from zeros.

        Without an origin column the first event is scored from the zeros no-history column;
        for heads that map zero parameters to zero intensity that likelihood is meaningless.
        """
        if self._zero_params_have_intensity:
            return
        if self.has_origin and not getattr(self.encoder, "prepends_origin", False):
            raise ValueError(
                "token_roles.has_origin=True needs an encoder built with has_origin=True; "
                f"{type(self.encoder).__name__} was built without an origin. Rebuild the model "
                "(e.g. create_model(..., token_roles=TokenRoles(has_origin=True)))."
            )

    # ------------------------------------------------------------------
    # Core: _full_params
    # ------------------------------------------------------------------

    def _full_params(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Build the ``(B, L+1, ...)`` parameter tensor.

        Two regimes, keyed off the encoder (``prepends_origin``). A model with an origin
        needs an origin encoder (checked by :meth:`_check_origin_encoder`):

        * **origin encoder** (``<bos>`` / initial-state device): the encoder already emits
          ``(B, L+1, ...)`` with a real position-0 (before-any-event) column, so it is
          returned directly — NO zeros prepend.
        * **plain encoder** (default): column 0 is a **zeros** no-history column (there is
          no learned per-head prior) and columns 1..L are the parameters
          from context positions 0..L-1.  Column 0 is only ever selected for a query with
          no real event strictly before it: without an origin that is the conditioned-on
          first event (neither scored nor integrated).

        Args:
            ts: Batched event data, shape (B, L).

        Returns:
            Full params, shape (B, L+1, ...).
        """
        self._check_origin_encoder()
        params = self._get_params(ts=ts)  # (B, L, ...) or (B, L+1, ...) for an origin encoder
        if getattr(self.encoder, "prepends_origin", False):
            return params  # (B, L+1, ...) with a real position-0 state
        B = params.shape[0]
        # Always a genuine (B, 1, ...) column — ``params[:, :1]`` would be size-0 when L=0,
        # collapsing the "no-events" column an empty sequence still needs.
        col0 = params.new_zeros((B, 1) + params.shape[2:])  # (B, 1, ...) — no-history column
        return torch.cat([col0, params], dim=1)  # (B, L+1, ...)

    def _full_params_cached(self, ts: BatchedMVEventData) -> torch.Tensor:
        """``(B, L+1, ...)`` params of *ts*, computed once per cache scope.

        The single read path behind every intensity/CI/mark query, so the encoder runs
        at most once per batch object within a public call.
        """
        return cached(self, "full_params", ts, lambda: self._full_params(ts))

    # ------------------------------------------------------------------
    # Param lookup at a scalar query time
    # ------------------------------------------------------------------

    def _get_params_at_time(
        self,
        t: torch.Tensor,
        ts: BatchedMVEventData,
    ) -> torch.Tensor:
        """Return intensity parameters valid for query time ``t``.

        For batch item b, counts the number of real events with time strictly
        less than ``t[b]``, capped at ``seq_lengths[b]``.  Returns
        ``full_params[b, n_before, ...]`` — the context after those events.

        Column 0 = the no-history slot (zeros dummy), column k = context after k events.


        Args:
            t:  Query times, shape (B,).
            ts: Batched event sequences.

        Returns:
            Parameter tensor, shape (B, ...) — one row per batch item.
        """
        full_params = self._full_params_cached(ts)

        # Count real events strictly before t[b] in each sequence.
        n_before = ts.count_events_before(t.to(ts.time_points.dtype))  # (B,)

        # full_params: (B, L+1, ...) — build index with correct trailing dims.
        return _gather_cols(full_params, n_before.unsqueeze(1)).squeeze(1)  # (B, ...)

    def _full_history_params(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Parameters after ALL real events of each sequence (column ``real_counts``).  ``(B, ...)``.

        Selected by index rather than by a query time just after the last event, which a
        float rounding of ``t_last + ε`` could map back onto ``t_last``.
        """
        full_params = self._full_params_cached(ts)
        return _gather_cols(full_params, ts.real_counts.unsqueeze(1)).squeeze(1)  # (B, ...)

    def _get_params_at_queries(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Multi-query analogue of :meth:`_get_params_at_time`.  ``(B, Q)`` -> ``(B, Q, ...)``.

        Gathers, per query, the causal parameter column ``full_params[b, n_before(q), ...]``
        (number of real events strictly before ``q`` — the same count as
        ``count_events_before``), vectorised over the query axis.
        """
        full_params = self._full_params_cached(ts)  # (B, L+1, ...)
        n_before = self._count_events_before_queries(query_times, ts)  # (B, Q)
        return _gather_cols(full_params, n_before)  # (B, Q, ...)

    @staticmethod
    def _count_events_before_queries(query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-query count of real events strictly before each time. ``(B, Q)`` -> ``(B, Q)`` long.

        The multi-query form of ``count_events_before`` (strictly-before, real events).
        """
        tp = ts.time_points  # (B, N)
        q = query_times.to(tp.dtype)
        before = (tp.unsqueeze(1) < q.unsqueeze(2)) & ts.event_mask.unsqueeze(1)  # (B, Q, N)
        return before.sum(dim=2).long()  # (B, Q)

    def _event_time_before_queries(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-query interval-start time (last real event strictly before ``q``, else 0).

        ``(B, Q)`` -> ``(B, Q)``; the multi-query form of ``event_time_before`` — a masked
        max over the event axis (not a positional gather, so it is correct on unsorted
        history and equal to the positional form on sorted history).
        """
        tp = ts.time_points  # (B, N)
        q = query_times.to(tp.dtype)  # (B, Q)
        if tp.shape[1] == 0:
            return torch.zeros_like(q)
        before = (tp.unsqueeze(1) < q.unsqueeze(2)) & ts.event_mask.unsqueeze(1)  # (B, Q, N)
        neg_inf = torch.full((), float("-inf"), dtype=tp.dtype, device=tp.device)
        masked = torch.where(before, tp.unsqueeze(1), neg_inf)  # (B, Q, N)
        mx = masked.max(dim=2).values  # (B, Q)
        any_before = before.any(dim=2)  # (B, Q)
        return torch.where(any_before, mx, torch.zeros_like(mx))


class _EncoderIntensityTPP(_NeuralEncoderMixin, IntensityBasedTPP):
    """Private base of :class:`NeuralTPP` and :class:`AttNHPProcess`.

    Combines the encoder plumbing (:class:`_NeuralEncoderMixin`) with the intensity family:
    it gathers each interval's causal parameters and turns them into the closed-form or
    numerical cumulative intensity. New models use :class:`NeuralTPP` with an
    :class:`~torchpp.modules.nn.heads.IntensityHead`.
    """

    def _interval_ci_from_params(
        self,
        params: torch.Tensor,  # (B, ...) or (B, L+1, ..., ...) — arbitrary leading dims
        t_lo: torch.Tensor,  # same leading shape as params, last dim = D
        t_hi: torch.Tensor,  # same shape as t_lo
    ) -> torch.Tensor:
        """Per-interval closed-form integral from pre-gathered params (closed-form heads).

        The base-class ``_interval_ci(ts, t_lo, t_hi)`` is the public per-interval
        closed-form hook; this is the closed-form-head fast-path that takes the causally
        gathered per-interval ``params`` directly (called by ``_interval_ci``).
        Closed-form heads override it; intensity-numerical heads (NHP, AttNHP,
        THP/SAHP, MLP) leave it unimplemented and integrate via ``_interval_intensities``
        / the numerical CIConfig instead.

        Compute ∫_{t_lo_d}^{t_hi_d} λ_d(t) dt for each (b, ..., d).  Both ``t_lo`` and
        ``t_hi`` have the **same** shape as the output, last dim D (one bound per type);
        the caller expands type-agnostic bounds to ``(..., D)`` first.

        Args:
            params: Intensity parameters. Shape (B, ...,D)  or (B,L+1, ..., D)
            t_lo:   Interval start, shape ``(B,L+1,D)``
            t_hi:   Interval end,   shape ``(B,L+1,D)``

        Returns:
            Integrals with shape (B,L+1,D).
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no closed-form per-interval integral; "
            "it integrates numerically via _interval_intensities."
        )

    def _interval_ci(self, ts: BatchedMVEventData, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        """Per-interval closed-form CI for the intervals defined by ``(t_lo, t_hi)``.

        Gathers each interval's causal parameters — column = the number of real events
        with time ``<=`` the interval's left endpoint, i.e. the right-limit history
        ``H_i`` (the just-fired boundary event is included) — and applies the head's
        closed-form per-interval integral ``_interval_ci_from_params``.  Summing over
        intervals telescopes to the global closed-form Λ(T); this is the closed-form
        dispatch's live hook.  Zero-width / padding intervals integrate to zero.
        ``t_lo``/``t_hi`` are ``(B, L+1)`` or ``(B, L+1, D)``.
        """
        B = ts.time_points.shape[0]
        full = self._full_params_cached(ts)  # (B, L+1, ...)
        M = t_lo.shape[1]
        lo2 = t_lo[..., 0] if t_lo.dim() == 3 else t_lo  # (B, M) — left endpoints (type-agnostic)
        # Column for interval m = #real events with time <= its left endpoint (H_m).
        # Compare in lo2's dtype: _interval_bounds casts event times to the query dtype,
        # so an exact-boundary event (lo_m == t_{m-1}) must be matched in the same dtype
        # — otherwise float32(t) < float64(t) drops it and the column is off by one.
        tp = ts.time_points.to(lo2.dtype)  # (B, L)
        col = ((tp.unsqueeze(1) <= lo2.unsqueeze(2)) & ts.event_mask.unsqueeze(1)).sum(2)  # (B, M)
        col = col.clamp(max=full.shape[1] - 1)
        params = _gather_cols(full, col)  # (B, M, ...)
        lo_d = t_lo if t_lo.dim() == 3 else t_lo.unsqueeze(-1).expand(B, M, self.D)
        hi_d = t_hi if t_hi.dim() == 3 else t_hi.unsqueeze(-1).expand(B, M, self.D)
        return self._interval_ci_from_params(params, lo_d, hi_d)  # (B, M, D)

    def _build_integration_grid(self, ts, *args, **kwargs):
        """Build the grid with a single encoder pass (also when called outside a public method)."""
        with cache_scope():
            return super()._build_integration_grid(ts, *args, **kwargs)


# ---------------------------------------------------------------------------
# NeuralTPP: any encoder + any intensity head
# ---------------------------------------------------------------------------


class NeuralTPP(_EncoderIntensityTPP):
    """An encoder for the history and an intensity head for each inter-event interval.

    After event ``i`` the encoder state ``h_i`` gives the head's parameters, and the head gives
    ``lambda_d(t)`` as a function of ``tau = t - t_i``. The intensity hooks of
    :class:`~torchpp.tpp.base_tpp.IntensityBasedTPP` are implemented here once. Heads with a
    closed-form integral get a closed-form cumulative intensity; the others are integrated
    numerically with the head's :meth:`~torchpp.modules.nn.heads.IntensityHead.default_ci_config`.

    Args:
        encoder: Any :class:`~torchpp.modules.nn.encoder.SequenceEncoder`.
        head: Any :class:`~torchpp.modules.nn.heads.IntensityHead` with ``n_in == encoder.n_embd``
            and the encoder's number of event types.

    The caller builds the encoder and head, so their initial weights come from the RNG at that
    point; build them inside :func:`torchpp.utils.seeding.seeded_init` for reproducible weights.
    The named models (:class:`NeuralSplineProcess`, :class:`THPProcess`, …) build both under
    their ``seed``.
    """

    # Checkpoint keys from before heads owned their activation and knots.
    _LEGACY_KEYS = (("softplus.", "head.softplus."), ("knot_locs", "head.knot_locs"), ("linear.", "head.linear."))

    def __init__(
        self,
        encoder: SequenceEncoder,
        head: IntensityHead,
        *,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        if head.num_event_types != encoder.num_event_types:
            raise ValueError(
                f"The head has {head.num_event_types} event types, the encoder {encoder.num_event_types}."
            )
        if head.n_in != encoder.n_embd:
            raise ValueError(f"The head expects inputs of width {head.n_in}; the encoder emits {encoder.n_embd}.")
        super().__init__(
            encoder=encoder,
            terminating=terminating,
            seed=seed,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )
        self.head = head
        self._check_head()
        self._bind_head()
        self._check_origin_encoder()
        self._register_load_state_dict_pre_hook(self._rename_legacy_keys)

    def _check_head(self) -> None:
        """Hook for subclasses that constrain the head."""

    def _bind_head(self) -> None:
        """Hand the current encoder to a head that evaluates through it (``head.bind``)."""
        bind = getattr(self.head, "bind", None)
        if bind is not None:
            bind(self.encoder)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "encoder" and "head" in self._modules:
            self._bind_head()  # the head follows a replaced encoder

    @property
    def _zero_params_have_intensity(self) -> bool:
        head = self._modules.get("head")
        return True if head is None else head.zero_params_have_intensity

    @property
    def _interval_hook_includes_left_event(self) -> bool:
        head = self._modules.get("head")
        return head is not None and head.params_are_left_state

    @property
    def _interval_hook_is_positional(self) -> bool:
        head = self._modules.get("head")
        return head is not None and head.params_are_left_state

    def _interval_intensities(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-interval intensity ``(B,R,P) -> (B,R,P,D)``.

        A head whose parameters are the state right after each event (``params_are_left_state``:
        decay and flow heads) evaluates column ``i`` of the parameters for every node of interval
        ``i``, so the quadrature needs no right-limit shift of its first node. Other heads use the
        default hook.
        """
        if not self.head.params_are_left_state:
            return super()._interval_intensities(query_times, ts)
        B, R, P = query_times.shape
        full = self._full_params_cached(ts)  # (B, L+1, W)
        t_start = _interval_starts(ts.time_points)[:, :R]  # (B, R)
        params = full[:, :R, :].unsqueeze(2).expand(B, R, P, full.shape[-1])
        # Nodes of a padded interval are clipped below the padding time that starts it; a negative
        # elapsed time would drive the decay and flow heads backwards.
        tau = (query_times - t_start.unsqueeze(-1)).clamp(min=0.0)
        return self.head.intensity(params, tau)  # (B, R, P, D)

    @property
    def _smooth_in_time(self) -> bool:
        """Read from the head, so a hand-composed model gets the guard of the named one."""
        head = self._modules.get("head")
        return True if head is None else head.smooth_in_time

    @classmethod
    def _rename_legacy_keys(cls, state_dict, prefix, *args):
        for old, new in cls._LEGACY_KEYS:
            for key in [k for k in state_dict if k.startswith(prefix + old)]:
                target = prefix + new + key[len(prefix + old) :]
                if target not in state_dict:
                    state_dict[target] = state_dict.pop(key)

    def _default_ci_config(self) -> CIConfig:
        cfg = self.head.default_ci_config()
        return cfg if cfg is not None else super()._default_ci_config()

    def _get_params(self, ts: BatchedMVEventData) -> torch.Tensor:
        return self.head(self._encode(ts))  # (B, L, ...)

    def _sequence_intensities(self, ts: BatchedMVEventData) -> torch.Tensor:
        B, L = ts.time_points.shape
        if L == 0:
            return torch.zeros(B, 0, self.D, device=ts.time_points.device)
        params, tau = self._event_params(ts)
        return self.head.intensity(params, tau)  # (B, L, D)

    def _intensities_at_queries(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        params = self._get_params_at_queries(query_times, ts)  # (B, Q, ...)
        t_start = self._event_time_before_queries(query_times, ts)  # (B, Q)
        return self.head.intensity(params, query_times - t_start)  # (B, Q, D)

    def _interval_ci_from_params(self, params: torch.Tensor, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        if not self.head.closed_form:
            return super()._interval_ci_from_params(params, t_lo, t_hi)
        return self.head.integral(params, t_lo, t_hi)

    def _regularization(self, ts: BatchedMVEventData) -> torch.Tensor:
        if not self.head.has_regularization:
            return super()._regularization(ts)
        return self.head.regularization(self._full_params_cached(self._scaled_ts(ts)))


class _TransformerHeadTPP(NeuralTPP):
    """Base of the named transformer models: the shared transformer encoder plus one head."""

    def __init__(self, D, config, make_head, *, token_roles=None, **kwargs):
        config = _resolve_transformer_config(config, D)
        # Encoder before head: the order of the RNG draws defines the initial weights.
        encoder = TransformerEncoder(config, has_origin=token_roles is not None and token_roles.has_origin)
        super().__init__(encoder, make_head(config), token_roles=token_roles, **kwargs)
        self.config = config


class NeuralPoissonProcess(_TransformerHeadTPP):
    """Neural TPP with a constant rate on each interval: ``lambda_d = softplus(W h_i)_d``.

    The cumulative intensity is ``lambda_d (t - t_i)`` (closed form).
    """

    def __init__(
        self,
        D: Optional[int] = None,
        *,
        config: Optional[TransformerConfig] = None,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            D, config, lambda c: PoissonHead(c.n_embd, c.num_event_types),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


class NeuralLogLinearProcess(_TransformerHeadTPP):
    """Neural TPP with a log-linear rate on each interval: ``lambda_d(tau) = exp(a_d + b_d tau)``.

    ``(a, b)`` come from the encoder state; the cumulative intensity is closed form.
    """

    def __init__(
        self,
        D: Optional[int] = None,
        *,
        config: Optional[TransformerConfig] = None,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            D, config, lambda c: LogLinearHead(c.n_embd, c.num_event_types),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


class NeuralSplineProcess(_TransformerHeadTPP):
    """Neural TPP whose intensity is a linear spline in the time since the last event.

    A causal transformer encodes the history up to event :math:`i`; a linear head maps the
    encoding to :math:`K` non-negative knot heights :math:`h_{d,1..K}` per event type. Between
    event :math:`i` and the next, with :math:`\\tau = t - t_i`,

    .. math:: \\lambda_d(t) = \\operatorname{interp}(\\tau;\\, x_{1..K},\\, h_{d,1..K}),

    a piecewise-linear curve through the knots :math:`x_1 = 0 < \\dots < x_K`, constant after
    :math:`x_K`. Its cumulative intensity is the exact trapezoidal integral, so the likelihood
    needs no quadrature.

    Args:
        D: Number of event types (alternative to ``config``).
        config: Transformer encoder configuration; ``config.num_event_types`` must equal ``D``.
        num_bins: Number of knots :math:`K`.
        knot_gaps: The ``K-1`` gaps between consecutive knots, starting at 0, in the internal
            time unit. ``None`` places the knots uniformly on ``[0, t_max]``.
        t_max: Extent of the knots when ``knot_gaps`` is ``None``.
        spline_smoothness_reg: Weight of a penalty on second differences of the knot heights.
        terminating: Each event type occurs at most once per sequence.
        dataset_stats: Accepted for a uniform constructor; not used by this model.
    """

    def __init__(
        self,
        D: Optional[int] = None,
        *,
        config: Optional[TransformerConfig] = None,
        num_bins: int = 5,
        knot_gaps: Optional[torch.Tensor] = None,
        t_max: float = 1.0,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats=None,
        spline_smoothness_reg: float = 0.0,
    ):
        super().__init__(
            D, config,
            lambda c: SplineHead(
                c.n_embd, c.num_event_types, num_bins=num_bins, knot_gaps=knot_gaps, t_max=t_max,
                smoothness_reg=spline_smoothness_reg,
            ),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


class NeuralPiecewiseConstantProcess(_TransformerHeadTPP):
    """Neural TPP whose intensity is a step function in the time since the last event.

    Like :class:`NeuralSplineProcess`, with height :math:`h_{d,k}` on :math:`[x_k, x_{k+1})`
    instead of linear interpolation. Same arguments, without the smoothness penalty.
    """

    def __init__(
        self,
        D: Optional[int] = None,
        *,
        config: Optional[TransformerConfig] = None,
        num_bins: int = 5,
        knot_gaps: Optional[torch.Tensor] = None,
        t_max: float = 1.0,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        dataset_stats=None,
    ):
        super().__init__(
            D, config,
            lambda c: PiecewiseConstantHead(c.n_embd, c.num_event_types, num_bins=num_bins, knot_gaps=knot_gaps, t_max=t_max),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


class THPProcess(_TransformerHeadTPP):
    """Transformer Hawkes Process (Zuo et al., ICML 2020) on the shared TorchPP transformer.

    ``lambda_d(t) = softplus_beta(w_d tau + (W h_i)_d + b_d)`` with per-type ``w``, ``b`` and a
    learnable per-type softplus scale. No closed form: integrated per interval with the
    trapezoidal rule.
    """

    def __init__(
        self,
        D: Optional[int] = None,
        *,
        config: Optional[TransformerConfig] = None,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            D, config, lambda c: THPHead(c.n_embd, c.num_event_types),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


class SAHPProcess(_TransformerHeadTPP):
    """Self-Attentive Hawkes Process (Zhang et al., ICML 2020) on the shared TorchPP transformer.

    ``lambda_d(t) = softplus_beta(mu_d + (eta_d - mu_d) exp(-gamma_d tau))`` with
    ``mu, eta = GELU(W h_i)`` and ``gamma = softplus(W h_i)``. Integrated numerically.
    """

    def __init__(
        self,
        D: Optional[int] = None,
        *,
        config: Optional[TransformerConfig] = None,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            D, config, lambda c: SAHPHead(c.n_embd, c.num_event_types),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


class NeuralMLPProcess(_TransformerHeadTPP):
    """Neural TPP with an MLP intensity: ``lambda(t) = softplus_beta(MLP([h_i ; sin_enc(tau)]))``.

    The most flexible head; integrated numerically with randomised trapezoid nodes.
    """

    def __init__(
        self,
        D: Optional[int] = None,
        *,
        config: Optional[TransformerConfig] = None,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        n_hidden: int = 128,
        n_layers: int = 2,
        time_emb_dim: int | None = None,
    ):
        super().__init__(
            D, config,
            lambda c: MLPHead(c.n_embd, c.num_event_types, n_hidden=n_hidden, n_layers=n_layers, time_emb_dim=time_emb_dim),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )



# ===========================================================================
# IntensityFree (Shchur et al., ICLR 2020)
# ===========================================================================


class IntensityFreeProcess(_NeuralEncoderMixin, DensityBasedTPP):
    """Intensity-free TPP: a log-normal mixture density on the inter-event time.

    Shchur et al., *Intensity-Free Learning of Temporal Point Processes* (ICLR 2020). An encoder
    summarises the history :math:`H`; heads predict a :math:`K`-component log-normal mixture for
    the time since the last event, :math:`\\tau = t - t_{\\mathrm{last}}`, and a categorical
    distribution over the next event type:

    .. math:: p(t, d \\mid H) = f(\\tau \\mid H)\\; p(d \\mid H)

    The type does not depend on the time given the history, as in the original model. The
    predictive contract is computed from :math:`f`, its survival :math:`S` and :math:`p(d)`
    directly; :meth:`intensity` returns the implied hazard :math:`(f/S)\\,p(d)` for plotting.
    In terminating mode the time law is restricted to the event types still possible
    (see ``docs/models.md``).

    Params layout: ``(B, L+1, 3K + D)`` — ``[locs(K), log_scales(K), log_weights(K),
    mark_logits(D)]``.

    Args:
        encoder: History encoder: a :class:`~torchpp.modules.nn.encoder.GRUEncoder` (as in the
            original model) or another :class:`SequenceEncoder`, e.g. the shared transformer.
        num_mix_components: Number of mixture components :math:`K`.
        terminating: Each event type occurs at most once per sequence.
        seed: Seed for the parameter initialisation.
    """

    def __init__(
        self,
        encoder: SequenceEncoder,
        *,
        num_mix_components: int = 8,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            encoder=encoder,
            terminating=terminating,
            seed=seed,
            time_scale=time_scale,
            token_roles=token_roles,
            sampling_config=sampling_config,
        )
        self.K = int(num_mix_components)
        # No per-dataset log-inter-time normalisation: time_scale already
        # normalises inter-event times to O(1).

        n_embd = encoder.n_embd
        self.mix_linear = torch.nn.Linear(n_embd, 3 * self.K)
        self.mark_linear = torch.nn.Linear(n_embd, self.D)

    # ------------------------------------------------------------------
    # Subclass contract
    # ------------------------------------------------------------------

    def _get_params(self, ts: BatchedMVEventData) -> torch.Tensor:
        h = self._encode(ts)  # (B, L, n_embd)
        return torch.cat([self.mix_linear(h), self.mark_linear(h)], dim=-1)  # (B, L, 3K+D)

    def _unpack(self, params: torch.Tensor, dtype: torch.dtype):
        """Split packed params into a mixture distribution and mark log-probs.

        ``params`` has trailing dim ``3K + D``; leading dims are arbitrary.
        Returns ``(dist, mark_log_probs)`` where ``dist`` has the leading shape
        as batch shape and ``mark_log_probs`` has shape ``(..., D)``.
        """
        K = self.K
        locs = params[..., :K].to(dtype)
        log_scales = clamp_preserve_gradients(params[..., K : 2 * K], _LOG_SCALE_MIN, _LOG_SCALE_MAX).to(dtype)
        log_weights = torch.log_softmax(params[..., 2 * K : 3 * K], dim=-1).to(dtype)
        mark_log_probs = torch.log_softmax(params[..., 3 * K :], dim=-1).to(dtype)
        dist = LogNormalMixtureDistribution(
            locs=locs,
            log_scales=log_scales,
            log_weights=log_weights,
        )
        return dist, mark_log_probs

    def _predictable_mark_log_probs(self, mark_log_probs: torch.Tensor) -> torch.Tensor:
        """Restrict the mark categorical to predictable types (role mask).

        Masks the non-predictable (context) columns to ``-inf`` and
        renormalises (log-softmax over the predictable columns), so the mark
        distribution assigns exactly zero probability to a context type.  Trailing
        dim is ``D``; leading dims are arbitrary.  Under the default all-True
        ``predictable_mask`` this returns the input unchanged (renorm over all ``D``
        equals the ``_unpack`` log-softmax).
        """
        if bool(self.predictable_mask.all()):
            return mark_log_probs
        masked = mark_log_probs.masked_fill(~self.predictable_mask, float("-inf"))
        return masked - torch.logsumexp(masked, dim=-1, keepdim=True)

    # ------------------------------------------------------------------
    # DensityBasedTPP hooks — realized from the mixture + mark head
    # ------------------------------------------------------------------

    def _history_dist(self, t: torch.Tensor, ts: BatchedMVEventData):
        """Full-history mixture at the last observed event and tau = t - t_last per query.

        The predictive next-event density conditions on the WHOLE history H (the mark head's
        right-limit column after all events); the inter-event time is measured from
        ``t_last = ts.last_event_time``, not from the event before ``t`` (that would jump at the
        exact boundary ``t = t_last``).  Returns ``(dist, tau)`` with ``dist`` batch shape
        matching ``t`` (``(B,)`` or ``(B, Q)``).
        """
        t_last = self._last_event_time(ts)  # (B,) — padding-aware last real event
        params = self._full_history_params(ts)  # (B, 3K+D) — column after all events
        if t.dim() == 2:
            params = params.unsqueeze(1).expand(params.shape[0], t.shape[1], params.shape[-1])
            tau = (t - t_last.unsqueeze(1)).clamp(min=_MIN_INTER_EVENT_TIME)  # (B, Q)
        else:
            tau = (t - t_last).clamp(min=_MIN_INTER_EVENT_TIME)  # (B,)
        dist, _ = self._unpack(params, dtype=t.dtype)
        return dist, tau

    def _log_remaining_mark_mass(self, ts: BatchedMVEventData) -> torch.Tensor:
        """log A = log Σ_{d active} p(d | H), the mark mass on still-active *predictable*
        types.  ``(B,)``.

        ``A`` is the scale factor of the restricted terminating process (class
        "Terminating mode" derivation); ``A = 1`` when every predictable type is still
        active.  The mark law is predictable-renormalized first: context
        types are outside the competing-risks set, so they carry zero mass and never
        enter ``A``.  This makes the predictive-path ``A`` (survival/density hooks)
        consistent with the training-path ``A`` in ``_event_log_density_sum``.  Inert
        under the default all-True mask (the renorm is the identity there).
        """
        dtype = ts.time_points.dtype
        _, mark_log_probs = self._unpack(self._full_history_params(ts), dtype=dtype)  # (B, D)
        mark_log_probs = self._predictable_mark_log_probs(mark_log_probs)  # context types -> zero mass
        active = self._get_termination_mask(ts)  # (B, D) bool — not yet occurred
        return torch.logsumexp(mark_log_probs.masked_fill(~active, float("-inf")), dim=-1)  # (B,)

    def _log_density_time_given_mark(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """log p(t | m, H) = log f(τ), the SAME inter-event density for every mark (IFTPP is
        mark ⟂ time), broadcast over the ``D`` mark axis → ``(B,[Q,]D)``.

        Terminating: the reduced-process density ``f'(τ) = A·f·S^{A-1}`` (class
        "Terminating mode"); non-terminating is ``f`` directly (the A=1 case).
        """
        if t.shape[0] == 0:
            return torch.zeros(*t.shape, self.D, dtype=t.dtype, device=t.device)
        dist, tau = self._history_dist(t, ts)
        log_f = dist.log_prob(tau)  # (B,[Q])
        if self.terminating:
            log_A = self._log_remaining_mark_mass(ts)  # (B,)
            log_S = dist.log_survival_function(tau)
            if log_f.dim() == 2:
                log_A = log_A.unsqueeze(1)
            A = log_A.exp()
            reduced = log_A + log_f + (A - 1.0) * log_S
            log_f = torch.where(A == 0, torch.full_like(reduced, float("-inf")), reduced)  # fully terminated -> no next event
        return log_f.unsqueeze(-1).expand(*log_f.shape, self.D)  # (B,[Q,]D) — identical across marks

    def _log_survival_time_given_mark(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """log S(t | m, H) = log S(τ), the SAME survival for every mark, broadcast over ``D`` → ``(B,[Q,]D)``.

        Terminating: the reduced survival ``S'(τ) = S^A`` (class "Terminating mode");
        a fully terminated history (``A = 0``) survives forever (``log S' = 0``).
        """
        if t.shape[0] == 0:
            return torch.zeros(*t.shape, self.D, dtype=t.dtype, device=t.device)
        dist, tau = self._history_dist(t, ts)
        log_S = dist.log_survival_function(tau)  # (B,[Q])
        if self.terminating:
            A = self._log_remaining_mark_mass(ts).exp()  # (B,)
            if log_S.dim() == 2:
                A = A.unsqueeze(1)
            log_S = torch.where(A == 0, torch.zeros_like(log_S), A * log_S)  # S^A; A=0 -> S=1 (avoid 0*-inf)
        return log_S.unsqueeze(-1).expand(*log_S.shape, self.D)  # (B,[Q,]D) — identical across marks

    def _log_prob_mark(self, ts: BatchedMVEventData) -> torch.Tensor:
        """log p(m | H) — mark head evaluated after all events (full-history column).  ``(B, D)``.

        Restricted to predictable types (context types get zero mass); composed
        BEFORE the terminating active-set renorm so both exclusions share one renorm.
        Terminating: occurred types also get ``-inf`` and the remaining mass is
        renormalised (log-softmax over the still-active predictable types), so no
        probability is assigned to a type that can no longer occur.
        """
        dtype = ts.time_points.dtype
        if ts.time_points.shape[0] == 0:
            return torch.zeros(0, self.D, dtype=dtype, device=ts.time_points.device)
        _, mark_log_probs = self._unpack(self._full_history_params(ts), dtype=dtype)  # (B, D)
        mark_log_probs = self._predictable_mark_log_probs(mark_log_probs)  # zero mass on context types
        if not self.terminating:
            return mark_log_probs
        active = self._get_termination_mask(ts)  # (B, D) bool — not yet occurred
        masked = mark_log_probs.masked_fill(~active, float("-inf"))
        denom = torch.logsumexp(masked, dim=-1, keepdim=True)  # (B, 1) = log A
        # Renormalise over the active types; a fully terminated row (denom = -inf) stays all -inf.
        return torch.where(torch.isneginf(denom), masked, masked - denom)

    def _event_log_density_sum(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Sum_i [log f(tau_i) + log p(m_i | H_i)] over valid events.  ``(B,)``.

        Gathers per-event mixture params causally (as ``_sequence_intensities`` did),
        with the padding / empty-sequence / terminating-repeat handling that
        ``_event_log_intensity_sum`` applies for the intensity family.
        """
        B, L = ts.time_points.shape
        device = ts.time_points.device
        if L == 0:
            return torch.zeros(B, device=device)

        valid_events = ts.event_mask  # (B, L)
        # Role/origin mask: score only predictable-typed events, and — under the
        # no-origin (condition-on-first) regime — drop the first event and its ties; shared with
        # the intensity family and the −log s Jacobian count via ``_scored_mask``.  The
        # mark head is predictable-renormalized below.  The mark-mixture censoring
        # survival (``_log_survival_marginal`` in ``DensityBasedTPP.likelihood``) needs no
        # masking: IFTPP's survival is mark-independent and Σ_m p(m) = 1 after renorm, so
        # Σ_m p(m)·S(τ) = S(τ) is invariant to the mark restriction.
        scored = self._scored_mask(ts)  # (B, L)
        params, tau = self._event_params(ts)  # (B, L, 3K+D), (B, L)
        tp = ts.time_points  # (B, L)
        tau = tau.clamp(min=_MIN_INTER_EVENT_TIME)

        dist, mark_log_probs = self._unpack(params, dtype=tp.dtype)  # dist batch (B, L); marks (B, L, D)
        # Predictable-renormalized mark head: the scored per-event log p(m|H) uses the
        # same context-masked distribution as ``_log_prob_mark`` (context types → zero mass);
        # inert under the all-True mask.  Also feeds the terminating active-mark-mass ``A``
        # below, keeping it consistent with ``_log_prob_mark`` and the predictive-path ``A``
        # in ``_log_remaining_mark_mass`` (both predictable-renormalized): context types
        # contribute zero mass to ``A``, and the repeated-type gate is scoped to predictable
        # types (``_has_repeated_event_types``), so a repeated context type is not impossible.
        mark_log_probs = self._predictable_mark_log_probs(mark_log_probs)
        log_f = dist.log_prob(tau)  # (B, L)
        log_pm = mark_log_probs.gather(2, ts.event_types_idx_safe.unsqueeze(-1)).squeeze(-1)  # (B, L)
        log_event = (log_f + log_pm).masked_fill(~scored, 0.0)  # (B, L)
        log_sum = log_event.sum(dim=1)  # (B,)

        log_sum = log_sum.masked_fill(scored.sum(dim=1) == 0, 0.0)  # no scorable events -> 0
        if self.terminating:
            # Occurred types carry no survival penalty after their occurrence, so each
            # interval's survival covers only the types still active when it starts.  This
            # adds Σ_i (A_i - 1)·log S(τ_i) to the per-event term (A_i the active mark mass
            # over [t_{i-1}, ·)), matching the intensity-harness likelihood.
            log_S = dist.log_survival_function(tau)  # (B, L)
            t_start = self._event_starts(ts)  # (B, L) interval start t_{i-1}
            t_term = self._get_termination_times(ts)  # (B, D)
            active = t_term.unsqueeze(1) > t_start.unsqueeze(2)  # (B, L, D): type active over interval i
            A = (mark_log_probs.exp() * active.to(mark_log_probs.dtype)).sum(dim=-1)  # (B, L)
            correction = ((A - 1.0) * log_S).masked_fill(~valid_events, 0.0)  # (B, L)
            log_sum = log_sum + correction.sum(dim=1)
            # A repeated type is impossible under first-occurrence semantics (log p = -inf).
            log_sum = log_sum.masked_fill(self._has_repeated_event_types(ts), float("-inf"))
        return log_sum

    def _draw_next(self, ts_current: MVEventData, rng):
        """Draw the next (time, mark) directly from the mixture + mark head."""
        device = ts_current.time_points.device
        batched = single_batch(ts_current, None)
        t_last = self._last_event_time(batched)  # (1,) — padding-aware last real event
        params = self._full_history_params(batched)  # (1, 3K+D)
        dist, mark_log_probs = self._unpack(params, dtype=t_last.dtype)  # dist batch (1,); marks (1, D)
        mark_log_probs = self._predictable_mark_log_probs(mark_log_probs)  # context types -> zero mass
        t_next = t_last + self._sample_mixture(dist, rng, device)  # (1,)

        probs = mark_log_probs.exp()[0]  # (D,)
        if self.terminating:
            # Only predictable types compete: context types are never in the active set.
            # Inert under the default all-True mask.
            active = self._get_termination_mask(batched)[0] & self.predictable_mask  # (D,) active predictable
            probs = probs * active.to(probs.dtype)
            total = probs.sum()
            if total <= 0:  # no mark mass on the remaining types -> uniform over them
                remaining = torch.where(active)[0]
                if remaining.numel() == 0:
                    return None
                pick = torch.randint(remaining.numel(), (1,), generator=rng, device=device)
                return t_next, remaining[pick], active.to(probs.dtype) / active.sum()
            probs = probs / total
        type_idx = torch.multinomial(probs, num_samples=1, generator=rng)  # (1,)
        return t_next, type_idx, probs

    def _sample_mixture(self, dist, rng, device) -> torch.Tensor:
        """Reproducible draw of one inter-event time per batch row from the log-normal mixture.

        ``torch.distributions.sample`` ignores a generator, so we draw the component and
        the base normal manually with ``rng`` and push them through the mixture's
        affine/exp transforms.
        """
        gmm = dist.base_dist  # MixtureSameFamily
        probs = torch.softmax(gmm.mixture_distribution.logits, dim=-1)  # (B, K)
        k = torch.multinomial(probs, num_samples=1, generator=rng)  # (B, 1)
        loc_k = gmm.component_distribution.loc.gather(-1, k).squeeze(-1)  # (B,)
        scale_k = gmm.component_distribution.scale.gather(-1, k).squeeze(-1)  # (B,)
        z = loc_k + scale_k * torch.randn(loc_k.shape, generator=rng, device=device, dtype=loc_k.dtype)  # (B,)
        for transform in dist.transforms:
            z = transform(z)
        return z  # (B,) inter-event time

    # ------------------------------------------------------------------
    # Diagnostic hazard (plotting only — OFF the contract path)
    # ------------------------------------------------------------------

    def _hazard_scaled(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Diagnostic hazard ``λ_d(t) = (f(τ)/S(τ))·p(d|H)`` in scaled units, behind :meth:`intensity`.

        Only for plotting: nothing in the likelihood, predictions, evaluation or sampling uses it.
        """
        if t.dim() == 1:
            if t.shape[0] == 0:
                return torch.zeros(0, self.D, dtype=t.dtype, device=t.device)
            dist, mark_log_probs = self._unpack(self._get_params_at_time(t, ts), dtype=t.dtype)
            tau = (t - ts.event_time_before(t)).clamp(min=_MIN_INTER_EVENT_TIME)  # (B,)
            hazard = torch.exp(dist.log_prob(tau) - dist.log_survival_function(tau))  # (B,)
            out = hazard.unsqueeze(-1) * mark_log_probs.exp()  # (B, D)
            if self.terminating:
                out = out * self._get_termination_mask(ts, t=t).to(out.dtype)
            return out
        if t.shape[0] == 0:
            return torch.zeros(0, t.shape[1], self.D, dtype=t.dtype, device=t.device)
        dist, mark_log_probs = self._unpack(self._get_params_at_queries(t, ts), dtype=t.dtype)  # batch (B, Q)
        tau = (t - self._event_time_before_queries(t, ts)).clamp(min=_MIN_INTER_EVENT_TIME)  # (B, Q)
        hazard = torch.exp(dist.log_prob(tau) - dist.log_survival_function(tau))  # (B, Q)
        out = hazard.unsqueeze(-1) * mark_log_probs.exp()  # (B, Q, D)
        if self.terminating:
            out = out * self._terminated_mask(t, ts).to(out.dtype)
        return out

    # ------------------------------------------------------------------
    # Point predictor: closed-form analytical mean of the next event time
    # ------------------------------------------------------------------

    def _time_mean_scaled(self, ts: BatchedMVEventData) -> torch.Tensor:
        """E[t_next | H] via the closed-form log-normal mixture mean (scaled units)."""
        return self._analytical_mean_next_event_time(ts)

    def _analytical_mean_next_event_time(self, ts: BatchedMVEventData) -> torch.Tensor:
        """``t_last + E[tau]`` using the closed-form log-normal mixture mean.

        ``E[tau] = sum_k w_k · exp(loc_k + 0.5·scale_k^2)``.  When the history was observed
        beyond its last event (``T_obs > t_last``), the mean is conditional on
        ``tau > a = T_obs − t_last`` via the log-normal partial expectation
        ``E[tau·1(tau > a)] = exp(loc + scale²/2)·Φ((loc + scale² − log a)/scale)``.
        """
        t_last = self._last_event_time(ts)  # (B,) padding-aware last real event
        params = self._full_history_params(ts)  # (B, 3K+D)
        K, dtype = self.K, ts.time_points.dtype
        locs = params[..., :K].to(dtype)
        scales = clamp_preserve_gradients(params[..., K : 2 * K], _LOG_SCALE_MIN, _LOG_SCALE_MAX).exp().to(dtype)
        log_weights = torch.log_softmax(params[..., 2 * K : 3 * K], dim=-1).to(dtype)
        # E[τ] for a log-normal mixture (no per-dataset log-normalisation):
        # E[exp(N(loc, scale²))] = exp(loc + ½ scale²).
        log_component_means = locs + 0.5 * scales**2  # (B, K)
        e_tau = torch.logsumexp(log_weights + log_component_means, dim=-1).exp()  # (B,)
        a = self._forecast_origin(ts) - t_last  # (B,) observed event-free gap
        censored = a > 0
        if not bool(censored.any()):
            mean = t_last + e_tau
        else:
            log_a = torch.log(a.clamp(min=_MIN_INTER_EVENT_TIME)).unsqueeze(-1)  # (B, 1)
            log_partial = log_weights + log_component_means + torch.special.log_ndtr((locs + scales**2 - log_a) / scales)
            log_surv = log_weights + torch.special.log_ndtr((locs - log_a) / scales)
            e_cond = (torch.logsumexp(log_partial, dim=-1) - torch.logsumexp(log_surv, dim=-1)).exp()  # E[τ | τ > a]
            mean = t_last + torch.where(censored, e_cond, e_tau)
        # Terminating: E[τ | τ > a] = a + ∫_a^∞ S^A dτ / S(a)^A, integrated in log τ.
        return self._terminating_next_event_mean(
            ts, mean, t_last, lambda A: self._terminating_mean_tau(locs, scales, log_weights, A, a)
        )

    def _terminating_next_event_mean(
        self, ts: BatchedMVEventData, mean: torch.Tensor, t_last: torch.Tensor, reduced_mean
    ) -> torch.Tensor:
        """Next-event mean ``(B,)`` of a terminating model, given the non-terminating ``mean``.

        With a type already occurred the next-event survival is ``S(tau)^A``, ``A`` the remaining
        mark mass: ``reduced_mean(A)`` gives ``E[tau | tau > a]`` under it. ``A = 1`` (no type has
        occurred yet) is the unreduced law ``mean``; ``A = 0`` has no next event (``inf``).
        """
        if not self.terminating:
            return mean
        active = self._get_termination_mask(ts) | ~self.predictable_mask  # (B, D)
        reduced = ~active.all(dim=-1)
        if not bool(reduced.any()):
            return mean
        A = self._log_remaining_mark_mass(ts).exp().to(ts.time_points.dtype)  # (B,)
        mean = torch.where(reduced, t_last + reduced_mean(A), mean)
        return torch.where(A == 0, torch.full_like(mean, float("inf")), mean)

    @staticmethod
    def _terminating_mean_tau(
        locs: torch.Tensor,
        scales: torch.Tensor,
        log_weights: torch.Tensor,
        A: torch.Tensor,
        a: torch.Tensor,
        num_points: int = 4001,
    ) -> torch.Tensor:
        """E[τ | τ > a] under the survival S(τ)^A of a log-normal mixture.  ``(B,)``.

        ``E = a + ∫_a^∞ S^A dτ / S(a)^A``.  The integral is a trapezoid in ``x = log τ`` from
        ``max(a, e^lo)`` to ``e^hi``, with ``lo``/``hi`` 12 scales beyond the outermost components
        (S ≈ 1 below ``e^lo``, and S^A is negligible above ``e^hi``).
        """
        work = torch.float64
        locs, scales, log_weights, A, a = (v.to(work) for v in (locs, scales, log_weights, A, a))
        a = a.clamp(min=0.0)
        lo = (locs - 12.0 * scales).min(dim=-1).values  # (B,)
        hi = (locs + 12.0 * scales).max(dim=-1).values
        log_a = torch.log(a.clamp(min=torch.finfo(work).tiny))
        start = torch.maximum(lo, log_a)
        frac = torch.linspace(0.0, 1.0, num_points, dtype=work, device=locs.device)
        x = start.unsqueeze(1) + (hi - start).clamp(min=0.0).unsqueeze(1) * frac  # (B, Q)

        def log_survival(log_tau: torch.Tensor) -> torch.Tensor:  # (B, ...) -> (B, ...)
            z = (locs.view(locs.shape[0], *([1] * (log_tau.dim() - 1)), -1) - log_tau.unsqueeze(-1)) / scales.view(
                scales.shape[0], *([1] * (log_tau.dim() - 1)), -1
            )
            lw = log_weights.view(log_weights.shape[0], *([1] * (log_tau.dim() - 1)), -1)
            return torch.logsumexp(lw + torch.special.log_ndtr(z), dim=-1)

        integral = torch.trapezoid(torch.exp(A.unsqueeze(1) * log_survival(x) + x), x, dim=1)
        integral = integral + (torch.exp(start) - a).clamp(min=0.0)  # [a, e^lo]: S ≈ 1
        log_S_a = torch.where(a > 0, log_survival(log_a), torch.zeros_like(a))
        return (a + integral * torch.exp(-A * log_S_a)).to(A.dtype)


# ===========================================================================
# Quantile TPP (Ben Taieb, AISTATS 2022)
# ===========================================================================


def _crps_objective(model, ts, *, mark_weight: float = 1.0) -> torch.Tensor:
    """Objective function of ``"crps"``: ``model``'s CRPS loss of a native-unit batch, ``(B,)``."""
    return model._crps_loss(ts, mark_weight=mark_weight)


def _validate_crps(model, kwargs: dict) -> dict:
    """Options of ``"crps"``: ``mark_weight`` (float >= 0); a terminating model refuses it."""
    unknown = sorted(set(kwargs) - {"mark_weight"})
    if unknown:
        raise ValueError(f"Objective 'crps' got unknown options {unknown}; allowed: ['mark_weight'].")
    weight = float(kwargs.get("mark_weight", 1.0))
    if weight < 0.0:
        raise ValueError(f"mark_weight must be non-negative, got {weight}.")
    if model.terminating:
        raise ValueError("Objective 'crps' is not defined for a terminating model.")
    return {"mark_weight": weight}


_QUANTILE_OBJECTIVES = {"crps": ObjectiveSpec(_crps_objective, validate=_validate_crps)}


class QuantileTPP(IntensityFreeProcess):
    """Quantile-function TPP: a rational-quadratic spline quantile function of the inter-event time.

    Ben Taieb, *Learning Quantile Functions for Temporal Point Processes with Recurrent Neural
    Splines* (AISTATS 2022). An encoder summarises the history :math:`H`; a linear head predicts the
    quantile function :math:`Q(\\alpha \\mid H)` of :math:`\\tau = t - t_{\\mathrm{last}}` as a monotone
    rational-quadratic spline with ``num_bins`` bins on :math:`\\alpha \\in [0, x_K]` and an exponential
    tail beyond (see :mod:`torchpp.modules.nn.rq_quantile`). The CDF is the closed-form inverse of
    :math:`Q`, the density is :math:`1 / Q'(F(\\tau))`, and sampling evaluates :math:`Q` at a uniform
    draw. The mark is an independent categorical given the history, as in
    :class:`IntensityFreeProcess` (the paper treats unmarked processes).

    The model is trained by the likelihood of the inherited density contract by default;
    ``set_objective("crps")`` selects the paper's closed-form CRPS (see ``_QUANTILE_OBJECTIVES``).

    Params layout: ``(B, L+1, 3K + 2 + D)`` with ``K = num_bins`` — ``[width logits(K),
    height logits(K), derivative logits(K+1), log y_K(1), mark_logits(D)]``.

    Args:
        encoder: History encoder, as for :class:`IntensityFreeProcess`.
        num_bins: Number of spline bins :math:`K`.
        tail_start: Probability level :math:`x_K` where the spline hands over to the exponential tail.
        terminating: Each event type occurs at most once per sequence.
        seed: Seed for the parameter initialisation.
    """

    def __init__(
        self,
        encoder: SequenceEncoder,
        *,
        num_bins: int = 8,
        tail_start: float = 0.95,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        if not 0.0 < tail_start < 1.0:
            raise ValueError(f"tail_start must lie in (0, 1), got {tail_start}")
        super().__init__(
            encoder,
            num_mix_components=1,
            terminating=terminating,
            seed=seed,
            time_scale=time_scale,
            token_roles=token_roles,
            sampling_config=sampling_config,
        )
        self.num_bins = int(num_bins)
        self.tail_start = float(tail_start)
        # Replaces the single-component mixture head of the parent.
        self.mix_linear = torch.nn.Linear(encoder.n_embd, 3 * self.num_bins + 2)
        with torch.no_grad():  # start from a near-uniform spline of unit-scale gaps
            self.mix_linear.weight.mul_(0.1)
            self.mix_linear.bias.zero_()

    # ------------------------------------------------------------------
    # Training objective: likelihood (default) or the CRPS of the paper
    # ------------------------------------------------------------------

    def _objective_table(self) -> Mapping[str, ObjectiveSpec]:
        """``"crps"``, the continuous ranked probability score of Ben Taieb (2022), besides the likelihood.

        It is summed over the scored events, plus ``mark_weight`` times the negative log-probability
        of each event's mark (option ``mark_weight``, float >= 0, default 1.0). The CRPS is the
        closed-form quantile score integral of the spline
        (:meth:`~torchpp.modules.nn.rq_quantile.RQSplineQuantileDistribution.crps`), in scaled time
        units. The censored interval after the last event has no term. A terminating model refuses
        it: its next-event law ``S^A`` has no closed-form CRPS here.
        """
        return _QUANTILE_OBJECTIVES

    def _crps_loss(self, ts: BatchedMVEventData, *, mark_weight: float = 1.0) -> torch.Tensor:
        """``sum_i [CRPS(tau_i) + mark_weight * (-log p(m_i | H_i))]`` over the scored events.  ``(B,)``.

        ``ts`` has native times; the CRPS is in scaled time units.
        """
        scored = self._scored_mask(ts)  # (B, L)
        ts = self._scaled_ts(ts)
        B, L = ts.time_points.shape
        if L == 0:
            return torch.zeros(B, dtype=ts.time_points.dtype, device=ts.time_points.device)
        tp = ts.time_points
        params, tau = self._event_params(ts)  # (B, L, 3K+2+D), (B, L)
        tau = tau.clamp(min=_MIN_INTER_EVENT_TIME)
        dist, mark_log_probs = self._unpack(params, dtype=tp.dtype)
        mark_log_probs = self._predictable_mark_log_probs(mark_log_probs)
        log_pm = mark_log_probs.gather(2, ts.event_types_idx_safe.unsqueeze(-1)).squeeze(-1)
        per_event = dist.crps(tau) - mark_weight * log_pm
        return per_event.masked_fill(~scored, 0.0).sum(dim=1)

    def _unpack(self, params: torch.Tensor, dtype: torch.dtype):
        """Split packed params into a spline quantile distribution and mark log-probs.

        ``params`` has trailing dim ``3K + 2 + D``; leading dims are arbitrary.
        """
        n = 3 * self.num_bins + 2
        x, y, delta = rq_spline_params(params[..., :n].to(dtype), self.num_bins, tail_start=self.tail_start)
        mark_log_probs = torch.log_softmax(params[..., n:], dim=-1).to(dtype)
        return RQSplineQuantileDistribution(x, y, delta), mark_log_probs

    def _sample_mixture(self, dist, rng, device) -> torch.Tensor:
        """Reproducible inter-event draw ``Q(u)``, ``u ~ U(0, 1)``, one per batch row."""
        shape = dist.x_K.shape
        u = torch.rand(shape, generator=rng, device=device, dtype=dist.x_K.dtype)
        return dist.quantile(u.clamp(max=1.0 - torch.finfo(u.dtype).eps))

    def _quantile_scaled(self, u, ts: BatchedMVEventData) -> torch.Tensor:
        """Closed-form :meth:`time_quantile` on a scaled history, in scaled units.  ``(B,)``.

        With ``a = T_obs - t_last`` and ``alpha_a = F(a)`` the conditional law of the next event
        given no event in ``(t_last, T_obs]`` has quantile ``t_last + Q(alpha_a + u (1 - alpha_a))``.
        Terminating: the conditional survival is ``(S(tau) / S(a))^A`` with ``A`` the remaining mark
        mass, so the quantile is ``t_last + Q(1 - (1 - alpha_a) (1 - u)^(1/A))``, and ``+inf`` for
        ``A = 0``. ``u`` is a scalar or ``(B,)``, capped at ``SamplingConfig.quantile_cap``.
        """
        cfg = self.sampling_config
        t_last = self._last_event_time(ts).double()  # (B,)
        origin = self._forecast_origin(ts).double()
        if not torch.is_tensor(u):
            u = torch.full_like(origin, float(u))
        u = u.to(device=origin.device, dtype=torch.float64).clamp(max=cfg.quantile_cap)
        dist, _ = self._unpack(self._full_history_params(ts), dtype=torch.float64)
        log_s_a = dist.log_survival_function((origin - t_last).clamp(min=0.0))  # log S(a), exact in the tail
        log_factor = torch.log1p(-u)
        if self.terminating:
            A = self._log_remaining_mark_mass(ts).exp().to(torch.float64)
            log_factor = log_factor / A.clamp(min=1e-12)
        # Inverted in log-survival space: a survival that underflows in 1 - alpha_a still gives a time after ``a``.
        q = t_last + dist.quantile_from_log_survival(log_s_a + log_factor)
        if self.terminating:
            q = torch.where(A == 0, torch.full_like(q, float("inf")), q)
        return q

    def _analytical_mean_next_event_time(self, ts: BatchedMVEventData) -> torch.Tensor:
        """``t_last + E[tau | tau > T_obs - t_last]`` from the closed-form spline and tail integrals.

        Terminating: the next-event survival is ``S(tau)^A`` (``A`` the remaining mark mass), whose
        mean is integrated numerically; ``A = 0`` has no next event.
        """
        t_last = self._last_event_time(ts)  # (B,)
        dtype = ts.time_points.dtype
        dist, _ = self._unpack(self._full_history_params(ts), dtype=dtype)
        a = (self._forecast_origin(ts) - t_last).clamp(min=0.0)  # (B,) observed event-free gap
        alpha_a = dist.cdf(a)
        e_cond = dist.partial_mean(alpha_a) / (1.0 - alpha_a).clamp(min=1e-12)  # E[tau | tau > a]
        # Beyond the last knot the tail is exponential: E[tau | tau > a] = a + tail_scale.
        e_cond = torch.where(a >= dist.y_K, a + dist.tail_scale, e_cond)
        mean = t_last + torch.where(a > 0, e_cond, dist.mean())
        return self._terminating_next_event_mean(
            ts, mean, t_last, lambda A: self._terminating_mean_spline(dist, A, a)
        )

    @staticmethod
    def _terminating_mean_spline(dist, A: torch.Tensor, a: torch.Tensor, num_points: int = 4001) -> torch.Tensor:
        """``E[tau | tau > a]`` under the survival ``S(tau)^A``.  ``(B,)``.

        ``E = a + int_a^inf (S / S(a))^A d tau``; the integral is a trapezoid on a cubically spaced
        grid out to ``y_K + 40 / A`` tail scales plus the closed-form exponential remainder.
        """
        A_safe = A.clamp(min=1e-3)
        span = dist.y_K + 40.0 * dist.tail_scale / A_safe  # (B,)
        g = torch.linspace(0.0, 1.0, num_points, dtype=a.dtype, device=a.device) ** 3
        tau = a.unsqueeze(1) + (span - a).clamp(min=0.0).unsqueeze(1) * g  # (B, N)
        sd = dist.__class__(*(v.unsqueeze(1) for v in (dist.x, dist.y, dist.delta)))
        log_S_a = dist.log_survival_function(a)
        # (S(tau) / S(a))^A, formed in log space so that a gap far in the tail does not underflow.
        surv = torch.exp(A_safe.unsqueeze(1) * (sd.log_survival_function(tau) - log_S_a.unsqueeze(1)))
        integral = torch.trapezoid(surv, tau, dim=1)
        integral = integral + surv[:, -1] * dist.tail_scale / A_safe  # S^A decays at rate A / tail_scale
        return a + integral


# ===========================================================================
# Neural Hawkes Process (Mei & Eisner, NeurIPS 2017)
# ===========================================================================


class NHPProcess(NeuralTPP):
    """Neural Hawkes Process (Mei & Eisner, 2017): a continuous-time LSTM self-modulating intensity.

    A :class:`ContTimeLSTMEncoder` gives the right-limit state ``(c, c_bar, delta, o)`` after each
    event; :class:`~torchpp.modules.nn.heads.CTLSTMHead` decays it to the query time and applies
    ``softplus_beta(W h(t))``. Integrated numerically per interval with the trapezoidal rule.
    With an origin the encoder runs a ``<bos>`` event through the cell at time 0 (see
    :class:`ContTimeLSTMEncoder`, ``bos_event``), so the intensity before the first event
    decays from that state.
    """

    def __init__(
        self,
        encoder: ContTimeLSTMEncoder,
        *,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            encoder,
            CTLSTMHead(encoder.hidden_dim, encoder.num_event_types),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )



class RMTPPProcess(NeuralTPP):
    """Recurrent Marked Temporal Point Process (Du et al., 2016).

    A :class:`~torchpp.modules.nn.encoder.GRUEncoder` summarises the history from the event
    types and log inter-event times (the paper uses a plain RNN). After event :math:`i`
    the next event's time follows the ground intensity and its type a softmax:

    .. math:: \\lambda_d(t) = p(d \\mid h_i)\\,\\exp(v^\\top h_i + b + w\\,(t - t_i)),
              \\quad p(d \\mid h_i) = \\operatorname{softmax}(V h_i + c)_d,

    with one learnable scalar :math:`w` (:class:`~torchpp.modules.nn.heads.RMTPPHead`). The
    cumulative intensity is closed form.

    Args:
        encoder: A :class:`GRUEncoder` (or any encoder with the same output width).
        w_init: Initial value of the time slope ``w``.
    """

    def __init__(
        self,
        encoder: SequenceEncoder,
        *,
        w_init: float = 0.1,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            encoder,
            RMTPPHead(encoder.n_embd, encoder.num_event_types, w_init=w_init),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


class FullyNNProcess(NeuralTPP):
    """FullyNN, marked variant (Omi, Ueda & Aihara, NeurIPS 2019).

    A :class:`~torchpp.modules.nn.encoder.GRUEncoder` summarises the history. The cumulative
    intensity after event :math:`i` is :math:`\\Lambda_d(\\tau) = \\Phi_d(h_i, \\tau) - \\Phi_d(h_i, 0)`
    with :math:`\\Phi_d` a one-hidden-layer network that is increasing in :math:`\\tau`
    (:class:`~torchpp.modules.nn.heads.FullyNNHead`); the intensity is its derivative. The
    cumulative intensity is closed form.

    Args:
        encoder: A :class:`GRUEncoder` (or any encoder with the same output width).
        n_hidden: Width of the monotone network per type.
    """

    def __init__(
        self,
        encoder: SequenceEncoder,
        *,
        n_hidden: int = 32,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            encoder,
            FullyNNHead(encoder.n_embd, encoder.num_event_types, n_hidden=n_hidden),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


# ===========================================================================
# Attentive Neural Hawkes Process (Yang et al., ICLR 2022)
# ===========================================================================


class AttNHPProcess(_EncoderIntensityTPP):
    """Attentive Neural Hawkes Process.

    Unlike THP/NHP there is no per-event
    state that is merely decayed: the intensity at a query time is produced by
    re-running the attention stack with a temporal embedding of that query time,
    attending to the events that strictly precede it (torchPP causal convention).

        lambda_d(t) = ScaledSoftplus( Linear( state(t) ) )_d

    The :class:`AttNHPEncoder` provides the per-event embeddings (cached) and the
    query-time state machinery.  Cumulative intensity is numerical (per-interval
    trapezoid CIConfig).  Because each query re-runs attention, eval cost scales with
    the number of CI grid points.

    Params layout: ``(B, L+1, d_model + d_time)`` — per-event embeddings, with a zeros
    no-history column at column 0.
    """

    def __init__(
        self,
        encoder: AttNHPEncoder,
        *,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
        quadrature_chunk_size: Optional[int] = 10,
    ):
        super().__init__(
            encoder=encoder,
            terminating=terminating,
            seed=seed,
            time_scale=time_scale,
            token_roles=token_roles,
            ci_config=ci_config,
            sampling_config=sampling_config,
        )
        self.intensity_linear = torch.nn.Linear(encoder.state_dim, self.D)
        self.softplus = ScaledSoftplus(self.D)
        # Default chunk_size of the CIConfig: quadrature nodes per batch-folded pass (None: all).
        self.quadrature_chunk_size = quadrature_chunk_size

    def _time_compare_dtype(self, ts: BatchedMVEventData) -> torch.dtype:
        """The encoder compares event and query times at its parameter precision."""
        model_dtype = self.intensity_linear.weight.dtype
        data_dtype = ts.time_points.dtype
        return model_dtype if torch.finfo(model_dtype).eps > torch.finfo(data_dtype).eps else data_dtype

    def _default_ci_config(self) -> CIConfig:
        """Per-interval trapezoid numerical CI, carrying ``quadrature_chunk_size`` as the
        CIConfig memory knob.  Both survival and point-CI route through this one config."""
        return CIConfig("numerical", "interval", "trapezoidal", 100, chunk_size=self.quadrature_chunk_size)

    def _get_params(self, ts: BatchedMVEventData) -> torch.Tensor:
        return self._encode(ts)  # (B, L, d_model + d_time)

    def _event_emb(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-event embeddings (B, L, De), once per cache scope."""
        return self._full_params_cached(ts)[:, 1:, :]  # drop the zeros no-history column

    def _lambda_at_queries(self, ts: BatchedMVEventData, query_times: torch.Tensor) -> torch.Tensor:
        """Intensity at ``query_times`` (B, Q) -> (B, Q, D)."""
        event_emb = self._event_emb(ts)  # (B, L, De)
        state = self.encoder.states_at_queries(
            event_emb, ts.time_points, ts.event_mask, query_times
        )  # (B, Q, state_dim)
        return self.softplus(self.intensity_linear(state))  # (B, Q, D)

    def _intensities_at_queries(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Flat multi-query intensity (batched attention over all queries).

        Each query re-runs attention over the events strictly before its own time
        (events are encoded once inside ``states_at_queries``).  ``(B, Q) -> (B, Q, D)``.
        A single-query need is served by ``_intensities_at_queries(t.unsqueeze(1), ts).squeeze(1)``.
        """
        if query_times.shape[0] == 0:
            return torch.zeros(0, query_times.shape[1], self.D, dtype=query_times.dtype, device=query_times.device)
        return self._lambda_at_queries(ts, query_times)  # (B, Q, D)

    def _interval_intensities(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Structured per-interval intensity via a batch-fold of the node axis. ``(B,R,P) -> (B,R,P,D)``.

        Events are encoded once; the P node axis is folded into the batch dim so the
        attention score matrix stays linear in P (not quadratic, which a query-fold
        would cost). Peak memory is bounded by the CI config's ``chunk_size`` (the caller
        passes the nodes chunk by chunk). Conditioning is strictly-before-query
        (left-limit), matching the flat hook and the survival quadrature.
        """
        B, R, P = query_times.shape
        if B == 0:
            return torch.zeros(0, R, P, self.D, dtype=query_times.dtype, device=query_times.device)
        event_emb = self._event_emb(ts)  # (B, L, De)
        cache = self.encoder.encode_events(event_emb, ts.time_points, ts.event_mask)
        q = query_times.permute(0, 2, 1).reshape(B * P, R)  # (B*P, R)
        state = self.encoder.states_from_cache(cache, q)  # (B*P, R, state_dim)
        lam = self.softplus(self.intensity_linear(state)).reshape(B, P, R, self.D)  # (B, P, R, D)
        return lam.permute(0, 2, 1, 3)  # (B, R, P, D)

    def _sequence_intensities(self, ts: BatchedMVEventData) -> torch.Tensor:
        B, L = ts.time_points.shape
        if L == 0:
            return torch.zeros(B, 0, self.D, device=ts.time_points.device)
        return self._lambda_at_queries(ts, ts.time_points)  # (B, L, D)


# ===========================================================================
# Neural-ODE TPP: latent state flowing between events, GRU jump at events
# ===========================================================================


class ODETPPProcess(NeuralTPP):
    """Neural-ODE temporal point process: a latent state that flows between events and jumps at them.

    An :class:`~torchpp.modules.nn.encoder.ODEEncoder` gives the right-limit state after each event;
    :class:`~torchpp.modules.nn.heads.ODEHead` flows it (the encoder's RK4 flow) to the query time and
    reads out ``softplus_beta(readout(h(t)))``. Integrated numerically per interval with the
    trapezoidal rule. The intensity is continuous inside an interval and jumps at events.
    """

    def __init__(
        self,
        encoder: ODEEncoder,
        *,
        readout: str = "linear",
        readout_hidden: int = 64,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        head = ODEHead(
            encoder.hidden_dim, encoder.num_event_types, readout=readout, readout_hidden=readout_hidden
        )
        super().__init__(
            encoder, head,
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


# ===========================================================================
# State-space point process (Chang et al., NeurIPS 2025)
# ===========================================================================


class S2P2Process(NeuralTPP):
    """State-space point process (S2P2; Chang et al., NeurIPS 2025): deep latent linear Hawkes layers.

    An :class:`~torchpp.modules.nn.s2p2.S2P2Encoder` gives the right-limit states of a stack of
    linear state-space layers after each event; :class:`~torchpp.modules.nn.s2p2.S2P2Head` evolves
    them in closed form to the query time, applies the stack to the left limits and reads out
    ``softplus_beta(W u(t))``. Integrated numerically per interval with the trapezoidal rule on 20
    fixed nodes in training and evaluation (the paper and its code use random Monte-Carlo nodes);
    ``create_model("s2p2", ...)`` sets 100 nodes instead. The intensity is continuous inside an
    interval and jumps at events.

    Args:
        encoder: An :class:`~torchpp.modules.nn.s2p2.S2P2Encoder`.
        bias: Bias of the readout.
    """

    def __init__(
        self,
        encoder: S2P2Encoder,
        *,
        bias: bool = True,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        head = S2P2Head(encoder.n_embd, encoder.hidden_dim, encoder.num_event_types, bias=bias)
        super().__init__(
            encoder, head,
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


# ===========================================================================
# Linear-cost causal encoders with the THP intensity head
# ===========================================================================


class MambaHawkesProcess(NeuralTPP):
    """Mamba Hawkes Process (Dai et al., 2024): a selective state-space encoder and the THP intensity.

    A :class:`~torchpp.modules.nn.sequence_encoders.MambaEncoder` runs selective state-space layers over the
    event-type embeddings, with the inter-event time as the step size (``delta_mode="time"``). After event
    ``i`` the intensity is ``lambda_d(t) = softplus_beta(alpha_d (t - t_i) + (W h_i)_d + b_d)``
    (:class:`~torchpp.modules.nn.heads.THPHead`). Integrated numerically per interval with the trapezoidal
    rule (the paper uses Monte Carlo). Cost is linear in the sequence length. By default the step size has a learned
    floor so that simultaneous events enter the state (``delta_floor``). The paper's adaptive variant (A-MHP) scales the step with a
    learned gate; ``delta_mode="time_selective"`` is a simpler gate of that kind, not the paper's exact one.

    Args:
        encoder: A :class:`~torchpp.modules.nn.sequence_encoders.MambaEncoder`.
    """

    def __init__(
        self,
        encoder: MambaEncoder,
        *,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            encoder, THPHead(encoder.n_embd, encoder.num_event_types),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


class LocalTHPProcess(NeuralTPP):
    """Transformer Hawkes intensity on a sliding-window attention encoder.

    Like :class:`THPProcess`, but each event attends only to the ``window`` events before it
    (:class:`~torchpp.modules.nn.sequence_encoders.LocalAttentionEncoder`): time and memory are linear in the
    sequence length.

    Args:
        encoder: A :class:`~torchpp.modules.nn.sequence_encoders.LocalAttentionEncoder`.
    """

    def __init__(
        self,
        encoder: LocalAttentionEncoder,
        *,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        super().__init__(
            encoder, THPHead(encoder.n_embd, encoder.num_event_types),
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )


# ===========================================================================
# Attentive Neural Hawkes Network
# ===========================================================================


class ANHNProcess(NeuralTPP):
    """Attentive Neural Hawkes Network (ANHN; Xue et al., IJCNN 2021): attention-weighted Hawkes sums.

    An :class:`~torchpp.modules.nn.anhn.ANHNEncoder` (LSTM over event types) gives ``r_j`` per
    event. In the interval after event ``i`` the intensity is ``softplus_beta(W s(t) + b)`` with
    ``s(t) = mu_i + sum_{j<=i} a_ij r_j exp(-delta_ij (t - t_j))``; the weights ``a_ij`` are attention
    weights of ``r_i`` over the past and ``delta_ij`` pairwise decay rates (see
    :class:`~torchpp.modules.nn.anhn.ANHNHead`). Integrated numerically per interval with the
    trapezoidal rule. Time and memory grow quadratically with the sequence length.

    Args:
        encoder: An :class:`~torchpp.modules.nn.anhn.ANHNEncoder`.
        n_heads: Attention heads of the head (divides the encoder width).
        dropout: Dropout on the attention weights.
    """

    # Interval i is governed by the events up to the one at its left endpoint (pairwise terms; own hooks below).
    _interval_hook_includes_left_event = True
    _interval_hook_is_positional = True

    def __init__(
        self,
        encoder: ANHNEncoder,
        *,
        n_heads: int = 2,
        dropout: float = 0.0,
        terminating: bool = False,
        seed: Optional[int] = None,
        time_scale: float = 1.0,
        token_roles: Optional[TokenRoles] = None,
        ci_config: Optional[CIConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        head = ANHNHead(encoder.n_embd, encoder.num_event_types, n_heads=n_heads, dropout=dropout)
        super().__init__(
            encoder, head,
            terminating=terminating, seed=seed, time_scale=time_scale, token_roles=token_roles,
            ci_config=ci_config, sampling_config=sampling_config,
        )

    def _pair_terms(self, ts: BatchedMVEventData):
        """``mu`` ``(B, L+1, H)``, ``alpha`` and ``delta`` ``(B, L+1, L, H)``; column ``i`` is the interval after ``i`` events.

        Column 0 (no event yet) is all zeros.
        """

        def build():
            r = self._full_params_cached(ts)[:, 1:]  # (B, L, H)
            mu, alpha, delta = self.head.pair_terms(r)
            pad = lambda x: torch.cat([x.new_zeros((x.shape[0], 1) + x.shape[2:]), x], dim=1)
            return pad(mu), pad(alpha), pad(delta)

        return cached(self, "anhn_pairs", ts, build)

    def _intensities_at_queries(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        mu, alpha, delta = self._pair_terms(ts)
        B, Q = query_times.shape
        col = self._count_events_before_queries(query_times, ts)  # (B, Q)
        pick = lambda x: _gather_cols(x, col)
        elapsed = query_times.unsqueeze(-1) - ts.time_points.unsqueeze(1)  # (B, Q, L)
        return self.head.intensity_from_terms(pick(mu), pick(alpha), pick(delta), elapsed)

    def _sequence_intensities(self, ts: BatchedMVEventData) -> torch.Tensor:
        B, L = ts.time_points.shape
        if L == 0:
            return torch.zeros(B, 0, self.D, device=ts.time_points.device)
        return self._intensities_at_queries(ts.time_points, ts)

    def _interval_intensities(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-interval intensity from the events up to each interval's left event. ``(B,R,P) -> (B,R,P,D)``."""
        B, R, P = query_times.shape
        mu, alpha, delta = self._pair_terms(ts)
        elapsed = query_times.unsqueeze(-1) - ts.time_points[:, None, None, :]  # (B, R, P, L)
        return self.head.intensity_from_terms(
            mu[:, :R, None], alpha[:, :R, None], delta[:, :R, None], elapsed
        )  # (B, R, P, D)

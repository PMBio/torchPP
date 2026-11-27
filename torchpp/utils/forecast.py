"""Long-horizon forecasting evaluation by sampled continuations.

From a cut time ``t_cut`` inside each sequence, the model is rolled forward ``num_samples`` times
over the window ``(t_cut, t_cut + horizon]`` and the sampled windows are scored against the
observed one (see ``docs/metrics.md``, "Long-horizon forecasting"):

* count CRPS per type (and for the total count), fair energy estimator;
* CRPS of the first-occurrence time per type, observed and sampled times capped at the horizon;
* AUROC of "type ``k`` occurs in the window", per type and macro-averaged.

All times and the horizon are in native units. Cost is ``num_samples`` rollouts per sequence,
each one model pass per sampled event.
"""

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence
import warnings

import numpy as np

from ..tpp.base_tpp import SamplingConfig, TemporalPointProcess
from .event_data import MVEventData

__all__ = ["ForecastRecord", "forecast_samples", "forecast_metrics", "crps_fair", "auroc"]

_CUTS = ("uniform_time", "event")


@dataclass
class ForecastRecord:
    """Sampled forecast windows of one sequence.

    ``index`` is the position in the input list, ``t_cut`` the cut time and ``history`` the events
    with time ``<= t_cut`` (``T_obs = t_cut``). ``truth_times`` / ``truth_types`` are the observed
    events in ``(t_cut, t_cut + horizon]`` and ``sample_times[s]`` / ``sample_types[s]`` those of
    sampled continuation ``s``; times are absolute, native units, types are ints in ``0 .. D-1``.
    ``capped[s]`` is True when sample ``s`` holds ``max_events`` events in the window (it may have stopped there or
    just reached the cap with its next event outside the window).
    """

    index: int
    t_cut: float
    horizon: float
    history: MVEventData
    truth_times: np.ndarray
    truth_types: np.ndarray
    sample_times: List[np.ndarray]
    sample_types: List[np.ndarray]
    capped: List[bool]


# ---------------------------------------------------------------------------
# Scoring rules
# ---------------------------------------------------------------------------


def crps_fair(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fair (unbiased) energy-form CRPS of a sample ensemble.

    ``CRPS = mean_s |x_s - y| - 1/(2 S (S-1)) sum_{s != s'} |x_s - x_s'|``, with the pairwise sum
    computed from the sorted samples in ``O(S log S)``: ``sum_{s,s'} |x_s - x_s'| =
    2 sum_i (2 i - S - 1) x_(i)`` (``i`` 1-based).

    Args:
        samples: ``(N, S)`` ensemble per forecast, ``S >= 2``.
        y: ``(N,)`` observations.

    Returns:
        ``(N,)`` scores in the units of ``y``.
    """
    x = np.sort(np.asarray(samples, dtype=np.float64), axis=-1)
    S = x.shape[-1]
    if S < 2:
        raise ValueError("The fair CRPS needs at least 2 samples.")
    y = np.asarray(y, dtype=np.float64)
    first = np.abs(x - y[..., None]).mean(axis=-1)
    w = 2.0 * np.arange(1, S + 1) - S - 1.0
    pair_sum = 2.0 * (x * w).sum(axis=-1)  # sum over ordered pairs
    return first - pair_sum / (2.0 * S * (S - 1))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks of ``x`` with ties given their average rank."""
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    avg = ends - (counts - 1) / 2.0
    return avg[inv]


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve by the Mann-Whitney statistic with average ranks for ties.

    Returns ``nan`` unless both classes are present.
    """
    y = np.asarray(labels).astype(bool)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _average_ranks(np.asarray(scores, dtype=np.float64))
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# Cuts and sampling
# ---------------------------------------------------------------------------


def _t_end(seq: MVEventData) -> float:
    last = float(seq.time_points[-1])
    t_obs = getattr(seq, "T_obs", None)
    return last if t_obs is None else max(last, float(t_obs))


def _draw_cut(
    times: np.ndarray, t_end: float, horizon: float, min_context: int, cut: str, rng: np.random.Generator
) -> Optional[float]:
    """Cut time for one sequence, or ``None`` if no cut leaves ``min_context`` events and a full window."""
    if len(times) < min_context:
        return None
    t_lo = float(times[min_context - 1])
    t_hi = t_end - horizon
    if t_hi < t_lo:
        return None
    if cut == "uniform_time":
        return float(rng.uniform(t_lo, t_hi))
    candidates = times[(times >= t_lo) & (times <= t_hi)]  # cut right after an event
    return float(rng.choice(candidates))


def _sample_seed(seed: int, index: int, s: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(index), int(s)]).generate_state(1)[0])


def _sampling_config(model: TemporalPointProcess, sampling_config: Optional[SamplingConfig]) -> Optional[SamplingConfig]:
    """Per-call config: terminating intensity models are sampled by thinning (inversion is approximate there)."""
    if sampling_config is not None:
        return sampling_config
    cfg = model.sampling_config
    if model.terminating and cfg.mode != "thinning" and hasattr(model, "_sample_thinning"):
        return replace(cfg, mode="thinning")
    return None


def forecast_samples(
    model: TemporalPointProcess,
    sequences: Sequence[MVEventData],
    *,
    horizon: float,
    num_samples: int = 50,
    min_context: int = 1,
    seed: int = 0,
    cut: str = "uniform_time",
    max_events: int = 1000,
    sampling_config: Optional[SamplingConfig] = None,
    max_sequences: Optional[int] = None,
) -> List[ForecastRecord]:
    """Draw sampled forecast windows ``(t_cut, t_cut + horizon]`` for every eligible sequence.

    One cut per sequence. A sequence is eligible when ``t_cut + horizon <= T_end`` (``T_end`` is
    ``T_obs``, or the last event when there is none) and at least ``min_context`` events lie at or
    before ``t_cut``. The history is every event with time ``<= t_cut`` (a tie group at ``t_cut``
    belongs to it) with ``T_obs = t_cut``; later events are never seen by the model. Sample ``s`` of
    sequence ``i`` uses a generator seeded from ``(seed, i, s)``, so the result is deterministic and
    independent of the other sequences.

    Args:
        model: Fitted model with ``sample(..., t_max=...)``.
        sequences: Sequences in native time units.
        horizon: Window length ``h > 0``, native units.
        num_samples: Sampled continuations per sequence ``S``.
        min_context: Minimum number of events in the history (at least 1).
        seed: Protocol seed for cuts and samples.
        cut: ``"uniform_time"``: ``t_cut ~ U[t_lo, T_end - h]`` with ``t_lo`` the time of the
            ``min_context``-th event. ``"event"``: ``t_cut`` is the time of a uniformly chosen event in
            that range (conditions on an event having just occurred; a different protocol).
        max_events: Cap on events per sampled window; a sample that holds that many events is flagged ``capped``.
        sampling_config: Per-call sampler configuration; ``None`` uses the model's, switched to
            thinning for terminating intensity-based models.
        max_sequences: Use only the first ``max_sequences`` sequences.

    Returns:
        One :class:`ForecastRecord` per eligible sequence, in input order.
    """
    if not horizon > 0:
        raise ValueError(f"horizon must be positive, got {horizon}.")
    if cut not in _CUTS:
        raise ValueError(f"cut must be one of {_CUTS}, got {cut!r}.")
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1.")
    min_context = max(int(min_context), 1)
    from ..tpp.base_tpp import GenerativeTPP

    if isinstance(model, GenerativeTPP) and model._history_mode() == "none":
        raise ValueError(
            f"{type(model).__name__} generates whole sequences and cannot condition on a history; build it "
            "with a forecast window (add_thin: forecast_window, eventflow: horizon) to forecast."
        )
    cfg = _sampling_config(model, sampling_config)
    kw = {} if cfg is None else {"sampling_config": cfg}
    device = model.time_scale.device
    seqs = list(sequences if max_sequences is None else sequences[:max_sequences])

    records: List[ForecastRecord] = []
    for i, seq in enumerate(seqs):
        if len(seq.time_points) == 0:
            continue
        times = seq.time_points.detach().cpu().numpy()
        types = seq.event_types.detach().cpu().numpy()
        rng = np.random.default_rng([int(seed), i])
        t_cut = _draw_cut(times, _t_end(seq), horizon, min_context, cut, rng)
        if t_cut is None:
            continue
        n_hist = int((times <= t_cut).sum())
        history = MVEventData(
            seq.time_points[:n_hist].to(device),
            seq.event_types[:n_hist].to(device),
            covariates=None if seq.covariates is None else {k: v.to(device) for k, v in seq.covariates.items()},
            T_obs=t_cut,
        )
        t_end_window = t_cut + horizon
        in_window = (times > t_cut) & (times <= t_end_window)
        s_times, s_types, capped = [], [], []
        for s in range(num_samples):
            out = model.sample(history, num_steps=max_events, rng=_sample_seed(seed, i, s), t_max=t_end_window, **kw)
            new_t = out.sequence.time_points[n_hist:].detach().cpu().numpy()
            s_times.append(new_t)
            s_types.append(out.sequence.event_types[n_hist:].detach().cpu().numpy())
            capped.append(len(new_t) >= max_events)
        records.append(
            ForecastRecord(
                index=i,
                t_cut=t_cut,
                horizon=float(horizon),
                history=history,
                truth_times=times[in_window],
                truth_types=types[in_window],
                sample_times=s_times,
                sample_types=s_types,
                capped=capped,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _nanmean(x: np.ndarray, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=axis)


def _window_stats(rec: ForecastRecord, D: int):
    """Per-type count and first-occurrence time (capped at ``h``) of the truth and of every sample."""
    h = rec.horizon

    def stats(t, m):
        count = np.bincount(m, minlength=D)[:D].astype(np.float64)
        first = np.full(D, h)
        if len(t):
            order = np.argsort(t, kind="stable")
            tt, mm = t[order], m[order]
            uniq, idx = np.unique(mm, return_index=True)
            first[uniq] = np.minimum(tt[idx] - rec.t_cut, h)
        return count, first

    y_c, y_f = stats(rec.truth_times, rec.truth_types)
    x = [stats(t, m) for t, m in zip(rec.sample_times, rec.sample_types)]
    return y_c, y_f, np.stack([c for c, _ in x]), np.stack([f for _, f in x])


def _metrics_from_records(
    records: List[ForecastRecord],
    D: int,
    scored: np.ndarray,
    *,
    terminating: bool,
    auroc_score: str,
    min_positives: int,
) -> Dict[str, Any]:
    n = len(records)
    S = len(records[0].sample_times)
    Y_c = np.zeros((n, D))
    Y_f = np.zeros((n, D))
    X_c = np.zeros((n, S, D))
    X_f = np.zeros((n, S, D))
    risk = np.zeros((n, D), dtype=bool)
    for r, rec in enumerate(records):
        Y_c[r], Y_f[r], X_c[r], X_f[r] = _window_stats(rec, D)
        risk[r] = scored
        if terminating:
            risk[r, np.unique(rec.history.event_types.detach().cpu().numpy())] = False
    h = records[0].horizon

    def crps_grid(X, Y):
        out = crps_fair(np.moveaxis(X, 1, -1).reshape(n * D, S), Y.reshape(n * D)).reshape(n, D)
        return np.where(risk, out, np.nan)

    count_crps = crps_grid(X_c, Y_c)
    first_crps = crps_grid(X_f, Y_f)
    tot_samples = (X_c * risk[:, None, :]).sum(-1)  # (n, S)
    tot_obs = (Y_c * risk).sum(-1)
    count_total = np.where(risk.any(axis=1), crps_fair(tot_samples, tot_obs), np.nan)

    p_occ = (X_c >= 1).mean(axis=1)  # (n, D)
    score = p_occ if auroc_score == "prob" else X_c.mean(axis=1)
    auc = np.full(D, np.nan)
    included, excluded = [], []
    for k in range(D):
        if not scored[k]:
            continue
        m = risk[:, k]
        y = Y_c[m, k] >= 1
        a = auroc(y, score[m, k])
        if np.isnan(a) or y.sum() < min_positives:
            excluded.append(k)
        else:
            auc[k] = a
            included.append(k)

    return {
        "count_crps_per_type": _nanmean(count_crps, axis=0).tolist(),
        "count_crps_mean": float(_nanmean(count_crps)),
        "count_crps_total": float(_nanmean(count_total)),
        "first_crps_per_type": _nanmean(first_crps, axis=0).tolist(),
        "first_crps_mean": float(_nanmean(first_crps)),
        "first_crps_over_h_per_type": (_nanmean(first_crps, axis=0) / h).tolist(),
        "first_crps_over_h_mean": float(_nanmean(first_crps)) / h,
        "auroc_per_type": auc.tolist(),
        "auroc_macro": float(np.mean(auc[included])) if included else float("nan"),
        "auroc_n_types": len(included),
        "auroc_excluded_types": excluded,
        "n_pairs": int(risk.sum()),
        "per_sequence": {
            "index": np.array([rec.index for rec in records]),
            "count_crps_mean": _nanmean(count_crps, axis=1),
            "count_crps_total": count_total,
            "first_crps_mean": _nanmean(first_crps, axis=1),
        },
    }


def forecast_metrics(
    model: TemporalPointProcess,
    sequences: Sequence[MVEventData],
    *,
    horizon: float,
    num_samples: int = 50,
    seed: int = 0,
    min_context: int = 1,
    cut: str = "uniform_time",
    max_events: int = 1000,
    sampling_config: Optional[SamplingConfig] = None,
    max_sequences: Optional[int] = None,
    auroc_score: str = "prob",
    min_positives: int = 1,
) -> Dict[str, Any]:
    """Score long-horizon forecasts: count CRPS, first-occurrence CRPS and AUROC.

    Cuts and samples come from :func:`forecast_samples`; the arguments of that function apply.
    Only predictable types are scored (context and ignored types are excluded). For a terminating
    model a (sequence, type) pair whose type already occurred in the history cannot occur again and is
    dropped from every metric.

    Definitions per (sequence, type ``k``), with ``Y_k`` the observed and ``X_k^(s)`` the sampled
    number of type-``k`` events in the window:

    * ``count_crps``: fair CRPS of ``{X_k^(s)}`` against ``Y_k``; ``count_crps_total`` is the same for
      the total count over the scored types.
    * ``first_crps``: fair CRPS of the time from ``t_cut`` to the first type-``k`` event in the window,
      set to ``horizon`` when there is none (observed and sampled alike); ``first_crps_over_h`` divides
      by ``horizon``.
    * ``auroc``: Mann-Whitney AUROC over sequences of the label ``Y_k >= 1`` against the score
      ``mean_s 1{X_k^(s) >= 1}`` (``auroc_score="prob"``) or ``mean_s X_k^(s)`` (``"mean_count"``);
      ties get average ranks. The macro mean is over types with both classes present among their
      at-risk sequences and at least ``min_positives`` positives; their number is ``auroc_n_types``.

    Args:
        auroc_score: ``"prob"`` or ``"mean_count"``.
        min_positives: Minimum positive sequences for a type to enter the AUROC macro mean.

    Returns:
        A dict of the metrics above (per-type lists have length ``D`` with ``nan`` for types that are
        never at risk), ``n_eligible`` / ``n_sequences``, ``n_pairs`` (scored (sequence, type) pairs),
        the protocol fields (``horizon``, ``num_samples``, ``seed``, ``cut``, ``min_context``,
        ``estimator="fair"``, ``auroc_score``, ``sampling_mode``), ``n_empty_samples`` (sampled windows
        without events, a valid outcome), ``n_capped_samples`` and ``per_sequence`` arrays
        (``index``, ``count_crps_mean``, ``count_crps_total``, ``first_crps_mean``) for a paired
        bootstrap over sequences.
    """
    if num_samples < 2:
        raise ValueError("forecast_metrics needs num_samples >= 2 for the fair CRPS.")
    if auroc_score not in ("prob", "mean_count"):
        raise ValueError(f"auroc_score must be 'prob' or 'mean_count', got {auroc_score!r}.")
    if len(model.token_roles.context_types):
        warnings.warn(
            "The model has context types: forecasts assume no future context events and only "
            "predictable types are scored.",
            stacklevel=2,
        )
    records = forecast_samples(
        model,
        sequences,
        horizon=horizon,
        num_samples=num_samples,
        min_context=min_context,
        seed=seed,
        cut=cut,
        max_events=max_events,
        sampling_config=sampling_config,
        max_sequences=max_sequences,
    )
    D = int(model.D)
    scored = model.predictable_mask.detach().cpu().numpy().astype(bool).copy()
    scored[list(model.token_roles.ignored_types)] = False
    n_total = len(sequences) if max_sequences is None else min(len(sequences), max_sequences)
    cfg = _sampling_config(model, sampling_config) or model.sampling_config
    out: Dict[str, Any] = {
        "n_eligible": len(records),
        "n_sequences": n_total,
        "horizon": float(horizon),
        "num_samples": int(num_samples),
        "seed": int(seed),
        "cut": cut,
        "min_context": max(int(min_context), 1),
        "estimator": "fair",
        "auroc_score": auroc_score,
        "sampling_mode": cfg.mode,
        "n_empty_samples": int(sum(len(t) == 0 for rec in records for t in rec.sample_times)),
        "n_capped_samples": int(sum(sum(rec.capped) for rec in records)),
    }
    if records:
        out.update(
            _metrics_from_records(
                records,
                D,
                scored,
                terminating=bool(model.terminating),
                auroc_score=auroc_score,
                min_positives=min_positives,
            )
        )
    return out

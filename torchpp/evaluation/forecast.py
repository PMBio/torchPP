"""Long-horizon forecasting evaluation by sampled continuations.

From a cut time ``t_cut`` inside each sequence, the model is rolled forward ``num_samples`` times
over the window ``(t_cut, t_cut + horizon]`` and the sampled windows are scored against the
observed one (see ``docs/metrics.md``, "Long-horizon forecasting"):

* count CRPS per type (and for the total count), fair energy estimator;
* CRPS of the first-occurrence time per type, observed and sampled times capped at the horizon;
* AUROC of "type ``k`` occurs in the window", per type and macro-averaged;
* CRPS of the count curve ``N_k(t)`` over a grid of times in the window, per type and for the total;
* the optimal transport distance (OTD) between the observed window and each sampled window.

Each sequence can contribute several cut times (``cuts_per_sequence``); every metric is averaged over
all windows and carries a standard error over sequences.

All times and the horizon are in native units. Cost is ``num_samples`` rollouts per sequence,
each one model pass per sampled event.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence
import warnings

import numpy as np

from ..tpp.base_tpp import SamplingConfig, TemporalPointProcess
from ..utils.event_data import MVEventData
from ._common import target_type_mask
from .horizon import otd
from .stats import auroc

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
    just reached the cap with its next event outside the window). ``cut_index`` numbers the cuts of one
    sequence (0 for the first). ``fallback[s]`` is True when a fixed-count model (``ufm_tpp``, ``diffusion_tpp``)
    could not place the first event of sample ``s`` after the cut within its redraw budget and returned an
    unconditioned draw instead: that sample ignores the silence between the last history event and the cut and
    is a draw from the wrong conditional distribution (empty for other models).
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
    cut_index: int = 0
    fallback: List[bool] = field(default_factory=list)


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


def _draw_cuts(
    times: np.ndarray, t_end: float, horizon: float, min_context: int, cut: str, rng: np.random.Generator, n_cuts: int
) -> List[float]:
    """Up to ``n_cuts`` distinct cut times; the first is the one :func:`_draw_cut` returns."""
    first = _draw_cut(times, t_end, horizon, min_context, cut, rng)
    if first is None:
        return []
    cuts = [first]
    if cut == "event":
        pool = np.unique(times[(times >= times[min_context - 1]) & (times <= t_end - horizon)])
        pool = pool[pool != first]
        k = min(n_cuts - 1, len(pool))
        if k:
            cuts.extend(float(c) for c in rng.choice(pool, size=k, replace=False))
    else:
        t_lo, t_hi = float(times[min_context - 1]), t_end - horizon
        while len(cuts) < n_cuts:
            c = float(rng.uniform(t_lo, t_hi))
            if c not in cuts:
                cuts.append(c)
            if t_hi == t_lo:
                break
    return cuts


def _sample_seed(seed: int, index: int, s: int, cut_index: int = 0) -> int:
    key = [int(seed), int(index), int(s)] + ([int(cut_index)] if cut_index else [])
    return int(np.random.SeedSequence(key).generate_state(1)[0])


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
    cuts_per_sequence: int = 1,
) -> List[ForecastRecord]:
    """Draw sampled forecast windows ``(t_cut, t_cut + horizon]`` for every eligible sequence.

    ``cuts_per_sequence`` cuts per sequence (distinct times, drawn from a generator seeded with
    ``(seed, i)``; the first cut does not depend on ``cuts_per_sequence``). Windows of one sequence may
    overlap. A sequence is eligible when ``t_cut + horizon <= T_end`` (``T_end`` is
    ``T_obs``, or the last event when there is none) and at least ``min_context`` events lie at or
    before ``t_cut``. The history is every event with time ``<= t_cut`` (a tie group at ``t_cut``
    belongs to it) with ``T_obs = t_cut``; later events are never seen by the model. Sample ``s`` of
    sequence ``i`` at its first cut uses a generator seeded from ``(seed, i, s)`` (``(seed, i, s, c)`` at
    cut ``c >= 1``), so the result is deterministic and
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
            For a model that generates a fixed number of events (``n_forecast``: ``ufm_tpp``, ``diffusion_tpp``,
            ``Hypro``) the cap is ``min(max_events, n_forecast)``, so a window that holds all ``n_forecast`` events
            is flagged without passing ``max_events``.
        sampling_config: Per-call sampler configuration; ``None`` uses the model's, switched to
            thinning for terminating intensity-based models.
        max_sequences: Use only the first ``max_sequences`` sequences.
        cuts_per_sequence: Windows per sequence. A sequence with fewer distinct admissible cuts
            (``cut="event"``) gets fewer.

    Returns:
        One :class:`ForecastRecord` per window, in input order (cuts of one sequence adjacent).
    """
    if not horizon > 0:
        raise ValueError(f"horizon must be positive, got {horizon}.")
    if cut not in _CUTS:
        raise ValueError(f"cut must be one of {_CUTS}, got {cut!r}.")
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1.")
    if cuts_per_sequence < 1:
        raise ValueError("cuts_per_sequence must be at least 1.")
    min_context = max(int(min_context), 1)
    if not model.conditions_on_history:
        raise ValueError(
            f"{type(model).__name__} generates whole sequences and cannot condition on a history; build it "
            "with a forecast window (add_thin: forecast_window, eventflow: horizon) to forecast."
        )
    cfg = _sampling_config(model, sampling_config)
    kw = {} if cfg is None else {"sampling_config": cfg}
    device = model.time_scale.device
    n_forecast = getattr(model, "n_forecast", None)
    if isinstance(n_forecast, int):
        max_events = min(int(max_events), n_forecast)
    sink: Optional[list] = [] if hasattr(model, "_fallback_sink") else None
    if sink is not None:
        model._fallback_sink = sink
    seqs = list(sequences if max_sequences is None else sequences[:max_sequences])

    records: List[ForecastRecord] = []
    try:
        for i, seq in enumerate(seqs):
            if len(seq.time_points) == 0:
                continue
            times = seq.time_points.detach().cpu().numpy()
            types = seq.event_types.detach().cpu().numpy()
            rng = np.random.default_rng([int(seed), i])
            cuts = _draw_cuts(times, _t_end(seq), horizon, min_context, cut, rng, int(cuts_per_sequence))
            for c, t_cut in enumerate(cuts):
                n_hist = int((times <= t_cut).sum())
                history = MVEventData(
                    seq.time_points[:n_hist].to(device),
                    seq.event_types[:n_hist].to(device),
                    covariates=None if seq.covariates is None else {k: v.to(device) for k, v in seq.covariates.items()},
                    T_obs=t_cut,
                )
                t_end_window = t_cut + horizon
                in_window = (times > t_cut) & (times <= t_end_window)
                s_times, s_types, capped, fallback = [], [], [], []
                for s in range(num_samples):
                    n_before = 0 if sink is None else len(sink)
                    out = model.sample(
                        history, num_steps=max_events, rng=_sample_seed(seed, i, s, c), t_max=t_end_window, **kw
                    )
                    new_t = out.sequence.time_points[n_hist:].detach().cpu().numpy()
                    s_times.append(new_t)
                    s_types.append(out.sequence.event_types[n_hist:].detach().cpu().numpy())
                    capped.append(len(new_t) >= max_events)
                    if sink is not None:
                        fallback.append(len(sink) > n_before)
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
                        cut_index=c,
                        fallback=fallback,
                    )
                )
    finally:
        if sink is not None:
            model._fallback_sink = None
    if sink:
        warnings.warn(
            f"{type(model).__name__}: {len(sink)} of {len(records) * num_samples} samples could not be conditioned on "
            "the silence between the last history event and the cut (no redraw placed the first event after the cut) "
            "and are draws from the wrong conditional distribution; they are flagged in ForecastRecord.fallback and "
            "counted as n_fallback_samples by forecast_metrics.",
            RuntimeWarning, stacklevel=2,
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


def _cluster_mean(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Mean of ``values`` (``nan`` ignored) over the windows of each sequence, in sequence order."""
    _, inv = np.unique(index, return_inverse=True)
    ok = ~np.isnan(values)
    num = np.bincount(inv, weights=np.where(ok, values, 0.0), minlength=inv.max() + 1)
    den = np.bincount(inv, weights=ok.astype(float), minlength=inv.max() + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def _cluster_se(values: np.ndarray, index: np.ndarray) -> float:
    """SE of the pooled mean of ``values`` (``nan`` ignored), clustered by sequence; ``nan`` below two sequences.

    Linearised ratio form ``sqrt(m/(m-1) sum_i (S_i - mean n_i)^2) / sum_i n_i`` with ``S_i`` the sum and
    ``n_i`` the number of values of sequence ``i``. With the same ``n_i`` everywhere it equals the standard
    deviation of the per-sequence means over ``sqrt(m)``.
    """
    _, inv = np.unique(index, return_inverse=True)
    ok = ~np.isnan(values)
    sums = np.bincount(inv, weights=np.where(ok, values, 0.0))
    n = np.bincount(inv, weights=ok.astype(float))
    keep = n > 0
    sums, n = sums[keep], n[keep]
    m = len(n)
    if m < 2:
        return float("nan")
    e = sums - n * sums.sum() / n.sum()
    return float(np.sqrt(m / (m - 1) * (e**2).sum()) / n.sum())


def _curve_counts(t: np.ndarray, m: np.ndarray, grid: np.ndarray, D: int) -> np.ndarray:
    """``(G, D)`` number of events of each type with absolute time ``<= grid[g]``."""
    out = np.zeros((len(grid), D))
    for k in np.unique(m):
        out[:, k] = np.searchsorted(np.sort(t[m == k]), grid, side="right")
    return out


def _curve_crps(rec: ForecastRecord, D: int, grid: np.ndarray, risk: np.ndarray):
    """Count-curve CRPS of one window: ``(D,)`` per type and the total, each averaged over the grid."""
    grid = rec.t_cut + grid  # absolute times; the last point is infinite: every event of the window
    y = _curve_counts(rec.truth_times, rec.truth_types, grid, D)  # (G, D)
    x = np.stack([_curve_counts(t, m, grid, D) for t, m in zip(rec.sample_times, rec.sample_types)])
    per_type = crps_fair(np.moveaxis(x, 0, -1).reshape(-1, x.shape[0]), y.reshape(-1)).reshape(len(grid), D)
    per_type = np.where(risk[None, :], per_type, np.nan).mean(axis=0)
    if not risk.any():
        return per_type, np.nan
    total = crps_fair((x * risk).sum(-1).T, (y * risk).sum(-1)).mean()
    return per_type, float(total)


def _otd_window(rec: ForecastRecord, scored: np.ndarray, insert_cost: float, delete_cost: float) -> float:
    """Mean over the samples of the OTD between the observed and the sampled window (types at risk only)."""
    keep = scored[rec.truth_types] if len(rec.truth_types) else np.zeros(0, bool)
    tt, ty = rec.truth_times[keep] - rec.t_cut, rec.truth_types[keep]
    d = []
    for t, m in zip(rec.sample_times, rec.sample_types):
        k = scored[m] if len(m) else np.zeros(0, bool)
        d.append(otd(tt, ty, t[k] - rec.t_cut, m[k], insert_cost=insert_cost, delete_cost=delete_cost))
    return float(np.mean(d))


def _auroc_macro(Y_c, score, risk, scored, min_positives):
    D = len(scored)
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
    return auc, included, excluded


def _metrics_from_records(
    records: List[ForecastRecord],
    D: int,
    scored: np.ndarray,
    *,
    terminating: bool,
    auroc_score: str,
    min_positives: int,
    curve_grid: int = 10,
    otd_insert_cost: Optional[float] = None,
    otd_delete_cost: Optional[float] = None,
    n_boot: int = 0,
    seed: int = 0,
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
    seq_index = np.array([rec.index for rec in records])
    seq_ids = np.unique(seq_index)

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
    auc, included, excluded = _auroc_macro(Y_c, score, risk, scored, min_positives)

    # count-curve CRPS: N_k(t) on the grid t_cut + h g / G, g = 1..G
    grid = h * np.arange(1, int(curve_grid) + 1) / int(curve_grid)
    grid[-1] = np.inf  # the window end, immune to rounding of t_cut + h
    curve = [_curve_crps(rec, D, grid, risk[r]) for r, rec in enumerate(records)]
    curve_type = np.stack([c[0] for c in curve])  # (n, D)
    curve_total = np.array([c[1] for c in curve])

    flat_index = np.repeat(seq_index, D)  # row-major ravel of an (n, D) matrix

    def se_type(x):
        return [_cluster_se(x[:, k], seq_index) for k in range(D)]

    def se_mean(x):
        return _cluster_se(x.ravel(), flat_index)

    # per-sequence (window-clustered) means for paired comparisons
    seq_count_mean = _cluster_mean(_nanmean(count_crps, axis=1), seq_index)
    seq_first_mean = _cluster_mean(_nanmean(first_crps, axis=1), seq_index)
    seq_curve_mean = _cluster_mean(_nanmean(curve_type, axis=1), seq_index)
    seq_count_total = _cluster_mean(count_total, seq_index)
    seq_curve_total = _cluster_mean(curve_total, seq_index)

    out: Dict[str, Any] = {
        "count_crps_per_type": _nanmean(count_crps, axis=0).tolist(),
        "count_crps_mean": float(_nanmean(count_crps)),
        "count_crps_total": float(_nanmean(count_total)),
        "count_crps_per_type_se": se_type(count_crps),
        "count_crps_mean_se": se_mean(count_crps),
        "count_crps_total_se": _cluster_se(count_total, seq_index),
        "first_crps_per_type": _nanmean(first_crps, axis=0).tolist(),
        "first_crps_mean": float(_nanmean(first_crps)),
        "first_crps_over_h_per_type": (_nanmean(first_crps, axis=0) / h).tolist(),
        "first_crps_over_h_mean": float(_nanmean(first_crps)) / h,
        "first_crps_per_type_se": se_type(first_crps),
        "first_crps_mean_se": se_mean(first_crps),
        "first_crps_over_h_mean_se": se_mean(first_crps) / h,
        "curve_grid": int(curve_grid),
        "count_curve_crps_per_type": _nanmean(curve_type, axis=0).tolist(),
        "count_curve_crps_mean": float(_nanmean(curve_type)),
        "count_curve_crps_total": float(_nanmean(curve_total)),
        "count_curve_crps_per_type_se": se_type(curve_type),
        "count_curve_crps_mean_se": se_mean(curve_type),
        "count_curve_crps_total_se": _cluster_se(curve_total, seq_index),
        "auroc_per_type": auc.tolist(),
        "auroc_macro": float(np.mean(auc[included])) if included else float("nan"),
        "auroc_n_types": len(included),
        "auroc_excluded_types": excluded,
        "n_pairs": int(risk.sum()),
        "n_windows": n,
        "per_sequence": {
            "index": seq_ids,
            "count_crps_mean": seq_count_mean,
            "count_crps_total": seq_count_total,
            "first_crps_mean": seq_first_mean,
            "count_curve_crps_mean": seq_curve_mean,
            "count_curve_crps_total": seq_curve_total,
        },
    }

    # AUROC standard error: bootstrap over sequences (windows of a sequence move together); the macro
    # is over the types of the full data in every resample
    auroc_se, n_valid = float("nan"), 0
    if n_boot > 0 and len(seq_ids) > 1 and included:
        rows = [np.flatnonzero(seq_index == i) for i in seq_ids]
        rng = np.random.default_rng([int(seed), 0xA0])
        only = np.zeros(D, bool)
        only[included] = True
        macros = []
        for _ in range(int(n_boot)):
            pick = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
            a, _, _ = _auroc_macro(Y_c[pick], score[pick], risk[pick], only, 1)
            if not np.all(np.isnan(a[included])):
                macros.append(_nanmean(a[included]))
        n_valid = len(macros)
        if n_valid > 1:
            auroc_se = float(np.std(macros, ddof=1))
    out["auroc_macro_se_n_boot"] = n_valid
    out["auroc_macro_se"] = auroc_se

    if otd_insert_cost is not None and otd_delete_cost is not None:
        otd_w = np.array([_otd_window(rec, risk[r], otd_insert_cost, otd_delete_cost) for r, rec in enumerate(records)])
        seq_otd = _cluster_mean(otd_w, seq_index)
        out["otd_mean"] = float(otd_w.mean())
        out["otd_mean_se"] = _cluster_se(otd_w, seq_index)
        out["otd_insert_cost"] = float(otd_insert_cost)
        out["otd_delete_cost"] = float(otd_delete_cost)
        out["per_sequence"]["otd"] = seq_otd
    return out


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
    cuts_per_sequence: int = 1,
    curve_grid: int = 10,
    otd_insert_cost: Optional[float] = None,
    otd_delete_cost: Optional[float] = None,
    auroc_bootstrap: int = 200,
) -> Dict[str, Any]:
    """Score long-horizon forecasts: count CRPS, first-occurrence CRPS, AUROC, count-curve CRPS and OTD.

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
      Windows are pooled per type.
    * ``count_curve_crps``: fair CRPS of the count curve ``N_k(t)`` (events of type ``k`` in
      ``(t_cut, t]``) at the ``curve_grid`` times ``t_cut + horizon * g / curve_grid``, ``g = 1..G``,
      averaged over the grid; ``count_curve_crps_total`` uses the total count of the scored types. The
      last grid point is the window end and counts every event of the window, so ``curve_grid=1`` gives
      ``count_crps``.
    * ``otd``: optimal transport distance between the observed window and each sampled window
      (types at risk only, times relative to ``t_cut``), averaged over the samples
      (:func:`torchpp.evaluation.horizon.otd`). Averaged over samples it is not a proper scoring rule: a
      forecast with too little spread (under-dispersed) can score better than the true process (a Poisson model
      can beat the generating process), so read it next to the CRPS and AUROC and not as a model-selection score.

    Every metric is the mean over all windows (``cuts_per_sequence`` per sequence; windows of a sequence
    may overlap). ``*_se`` is the cluster-robust standard error of the pooled mean (``*_mean`` pools
    the (window, type) pairs), with the windows of one sequence as a cluster, so overlapping windows do
    not shrink it; it needs at least two sequences. The plain mean of a ``per_sequence`` array equals the
    headline only when every sequence contributes the same number of terms. ``auroc_macro_se`` is a
    bootstrap over sequences (``auroc_bootstrap`` resamples, seeded; 0 skips it) over the types of the
    full data; ``auroc_macro_se_n_boot`` counts the valid resamples. More cuts per sequence reduce the
    window-to-window noise within a sequence, not the spread across sequences.

    Args:
        auroc_score: ``"prob"`` or ``"mean_count"``.
        min_positives: Minimum positive windows for a type to enter the AUROC macro mean.
        cuts_per_sequence: Windows per sequence (see :func:`forecast_samples`).
        curve_grid: Number of grid times of the count curve.
        otd_insert_cost: OTD cost per unmatched observed event, native time units; default ``horizon``.
        otd_delete_cost: OTD cost per unmatched sampled event; default ``horizon``. A pair of events of
            different types costs the sum of the two.
        auroc_bootstrap: Bootstrap resamples for ``auroc_macro_se``.

    Returns:
        A dict of the metrics above (per-type lists have length ``D`` with ``nan`` for types that are
        never at risk), ``n_eligible`` (sequences with a window) / ``n_sequences``, ``n_windows``,
        ``n_pairs`` (scored (window, type) pairs), the metrics above with their ``*_se``,
        the protocol fields (``horizon``, ``num_samples``, ``seed``, ``cut``, ``min_context``,
        ``cuts_per_sequence``, ``curve_grid``,
        ``estimator="fair"``, ``auroc_score``, ``sampling_mode``), ``n_empty_samples`` (sampled windows
        without events, a valid outcome), ``n_capped_samples``, ``n_fallback_samples`` (fixed-count models: samples that could not be conditioned on the silence before the cut, see :class:`ForecastRecord`) and ``per_sequence`` arrays
        (``index``, ``count_crps_mean``, ``count_crps_total``, ``first_crps_mean``,
        ``count_curve_crps_mean``, ``count_curve_crps_total``, ``otd``; one value per sequence, the mean
        over its windows) for a paired bootstrap over sequences.
    """
    if num_samples < 2:
        raise ValueError("forecast_metrics needs num_samples >= 2 for the fair CRPS.")
    if curve_grid < 1:
        raise ValueError("curve_grid must be at least 1.")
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
        cuts_per_sequence=cuts_per_sequence,
    )
    D = int(model.D)
    scored = target_type_mask(model.predictable_mask.detach().cpu(), model.token_roles.ignored_types).numpy()
    n_total = len(sequences) if max_sequences is None else min(len(sequences), max_sequences)
    cfg = _sampling_config(model, sampling_config) or model.sampling_config
    out: Dict[str, Any] = {
        "n_eligible": len({rec.index for rec in records}),
        "n_sequences": n_total,
        "horizon": float(horizon),
        "num_samples": int(num_samples),
        "seed": int(seed),
        "cut": cut,
        "min_context": max(int(min_context), 1),
        "cuts_per_sequence": int(cuts_per_sequence),
        "estimator": "fair",
        "auroc_score": auroc_score,
        "sampling_mode": cfg.mode,
        "n_empty_samples": int(sum(len(t) == 0 for rec in records for t in rec.sample_times)),
        "n_capped_samples": int(sum(sum(rec.capped) for rec in records)),
        "n_fallback_samples": int(sum(sum(rec.fallback) for rec in records)),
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
                curve_grid=curve_grid,
                otd_insert_cost=float(horizon) if otd_insert_cost is None else otd_insert_cost,
                otd_delete_cost=float(horizon) if otd_delete_cost is None else otd_delete_cost,
                n_boot=auroc_bootstrap,
                seed=seed,
            )
        )
    return out

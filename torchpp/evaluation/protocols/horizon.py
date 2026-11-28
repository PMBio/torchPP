"""Long-horizon set metrics of the HoTPP benchmark: T-mAP and optimal transport distance (OTD).

Adapted from the HoTPP benchmark (https://github.com/ivan-chai/hotpp-benchmark, Apache License 2.0;
``hotpp/metrics/tmap.py``, ``otd.py`` and ``horizon.py``, commit a3431c76088924182464d5531d1be1bc6b524098).
The Apache-2.0 LICENSE of that repository carries no copyright line; credit goes to Ivan Karpukhin and the
HoTPP contributors. See ``THIRD_PARTY_NOTICES.md``. The code here is a NumPy/SciPy re-implementation of the
metric definitions for single windows, not a copy of the torchmetrics classes.

OTD is included to reproduce HoTPP and CDiff-style tables. It is not part of TorchPP's headline evaluation.

Protocol (``horizon_windows``): for a sequence with event times ``t_0 <= ... <= t_{L-1}``, predictions are
made after events ``step, 2*step, ...`` (indices ``< L``; the first ``step`` events are skipped). The history
is the events up to and including the evaluation index ``i``, the initial time is ``t_i``, and the target
window is the next ``target_length`` events ``i+1 .. i+target_length``. An index is evaluated only when all
``target_length`` events exist. Predicted and target events count towards T-mAP when
``time - t_i < horizon``; OTD uses the first ``otd_steps`` predicted and target events regardless of the
horizon. Times are absolute, in native units; types are integers ``0 .. num_types - 1``.

T-mAP (``tmap``): per delta threshold and per type ``c``, predictions are matched one-to-one to
targets of type ``c`` with ``|t_pred - t_target| <= delta`` by minimum-cost assignment, with cost
``-score[pred, c]`` and ``score = label_score + log(prob)`` (``prob`` clipped at ``log >= -100``). The matched flags of
all predictions form the positives of an average precision per type, scaled by the maximum recall
``1 - unmatched / n_targets``. A type contributes AP 0 when none or all of its predictions are matched
(HoTPP's ``label_mask``). The mean is over all ``num_types`` types, then over the thresholds. Ties in the
scores keep prediction order. HoTPP pools windows into batches whose assignment constant (``inf_cost``)
depends on the batch; the matching here is per window (HoTPP with batch size 1).

OTD (``otd``): pair cost is ``min(|t_pred - t_target|, insert_cost + delete_cost)``, or
``insert_cost + delete_cost`` for different types; the distance is the minimum-cost assignment plus
``insert_cost`` per unmatched target and ``delete_cost`` per unmatched prediction.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:  # scipy is an optional dependency; a NumPy solver is used instead
    _scipy_lsa = None

__all__ = ["linear_sum_assignment", "HorizonWindow", "HorizonPrediction", "horizon_windows", "tmap", "otd", "horizon_metrics",
           "evaluate_forecaster"]

_MIN_LOG_PROB = -100.0


def _hungarian(cost: np.ndarray):
    """Minimum-cost assignment of a rectangular matrix (Hungarian algorithm, potentials form).

    Returns ``(rows, cols)`` of ``min(n, m)`` pairs sorted by row, like ``scipy.optimize.linear_sum_assignment``.
    """
    transposed = cost.shape[0] > cost.shape[1]
    a = cost.T if transposed else cost
    n, m = a.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    way, match = np.zeros(m + 1, dtype=np.int64), np.zeros(m + 1, dtype=np.int64)  # match[j]: 1-based row of column j
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = match[j0]
            cur = a[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(cand.argmin()) + 1
            delta = cand[j1 - 1]
            u[match[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    cols = np.flatnonzero(match[1:])
    rows = match[1:][cols] - 1
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows, kind="stable")
    return rows[order], cols[order]


def linear_sum_assignment(cost: np.ndarray):
    """Minimum-cost assignment; SciPy when installed, else a NumPy Hungarian solver."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return _scipy_lsa(cost) if _scipy_lsa is not None else _hungarian(cost)


@dataclass
class HorizonWindow:
    """One evaluation window of a sequence.

    ``seq_index`` is the position of the sequence in the input list, ``index`` the evaluation index ``i``
    (history = events ``0 .. i``), ``t0 = t_i``, and ``target_times`` / ``target_types`` the next
    ``target_length`` events (absolute native times, ints).
    """

    seq_index: int
    index: int
    t0: float
    target_times: np.ndarray
    target_types: np.ndarray


@dataclass
class HorizonPrediction:
    """Predicted events of one window.

    ``times`` ``(N,)`` absolute native times, ``types`` ``(N,)`` ints. ``label_scores`` ``(N, C)`` optional
    per-type scores (default: one-hot of ``types``, as HoTPP's hard-label baselines). ``probs`` ``(N,)`` optional
    occurrence probabilities (default: all events are certain); T-mAP ranks by ``label_score + log prob``.
    Only predictions inside the horizon count for T-mAP.
    """

    times: np.ndarray
    types: np.ndarray
    label_scores: Optional[np.ndarray] = None
    probs: Optional[np.ndarray] = None


def horizon_windows(
    times: Sequence[float],
    types: Sequence[int],
    *,
    horizon_step: int = 1,
    target_length: int,
    seq_index: int = 0,
) -> List[HorizonWindow]:
    """Evaluation windows of one sequence (see the module docstring for the protocol).

    Args:
        times: Event times ``(L,)``, native units, non-decreasing.
        types: Event types ``(L,)``, ints.
        horizon_step: Predict after events ``horizon_step, 2 * horizon_step, ...`` (HoTPP's
            ``horizon_evaluation_step``).
        target_length: Number of target events per window; must cover the events inside the horizon (HoTPP's
            ``max(map_target_length, otd_steps)``). Indices with fewer than this many later events are skipped.
        seq_index: Stored on the windows.
    """
    t = np.asarray(times, dtype=np.float64)
    y = np.asarray(types, dtype=np.int64)
    if t.shape != y.shape or t.ndim != 1:
        raise ValueError("times and types must be 1-D arrays of equal length.")
    if horizon_step < 1 or target_length < 1:
        raise ValueError("horizon_step and target_length must be >= 1.")
    out = []
    for i in range(horizon_step, len(t), horizon_step):
        if i + target_length >= len(t):
            break
        out.append(HorizonWindow(seq_index, i, float(t[i]), t[i + 1:i + 1 + target_length], y[i + 1:i + 1 + target_length]))
    return out


def _average_precision(matched: np.ndarray, scores: np.ndarray) -> float:
    """HoTPP ``compute_map`` for one type; ``matched`` bool ``(V,)``, ``scores`` ``(V,)``."""
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(matched[order])
    n_pos = tp[-1]
    recalls = tp / max(n_pos, 1)
    precisions = tp / np.arange(1, len(tp) + 1)
    return float(((recalls[1:] - recalls[:-1]) * precisions[1:]).sum() + precisions[0] * recalls[0])


def _prediction_scores(pred: HorizonPrediction, num_types: int):
    """Scores ``(N, C)`` of a prediction as HoTPP feeds T-mAP."""
    times = np.asarray(pred.times, dtype=np.float64)
    n = len(times)
    if pred.label_scores is None:
        scores = np.zeros((n, num_types))
        scores[np.arange(n), np.asarray(pred.types, dtype=np.int64)] = 1.0
    else:
        scores = np.asarray(pred.label_scores, dtype=np.float64)
        if scores.shape != (n, num_types):
            raise ValueError(f"label_scores must have shape ({n}, {num_types}), got {scores.shape}.")
    if pred.probs is None:
        return scores
    logp = np.clip(np.log(np.clip(np.asarray(pred.probs, dtype=np.float64), 1e-300, None)), _MIN_LOG_PROB, None)
    return scores + logp[:, None]


def tmap(
    windows: Sequence[HorizonWindow],
    predictions: Sequence[HorizonPrediction],
    *,
    num_types: int,
    horizon: float,
    deltas: Sequence[float],
    target_length: Optional[int] = None,
) -> Dict[str, float]:
    """T-mAP of HoTPP over windows.

    Args:
        windows: Ground-truth windows (``horizon_windows``).
        predictions: One ``HorizonPrediction`` per window.
        num_types: Number of event types ``C``; the mean is over all of them.
        horizon: Window length in native units; events with ``time - t0 >= horizon`` are ignored.
        deltas: Time-difference thresholds (native units); the result averages over them.
        target_length: Use only the first ``target_length`` target events (HoTPP's ``map_target_length``);
            default all.

    Returns:
        ``{"T-mAP", "T-mAP-weighted"}`` where the weighted variant weights types by their target count.
    """
    if len(windows) != len(predictions):
        raise ValueError("windows and predictions must have the same length.")
    deltas = sorted(float(d) for d in deltas)
    total = np.zeros(num_types)
    unmatched = np.zeros((len(deltas), num_types))
    flags = [[] for _ in deltas]
    pred_scores = []
    for win, pred in zip(windows, predictions):
        ttimes = win.target_times if target_length is None else win.target_times[:target_length]
        ttypes = win.target_types if target_length is None else win.target_types[:target_length]
        ptimes = np.asarray(pred.times, dtype=np.float64)
        scores = _prediction_scores(pred, num_types)
        valid = ptimes - win.t0 < horizon
        tvalid = ttimes - win.t0 < horizon
        total += np.bincount(ttypes[tvalid], minlength=num_types)
        sc = scores[valid]
        pt = ptimes[valid]
        pred_scores.append(sc)
        costs_all = -scores[:, ttypes] if len(ptimes) else np.zeros((0, len(ttypes)))
        valid_costs = costs_all[valid]
        inf_cost = valid_costs.max() + 2 if valid_costs.size else 1e6
        for di, delta in enumerate(deltas):
            matched = np.zeros((len(pt), num_types), dtype=bool)
            close = np.abs(pt[:, None] - ttimes[None, :]) <= delta  # (P, T)
            for c in np.unique(ttypes[tvalid]):
                cols = np.flatnonzero(tvalid & (ttypes == c))
                if len(pt) == 0:
                    continue
                cost = np.where(close[:, cols], -sc[:, [c]], inf_cost)
                r, k = linear_sum_assignment(cost)
                ok = cost[r, k] < inf_cost - 1
                matched[r[ok], c] = True
            unmatched[di] += np.bincount(ttypes[tvalid], minlength=num_types) - matched.sum(0)
            flags[di].append(matched)
    if total.sum() == 0:
        return {}
    weights = total / total.sum()
    scores_all = np.concatenate(pred_scores) if pred_scores else np.zeros((0, num_types))
    maps, wmaps = [], []
    for di in range(len(deltas)):
        matched = np.concatenate(flags[di]) if flags[di] else np.zeros((0, num_types), dtype=bool)
        max_recall = 1 - unmatched[di] / np.clip(total, 1, None)
        aps = np.zeros(num_types)
        for c in range(num_types):
            m = matched[:, c]
            if m.size and m.any() and not m.all():
                aps[c] = _average_precision(m, scores_all[:, c]) * max_recall[c]
        maps.append(aps.sum() / num_types)
        wmaps.append((aps * weights).sum())
    return {"T-mAP": float(np.mean(maps)), "T-mAP-weighted": float(np.mean(wmaps))}


def otd(
    target_times: Sequence[float],
    target_types: Sequence[int],
    pred_times: Sequence[float],
    pred_types: Sequence[int],
    *,
    insert_cost: float,
    delete_cost: float,
) -> float:
    """Optimal transport distance of Mei et al. (2019) as in HoTPP, for one pair of event sequences.

    Args:
        target_times, target_types: Ground-truth events ``(M,)``.
        pred_times, pred_types: Predicted events ``(N,)``.
        insert_cost: Cost per target event left unmatched.
        delete_cost: Cost per predicted event left unmatched.
    """
    tt = np.asarray(target_times, dtype=np.float64)
    pt = np.asarray(pred_times, dtype=np.float64)
    ty = np.asarray(target_types)
    py = np.asarray(pred_types)
    cap = insert_cost + delete_cost
    if len(tt) == 0 or len(pt) == 0:
        return float(insert_cost * len(tt) + delete_cost * len(pt))
    cost = np.minimum(np.abs(pt[:, None] - tt[None, :]), cap)
    cost = np.where(py[:, None] != ty[None, :], cap, cost)
    r, k = linear_sum_assignment(cost)
    return float(cost[r, k].sum() + insert_cost * (len(tt) - len(r)) + delete_cost * (len(pt) - len(r)))


def horizon_metrics(
    windows: Sequence[HorizonWindow],
    predictions: Sequence[HorizonPrediction],
    *,
    num_types: int,
    horizon: float,
    tmap_deltas: Optional[Sequence[float]] = None,
    tmap_target_length: Optional[int] = None,
    otd_steps: Optional[int] = None,
    otd_insert_cost: Optional[float] = None,
    otd_delete_cost: Optional[float] = None,
) -> Dict[str, Any]:
    """T-mAP and/or OTD over windows, with HoTPP's key names.

    T-mAP is computed when ``tmap_deltas`` is given, OTD when ``otd_steps`` is given (then both costs are
    required). OTD uses the first ``otd_steps`` predicted events (ignoring the horizon); with fewer, the
    ``otd_steps`` most probable ones are taken in time order, which needs ``probs``, otherwise ``ValueError``.
    Targets need at least ``otd_steps`` events per window. Adds ``mean-target-length`` and
    ``mean-predicted-length`` (events inside the horizon).
    """
    out: Dict[str, Any] = {}
    if len(windows) == 0:
        return out
    out["mean-target-length"] = float(np.mean([(w.target_times - w.t0 < horizon).sum() for w in windows]))
    out["mean-predicted-length"] = float(np.mean([(np.asarray(p.times) - w.t0 < horizon).sum()
                                                  for w, p in zip(windows, predictions)]))
    if tmap_deltas is not None:
        out.update(tmap(windows, predictions, num_types=num_types, horizon=horizon, deltas=tmap_deltas,
                        target_length=tmap_target_length))
    if otd_steps is not None:
        if otd_insert_cost is None or otd_delete_cost is None:
            raise ValueError("OTD needs otd_insert_cost and otd_delete_cost.")
        dists, label_deltas = [], []
        for w, p in zip(windows, predictions):
            if len(w.target_times) < otd_steps:
                raise ValueError(f"Windows need at least otd_steps={otd_steps} target events.")
            pt = np.asarray(p.times, dtype=np.float64)
            py = np.asarray(p.types, dtype=np.int64)
            if len(pt) >= otd_steps:
                sel = np.arange(otd_steps)
            elif p.probs is None:
                raise ValueError("Fewer predictions than otd_steps and no probs to select from.")
            else:
                sel = np.sort(np.argsort(-np.asarray(p.probs), kind="stable")[:otd_steps])
            if len(sel) < otd_steps:
                raise ValueError("Fewer predictions than otd_steps.")
            tt, ty = w.target_times[:otd_steps], w.target_types[:otd_steps]
            dists.append(otd(tt, ty, pt[sel], py[sel], insert_cost=otd_insert_cost, delete_cost=otd_delete_cost))
            width = int(max(ty.max(), py[sel].max())) + 1
            label_deltas.append(np.abs(np.bincount(ty, minlength=width) - np.bincount(py[sel], minlength=width)).sum())
        out["optimal-transport-distance"] = float(np.mean(dists))
        out["next-k-label-distribution-delta"] = float(np.mean(label_deltas))
    return out


def evaluate_forecaster(
    forecaster: Any,
    sequences: Sequence[Any],
    *,
    num_types: int,
    horizon: float,
    horizon_step: int = 1,
    tmap_deltas: Optional[Sequence[float]] = None,
    tmap_target_length: int = 32,
    otd_steps: Optional[int] = None,
    otd_insert_cost: Optional[float] = None,
    otd_delete_cost: Optional[float] = None,
) -> Dict[str, Any]:
    """HoTPP's long-horizon protocol for a forecaster with ``predict(history, horizon)``.

    ``sequences`` are ``MVEventData`` (or objects with ``time_points`` and ``event_types``). For every window of
    ``horizon_windows`` the forecaster gets the history up to the evaluation index and returns a
    ``HorizonPrediction``-like object with ``times``, ``types`` (and optionally ``label_scores``, ``probs``); the
    metrics of ``horizon_metrics`` follow. ``tmap_target_length`` and ``otd_steps`` set the window length as in HoTPP.
    """
    from ...utils.event_data import MVEventData

    target_length = max(tmap_target_length if tmap_deltas is not None else 0, otd_steps or 0)
    if target_length == 0:
        raise ValueError("Give tmap_deltas and/or otd_steps.")
    windows, predictions = [], []
    for si, seq in enumerate(sequences):
        times = np.asarray(seq.time_points, dtype=np.float64)
        types = np.asarray(seq.event_types, dtype=np.int64)
        for w in horizon_windows(times, types, horizon_step=horizon_step, target_length=target_length, seq_index=si):
            history = MVEventData(seq.time_points[:w.index + 1], seq.event_types[:w.index + 1])
            p = forecaster.predict(history, horizon)
            if not isinstance(p, HorizonPrediction):
                p = HorizonPrediction(*p)
            windows.append(w)
            predictions.append(p)
    return horizon_metrics(windows, predictions, num_types=num_types, horizon=horizon, tmap_deltas=tmap_deltas,
                           tmap_target_length=tmap_target_length if tmap_deltas is not None else None,
                           otd_steps=otd_steps, otd_insert_cost=otd_insert_cost, otd_delete_cost=otd_delete_cost)

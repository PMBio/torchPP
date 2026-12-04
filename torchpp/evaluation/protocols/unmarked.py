# Metrics adapted from Add-Thin (https://github.com/davecasp/add-thin, Copyright (c) 2023 davecasp; itself from
# TriTPP, https://github.com/shchur/triangular-tpp, Copyright (c) 2020 Oleksandr Shchur, Nicholas Gao, Marin Bilos),
# EventFlow (https://github.com/GavinKerrigan/eventflow, Copyright (c) 2026 Gavin Kerrigan) and editpp
# (https://github.com/martenlienen/editpp, Copyright (c) 2026 David Lüdke & Marten Lienen & Technical University of
# Munich), MIT License; modified for TorchPP. See THIRD_PARTY_NOTICES.md.
"""Sample-based metrics for unmarked TPPs on ``[0, T]``.

Follows Add-Thin (``add_thin/metrics.py``, itself from TriTPP, Shchur et al. 2021, App. E.2)
and EventFlow (``flows/eval.py``, which reuses the same distance code). Sequences are lists of 1-D
arrays of event times.

Unconditional generation (shared by both papers):

- :func:`mmd`: maximum mean discrepancy between two sets of sequences, Gaussian kernel on the
  counting distance of Xiao et al. (2017), bandwidth = median pairwise distance.
- :func:`count_wasserstein`: 1-Wasserstein distance between the sequence-length distributions.

EdiTPP (``editflows/train_task.py``) uses :func:`mmd` and :func:`count_wasserstein` too (its numba
versions compute the same numbers; W1-dl normalises counts by the longest sequence of the whole
dataset), plus :func:`iet_wasserstein_editpp` (W1-dIET).

Forecasting, one function set per protocol (they are not interchangeable):

- Add-Thin: :func:`forecast_windows_addthin`, :func:`forecast_wasserstein_addthin`,
  :func:`count_mape_addthin`. Per-sequence random starts, history ``t < s``, absolute times / ``T``.
- EventFlow: :func:`forecast_windows_eventflow`, :func:`forecast_wasserstein_eventflow`,
  :func:`count_mape_eventflow`. History ``t <= s``, times mapped to ``(t - s) / window`` so forecasts past the
  window are dropped. :func:`forecast_windows_eventflow` draws ``n_starts`` (50) starts shared by all sequences;
  :func:`count_mape_eventflow` scores one group of counts per window draw, however the caller forms the groups.
- EdiTPP: :func:`forecast_windows_editpp`, :func:`forecast_metrics_editpp`. 50 starts on a grid
  from ``window`` to ``T - window``, shared by all sequences, history ``t < s``, forecast and truth
  ``t >= s`` up to ``T``; dXiao on absolute times / ``T``, MRE, dIET.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment, linprog
    from scipy.sparse import coo_matrix
    from scipy.stats import wasserstein_distance
except ImportError as exc:  # scipy is an optional dependency
    raise ImportError("torchpp.evaluation.protocols.unmarked needs scipy; install it with `pip install scipy`.") from exc


def _as_arrays(X: Sequence) -> List[np.ndarray]:
    return [np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, dtype=np.float64).reshape(-1) for x in X]


def match_shapes(X: Sequence, Y: Sequence, t_max: float) -> Tuple[np.ndarray, np.ndarray]:
    """Pads both sets with ``t_max`` to a common length, dropping events at or after ``t_max``."""
    X, Y = _as_arrays(X), _as_arrays(Y)
    max_size = max(max(int((x < t_max).sum()) for x in X), max(int((y < t_max).sum()) for y in Y))
    new_X = np.full((len(X), max_size), float(t_max))
    new_Y = np.full((len(Y), max_size), float(t_max))
    for new, seqs in ((new_X, X), (new_Y, Y)):
        for i, s in enumerate(seqs):
            s = s[s < t_max]
            new[i, : len(s)] = s
    return new_X, new_Y


def counting_distance(x: np.ndarray, Y: np.ndarray, t_max: float) -> np.ndarray:
    """Counting distance of Xiao et al. (2017) between one padded sequence ``x`` and each row of ``Y``.

    For sorted sequences with ``|x| <= |y|``: ``sum_{i <= |x|} |x_i - y_i| + sum_{i > |x|} (t_max - y_i)``.
    Inputs are padded with ``t_max`` (see :func:`match_shapes`).
    """
    x = np.repeat(x[None].copy(), Y.shape[0], 0)
    Y = Y.copy()
    swap = (x < t_max).sum(-1) > (Y < t_max).sum(-1)
    x[swap], Y[swap] = Y[swap].copy(), x[swap].copy()
    mask_x, mask_y = x < t_max, Y < t_max
    return (np.abs(x - Y) * mask_x).sum(-1) + ((t_max - Y) * (~mask_x & mask_y)).sum(-1)


def _pairwise(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.concatenate([counting_distance(a, B, t_max=1.0) for a in A])


def mmd(
    X: Sequence,
    Y: Sequence,
    t_max: float,
    sigma: Optional[float] = None,
    sample_size: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """MMD between sequence sets ``X`` and ``Y`` on ``[0, t_max]``; returns ``(mmd, sigma)``.

    Times are divided by ``t_max``; ``k(x, y) = exp(-d(x, y) / (2 sigma^2))`` with ``d`` the counting
    distance (not squared) and ``sigma`` the median of all ``XX``, ``XY`` and ``YY`` distances,
    self-pairs included. ``sample_size`` subsamples both sets with replacement.
    """
    X, Y = match_shapes(X, Y, t_max)
    if sample_size is not None:
        rng = np.random.default_rng() if rng is None else rng
        X = X[rng.choice(len(X), sample_size)]
        Y = Y[rng.choice(len(Y), sample_size)]
    X, Y = X / t_max, Y / t_max
    d_xx, d_xy, d_yy = _pairwise(X, X), _pairwise(X, Y), _pairwise(Y, Y)
    if sigma is None:
        sigma = float(np.median(np.concatenate([d_xx, d_xy, d_yy])))
    s2 = sigma**2
    k = lambda d: np.exp(-d / (2 * s2)).mean()  # noqa: E731
    return float(np.sqrt(k(d_xx) - 2 * k(d_xy) + k(d_yy))), sigma


def count_wasserstein(X: Sequence, Y: Sequence, t_max: float, normaliser: float) -> float:
    """1-Wasserstein distance between the count distributions of ``X`` and ``Y``, counts / ``normaliser``.

    Add-Thin passes the longest training sequence (``n_max``) as ``normaliser``.
    """
    lx = np.array([(x < t_max).sum() for x in _as_arrays(X)])
    ly = np.array([(y < t_max).sum() for y in _as_arrays(Y)])
    return float(wasserstein_distance(lx / normaliser, ly / normaliser))


def forecast_wasserstein_addthin(X: Sequence, Y: Sequence, t_max: float) -> float:
    """Mean counting distance between paired sequences ``X[i]``, ``Y[i]``, times divided by ``t_max``.

    Add-Thin passes the dataset horizon ``T`` as ``t_max`` with absolute forecast times, so unmatched
    events cost their distance to ``T``, not to the window end.
    """
    X, Y = match_shapes(X, Y, t_max)
    X, Y = X / t_max, Y / t_max
    return float(np.concatenate([counting_distance(x, y[None], t_max=1.0) for x, y in zip(X, Y)]).mean())


def count_mape_addthin(true_counts: Sequence[int], pred_counts: Sequence[int]) -> float:
    """Mean ``|n_true - n_pred| / (n_true + 1)`` (Add-Thin's "count MAPE", reported as a fraction)."""
    t = np.asarray(true_counts, dtype=np.float64)
    p = np.asarray(pred_counts, dtype=np.float64)
    return float(np.mean(np.abs(t - p) / (t + 1)))


def forecast_windows_addthin(
    sequences: Sequence,
    t_max: float,
    window: float,
    repeats: int = 50,
    min_history: int = 5,
    min_future: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
    """Random forecast windows as in Add-Thin's evaluation.

    Each sequence gets ``repeats`` starts ``s ~ U[window, t_max - window]``; history is ``t < s``,
    the target ``s <= t < s + window``. A draw is dropped unless it has more than ``min_history``
    history and more than ``min_future`` target events. Returns ``(histories, futures, starts)``.
    """
    rng = np.random.default_rng() if rng is None else rng
    histories, futures, starts = [], [], []
    for seq in _as_arrays(sequences):
        for s in rng.random(repeats) * (t_max - 2 * window) + window:
            hist = seq[seq < s]
            fut = seq[(seq >= s) & (seq < s + window)]
            if len(hist) > min_history and len(fut) > min_future:
                histories.append(hist)
                futures.append(fut)
                starts.append(s)
    return histories, futures, np.asarray(starts)


def forecast_windows_eventflow(
    sequences: Sequence,
    t_max: float,
    window: float,
    n_starts: int = 50,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, List[List[np.ndarray]], List[List[np.ndarray]]]:
    """Random forecast windows as in EventFlow's test evaluation (``generate_split_times``).

    ``n_starts`` starts ``s ~ U[window, t_max - window]``, each shared by every sequence; history
    is ``t <= s``, the target ``s < t < s + window``. No window is dropped. Returns
    ``(starts, histories, futures)`` with ``histories[j][i]`` for start ``j`` and sequence ``i``.
    """
    rng = np.random.default_rng() if rng is None else rng
    seqs = _as_arrays(sequences)
    starts = window + rng.random(n_starts) * (t_max - 2 * window)
    histories = [[x[x <= s] for x in seqs] for s in starts]
    futures = [[x[(x > s) & (x < s + window)] for x in seqs] for s in starts]
    return starts, histories, futures


def forecast_wasserstein_eventflow(X: Sequence, Y: Sequence, start: float, end: float) -> float:
    """Mean counting distance between paired sequences inside the window ``[start, end)``.

    Events at or after ``end`` are dropped, times are mapped to ``(t - start) / (end - start)``
    and unmatched events cost their distance to the window end. EventFlow averages this per start,
    then over starts.
    """
    X, Y = match_shapes(X, Y, end)
    X, Y = (X - start) / (end - start), (Y - start) / (end - start)
    return float(np.concatenate([counting_distance(x, y[None], t_max=1.0) for x, y in zip(X, Y)]).mean())


def count_mape_eventflow(true_counts: Sequence[Sequence[int]], pred_counts: Sequence[Sequence[int]]) -> float:
    """EventFlow's count MAPE (``calc_forecast_mape``), in percent.

    One group per window draw. Per group: ``100 * mean |n - n_hat| / n``, where rows with ``n = 0``
    use ``n_hat / (mean(n) + 1)``. The group values are summed and divided by ``groups + 1``, as in
    the reference code (25 draws divided by 26).
    """
    per_group = []
    for t, p in zip(true_counts, pred_counts):
        t, p = np.asarray(t, dtype=np.float64), np.asarray(p, dtype=np.float64)
        err = np.where(t != 0, (t - p) / np.where(t != 0, t, 1.0), p / (t.mean() + 1))
        per_group.append(np.mean(np.abs(err)) * 100)
    return float(sum(per_group) / (len(per_group) + 1))


def wasserstein_1d(u: np.ndarray, v: np.ndarray, p: int = 1) -> float:
    """p-Wasserstein distance between two sorted, equally weighted 1-D samples (EdiTPP's quantile form).

    ``0`` if both are empty, ``inf`` if exactly one is.
    """
    if len(u) == 0 or len(v) == 0:
        return 0.0 if len(u) == len(v) else np.inf
    cdf_u = np.cumsum(np.full(len(u), 1.0 / len(u)))
    cdf_v = np.cumsum(np.full(len(v), 1.0 / len(v)))
    qs = np.sort(np.concatenate((cdf_u, cdf_v)))
    u_q = u[np.clip(np.searchsorted(cdf_u, qs), 0, len(u) - 1)]
    v_q = v[np.clip(np.searchsorted(cdf_v, qs), 0, len(v) - 1)]
    delta = np.diff(np.concatenate(([0.0], qs)))
    diff = np.abs(u_q - v_q)
    return float(np.sum(delta * diff)) if p == 1 else float(np.sum(delta * diff**p) ** (1 / p))


def optimal_transport_cost(M: np.ndarray) -> float:
    """Exact optimal transport cost between uniform measures on the rows and columns of ``M``.

    Replaces POT's ``ot.solve(M).value`` (EdiTPP): an assignment when ``M`` is square, else the
    transport linear program.
    """
    n, m = M.shape
    if n == m:
        r, c = linear_sum_assignment(M)
        return float(M[r, c].mean())
    i, j = np.divmod(np.arange(n * m), m)
    A = coo_matrix(
        (np.ones(2 * n * m), (np.concatenate([i, n + j]), np.tile(np.arange(n * m), 2))), shape=(n + m, n * m)
    )
    b = np.concatenate([np.full(n, 1.0 / n), np.full(m, 1.0 / m)])
    res = linprog(M.ravel(), A_eq=A.tocsr(), b_eq=b, bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"optimal transport LP failed: {res.message}")
    return float(res.fun)


def iet_wasserstein_editpp(X: Sequence, Y: Sequence) -> float:
    """EdiTPP's W1-dIET: optimal transport between the two sets of sequences, with the
    2-Wasserstein distance between their inter-event-time distributions as ground cost.

    Sequences with fewer than two events are skipped; ``ValueError`` if a set has none left.
    """
    X = [np.sort(np.diff(np.sort(x))) for x in _as_arrays(X) if len(x) > 1]
    Y = [np.sort(np.diff(np.sort(y))) for y in _as_arrays(Y) if len(y) > 1]
    if not X or not Y:
        raise ValueError("iet_wasserstein_editpp needs at least one sequence with two or more events in each set.")
    M = np.array([[wasserstein_1d(a, b, p=2) for b in Y] for a in X])
    finite = M[np.isfinite(M)]
    M = np.clip(M, 0.0, finite.max() if finite.size else 0.0)
    return optimal_transport_cost(M)


def forecast_windows_editpp(
    sequences: Sequence, t_max: float, window: float, n_starts: int = 50
) -> Tuple[np.ndarray, List[List[np.ndarray]], List[List[np.ndarray]]]:
    """EdiTPP's forecast windows: starts ``linspace(window, t_max - window, n_starts)`` shared by every
    sequence; history ``t < s``, target ``t >= s`` (until ``t_max``). Returns
    ``(starts, histories, targets)`` indexed ``[start][sequence]``.
    """
    seqs = _as_arrays(sequences)
    starts = np.linspace(window, t_max - window, n_starts)
    return starts, [[x[x < s] for x in seqs] for s in starts], [[x[x >= s] for x in seqs] for s in starts]


def forecast_metrics_editpp(forecasts: Sequence, targets: Sequence, t_max: float) -> dict:
    """Per-pair EdiTPP forecast metrics for one start: ``xiao`` (counting distance on times / ``t_max``),
    ``mre`` (``|n_hat - n| / max(n, 1)``) and ``iet`` (2-Wasserstein between inter-event times; pairs
    with fewer than two events on either side skipped).

    EdiTPP concatenates each list over all starts and reports the mean.
    """
    F, Tg = _as_arrays(forecasts), _as_arrays(targets)
    Xp, Yp = match_shapes(F, Tg, t_max)
    xiao = np.abs(Xp / t_max - Yp / t_max).sum(-1)
    return {
        "xiao": xiao,
        "mre": np.array([abs(len(a) - len(b)) / max(len(b), 1) for a, b in zip(F, Tg)]),
        "iet": np.array(
            [wasserstein_1d(np.sort(np.diff(a)), np.sort(np.diff(b)), p=2) for a, b in zip(F, Tg) if len(a) > 1 and len(b) > 1]
        ),
    }

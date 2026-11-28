"""Statistical forecast baselines of the HoTPP benchmark: MostPopular, HistoryDensity and Last-K.

Adapted from the HoTPP benchmark (https://github.com/ivan-chai/hotpp-benchmark, Apache License 2.0;
``hotpp/modules/most_popular.py``, ``history_density.py`` and ``recent_history.py``, commit
a3431c76088924182464d5531d1be1bc6b524098). The Apache-2.0 LICENSE of that repository carries no
copyright line; credit goes to Ivan Karpukhin and the HoTPP contributors. See ``THIRD_PARTY_NOTICES.md``.

These are not temporal point processes. They have no intensity, density or likelihood and are not in the
TPP registry (``create_model``, ``fit``, the benchmark runner); calling a TPP method raises
``NotImplementedError`` as for ``GenerativeTPP``. Each one maps a history to a predicted event list for the
window after the last observed event and plugs into the long-horizon protocol of
``torchpp.evaluation.protocols.horizon.evaluate_forecaster``. They carry no learned state: HoTPP estimates every
quantity from the history of the sequence being forecast, so ``fit`` only records the number of types.
"""

from typing import Any, Optional, Sequence

import numpy as np

from .evaluation.protocols.horizon import HorizonPrediction

__all__ = ["ForecastBaseline", "MostPopular", "HistoryDensity", "LastK"]


def _arrays(history: Any):
    times = np.asarray(history.time_points, dtype=np.float64)
    types = np.asarray(history.event_types, dtype=np.int64)
    if len(times) == 0:
        raise ValueError("The history must contain at least one event.")
    return times, types


class ForecastBaseline:
    """Base of the HoTPP statistical baselines; not a ``TemporalPointProcess``.

    Subclasses implement ``predict(history, horizon)``. Times are native units.
    """

    def __init__(self, num_types: int):
        if num_types < 1:
            raise ValueError("num_types must be >= 1.")
        self.num_types = num_types

    def fit(self, sequences: Optional[Sequence[Any]] = None) -> "ForecastBaseline":
        """No-op: the baselines have no parameters. Returns ``self``."""
        return self

    def predict(self, history: Any, horizon: float) -> HorizonPrediction:
        """Predicted events after the last event of ``history``.

        Args:
            history: ``MVEventData`` (or any object with ``time_points`` ``(L,)`` and ``event_types`` ``(L,)``),
                ``L >= 1``; the forecast starts at the last event time.
            horizon: Window length, native units.

        Returns:
            ``HorizonPrediction`` with absolute times and integer types.
        """
        raise NotImplementedError

    def _unavailable(self, method: str):
        raise NotImplementedError(
            f"{type(self).__name__} is a statistical forecast baseline, not a point process; {method}() is not "
            "available. Use predict(history, horizon) and torchpp.evaluation.protocols.horizon.evaluate_forecaster."
        )

    def likelihood(self, *args, **kwargs):
        self._unavailable("likelihood")

    def intensity(self, *args, **kwargs):
        self._unavailable("intensity")

    def cumulative_intensity(self, *args, **kwargs):
        self._unavailable("cumulative_intensity")

    def loss(self, *args, **kwargs):
        self._unavailable("loss")

    def sample(self, *args, **kwargs):
        self._unavailable("sample")


def _lower_median(x: np.ndarray) -> float:
    return float(np.sort(x)[(len(x) - 1) // 2])


class MostPopular(ForecastBaseline):
    """Mean inter-event time and label frequencies of the history, repeated ``k`` times.

    The ``j``-th predicted event (``j = 1 .. k``) is at ``t_last + j * delta`` with ``delta`` the aggregated
    inter-event time of the history. The history deltas are ``t_i - t_{i-1}`` with a leading zero for the first
    event, clipped at ``max_time_delta``; ``"mean"`` divides their sum by the number of events minus one (``1``
    for a single event), ``"median"`` is the lower median of all of them including the leading zero, and with
    ``exp_moving_avg`` (momentum in ``(0, 1)``) the mean is an exponential moving average and the label frequencies
    are exponentially weighted. Labels: ``"mode"`` repeats the most frequent type, ``"sample"`` draws ``k`` types
    from the frequencies, ``"distribution"`` picks types greedily so the predicted histogram approximates the
    frequencies. Types are hard labels (one-hot scores).

    Args:
        num_types: Number of event types.
        k: Number of predicted events.
        prediction: ``"mode"``, ``"sample"`` or ``"distribution"``.
        time_aggregation: ``"mean"`` or ``"median"``.
        max_time_delta: Clip on the inter-event times used for ``delta``, or ``None``.
        exp_moving_avg: Momentum of the moving average, or ``None``.
        seed: Seed of the sampler (``"sample"``).
    """

    def __init__(self, num_types: int, k: int, *, prediction: str = "mode", time_aggregation: str = "mean",
                 max_time_delta: Optional[float] = None, exp_moving_avg: Optional[float] = None,
                 seed: Optional[int] = None):
        super().__init__(num_types)
        if prediction not in ("mode", "sample", "distribution"):
            raise ValueError(f"Unknown prediction: {prediction}")
        if time_aggregation not in ("mean", "median"):
            raise ValueError(f"Unknown time aggregation: {time_aggregation}")
        if k < 1:
            raise ValueError("k must be >= 1.")
        self.k, self.prediction, self.time_aggregation = k, prediction, time_aggregation
        self.max_time_delta, self.exp_moving_avg = max_time_delta, exp_moving_avg
        self._rng = np.random.default_rng(seed)

    def _delta_and_probs(self, times: np.ndarray, types: np.ndarray):
        deltas = np.zeros_like(times)
        deltas[1:] = times[1:] - times[:-1]
        if self.max_time_delta is not None:
            deltas = np.minimum(deltas, self.max_time_delta)
        n = len(times)
        onehot = np.zeros((n, self.num_types))
        onehot[np.arange(n), types] = 1.0
        m = self.exp_moving_avg
        if m:
            d, p = deltas[0], onehot[0].copy()
            for i in range(1, n):
                d = m * d + (1 - m) * deltas[i]
                p = m * p + (1 - m) * onehot[i]
            return float(d), p / p.sum()
        if self.time_aggregation == "mean":
            delta = deltas.sum() / max(n - 1, 1)
        else:
            delta = _lower_median(deltas)
        return float(delta), onehot.sum(0) / n

    def predict(self, history: Any, horizon: float) -> HorizonPrediction:
        times, types = _arrays(history)
        delta, probs = self._delta_and_probs(times, types)
        k = self.k
        if self.prediction == "mode":
            labels = np.full(k, probs.argmax())
        elif self.prediction == "sample":
            labels = self._rng.choice(self.num_types, size=k, p=probs / probs.sum())
        else:
            labels = np.empty(k, dtype=np.int64)
            p = probs.copy()
            frac = -1.0 / k
            for i in range(k):
                ids = int(p.argmax())
                labels[i] = ids
                if i < k - 1:
                    rem = k - i
                    p[ids] += frac
                    p = np.clip(p, 0, None)
                    p /= p.sum()
                    frac *= rem / (rem - 1)
        out_times = times[-1] + delta * np.arange(1, k + 1)
        return HorizonPrediction(out_times, labels.astype(np.int64))


class HistoryDensity(ForecastBaseline):
    """Label density of the history with respect to time, predicted for each interval of the horizon.

    The density of type ``c`` is ``count_c / offset`` over the history, with ``offset = t_last - t_first`` (the first
    event's own time when the history has one event) floored at ``1e-6 * (max_time_delta or 1)``. For every
    interval ``(h_{j-1}, h_j]`` of ``horizons`` (``h_0 = 0``, relative to the last event) and every type seen in
    the history there is one predicted event at the interval midpoint, with occurrence probability
    ``min(1, (h_j - h_{j-1}) * density_c)``; types are listed by decreasing probability within an interval. Label
    scores are ``0`` for the event's type and ``-1000`` for the others, so T-mAP ranks by the occurrence
    probability. The returned ``probs`` also select the events for OTD when the list is longer than ``otd_steps``.

    Args:
        num_types: Number of event types.
        horizons: Increasing interval ends relative to the last event, native units. Default: ``n_bins`` equal bins
            of the ``horizon`` passed to ``predict``.
        n_bins: Number of equal bins when ``horizons`` is ``None``.
        max_time_delta: Scale of the offset floor (HoTPP's ``max_time_delta``), or ``None``.
    """

    def __init__(self, num_types: int, horizons: Optional[Sequence[float]] = None, *, n_bins: int = 10,
                 max_time_delta: Optional[float] = None):
        super().__init__(num_types)
        if horizons is not None and (len(horizons) == 0 or any(b <= a for a, b in zip([0.0, *horizons], horizons))):
            raise ValueError("horizons must be a non-empty increasing sequence of positive numbers.")
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1.")
        self.horizons = None if horizons is None else [float(h) for h in horizons]
        self.n_bins = n_bins
        self.max_time_delta = max_time_delta

    def predict(self, history: Any, horizon: float) -> HorizonPrediction:
        times, types = _arrays(history)
        offset = times[-1] - times[0] if len(times) > 1 else times[0]
        offset = max(offset, 1e-6 * (1.0 if self.max_time_delta is None else self.max_time_delta))
        density = np.bincount(types, minlength=self.num_types) / offset
        active = np.flatnonzero(density > 0)
        edges = self.horizons if self.horizons is not None else list(np.linspace(0, horizon, self.n_bins + 1)[1:])
        out_t, out_y, out_p = [], [], []
        prev = 0.0
        for h in edges:
            counts = (h - prev) * density[active]
            order = np.argsort(-counts, kind="stable")
            out_t.append(np.full(len(active), times[-1] + prev + (h - prev) / 2))
            out_y.append(active[order])
            out_p.append(np.minimum(counts, 1.0)[order])
            prev = h
        y = np.concatenate(out_y)
        scores = np.full((len(y), self.num_types), -1000.0)
        scores[np.arange(len(y)), y] = 0.0
        return HorizonPrediction(np.concatenate(out_t), y, scores, np.concatenate(out_p))


class LastK(ForecastBaseline):
    """Replay of the last ``k`` events (their inter-event times and types) after the last event.

    Predicted event ``j`` (``j = 0 .. k-1``) has the type of history event ``L-k+j`` and the cumulative sum of the
    inter-event times ``t_i - t_{i-1}`` of those events (the first of the whole history has delta 0, negative deltas
    clip to 0) added to the last event time. A history shorter than ``k`` replays all its events.

    Args:
        num_types: Number of event types.
        k: Number of replayed events.
    """

    def __init__(self, num_types: int, k: int):
        super().__init__(num_types)
        if k < 1:
            raise ValueError("k must be >= 1.")
        self.k = k

    def predict(self, history: Any, horizon: float) -> HorizonPrediction:
        times, types = _arrays(history)
        deltas = np.zeros_like(times)
        deltas[1:] = np.clip(times[1:] - times[:-1], 0, None)
        start = max(len(times) - self.k, 0)
        return HorizonPrediction(times[-1] + np.cumsum(deltas[start:]), types[start:].copy())

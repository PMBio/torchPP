"""Fixed-count forecast metrics of the CDiff / UFM-TPP protocol (reproduction only).

These metrics belong to the protocol of Zeng, Regol and Coates ("Interacting Diffusion Processes for Event
Sequence Forecasting", ICML 2024) as used by X. Shou ("Unified Flow Matching for Long Horizon Event
Forecasting", arXiv:2508.04843, 2025): forecast the next ``N`` events after a context and compare the
predicted and true inter-event times and marks at aligned positions. They are NOT part of TorchPP's
headline forecast metrics (:mod:`torchpp.evaluation.forecast`, which score a time window), and they have not been
checked against the published tables. The formulas are those of the CDiff paper, appendix A.3 (Eq. 27) and
section 5.3, with RMSE_x averaged as in the CDiff reference code (see :func:`rmse_x`); the optimal transport
distance (OTD) is not implemented.

Shapes: ``M`` forecasts, ``N`` events per forecast, ``S`` samples per forecast, ``D`` event types.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from ...utils.event_data import MVEventData

__all__ = [
    "inter_event_times",
    "rmse_x",
    "smape",
    "rmse_e_cdiff",
    "rmse_y_ufm",
    "point_forecast",
    "fixed_count_scores",
]


def inter_event_times(times: np.ndarray, t_context_end: np.ndarray) -> np.ndarray:
    """Inter-event times ``(..., N)`` of absolute times ``(..., N)``; the first gap runs from ``t_context_end``
    (broadcastable to ``(...)``)."""
    times = np.asarray(times, dtype=np.float64)
    first = np.broadcast_to(np.asarray(t_context_end, dtype=np.float64)[..., None], times.shape[:-1] + (1,))
    prev = np.concatenate([first, times[..., :-1]], axis=-1)
    return times - prev


def rmse_x(pred: np.ndarray, true: np.ndarray) -> float:
    """``1/M sum_j sqrt(1/N sum_i (x_ji - xhat_ji)^2)`` over inter-event times ``(M, N)``.

    The mean over forecasts of the per-forecast root mean square error over the ``N`` events, as computed by the
    CDiff reference code (``time_rmse_tensor``) and tabulated in the CDiff and UFM-TPP papers. The value does not
    grow with ``N``. CDiff Eq. 25 as printed, ``sqrt(1/M sum_j sum_i d^2)``, differs: it grows with ``sqrt(N)``
    and is not on the scale of the published tables.
    """
    d = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return float(np.sqrt((d**2).mean(-1)).mean())


def smape(pred: np.ndarray, true: np.ndarray) -> float:
    """``1/M sum_j 100/N sum_i 2|x - xhat| / (|x| + |xhat|)`` over inter-event times ``(M, N)`` (CDiff Eq. 27).

    A term with ``x = xhat = 0`` is 0. The range is 0 to 200.
    """
    pred, true = np.asarray(pred, dtype=np.float64), np.asarray(true, dtype=np.float64)
    den = np.abs(true) + np.abs(pred)
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = np.where(den > 0, 2.0 * np.abs(true - pred) / den, 0.0)
    return float(100.0 * delta.mean())


def rmse_e_cdiff(pred_types: np.ndarray, true_types: np.ndarray, num_types: int) -> float:
    """``sqrt(1/M sum_j 1/K sum_k (C_kj - Chat_kj)^2)`` with ``C`` the per-type counts of the ``N`` events.

    ``pred_types`` and ``true_types`` are ``(M, N)`` integer arrays (CDiff section 5.3, called RMSE_e there).
    """
    def counts(m):
        m = np.asarray(m)
        return np.stack([(m == k).sum(-1) for k in range(num_types)], axis=-1).astype(np.float64)

    return float(np.sqrt(((counts(pred_types) - counts(true_types)) ** 2).mean(-1).mean()))


def rmse_y_ufm(pred_types: np.ndarray, true_types: np.ndarray, num_types: int) -> float:
    """The UFM-TPP paper's RMSE_y, read as the CDiff per-type count RMSE (:func:`rmse_e_cdiff`).

    The UFM-TPP paper names RMSE_y without a formula and describes it as comparing marks at aligned positions;
    this reading follows its CDiff protocol and is not verified.
    """
    return rmse_e_cdiff(pred_types, true_types, num_types)


def point_forecast(sample_gaps: np.ndarray, sample_types: np.ndarray, num_types: int):
    """CDiff point forecast from ``S`` samples (``(M, S, N)`` each): mean inter-event times, majority-vote marks.

    Ties of the vote go to the lowest type. Returns ``(gaps (M, N), types (M, N))``.
    """
    gaps = np.asarray(sample_gaps, dtype=np.float64).mean(axis=1)
    votes = np.stack([(np.asarray(sample_types) == k).sum(axis=1) for k in range(num_types)], axis=-1)
    return gaps, votes.argmax(-1)


def fixed_count_scores(
    model,
    sequences: Sequence[MVEventData],
    *,
    n: int = 20,
    num_samples: int = 5,
    seed: int = 0,
    max_sequences: Optional[int] = None,
) -> Dict[str, float]:
    """RMSE_x, sMAPE and RMSE_y of a fixed-count forecaster on the last ``n`` events of each sequence.

    The context is every earlier event and the target the last ``n`` (the convention of the CDiff protocol,
    not stated in the UFM-TPP paper). Sequences with fewer than ``n + 1`` events are skipped. Point forecasts
    follow :func:`point_forecast` (mean of ``num_samples`` samples, majority vote). Times are in the units
    of ``sequences``.

    Args:
        model: A model with ``forecast_n(histories, n, num_samples, seed)``, e.g. :class:`~torchpp.tpp.ufm_tpp.UFMTPP` or :class:`~torchpp.tpp.diffusion_tpp.DiffusionTPP`,
            and ``D``.
        sequences: Sequences in native time units.
        n: Events forecast.
        num_samples: Samples per sequence.
        seed: Sampling seed.
        max_sequences: Use only the first sequences.

    Returns:
        ``{"rmse_x", "smape", "rmse_y", "num_sequences"}``.
    """
    seqs = [s for s in sequences if len(s.time_points) >= n + 1]
    if max_sequences is not None:
        seqs = seqs[:max_sequences]
    if not seqs:
        raise ValueError(f"No sequence has more than n={n} events.")
    hist = [MVEventData(s.time_points[:-n], s.event_types[:-n]) for s in seqs]
    t_c = np.array([float(s.time_points[-n - 1]) for s in seqs])
    true_t = np.stack([s.time_points[-n:].detach().cpu().numpy() for s in seqs]).astype(np.float64)
    true_y = np.stack([s.event_types[-n:].detach().cpu().numpy() for s in seqs])
    times, types = model.forecast_n(hist, n, num_samples, seed)
    gaps_hat, y_hat = point_forecast(inter_event_times(times.numpy(), t_c[:, None]), types.numpy(), model.D)
    gaps = inter_event_times(true_t, t_c)
    return {
        "rmse_x": rmse_x(gaps_hat, gaps),
        "smape": smape(gaps_hat, gaps),
        "rmse_y": rmse_y_ufm(y_hat, true_y, model.D),
        "num_sequences": float(len(seqs)),
    }

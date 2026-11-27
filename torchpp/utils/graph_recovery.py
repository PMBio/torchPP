"""Recovery of a Granger-causal / excitation graph from an estimated interaction matrix.

The matrices are ``(D, D)`` and indexed ``[target, source]`` (the layout of
:meth:`~torchpp.tpp.hawkes.HawkesProcess.branching_matrix`). An edge is scored by the absolute
value of its entry, so inhibitive (negative) interactions count as edges. The true support is
``|A_true| > true_threshold``. Everything is computed in numpy, with no dependency on scikit-learn.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch


def _as_matrix(A) -> np.ndarray:
    A = A.detach().cpu().numpy() if torch.is_tensor(A) else A
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"expected a square (D, D) matrix, got shape {A.shape}")
    if not np.isfinite(A).all():
        raise ValueError("the matrix has non-finite entries; a diverged fit has no graph to score")
    return A


def _flatten(A_hat, A_true, ignore_diagonal: bool):
    Ah, At = _as_matrix(A_hat), _as_matrix(A_true)
    if Ah.shape != At.shape:
        raise ValueError(f"shape mismatch: {Ah.shape} vs {At.shape}")
    keep = ~np.eye(Ah.shape[0], dtype=bool) if ignore_diagonal else np.ones(Ah.shape, dtype=bool)
    return Ah, At, keep


def _precision_recall_curve(score: np.ndarray, label: np.ndarray):
    """Precision and recall when predicting every entry with ``score >= s``, for each distinct ``s``
    (descending). Ties share one operating point."""
    order = np.argsort(-score, kind="stable")
    s, y = score[order], label[order].astype(float)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]  # last index of each tie group
    tp = np.cumsum(y)[last]
    npred = (last + 1).astype(float)
    P = y.sum()
    return tp / npred, tp / P, s[last]


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve of ``score`` ``(n,)`` against boolean ``label`` ``(n,)``.

    Ties count one half (Mann-Whitney U). ``nan`` when ``label`` has only one class.
    """
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    s = score[order]
    # average ranks over ties
    ranks = np.empty(len(s))
    starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    ends = np.r_[starts[1:], len(s)]
    for a, b in zip(starts, ends):
        ranks[a:b] = 0.5 * (a + b - 1) + 1.0
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc(score: np.ndarray, label: np.ndarray) -> float:
    """Average precision ``sum_k (R_k - R_{k-1}) P_k`` of ``score`` against boolean ``label``.

    ``nan`` when ``label`` has no positive.
    """
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.sum() == 0:
        return float("nan")
    prec, rec, _ = _precision_recall_curve(score, label)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def graph_recovery_metrics(
    A_hat,
    A_true,
    *,
    ignore_diagonal: bool = False,
    threshold: Optional[float] = None,
    true_threshold: float = 0.0,
) -> Dict[str, float]:
    """Compare an estimated interaction matrix with the true one.

    Args:
        A_hat: Estimate ``(D, D)`` (array or tensor), ``[target, source]``, any consistent unit.
        A_true: True matrix, same layout and unit.
        ignore_diagonal: Exclude self-excitation entries from every metric except ``rel_frob``.
        threshold: Entries with ``|A_hat| > threshold`` are predicted edges for ``f1``,
            ``precision``, ``recall`` and ``hamming``. ``None`` uses ``0.5 * max |A_hat|``
            over the scored entries.
        true_threshold: Entries with ``|A_true| > true_threshold`` are true edges.

    Returns:
        ``auroc`` and ``auprc`` (average precision) of ``|A_hat|`` against the true support
        (``nan`` if the support is empty or full); ``best_f1`` (maximum over all thresholds);
        (``best_f1`` includes the predict-everything point, so a constant estimate scores
        ``2p / (1 + p)`` with ``p`` the edge density); ``f1``, ``precision``, ``recall`` at ``threshold``; ``hamming`` (number of entries where the
        predicted and true supports differ); ``hamming_frac`` (that count over the scored
        entries); ``rel_frob`` = ``||A_hat - A_true||_F / ||A_true||_F`` over all entries (``nan``
        for a zero ``A_true``); ``threshold`` (the one used).
    """
    Ah, At, keep = _flatten(A_hat, A_true, ignore_diagonal)
    score, label = np.abs(Ah)[keep], (np.abs(At) > true_threshold)[keep]
    if threshold is None:
        threshold = 0.5 * float(score.max()) if score.size else 0.0
    pred = score > threshold
    tp = float((pred & label).sum())
    prec = float(tp / pred.sum()) if pred.sum() else 0.0
    rec = float(tp / label.sum()) if label.sum() else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if prec + rec > 0 else 0.0
    if label.sum():
        p, r, _ = _precision_recall_curve(score, label)
        den = p + r
        best_f1 = float(np.max(np.where(den > 0, 2 * p * r / np.where(den > 0, den, 1), 0.0)))
    else:
        best_f1 = float("nan")
    nt = np.linalg.norm(At)
    return {
        "auroc": auroc(score, label),
        "auprc": auprc(score, label),
        "best_f1": best_f1,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "hamming": float((pred != label).sum()),
        "hamming_frac": float((pred != label).mean()) if label.size else float("nan"),
        "rel_frob": float(np.linalg.norm(Ah - At) / nt) if nt > 0 else float("nan"),
        "threshold": float(threshold),
    }

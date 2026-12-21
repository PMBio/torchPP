"""Where the log-likelihood comes from: ties, near-zero gaps and the time/mark split.

A model whose next-event density can concentrate mass at zero inter-event gaps earns a large
log-likelihood from tied events (several events at one time) without predicting anything about
them. :func:`ll_decomposition` splits the log-likelihood of a fitted model into per-event
contributions, groups them by the gap to the previous event and reports how much of the total
each group carries. :func:`dataset_tie_report` is the data-only counterpart.

The per-event contributions are the library's own next-event quantities (``density_joint`` of
the target given its history; the time part is its mark-marginal, the mark part the remainder).
Their sum plus the censored tail equals ``model.likelihood`` and the residual is returned, so a
model whose likelihood and per-event densities disagree is visible.

All times are in the model's native units. The decomposition is a diagnostic: it does not
replace the log-likelihood as a metric.
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..tpp.base_tpp import AutoregressiveTPP
from ..utils.compile_utils import unwrap_compiled
from ._common import (
    _build_prediction_items,
    eval_on_device,
    item_batch_size,
    iter_item_batches,
    resolve_device,
    sequence_batch_size,
    uses_strict_history,
)
from ..utils.event_data import BatchedMVEventData, MVEventData

__all__ = ["ll_decomposition", "dataset_tie_report"]

_NAN = float("nan")


def _mean_gap(sequences: Sequence[MVEventData]) -> float:
    """Mean gap between consecutive events inside a sequence (NaN without a gap)."""
    from ..data.cards import dataset_card

    return float(dataset_card(sequences)["mean_gap"])


def _within_sequence_gaps(sequences: Sequence[MVEventData]) -> List[np.ndarray]:
    return [np.diff(np.asarray(s.time_points, dtype=np.float64)) for s in sequences if len(s.time_points) > 1]


def dataset_tie_report(
    sequences: Sequence[MVEventData], *, gap_thresholds: Sequence[float] = (0.0, 1e-3)
) -> Dict[str, Any]:
    """Tie statistics of the event sequences of a dataset (data only, no model).

    Args:
        sequences: Objects with 1-D ``time_points`` (native time units, non-decreasing).
        gap_thresholds: Near-zero gap thresholds as multiples of the dataset's mean gap. A gap
            is near zero when it is at most ``threshold * mean_gap``; ``0.0`` is the exact tie
            (zero gap) and is always reported separately.

    Returns:
        Dict with ``num_events``, ``num_gaps`` (gaps between consecutive events inside a
        sequence), ``mean_gap`` (native units, NaN without a gap), ``tie_fraction`` (share of
        gaps equal to 0), ``frac_seqs_with_ties`` (over sequences with at least two events),
        ``max_tie_group`` (largest number of events sharing one time inside a sequence; 1 means
        no ties, 0 no events), ``num_tied_events`` (events with a zero gap to their predecessor)
        and ``near_zero``: one dict per positive threshold with ``threshold_rel``,
        ``threshold_abs`` and ``fraction`` of gaps at or below it.
    """
    from ..data.cards import dataset_card

    card = dataset_card(sequences)
    gap_list = _within_sequence_gaps(sequences)
    gaps = np.concatenate(gap_list) if gap_list else np.zeros(0)
    mean_gap = float(card["mean_gap"])
    max_group = 0
    for s in sequences:
        t = np.asarray(s.time_points, dtype=np.float64)
        if t.size == 0:
            continue
        _, counts = np.unique(t, return_counts=True)
        max_group = max(max_group, int(counts.max()))
    near = []
    for thr in gap_thresholds:
        if thr <= 0:
            continue
        absolute = thr * mean_gap
        frac = float((gaps <= absolute).mean()) if gaps.size and absolute == absolute else _NAN
        near.append({"threshold_rel": float(thr), "threshold_abs": absolute, "fraction": frac})
    return {
        "num_events": int(card["num_events"]),
        "num_gaps": int(gaps.size),
        "mean_gap": mean_gap,
        "tie_fraction": float(card["frac_zero_gaps"]),
        "frac_seqs_with_ties": float(card["frac_seqs_with_ties"]),
        "max_tie_group": max_group,
        "num_tied_events": int((gaps == 0).sum()),
        "near_zero": near,
    }


def _group_summary(mask: np.ndarray, ll: np.ndarray, ll_time: np.ndarray, total: float, total_time: float, n: int):
    """Contribution of the events in ``mask`` to the totals; the censored tail stays in ``total``."""
    k = int(mask.sum())
    s, st = float(ll[mask].sum()), float(ll_time[mask].sum())
    rest = n - k
    return {
        "n": k,
        "fraction": k / n if n else _NAN,
        "ll_sum": s,
        "ll_time_sum": st,
        "share_ll": s / total if total != 0 else _NAN,
        "share_time_ll": st / total_time if total_time != 0 else _NAN,
        "mean_ll": s / k if k else _NAN,
        "mean_ll_rest": float(ll[~mask].mean()) if rest else _NAN,
        "ll_per_event_excluding": (total - s) / rest if rest else _NAN,
    }


def ll_decomposition(
    model,
    sequences: Sequence[MVEventData],
    *,
    gap_thresholds: Sequence[float] = (0.0, 1e-3),
    mean_gap: Optional[float] = None,
    return_per_event: bool = False,
    batch_size: Optional[int] = None,
    device=None,
) -> Dict[str, Any]:
    """Split the log-likelihood of ``model`` on ``sequences`` by the gap to the previous event.

    Every scored event contributes ``log p(t, m | H)`` (native time units): the time part
    ``log p(t | H)`` plus the mark part ``log p(m | t, H)``. The censored tail after the last
    event, ``log S(T | H)``, belongs to the time part. Contributions plus tail equal
    ``model.likelihood`` summed over the sequences. Events are grouped by their gap to the
    previous event of the sequence (the wait from time 0 for the first event of a model with an
    origin): the exact ties (gap 0) and the events whose gap is at most ``threshold`` times the
    dataset's mean gap.

    The diagnostic ``ll_per_event_excluding`` is the log-likelihood per event with the group's
    events removed from numerator and count (the censored tail stays). It is for inspecting how
    much a group inflates the headline number and is not a replacement metric. Shares are the
    group's sum divided by the total (time part: by the total time part), so they are not
    bounded by 1 when the other events contribute with the opposite sign.

    Args:
        model: A fitted intensity- or density-based model with every type predictable and none
            ignored. Generative models have no per-event likelihood and raise
            ``NotImplementedError``.
        sequences: Event sequences in the model's native time units.
        gap_thresholds: Near-zero gap thresholds as multiples of the dataset's mean gap; the
            tie group (gap 0) is always reported as ``tied``.
        mean_gap: Mean gap in native units that the thresholds multiply; ``None`` takes the mean
            over consecutive events inside the sequences.
        return_per_event: Also return the per-event arrays under ``per_event``.
        batch_size: Events per forward pass; ``None`` picks about 10 000 history events.
        device: Device to evaluate on; default the model's.

    Returns:
        Dict with ``n_events`` (scored events), ``total_ll`` (``model.likelihood`` summed),
        ``tail_ll``, ``ll_per_event`` (``total_ll / n_events``, the number ``evaluate_tpp``
        reports as ``ll_per_event``), ``time_ll`` (time part including the tail), ``mark_ll``,
        ``mean_gap``, ``residual`` (largest per-sequence ``|sum of contributions -
        likelihood(T=last event)|``), ``tied`` (group dict for gap 0) and ``near_zero`` (one group
        dict per positive threshold, with ``threshold_rel`` and ``threshold_abs``). A group dict
        holds ``n``, ``fraction``, ``ll_sum``, ``ll_time_sum``, ``share_ll``, ``share_time_ll``,
        ``mean_ll`` (events in the group), ``mean_ll_rest`` (the others) and
        ``ll_per_event_excluding``. With ``return_per_event`` also ``per_event``: arrays
        ``seq_index``, ``event_index``, ``event_type``, ``gap``, ``ll``, ``ll_time``, ``ll_mark``.
    """
    model = unwrap_compiled(model)
    if not isinstance(model, AutoregressiveTPP):
        raise NotImplementedError(
            f"{type(model).__name__} has no per-event likelihood; "
            "ll_decomposition needs an intensity- or density-based model."
        )
    roles = model.token_roles
    if roles.ignored_types or not bool(roles.predictable_mask(model.D).all()):
        raise ValueError("ll_decomposition needs every event type predictable and none ignored.")
    device = resolve_device(model, device)
    sequences = list(sequences)
    strict = uses_strict_history(model)
    items = _build_prediction_items(
        sequences,
        None,
        has_origin=roles.has_origin,
        predictable_mask=torch.ones(model.D, dtype=torch.bool),
        strict_history=strict,
    )
    order = np.lexsort(([it["event_index"] for it in items], [it["seq_index"] for it in items]))
    items = [items[i] for i in order]
    n = len(items)

    ll_joint, ll_time = np.zeros(n), np.zeros(n)
    bs = item_batch_size(items, batch_size)
    with eval_on_device(model, device, no_grad=True):
        for lo, hi, batch, t, m, _ in iter_item_batches(model, items, bs, device):
            joint = model.density_joint(t, batch, log=True).double()  # (B, D)
            ll_joint[lo:hi] = joint.gather(1, m[:, None]).squeeze(1).cpu().numpy()
            ll_time[lo:hi] = torch.logsumexp(joint, dim=1).cpu().numpy()  # = density_time
    ll_mark = ll_joint - ll_time

    gap = np.zeros(n)
    for i, it in enumerate(items):
        idx, tp = it["event_index"], sequences[it["seq_index"]].time_points
        prev = float(tp[idx - 1]) if idx > 0 else 0.0
        gap[i] = float(tp[idx]) - prev

    seq_idx = np.array([it["seq_index"] for it in items], dtype=np.int64)
    nonempty = [i for i, s in enumerate(sequences) if len(s) > 0]
    total_ll = tail = residual = 0.0
    if nonempty:
        per_seq_events = np.bincount(seq_idx, weights=ll_joint, minlength=len(sequences))
        bsz = sequence_batch_size([len(sequences[i]) for i in nonempty])
        for lo in range(0, len(nonempty), bsz):
            ids = nonempty[lo : lo + bsz]
            batch = BatchedMVEventData(mv_events=[sequences[i] for i in ids]).to(device)
            last = torch.stack([sequences[i].time_points[-1] for i in ids]).to(device, batch.time_points.dtype)
            with eval_on_device(model, device, no_grad=True):
                full = model.likelihood(batch).double().cpu().numpy()
                events = model.likelihood(batch, T=last).double().cpu().numpy()
            total_ll += float(full.sum())
            tail += float((full - events).sum())
            residual = max(residual, float(np.abs(per_seq_events[ids] - events).max()))
    time_total = float(ll_time.sum()) + tail
    mark_total = float(ll_mark.sum())

    if mean_gap is None:
        mean_gap = _mean_gap(sequences)
    out: Dict[str, Any] = {
        "n_events": n,
        "total_ll": total_ll,
        "tail_ll": tail,
        "ll_per_event": total_ll / n if n else _NAN,
        "time_ll": time_total,
        "mark_ll": mark_total,
        "mean_gap": float(mean_gap),
        "residual": residual,
        "tied": {"threshold_rel": 0.0, "threshold_abs": 0.0}
        | _group_summary(gap <= 0, ll_joint, ll_time, total_ll, time_total, n),
        "near_zero": [],
    }
    for thr in gap_thresholds:
        if thr <= 0:
            continue
        absolute = thr * mean_gap
        mask = gap <= absolute if absolute == absolute else np.zeros(n, dtype=bool)
        out["near_zero"].append(
            {"threshold_rel": float(thr), "threshold_abs": float(absolute)}
            | _group_summary(mask, ll_joint, ll_time, total_ll, time_total, n)
        )
    if return_per_event:
        out["per_event"] = {
            "seq_index": seq_idx,
            "event_index": np.array([it["event_index"] for it in items], dtype=np.int64),
            "event_type": np.array([int(it["target_type"]) for it in items], dtype=np.int64),
            "gap": gap,
            "ll": ll_joint,
            "ll_time": ll_time,
            "ll_mark": ll_mark,
        }
    return out

"""Dataset cards: one dictionary of summary statistics per event-sequence dataset."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# (key, label) of the columns rendered by ``card_markdown``.
CARD_FIELDS: tuple[tuple[str, str], ...] = (
    ("name", "name"),
    ("D", "D"),
    ("num_sequences", "sequences"),
    ("num_events", "events"),
    ("length_min", "len min"),
    ("length_median", "len median"),
    ("length_mean", "len mean"),
    ("length_p95", "len p95"),
    ("length_max", "len max"),
    ("num_empty", "empty"),
    ("mean_gap", "mean gap"),
    ("median_gap", "median gap"),
    ("median_span", "median span"),
    ("frac_zero_gaps", "tie gaps"),
    ("frac_seqs_with_ties", "seqs with ties"),
    ("top5_type_share", "top-5 type share"),
    ("effective_num_types", "eff. types"),
    ("frac_censored", "censored"),
    ("frac_origin_at_zero", "origin at 0"),
)


def dataset_card(sequences: Sequence, *, D: Optional[int] = None, name: Optional[str] = None) -> dict:
    """Summary statistics of a list of event sequences.

    Args:
        sequences: Objects with 1-D ``time_points`` (native time units, non-decreasing),
            ``event_types`` (integers in ``0 .. D-1``) and optionally ``T_obs`` (end of the
            observation window, native units; ``None`` means the last event time).
        D: Number of event types. Defaults to the largest observed type plus one.
        name: Label stored in the card.

    Returns:
        Dict of plain Python numbers (native time units, computed in float64). Gap statistics
        are over consecutive events inside a sequence. ``frac_zero_gaps`` is the share of gaps
        equal to 0 over all sequences. ``frac_seqs_with_ties`` is over sequences with at least
        two events. ``frac_censored`` (``T_obs`` after the last event) and
        ``frac_origin_at_zero`` (first event at exactly 0) are over non-empty sequences.
        ``top5_type_share`` is the share of the five most frequent types and
        ``effective_num_types`` is ``exp`` of the entropy of the type frequencies.
        Statistics that are undefined (no events or no gaps) are NaN.
    """
    n = len(sequences)
    nan = float("nan")
    lengths = np.fromiter((len(s.time_points) for s in sequences), dtype=np.int64, count=n)
    nonempty = lengths > 0
    ne_seqs = [s for s, k in zip(sequences, nonempty) if k]
    total = int(lengths.sum())

    if total > 0:
        t = np.concatenate([np.asarray(s.time_points, dtype=np.float64) for s in ne_seqs])
        y = np.concatenate([np.asarray(s.event_types, dtype=np.int64) for s in ne_seqs])
    else:
        t = np.zeros(0, dtype=np.float64)
        y = np.zeros(0, dtype=np.int64)
    ne_len = lengths[nonempty]
    ends = np.cumsum(ne_len) - 1
    starts = ends - ne_len + 1

    # Gaps between consecutive events, excluding the boundaries between sequences.
    gaps = np.diff(t) if total > 1 else np.zeros(0)
    if gaps.size:
        keep = np.ones(total - 1, dtype=bool)
        keep[ends[:-1]] = False
        gaps = gaps[keep]
        gap_seq = np.repeat(np.arange(len(ne_len)), np.maximum(ne_len - 1, 0))
    else:
        gap_seq = np.zeros(0, dtype=np.int64)
    zero = gaps == 0
    multi = ne_len >= 2
    if multi.any():
        tied = np.bincount(gap_seq[zero], minlength=len(ne_len)) > 0
        frac_seq_ties = float(tied[multi].mean())
    else:
        frac_seq_ties = nan

    if total > 0:
        first, last = t[starts], t[ends]
        t_obs = np.array(
            [last[i] if getattr(s, "T_obs", None) is None else float(s.T_obs) for i, s in enumerate(ne_seqs)]
        )
        counts = np.bincount(y, minlength=D or 0).astype(np.float64)
        p = counts / counts.sum()
        pos = p[p > 0]
        top5 = float(np.sort(p)[::-1][:5].sum())
        eff = float(np.exp(-(pos * np.log(pos)).sum()))
        span = float(np.median(last - first))
        frac_cens = float((t_obs > last).mean())
        frac_origin = float((first == 0).mean())
        if D is None:
            D = int(y.max()) + 1
    else:
        top5 = eff = span = frac_cens = frac_origin = nan

    return {
        "name": name,
        "D": None if D is None else int(D),
        "num_sequences": n,
        "num_events": total,
        "length_min": int(lengths.min()) if n else 0,
        "length_median": float(np.median(lengths)) if n else nan,
        "length_mean": float(lengths.mean()) if n else nan,
        "length_p95": float(np.percentile(lengths, 95)) if n else nan,
        "length_max": int(lengths.max()) if n else 0,
        "num_empty": int((~nonempty).sum()),
        "mean_gap": float(gaps.mean()) if gaps.size else nan,
        "median_gap": float(np.median(gaps)) if gaps.size else nan,
        "median_span": span,
        "frac_zero_gaps": float(zero.mean()) if gaps.size else nan,
        "frac_seqs_with_ties": frac_seq_ties,
        "top5_type_share": top5,
        "effective_num_types": eff,
        "frac_censored": frac_cens,
        "frac_origin_at_zero": frac_origin,
    }


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if v != v:
        return "nan"
    return f"{v:.4g}"


def card_markdown(cards: list[dict]) -> str:
    """Markdown table with one row per card and one column per card field."""
    head = "| " + " | ".join(label for _, label in CARD_FIELDS) + " |"
    sep = "|" + "|".join("---" for _ in CARD_FIELDS) + "|"
    rows = ["| " + " | ".join(_fmt(c.get(k)) for k, _ in CARD_FIELDS) + " |" for c in cards]
    return "\n".join([head, sep, *rows])

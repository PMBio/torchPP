"""Converting event tables to sequences, splitting them, and storing them as plain tensors.

An event table has one row per event with a sequence id, a time and an event type. The
functions here turn such a table into a list of :class:`~torchpp.utils.event_data.MVEventData`
and back:

* :func:`sequences_from_dataframe` / :func:`sequences_to_dataframe` — pandas tables
  (pandas is imported only when these are called).
* :func:`sequences_from_records` — the same from plain Python rows.
* :func:`split_sequences` — reproducible train/val/test split, optionally grouped by subject.
* :func:`save_sequences` / :func:`load_sequences` — a split as plain tensors, loadable with
  ``torch.load(weights_only=True)``.
"""

from __future__ import annotations

import math
import random
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any, Hashable, Iterable, Mapping, Optional, Sequence, Union

import torch

from torchpp.utils.event_data import MVEventData

_FORMAT = "torchpp.sequences.v1"

# float32 resolves about 7 significant digits; beyond this many units of absolute time the
# spacing between representable values exceeds 1e-2 of a unit.
_FLOAT32_SAFE_ABS_TIME = 1e5


def _check_precision(max_abs_time: float, dtype: torch.dtype) -> None:
    if dtype == torch.float32 and max_abs_time > _FLOAT32_SAFE_ABS_TIME:
        spacing = math.ulp(max_abs_time) * 2**29  # float32 spacing at that magnitude
        warnings.warn(
            f"Event times reach {max_abs_time:.3g} in float32, where neighbouring values are about "
            f"{spacing:.2g} apart. Use time_offset='sequence_start' or dtype=torch.float64.",
            UserWarning,
            stacklevel=3,
        )


def _cell_t_obs(value) -> Optional[float]:
    """A T_obs table cell as a float; an empty cell (``None`` or NaN) means the last event."""
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def _resolve_t_obs(t_obs, seq_id, frame_t_obs: Optional[float]) -> Optional[float]:
    if t_obs is None:
        return None
    if isinstance(t_obs, Mapping):
        value = t_obs[seq_id]  # presence checked by _check_t_obs_mapping
        return None if value is None else float(value)
    return frame_t_obs  # a column name: the per-sequence value was read from the table


def _check_t_obs_mapping(t_obs, seq_ids: Iterable[Hashable]) -> None:
    """A ``{seq_id: T_obs}`` mapping must name every sequence (``None`` = the last event)."""
    if not isinstance(t_obs, Mapping):
        return
    missing = [sid for sid in seq_ids if sid not in t_obs]
    if missing:
        shown = ", ".join(repr(m) for m in missing[:5]) + (", ..." if len(missing) > 5 else "")
        raise ValueError(f"t_obs has no entry for {len(missing)} sequence(s): {shown}.")


def _build_sequences(
    groups: Iterable[tuple[Hashable, Sequence[float], Sequence[Hashable], Optional[float]]],
    *,
    types: Optional[Sequence[Hashable]],
    time_offset: Optional[str],
    dtype: torch.dtype,
) -> tuple[list[MVEventData], list[Hashable]]:
    groups = list(groups)
    if types is None:
        seen = sorted({t for _, _, ts, _ in groups for t in ts}, key=lambda x: (str(type(x)), x))
        vocab = list(seen)
    else:
        vocab = list(types)
    index = {t: i for i, t in enumerate(vocab)}
    if time_offset not in (None, "sequence_start"):
        raise ValueError(f"time_offset must be None or 'sequence_start', got {time_offset!r}.")

    sequences, max_abs, n_negative = [], 0.0, 0
    for seq_id, times, raw_types, t_obs in groups:
        unknown = sorted({t for t in raw_types if t not in index}, key=str)
        if unknown:
            raise ValueError(f"Sequence {seq_id!r} has event types {unknown} that are not in `types`.")
        order = sorted(range(len(times)), key=lambda k: times[k])  # stable: ties keep row order
        t = [float(times[k]) for k in order]
        start = t[0] if (time_offset == "sequence_start" and t) else 0.0
        t = [x - start for x in t]
        T = None if t_obs is None else float(t_obs) - start
        if T is not None and not math.isfinite(T):
            raise ValueError(f"Sequence {seq_id!r} has a non-finite T_obs ({t_obs}).")
        if T is not None and t and T < t[-1]:
            raise ValueError(f"Sequence {seq_id!r} has T_obs={t_obs} before its last event ({t[-1] + start}).")
        if t:
            max_abs = max(max_abs, abs(t[0]), abs(t[-1]))
            n_negative += t[0] < 0
        seq = MVEventData(
            torch.tensor(t, dtype=dtype),
            torch.tensor([index[raw_types[k]] for k in order], dtype=torch.long),
            T_obs=T,
        )
        seq.seq_id = seq_id
        sequences.append(seq)
    if n_negative:
        warnings.warn(
            f"{n_negative} sequence(s) have events before time 0; models treat 0 as the start of "
            "observation. Use time_offset='sequence_start' or shift the times.",
            UserWarning,
            stacklevel=3,
        )
    _check_precision(max_abs, dtype)
    return sequences, vocab


def sequences_from_records(
    rows: Iterable[Mapping[str, Any]],
    *,
    sequence: str = "seq_id",
    time: str = "time",
    type: str = "type",
    t_obs: Union[None, str, Mapping[Hashable, float]] = None,
    types: Optional[Sequence[Hashable]] = None,
    time_offset: Optional[str] = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[list[MVEventData], list[Hashable]]:
    """Build sequences from plain rows (dicts with a sequence id, a time and a type).

    Args:
        rows: One mapping per event.
        sequence: Key of the sequence id.
        time: Key of the event time.
        type: Key of the event type.
        t_obs: End of observation per sequence: ``None`` (the last event), a key of the rows
            (the value is read from the sequence's rows; all must agree; an empty cell means the
            last event), or a mapping
            ``{seq_id: T_obs}``.
        types: Vocabulary in index order. Default: the sorted distinct types, so a type that
            occurs in no sequence is absent and later types shift down; pass ``types=range(D)``
            for integer codes that are already indices.
        time_offset: ``"sequence_start"`` shifts each sequence so its first event is at 0
            (also shifts ``T_obs``). ``None`` keeps the times.
        dtype: Dtype of the times.

    Returns:
        ``(sequences, vocabulary)``; event type ``k`` of a sequence is ``vocabulary[k]``. Each
        sequence carries its id as ``seq.seq_id``. Sequences are ordered by first appearance.
    """
    grouped: "OrderedDict[Hashable, list]" = OrderedDict()
    tobs_col: dict = {}
    for row in rows:
        sid = row[sequence]
        grouped.setdefault(sid, [[], []])
        grouped[sid][0].append(row[time])
        grouped[sid][1].append(row[type])
        if isinstance(t_obs, str):
            value = _cell_t_obs(row[t_obs])
            if tobs_col.setdefault(sid, value) != value:
                raise ValueError(f"Sequence {sid!r} has more than one value in column {t_obs!r}.")
    _check_t_obs_mapping(t_obs, grouped)
    groups = (
        (sid, ts, ks, tobs_col.get(sid) if isinstance(t_obs, str) else _resolve_t_obs(t_obs, sid, None))
        for sid, (ts, ks) in grouped.items()
    )
    return _build_sequences(groups, types=types, time_offset=time_offset, dtype=dtype)


def sequences_from_dataframe(
    df,
    *,
    sequence: str = "seq_id",
    time: str = "time",
    type: str = "type",
    t_obs: Union[None, str, Mapping[Hashable, float]] = None,
    types: Optional[Sequence[Hashable]] = None,
    time_offset: Optional[str] = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[list[MVEventData], list[Hashable]]:
    """Build sequences from a pandas DataFrame with one row per event.

    Same arguments and result as :func:`sequences_from_records`; ``sequence``, ``time``,
    ``type`` (and ``t_obs`` when it is a string) are column names.
    """
    try:
        import pandas  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("sequences_from_dataframe needs pandas: pip install pandas") from exc
    for col in [sequence, time, type] + ([t_obs] if isinstance(t_obs, str) else []):
        if col not in df.columns:
            raise KeyError(f"Column {col!r} not found; columns are {list(df.columns)}.")
    _check_t_obs_mapping(t_obs, df[sequence].unique().tolist())
    groups = []
    for sid, g in df.groupby(sequence, sort=False):
        frame_t_obs = None
        if isinstance(t_obs, str):
            values = g[t_obs].unique()
            if len(values) != 1:
                raise ValueError(f"Sequence {sid!r} has more than one value in column {t_obs!r}.")
            frame_t_obs = _cell_t_obs(values[0])
        groups.append((sid, g[time].tolist(), g[type].tolist(), _resolve_t_obs(t_obs, sid, frame_t_obs)))
    return _build_sequences(groups, types=types, time_offset=time_offset, dtype=dtype)


def sequences_to_dataframe(
    sequences: Sequence[MVEventData],
    types: Optional[Sequence[Hashable]] = None,
    *,
    sequence: str = "seq_id",
    time: str = "time",
    type: str = "type",
    t_obs: Optional[str] = "T_obs",
):
    """Inverse of :func:`sequences_from_dataframe`: one row per event.

    Event type ``k`` becomes ``types[k]`` when a vocabulary is given. The sequence id is
    ``seq.seq_id`` when present, else the position in the list. ``t_obs=None`` drops the
    observation-end column.
    """
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("sequences_to_dataframe needs pandas: pip install pandas") from exc
    rows = []
    for i, seq in enumerate(sequences):
        sid = getattr(seq, "seq_id", i)
        for tt, kk in zip(seq.time_points.tolist(), seq.event_types.tolist()):
            row = {sequence: sid, time: tt, type: types[kk] if types is not None else kk}
            if t_obs is not None:
                row[t_obs] = seq.T_obs
            rows.append(row)
    columns = [sequence, time, type] + ([t_obs] if t_obs is not None else [])
    return pd.DataFrame(rows, columns=columns)


def split_sequences(
    sequences: Sequence[MVEventData],
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
    *,
    seed: int = 0,
    group_by: Optional[Union[Sequence[Hashable], Mapping[Hashable, Hashable]]] = None,
) -> tuple[list[MVEventData], ...]:
    """Split sequences into parts of the given fractions, reproducibly.

    Args:
        sequences: The sequences.
        fractions: Fractions of the parts; normalised to sum to 1.
        seed: Seed of the shuffle.
        group_by: Keep groups (e.g. subjects with several sequences) together: a list with one
            group key per sequence, or a mapping ``{seq_id: group}`` applied to ``seq.seq_id``.
            Fractions then apply to groups, not sequences.

    Returns:
        A tuple with one list per fraction, in order, e.g. ``train, val, test = split_sequences(...)``.

    Raises:
        ValueError: If a part with a non-zero fraction would be empty.
    """
    if not fractions or any(f < 0 for f in fractions) or sum(fractions) <= 0:
        raise ValueError(f"fractions must be non-negative and not all zero, got {fractions}.")
    if group_by is None:
        keys = list(range(len(sequences)))
    elif isinstance(group_by, Mapping):
        keys = [group_by[getattr(s, "seq_id")] for s in sequences]
    else:
        keys = list(group_by)
        if len(keys) != len(sequences):
            raise ValueError(f"group_by has {len(keys)} entries for {len(sequences)} sequences.")
    groups: "OrderedDict[Hashable, list[int]]" = OrderedDict()
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    order = list(groups)
    random.Random(seed).shuffle(order)
    total = float(sum(fractions))
    bounds, acc = [], 0.0
    for f in fractions:
        acc += f / total
        bounds.append(round(acc * len(order)))
    bounds[-1] = len(order)
    parts, start = [], 0
    for end in bounds:
        parts.append([sequences[i] for g in order[start:end] for i in groups[g]])
        start = end
    empty = [i for i, (f, part) in enumerate(zip(fractions, parts)) if f > 0 and not part]
    if empty:
        unit = "groups" if group_by is not None else "sequences"
        raise ValueError(
            f"Part(s) {empty} of fractions {tuple(fractions)} would be empty with {len(order)} {unit}; "
            "use more data or larger fractions."
        )
    return tuple(parts)


def save_sequences(path: Union[str, Path], sequences: Sequence[MVEventData]) -> None:
    """Store sequences as plain tensors (no pickled classes).

    Saved: times, types, ``T_obs``, sequence ids (str/int) and static covariates when every
    sequence has the same covariate names. Load with :func:`load_sequences`.
    """
    lengths = torch.tensor([len(s.time_points) for s in sequences], dtype=torch.long)
    times = torch.cat([s.time_points for s in sequences]) if sequences else torch.zeros(0, dtype=torch.float64)
    types = torch.cat([s.event_types.long() for s in sequences]) if sequences else torch.zeros(0, dtype=torch.long)
    t_obs = torch.tensor(
        [float("nan") if s.T_obs is None else float(s.T_obs) for s in sequences], dtype=torch.float64
    )
    ids = [getattr(s, "seq_id", None) for s in sequences]
    payload: dict[str, Any] = {
        "format": _FORMAT,
        "lengths": lengths,
        "times": times.cpu(),
        "types": types.cpu(),
        "T_obs": t_obs,
    }
    if all(isinstance(i, (int, str)) for i in ids) and ids:
        payload["seq_ids"] = list(ids)
    covs = [getattr(s, "covariates", None) for s in sequences]
    if sequences and all(c is not None for c in covs) and len({tuple(sorted(c)) for c in covs}) == 1:
        payload["covariates"] = {k: torch.stack([c[k].cpu() for c in covs]) for k in covs[0]}
    torch.save(payload, Path(path))


def load_sequences(path: Union[str, Path]) -> list[MVEventData]:
    """Load sequences written by :func:`save_sequences` (``torch.load(weights_only=True)``)."""
    payload = torch.load(Path(path), weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != _FORMAT:
        raise ValueError(f"{path} is not a file written by torchpp.data.save_sequences.")
    sequences, start = [], 0
    ids = payload.get("seq_ids")
    covs = payload.get("covariates")
    for i, n in enumerate(payload["lengths"].tolist()):
        t_obs = float(payload["T_obs"][i])
        seq = MVEventData(
            payload["times"][start : start + n].clone(),
            payload["types"][start : start + n].clone(),
            T_obs=None if math.isnan(t_obs) else t_obs,
            covariates=None if covs is None else {k: v[i].clone() for k, v in covs.items()},
        )
        if ids is not None:
            seq.seq_id = ids[i]
        sequences.append(seq)
        start += n
    return sequences

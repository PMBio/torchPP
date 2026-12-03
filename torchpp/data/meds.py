"""Reader for MEDS (Medical Event Data Standard) datasets and the ``meds`` dataset type.

A MEDS dataset is a directory with ``data/**/*.parquet`` shards (columns ``subject_id``,
``time``, ``code``, optional ``numeric_value``) and ``metadata/subject_splits.parquet``
(``subject_id``, ``split`` in ``train`` / ``tuning`` / ``held_out``). Rows with a null
``time`` are static (demographics, ...); all others are events.

Reading needs ``pyarrow`` (an optional dependency); ``pandas`` is not used.
"""

from __future__ import annotations

import dataclasses
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Optional, Sequence, Union

import numpy as np
import torch

from torchpp.data.base_dataset import TPPDataset
from torchpp.data.registry import register_dataset
from torchpp.utils.event_data import MVEventData, TokenRoles

_log = logging.getLogger(__name__)

_SECONDS = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0, "days": 86400.0, "years": 365.25 * 86400.0}
_SPLIT_ALIASES = {"train": "train", "tuning": "tuning", "val": "tuning", "held_out": "held_out", "test": "held_out"}
_DATASET_SPLITS = {"train": "train", "val": "tuning", "test": "held_out"}
_US_PER_SECOND = 1_000_000


def _require_pyarrow():
    try:
        import pyarrow  # noqa: F401
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Reading MEDS datasets needs pyarrow: pip install pyarrow") from exc
    return pq, pc


@dataclass(frozen=True)
class MedsVocabulary:
    """Code vocabulary of a MEDS read.

    Attributes:
        codes: Event codes in index order; event type ``k`` is ``codes[k]``.
        static_codes: Codes of the static rows that form the covariate vector, in order.
        static_numeric: Static codes whose train rows carry a ``numeric_value``; their covariate
            entry is that value (NaN when absent), the others are 1 / 0 presence.
        counts: Number of events per event code in the split the vocabulary was built from.
        unknown_events: Timed events dropped in the read that returned this object because
            their code is not in ``codes`` (codes removed by the train-side filters count too).
        unknown_codes: The distinct codes among those events, sorted.
        empty_subjects: Subjects without any kept timed event in that read.
    """

    codes: list[str]
    static_codes: list[str] = field(default_factory=list)
    static_numeric: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    unknown_events: int = 0
    unknown_codes: list[str] = field(default_factory=list)
    empty_subjects: int = 0

    def __len__(self) -> int:
        return len(self.codes)

    def index(self) -> dict[str, int]:
        """Map from code to event type."""
        return {c: i for i, c in enumerate(self.codes)}


def _shard_files(root: Path) -> list[Path]:
    data = root / "data"
    if not data.is_dir():
        raise FileNotFoundError(f"MEDS data directory not found: {data}")
    files = sorted(data.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet shards under {data}")
    return files


def _read_splits(root: Path) -> Optional[dict[int, str]]:
    path = root / "metadata" / "subject_splits.parquet"
    if not path.exists():
        return None
    pq, _ = _require_pyarrow()
    table = pq.read_table(path, columns=["subject_id", "split"])
    splits = dict(zip(table["subject_id"].to_pylist(), table["split"].to_pylist()))
    extra = set(splits.values()) - {"train", "tuning", "held_out"}
    if extra:
        _log.warning("subject_splits has split(s) %s that the meds reader ignores.", sorted(extra))
    return splits


def _subject_ids(files: list[Path]) -> np.ndarray:
    """Sorted distinct subject ids of all shards (reads only that column)."""
    import pyarrow as pa

    pq, pc = _require_pyarrow()
    ids = [pc.unique(pq.read_table(f, columns=["subject_id"])["subject_id"].cast(pa.int64())) for f in files]
    return np.unique(np.concatenate([i.to_numpy(zero_copy_only=False) for i in ids])) if ids else np.zeros(0, np.int64)


def _split_subjects(splits: dict[int, str], split: str, max_subjects: Optional[int]) -> np.ndarray:
    ids = np.array(sorted(s for s, name in splits.items() if name == split), dtype=np.int64)
    return ids if max_subjects is None else ids[:max_subjects]


def _read_rows(files: list[Path], subjects: Optional[np.ndarray]) -> tuple[dict[str, np.ndarray], list[str]]:
    """Rows of the shards (projected to the needed columns) for ``subjects`` (``None`` = all).

    Returns arrays ``subject`` (int64), ``time`` (int64 microseconds, 0 where null),
    ``has_time`` (bool), ``code`` (int32 index into the returned code table, -1 where null) and
    ``value`` (float64, NaN where null), in shard order then row order, and the code table. The
    code column is dictionary-encoded per shard, so strings are materialised once per distinct code.
    """
    import pyarrow as pa

    pq, pc = _require_pyarrow()
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("subject", "time", "has_time", "code", "value")}
    names: list[str] = []
    name_id: dict[str, int] = {}
    allowed = None if subjects is None else pa.array(subjects, type=pa.int64())
    for path in files:
        schema_names = pq.ParquetFile(path).schema_arrow.names
        missing = {"subject_id", "time", "code"} - set(schema_names)
        if missing:
            raise ValueError(f"MEDS shard {path} lacks column(s) {sorted(missing)}.")
        cols = ["subject_id", "time", "code"] + (["numeric_value"] if "numeric_value" in schema_names else [])
        table = pq.read_table(path, columns=cols)
        table = table.set_column(0, "subject_id", table["subject_id"].cast(pa.int64()))
        if allowed is not None:
            table = table.filter(pc.is_in(table["subject_id"], value_set=allowed))
        if table.num_rows == 0:
            continue
        time = table["time"]
        if pa.types.is_null(time.type):
            has_time = np.zeros(table.num_rows, dtype=bool)
            tus = np.zeros(table.num_rows, dtype=np.int64)
        else:
            time = time.cast(pa.timestamp("us"), safe=False)
            has_time = pc.is_valid(time).to_numpy(zero_copy_only=False)
            tus = pc.fill_null(time.cast(pa.int64()), 0).to_numpy(zero_copy_only=False)
        if "numeric_value" in schema_names:
            value = pc.fill_null(table["numeric_value"].cast(pa.float64()), float("nan"))
            value = value.to_numpy(zero_copy_only=False)
        else:
            value = np.full(table.num_rows, np.nan)
        col = table["code"]
        if not pa.types.is_dictionary(col.type):
            col = col.cast(pa.string()).dictionary_encode()
        col = col.unify_dictionaries().combine_chunks()
        local_names = col.dictionary.to_pylist()
        lut = np.empty(len(local_names), dtype=np.int32)
        for i, n in enumerate(local_names):
            if n not in name_id:
                name_id[n] = len(names)
                names.append(n)
            lut[i] = name_id[n]
        local = pc.fill_null(col.indices, -1).to_numpy(zero_copy_only=False).astype(np.int64)
        gcode = np.where(local >= 0, lut[np.maximum(local, 0)] if len(lut) else 0, -1).astype(np.int32)
        parts["subject"].append(table["subject_id"].to_numpy(zero_copy_only=False))
        parts["time"].append(tus)
        parts["has_time"].append(has_time)
        parts["code"].append(gcode)
        parts["value"].append(value)
    if not parts["subject"]:
        return {
            "subject": np.zeros(0, np.int64), "time": np.zeros(0, np.int64), "has_time": np.zeros(0, bool),
            "code": np.zeros(0, np.int32), "value": np.zeros(0),
        }, names
    return {k: np.concatenate(v) for k, v in parts.items()}, names


def _count_codes(code: np.ndarray, names: list[str]) -> dict[str, int]:
    """Occurrences per code name among the (non-negative) code ids ``code``."""
    code = code[code >= 0]
    if len(code) == 0:
        return {}
    counts = np.bincount(code, minlength=len(names))
    return {names[i]: int(counts[i]) for i in np.flatnonzero(counts)}


def _select_codes(
    counts: dict[str, int], *, codes: Optional[Sequence[str]], min_code_count: Optional[int], top_k_codes: Optional[int]
) -> list[str]:
    """Event vocabulary from train counts: restrict to ``codes``, apply ``min_code_count`` then ``top_k_codes``."""
    chosen = dict(counts)
    if codes is not None:
        allowed = set(codes)
        chosen = {c: n for c, n in chosen.items() if c in allowed}
    if min_code_count is not None:
        chosen = {c: n for c, n in chosen.items() if n >= min_code_count}
    if top_k_codes is not None:
        ranked = sorted(chosen, key=lambda c: (-chosen[c], c))
        chosen = {c: chosen[c] for c in ranked[:top_k_codes]}
    return sorted(chosen)


def read_meds(
    root: Union[str, Path],
    *,
    split: Optional[str] = None,
    codes: Optional[Sequence[str]] = None,
    min_code_count: Optional[int] = None,
    top_k_codes: Optional[int] = None,
    vocabulary: Union[None, MedsVocabulary, Sequence[str]] = None,
    time_unit: str = "days",
    static_codes: str = "covariates",
    time_offset: Optional[str] = "first_event",
    max_subjects: Optional[int] = None,
    keep_empty: bool = False,
    _preloaded: Optional[tuple[dict[str, np.ndarray], list[str]]] = None,
) -> tuple[list[MVEventData], MedsVocabulary]:
    """Read a MEDS dataset into one :class:`MVEventData` per subject.

    Args:
        root: MEDS directory (``data/``, ``metadata/``).
        split: ``"train"``, ``"tuning"`` or ``"held_out"`` (aliases ``"val"``, ``"test"``), read
            from ``metadata/subject_splits.parquet``; ``None`` reads every subject.
        codes: Restrict the event vocabulary to these codes (applied to the train counts).
        min_code_count: Keep event codes with at least this many train events.
        top_k_codes: Keep the ``k`` most frequent remaining event codes (ties by code).
        vocabulary: A :class:`MedsVocabulary` (or a list of event codes) to reuse. Required
            for ``tuning`` / ``held_out`` so that their codes never define the vocabulary.
            Codes outside it are dropped and counted in the result's ``unknown_*`` fields.
            Without it, the vocabulary is built from the train subjects only (all subjects
            when the dataset has no split file and ``split`` is ``None``); event codes sorted
            alphabetically give the event types.
        time_unit: ``"seconds"``, ``"minutes"``, ``"hours"``, ``"days"`` (default) or ``"years"``
            (365.25 days); the unit of the returned times.
        static_codes: ``"covariates"`` turns rows with a null ``time`` into the covariate
            ``seq.covariates["static"]``, a float32 vector over ``vocabulary.static_codes``. A code
            in ``vocabulary.static_numeric`` (its train rows carry ``numeric_value``) gets the last
            non-null value of the subject, NaN when there is none (use ``missing: zero`` in the
            covariate encoder); other codes get ``1.0`` when present, else ``0.0``. The static
            codes are the train static codes with at least ``min_code_count`` rows (``codes`` and
            ``top_k_codes`` do not apply). ``"drop"`` ignores static rows.
        time_offset: ``"first_event"`` (default) puts each subject's first timed event, before
            any vocabulary filtering, at time 0. ``None`` keeps absolute time since the Unix epoch in ``time_unit``; exact in float64, but a cast to float32 rounds to a few
            minutes (a warning says so).
        max_subjects: Read only the ``max_subjects`` smallest subject ids of the requested split.
        keep_empty: Keep subjects without a kept timed event (after the vocabulary filter) as empty
            sequences with their ``T_obs``; by default they are dropped and counted in
            ``empty_subjects``.

    Memory: the rows of the requested subjects are held as numpy arrays (about 30 bytes per row,
    all codes included, plus sorting indices), so budget roughly 50 bytes per row of the split;
    a ``split=None`` read holds every subject. ``numeric_value`` of timed rows is ignored: only the
    code becomes the event type (bin values into codes upstream if needed).

    Returns:
        ``(sequences, vocabulary)``. Sequences are ordered by ``subject_id`` and carry
        ``seq.seq_id = subject_id``; times are float64 in ``time_unit``, non-decreasing,
        simultaneous events keep their row order; event type ``k`` is ``vocabulary.codes[k]``.
        ``T_obs`` is the time of the subject's last timed event of any code, before the vocabulary
        filter (also for empty sequences). MEDS has no end-of-observation marker, so the assumption
        is that follow-up ends at the last record: time after it is treated as unobserved.
    """
    if time_unit not in _SECONDS:
        raise ValueError(f"time_unit must be one of {sorted(_SECONDS)}, got {time_unit!r}.")
    if static_codes not in ("covariates", "drop"):
        raise ValueError(f"static_codes must be 'covariates' or 'drop', got {static_codes!r}.")
    if time_offset not in ("first_event", None):
        raise ValueError(f"time_offset must be 'first_event' or None, got {time_offset!r}.")
    if split is not None and split not in _SPLIT_ALIASES:
        raise ValueError(f"split must be one of {sorted(_SPLIT_ALIASES)} or None, got {split!r}.")
    split = _SPLIT_ALIASES.get(split)
    if split in ("tuning", "held_out") and vocabulary is None:
        raise ValueError(
            f"split={split!r} needs vocabulary=: build it from the train split (read_meds(root, split='train')) "
            "so that tuning / held-out codes never define the vocabulary."
        )
    if time_offset is None:
        warnings.warn(
            "time_offset=None gives absolute times since 1970 in time_unit; they are exact in float64, but a cast "
            "to float32 rounds them to about 2-3 minutes (1.7e9 s, 2e4 days).",
            UserWarning,
            stacklevel=2,
        )

    _require_pyarrow()
    root = Path(root)
    files = _shard_files(root)
    splits = _read_splits(root)
    if split is not None and splits is None:
        raise FileNotFoundError(f"split={split!r} needs {root / 'metadata' / 'subject_splits.parquet'}.")
    if isinstance(vocabulary, (list, tuple)):
        vocabulary = MedsVocabulary(codes=[str(c) for c in vocabulary])

    wanted: Optional[np.ndarray] = None
    if splits is not None and split is not None:
        wanted = _split_subjects(splits, split, max_subjects)
    elif max_subjects is not None:
        wanted = _subject_ids(files)[:max_subjects]
    if _preloaded is None:
        rows, names = _read_rows(files, wanted)
    else:
        rows, names = _preloaded
        if wanted is not None:
            rows = {k: v[np.isin(rows["subject"], wanted)] for k, v in rows.items()}

    subj, has_t, code = rows["subject"], rows["has_time"], rows["code"]
    valid_code = code >= 0
    event = has_t & valid_code
    static = ~has_t & valid_code

    if splits is not None and split is None:
        n_unlabelled = len(set(np.unique(subj).tolist()) - set(splits))
        if n_unlabelled:
            _log.warning("%d subject(s) are absent from subject_splits.parquet; they are never train.", n_unlabelled)

    if vocabulary is None:
        if splits is not None:
            train_ids = np.array([s for s, name in splits.items() if name == "train"], dtype=np.int64)
            in_train = np.isin(subj, train_ids)
        else:
            if split is None:
                warnings.warn(
                    "No metadata/subject_splits.parquet: the vocabulary is built from all subjects.",
                    UserWarning,
                    stacklevel=2,
                )
            in_train = np.ones(len(subj), dtype=bool)
        counts = _count_codes(code[event & in_train], names)
        selected = _select_codes(counts, codes=codes, min_code_count=min_code_count, top_k_codes=top_k_codes)
        static_counts = _count_codes(code[static & in_train], names)
        static_selected = sorted(c for c, n in static_counts.items() if n >= (min_code_count or 0))
        numeric_ids = np.unique(code[static & in_train & ~np.isnan(rows["value"])])
        numeric = sorted({names[i] for i in numeric_ids} & set(static_selected))
        vocabulary = MedsVocabulary(
            codes=selected, static_codes=static_selected, static_numeric=numeric, counts={c: counts[c] for c in selected},
        )
    code_index = vocabulary.index()
    static_index = {c: i for i, c in enumerate(vocabulary.static_codes)}
    numeric_static = set(vocabulary.static_numeric)
    event_lut = np.array([code_index.get(n, -1) for n in names], dtype=np.int64)
    static_lut = np.array([static_index.get(n, -1) for n in names], dtype=np.int64)

    # Events: stable sort by (subject, time) so ties keep row order.
    ev_pos = np.flatnonzero(event)
    order = ev_pos[np.lexsort((rows["time"][ev_pos], subj[ev_pos]))]
    ev_subj, ev_time, ev_code = subj[order], rows["time"][order], code[order]
    first_time: dict[int, int] = {}
    last_time: dict[int, int] = {}
    if len(order):
        ids, first_idx = np.unique(ev_subj, return_index=True)
        last_idx = np.r_[first_idx[1:], len(ev_subj)] - 1
        first_time = {int(i): int(ev_time[j]) for i, j in zip(ids, first_idx)}
        last_time = {int(i): int(ev_time[j]) for i, j in zip(ids, last_idx)}

    mapped = event_lut[ev_code]
    known = mapped >= 0
    unknown_codes = sorted({names[i] for i in np.unique(ev_code[~known])})
    ev_subj, ev_time, mapped = ev_subj[known], ev_time[known], mapped[known]

    per_subject: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if len(ev_subj):
        ids, starts, lens = np.unique(ev_subj, return_index=True, return_counts=True)
        for sid, a, n in zip(ids.tolist(), starts.tolist(), lens.tolist()):
            per_subject[sid] = (ev_time[a:a + n], mapped[a:a + n])

    def blank_static() -> np.ndarray:
        vec = np.zeros(len(static_index), dtype=np.float32)
        for c in numeric_static:
            vec[static_index[c]] = np.nan
        return vec

    statics: dict[int, np.ndarray] = {}
    if static_codes == "covariates" and static_index:
        pos_all = np.flatnonzero(static)
        pos_all = pos_all[static_lut[code[pos_all]] >= 0]
        for pos in pos_all:  # static rows are few; row order, so the last non-null value wins
            j = int(static_lut[code[pos]])
            vec = statics.get(int(subj[pos]))
            if vec is None:
                vec = statics[int(subj[pos])] = blank_static()
            val = rows["value"][pos]
            if names[code[pos]] in numeric_static:
                if not np.isnan(val):
                    vec[j] = val
            else:
                vec[j] = 1.0

    scale = _SECONDS[time_unit] * _US_PER_SECOND
    all_ids = np.unique(subj).tolist()
    sequences: list[MVEventData] = []
    n_empty = 0
    for sid in all_ids:
        if sid not in per_subject:
            n_empty += 1
            if not keep_empty:
                continue
            times_us, types = np.zeros(0, np.int64), np.zeros(0, np.int64)
        else:
            times_us, types = per_subject[sid]
        if time_offset == "first_event" and sid in first_time:
            times_us = times_us - first_time[sid]
        cov = None
        if static_codes == "covariates" and static_index:
            cov = {"static": torch.from_numpy(statics[sid] if sid in statics else blank_static())}
        times = torch.from_numpy(times_us.astype(np.float64) / scale)
        t_end = None
        if sid in last_time:
            t_end = (last_time[sid] - (first_time[sid] if time_offset == "first_event" else 0)) / scale
        seq = MVEventData(times, torch.from_numpy(types.astype(np.int64)), covariates=cov, T_obs=t_end)
        seq.seq_id = int(sid)
        sequences.append(seq)

    out = dataclasses.replace(
        vocabulary,
        unknown_events=int((~known).sum()),
        unknown_codes=unknown_codes,
        empty_subjects=n_empty,
    )
    if out.unknown_events:
        _log.info("MEDS read dropped %d event(s) with %d code(s) outside the vocabulary.", out.unknown_events, len(unknown_codes))
    return sequences, out


# Parsed splits per (root, settings), so the three splits read the shards once each.
_CACHE: dict[tuple, dict[str, tuple[list[MVEventData], MedsVocabulary]]] = {}


@register_dataset("meds")
class MedsDataset(TPPDataset):
    """One split of a MEDS dataset (``train``, ``val`` = ``tuning``, ``test`` = ``held_out``).

    The event vocabulary comes from the train subjects only and is reused for ``val`` and
    ``test``. Config keys (``dataset.*``):

    * ``root`` — MEDS directory, relative to ``$TORCHPPDATA`` or absolute (required).
    * ``codes``, ``min_code_count``, ``top_k_codes`` — vocabulary selection, see :func:`read_meds`.
    * ``time_unit`` — ``days`` (default), ``seconds``, ``minutes``, ``hours``, ``years``.
    * ``static_codes`` — ``covariates`` (default) or ``drop``.
    * ``time_offset`` — ``first_event`` (default) or ``null`` (absolute time since 1970).
    * ``keep_empty`` — keep subjects without a kept timed event (default ``false``).
    * ``max_subjects`` — read only the first subjects of each split (debugging).

    ``vocabulary`` is the :class:`MedsVocabulary`; ``num_event_types`` its size.
    """

    cfg_keys: ClassVar[frozenset] = frozenset({
        "root", "codes", "min_code_count", "top_k_codes", "time_unit", "static_codes", "max_subjects",
        "time_offset", "keep_empty",
    })

    def __init__(self, sequences: list[MVEventData], vocabulary: MedsVocabulary):
        self.sequences = sequences
        self.vocabulary = vocabulary
        self.token_roles = TokenRoles(has_origin=False)

    @property
    def num_event_types(self) -> int:
        return len(self.vocabulary.codes)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> MVEventData:
        return self.sequences[idx]

    @classmethod
    def load(cls, cfg: dict, root: Path, split: str) -> "MedsDataset":
        if "root" not in cfg:
            raise ValueError("dataset.root is required for dataset_type=meds.")
        if split not in _DATASET_SPLITS:
            raise ValueError(f"split must be one of {tuple(_DATASET_SPLITS)}, got {split!r}.")
        path = Path(cfg["root"])
        if not path.is_absolute():
            path = Path(root) / path
        if not path.is_dir():
            raise FileNotFoundError(f"MEDS directory not found: {path}")
        stamp = max(
            (p.stat().st_mtime_ns for p in [*path.glob("data/**/*.parquet"), *path.glob("metadata/*.parquet")]),
            default=0,
        )  # an empty directory reaches the file errors of the reader below
        key = (str(path), stamp, repr(sorted((k, v if not isinstance(v, list) else tuple(v)) for k, v in cfg.items())))
        if key not in _CACHE:
            _CACHE.clear()  # one dataset at a time keeps the memory bounded
            _CACHE[key] = _read_all(path, cfg)
        seqs, vocab = _CACHE[key][split]
        return cls(seqs, vocab)


def _read_all(path: Path, cfg: dict[str, Any]) -> dict[str, tuple[list[MVEventData], MedsVocabulary]]:
    common = dict(
        time_unit=cfg.get("time_unit", "days"),
        static_codes=cfg.get("static_codes", "covariates"),
        max_subjects=cfg.get("max_subjects"),
        time_offset=cfg.get("time_offset", "first_event"),
        keep_empty=bool(cfg.get("keep_empty", False)),
    )
    splits = _read_splits(path)
    if splits is None:
        raise FileNotFoundError(f"dataset_type=meds needs {path / 'metadata' / 'subject_splits.parquet'}.")
    wanted = np.concatenate([_split_subjects(splits, n, cfg.get("max_subjects")) for n in _DATASET_SPLITS.values()])
    preloaded = _read_rows(_shard_files(path), wanted)  # every shard is read once for the three splits
    train, vocab = read_meds(
        path, split="train", codes=cfg.get("codes"), min_code_count=cfg.get("min_code_count"),
        top_k_codes=cfg.get("top_k_codes"), _preloaded=preloaded, **common,
    )
    out = {"train": (train, vocab)}
    for name in ("val", "test"):
        out[name] = read_meds(path, split=_DATASET_SPLITS[name], vocabulary=vocab, _preloaded=preloaded, **common)
    return out


def clear_meds_cache() -> None:
    """Release the sequences the ``meds`` dataset type keeps between its three splits."""
    _CACHE.clear()

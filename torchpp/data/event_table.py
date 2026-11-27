"""A dataset read from an event table (CSV or Parquet, one row per event)."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, ClassVar

import torch

from torchpp.data.base_dataset import TPPDataset
from torchpp.data.io import sequences_from_dataframe, split_sequences
from torchpp.training.dataset_registry import register_dataset
from torchpp.utils.event_data import MVEventData, TokenRoles

_SPLITS = ("train", "val", "test")
_DTYPES = {"float32": torch.float32, "float64": torch.float64}

# Parsed tables per (path, mtime, settings), so the three splits read the file once.
_CACHE: dict[tuple, tuple[dict[str, list[MVEventData]], list]] = {}


@register_dataset("event_table")
class EventTableDataset(TPPDataset):
    """One split of an event table.

    Config keys (``dataset.*``):

    * ``path`` — CSV or Parquet file, relative to ``$TORCHPPDATA`` or absolute.
    * ``sequence_column``, ``time_column``, ``type_column`` — column names
      (defaults ``seq_id``, ``time``, ``type``).
    * ``t_obs_column`` — optional column with the end of observation per sequence.
    * ``types`` — optional vocabulary in index order (default: sorted distinct types).
    * ``split_column`` — optional column with ``train``/``val``/``test`` per row; otherwise
      ``fractions`` (default ``[0.8, 0.1, 0.1]``) and ``split_seed`` (default 0) split the
      sequences, keeping ``group_column`` values (e.g. subjects) in one part.
    * ``time_offset`` — ``sequence_start`` (default) or ``null``.
    * ``dtype`` — ``float64`` (default) or ``float32``.
    * ``terminating``, ``has_origin`` — properties of the data (default ``false``).
    """

    cfg_keys: ClassVar[frozenset] = frozenset({
        "path", "sequence_column", "time_column", "type_column", "t_obs_column", "types",
        "split_column", "fractions", "split_seed", "group_column", "time_offset", "dtype",
        "terminating", "has_origin",
    })

    def __init__(self, sequences: list[MVEventData], vocabulary: list, *, terminating: bool, has_origin: bool):
        self.sequences = sequences
        self.vocabulary = vocabulary
        self.terminating = bool(terminating)
        self.token_roles = TokenRoles(has_origin=bool(has_origin))

    @property
    def num_event_types(self) -> int:
        return len(self.vocabulary)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> MVEventData:
        return self.sequences[idx]

    @classmethod
    def load(cls, cfg: dict, root: Path, split: str) -> "EventTableDataset":
        if "path" not in cfg:
            raise ValueError("dataset.path is required for dataset_type=event_table.")
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {split!r}.")
        path = Path(cfg["path"])
        if not path.is_absolute():
            path = Path(root) / path
        if not path.exists():
            raise FileNotFoundError(f"Event table not found: {path}")
        key = (str(path), path.stat().st_mtime_ns, repr(sorted(cfg.items())))
        if key not in _CACHE:
            _CACHE[key] = _read_and_split(path, cfg)
        parts, vocab = _CACHE[key]
        return cls(
            parts[split], vocab,
            terminating=cfg.get("terminating", False), has_origin=cfg.get("has_origin", False),
        )


def _read_table(path: Path):
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("dataset_type=event_table needs pandas: pip install pandas") from exc
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _require_constant(df, seq_col: str, col: str) -> None:
    """Every sequence must have one value in ``col`` (a split label or a subject id)."""
    counts = df.groupby(seq_col, sort=False)[col].nunique()
    mixed = counts[counts > 1].index.tolist()
    if mixed:
        shown = ", ".join(repr(m) for m in mixed[:5]) + (", ..." if len(mixed) > 5 else "")
        raise ValueError(f"Column {col!r} varies within {len(mixed)} sequence(s): {shown}; it must be constant per sequence.")


def _read_and_split(path: Path, cfg: dict[str, Any]) -> tuple[dict[str, list[MVEventData]], list]:
    if cfg.get("has_origin", False) and cfg.get("time_offset", "sequence_start") == "sequence_start":
        warnings.warn(
            "has_origin=true with time_offset=sequence_start moves every first event to time 0, so the "
            "wait for it is lost. Set time_offset: null if time 0 is the origin.",
            UserWarning,
            stacklevel=2,
        )
    df = _read_table(path)
    dtype = cfg.get("dtype", "float64")
    if dtype not in _DTYPES:
        raise ValueError(f"dataset.dtype must be one of {sorted(_DTYPES)}, got {dtype!r}.")
    seq_col = cfg.get("sequence_column", "seq_id")
    kwargs = dict(
        sequence=seq_col,
        time=cfg.get("time_column", "time"),
        type=cfg.get("type_column", "type"),
        t_obs=cfg.get("t_obs_column"),
        types=cfg.get("types"),
        time_offset=cfg.get("time_offset", "sequence_start"),
        dtype=_DTYPES[dtype],
    )
    split_col = cfg.get("split_column")
    if split_col is not None:
        bad = set(df[split_col].unique()) - set(_SPLITS)
        if bad:
            raise ValueError(f"Column {split_col!r} has values {sorted(bad)}; expected {list(_SPLITS)}.")
        _require_constant(df, seq_col, split_col)
        _, vocab = sequences_from_dataframe(df, **{**kwargs, "types": kwargs["types"]})
        parts = {}
        for name in _SPLITS:
            sub = df[df[split_col] == name]
            parts[name] = sequences_from_dataframe(sub, **{**kwargs, "types": vocab})[0] if len(sub) else []
        return parts, vocab
    seqs, vocab = sequences_from_dataframe(df, **kwargs)
    group_col = cfg.get("group_column")
    group_by = None
    if group_col is not None:
        _require_constant(df, seq_col, group_col)
        group_by = df.groupby(seq_col, sort=False)[group_col].first().to_dict()
    fractions = tuple(cfg.get("fractions", (0.8, 0.1, 0.1)))
    if len(fractions) != 3:
        raise ValueError(f"dataset.fractions needs three values (train, val, test), got {list(fractions)}.")
    train, val, test = split_sequences(seqs, fractions, seed=int(cfg.get("split_seed", 0)), group_by=group_by)
    return {"train": train, "val": val, "test": test}, vocab

"""Unmarked TPP benchmarks of Add-Thin, EdiTPP and EventFlow.

Thirteen datasets (Omi et al. 2019 synthetic; Shchur et al. 2020 real-world), each a
set of sequences observed on a shared window ``[0, t_max]``:

=============================  =====  ======
dataset_name                   N      t_max
=============================  =====  ======
hawkes1, hawkes2               1000   100
nonstationary_poisson          1000   100
nonstationary_renewal          1000   100
self_correcting                1000   100
stationary_renewal             1000   100
pubg                           3001   40
reddit_askscience_comments     1356   24
reddit_politics_submissions    1094   24
taxi                           182    24
twitter                        2019   24
yelp_airport                   319    24
yelp_mississauga               319    24
=============================  =====  ======

Files live at ``$TORCHPPDATA/unmarked/<name>/<split_protocol>/{train,dev,test}.pt``
(``list[MVEventData]``, ``D = 1``, float64 times in raw units, ``T_obs = t_max``) and are
produced by ``scripts/data_prep/prepare_unmarked_benchmarks.py``. ``split_protocol``
selects the papers' train/val/test partition (60/20/20, seed 80672983):

* ``addthin`` -- uniform random split of Add-Thin, also used by EventFlow.
* ``editpp``  -- sequence-length-stratified split of EdiTPP.

Every sequence starts at a true window origin ``t = 0``, so ``has_origin`` is set.

The files are pickles written by the preparation script from the pinned source files; load only
files you prepared yourself. The datasets are third-party data: see ``docs/data.md`` for their
sources and terms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, cast

import torch

from ..training.dataset_registry import register_dataset
from ..utils.event_data import MVEventData, TokenRoles
from .base_dataset import TPPDataset

UNMARKED_DATASETS: Dict[str, float] = {
    "hawkes1": 100.0,
    "hawkes2": 100.0,
    "nonstationary_poisson": 100.0,
    "nonstationary_renewal": 100.0,
    "self_correcting": 100.0,
    "stationary_renewal": 100.0,
    "pubg": 40.0,
    "reddit_askscience_comments": 24.0,
    "reddit_politics_submissions": 24.0,
    "taxi": 24.0,
    "twitter": 24.0,
    "yelp_airport": 24.0,
    "yelp_mississauga": 24.0,
}
"""Dataset name -> window end ``t_max``."""

SPLIT_PROTOCOLS = ("addthin", "editpp")

_CFG_KEYS = frozenset(
    {"dataset_name", "unmarked_root", "split_protocol", "limit_train_size", "limit_val_size", "limit_test_size"}
)


@register_dataset("unmarked")
class UnmarkedDataset(TPPDataset):
    """One split of an unmarked benchmark, loaded fully into memory.

    Args:
        data_dir:       ``<root>/unmarked/<dataset_name>``.
        split:          ``"train"``, ``"dev"`` or ``"test"``.
        split_protocol: ``"addthin"`` or ``"editpp"``.
        limit_size:     Keep only the first ``limit_size`` sequences.
    """

    terminating: ClassVar[bool] = False
    default_token_roles: ClassVar[TokenRoles] = TokenRoles(has_origin=True)
    cfg_keys: ClassVar[frozenset] = _CFG_KEYS

    @classmethod
    def load(cls, cfg: dict, root: Path, split: str) -> "UnmarkedDataset":
        """Build from the ``dataset:`` config block.

        Keys: ``dataset_name`` (required), ``split_protocol`` (default ``"addthin"``),
        ``unmarked_root`` (default ``"unmarked"``), ``limit_{train,val,test}_size``.
        """
        unknown = set(cfg) - _CFG_KEYS
        if unknown:
            raise TypeError(f"Unknown keys for dataset_type='unmarked': {sorted(unknown)}. Valid: {sorted(_CFG_KEYS)}")
        name = cfg.get("dataset_name", "")
        if name not in UNMARKED_DATASETS:
            raise ValueError(f"dataset.dataset_name={name!r} is not one of {sorted(UNMARKED_DATASETS)}.")
        file_split = "dev" if split == "val" else split
        return cls(
            data_dir=Path(root) / cfg.get("unmarked_root", "unmarked") / name,
            split=file_split,
            split_protocol=cfg.get("split_protocol", "addthin"),
            limit_size=cfg.get(f"limit_{split}_size"),
        )

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        split_protocol: str = "addthin",
        limit_size: Optional[int] = None,
    ) -> None:
        if split_protocol not in SPLIT_PROTOCOLS:
            raise ValueError(f"split_protocol must be one of {SPLIT_PROTOCOLS}, got {split_protocol!r}.")
        self._data_dir = Path(data_dir)
        self._split = split
        self._split_protocol = split_protocol

        path = self._data_dir / split_protocol / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"Unmarked split file not found: {path}\n"
                "Run  python scripts/data_prep/prepare_unmarked_benchmarks.py  to build it."
            )
        sequences = cast(List[MVEventData], torch.load(path, weights_only=False))
        if limit_size is not None and limit_size > 0:
            sequences = sequences[:limit_size]
        self._sequences = sequences
        self.metadata: Dict[str, Any] = torch.load(self._data_dir / "metadata.pt", weights_only=False)

    @property
    def dataset_name(self) -> str:
        return self._data_dir.name

    @property
    def t_max(self) -> float:
        """Shared observation window end ``T``."""
        return float(self.metadata["t_max"])

    @property
    def num_event_types(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self._sequences)

    def __getitem__(self, idx: int) -> MVEventData:
        return self._sequences[idx]

    def __repr__(self) -> str:
        return (
            f"UnmarkedDataset(dataset={self.dataset_name!r}, split={self._split!r}, "
            f"protocol={self._split_protocol!r}, n_sequences={len(self)}, T={self.t_max:g})"
        )

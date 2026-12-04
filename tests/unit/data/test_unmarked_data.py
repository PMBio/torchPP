"""Unmarked benchmarks (Add-Thin / EdiTPP / EventFlow) load with the papers' splits.

Datasets whose files are missing under ``$TORCHPPDATA/unmarked`` are skipped; build them with
``scripts/data_prep/prepare_unmarked_benchmarks.py``.
"""

import pytest
import torch

from torchpp.data.unmarked_data import SPLIT_PROTOCOLS, UNMARKED_DATASETS, UnmarkedDataset
from torchpp.training.dataset_registry import get_data_root, load_split

# Sequence counts reported by Add-Thin (App. C), EventFlow (Table 4) and EdiTPP (Table 6).
PAPER_N_SEQUENCES = {
    "hawkes1": 1000,
    "hawkes2": 1000,
    "nonstationary_poisson": 1000,
    "nonstationary_renewal": 1000,
    "self_correcting": 1000,
    "stationary_renewal": 1000,
    "pubg": 3001,
    "reddit_askscience_comments": 1356,
    "reddit_politics_submissions": 1094,
    "taxi": 182,
    "twitter": 2019,
    "yelp_airport": 319,
    "yelp_mississauga": 319,
}

ROOT = get_data_root()


def _require(name: str) -> None:
    if not (ROOT / "unmarked" / name / "metadata.pt").exists():
        pytest.skip(f"unmarked/{name} not prepared")


def _load_all(name: str, protocol: str) -> dict:
    cfg = {"dataset_name": name, "split_protocol": protocol}
    return {split: load_split("unmarked", cfg, ROOT, split) for split in ("train", "val", "test")}


@pytest.mark.parametrize("protocol", SPLIT_PROTOCOLS)
@pytest.mark.parametrize("name", sorted(UNMARKED_DATASETS))
def test_split_sizes_and_contents(name, protocol):
    _require(name)
    splits = _load_all(name, protocol)
    n = PAPER_N_SEQUENCES[name]
    n_train, n_val = int(0.6 * n), int(0.2 * n)
    assert [len(splits[s]) for s in ("train", "val", "test")] == [n_train, n_val, n - n_train - n_val]

    t_max = UNMARKED_DATASETS[name]
    for ds in splits.values():
        assert isinstance(ds, UnmarkedDataset)
        assert ds.num_event_types == 1
        assert ds.t_max == t_max
        for seq in ds:
            t = seq.time_points
            assert t.dtype == torch.float64
            assert bool((seq.event_types == 0).all())
            assert seq.T_obs == t_max
            assert len(t) >= 1
            assert bool((t[1:] >= t[:-1]).all())
            assert float(t[0]) >= 0.0 and float(t[-1]) <= t_max


@pytest.mark.parametrize("protocol", SPLIT_PROTOCOLS)
@pytest.mark.parametrize("name", sorted(UNMARKED_DATASETS))
def test_splits_partition_the_source(name, protocol):
    _require(name)
    meta = torch.load(ROOT / "unmarked" / name / "metadata.pt", weights_only=False)
    idx = meta["split_indices"][protocol]
    flat = idx["train"] + idx["dev"] + idx["test"]
    assert sorted(flat) == list(range(meta["n_sequences"]))


def test_protocols_differ():
    _require("hawkes1")
    meta = torch.load(ROOT / "unmarked" / "hawkes1" / "metadata.pt", weights_only=False)
    assert meta["split_indices"]["addthin"]["test"] != meta["split_indices"]["editpp"]["test"]


def test_addthin_split_matches_reference_logic():
    """The stored addthin split equals ``random_split`` with Add-Thin's seed."""
    from torch.utils.data import random_split

    _require("taxi")
    meta = torch.load(ROOT / "unmarked" / "taxi" / "metadata.pt", weights_only=False)
    n = meta["n_sequences"]
    sizes = [int(0.6 * n), int(0.2 * n)]
    sizes.append(n - sum(sizes))
    parts = random_split(range(n), sizes, generator=torch.Generator().manual_seed(80672983))
    assert [list(p.indices) for p in parts] == [meta["split_indices"]["addthin"][k] for k in ("train", "dev", "test")]


def test_rejects_unknown_keys_and_names():
    with pytest.raises(ValueError):
        load_split("unmarked", {"dataset_name": "taxi", "bogus": 1}, ROOT, "train")
    with pytest.raises(ValueError):
        load_split("unmarked", {"dataset_name": "nope"}, ROOT, "train")
    with pytest.raises(ValueError):
        UnmarkedDataset(ROOT / "unmarked" / "taxi", "train", split_protocol="nope")


def test_limit_size():
    _require("taxi")
    ds = load_split("unmarked", {"dataset_name": "taxi", "limit_train_size": 5}, ROOT, "train")
    assert len(ds) == 5

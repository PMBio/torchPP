# Split protocols adapted from Add-Thin (Copyright (c) 2023 davecasp) and editpp (Copyright (c) 2026 David Lüdke &
# Marten Lienen & Technical University of Munich), MIT License; modified for TorchPP. See THIRD_PARTY_NOTICES.md.
"""Prepare the unmarked TPP benchmarks used by Add-Thin, EdiTPP and EventFlow.

The 13 datasets (Omi et al. 2019 synthetic + Shchur et al. 2020 real-world) are the
``.pkl`` files of github.com/shchur/triangular-tpp, redistributed byte-identically by
github.com/davecasp/add-thin and github.com/martenlienen/editpp. Each file holds every
sequence on a shared window ``[0, t_max]``; the papers split them at load time.

Two split protocols are materialised, both with sizes ``int(0.6 N) / int(0.2 N) / rest``
and seed ``80672983``:

* ``addthin`` -- ``torch.utils.data.random_split`` (Add-Thin ``add_thin/data.py``;
  copied verbatim by EventFlow ``point_processes/data.py``).
* ``editpp``  -- length-stratified ``sklearn.model_selection.train_test_split``
  (EdiTPP ``editflows/data/tpps.py``, ``stratified_split: yes`` in ``config/data/tpp.yaml``).

Output, per dataset ``<name>``::

    $TORCHPPDATA/unmarked/<name>/<protocol>/{train,dev,test}.pt   # list[MVEventData]
    $TORCHPPDATA/unmarked/<name>/metadata.pt

Times stay in raw units (float32 source, cast exactly to float64); marks are all 0 and
``T_obs = t_max``.

Usage::

    python scripts/data_prep/prepare_unmarked_benchmarks.py [--names hawkes1 taxi ...]
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import random_split

from torchpp.training.dataset_registry import get_data_root
from torchpp.utils.event_data import MVEventData

SOURCE_URL = "https://github.com/shchur/triangular-tpp/raw/main/data/{name}.pkl"
SPLIT_SEED = 80672983
TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.2

# md5 of the source pickles (identical in triangular-tpp, add-thin and editpp).
SOURCE_MD5 = {
    "hawkes1": "f11aeed4a6fac1965f513180c500dcf2",
    "hawkes2": "0cf66d683f90373fd19b8d710750b10b",
    "nonstationary_poisson": "4a4450c3dcc5bbdc1ecf97647ac41b69",
    "nonstationary_renewal": "b590f9ae3efefd93dd4a7e0ef7ad1fb7",
    "self_correcting": "27c0325993a03e4b4bc041dbd69bd220",
    "stationary_renewal": "f32451cc3cf5f05297ad0772113f7008",
    "pubg": "a898c657042e9137b4704820889a6303",
    "reddit_askscience_comments": "68d320075e7e74e6d79b9c43748e6dab",
    "reddit_politics_submissions": "5b00e029ea12bd7bb089465b18ac573c",
    "taxi": "5b5e9380889347a4445f0dd61b53fd9e",
    "twitter": "7bf70c2160e397472f721ad8e8299385",
    "yelp_airport": "0431510788e1ae1a242fcc9b51bedf47",
    "yelp_mississauga": "55abbe51f73cfd91258d26fac21468dd",
}

# Forecast window Delta-T used by all three papers (Add-Thin ``FORECAST_HORIZON``).
FORECAST_HORIZON = {
    "pubg": 5.0,
    "reddit_askscience_comments": 4.0,
    "reddit_politics_submissions": 4.0,
    "taxi": 4.0,
    "twitter": 4.0,
    "yelp_airport": 4.0,
    "yelp_mississauga": 4.0,
}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def fetch_raw(name: str, raw_dir: Path) -> Path:
    """Return the verified source pickle, downloading it if absent."""
    path = raw_dir / f"{name}.pkl"
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCE_URL.format(name=name), path)
    digest = _md5(path)
    if digest != SOURCE_MD5[name]:
        raise ValueError(f"{path}: md5 {digest} != expected {SOURCE_MD5[name]}")
    return path


def split_sizes(n: int) -> tuple[int, int, int]:
    n_train = int(TRAIN_FRACTION * n)
    n_val = int(VAL_FRACTION * n)
    return n_train, n_val, n - n_train - n_val


def addthin_split(n: int) -> dict[str, list[int]]:
    """Index split of Add-Thin / EventFlow ``DataModule.prepare_data``."""
    parts = random_split(range(n), list(split_sizes(n)), generator=torch.Generator().manual_seed(SPLIT_SEED))
    return {key: list(p.indices) for key, p in zip(("train", "dev", "test"), parts)}


def editpp_split(lengths: list[int]) -> dict[str, list[int]]:
    """Index split of EdiTPP ``TPPDataModule.setup`` with ``stratified_split=True``."""
    try:
        from sklearn.model_selection import train_test_split
    except ImportError as exc:  # scikit-learn is only needed for this split
        raise ImportError("The editpp split needs scikit-learn; install it with `pip install scikit-learn`.") from exc
    n = len(lengths)
    n_train, n_val, _ = split_sizes(n)
    indices = list(range(n))
    state = np.random.RandomState(SPLIT_SEED)
    quantiles = np.quantile(lengths, np.linspace(0, 1, n // 20 + 1))
    train_idx, eval_idx = train_test_split(
        indices,
        train_size=n_train,
        shuffle=True,
        stratify=(np.searchsorted(quantiles, lengths) - 1).clip(0),
        random_state=state,
    )
    eval_lengths = [lengths[i] for i in eval_idx]
    val_idx, test_idx = train_test_split(
        eval_idx,
        train_size=n_val,
        shuffle=True,
        stratify=(np.searchsorted(quantiles, eval_lengths) - 1).clip(0),
        random_state=state,
    )
    return {"train": list(train_idx), "dev": list(val_idx), "test": list(test_idx)}


SPLIT_PROTOCOLS = {"addthin": lambda times: addthin_split(len(times)), "editpp": lambda times: editpp_split([len(t) for t in times])}


def prepare(name: str, raw_dir: Path, out_root: Path) -> dict:
    raw = torch.load(fetch_raw(name, raw_dir), map_location="cpu", weights_only=False)
    t_max = float(raw["t_max"])
    times = [torch.as_tensor(np.asarray(s["arrival_times"])).to(torch.float64) for s in raw["sequences"]]
    times = [torch.sort(t).values for t in times]  # sources are already sorted; EdiTPP sorts on load

    def to_seq(t: torch.Tensor) -> MVEventData:
        return MVEventData(time_points=t, event_types=torch.zeros(len(t), dtype=torch.long), T_obs=t_max)

    out_dir = out_root / name
    splits = {}
    for protocol, make_split in SPLIT_PROTOCOLS.items():
        splits[protocol] = make_split(times)
        (out_dir / protocol).mkdir(parents=True, exist_ok=True)
        for part, idx in splits[protocol].items():
            torch.save([to_seq(times[i]) for i in idx], out_dir / protocol / f"{part}.pt")

    metadata = {
        "dataset_name": name,
        "num_event_types": 1,
        "t_max": t_max,
        "n_sequences": len(times),
        "forecast_horizon": FORECAST_HORIZON.get(name),
        "source_url": SOURCE_URL.format(name=name),
        "source_md5": SOURCE_MD5[name],
        "split_seed": SPLIT_SEED,
        "split_indices": splits,
        "true_nll": [float(s["nll"]) for s in raw["sequences"]] if "nll" in raw["sequences"][0] else None,
    }
    torch.save(metadata, out_dir / "metadata.pt")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--names", nargs="*", default=list(SOURCE_MD5), choices=list(SOURCE_MD5))
    parser.add_argument("--out-root", type=Path, default=get_data_root() / "unmarked")
    parser.add_argument("--raw-dir", type=Path, default=None, help="default: <out-root>/_raw/triangular-tpp/data")
    args = parser.parse_args()
    raw_dir = args.raw_dir or args.out_root / "_raw" / "triangular-tpp" / "data"

    for name in args.names:
        meta = prepare(name, raw_dir, args.out_root)
        sizes = {p: {k: len(v) for k, v in s.items()} for p, s in meta["split_indices"].items()}
        print(f"{name:30s} N={meta['n_sequences']:5d} T={meta['t_max']:g} {sizes}")


if __name__ == "__main__":
    main()

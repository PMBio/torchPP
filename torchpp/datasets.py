"""Catalogue of the named datasets of TorchPP and one-call loading.

Every named dataset (the seven EasyTPP benchmarks, the thirteen unmarked benchmarks and the
synthetic presets) has a :class:`DatasetInfo`; :func:`load` returns its sequences through the
dataset registry, so the result equals what ``train.py`` sees for the same configuration. This module is the
catalogue (names, sizes, download); :mod:`torchpp.data` holds the loaders and the registry::

    from torchpp import datasets

    datasets.list_datasets("benchmark")             # the seven EasyTPP sets
    seqs = datasets.load("taxi", "train")           # list[MVEventData], native time units
    seqs = datasets.load("taxi", download=True)     # fetch first if the files are missing
    datasets.card("unmarked_pubg", "test")          # summary statistics of a split

Names: benchmark sets by their short name (``taxi``), unmarked sets with the prefix
``unmarked_`` (``unmarked_taxi``), synthetic presets with ``synthetic_`` (``synthetic_hawkes1``).
Benchmark and unmarked data are read from ``<root>/benchmarks/<name>`` and
``<root>/unmarked/<name>``; ``root`` defaults to ``$TORCHPPDATA`` (``~/data/torchpp``).
Nothing is downloaded unless ``download=True`` is passed; the download reuses
``scripts/data_prep/download_benchmark_datasets.py`` and ``prepare_unmarked_benchmarks.py`` of the
source checkout. The datasets are third-party data with the terms of their publishers.
"""

from __future__ import annotations

import difflib
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from torchpp.data.cards import dataset_card
from torchpp.data.synthetic import OMI_PROCESSES
from torchpp.data.registry import get_data_root, load_split
from torchpp.utils.event_data import MVEventData

__all__ = ["FAMILIES", "DatasetInfo", "DatasetNotFoundError", "list_datasets", "info", "load", "load_splits", "card"]

FAMILIES = ("benchmark", "unmarked", "synthetic")
_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "data_prep"
_FILE_SPLIT = {"train": "train", "val": "dev", "dev": "dev", "test": "test"}


class DatasetNotFoundError(FileNotFoundError):
    """The files of a named dataset are missing; the message holds the command that fetches them."""


@dataclass(frozen=True)
class DatasetInfo:
    """One catalogue entry.

    Attributes:
        name: Unique catalogue name.
        family: ``"benchmark"``, ``"unmarked"`` or ``"synthetic"``.
        D: Number of event types.
        n_sequences: Sequences over train / val / test as stated by the source (``None``: set by config).
        description: One line on what the data is.
        source: Where the data comes from (original data and the release TorchPP reads).
        citation: The reference to cite.
        licence: Terms note; TorchPP does not relicense third-party data.
        obtain: Name of the function that fetches the data, or ``None`` when it is generated.
        command: Shell command (from the repository root) that fetches the data, or ``None``.
        config: ``{"dataset_type": ..., "dataset": {...}}`` as in ``configs/data/``.
    """

    name: str
    family: str
    D: int
    n_sequences: Optional[int]
    description: str
    source: str
    citation: str
    licence: str
    obtain: Optional[str]
    command: Optional[str]
    config: Dict[str, Any] = field(compare=False)


_THIRD_PARTY = "Third-party data under the terms of the original publisher; check them before redistributing."

# name -> (description, original data / citation, N over all splits)
_BENCHMARKS = {
    "taxi": ("NYC taxi pick-up and drop-off locations (10 types)", "Whong 2014 (NYC taxi trip data)", 2000),
    "stackoverflow": ("Stack Overflow badge awards (22 badges)", "Leskovec and Krevl 2014 (SNAP)", 2203),
    "retweet": ("Retweet cascades by user class (3 types)", "Zhou et al. 2013 (ICML)", 12055),
    "amazon": ("Amazon reviews by product category (16 types)", "Ni 2018 (Amazon review data)", 9227),
    "earthquake": ("Earthquakes by location (7 types)", "processed version distributed by EasyTPP; original source not verified", 4300),
    "volcano": ("Volcanic eruptions (1 type)", "processed version distributed by EasyTPP; original source not verified", 631),
    "taobao": ("Taobao user behaviour (17 categories), float64 times", "Xue et al. 2022 (HYPRO)", 2000),
}
_BENCHMARK_CITATION = "Xue et al. 2024, EasyTPP (ICLR 2024), plus the original reference in `source`"
_BENCHMARK_SOURCE = "EasyTPP release on Hugging Face (huggingface.co/easytpp/<name>); original: "

# name -> (description, citation, N)
_UNMARKED = {
    "hawkes1": ("Synthetic Hawkes process, one exponential kernel", "Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023)", 1000),
    "hawkes2": ("Synthetic Hawkes process, two exponential kernels", "Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023)", 1000),
    "nonstationary_poisson": ("Synthetic non-stationary Poisson process", "Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023)", 1000),
    "nonstationary_renewal": ("Synthetic non-stationary renewal process", "Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023)", 1000),
    "self_correcting": ("Synthetic self-correcting process", "Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023)", 1000),
    "stationary_renewal": ("Synthetic stationary renewal process", "Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023)", 1000),
    "pubg": ("PUBG player elimination times per match", "as distributed with Add-Thin (Lüdke et al. 2023); original source not verified", 3001),
    "reddit_askscience_comments": ("Reddit r/AskScience comment times per thread", "as distributed with Add-Thin (Lüdke et al. 2023); original source not verified", 1356),
    "reddit_politics_submissions": ("Reddit r/politics submission times per user", "as distributed with Add-Thin (Lüdke et al. 2023); original source not verified", 1094),
    "taxi": ("NYC taxi pick-up times per vehicle and day", "as distributed with Add-Thin (Lüdke et al. 2023); original source not verified", 182),
    "twitter": ("Tweet times per user", "as distributed with Add-Thin (Lüdke et al. 2023); original source not verified", 2019),
    "yelp_airport": ("Yelp check-ins at one venue per day", "as distributed with Add-Thin (Lüdke et al. 2023); original source not verified", 319),
    "yelp_mississauga": ("Yelp check-ins in one city per day", "as distributed with Add-Thin (Lüdke et al. 2023); original source not verified", 319),
}
_UNMARKED_SYNTHETIC = {"hawkes1", "hawkes2", "nonstationary_poisson", "nonstationary_renewal", "self_correcting", "stationary_renewal"}

_SYNTHETIC_DEFAULT = {"num_sequences": {"train": 400, "val": 50, "test": 100}, "seed": 0}


def _build_catalogue() -> Dict[str, DatasetInfo]:
    from torchpp.data.benchmark_data import BENCHMARK_NUM_TYPES

    out: Dict[str, DatasetInfo] = {}
    for name, (desc, origin, n) in _BENCHMARKS.items():
        out[name] = DatasetInfo(
            name=name, family="benchmark", D=BENCHMARK_NUM_TYPES[name], n_sequences=n, description=desc,
            source=_BENCHMARK_SOURCE.replace("<name>", name) + origin, citation=_BENCHMARK_CITATION,
            licence=_THIRD_PARTY, obtain="download_benchmark",
            command=f"python scripts/data_prep/download_benchmark_datasets.py --datasets {name}",
            config={"dataset_type": "benchmark", "dataset": {"dataset_name": name, "benchmark_root": "benchmarks"}},
        )
    for name, (desc, cite, n) in _UNMARKED.items():
        real = name not in _UNMARKED_SYNTHETIC
        out[f"unmarked_{name}"] = DatasetInfo(
            name=f"unmarked_{name}", family="unmarked", D=1, n_sequences=n, description=desc,
            source="github.com/shchur/triangular-tpp (data/%s.pkl), as used by Add-Thin, EdiTPP and EventFlow" % name,
            citation=cite,
            licence=(_THIRD_PARTY if real else "Simulated data (process definitions of Omi et al. 2019); no separate terms stated by TorchPP."),
            obtain="download_unmarked",
            command=f"python scripts/data_prep/prepare_unmarked_benchmarks.py --names {name}",
            config={"dataset_type": "unmarked",
                    "dataset": {"dataset_name": name, "split_protocol": "addthin", "unmarked_root": "unmarked"}},
        )
    for process in (*OMI_PROCESSES, "mv_hawkes"):
        mv = process == "mv_hawkes"
        cfg = {"process": process, **_SYNTHETIC_DEFAULT, **({"T": 100.0} if mv else {"num_events": 200})}
        out[f"synthetic_{process}"] = DatasetInfo(
            name=f"synthetic_{process}", family="synthetic", D=3 if mv else 1, n_sequences=None,
            description=("3-type Hawkes process with known branching matrix" if mv else f"Omi-style {process} process")
            + "; independent simulations with known true log-likelihood",
            source="Generated on the fly by torchpp.data.synthetic",
            citation="Omi et al. 2019 (process definitions)" if not mv else "Hawkes 1971; cluster simulation",
            licence="Generated data; MIT (as TorchPP).", obtain=None, command=None,
            config={"dataset_type": "synthetic", "dataset": cfg},
        )
    return out


_CATALOGUE: Dict[str, DatasetInfo] = _build_catalogue()


def list_datasets(family: Optional[str] = None) -> List[DatasetInfo]:
    """Catalogue entries, optionally of one ``family`` (``"benchmark"``, ``"unmarked"``, ``"synthetic"``)."""
    if family is not None and family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES} or None, got {family!r}.")
    return [i for i in _CATALOGUE.values() if family is None or i.family == family]


def info(name: str) -> DatasetInfo:
    """The catalogue entry of ``name``; unknown names raise ``KeyError`` with the closest matches."""
    if name not in _CATALOGUE:
        close = difflib.get_close_matches(name, _CATALOGUE, n=3)
        hint = f" Did you mean {close}?" if close else ""
        raise KeyError(f"Unknown dataset {name!r}.{hint} See torchpp.datasets.list_datasets().")
    return _CATALOGUE[name]


# --------------------------------------------------------------------------- download

def _load_script(filename: str):
    path = _SCRIPTS / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: downloading needs the source checkout of TorchPP "
            "(github.com/PMBio/torchPP), which holds scripts/data_prep/."
        )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod  # the script's dataclasses and pickles resolve their module by name
    spec.loader.exec_module(mod)
    return mod


def _download_benchmark(name: str, root: Path) -> None:
    _load_script("download_benchmark_datasets.py").fetch_benchmark(name, root / "benchmarks" / name)


def _download_unmarked(name: str, root: Path) -> None:
    out_root = root / "unmarked"
    _load_script("prepare_unmarked_benchmarks.py").prepare(
        name, out_root / "_raw" / "triangular-tpp" / "data", out_root
    )


def _files(i: DatasetInfo, root: Path, split: str, split_protocol: Optional[str] = None) -> List[Path]:
    file_split = _FILE_SPLIT[split]
    if i.family == "benchmark":
        return [root / "benchmarks" / i.config["dataset"]["dataset_name"] / f"{file_split}.pt"]
    d = root / "unmarked" / i.config["dataset"]["dataset_name"]
    protocol = split_protocol or i.config["dataset"]["split_protocol"]
    return [d / protocol / f"{file_split}.pt", d / "metadata.pt"]


def _command(i: DatasetInfo, root: Path) -> str:
    prefix = "" if root == get_data_root() else f"TORCHPPDATA={root} "
    return prefix + i.command


# --------------------------------------------------------------------------- loading

def load(
    name: str,
    split: str = "train",
    *,
    root: Optional[str | Path] = None,
    download: bool = False,
    limit: Optional[int] = None,
    split_protocol: Optional[str] = None,
) -> List[MVEventData]:
    """Load one split of a named dataset as a list of sequences.

    Args:
        name: Catalogue name, see :func:`list_datasets`.
        split: ``"train"``, ``"val"`` (alias ``"dev"``) or ``"test"``.
        root: Data root; default ``$TORCHPPDATA`` (``~/data/torchpp``). Unused for synthetic data.
        download: Fetch the files first when they are missing (needs network access and the
            source checkout). With ``False`` a missing file raises :class:`DatasetNotFoundError`.
        limit: Keep only the first ``limit`` sequences (synthetic data simulates only that many).
        split_protocol: ``"addthin"`` (default) or ``"editpp"``; unmarked datasets only.

    Returns:
        The sequences as :class:`~torchpp.utils.event_data.MVEventData` in native time units, with the
        preprocessing of the dataset's loader (benchmark sets are shifted to start at their split's mean gap).

    Raises:
        DatasetNotFoundError: Files are missing and ``download`` is false; the message gives the command.
        KeyError: Unknown ``name``.
    """
    i = info(name)
    if split not in _FILE_SPLIT:
        raise ValueError(f"split must be one of {sorted(_FILE_SPLIT)}, got {split!r}.")
    reg_split = "val" if split == "dev" else split
    cfg = dict(i.config["dataset"])
    if split_protocol is not None:
        if i.family != "unmarked":
            raise ValueError("split_protocol applies to unmarked datasets only.")
        cfg["split_protocol"] = split_protocol
    if limit is not None:
        cfg[f"limit_{reg_split}_size"] = int(limit)
    root_path = Path(root).expanduser() if root is not None else get_data_root()

    if i.family != "synthetic":
        missing = [p for p in _files(i, root_path, split, cfg.get("split_protocol")) if not p.exists()]
        if missing:
            if not download:
                raise DatasetNotFoundError(
                    f"Dataset {name!r} is not available under {root_path} (missing {missing[0]}).\n"
                    f"Fetch it with:\n    {_command(i, root_path)}\n"
                    f"or call torchpp.datasets.load({name!r}, download=True)."
                )
            {"download_benchmark": _download_benchmark, "download_unmarked": _download_unmarked}[i.obtain](
                i.config["dataset"]["dataset_name"], root_path
            )
    dataset = load_split(i.config["dataset_type"], cfg, root_path, reg_split)
    return [dataset[k] for k in range(len(dataset))]


def load_splits(name: str, **kwargs) -> Dict[str, List[MVEventData]]:
    """``{"train": ..., "val": ..., "test": ...}`` of :func:`load`; keyword arguments are passed on."""
    return {s: load(name, s, **kwargs) for s in ("train", "val", "test")}


def card(name: str, split: str = "train", **kwargs) -> dict:
    """:func:`~torchpp.data.cards.dataset_card` of one split of a named dataset (``load`` arguments apply)."""
    return dataset_card(load(name, split, **kwargs), D=info(name).D, name=name)

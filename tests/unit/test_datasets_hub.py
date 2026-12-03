"""torchpp.datasets: catalogue consistency, loading through the registry, missing-file errors."""

import socket
import urllib.request

import pytest
import torch

from torchpp import datasets
from torchpp.training.dataset_registry import DATASET_REGISTRY, validate_dataset_cfg
from torchpp.utils.event_data import MVEventData

pytestmark = pytest.mark.unit

ALL = [i.name for i in datasets.list_datasets()]
FILE_BASED = [i for i in datasets.list_datasets() if i.family != "synthetic"]


def _seqs(n, D, t_max=None):
    out = []
    for k in range(n):
        t = torch.arange(1, 4 + k, dtype=torch.float64) * 0.5 + 0.1
        out.append(MVEventData(time_points=t, event_types=torch.arange(len(t)) % D, **({"T_obs": t_max} if t_max else {})))
    return out


def write_fixture(i, root):
    name = i.config["dataset"]["dataset_name"]
    if i.family == "benchmark":
        d = root / "benchmarks" / name
        d.mkdir(parents=True, exist_ok=True)
        for s in ("train", "dev", "test"):
            torch.save(_seqs(4, i.D), d / f"{s}.pt")
    else:
        d = root / "unmarked" / name
        for proto in ("addthin", "editpp"):
            (d / proto).mkdir(parents=True, exist_ok=True)
            for s in ("train", "dev", "test"):
                torch.save(_seqs(4, 1, t_max=24.0), d / proto / f"{s}.pt")
        torch.save({"t_max": 24.0, "dataset_name": name}, d / "metadata.pt")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(urllib.request, "urlretrieve", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(datasets, "_load_script", boom)  # every download path goes through the scripts


def test_names_unique_and_families():
    assert len(ALL) == len(set(ALL))
    fam = {f: len(datasets.list_datasets(f)) for f in datasets.FAMILIES}
    assert fam["benchmark"] == 7 and fam["unmarked"] == 13 and fam["synthetic"] == 7
    with pytest.raises(ValueError):
        datasets.list_datasets("nope")


def test_info_unknown_suggests():
    with pytest.raises(KeyError, match="unmarked_pubg"):
        datasets.info("unmarked_pubgg")


@pytest.mark.parametrize("name", ALL)
def test_config_valid_and_consistent(name):
    i = datasets.info(name)
    assert i.licence and i.citation and i.source and i.D >= 1
    assert i.config["dataset_type"] in DATASET_REGISTRY
    validate_dataset_cfg(i.config["dataset_type"], i.config["dataset"])
    assert (i.command is None) == (i.obtain is None) == (i.family == "synthetic")
    if i.family != "synthetic":
        assert i.config["dataset"]["dataset_name"] in i.command


@pytest.mark.parametrize("i", FILE_BASED, ids=lambda i: i.name)
def test_file_based_loads_from_fake_root(i, tmp_path):
    write_fixture(i, tmp_path)
    for split in ("train", "val", "dev", "test"):
        seqs = datasets.load(i.name, split, root=tmp_path)
        assert len(seqs) == 4 and all(isinstance(s, MVEventData) for s in seqs)
    assert len(datasets.load(i.name, root=tmp_path, limit=2)) == 2
    assert set(datasets.load_splits(i.name, root=tmp_path)) == {"train", "val", "test"}
    c = datasets.card(i.name, "test", root=tmp_path)
    assert c["D"] == i.D and c["num_sequences"] == 4 and c["name"] == i.name


def test_unmarked_split_protocol(tmp_path):
    i = datasets.info("unmarked_pubg")
    write_fixture(i, tmp_path)
    assert len(datasets.load("unmarked_pubg", root=tmp_path, split_protocol="editpp")) == 4
    with pytest.raises(ValueError):
        datasets.load("taxi", root=tmp_path, split_protocol="editpp")


def test_missing_requested_protocol_raises_not_found(tmp_path):
    write_fixture(datasets.info("unmarked_taxi"), tmp_path)
    import shutil

    shutil.rmtree(tmp_path / "unmarked" / "taxi" / "editpp")
    assert len(datasets.load("unmarked_taxi", root=tmp_path)) == 4
    with pytest.raises(datasets.DatasetNotFoundError, match="editpp"):
        datasets.load("unmarked_taxi", root=tmp_path, split_protocol="editpp")


@pytest.mark.parametrize("name", ["taxi", "unmarked_taxi"])
def test_missing_files_error_has_command(name, tmp_path):
    with pytest.raises(datasets.DatasetNotFoundError) as e:
        datasets.load(name, root=tmp_path)
    msg = str(e.value)
    assert datasets.info(name).command in msg and f"TORCHPPDATA={tmp_path}" in msg and "download=True" in msg
    assert isinstance(e.value, FileNotFoundError)


def test_download_true_delegates(tmp_path, monkeypatch):
    calls = []

    def fake(name, root):
        calls.append((name, root))
        write_fixture(datasets.info("unmarked_taxi"), root)

    monkeypatch.setattr(datasets, "_download_unmarked", fake)
    assert len(datasets.load("unmarked_taxi", "test", root=tmp_path, download=True)) == 4
    assert calls == [("taxi", tmp_path)]
    datasets.load("unmarked_taxi", "test", root=tmp_path, download=True)  # present: no second call
    assert len(calls) == 1


def test_download_functions_reuse_scripts(tmp_path, monkeypatch):
    seen = {}

    class FakeBench:
        @staticmethod
        def fetch_benchmark(name, out_dir):
            seen["b"] = (name, out_dir)

    class FakePrep:
        @staticmethod
        def prepare(name, raw_dir, out_root):
            seen["u"] = (name, raw_dir, out_root)

    monkeypatch.setattr(datasets, "_load_script", lambda f: FakeBench if f.startswith("download") else FakePrep)
    datasets._download_benchmark("taxi", tmp_path)
    datasets._download_unmarked("pubg", tmp_path)
    assert seen["b"] == ("taxi", tmp_path / "benchmarks" / "taxi")
    assert seen["u"][0] == "pubg" and seen["u"][2] == tmp_path / "unmarked"


@pytest.mark.parametrize("name", [i.name for i in datasets.list_datasets("synthetic")])
def test_synthetic_loads(name):
    seqs = datasets.load(name, "val", limit=3)
    assert len(seqs) == 3 and seqs[0].event_types.max() < datasets.info(name).D
    assert datasets.card(name, "val", limit=3)["num_sequences"] == 3


def test_synthetic_deterministic():
    a = datasets.load("synthetic_hawkes1", limit=2)
    b = datasets.load("synthetic_hawkes1", limit=2)
    assert torch.equal(a[0].time_points, b[0].time_points)


def test_docs_table_is_current():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("datasets_table", root / "scripts" / "data_prep" / "datasets_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    doc = (root / "docs" / "datasets.md").read_text()
    block = doc.split(mod.BEGIN)[1].split(mod.END)[0]
    assert block.strip() == mod.render().strip()

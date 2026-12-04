"""Event tables to sequences and back, splitting, plain-tensor storage, the event_table dataset."""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

from torchpp.data import (
    EventTableDataset,
    load_sequences,
    save_sequences,
    sequences_from_dataframe,
    sequences_from_records,
    sequences_to_dataframe,
    split_sequences,
)
from torchpp.training.dataset_registry import load_split
from torchpp.utils.event_data import MVEventData

pd = pytest.importorskip("pandas")

REPO = Path(__file__).resolve().parents[2]

ROWS = [
    {"seq_id": "b", "time": 12.0, "type": "lab", "end": 20.0, "subject": 1},
    {"seq_id": "a", "time": 5.0, "type": "drug", "end": 9.0, "subject": 0},
    {"seq_id": "a", "time": 3.0, "type": "lab", "end": 9.0, "subject": 0},
    {"seq_id": "b", "time": 10.0, "type": "drug", "end": 20.0, "subject": 1},
    {"seq_id": "b", "time": 10.0, "type": "lab", "end": 20.0, "subject": 1},
]


def test_records_sort_vocabulary_and_offset():
    seqs, vocab = sequences_from_records(ROWS, t_obs="end", time_offset="sequence_start")
    assert vocab == ["drug", "lab"]
    assert [s.seq_id for s in seqs] == ["b", "a"]  # order of first appearance
    a = seqs[1]
    assert a.time_points.tolist() == [0.0, 2.0] and a.event_types.tolist() == [1, 0]
    assert a.T_obs == pytest.approx(6.0)  # 9 - 3
    b = seqs[0]
    assert b.time_points.tolist() == [0.0, 0.0, 2.0]
    assert b.event_types.tolist() == [0, 1, 1]  # ties keep row order
    assert a.time_points.dtype == torch.float64


def test_dataframe_matches_records_and_round_trips():
    df = pd.DataFrame(ROWS)
    s1, v1 = sequences_from_records(ROWS, t_obs="end")
    s2, v2 = sequences_from_dataframe(df, t_obs="end")
    assert v1 == v2
    for x, y in zip(s1, s2):
        assert torch.equal(x.time_points, y.time_points) and torch.equal(x.event_types, y.event_types)
        assert x.T_obs == y.T_obs and x.seq_id == y.seq_id
    back = sequences_to_dataframe(s2, v2, t_obs="end")
    s3, v3 = sequences_from_dataframe(back, t_obs="end", types=v2)
    for x, y in zip(s2, s3):
        assert torch.equal(x.time_points, y.time_points) and torch.equal(x.event_types, y.event_types)
        assert x.T_obs == y.T_obs


def test_given_vocabulary_and_unknown_type():
    seqs, vocab = sequences_from_records(ROWS, types=["lab", "drug", "imaging"])
    assert vocab == ["lab", "drug", "imaging"]
    assert seqs[1].event_types.tolist() == [0, 1]
    with pytest.raises(ValueError, match="not in `types`"):
        sequences_from_records(ROWS, types=["lab"])


def test_t_obs_from_mapping_and_conflict():
    seqs, _ = sequences_from_records(ROWS, t_obs={"a": 7.5, "b": None})
    assert seqs[1].T_obs == pytest.approx(7.5)
    assert seqs[0].T_obs is None or seqs[0].T_obs == pytest.approx(12.0)
    with pytest.raises(ValueError, match="no entry for 1 sequence"):
        sequences_from_records(ROWS, t_obs={"a": 7.5})
    with pytest.raises(ValueError, match="no entry for 1 sequence"):
        sequences_from_dataframe(pd.DataFrame(ROWS), t_obs={"b": 21.0})
    bad = ROWS + [{"seq_id": "a", "time": 6.0, "type": "lab", "end": 99.0, "subject": 0}]
    with pytest.raises(ValueError, match="more than one value"):
        sequences_from_records(bad, t_obs="end")


def test_float32_precision_warning():
    rows = [{"seq_id": 0, "time": 1.7e9 + i, "type": 0} for i in range(3)]
    with pytest.warns(UserWarning, match="float32"):
        sequences_from_records(rows, dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sequences_from_records(rows, dtype=torch.float32, time_offset="sequence_start")
        sequences_from_records(rows)  # float64


def test_negative_times_warn_and_t_obs_before_last_event_raises():
    rows = [{"seq_id": 0, "time": -2.0, "type": 0}, {"seq_id": 0, "time": 1.0, "type": 0}]
    with pytest.warns(UserWarning, match="before time 0"):
        sequences_from_records(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sequences_from_records(rows, time_offset="sequence_start")
    with pytest.raises(ValueError, match="before its last event"):
        sequences_from_records(ROWS, t_obs={"a": 4.0, "b": None})
    with pytest.raises(ValueError, match="before its last event"):
        sequences_from_dataframe(pd.DataFrame(ROWS), t_obs={"a": 9.0, "b": 11.0}, time_offset="sequence_start")


def test_split_reproducible_and_grouped():
    rows = [{"seq_id": f"s{i}", "time": float(j), "type": j % 2} for i in range(40) for j in range(3)]
    seqs, _ = sequences_from_records(rows)
    parts = split_sequences(seqs, (0.6, 0.2, 0.2), seed=3)
    assert [len(p) for p in parts] == [24, 8, 8]
    again = split_sequences(seqs, (0.6, 0.2, 0.2), seed=3)
    assert [[s.seq_id for s in p] for p in parts] == [[s.seq_id for s in p] for p in again]
    subject = {f"s{i}": i // 4 for i in range(40)}  # 10 subjects with 4 sequences each
    grouped = split_sequences(seqs, (0.6, 0.2, 0.2), seed=3, group_by=subject)
    owners = [{subject[s.seq_id] for s in p} for p in grouped]
    assert owners[0].isdisjoint(owners[1]) and owners[0].isdisjoint(owners[2]) and owners[1].isdisjoint(owners[2])
    assert sum(len(p) for p in grouped) == 40


def test_split_returns_one_part_per_fraction_and_rejects_empty_parts():
    rows = [{"seq_id": f"s{i}", "time": float(j), "type": j % 2} for i in range(10) for j in range(2)]
    seqs, _ = sequences_from_records(rows)
    train, test = split_sequences(seqs, (0.8, 0.2), seed=0)
    assert (len(train), len(test)) == (8, 2)
    assert isinstance(split_sequences(seqs, (0.5, 0.5)), tuple)
    with pytest.raises(ValueError, match="would be empty"):
        split_sequences(seqs[:3], (0.8, 0.1, 0.1), seed=0)
    assert len(split_sequences(seqs[:3], (1.0, 0.0), seed=0)[1]) == 0  # a zero fraction may be empty


def test_save_load_plain_tensors(tmp_path):
    seqs, _ = sequences_from_records(ROWS, t_obs="end")
    seqs[0].covariates = None
    path = tmp_path / "split.pt"
    save_sequences(path, seqs)
    payload = torch.load(path, weights_only=True)
    assert payload["format"] == "torchpp.sequences.v1"
    back = load_sequences(path)
    for x, y in zip(seqs, back):
        assert torch.equal(x.time_points, y.time_points) and torch.equal(x.event_types, y.event_types)
        assert x.T_obs == y.T_obs and x.seq_id == y.seq_id


def test_save_load_keeps_covariates(tmp_path):
    seqs, _ = sequences_from_records(ROWS)
    for i, s in enumerate(seqs):
        s.covariates = {"age": torch.tensor([float(i)])}
    path = tmp_path / "cov.pt"
    save_sequences(path, seqs)
    back = load_sequences(path)
    assert [b.covariates["age"].item() for b in back] == [0.0, 1.0]


def _write_table(path: Path, n: int = 30, with_split: bool = False):
    g = torch.Generator().manual_seed(0)
    rows = []
    for i in range(n):
        t = 1000.0 + torch.rand(6, generator=g).mul(2).cumsum(0)
        for j, tt in enumerate(t.tolist()):
            row = {"patient": f"p{i}", "ts": tt, "code": ["A", "B", "C"][j % 3], "visit": i // 3}
            if with_split:
                row["fold"] = ["train", "train", "val", "test"][i % 4]
            rows.append(row)
    df = pd.DataFrame(rows)
    if path.suffix == ".parquet":
        df.to_parquet(path)
    else:
        df.to_csv(path, index=False)
    return df


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_event_table_dataset_fractions_and_groups(tmp_path, suffix):
    if suffix == ".parquet":
        pytest.importorskip("pyarrow")
    path = tmp_path / f"events{suffix}"
    _write_table(path)
    cfg = {"path": str(path), "sequence_column": "patient", "time_column": "ts", "type_column": "code",
           "group_column": "visit", "fractions": [0.6, 0.2, 0.2], "split_seed": 1}
    parts = {s: load_split("event_table", cfg, tmp_path, s) for s in ("train", "val", "test")}
    assert all(isinstance(p, EventTableDataset) for p in parts.values())
    assert sum(len(p) for p in parts.values()) == 30
    assert parts["train"].num_event_types == 3 and parts["train"].vocabulary == ["A", "B", "C"]
    groups = [{int(s.seq_id[1:]) // 3 for s in parts[k].sequences} for k in ("train", "val", "test")]
    assert groups[0].isdisjoint(groups[1]) and groups[0].isdisjoint(groups[2])
    assert float(parts["train"][0].time_points[0]) == 0.0  # time_offset defaults to sequence_start


def test_event_table_split_column_and_limits(tmp_path):
    path = tmp_path / "events.csv"
    _write_table(path, with_split=True)
    cfg = {"path": "events.csv", "sequence_column": "patient", "time_column": "ts", "type_column": "code",
           "split_column": "fold", "limit_train_size": 5, "terminating": False, "has_origin": True,
           "time_offset": None}
    train = load_split("event_table", cfg, tmp_path, "train")
    val = load_split("event_table", cfg, tmp_path, "val")
    assert len(train) == 5 and len(val) == 7  # i % 4 == 2 for i < 30
    assert train.token_roles.has_origin is True
    with pytest.raises(ValueError, match="Unknown key|unknown key|not accept|dataset_type"):
        load_split("event_table", {**cfg, "pathh": "x"}, tmp_path, "train")


def test_event_table_warns_when_origin_is_shifted_away(tmp_path):
    path = tmp_path / "events.csv"
    _write_table(path)
    cfg = {"path": "events.csv", "sequence_column": "patient", "time_column": "ts", "type_column": "code",
           "has_origin": True}
    with pytest.warns(UserWarning, match="has_origin=true with time_offset=sequence_start"):
        load_split("event_table", cfg, tmp_path, "train")


def test_train_py_smoke_with_event_table(tmp_path):
    path = tmp_path / "events.csv"
    _write_table(path)
    cmd = [
        sys.executable, str(REPO / "train.py"), "-c", "default_fit", "-c", "model/const_exp_hawkes",
        "dataset_type=event_table", f"dataset.path={path}", "dataset.sequence_column=patient",
        "dataset.time_column=ts", "dataset.type_column=code", "training.num_steps=10", "training.eval_freq=5",
        "eval.compute_marginal_type=false", f"save.path={tmp_path / 'm.pth'}", "device=cpu",
    ]
    env = {**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": ""}
    out = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert (tmp_path / "m.pth").exists()


def test_event_table_rejects_mixed_labels_groups_and_two_fractions(tmp_path):
    path = tmp_path / "events.csv"
    df = _write_table(path, with_split=True)
    df.loc[df.index[0], "fold"] = "test"  # first sequence now has two split labels
    df.to_csv(path, index=False)
    cfg = {"path": "events.csv", "sequence_column": "patient", "time_column": "ts", "type_column": "code",
           "split_column": "fold"}
    with pytest.raises(ValueError, match="varies within 1 sequence"):
        load_split("event_table", cfg, tmp_path, "train")
    df = _write_table(path)
    df.loc[df.index[0], "visit"] = 99  # first sequence now belongs to two subjects
    df.to_csv(path, index=False)
    grouped = {"path": "events.csv", "sequence_column": "patient", "time_column": "ts", "type_column": "code",
               "group_column": "visit"}
    with pytest.raises(ValueError, match="varies within 1 sequence"):
        load_split("event_table", grouped, tmp_path, "train")
    _write_table(path)
    with pytest.raises(ValueError, match="three values"):
        load_split("event_table", {**grouped, "fractions": [0.8, 0.2]}, tmp_path, "train")


def test_empty_t_obs_cell_means_the_last_event():
    nan = float("nan")
    df = pd.DataFrame(
        {"seq_id": [1, 1, 2, 2], "time": [0.0, 1.0, 0.0, 2.0], "type": [0, 1, 0, 0], "T": [5.0, 5.0, nan, nan]}
    )
    seqs, _ = sequences_from_dataframe(df, t_obs="T")
    assert [None if s.T_obs is None else float(s.T_obs) for s in seqs] == [5.0, None]

    rows = [{"seq_id": 1, "time": 1.0, "type": 0, "T": None}, {"seq_id": 1, "time": 2.0, "type": 0, "T": None}]
    (seq,), _ = sequences_from_records(rows, t_obs="T")
    assert seq.T_obs is None


def test_dataframe_round_trip_keeps_missing_t_obs():
    a = MVEventData(torch.tensor([1.0, 2.0]), torch.tensor([0, 1]), T_obs=3.0)
    b = MVEventData(torch.tensor([1.0]), torch.tensor([0]))
    for seqs in ([a, b], [b]):
        back, _ = sequences_from_dataframe(sequences_to_dataframe(seqs), t_obs="T_obs", types=[0, 1])
        assert [s.T_obs for s in back] == [s.T_obs for s in seqs]


def test_non_finite_t_obs_is_rejected():
    rows = [{"seq_id": 1, "time": 1.0, "type": 0, "T": float("inf")}]
    with pytest.raises(ValueError, match="non-finite"):
        sequences_from_records(rows, t_obs="T")

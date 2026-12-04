"""MEDS reader and the meds dataset type, on tiny synthetic fixtures."""

import sys
import warnings

import pytest
import torch

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from torchpp.data.meds import MedsVocabulary, read_meds  # noqa: E402
from torchpp.training.dataset_registry import DATASET_REGISTRY, load_split  # noqa: E402

pytestmark = pytest.mark.unit

DAY = 86400


def _ts(day, extra_s=0):
    return int((day * DAY + extra_s) * 1_000_000)


def _write(root, rows, splits, *, shards=2):
    """rows: (subject, time_us or None, code, value or None); split by position over ``shards`` files."""
    (root / "data" / "sub").mkdir(parents=True)
    (root / "metadata").mkdir()
    step = -(-len(rows) // shards)  # contiguous chunks: a subject's rows stay in order
    chunks = [rows[i * step:(i + 1) * step] for i in range(shards)]
    for i, chunk in enumerate(chunks):
        table = pa.table({
            "subject_id": pa.array([r[0] for r in chunk], pa.int64()),
            "time": pa.array([r[1] for r in chunk], pa.timestamp("us")),
            "code": pa.array([r[2] for r in chunk], pa.string()),
            "numeric_value": pa.array([r[3] for r in chunk], pa.float32()),
        })
        pq.write_table(table, root / "data" / "sub" / f"{i}.parquet")
    pq.write_table(
        pa.table({"subject_id": pa.array(list(splits), pa.int64()), "split": pa.array(list(splits.values()))}),
        root / "metadata" / "subject_splits.parquet",
    )


@pytest.fixture
def meds(tmp_path):
    root = tmp_path / "meds"
    rows = [
        # train subjects 1, 2; tuning 3; held_out 4 (HELDONLY appears only there)
        (1, None, "GENDER//F", None),
        (1, None, "HEIGHT", 170.5),
        (1, _ts(10), "A", None),
        (1, _ts(11), "B", None),
        (1, _ts(11), "A", None),  # tie with the B row above, row order B then A
        (1, _ts(13), "C", None),
        (2, None, "GENDER//M", None),
        (2, _ts(100), "A", None),
        (2, _ts(101, 43200), "A", None),
        (2, _ts(102), "B", None),
        (3, _ts(5), "B", None),
        (3, _ts(6), "A", None),
        (3, _ts(7), "HELDONLY", None),
        (4, _ts(1), "HELDONLY", None),
        (4, _ts(2), "A", None),
        (5, None, "GENDER//F", None),  # train subject with static rows only
    ]
    _write(root, rows, {1: "train", 2: "train", 3: "tuning", 4: "held_out", 5: "train"})
    return root


def test_round_trip_times_codes_and_ids(meds):
    seqs, vocab = read_meds(meds, split="train", keep_empty=False)
    assert vocab.codes == ["A", "B", "C"]
    assert [s.seq_id for s in seqs] == [1, 2]  # subject 5 has no timed events: dropped
    s1, s2 = seqs
    assert s1.time_points.dtype == torch.float64
    assert s1.time_points.tolist() == [0.0, 1.0, 1.0, 3.0]
    assert [vocab.codes[k] for k in s1.event_types.tolist()] == ["A", "B", "A", "C"]
    assert s1.T_obs == 3.0
    assert s2.time_points.tolist() == [0.0, 1.5, 2.0]
    assert vocab.counts == {"A": 4, "B": 2, "C": 1}


def test_ties_keep_row_order(meds):
    seqs, vocab = read_meds(meds, split="train")
    s1 = seqs[0]
    tied = [vocab.codes[k] for k in s1.event_types[1:3].tolist()]
    assert tied == ["B", "A"]


def test_vocabulary_from_train_only_counts_unknown(meds):
    _, vocab = read_meds(meds, split="train")
    assert "HELDONLY" not in vocab.codes
    seqs, v_held = read_meds(meds, split="held_out", vocabulary=vocab)
    assert v_held.codes == vocab.codes
    assert v_held.unknown_events == 1 and v_held.unknown_codes == ["HELDONLY"]
    assert [s.seq_id for s in seqs] == [4]
    assert seqs[0].time_points.tolist() == [1.0]  # time 0 is the first raw event (the dropped HELDONLY) one day earlier
    assert vocab.unknown_events == 0


def test_heldout_without_vocabulary_is_an_error(meds):
    with pytest.raises(ValueError, match="needs vocabulary"):
        read_meds(meds, split="held_out")
    with pytest.raises(ValueError, match="needs vocabulary"):
        read_meds(meds, split="tuning")


def test_split_none_builds_vocabulary_from_train_subjects(meds):
    seqs, vocab = read_meds(meds)
    assert vocab.codes == ["A", "B", "C"]  # HELDONLY from subjects 3, 4 is not in it
    assert [s.seq_id for s in seqs] == [1, 2, 3, 4]
    assert vocab.unknown_events == 2


def test_min_count_and_top_k(meds):
    _, v = read_meds(meds, split="train", min_code_count=2)
    assert v.codes == ["A", "B"]
    _, v = read_meds(meds, split="train", top_k_codes=1)
    assert v.codes == ["A"]
    _, v = read_meds(meds, split="train", codes=["B", "C", "HELDONLY"])
    assert v.codes == ["B", "C"]
    _, v = read_meds(meds, split="train", codes=["B", "C"], top_k_codes=1)
    assert v.codes == ["B"]


def test_static_rows_become_covariates(meds):
    seqs, vocab = read_meds(meds, split="train")
    assert vocab.static_codes == ["GENDER//F", "GENDER//M", "HEIGHT"]
    s1, s2 = seqs
    assert s1.covariates["static"].dtype == torch.float32
    assert s1.covariates["static"].tolist() == [1.0, 0.0, 170.5]  # presence = 1, numeric_value where present
    assert vocab.static_numeric == ["HEIGHT"]
    t = s2.covariates["static"].tolist()  # numeric static code absent -> NaN, presence codes -> 0 / 1
    assert t[:2] == [0.0, 1.0] and t[2] != t[2]
    seqs, vocab = read_meds(meds, split="train", static_codes="drop")
    assert seqs[0].covariates is None
    seqs, _ = read_meds(meds, split="tuning", vocabulary=vocab, static_codes="drop")
    assert seqs[0].covariates is None


def test_static_vocabulary_is_reused(meds):
    _, vocab = read_meds(meds, split="train")
    seqs, _ = read_meds(meds, split="tuning", vocabulary=vocab)
    t = seqs[0].covariates["static"].tolist()
    assert t[:2] == [0.0, 0.0] and t[2] != t[2]


def test_split_mapping_and_aliases(meds):
    _, vocab = read_meds(meds, split="train")
    a, _ = read_meds(meds, split="tuning", vocabulary=vocab)
    b, _ = read_meds(meds, split="val", vocabulary=vocab)
    assert [s.seq_id for s in a] == [s.seq_id for s in b] == [3]
    c, _ = read_meds(meds, split="test", vocabulary=vocab)
    assert [s.seq_id for s in c] == [4]
    d, _ = read_meds(meds, split="train", max_subjects=1)
    assert [s.seq_id for s in d] == [1]
    with pytest.raises(ValueError, match="split must be"):
        read_meds(meds, split="dev")


@pytest.mark.parametrize("unit,factor", [("seconds", DAY), ("minutes", 1440), ("hours", 24), ("days", 1), ("years", 1 / 365.25)])
def test_time_units(meds, unit, factor):
    seqs, _ = read_meds(meds, split="train", time_unit=unit)
    assert seqs[0].time_points[-1].item() == pytest.approx(3 * factor)
    assert seqs[1].time_points[1].item() == pytest.approx(1.5 * factor)
    with pytest.raises(ValueError, match="time_unit"):
        read_meds(meds, split="train", time_unit="weeks")


def test_absolute_time_warns_and_is_epoch_days(meds):
    with pytest.warns(UserWarning, match="float32"):
        seqs, _ = read_meds(meds, split="train", time_offset=None)
    assert seqs[0].time_points[0].item() == 10.0
    assert seqs[1].time_points[0].item() == 100.0


def test_empty_subjects_dropped_or_kept(meds):
    seqs, vocab = read_meds(meds, split="train")
    assert vocab.empty_subjects == 1 and 5 not in [s.seq_id for s in seqs]
    seqs, vocab = read_meds(meds, split="train", keep_empty=True)
    assert [s.seq_id for s in seqs] == [1, 2, 5]
    assert len(seqs[2].time_points) == 0
    assert seqs[2].covariates["static"].tolist()[:2] == [1.0, 0.0]
    assert seqs[2].T_obs is None


def test_missing_pyarrow_message(meds, monkeypatch):
    for name in [m for m in sys.modules if m == "pyarrow" or m.startswith("pyarrow.")]:
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match="pip install pyarrow"):
        read_meds(meds, split="train")


def test_registry_load_reuses_train_vocabulary(meds):
    assert "meds" in DATASET_REGISTRY
    cfg = {"root": str(meds), "min_code_count": 2}
    train = load_split("meds", cfg, meds.parent, "train")
    val = load_split("meds", cfg, meds.parent, "val")
    test = load_split("meds", cfg, meds.parent, "test")
    assert train.num_event_types == val.num_event_types == test.num_event_types == 2
    assert train.vocabulary.codes == val.vocabulary.codes == ["A", "B"]
    assert (len(train), len(val), len(test)) == (2, 1, 1)
    assert test.vocabulary.unknown_codes == ["HELDONLY"]
    assert train[0].seq_id == 1
    with pytest.raises(ValueError, match="Unknown key"):
        load_split("meds", {"root": str(meds), "bogus": 1}, meds.parent, "train")
    with pytest.raises(ValueError, match="dataset.root"):
        load_split("meds", {}, meds.parent, "train")


def test_vocabulary_as_plain_list(meds):
    seqs, vocab = read_meds(meds, split="tuning", vocabulary=["B", "A"])
    assert isinstance(vocab, MedsVocabulary) and vocab.codes == ["B", "A"]
    assert seqs[0].event_types.tolist() == [0, 1]


def _mini(tmp_path, rows, splits=None, name="m", **table_kw):
    root = tmp_path / name
    _write(root, rows, splits or {1: "train"}, shards=1)
    return root


def test_t_obs_is_last_raw_event_not_last_kept(tmp_path):
    rows = [(1, _ts(0), "A", None), (1, _ts(1), "A", None), (1, _ts(5), "RARE", None),
            (2, _ts(0), "A", None), (2, _ts(2), "A", None), (3, _ts(3), "RARE2", None)]
    root = _mini(tmp_path, rows, {1: "train", 2: "train", 3: "train"})
    seqs, vocab = read_meds(root, split="train", min_code_count=2, keep_empty=True)
    assert vocab.codes == ["A"]
    assert seqs[0].time_points.tolist() == [0.0, 1.0] and seqs[0].T_obs == 5.0
    assert seqs[1].T_obs == 2.0
    assert len(seqs[2].time_points) == 0 and seqs[2].T_obs == 0.0  # observed, nothing kept
    with pytest.warns(UserWarning, match="float32"):
        seqs, _ = read_meds(root, split="train", min_code_count=2, time_offset=None)
    assert seqs[0].T_obs == 5.0


def test_repeated_static_code_last_non_null_value_wins(tmp_path):
    rows = [(1, None, "H", 170.0), (1, None, "H", None), (1, None, "G", None), (1, None, "G", None),
            (1, _ts(1), "A", None), (2, None, "H", 150.0), (2, None, "H", 160.0), (2, _ts(1), "A", None),
            (3, _ts(1), "A", None)]
    root = _mini(tmp_path, rows, {1: "train", 2: "train", 3: "train"})
    seqs, vocab = read_meds(root, split="train")
    assert vocab.static_codes == ["G", "H"] and vocab.static_numeric == ["H"]
    assert seqs[0].covariates["static"].tolist() == [1.0, 170.0]
    assert seqs[1].covariates["static"].tolist()[1] == 160.0
    t = seqs[2].covariates["static"].tolist()
    assert t[0] == 0.0 and t[1] != t[1]


def test_time_types_tz_ns_and_dictionary_codes(tmp_path):
    root = tmp_path / "tz"
    (root / "data").mkdir(parents=True)
    (root / "metadata").mkdir()
    base_ns = 1_700_000_000 * 10**9
    table = pa.table({
        "subject_id": pa.array([1, 1], pa.int32()),
        "time": pa.array([base_ns, base_ns + 86400 * 10**9], pa.timestamp("ns", tz="Europe/Berlin")),
        "code": pa.array(["A", "B"]).dictionary_encode(),
    })
    pq.write_table(table, root / "data" / "0.parquet")
    with pytest.warns(UserWarning, match="subject_splits"):
        seqs, vocab = read_meds(root)
    assert vocab.codes == ["A", "B"]
    assert seqs[0].time_points.tolist() == [0.0, 1.0] and seqs[0].event_types.tolist() == [0, 1]


def test_cache_invalidated_when_files_change(tmp_path):
    root = _mini(tmp_path, [(1, _ts(0), "A", None), (1, _ts(1), "A", None)])
    cfg = {"root": str(root)}
    first = load_split("meds", cfg, tmp_path, "train")
    assert first[0].time_points.tolist() == [0.0, 1.0]
    import os
    import shutil

    shutil.rmtree(root)
    _write(root, [(1, _ts(0), "A", None), (1, _ts(4), "A", None)], {1: "train"}, shards=1)
    for f in root.rglob("*.parquet"):
        os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))
    assert load_split("meds", cfg, tmp_path, "train")[0].time_points.tolist() == [0.0, 4.0]


def test_dataset_accepts_time_offset_and_keep_empty(meds):
    cfg = {"root": str(meds), "keep_empty": True}
    assert len(load_split("meds", cfg, meds.parent, "train")) == 3
    from torchpp.data.meds import clear_meds_cache

    clear_meds_cache()
    with pytest.warns(UserWarning, match="float32"):
        ds = load_split("meds", {"root": str(meds), "time_offset": None}, meds.parent, "train")
    assert ds[0].time_points[0].item() == 10.0


def test_unrecognised_split_label_is_logged(tmp_path, caplog):
    root = _mini(tmp_path, [(1, _ts(0), "A", None), (2, _ts(0), "A", None)], {1: "train", 2: "validation"})
    with caplog.at_level("WARNING"):
        read_meds(root, split="train")
    assert "validation" in caplog.text


def test_directory_without_parquet_files_gives_a_file_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_split("meds", {"root": str(tmp_path)}, "/", "train")

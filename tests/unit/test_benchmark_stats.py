"""Benchmark comparability: evaluation protocol id, per-sequence log-likelihoods, paired comparison."""

import json

import numpy as np
import pytest
import torch

from torchpp.benchmark import paired_comparison, run_benchmark, summarize, summary_markdown
from torchpp.utils.event_data import MVEventData, TokenRoles

D = 2
TRAINING = {"num_steps": 4, "eval_freq": 2, "batch_size": 8}


def _sequences(n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        k = int(torch.randint(3, 9, (1,), generator=g))
        times = torch.sort(torch.rand(k, generator=g, dtype=torch.float64) * 5.0).values
        out.append(MVEventData(times, torch.randint(0, D, (k,), generator=g), T_obs=5.0))
    return out


def _loader():
    return _sequences(24, 0), _sequences(8, 1), _sequences(8, 2), D


def _run(out, models=("poisson",), seeds=(0,), **kw):
    return run_benchmark(list(models), {"toy": _loader}, seeds, training=TRAINING, out_dir=out, verbose=False, **kw)


def test_run_records_carry_protocol_id(tmp_path):
    res = _run(tmp_path, ["poisson", "const_exp_hawkes"])
    ids = {r["eval_protocol"] for r in res.runs}
    assert len(ids) == 1 and len(next(iter(ids))) == 10
    assert all(row["eval_protocol"] in ids for row in res.summary)
    assert next(iter(ids)) in res.markdown
    # a different evaluation method changes it; seed, defaults spelled out and eval_batch_size do not
    other = _run(tmp_path / "b", ["poisson"], seeds=(1,), eval={"method": "per_prefix"})
    assert other.runs[0]["eval_protocol"] not in ids
    same = _run(tmp_path / "c", ["poisson"], seeds=(1,), eval={"method": "auto", "eval_batch_size": 3})
    assert same.runs[0]["eval_protocol"] in ids


def test_protocol_id_depends_on_roles():
    from torchpp.benchmark import DatasetEntry, _eval_protocol

    ds = DatasetEntry(name="toy", loader=_loader)
    tr, va, te, d = _loader()
    a = _eval_protocol(ds, {}, (tr, va, te, d, False, TokenRoles()))
    b = _eval_protocol(ds, {}, (tr, va, te, d, False, TokenRoles(ignored_types=(1,))))
    assert a != b and a == _eval_protocol(ds, {}, (tr, va, te, d, False, TokenRoles()))


def test_markdown_notes_mixed_protocols():
    base = {"dataset": "d", "n_ok": 1, "n_failed": 0}
    rows = [{**base, "model": "a", "eval_protocol": "aaaaaaaaaa", "ll_per_event_mean": 1.0, "ll_per_event_sd": 0.0},
            {**base, "model": "b", "eval_protocol": "bbbbbbbbbb", "ll_per_event_mean": 1.0, "ll_per_event_sd": 0.0}]
    md = summary_markdown(rows)
    assert "mixes evaluation protocols" in md
    assert "mixes" not in summary_markdown(rows[:1])
    (row,) = summarize([{"model": "m", "dataset": "d", "status": "ok", "n_params": 1, "fit_seconds": 1.0,
                         "metrics": {"x": 1.0}, "eval_protocol": "abc"}])
    assert row["eval_protocol"] == "abc"


@pytest.mark.parametrize("model", ["poisson", "const_exp_hawkes"])
def test_per_sequence_sums_match_ll_per_event(tmp_path, model):
    res = _run(tmp_path, [model], seeds=(0,))
    rec = res.runs[0]
    data = json.loads((tmp_path / "per_sequence" / f"{rec['run_id']}.json").read_text())
    ll, n = np.array(data["ll_seq"]), np.array(data["n_seq"])
    assert len(ll) == len(n) == 8
    assert ll.sum() / n.sum() == pytest.approx(rec["metrics"]["ll_per_event"], abs=1e-6)
    assert n.sum() == rec["metrics"]["num_scored_events"]
    assert data["eval_protocol"] == rec["eval_protocol"]


def test_no_sidecar_without_out_dir():
    res = run_benchmark(["poisson"], {"toy": _loader}, (0,), training=TRAINING, verbose=False)
    assert res.runs[0]["status"] == "ok" and "_per_sequence" not in res.runs[0]


def _fake_dir(out, models, protocol="p"):
    """models: {name: {seed: (ll_seq, n_seq)}}."""
    (out / "per_sequence").mkdir(parents=True)
    lines = []
    for name, seeds in models.items():
        for s, (ll, n) in seeds.items():
            rid = f"{name}{s}"
            rec = {"run_id": rid, "model": name, "dataset": "d", "seed": s, "status": "ok", "eval_protocol": protocol}
            lines.append(json.dumps(rec))
            (out / "per_sequence" / f"{rid}.json").write_text(json.dumps({**rec, "ll_seq": ll, "n_seq": n}))
    (out / "runs.jsonl").write_text("\n".join(lines) + "\n")


def test_paired_comparison_exact_mean_difference(tmp_path):
    n = [2, 3, 5, 10]
    _fake_dir(tmp_path, {"a": {0: ([-1.0, -2.0, -3.0, -4.0], n), 1: ([-3.0, -2.0, -5.0, -4.0], n)},
                         "b": {0: ([-2.0, -2.0, -6.0, -5.0], n), 1: ([-2.0, -4.0, -6.0, -5.0], n)}})
    r = paired_comparison(tmp_path, model_a="a", model_b="b", dataset="d")
    # seed-averaged a: [-2,-2,-4,-4]; b: [-2,-3,-6,-5]; diff [0,1,2,1] -> 4/20
    assert r["mean_diff"] == pytest.approx(0.2)
    assert r["frac_a_better"] == pytest.approx(0.75)
    assert (r["n_seeds_a"], r["n_seeds_b"], r["n_sequences"], r["n_events"]) == (2, 2, 4, 20)
    assert r["seed_diffs"] == {0: pytest.approx(5 / 20), 1: pytest.approx(3 / 20)}
    assert r["ci95"][0] <= r["mean_diff"] <= r["ci95"][1]


def test_identical_models_give_zero_and_ci_contains_zero(tmp_path):
    ll = list(np.random.default_rng(0).normal(-3, 1, 30))
    n = [4] * 30
    _fake_dir(tmp_path, {"a": {0: (ll, n)}, "b": {0: (ll, n)}})
    r = paired_comparison(tmp_path, model_a="a", model_b="b", dataset="d")
    assert r["mean_diff"] == 0.0 and r["ci95"][0] <= 0.0 <= r["ci95"][1] and r["frac_a_better"] == 0.0


def test_bootstrap_is_deterministic_by_seed(tmp_path):
    g = np.random.default_rng(1)
    n = [3] * 25
    _fake_dir(tmp_path, {"a": {0: (list(g.normal(-3, 1, 25)), n)}, "b": {0: (list(g.normal(-3.2, 1, 25)), n)}})
    kw = dict(model_a="a", model_b="b", dataset="d")
    r1, r2 = paired_comparison(tmp_path, **kw, seed=5), paired_comparison(tmp_path, **kw, seed=5)
    r3 = paired_comparison(tmp_path, **kw, seed=6)
    assert r1["ci95"] == r2["ci95"] and r1["ci95"] != r3["ci95"]
    assert r1["mean_diff"] == r3["mean_diff"]


def test_paired_comparison_rejects_mismatched_splits(tmp_path):
    _fake_dir(tmp_path / "x", {"a": {0: ([-1.0, -2.0], [2, 3])}, "b": {0: ([-1.0, -2.0], [2, 4])}})
    with pytest.raises(ValueError, match="scored-event counts"):
        paired_comparison(tmp_path / "x", model_a="a", model_b="b", dataset="d")
    _fake_dir(tmp_path / "y", {"a": {0: ([-1.0, -2.0], [2, 3])}, "b": {0: ([-1.0], [2])}})
    with pytest.raises(ValueError, match="differ in length"):
        paired_comparison(tmp_path / "y", model_a="a", model_b="b", dataset="d")


def test_paired_comparison_on_real_runs(tmp_path):
    _run(tmp_path, ["poisson", "const_exp_hawkes"], seeds=(0, 1))
    r = paired_comparison(tmp_path, model_a="const_exp_hawkes", model_b="poisson", dataset="toy", num_bootstrap=50)
    assert r["n_seeds_a"] == r["n_seeds_b"] == 2 and r["n_sequences"] == 8
    assert np.isfinite(r["mean_diff"]) and set(r["seed_diffs"]) == {0, 1}


def test_protocol_ignores_paths_and_train_limits_but_sees_test_data():
    from torchpp.benchmark import DatasetEntry, _eval_protocol

    tr, va, te, d = _loader()
    splits = (tr, va, te, d, False, TokenRoles())
    ds = lambda **cfg: DatasetEntry(name="t", dataset_type="event_table", cfg=cfg)  # noqa: E731
    base = _eval_protocol(ds(path="/a/x.csv", limit_train_size=5), {}, splits)
    assert base == _eval_protocol(ds(path="/b/x.csv", limit_train_size=9, limit_val_size=1), {}, splits)
    assert base != _eval_protocol(ds(path="/a/x.csv", limit_test_size=9), {}, splits)
    other_test = _sequences(8, 99)
    assert base != _eval_protocol(ds(path="/a/x.csv", limit_train_size=5), {}, (tr, va, other_test, d, False, TokenRoles()))


def test_paired_comparison_raises_on_ambiguous_runs(tmp_path):
    n = [2, 3]
    _fake_dir(tmp_path, {"a": {0: ([-1.0, -2.0], n)}, "b": {0: ([-1.0, -2.0], n)}})
    extra = {"run_id": "a0-other", "model": "a", "dataset": "d", "seed": 0, "status": "ok", "eval_protocol": "p"}
    with (tmp_path / "runs.jsonl").open("a") as f:
        f.write(json.dumps(extra) + "\n")
    (tmp_path / "per_sequence" / "a0-other.json").write_text(json.dumps({**extra, "ll_seq": [0.0, 0.0], "n_seq": n}))
    with pytest.raises(ValueError, match="several finished runs"):
        paired_comparison(tmp_path, model_a="a", model_b="b", dataset="d")


def test_paired_comparison_argument_and_partial_seeds(tmp_path):
    n = [2, 3]
    _fake_dir(tmp_path, {"a": {0: ([-1.0, -2.0], n), 1: ([-1.0, -2.0], n), 2: ([-1.0, -2.0], n)},
                         "b": {0: ([-2.0, -2.0], n), 1: ([-2.0, -2.0], n)}})
    with pytest.raises(ValueError, match="num_bootstrap"):
        paired_comparison(tmp_path, model_a="a", model_b="b", dataset="d", num_bootstrap=0)
    r = paired_comparison(tmp_path, model_a="a", model_b="b", dataset="d", num_bootstrap=20)
    assert set(r["seed_diffs"]) == {0, 1} and (r["n_seeds_a"], r["n_seeds_b"]) == (3, 2)


def test_failed_per_sequence_pass_or_write_keeps_run_ok(tmp_path, monkeypatch):
    import torchpp.benchmark as bm

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(bm, "_per_sequence_ll", boom)
    with pytest.warns(UserWarning, match="per-sequence"):
        res = _run(tmp_path / "x")
    assert res.runs[0]["status"] == "ok" and not (tmp_path / "x" / "per_sequence").exists()
    monkeypatch.undo()
    monkeypatch.setattr(bm, "_write_per_sequence", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.warns(UserWarning, match="could not write"):
        res = _run(tmp_path / "y")
    assert res.runs[0]["status"] == "ok"


def test_split_fingerprint_handles_missing_t_obs():
    from torchpp.benchmark import _split_fingerprint

    a = MVEventData(torch.tensor([0.5, 1.0]), torch.tensor([0, 0]))
    b = MVEventData(torch.tensor([0.5, 1.0]), torch.tensor([0, 0]), T_obs=2.0)
    assert _split_fingerprint([a]) != _split_fingerprint([b])
    assert _split_fingerprint([a]) == _split_fingerprint([MVEventData(torch.tensor([0.5, 1.0]), torch.tensor([0, 0]))])


def test_protocol_version_changes_the_id(tmp_path, monkeypatch):
    import torchpp.benchmark as benchmark

    base = _run(tmp_path / "a").runs[0]["eval_protocol"]
    monkeypatch.setattr(benchmark, "EVAL_PROTOCOL_VERSION", benchmark.EVAL_PROTOCOL_VERSION + 1)
    assert _run(tmp_path / "b").runs[0]["eval_protocol"] != base


def test_paired_comparison_rejects_runs_of_different_settings_with_disjoint_seeds(tmp_path):
    n = [2, 3]
    _fake_dir(tmp_path, {"a": {0: ([-1.0, -2.0], n)}, "b": {0: ([-1.0, -2.0], n)}})
    lines = []
    for rec in map(json.loads, (tmp_path / "runs.jsonl").read_text().splitlines()):
        lines.append(json.dumps({**rec, "config": {"seed": rec["seed"], "lr": 0.1}}))
    extra = {"run_id": "a7", "model": "a", "dataset": "d", "seed": 7, "status": "ok", "eval_protocol": "p",
             "config": {"seed": 7, "lr": 0.001}}
    (tmp_path / "runs.jsonl").write_text("\n".join(lines + [json.dumps(extra)]) + "\n")
    (tmp_path / "per_sequence" / "a7.json").write_text(json.dumps({**extra, "ll_seq": [0.0, 0.0], "n_seq": n}))
    with pytest.raises(ValueError, match="different settings"):
        paired_comparison(tmp_path, model_a="a", model_b="b", dataset="d")
    # the same settings over disjoint seeds still pair
    extra["config"]["lr"] = 0.1
    (tmp_path / "runs.jsonl").write_text("\n".join(lines + [json.dumps(extra)]) + "\n")
    assert paired_comparison(tmp_path, model_a="a", model_b="b", dataset="d", num_bootstrap=5)["n_seeds_a"] == 2

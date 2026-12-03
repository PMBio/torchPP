"""Benchmark runner: runs, resume, failure recording, aggregation, determinism."""

import json

import pytest
import torch

import torchpp.benchmark as bm
from torchpp.benchmark import model_family, run_benchmark, summarize
from torchpp.utils.event_data import MVEventData

D = 2


def _sequences(n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        k = int(torch.randint(3, 9, (1,), generator=g))
        times = torch.sort(torch.rand(k, generator=g, dtype=torch.float64) * 5.0).values
        types = torch.randint(0, D, (k,), generator=g)
        out.append(MVEventData(times, types, T_obs=5.0))
    return out


def _loader():
    return _sequences(24, 0), _sequences(8, 1), _sequences(8, 2), D


TRAINING = {"num_steps": 4, "eval_freq": 2, "batch_size": 8}


def _run(tmp_path, models, seeds=(0, 1), **kw):
    return run_benchmark(models, {"toy": _loader}, seeds, training=TRAINING, out_dir=tmp_path, verbose=False, **kw)


def test_runs_write_records_and_summary(tmp_path):
    result = _run(tmp_path, ["poisson", "const_exp_hawkes"])
    assert [r["status"] for r in result.runs] == ["ok"] * 4
    assert {(r["model"], r["n_ok"]) for r in result.summary} == {("poisson", 2), ("const_exp_hawkes", 2)}
    lines = (tmp_path / "runs.jsonl").read_text().splitlines()
    assert len(lines) == 4
    rec = json.loads(lines[0])
    assert {"run_id", "metrics", "fit_seconds", "n_params", "config"} <= set(rec)
    assert "ll_per_event" in rec["metrics"]
    assert (tmp_path / "summary.csv").exists()
    md = (tmp_path / "summary.md").read_text()
    assert "| poisson |" in md and "± " in md


def test_resume_skips_finished_runs(tmp_path):
    _run(tmp_path, ["poisson"])
    before = (tmp_path / "runs.jsonl").read_text()
    again = _run(tmp_path, ["poisson"])
    assert (tmp_path / "runs.jsonl").read_text() == before
    assert len(again.runs) == 2 and all(r["status"] == "ok" for r in again.runs)
    _run(tmp_path, ["poisson"], seeds=(0, 1, 2))  # a new seed is run, the others are skipped
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 3


def test_changed_code_reruns(tmp_path, monkeypatch):
    import torchpp.benchmark as bm

    monkeypatch.setattr(bm, "_code_version", lambda: "commit-a")
    _run(tmp_path, ["poisson"], seeds=(0,))
    monkeypatch.setattr(bm, "_code_version", lambda: "commit-b")
    _run(tmp_path, ["poisson"], seeds=(0,))
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 2


def test_failures_are_recorded_not_fatal(tmp_path):
    models = {"poisson": {}, "broken": {"model_type": "spline_poisson", "arch": {"baseline": {"num_knot": 3}}}}
    result = _run(tmp_path, models, seeds=(0,))
    status = {r["model"]: r["status"] for r in result.runs}
    assert status == {"poisson": "ok", "broken": "failed"}
    failed = next(r for r in result.runs if r["model"] == "broken")
    assert "num_knot" in failed["error"]
    row = next(r for r in result.summary if r["model"] == "broken")
    assert row["n_ok"] == 0 and row["n_failed"] == 1
    assert "failed" in result.markdown
    # a failed run is retried on resume
    _run(tmp_path, models, seeds=(0,))
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 3


def test_same_seed_same_numbers(tmp_path):
    a = _run(tmp_path / "a", ["neural_poisson"], seeds=(3,), resume=False)
    b = _run(tmp_path / "b", ["neural_poisson"], seeds=(3,), resume=False)
    assert a.runs[0]["metrics"] == b.runs[0]["metrics"]


def test_summary_mean_and_sd():
    runs = [
        {"model": "m", "dataset": "d", "status": "ok", "n_params": 1, "fit_seconds": 1.0, "metrics": {"x": 1.0}},
        {"model": "m", "dataset": "d", "status": "ok", "n_params": 1, "fit_seconds": 3.0, "metrics": {"x": 3.0}},
        {"model": "m", "dataset": "d", "status": "failed"},
    ]
    (row,) = summarize(runs)
    assert row["x_mean"] == pytest.approx(2.0) and row["x_sd"] == pytest.approx(2**0.5)
    assert (row["n_ok"], row["n_failed"]) == (2, 1)


def test_model_family():
    assert model_family("const_exp_hawkes") == "classical"
    assert model_family("hawkes") == "classical"
    assert model_family("thp") == "neural"
    assert model_family("inhibitive_spline_mlp_hawkes") == "neural"


def test_code_version_falls_back_to_the_package_version_when_not_tracked(monkeypatch):
    """A package that merely sits inside some other git repository is keyed by its version."""
    import subprocess

    import torchpp

    def fake_run(cmd, **kwargs):
        if "ls-files" in cmd and "--error-unmatch" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        raise AssertionError("no other git call expected")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert bm._code_version() == f"torchpp-{torchpp.__version__}"


def test_code_version_includes_untracked_source_files(monkeypatch, tmp_path):
    """An untracked module under torchpp/ changes the key like an uncommitted edit."""
    import subprocess
    from pathlib import Path

    root = Path(bm.__file__).resolve().parent.parent
    calls = {"untracked": []}

    class Done:
        def __init__(self, out):
            self.stdout = out

    def fake_run(cmd, **kwargs):
        if "--error-unmatch" in cmd:
            return Done("torchpp/__init__.py\n")
        if "rev-parse" in cmd:
            return Done("a" * 40 + "\n")
        if "diff" in cmd:
            return Done("")
        if "--others" in cmd:
            return Done("\n".join(calls["untracked"]))
        raise AssertionError(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    clean = bm._code_version()
    assert clean == "a" * 40
    calls["untracked"] = ["torchpp/__init__.py"]  # any existing .py stands in for a new module
    assert bm._code_version().startswith("a" * 40 + "+")
    assert (root / "torchpp" / "__init__.py").is_file()


def test_summary_covers_every_run_of_this_code_in_the_directory(tmp_path):
    """A benchmark built over several calls gets one table, with the number of seeds per cell."""
    _run(tmp_path, ["poisson"], seeds=(0, 1))
    res = _run(tmp_path, ["const_exp_hawkes"], seeds=(0,))
    names = {r["model"] for r in res.summary}
    assert names == {"poisson", "const_exp_hawkes"}
    md = (tmp_path / "summary.md").read_text()
    assert "(n=2)" in md and "(n=1)" in md


def test_unknown_eval_keys_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="compute_marginals"):
        _run(tmp_path, ["poisson"], eval={"grid_points_per_unit_time": 50})


def _fake_run(seed, metrics, **extra):
    return {"model": "m", "dataset": "d", "seed": seed, "status": "ok", "n_params": 1, "fit_seconds": 1.0,
            "metrics": metrics, "config": {"seed": seed}, **extra}


def test_summary_counts_finite_values_per_metric():
    runs = [_fake_run(0, {"ll_per_event": float("nan"), "ks_stat": 0.1}),
            _fake_run(1, {"ll_per_event": float("-inf")}),
            _fake_run(2, {"ll_per_event": -1.5})]
    (row,) = summarize(runs)
    assert row["n_ok"] == 3 and row["ll_per_event_n"] == 1 and row["ks_stat_n"] == 1
    assert row["ll_per_event_mean"] == -1.5
    md = bm.summary_markdown([row], metrics=["ll_per_event"])
    assert "-1.5000 (n=1)" in md and "n=3" not in md
    runs[0]["metrics"]["ll_per_event"] = -0.5
    (row,) = summarize(runs)
    assert row["ll_per_event_n"] == 2
    assert "(n=2)" in bm.summary_markdown([row], metrics=["ll_per_event"])


def test_resume_survives_a_truncated_last_line(tmp_path):
    _run(tmp_path, ["poisson"], seeds=(0,))
    runs = tmp_path / "runs.jsonl"
    runs.write_text(runs.read_text() + '{"run_id": "abc", "model": "poi')
    with pytest.warns(UserWarning, match="not valid JSON"):
        result = _run(tmp_path, ["poisson"], seeds=(0, 1))
    assert [r["status"] for r in result.runs] == ["ok", "ok"]
    records = [json.loads(line) for line in runs.read_text().splitlines()[-1:]]  # the appended record is intact
    assert records[0]["seed"] == 1 and records[0]["status"] == "ok"
    with pytest.warns(UserWarning, match="not valid JSON"):
        assert len(bm._read_runs(runs)) == 2

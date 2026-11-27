"""Opt-in goodness-of-fit metrics of the benchmark runner."""

import json
import math

import pytest

import torchpp.benchmark as bm
from torchpp.benchmark import GOF_METRICS, run_benchmark, summary_markdown

from .test_benchmark import TRAINING, _loader

pytestmark = pytest.mark.unit


def _run(tmp_path=None, **kw):
    return run_benchmark(["poisson"], {"toy": _loader}, (0,), training=TRAINING, out_dir=tmp_path,
                         verbose=False, **kw)


def test_gof_writes_finite_scalar_metrics(tmp_path):
    result = _run(tmp_path, eval={"gof": True})
    rec = result.runs[0]
    assert rec["status"] == "ok"
    for key in GOF_METRICS:
        assert math.isfinite(rec["metrics"][key]), key
    json.loads((tmp_path / "runs.jsonl").read_text())  # scalars only, serialisable
    assert "### gof_ks_D" in result.markdown and "### mark_mrr" in result.markdown


def test_gof_off_leaves_records_unchanged():
    base = _run()
    off = _run(eval={"gof": False})
    on = _run(eval={"gof": {"max_events": 20, "per_type": False}})
    assert off.runs[0]["run_id"] == base.runs[0]["run_id"]
    assert set(off.runs[0]["metrics"]) == set(base.runs[0]["metrics"])
    assert not set(GOF_METRICS) & set(base.runs[0]["metrics"])
    assert on.runs[0]["eval_protocol"] == base.runs[0]["eval_protocol"]
    assert on.runs[0]["run_id"] != base.runs[0]["run_id"]
    assert "gof_ks_D" not in base.markdown


def test_invalid_gof_options_raise():
    with pytest.raises(ValueError, match="unknown gof options"):
        _run(eval={"gof": {"bogus": 1}})
    with pytest.raises(ValueError, match="bool or a dict"):
        _run(eval={"gof": "yes"})


def test_gof_failure_warns_and_keeps_run_ok(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("nope")

    monkeypatch.setattr(bm, "gof_time_rescaling", boom)
    with pytest.warns(UserWarning, match="goodness-of-fit evaluation failed"):
        result = _run(eval={"gof": True})
    rec = result.runs[0]
    assert rec["status"] == "ok" and "ll_per_event" in rec["metrics"]
    assert not set(GOF_METRICS) & set(rec["metrics"])

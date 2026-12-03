"""Random-search tuning: determinism, validation-only scoring, resume, best pick, benchmark integration."""

import json

import pytest
import torch

import torchpp.benchmark as bm
from torchpp.benchmark import default_space, run_benchmark, tune
from torchpp.utils.event_data import MVEventData

D = 2
TRAINING = {"num_steps": 4, "eval_freq": 2, "batch_size": 8}
SPACE = {"training.learning_rate": ("log_uniform", 1e-3, 1e-1)}
pytestmark = pytest.mark.unit


def _sequences(n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        k = int(torch.randint(3, 9, (1,), generator=g))
        times = torch.sort(torch.rand(k, generator=g, dtype=torch.float64) * 5.0).values
        out.append(MVEventData(times, torch.randint(0, D, (k,), generator=g), T_obs=5.0))
    return out


class _Poisoned(list):
    """A split that fails on any access."""

    def _no(self, *a, **k):
        raise AssertionError("test split was touched")

    __iter__ = __len__ = __getitem__ = _no


def _loader():
    return _sequences(24, 0), _sequences(8, 1), _sequences(8, 2), D


def _poisoned_loader():
    return _sequences(24, 0), _sequences(8, 1), _Poisoned(), D


def _tune(**kw):
    kw.setdefault("space", SPACE)
    kw.setdefault("num_trials", 3)
    kw.setdefault("training", TRAINING)
    return tune("poisson", _loader, **kw)


def test_sampling_deterministic_and_prefix_stable():
    space = {"training.learning_rate": ("log_uniform", 1e-3, 1e-1), "training.weight_decay": ("uniform", 0.0, 1.0),
             "arch.k": ("int", 2, 5), "training.batch_size": ("choice", [8, 16])}
    a = bm._sample_trials(bm._validate_space(space), 6, seed=3)
    assert a == bm._sample_trials(bm._validate_space(space), 6, seed=3)
    assert a[:3] == bm._sample_trials(bm._validate_space(space), 3, seed=3)
    assert a != bm._sample_trials(bm._validate_space(space), 6, seed=4)
    for c in a:
        assert 1e-3 <= c["training.learning_rate"] <= 1e-1 and 0 <= c["training.weight_decay"] <= 1
        assert c["arch.k"] in (2, 3, 4, 5) and c["training.batch_size"] in (8, 16)


def test_tune_never_touches_test_split(monkeypatch):
    calls = []
    real = bm.evaluate_tpp
    monkeypatch.setattr(bm, "evaluate_tpp", lambda *a, **k: calls.append(1) or real(*a, **k))
    res = tune("poisson", _poisoned_loader, space=SPACE, num_trials=2, training=TRAINING)
    assert len(res.trials) == 2 and not calls


def test_best_config_has_best_val_score():
    res = _tune(num_trials=4)
    scores = [t["score"] for t in res.trials]
    assert res.best_score == max(scores)
    assert res.best_config == res.trials[scores.index(max(scores))]["config"]
    assert res.best_config == _tune(num_trials=4).best_config  # deterministic end to end


def test_resume_reuses_trials(tmp_path, monkeypatch):
    first = _tune(out_dir=tmp_path)
    (path,) = list((tmp_path / "tuning").glob("poisson_*_*.jsonl"))
    assert len(path.read_text().splitlines()) == 3
    fits = []
    real = bm._fit_trial
    monkeypatch.setattr(bm, "_fit_trial", lambda *a, **k: fits.append(1) or real(*a, **k))
    again = _tune(out_dir=tmp_path)
    assert not fits and again.best_config == first.best_config
    more = _tune(out_dir=tmp_path, num_trials=5)  # extends, reusing the first three
    assert len(fits) == 2 and more.trials[:3] == first.trials
    assert len(path.read_text().splitlines()) == 5
    _tune(out_dir=tmp_path, training={"num_steps": 6, "eval_freq": 2, "batch_size": 8})
    # changed training settings: stored trials are not reused (nothing stale is returned)
    assert len(fits) == 5


def test_run_benchmark_tune_marks_records(tmp_path):
    res = run_benchmark(["poisson"], {"toy": _loader}, (0, 1), training=TRAINING, out_dir=tmp_path, verbose=False,
                        tune={"num_trials": 2, "space": SPACE, "seed": 5})
    plain = run_benchmark(["poisson"], {"toy": _loader}, (0,), training=TRAINING, out_dir=tmp_path / "p", verbose=False)
    assert all(r["status"] == "ok" and r["tuned"] and r["num_trials"] == 2 and r["tune_seed"] == 5 for r in res.runs)
    assert len({r["space_hash"] for r in res.runs}) == 1
    lr = res.runs[0]["tuned_config"]["training.learning_rate"]
    assert res.runs[0]["config"]["training"]["learning_rate"] == lr
    assert res.runs[0]["eval_protocol"] == plain.runs[0]["eval_protocol"]
    assert [r["model"] for r in res.summary] == ["poisson (tuned)"] and res.summary[0]["n_ok"] == 2
    assert "poisson (tuned)" in res.markdown and "tuned" not in plain.markdown
    stored = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert all(r["tuned"] for r in stored)
    # resume: nothing re-run
    again = run_benchmark(["poisson"], {"toy": _loader}, (0, 1), training=TRAINING, out_dir=tmp_path, verbose=False,
                          tune={"num_trials": 2, "space": SPACE, "seed": 5})
    assert [r["run_id"] for r in again.runs] == [r["run_id"] for r in res.runs]


@pytest.mark.parametrize("space", [
    {}, {"lr": ("log_uniform", 0.0, 1.0)}, {"lr": ("uniform", 1.0, 0.5)}, {"lr": ("nope", 1, 2)},
    {"lr": ("choice", [])}, {"lr": ("int", 1.5, 3)}, {"training": ("uniform", 0, 1)}, {"lr": ("uniform", 0)},
])
def test_invalid_space_raises(space):
    with pytest.raises(ValueError):
        tune("poisson", _loader, space=space, num_trials=1, training=TRAINING)


def test_invalid_tune_options():
    with pytest.raises(ValueError):
        run_benchmark(["poisson"], {"toy": _loader}, training=TRAINING, verbose=False, tune={"num_trials": 0})
    with pytest.raises(ValueError):
        run_benchmark(["poisson"], {"toy": _loader}, training=TRAINING, verbose=False, tune={"trials": 3})


def test_default_space_per_family():
    assert set(default_space("poisson")) == {"training.learning_rate"}
    assert set(default_space("neural_spline")) == {"training.learning_rate", "training.weight_decay"}


def test_apply_config_sets_nested_arch_fields_without_mutating_the_entry():
    entry = bm.ModelEntry("t", "thp", arch={"encoder": {"n_layers": 1}})
    out = bm._apply_config(entry, {"arch.encoder.dropout": 0.2, "arch.encoder.n_layers": 2, "arch.seed": 3,
                                   "arch.baseline.num_knots": 7, "training.learning_rate": 0.5})
    assert out.arch == {"encoder": {"n_layers": 2, "dropout": 0.2}, "seed": 3, "baseline": {"num_knots": 7}}
    assert entry.arch == {"encoder": {"n_layers": 1}} and out.training == {"learning_rate": 0.5}


def test_tune_over_a_nested_arch_field():
    space = {"arch.baseline.num_knots": ("int", 3, 5)}
    res = tune("spline_poisson", _loader, space=space, num_trials=2, training=TRAINING)
    assert [t["status"] for t in res.trials] == ["ok", "ok"]
    assert all(3 <= t["config"]["arch.baseline.num_knots"] <= 5 for t in res.trials)

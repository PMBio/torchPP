"""``torchpp.experiment``: the run pipeline used by ``train.py``, ``evaluate.py`` and the benchmark."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

import torchpp.experiment as experiment
from torchpp.training.config import EvalConfig, FitConfig
from torchpp.training.config_utils import load_config

pd = pytest.importorskip("pandas")

REPO = Path(__file__).resolve().parents[2]


def _write_table(path: Path, n: int = 30) -> None:
    g = torch.Generator().manual_seed(0)
    rows = []
    for i in range(n):
        t = 1000.0 + torch.rand(6, generator=g).mul(2).cumsum(0)
        rows += [{"patient": f"p{i}", "ts": tt, "code": "ABC"[j % 3]} for j, tt in enumerate(t.tolist())]
    pd.DataFrame(rows).to_csv(path, index=False)


def _config(tmp_path: Path, *extra: str) -> FitConfig:
    _write_table(tmp_path / "events.csv")
    argv = [
        "-c", "default_fit", "-c", "model/const_exp_hawkes", "dataset_type=event_table",
        f"dataset.path={tmp_path / 'events.csv'}", "dataset.sequence_column=patient", "dataset.time_column=ts",
        "dataset.type_column=code", "training.num_steps=6", "training.eval_freq=3", "arch.seed=0",
        "eval.compute_marginal_type=false", f"save.path={tmp_path / 'm.pth'}", "device=cpu", "stats.enable=false",
        *extra,
    ]
    return load_config(FitConfig, argv=argv, configs_dir=REPO / "configs")


def test_run_fit_without_likelihood_writes_loss_only(tmp_path, capsys):
    outcome = experiment.run_fit(_config(tmp_path, "-c", "model/ufm_tpp"), tmp_path)
    out = capsys.readouterr().out
    metrics = json.loads(outcome.metrics_path.read_text())
    assert not outcome.has_likelihood and outcome.test_metrics is None
    assert "best_val_ll" not in metrics and metrics["best_val_loss"] == outcome.result.best_val_loss
    assert metrics["test"] is None and "Skipping the test evaluation" in out and "LL" not in out


def test_eval_options_maps_the_eval_config():
    cfg = EvalConfig(limit_test_size=None, compute_marginal_type=False, eval_batch_size=7,
                     integrate_marginal_via_grid=False, grid_points_per_unit_time=50.0)
    assert experiment.eval_options(cfg) == {
        "eval_batch_size": 7, "compute_marginals": False, "integrate_marginal_via_grid": False,
        "grid_points_per_unit_time": 50.0,
    }


def test_evaluate_split_forwards_to_evaluate_tpp(monkeypatch):
    seen = {}
    monkeypatch.setattr(experiment, "evaluate_tpp", lambda **kw: seen.update(kw) or {"ll_per_event": 1.0})
    out = experiment.evaluate_split("model", ["seq"], device="cpu", method="grid", eval_batch_size=4)
    assert out == {"ll_per_event": 1.0}
    assert seen == {"model": "model", "sequences": ["seq"], "device": "cpu", "verbose": False,
                    "method": "grid", "eval_batch_size": 4}


def test_run_fit_trains_saves_evaluates_and_writes_metrics(tmp_path, capsys):
    outcome = experiment.run_fit(_config(tmp_path), tmp_path)
    out = capsys.readouterr().out
    assert outcome.save_path == (tmp_path / "m.pth").resolve() and outcome.save_path.is_file()
    assert outcome.result.steps == 6 and outcome.has_likelihood
    assert outcome.save_path.with_suffix(".yaml").is_file()
    metrics = json.loads(outcome.metrics_path.read_text())
    assert metrics["steps"] == 6 and metrics["best_val_ll"] == outcome.result.best_val_ll
    assert metrics["best_val_loss"] == outcome.result.best_val_loss
    assert metrics["test"]["ll_per_event"] == outcome.test_metrics["ll_per_event"]
    assert metrics["n_test_sequences"] == outcome.test_report["n_test_sequences"]
    assert "Running Test Evaluation" in out and "Training complete!" in out
    experiment.log_wandb_summary(outcome)  # no W&B run: a no-op


def test_run_fit_can_skip_the_test_evaluation(tmp_path):
    outcome = experiment.run_fit(_config(tmp_path, "eval.run_test_eval=false"), tmp_path)
    assert outcome.test_metrics is None and json.loads(outcome.metrics_path.read_text())["test"] is None


def test_run_fit_leaves_the_callers_config_untouched(tmp_path, monkeypatch):
    names = []
    real = experiment.init_wandb_run
    monkeypatch.setattr(experiment, "init_wandb_run", lambda wandb_cfg, cfg: names.append(wandb_cfg.run_name) or real(wandb_cfg, cfg))
    cfg = _config(tmp_path, "-c", "model/piecewise_poisson")
    experiment.run_fit(cfg, tmp_path)
    assert cfg.wandb.run_name is None
    cfg.arch.baseline.num_knots = 9
    cfg.save.path = str(tmp_path / "m2.pth")
    experiment.run_fit(cfg, tmp_path)
    assert names[0] != names[1] and "K9" in names[1]
    assert "K9" in (tmp_path / "m2.yaml").read_text()


def test_run_fit_without_a_finite_validation_value_still_writes_metrics(tmp_path, monkeypatch, capsys):
    import torchpp.training.trainer as trainer

    monkeypatch.setattr(trainer, "_aggregate_val_ll", lambda model, events, device, noise_seed=None: (float("nan"), 1))
    outcome = experiment.run_fit(_config(tmp_path), tmp_path)
    assert outcome.result.best_val_ll is None and outcome.result.best_val_loss is None
    assert json.loads(outcome.metrics_path.read_text())["best_val_ll"] is None
    assert "no finite validation value" in capsys.readouterr().out


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    return names


def test_training_layer_imports_no_evaluation_code():
    offenders = [
        p.name for p in (REPO / "torchpp" / "training").glob("*.py")
        if any(m.startswith("torchpp.evaluation") for m in _imports(p))
    ]
    assert offenders == []


def test_entry_points_use_the_shared_pipeline():
    assert "torchpp.experiment" in _imports(REPO / "train.py")
    assert "torchpp.experiment" in _imports(REPO / "evaluate.py")
    assert len((REPO / "train.py").read_text().splitlines()) < 80


def test_no_library_module_imports_the_run_pipeline():
    root = REPO / "torchpp"
    offenders = [
        str(p.relative_to(root)) for p in root.rglob("*.py")
        if p.name != "experiment.py" and any(m == "torchpp.experiment" or m.startswith("torchpp.experiment.") for m in _imports(p))
    ]
    # experiment sits above training and evaluation; library code (including function-local imports) does not use it
    assert offenders == []

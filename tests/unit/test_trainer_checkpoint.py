"""Python training API (``fit``) and self-describing checkpoints (``save_model`` / ``load_model``)."""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from torchpp.training import create_model, default_fit_config, fit, load_model, save_model
from torchpp.training.config import FitConfig
from torchpp.data.registry import get_data_root
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _toy_sequences(n: int, D: int = 2, seed: int = 0) -> list[MVEventData]:
    g = torch.Generator().manual_seed(seed)
    seqs = []
    for _ in range(n):
        L = int(torch.randint(3, 12, (1,), generator=g))
        times = torch.cumsum(torch.rand(L, generator=g, dtype=torch.float64) + 0.05, 0)
        types = torch.randint(0, D, (L,), generator=g)
        seqs.append(MVEventData(times, types, T_obs=float(times[-1]) + 0.5))
    return seqs


def test_fit_trains_and_restores_best():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    config = default_fit_config(num_steps=20, learning_rate=0.1, eval_freq=5, batch_size=8)
    result = fit(model, _toy_sequences(40), _toy_sequences(10, seed=1), config, device="cpu")

    assert result.steps == 20
    assert len(result.train_ll) == 20
    assert len(result.val_ll) == 5  # steps 0, 5, 10, 15 and the last step
    assert result.best_val_ll == max(result.val_ll)
    assert result.val_ll[-1] > result.val_ll[0]


def test_fit_without_validation():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    config = default_fit_config(num_steps=3, batch_size=8)
    before = repr(config)
    result = fit(model, _toy_sequences(20), config=config, device="cpu")
    assert result.steps == 3 and result.val_ll == [] and result.best_val_ll is None
    assert repr(config) == before  # fit works on a copy


def test_fit_rejects_unset_required_fields():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    with pytest.raises(ValueError, match="Unset required config fields"):
        fit(model, _toy_sequences(4), config=FitConfig(model_type="poisson"), device="cpu")


def _batch(D: int = 2) -> BatchedMVEventData:
    return BatchedMVEventData(mv_events=_toy_sequences(4, D=D, seed=3))


@pytest.mark.parametrize("model_type", ["const_exp_hawkes", "inhibitive_const_exp_hawkes", "neural_spline"])
def test_checkpoint_round_trip(tmp_path, model_type):
    arch = {"head": {"num_bins": 5}} if model_type == "neural_spline" else None
    model = create_model(model_type, D=2, arch=arch, terminating=False, seed=0)
    path = save_model(tmp_path / "m.pth", model, seed=0)

    loaded = load_model(path)
    model.eval()
    batch = _batch()
    sd, sd_loaded = model.state_dict(), loaded.state_dict()
    assert sd.keys() == sd_loaded.keys() and all(torch.equal(sd[k], sd_loaded[k]) for k in sd)
    with torch.no_grad():
        torch.manual_seed(0)  # the inhibitive model's default quadrature draws random nodes
        ll = model.likelihood(batch)
        torch.manual_seed(0)
        assert torch.equal(ll, loaded.likelihood(batch))


def test_save_model_unwraps_compiled_models(tmp_path):
    class _Compiled(torch.nn.Module):  # what torch.compile returns: the model under ``_orig_mod``
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = inner

    model = create_model("const_exp_hawkes", D=2, terminating=False, seed=0)
    path = save_model(tmp_path / "m.pth", _Compiled(model))
    assert not any(k.startswith("_orig_mod.") for k in torch.load(path, weights_only=True)["state_dict"])
    load_model(path)


def test_load_model_arch_override(tmp_path):
    model = create_model("inhibitive_const_exp_hawkes", D=2, terminating=False, seed=0)
    path = save_model(tmp_path / "m.pth", model)
    assert load_model(path, ci={"n_points": 17}).ci_config.n_points == 17


def test_load_model_refuses_files_that_save_model_did_not_write(tmp_path):
    model = create_model("const_exp_hawkes", D=2, terminating=False, seed=0)
    bare = tmp_path / "bare.pth"
    torch.save(model.state_dict(), bare)
    with pytest.raises(ValueError, match="not a checkpoint written by save_model"):
        load_model(bare)
    path = save_model(tmp_path / "full.pth", model)
    ckpt = torch.load(path, weights_only=True)
    ckpt["format"] = 2
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="checkpoint format 2"):
        load_model(path)
    fresh = create_model("const_exp_hawkes", D=2, terminating=False, seed=1)
    fresh.load_state_dict(torch.load(bare, weights_only=True))
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), fresh.state_dict().values()))


def test_load_model_changes_only_post_construction_settings(tmp_path):
    model = create_model("const_exp_hawkes", D=2, terminating=False, seed=0)
    path = save_model(tmp_path / "m.pth", model)
    with pytest.raises(TypeError):
        load_model(path, link="relu")
    with pytest.raises(ValueError, match="Unknown ci field"):
        load_model(path, ci={"n_pts": 3})


def test_load_model_rebuilds_a_hand_composed_model(tmp_path):
    from torchpp.modules.intensity import ConstantBaselineModule, ExpKernelModule
    from torchpp.tpp.hawkes import HawkesProcess

    model = HawkesProcess(ConstantBaselineModule(D=2), ExpKernelModule(D=2), D=2)
    path = save_model(tmp_path / "hand.pth", model)
    loaded = load_model(path)
    assert type(loaded) is HawkesProcess
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values()))


@pytest.mark.skipif(not (get_data_root() / "benchmarks" / "taxi").exists(), reason="taxi benchmark data not downloaded")
def test_evaluate_cli_needs_only_model_path(tmp_path):
    model = create_model("poisson", D=10, terminating=False, seed=0)
    path = save_model(
        tmp_path / "poisson_taxi.pth", model,
        dataset_type="benchmark", dataset={"dataset_name": "taxi", "benchmark_root": "benchmarks"},
    )
    subprocess.run(
        [sys.executable, str(_REPO_ROOT / "evaluate.py"), "-c", "default_eval", f"model_path={path}",
         "eval.compute_marginal_type=false", "eval.limit_test_size=20", "device=cpu"],
        check=True, capture_output=True, cwd=tmp_path,
    )
    out = json.loads(path.with_suffix(".eval.json").read_text())
    assert out["model_type"] == "poisson" and out["n_test_sequences"] == 20
    assert math.isfinite(out["metrics"]["joint_ll"])


def test_fit_trains_on_the_models_device_by_default():
    """With config.device="auto", fit keeps the model where it is (no silent move to CUDA)."""
    model = create_model("poisson", D=2, seed=0)
    result = fit(model, _toy_sequences(8), None, default_fit_config(num_steps=2, eval_freq=1))
    assert all(p.device.type == "cpu" for p in result.model.parameters())


def _dropout_thp(seed: int = 0):
    from helpers import _tiny_transformer

    cfg = _tiny_transformer(2)
    cfg.dropout = 0.3
    from torchpp.tpp.neural import THPProcess

    return THPProcess(config=cfg, terminating=False, seed=seed)


def test_fit_seed_is_reproducible_and_restores_global_rng():
    train, val = _toy_sequences(24), _toy_sequences(8, seed=1)
    config = default_fit_config(num_steps=6, eval_freq=3, batch_size=4)

    def run(seed):
        torch.manual_seed(123)
        model = _dropout_thp()
        torch.manual_seed(999)
        before = torch.get_rng_state().clone()
        fit(model, train, val, config, device="cpu", seed=seed)
        after = torch.get_rng_state()
        return model.state_dict(), torch.equal(before, after)

    sd_a, same_a = run(0)
    sd_b, same_b = run(0)
    assert same_a and same_b
    assert all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)
    sd_c, _ = run(1)
    assert any(not torch.equal(sd_a[k], sd_c[k]) for k in sd_a)


def test_fit_seed_fills_unset_arch_seed(monkeypatch):
    import torchpp.training.trainer as trainer
    from torchpp import MVEventData

    seen = {}
    real = trainer._as_loaders

    def spy(train, val, config, *args, **kwargs):
        seen["arch_seed"] = config.arch.seed
        return real(train, val, config, *args, **kwargs)

    monkeypatch.setattr(trainer, "_as_loaders", spy)
    config = default_fit_config(num_steps=1, eval_freq=1)
    config.arch.seed = None
    seqs = [MVEventData(torch.tensor([0.5, 1.0]), torch.tensor([0, 1])) for _ in range(4)]
    fit(create_model("poisson", D=2, seed=0), seqs, seqs, config, seed=7)
    assert seen["arch_seed"] == 7
    fit(create_model("poisson", D=2, seed=0), seqs, seqs, config)
    assert seen["arch_seed"] == 0


_SYNTHETIC = {"process": "mv_hawkes", "T": 20.0, "num_sequences": {"train": 4, "val": 2, "test": 6}, "seed": 0}


def _run_evaluate(tmp_path, path, *extra):
    return subprocess.run(
        [sys.executable, str(_REPO_ROOT / "evaluate.py"), "-c", "default_eval", f"model_path={path}",
         "eval.compute_marginal_type=false", "device=cpu", *extra],
        capture_output=True, text=True, cwd=tmp_path,
    )


def test_evaluate_cli_loads_a_hand_composed_model(tmp_path):
    from torchpp.data.registry import load_split
    from torchpp.modules.intensity import ConstantBaselineModule, ExpKernelModule
    from torchpp.tpp.hawkes import HawkesProcess

    roles = load_split("synthetic", _SYNTHETIC, tmp_path, "test").token_roles
    model = HawkesProcess(ConstantBaselineModule(D=3), ExpKernelModule(D=3), D=3, token_roles=roles)
    path = save_model(tmp_path / "hand.pth", model, dataset_type="synthetic", dataset=_SYNTHETIC)
    res = _run_evaluate(tmp_path, path, "arch.ci.n_points=33")
    assert res.returncode == 0, res.stderr[-1500:]
    assert "n_points" in res.stdout and "33" in res.stdout
    out = json.loads(path.with_suffix(".eval.json").read_text())
    assert out["model_type"].endswith(":HawkesProcess") and out["n_test_sequences"] == 6


def test_evaluate_cli_rejects_architecture_overrides_and_bare_state_dicts(tmp_path):
    model = create_model("poisson", D=3, seed=0)
    path = save_model(tmp_path / "m.pth", model, dataset_type="synthetic", dataset=_SYNTHETIC)
    res = _run_evaluate(tmp_path, path, "arch.baseline.num_knots=3")
    assert res.returncode != 0 and "rebuilt from the checkpoint" in res.stderr
    bare = tmp_path / "bare.pth"
    torch.save(model.state_dict(), bare)
    res = _run_evaluate(tmp_path, bare)
    assert res.returncode != 0 and "not a checkpoint written by save_model" in res.stderr


def test_load_model_keeps_saved_configs_and_merges_settings(tmp_path):
    model = create_model("thp", D=2, seed=0)
    model.ci_config = dataclasses.replace(model.ci_config, rule="trapezoidal", n_points=37)
    model.sampling_config = dataclasses.replace(model.sampling_config, mode="thinning")
    path = save_model(tmp_path / "m.pth", model)
    loaded = load_model(path)
    assert loaded.ci_config == model.ci_config and loaded.sampling_config == model.sampling_config
    merged = load_model(path, ci={"n_points": 11})
    assert merged.ci_config.rule == "trapezoidal" and merged.ci_config.n_points == 11
    assert merged.sampling_config == model.sampling_config


def test_evaluate_cli_rejects_an_arch_block_in_a_config_file(tmp_path):
    model = create_model("poisson", D=3, seed=0)
    path = save_model(tmp_path / "m.pth", model, dataset_type="synthetic", dataset=_SYNTHETIC)
    (tmp_path / "bad.yaml").write_text("arch:\n  baseline:\n    num_knots: 3\n")
    res = _run_evaluate(tmp_path, path, "-c", str(tmp_path / "bad.yaml"))
    assert res.returncode != 0 and "rebuilt from the checkpoint" in res.stderr

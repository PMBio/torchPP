"""Objective extension point (``register_objective``/``ObjectiveSpec``) and the shared autoregressive shell."""

from __future__ import annotations

import pytest
import torch

from helpers import create_model
from torchpp.tpp.point_set_diffusion import PointSetDiffusion
from torchpp.tpp import objectives as obj
from torchpp.tpp.base_tpp import AutoregressiveTPP, DensityBasedTPP, IntensityBasedTPP
from torchpp.training import FitConfig, default_fit_config, fit
from torchpp.training import create_model as train_create_model
from torchpp.training import trainer as trainer_mod
from torchpp.training.trainer import _apply_objective, _check_lbfgs_model
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit


def _batch():
    seq = MVEventData(torch.tensor([0.4, 1.1, 1.3]), torch.tensor([0, 1, 0]), T_obs=2.0)
    return BatchedMVEventData.from_sequences([seq])


@pytest.fixture
def scratch_registry():
    saved = dict(obj.OBJECTIVES)
    yield
    obj.OBJECTIVES.clear()
    obj.OBJECTIVES.update(saved)


def test_register_objective_is_selectable_by_name(scratch_registry):
    @obj.register_objective("half_mle")
    def half_mle(model, ts, *, scale: float = 0.5):
        return -scale * model.likelihood(ts)

    model = create_model("const_exp_hawkes")
    batch = _batch()
    model.set_objective("half_mle", scale=0.25)
    assert model.objective == "half_mle"
    assert torch.equal(model.loss(batch), -0.25 * model.likelihood(batch))
    with model.likelihood_objective():
        assert torch.equal(model.loss(batch), -model.likelihood(batch))
    with pytest.raises(ValueError, match="unknown options"):
        model.set_objective("half_mle", nope=1)
    assert obj.OBJECTIVES["half_mle"].deterministic and obj.OBJECTIVES["half_mle"].prepare is None


def test_register_objective_refuses_mle():
    with pytest.raises(ValueError, match="reserved"):
        obj.register_objective("mle")(lambda model, ts: None)


def test_trainer_runs_the_spec_hooks_without_knowing_the_name(scratch_registry):
    calls = []

    def prepare(model, loader, options):
        calls.append("prepare")
        return {**options, "scale": 2.0}

    def check_batching(batching):
        calls.append("check_batching")

    @obj.register_objective("scaled", deterministic=False, prepare=prepare, check_batching=check_batching)
    def scaled(model, ts, *, scale: float = 1.0):
        return -scale * model.likelihood(ts)

    model = create_model("const_exp_hawkes")
    config = default_fit_config(num_steps=1, objective="scaled")
    restore = _apply_objective(model, config, loader=None)
    assert calls == ["check_batching", "prepare"]
    assert model.objective == "scaled" and model._objective_kwargs == {"scale": 2.0}
    with pytest.raises(ValueError, match="deterministic objective; objective='scaled'"):
        _check_lbfgs_model(model, default_fit_config(num_steps=1, optimizer="lbfgs"))
    restore()
    assert model.objective == "mle"


def test_density_family_uses_the_same_plumbing():
    ift = create_model("intensity_free")
    assert ift._objective_table() == {}
    with pytest.raises(ValueError, match="Unknown objective 'crps' for IntensityFreeProcess; expected 'mle'"):
        ift.set_objective("crps")
    quantile = create_model("quantile_tpp")
    assert set(quantile._objective_table()) == {"crps"}
    quantile.set_objective("crps", mark_weight=0.5)
    assert quantile._objective_kwargs == {"mark_weight": 0.5}
    with pytest.raises(ValueError, match="non-negative"):
        quantile.set_objective("crps", mark_weight=-1)


def test_shell_and_objective_plumbing_are_defined_once():
    for name in ("sample", "loss", "set_objective", "objective", "likelihood_objective", "_prep_query_time", "_rollout"):
        assert name in AutoregressiveTPP.__dict__, name
        assert name not in IntensityBasedTPP.__dict__, name
        assert name not in DensityBasedTPP.__dict__, name


def test_register_objective_refuses_an_existing_name_unless_overwriting(scratch_registry):
    obj.register_objective("custom")(lambda model, ts: None)
    with pytest.raises(ValueError, match="already registered"):
        obj.register_objective("custom")(lambda model, ts: None)
    obj.register_objective("custom", overwrite=True)(lambda model, ts: None)


def test_objective_api_is_exported_from_tpp():
    import torchpp.tpp as tpp

    assert tpp.register_objective is obj.register_objective and tpp.ObjectiveSpec is obj.ObjectiveSpec


# --- the objective switch inside ``fit`` ---------------------------------------------------------


def _toy_sequences(n: int, D: int = 2, seed: int = 0) -> list[MVEventData]:
    g = torch.Generator().manual_seed(seed)
    seqs = []
    for _ in range(n):
        L = int(torch.randint(3, 12, (1,), generator=g))
        times = torch.cumsum(torch.rand(L, generator=g, dtype=torch.float64) + 0.05, 0)
        types = torch.randint(0, D, (L,), generator=g)
        seqs.append(MVEventData(times, types, T_obs=float(times[-1]) + 0.5))
    return seqs


def _hawkes():
    return train_create_model("const_exp_hawkes", D=2, terminating=False, seed=0).double()


@pytest.fixture
def half_mle(scratch_registry):
    @obj.register_objective("half_mle")
    def half_mle(model, ts):
        return -0.5 * model.likelihood(ts)

    @obj.register_objective("noisy", deterministic=False)
    def noisy(model, ts):
        return -model.likelihood(ts)


def test_fit_rejects_objective_for_a_model_with_its_own_loss(half_mle):
    model = PointSetDiffusion(
        max_time=10.0, n_max=8, mean_count=6.0, steps=4, hidden_dims=16, encoder_layers=1, n_heads=2, ff_dims=32,
        mix_components=2, seed=0,
    )
    cfg = default_fit_config(num_steps=1, objective="half_mle")
    with pytest.raises(ValueError, match="intensity-based"):
        fit(model, _toy_sequences(4), config=cfg, device="cpu")


def test_reported_likelihoods_stay_log_likelihoods_under_another_objective(half_mle):
    torch.manual_seed(0)
    train, val = _toy_sequences(20), _toy_sequences(10, seed=1)
    model = _hawkes()
    cfg = default_fit_config(num_steps=1, learning_rate=1e-12, eval_freq=1, batch_size=20, objective="half_mle")
    res = fit(model, train, val, cfg, device="cpu", seed=0, verbose=False)
    assert model.objective == "mle"  # restored
    for seqs, got in ((train, res.train_ll[0]), (val, res.val_ll[-1])):
        b = BatchedMVEventData.from_sequences(seqs)
        with torch.no_grad():
            want = float(model.likelihood(b).sum() / model.num_scored_events(b).sum())
        assert got == pytest.approx(want, rel=1e-6)
    assert res.best_val_ll == pytest.approx(res.val_ll[-1], rel=1e-9)


def test_objective_is_restored_when_the_data_check_raises(half_mle):
    model = _hawkes()
    model.set_objective("half_mle")
    bad = _toy_sequences(4)
    bad[0] = MVEventData(torch.tensor([0.5, 1.0], dtype=torch.float64), torch.tensor([0, 7]), T_obs=2.0)
    cfg = default_fit_config(num_steps=1, objective="noisy")
    with pytest.raises(ValueError):
        fit(model, bad, config=cfg, device="cpu", verbose=False)
    assert model.objective == "half_mle"


def test_checkpoint_records_the_objective(half_mle, monkeypatch):
    saved = []
    monkeypatch.setattr(trainer_mod, "_save_checkpoint", lambda path, **state: saved.append(state))
    cfg = default_fit_config(num_steps=2, learning_rate=0.01, batch_size=10, objective="half_mle")
    fit(
        _hawkes(), _toy_sequences(10), config=cfg, device="cpu", seed=0, verbose=False,
        checkpoint_path="unused.pt", checkpoint_freq=1,
    )
    assert saved and all(st["objective"] == "half_mle" for st in saved)


def test_lbfgs_refuses_a_stochastic_objective_through_fit(half_mle):
    model = _hawkes()
    cfg = default_fit_config(num_steps=1, learning_rate=1.0, optimizer="lbfgs", objective="noisy")
    with pytest.raises(ValueError, match="deterministic objective"):
        fit(model, _toy_sequences(10), config=cfg, device="cpu", verbose=False)
    assert model.objective == "mle"

"""Objective extension point (``register_objective``/``ObjectiveSpec``) and the shared autoregressive shell."""

from __future__ import annotations

import inspect

import pytest
import torch

from helpers import create_model
from torchpp.tpp import objectives as obj
from torchpp.tpp.base_tpp import AutoregressiveTPP, DensityBasedTPP, IntensityBasedTPP
from torchpp.training import FitConfig, default_fit_config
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


def test_trainer_has_no_objective_name_branches():
    src = inspect.getsource(trainer_mod)
    assert '"nce"' not in src and "'nce'" not in src.replace("objective='nce'", "")
    assert "score_matching" not in src.replace("objective='score_matching'", "")


def test_density_family_uses_the_same_plumbing():
    ift = create_model("intensity_free")
    assert ift._objective_table() == {}
    with pytest.raises(ValueError, match="Unknown objective 'nce' for IntensityFreeProcess; expected 'mle'"):
        ift.set_objective("nce")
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
    with pytest.raises(ValueError, match="already registered"):
        obj.register_objective("nce")(lambda model, ts: None)
    obj.register_objective("nce", overwrite=True)(lambda model, ts: None)


def test_objective_api_is_exported_from_tpp():
    import torchpp.tpp as tpp

    assert tpp.register_objective is obj.register_objective and tpp.ObjectiveSpec is obj.ObjectiveSpec

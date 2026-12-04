"""``ModelSpec.family`` agrees with the YAML training presets, the benchmark and the model cards."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

import torchpp
from torchpp.benchmark import _FAMILY_LEARNING_RATE, default_space, model_family
from torchpp.tpp.base_tpp import GenerativeTPP
from torchpp.training.model_cards import model_cards
from torchpp.training.registry import (
    MODEL_FAMILIES,
    MODEL_REGISTRY,
    VALID_MODEL_TYPES,
    ModelSpec,
    infer_family,
    register_model,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _yaml(name: str):
    return OmegaConf.load(CONFIGS / "model" / f"{name}.yaml")


@pytest.mark.parametrize("model_type", list(MODEL_REGISTRY))
def test_family_agrees_with_the_yaml_training_preset(model_type):
    assert MODEL_REGISTRY[model_type].family == _yaml(model_type).training_preset
    assert model_family(model_type) == MODEL_REGISTRY[model_type].family


def test_benchmark_learning_rates_copy_the_training_presets():
    for family, lr in _FAMILY_LEARNING_RATE.items():
        assert OmegaConf.load(CONFIGS / "training" / f"{family}.yaml").training.learning_rate == lr


def test_every_family_has_a_training_preset_file():
    for family in MODEL_FAMILIES:
        assert (CONFIGS / "training" / f"{family}.yaml").is_file()


def test_generative_family_is_the_generative_classes_and_cards_agree():
    for card in model_cards():
        spec = MODEL_REGISTRY[card["model_type"]]
        assert (spec.family == "generative") == issubclass(spec.cls, GenerativeTPP) == (card["family"] == "generative")


def test_default_space_follows_the_family():
    assert set(default_space("poisson")) == {"training.learning_rate"}
    assert "training.weight_decay" in default_space("thp")


def test_invalid_family_is_refused():
    spec = MODEL_REGISTRY["poisson"]
    with pytest.raises(ValueError, match="family must be one of"):
        ModelSpec(spec.cls, "x", spec.config_cls, spec.build, spec.run_name, family="bogus")


@pytest.fixture
def registered():
    names = []

    def register(name, **kw):
        out = register_model(name, _Poisson, **kw)
        names.append(name)
        return out

    yield register
    for name in names:
        MODEL_REGISTRY.pop(name)
        VALID_MODEL_TYPES.remove(name)


class _Poisson(torchpp.PoissonProcess):
    pass


def test_register_model_infers_or_takes_the_family(registered):
    registered("tmp_family_default")
    registered("tmp_family_neural", family="neural")
    assert MODEL_REGISTRY["tmp_family_default"].family == infer_family(_Poisson, MODEL_REGISTRY["tmp_family_default"].config_cls) == "classical"
    assert model_family("tmp_family_neural") == "neural"
    assert default_space("tmp_family_neural").keys() == default_space("thp").keys()
    with pytest.raises(ValueError, match="family must be one of"):
        registered("tmp_family_bad", family="bogus")


def test_arch_config_with_required_fields_still_registers(registered):
    import dataclasses

    @dataclasses.dataclass
    class Strict:
        width: int

    registered("tmp_required_cfg", config_cls=Strict)
    assert MODEL_REGISTRY["tmp_required_cfg"].family == "classical"
    registered("tmp_required_cfg_n", config_cls=Strict, family="neural")
    assert MODEL_REGISTRY["tmp_required_cfg_n"].family == "neural"

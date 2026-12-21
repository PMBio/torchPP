"""Every built-in model has a YAML model preset that names an existing training preset."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import torchpp
from torchpp.training.registry import MODEL_REGISTRY, register_model

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize("model_type", list(MODEL_REGISTRY))
def test_model_preset_names_an_existing_training_preset(model_type):
    preset = OmegaConf.load(CONFIGS / "model" / f"{model_type}.yaml").training_preset
    assert (CONFIGS / "training" / f"{preset}.yaml").is_file()


class _Poisson(torchpp.PoissonProcess):
    pass


def test_arch_config_with_required_fields_registers():
    @dataclasses.dataclass
    class Strict:
        width: int

    register_model("tmp_required_cfg", _Poisson, config_cls=Strict)
    try:
        assert MODEL_REGISTRY["tmp_required_cfg"].config_cls is Strict
    finally:
        MODEL_REGISTRY.pop("tmp_required_cfg")

"""Validation helpers shared by the config surfaces (``torchpp.training._schema``)."""

from __future__ import annotations

import dataclasses
import re
import subprocess
import sys
from pathlib import Path

import pytest

from torchpp.tpp.base_tpp import CIConfig
from torchpp.training import _schema
from torchpp.training.arch import build_arch
from torchpp.training.config_utils import ConfigError, _check_type


def test_config_error_is_one_class():
    from torchpp.training import arch, config_utils

    assert config_utils.ConfigError is _schema.ConfigError is arch.ConfigError
    assert issubclass(ConfigError, ValueError)
    assert config_utils._check_type is _schema.check_type


def test_did_you_mean():
    assert _schema.did_you_mean("n_layer", ["n_layers", "n_heads"]) == " Did you mean 'n_layers'?"
    assert _schema.did_you_mean("n_layer", ["n_layers"], prefix="arch.encoder.") == " Did you mean 'arch.encoder.n_layers'?"
    assert _schema.did_you_mean("zzzz", ["n_layers"]) == ""
    assert _schema.did_you_mean("n_lay", ["n_layers"], cutoff=0.99) == ""


def test_check_overrides_suggests_and_copies():
    values = {"n_points": 10}
    out = _schema.check_overrides(CIConfig, values, "arch.ci")
    assert out == values and out is not values
    with pytest.raises(ValueError, match=r"Unknown arch.ci field 'n_point'\. Did you mean 'n_points'\?"):
        _schema.check_overrides(CIConfig, {"n_point": 10}, "arch.ci")


def test_check_type_messages():
    with pytest.raises(ConfigError, match="'x' must be int, got 'a'"):
        _check_type("a", int, "x")
    _check_type(None, typing_optional_int(), "x")


def typing_optional_int():
    from typing import Optional

    return Optional[int]


def test_rename_deprecated_key_warns_once_and_keeps_existing_new_value():
    values = {"clamping_fn": "softplus"}
    with pytest.warns(DeprecationWarning, match="`arch.clamping_fn` is deprecated; use `arch.link`") as rec:
        _schema.rename_deprecated_key(values, "clamping_fn", "link", prefix="arch.", stacklevel=1)
    assert values == {"link": "softplus"} and len(rec) == 1
    assert Path(rec[0].filename) == Path(__file__)  # attributed to the caller
    both = {"clamping_fn": "a", "link": "b"}
    with pytest.warns(DeprecationWarning):
        _schema.rename_deprecated_key(both, "clamping_fn", "link", prefix="arch.", stacklevel=1)
    assert both == {"link": "b"}


def test_build_arch_still_accepts_the_old_key_with_a_warning():
    from torchpp.training.registry import MODEL_REGISTRY

    model_type = next(m for m, spec in MODEL_REGISTRY.items() if "link" in {f.name for f in dataclasses.fields(spec.config_cls)})
    with pytest.warns(DeprecationWarning, match="`arch.clamping_fn` is deprecated; use `arch.link`"):
        arch = build_arch(model_type, {"clamping_fn": "relu"})
    assert arch.link == "relu"


def test_schema_has_no_torchpp_imports():
    src = (Path(_schema.__file__)).read_text()
    assert not re.search(r"^\s*(from|import) torchpp", src, re.M)


def test_one_close_match_implementation_in_training():
    root = Path(_schema.__file__).parent
    hits = [p.name for p in root.glob("*.py") if "get_close_matches" in p.read_text()]
    assert hits == ["_schema.py"]


# ---------------------------------------------------------------------------
# Choices of string-valued fields
# ---------------------------------------------------------------------------

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize(
    "override, message",
    [
        ("training.scheduler_type=bogus", "Unknown scheduler type 'bogus'.*training.scheduler_type"),
        ("training.optimizer=sgd", "Unknown optimizer 'sgd'.*training.optimizer"),
        ("batching.truncation_strategy=middle", "Unknown truncation strategy 'middle'"),
    ],
)
def test_invalid_choice_fails_at_load_time(override, message):
    from torchpp.training.config import FitConfig
    from torchpp.training.config_utils import load_config

    argv = ["-c", "default_fit", "-c", "model/const_exp_hawkes", "-c", "data/taxi", override]
    with pytest.raises(ConfigError, match=message):
        load_config(FitConfig, argv=argv, configs_dir=CONFIGS)


def test_fit_checks_choices_before_training():
    from torchpp.training import create_model, default_fit_config, fit

    model = create_model("poisson", D=2, terminating=False, seed=0)
    config = default_fit_config(num_steps=2, scheduler_type="bogus")
    with pytest.raises(ValueError, match="Unknown scheduler type 'bogus'"):
        fit(model, [], config=config, device="cpu")  # refused before any data is touched


def test_every_shipped_preset_passes_the_choices_check():
    from torchpp.training.config import CHOICES, check_choices

    for path in sorted((CONFIGS / "training").glob("*.yaml")):
        from omegaconf import OmegaConf

        training = OmegaConf.load(path).training
        for dotted, choices in CHOICES.items():
            section, name = dotted.split(".")
            if section == "training" and name in training:
                assert training[name] in choices, path
    check_choices(object())  # sections that are absent are skipped


def test_load_model_honours_the_deprecated_clamping_fn_override(tmp_path):
    from torchpp.training import create_model, load_model, save_model

    save_model(tmp_path / "m.pt", create_model("inhibitive_const_exp_hawkes", D=3, seed=0))
    with pytest.warns(DeprecationWarning, match="clamping_fn"):
        model = load_model(tmp_path / "m.pt", clamping_fn="relu")
    assert model.arch_config.link == "relu"

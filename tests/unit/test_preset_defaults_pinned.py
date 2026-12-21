"""The YAML model presets and the arch dataclass defaults disagree for 17 models; a new disagreement must be deliberate.

``train.py -c model/nhp`` and ``create_model("nhp", D)`` therefore build different models (20 versus 100 numerical
integration points). Changing a default moves numbers, so that is an owner decision; see ``docs/configs.md``.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from torchpp.training.registry import MODEL_REGISTRY

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "model"

# model_type -> {arch path: (dataclass default, YAML value)}. ``None`` as the default: the field is absent from the
# dataclass (``ci`` is an open mapping whose missing ``n_points`` means ``NUMERICAL_CI_POINTS``, 100, for a model with a
# numerical cumulative intensity).
_SPLINE = {"baseline.T_factor": (1.0, 1.25)}
_CI20 = {"ci.n_points": (None, 20)}
PINNED = {
    "spline_poisson": _SPLINE,
    "piecewise_poisson": _SPLINE,
    "spline_exp_hawkes": _SPLINE,
    "piecewise_exp_hawkes": _SPLINE,
    "spline_spline_hawkes": _SPLINE,
    "inhibitive_spline_exp_hawkes": _SPLINE,
    "inhibitive_spline_spline_hawkes": _SPLINE,
    "neural_spline": {"head.num_bins": (4, 10)},
    "neural_piecewise_constant": {"head.num_bins": (4, 10)},
    "neural_mlp": {"ci.n_points": (None, 300)},
    "nhp": _CI20,
    "attnhp": {"ci.n_points": (None, 20), "ci.chunk_size": (None, 10)},
    "odetpp": _CI20,
    "s2p2": _CI20,
    "mamba_hawkes": _CI20,
    "local_thp": _CI20,
    "anhn": _CI20,
}


def _flat(mapping: dict, prefix: str = ""):
    for key, value in mapping.items():
        if isinstance(value, dict):
            yield from _flat(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


def _default(arch, path: str):
    for part in path.split("."):
        if isinstance(arch, dict):
            if part not in arch:
                return None
            arch = arch[part]
        else:
            arch = getattr(arch, part)
    return arch


def _divergences() -> dict:
    out = {}
    for model_type, spec in MODEL_REGISTRY.items():
        yaml_arch = OmegaConf.to_container(OmegaConf.load(CONFIGS / f"{model_type}.yaml")).get("arch") or {}
        default = spec.config_cls()
        diff = {
            path: (_default(default, path), value)
            for path, value in _flat(yaml_arch)
            if _default(default, path) != value
        }
        if diff:
            out[model_type] = diff
    return out


def test_yaml_presets_and_dataclass_defaults_diverge_exactly_as_pinned():
    assert _divergences() == PINNED


def test_seventeen_models_diverge():
    assert len(PINNED) == 17

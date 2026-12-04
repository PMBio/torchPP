"""Model cards: the properties of every registered ``model_type``, read off a constructed model.

``model_card`` builds the model at a small default configuration (``D = 3`` event types, ``D = 1`` for
the unmarked generative models, which reject several types; generative models also get a window of 10 time
units and 20 events) and reads its properties from the object: the base class, the
cumulative-intensity configuration, the default sampling mode, the parameter count, and whether
construction succeeds with ``terminating=True`` or with an origin. Nothing is kept in a hand-written
table, so a model added with :func:`~torchpp.training.registry.register_model` gets a card.

Two properties cannot be read from the object and come from optional class attributes:

* ``likelihood_kind``: ``"exact"``, ``"bound"`` (a Monte-Carlo lower bound) or ``"none"``. The default is
  ``"exact"`` for autoregressive models and ``"none"`` for generative ones.
* ``model_family``: overrides the derived family (``classical``, ``neural``, ``density``, ``generative``
  or ``covariate``).
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path
from typing import Any


from torchpp.modules.covariates import CovariateEncoder
from torchpp.tpp.base_tpp import DensityBasedTPP, GenerativeTPP, IntensityBasedTPP
from torchpp.training.model_factory import create_model
from torchpp.training.registry import MODEL_REGISTRY, resolve_model_type
from torchpp.utils.event_data import TokenRoles

CARD_D = 3
"""Number of event types of the models behind the parameter counts (unmarked models use 1)."""

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "model"

COLUMNS = [
    ("model_type", "`model_type`"),
    ("family", "Family"),
    ("class_name", "Class"),
    ("likelihood", "Likelihood"),
    ("cumulative_intensity", "Λ"),
    ("per_type_intensities", "λ per type"),
    ("sampling", "Sampling"),
    ("terminating", "Terminating"),
    ("origin", "Origin"),
    ("covariates", "Covariates"),
    ("experimental", "Experimental"),
    ("num_parameters", "Parameters"),
    ("config", "Config"),
    ("description", "Description"),
]


CARD_WINDOW = 10.0
CARD_MAX_EVENTS = 20
"""Window end and longest sequence given to models that need them without data (the unmarked family)."""


def _arch(spec) -> dict:
    """Extent fields of a config that has them (``t_max``, the longest-sequence count, ``mean_count``), else empty."""
    fields = {f.name for f in dataclasses.fields(spec.config_cls)}
    arch = {"t_max": CARD_WINDOW} if "t_max" in fields else {}
    for count in ("n_max", "max_len"):
        if count in fields:
            arch[count] = CARD_MAX_EVENTS
    if "mean_count" in fields:
        arch["mean_count"] = CARD_MAX_EVENTS / 2
    return arch


def _build(model_type: str, D: int, **kwargs):
    arch = _arch(MODEL_REGISTRY[model_type])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return create_model(model_type, D, seed=0, arch=arch or None, **kwargs)


def _constructs(model_type: str, D: int, **kwargs) -> bool:
    try:
        _build(model_type, D, **kwargs)
    except (ValueError, NotImplementedError, TypeError):
        return False
    return True


def _family(model, cls: type, spec_family: str) -> str:
    declared = getattr(cls, "model_family", None)
    if declared is not None:
        return declared
    if any(isinstance(m, CovariateEncoder) for m in model.modules()):
        return "covariate"
    if issubclass(cls, GenerativeTPP):
        return "generative"
    if issubclass(cls, DensityBasedTPP):
        return "density"
    return "neural" if spec_family == "neural" else "classical"


def _likelihood(cls: type) -> str:
    declared = getattr(cls, "likelihood_kind", None)
    if declared is not None:
        return declared
    return "none" if issubclass(cls, GenerativeTPP) else "exact"


def model_card(model_type: str) -> dict[str, Any]:
    """Properties of one registered model type.

    Args:
        model_type: A registered ``model_type`` or alias.

    Returns:
        A dict with the keys ``model_type``, ``family``, ``class_name``, ``class_path``, ``likelihood``
        (``exact`` / ``bound`` / ``none``), ``cumulative_intensity`` (``closed form`` /
        ``numerical`` / ``n.a.``), ``per_type_intensities``, ``sampling`` (default mode: ``inversion``,
        ``thinning`` or ``generative``), ``terminating``, ``origin``, ``covariates``, ``experimental``
        (all bool), ``num_parameters`` (int, at ``num_parameters_D`` event types), ``config`` (path of the
        YAML preset relative to the repository root, or ``None``) and ``description``.
    """
    name = resolve_model_type(model_type)
    spec = MODEL_REGISTRY[name]
    cls = spec.cls
    generative = issubclass(cls, GenerativeTPP)
    # Models that reject several event types (the unmarked generative ones) are built and counted at D = 1.
    D = CARD_D if not generative or _constructs(name, CARD_D) else 1
    model = _build(name, D)

    intensity_based = isinstance(model, IntensityBasedTPP)
    if intensity_based:
        ci = "closed form" if model.ci_config.mode == "closed_form" else "numerical"
    else:
        ci = "n.a."
    origin_model = _build(name, D, token_roles=TokenRoles(has_origin=True))
    config = CONFIG_DIR / f"{name}.yaml"
    return {
        "model_type": name,
        "family": _family(model, cls, spec.family),
        "class_name": cls.__name__,
        "class_path": f"{cls.__module__}.{cls.__qualname__}",
        "likelihood": _likelihood(cls),
        "cumulative_intensity": ci,
        "per_type_intensities": intensity_based,
        "sampling": "generative" if generative else model.sampling_config.mode,
        "terminating": _constructs(name, D, terminating=True),
        "origin": bool(origin_model.has_origin),
        "covariates": any(isinstance(m, CovariateEncoder) for m in model.modules()),
        "experimental": spec.experimental,
        "num_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "num_parameters_D": D,
        "config": f"configs/model/{name}.yaml" if config.is_file() else None,
        "description": spec.description,
    }


def model_cards() -> list[dict[str, Any]]:
    """The cards of all registered model types, in registry order."""
    return [model_card(name) for name in MODEL_REGISTRY]


def _cell(key: str, card: dict[str, Any]) -> str:
    value = card[key]
    if key == "model_type":
        return f"`{value}`"
    if key == "class_name":
        return f"`{value}`"
    if key == "config":
        return f"`{Path(value).name}`" if value else "-"
    if key == "num_parameters":
        mark = "" if card["num_parameters_D"] == CARD_D else "\\*"
        return f"{value:,}{mark}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value).replace("|", "\\|")


LEGEND = """\
- **Family**: `classical` (Poisson and Hawkes processes with an explicit baseline and kernel), `neural`
  (encoder-based intensity models), `density` (inter-event-time density, no intensity), `generative` (whole
  window at once) or `covariate` (conditions on covariates). This column describes the model; it is not
  `ModelSpec.family` (`classical`, `neural` or `generative`), which picks the benchmark's learning rate and tuning
  space and which also calls models with an encoder or an MLP kernel `neural`.
- **Likelihood**: `exact` if `likelihood()` is the exact log-likelihood (up to the quadrature error where
  Λ is numerical), `bound` for a Monte-Carlo bound, `none` if the model trains with a simulation loss.
- **Λ**: how the cumulative intensity is computed by default: `closed form`, `numerical` (quadrature), or
  `n.a.` for models without an intensity.
- **λ per type**: whether `intensity()` returns one conditional intensity per event type.
- **Sampling**: default mode of `sample()`: `inversion` or `thinning` for intensity-based and density
  models, `generative` for models that draw a whole window.
- **Terminating**, **Origin**: whether the model can be built with `terminating=True` and with
  `TokenRoles(has_origin=True)`.
- **Covariates**: whether the model contains a covariate encoder.
- **Parameters**: number of trainable parameters of the default architecture with `D = 3` event types. An
  asterisk marks unmarked models (they reject several event types), counted at `D = 1` with a window of 10 time units and 20 events.
- **Config**: the YAML preset in `configs/model/`."""


def model_cards_markdown() -> str:
    """The model-card table with its legend, as the markdown of ``docs/model_cards.md``."""
    cards = model_cards()
    head = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "|" + "|".join("---" for _ in COLUMNS) + "|"
    rows = ["| " + " | ".join(_cell(key, c) for key, _ in COLUMNS) + " |" for c in cards]
    return "\n".join(
        [
            "# Model cards",
            "",
            "One row per registered `model_type`. Every property is read from a constructed model, so the table",
            "lists each model in the registry, including models added with `register_model`. The page is generated by",
            "`python scripts/model_cards.py --write`; a test checks that it is current.",
            "",
            head,
            sep,
            *rows,
            "",
            "## Legend",
            "",
            LEGEND,
            "",
        ]
    )

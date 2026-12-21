"""Training objectives of intensity-based models.

An objective is a function ``f(model, ts, **options) -> (B,)`` of a native-unit batch returning a
per-sequence loss; the trainer normalises it per scored event and minimises it as returned. Each
objective chooses the units of its value: ``mle`` is the native-unit negative log-likelihood, and a
change of time unit shifts such a value by a constant per event without moving the minimiser.
:meth:`IntensityBasedTPP.set_objective` selects one by name and
``training.objective`` / ``training.objective_kwargs`` select it in a fit; :func:`register_objective`
adds one.
Validation and test metrics always remain log-likelihoods.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

# Objective names other than "mle" that intensity-based models offer are registered here
# (``IntensityBasedTPP._objective_table``); a family with objectives of its own overrides that hook.
OBJECTIVES: Dict[str, "ObjectiveSpec"] = {}


@dataclass(frozen=True)
class ObjectiveSpec:
    """An objective together with what the trainer needs to know about it.

    Attributes:
        fn: ``fn(model, ts, **options) -> (B,)``: the per-sequence loss of a native-unit batch; the
            options are the keyword-only parameters of ``fn``.
        deterministic: ``False`` when a call draws random numbers (``fit`` refuses it with L-BFGS).
        prepare: ``prepare(model, loader, options) -> options``: completes the options from the
            training data once, before the first step (for example estimating a constant from the data).
        check_batching: ``check_batching(batching_config)``: raises ``ValueError`` for a batching
            setup the objective cannot train under.
        validate: ``validate(model, options) -> options``: replaces the default option check
            (unknown keyword names) for an objective with value or model constraints.
    """

    fn: Callable[..., Any]
    deterministic: bool = True
    prepare: Optional[Callable[[Any, Any, dict], dict]] = None
    check_batching: Optional[Callable[[Any], None]] = None
    validate: Optional[Callable[[Any, dict], dict]] = None


def register_objective(
    name: str,
    *,
    deterministic: bool = True,
    prepare: Optional[Callable[[Any, Any, dict], dict]] = None,
    check_batching: Optional[Callable[[Any], None]] = None,
    validate: Optional[Callable[[Any, dict], dict]] = None,
    overwrite: bool = False,
):
    """Decorator registering ``fn(model, ts, **options) -> (B,)`` as the objective ``name`` of intensity-based models.

    ``fn`` receives the batch in native time units and returns the per-sequence loss in the units
    of its choice (see the module docstring); its keyword-only parameters are the options. See :class:`ObjectiveSpec` for the other
    arguments. ``set_objective(name, ...)`` and ``training.objective`` then select it by name.
    The name ``"mle"`` is reserved, and a name already registered raises
    unless ``overwrite=True``. A fit applies ``check_batching``, then ``prepare`` (on the unvalidated
    options), then validates the options when it selects the objective.
    """
    if name == "mle":
        raise ValueError("The objective name 'mle' is reserved for the negative log-likelihood.")

    def deco(fn):
        if name in OBJECTIVES and not overwrite:
            raise ValueError(f"Objective {name!r} is already registered; pass overwrite=True to replace it.")
        OBJECTIVES[name] = ObjectiveSpec(
            fn, deterministic=deterministic, prepare=prepare, check_batching=check_batching, validate=validate
        )
        return fn

    return deco


def validate_objective(
    name: str,
    kwargs: dict,
    table: Optional[Mapping[str, ObjectiveSpec]] = None,
    *,
    owner: Optional[str] = None,
    model: Any = None,
) -> dict:
    """Check an objective name and its options against ``table`` (default :data:`OBJECTIVES`); returns the options as a dict.

    ``owner`` names the model class in the unknown-name message when its table is its own.
    """
    table = OBJECTIVES if table is None else table
    if name == "mle":
        if kwargs:
            raise ValueError(f"Objective 'mle' takes no options, got {sorted(kwargs)}.")
        return {}
    if name not in table:
        names = ["mle", *sorted(table)]
        expected = repr(names[0]) if len(names) == 1 else f"one of {names}"
        raise ValueError(f"Unknown objective {name!r}{'' if owner is None else f' for {owner}'}; expected {expected}.")
    spec = table[name]
    if spec.validate is not None:
        return spec.validate(model, dict(kwargs))
    allowed = {
        p.name for p in inspect.signature(spec.fn).parameters.values() if p.kind is p.KEYWORD_ONLY
    }
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise ValueError(f"Objective {name!r} got unknown options {unknown}; allowed: {sorted(allowed)}.")
    return dict(kwargs)

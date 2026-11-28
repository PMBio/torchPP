"""Contract metaprogramming shared by the model families.

The public methods are defined once on the family bases. The entry wrappers normalise inputs and
open one cache scope, ``_CONTRACT_METHODS`` names what a model may not override, and
``_check_contract_overrides`` enforces it at class creation. See the hook table in ``docs/extending.md``.
"""

import functools
import inspect

import torch

from ..utils.event_data import MVEventData, BatchedMVEventData
from ..utils.seeding import seeded_init
from ..utils.cache_scope import cache_scope, cached
from ..utils.validation import is_validating


# Public methods whose ``ts`` / time arguments are normalised and checked on entry.
_CHECKED_ENTRY_POINTS = (
    "likelihood",
    "num_scored_events",
    "loss",
    "intensity",
    "cumulative_intensity",
    "density_joint",
    "density_time",
    "survival_time",
    "cdf_time",
    "prob_mark",
    "prob_mark_given_time",
    "time_mean",
    "time_quantile",
)
_TIME_ARGS = ("t", "T", "T_low")
# Public methods without a ``ts`` argument check that still run inside one cache scope.
_SCOPED_ENTRY_POINTS = ("sample", "regularization")


def _checked_entry(fn):
    """Wrap a public method: accept a single ``MVEventData``, Python/NumPy times, and check event types."""
    sig = inspect.signature(fn)
    if "ts" not in sig.parameters:
        return fn

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with cache_scope():
            return _checked_call(self, sig, fn, args, kwargs)

    wrapper._tpp_checked = True
    return wrapper


def _checked_call(self, sig, fn, args, kwargs):
    bound = sig.bind(self, *args, **kwargs)
    ts = bound.arguments["ts"]
    if isinstance(ts, MVEventData):
        original = ts
        ts = cached(self, "batch", original, original.to_batch)
    elif not isinstance(ts, BatchedMVEventData):
        raise TypeError(f"ts must be a BatchedMVEventData or MVEventData, got {type(ts).__name__}.")
    et = ts.event_types
    if is_validating() and et.numel() and int(et.max()) >= self.D:
        raise ValueError(f"Event type {int(et.max())} is out of range for a model with D={self.D} types.")
    bound.arguments["ts"] = ts
    for name in _TIME_ARGS:
        v = bound.arguments.get(name)
        if v is None or (isinstance(v, torch.Tensor) and v.dim() > 0):
            continue
        v = torch.as_tensor(v, dtype=ts.time_points.dtype, device=ts.time_points.device)
        if v.dim() == 0:
            v = v.expand(ts.time_points.shape[0])
        bound.arguments[name] = v
    return fn(*bound.args, **bound.kwargs)


def _scoped_entry(fn):
    """Wrap a public method so all queries inside it share one cache scope."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with cache_scope():
            return fn(self, *args, **kwargs)

    wrapper._tpp_checked = True
    return wrapper


# The public contract: defined once on the family bases, never overridden by a model.
_CONTRACT_METHODS = frozenset(
    _CHECKED_ENTRY_POINTS
    + _SCOPED_ENTRY_POINTS
    + ("density_time_given_mark", "baseline_values", "kernel_values", "branching_matrix")
)
# Where a model implements what a public method computes.
_CONTRACT_HOOKS = {
    "likelihood": "_log_prob_events (or the family hooks it is built from)",
    "loss": "the likelihood hooks; a training objective is registered with torchpp.tpp.objectives.register_objective (intensity family) or returned by _objective_table()",
    "regularization": "_regularization",
    "intensity": "_intensities_at_queries (intensity family) or _hazard_scaled (density family)",
    "cumulative_intensity": "_closed_form_ci / _interval_ci, or a numerical CIConfig",
    "sample": "_sample_inversion / _sample_thinning (intensity family) or _draw_next (density family)",
    "time_mean": "_time_mean_scaled (density family)",
}


def _may_define(owner, name: str) -> bool:
    allowed = owner.__dict__.get("_defines_contract", ())
    return allowed == "all" or name in allowed


def _check_contract_overrides(cls) -> None:
    """Reject a subclass whose public contract methods do not come from a family base.

    Checks where each public method resolves in the MRO, so a mixin listed before the base
    cannot replace one either.
    """
    if cls.__dict__.get("_defines_contract", ()) == "all":
        return
    for name in sorted(_CONTRACT_METHODS):
        owner = next((k for k in cls.__mro__ if name in k.__dict__), None)
        if owner is None or _may_define(owner, name):
            continue
        hook = _CONTRACT_HOOKS.get(name, "the family's internal hooks")
        where = cls.__qualname__ if owner is cls else f"{cls.__qualname__} (through {owner.__qualname__})"
        raise TypeError(
            f"{where} overrides the public method {name!r}. Public methods are defined once on "
            f"the family bases (they validate, convert units and cache); implement {hook} instead. "
            "See the hook table in docs/extending.md."
        )


def _seeded_constructor(init):
    """Run ``__init__`` under :func:`seeded_init` with its ``seed`` argument."""
    sig = inspect.signature(init)

    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        try:
            bound = sig.bind_partial(self, *args, **kwargs).arguments
        except TypeError:
            bound = {}
        seed = bound.get("seed", kwargs.get("seed"))
        for p in sig.parameters.values():
            if p.kind is p.VAR_KEYWORD and seed is None:
                seed = bound.get(p.name, {}).get("seed")
        with seeded_init(seed):
            init(self, *args, **kwargs)

    wrapper._tpp_seeded = True
    return wrapper

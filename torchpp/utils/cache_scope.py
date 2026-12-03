"""Per-call cache scope for expensive, batch-dependent intermediates.

Every public model method runs inside a scope. Values computed from a batch (the
encoder output of a neural model, the rescaled batch, a kernel's per-type table) are
stored under the identity of the batch object and reused by every query on that same
object until the outermost scope closes. Nothing is keyed on tensor content, so a
lookup never synchronises with the device and two different batches never collide.

``with model.conditioned_on(ts):`` opens a scope that spans several public calls. A cache entry
is bound to the grad mode, the module's training flag, the versions of its parameters and
buffers, and the identity and version of the batch's time, type, ``T_obs`` and covariate
tensors. Editing any of these in place, reassigning one of these fields, switching
``train()``/``eval()`` or updating weights therefore computes a fresh value. Other changes to a
batch object (for example replacing it with a different object of the same contents) are not
tracked; pass the new object instead.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import torch

__all__ = ["CacheScope", "cache_scope", "cached", "in_cache_scope", "scoped", "step_mark", "drop_since"]


_FIELDS = ("time_points", "event_types", "T_obs", "covariates")


def _state(owner: Any, obj: Any) -> Tuple[Any, ...]:
    """Context a cached value depends on besides the batch object itself."""
    training = getattr(owner, "training", None)
    if isinstance(owner, torch.nn.Module):
        weights = sum(p._version for p in owner.parameters()) + sum(b._version for b in owner.buffers())
    else:
        weights = 0
    data = []
    for name in _FIELDS:
        value = getattr(obj, name, None)
        # The tensor's identity catches a reassigned field, its version an in-place edit.
        if isinstance(value, torch.Tensor):
            data.append((id(value), value._version))
        elif hasattr(value, "values"):  # covariates: {name: tensor}
            data.append((id(value), tuple((id(v), getattr(v, "_version", -1)) for v in value.values())))
        else:
            data.append((id(value), -1))
    return (torch.is_grad_enabled(), training, weights, tuple(data))


class CacheScope:
    """Values keyed by ``(owner, tag, batch object)``; holds the objects alive so ids stay unique."""

    def __init__(self) -> None:
        self._store: Dict[Tuple[Any, ...], Tuple[Any, Any, Any, Tuple[Any, ...]]] = {}

    def get_or_compute(self, owner: Any, tag: str, obj: Any, compute: Callable[[], Any]) -> Any:
        key = (id(owner), tag, id(obj), _state(owner, obj))
        hit = self._store.get(key)
        if hit is not None and hit[0] is owner and hit[1] is obj:
            return hit[2]
        value = compute()
        # The field tensors and the covariate tensors are kept alive with the entry, so their ids in the
        # key stay unique even after one of them is replaced.
        held = tuple(getattr(obj, n, None) for n in _FIELDS)
        covariates = getattr(obj, "covariates", None)
        if hasattr(covariates, "values"):
            held += tuple(covariates.values())
        self._store[key] = (owner, obj, value, held)
        return value


_ACTIVE: ContextVar[Optional[CacheScope]] = ContextVar("torchpp_cache_scope", default=None)


@contextmanager
def cache_scope() -> Iterator[CacheScope]:
    """Open a scope, or join the one already active (nested calls share the outer scope)."""
    active = _ACTIVE.get()
    if active is not None:
        yield active
        return
    scope = CacheScope()
    token = _ACTIVE.set(scope)
    try:
        yield scope
    finally:
        _ACTIVE.reset(token)


def cached(owner: Any, tag: str, obj: Any, compute: Callable[[], Any]) -> Any:
    """``compute()`` once per ``(owner, tag, obj)`` inside the active scope; uncached outside one."""
    scope = _ACTIVE.get()
    if scope is None:
        return compute()
    return scope.get_or_compute(owner, tag, obj, compute)


def in_cache_scope() -> bool:
    """Whether a cache scope is active."""
    return _ACTIVE.get() is not None


def scoped(fn: Callable) -> Callable:
    """Decorator: run ``fn`` inside a cache scope."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with cache_scope():
            return fn(*args, **kwargs)

    return wrapper


def step_mark() -> Optional[frozenset]:
    """Keys of the active scope now; pass to :func:`drop_since` to forget what a loop step added."""
    scope = _ACTIVE.get()
    return None if scope is None else frozenset(scope._store)


def drop_since(mark: Optional[frozenset]) -> None:
    """Drop the entries added to the active scope after ``mark`` (no-op outside a scope)."""
    scope = _ACTIVE.get()
    if scope is None or mark is None:
        return
    for key in [k for k in scope._store if k not in mark]:
        del scope._store[key]

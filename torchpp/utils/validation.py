"""Switch for input checks that read tensor values.

Value checks (``t >= T_obs``, event types below ``D``, ``0 <= T_low <= T``) need a
device-to-host sync on GPU.  They are on by default; training can switch them off
once the data has been checked, like ``torch.distributions.Distribution.set_default_validate_args``.
Shape and type checks are cheap and always run.

The setting belongs to the current thread (and asyncio task): a new thread starts with
checks on.

    torchpp.set_validation(False)          # for the rest of this thread
    with torchpp.validation(False):        # for a block
        ...

With checks off, invalid input is not caught: an event type ``>= D`` fails with an
``IndexError`` on CPU and a device-side assert on CUDA (which leaves the CUDA context
unusable), and ``T`` before the last event gives a meaningless likelihood. ``fit()``
therefore checks its data once before training.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_ENABLED: ContextVar[bool] = ContextVar("torchpp_validation", default=True)


def is_validating() -> bool:
    """True when value checks on model inputs run (the default)."""
    return _ENABLED.get()


def set_validation(enabled: bool) -> None:
    """Switch value checks on model inputs on or off for the current thread or task."""
    _ENABLED.set(bool(enabled))


@contextmanager
def validation(enabled: bool) -> Iterator[None]:
    """Run a block with value checks switched on or off; restores the previous state."""
    token = _ENABLED.set(bool(enabled))
    try:
        yield
    finally:
        _ENABLED.reset(token)

"""Alias of :mod:`torchpp.data.registry` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.data import registry as _m

if TYPE_CHECKING:
    from torchpp.data.registry import *  # noqa: F401,F403

sys.modules[__name__] = _m

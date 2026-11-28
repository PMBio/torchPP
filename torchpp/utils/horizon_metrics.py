"""Alias of :mod:`torchpp.evaluation.protocols.horizon` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.evaluation.protocols import horizon as _m

if TYPE_CHECKING:
    from torchpp.evaluation.protocols.horizon import *  # noqa: F401,F403

sys.modules[__name__] = _m

"""Alias of :mod:`torchpp.evaluation.protocols.unmarked` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.evaluation.protocols import unmarked as _m

if TYPE_CHECKING:
    from torchpp.evaluation.protocols.unmarked import *  # noqa: F401,F403

sys.modules[__name__] = _m

"""Alias of :mod:`torchpp.evaluation.protocols.fixed_count` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.evaluation.protocols import fixed_count as _m

if TYPE_CHECKING:
    from torchpp.evaluation.protocols.fixed_count import *  # noqa: F401,F403

sys.modules[__name__] = _m

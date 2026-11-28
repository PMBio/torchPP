"""Alias of :mod:`torchpp.evaluation.forecast` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.evaluation import forecast as _m

if TYPE_CHECKING:
    from torchpp.evaluation.forecast import *  # noqa: F401,F403

sys.modules[__name__] = _m

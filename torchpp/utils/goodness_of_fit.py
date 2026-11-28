"""Alias of :mod:`torchpp.evaluation.goodness_of_fit` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.evaluation import goodness_of_fit as _m

if TYPE_CHECKING:
    from torchpp.evaluation.goodness_of_fit import *  # noqa: F401,F403

sys.modules[__name__] = _m

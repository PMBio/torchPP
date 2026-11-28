"""Alias of :mod:`torchpp.evaluation.ll_decomposition` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.evaluation import ll_decomposition as _m

if TYPE_CHECKING:
    from torchpp.evaluation.ll_decomposition import *  # noqa: F401,F403

sys.modules[__name__] = _m

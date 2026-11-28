"""Alias of :mod:`torchpp.evaluation.single_pass` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.evaluation import single_pass as _m

if TYPE_CHECKING:
    from torchpp.evaluation.single_pass import *  # noqa: F401,F403

sys.modules[__name__] = _m

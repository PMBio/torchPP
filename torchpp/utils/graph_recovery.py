"""Alias of :mod:`torchpp.evaluation.graph_recovery` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.evaluation import graph_recovery as _m

if TYPE_CHECKING:
    from torchpp.evaluation.graph_recovery import *  # noqa: F401,F403

sys.modules[__name__] = _m

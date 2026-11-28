"""Alias of :mod:`torchpp.evaluation.next_event` (the same module object)."""

import sys
from typing import TYPE_CHECKING

from torchpp.evaluation import next_event as _m

if TYPE_CHECKING:
    from torchpp.evaluation.next_event import *  # noqa: F401,F403

sys.modules[__name__] = _m

"""Helpers for modules that may be wrapped by ``torch.compile``."""

import torch


def unwrap_compiled(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module, transparently through ``torch.compile``."""
    return getattr(model, "_orig_mod", model)

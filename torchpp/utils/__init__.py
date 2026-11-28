"""Foundation modules: event data containers, math helpers, batching and validation.

``evaluate_tpp`` and ``format_metrics`` stay importable from here for backward compatibility. They
live in the evaluation layer above the models, so they are resolved on first access (PEP 562) and
importing this package never imports :mod:`torchpp.tpp`.
"""

from torchpp.utils.event_data import MVEventData, BatchedMVEventData, DatasetStats, TokenRoles
from torchpp.utils.math import (
    LinearSpline,
    PiecewiseConstant,
    inverse_softplus,
    loglinear_cumulative_intensity,
    invert_CI,
    numerical_integration,
    trapezoidal_integration,
)
from torchpp.utils.batching import (
    BucketBatchSampler,
    TruncationStrategy,
    collate_batch_with_truncation,
    analyze_length_distribution,
    print_length_analysis,
)
from torchpp.utils.validation import is_validating, set_validation, validation

__all__ = [
    # Input validation switch
    "is_validating",
    "set_validation",
    "validation",
    # Event data
    "MVEventData",
    "TokenRoles",
    "BatchedMVEventData",
    "DatasetStats",
    # Math utilities
    "LinearSpline",
    "PiecewiseConstant",
    "inverse_softplus",
    "loglinear_cumulative_intensity",
    "invert_CI",
    "numerical_integration",
    "trapezoidal_integration",
    # Batching
    "BucketBatchSampler",
    "TruncationStrategy",
    "collate_batch_with_truncation",
    "analyze_length_distribution",
    "print_length_analysis",
    # Evaluation
    "evaluate_tpp",
    "format_metrics",
]

_LAZY = {
    "evaluate_tpp": "torchpp.evaluation",
    "format_metrics": "torchpp.evaluation",
}


# Compatibility modules of the evaluation layer, resolved on attribute access (``torchpp.utils.forecast``).
_ALIAS_MODULES = (
    "evaluation",
    "single_pass",
    "goodness_of_fit",
    "ll_decomposition",
    "forecast",
    "graph_recovery",
    "horizon_metrics",
    "unmarked_metrics",
    "fixed_count_forecast_metrics",
)


def __getattr__(name):
    import importlib

    if name in _ALIAS_MODULES:
        try:
            return importlib.import_module(f"{__name__}.{name}")
        except ImportError as exc:  # an optional dependency (scipy) is missing
            raise AttributeError(f"module {__name__!r} has no attribute {name!r} ({exc})") from exc
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY) | set(_ALIAS_MODULES))

"""torchpp — Multivariate Temporal Point Processes in PyTorch.

Top-level re-exports for the most commonly used symbols. Full subpackage
APIs are available under ``torchpp.tpp``, ``torchpp.modules``,
``torchpp.utils``, and ``torchpp.data``.
"""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("TorchPP")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0+unknown"

from torchpp.utils.event_data import MVEventData, BatchedMVEventData, DatasetStats, TokenRoles

from torchpp.tpp import *  # noqa: F401,F403  (every model, base class and config)
from torchpp.tpp import __all__ as _tpp_all

from torchpp.training import (
    FitResult,
    create_model,
    default_fit_config,
    fit,
    load_model,
    register_model,
    save_model,
)

from torchpp.data.base_dataset import TPPDataset
from torchpp.data.benchmark_data import BenchmarkDataset
from torchpp.data.io import sequences_from_dataframe, split_sequences
from torchpp.evaluation import (
    evaluate_tpp,
    forecast_metrics,
    forecast_samples,
    gof_time_rescaling,
    mark_calibration,
)
from torchpp.utils.validation import is_validating, set_validation, validation
from torchpp import plot  # noqa: F401  (matplotlib is imported lazily inside its functions)

__all__ = [
    "__version__",
    "MVEventData",
    "TokenRoles",
    "BatchedMVEventData",
    "DatasetStats",
    *_tpp_all,
    "create_model",
    "register_model",
    "fit",
    "FitResult",
    "default_fit_config",
    "save_model",
    "load_model",
    "evaluate_tpp",
    "forecast_metrics",
    "forecast_samples",
    "gof_time_rescaling",
    "mark_calibration",
    "sequences_from_dataframe",
    "split_sequences",
    "TPPDataset",
    "BenchmarkDataset",
    "set_validation",
    "validation",
    "is_validating",
]

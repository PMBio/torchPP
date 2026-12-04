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
from torchpp.utils.batching import (
    BucketBatchSampler,
    TruncationStrategy,
    collate_batch_with_truncation,
    analyze_length_distribution,
    print_length_analysis,
)

from torchpp.tpp import *  # noqa: F401,F403  (every model, base class and config)
from torchpp.tpp import __all__ as _tpp_all
from torchpp.training import (
    MODEL_ALIASES,
    MODEL_REGISTRY,
    VALID_MODEL_TYPES,
    FitConfig,
    FitResult,
    ArchConfig,
    build_arch,
    create_model,
    default_fit_config,
    fit,
    fit_hawkes_em,
    load_model,
    register_model,
    save_model,
)

from torchpp.data.base_dataset import TPPDataset
from torchpp.data.benchmark_data import BenchmarkDataset
from torchpp.data.registry import register_dataset
from torchpp.evaluation import (
    auprc,
    auroc,
    crps_fair,
    dataset_tie_report,
    evaluate_at_time,
    evaluate_tpp,
    expected_calibration_error,
    forecast_metrics,
    forecast_samples,
    ForecastRecord,
    format_metrics,
    gof_time_rescaling,
    graph_recovery_metrics,
    ks_pvalue,
    ks_statistic,
    mark_calibration,
    pce,
    score_contiguous_split,
)
from torchpp.evaluation.ll_decomposition import ll_decomposition
from torchpp.utils.laplace import LaplacePosterior, laplace_posterior
from torchpp.utils.validation import is_validating, set_validation, validation
from torchpp import plot  # noqa: F401  (matplotlib is imported lazily inside its functions)

__all__ = [
    "__version__",
    "MVEventData",
    "TokenRoles",
    "BatchedMVEventData",
    "DatasetStats",
    "BucketBatchSampler",
    "TruncationStrategy",
    "collate_batch_with_truncation",
    "analyze_length_distribution",
    "print_length_analysis",
    *_tpp_all,
    "create_model",
    "fit_hawkes_em",
    "register_model",
    "fit",
    "FitResult",
    "FitConfig",
    "ArchConfig",
    "build_arch",
    "evaluate_tpp",
    "evaluate_at_time",
    "auroc",
    "auprc",
    "crps_fair",
    "ForecastRecord",
    "graph_recovery_metrics",
    "ks_statistic",
    "ks_pvalue",
    "pce",
    "expected_calibration_error",
    "score_contiguous_split",
    "LaplacePosterior",
    "laplace_posterior",
    "forecast_metrics",
    "forecast_samples",
    "format_metrics",
    "default_fit_config",
    "register_dataset",
    "gof_time_rescaling",
    "mark_calibration",
    "ll_decomposition",
    "dataset_tie_report",
    "save_model",
    "load_model",
    "MODEL_REGISTRY",
    "MODEL_ALIASES",
    "VALID_MODEL_TYPES",
    "TPPDataset",
    "BenchmarkDataset",
    "set_validation",
    "validation",
    "is_validating",
]

"""Evaluation of fitted models: next-event metrics, forecasts, goodness of fit and recovery scores.

This layer sits above :mod:`torchpp.tpp`: it may import ``utils``, ``data``, ``modules`` and ``tpp``,
and none of them imports it at module level. A new metric that scores a model belongs here. A metric
that only needs arrays belongs in a module of its own without a ``tpp`` import. Modules:

* :mod:`~torchpp.evaluation.next_event`: :func:`evaluate_tpp`, the headline next-event metrics.
* :mod:`~torchpp.evaluation.single_pass`: the single-forward-pass path of ``evaluate_tpp``.
* :mod:`~torchpp.evaluation.goodness_of_fit`: time-rescaling and mark calibration.
* :mod:`~torchpp.evaluation.ll_decomposition`: likelihood decomposition by gap size.
* :mod:`~torchpp.evaluation.forecast`: sampled window forecasts (CRPS, AUROC, ...).
* :mod:`~torchpp.evaluation.horizon`: T-mAP and OTD set metrics on predicted event windows (needs no likelihood).
* :mod:`~torchpp.evaluation.graph_recovery`: recovered interaction graphs against ground truth.
* :mod:`~torchpp.evaluation.contiguous_split`: :func:`score_contiguous_split`, the ``omi`` test score.
* :mod:`~torchpp.evaluation.stats`: :func:`auroc` ``(labels, scores)``, the one implementation.
* :mod:`~torchpp.evaluation.protocols`: metrics of other papers, for reproduction only.

The function ``ll_decomposition`` is exported from :mod:`torchpp` and from its module
:mod:`torchpp.evaluation.ll_decomposition`, not from this package, so that the module name is not shadowed.
"""

from torchpp.evaluation.next_event import evaluate_at_time, evaluate_tpp, format_metrics
from torchpp.evaluation.forecast import ForecastRecord, crps_fair, forecast_metrics, forecast_samples
from torchpp.evaluation.goodness_of_fit import (
    expected_calibration_error,
    gof_time_rescaling,
    ks_pvalue,
    ks_statistic,
    mark_calibration,
    pce,
)
from torchpp.evaluation.graph_recovery import auprc, graph_recovery_metrics
from torchpp.evaluation.ll_decomposition import dataset_tie_report
from torchpp.evaluation.contiguous_split import score_contiguous_split
from torchpp.evaluation.stats import auroc

__all__ = [
    "evaluate_tpp",
    "evaluate_at_time",
    "format_metrics",
    "forecast_samples",
    "forecast_metrics",
    "ForecastRecord",
    "crps_fair",
    "gof_time_rescaling",
    "mark_calibration",
    "dataset_tie_report",
    "graph_recovery_metrics",
    "auprc",
    "ks_statistic",
    "ks_pvalue",
    "pce",
    "expected_calibration_error",
    "auroc",
    "score_contiguous_split",
]

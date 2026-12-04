"""Top-level names and the typing marker."""

from pathlib import Path

import pytest

import torchpp

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "name",
    ["create_model", "fit", "default_fit_config", "evaluate_tpp", "forecast_metrics", "gof_time_rescaling", "sequences_from_dataframe"],
)
def test_name_exported(name):
    assert callable(getattr(torchpp, name))
    assert name in torchpp.__all__


def test_every_exported_name_resolves():
    assert [n for n in torchpp.__all__ if not hasattr(torchpp, n)] == []


MOVED = {
    "auroc": "torchpp.evaluation", "auprc": "torchpp.evaluation", "crps_fair": "torchpp.evaluation",
    "ks_statistic": "torchpp.evaluation", "ks_pvalue": "torchpp.evaluation", "pce": "torchpp.evaluation",
    "expected_calibration_error": "torchpp.evaluation", "evaluate_at_time": "torchpp.evaluation",
    "ll_decomposition": "torchpp.evaluation.ll_decomposition", "dataset_tie_report": "torchpp.evaluation",
    "graph_recovery_metrics": "torchpp.evaluation", "score_contiguous_split": "torchpp.evaluation",
    "format_metrics": "torchpp.evaluation", "ForecastRecord": "torchpp.evaluation",
    "FitConfig": "torchpp.training", "ArchConfig": "torchpp.training", "build_arch": "torchpp.training",
    "MODEL_REGISTRY": "torchpp.training", "MODEL_ALIASES": "torchpp.training", "fit_hawkes_em": "torchpp.training",
    "register_objective": "torchpp.tpp", "ObjectiveSpec": "torchpp.tpp",
    "register_dataset": "torchpp.data", "BucketBatchSampler": "torchpp.utils",
    "laplace_posterior": "torchpp.utils", "LaplacePosterior": "torchpp.utils",
}


@pytest.mark.parametrize("name", sorted(MOVED))
def test_specialised_names_live_in_their_subpackage(name):
    import importlib

    assert name not in torchpp.__all__ and not hasattr(torchpp, name)
    assert hasattr(importlib.import_module(MOVED[name]), name)


def test_py_typed_present():
    assert (Path(torchpp.__file__).parent / "py.typed").is_file()


@pytest.mark.parametrize("package", ["torchpp.evaluation", "torchpp.training", "torchpp.utils", "torchpp.data", "torchpp.tpp"])
def test_every_name_in_a_subpackage_all_resolves(package):
    import importlib

    mod = importlib.import_module(package)
    assert [n for n in mod.__all__ if not hasattr(mod, n)] == []

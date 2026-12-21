"""Named Hawkes and neural models are compositions: ``create_model`` returns ``HawkesProcess`` / ``NeuralTPP``."""

import pytest
import torch

from torchpp.modules.intensity import (
    ConstantBaselineModule,
    ExpKernelModule,
    MLPKernelModule,
    MLPSplineKernelModule,
)
from torchpp.modules.nn.heads import THPHead
from torchpp.tpp.base_tpp import GenerativeTPP, IntensityBasedTPP
from torchpp.tpp.hawkes import HawkesProcess
from torchpp.tpp.neural import ANHNProcess, AttNHPProcess, IntensityFreeProcess, NeuralTPP, QuantileTPP
from torchpp.training import create_model, load_model, save_model
from torchpp.training.registry import MODEL_REGISTRY
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit

HAWKES = [m for m in MODEL_REGISTRY if m.endswith("_hawkes") and not m.startswith(("mamba", "inhibitive_spline_mlp"))]
OWN_CLASS = {"attnhp": AttNHPProcess, "anhn": ANHNProcess, "intensity_free": IntensityFreeProcess,
             "quantile_tpp": QuantileTPP, "cov_intensity_free": IntensityFreeProcess}
NEURAL = ["neural_poisson", "neural_log_linear", "neural_spline", "neural_mlp", "neural_piecewise_constant", "thp",
          "sahp", "nhp", "rmtpp", "fullynn", "odetpp", "s2p2", "mamba_hawkes", "local_thp", "cov_rmtpp"]
ROUND_TRIP = [m for m, spec in MODEL_REGISTRY.items() if not issubclass(spec.cls, GenerativeTPP)]


def _batch():
    seqs = [
        MVEventData(torch.tensor([0.4, 1.1, 1.3]), torch.tensor([0, 1, 2]), T_obs=2.0),
        MVEventData(torch.tensor([0.7]), torch.tensor([1]), T_obs=2.0),
    ]
    return BatchedMVEventData.from_sequences(seqs)


@pytest.mark.parametrize("model_type", HAWKES)
def test_hawkes_models_are_one_class(model_type):
    model = create_model(model_type, D=3, seed=0)
    assert type(model) is HawkesProcess
    assert MODEL_REGISTRY[model_type].cls is HawkesProcess


@pytest.mark.parametrize("model_type", NEURAL)
def test_neural_models_are_one_class(model_type):
    model = create_model(model_type, D=3, seed=0)
    assert type(model) is NeuralTPP
    assert MODEL_REGISTRY[model_type].cls is NeuralTPP


@pytest.mark.parametrize("model_type,cls", sorted(OWN_CLASS.items()))
def test_models_with_their_own_hooks_keep_their_class(model_type, cls):
    assert type(create_model(model_type, D=3, seed=0)) is cls


def test_mamba_and_local_attention_share_the_thp_head():
    for model_type in ("thp", "mamba_hawkes", "local_thp"):
        assert type(create_model(model_type, D=3, seed=0).head) is THPHead


def test_link_models_carry_their_link_and_default_integration():
    plain = create_model("const_exp_hawkes", D=3, seed=0)
    assert plain.is_additive and plain.ci_config.mode == "closed_form"
    linked = create_model("inhibitive_const_exp_hawkes", D=3, seed=0, arch={"link": "relu"})
    assert not linked.is_additive and linked.link_name == "relu" and linked.ci_config.placement == "global"
    assert linked.baseline.constrained and not linked.kernel.constrained
    assert isinstance(plain.baseline, ConstantBaselineModule) and isinstance(plain.kernel, ExpKernelModule)


@pytest.mark.parametrize("model_type,kernel", [("inhibitive_spline_mlp_hawkes", MLPKernelModule),
                                               ("inhibitive_spline_mlpspline_hawkes", MLPSplineKernelModule)])
def test_neural_kernels_integrate_per_interval(model_type, kernel):
    model = create_model(model_type, D=3, seed=0)
    assert isinstance(model.kernel, kernel)
    assert (model.ci_config.mode, model.ci_config.placement) == ("numerical", "interval")


@pytest.mark.parametrize("model_type", ROUND_TRIP)
def test_registered_model_round_trips_through_a_checkpoint(tmp_path, model_type):
    intensity_based = issubclass(MODEL_REGISTRY[model_type].cls, IntensityBasedTPP)
    model = create_model(model_type, D=3, seed=1, arch={"ci": {"n_points": 7}} if intensity_based else None)
    model.eval()
    loaded = load_model(save_model(tmp_path / "m.pth", model))
    assert type(loaded) is type(model) and loaded.model_type == model_type
    ts = _batch()
    with torch.no_grad():
        torch.manual_seed(0)  # a numerical integral may draw random nodes
        want = model.likelihood(ts)
        torch.manual_seed(0)
        assert torch.equal(loaded.likelihood(ts), want)

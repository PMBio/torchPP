"""The code of docs/extending.md runs: the example head, the kernel recipe and the registration."""

import re
import warnings
from pathlib import Path

import pytest
import torch

import torchpp
from torchpp import BatchedMVEventData, HawkesProcess, MVEventData, evaluate_tpp
from torchpp.modules.intensity import ConstantBaselineModule
from torchpp.tpp.base_tpp import SamplingConfig
from torchpp.training.registry import MODEL_REGISTRY

pytestmark = pytest.mark.unit

DOC = Path(__file__).resolve().parents[2] / "docs" / "extending.md"


def _block(marker: str) -> str:
    blocks = re.findall(r"```python\n(.*?)```", DOC.read_text(), flags=re.S)
    found = [b for b in blocks if marker in b]
    assert len(found) == 1, f"expected one python block containing {marker!r}, found {len(found)}"
    return found[0]


def _sequences(n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        t = torch.sort(torch.rand(6, generator=g) * 10).values
        out.append(MVEventData(t, torch.randint(0, 3, (6,), generator=g), T_obs=10.0))
    return out


def test_example_head_is_a_proper_distribution_and_evaluates_without_warnings():
    ns: dict = {}
    exec(_block("class ExpDecayHead"), ns)
    model = ns["NeuralTPP"](ns["GRUEncoder"](num_event_types=3, n_embd=16), ns["ExpDecayHead"](16, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics = evaluate_tpp(model, _sequences())
    assert all(torch.isfinite(torch.as_tensor(float(v))) for v in metrics.values() if isinstance(v, (int, float)))


def test_custom_head_registers_and_builds_through_create_model():
    ns: dict = {}
    exec(_block("class ExpDecayHead"), ns)
    try:
        exec(_block("exp_decay_gru"), ns)
        model = ns["model"]
        assert type(model).__name__ == "NeuralTPP" and model.D == 3
    finally:
        MODEL_REGISTRY.pop("exp_decay_gru", None)


def test_kernel_recipe_integral_matches_the_intensity():
    ns: dict = {}
    exec(_block("class ConstKernel"), ns)
    kernel = ns["ConstKernel"](2)
    ts = MVEventData(torch.tensor([1.0, 2.0]), torch.tensor([0, 1]), T_obs=4.0)
    batch = BatchedMVEventData.from_sequences([ts])
    alpha = kernel.transform_params()[0].detach()
    # events at 1 (type 0) and 2 (type 1); Λ_d(4) = alpha[d,0]*3 + alpha[d,1]*2
    expect = alpha[:, 0] * 3.0 + alpha[:, 1] * 2.0
    got = kernel.cumulative_intensity(torch.tensor([4.0]), batch)[0].detach()
    assert torch.allclose(got, expect, atol=1e-6)
    # the intensity after both events is alpha[:,0] + alpha[:,1]
    lam = kernel.intensity(torch.tensor([3.0]), batch)[0].detach()
    assert torch.allclose(lam, alpha.sum(1), atol=1e-6)


def test_kernel_recipe_composes_into_a_hawkes_process():
    ns: dict = {}
    exec(_block("class ConstKernel"), ns)
    model = HawkesProcess(ConstantBaselineModule(2), ns["ConstKernel"](2), D=2)
    batch = BatchedMVEventData.from_sequences(
        [MVEventData(torch.tensor([1.0, 2.0, 3.5]), torch.tensor([0, 1, 0]), T_obs=5.0)]
    )
    assert torch.isfinite(model.likelihood(batch)).all()


def test_kernel_recipe_evaluates_and_samples():
    ns: dict = {}
    exec(_block("class ConstKernel"), ns)
    torch.manual_seed(0)
    model = HawkesProcess(ConstantBaselineModule(3), ns["ConstKernel"](3), D=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics = evaluate_tpp(model, _sequences())
    assert all(torch.isfinite(torch.as_tensor(float(v))) for v in metrics.values() if isinstance(v, (int, float)))
    for mode in ("inversion", "thinning"):
        sample = model.sample(_sequences(1)[0], num_steps=5, rng=0, sampling_config=SamplingConfig(mode=mode))
        assert len(sample.times) == 5 and all(torch.isfinite(t).all() for t in sample.times)


def test_registration_examples_register_and_build_through_create_model():
    ns: dict = {}
    try:
        exec(_block("@torchpp.register_model(\"my_tpp\""), ns)
        assert type(ns["model"]).__name__ == "MyTPP" and ns["model"].D == 3
        exec(_block("class MyTPPArch"), ns)
        assert ns["model"].D == 3 and MODEL_REGISTRY["my_tpp_arch"].config_cls is ns["MyTPPArch"]
        metrics = evaluate_tpp(ns["model"], _sequences())
        assert metrics["num_predictions"] > 0
    finally:
        MODEL_REGISTRY.pop("my_tpp", None)
        MODEL_REGISTRY.pop("my_tpp_arch", None)

"""``time_quantile`` accepts a Python float, a 0-dim tensor or a ``(B,)`` tensor for ``u``."""

import pytest
import torch
from helpers import create_model
from torchpp.utils.event_data import BatchedMVEventData


@pytest.mark.parametrize("name", ["const_exp_hawkes", "thp", "intensity_free"])
def test_time_quantile_scalar_tensor_equals_float(name):
    times = [torch.tensor([0.2, 0.8], dtype=torch.float64), torch.tensor([0.1, 1.2], dtype=torch.float64)]
    types = [torch.tensor([0, 1]), torch.tensor([2, 0])]
    batch = BatchedMVEventData(times, types).to("cpu")
    model = create_model(name).to("cpu")
    ref = model.time_quantile(0.5, batch)
    scalar = model.time_quantile(torch.tensor(0.5, dtype=torch.float64), batch)
    vec = model.time_quantile(torch.tensor([0.5, 0.5], dtype=torch.float64), batch)
    assert scalar.shape == (2,)
    assert torch.allclose(scalar, ref) and torch.allclose(vec, ref)


def test_forced_newton_quantile_is_deterministic_for_a_numerical_model():
    from torchpp import create_model
    from torchpp.tpp.base_tpp import CIConfig, SamplingConfig

    torch.manual_seed(0)
    t = torch.cumsum(torch.rand(30, dtype=torch.float64) * 0.5, 0)
    batch = BatchedMVEventData([t], [torch.randint(0, 3, (30,))])
    model = create_model("thp", D=3, seed=0).eval()
    model.ci_config = CIConfig(mode="numerical", n_points=20)  # Monte-Carlo trapezoid rule by default
    with model.use_sampling(SamplingConfig(inversion_method="newton")):
        qs = torch.stack([model.time_quantile(0.5, batch) for _ in range(4)])
    assert float((qs.max() - qs.min())) == 0.0

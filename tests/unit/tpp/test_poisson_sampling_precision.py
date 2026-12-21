"""PoissonProcess closed-form sampling keeps its resolution at large absolute times."""

import pytest
import torch
from torchpp import MVEventData
from torchpp.tpp.baseline import PoissonProcess, PoissonProcessParams


@pytest.mark.parametrize("t0,dtype", [(1.0e5, torch.float64), (1.0e6, torch.float64), (1.0e6, torch.float32)])
def test_poisson_times_strictly_increase_at_large_t(t0, dtype):
    rate = 20.0
    model = PoissonProcess(params=PoissonProcessParams(mu=torch.tensor([rate / 2, rate / 2])))
    hist = MVEventData(torch.tensor([t0], dtype=dtype), torch.tensor([0]))
    s = model.sample(hist, num_steps=200, rng=0)
    assert len(s.times) == 200
    assert all(t.shape == (1,) and t.dtype == torch.float64 for t in s.times)
    t = torch.cat(s.times)
    gaps = torch.diff(torch.cat([torch.tensor([t0], dtype=torch.float64), t]))
    assert bool((gaps > 0).all())
    assert float(gaps.mean()) == pytest.approx(1.0 / rate, rel=0.25)

"""Sampling and forecasting keep the conditioning sequence's covariates."""

import pytest
import torch

from helpers import DEVICE, create_model
from torchpp.tpp import SamplingConfig
from torchpp.utils.event_data import BatchedMVEventData, MVEventData
from torchpp.evaluation.forecast import forecast_samples

pytestmark = pytest.mark.unit

COV = {"x": torch.tensor([0.5, -1.0], dtype=torch.float64), "g": torch.tensor([2.0], dtype=torch.float64)}


def _history(cov=True):
    return MVEventData(
        torch.tensor([0.3, 0.9, 1.4], dtype=torch.float64, device=DEVICE),
        torch.tensor([0, 2, 1], device=DEVICE),
        covariates={k: v.to(DEVICE) for k, v in COV.items()} if cov else None,
        T_obs=1.6,
    )


def _assert_cov(seq):
    assert seq.covariates is not None
    assert set(seq.covariates) == set(COV)
    for k, v in COV.items():
        assert torch.equal(seq.covariates[k].cpu(), v)


@pytest.mark.parametrize("model_type", ["poisson", "const_exp_hawkes", "intensity_free", "nhp"])
@pytest.mark.parametrize("terminating", [False, True])
def test_sample_returns_sequence_with_covariates(model_type, terminating):
    model = create_model(model_type, terminating=terminating).eval()
    with torch.no_grad():
        out = model.sample(_history(), num_steps=4, rng=3)
    _assert_cov(out.sequence)


@pytest.mark.parametrize("mode", ["inversion", "thinning"])
def test_sampler_conditions_on_covariates(mode, monkeypatch):
    model = create_model("const_exp_hawkes").eval()
    seen = []
    orig = type(model)._intensity_scaled

    def spy(self, t, ts):
        seen.append(ts.covariates)
        return orig(self, t, ts)

    monkeypatch.setattr(type(model), "_intensity_scaled", spy)
    with torch.no_grad():
        model.sample(_history(), num_steps=3, rng=1, sampling_config=SamplingConfig(mode=mode))
    assert seen and all(c is not None for c in seen)
    assert all(torch.equal(c["x"].cpu(), COV["x"][None]) for c in seen)


def test_covariate_free_sampling_unchanged_shape():
    model = create_model("const_exp_hawkes").eval()
    out = model.sample(_history(cov=False), num_steps=3, rng=1)
    assert out.sequence.covariates is None


def test_forecast_history_carries_covariates():
    model = create_model("poisson").eval()
    t = torch.arange(1, 21, dtype=torch.float64)
    seq = MVEventData(t, torch.zeros(20, dtype=torch.long), covariates=dict(COV), T_obs=21.0)
    recs = forecast_samples(model, [seq], horizon=3.0, num_samples=2, seed=0)
    assert recs
    _assert_cov(recs[0].history)


def test_slicing_a_sequence_keeps_its_covariates():
    seq = _history()
    part = seq[:2]
    assert len(part) == 2
    _assert_cov(part)
    assert _history(cov=False)[:2].covariates is None
    model = create_model("const_exp_hawkes", 3).eval()
    out = model.sample(part, num_steps=2, rng=1)
    assert len(out.sequence.time_points) == 4
    _assert_cov(out.sequence)

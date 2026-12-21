"""One per-interval CI computation serves the likelihood and single-pass evaluation."""

from __future__ import annotations

import inspect
from dataclasses import replace

import pytest
import torch

from helpers import create_model
from torchpp.evaluation import single_pass
from torchpp.tpp.base_tpp import CIConfig
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit

_NUMERICAL = ("nhp", "thp", "attnhp", "anhn", "s2p2")
_CLOSED = ("neural_spline", "neural_poisson")


def _batch():
    seqs = [
        MVEventData(torch.tensor([0.4, 1.1, 1.3, 2.0]), torch.tensor([0, 1, 0, 1]), T_obs=2.6),
        MVEventData(torch.tensor([0.7, 1.5]), torch.tensor([1, 1]), T_obs=3.0),
    ]
    return BatchedMVEventData.from_sequences(seqs)


@pytest.mark.parametrize("name", _NUMERICAL)
@pytest.mark.parametrize("chunk", [None, 3])
@pytest.mark.parametrize("terminating", [False, True])
def test_numerical_per_interval_sum_is_the_cumulative_intensity(name, chunk, terminating):
    model = create_model(name, terminating=terminating).eval()
    cfg = CIConfig(mode="numerical", placement="interval", rule="trapezoidal", n_points=7, chunk_size=chunk)
    ts = model._scaled_ts(_batch())
    T = ts.T_obs.to(ts.time_points.dtype)
    with torch.no_grad():
        lo, hi = model._interval_bounds(ts, None, T)
        per_interval = model._per_interval_ci(ts, lo, hi, cfg)
        assert per_interval.shape == (*lo.shape, model.D)
        assert torch.equal(per_interval.sum(dim=1), model._cumulative_intensity_scaled(T, ts, ci_config=cfg))
        assert model._ci_uses_interval_route(cfg)


@pytest.mark.parametrize("name", _CLOSED)
@pytest.mark.parametrize("terminating", [False, True])
def test_closed_form_per_interval_sum_is_the_cumulative_intensity(name, terminating):
    model = create_model(name, terminating=terminating).eval()
    cfg = CIConfig(mode="closed_form")
    ts = model._scaled_ts(_batch())
    T = ts.T_obs.to(ts.time_points.dtype)
    with torch.no_grad():
        lo, hi = model._interval_bounds(ts, None, T)
        assert torch.equal(model._per_interval_ci(ts, lo, hi, cfg).sum(dim=1), model._closed_form_ci(ts, None, T))
        assert model._ci_uses_interval_route(cfg)


def test_route_predicate_follows_the_model():
    poisson = create_model("poisson")  # a global closed form, no per-interval hook
    assert not poisson._ci_uses_interval_route(CIConfig(mode="closed_form"))
    assert not poisson._ci_uses_interval_route(CIConfig(mode="numerical", placement="global"))
    assert poisson._ci_uses_interval_route(CIConfig(mode="numerical", placement="interval"))
    spline = create_model("neural_spline")
    assert spline._ci_uses_interval_route(CIConfig(mode="closed_form"))


def test_single_pass_has_no_interval_quadrature_of_its_own():
    src = inspect.getsource(single_pass)
    for private in ("_interval_quadrature_grid", "_interval_intensities", "right_limit", "model._interval_ci("):
        assert private not in src, private


def test_numerical_per_interval_ci_matches_the_poisson_rate_times_width():
    model = create_model("poisson").double().eval()
    cfg = CIConfig(mode="numerical", placement="interval", rule="trapezoidal", n_points=5)
    ts = model._scaled_ts(_batch())
    T = ts.T_obs.to(torch.float64)
    (mu,) = model.baseline.transform_params()
    with torch.no_grad():
        lo, hi = model._interval_bounds(ts, None, T)
        got = model._per_interval_ci(ts, lo, hi, cfg)
    expected = mu.to(torch.float64) * (hi - lo).unsqueeze(-1)
    assert torch.allclose(got, expected, rtol=1e-10, atol=1e-12)


def test_numerical_per_interval_sum_matches_the_global_closed_form_of_a_hawkes_model():
    model = create_model("const_exp_hawkes").double().eval()
    cfg = CIConfig(mode="numerical", placement="interval", rule="trapezoidal", n_points=801)
    ts = model._scaled_ts(_batch())
    T = ts.T_obs.to(torch.float64)
    with torch.no_grad():
        lo, hi = model._interval_bounds(ts, None, T)
        numeric = model._per_interval_ci(ts, lo, hi, cfg).sum(dim=1)
        closed = model._closed_form_ci(ts, None, T)  # the model's own global closed form
    assert torch.allclose(numeric, closed, rtol=1e-4, atol=1e-8)

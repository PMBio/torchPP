"""Thinning sampler: window length for rising rates, exact bound raises, float64 time arithmetic."""

import math
import warnings

import pytest
import torch

from torchpp import MVEventData
from torchpp.tpp.base_tpp import IntensityBasedTPP, SamplingConfig
from torchpp.tpp.baseline import LogLinearPoissonParams, LogLinearPoissonProcess


class _Linear(IntensityBasedTPP):
    """History-free intensity ``1 + t`` on one type."""

    def _intensities_at_queries(self, q, ts):
        return (1.0 + q).unsqueeze(-1)

    def _interval_ci(self, ts, lo, hi):
        return (hi - lo + 0.5 * (hi**2 - lo**2)).unsqueeze(-1)


def _ks(values, cdf):
    n = len(values)
    u = sorted(cdf(v) for v in values)
    return max(max(abs((j + 1) / n - x), abs(x - j / n)) for j, x in enumerate(u))


@pytest.mark.parametrize("mu,slope", [(-3.0, 1.0), (-1.0, 0.5), (-6.0, 2.0)])
def test_thinning_rising_intensity_matches_exact_law(mu, slope):
    model = LogLinearPoissonProcess(params=LogLinearPoissonParams(mu=torch.tensor([mu]), slope=torch.tensor([slope])))
    hist = MVEventData(torch.tensor([0.0], dtype=torch.float64), torch.tensor([0]))
    cfg = SamplingConfig(mode="thinning")
    first = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a failed draw warns
        for seed in range(300):
            s = model.sample(hist, num_steps=1, rng=seed, sampling_config=cfg)
            assert len(s.times) == 1
            first.append(float(s.times[0]))
    cdf = lambda x: 1.0 - math.exp(-math.exp(mu) * math.expm1(slope * x) / slope)
    assert _ks(first, cdf) < 1.36 / math.sqrt(300) * 1.3


def test_thinning_window_shrinks_when_rate_starts_at_zero():
    class Ramp(_Linear):
        def _intensities_at_queries(self, q, ts):
            return q.unsqueeze(-1)  # zero at the origin

    model = Ramp(D=1)
    hist = MVEventData(torch.tensor([0.0], dtype=torch.float64), torch.tensor([0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = model.sample(hist, num_steps=3, rng=0, sampling_config=SamplingConfig(mode="thinning"))
    assert len(s.times) == 3


def _wave_model():
    class Wave(_Linear):
        def _intensities_at_queries(self, q, ts):
            return (1.0 + 0.2 * torch.cos(q)).unsqueeze(-1)  # in [0.8, 1.2]

        def _interval_ci(self, ts, lo, hi):
            return (hi - lo + 0.2 * (torch.sin(hi) - torch.sin(lo))).unsqueeze(-1)

    model = Wave(D=1)
    model.eval()
    return model


def test_thinning_dominating_bound_gives_exact_law(monkeypatch):
    model = _wave_model()
    hist = MVEventData(torch.tensor([0.0], dtype=torch.float64), torch.tensor([0]))
    monkeypatch.setattr(
        type(model), "_thinning_upper_bound", lambda self, b, t, cfg: (torch.full((), 2.0, dtype=torch.float64), t + 1000.0)
    )
    cfg = SamplingConfig(mode="thinning")
    n = 2000
    xs = [float(model.sample(hist, num_steps=1, rng=i, sampling_config=cfg).times[0]) for i in range(n)]
    assert _ks(xs, lambda x: 1.0 - math.exp(-(x + 0.2 * math.sin(x)))) < 1.36 / math.sqrt(n) * 1.3


def test_thinning_bound_violation_warns_and_still_samples(monkeypatch):
    model = _wave_model()
    hist = MVEventData(torch.tensor([0.0], dtype=torch.float64), torch.tensor([0]))
    monkeypatch.setattr(
        type(model), "_thinning_upper_bound", lambda self, b, t, cfg: (torch.full((), 0.5, dtype=torch.float64), t + 1000.0)
    )
    with pytest.warns(UserWarning, match="bound exceeded"):
        s = model.sample(hist, num_steps=3, rng=0, sampling_config=SamplingConfig(mode="thinning"))
    assert len(s.times) == 3


def test_thinning_dominating_bound_does_not_warn():
    model = _wave_model()
    hist = MVEventData(torch.tensor([0.0], dtype=torch.float64), torch.tensor([0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.sample(hist, num_steps=5, rng=0, sampling_config=SamplingConfig(mode="thinning"))


def test_thinning_float32_history_returns_float64_times():
    model = _Linear(D=1)
    hist = MVEventData(torch.tensor([1.0e5], dtype=torch.float32), torch.tensor([0]))

    class Flat(_Linear):
        def _intensities_at_queries(self, q, ts):
            return torch.ones_like(q).unsqueeze(-1) * 50.0

        def _interval_ci(self, ts, lo, hi):
            return (50.0 * (hi - lo)).unsqueeze(-1)

    model = Flat(D=1)
    s = model.sample(hist, num_steps=5, rng=0, sampling_config=SamplingConfig(mode="thinning"))
    assert all(t.dtype == torch.float64 for t in s.times)
    t = torch.stack([x.reshape(()) for x in s.times])
    assert bool((t[1:] > t[:-1]).all())  # gaps of ~0.02 survive at t = 1e5

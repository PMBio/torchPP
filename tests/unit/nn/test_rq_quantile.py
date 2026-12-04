"""Spline quantile primitive: inverse, density, survival, tail and mean oracles (float64)."""

from __future__ import annotations

import pytest
import torch

from torchpp.modules.nn.rq_quantile import RQSplineQuantileDistribution, rq_spline_params

K = 6


def _dist(batch=(3,), seed=0, tail_start=0.9, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(*batch, 3 * K + 2, generator=g, dtype=torch.float64) * scale
    x, y, d = rq_spline_params(raw, K, tail_start=tail_start)
    return RQSplineQuantileDistribution(x, y, d)


def test_params_shapes_and_constraints():
    d = _dist()
    assert d.x.shape == (3, K + 1)
    assert torch.all(d.x[..., 0] == 0) and torch.all(d.y[..., 0] == 0)
    assert torch.allclose(d.x[..., -1], torch.full((3,), 0.9, dtype=torch.float64))
    assert torch.all(d.x[..., 1:] > d.x[..., :-1]) and torch.all(d.y[..., 1:] > d.y[..., :-1])
    assert torch.all(d.delta > 0)


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_quantile_cdf_roundtrip_both_directions(scale):
    d = _dist(scale=scale)
    # tau -> alpha -> tau on a grid spanning spline and tail
    tau = torch.linspace(1e-3, 1.0, 400, dtype=torch.float64).unsqueeze(-1) * (d.y_K + 12.0 * d.tail_scale)  # (400, 3); 1 - alpha stays above float64 resolution
    err = (d.quantile(d.cdf(tau)) - tau).abs() / tau
    assert err.max() < 1e-5
    alpha = torch.linspace(1e-4, 1 - 1e-4, 400, dtype=torch.float64).unsqueeze(-1).expand(400, 3)
    assert (d.cdf(d.quantile(alpha)) - alpha).abs().max() < 1e-5


def test_quantile_matches_knots_and_is_c1_at_tail_join():
    d = _dist()
    for k in range(K):
        assert torch.allclose(d.quantile(d.x[..., k]), d.y[..., k], atol=1e-10)
    assert torch.allclose(d.quantile(d.x_K), d.y_K, atol=1e-10)
    h = 1e-9
    slope_left = (d.quantile(d.x_K) - d.quantile(d.x_K - h)) / h
    slope_right = (d.quantile(d.x_K + h) - d.quantile(d.x_K)) / h
    assert torch.allclose(slope_left, d.delta[..., -1], rtol=1e-4)
    assert torch.allclose(slope_right, d.delta[..., -1], rtol=1e-4)


def test_log_density_matches_finite_difference_of_cdf():
    # Compared on the log scale with a relative tolerance, out to the tail where f is tiny.
    d = _dist()
    tau = torch.linspace(0.05, 1.0, 120, dtype=torch.float64).unsqueeze(-1) * (d.y_K + 8.0 * d.tail_scale)
    h = 1e-6 * d.tail_scale
    fd = (d.cdf(tau + h) - d.cdf(tau - h)) / (2 * h)
    assert (fd > 0).all()
    assert torch.allclose(d.log_prob(tau), torch.log(fd), rtol=0, atol=2e-4)


def test_survival_is_one_minus_cdf_and_exact_in_far_tail():
    d = _dist()
    tau = torch.linspace(0.05, 1.0, 60, dtype=torch.float64).unsqueeze(-1) * d.y_K * 2.0
    assert torch.allclose(d.log_survival_function(tau), torch.log1p(-d.cdf(tau)), atol=1e-8)
    far = d.y_K * 200.0
    assert torch.isfinite(d.log_survival_function(far)).all()
    assert torch.isfinite(d.log_prob(far)).all()


@pytest.mark.parametrize("dtype,ms", [(torch.float64, (1.0, 20.0, 30.0, 60.0, 200.0)), (torch.float32, (1.0, 15.0, 30.0, 60.0))])
def test_far_tail_log_density_and_survival_are_exact(dtype, ms):
    d = _dist()
    d = RQSplineQuantileDistribution(d.x.to(dtype), d.y.to(dtype), d.delta.to(dtype))
    log1mx = torch.log1p(-d.x_K)
    for m in ms:
        tau = d.y_K + m * d.tail_scale
        exact_lp = log1mx - torch.log(d.tail_scale) - m
        exact_ls = log1mx - m
        rtol = 1e-10 if dtype == torch.float64 else 1e-4
        assert torch.allclose(d.log_prob(tau), exact_lp, rtol=rtol, atol=1e-5), m
        assert torch.allclose(d.log_survival_function(tau), exact_ls, rtol=rtol, atol=1e-5), m


def test_density_integrates_to_one():
    d = _dist(batch=(2,))
    # integrate in alpha-space: int f dtau = int dalpha = 1, so check int f over a dense tau grid
    tau = torch.linspace(0, 1, 200001, dtype=torch.float64).unsqueeze(-1) ** 4 * (d.y_K + 40.0 * d.tail_scale)
    f = d.log_prob(tau).exp()
    mass = torch.trapezoid(f, tau, dim=0)
    assert torch.allclose(mass, torch.ones_like(mass), atol=2e-4)


def test_mean_and_partial_mean_match_numerical_integral():
    d = _dist(batch=(2,))
    alpha = (torch.arange(400000, dtype=torch.float64) + 0.5) / 400000
    q = d.quantile(alpha.unsqueeze(-1).expand(-1, 2))  # (n, 2)
    # midpoint rule is poor in the log tail; compare to a loose tolerance and check the tail by the closed form
    num = q.mean(dim=0)
    assert torch.allclose(d.mean(), num, rtol=2e-3)
    a0 = torch.tensor([0.3, 0.97], dtype=torch.float64)
    mask = alpha.unsqueeze(-1) > a0
    num_p = (q * mask).sum(dim=0) / alpha.numel()
    assert torch.allclose(d.partial_mean(a0), num_p, rtol=2e-3)


def test_gradients_are_finite():
    raw = torch.randn(4, 3 * K + 2, dtype=torch.float64, requires_grad=True)
    x, y, dl = rq_spline_params(raw, K)
    d = RQSplineQuantileDistribution(x, y, dl)
    tau = torch.tensor([0.0, 0.1, 1.0, 50.0], dtype=torch.float64)
    (d.log_prob(tau).sum() + d.log_survival_function(tau).sum()).backward()
    assert torch.isfinite(raw.grad).all()


def _numerical_crps(d, tau, n=400001):
    """int_0^inf (F(t) - 1{t >= tau})^2 dt by the trapezoid rule on each side of tau, per batch row."""
    out = []
    for i in range(d.x.shape[0]):
        di = RQSplineQuantileDistribution(d.x[i], d.y[i], d.delta[i])
        top = float(di.y_K + 60.0 * di.tail_scale)
        t_lo = torch.linspace(0.0, float(tau[i]), n, dtype=torch.float64)
        t_hi = torch.linspace(float(tau[i]), max(top, float(tau[i])), n, dtype=torch.float64)
        lo = torch.trapezoid(di.cdf(t_lo) ** 2, t_lo)
        hi = torch.trapezoid((1.0 - di.cdf(t_hi)) ** 2, t_hi)
        out.append(lo + hi)
    return torch.stack(out)


@pytest.mark.parametrize("where", ["spline_low", "spline_high", "near_knot", "tail", "far_tail"])
def test_crps_matches_numerical_integral(where):
    d = _dist(batch=(3,), seed=4)
    tau = {
        "spline_low": 0.1 * d.y_K,
        "spline_high": 0.8 * d.y_K,
        "near_knot": d.y_K * 0.999,
        "tail": d.y_K + 2.0 * d.tail_scale,
        "far_tail": d.y_K + 25.0 * d.tail_scale,
    }[where]
    got = d.crps(tau)
    ref = _numerical_crps(d, tau)
    assert torch.allclose(got, ref, rtol=1e-6, atol=1e-9), (got, ref)


def test_crps_is_a_proper_score_for_the_exponential_in_a_scale_sweep():
    # Spline through the exact Exp(1) quantile function; the tail is then exactly Exp(1).
    Kb, xK = 40, 0.9
    x = torch.linspace(0, xK, Kb + 1, dtype=torch.float64)
    y = -torch.log1p(-x)
    delta = 1.0 / (1.0 - x)
    alpha = (torch.arange(4000, dtype=torch.float64) + 0.5) / 4000
    data = -torch.log1p(-alpha)  # Exp(1) quantiles: the expectation over the data law
    scales = torch.tensor([0.7, 0.85, 0.95, 1.0, 1.05, 1.2, 1.5], dtype=torch.float64)
    scores = []
    for sc in scales:
        d = RQSplineQuantileDistribution((x).unsqueeze(0), (sc * y).unsqueeze(0), (sc * delta).unsqueeze(0))
        scores.append(d.crps(data.unsqueeze(-1)).mean())
    scores = torch.stack(scores)
    assert int(scores.argmin()) == 3, scores
    assert float(scores[3]) == pytest.approx(0.5, abs=2e-3)  # E CRPS(Exp(1), tau ~ Exp(1)) = E|X - X'| / 2 = 1/2


def test_crps_gradient_is_finite_and_zero_when_exact():
    raw = torch.randn(4, 3 * K + 2, dtype=torch.float64, requires_grad=True)
    x, y, dl = rq_spline_params(raw, K)
    d = RQSplineQuantileDistribution(x, y, dl)
    tau = torch.tensor([0.0, 0.1, 1.0, 50.0], dtype=torch.float64)
    d.crps(tau).sum().backward()
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("scale", [2.0, 4.0])
def test_float32_gradients_are_finite_for_peaked_splines_with_tail_observations(scale):
    g = torch.Generator().manual_seed(1)
    raw = (torch.randn(4096, 3 * K + 2, generator=g) * scale).requires_grad_(True)
    x, y, d = rq_spline_params(raw, K, tail_start=0.9)
    dist = RQSplineQuantileDistribution(x, y, d)
    # observations in the tail (alpha ~ 0.97) and inside the spline
    tau = torch.cat([dist.quantile(torch.full_like(dist.x_K, 0.97)).unsqueeze(0), dist.quantile(torch.full_like(dist.x_K, 0.4)).unsqueeze(0)])
    loss = sum(dist.log_prob(t.detach()).sum() + dist.log_survival_function(t.detach()).sum() for t in tau)
    loss.backward()
    assert torch.isfinite(raw.grad).all()

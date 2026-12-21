"""Log-linear cumulative intensity keeps full precision at small slopes."""

import pytest
import torch

from torchpp.utils.math import loglinear_cumulative_intensity


@pytest.mark.parametrize("w", [1e-2, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 0.0, -1e-6, -1e-3, 0.5, -0.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matches_float64_reference(w, dtype):
    T = torch.tensor([0.01, 0.3, 1.0, 7.0, 50.0], dtype=torch.float64)
    mu = torch.full_like(T, -0.4)
    slope = torch.full_like(T, w)
    exact = torch.exp(mu) * (T if w == 0.0 else torch.expm1(slope * T) / slope)
    got = loglinear_cumulative_intensity(mu.to(dtype), slope.to(dtype), T.to(dtype)).double()
    rel = ((got - exact).abs() / exact).max().item()
    assert rel < (2e-6 if dtype == torch.float32 else 1e-13)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gradient_is_finite_and_accurate_near_zero_slope(dtype):
    T = torch.tensor([0.5, 3.0, 40.0], dtype=dtype)
    for w in (0.0, 1e-9, 1e-6, 1e-3):
        slope = torch.full_like(T, w, requires_grad=True)
        loglinear_cumulative_intensity(torch.zeros_like(T), slope, T).sum().backward()
        expected = (T * T / 2) * (1 + 2 * w * T / 3)  # d/db of T(1 + bT/2 + (bT)^2/6), to first order in b
        assert torch.isfinite(slope.grad).all()
        assert torch.allclose(slope.grad, expected, rtol=1e-3)


def test_large_argument_masked_branch_has_finite_gradient():
    """A huge T in the unused branch must not poison the gradient with inf * 0."""
    T = torch.tensor([1e4], dtype=torch.float32)
    slope = torch.tensor([1e-9], requires_grad=True)
    loglinear_cumulative_intensity(torch.zeros(1), slope, T).sum().backward()
    assert torch.isfinite(slope.grad).all()


def test_large_exponent_with_very_negative_intercept_stays_finite_float32():
    """exp(mu + w T) is representable although expm1(w T) alone overflows in float32."""
    mu = torch.tensor([-60.0], requires_grad=True)
    w = torch.tensor([1.0], requires_grad=True)
    T = torch.tensor([100.0])
    out = loglinear_cumulative_intensity(mu, w, T)
    out.sum().backward()
    exact = torch.exp(torch.tensor(-60.0 + 100.0, dtype=torch.float64)) * (1 - torch.exp(torch.tensor(-100.0, dtype=torch.float64)))
    assert torch.isfinite(out).all() and torch.isfinite(w.grad).all() and torch.isfinite(mu.grad).all()
    assert abs(out.item() / exact.item() - 1) < 1e-5
    # d/dmu of the integral is the integral; d/dw = e^{mu+wT} (T/w - 1/w^2 (1 - e^{-wT}))
    assert abs(mu.grad.item() / out.item() - 1) < 1e-5
    dw = exact.item() * (100.0 - 1.0)
    assert abs(w.grad.item() / dw - 1) < 1e-4

"""Direct unit tests for the intensity heads in ``torchpp.modules.nn.heads``.

Each head is fed a
context tensor produced by running a small :class:`TransformerEncoder` over a
real ``BatchedMVEventData``. We assert:

- forward output SHAPE matches the documented contract;
- POSITIVITY where the head guarantees it (Poisson rates, spline/piecewise
  heights, gamma decay, ScaledSoftplus output).

There is no learned per-head prior (``_full_params`` column 0 is a zeros
column), so the heads expose no ``get_prior()``.

The ``LogNormalMixture`` head is covered separately in
``test_lognormal_mixture.py`` and is not duplicated here.
"""

from __future__ import annotations

import torch

from helpers import DEVICE, D, build_test_data
import pytest

from torchpp.modules.nn.heads import (
    CTLSTMHead,
    LogLinearHead,
    MLPHead,
    PiecewiseConstantHead,
    PoissonHead,
    FullyNNHead,
    RMTPPHead,
    SAHPHead,
    ScaledSoftplus,
    SharedSlopeHead,
    SplineHead,
    THPHead,
)
from torchpp.modules.nn.transformer import TransformerConfig, TransformerEncoder


N_EMBD = 16


def _cfg(d=D):
    return TransformerConfig(num_event_types=d, n_layer=1, n_head=2, n_embd=N_EMBD, dropout=0.0)


def _context():
    """A real (B, L, n_embd) context tensor from a small transformer encoder."""
    cfg = _cfg()
    enc = TransformerEncoder(cfg).to(DEVICE).eval()
    ts = build_test_data(DEVICE)["batch_multi"]
    with torch.no_grad():
        x = enc(ts)
    B, L = ts.time_points.shape
    return x, B, L


class TestPoissonHead:
    def test_forward_shape_positive(self):
        """forward -> (B, L, D), strictly positive rates (softplus)."""
        x, B, L = _context()
        head = PoissonHead(N_EMBD, D).to(DEVICE)
        out = head(x)
        assert out.shape == (B, L, D)
        assert (out > 0).all()
        assert torch.isfinite(out).all()

    def test_no_overflow_on_large_logits(self):
        """Softplus has linear tails: a pre-activation that would overflow the
        old exp head (exp(1e4) = inf) yields a finite rate that grows only
        linearly (softplus(z) ≈ z for large z)."""
        head = PoissonHead(N_EMBD, D).to(DEVICE)
        with torch.no_grad():
            head.linear.weight.zero_()
            head.linear.bias.fill_(1e4)  # exp(1e4) = inf; softplus(1e4) = 1e4
        x = torch.zeros(2, 4, N_EMBD, device=DEVICE)
        out = head(x)
        assert torch.isfinite(out).all()
        assert torch.allclose(out, torch.full_like(out, 1e4))

    def test_equals_softplus_of_linear(self):
        """The head is exactly ``softplus(linear(x))`` on well-behaved logits."""
        head = PoissonHead(N_EMBD, D).to(DEVICE)
        torch.manual_seed(0)
        x = torch.randn(2, 4, N_EMBD, device=DEVICE) * 0.5
        ref = torch.nn.functional.softplus(head.linear(x))
        assert torch.equal(head(x), ref)


class TestLogLinearHead:
    def test_forward_shape(self):
        """forward -> (B, L, 2, D) stacked (b, s); raw (unconstrained)."""
        x, B, L = _context()
        head = LogLinearHead(N_EMBD, D).to(DEVICE)
        out = head(x)
        assert out.shape == (B, L, 2, D)
        assert torch.isfinite(out).all()


class TestSplineHead:
    def test_forward_shape_positive(self):
        """forward -> (B, L, D, K), positive heights (exp)."""
        x, B, L = _context()
        K = 5
        head = SplineHead(N_EMBD, D, num_bins=K).to(DEVICE)
        out = head(x)
        assert out.shape == (B, L, D, K)
        assert (out > 0).all()


class TestTHPHead:
    def test_forward_shape(self):
        """forward -> (B, L, D) projection; base/decay are global params."""
        x, B, L = _context()
        head = THPHead(N_EMBD, D).to(DEVICE)
        out = head(x)
        assert out.shape == (B, L, D)
        assert torch.isfinite(out).all()
        assert head.factor_intensity_base.shape == (1, D)
        assert head.factor_intensity_decay.shape == (1, D)


class TestSAHPHead:
    def test_forward_shape_gamma_positive(self):
        """forward -> (B, L, 3, D); gamma channel (index 2) is softplus -> >= 0."""
        x, B, L = _context()
        head = SAHPHead(N_EMBD, D).to(DEVICE)
        out = head(x)
        assert out.shape == (B, L, 3, D)
        assert torch.isfinite(out).all()
        assert (out[:, :, 2] >= 0).all()  # gamma via Softplus


class TestMLPHead:
    def test_intensity_shape_positive(self):
        """The parameters are the state itself; intensity(h, tau) -> (..., D), positive."""
        x, B, L = _context()
        head = MLPHead(N_EMBD, D, n_hidden=8, n_layers=1, time_emb_dim=8).to(DEVICE)
        assert torch.equal(head(x), x)
        tau = torch.full((B, L), 0.3, dtype=x.dtype, device=DEVICE)
        out = head.intensity(head(x), tau)
        assert out.shape == (B, L, D)
        assert torch.isfinite(out).all() and (out > 0).all()


def _heads():
    return [
        PoissonHead(N_EMBD, D),
        LogLinearHead(N_EMBD, D),
        SplineHead(N_EMBD, D, num_bins=6, t_max=2.0),
        PiecewiseConstantHead(N_EMBD, D, num_bins=6, t_max=2.0),
        THPHead(N_EMBD, D),
        SAHPHead(N_EMBD, D),
        MLPHead(N_EMBD, D, n_hidden=8, n_layers=1, time_emb_dim=8),
        CTLSTMHead(N_EMBD // 4, D),
        FullyNNHead(N_EMBD, D, n_hidden=6),
        RMTPPHead(N_EMBD, D, w_init=-0.3),
        SharedSlopeHead(N_EMBD, D, w_init=0.2),
    ]


@pytest.mark.parametrize("head", _heads(), ids=lambda h: type(h).__name__)
def test_intensity_shape_and_positivity(head):
    """intensity(params, tau) -> (B, Q, D), finite and non-negative, for any leading shape."""
    torch.manual_seed(0)
    h = torch.randn(2, 4, N_EMBD, dtype=torch.float64) * 0.3
    head = head.double()
    params = head(h)
    tau = torch.rand(2, 4, dtype=torch.float64) * 1.5
    lam = head.intensity(params, tau)
    assert lam.shape == (2, 4, D)
    assert torch.isfinite(lam).all() and (lam >= 0).all()


@pytest.mark.parametrize("head", [h for h in _heads() if h.closed_form], ids=lambda h: type(h).__name__)
def test_closed_form_integral_matches_quadrature(head):
    """integral(params, t_lo, t_hi) equals a fine trapezoid of intensity over tau in [0, t_hi - t_lo]."""
    torch.manual_seed(1)
    head = head.double()
    params = head(torch.randn(3, N_EMBD, dtype=torch.float64) * 0.3)  # (3, ...)
    lo, hi = torch.tensor([0.0, 0.2, 0.5], dtype=torch.float64), torch.tensor([0.7, 1.9, 2.6], dtype=torch.float64)
    exact = head.integral(params, lo.unsqueeze(-1).expand(3, D), hi.unsqueeze(-1).expand(3, D))  # (3, D)
    grid = torch.linspace(0, 1, 20001, dtype=torch.float64)
    taus = (hi - lo).unsqueeze(1) * grid  # (3, G): tau from the interval's event
    p = params.unsqueeze(1).expand(3, grid.numel(), *params.shape[1:])
    lam = head.intensity(p, taus)  # (3, G, D)
    quad = torch.trapezoid(lam, taus.unsqueeze(-1).expand_as(lam), dim=1)
    torch.testing.assert_close(exact, quad, rtol=2e-4, atol=1e-6)


def test_numerical_heads_declare_their_integration():
    """Heads without a closed form name the numerical rule the model integrates them with."""
    for head in _heads():
        cfg = head.default_ci_config()
        assert (cfg is None) == head.closed_form
        if cfg is not None:
            assert cfg.mode == "numerical"


class TestScaledSoftplus:
    def test_positive_and_shape(self):
        """ScaledSoftplus maps any input to strictly-positive output, shape preserved."""
        act = ScaledSoftplus(num_marks=D).to(DEVICE)
        x = torch.tensor([[-50.0, 0.0, 50.0]], device=DEVICE)
        out = act(x)
        assert out.shape == x.shape
        assert (out > 0).all()
        assert torch.isfinite(out).all()

    def test_default_beta_matches_plain_softplus(self):
        """With log_beta=0 (beta=1) it reduces to standard softplus on the safe branch."""
        act = ScaledSoftplus(num_marks=D).to(DEVICE)
        x = torch.tensor([[-2.0, -0.5, 1.0]], device=DEVICE)
        ref = torch.nn.functional.softplus(x)
        torch.testing.assert_close(act(x), ref, rtol=1e-5, atol=1e-6)

    def test_no_dead_zone_between_clamp_and_threshold(self):
        """Pre-activations in (log(1e5)=11.51, threshold=20] must not saturate (audit N1): with
        beta=1 the output is the exact softplus (~x), not the old ~11.51 clamp value."""
        act = ScaledSoftplus(num_marks=D).to(DEVICE)  # log_beta=0 -> beta=1 -> beta_x == x
        x = torch.tensor([[12.0, 15.0, 19.0]], device=DEVICE)  # the old dead zone
        ref = torch.nn.functional.softplus(x)  # ≈ x here (and ≫ 11.51)
        torch.testing.assert_close(act(x), ref, rtol=1e-5, atol=1e-4)

    def test_finite_when_log_beta_driven_negative(self):
        """Fix 3: log_beta is lower-bounded so 1/beta cannot overflow.  With
        log_beta -> -inf (beta -> 0) the pre-fix ``1/beta`` was inf; post-fix the
        output stays finite."""
        act = ScaledSoftplus(num_marks=D).to(DEVICE)
        with torch.no_grad():
            act.log_beta.fill_(-1000.0)  # beta = exp(-1000) underflows to 0 pre-clamp
        x = torch.randn(4, D, device=DEVICE)
        out = act(x)
        assert torch.isfinite(out).all()
        assert (out > 0).all()

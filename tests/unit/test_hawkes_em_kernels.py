"""``fit_hawkes_em`` for the step kernel and the linear-spline kernel against the library likelihood."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
import torch

from torchpp.data.synthetic import simulate_mv_hawkes
from torchpp.tpp.hawkes import ConstBaselinePiecewiseKernelHawkesProcess, ConstBaselineSplineKernelHawkesProcess
from torchpp.training import create_model, fit_hawkes_em
from torchpp.utils.math import inverse_softplus
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit

D, K, W = 2, 5, 0.5  # types, regular bins, bin width (the tail bin has the same width)
MU = np.array([0.15, 0.2])
# Step heights per [target, source, bin]; the tail bin repeats the last height.
H = np.array(
    [
        [[0.7, 0.4, 0.2, 0.1, 0.05], [0.0, 0.1, 0.5, 0.3, 0.1]],
        [[0.1, 0.1, 0.1, 0.1, 0.1], [0.6, 0.3, 0.1, 0.05, 0.02]],
    ]
)


def _simulate(num_sequences: int, T: float, seed: int):
    """Cluster construction: Poisson(mass) children per event, lag from the normalised step kernel."""
    rng = np.random.default_rng(seed)
    heights = np.concatenate([H, H[..., -1:]], axis=-1)  # (D, D, K+1)
    mass = heights * W
    seqs = []
    for _ in range(num_sequences):
        t_all, k_all = [], []
        counts = [rng.poisson(MU[d] * T) for d in range(D)]
        pt = np.concatenate([rng.uniform(0, T, c) for c in counts])
        pk = np.concatenate([np.full(c, d) for d, c in enumerate(counts)]).astype(int)
        while len(pt):
            t_all.append(pt)
            k_all.append(pk)
            nt, nk = [], []
            for t0, k0 in zip(pt, pk):
                for d in range(D):
                    n = rng.poisson(mass[d, k0].sum())
                    b = rng.choice(K + 1, size=n, p=mass[d, k0] / mass[d, k0].sum())
                    nt.append(t0 + (b + rng.uniform(size=n)) * W)
                    nk.append(np.full(n, d))
            pt, pk = np.concatenate(nt), np.concatenate(nk).astype(int)
            keep = pt <= T
            pt, pk = pt[keep], pk[keep]
        t, k = np.concatenate(t_all), np.concatenate(k_all)
        o = np.argsort(t, kind="stable")
        seqs.append(MVEventData(torch.from_numpy(t[o]), torch.from_numpy(k[o]).long(), T_obs=float(T)))
    return seqs


@pytest.fixture(scope="module")
def seqs():
    return _simulate(40, 20.0, seed=3)


@pytest.fixture(scope="module")
def big():
    return _simulate(150, 20.0, seed=4)


def _step_model(has_origin=False):
    m = ConstBaselinePiecewiseKernelHawkesProcess(D, kernel_num_knots=K, kernel_delta_t=W, seed=0).double()
    m.has_origin = has_origin
    return m


def _spline_model(has_origin=False):
    m = ConstBaselineSplineKernelHawkesProcess(D, kernel_num_knots=K, kernel_delta_t=W, seed=0).double()
    m.has_origin = has_origin
    return m


def _lbfgs(model, batch, params):
    opt = torch.optim.LBFGS(
        params, lr=1.0, max_iter=200, history_size=20, tolerance_grad=1e-12, tolerance_change=1e-15,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        loss = -model.likelihood(batch).sum()
        loss.backward()
        return loss

    for _ in range(6):
        opt.step(closure)
    return float(model.likelihood(batch).sum().detach())


@pytest.mark.parametrize("make", [_step_model, _spline_model])
@pytest.mark.parametrize("has_origin", [False, True])
def test_log_likelihood_is_monotone(seqs, make, has_origin):
    model = make(has_origin)
    out = fit_hawkes_em(model, seqs[:6], num_iters=20, tol=0)
    h = np.array(out["history"])
    assert len(h) == out["iterations"] + 1
    assert np.all(np.diff(h) >= -1e-9 * np.abs(h[:-1]))
    assert h[-1] > h[0]


def test_step_kernel_recovers_shape(big):
    model = _step_model()
    fit_hawkes_em(model, big, num_iters=100, tol=1e-9)
    h = model.kernel.transform_params()[0].detach().numpy()[..., :K]
    # compare bin masses where the truth is not tiny; every pair keeps its profile shape
    err = np.abs(h * W - H * W)
    assert err.max() < 0.08
    assert np.abs(h[0, 0].argmax() - H[0, 0].argmax()) == 0
    assert np.abs(h[1, 1].argmax() - H[1, 1].argmax()) == 0
    mu = model.baseline.transform_params()[0].detach().numpy()
    np.testing.assert_allclose(mu, MU, atol=0.07)
    # the fit is at least as likely as the generating parameters
    truth = _step_model()
    with torch.no_grad():
        truth.baseline.mu.copy_(inverse_softplus(torch.as_tensor(MU)))
        truth.kernel.log_h_knots.copy_(inverse_softplus(torch.as_tensor(H)))
    batch = BatchedMVEventData.from_sequences(big)
    with torch.no_grad():
        assert float(model.likelihood(batch).sum()) >= float(truth.likelihood(batch).sum())


def test_step_kernel_matches_lbfgs_optimum(seqs):
    batch = BatchedMVEventData.from_sequences(seqs[:6])
    em = _step_model()
    fit_hawkes_em(em, seqs[:6], num_iters=250, tol=0)
    ref = _step_model()
    with torch.no_grad():  # interior start
        ref.kernel.log_h_knots.fill_(float(torch.log(torch.expm1(torch.tensor(0.2)))))
        ref.baseline.mu.fill_(float(torch.log(torch.expm1(torch.tensor(0.2)))))
    ref.kernel.log_tail_delta.requires_grad_(False)
    ll_ref = _lbfgs(ref, batch, [ref.baseline.mu, ref.kernel.log_h_knots])
    ll_em = float(em.likelihood(batch).sum().detach())
    assert abs(ll_em - ll_ref) <= 1e-5 * abs(ll_ref)
    assert ll_em >= ll_ref - 1e-6 * abs(ll_ref)


def test_step_kernel_fixed_point_is_stationary(seqs):
    batch = BatchedMVEventData.from_sequences(seqs[:6])
    model = _step_model()
    fit_hawkes_em(model, seqs[:6], num_iters=400, tol=0)
    model.zero_grad()
    model.likelihood(batch).sum().backward()
    g = torch.cat([model.baseline.mu.grad, model.kernel.log_h_knots.grad.flatten()]).norm()
    off = _step_model()
    off.zero_grad()
    off.likelihood(batch).sum().backward()
    g0 = torch.cat([off.baseline.mu.grad, off.kernel.log_h_knots.grad.flatten()]).norm()
    assert g / g0 < 1e-3


def test_spline_kernel_matches_lbfgs_optimum(seqs):
    batch = BatchedMVEventData.from_sequences(seqs[:6])
    em = _spline_model()
    fit_hawkes_em(em, seqs[:6], num_iters=300, tol=0)
    ref = _spline_model()
    with torch.no_grad():
        ref.kernel.log_h_knots.fill_(float(torch.log(torch.expm1(torch.tensor(0.2)))))
        ref.baseline.mu.fill_(float(torch.log(torch.expm1(torch.tensor(0.2)))))
    ref.kernel.log_tail_delta.requires_grad_(False)
    ll_ref = _lbfgs(ref, batch, [ref.baseline.mu, ref.kernel.log_h_knots])
    ll_em = float(em.likelihood(batch).sum().detach())
    assert abs(ll_em - ll_ref) <= 1e-4 * abs(ll_ref)
    assert ll_em >= ll_ref - 1e-4 * abs(ll_ref)


def test_spline_kernel_recovers_decay():
    # Exponential-kernel data: the fitted spline kernel is close to G * beta * exp(-beta s).
    data = simulate_mv_hawkes(num_sequences=100, T=50.0, seed=2)
    Dm = len(data.mu)
    model = ConstBaselineSplineKernelHawkesProcess(
        Dm, kernel_num_knots=8, kernel_delta_t=0.5, seed=0
    ).double()
    model.has_origin = False
    fit_hawkes_em(model, data.sequences, num_iters=60, tol=1e-9)
    h, x = model.kernel.transform_params()
    truth = torch.as_tensor(data.G)[..., None] * data.beta * torch.exp(-data.beta * x[:-1].double())
    diag = torch.arange(Dm)
    err = (h[..., :-1].detach() - truth).abs()[diag, diag].mean()
    assert err < 0.15 * truth[diag, diag].mean() + 0.05


def test_rejects_unsupported_options(seqs):
    with pytest.raises(ValueError, match="exponential"):
        fit_hawkes_em(_step_model(), seqs[:2], fit_beta=True)
    unconstrained = ConstBaselinePiecewiseKernelHawkesProcess(D, kernel_num_knots=K, kernel_delta_t=W, seed=0)
    unconstrained.kernel.constrained = False
    with pytest.raises(NotImplementedError):
        fit_hawkes_em(unconstrained, seqs[:2])


def test_exponential_em_unchanged():
    # Recorded from the exponential-kernel EM before the basis-kernel path existed (float64, CPU).
    ref = json.loads((pathlib.Path(__file__).parent / "data" / "hawkes_em_exp_reference.json").read_text())
    data = simulate_mv_hawkes(num_sequences=30, T=40.0, seed=1)
    for key, (ll_last, ll_5, mu, log_alpha) in ref.items():
        fit_beta, origin = (x == "True" for x in key.split("_"))
        m = create_model("const_exp_hawkes", D=3, terminating=False, seed=0).double()
        m.has_origin = origin
        out = fit_hawkes_em(m, data.sequences, num_iters=15, tol=0, fit_beta=fit_beta)
        np.testing.assert_allclose(out["history"][-1], ll_last, rtol=1e-12, atol=0)
        np.testing.assert_allclose(out["history"][5], ll_5, rtol=1e-12, atol=0)
        np.testing.assert_allclose(m.baseline.mu.detach().numpy(), mu, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(m.kernel.log_alpha.detach().flatten().numpy(), log_alpha, rtol=1e-10, atol=1e-12)


def test_spline_kernel_fixed_point_is_stationary(seqs):
    # KKT: h * dll/dh vanishes at an EM fixed point (heights at the floor have a non-positive gradient).
    batch = BatchedMVEventData.from_sequences(seqs[:6])
    model = _spline_model()
    fit_hawkes_em(model, seqs[:6], num_iters=1200, tol=0)
    model.zero_grad()
    model.likelihood(batch).sum().backward()
    h = torch.nn.functional.softplus(model.kernel.log_h_knots).detach()
    dh = model.kernel.log_h_knots.grad / torch.sigmoid(model.kernel.log_h_knots).detach()  # dll/dh
    assert (h * dh).abs().max() < 1e-3


def test_rejects_linked_intensity(seqs):
    model = _step_model()
    model.link_fn = torch.nn.functional.softplus
    with pytest.raises(NotImplementedError, match="additive"):
        fit_hawkes_em(model, seqs[:2])


@pytest.mark.parametrize("scale", [1.0, 3.7, 0.2])
@pytest.mark.parametrize("make", [_step_model, _spline_model])
def test_history_matches_library_likelihood_at_any_time_scale(seqs, make, scale):
    model = make()
    model.time_scale.fill_(scale)
    out = fit_hawkes_em(model, seqs[:6], num_iters=15, tol=0)
    h = np.array(out["history"])
    assert np.all(np.diff(h) >= -1e-9 * np.abs(h[:-1]))
    batch = BatchedMVEventData.from_sequences(seqs[:6])
    assert h[-1] == pytest.approx(float(model.likelihood(batch).sum().detach()), rel=1e-9)

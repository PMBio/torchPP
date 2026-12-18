"""``fit_hawkes_em``: branching-structure EM for ``const_exp_hawkes`` against the library likelihood."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from torchpp.data.synthetic import simulate_mv_hawkes
from torchpp.evaluation import graph_recovery_metrics
from torchpp.training import create_model, fit_hawkes_em
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def data():
    return simulate_mv_hawkes(num_sequences=200, T=100.0, seed=1)


@pytest.fixture(scope="module")
def small():
    return simulate_mv_hawkes(num_sequences=30, T=40.0, seed=1)


def _model(D=3, beta=None, has_origin=False, seed=0):
    model = create_model("const_exp_hawkes", D=D, terminating=False, seed=seed).double()
    model.has_origin = has_origin
    if beta is not None:
        with torch.no_grad():
            model.kernel.log_beta.copy_(torch.log(torch.expm1(torch.full((D, D), float(beta), dtype=torch.float64))))
    return model


def _init(model, alpha=0.3, mu=0.2):
    with torch.no_grad():
        D = model.D
        model.kernel.log_alpha.copy_(torch.log(torch.expm1(torch.full((D, D), alpha, dtype=torch.float64))))
        model.baseline.mu.copy_(torch.log(torch.expm1(torch.full((D,), mu, dtype=torch.float64))))


def _mu(model):
    return model.baseline.transform_params()[0].detach()


@pytest.mark.parametrize("has_origin", [False, True])
def test_log_likelihood_is_monotone(data, has_origin):
    model = _model(beta=1.0, has_origin=has_origin)
    out = fit_hawkes_em(model, data.sequences[:40], num_iters=30)
    h = np.array(out["history"])
    assert len(h) == out["iterations"] + 1
    assert np.all(np.diff(h) >= -1e-9 * np.abs(h[:-1]))
    assert h[-1] > h[0]


def test_monotone_with_fitted_beta(data):
    model = _model(beta=2.5)
    h = np.array(fit_hawkes_em(model, data.sequences[:40], num_iters=30, fit_beta=True)["history"])
    assert np.all(np.diff(h) >= -1e-9 * np.abs(h[:-1]))
    assert h[-1] > h[0]
    assert abs(float(model.kernel.transform_params()[1].detach().mean()) - 1.0) < 0.5


def test_recovers_truth_with_beta_fixed(data):
    model = _model(beta=data.beta)
    fit_hawkes_em(model, data.sequences, num_iters=120, tol=1e-10)
    assert graph_recovery_metrics(model.branching_matrix(), data.G)["rel_frob"] < 0.15
    torch.testing.assert_close(_mu(model), torch.as_tensor(data.mu), atol=0.03, rtol=0.0)


@pytest.mark.parametrize("has_origin", [False, True])
def test_fixed_point_is_stationary_point_of_library_likelihood(small, has_origin):
    data = small
    seqs = data.sequences
    model = _model(beta=data.beta, has_origin=has_origin)
    fit_hawkes_em(model, seqs, num_iters=300, tol=0)
    batch = BatchedMVEventData.from_sequences(seqs)
    model.zero_grad()
    model.likelihood(batch).sum().backward()
    mu_g, a_g = model.baseline.mu.grad, model.kernel.log_alpha.grad
    # d ll / d (stored parameter), relative to the size of the likelihood gradient of an offset point
    off = _model(beta=data.beta, has_origin=has_origin)
    _init(off, alpha=0.1, mu=0.3)
    off.zero_grad()
    off.likelihood(batch).sum().backward()
    scale = torch.cat([off.baseline.mu.grad, off.kernel.log_alpha.grad.flatten()]).norm()
    grad = torch.cat([mu_g, a_g.flatten()]).norm()
    assert grad / scale < 1e-4


def test_matches_lbfgs_optimum(small):
    data = small
    seqs = data.sequences
    batch = BatchedMVEventData.from_sequences(seqs)
    em = _model(beta=data.beta)
    fit_hawkes_em(em, seqs, num_iters=300, tol=0)

    # L-BFGS on the stored (softplus) parameters stalls when an entry is driven to the boundary from a
    # random start, so it starts at an interior point.
    ref = _model(beta=data.beta)
    _init(ref, alpha=0.2, mu=0.1)
    ref.kernel.log_beta.requires_grad_(False)
    opt = torch.optim.LBFGS(
        [ref.baseline.mu, ref.kernel.log_alpha], lr=1.0, max_iter=500, history_size=20,
        tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        loss = -ref.likelihood(batch).sum()
        loss.backward()
        return loss

    for _ in range(40):
        opt.step(closure)
    with torch.no_grad():
        ll_em = float(em.likelihood(batch).sum())
        ll_ref = float(ref.likelihood(batch).sum())
    assert abs(ll_em - ll_ref) <= 1e-6 * abs(ll_ref)


def test_poisson_limit_mu_is_count_over_window():
    rng = np.random.default_rng(0)
    seqs, counts, window = [], np.zeros(2), 0.0
    for _ in range(50):
        T = 20.0
        t = np.sort(rng.uniform(0, T, rng.poisson(10)))
        k = rng.integers(0, 2, len(t))
        seqs.append(MVEventData(torch.from_numpy(t), torch.from_numpy(k).long(), T_obs=T))
    model = _model(D=2, beta=1.0, has_origin=True)
    _init(model, alpha=0.0 + 1e-6)
    fit_hawkes_em(model, seqs, num_iters=500, tol=1e-14)
    for q in seqs:
        counts += np.bincount(q.event_types.numpy(), minlength=2)
        window += 20.0
    # Poisson data: alpha is driven to (near) zero and mu to count / window
    assert float(model.branching_matrix().max()) < 0.1
    torch.testing.assert_close(_mu(model), torch.as_tensor(counts / window), rtol=0.05, atol=0.0)


def test_exact_poisson_when_alpha_is_zero():
    t = torch.tensor([1.0, 2.0, 3.5, 4.0], dtype=torch.float64)
    seq = MVEventData(t, torch.tensor([0, 1, 0, 1]), T_obs=5.0)
    model = _model(D=2, beta=1.0, has_origin=True)
    _init(model, alpha=1e-300)  # clamps to the floor: no excitation
    fit_hawkes_em(model, [seq], num_iters=1)
    torch.testing.assert_close(_mu(model), torch.tensor([2 / 5, 2 / 5], dtype=torch.float64), rtol=1e-6, atol=0.0)


def test_rejects_other_models():
    for name in ("poisson", "loglinear_exp_hawkes", "spline_exp_hawkes", "cov_const_exp_hawkes", "lowrank_exp_hawkes"):
        try:
            other = create_model(name, D=2, terminating=False, seed=0)
        except Exception:
            continue
        with pytest.raises(TypeError, match="const_exp_hawkes"):
            fit_hawkes_em(other, [])
    with pytest.raises(NotImplementedError, match="additive"):  # the pairing is supported, the link is not
        fit_hawkes_em(create_model("inhibitive_const_exp_hawkes", D=2, terminating=False, seed=0), [])
    with pytest.raises(TypeError):
        fit_hawkes_em(object(), [])


@pytest.mark.parametrize("scale", [1.0, 3.7, 0.2])
@pytest.mark.parametrize("fit_beta", [False, True])
def test_history_matches_library_likelihood_at_any_time_scale(small, scale, fit_beta):
    model = _model(beta=1.5)
    model.time_scale.fill_(scale)
    out = fit_hawkes_em(model, small.sequences[:10], num_iters=15, tol=0, fit_beta=fit_beta)
    h = np.array(out["history"])
    assert np.all(np.diff(h) >= -1e-9 * np.abs(h[:-1]))
    batch = BatchedMVEventData.from_sequences(small.sequences[:10])
    assert h[-1] == pytest.approx(float(model.likelihood(batch).sum().detach()), rel=1e-9)


def test_fitted_beta_stays_above_the_window_bound_and_the_likelihood_does_not_fall():
    D, T = 6, 40.0
    G = 0.3 * np.eye(D)
    for target, source, w in [(1, 0, 0.4), (2, 1, 0.35), (3, 2, 0.4), (4, 3, 0.3), (0, 4, 0.35), (5, 0, 0.3)]:
        G[target, source] = w
    sim = simulate_mv_hawkes(num_sequences=80, T=T, G=G, mu=np.full(D, 0.1), seed=0)
    seqs = [MVEventData(s.time_points, s.event_types, T_obs=T) for s in sim.sequences]
    model = _model(D=D)
    info = fit_hawkes_em(model, seqs, fit_beta=True, num_iters=120, tol=0.0)
    h = info["history"]
    assert all(b >= a - 1e-9 for a, b in zip(h, h[1:]))
    beta = torch.nn.functional.softplus(model.kernel.log_beta.detach())
    assert float(beta.min()) >= 0.1 / T * (1 - 1e-6)
    assert float(model.branching_matrix().max()) < 1e3


def test_beta_update_clamps_the_starting_beta_at_the_bound():
    from torchpp.training.em import _beta_update

    D = 2
    beta = torch.full((D, D), 1e-6, dtype=torch.float64)
    P = torch.full((D, D), 3.0, dtype=torch.float64)
    S = torch.full((D, D), 1.0, dtype=torch.float64)
    w = [torch.linspace(1.0, 10.0, 20, dtype=torch.float64) for _ in range(D)]
    out = _beta_update(beta, P, S, w, beta_min=0.05)
    assert float(out.min()) >= 0.05

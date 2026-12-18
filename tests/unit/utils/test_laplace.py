"""``laplace_posterior``: Poisson closed form, positive-definiteness check, and Hawkes interval coverage."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from torchpp.data.synthetic import simulate_mv_hawkes
from torchpp.training import create_model
from torchpp.utils.event_data import BatchedMVEventData, MVEventData
from torchpp.utils.laplace import laplace_posterior

pytestmark = pytest.mark.unit


def _poisson_data(rate=2.0, T=50.0, n_seq=4, seed=0):
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n_seq):
        t = np.sort(rng.uniform(0, T, rng.poisson(rate * T)))
        seqs.append(MVEventData(torch.from_numpy(t), torch.zeros(len(t), dtype=torch.long), T_obs=T))
    return seqs


def _poisson_at_mle(seqs):
    N = sum(len(s.time_points) for s in seqs)
    window = sum(float(s.T_obs) for s in seqs)
    model = create_model("poisson", D=1, terminating=False, seed=0).double()
    model.has_origin = True
    with torch.no_grad():
        model.baseline.mu.copy_(torch.log(torch.expm1(torch.tensor([N / window], dtype=torch.float64))))
    return model, N, window


def test_poisson_rate_sd_is_sqrt_n_over_t():
    seqs = _poisson_data()
    model, N, window = _poisson_at_mle(seqs)
    post = laplace_posterior(model, seqs, batch_size=2)
    rate, se = post.std_errors(lambda m: m.baseline.transform_params()[0])
    assert float(rate) == pytest.approx(N / window, rel=1e-9)
    assert float(se) == pytest.approx(np.sqrt(N) / window, rel=1e-6)
    assert post.num_events == N
    assert post.min_eigenvalue > 0


def test_draws_restore_mean_and_spread_matches():
    seqs = _poisson_data()
    model, N, window = _poisson_at_mle(seqs)
    post = laplace_posterior(model, seqs)
    g = torch.Generator().manual_seed(0)
    rates = post.evaluate(lambda m: m.baseline.transform_params()[0], 4000, generator=g)
    assert float(rates.std()) == pytest.approx(np.sqrt(N) / window, rel=0.05)
    torch.testing.assert_close(post.model.baseline.mu.detach(), post.mean)


def test_unidentified_parameter_raises_and_clip_warns():
    seqs = _poisson_data(n_seq=2)  # only type 0 occurs, so the type-1 kernel columns have zero curvature
    model = create_model("const_exp_hawkes", D=2, terminating=False, seed=0).double()
    with pytest.raises(ValueError, match="not positive definite"):
        laplace_posterior(model, seqs)
    with pytest.warns(UserWarning, match=r"[1-9]\d* of \d+ eigenvalues clipped"):
        post = laplace_posterior(model, seqs, on_indefinite="clip")
    assert float(torch.linalg.eigvalsh(post.hessian).min()) > 0


def test_parameter_limit_message():
    seqs = _poisson_data()
    model = create_model("const_exp_hawkes", D=3, terminating=False, seed=0)
    with pytest.raises(ValueError, match="max_parameters"):
        laplace_posterior(model, seqs, max_parameters=5)


def _fit_hawkes(seqs, beta, D):
    from torchpp.training import fit_hawkes_em

    model = create_model("const_exp_hawkes", D=D, terminating=False, seed=0).double()
    model.has_origin = False
    with torch.no_grad():
        model.kernel.log_beta.copy_(torch.log(torch.expm1(torch.full((D, D), beta, dtype=torch.float64))))
    model.kernel.log_beta.requires_grad_(False)
    fit_hawkes_em(model, seqs, num_iters=400, tol=1e-12)
    return model


def test_hawkes_interval_coverage_seeded():
    G = np.array([[0.3, 0.2], [0.1, 0.4]])
    mu = np.array([0.2, 0.15])
    covered, total = 0, 0
    for rep in range(40):
        data = simulate_mv_hawkes(num_sequences=25, T=40.0, G=G, mu=mu, beta=1.0, seed=100 + rep)
        model = _fit_hawkes(data.sequences, 1.0, 2)
        post = laplace_posterior(model, data.sequences, on_indefinite="raise")
        for fn, truth in (
            (lambda m: m.baseline.transform_params()[0], mu),
            (lambda m: m.branching_matrix(), G),
        ):
            est, se = post.std_errors(fn)
            lo, hi = est - 1.96 * se, est + 1.96 * se
            truth = torch.as_tensor(truth)
            covered += int(((lo <= truth) & (truth <= hi)).sum())
            total += truth.numel()
    coverage = covered / total
    print(f"hawkes 95% interval coverage: {covered}/{total} = {coverage:.3f}")
    assert 0.88 <= coverage <= 0.99


def test_batched_input_is_split_by_batch_size_and_chunking_is_exact():
    from torch.func import functional_call, hessian

    from torchpp.utils.laplace import _Bound, _nll, _unflatten

    data = simulate_mv_hawkes(
        num_sequences=6, T=20.0, G=np.array([[0.3, 0.2], [0.1, 0.4]]), mu=np.array([0.2, 0.15]), seed=3
    )
    model = _fit_hawkes(data.sequences, 1.0, 2)
    batched = BatchedMVEventData.from_sequences(data.sequences)
    post = laplace_posterior(model, batched, batch_size=2, hessian_chunk=3)
    assert len(post._batches) == 3
    bound = _Bound(post.model, _nll)
    full = BatchedMVEventData.from_sequences(data.sequences)

    def f(theta):
        params = {"model." + k: v for k, v in _unflatten(theta, post.names, post._shapes).items()}
        return functional_call(bound, params, (full,))

    ref = hessian(f)(post.mean)
    torch.testing.assert_close(post.hessian, 0.5 * (ref + ref.T), rtol=1e-9, atol=1e-9)


def test_not_at_optimum_warns_and_mle_does_not():
    import warnings

    seqs = _poisson_data()
    model, N, window = _poisson_at_mle(seqs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        post = laplace_posterior(model, seqs)
    assert post.newton_decrement < 1e-6
    with torch.no_grad():  # three times the maximum-likelihood rate
        model.baseline.mu.copy_(torch.log(torch.expm1(torch.tensor([3 * N / window], dtype=torch.float64))))
    with pytest.warns(UserWarning, match="not at an optimum"):
        post = laplace_posterior(model, seqs)
    assert post.newton_decrement > 1e-3


def test_model_at_the_maximum_does_not_warn_under_a_prior():
    import warnings

    seqs = _poisson_data()
    model, N, window = _poisson_at_mle(seqs)
    for a in (1.0, 30.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            post = laplace_posterior(model, seqs, prior_precision=a)
        assert post.newton_decrement < 1e-6


def test_evidence_matches_hand_computation_with_prior():
    seqs = _poisson_data()
    model, N, window = _poisson_at_mle(seqs)
    a = 0.5
    post = laplace_posterior(model, seqs, prior_precision=a, newton_tol=1e9)
    u = post.mean[0]
    lam = F.softplus(u)
    s = torch.sigmoid(u)
    ds = s * (1 - s)
    ll = N * torch.log(lam) - lam * window
    h = (window - N / lam) * ds + N * s**2 / lam**2 + a
    two_pi = torch.log(torch.tensor(2 * torch.pi, dtype=torch.float64))
    log_prior = 0.5 * (torch.log(torch.tensor(a, dtype=torch.float64)) - two_pi) - 0.5 * a * u**2
    expected = ll + log_prior + 0.5 * two_pi - 0.5 * torch.log(h)
    assert float(post.log_posterior_evidence()) == pytest.approx(float(expected), rel=1e-9)
    flat = laplace_posterior(model, seqs)
    with pytest.raises(ValueError, match="improper"):
        flat.log_posterior_evidence()
    assert torch.isfinite(flat.log_posterior_evidence(allow_improper=True))


def test_float32_event_times_are_cast_to_float64():
    seqs = _poisson_data()
    model, N, window = _poisson_at_mle(seqs)
    f32 = [MVEventData(s.time_points.float(), s.event_types, T_obs=s.T_obs) for s in seqs]
    post = laplace_posterior(model, f32, newton_tol=1e9)
    assert post._batches[0].time_points.dtype == torch.float64


@pytest.mark.parametrize("bad", [-0.5, float("nan"), float("inf")])
def test_invalid_prior_precision_is_rejected(bad):
    seqs = _poisson_data()
    model, _, _ = _poisson_at_mle(seqs)
    with pytest.raises(ValueError, match="prior_precision"):
        laplace_posterior(model, seqs, prior_precision=bad)


def test_module_without_parameters_gives_the_no_trainable_parameters_error():
    class Empty(torch.nn.Module):
        pass

    with pytest.raises(ValueError, match="no trainable parameters"):
        laplace_posterior(Empty(), [])

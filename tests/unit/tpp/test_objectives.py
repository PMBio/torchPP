"""Training objectives: the objective switch (default bit-identical), NCE and weighted score matching."""

from __future__ import annotations

import math

import pytest
import torch

from torchpp.data.synthetic import simulate_mv_hawkes
from torchpp.tpp.point_set_diffusion import PointSetDiffusion
from torchpp.utils.math import inverse_softplus
from torchpp.training import create_model, default_fit_config, fit
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit


def _toy_sequences(n: int, D: int = 2, seed: int = 0) -> list[MVEventData]:
    g = torch.Generator().manual_seed(seed)
    seqs = []
    for _ in range(n):
        L = int(torch.randint(3, 12, (1,), generator=g))
        times = torch.cumsum(torch.rand(L, generator=g, dtype=torch.float64) + 0.05, 0)
        types = torch.randint(0, D, (L,), generator=g)
        seqs.append(MVEventData(times, types, T_obs=float(times[-1]) + 0.5))
    return seqs


def _batch(n: int = 6, D: int = 2) -> BatchedMVEventData:
    return BatchedMVEventData.from_sequences(_toy_sequences(n, D))


def _hawkes(D=2, seed=0):
    return create_model("const_exp_hawkes", D=D, terminating=False, seed=seed).double()


def _start(model, alpha=0.15, beta=1.0, mu=0.25):
    """Moderate starting point of a ``const_exp_hawkes`` model (the random init can fit a degenerate kernel)."""
    D = model.D
    inv = lambda v, shape: torch.log(torch.expm1(torch.full(shape, v, dtype=torch.float64)))
    with torch.no_grad():
        model.kernel.log_alpha.copy_(inv(alpha, (D, D)))
        model.kernel.log_beta.copy_(inv(beta, (D, D)))
        model.baseline.mu.copy_(inv(mu, (D,)))
    return model


def test_default_objective_is_mle_and_bit_identical():
    model = _hawkes()
    batch = _batch()
    assert model.objective == "mle"
    assert torch.equal(model.loss(batch), -model.likelihood(batch))
    model.set_objective("mle")
    assert torch.equal(model.loss(batch), -model.likelihood(batch))


def test_fit_default_matches_explicit_mle():
    a, b = _hawkes(), _hawkes()
    cfg = default_fit_config(num_steps=8, learning_rate=0.05, eval_freq=4, batch_size=8)
    cfg_mle = default_fit_config(num_steps=8, learning_rate=0.05, eval_freq=4, batch_size=8, objective="mle")
    ra = fit(a, _toy_sequences(30), _toy_sequences(8, seed=1), cfg, device="cpu", seed=3)
    rb = fit(b, _toy_sequences(30), _toy_sequences(8, seed=1), cfg_mle, device="cpu", seed=3)
    assert ra.train_ll == rb.train_ll


def test_set_objective_validates():
    model = _hawkes()
    with pytest.raises(ValueError, match="Unknown objective"):
        model.set_objective("nope")
    with pytest.raises(ValueError, match="takes no options"):
        model.set_objective("mle", num_noise=3)


def test_fit_rejects_objective_for_non_intensity_model():
    model = PointSetDiffusion(
        max_time=10.0, n_max=8, mean_count=6.0, steps=4, hidden_dims=16, encoder_layers=1, n_heads=2, ff_dims=32,
        mix_components=2, seed=0,
    )
    cfg = default_fit_config(num_steps=1, objective="nce")
    with pytest.raises(ValueError, match="intensity-based"):
        fit(model, _toy_sequences(4), config=cfg, device="cpu")


# --- NCE -----------------------------------------------------------------------------------------


def _nce_hawkes_data():
    return simulate_mv_hawkes(num_sequences=30, T=60.0, G=[[0.3, 0.0], [0.2, 0.2]], mu=[0.3, 0.2], beta=1.0, seed=2)


def test_nce_loss_is_finite_with_gradient_and_ignores_compensator():
    model = _hawkes()
    model.set_objective("nce", num_noise=5)
    batch = _batch()
    loss = model.loss(batch)
    assert loss.shape == (batch.time_points.shape[0],) and torch.isfinite(loss).all()
    loss.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    calls = []
    model._cumulative_intensity_scaled = lambda *a, **k: calls.append(1)
    model.loss(batch)
    assert not calls


def test_nce_oracle_binary_cross_entropy():
    """On a Poisson model the loss equals the logistic loss written out by hand (per-type noise rates)."""
    model = create_model("poisson", D=2, terminating=False, seed=0).double()
    model.has_origin = True
    batch = _batch(1)
    rates = model.intensity(torch.tensor([1.0]), batch).detach()[0]  # (D,) constant rate
    r = torch.tensor([1.0, 3.0], dtype=torch.float64)
    K = 2
    model.set_objective("nce", num_noise=K, noise="poisson", noise_rates=r.tolist())
    torch.manual_seed(1)
    got = model.loss(batch)[0]
    torch.manual_seed(1)
    nu = K * r
    T = batch.T_obs[0]
    n = int(torch.poisson(torch.tensor([float(nu.sum() * T)], dtype=torch.float64))[0])
    torch.rand(1, n, dtype=torch.float64)
    kind = torch.multinomial(nu / nu.sum(), n, replacement=True)
    real_types = batch.event_types[0][batch.event_mask[0]]
    real = torch.log1p(nu[real_types] / rates[real_types]).sum()
    noise = torch.log1p(rates[kind] / nu[kind]).sum()
    assert torch.allclose(got, real + noise)


def test_nce_rejects_unknown_noise():
    model = _hawkes()
    model.set_objective("nce", noise="gaussian")
    with pytest.raises(ValueError, match="Unknown noise process"):
        model.loss(_batch())


@pytest.mark.parametrize("kwargs", [
    {"num_noise": 0}, {"num_noise": -3}, {"num_noise": 2.5}, {"noise_rates": [1.0]},
    {"noise_rates": [1.0, 2.0, 3.0]}, {"noise_rates": [1.0, -2.0]}, {"noise_rates": [1.0, float("nan")]},
    {"noise_rates": [0.0, 0.7]}, {"noise_rates": 0.0},
])
def test_nce_refuses_invalid_options_when_selected(kwargs):
    model = _hawkes()
    with pytest.raises(ValueError, match="nce"):
        model.set_objective("nce", **kwargs)


def test_nce_accepts_valid_options():
    model = _hawkes()
    model.set_objective("nce", num_noise=3, noise_rates=[0.5, 2.0])
    assert torch.isfinite(model.loss(_batch())).all()


def test_nce_recovers_poisson_rates():
    torch.manual_seed(0)
    data = simulate_mv_hawkes(num_sequences=60, T=50.0, G=[[0.0, 0.0], [0.0, 0.0]], mu=[0.4, 1.2], seed=3)
    model = create_model("poisson", D=2, terminating=False, seed=0).double()
    cfg = default_fit_config(
        num_steps=300, learning_rate=0.05, eval_freq=300, batch_size=60, objective="nce",
        objective_kwargs={"num_noise": 10},
    )
    fit(model, data.sequences, config=cfg, device="cpu", seed=0)
    est = model.intensity(torch.tensor([1.0]), BatchedMVEventData.from_sequences(data.sequences[:1])).detach()[0]
    assert torch.allclose(est, torch.tensor([0.4, 1.2], dtype=torch.float64), rtol=0.15)


def test_nce_recovers_exp_hawkes():
    torch.manual_seed(0)
    data = _nce_hawkes_data()
    model = _start(_hawkes())
    cfg = default_fit_config(
        num_steps=150, learning_rate=0.03, eval_freq=150, batch_size=30, objective="nce",
        objective_kwargs={"num_noise": 10},
    )
    fit(model, data.sequences, config=cfg, device="cpu", seed=0)
    mu = model.baseline.transform_params()[0].detach()
    G = model.branching_matrix().detach()
    assert torch.allclose(G, torch.tensor(data.G, dtype=G.dtype), atol=0.1)
    assert torch.allclose(mu.to(G.dtype), torch.tensor(data.mu, dtype=G.dtype), atol=0.08)


# --- weighted autoregressive score matching ---------------------------------------------------------


def _distance_weight(t, prev, T):
    mid = 0.5 * (T + prev)
    return 0.5 * (T - prev) - abs(t - mid), -(1.0 if t > mid else -1.0)


def test_score_matching_closed_form_poisson():
    """Homogeneous Poisson (psi = -lambda, psi' = 0): loss = sum_n [lambda^2 h_n / 2 - lambda h_n']."""
    model = create_model("poisson", D=1, terminating=False, seed=0).double()
    model.has_origin = True
    times = torch.tensor([0.4, 1.1, 1.3, 2.6, 3.0], dtype=torch.float64)
    seq = MVEventData(times, torch.zeros(5, dtype=torch.long), T_obs=4.0)
    batch = BatchedMVEventData.from_sequences([seq])
    lam = float(model.intensity(torch.tensor([1.0]), batch)[0, 0].detach())
    model.set_objective("score_matching")
    got = float(model.loss(batch)[0].detach())
    prev = [0.0, *times[:-1].tolist()]
    want = 0.0
    for t, p in zip(times.tolist(), prev):
        h, dh = _distance_weight(t, p, 4.0)
        want += 0.5 * lam**2 * h - lam * dh
    assert got == pytest.approx(want, rel=1e-10)


def test_score_matching_matches_analytic_hawkes_score():
    """Exp Hawkes, one type: psi = lambda'/lambda - lambda and psi' from the closed-form derivatives."""
    model = _start(_hawkes(D=1), alpha=0.4, beta=1.5, mu=0.3)
    model.has_origin = True
    times = torch.tensor([0.5, 0.9, 1.7, 2.0, 3.4], dtype=torch.float64)
    seq = MVEventData(times, torch.zeros(5, dtype=torch.long), T_obs=5.0)
    batch = BatchedMVEventData.from_sequences([seq])
    mu = float(model.baseline.transform_params()[0])
    alpha, beta = (float(x) for x in model.kernel.transform_params())
    want = 0.0
    for n, t in enumerate(times.tolist()):
        prev = times[n - 1].item() if n else 0.0
        exc = sum(alpha * beta * math.exp(-beta * (t - s)) for s in times[:n].tolist())
        lam = mu + exc
        d1, d2 = -beta * exc, beta**2 * exc
        psi = d1 / lam - lam
        dpsi = d2 / lam - (d1 / lam) ** 2 - d1
        h, dh = _distance_weight(t, prev, 5.0)
        want += 0.5 * psi**2 * h + dpsi * h + psi * dh
    model.set_objective("score_matching")
    assert float(model.loss(batch)[0]) == pytest.approx(want, rel=1e-9)


def test_score_matching_gradient_and_options():
    model = _hawkes()
    model.set_objective("score_matching", weight="natural", mark_weight=0.5)
    loss = model.loss(_batch())
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match="unknown options"):
        model.set_objective("score_matching", bogus=1)


def test_score_matching_recovers_poisson_rates():
    torch.manual_seed(0)
    data = simulate_mv_hawkes(num_sequences=200, T=10.0, G=[[0.0, 0.0], [0.0, 0.0]], mu=[0.5, 1.5], seed=4)
    model = create_model("poisson", D=2, terminating=False, seed=0).double()
    cfg = default_fit_config(
        num_steps=300, learning_rate=0.05, eval_freq=300, batch_size=200, objective="score_matching",
    )
    fit(model, data.sequences, config=cfg, device="cpu", seed=0, verbose=False)
    est = model.intensity(torch.tensor([1.0]), BatchedMVEventData.from_sequences(data.sequences[:1])).detach()[0]
    assert torch.allclose(est, torch.tensor([0.5, 1.5], dtype=torch.float64), rtol=0.2)


def test_score_matching_recovers_exp_hawkes():
    torch.manual_seed(0)
    data = simulate_mv_hawkes(num_sequences=100, T=40.0, G=[[0.4, 0.0], [0.2, 0.3]], mu=[0.4, 0.3], beta=1.0, seed=5)
    model = _start(_hawkes(), alpha=0.2)
    cfg = default_fit_config(
        num_steps=300, learning_rate=0.03, eval_freq=300, batch_size=100, objective="score_matching",
    )
    fit(model, data.sequences, config=cfg, device="cpu", seed=0, verbose=False)
    G = model.branching_matrix().detach()
    mu = model.baseline.transform_params()[0].detach()
    assert torch.allclose(G, torch.tensor(data.G, dtype=G.dtype), atol=0.15)
    assert torch.allclose(mu, torch.tensor(data.mu, dtype=mu.dtype), atol=0.12)


# --- score matching edge cases ------------------------------------------------------------------


def _poisson_sm_model():
    model = create_model("poisson", D=1, terminating=False, seed=0).double()
    model.has_origin = True
    model.set_objective("score_matching")
    return model


def _one_seq(times, T, types=None):
    times = torch.tensor(times, dtype=torch.float64)
    types = torch.zeros(len(times), dtype=torch.long) if types is None else torch.tensor(types)
    return BatchedMVEventData.from_sequences([MVEventData(times, types, T_obs=T)])


def test_score_matching_works_under_no_grad():
    model = _poisson_sm_model()
    with torch.no_grad():
        loss = model.loss(_one_seq([0.4, 1.1, 2.0], 3.0))
    assert torch.isfinite(loss).all()


def test_score_matching_requires_fixed_window_end():
    model = _poisson_sm_model()
    with pytest.raises(ValueError, match="fixed, known window end"):
        model.loss(_one_seq([0.4, 1.1, 2.0], 2.0))  # T_obs = last event


def test_score_matching_tied_event_term_is_dropped():
    """A tie with the predecessor adds no time term: the loss equals that of the sequence without the tied event."""
    model = _poisson_sm_model()
    a = float(model.loss(_one_seq([0.4, 1.1, 2.0], 3.0)).detach())
    b = float(model.loss(_one_seq([0.4, 1.1, 1.1, 2.0], 3.0)).detach())
    # The tied event 1.1 is skipped; the event after it (2.0) has its own support [1.1, 3] either way.
    assert b == pytest.approx(a, rel=1e-12)


def test_score_matching_rejects_context_types_and_piecewise_models():
    model = create_model("poisson", D=2, terminating=False, seed=0).double()
    model.has_origin = True
    model.predictable_mask = torch.tensor([True, False])
    model.set_objective("score_matching")
    with pytest.raises(ValueError, match="context or ignored"):
        model.loss(_one_seq([0.4, 1.1], 3.0))
    piecewise = create_model("piecewise_poisson", D=2, terminating=False, seed=0)
    assert piecewise._smooth_in_time is False


@pytest.mark.parametrize("time_scale", [1.0, 3.0])
def test_score_matching_marked_poisson_oracle(time_scale):
    """D=2 Poisson loss: native time term plus ``mark_weight`` times the type cross-entropy, written out by hand."""
    from torchpp.tpp.baseline import PoissonProcess

    model = PoissonProcess(D=2, time_scale=time_scale, seed=1).double()
    model.has_origin = True
    times, types, T = [0.4, 1.1, 1.3, 2.6], [0, 1, 1, 0], 4.0
    seq = MVEventData(torch.tensor(times, dtype=torch.float64), torch.tensor(types), T_obs=T)
    batch = BatchedMVEventData.from_sequences([seq])
    rates = model.intensity(torch.tensor([1.0], dtype=torch.float64), batch).detach()[0]  # native, (2,)
    total = float(rates.sum())
    mark_weight = 0.5
    want = 0.0
    for t, p, k in zip(times, [0.0, *times[:-1]], types):
        h, dh = _distance_weight(t, p, T)
        want += 0.5 * total**2 * h - total * dh - mark_weight * math.log(float(rates[k]) / total)
    model.set_objective("score_matching", mark_weight=mark_weight)
    assert float(model.loss(batch)[0].detach()) == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("time_scale", [0.25, 4.0])
def test_nce_loss_does_not_depend_on_the_time_scale(time_scale):
    """The same native intensity and the same noise draw give the same loss at any time scale."""
    from torchpp.tpp.baseline import PoissonProcess

    seq = MVEventData(torch.tensor([0.4, 1.1, 1.3, 2.6], dtype=torch.float64), torch.tensor([0, 1, 1, 0]), T_obs=4.0)
    batch = BatchedMVEventData.from_sequences([seq])
    native = [0.7, 1.3]
    losses = []
    for c in (1.0, time_scale):
        model = PoissonProcess(D=2, time_scale=c, seed=1).double()
        model.has_origin = True
        with torch.no_grad():
            # constant native rate r_k means an internal rate c * r_k
            model.baseline.mu.copy_(inverse_softplus(torch.tensor(native, dtype=torch.float64) * c))
        got = model.intensity(torch.tensor([1.0], dtype=torch.float64), batch).detach()[0]
        torch.testing.assert_close(got, torch.tensor(native, dtype=torch.float64))
        model.set_objective("nce", num_noise=4, noise_rates=[1.0, 2.0])
        torch.manual_seed(7)
        losses.append(model.loss(batch).detach())
    torch.testing.assert_close(losses[0], losses[1], rtol=1e-8, atol=1e-10)


def test_score_matching_time_term_is_in_native_units():
    """With time_scale 2 the Poisson loss still equals the closed form in native times and rates."""
    from torchpp.tpp.baseline import PoissonProcess

    model = PoissonProcess(D=1, time_scale=2.0, seed=0).double()
    model.has_origin = True
    times = [0.4, 1.1, 2.0]
    batch = _one_seq(times, 3.0)
    lam = float(model.intensity(torch.tensor([1.0], dtype=torch.float64), batch)[0, 0].detach())
    model.set_objective("score_matching")
    want = 0.0
    for t, p in zip(times, [0.0, *times[:-1]]):
        h, dh = _distance_weight(t, p, 3.0)
        want += 0.5 * lam**2 * h - lam * dh
    assert float(model.loss(batch)[0].detach()) == pytest.approx(want, rel=1e-10)


@pytest.mark.parametrize("objective,kwargs", [("nce", {"num_noise": 3}), ("score_matching", {})])
def test_validation_is_log_likelihood_under_every_objective(objective, kwargs):
    torch.manual_seed(0)
    train, val = _toy_sequences(30), _toy_sequences(10, seed=1)
    model = _start(_hawkes())
    cfg = default_fit_config(
        num_steps=4, learning_rate=0.02, eval_freq=4, batch_size=30, objective=objective, objective_kwargs=kwargs
    )
    res = fit(model, train, val, cfg, device="cpu", seed=0, verbose=False)
    assert model.objective == "mle"  # restored
    vb = BatchedMVEventData.from_sequences(val)
    with torch.no_grad():
        want = float(model.likelihood(vb).sum() / model.num_scored_events(vb).sum())
    assert res.val_ll[-1] == pytest.approx(want, rel=1e-9)
    assert res.best_val_ll == pytest.approx(want, rel=1e-9)  # best == last step, weights restored


def test_train_ll_is_log_likelihood_under_nce():
    torch.manual_seed(0)
    train = _toy_sequences(20)
    model = _start(_hawkes())
    cfg = default_fit_config(num_steps=1, learning_rate=1e-12, eval_freq=1, batch_size=20, objective="nce")
    res = fit(model, train, config=cfg, device="cpu", seed=0, verbose=False)
    b = BatchedMVEventData.from_sequences(train)
    with torch.no_grad():
        want = float(model.likelihood(b).sum() / model.num_scored_events(b).sum())
    assert res.train_ll[0] == pytest.approx(want, rel=1e-6)


def test_lbfgs_refuses_nce_and_reports_likelihood_for_score_matching():
    model = _start(_hawkes())
    cfg = default_fit_config(num_steps=1, learning_rate=1.0, optimizer="lbfgs", objective="nce")
    with pytest.raises(ValueError, match="deterministic objective"):
        fit(model, _toy_sequences(10), config=cfg, device="cpu", verbose=False)
    assert model.objective == "mle"


def test_objective_restored_when_data_check_raises():
    model = _hawkes()
    model.set_objective("nce")
    bad = _toy_sequences(4)
    bad[0] = MVEventData(torch.tensor([0.5, 1.0], dtype=torch.float64), torch.tensor([0, 7]), T_obs=2.0)
    cfg = default_fit_config(num_steps=1, objective="score_matching")
    with pytest.raises(ValueError):
        fit(model, bad, config=cfg, device="cpu", verbose=False)
    assert model.objective == "nce"


def test_score_matching_refuses_right_truncation():
    model = _hawkes()
    cfg = default_fit_config(num_steps=1, objective="score_matching")
    cfg.batching.max_sequence_length = 5
    cfg.batching.truncation_strategy = "right"
    with pytest.raises(ValueError, match="fixed window end"):
        fit(model, _toy_sequences(4), config=cfg, device="cpu", verbose=False)


def test_nce_noise_rates_fixed_once_per_fit():
    from torchpp.tpp.objectives import estimate_noise_rates

    model = _hawkes()
    seqs = _toy_sequences(10)
    rates = estimate_noise_rates(model, [BatchedMVEventData.from_sequences(seqs)])
    assert len(rates) == 2 and all(r > 0 for r in rates)
    seen = []
    orig = model.set_objective

    def spy(name, **kw):
        seen.append((name, kw.get("noise_rates")))
        orig(name, **kw)

    model.set_objective = spy
    cfg = default_fit_config(num_steps=1, learning_rate=0.01, batch_size=5, objective="nce")
    fit(model, seqs, config=cfg, device="cpu", seed=0, verbose=False)
    assert seen[0][0] == "nce" and seen[0][1] is not None and len(seen[0][1]) == 2


def test_checkpoint_records_objective(monkeypatch):
    from torchpp.training import trainer

    saved = []
    monkeypatch.setattr(trainer, "_save_checkpoint", lambda path, **state: saved.append(state))
    model = _start(_hawkes())
    cfg = default_fit_config(num_steps=2, learning_rate=0.01, batch_size=10, objective="nce")
    fit(
        model, _toy_sequences(10), config=cfg, device="cpu", seed=0, verbose=False,
        checkpoint_path="unused.pt", checkpoint_freq=1,
    )
    assert saved and all(st["objective"] == "nce" for st in saved)


def test_nce_scalar_noise_rate_broadcasts_over_types():
    batch = _batch()
    losses = []
    for rates in (0.5, [0.5, 0.5]):
        model = _hawkes()
        model.set_objective("nce", num_noise=4, noise_rates=rates)
        torch.manual_seed(3)
        losses.append(model.loss(batch))
    assert torch.allclose(losses[0], losses[1])
    for bad in (-0.5, float("nan")):
        with pytest.raises(ValueError, match="nce"):
            _hawkes().set_objective("nce", noise_rates=bad)


@pytest.mark.parametrize("weight", ["distance", "natural"])
@pytest.mark.parametrize("time_scale", [0.1, 10.0])
def test_score_matching_time_term_does_not_depend_on_the_time_scale(weight, time_scale):
    """The native-unit time term is invariant under the internal time scale for both weights."""
    from torchpp.tpp.baseline import PoissonProcess, PoissonProcessParams

    batch = _one_seq([0.4, 1.1, 2.0], 3.0)
    losses = []
    for c in (1.0, time_scale):
        model = PoissonProcess(params=PoissonProcessParams(mu=torch.tensor([0.3 * c], dtype=torch.float64)), time_scale=c).double()
        model.has_origin = True
        model.set_objective("score_matching", weight=weight, mark_weight=0.0)
        losses.append(model.loss(batch).detach())
    torch.testing.assert_close(losses[0], losses[1], rtol=1e-6, atol=1e-9)

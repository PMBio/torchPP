"""QuantileTPP: the spline-quantile density model through the density contract."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from torchpp.tpp.neural import QuantileTPP
from torchpp.training.model_factory import create_model
from torchpp.utils.event_data import BatchedMVEventData, DatasetStats, MVEventData

D = 3
ARCH = {"encoder": {"type": "gru", "n_layers": 1, "n_embd": 16}, "head": {"num_bins": 6}}


def _seqs(n=6, length=8, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return [
        MVEventData(torch.cumsum(scale * (0.3 + torch.rand(length, generator=g)), 0).double(), torch.randint(D, (length,), generator=g))
        for _ in range(n)
    ]


def _model(time_scale_data=1.0, terminating=False, seed=0):
    stats = DatasetStats.from_sequences(_seqs(30, scale=time_scale_data, seed=5), D, terminating=terminating)
    return create_model("quantile_tpp", D, arch=ARCH, terminating=terminating, seed=seed, dataset_stats=stats).eval()


def _batch(seqs):
    return BatchedMVEventData([c.time_points for c in seqs], [c.event_types for c in seqs])


@pytest.mark.parametrize("scale", [1.0, 25.0])
def test_density_integrates_to_one_and_cdf_is_monotone(scale):
    m = _model(scale)
    batch = _batch(_seqs(3, scale=scale, seed=1))
    last = batch.time_points.max(dim=1).values
    grid = torch.linspace(0, 1, 40001, dtype=torch.float64) ** 3 * 4000.0 * scale
    t = last.unsqueeze(1) + grid.unsqueeze(0)
    with torch.no_grad():
        f = m.density_time(t, batch, log=False)
        F = m.cdf_time(t, batch, log=False)
    mass = torch.trapezoid(f, t, dim=1)
    assert torch.allclose(mass, torch.ones_like(mass), atol=5e-3), mass
    assert bool((F[:, 1:] >= F[:, :-1] - 1e-12).all())
    assert float(F[:, -1].min()) > 1 - 5e-3


def test_density_is_derivative_of_cdf_and_quantile_inverts_cdf():
    m = _model(7.0)
    seqs = _seqs(4, scale=7.0, seed=2)
    batch = _batch(seqs)
    last = batch.time_points.max(dim=1).values
    for off in (0.1, 0.2, 0.5, 1.0):
        t = last + off * 7.0
        h = 1e-5 * 7.0
        with torch.no_grad():
            fd = (m.cdf_time(t + h, batch, log=False) - m.cdf_time(t - h, batch, log=False)) / (2 * h)
            f = m.density_time(t, batch, log=False)
        assert bool((f > 1e-6).all())  # a relative comparison, not one hidden by an absolute floor
        assert torch.allclose(f, fd, rtol=2e-3, atol=0)
    u = torch.tensor([0.05, 0.5, 0.9, 0.99], dtype=torch.float64)
    with torch.no_grad():
        q = m.time_quantile(u, batch)
        back = m.cdf_time(q, batch, log=False)
    assert torch.allclose(back, u, atol=1e-6)


@pytest.mark.parametrize("terminating", [False, True])
def test_loss_is_finite_with_gradients(terminating):
    m = _model(terminating=terminating).train()
    seqs = _seqs(4, seed=4)
    if terminating:  # each type occurs at most once
        seqs = [MVEventData(c.time_points[:D], torch.randperm(D, generator=torch.Generator().manual_seed(i))) for i, c in enumerate(seqs)]
    loss = m.loss(_batch(seqs))
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert any(p.grad is not None and bool((p.grad != 0).any()) for p in m.parameters())


def test_time_mean_matches_sample_mean():
    m = _model()
    ctx = _seqs(1, seed=9)[0]
    batch = _batch([ctx])
    with torch.no_grad():
        mean = float(m.time_mean(batch)[0]) - float(ctx.time_points[-1])
        gaps = torch.stack([m.sample(ctx, num_steps=1, rng=i)[0].time_points[-1] - ctx.time_points[-1] for i in range(4000)])
    se = float(gaps.std()) / np.sqrt(len(gaps))
    assert abs(float(gaps.mean()) - mean) < 5 * se + 1e-3


def test_terminating_mean_is_finite_after_partial_termination():
    m = _model(terminating=True)
    ctx = MVEventData(torch.tensor([0.4, 1.1], dtype=torch.float64), torch.tensor([0, 1]))
    with torch.no_grad():
        mean = m.time_mean(_batch([ctx]))
    assert torch.isfinite(mean).all() and float(mean) > 1.1


def test_fitting_lowers_the_loss():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(11)
    seqs = [MVEventData(torch.cumsum(-torch.log(torch.rand(30, generator=g)) * 0.5, 0).double(), torch.zeros(30, dtype=torch.long)) for _ in range(16)]
    m = _model().train()
    batch = _batch(seqs)
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    first = float(m.loss(batch).mean().detach())
    for _ in range(60):
        opt.zero_grad()
        m.loss(batch).mean().backward()
        opt.step()
    assert float(m.loss(batch).mean().detach()) < first - 0.05


@pytest.mark.parametrize("terminating", [False, True])
@pytest.mark.parametrize("censored", [False, True])
def test_closed_form_quantile_matches_bisection(terminating, censored):
    from torchpp.tpp.base_tpp import DensityBasedTPP

    assert QuantileTPP._quantile_scaled is not DensityBasedTPP._quantile_scaled  # closed form, not bisection
    m = _model(terminating=terminating)
    if terminating:
        times = [torch.tensor([0.4, 1.1, 1.9]), torch.tensor([0.5]), torch.tensor([0.3, 0.8])]
        types = [torch.tensor([0, 1, 2]), torch.tensor([1]), torch.tensor([2, 0])]
    else:
        times = [c.time_points for c in _seqs(3, seed=6)]
        types = [c.event_types for c in _seqs(3, seed=6)]
    seqs = []
    for tp, ty in zip(times, types):
        tp = tp.double()
        seqs.append(MVEventData(tp, ty, T_obs=tp[-1] + (0.4 if censored else 0.0)))
    batch = _batch(seqs)
    ts = m._scaled_ts(batch)
    with torch.no_grad():
        for u in (0.05, 0.5, 0.9, 0.99):
            ref = DensityBasedTPP._quantile_scaled(m, u, ts)  # bracket doubling + bisection
            got = m._quantile_scaled(u, ts)
            fin = torch.isfinite(ref)
            assert torch.equal(fin, torch.isfinite(got)), (u, ref, got)
            assert torch.allclose(got[fin], ref[fin], rtol=1e-7, atol=1e-9), (u, ref, got)


@pytest.mark.parametrize("terminating", [False, True])
@pytest.mark.parametrize("T_obs", [6.0, 60.0])
def test_long_censored_gap_stays_after_the_origin_and_is_memoryless_in_the_tail(terminating, T_obs):
    """Far in the exponential tail the survival underflows; quantiles, mean and draws still lie after ``T_obs``."""
    m = _model(terminating=terminating)
    seq = MVEventData(torch.tensor([0.5], dtype=torch.float64), torch.tensor([0]), T_obs=T_obs)
    batch = BatchedMVEventData.from_sequences([seq])
    ts = m._scaled_ts(batch)
    origin = float(m._forecast_origin(ts))
    with torch.no_grad():
        q = [float(m._quantile_scaled(u, ts)) for u in (0.2, 1 - np.exp(-0.5), 0.5, 1 - np.exp(-1.0))]
        mean = float(m._analytical_mean_next_event_time(ts))
    assert all(v >= origin for v in q)
    assert q == sorted(q)
    if not terminating:
        # Exponential tail: S(origin + x) / S(origin) = exp(-x / scale), so x(1 - e^-1) = 2 x(1 - e^-0.5).
        assert (q[3] - origin) == pytest.approx(2.0 * (q[1] - origin), rel=1e-6)
        assert mean == pytest.approx(origin + (q[3] - origin), rel=1e-6)
    assert mean >= origin
    draws = m.sample(seq, num_steps=2, rng=1)
    assert float(draws[0].time_points[1:].min()) >= T_obs


# ---------------------------------------------------------------------------
# CRPS objective
# ---------------------------------------------------------------------------


def _fit_seqs(n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        tp = torch.cumsum(-torch.log(torch.rand(10, generator=g, dtype=torch.float64)) * 0.5, 0)
        out.append(MVEventData(tp, torch.randint(D, (10,), generator=g), T_obs=float(tp[-1]) + 0.3))
    return out


def test_default_objective_is_likelihood_and_switch_round_trips():
    m = _model().train()
    batch = _batch(_seqs(4, seed=4))
    base = m.loss(batch)
    assert m.objective == "mle" and torch.equal(base, -m.likelihood(batch))
    m.set_objective("crps")
    crps = m.loss(batch)
    assert not torch.allclose(crps, base)
    with m.likelihood_objective():
        assert torch.equal(m.loss(batch), base)
    m.set_objective("mle")
    assert torch.equal(m.loss(batch), base)


def test_crps_loss_matches_the_distribution_score_and_mark_nll():
    m = _model(3.0).eval()
    s = float(m.time_scale)
    ctx = MVEventData(torch.tensor([1.0, 2.6], dtype=torch.float64), torch.tensor([0, 2]))
    with torch.no_grad():
        # first event is conditioned on (no origin); the scored event is the second one
        dist, mark_lp = m._unpack(m._full_history_params(m._scaled_ts(_batch([MVEventData(ctx.time_points[:1], ctx.event_types[:1])]))), dtype=torch.float64)
        tau = torch.tensor([(2.6 - 1.0) / s], dtype=torch.float64)
        want_time = float(dist.crps(tau))
        want_mark = -float(mark_lp[0, 2])
        m.set_objective("crps", mark_weight=0.0)
        l0 = float(m.loss(_batch([ctx]))[0])
        m.set_objective("crps", mark_weight=2.0)
        l2 = float(m.loss(_batch([ctx]))[0])
    assert l0 == pytest.approx(want_time, rel=1e-6)  # float32 parameters
    assert l2 - l0 == pytest.approx(2.0 * want_mark, rel=1e-6)


def test_crps_objective_validation():
    m = _model()
    with pytest.raises(ValueError, match="Unknown objective"):
        m.set_objective("not_an_objective")
    with pytest.raises(ValueError, match="unknown options"):
        m.set_objective("crps", foo=1)
    with pytest.raises(ValueError, match="takes no options"):
        m.set_objective("mle", mark_weight=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        m.set_objective("crps", mark_weight=-1.0)
    with pytest.raises(ValueError, match="terminating"):
        _model(terminating=True).set_objective("crps")


def test_mark_weight_zero_leaves_the_mark_head_untrained():
    m = _model().train()
    m.set_objective("crps", mark_weight=0.0)
    m.loss(_batch(_seqs(3, seed=8))).sum().backward()
    assert m.mark_linear.weight.grad is None or float(m.mark_linear.weight.grad.abs().max()) == 0.0
    assert float(m.mix_linear.weight.grad.abs().max()) > 0.0


def test_fit_with_crps_trains_and_validates_by_likelihood():
    from torchpp.training import default_fit_config, fit

    torch.manual_seed(0)
    train, val = _fit_seqs(24, 1), _fit_seqs(8, 2)
    model = create_model("quantile_tpp", D, arch=ARCH, terminating=False, seed=0)
    cfg = default_fit_config(
        num_steps=40, learning_rate=0.01, eval_freq=20, batch_size=24, objective="crps", objective_kwargs={"mark_weight": 1.0}
    )
    res = fit(model, train, val, cfg, device="cpu", seed=0, verbose=False)
    assert model.objective == "mle"  # restored after the fit
    vb = BatchedMVEventData.from_sequences(val)
    with torch.no_grad():
        want = float(model.likelihood(vb).sum() / model.num_scored_events(vb).sum())
    assert res.val_ll[-1] == pytest.approx(want, rel=1e-6)
    assert res.val_ll[-1] > res.val_ll[0] - 1e-9 or len(res.val_ll) == 1


def test_crps_training_lowers_the_crps():
    torch.manual_seed(0)
    seqs = _fit_seqs(24, 3)
    batch = BatchedMVEventData.from_sequences(seqs)
    m = create_model("quantile_tpp", D, arch=ARCH, terminating=False, seed=0).double().train()
    m.set_objective("crps", mark_weight=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    first = float(m.loss(batch).sum().detach())
    for _ in range(80):
        opt.zero_grad()
        m.loss(batch).sum().backward()
        opt.step()
    assert float(m.loss(batch).sum().detach()) < 0.9 * first

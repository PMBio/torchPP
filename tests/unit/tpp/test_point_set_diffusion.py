"""Oracle tests for Point Set Diffusion (torchpp/tpp/point_set_diffusion.py)."""

import math

import pytest
import torch
import torch.nn.functional as F

from torchpp.tpp.add_thin import Points, pack
from torchpp.tpp.point_set_diffusion import (
    SetParams,
    PointSetDiffusion,
    alpha_bar_schedule,
    posterior_keep_probabilities,
)
from torchpp.utils.event_data import BatchedMVEventData, MVEventData


@pytest.fixture
def f64():
    """Double precision default dtype: equality-based oracle membership needs collision-free noise points."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _model(T=1.0, mean_count=50.0, steps=10, **kw):
    torch.manual_seed(0)
    kw = {"hidden_dims": 16, "encoder_layers": 1, "n_heads": 2, "ff_dims": 32, "mix_components": 3, **kw}
    return PointSetDiffusion(max_time=T, n_max=60, mean_count=mean_count, steps=steps, **kw).eval()


def _x0(B, n, T=1.0, seed=1):
    g = torch.Generator().manual_seed(seed)
    time = torch.rand(B, n, generator=g, dtype=torch.get_default_dtype()) * T
    mask = torch.ones(B, n, dtype=torch.bool)
    return pack(time, mask, T)


def _count_kept_noise(x):
    return (x.mask & x.kept).sum(-1).double(), (x.mask & ~x.kept).sum(-1).double()


# ---------------------------------------------------------------- schedule and posterior by hand
def test_three_step_schedule_and_posterior_probabilities_by_hand():
    m = _model(alphas=(0.9, 0.5, 0.2), mean_count=5.0)
    assert torch.allclose(m.alpha_bar, torch.tensor([1.0, 0.9, 0.45, 0.09]))
    data, noise = posterior_keep_probabilities(m.alpha_bar, torch.tensor([1, 2, 3]))
    assert math.isclose(float(data[1]), (0.9 - 0.45) / 0.55, rel_tol=1e-6) and math.isclose(float(data[1]), 0.8182, abs_tol=1e-4)
    assert math.isclose(float(noise[1]), 0.1 / 0.55, rel_tol=1e-6)
    assert math.isclose(float(data[2]), (0.45 - 0.09) / 0.91, rel_tol=1e-6)
    assert math.isclose(float(noise[2]), 0.55 / 0.91, rel_tol=1e-6)
    assert float(data[0]) == 1.0 and float(noise[0]) == 0.0  # step 1 returns X_0 exactly


def test_default_schedule_endpoints():
    ab = alpha_bar_schedule(100)
    assert ab[0] == 1.0 and ab[-1] == 0.0 and bool((ab[1:] < ab[:-1]).all())


# ---------------------------------------------------------------- forward marginals
def test_forward_marginals_counts_by_hand():
    m = _model(steps=10)
    B = 2000
    torch.manual_seed(3)
    x0 = _x0(B, 50)
    for t in (0, 3, 7, 10):
        x_t, removed = m._noise(x0, torch.full((B,), t))
        kept, noise = _count_kept_noise(x_t)
        ab = float(m.alpha_bar[t])
        assert abs(kept.mean() - 50 * ab) < 0.6 and abs(noise.mean() - 50 * (1 - ab)) < 1.2, t
        assert abs((kept + noise).mean() - 50) < 1.2
        assert torch.equal(removed.mask.sum(-1) + (x_t.kept & x_t.mask).sum(-1), torch.full((B,), 50))
        if t == 0:
            assert torch.equal(x_t.time[:, :50], x0.time) and not noise.any()
        if t == 10:
            assert not kept.any()


# ---------------------------------------------------------------- oracle denoiser
def _install_oracle(m, x0):
    """Replaces the network by the true ``X_0``: membership of each point and the true ``X_0 \\ X_t``."""

    def denoise(t, x_t):
        eq = (x_t.time[:, :, None] == x0.time[:, None, :]) & x0.mask[:, None, :] & x_t.mask[:, :, None]
        keep = eq.any(-1)
        missing = x0.mask & ~eq.any(1)
        return keep, pack(x0.time * missing, missing, m.T)

    m._denoise = denoise


def test_oracle_denoiser_recovers_x0_and_every_step_has_the_forward_marginals(f64):
    m = _model(steps=8)
    B = 1000
    torch.manual_seed(4)
    x0 = _x0(B, 50)
    _install_oracle(m, x0)
    counts = {}
    inner = m._reverse_step

    def spy(t, x_t, keep, sampled):
        out = inner(t, x_t, keep, sampled)
        eq = ((out.time[:, :, None] == x0.time[:, None, :]) & x0.mask[:, None, :] & out.mask[:, :, None]).any(-1)
        counts[int(t[0]) - 1] = (eq.sum(-1).double().mean(), (out.mask & ~eq).sum(-1).double().mean())
        return out

    m._reverse_step = spy
    x = m._reverse(B)
    assert torch.equal(x.time[:, :50], x0.time[:, :50]) and not x.mask[:, 50:].any() and x.mask[:, :50].all()
    for s, (kept, noise) in counts.items():
        ab = float(m.alpha_bar[s])
        assert abs(kept - 50 * ab) < 0.6 and abs(noise - 50 * (1 - ab)) < 1.2, s


def test_conditioning_oracle_returns_the_true_future_and_empty_for_a_fully_known_domain(f64):
    m = _model(steps=6, mean_count=30.0)
    B = 40
    torch.manual_seed(5)
    x0 = _x0(B, 30)
    _install_oracle(m, x0)
    s = 0.4
    starts = torch.full((B,), s)
    known = pack(x0.time * (x0.time < s), x0.mask & (x0.time < s), 1.0)
    x = m._reverse(B, known, starts)
    for got, true in zip(x.to_list(), x0.to_list()):
        assert torch.equal(got[got >= s], true[true >= s])
    assert (x.mask.sum(-1) == 30).all()  # history plus forecast is X_0
    full = pack(x0.time, x0.mask, 1.0)
    x = m._reverse(B, full, torch.full((B,), 2.0))  # C covers the whole domain
    assert not (x.mask & (x.time >= 2.0)).any()
    assert [len(t[t >= 2.0]) for t in x.to_list()] == [0] * B


# ---------------------------------------------------------------- sampler limits
def test_sampler_limits_keep_all_and_reject_all():
    m = _model(steps=6, mean_count=8.0)
    with torch.no_grad():
        m.classifier[-1].weight.zero_()
        m.head.mlp[-1].bias[-1] = -50.0  # Poisson rate of generated points ~ 0
        m.classifier[-1].bias.fill_(50.0)
    out = m.generate(400, rng=0)
    counts = torch.tensor([len(o) for o in out], dtype=torch.float)
    assert abs(counts.mean() - 8.0) < 0.7  # X_T is never changed: Poisson(mean_count)
    allt = torch.cat(out)
    assert 0.4 < float(allt.mean()) < 0.6
    with torch.no_grad():
        m.classifier[-1].bias.fill_(-50.0)
    assert all(len(o) == 0 for o in m.generate(100, rng=1))  # at step 1 the noise keep probability is 0


# ---------------------------------------------------------------- loss by hand
def _fixed_noise(m, x_t, removed):
    m._noise = lambda x0, t: (x_t, removed)


@pytest.mark.parametrize("head", ["poisson", "categorical"])
def test_loss_by_hand(head):
    m = _model(T=2.0, mean_count=3.0, mix_components=1, count_head=head)
    with torch.no_grad():
        m.classifier[-1].weight.zero_()
        m.classifier[-1].bias.zero_()
        m.head.mlp[-1].weight.zero_()
        m.head.mlp[-1].bias.zero_()
        m.head.mlp[-1].bias[2] = math.log(math.expm1(0.099))  # sigma = 0.1 (K = 1 component: columns w, mu, sigma)
    time = torch.tensor([[0.2, 0.9, 1.5, 0.0]])
    x_t = Points(time, torch.tensor([[True, True, True, False]]), torch.zeros(1, 4), torch.tensor([[True, False, True, False]]))
    rem = pack(torch.tensor([[0.5, 1.0, 0.0]]), torch.tensor([[True, True, False]]), 2.0)  # u = 0.25, 0.5
    _fixed_noise(m, x_t, rem)
    loss = m._loss_terms(x_t, torch.tensor([5]))
    u = torch.tensor([0.25, 0.5], dtype=torch.float64)
    mu, sg = 0.5, 0.1
    cdf = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    log_q = sum(-0.5 * ((float(v) - mu) / sg) ** 2 - math.log(sg * math.sqrt(2 * math.pi)) for v in u) - 2 * math.log(
        cdf((1 - mu) / sg) - cdf(-mu / sg)
    )
    if head == "poisson":
        K = 3.0 * math.log1p(math.exp(0.0))
        count = 2 * math.log(K) - K - math.lgamma(3)
    else:
        count = -math.log(60 + 1)
    expected = (3 * math.log(2) - (count + log_q)) / 60
    assert loss.item() == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("sigma", [0.3, 30.0, 300.0])
def test_sampler_follows_the_truncated_mixture_for_any_sigma(sigma):
    m = _model(mix_components=2)
    B = 2000
    p = SetParams(
        torch.full((B, 2), 0.5),
        torch.tensor([0.1, 0.9]).expand(B, 2).contiguous(),
        torch.full((B, 2), sigma),
        torch.full((B,), 4.0),
    )
    torch.manual_seed(0)
    u, mask = m.head.sample(p)
    pts = u[mask]
    # No point may sit exactly on a component mean (the failure mode of a capped rejection loop).
    assert ((pts == 0.1) | (pts == 0.9)).float().mean() < 1e-3
    assert ((pts >= 0) & (pts <= 1)).all()
    # Moments of the mixture of the two truncated normals (weights proportional to the component mass).
    normal = torch.distributions.Normal(torch.tensor([0.1, 0.9], dtype=torch.float64), sigma)
    grid = torch.linspace(0, 1, 200001, dtype=torch.float64)
    dens = (normal.log_prob(grid[:, None]).exp()).sum(-1)
    dens = dens / torch.trapezoid(dens, grid)
    mean = torch.trapezoid(grid * dens, grid)
    var = torch.trapezoid((grid - mean) ** 2 * dens, grid)
    assert pts.mean().item() == pytest.approx(mean.item(), abs=0.01)
    assert pts.var().item() == pytest.approx(var.item(), abs=0.006)


def test_poisson_count_term_is_finite_when_the_rate_underflows():
    m = _model(mix_components=1)
    p = SetParams(torch.ones(2, 1), torch.full((2, 1), 0.5), torch.full((2, 1), 0.2), torch.zeros(2))
    u = torch.tensor([[0.0, 0.0], [0.4, 0.0]])
    mask = torch.tensor([[False, False], [True, False]])
    ll = m.head.log_likelihood(u, mask, p)
    assert ll[0].item() == pytest.approx(0.0, abs=1e-6)  # no points, rate 0: probability 1
    assert torch.isfinite(ll).all() and ll[1] < -50  # one point at rate 0 is astronomically unlikely


# ---------------------------------------------------------------- permutation and padding
def test_encoder_is_permutation_equivariant_and_padding_invariant():
    m = _model(steps=10, count_head="categorical")
    g = torch.Generator().manual_seed(0)
    B, L = 3, 7
    time = torch.rand(B, L, generator=g)
    mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3, [0] * 7], dtype=torch.bool)
    time = time * mask
    t = torch.tensor([2, 5, 9])
    x = Points(time, mask, torch.zeros(B, L))

    def run(x):
        h, cond = m._embed(t, x)
        p = m.head.params(cond)
        return m._classify(h, cond), p

    logits, p = run(x)
    perm = torch.stack([torch.randperm(L, generator=g) for _ in range(B)])
    xp = Points(time.gather(1, perm), mask.gather(1, perm), torch.zeros(B, L))
    logits_p, p_p = run(xp)
    assert torch.allclose(logits.gather(1, perm) * xp.mask, logits_p * xp.mask, atol=1e-6)
    for a, b in zip(p, p_p):
        assert torch.allclose(a, b, atol=1e-6)
    xpad = Points(F.pad(time, (0, 5)), F.pad(mask, (0, 5)), torch.zeros(B, L + 5))
    logits_pad, p_pad = run(xpad)
    assert torch.allclose(logits * mask, logits_pad[:, :L] * mask, atol=1e-6)
    for a, b in zip(p, p_pad):
        assert torch.allclose(a, b, atol=1e-6)
    assert torch.isfinite(logits[2]).all()  # the empty set is defined


# ---------------------------------------------------------------- short training
def _train(m, make_batch, iters, lr=3e-3, batch=64):
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    torch.manual_seed(1)
    m.train()
    for _ in range(iters):
        ts = make_batch(batch)
        loss = m.loss(ts).sum() / ts.real_counts.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step()
    m.eval()


def _batch(counts_fn, T=1.0):
    def make(B):
        seqs = [torch.sort(torch.rand(counts_fn()) * T).values for _ in range(B)]
        return BatchedMVEventData(seqs, [torch.zeros(len(s), dtype=torch.long) for s in seqs])

    return make


def test_training_recovers_homogeneous_poisson_counts():
    torch.manual_seed(0)
    m = PointSetDiffusion(max_time=1.0, n_max=45, mean_count=20.0, steps=8, hidden_dims=32, encoder_layers=1, n_heads=2,
                          ff_dims=64, mix_components=4)
    _train(m, _batch(lambda: int(torch.poisson(torch.tensor(20.0)))), 1000)
    out = m.generate(300, rng=7)
    n = torch.tensor([len(o) for o in out], dtype=torch.float)
    assert abs(n.mean() - 20.0) < 2.0, n.mean()
    assert 0.7 < float(n.var() / n.mean()) < 1.3, float(n.var() / n.mean())
    pooled = torch.sort(torch.cat(out)).values
    ecdf = torch.arange(1, len(pooled) + 1) / len(pooled)
    ks = max(float((ecdf - pooled).max()), float((pooled - (ecdf - 1 / len(pooled))).max()))
    assert ks < 1.63 / math.sqrt(len(pooled)), ks  # Kolmogorov-Smirnov, p > 0.01


def test_categorical_count_head_recovers_a_fixed_count():
    torch.manual_seed(0)
    m = PointSetDiffusion(max_time=1.0, n_max=5, mean_count=5.0, steps=20, hidden_dims=32, encoder_layers=1, n_heads=2,
                          ff_dims=64, mix_components=4, count_head="categorical")
    _train(m, _batch(lambda: 5), 2500)
    n = torch.tensor([len(o) for o in m.generate(200, rng=3)])
    assert float((n == 5).float().mean()) >= 0.8, n.tolist()


# ---------------------------------------------------------------- contract
def _hist(times, T_obs=None):
    t = torch.tensor(times, dtype=torch.float64)
    return MVEventData(t, torch.zeros(len(times), dtype=torch.long), T_obs=T_obs)


def test_sample_contract_unconditional_and_forecast():
    m = _model(T=10.0, mean_count=6.0, steps=4)
    out = m.sample(rng=0)
    t = out.sequence.time_points
    assert bool(((t >= 0) & (t <= 10.0)).all()) and torch.equal(t, torch.sort(t).values)
    hist = _hist([1.0, 2.5, 4.0], T_obs=4.5)
    out = m.sample(hist, rng=1)
    n = out.sequence.time_points.numel() - 3
    assert torch.equal(out.sequence.time_points[:3], hist.time_points)
    new = out.sequence.time_points[3:]
    assert bool(((new >= 4.5) & (new <= 10.0)).all()) and len(out.times) == n
    assert out.sequence.time_points.tolist() == m.sample(hist, rng=1).sequence.time_points.tolist()
    with pytest.raises(ValueError, match="beyond the window end"):
        m.sample(hist, t_max=10.5)
    with pytest.raises(ValueError, match="beyond the window end"):
        m.sample(hist, start=11.0)
    with pytest.raises(NotImplementedError):
        m.likelihood(BatchedMVEventData(mv_events=[hist]))


def test_history_is_the_events_strictly_before_the_start():
    m = _model(T=10.0, mean_count=6.0, steps=3)
    starts = torch.tensor([4.0])
    known = m._known_points([torch.tensor([1.0, 4.0, 3.9])], starts)
    assert known.to_list()[0].tolist() == pytest.approx([1.0, 3.9])


def test_loss_rejects_events_beyond_the_window_and_is_per_sequence():
    m = _model(T=1.0, mean_count=5.0)
    ts = BatchedMVEventData([torch.tensor([0.2, 0.5]), torch.tensor([0.1])], [torch.zeros(2, dtype=torch.long), torch.zeros(1, dtype=torch.long)])
    loss = m.loss(ts)
    assert loss.shape == (2,) and torch.isfinite(loss).all()
    bad = BatchedMVEventData([torch.tensor([0.2, 1.5])], [torch.zeros(2, dtype=torch.long)])
    with pytest.raises(ValueError, match="beyond"):
        m.loss(bad)

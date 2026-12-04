"""Tests for Add-Thin (torchpp/tpp/add_thin.py)."""

import math

import pytest
import torch

from torchpp.tpp.add_thin import AddThin, cosine_betas, hpp, pack, superpose, thin
from torchpp.training.dataset_registry import get_data_root
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

T = 10.0


def _batch(counts, T=T, seed=0):
    g = torch.Generator().manual_seed(seed)
    times = [torch.sort(torch.rand(n, generator=g) * T).values for n in counts]
    return BatchedMVEventData(times, [torch.zeros(n, dtype=torch.long) for n in counts])


def _model(**kw):
    """Small model whose untrained intensity re-adds few events (an untrained one compounds counts)."""
    torch.manual_seed(0)
    kw.setdefault("steps", 10)
    m = AddThin(max_time=T, n_max=20, **kw)
    H = m.mixture.n_components
    with torch.no_grad():
        m.mixture.mlp[-1].weight[2 * H :] = 0.0
        m.mixture.mlp[-1].bias[2 * H :] = -5.0
    return m


# ---------------------------------------------------------------- schedule and point-set helpers
def test_schedule_and_posterior_probabilities():
    m = AddThin(max_time=T, n_max=1)
    beta = cosine_betas(100)
    assert torch.allclose(m.alpha_bar, torch.cumprod(1 - beta, 0))
    assert m.alpha_bar[0] > 0.99 and m.alpha_bar[-1] < 1e-3
    # Posterior case probabilities of an event of x_0 \ x_n (kept to n-1) and of a noise event.
    for p in (m.alpha_x0_kept, m.alpha_xn_kept, m.add_remove):
        assert ((p >= 0) & (p <= 1)).all()
    n = 50  # index into the shifted buffers is n - 1
    ab, a = m.alpha_bar, 1 - beta
    assert math.isclose(m.alpha_x0_kept[n - 1], (ab[n - 1] - ab[n]) / (1 - ab[n]), rel_tol=1e-5)
    assert math.isclose(m.alpha_xn_kept[n - 1], (a[n] - ab[n]) / (1 - ab[n]), rel_tol=1e-5)
    assert math.isclose(m.add_remove[n - 1], (1 - ab[n - 1]) * beta[n], rel_tol=1e-5)


def test_pack_sorts_trims_and_computes_tau():
    time = torch.tensor([[3.0, 1.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, False, False], [False, True, False, False]])
    p = pack(time, mask, T)
    assert p.time.shape == (2, 3)  # max count + 1
    assert torch.equal(p.time[0], torch.tensor([1.0, 3.0, 0.0]))
    assert torch.equal(p.tau[0], torch.tensor([1.0, 2.0, 0.0]))
    assert torch.equal(p.mask[1], torch.tensor([True, False, False]))
    assert torch.equal(p.tau[1], torch.tensor([2.0, 0.0, 0.0]))


def test_thin_superpose_partition():
    torch.manual_seed(0)
    x = pack(*_dense([5, 8]), T)
    kept, removed = thin(x, torch.tensor([0.5, 0.5]), T)
    assert torch.equal(kept.mask.sum(-1) + removed.mask.sum(-1), x.mask.sum(-1))
    noise = hpp(torch.tensor([0.3, 0.3]), T)
    union = superpose(kept, noise, T)
    assert torch.equal(union.mask.sum(-1), kept.mask.sum(-1) + noise.mask.sum(-1))
    assert torch.equal(union.kept[union.mask].sum(), kept.mask.sum())
    assert (union.time[union.mask] >= 0).all() and (union.time[union.mask] <= T).all()


def _dense(counts):
    b = _batch(counts)
    return b.time_points.float() * b.event_mask, b.event_mask


def test_hpp_count_matches_rate():
    torch.manual_seed(0)
    p = hpp(torch.full((4000,), 0.5), T)
    assert abs(p.mask.sum(-1).float().mean().item() - 0.5 * T) < 0.2


# ---------------------------------------------------------------- loss
def test_loss_shape_finite_grads():
    m = _model()
    loss = m.loss(_batch([3, 7, 0, 12]))
    assert loss.shape == (4,) and torch.isfinite(loss).all()
    loss.mean().backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_trainer_reduction_reproduces_the_batch_mean():
    """The trainer divides ``loss.sum()`` by the batch's event count; that equals the mean over sequences."""
    m = _model()
    batch = _batch([3, 15, 6, 9])
    torch.manual_seed(1)
    got = m.loss(batch)
    torch.manual_seed(1)
    ref = m._loss_terms(m._points(batch), None)
    assert torch.allclose(got.sum() / batch.real_counts.sum(), ref.mean(), rtol=1e-5)


def test_trainer_reduction_of_empty_sequences_is_the_mean_over_sequences():
    """A batch of only empty sequences: the trainer divides by ``max(count, 1)`` and still gets the mean."""
    m = _model()
    batch = _batch([0, 0])
    torch.manual_seed(1)
    got = m.loss(batch)
    torch.manual_seed(1)
    ref = m._loss_terms(m._points(batch), None)
    assert torch.allclose(got.sum() / batch.real_counts.sum().clamp_min(1), ref.mean(), rtol=1e-5)


def test_trainer_reduction_in_forecast_mode_is_the_mean_over_valid_rows():
    m = _model(forecast_window=2.0)
    batch = _batch([40, 40, 2, 40])
    torch.manual_seed(1)
    got = m.loss(batch)
    torch.manual_seed(1)
    history, future, _, valid = m._windows(m._points(batch))
    ref = m._loss_terms(future, m._history_embedding(history))
    assert torch.allclose(got.sum() / batch.real_counts.sum(), ref.sum() / valid.sum(), rtol=1e-5)


def test_likelihood_is_unavailable():
    with pytest.raises(NotImplementedError):
        _model().likelihood(_batch([3]))


def test_marked_rejected():
    with pytest.raises(ValueError):
        AddThin(max_time=T, n_max=5, num_event_types=3)


def test_intensity_log_likelihood_closed_form():
    """One component, K known: log-lik = sum log(K N(u)) - K (Phi(1) - Phi(0))."""
    m = _model(mix_components=1)
    inten = m.mixture
    emb, dif = torch.zeros(1, 2, 32), torch.zeros(1, 32)
    x_n_mask = torch.tensor([[True, False]])
    w, mu, sigma, K = inten.parameters_for(emb, dif, x_n_mask)
    u, mask = torch.tensor([[0.2, 0.7, 0.0]]), torch.tensor([[True, True, False]])
    got = inten.log_likelihood(u, mask, emb, dif, x_n_mask)
    normal = torch.distributions.Normal(mu[0, 0], sigma[0, 0])
    want = (torch.log(K[0]) + normal.log_prob(u[0, :2])).sum() - K[0] * (normal.cdf(torch.tensor(1.0)) - normal.cdf(torch.tensor(0.0)))
    assert torch.allclose(got[0], want, atol=1e-5)


def test_forecast_loss_drops_short_windows():
    m = _model(forecast_window=2.0)
    torch.manual_seed(0)
    loss = m.loss(_batch([40, 40, 2]))
    assert loss.shape == (3,) and loss[2] == 0 and torch.isfinite(loss).all()


def test_forecast_of_no_histories_is_empty():
    assert _model(forecast_window=2.0).forecast([], []) == []


def test_generate_of_no_samples_is_empty():
    assert _model().generate(0) == []


def test_seeded_sampling_leaves_the_cuda_rng_alone(monkeypatch):
    m = _model()
    calls = []
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: calls.append(seed))
    m.generate(2, rng=3)
    assert calls == []


# ---------------------------------------------------------------- sampling
def test_generate_support_and_shapes():
    m = _model().eval()
    m.mixture.rejection_multiple = 2
    samples = m.generate(8, batch_size=3, rng=0)
    assert len(samples) == 8
    for s in samples:
        assert s.dim() == 1 and (s >= 0).all() and (s <= T).all()
        assert torch.all(s[1:] >= s[:-1])
    m.mixture.rejection_multiple = 2  # persistent sampler state shapes the draws, as in the reference
    again = m.generate(8, batch_size=3, rng=0)
    assert all(torch.equal(a, b) for a, b in zip(samples, again))


def test_sample_api_unconditional():
    events, times, dists = _model().eval().sample(rng=1)
    assert isinstance(events, MVEventData)
    assert len(times) == len(dists) == events.time_points.numel()


def test_forecast_inside_window():
    m = _model(forecast_window=2.0).eval()
    hist = [torch.tensor([0.5, 1.0, 2.0, 3.0, 3.5, 4.0]), torch.tensor([1.0, 2.0])]
    starts = torch.tensor([4.5, 6.0])
    out = m.forecast(hist, starts, rng=0)
    assert len(out) == 2
    for s, o in zip(starts, out):
        assert (o >= s - 1e-5).all() and (o <= s + 2.0 + 1e-5).all()
    events, times, _ = m.sample(MVEventData(hist[0], torch.zeros(6, dtype=torch.long)), start=4.5, rng=0)
    assert events.time_points.numel() == 6 + len(times)


def test_unconditional_requires_no_window():
    with pytest.raises(RuntimeError):
        _model(forecast_window=2.0).generate(2)


# ---------------------------------------------------------------- overfit sanity
def test_overfit_count_distribution():
    """A few hundred CPU steps on a fixed-count dataset: samples recover the count and location."""
    torch.manual_seed(0)
    m = AddThin(max_time=T, n_max=6, steps=10, hidden_dims=16, mix_components=4)
    data = BatchedMVEventData(
        [torch.tensor([1.0, 1.5, 2.0, 7.0, 7.5, 8.0]) + 0.1 * torch.randn(6) for _ in range(32)],
        [torch.zeros(6, dtype=torch.long) for _ in range(32)],
    )
    opt = torch.optim.Adam(m.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(300):
        opt.zero_grad()
        m.loss(data).mean().backward()
        torch.nn.utils.clip_grad_value_(m.parameters(), 2.0)
        opt.step()
    samples = m.eval().generate(100, rng=0)
    counts = torch.tensor([len(s) for s in samples], dtype=torch.float)
    assert abs(counts.mean().item() - 6) < 1.5
    times = torch.cat(samples)
    in_bumps = ((times > 0.5) & (times < 2.5)) | ((times > 6.5) & (times < 8.5))
    assert in_bumps.float().mean() > 0.7


# ---------------------------------------------------------------- benchmark data smoke test
@pytest.mark.parametrize("forecast", [None, 4.0])
def test_loss_on_benchmark_data(forecast):
    path = get_data_root() / "unmarked/taxi/addthin/train.pt"
    if not path.exists():
        pytest.skip("unmarked benchmark data not prepared")
    seqs = torch.load(path, weights_only=False)[:16]
    torch.manual_seed(0)
    m = AddThin(max_time=24.0, n_max=140, forecast_window=forecast)
    loss = m.loss(BatchedMVEventData(mv_events=seqs))
    assert loss.shape == (16,) and torch.isfinite(loss).all() and (loss != 0).any()

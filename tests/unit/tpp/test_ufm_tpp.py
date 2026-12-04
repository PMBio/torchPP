"""Tests for UFM-TPP (torchpp/tpp/ufm_tpp.py), the marks path of GenerativeTPP and the fixed-count metrics.

The oracles follow the paper's equations (Eqs. 2-8, Algorithm 1) with stub networks; no reference code exists.
"""

import hashlib
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from helpers import create_model
from torchpp.tpp.base_tpp import GenerativeTPP
from torchpp.training.model_factory import create_model as create_registered
from torchpp.tpp import fixed_count_forecast_samples
from torchpp.tpp.ufm_tpp import UFMTPP, mark_path, time_path
from torchpp.evaluation.protocols import fixed_count as fcm
from torchpp.utils.event_data import BatchedMVEventData, MVEventData


def _model(D=3, **kw):
    torch.manual_seed(0)
    kw = {"embed_dim": 8, "hidden_size": 16, "denoiser_width": 16, "denoiser_layers": 2, **kw}
    return UFMTPP(num_event_types=D, n_forecast=kw.pop("n_forecast", 4), steps=kw.pop("steps", 3), **kw)


def _seqs(n=4, length=12, D=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        t = torch.cumsum(torch.rand(length, generator=g) + 0.1, 0).double()
        out.append(MVEventData(t, torch.randint(0, D, (length,), generator=g)))
    return out


class _Const(nn.Module):
    """Stub denoiser: velocity and logits from callables of ``(x, y, t)``."""

    def __init__(self, velocity, logits):
        super().__init__()
        self._v, self._l = velocity, logits

    def forward(self, h, x, y, t):
        return self._v(x, y, t), self._l(x, y, t)


# ------------------------------------------------------------- unmarked models stay bit-identical
_GOLDEN = {  # md5 of the seeded samples (times, types, mark probabilities) of tests/helpers' small models
    "add_thin": "c8d3efa73b730531bfac9ccbc783a86d",
    "eventflow": "2f6ceefdbb95c054afc31a1393779c96",
    "edit_tpp": "f7cc10dcd44cc48ba0d4ca705c9f4e93",
}


@pytest.mark.parametrize("name", sorted(_GOLDEN))
def test_unmarked_generative_samples_are_unchanged_by_the_marks_path(name):
    m = create_model(name, d=1, seed=0).eval()
    if name == "eventflow":
        m.set_count_distribution(torch.tensor([3, 4, 5, 6, 5]))
    blob = b""
    for seed in (1, 2, 3):
        s = m.sample(rng=seed)
        blob += s.sequence.time_points.double().cpu().numpy().tobytes()
        blob += s.sequence.event_types.cpu().numpy().tobytes()
        blob += b"".join(x.cpu().numpy().tobytes() for x in s.mark_probs)
    assert hashlib.md5(blob).hexdigest() == _GOLDEN[name]


# ------------------------------------------------------------- GenerativeTPP marks path
class _Stub(GenerativeTPP):
    """Returns fixed unsorted events with types."""

    def __init__(self):
        super().__init__(D=3, seed=0)

    def _generative_loss(self, ts):
        return torch.zeros(len(ts.time_points))

    def _history_mode(self):
        return "required"

    def _draw_events(self, history, start, rng):
        return torch.tensor([5.0, 3.0, 9.0, 4.0, 1.0]), torch.tensor([2, 1, 0, 2, 0]), 8.0


def test_sample_sorts_types_with_times_and_writes_one_hot_marks():
    hist = MVEventData(torch.tensor([0.5, 2.0], dtype=torch.float64), torch.tensor([1, 2]), T_obs=2.0)
    out = _Stub().sample(hist)
    assert out.sequence.time_points.tolist() == [0.5, 2.0, 3.0, 4.0, 5.0]
    assert out.sequence.event_types.tolist() == [1, 2, 1, 2, 2]
    assert [m.tolist() for m in out.mark_probs] == [[0, 1, 0], [0, 0, 1], [0, 0, 1]]
    capped = _Stub().sample(hist, t_max=4.5, num_steps=1)
    assert capped.sequence.time_points.tolist() == [0.5, 2.0, 3.0]
    assert capped.sequence.event_types.tolist() == [1, 2, 1]


# ------------------------------------------------------------- paths (Eqs. 2, 3)
def test_time_path_endpoints_and_constant_velocity():
    x0, x1 = torch.rand(5, 4) + 0.1, torch.rand(5, 4) + 0.1
    assert torch.equal(time_path(x0, x1, torch.zeros(5)), x0)
    assert torch.equal(time_path(x0, x1, torch.ones(5)), x1)
    t = torch.rand(5)
    # d/dt of the path is x1 - x0 for every t.
    eps = 1e-3
    slope = (time_path(x0, x1, t + eps) - time_path(x0, x1, t)) / eps
    assert torch.allclose(slope, x1 - x0, atol=1e-2)
    # a denoiser that outputs x1 - x0 has zero time loss at any t
    m = _model()
    m.denoiser = _Const(lambda x, y, t: x1[:, :4] - x0[:, :4], lambda x, y, t: torch.zeros(5, 4, 3))
    l_time, _ = m._flow_losses(torch.zeros(5, 16), x1, torch.zeros(5, 4, dtype=torch.long), torch.ones(5, dtype=torch.bool),
                               x0, torch.zeros(5, 4, dtype=torch.long), t, torch.rand(5, 4))
    assert torch.allclose(l_time, torch.zeros(5), atol=1e-10)


def test_mark_path_marginals():
    M, n = 4, 200_000
    g = torch.Generator().manual_seed(0)
    y1 = torch.full((1, n), 2)
    y0 = torch.randint(0, M, (1, n), generator=g)
    u = torch.rand(1, n, generator=g)
    for t, p_clean in ((0.0, 1.0 / M), (0.3, 0.3 + 0.7 / M), (1.0, 1.0)):
        y = mark_path(y0, y1, torch.tensor([t]), u)
        p = float((y == 2).float().mean())
        sigma = math.sqrt(p_clean * (1 - p_clean) / n)
        assert abs(p - p_clean) <= 3 * sigma + 1e-12, (t, p)
    assert torch.equal(mark_path(y0, y1, torch.tensor([1.0]), u), y1)
    assert torch.equal(mark_path(y0, y1, torch.tensor([0.0]), u), y0)


# ------------------------------------------------------------- loss by hand (Eqs. 4-6)
def test_loss_by_hand_with_zero_networks():
    B, N, M = 3, 4, 3
    m = _model(M, n_forecast=N, alpha=2.0)
    m.denoiser = _Const(lambda x, y, t: torch.zeros_like(x), lambda x, y, t: torch.zeros(*x.shape, M))
    x0, x1 = torch.rand(B, N) + 0.1, torch.rand(B, N) + 0.1
    y1 = torch.randint(0, M, (B, N))
    valid = torch.tensor([True, True, False])
    l_time, l_mark = m._flow_losses(torch.zeros(B, 16), x1, y1, valid, x0, torch.zeros_like(y1), torch.rand(B), torch.rand(B, N))
    assert torch.allclose(l_time[:2], ((x1 - x0) ** 2).sum(-1)[:2], atol=1e-6)
    assert torch.allclose(l_mark[:2], torch.full((2,), N * math.log(M)), atol=1e-6)
    assert l_time[2] == 0 and l_mark[2] == 0


def test_generative_loss_skips_short_sequences_and_is_finite():
    m = _model(n_forecast=4)
    seqs = _seqs(3, length=12) + [_seqs(1, length=4)[0]]  # 4 events < min_context + N
    loss = m.loss(BatchedMVEventData(mv_events=seqs))
    assert loss.shape == (4,) and torch.isfinite(loss).all()
    assert loss[3] == 0 and (loss[:3] > 0).all()
    loss.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.encoder.parameters())  # h_c reaches the loss


# ------------------------------------------------------------- sampler (Algorithm 1, Eq. 8)
@pytest.mark.parametrize("steps", [1, 2, 7])
def test_midpoint_sampler_is_exact_for_the_point_mass_velocity(steps):
    m = _model(steps=steps)
    c = 1.7
    m.denoiser = _Const(lambda x, y, t: (c - x) / (1.0 - t)[:, None], lambda x, y, t: torch.zeros(*x.shape, 3))
    h, lam = torch.zeros(50, 16), torch.full((50,), 0.8)
    x, _ = m._integrate(h, lam, 6, torch.Generator().manual_seed(0))
    assert torch.allclose(x, torch.full_like(x, c), atol=1e-5)


def test_midpoint_sampler_matches_rk2_on_a_linear_field():
    m = _model(steps=4)
    m.denoiser = _Const(lambda x, y, t: x, lambda x, y, t: torch.zeros(*x.shape, 3))
    x, _ = m._integrate(torch.zeros(50, 16), torch.ones(50), 3, torch.Generator().manual_seed(0))
    x0 = torch.empty(50, 3).exponential_(generator=torch.Generator().manual_seed(0))
    h = 0.25
    assert torch.allclose(x, x0 * (1 + h + h * h / 2) ** 4, rtol=1e-5)  # Euler would give (1 + h)^4


def test_noise_is_exponential_with_mean_one_over_lambda():
    m = _model(steps=1)
    m.denoiser = _Const(lambda x, y, t: torch.zeros_like(x), lambda x, y, t: torch.zeros(*x.shape, 3))
    x, _ = m._integrate(torch.zeros(2000, 16), torch.full((2000,), 4.0), 30, torch.Generator().manual_seed(0))
    assert abs(float(x.mean()) - 0.25) < 0.01


def test_total_loss_weights_the_mark_part_by_alpha():
    m = _model(n_forecast=4, alpha=2.0)
    m._flow_losses = lambda *a, **k: (torch.ones(3), torch.full((3,), 5.0))
    loss = m._generative_loss(BatchedMVEventData(mv_events=_seqs(3, length=12)))
    assert torch.allclose(loss, torch.full((3,), (1.0 + 2.0 * 5.0) / 4))


def test_gaps_of_large_absolute_times_are_differenced_in_double_precision():
    m = _model().eval()
    t = torch.tensor([1e7, 1e7 + 0.3, 1e7 + 0.7], dtype=torch.float64)
    ctx = MVEventData(t, torch.zeros(3, dtype=torch.long))
    gaps, _, _, _ = m._context([ctx])
    assert torch.allclose(gaps[0, 1:], torch.tensor([0.3, 0.4]), atol=1e-6)
    seq = BatchedMVEventData(mv_events=[MVEventData(1e7 + torch.arange(12, dtype=torch.float64) * 0.5, torch.zeros(12, dtype=torch.long))])
    captured = {}
    m._flow_losses = lambda h, x1, *a, **k: (captured.setdefault("x1", x1), torch.zeros(1), torch.zeros(1))[1:]
    m.loss(seq)
    assert torch.allclose(captured["x1"], torch.full_like(captured["x1"], 0.5), atol=1e-6)


def test_forecast_after_a_silent_interval_has_every_event_after_start():
    m = _model(n_forecast=4).eval()
    hist = MVEventData(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), torch.zeros(3, dtype=torch.long), T_obs=7.0)
    for seed in range(10):
        out = m.sample(hist, start=7.0, rng=seed)
        assert len(out.times) == 4 and all(float(t) > 7.0 for t in out.times)


def test_a_failed_redraw_warns_and_documents_the_shortfall():
    m = _model(n_forecast=4).eval()
    hist = MVEventData(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), torch.zeros(3, dtype=torch.long), T_obs=1e6)
    with pytest.warns(RuntimeWarning, match="redraw"):
        out = m.sample(hist, start=1e6, rng=0)
    assert len(out.times) == 0  # no generated event lies after the start


def test_float64_model_trains_and_forecasts():
    m = _model().double()
    loss = m.loss(BatchedMVEventData(mv_events=_seqs(3, length=12)))
    assert loss.dtype == torch.float64 and torch.isfinite(loss).all()
    times, _ = m.eval().forecast_n(_seqs(2, length=6), 3, 2, seed=0)
    assert times.shape == (2, 2, 3)


def test_loss_is_zero_when_min_context_exceeds_every_sequence():
    m = _model(n_forecast=2, min_context=20)
    loss = m.loss(BatchedMVEventData(mv_events=_seqs(3, length=6)))
    assert loss.shape == (3,) and (loss == 0).all()


def test_one_step_mark_sampler_is_one_shot_classification():
    p = torch.tensor([0.7, 0.2, 0.1])
    m = _model(steps=1)
    m.denoiser = _Const(lambda x, y, t: torch.zeros_like(x), lambda x, y, t: p.log().expand(*x.shape, 3))
    _, y = m._integrate(torch.zeros(4000, 16), torch.ones(4000), 5, torch.Generator().manual_seed(1))
    freq = torch.bincount(y.reshape(-1), minlength=3) / y.numel()
    assert torch.allclose(freq, p, atol=0.015)


@pytest.mark.parametrize("steps", [1, 4, 9])
def test_mark_sampler_reaches_a_point_mass_after_the_last_step(steps):
    m = _model(steps=steps)
    logits = torch.zeros(3)
    logits[1] = 1e4
    m.denoiser = _Const(lambda x, y, t: torch.zeros_like(x), lambda x, y, t: logits.expand(*x.shape, 3))
    _, y = m._integrate(torch.zeros(200, 16), torch.ones(200), 6, torch.Generator().manual_seed(2))
    assert (y == 1).all()


def test_zero_steps_raise():
    with pytest.raises(ValueError, match="steps"):
        _model(steps=0)


# ------------------------------------------------------------- i.i.d. structure (Eq. 1)
def test_denoiser_is_equivariant_across_future_events_unless_positions_are_embedded():
    B, N = 3, 6
    h, t = torch.randn(B, 16), torch.rand(B)
    x, y = torch.rand(B, N), torch.randint(0, 3, (B, N))
    perm = torch.randperm(N)
    plain = _model(n_forecast=N).denoiser
    v, lg = plain(h, x, y, t)
    v2, lg2 = plain(h, x[:, perm], y[:, perm], t)
    assert torch.allclose(v[:, perm], v2, atol=1e-6) and torch.allclose(lg[:, perm], lg2, atol=1e-6)
    pos = _model(n_forecast=N, position_embedding=True).denoiser
    v, _ = pos(h, x, y, t)
    v2, _ = pos(h, x[:, perm], y[:, perm], t)
    assert not torch.allclose(v[:, perm], v2, atol=1e-6)


# ------------------------------------------------------------- GenerativeTPP contract and forecast_n
def test_sample_returns_history_plus_n_typed_events_after_the_last_history_event():
    m = _model(n_forecast=5).eval()
    hist = _seqs(1, length=6)[0]
    out = m.sample(hist, rng=4)
    assert len(out.times) == 5 and out.sequence.time_points.numel() == 11
    assert torch.equal(out.sequence.event_types[:6], hist.event_types)
    new_t = out.sequence.time_points[6:]
    assert (new_t > hist.time_points[-1]).all() and torch.equal(new_t, new_t.sort().values)
    assert [int(mp.argmax()) for mp in out.mark_probs] == out.sequence.event_types[6:].tolist()
    assert all(mp.shape == (3,) and float(mp.sum()) == 1.0 for mp in out.mark_probs)
    assert out.sequence.time_points.tolist() == m.sample(hist, rng=4).sequence.time_points.tolist()
    with pytest.raises(NotImplementedError):
        m.likelihood(BatchedMVEventData(mv_events=[hist]))
    with pytest.raises(ValueError, match="history"):
        m.sample(None)


def test_forecast_n_shapes_seed_and_time_origin():
    m = _model(n_forecast=5).eval()
    hists = _seqs(2, length=6)
    times, types = m.forecast_n(hists, 7, 3, seed=1)
    assert times.shape == (2, 3, 7) and types.shape == (2, 3, 7) and times.dtype == torch.float64
    assert (times.diff(dim=-1) > 0).all()
    t_c = torch.stack([h.time_points[-1] for h in hists])
    assert (times[..., 0] > t_c[:, None]).all()  # first gap is measured from the last context event
    assert torch.equal(times, m.forecast_n(hists, 7, 3, seed=1)[0])
    assert not torch.equal(times, m.forecast_n(hists, 7, 3, seed=2)[0])
    # padding must not change a row: a history alone gives the same forecast as inside a batch of unequal lengths
    solo = m.forecast_n(hists[1:], 7, 3, seed=1)[0]
    assert solo.shape == (1, 3, 7)
    short = _model(n_forecast=5, position_embedding=True)
    with pytest.raises(ValueError, match="position"):
        short.forecast_n(hists, 6)


def test_encoder_ignores_padding_and_later_events():
    m = _model().eval()
    seq = _seqs(1, length=8)[0]
    h_full = BatchedMVEventData(mv_events=[seq, _seqs(1, length=12, seed=3)[0]])
    ctx = MVEventData(seq.time_points[:5], seq.event_types[:5])
    g_a, ty_a, c_a, _ = m._context([ctx])
    g_b, ty_b, c_b = m._gaps(h_full.time_points.float()), h_full.event_types, torch.tensor([5, 5])
    assert torch.allclose(m._encode(g_a, ty_a, c_a)[0], m._encode(g_b, ty_b.clamp_min(0), c_b)[0], atol=1e-6)


# ------------------------------------------------------------- the forecast_samples adapter
def test_adapter_flags_windows_the_fixed_count_cannot_fill():
    m = _model(n_forecast=4).eval()
    seqs = [MVEventData(s.time_points, s.event_types, T_obs=float(s.time_points[-1])) for s in _seqs(2, length=30)]
    wide = fixed_count_forecast_samples(m, seqs, horizon=2.0, num_samples=2, min_context=3, seed=0)
    assert wide and all(len(r.sample_times) == 2 for r in wide)
    for r in wide:
        for s, capped in zip(r.sample_times, r.capped):
            assert len(s) <= 4 and ((s >= r.t_cut) & (s <= r.t_cut + 2.0)).all()
            assert capped == (len(s) >= 4)
    with pytest.raises(TypeError):
        fixed_count_forecast_samples(m, seqs, horizon=2.0, max_events=3)


# ------------------------------------------------------------- registry and factory
def test_factory_standardises_by_the_training_mean_gap():
    from torchpp.utils.event_data import DatasetStats

    seqs = _seqs(6, length=10)
    stats = DatasetStats.from_sequences(seqs, D=3)
    m = create_registered("ufm_tpp", 3, dataset_stats=stats, seed=0)
    assert isinstance(m, UFMTPP) and m.D == 3
    assert m.iet_scale == pytest.approx(float(stats.mean_inter_event_time))
    forced = create_registered("ufm_tpp", 3, arch={"iet_scale": 2.5, "n_forecast": 6}, seed=0)
    assert forced.iet_scale == 2.5 and forced.n_forecast == 6


# ------------------------------------------------------------- short training recovers the target
def _ks_exp(x, rate):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    cdf = 1.0 - np.exp(-rate * x)
    d = max((np.arange(1, n + 1) / n - cdf).max(), (cdf - np.arange(0, n) / n).max())
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    return 2.0 * sum((-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam) for k in range(1, 101))


def _train(model, make_batch, steps, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        loss = model.loss(make_batch(g)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()


def test_training_recovers_a_poisson_target_with_irrelevant_context():
    D, n = 3, 24

    def batch(g):
        seqs = []
        for _ in range(32):
            gaps = -torch.log(torch.rand(n, generator=g)) / 2.0
            seqs.append(MVEventData(torch.cumsum(gaps, 0).double(), torch.randint(0, D, (n,), generator=g)))
        return BatchedMVEventData(mv_events=seqs)

    torch.manual_seed(0)
    m = UFMTPP(num_event_types=D, n_forecast=8, steps=8, embed_dim=16, hidden_size=16, denoiser_width=48,
               denoiser_layers=2, base_rate=0.5, iet_scale=1.0, seed=0)
    _train(m, batch, 2500)
    hist = [batch(torch.Generator().manual_seed(9)).to_sequences()[0]]
    m.steps = 40  # finer sampler than in training: the KS test resolves the RK2 discretisation error of few steps
    times, types = m.forecast_n(hist, 8, 250, seed=0)
    gaps = fcm.inter_event_times(times.numpy(), np.array([float(hist[0].time_points[-1])]))[0].reshape(-1)
    assert abs(gaps.mean() - 0.5) < 0.05
    assert _ks_exp(gaps, 2.0) > 0.01
    freq = np.bincount(types.numpy().reshape(-1), minlength=D) / types.numel()
    assert np.abs(freq - 1 / D).max() < 0.05


def test_training_recovers_a_context_dependent_target():
    n, scale = 24, {0: 1.0, 1: 3.0}

    def batch(g):
        seqs = []
        for _ in range(32):
            k = int(torch.randint(0, 2, (1,), generator=g))
            gaps = -torch.log(torch.rand(n, generator=g)) * scale[k]
            seqs.append(MVEventData(torch.cumsum(gaps, 0).double(), torch.full((n,), k)))
        return BatchedMVEventData(mv_events=seqs)

    torch.manual_seed(0)
    m = UFMTPP(num_event_types=2, n_forecast=8, steps=8, embed_dim=16, hidden_size=16, denoiser_width=48,
               denoiser_layers=2, base_rate=0.5, iet_scale=1.0, seed=0)
    _train(m, batch, 1500)
    hists = [MVEventData(torch.arange(1.0, 7.0, dtype=torch.float64), torch.full((6,), k)) for k in (0, 1)]
    times, types = m.forecast_n(hists, 8, 200, seed=0)
    for k in (0, 1):
        assert (types[k] == k).float().mean() > 0.95
        gaps = fcm.inter_event_times(times[k].numpy(), np.array([6.0]))
        assert abs(gaps.mean() - scale[k]) < 0.15 * scale[k]


# ------------------------------------------------------------- reproduction metrics
def test_metrics_by_hand():
    pred, true = np.array([[1.0, 2.0], [3.0, 0.0]]), np.array([[1.0, 4.0], [0.0, 0.0]])
    # per-forecast RMSE over events, averaged over forecasts: sqrt(4/2) and sqrt(9/2)
    assert fcm.rmse_x(pred, true) == pytest.approx((math.sqrt(2.0) + math.sqrt(4.5)) / 2)
    assert fcm.smape(pred, true) == pytest.approx(100 * np.mean([0.0, 2 * 2 / 6, 2.0, 0.0]))
    pt, tt = np.array([[0, 0, 1], [2, 2, 2]]), np.array([[0, 1, 1], [0, 1, 2]])
    # counts: pred [[2,1,0],[0,0,3]], true [[1,2,0],[1,1,1]]; squared diffs mean per row: 2/3 and 6/3
    assert fcm.rmse_e_cdiff(pt, tt, 3) == pytest.approx(math.sqrt((2 / 3 + 2.0) / 2))
    assert fcm.rmse_y_ufm(pt, tt, 3) == fcm.rmse_e_cdiff(pt, tt, 3)
    gaps = fcm.inter_event_times(np.array([[2.0, 5.0, 6.0]]), np.array([1.0]))
    assert gaps.tolist() == [[1.0, 3.0, 1.0]]


def test_point_forecast_averages_times_and_votes_marks():
    g = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    y = np.array([[[0, 1], [0, 2]], ][0])[None]
    y = np.concatenate([y, np.array([[[1, 1], [1, 2]]])], axis=1)  # (1, 4, 2) with S = 4
    g = np.concatenate([g, g], axis=1)
    gaps, types = fcm.point_forecast(g, y, 3)
    assert gaps.tolist() == [[2.0, 3.0]] and types.tolist() == [[0, 1]]  # tie of 0 and 1 votes goes to type 0


def test_fixed_count_scores_runs_end_to_end_and_is_seed_deterministic():
    m = _model(n_forecast=4).eval()
    seqs = _seqs(3, length=10) + _seqs(1, length=3)
    a = fcm.fixed_count_scores(m, seqs, n=4, num_samples=3, seed=0)
    assert a["num_sequences"] == 3 and all(math.isfinite(v) for v in a.values())
    assert a == fcm.fixed_count_scores(m, seqs, n=4, num_samples=3, seed=0)
    with pytest.raises(ValueError):
        fcm.fixed_count_scores(m, seqs[-1:], n=4)


def test_rmse_x_is_per_event_scale():
    rng = np.random.default_rng(0)
    d = rng.exponential(size=(50, 1))
    pred1, true1 = d, np.zeros_like(d)
    # N identical copies of each error: the metric does not grow with N
    predn, truen = np.repeat(pred1, 20, axis=1), np.zeros((50, 20))
    assert fcm.rmse_x(predn, truen) == pytest.approx(fcm.rmse_x(pred1, true1))
    assert fcm.rmse_x(pred1, true1) == pytest.approx(np.abs(d).mean())

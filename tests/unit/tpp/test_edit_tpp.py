import numpy as np
import pytest
import torch

from torchpp.tpp.edit_tpp import (EPS, EditTPP, _interp_bins, _rm_blanks, _rm_blanks_idx, align_batch,
                                  align_delta)
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

T = 10.0
e = EPS


def _model(**kw):
    torch.manual_seed(0)
    kw = {"hidden_size": 16, "num_heads": 2, "n_ins_bins": 8, "n_sub_bins": 8, "num_steps": 20, **kw}
    return EditTPP(T=T, max_len=40, **kw)


def _tame(model):
    """Moderate rates for an untrained net so sampled sequences stay small."""
    with torch.no_grad():
        last = model.net.head[-1]
        last.weight.mul_(0.05)
        last.bias[:3] = torch.atanh(torch.log(torch.tensor(0.6)) / 32)
    model.ema_net.load_state_dict(model.net.state_dict())
    return model.eval()


def _batch(lens=(12, 0, 30, 1), seed=0):
    g = torch.Generator().manual_seed(seed)
    times = [torch.sort(torch.rand(n, generator=g, dtype=torch.float64) * T).values for n in lens]
    return BatchedMVEventData(time_points=times, event_types=[torch.zeros(n, dtype=torch.long) for n in lens])


def _seqs(x, lens):
    return [s.tolist() for s in torch.split(x, lens)]


# ------------------------------------------------------------------------------------- loss
def test_loss_shape_finite_and_reaches_every_parameter():
    model = _model()
    loss = model.loss(_batch())
    assert loss.shape == (4,) and torch.isfinite(loss).all()
    loss.sum().backward()
    for name, p in model.net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    assert all(p.grad is None for p in model.ema_net.parameters())


def test_per_sequence_mean_scales_by_mean_length():
    ts = _batch()
    raw = _model(per_sequence_mean=False).eval()
    scaled = _model(per_sequence_mean=True).eval()
    with torch.no_grad():
        n = ts.real_counts.sum().item() / 4
        assert torch.allclose(scaled.loss(ts), raw.loss(ts) * n)


def test_eval_loss_is_deterministic_and_training_updates_ema():
    model = _model()
    ts = _batch()
    model.eval()
    with torch.no_grad():
        assert torch.equal(model.loss(ts), model.loss(ts))
    model.train()
    model.loss(ts)
    assert int(model.ema_step) == 1


def test_identical_noise_and_data_give_only_the_rate_penalty():
    model = _model()
    z = torch.tensor([[0.0, 1.0, 4.0, e, T]])
    loss = model.bregman_loss(z, z.clone(), torch.Generator().manual_seed(0))
    x, lens = _rm_blanks(z)
    s = torch.rand((), generator=torch.Generator().manual_seed(0)).reshape(1)  # B=1: s is the offset
    l_ins, l_del, l_sub, *_ = model.net(x, lens, s)
    penalty = l_ins[:-1].exp().sum() + (l_del[1:-1].exp() + l_sub[1:-1].exp()).sum()
    assert torch.allclose(loss, penalty.reshape(1), rtol=1e-5)


def test_rejects_marks_and_out_of_window_times():
    with pytest.raises(ValueError):
        EditTPP(T=T, max_len=10, num_event_types=3)
    ts = BatchedMVEventData(time_points=[torch.tensor([1.0, 12.0])], event_types=[torch.zeros(2, dtype=torch.long)])
    with pytest.raises(ValueError):
        _model().loss(ts)


# -------------------------------------------------------------------------------- alignment
# Cases from the reference tests (martenlienen/editpp tests/test_editflows.py).
@pytest.mark.parametrize(
    "x,y,delta,zx,zy",
    [
        ([0, 2], [5, 6, 7], 1.0, [0, 2, e, e, e], [e, e, 5, 6, 7]),
        ([0, 2], [1, 2, 4], 0.5, [0, e, 2, e], [e, 1, 2, 4]),
        ([0, 10], [11, 12], 20, [0, 10, e], [e, 11, 12]),
        ([19, 22], [20, 29, 49], 5.0, [19, 22, e, e], [20, e, 29, 49]),
        ([], [2, 5, 7, 8], 50.0, [e, e, e, e], [2, 5, 7, 8]),
    ],
)
def test_alignment_reference_cases(x, y, delta, zx, zy):
    a, b = align_delta(np.array(x), np.array(y), delta)
    assert a.tolist() == zx and b.tolist() == zy


def test_alignment_invariants_on_random_sequences():
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = np.sort(rng.uniform(0, T, rng.integers(0, 15))).astype(np.float32)
        y = np.sort(rng.uniform(0, T, rng.integers(0, 15))).astype(np.float32)
        delta = float(rng.choice([0.05, 0.5, 3.0]))
        zx, zy = align_delta(x, y, delta)
        assert np.array_equal(zx[zx != e], x) and np.array_equal(zy[zy != e], y)
        assert not ((zx == e) & (zy == e)).any()
        both = (zx != e) & (zy != e)
        assert (np.abs(zx[both] - zy[both]) < delta).all()
        # Jointly sorted: every mixture of the two aligned sequences is increasing.
        hi = np.where(zx == e, zy, np.where(zy == e, zx, np.maximum(zx, zy)))
        lo = np.where(zx == e, zy, np.where(zy == e, zx, np.minimum(zx, zy)))
        assert (hi[:-1] < lo[1:]).all()


def test_align_batch_wraps_after_padding():
    z0, z1 = align_batch([torch.tensor([1.0]), torch.tensor([])], [torch.tensor([1.05, 5.0]), torch.tensor([3.0])],
                         delta=0.1, T=T)
    assert z0.tolist() == [[0, 1.0, e, T], [0, e, e, T]]
    assert torch.allclose(z1[0, 1:3], torch.tensor([1.05, 5.0])) and z1[1].tolist() == [0, 3.0, e, T]


def test_rm_blanks_idx_points_to_previous_token():
    z = torch.tensor([[8, 2, e, e, 3, 8, e], [4, 5, 6, e, e, e, e]])
    assert _rm_blanks_idx(z).tolist() == [[0, 1, 1, 1, 2, 3, 3], [4, 5, 6, 6, 6, 6, 6]]
    z = torch.tensor([[e, 8, 2, 8, e], [e, e, 1, 2, 1]])
    assert _rm_blanks_idx(z).tolist() == [[-1, 0, 1, 2, 2], [-1, -1, 3, 4, 5]]


def test_insertion_bins_are_relative_to_current_neighbours():
    zt = torch.tensor([[0.0, e, 4.0, e, e, T]])
    z1 = torch.tensor([[0.0, 1.0, 4.0, 4.5, e, T]])
    bins, gap = _interp_bins(zt, z1, 4)
    assert gap.tolist() == [[False, True, False, True, True, False]]
    assert bins[0, 1] == 1 and bins[0, 3] == 0


# ------------------------------------------------------------------------------ edit operations
def _apply(model, seqs, ins=(), dels=(), subs=(), nb_ins=1, nb_sub=1, protect=None):
    x = torch.tensor([v for s in seqs for v in s], dtype=torch.float32)
    lens = torch.tensor([len(s) for s in seqs])
    n = len(x)
    op_ins, op_del, op_sub = (torch.zeros(n, dtype=torch.bool) for _ in range(3))
    tok_ins, tok_sub = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
    for i, v in ins:
        op_ins[i], tok_ins[i] = True, v
    for i in dels:
        op_del[i] = True
    for i, v in subs:
        op_sub[i], tok_sub[i] = True, v
    y, ylens, counts = model.apply_edits(x, lens, op_ins, op_del, op_sub, tok_ins, tok_sub, nb_ins, nb_sub,
                                         torch.Generator().manual_seed(0), protect)
    return _seqs(y, ylens.tolist()), counts


def test_insertions_land_in_their_bin_and_never_after_T():
    out, counts = _apply(_model(), [[0, 2, 4, T], [0, T]], ins=[(1, 1), (3, 0), (4, 0), (5, 0)], nb_ins=2)
    assert counts[0] == 2
    assert len(out[0]) == 5 and 3 <= out[0][2] < 4
    assert len(out[1]) == 3 and 0 <= out[1][1] < T / 2


def test_boundaries_cannot_be_deleted_or_substituted():
    seqs = [[0, 2, T], [0, 3, 4, T]]
    out, counts = _apply(_model(), seqs, dels=[0, 2, 4], subs=[(3, 0), (6, 1)], nb_sub=2)
    assert out[0] == seqs[0] and counts == (0, 1, 0)
    assert out[1][0] == 0 and out[1][-1] == T and len(out[1]) == 3


def test_substitution_moves_within_delta_and_clamps_to_window():
    model = _model(delta=0.5)  # 0.5 * T = 5
    out, _ = _apply(model, [[0, 1, 6, T]], subs=[(1, 0), (2, 7)], nb_sub=8)
    assert 0 < out[0][1] < 1 and 9.0 <= out[0][2] < T
    assert out[0] == sorted(out[0])


def test_insertion_uses_position_before_substitution():
    model = _model(delta=1.0)  # delta = T
    out, _ = _apply(model, [[0, 3, 4, T]], ins=[(1, 1)], subs=[(2, 1)], nb_ins=2, nb_sub=2)
    assert len(out[0]) == 5
    assert any(3.5 <= v < 4 for v in out[0])  # inserted between the ORIGINAL 3 and 4


def test_protected_events_are_kept():
    seqs = [[0, 1, 2, 3, T]]
    x = torch.tensor(seqs[0])
    out, _ = _apply(_model(), seqs, ins=[(0, 0)], dels=[1, 2, 3], subs=[(2, 0)], nb_sub=4, protect=x < 2.5)
    assert out[0][0] == 0 and 1 in out[0] and 2 in out[0] and 3 not in out[0] and len(out[0]) == 5


# ---------------------------------------------------------------------------------- sampling
def test_generate_shapes_and_support():
    model = _tame(_model())
    samples, ops = model.generate(7, num_steps=10, rng=0, return_ops=True)
    assert len(samples) == 7 and ops.shape == (3,)
    for s in samples:
        assert s.ndim == 1 and ((s > 0) & (s < T)).all() and (s.diff() >= 0).all()


def test_forecast_stays_in_window_and_keeps_history():
    model = _tame(_model())
    hist = [torch.tensor([0.5, 2.0, 4.5, 7.0]), torch.tensor([])]
    out = model.forecast(hist, 4.0, num_steps=10, rng=1)
    assert len(out) == 2
    for s in out:
        assert ((s >= 4.0) & (s < T)).all()
    events, times, dists = model.sample(MVEventData(hist[0].double(), torch.zeros(4, dtype=torch.long)),
                                        rng=1, start=4.0)
    n_hist = int((hist[0] < 4.0).sum())
    assert torch.equal(events.time_points[:n_hist], hist[0][:n_hist].double())
    assert len(times) == len(events.time_points) - n_hist == len(dists)


def test_sample_conditions_on_the_event_at_start(monkeypatch):
    import torchpp.tpp.edit_tpp as mod

    seen = []
    real = mod.align_batch

    def spy(x, y, delta):
        seen.append([q.tolist() for q in y])
        return real(x, y, delta)

    monkeypatch.setattr(mod, "align_batch", spy)
    model = _tame(_model())
    ts = MVEventData(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), torch.zeros(3, dtype=torch.long))
    for kw in ({}, {"start": 3.0}):
        seen.clear()
        events, _, _ = model.sample(ts, rng=0, **kw)
        assert seen[0][0] == [1.0, 2.0, 3.0]
        assert events.time_points[:3].tolist() == [1.0, 2.0, 3.0]
        assert (events.time_points[3:] > 3.0).all()


def test_infill_stays_in_gap():
    model = _tame(_model())
    ts = MVEventData(torch.tensor([1.0, 2.0, 5.0, 8.0, 9.0], dtype=torch.float64), torch.zeros(5, dtype=torch.long))
    out = model.infill(ts, 3.0, 7.0, num_steps=10, rng=2)
    assert ((out >= 3.0) & (out < 7.0)).all()


def test_tiny_overfit_learns_count_and_positions():
    """Data: 4 events jittered around 1.5, 4, 6.5, 9. After a short CPU fit the samples match."""
    g = torch.Generator().manual_seed(0)
    grid = torch.tensor([1.5, 4.0, 6.5, 9.0], dtype=torch.float64)

    def data(n):
        return [torch.sort(grid + 0.1 * torch.randn(4, generator=g, dtype=torch.float64)).values for _ in range(n)]

    model = EditTPP(T=T, max_len=8, hidden_size=32, num_heads=2, n_ins_bins=16, n_sub_bins=16,
                    delta=0.05, ema_beta=0.0, seed=0)
    opt = torch.optim.Adam(model.net.parameters(), lr=3e-3)
    for _ in range(400):
        ts = BatchedMVEventData(time_points=data(64), event_types=[torch.zeros(4, dtype=torch.long)] * 64)
        loss = model.loss(ts).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.0)
        opt.step()
    samples = model.eval().generate(200, num_steps=50, rng=0)
    counts = torch.tensor([len(s) for s in samples], dtype=torch.float)
    assert abs(counts.mean().item() - 4) < 0.75  # thread-count dependent: 0.505 seen with 4 threads
    near = torch.cat([(s[:, None] - grid.float()[None]).abs().min(1).values for s in samples])
    assert (near < 0.5).float().mean() > 0.8


def test_unseeded_training_noise_follows_the_global_rng():
    def stream(global_seed, seed=None):
        torch.manual_seed(global_seed)
        m = EditTPP(T=T, max_len=40, hidden_size=16, num_heads=2, n_ins_bins=8, n_sub_bins=8, num_steps=20, seed=seed)
        return torch.rand(4, generator=m._train_gen)

    assert not torch.equal(stream(1), stream(2))
    assert torch.equal(stream(1), stream(1))
    assert torch.equal(stream(1, seed=7), stream(2, seed=7))

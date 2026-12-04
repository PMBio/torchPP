"""HYPRO and diffusion forecasters: losses against hand computations, selection, reverse process, protocol, training."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from torchpp import MVEventData, Sample
from torchpp.forecast_baselines import MostPopular
from torchpp.forecasters import Diffusion, Hypro, fit_forecaster
from torchpp.evaluation.protocols.horizon import HorizonPrediction, evaluate_forecaster

pytestmark = pytest.mark.unit


def _seq(times, types):
    return MVEventData(torch.tensor(times, dtype=torch.float32), torch.tensor(types))


def _periodic(n, D=4, gap=1.0):
    return _seq([gap * (i + 1) for i in range(n)], [i % D for i in range(n)])


def _batch1(seq):
    t = torch.as_tensor(seq.time_points, dtype=torch.float64)[None]
    y = torch.as_tensor(seq.event_types, dtype=torch.long)[None]
    return t, y, torch.ones_like(y, dtype=torch.bool)


class QueueBase(nn.Module):
    """Base process stub returning queued candidates ``[(times, types), ...]`` in order, cycling."""

    def __init__(self, candidates, D=3):
        super().__init__()
        self.cands, self.D, self.calls = candidates, D, 0

    def sample(self, ts, num_steps=1, rng=None, sampling_config=None, t_max=None):
        ct, cy = self.cands[self.calls % len(self.cands)]
        self.calls += 1
        n = min(num_steps, len(ct))
        t = torch.tensor(ct[:n], dtype=torch.float32)
        y = torch.tensor(cy[:n])
        seq = MVEventData(torch.cat([ts.time_points.float(), t]), torch.cat([ts.event_types, y]))
        probs = [F.one_hot(torch.tensor(int(c)), self.D).float() * 0.8 + 0.2 / self.D for c in cy[:n]]
        return Sample(seq, [x.reshape(1) for x in t], probs)


def test_hypro_loss_by_hand_two_candidates():
    torch.manual_seed(0)
    k, P = 2, 3
    cands = [([3.5, 4.0], [1, 2]), ([2.5, 5.0], [0, 0])]
    m = Hypro(QueueBase(cands), 3, k, context=P, num_candidates=2, hidden=4, emb_dim=4)
    m.set_time_scale(0.8)
    seq = _seq([0.5, 1.0, 2.0, 3.0], [2, 0, 1, 2])  # length k + 2: the single position is i = 1
    loss, parts = m.training_loss(*_batch1(seq))

    def energy(times, types, last):
        t, y = torch.tensor(times), torch.tensor(types)
        dt = torch.zeros_like(t)
        dt[1:] = (t[1:] - t[:-1]).clamp(min=0)
        x = torch.cat([torch.log1p(dt / 0.8)[:, None], m.energy.emb(y)], -1)
        h = m.energy.rnn(x[None])[0][0, last]
        return m.energy.head(h).item()

    # context: events 0, 1 left-padded to 3 with the first event's time and the padding type 3
    ctx_t, ctx_y = [0.5, 0.5, 1.0], [3, 2, 0]
    e_pos = energy(ctx_t + [2.0, 3.0], ctx_y + [1, 2], 4)
    e_neg = [energy(ctx_t + c[0], ctx_y + c[1], 4) for c in cands]
    ls = lambda z: -math.log1p(math.exp(-z))  # noqa: E731  log sigmoid
    expected = -(ls(-e_pos) + sum(ls(e) for e in e_neg))
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    assert parts["target_energy"] == pytest.approx(e_pos, rel=1e-5)
    assert parts["noise_energy"] == pytest.approx(np.mean(e_neg), rel=1e-5)


def test_hypro_base_is_not_trained_and_loss_has_gradients():
    base = QueueBase([([3.5, 4.0], [1, 2])])
    base.lin = nn.Linear(1, 1)
    m = Hypro(base, 3, 2, num_candidates=2, hidden=4)
    assert not any(n.startswith("_base") or n.startswith("lin") for n, _ in m.named_parameters())
    assert not any("lin" in n for n in m.state_dict())
    loss, _ = m.training_loss(*_batch1(_periodic(6, 3)))
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())
    assert base.lin.weight.grad is None


def _stub_energies(m, values):
    m._energy_values = lambda packed: torch.tensor(values[:len(packed)], dtype=torch.float32)


def test_hypro_selects_lowest_energy_candidate():
    cands = [([2.0, 3.0], [0, 1]), ([2.5, 3.5], [1, 1]), ([2.2, 9.0], [2, 0])]
    m = Hypro(QueueBase(cands), 3, 2, num_candidates=3, context=2)
    _stub_energies(m, [0.3, -1.0, 2.0])
    p = m.predict(_seq([1.0, 1.5], [0, 1]), 5.0)
    assert p.times.tolist() == [2.5, 3.5] and p.types.tolist() == [1, 1]
    assert p.label_scores.shape == (2, 3) and p.label_scores.argmax(1).tolist() == [1, 1]
    _stub_energies(m, [0.3, 1.0, -2.0])
    assert m.predict(_seq([1.0, 1.5], [0, 1]), 5.0).times.tolist() == pytest.approx([2.2, 9.0])


def test_hypro_mean_prob_mixes_by_softmax_of_negative_energy():
    cands = [([2.0, 3.0], [0, 1]), ([2.5, 3.5], [1, 1])]
    m = Hypro(QueueBase(cands), 3, 2, num_candidates=2, context=2, prediction="mean-prob")
    _stub_energies(m, [0.0, math.log(3.0)])  # weights 3/4, 1/4
    p = m.predict(_seq([1.0, 1.5], [0, 1]), 5.0)
    one = lambda c: F.one_hot(torch.tensor(c), 3).float() * 0.8 + 0.2 / 3  # noqa: E731
    expected = 0.75 * one(0) + 0.25 * one(1)
    assert np.exp(p.label_scores[0]) == pytest.approx(expected.numpy(), rel=1e-5)
    assert p.times.tolist() == [2.0, 3.0]


def test_hypro_perfect_energy_returns_ground_truth():
    seq = _periodic(12, 3)
    truth_t, truth_y = seq.time_points[6:9].tolist(), seq.event_types[6:9].tolist()
    cands = [([7.1, 8.0, 9.5], [2, 0, 0]), (truth_t, truth_y), ([7.0, 8.4, 9.0], [0, 1, 2])]
    m = Hypro(QueueBase(cands), 3, 3, num_candidates=3, context=3)
    m._energy_values = lambda packed: torch.tensor(
        [-5.0 if packed_t[0][3:].tolist() == truth_t else 5.0 for packed_t in packed])
    p = m.predict(MVEventData(seq.time_points[:6], seq.event_types[:6]), 5.0)
    assert p.times.tolist() == truth_t and p.types.tolist() == truth_y


def test_hypro_short_candidates_and_validation():
    m = Hypro(QueueBase([([2.0], [1])]), 3, 3, num_candidates=2, context=2)
    p = m.predict(_seq([1.0, 1.5], [0, 1]), 5.0)
    assert len(p.times) == 1
    with pytest.raises(ValueError):
        Hypro(QueueBase([]), 3, 0)
    with pytest.raises(ValueError):
        Hypro(QueueBase([]), 3, 2, prediction="x")
    with pytest.raises(ValueError):
        m.predict(MVEventData(torch.zeros(0), torch.zeros(0, dtype=torch.long)), 1.0)


def test_hypro_with_registered_model():
    from tests.helpers import create_model

    base = create_model("const_exp_hawkes", d=3, seed=0)
    m = Hypro(base, 3, 3, num_candidates=3, hidden=4)
    loss, _ = fit_and_loss(m)
    assert torch.isfinite(loss)
    p = m.predict(_periodic(8, 3), 2.0)
    assert 0 < len(p.times) <= 3 and np.all(p.times > 8.0) and p.label_scores.shape == (len(p.times), 3)
    res = evaluate_forecaster(m, [_periodic(9, 3)], num_types=3, horizon=2.0, horizon_step=3, tmap_deltas=[0.3],
                              tmap_target_length=3, otd_steps=2, otd_insert_cost=1.0, otd_delete_cost=1.0)
    assert 0.0 <= res["T-mAP"] <= 1.0 and np.isfinite(res["optimal-transport-distance"])


def fit_and_loss(m):
    seqs = [_periodic(8, 3)]
    fit_forecaster(m, seqs, [], steps=2, lr=1e-2, batch_size=1, max_len=8, eval_every=2)
    return m.training_loss(*_batch1(seqs[0]))


# ---- diffusion ----


def _diffusion(**kw):
    torch.manual_seed(0)
    return Diffusion(2, 2, hidden=3, generation_steps=3, alpha=0.5, categorical_noise=0.0, **kw)


def test_diffusion_schedule():
    m = _diffusion()
    assert m.alpha.tolist() == [1.0, 0.5, 0.5, 0.5]
    assert m.alpha_prods.tolist() == [1.0, 0.5, 0.25, 0.125]


def test_diffusion_loss_by_hand():
    m = _diffusion()
    m.set_time_scale(0.5)
    V, K, D = 2, 2, m.dim
    cond = torch.zeros(V, 3)
    dt = torch.tensor([[0.0, 0.5, 1.5], [0.0, 1.0, 0.25]])
    y = torch.tensor([[1, 0, 1], [0, 1, 1]])
    steps = torch.tensor([2, 1])
    noise = torch.randn(V, K, D)
    R = torch.randn(V, K, D)
    seen = {}

    def denoiser(x, c, s):
        seen["x"] = x
        return R

    m._denoise = denoiser
    terms = m._window_losses(cond, dt, y, steps=steps, noise=noise)
    # clean embeddings of events 1 and 2: [log1p(dt / 0.5), type embedding]
    w = m.emb.weight.detach()
    x0 = torch.zeros(V, K, D)
    for v in range(V):
        for j in range(K):
            x0[v, j, 0] = math.log1p(dt[v, 1 + j].item() / 0.5)
            x0[v, j, 1:] = w[y[v, 1 + j]]
    ab = torch.tensor([0.25, 0.5])[:, None, None]  # abar at steps 2 and 1
    assert torch.allclose(seen["x"], ab.sqrt() * x0 + (1 - ab).sqrt() * noise, atol=1e-6)
    assert terms["diffusion"].item() == pytest.approx((R - x0).square().mean().item(), rel=1e-5)
    dec = R @ m.decoder.weight.detach().T + m.decoder.bias.detach()
    gap = (dec[..., 0] - dt[:, 1:] / 0.5).abs().mean()
    ce = F.cross_entropy(dec[..., 1:].reshape(-1, 2), y[:, 1:].reshape(-1))
    assert terms["decoder_timestamps"].item() == pytest.approx(gap.item(), rel=1e-5)
    assert terms["decoder_labels"].item() == pytest.approx(ce.item(), rel=1e-5)
    assert terms["embedder_regularizer"].item() == pytest.approx(0.125 * x0.square().mean().item(), rel=1e-5)


def test_diffusion_clean_target_is_detached_above_the_detach_step():
    m = _diffusion()
    R = torch.randn(2, 2, m.dim)
    m._denoise = lambda x, c, s: R
    dt, y = torch.tensor([[0.0, 1.0, 2.0]] * 2), torch.tensor([[0, 1, 1]] * 2)
    for steps, expect in ((torch.tensor([2, 3]), False), (torch.tensor([1, 3]), True)):
        m.zero_grad()
        m._window_losses(torch.zeros(2, 3), dt, y, steps=steps, noise=torch.zeros(2, 2, m.dim))["diffusion"].backward()
        assert (m.emb.weight.grad is not None and bool(m.emb.weight.grad.abs().sum() > 0)) is expect


def test_diffusion_reverse_with_perfect_denoiser_recovers_clean_embedding():
    m = _diffusion()
    x0 = torch.randn(4, 2, m.dim)
    m._denoise = lambda x, c, s: x0
    for mode in ("sample", "mode"):
        m.prediction = mode
        m.eval()
        x = torch.randn(4, 2, m.dim)
        for step in range(m.generation_steps, 0, -1):
            x = m._reverse_step(x, torch.zeros(4, 3), step)
        assert torch.allclose(x, x0, atol=1e-6)
    # the posterior mean of an intermediate step, by hand: step 3 -> 2
    m.prediction = "mode"
    xs = torch.randn(4, 2, m.dim)
    ab3, ab2, a3 = 0.125, 0.25, 0.5
    expected = math.sqrt(ab3) * (1 - ab2) / (1 - ab3) * xs + math.sqrt(ab2) * (1 - a3) / (1 - ab3) * x0
    assert torch.allclose(m._reverse_step(xs, torch.zeros(4, 3), 3), expected, atol=1e-6)


def test_diffusion_clamp_snaps_to_type_embeddings():
    m = _diffusion(clamp_from_step=1)
    x = torch.randn(1, 2, m.dim)
    c = m._clamp(x)
    assert torch.equal(c[..., :1], x[..., :1])
    for j in range(2):
        d = torch.cdist(x[0, j, None, 1:], m.emb.weight.detach())
        assert torch.allclose(c[0, j, 1:], m.emb.weight[d.argmin()].detach())


def test_diffusion_training_loss_windows():
    m = Diffusion(3, 2, hidden=4, generation_steps=3)
    seq = _periodic(5, 3)
    loss, parts = m.training_loss(*_batch1(seq))
    assert set(parts) == {"diffusion", "decoder_timestamps", "decoder_labels", "embedder_regularizer"}
    assert loss.item() == pytest.approx(sum(parts.values()), rel=1e-5)
    loss.backward()
    assert m.step_emb.weight.grad is not None and m.decoder.weight.grad is not None
    short = m.training_loss(*_batch1(_periodic(2, 3)))[0]  # no full window
    assert short.item() == 0.0


def test_diffusion_predict_shape_and_modes():
    m = Diffusion(3, 4, hidden=4, generation_steps=3, prediction="mode")
    p = m.predict(_periodic(5, 3), 2.0)
    assert p.times.shape == (4,) and np.all(np.diff(p.times) >= 0) and np.all(p.times >= 5.0)
    assert p.label_scores.shape == (4, 3)
    assert np.array_equal(p.times, m.predict(_periodic(5, 3), 2.0).times)


# ---- protocol and training ----


def test_both_run_through_evaluate_forecaster():
    torch.manual_seed(0)
    nk = Diffusion(4, 3, hidden=4, generation_steps=2)
    res = evaluate_forecaster(nk, [_periodic(14)], num_types=4, horizon=3.5, horizon_step=3, tmap_deltas=[0.3],
                              tmap_target_length=3, otd_steps=3, otd_insert_cost=1.0, otd_delete_cost=1.0)
    assert 0.0 <= res["T-mAP"] <= 1.0


class NoisyPeriodicBase(nn.Module):
    """Candidate generator for the periodic process: each event has the right type with prob. 0.75, else a random
    one, and the gap is 1 plus noise."""

    D = 4

    def sample(self, ts, num_steps=1, rng=None, sampling_config=None, t_max=None):
        t0, y0 = float(ts.time_points[-1]), int(ts.event_types[-1])
        t, y, probs = [], [], []
        for j in range(num_steps):
            right = (y0 + 1 + j) % self.D
            yy = right if torch.rand(()) < 0.75 else int(torch.randint(self.D, (1,)))
            t0 = t0 + max(0.05, 1.0 + 0.25 * float(torch.randn(())))
            t.append(t0)
            y.append(yy)
            probs.append(F.one_hot(torch.tensor(yy), self.D).float())
        seq = MVEventData(torch.cat([ts.time_points.float(), torch.tensor(t)]),
                          torch.cat([ts.event_types, torch.tensor(y)]))
        return Sample(seq, [torch.tensor([x]) for x in t], probs)


def _score(forecaster):
    return evaluate_forecaster(forecaster, [_periodic(50)], num_types=4, horizon=4.5, horizon_step=3,
                               tmap_deltas=[0.3], tmap_target_length=6)["T-mAP"]


def test_hypro_training_improves_selection():
    torch.manual_seed(0)
    m = Hypro(NoisyPeriodicBase(), 4, 4, num_candidates=10, hidden=16, emb_dim=8)
    train = [_periodic(40) for _ in range(4)]
    untrained = _score(m)
    info = fit_forecaster(m, train, [], steps=250, lr=2e-2, seed=0, batch_size=4, max_len=40)
    assert info["steps"] == 250
    assert _score(m) > untrained + 0.05


def test_diffusion_training_beats_most_popular_on_periodic_process():
    torch.manual_seed(0)
    m = Diffusion(4, 6, hidden=16, generation_steps=5, prediction="mode")
    info = fit_forecaster(m, [_periodic(60) for _ in range(4)], [_periodic(40)], steps=250, lr=1e-2, seed=0,
                          batch_size=4)
    assert info["best_val"] < info["history"][0][2]
    assert _score(m) > _score(MostPopular(4, 4)) + 0.2


def test_diffusion_is_invariant_to_a_large_time_shift():
    shift = 1.0e8
    base = _periodic(6, 3)
    big = MVEventData(base.time_points.double() + shift, base.event_types)
    torch.manual_seed(0)
    m = Diffusion(3, 3, hidden=4, generation_steps=3, prediction="mode")
    torch.manual_seed(1)
    a = m.training_loss(*_batch1(base))[0].item()
    tb, yb, mb = _batch1(big)
    torch.manual_seed(1)
    assert m.training_loss(tb, yb, mb)[0].item() == pytest.approx(a, rel=1e-6)
    pa, pb = m.predict(base, 2.0), m.predict(big, 2.0)
    np.testing.assert_allclose(pb.times - shift, pa.times, atol=1e-5)


def test_hypro_keeps_large_absolute_times():
    class DoubleQueueBase(QueueBase):
        def sample(self, ts, num_steps=1, rng=None, sampling_config=None, t_max=None):
            ct, cy = self.cands[self.calls % len(self.cands)]
            self.calls += 1
            t = torch.tensor(ct, dtype=ts.time_points.dtype)
            seq = MVEventData(torch.cat([ts.time_points, t]), torch.cat([ts.event_types, torch.tensor(cy)]))
            probs = [F.one_hot(torch.tensor(int(c)), self.D).float() for c in cy]
            return Sample(seq, [x.reshape(1) for x in t], probs)

    shift = 1.0e8
    cands = [([shift + 2.0, shift + 3.0], [0, 1])]
    m = Hypro(DoubleQueueBase(cands), 3, 2, num_candidates=1, context=2, hidden=4, emb_dim=4)
    h = MVEventData(torch.tensor([shift + 1.0, shift + 1.5], dtype=torch.float64), torch.tensor([0, 1]))
    assert m.predict(h, 5.0).times.tolist() == [shift + 2.0, shift + 3.0]


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, 1 - 1e-8, 1e-50])
def test_diffusion_rejects_alpha_outside_open_unit_interval(alpha):
    with pytest.raises(ValueError, match="alpha"):
        Diffusion(2, 2, alpha=alpha)


@pytest.mark.parametrize("model_type,D", [("poisson", 1), ("const_exp_hawkes", 2)])
def test_hypro_real_base_is_shift_invariant_at_large_absolute_times(model_type, D):
    from torchpp import create_model

    def run(offset):
        base = create_model(model_type, D, seed=0)
        m = Hypro(base, D, 3, num_candidates=1, context=2)
        _stub_energies(m, [0.0])
        torch.manual_seed(5)
        hist = MVEventData(torch.tensor([1.0, 2.5, 4.0], dtype=torch.float64) + offset,
                           torch.tensor([0, 0, 0]) % D)
        return m.predict(hist, 4.0 + offset + 6.0)

    ref, far = run(0.0), run(1e8)
    assert len(ref.times) > 0 and len(far.times) == len(ref.times)
    assert (np.asarray(far.times, dtype=np.float64) - 1e8) == pytest.approx(np.asarray(ref.times, dtype=np.float64), abs=1e-5)

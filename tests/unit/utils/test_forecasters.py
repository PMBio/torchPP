"""Trainable long-horizon forecasters (Next-K, DeTPP): losses against brute-force references, protocol, training."""

import itertools

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from torchpp import MVEventData
from torchpp.forecast_baselines import MostPopular
from torchpp.forecasters import DeTPP, NextK, _batch, _targets, detection_assignment, fit_forecaster
from torchpp.evaluation.protocols.horizon import HorizonPrediction, evaluate_forecaster

pytestmark = pytest.mark.unit


def _seq(times, types):
    return MVEventData(torch.tensor(times, dtype=torch.float32), torch.tensor(types))


def _periodic(n, D=4, gap=1.0):
    return _seq([gap * (i + 1) for i in range(n)], [i % D for i in range(n)])


def _random_seqs(seed, n=3):
    g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        L = int(g.integers(5, 9))
        out.append(_seq(np.cumsum(g.uniform(0.2, 1.5, L)), g.integers(0, 3, L)))
    return out


def test_assignment_matches_brute_force():
    g = np.random.default_rng(0)
    for T, K in [(1, 1), (2, 3), (3, 3), (3, 5), (4, 4)]:
        cost = g.normal(size=(T, K))
        best = min(sum(cost[t, h] for t, h in enumerate(p)) for p in itertools.permutations(range(K), T))
        a = detection_assignment(cost)
        assert len(set(a.tolist())) == T
        assert cost[np.arange(T), a].sum() == pytest.approx(best)
    with pytest.raises(ValueError):
        detection_assignment(np.zeros((3, 2)))


def test_targets_and_padding_mask():
    times, types, mask = _batch([_seq([1.0, 2.0, 4.0], [0, 1, 2]), _seq([1.0, 3.0], [1, 0])])
    dt, y, valid = _targets(times, types, mask, 2)
    assert valid[0].tolist() == [[True, True], [True, False], [False, False]]
    assert valid[1].tolist() == [[True, False], [False, False], [False, False]]
    assert dt[0, 0].tolist() == [1.0, 3.0] and y[0, 0].tolist() == [1, 2]
    assert dt[1, 0, 0].item() == 2.0 and y[1, 0, 0].item() == 0


def test_next_k_loss_by_hand():
    torch.manual_seed(0)
    seqs = _random_seqs(1)
    m = NextK(3, 3, hidden=8)
    m.set_time_scale(0.7)
    times, types, mask = _batch(seqs)
    loss, parts = m.training_loss(times, types, mask)
    offsets, logits = m._heads(m._encode(times, types))
    mae, ce, n = 0.0, 0.0, 0
    for b, s in enumerate(seqs):
        t, y = s.time_points.numpy(), s.event_types.numpy()
        for i in range(len(t)):
            for j in range(3):
                if i + 3 < len(t):
                    mae += abs(offsets[b, i, j].item() - (t[i + 1 + j] - t[i])) / 0.7
                    ce += -torch.log_softmax(logits[b, i, j], -1)[y[i + 1 + j]].item()
                    n += 1
    assert parts["mae"] == pytest.approx(mae / n, rel=1e-5)
    assert parts["ce"] == pytest.approx(ce / n, rel=1e-5)
    assert loss.item() == pytest.approx((mae + ce) / n, rel=1e-5)
    assert (offsets[..., 1:] >= offsets[..., :-1]).all()


def _detpp_reference(m, seqs, times, types, mask):
    """HoTPP loss from raw head outputs: brute-force matching of the weighted cost, then three means."""
    pres, logits, offsets = m._heads(m._encode(times, types))
    scale = m.time_scale.item()
    mae_sum, ce_sum, n_pairs, bce_sum, n_bce = 0.0, 0.0, 0, 0.0, 0
    for b, s in enumerate(seqs):
        t, y = s.time_points.numpy(), s.event_types.numpy()
        for i in range(len(t)):
            tg = [(t[i + 1 + j] - t[i], y[i + 1 + j]) for j in range(m.k) if i + 1 + j < len(t)
                  and (m.horizon is None or t[i + 1 + j] - t[i] < m.horizon)]
            pos = [-F.logsigmoid(pres[b, i, h]).item() for h in range(m.k)]
            neg = [-F.logsigmoid(-pres[b, i, h]).item() for h in range(m.k)]
            nll = [-torch.log_softmax(logits[b, i, h], -1) for h in range(m.k)]

            def cost(ti, h):
                return (m.w_time * abs(offsets[b, i, h].item() - tg[ti][0]) / scale
                        + m.w_label * nll[h][tg[ti][1]].item() + m.w_presence * (pos[h] - neg[h]))

            best = min(itertools.permutations(range(m.k), len(tg)),
                       key=lambda hs: sum(cost(ti, h) for ti, h in enumerate(hs)))
            for ti, h in enumerate(best):
                mae_sum += abs(offsets[b, i, h].item() - tg[ti][0]) / scale
                ce_sum += nll[h][tg[ti][1]].item()
            n_pairs += len(tg)
            bce_sum += sum(pos[h] if h in best else neg[h] for h in range(m.k))
            n_bce += m.k
    if n_pairs == 0:
        return 0.0
    return mae_sum / n_pairs + ce_sum / n_pairs + bce_sum / n_bce


@pytest.mark.parametrize("horizon,weights", [(None, None), (2.0, {"_presence": 2.0, "timestamps": 0.5, "labels": 0.8})])
def test_detpp_loss_is_minimum_over_assignments(horizon, weights):
    torch.manual_seed(1)
    seqs = _random_seqs(2)
    m = DeTPP(3, 4, horizon=horizon, hidden=8, match_weights=weights)
    m.set_time_scale(0.9)
    times, types, mask = _batch(seqs)
    m.eval()
    loss, _ = m.training_loss(times, types, mask)
    assert loss.item() == pytest.approx(_detpp_reference(m, seqs, times, types, mask), rel=1e-5)


def test_detpp_hand_computed_hotpp_loss_and_calibration():
    """One sequence t = [0, 1, 3], types [0, 1, 0], k = 2, horizon 2.5, fixed head outputs.

    HoTPP steps by hand: position 0 has targets (dt 1, type 1) and (dt 3, type 0), the latter outside the horizon,
    so it is not matched; position 1 has target (dt 2, type 0); position 2 has none. Costs use
    |t - pred| + CE + (BCE_pos - BCE_neg); loss = mean MAE + mean CE over matched pairs + mean presence BCE over
    all 3 x 2 head slots.
    """
    m = DeTPP(2, 2, horizon=2.5, hidden=4)
    m.set_time_scale(1.0)
    pres = torch.tensor([[[2.0, -1.0], [0.5, 1.5], [-2.0, -2.0]]])
    logits = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]], [[2.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]])
    offs = torch.tensor([[[1.5, 0.5], [2.0, 3.0], [1.0, 1.0]]])
    m._encode = lambda t, y: torch.zeros(1, 3, 4)
    m._heads = lambda h: (pres, logits, offs)
    times, types, mask = _batch([_seq([0.0, 1.0, 3.0], [0, 1, 0])])

    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    bpos = lambda z: -np.log(sig(z))  # noqa: E731
    bneg = lambda z: -np.log(1 - sig(z))  # noqa: E731
    ce = lambda lg, y: -(lg[y] - np.log(np.exp(lg).sum()))  # noqa: E731
    # position 0, target (1, type 1)
    c0 = [abs(o - 1.0) + ce(lg, 1) + bpos(z) - bneg(z) for o, lg, z in
          zip(offs[0, 0].tolist(), logits[0, 0].numpy(), pres[0, 0].tolist())]
    h0 = int(np.argmin(c0))
    # position 1, target (2, type 0)
    c1 = [abs(o - 2.0) + ce(lg, 0) + bpos(z) - bneg(z) for o, lg, z in
          zip(offs[0, 1].tolist(), logits[0, 1].numpy(), pres[0, 1].tolist())]
    h1 = int(np.argmin(c1))
    mae = (abs(offs[0, 0, h0].item() - 1.0) + abs(offs[0, 1, h1].item() - 2.0)) / 2
    cel = (ce(logits[0, 0, h0].numpy(), 1) + ce(logits[0, 1, h1].numpy(), 0)) / 2
    matched = np.zeros((3, 2))
    matched[0, h0] = matched[1, h1] = 1
    z = pres[0].numpy()
    bce = np.where(matched == 1, bpos(z), bneg(z)).mean()
    expected = mae + cel + bce
    m.train()
    loss, parts = m.training_loss(times, types, mask)
    assert (h0, h1) == (0, 0)
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    # Calibration: only position 0 has a full window (0 + 2 < 3). Old priors are 1, so the quantile index is 0
    # (the single logit), momentum 0.1 from thresholds 0 and priors 1.
    assert m.thresholds.tolist() == pytest.approx([0.1 * 2.0, 0.1 * -1.0])
    assert m.priors.tolist() == pytest.approx([0.9 + 0.1 * 1.0, 0.9 + 0.1 * 0.0])


def test_detpp_probs_modes():
    m = DeTPP(2, 3, hidden=4)
    h = _periodic(5, D=2)
    q = m.predict(h, 1.0)
    assert m.probs == "sigmoid" and np.all((q.probs > 0) & (q.probs < 1))
    m.probs = "odds"
    p = m.predict(h, 1.0)
    assert np.allclose(np.log(p.probs), np.log(q.probs / (1 - q.probs)), atol=1e-5)


def test_padding_does_not_change_loss():
    torch.manual_seed(2)
    a, b = _random_seqs(3, 2)
    for m in (NextK(3, 3, hidden=8), DeTPP(3, 3, hidden=8)):
        m.eval()
        alone = m.training_loss(*_batch([a]))[0]
        both = m.training_loss(*_batch([a, a]))[0]
        assert alone.item() == pytest.approx(both.item(), rel=1e-5)
        padded = _batch([a, b])
        shuffled = _batch([b, a])
        assert m.training_loss(*padded)[0].item() == pytest.approx(m.training_loss(*shuffled)[0].item(), rel=1e-5)


def test_perfect_prediction_gives_tmap_one_and_otd_zero():
    seq = _periodic(40)

    class Oracle:
        def predict(self, history, horizon):
            n = len(history.time_points)
            t = seq.time_points[n:n + 8].numpy().astype(float)
            return HorizonPrediction(t, seq.event_types[n:n + 8].numpy())

    res = evaluate_forecaster(Oracle(), [seq], num_types=4, horizon=5.5, tmap_deltas=[0.1], tmap_target_length=8,
                              otd_steps=4, otd_insert_cost=1.0, otd_delete_cost=1.0)
    assert res["T-mAP"] == pytest.approx(1.0)
    assert res["optimal-transport-distance"] == pytest.approx(0.0)


def _train(model_cls, seed, steps=150, **kw):
    torch.manual_seed(seed)
    train = [_periodic(60) for _ in range(4)]
    m = model_cls(4, 6, hidden=16, **kw)
    info = fit_forecaster(m, train, [_periodic(40)], steps=steps, lr=2e-2, seed=seed, batch_size=4)
    return m, info


def _score(forecaster):
    return evaluate_forecaster(forecaster, [_periodic(50)], num_types=4, horizon=4.5, horizon_step=3,
                               tmap_deltas=[0.3], tmap_target_length=6)["T-mAP"]


def test_training_beats_most_popular_on_periodic_process():
    base = _score(MostPopular(4, 4))
    nk, info = _train(NextK, 0)
    assert info["best_val"] < info["history"][0][2]
    dt, _ = _train(DeTPP, 0, steps=250, horizon=4.5)
    assert _score(nk) > base + 0.3
    assert _score(dt) > base + 0.3
    p = dt.predict(_periodic(20), 4.5)
    assert np.all(np.diff(p.times) >= 0) and p.probs is not None and p.label_scores.shape[1] == 4
    # all heads returned for OTD
    dt.select = "all"
    assert len(dt.predict(_periodic(20), 4.5).times) == 6


def test_determinism_by_seed():
    a, _ = _train(DeTPP, 3, steps=20)
    b, _ = _train(DeTPP, 3, steps=20)
    c, _ = _train(DeTPP, 4, steps=20)
    h = _periodic(10)
    pa, pb, pc = (m.predict(h, 4.0) for m in (a, b, c))
    assert np.array_equal(pa.times, pb.times) and np.array_equal(pa.probs, pb.probs)
    assert not np.array_equal(pa.probs, pc.probs)


def test_history_input_validation():
    with pytest.raises(ValueError):
        NextK(3, 0)
    m = NextK(3, 2)
    with pytest.raises(ValueError):
        m.predict(MVEventData(torch.zeros(0), torch.zeros(0, dtype=torch.long)), 1.0)


def _shifted(seqs, shift):
    return [MVEventData(torch.as_tensor(s.time_points, dtype=torch.float64) + shift, s.event_types) for s in seqs]


@pytest.mark.parametrize("make", [lambda: NextK(3, 3, hidden=8), lambda: DeTPP(3, 3, hidden=8)])
def test_forecasters_are_invariant_to_a_large_time_shift(make):
    shift = 1.0e8  # float32 spacing there is 8
    seqs = [_seq([0.0, 1.0, 2.5, 3.0, 4.5, 5.0, 7.0], [0, 1, 2, 0, 1, 2, 0]), _seq([0.5, 1.0, 2.0, 4.0, 4.5, 6.0], [2, 1, 0, 1, 2, 0])]
    big = _shifted(seqs, shift)
    torch.manual_seed(0)
    m = make()
    m.set_time_scale(1.3)
    a = m.training_loss(*_batch(seqs))[0].item()
    b = m.training_loss(*_batch(big))[0].item()
    assert b == pytest.approx(a, rel=1e-6)
    for s, sb in zip(seqs, big):
        h, hb = s[:5], sb[:5]
        pa, pb = m.predict(h, 3.0), m.predict(hb, 3.0)
        np.testing.assert_allclose(pb.times - shift, pa.times, atol=1e-5)
        assert np.all(pb.times >= float(hb.time_points[-1]))


def test_fit_without_validation_sequences_keeps_the_last_state():
    seqs = _random_seqs(5, n=4)

    def run(eval_every, **kw):
        torch.manual_seed(0)
        m = NextK(3, 2, hidden=8)
        info = fit_forecaster(m, seqs, [], steps=8, eval_every=eval_every, batch_size=2, seed=3, **kw)
        return m, info

    a, info = run(1, patience=2)
    b, _ = run(8)
    assert info["steps"] == 8 and info["best_step"] == 8
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)

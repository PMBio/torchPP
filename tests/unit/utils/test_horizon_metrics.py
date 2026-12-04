"""HoTPP long-horizon metrics (T-mAP, OTD), protocol helper and the statistical forecast baselines."""

import itertools

import numpy as np
import pytest
import torch

from torchpp import MVEventData
from torchpp.forecast_baselines import HistoryDensity, LastK, MostPopular
from torchpp.evaluation.protocols.horizon import (
    HorizonPrediction,
    HorizonWindow,
    evaluate_forecaster,
    horizon_metrics,
    horizon_windows,
    linear_sum_assignment,
    _hungarian,
    otd,
    tmap,
)

pytestmark = pytest.mark.unit


def _hist(times, types):
    return MVEventData(torch.tensor(times, dtype=torch.float32), torch.tensor(types))


# ---------------------------------------------------------------- reference implementations (re-derived)


def _otd_brute(tt, ty, pt, py, ins, dele):
    """Minimum over all partial one-to-one matchings; unmatched cost ins (target) / dele (prediction)."""
    cap = ins + dele
    best = np.inf
    m, n = len(tt), len(pt)
    for r in range(min(m, n) + 1):
        for ti in itertools.combinations(range(m), r):
            for pi in itertools.permutations(range(n), r):
                c = sum(cap if ty[a] != py[b] else min(abs(tt[a] - pt[b]), cap) for a, b in zip(ti, pi))
                best = min(best, c + ins * (m - r) + dele * (n - r))
    return best


def _tmap_ref(windows, preds, num_types, horizon, delta):
    """T-mAP for one delta by brute-force matching and AP as mean precision at the positives."""
    total = np.zeros(num_types)
    rows = []  # (type-c flags list, score list) per prediction, across windows
    matched_n = np.zeros(num_types)
    flags = [[] for _ in range(num_types)]
    scs = [[] for _ in range(num_types)]
    for w, p in zip(windows, preds):
        sc = np.zeros((len(p.times), num_types))
        sc[np.arange(len(p.times)), p.types] = 1.0
        if p.probs is not None:
            sc = sc + np.log(np.clip(p.probs, 1e-300, None)).clip(min=-100)[:, None]
        pv = [i for i in range(len(p.times)) if p.times[i] - w.t0 < horizon]
        tv = [j for j in range(len(w.target_times)) if w.target_times[j] - w.t0 < horizon]
        for c in range(num_types):
            tc = [j for j in tv if w.target_types[j] == c]
            total[c] += len(tc)
            best, best_set = None, None
            # enumerate matchings between pv and tc with |dt| <= delta, maximise (size, -cost)
            for r in range(min(len(pv), len(tc)), -1, -1):
                for ps in itertools.permutations(pv, r):
                    for ts in itertools.combinations(tc, r):
                        if any(abs(p.times[a] - w.target_times[b]) > delta for a, b in zip(ps, ts)):
                            continue
                        cost = -sum(sc[a, c] for a in ps)
                        if best is None or cost < best - 1e-12:
                            best, best_set = cost, set(ps)
                if best is not None:
                    break
            best_set = best_set or set()
            matched_n[c] += len(best_set)
            for i in pv:
                flags[c].append(i in best_set)
                scs[c].append(sc[i, c])
    aps = np.zeros(num_types)
    for c in range(num_types):
        f, s = np.array(flags[c], dtype=bool), np.array(scs[c])
        if len(f) == 0 or not f.any() or f.all():
            continue
        order = np.argsort(-s, kind="stable")
        f = f[order]
        prec = np.cumsum(f) / np.arange(1, len(f) + 1)
        aps[c] = prec[f].mean() * (matched_n[c] / total[c])
    return aps.sum() / num_types, (aps * total / total.sum()).sum()


# ---------------------------------------------------------------- hand cases


@pytest.mark.parametrize("shape", [(1, 1), (3, 3), (2, 5), (5, 2), (4, 4), (1, 4), (6, 3)])
def test_hungarian_is_optimal(shape):
    rng = np.random.default_rng(sum(shape))
    for _ in range(5):
        c = rng.integers(-3, 6, size=shape).astype(float)
        r, k = _hungarian(c)
        assert len(r) == min(shape) and len(set(k)) == len(k) and len(set(r)) == len(r)
        r_ = min(shape)
        best = min(
            sum(c[a, b] for a, b in zip(rows, cols))
            for rows in itertools.combinations(range(shape[0]), r_)
            for cols in itertools.permutations(range(shape[1]), r_)
        )
        assert c[r, k].sum() == pytest.approx(best)
    assert linear_sum_assignment(np.zeros((0, 3)))[0].size == 0


def test_otd_hand_cases():
    assert otd([1, 2], [0, 1], [1, 2], [0, 1], insert_cost=1, delete_cost=1) == 0
    assert otd([1, 2], [0, 1], [1.5, 2], [0, 1], insert_cost=1, delete_cost=1) == pytest.approx(0.5)
    # time difference above insert + delete is capped
    assert otd([0], [0], [10], [0], insert_cost=1, delete_cost=2) == pytest.approx(3)
    # unmatched target costs insert, unmatched prediction costs delete
    assert otd([1, 5], [0, 0], [1], [0], insert_cost=1, delete_cost=3) == pytest.approx(1)
    assert otd([1], [0], [1, 5], [0], insert_cost=1, delete_cost=3) == pytest.approx(3)
    assert otd([], [], [1, 5], [0, 0], insert_cost=1, delete_cost=3) == pytest.approx(6)
    # wrong type costs the cap
    assert otd([1], [0], [1], [1], insert_cost=1, delete_cost=1) == pytest.approx(2)


def test_horizon_windows_protocol():
    t = np.arange(10.0)
    y = np.arange(10) % 2
    ws = horizon_windows(t, y, horizon_step=3, target_length=4, seq_index=7)
    assert [w.index for w in ws] == [3]
    w = ws[0]
    assert (w.seq_index, w.t0) == (7, 3.0)
    assert w.target_times.tolist() == [4, 5, 6, 7] and w.target_types.tolist() == [0, 1, 0, 1]
    # index 6 needs events 7..10: skipped; with target_length 3 it is kept
    assert [w.index for w in horizon_windows(t, y, horizon_step=3, target_length=3)] == [3, 6]
    assert horizon_windows(t[:3], y[:3], horizon_step=3, target_length=1) == []


def test_identical_sequences_give_perfect_scores():
    t = np.array([0.0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1])
    ws = horizon_windows(t, y, horizon_step=2, target_length=4)
    preds = [HorizonPrediction(w.target_times, w.target_types) for w in ws]
    out = horizon_metrics(ws, preds, num_types=2, horizon=100.0, tmap_deltas=[0.1], tmap_target_length=4,
                          otd_steps=4, otd_insert_cost=1, otd_delete_cost=1)
    assert out["T-mAP"] == pytest.approx(1.0) and out["T-mAP-weighted"] == pytest.approx(1.0)
    assert out["optimal-transport-distance"] == 0 and out["next-k-label-distribution-delta"] == 0


def test_tmap_hand_example():
    # one window, targets (1,a) (2,b); predictions (1,a) (2,a) (9,b) with b outside the horizon 5
    w = HorizonWindow(0, 0, 0.0, np.array([1.0, 2.0]), np.array([0, 1]))
    p = HorizonPrediction(np.array([1.0, 2.0, 9.0]), np.array([0, 0, 1]))
    # class 0: preds (1,2) in horizon; the target at 1 matches pred 1 -> flags [T, F], AP 1, recall 1
    # class 1: target at 2 matches pred 2 (type 0, score 0) -> flags [F, T] with scores [0, 0] -> tie, stable order
    # AP_1 = precision at rank 2 = 0.5
    out = tmap([w], [p], num_types=2, horizon=5.0, deltas=[0.5])
    assert out["T-mAP"] == pytest.approx((1.0 + 0.5) / 2)


def test_tmap_probabilities_rank_predictions():
    w = HorizonWindow(0, 0, 0.0, np.array([1.0, 2.0]), np.array([0, 0]))
    # 3 predictions of type 0, the matched ones have the highest probabilities -> AP 1
    p = HorizonPrediction(np.array([1.0, 2.0, 3.0]), np.array([0, 0, 0]), probs=np.array([0.9, 0.8, 0.1]))
    out = tmap([w], [p], num_types=2, horizon=5.0, deltas=[0.5])
    # class 1 has no targets (AP 0); class 0 AP 1 -> mean over 2 types
    assert out["T-mAP"] == pytest.approx(0.5)
    p2 = HorizonPrediction(np.array([1.0, 2.0, 3.0]), np.array([0, 0, 0]), probs=np.array([0.9, 0.1, 0.8]))
    out2 = tmap([w], [p2], num_types=2, horizon=5.0, deltas=[0.5])
    # ranking [T(.9), F(.8), T(.1)]: AP = (1 + 2/3) / 2
    assert out2["T-mAP"] == pytest.approx((1 + 2 / 3) / 2 / 2)


# ---------------------------------------------------------------- agreement with independent references


@pytest.mark.parametrize("seed", range(8))
def test_otd_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    m, n = rng.integers(0, 5, size=2)
    tt, pt = rng.uniform(0, 5, m), rng.uniform(0, 5, n)
    ty, py = rng.integers(0, 3, m), rng.integers(0, 3, n)
    ins, dele = rng.uniform(0.2, 2, size=2)
    assert otd(tt, ty, pt, py, insert_cost=ins, delete_cost=dele) == pytest.approx(_otd_brute(tt, ty, pt, py, ins, dele))


@pytest.mark.parametrize("seed", range(8))
def test_tmap_matches_brute_force(seed):
    rng = np.random.default_rng(100 + seed)
    ws, ps = [], []
    for _ in range(3):
        t0 = rng.uniform(0, 3)
        nt = 4
        tt = np.sort(t0 + rng.uniform(0.1, 4, nt))
        w = HorizonWindow(0, 0, t0, tt, rng.integers(0, 3, nt))
        npred = rng.integers(1, 5)
        probs = rng.uniform(0.05, 1, npred) if seed % 2 else None
        ps.append(HorizonPrediction(np.sort(t0 + rng.uniform(0.1, 4, npred)), rng.integers(0, 3, npred), probs=probs))
        ws.append(w)
    delta = float(rng.uniform(0.3, 1.0))
    got = tmap(ws, ps, num_types=3, horizon=3.0, deltas=[delta])
    ref = _tmap_ref(ws, ps, 3, 3.0, delta)
    assert got["T-mAP"] == pytest.approx(ref[0], abs=1e-9)
    assert got["T-mAP-weighted"] == pytest.approx(ref[1], abs=1e-9)


def test_otd_steps_raise_when_a_prediction_is_short():
    w = HorizonWindow(0, 0, 0.0, np.array([1.0, 2.0]), np.array([0, 0]))
    p = HorizonPrediction(np.array([1.0]), np.array([0]))
    with pytest.raises(ValueError, match="Fewer predictions than otd_steps"):
        horizon_metrics([w], [p], num_types=1, horizon=5.0, otd_steps=2, otd_insert_cost=1, otd_delete_cost=1)
    p = HorizonPrediction(np.array([1.0]), np.array([0]), probs=np.array([0.9]))
    with pytest.raises(ValueError, match="Fewer predictions than otd_steps"):
        horizon_metrics([w], [p], num_types=1, horizon=5.0, otd_steps=2, otd_insert_cost=1, otd_delete_cost=1)
    with pytest.raises(ValueError, match="otd_insert_cost"):
        horizon_metrics([w], [p], num_types=1, horizon=5.0, otd_steps=2)


# ---------------------------------------------------------------- baselines


def test_most_popular_hand_cases():
    h = _hist([0.0, 1, 2, 3], [0, 0, 1, 0])
    p = MostPopular(2, k=3).predict(h, 10.0)
    assert p.times.tolist() == [4.0, 5.0, 6.0] and p.types.tolist() == [0, 0, 0]
    # greedy histogram matching: frequencies (.75, .25), k = 4 -> three 0 and one 1
    assert MostPopular(2, k=4, prediction="distribution").predict(h, 10.0).types.tolist() == [0, 0, 0, 1]
    # clipping and median: deltas [0, 1, 1, 5] clipped at 2 -> mean 4/3
    h2 = _hist([0.0, 1, 2, 7], [0, 0, 1, 0])
    assert MostPopular(2, k=1, max_time_delta=2).predict(h2, 1.0).times[0] == pytest.approx(7 + 4 / 3, rel=1e-6)
    assert MostPopular(2, k=1, time_aggregation="median").predict(h2, 1.0).times[0] == pytest.approx(8.0)
    s = MostPopular(2, k=50, prediction="sample", seed=0).predict(h, 10.0)
    assert set(s.types.tolist()) == {0, 1}


def test_history_density_hand_case():
    h = _hist([0.0, 2, 4], [0, 0, 1])
    p = HistoryDensity(3, horizons=[2.0, 4.0]).predict(h, 4.0)
    # density: type 0 -> 2 / 4 = 0.5, type 1 -> 0.25, type 2 unseen (no events)
    assert p.times.tolist() == [5.0, 5.0, 7.0, 7.0]
    assert p.types.tolist() == [0, 1, 0, 1]
    assert p.probs == pytest.approx([1.0, 0.5, 1.0, 0.5])
    assert p.label_scores[0].tolist() == [0.0, -1000.0, -1000.0]
    q = HistoryDensity(3, n_bins=2).predict(h, 4.0)
    assert q.times.tolist() == p.times.tolist()


def test_last_k_hand_case():
    h = _hist([0.0, 1, 3, 4, 6], [0, 1, 2, 1, 0])
    p = LastK(3, k=3).predict(h, 10.0)
    assert p.types.tolist() == [2, 1, 0] and p.times.tolist() == [8.0, 9.0, 11.0]
    short = LastK(3, k=9).predict(h, 10.0)
    assert short.types.tolist() == [0, 1, 2, 1, 0] and short.times.tolist() == [6.0, 7.0, 9.0, 10.0, 12.0]


def test_baselines_are_not_tpps():
    b = MostPopular(2, k=2)
    assert b.fit([_hist([0.0, 1], [0, 1])]) is b
    for name in ("likelihood", "intensity", "cumulative_intensity", "loss", "sample"):
        with pytest.raises(NotImplementedError, match="statistical forecast baseline"):
            getattr(b, name)()
    from torchpp import MODEL_REGISTRY

    assert not {"most_popular", "history_density", "last_k"} & set(MODEL_REGISTRY)


def test_protocol_end_to_end():
    # a periodic single-type sequence: MostPopular and LastK predict it exactly (OTD 0)
    seq = _hist(list(np.arange(40.0) * 0.5), [0] * 40)
    for f in (MostPopular(1, k=3), LastK(1, k=3)):
        out = evaluate_forecaster(f, [seq], num_types=1, horizon=1.0, horizon_step=5, otd_steps=3,
                                  otd_insert_cost=1, otd_delete_cost=1)
        assert out["optimal-transport-distance"] == pytest.approx(0, abs=1e-6)
    # two types with HistoryDensity: runs the probs path and returns finite T-mAP
    rng = np.random.default_rng(0)
    seq2 = _hist(list(np.cumsum(rng.exponential(1.0, 60))), list(rng.integers(0, 2, 60)))
    out = evaluate_forecaster(HistoryDensity(2, n_bins=4), [seq2], num_types=2, horizon=3.0, horizon_step=4,
                              tmap_deltas=[1.0], tmap_target_length=16, otd_steps=3, otd_insert_cost=1,
                              otd_delete_cost=1)
    assert 0 <= out["T-mAP"] <= 1 and out["optimal-transport-distance"] >= 0
    with pytest.raises(ValueError):
        evaluate_forecaster(MostPopular(1, k=1), [seq], num_types=1, horizon=1.0)

"""Likelihood decomposition by gap: exact Poisson oracle, agreement with the likelihood, ties and near-zero gaps."""

import math

import numpy as np
import pytest
import torch

import torchpp as t
from helpers import create_model
from torchpp.tpp.baseline import PoissonProcess, PoissonProcessParams
from torchpp.evaluation.ll_decomposition import dataset_tie_report, ll_decomposition

pytestmark = pytest.mark.unit

F64 = torch.float64
MU = [0.7, 0.4]
LAM = sum(MU)


def seq(times, types, T_obs=None):
    return t.MVEventData(torch.tensor(times, dtype=F64), torch.tensor(types), T_obs=T_obs)


def poisson(origin=False):
    m = PoissonProcess(2, params=PoissonProcessParams(mu=torch.tensor(MU, dtype=F64))).double().eval()
    m.has_origin = origin
    return m


def _event_ll(mu_m, gap):
    """Joint and time part of one event under the Poisson model."""
    return math.log(mu_m) - LAM * gap, math.log(LAM) - LAM * gap


@pytest.mark.parametrize("origin", [False, True])
def test_poisson_decomposition_is_exact(origin):
    times, types, T = [0.5, 1.0, 1.0, 2.5], [0, 1, 0, 1], 3.0
    r = ll_decomposition(poisson(origin), [seq(times, types, T_obs=T)], return_per_event=True)
    gaps = np.diff([0.0] + times) if origin else np.diff(times)
    scored = list(zip(types, gaps)) if origin else list(zip(types[1:], gaps))
    joint = np.array([_event_ll(MU[m], g)[0] for m, g in scored])
    time = np.array([_event_ll(MU[m], g)[1] for m, g in scored])
    tail = -LAM * (T - times[-1])
    total, time_total = joint.sum() + tail, time.sum() + tail
    assert r["total_ll"] == pytest.approx(total, abs=1e-9)
    assert r["tail_ll"] == pytest.approx(tail, abs=1e-9)
    assert r["time_ll"] == pytest.approx(time_total, abs=1e-9)
    assert r["mark_ll"] == pytest.approx((joint - time).sum(), abs=1e-9)
    assert r["residual"] < 1e-9
    assert r["n_events"] == len(scored) and r["ll_per_event"] == pytest.approx(total / len(scored))
    np.testing.assert_allclose(r["per_event"]["gap"], gaps if origin else gaps)
    tied = gaps <= 0
    g = r["tied"]
    assert g["n"] == int(tied.sum()) == 1
    assert g["share_ll"] == pytest.approx(joint[tied].sum() / total)
    assert g["share_time_ll"] == pytest.approx(time[tied].sum() / time_total)
    assert g["mean_ll"] == pytest.approx(joint[tied].mean())
    assert g["mean_ll_rest"] == pytest.approx(joint[~tied].mean())
    assert g["ll_per_event_excluding"] == pytest.approx((total - joint[tied].sum()) / (~tied).sum())


def test_no_ties_gives_zero_share_and_unchanged_rate():
    r = ll_decomposition(poisson(), [seq([0.4, 1.1, 2.0], [0, 1, 0], T_obs=2.5)])
    g = r["tied"]
    assert g["n"] == 0 and g["share_ll"] == 0.0 and g["share_time_ll"] == 0.0
    assert math.isnan(g["mean_ll"])
    assert g["ll_per_event_excluding"] == pytest.approx(r["ll_per_event"])


def test_near_zero_group_uses_threshold_times_mean_gap():
    s = [seq([0.0, 1.0, 1.0 + 1e-6, 3.0], [0, 1, 0, 1], T_obs=3.0)]
    r = ll_decomposition(poisson(True), s, gap_thresholds=(0.0, 1e-4, 1.0))
    mean_gap = (1.0 + 1e-6 + (2.0 - 1e-6)) / 3
    assert r["mean_gap"] == pytest.approx(mean_gap)
    small, large = r["near_zero"]
    assert small["threshold_abs"] == pytest.approx(1e-4 * mean_gap)
    # gaps 0 (origin), 1, 1e-6, 2-1e-6: tied = origin event; 1e-4*mean gap also catches the 1e-6 gap
    assert r["tied"]["n"] == 1 and small["n"] == 2 and large["n"] == 3
    assert r["tied"]["threshold_rel"] == 0.0


@pytest.mark.parametrize(
    "name", ["poisson", "const_exp_hawkes", "neural_log_linear", "nhp", "intensity_free", "inhibitive_const_exp_hawkes"]
)
@pytest.mark.parametrize("origin", [False, True])
def test_contributions_sum_to_model_likelihood(name, origin):
    rng = np.random.default_rng(3)
    seqs = []
    for _ in range(4):
        tt, times, types = 0.0, [], []
        for _ in range(7):
            tt += rng.exponential(0.8)
            for _ in range(int(rng.integers(1, 3))):
                times.append(tt)
                types.append(int(rng.integers(0, 3)))
        seqs.append(seq(times, types, T_obs=tt + 0.4))
    model = create_model(name).eval()
    model.has_origin = origin
    r = ll_decomposition(model, seqs)
    batch = t.BatchedMVEventData(mv_events=seqs)
    with torch.no_grad():
        direct = float(model.likelihood(batch.to(next(model.parameters()).device)).sum())
    n = int(model.num_scored_events(batch).sum())
    assert r["n_events"] == n
    # the sum of contributions plus the tail is the likelihood; float32 models carry ~1e-6 relative
    # error, and a numerical-CI model the quadrature difference between window and full-sequence integrals
    tol = (1e-3 if name.startswith("inhibitive") else 1e-5) * max(1.0, abs(direct))
    assert abs(r["total_ll"] - direct) < tol
    assert r["residual"] < tol
    assert r["ll_per_event"] == pytest.approx(direct / n, rel=1e-5)


def test_agrees_with_evaluate_tpp_ll_per_event():
    seqs = [seq([0.5, 1.0, 1.0, 2.5], [0, 1, 0, 1], T_obs=3.0), seq([0.2, 0.9], [1, 1], T_obs=1.5)]
    m = poisson()
    r = ll_decomposition(m, seqs)
    assert r["ll_per_event"] == pytest.approx(t.evaluate_tpp(m, seqs, device="cpu")["ll_per_event"], abs=1e-9)


def _near_duplicate_sequences(seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(20):
        tt, times, types = 0.0, [], []
        for _ in range(15):
            tt += rng.exponential(1.0)
            times.append(tt)
            types.append(int(rng.integers(0, 3)))
            if rng.random() < 0.5:
                tt += 1e-4 * (1 + rng.random())
                times.append(tt)
                types.append(int(rng.integers(0, 3)))
        out.append(seq(times, types, T_obs=tt + 0.5))
    return out


def test_density_model_earns_ll_at_near_zero_gaps_but_poisson_does_not():
    seqs = _near_duplicate_sequences()
    batch = t.BatchedMVEventData(mv_events=seqs)
    torch.manual_seed(0)
    shares = {}
    for name in ["intensity_free", "poisson"]:
        model = create_model(name)
        opt = torch.optim.Adam(model.parameters(), lr=3e-2)
        for _ in range(200):
            loss = model.loss(batch).sum() / model.num_scored_events(batch).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        r = ll_decomposition(model.eval(), seqs)
        shares[name] = r["near_zero"][0]
        shares[name + "_all"] = r
    g = shares["intensity_free"]
    assert 0.25 < g["fraction"] < 0.45
    assert g["mean_ll"] - g["mean_ll_rest"] > 5.0  # spike at the near-zero gap
    assert g["share_ll"] > 1.0  # the group carries more than the whole log-likelihood
    assert g["ll_per_event_excluding"] < 0 < shares["intensity_free_all"]["ll_per_event"]
    # Poisson: a near-zero gap is worth log(mu_m) up to O(1e-4) (analytic test below), far below the spike
    p = shares["poisson"]
    assert p["mean_ll"] < g["mean_ll"] - 5.0
    assert abs(p["share_ll"]) < 0.5


def test_poisson_near_zero_share_matches_analytic_value():
    gap = 1e-4
    times, types = [1.0, 1.0 + gap, 3.0, 3.0 + gap, 6.0], [0, 1, 0, 1, 0]
    r = ll_decomposition(poisson(True), [seq(times, types, T_obs=6.0)], gap_thresholds=(0.0, 1e-2))
    gaps = np.diff([0.0] + times)
    joint = np.array([_event_ll(MU[m], g)[0] for m, g in zip(types, gaps)])
    total = joint.sum()  # T = last event: no tail
    near = gaps <= 1e-2 * float(np.mean(np.diff(times)))
    assert near.sum() == 2
    assert r["near_zero"][0]["n"] == 2
    assert r["near_zero"][0]["share_ll"] == pytest.approx(joint[near].sum() / total, abs=1e-9)


def test_generative_model_raises():
    from helpers import _BUILDERS

    model = _BUILDERS["add_thin"](1, 0, False)
    with pytest.raises(NotImplementedError, match="no per-event likelihood"):
        ll_decomposition(model, [seq([0.5, 1.0], [0, 0])])


def test_context_or_ignored_types_are_rejected():
    m = poisson()
    m.token_roles = t.TokenRoles(ignored_types=(1,))
    with pytest.raises(ValueError, match="predictable"):
        ll_decomposition(m, [seq([0.5, 1.0], [0, 1])])


def test_dataset_tie_report_values():
    seqs = [
        seq([0.0, 1.0, 1.0, 1.0, 3.0], [0, 0, 1, 0, 1]),
        seq([2.0, 4.0], [1, 0]),
        seq([], []),
        seq([1.0], [0]),
    ]
    r = dataset_tie_report(seqs, gap_thresholds=(0.0, 0.1, 10.0))
    # gaps: 1, 0, 0, 2 and 2 -> mean 1
    assert r["num_events"] == 8 and r["num_gaps"] == 5
    assert r["mean_gap"] == pytest.approx(1.0)
    assert r["tie_fraction"] == pytest.approx(2 / 5)
    assert r["frac_seqs_with_ties"] == pytest.approx(0.5)
    assert r["max_tie_group"] == 3 and r["num_tied_events"] == 2
    assert [g["fraction"] for g in r["near_zero"]] == [pytest.approx(2 / 5), pytest.approx(1.0)]
    clean = dataset_tie_report([seq([1.0, 2.0], [0, 0])])
    assert clean["max_tie_group"] == 1 and clean["tie_fraction"] == 0.0


def test_exported_at_top_level():
    assert t.ll_decomposition is ll_decomposition and t.dataset_tie_report is dataset_tie_report
    assert {"ll_decomposition", "dataset_tie_report"} <= set(t.__all__)

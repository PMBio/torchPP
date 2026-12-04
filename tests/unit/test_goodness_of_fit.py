"""Goodness of fit and calibration: array helpers, closed-form oracles, invariances, a calibrated model."""

import numpy as np
import pytest
import torch

import torchpp as t
from torchpp.modules.intensity import ConstantBaselineParams, ExpKernelParams
from torchpp.tpp.baseline import PoissonProcess, PoissonProcessParams
from torchpp.tpp.hawkes import ConstBaselineExpKernelHawkesProcess
from torchpp.evaluation.goodness_of_fit import (
    _select_items,
    expected_calibration_error,
    gof_time_rescaling,
    ks_pvalue,
    ks_statistic,
    mark_calibration,
    pce,
)

F64 = torch.float64


def seq(times, types):
    return t.MVEventData(torch.tensor(times, dtype=F64), torch.tensor(types))


def poisson(rates, time_scale=1.0, **kw):
    m = PoissonProcess(
        len(rates), params=PoissonProcessParams(mu=torch.tensor(rates, dtype=F64)), time_scale=time_scale, **kw
    )
    return m.double().eval()


MU = [0.7, 0.4]
ALPHA = [[0.5, 0.3], [0.2, 0.6]]
BETA = [[1.5, 2.0], [0.8, 1.2]]


def hawkes(D=2, mu=MU, alpha=ALPHA, beta=BETA, time_scale=1.0, **kw):
    m = ConstBaselineExpKernelHawkesProcess(
        D,
        baseline_params=ConstantBaselineParams(mu=torch.tensor(mu, dtype=F64)),
        kernel_params=ExpKernelParams(alpha=torch.tensor(alpha, dtype=F64), beta=torch.tensor(beta, dtype=F64)),
        time_scale=time_scale,
        **kw,
    )
    return m.double().eval()


def hawkes_cum(k, a, b, events, retained=None):
    """Closed-form Lambda_k(a, b) of the test Hawkes process along the event list ``events`` = [(t, m)]."""
    lam = MU[k] * (b - a)
    for tj, mj in events:
        al, be = ALPHA[k][mj], BETA[k][mj]
        if tj <= a:
            lam += al * (np.exp(-be * (a - tj)) - np.exp(-be * (b - tj)))
        elif tj < b:
            lam += al * (1.0 - np.exp(-be * (b - tj)))
    return lam


def ks_numpy(u):
    u = np.sort(u)
    n = len(u)
    return max(np.max(np.arange(1, n + 1) / n - u), np.max(u - np.arange(0, n) / n))


# ---------------------------------------------------------------------------
# Array helpers
# ---------------------------------------------------------------------------
def test_ks_pvalue_tabulated():
    assert ks_pvalue(0.134, 100) == pytest.approx(0.05, abs=0.005)
    n = 1_000_000
    assert ks_pvalue(1.358 / np.sqrt(n), n) == pytest.approx(0.05, abs=0.002)
    assert ks_pvalue(0.0, 50) == 1.0
    assert ks_pvalue(0.9, 100) < 1e-10


def test_ks_statistic_known_values():
    assert ks_statistic([0.5]) == pytest.approx(0.5)
    n = 10
    assert ks_statistic((np.arange(n) + 0.5) / n) == pytest.approx(0.5 / n)
    assert ks_statistic(np.zeros(4)) == pytest.approx(1.0)
    assert np.isnan(ks_statistic([]))


def test_pce_closed_forms():
    n = 1000
    assert pce((np.arange(n) + 0.5) / n) < 1e-3
    for M in (10, 50):
        assert pce(np.zeros(20), M) == pytest.approx((M - 1) / (2 * M))


def test_pce_all_ones():
    # u = 1: the empirical CDF is 0 below level 1 and 1 at level 1
    M = 50
    expected = (np.sum(np.arange(1, M) / M) + 0.0) / M
    assert pce(np.ones(10), M) == pytest.approx(expected)


def test_ece_hand_arrays():
    conf = np.array([0.95, 0.95, 0.55, 0.55])
    correct = np.array([1, 1, 1, 0])
    # bin 14: n/N=0.5, |1 - 0.95|; bin 8: n/N=0.5, |0.5 - 0.55|
    assert expected_calibration_error(conf, correct) == pytest.approx(0.05)
    # confidence 1.0 falls in the last bin
    assert expected_calibration_error([1.0, 1.0], [1, 0]) == pytest.approx(0.5)
    # perfectly calibrated single bin
    assert expected_calibration_error([0.5, 0.5], [1, 0]) == pytest.approx(0.0)
    # classwise: pool (p_k, 1{true=k}) pairs
    p = np.array([[0.95, 0.05], [0.95, 0.05]])
    y = np.array([[1, 0], [0, 1]])
    # bin 14 holds 0.95, 0.95 with acc 0.5 -> 0.45 (weight 1/2); bin 0 holds 0.05, 0.05 with acc 0.5 -> 0.45 (1/2)
    assert expected_calibration_error(p.ravel(), y.ravel()) == pytest.approx(0.45)


# ---------------------------------------------------------------------------
# Closed-form oracles on hand-written sequences
# ---------------------------------------------------------------------------
def test_poisson_u_is_exact():
    rates = [0.7, 0.4]
    model = poisson(rates)
    times = [0.3, 0.8, 1.9, 2.0, 4.5]
    types = [0, 1, 0, 0, 1]
    out = gof_time_rescaling(model, [seq(times, types)], per_type=False)
    gaps = np.diff(times)
    expected = 1 - np.exp(-sum(rates) * gaps)
    assert out["n_events"] == 4 and out["n_ties"] == 0
    # items come ordered by decreasing history length; the Poisson u depends on the gap only
    np.testing.assert_allclose(np.sort(out["u"]), np.sort(expected), atol=1e-12)
    assert out["ks_D"] == pytest.approx(ks_numpy(expected))
    assert out["mean_lambda"] == pytest.approx(np.mean(sum(rates) * gaps))


def test_hawkes_compensator_four_events():
    model = hawkes()
    times = [0.4, 0.9, 1.1, 2.0]
    types = [0, 1, 1, 0]
    events = list(zip(times, types))
    expected = []
    for i in range(1, 4):
        lam = sum(hawkes_cum(k, times[i - 1], times[i], events[:i]) for k in range(2))
        expected.append(1 - np.exp(-lam))
    out = gof_time_rescaling(model, [seq(times, types)], per_type=False)
    np.testing.assert_allclose(np.sort(out["u"]), np.sort(expected), atol=1e-10)


def test_hawkes_one_type_hand_formula():
    # D = 1: Lambda_i = mu g + sum_{j<i} alpha (exp(-beta (t_{i-1}-t_j)) - exp(-beta g))
    mu, al, be = 0.9, 0.5, 1.7
    model = ConstBaselineExpKernelHawkesProcess(
        1,
        baseline_params=ConstantBaselineParams(mu=torch.tensor([mu], dtype=F64)),
        kernel_params=ExpKernelParams(alpha=torch.tensor([[al]], dtype=F64), beta=torch.tensor([[be]], dtype=F64)),
    ).double().eval()
    ts = [0.5, 1.0, 1.4, 3.0]
    exp = []
    for i in range(1, 4):
        lam = mu * (ts[i] - ts[i - 1]) + sum(
            al * (np.exp(-be * (ts[i - 1] - ts[j])) - np.exp(-be * (ts[i] - ts[j]))) for j in range(i)
        )
        exp.append(1 - np.exp(-lam))
    out = gof_time_rescaling(model, [seq(ts, [0] * 4)])
    np.testing.assert_allclose(np.sort(out["u"]), np.sort(exp), atol=1e-10)
    # one type: the per-type residuals are the ground residuals
    assert out["per_type"]["ks_D"][0] == pytest.approx(out["ks_D"])
    assert out["per_type"]["n"][0] == 3


def test_per_type_residuals_match_path_compensator():
    model = hawkes()
    g = np.random.default_rng(3)
    seqs, raw = [], []
    for _ in range(12):
        n = 14
        tm = np.cumsum(g.uniform(0.05, 0.8, n))
        ty = g.integers(0, 2, n)
        seqs.append(seq(tm.tolist(), ty.tolist()))
        raw.append((tm, ty))
    out = gof_time_rescaling(model, seqs)["per_type"]
    for k in range(2):
        resid = []
        for tm, ty in raw:
            ev = list(zip(tm, ty))
            own = [(s, i) for i, (s, m) in enumerate(ev) if m == k]
            for (s0, _), (s1, i1) in zip(own[:-1], own[1:]):
                resid.append(1 - np.exp(-hawkes_cum(k, s0, s1, [e for e in ev if e[0] < s1])))
        assert out["n"][k] == len(resid)
        assert out["ks_D"][k] == pytest.approx(ks_numpy(np.array(resid)), abs=1e-9)
    assert out["pooled_n"] == out["n"][0] + out["n"][1]


def test_ties_excluded_and_counted():
    model = poisson([1.0])
    out = gof_time_rescaling(model, [seq([0.5, 1.0, 1.0, 2.0], [0, 0, 0, 0])], per_type=False)
    assert out["n_ties"] == 1 and out["n_events"] == 2
    assert out["tie_fraction"] == pytest.approx(1 / 3)
    np.testing.assert_allclose(np.sort(out["u"]), np.sort(1 - np.exp(-np.array([0.5, 1.0]))), atol=1e-12)
    assert out["ks_D_with_ties"] != out["ks_D"]


def test_origin_scores_first_event():
    model = poisson([0.5, 0.5], token_roles=t.TokenRoles(has_origin=True))
    out = gof_time_rescaling(model, [seq([0.6, 1.0], [0, 1])], per_type=False)
    np.testing.assert_allclose(np.sort(out["u"]), np.sort(1 - np.exp(-np.array([0.6, 0.4]))), atol=1e-12)


def test_ignored_types_bridge_to_previous_retained_event():
    model = hawkes()
    times = [0.4, 0.9, 1.1, 2.0, 2.6]
    types = [0, 1, 1, 0, 1]
    events = list(zip(times, types))
    roles = t.TokenRoles(ignored_types=(1,))
    out = gof_time_rescaling(model, [seq(times, types)], per_type=False, roles=roles)
    # targets of type 0 are items idx 3 only; Lambda over retained type 0 with the full history
    # the clock runs from the previous retained event (type 0 at 0.4), not from the ignored one at 1.1
    expected = 1 - np.exp(-hawkes_cum(0, times[0], times[3], events[:3]))
    assert out["n_events"] == 1
    assert out["u"][0] == pytest.approx(expected, abs=1e-10)


def test_subsample_matches_paper_selection():
    model = hawkes()
    g = np.random.default_rng(5)
    seqs = [seq(np.cumsum(g.uniform(0.1, 1, 12)).tolist(), g.integers(0, 2, 12).tolist()) for _ in range(8)]
    full = gof_time_rescaling(model, seqs, per_type=False)
    sub = gof_time_rescaling(model, seqs, max_events=30, seed=0, per_type=True)
    sel = np.sort(np.random.default_rng(0).choice(full["n_events"], size=30, replace=False))
    np.testing.assert_allclose(sub["u"], full["u"][sel], atol=1e-12)
    assert sub["per_type"] is None and "subset" in sub["per_type_reason"]


def test_density_model_has_no_per_type():
    from helpers import create_model

    model = create_model("intensity_free", 3).eval()
    out = gof_time_rescaling(model, [seq([0.2, 0.5, 0.9, 1.5], [0, 1, 2, 0])])
    assert out["per_type"] is None and "density" in out["per_type_reason"]
    assert np.isfinite(out["ks_D"]) and out["n_events"] == 3
    marks = mark_calibration(model, [seq([0.2, 0.5, 0.9, 1.5], [0, 1, 2, 0])])
    assert marks["n_events"] == 3


# ---------------------------------------------------------------------------
# Invariance, calibration, misspecification
# ---------------------------------------------------------------------------
def _random_seqs(scale=1.0, n=10, seed=7, D=2):
    g = np.random.default_rng(seed)
    return [
        seq((scale * np.cumsum(g.uniform(0.05, 0.9, 10))).tolist(), g.integers(0, D, 10).tolist()) for _ in range(n)
    ]


def test_time_scale_invariance():
    c = 7.3
    a = hawkes(time_scale=1.0)
    b = hawkes(time_scale=c)
    ra = gof_time_rescaling(a, _random_seqs(1.0))
    rb = gof_time_rescaling(b, _random_seqs(c))
    np.testing.assert_allclose(ra["u"], rb["u"], atol=1e-6)
    for key in ("ks_D", "pce", "mean_lambda", "var_lambda", "ks_pvalue"):
        assert ra[key] == pytest.approx(rb[key], abs=1e-6)
    assert ra["per_type"]["pooled_ks_D"] == pytest.approx(rb["per_type"]["pooled_ks_D"], abs=1e-6)
    ma = mark_calibration(a, _random_seqs(1.0))
    mb = mark_calibration(b, _random_seqs(c))
    for key, va in ma.items():
        assert va == pytest.approx(mb[key], abs=1e-6), key


def test_calibrated_model_on_own_samples():
    torch.manual_seed(1)
    model = t.create_model("const_exp_hawkes", 3, seed=0).eval()
    first = t.MVEventData(torch.tensor([0.1], dtype=F64), torch.tensor([0]))
    seqs = [model.sample(first, num_steps=6)[0] for _ in range(300)]
    out = gof_time_rescaling(model, seqs)
    n = out["n_events"]
    assert n == 1800 and out["n_ties"] == 0
    assert out["ks_D"] < 1.5 * 1.36 / np.sqrt(n)
    assert out["pce"] < 0.03
    assert abs(out["mean_lambda"] - 1.0) < 0.1
    assert len(out["qq"]) == 200
    marks = mark_calibration(model, seqs)
    assert marks["top_label_ece"] < 0.06 and marks["classwise_ece"] < 0.06
    assert marks["marginal_top_label_ece"] is not None


def test_misspecified_poisson_has_large_ks():
    g = np.random.default_rng(0)
    rate = 0.8
    seqs = [seq(np.cumsum(g.exponential(1 / rate, 20)).tolist(), [0] * 20) for _ in range(30)]
    good = gof_time_rescaling(poisson([rate]), seqs, per_type=False)
    bad = gof_time_rescaling(poisson([5 * rate]), seqs, per_type=False)
    assert good["ks_D"] < 0.1
    assert bad["ks_D"] > 0.4 and bad["ks_pvalue"] < 1e-6 and bad["pce"] > 0.2


# ---------------------------------------------------------------------------
# Agreement with the paper's calibration script (functions copied from paper/calibration/run_calibration.py on the neurips2026 branch)
# ---------------------------------------------------------------------------
def _paper_ks_uniform(u):
    u = np.sort(np.clip(u, 0.0, 1.0))
    n = u.size
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - u), np.max(u - (i - 1) / n)))


def _paper_top_label_ece(conf, correct, nbins=15):
    edges = np.linspace(0.0, 1.0, nbins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, nbins - 1)
    N = conf.size
    ece = 0.0
    for b in range(nbins):
        m = idx == b
        c = int(m.sum())
        if c == 0:
            continue
        ece += (c / N) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return float(ece)


class _PaperClasswise:
    def __init__(self, nbins=15):
        self.nbins = nbins
        self.edges = np.linspace(0.0, 1.0, nbins + 1)
        self.sum_p = np.zeros(nbins)
        self.sum_y = np.zeros(nbins)
        self.cnt = np.zeros(nbins, dtype=np.int64)

    def update(self, probs, onehot):
        p = probs.reshape(-1)
        y = onehot.reshape(-1)
        idx = np.clip(np.digitize(p, self.edges) - 1, 0, self.nbins - 1)
        np.add.at(self.sum_p, idx, p)
        np.add.at(self.sum_y, idx, y)
        np.add.at(self.cnt, idx, 1)

    def ece(self):
        N = self.cnt.sum()
        ece = 0.0
        for b in range(self.nbins):
            if self.cnt[b] > 0:
                ece += (self.cnt[b] / N) * abs(self.sum_y[b] / self.cnt[b] - self.sum_p[b] / self.cnt[b])
        return float(ece)


def test_agrees_with_paper_script():
    torch.manual_seed(2)
    model = t.create_model("const_exp_hawkes", 3, seed=1).eval()
    first = t.MVEventData(torch.tensor([0.1], dtype=F64), torch.tensor([0]))
    seqs = [model.sample(first, num_steps=5)[0] for _ in range(40)]
    from torchpp.evaluation.next_event import _build_prediction_items

    items = _build_prediction_items(seqs, None)
    u, conf, correct = [], [], []
    cw = _PaperClasswise()
    for it in items:
        batch = t.BatchedMVEventData(mv_events=[it["history"]])
        tt = torch.tensor([float(it["target_time"])], dtype=F64)
        with torch.no_grad():
            logS = model.survival_time(tt, batch, log=True)
            p = model.prob_mark_given_time(tt, batch, log=False).double().numpy()
        u.append(float(-torch.expm1(logS.double())[0]))
        conf.append(p.max(axis=1)[0])
        correct.append(float(p.argmax(axis=1)[0] == int(it["target_type"])))
        oh = np.zeros_like(p)
        oh[0, int(it["target_type"])] = 1.0
        cw.update(p, oh)
    out = gof_time_rescaling(model, seqs, per_type=False)
    marks = mark_calibration(model, seqs, marginal=False)
    assert out["ks_D"] == pytest.approx(_paper_ks_uniform(np.array(u)), abs=1e-6)
    assert marks["top_label_ece"] == pytest.approx(_paper_top_label_ece(np.array(conf), np.array(correct)), abs=1e-6)
    assert marks["classwise_ece"] == pytest.approx(cw.ece(), abs=1e-6)
    assert marks["top1_accuracy"] == pytest.approx(np.mean(correct))


# ---------------------------------------------------------------------------
# Mark metrics on a model with known probabilities
# ---------------------------------------------------------------------------
def test_mark_metrics_poisson():
    # p(m | t, H) = mu_m / sum(mu) regardless of history: type 0 is always predicted.
    model = poisson([0.6, 0.3, 0.1])
    types = [0, 0, 1, 2, 0, 1]
    out = mark_calibration(model, [seq(np.arange(1, 7).astype(float).tolist(), types)], marginal=False)
    targets = types[1:]  # [0, 1, 2, 0, 1]
    assert out["n_events"] == 5
    assert out["top1_accuracy"] == pytest.approx(2 / 5)
    # ranks of true type under the order 0 > 1 > 2
    ranks = {0: 1, 1: 2, 2: 3}
    assert out["mrr"] == pytest.approx(np.mean([1 / ranks[m] for m in targets]))
    # F1: type 0: tp=2, support 2, predicted 5 -> 4/7; types 1, 2 never predicted -> 0
    assert out["macro_f1"] == pytest.approx((4 / 7) / 3)
    assert out["n_types_excluded_macro_f1"] == 0
    assert out["top_label_ece"] == pytest.approx(abs(2 / 5 - 0.6))


def test_macro_f1_excludes_absent_types():
    model = poisson([0.6, 0.3, 0.1])
    out = mark_calibration(model, [seq([1.0, 2.0, 3.0], [0, 0, 1])], marginal=False)
    assert out["n_types_excluded_macro_f1"] == 1


# ---------------------------------------------------------------------------
# Context and ignored types, determinism, tie flags
# ---------------------------------------------------------------------------
def test_plain_u_unchanged():
    out = gof_time_rescaling(hawkes(), [seq([0.4, 0.9, 1.1, 2.0], [0, 1, 1, 0])], per_type=False)
    np.testing.assert_allclose(
        out["u"], [0.9001861043611693, 0.4101953318329048, 0.5851145058034448], rtol=0, atol=1e-13
    )


@pytest.mark.parametrize("kind", ["ignored_types", "context_types"])
def test_superposed_poisson_true_model_is_calibrated(kind):
    g = np.random.default_rng(0)
    seqs = [
        seq(np.cumsum(g.exponential(0.5, 40)).tolist(), g.integers(0, 2, 40).tolist()) for _ in range(100)
    ]
    model = poisson([1.0, 1.0])
    out = gof_time_rescaling(model, seqs, roles=t.TokenRoles(**{kind: (1,)}))
    bound = 1.5 * 1.36 / np.sqrt(out["n_events"])
    assert out["ks_D"] < bound
    assert abs(out["mean_lambda"] - 1.0) < 0.1
    assert out["per_type"]["ks_D"][0] < 1.5 * 1.36 / np.sqrt(out["per_type"]["n"][0])
    assert list(out["per_type"]["n"]) == [0]


def test_context_window_enters_per_type_sum():
    model = hawkes()
    times, types = [0.3, 0.8, 1.2, 2.0], [0, 1, 1, 0]
    ev = list(zip(times, types))
    out = gof_time_rescaling(model, [seq(times, types)], roles=t.TokenRoles(context_types=(1,)))
    # type 0 events at 0.3 and 2.0; the window (1.2, 2.0] and the ones ending at the context events count
    r = hawkes_cum(0, times[0], times[3], ev[:3])
    assert out["per_type"]["n"][0] == 1
    assert out["per_type"]["ks_D"][0] == pytest.approx(ks_numpy(np.array([1 - np.exp(-r)])), abs=1e-10)


def test_cumulative_intensity_is_deterministic():
    model = t.create_model("inhibitive_const_exp_hawkes", 2, seed=0).eval()
    assert model.ci_config.rule != "trapezoidal"
    g = np.random.default_rng(1)
    seqs = [seq(np.cumsum(g.uniform(0.1, 1, 8)).tolist(), g.integers(0, 2, 8).tolist()) for _ in range(4)]
    runs = []
    for s in (0, 1):
        torch.manual_seed(s)
        runs.append(gof_time_rescaling(model, seqs, roles=t.TokenRoles(ignored_types=(1,))))
    assert runs[0]["per_type"] == runs[1]["per_type"]
    np.testing.assert_array_equal(runs[0]["u"], runs[1]["u"])


def test_tie_flag_from_full_sequence_density_model():
    from helpers import create_model

    model = create_model("intensity_free", 3).eval()
    sequences = [seq([0.2, 0.5, 0.5, 0.9], [0, 1, 2, 0])]
    items = _select_items(model, sequences, None, None, 0)[0]
    flags = sorted((float(it["target_time"]), it["tie"]) for it in items)
    assert [f for _, f in flags] == [False, True, False]


@pytest.mark.parametrize("types", [[0, 1, 0, 0], [0, 0, 1, 0]])
def test_density_model_tied_context_event_counts_its_window_once(types):
    from helpers import create_model

    model = create_model("intensity_free", 2).eval().double()
    times = [0.2, 0.5, 0.5, 0.9]

    def lam(target, history_times, history_types):
        h = t.MVEventData(torch.tensor(history_times, dtype=F64), torch.tensor(history_types))
        batch = t.BatchedMVEventData(mv_events=[h])
        with torch.no_grad():
            return float(-model.survival_time(torch.tensor([target], dtype=F64), batch, log=True))

    out = gof_time_rescaling(model, [seq(times, types)], roles=t.TokenRoles(context_types=(1,)), per_type=False)
    # the windows (0.2, 0.5] and (0.5, 0.9] each enter the path sum once, however the tie is ordered
    want = [lam(0.5, [0.2], [0]), lam(0.9, [0.2, 0.5, 0.5], types[:3])]
    assert out["n_events"] == 2 and out["n_ties"] == 0
    np.testing.assert_allclose(np.sort(-np.log1p(-out["u"])), np.sort(want), rtol=1e-9)


def test_density_model_scored_tie_with_context_types_has_zero_u(monkeypatch):
    from helpers import create_model
    import torchpp.evaluation.goodness_of_fit as gof

    model = create_model("intensity_free", 2).eval().double()
    seen = []
    real = gof.ks_statistic
    monkeypatch.setattr(gof, "ks_statistic", lambda u: (seen.append(np.array(u)), real(u))[1])
    s = seq([0.2, 0.5, 0.5, 0.9, 1.2], [0, 0, 0, 1, 0])
    out = gof_time_rescaling(model, [s], roles=t.TokenRoles(context_types=(1,)), per_type=False)
    assert out["n_ties"] == 1
    with_ties = seen[-1]
    assert len(with_ties) == 3 and np.sum(with_ties == 0.0) == 1 and np.all(with_ties[:2] > 0)


def test_compiled_model_gives_same_gof_as_plain_model():
    model = hawkes()
    compiled = torch.compile(model, backend="eager")
    seqs = [seq([0.4, 0.9, 1.1, 2.0, 2.6], [0, 1, 1, 0, 1]), seq([0.3, 0.8, 1.5], [1, 0, 1])]
    roles = t.TokenRoles(ignored_types=(1,))
    for kw in ({}, {"roles": roles}):
        a = gof_time_rescaling(model, seqs, **kw)
        b = gof_time_rescaling(compiled, seqs, **kw)
        assert a["per_type"] is not None and b["per_type"] is not None
        assert b["ks_D"] == pytest.approx(a["ks_D"], abs=1e-12)
        assert b["per_type"] == a["per_type"]


def test_mark_calibration_return_bins():
    model = hawkes()
    rng = np.random.default_rng(0)
    times = np.sort(rng.uniform(0, 20, 40))
    types = rng.integers(0, 2, 40)
    s = seq(times.tolist(), types.tolist())
    base = mark_calibration(model, [s], marginal=False, num_bins=5)
    assert "bins" not in base
    out = mark_calibration(model, [s], marginal=False, num_bins=5, return_bins=True)
    b = out["bins"]
    assert b["edges"].shape == (6,) and b["count"].shape == b["confidence"].shape == b["accuracy"].shape == (5,)
    assert b["count"].sum() == out["n_events"]
    used = b["count"] > 0
    ece = float((b["count"][used] * np.abs(b["accuracy"][used] - b["confidence"][used])).sum() / b["count"].sum())
    assert ece == pytest.approx(out["top_label_ece"])
    assert out["top_label_ece"] == pytest.approx(base["top_label_ece"])

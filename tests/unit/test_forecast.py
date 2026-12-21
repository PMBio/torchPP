"""Long-horizon forecasting evaluation: scoring rules, cuts, leakage and end-to-end oracles."""

import math

import numpy as np
import pytest
import torch

import torchpp as t
from torchpp.data.synthetic import MV_HAWKES_BETA, MV_HAWKES_G, MV_HAWKES_MU, simulate_mv_hawkes
from torchpp.modules.intensity import ConstantBaselineParams, ExpKernelParams
from torchpp.tpp import PoissonProcess, SamplingConfig
from torchpp.tpp.baseline import PoissonProcessParams
from helpers import const_exp_hawkes
from torchpp.evaluation.forecast import (
    ForecastRecord,
    _metrics_from_records,
    auroc,
    crps_fair,
    forecast_metrics,
    forecast_samples,
)

pytestmark = pytest.mark.unit


def _poisson(mu, scale=1.0, terminating=False):
    p = PoissonProcessParams(mu=torch.tensor(mu, dtype=torch.float64))
    return PoissonProcess(params=p, time_scale=scale, terminating=terminating).eval()


def _hawkes(mu, alpha, beta):
    mu, alpha = np.atleast_1d(mu), np.atleast_2d(alpha)
    beta = np.broadcast_to(np.asarray(beta, dtype=float), alpha.shape)
    D = len(mu)
    return const_exp_hawkes(
        D,
        baseline_params=ConstantBaselineParams(mu=torch.tensor(mu, dtype=torch.float64)),
        kernel_params=ExpKernelParams(
            alpha=torch.tensor(alpha, dtype=torch.float64), beta=torch.tensor(np.array(beta), dtype=torch.float64)
        ),
    ).eval()


def _poisson_data(mu, T, n, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ts, ks = [], []
        for k, m in enumerate(mu):
            c = rng.poisson(m * T)
            ts.append(rng.uniform(0, T, c))
            ks.append(np.full(c, k))
        tt, kk = np.concatenate(ts), np.concatenate(ks)
        o = np.argsort(tt)
        out.append(t.MVEventData(torch.tensor(tt[o] * scale), torch.tensor(kk[o]).long(), T_obs=T * scale))
    return out


def _seq(times, types, T_obs=None):
    return t.MVEventData(torch.tensor(times, dtype=torch.float64), torch.tensor(types).long(), T_obs=T_obs)


# --------------------------------------------------------------------------- scoring rules


def _norm_crps(mu, sigma, y):
    z = (y - mu) / sigma
    Phi = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    phi = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    return sigma * (z * (2 * Phi - 1) + 2 * phi - 1 / math.sqrt(math.pi))


def _se_check(vals, truth):
    se = vals.std(ddof=1) / math.sqrt(len(vals))
    assert abs(vals.mean() - truth) < 3 * se, (vals.mean(), truth, se)


def test_fair_crps_normal_closed_form_and_large_sample():
    rng = np.random.default_rng(0)
    y = 0.7
    big = crps_fair(rng.normal(size=(1, 20000)), np.array([y]))[0]
    assert abs(big - _norm_crps(0, 1, y)) < 0.01
    vals = crps_fair(rng.normal(size=(2000, 5)), np.full(2000, y))
    _se_check(vals, _norm_crps(0, 1, y))  # unbiased even at S=5


def _pois_cdf(lam, n):
    return np.cumsum([math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1)) for k in range(n)])


def _pois_crps(lam, y, nmax=200):
    F = _pois_cdf(lam, nmax)
    return float(((F - (np.arange(nmax) >= y)) ** 2).sum())


def test_fair_crps_poisson_closed_form_and_plugin_bias():
    rng = np.random.default_rng(1)
    lam, y, S, R = 3.0, 5, 5, 4000
    X = rng.poisson(lam, size=(R, S)).astype(float)
    truth = _pois_crps(lam, y)
    _se_check(crps_fair(X, np.full(R, float(y))), truth)
    # the plug-in form (pair term / 2 S^2) is biased at S=5
    xs = np.sort(X, axis=1)
    pair = np.abs(xs[:, :, None] - xs[:, None, :]).sum((1, 2))
    plug = np.abs(xs - y).mean(1) - pair / (2 * S * S)
    se = plug.std(ddof=1) / math.sqrt(R)
    assert abs(plug.mean() - truth) > 3 * se


def test_integer_crps_equals_ranked_probability_score():
    rng = np.random.default_rng(2)
    S = 7
    for _ in range(20):
        x = rng.poisson(2.0, size=S)
        y = int(rng.poisson(2.0))
        n = np.arange(0, 40)
        F = (x[:, None] <= n).mean(0)
        rps = ((F - (y <= n)) ** 2).sum()
        # empirical-CDF RPS is the plug-in CRPS; the fair one removes sum F(1-F)/(S-1)
        expect = rps - (F * (1 - F)).sum() / (S - 1)
        assert crps_fair(x[None].astype(float), np.array([float(y)]))[0] == pytest.approx(expect, abs=1e-12)


def test_capped_exponential_crps_numerical_integral():
    rng = np.random.default_rng(3)
    mu, h = 0.8, 2.0
    for y in (0.3, h):  # an observed event time and the censored value
        grid = np.linspace(0, h, 200001)
        F = 1 - np.exp(-mu * grid)
        f = (F - (grid >= y)) ** 2
        truth = float(((f[1:] + f[:-1]) / 2 * np.diff(grid)).sum())
        X = np.minimum(rng.exponential(1 / mu, size=(4000, 6)), h)
        _se_check(crps_fair(X, np.full(4000, y)), truth)


def test_auroc_matches_pair_counting_with_ties():
    rng = np.random.default_rng(4)
    for _ in range(10):
        n = 60
        y = rng.random(n) < 0.4
        s = rng.integers(0, 6, size=n).astype(float) / 5
        pos, neg = s[y], s[~y]
        brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
        assert auroc(y, s) == pytest.approx(brute, abs=1e-12)
    assert auroc(np.array([1, 0, 1, 0]), np.array([0.9, 0.1, 0.4, 0.4])) == pytest.approx(0.875)
    assert math.isnan(auroc(np.ones(4), np.arange(4.0)))


# --------------------------------------------------------------------------- metrics on constructed records


def _rec(index, hist_types, truth_types, samples_types, h=1.0):
    hist = _seq(np.arange(1, len(hist_types) + 1, dtype=float), hist_types, T_obs=float(len(hist_types)))
    tc = float(len(hist_types))
    return ForecastRecord(
        index=index,
        t_cut=tc,
        horizon=h,
        history=hist,
        truth_times=tc + 0.5 * np.ones(len(truth_types)),
        truth_types=np.array(truth_types, dtype=int),
        sample_times=[tc + 0.4 * np.ones(len(s)) for s in samples_types],
        sample_types=[np.array(s, dtype=int) for s in samples_types],
        capped=[False] * len(samples_types),
    )


def test_macro_auroc_excludes_single_class_types_and_counts_included():
    # type 2 never occurs in the windows -> single class
    recs = [
        _rec(0, [0], [0], [[0], [0], [1]]),
        _rec(1, [0], [1], [[1], [0], [1]]),
        _rec(2, [0], [], [[], [0], []]),
    ]
    out = _metrics_from_records(
        recs, 3, np.ones(3, bool), terminating=False, auroc_score="prob", min_positives=1
    )
    assert out["auroc_n_types"] == 2 and out["auroc_excluded_types"] == [2]
    assert np.isnan(out["auroc_per_type"][2])
    assert out["auroc_macro"] == pytest.approx(np.nanmean(out["auroc_per_type"]))


def test_terminating_drops_types_already_in_history():
    # type 0 is in every history: its pairs must not enter any metric
    recs = [
        _rec(0, [0], [1], [[1], [1], [0]]),
        _rec(1, [0], [], [[], [1], []]),
        _rec(2, [1], [0], [[0], [0], [1]]),
        _rec(3, [1], [], [[0], [], []]),
    ]
    kw = dict(auroc_score="prob", min_positives=1)
    term = _metrics_from_records(recs, 2, np.ones(2, bool), terminating=True, **kw)
    free = _metrics_from_records(recs, 2, np.ones(2, bool), terminating=False, **kw)
    assert term["n_pairs"] == 4 and free["n_pairs"] == 8
    # type 0 is at risk only in sequences 2, 3 (histories {1}); hand-computed AUROC of p(0 occurs)
    # seq2: y=1, p=2/3 ; seq3: y=0, p=1/3 -> AUROC 1
    assert term["auroc_per_type"][0] == pytest.approx(1.0)
    # type 1 at risk in sequences 0, 1: seq0 y=1 p=2/3, seq1 y=0 p=1/3 -> 1
    assert term["auroc_per_type"][1] == pytest.approx(1.0)


def test_count_crps_hand_value():
    # counts {0, 1, 1} vs truth 2: mean|x-y| = 4/3, ordered pair sum 4 -> 4/3 - 4/(2*3*2) = 1
    # first times {h=1, 0.4, 0.4} vs truth 0.5: mean|x-y| = 0.7/3, 2.4/12 = 0.2 -> 1/30
    r = _rec(0, [0], [0, 0], [[], [0], [0]], h=1.0)
    out = _metrics_from_records([r], 1, np.ones(1, bool), terminating=False, auroc_score="prob", min_positives=1)
    assert out["count_crps_mean"] == pytest.approx(1.0)
    assert out["count_crps_total"] == pytest.approx(1.0)
    assert out["first_crps_mean"] == pytest.approx(1 / 30)
    assert out["first_crps_over_h_mean"] == pytest.approx(1 / 30)


# --------------------------------------------------------------------------- cut protocol


def test_cut_protocol_eligibility_ties_and_window():
    h = 4.0
    seqs = [
        _seq([1.0, 2.0, 2.0, 2.5, 5.0], [0, 1, 0, 1, 0], T_obs=2.0 + h),  # t_lo = t_hi = 2.0
        _seq([1.0, 2.0], [0, 1]),  # T_end = 2 < t_lo + h
        _seq([1.0, 9.0], [0, 1]),  # eligible, cut in [1, 5]
    ]
    model = _poisson([0.5, 0.5])
    recs = forecast_samples(model, seqs, horizon=h, num_samples=3, min_context=2, seed=1)
    assert [r.index for r in recs] == [0]
    r = recs[0]
    assert r.t_cut == 2.0
    assert len(r.history.time_points) == 3 and float(r.history.T_obs) == 2.0  # tie group at t_cut in history
    assert r.truth_times.tolist() == [2.5, 5.0]  # window is (t_cut, t_cut + h]
    recs = forecast_samples(model, seqs, horizon=h, num_samples=3, min_context=1, seed=1)
    assert [r.index for r in recs] == [0, 2]
    assert all(1.0 <= r.t_cut <= 5.0 for r in recs if r.index == 2)
    ev = forecast_samples(model, seqs, horizon=h, num_samples=2, min_context=1, seed=1, cut="event")
    assert all(r.t_cut in (1.0, 2.0) for r in ev)
    for bad in (dict(horizon=0.0), dict(horizon=1.0, cut="x")):
        with pytest.raises(ValueError):
            forecast_samples(model, seqs, **bad)


def test_samples_lie_in_window_and_are_native_units():
    scale = 0.2
    model = _poisson([0.4, 0.4], scale=scale)
    seqs = _poisson_data([0.4 / scale] * 2, T=50.0, n=5, seed=0)
    for r in forecast_samples(model, seqs, horizon=3.0, num_samples=4, seed=0):
        for ts in r.sample_times:
            assert np.all((ts > r.t_cut) & (ts <= r.t_cut + 3.0))


# --------------------------------------------------------------------------- leakage and determinism


def test_no_leakage_of_events_after_the_cut():
    h = 3.0
    model = _hawkes([0.3, 0.2], [[0.4, 0.2], [0.3, 0.3]], 1.5)
    a = _seq([0.5, 1.0, 1.2, 4.0, 4.5, 5.5, 8.0], [0, 1, 0, 1, 1, 0, 0], T_obs=9.0)
    b = _seq([0.5, 1.0, 1.2, 4.2, 4.4, 6.5, 7.9], [0, 1, 0, 0, 0, 1, 1], T_obs=9.0)
    ra = forecast_samples(model, [a], horizon=h, num_samples=5, min_context=3, seed=3)[0]
    rb = forecast_samples(model, [b], horizon=h, num_samples=5, min_context=3, seed=3)[0]
    assert ra.t_cut == rb.t_cut < 6.0
    assert ra.t_cut + 1e-9 < 4.0  # the altered events lie after the cut
    assert torch.equal(ra.history.time_points, rb.history.time_points)
    for xa, xb in zip(ra.sample_times, rb.sample_times):
        assert np.array_equal(xa, xb)
    for xa, xb in zip(ra.sample_types, rb.sample_types):
        assert np.array_equal(xa, xb)
    assert not np.array_equal(ra.truth_types, rb.truth_types) or not np.array_equal(ra.truth_times, rb.truth_times)


def test_determinism_and_seed_sensitivity():
    model = _poisson([0.5, 0.3])
    seqs = _poisson_data([0.5, 0.3], T=30.0, n=12, seed=1)
    kw = dict(horizon=3.0, num_samples=10)
    m1 = forecast_metrics(model, seqs, seed=5, **kw)
    m2 = forecast_metrics(model, seqs, seed=5, **kw)
    m3 = forecast_metrics(model, seqs, seed=6, **kw)
    assert m1["count_crps_mean"] == m2["count_crps_mean"]
    assert np.array_equal(m1["per_sequence"]["count_crps_total"], m2["per_sequence"]["count_crps_total"])
    assert m1["count_crps_mean"] != m3["count_crps_mean"]
    for key in ("estimator", "sampling_mode", "n_eligible", "horizon", "cut"):
        assert key in m1


# --------------------------------------------------------------------------- end-to-end oracles


def test_homogeneous_poisson_end_to_end_matches_closed_forms():
    mu, h = [0.5, 0.25], 2.0
    model = _poisson(mu)
    seqs = _poisson_data(mu, T=30.0, n=250, seed=0)
    out = forecast_metrics(model, seqs, horizon=h, num_samples=30, seed=0)
    assert out["n_eligible"] == 250
    # E_y CRPS(F, y) for y ~ F equals sum_n F(n) (1 - F(n))
    def exp_count(lam):
        F = _pois_cdf(lam, 120)
        return float((F * (1 - F)).sum())

    def exp_first(m):  # int_0^h F (1 - F) dx, F = 1 - exp(-m x)
        return (1 - math.exp(-m * h)) / m - (1 - math.exp(-2 * m * h)) / (2 * m)

    per_seq = out["per_sequence"]["count_crps_mean"]
    truth = np.mean([exp_count(m * h) for m in mu])
    se = per_seq.std(ddof=1) / math.sqrt(len(per_seq))
    assert abs(out["count_crps_mean"] - truth) < 4 * se
    se_f = out["per_sequence"]["first_crps_mean"].std(ddof=1) / math.sqrt(len(per_seq))
    assert abs(out["first_crps_mean"] - np.mean([exp_first(m) for m in mu])) < 4 * se_f
    assert abs(out["first_crps_over_h_mean"] * h - out["first_crps_mean"]) < 1e-12
    assert 0.3 < out["auroc_macro"] < 0.7  # no signal beyond the common rate


@pytest.mark.parametrize("mode", ["inversion", "thinning"])
def test_exp_hawkes_window_count_matches_branching_closed_form(mode):
    mu, alpha, beta, h = 0.5, 0.5, 2.0, 6.0
    model = _hawkes([mu], [[alpha]], beta)
    ev = [1.0, 1.4, 2.0]
    t_c = 2.0
    seq = _seq(ev, [0, 0, 0], T_obs=t_c + h)  # one eligible cut at exactly t_c
    S = 500
    recs = forecast_samples(
        model, [seq], horizon=h, num_samples=S, min_context=3, seed=0, sampling_config=SamplingConfig(mode=mode)
    )
    counts = np.array([len(x) for x in recs[0].sample_times], dtype=float)
    lam0 = mu + sum(alpha * beta * math.exp(-beta * (t_c - e)) for e in ev)
    kappa = beta * (1 - alpha)
    m_inf = mu / (1 - alpha)
    truth = m_inf * h + (lam0 - m_inf) * (1 - math.exp(-kappa * h)) / kappa
    se = counts.std(ddof=1) / math.sqrt(S)
    assert abs(counts.mean() - truth) < 4 * se, (counts.mean(), truth, se)
    # without feedback of sampled events the mean would be the inhomogeneous-Poisson one
    no_feedback = mu * h + (lam0 - mu) * (1 - math.exp(-beta * h)) / beta
    assert truth - no_feedback > 6 * se


def test_scale_invariance_of_counts_and_first_time():
    c, h = 7.0, 2.0
    base = _poisson([0.5, 0.25])
    scaled = _poisson([0.5, 0.25], scale=c)  # native rate mu / c
    seqs = _poisson_data([0.5, 0.25], T=20.0, n=15, seed=2)
    seqs_c = _poisson_data([0.5, 0.25], T=20.0, n=15, seed=2, scale=c)
    a = forecast_metrics(base, seqs, horizon=h, num_samples=12, seed=4)
    b = forecast_metrics(scaled, seqs_c, horizon=h * c, num_samples=12, seed=4)
    assert a["count_crps_total"] == pytest.approx(b["count_crps_total"], rel=1e-9)
    assert a["auroc_macro"] == pytest.approx(b["auroc_macro"], abs=1e-12)
    assert b["first_crps_mean"] == pytest.approx(c * a["first_crps_mean"], rel=1e-6)
    assert b["first_crps_over_h_mean"] == pytest.approx(a["first_crps_over_h_mean"], rel=1e-6)


def test_terminating_model_uses_thinning_and_scores_at_risk_types_only():
    model = _poisson([0.5, 0.4, 0.3], terminating=True)
    seqs = [_seq([0.5, 1.0], [0, 1], T_obs=10.0), _seq([0.2, 0.8], [2, 0], T_obs=10.0)]
    out = forecast_metrics(model, seqs, horizon=3.0, num_samples=8, seed=0, min_context=2)
    assert out["sampling_mode"] == "thinning"
    assert out["n_pairs"] == 2  # one type left per sequence
    r = forecast_samples(model, seqs, horizon=3.0, num_samples=8, seed=0, min_context=2)
    for rec in r:
        for ty in rec.sample_types:
            assert len(set(ty.tolist())) == len(ty)  # no type twice
            assert not set(ty.tolist()) & set(rec.history.event_types.tolist())


def test_true_model_beats_misspecified_on_mv_hawkes_data():
    data = simulate_mv_hawkes(num_sequences=30, T=30.0, seed=11)
    true = _hawkes(MV_HAWKES_MU, MV_HAWKES_G, MV_HAWKES_BETA)
    wrong = _hawkes(MV_HAWKES_MU * 3.0, MV_HAWKES_G, MV_HAWKES_BETA)
    kw = dict(horizon=6.0, num_samples=12, seed=0, min_context=2, sampling_config=SamplingConfig(mode="thinning"))
    a = forecast_metrics(true, data.sequences, **kw)
    b = forecast_metrics(wrong, data.sequences, **kw)
    d = a["per_sequence"]["count_crps_total"] - b["per_sequence"]["count_crps_total"]
    rng = np.random.default_rng(0)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    assert a["count_crps_total"] < b["count_crps_total"]
    assert np.percentile(boots, 97.5) < 0
    assert a["n_eligible"] == len(d) > 15


def test_forecast_exports_and_input_checks():
    assert callable(t.forecast_metrics) and callable(t.forecast_samples)
    with pytest.raises(ValueError):
        forecast_metrics(_poisson([0.5]), [_seq([1.0, 2.0], [0, 0], T_obs=9.0)], horizon=1.0, num_samples=1)


# --------------------------------------------------------------------------- count curve, OTD, cuts, standard errors


def _rec_at(index, truth, samples, h=1.0, t_cut=5.0, hist_types=(0,)):
    """Record with explicit window events given as (relative time, type) lists."""
    hist = _seq(np.arange(1, len(hist_types) + 1, dtype=float), list(hist_types), T_obs=t_cut)

    def split(ev):
        return (
            t_cut + np.array([e[0] for e in ev], dtype=float),
            np.array([e[1] for e in ev], dtype=int),
        )

    tt, ty = split(truth)
    ss = [split(s) for s in samples]
    return ForecastRecord(
        index=index,
        t_cut=t_cut,
        horizon=h,
        history=hist,
        truth_times=tt,
        truth_types=ty,
        sample_times=[s[0] for s in ss],
        sample_types=[s[1] for s in ss],
        capped=[False] * len(ss),
    )


def _mfr(recs, D=1, **kw):
    args = dict(terminating=False, auroc_score="prob", min_positives=1, curve_grid=2, otd_insert_cost=1.0, otd_delete_cost=1.0)
    args.update(kw)
    return _metrics_from_records(recs, D, np.ones(D, bool), **args)


def test_count_curve_crps_hand_value():
    # truth: one event at 0.7. Grid 0.5, 1.0. Samples: events at 0.4 in two of three, none in the third.
    # t=0.5: y=0, x=(1,1,0): mean|x-y|=2/3, ordered pair sum 4 -> 4/12 = 1/3 -> CRPS 1/3
    # t=1.0: y=1, x=(1,1,0): mean|x-y|=1/3, minus 1/3 -> 0.   Mean over the grid: 1/6.
    r = _rec_at(0, [(0.7, 0)], [[(0.4, 0)], [(0.4, 0)], []])
    out = _mfr([r])
    assert out["count_curve_crps_mean"] == pytest.approx(1 / 6)
    assert out["count_curve_crps_total"] == pytest.approx(1 / 6)
    assert out["count_curve_crps_per_type"] == pytest.approx([1 / 6])
    assert out["count_crps_mean"] == pytest.approx(0.0)  # the window-end count alone
    assert _mfr([r], curve_grid=1)["count_curve_crps_mean"] == pytest.approx(out["count_crps_mean"])


def test_count_curve_total_pools_types():
    # two types; truth one event of type 1 at 0.2. Samples carry one type-0 event each at 0.3, 0.3, 0.9 and nothing else.
    r = _rec_at(0, [(0.2, 1)], [[(0.3, 0)], [(0.3, 0)], [(0.9, 0)]])
    out = _mfr([r], D=2, curve_grid=1)
    # type 1: y=1, x=(0,0,0): CRPS 1.  type 0: y=0, x=(1,1,1): CRPS 1.  total: y=1, x=(1,1,1): 0.
    assert out["count_curve_crps_per_type"] == pytest.approx([1.0, 1.0])
    assert out["count_curve_crps_total"] == pytest.approx(0.0)


def test_otd_on_samples_hand_value_and_direction():
    truth = [(0.7, 0)]
    near = _rec_at(0, truth, [[(0.4, 0)], [(0.4, 0)], []])
    # |0.7-0.4| = 0.3 twice, an empty sample costs one insertion (1.0): mean (0.3 + 0.3 + 1) / 3
    assert _mfr([near])["otd_mean"] == pytest.approx(1.6 / 3)
    far = _rec_at(0, truth, [[(0.1, 0)], [(0.1, 0)], []])
    assert _mfr([far])["otd_mean"] == pytest.approx(2.2 / 3)
    assert _mfr([far])["otd_mean"] > _mfr([near])["otd_mean"]
    # a wrong type costs insert + delete
    wrong = _rec_at(0, truth, [[(0.7, 1)], [(0.7, 1)]])
    assert _mfr([wrong], D=2)["otd_mean"] == pytest.approx(2.0)


def test_perfect_forecast_scores_zero():
    ev = [(0.2, 0), (0.6, 1), (0.9, 0)]
    r = _rec_at(0, ev, [ev, ev, ev, ev])
    out = _mfr([r, _rec_at(1, ev, [ev, ev, ev, ev])], D=2, curve_grid=4)
    for key in ("count_crps_mean", "count_crps_total", "count_curve_crps_mean", "count_curve_crps_total", "otd_mean"):
        assert out[key] == pytest.approx(0.0), key
    shifted = [(0.5, 0), (0.6, 1), (1.0, 0)]
    s = _rec_at(0, ev, [shifted] * 4)
    o2 = _mfr([s, _rec_at(1, ev, [shifted] * 4)], D=2, curve_grid=4)
    assert o2["otd_mean"] == pytest.approx((0.3 + 0.0 + 0.1) / 1.0)
    assert o2["count_curve_crps_mean"] > 0  # the curves differ although the final counts agree
    assert o2["count_crps_mean"] == pytest.approx(0.0)


def test_per_sequence_clustering_and_standard_errors():
    # sequences 0 and 1 have two windows each, sequence 2 one; per-window total CRPS is 0, 1 / 1, 3 / 2
    a = _rec_at(0, [(0.5, 0)], [[(0.5, 0)]] * 3)  # CRPS 0
    b = _rec_at(0, [(0.5, 0)], [[]] * 3)  # y=1, x=0: CRPS 1
    c = _rec_at(1, [(0.5, 0)], [[]] * 3)
    d = _rec_at(1, [(0.5, 0), (0.6, 0), (0.7, 0)], [[]] * 3)  # y=3 : CRPS 3
    e = _rec_at(2, [(0.5, 0), (0.6, 0)], [[]] * 3)  # y=2: CRPS 2
    out = _mfr([a, b, c, d, e], curve_grid=1)
    assert out["n_windows"] == 5
    assert out["per_sequence"]["index"].tolist() == [0, 1, 2]
    assert out["per_sequence"]["count_crps_total"] == pytest.approx([0.5, 2.0, 2.0])
    assert out["count_crps_total"] == pytest.approx(7 / 5)  # window mean
    # SE of the pooled mean, clustered: S = [1, 4, 2], n = [2, 2, 1], mean 1.4
    # sqrt(3/2 * (1.8^2 + 1.2^2 + 0.6^2)) / 5
    assert out["count_crps_total_se"] == pytest.approx(0.54991, abs=1e-5)
    assert math.isnan(_mfr([a])["count_crps_total_se"])


def test_mean_se_is_pair_weighted_when_the_risk_set_varies():
    # terminating, D=2: sequence 0 has type 0 in its history (one pair at risk), sequence 1 has both at risk.
    # pair CRPS: seq 0 type 1: 1; seq 1 type 0: 1, type 1: 0. pooled mean 2/3, S = [1, 1], n = [1, 2]
    # SE = sqrt(2 * ((1/3)^2 + (1/3)^2)) / 3 = 2/9 (the SE of the mean of sequence means would be 0.25)
    r0 = _rec_at(0, [(0.5, 1)], [[]] * 3, hist_types=(0,))
    r1 = _rec_at(1, [(0.5, 0)], [[]] * 3, hist_types=())
    out = _mfr([r0, r1], D=2, terminating=True, curve_grid=1)
    assert out["count_crps_mean"] == pytest.approx(2 / 3)
    assert out["count_crps_mean_se"] == pytest.approx(2 / 9)


def test_otd_uses_the_risk_set_of_a_terminating_model():
    # type 0 is in the history, so a terminating model cannot emit it; its observed event is not scored
    r = _rec_at(0, [(0.5, 0), (0.6, 1)], [[(0.6, 1)], [(0.6, 1)]], hist_types=(0,))
    assert _mfr([r], D=2, terminating=True)["otd_mean"] == pytest.approx(0.0)
    assert _mfr([r], D=2, terminating=False)["otd_mean"] == pytest.approx(1.0)


def test_curve_grid_end_is_the_window_end_in_floating_point():
    # (0.1 + 0.2) - 0.1 > 0.2 in floating point: an event at t_cut + h must still count at the last grid point
    r = _rec_at(0, [(0.2, 0)], [[]] * 3, h=0.2, t_cut=0.1)
    assert r.truth_times[0] == r.t_cut + r.horizon
    out = _mfr([r], curve_grid=1)
    assert out["count_crps_mean"] == pytest.approx(1.0)
    assert out["count_curve_crps_mean"] == pytest.approx(1.0)


def test_auroc_bootstrap_keeps_the_full_data_types_and_is_deterministic():
    rng = np.random.default_rng(0)
    recs = []
    for i in range(12):
        truth = ([(0.5, 0)] if i < 6 else []) + ([(0.6, 1)] if i in (0, 7) else [])  # type 1: 2 positive sequences
        samples = [
            ([(0.4, 0)] if rng.random() < (0.7 if i < 6 else 0.3) else []) + ([(0.5, 1)] if rng.random() < 0.3 else [])
            for _ in range(4)
        ]
        recs.append(_rec_at(i, truth, samples, hist_types=()))
    kw = dict(D=2, min_positives=2, n_boot=40, seed=3)
    out = _mfr(recs, **kw)
    assert out["auroc_n_types"] == 2 and out["auroc_macro_se_n_boot"] > 0
    assert out["auroc_macro_se"] == _mfr(recs, **kw)["auroc_macro_se"]
    # reference: resample sequences, per-type AUROC for both full-data types, mean over those that are defined
    Y = np.array([[sum(1 for e in r_.truth_types if e == k) for k in range(2)] for r_ in recs])
    P = np.array([[np.mean([k in st for st in r_.sample_types]) for k in range(2)] for r_ in recs])
    ref_rng = np.random.default_rng([3, 0xA0])
    macros = []
    for _ in range(40):
        pick = ref_rng.integers(0, 12, 12)
        a = [auroc(Y[pick, k] >= 1, P[pick, k]) for k in range(2)]
        if not all(np.isnan(a)):
            macros.append(np.nanmean(a))
    assert out["auroc_macro_se"] == pytest.approx(np.std(macros, ddof=1))
    assert out["auroc_macro_se_n_boot"] == len(macros)


def test_cuts_per_sequence_windows_and_seeding():
    model = _poisson([0.5, 0.3])
    seqs = _poisson_data([0.5, 0.3], T=30.0, n=6, seed=1)
    kw = dict(horizon=3.0, num_samples=6, seed=2)
    one = forecast_samples(model, seqs, **kw)
    three = forecast_samples(model, seqs, cuts_per_sequence=3, **kw)
    assert len(three) == 3 * len(one)
    first = [r for r in three if r.cut_index == 0]
    assert [r.t_cut for r in first] == [r.t_cut for r in one]  # the first cut and its samples do not depend on the count
    for r, q in zip(first, one):
        assert all(np.array_equal(x, y) for x, y in zip(r.sample_times, q.sample_times))
    for i in {r.index for r in three}:
        cuts = [r.t_cut for r in three if r.index == i]
        assert len(set(cuts)) == 3
    ev = forecast_samples(model, seqs, cut="event", cuts_per_sequence=3, **kw)
    for i in {r.index for r in ev}:
        cuts = [r.t_cut for r in ev if r.index == i]
        assert len(set(cuts)) == len(cuts) == 3
    with pytest.raises(ValueError):
        forecast_samples(model, seqs, cuts_per_sequence=0, **kw)


def test_forecast_metrics_multiple_cuts_report_windows_and_se():
    model = _poisson([0.5, 0.3])
    seqs = _poisson_data([0.5, 0.3], T=30.0, n=8, seed=1)
    kw = dict(horizon=3.0, num_samples=8, seed=2)
    base = forecast_metrics(model, seqs, **kw)
    assert base["cuts_per_sequence"] == 1 and base["n_windows"] == base["n_eligible"] == 8
    assert base["curve_grid"] == 10 and np.isfinite(base["otd_mean"])
    multi = forecast_metrics(model, seqs, cuts_per_sequence=3, **kw)
    assert multi["n_eligible"] == 8 and multi["n_windows"] == 24
    assert len(multi["per_sequence"]["index"]) == 8
    ps = multi["per_sequence"]["count_curve_crps_total"]
    assert multi["count_curve_crps_total_se"] == pytest.approx(ps.std(ddof=1) / math.sqrt(8))
    po = multi["per_sequence"]["otd"]
    for key in multi:  # one naming rule: every standard error is "<value key>_se"
        if key.endswith("_se"):
            assert key[: -len("_se")] in multi, key
    assert "otd_se" not in multi
    assert multi["otd_mean_se"] == pytest.approx(po.std(ddof=1) / math.sqrt(8))
    assert np.isfinite(multi["auroc_macro_se"])
    off = forecast_metrics(model, seqs, auroc_bootstrap=0, **kw)
    assert math.isnan(off["auroc_macro_se"])
    assert off["auroc_macro"] == base["auroc_macro"]

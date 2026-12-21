"""Synthetic ground-truth processes: closed forms against the library, moments, time rescaling."""

import math

import numpy as np
import pytest
import torch

from torchpp.data.synthetic import (
    MV_HAWKES_G,
    OMI_PROCESSES,
    omi_sequences,
    simulate_mv_hawkes,
    simulate_omi,
)
from torchpp.evaluation.contiguous_split import score_contiguous_split
from torchpp.evaluation.graph_recovery import graph_recovery_metrics
from torchpp.modules.intensity import ConstantBaselineParams, ExpKernelParams
from helpers import const_exp_hawkes
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

DT = torch.float64


def _hawkes_model(mu, alpha, beta):
    return const_exp_hawkes(
        D=1,
        baseline_params=ConstantBaselineParams(mu=torch.tensor([mu], dtype=DT)),
        kernel_params=ExpKernelParams(
            alpha=torch.tensor([[alpha]], dtype=DT), beta=torch.tensor([[beta]], dtype=DT)
        ),
    ).eval()


def _ks_d(x: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance of ``x`` to the unit exponential."""
    x = np.sort(x)
    n = len(x)
    cdf = 1.0 - np.exp(-x)
    return float(max((np.arange(1, n + 1) / n - cdf).max(), (cdf - np.arange(0, n) / n).max()))


def test_hawkes1_true_ll_matches_const_exp_hawkes():
    seq = simulate_omi("hawkes1", num_events=4000, seed=1)
    k = int((seq.times < 19.0).sum())
    assert k > 10
    model = _hawkes_model(0.2, 0.8, 1.0)
    # the library's parameterisation: branching matrix is the integral of the kernel
    assert model.branching_matrix().item() == pytest.approx(0.8, abs=1e-12)
    assert model.baseline_values(torch.tensor([0.0, 5.0], dtype=DT)).flatten().tolist() == pytest.approx([0.2, 0.2])
    # jump of the intensity after an event = alpha * beta = 0.8 at beta = 1
    assert model.kernel_values(torch.tensor([0.0], dtype=DT)).item() == pytest.approx(0.8, abs=1e-12)
    ev = seq.to_event_data(0, k)
    batch = BatchedMVEventData(mv_events=[ev])
    assert model.num_scored_events(batch).item() == k - 1  # the first event is conditioned on
    ll_model = model.likelihood(batch).item()
    ll_true = seq.log_density_per_event[1:k].sum().item()
    print(f"hawkes1 ({k} events) LL model={ll_model:.12f} true={ll_true:.12f}")
    assert ll_model == pytest.approx(ll_true, abs=1e-8, rel=0)


def test_hawkes1_true_ll_long_sequence():
    seq = simulate_omi("hawkes1", num_events=3000, seed=1)
    model = _hawkes_model(0.2, 0.8, 1.0)
    ll_model = model.likelihood(BatchedMVEventData(mv_events=[seq.to_event_data()])).item()
    ll_true = seq.log_density_per_event[1:].sum().item()
    assert ll_model == pytest.approx(ll_true, abs=1e-8, rel=0)


def test_nonstationary_poisson_true_ll_matches_quadrature():
    seq = simulate_omi("nonstationary_poisson", num_events=3000, seed=1)
    t = seq.times
    lam = lambda x: 1.0 + 0.99 * torch.sin(2 * math.pi * x / 20000.0)  # noqa: E731
    nodes, w = np.polynomial.legendre.leggauss(40)
    nodes, w = torch.tensor(nodes, dtype=DT), torch.tensor(w, dtype=DT)
    prev = torch.cat([torch.zeros(1, dtype=DT), t[:-1]])
    half, mid = (t - prev) / 2, (t + prev) / 2
    integral = (lam(mid[:, None] + half[:, None] * nodes) * w).sum(1) * half
    ll_quad = (torch.log(lam(t)) - integral).sum().item()
    ll_true = seq.log_density_per_event.sum().item()
    print(f"nsp LL quad={ll_quad:.10f} true={ll_true:.10f}")
    assert ll_quad == pytest.approx(ll_true, abs=1e-8, rel=0)


def test_true_quantities_match_brute_force_formulas():
    from torchpp.data import synthetic as S

    # Omi et al. (2019) constants, as literals
    assert S._LN_SIGMA == pytest.approx(math.sqrt(math.log(37.0)), abs=1e-15)
    assert S._LN_MU == pytest.approx(-0.5 * math.log(37.0), abs=1e-15)
    assert S._GAMMA_SHAPE == 4 and (S._NS_PERIOD, S._NS_AMP) == (20000.0, 0.99)
    # Hawkes: O(n^2) sums over the whole past instead of the recursion
    for name in ("hawkes1", "hawkes2"):
        p = S._HAWKES_PARAMS[name]
        seq = simulate_omi(name, num_events=1000, seed=5)
        t = seq.times.numpy()
        prev = np.concatenate([[0.0], t[:-1]])
        ab = list(zip(p["alpha"], p["beta"]))
        loglam, comp = np.empty(len(t)), np.empty(len(t))
        for i in range(len(t)):
            past = t[:i]
            loglam[i] = math.log(p["mu"] + sum(a * b * np.exp(-b * (t[i] - past)).sum() for a, b in ab))
            comp[i] = p["mu"] * (t[i] - prev[i]) + sum(
                a * (np.exp(-b * (prev[i] - past)) - np.exp(-b * (t[i] - past))).sum() for a, b in ab
            )
        assert np.abs(loglam - seq.log_intensity_or_density.numpy()).max() < 1e-10
        assert np.abs(comp - seq.compensator_increments.numpy()).max() < 1e-10
    # self-correcting: log lambda(t_i) = t_i - i, integral = e^{-i} (e^{t_i} - e^{t_{i-1}})
    sc = simulate_omi("self_correcting", num_events=1000, seed=5)
    t = sc.times.numpy()
    i = np.arange(len(t))
    prev = np.concatenate([[0.0], t[:-1]])
    assert np.abs((t - i) - sc.log_intensity_or_density.numpy()).max() < 1e-10
    assert np.abs(np.exp(prev - i) * np.expm1(t - prev) - sc.compensator_increments.numpy()).max() < 1e-10
    # non-stationary renewal: recover the Gamma(4, 1) variate from the times (checks the time inversion)
    nsr = simulate_omi("nonstationary_renewal", num_events=20000, seed=5)
    t = nsr.times.numpy()
    prev = np.concatenate([[0.0], t[:-1]])
    x = 4.0 * (S._ns_cum(t) - S._ns_cum(prev))
    rate = 1.0 + 0.99 * np.sin(2 * np.pi * t / 20000.0)
    logdens = math.log(4.0) + 3.0 * np.log(x) - x - math.lgamma(4) + np.log(rate)
    assert np.abs(logdens - nsr.log_intensity_or_density.numpy()).max() < 1e-7


@pytest.mark.parametrize("name", OMI_PROCESSES)
def test_determinism_and_seed_sensitivity(name):
    a = simulate_omi(name, num_events=500, seed=3)
    b = simulate_omi(name, num_events=500, seed=3)
    c = simulate_omi(name, num_events=500, seed=4)
    assert a.times.dtype == torch.float64
    assert torch.equal(a.times, b.times) and torch.equal(a.compensator_increments, b.compensator_increments)
    assert not torch.equal(a.times, c.times)
    assert bool((a.times[1:] > a.times[:-1]).all())
    d = simulate_omi(name, num_events=500)  # default seed 0
    assert torch.equal(d.times, simulate_omi(name, num_events=500, seed=0).times)


@pytest.mark.parametrize("name", ["hawkes1", "hawkes2"])
def test_hawkes_long_run_rate(name):
    n = 20000
    seq = simulate_omi(name, num_events=n, seed=0)
    rate = n / seq.times[-1].item()
    # Var N(T) ~ lambda T / (1 - 0.8)^2, so rate has relative sd 1 / ((1 - 0.8) sqrt(n))
    sd = 1.0 / (0.2 * math.sqrt(n))
    print(f"{name} rate={rate:.4f} (expected 1.0, 3 sd = {3 * sd:.3f})")
    assert abs(rate - 1.0) < 3 * sd


def test_renewal_and_self_correcting_rates():
    n = 20000
    sr = simulate_omi("stationary_renewal", num_events=n, seed=0)
    gap = sr.times[-1].item() / n
    sd = 6.0 / math.sqrt(n)
    print(f"renewal mean gap={gap:.4f}, 3 sd={3 * sd:.3f}")
    assert abs(gap - 1.0) < 3 * sd
    sc = simulate_omi("self_correcting", num_events=n, seed=0)
    rate = n / sc.times[-1].item()
    print(f"self-correcting rate={rate:.4f}")
    assert abs(rate - 1.0) < 0.02


@pytest.mark.parametrize("name", OMI_PROCESSES)
def test_time_rescaling_is_unit_exponential(name):
    n = 20000
    seq = simulate_omi(name, num_events=n, seed=0)
    d = _ks_d(seq.compensator_increments.numpy())
    bound = 1.5 * 1.36 / math.sqrt(n)
    print(f"{name} KS D={d:.5f} bound={bound:.5f}")
    assert d < bound


def test_multivariate_rates_and_recovery_metrics():
    data = simulate_mv_hawkes(num_sequences=200, T=200.0, seed=0)
    assert len(data.sequences) == 200
    assert max(abs(np.linalg.eigvals(data.G))) == pytest.approx(0.6)
    D = 3
    counts = np.zeros(D)
    for s in data.sequences:
        counts += np.bincount(s.event_types.numpy(), minlength=D)
    emp = counts / (200 * 200.0)
    exp = np.linalg.solve(np.eye(D) - data.G, data.mu)
    print(f"mv rates empirical={emp.round(4)} stationary={exp.round(4)}")
    # sequences start empty: exact mean count from m(t) = m_inf + exp(-beta (I - G) t) (mu - m_inf)
    A = np.eye(D) - data.G
    w, V = np.linalg.eig(A)
    expm = (V @ np.diag(np.exp(-data.beta * w * data.T)) @ np.linalg.inv(V)).real
    mean_count = exp * data.T - np.linalg.solve(A, (np.eye(D) - expm) @ (exp - data.mu)) / data.beta
    per_seq = np.stack([np.bincount(s.event_types.numpy(), minlength=D) for s in data.sequences])
    z = (per_seq.mean(0) - mean_count) / (per_seq.std(0, ddof=1) / math.sqrt(len(per_seq)))
    print(f"mv count z-scores={z.round(2)}")
    assert np.abs(z).max() < 4.0
    again = simulate_mv_hawkes(num_sequences=3, T=50.0, seed=7)
    again2 = simulate_mv_hawkes(num_sequences=3, T=50.0, seed=7)
    assert all(torch.equal(x.time_points, y.time_points) for x, y in zip(again.sequences, again2.sequences))
    m = graph_recovery_metrics(MV_HAWKES_G, MV_HAWKES_G, threshold=0.05)
    assert {k: m[k] for k in ("rel_frob", "abs_spectral", "precision", "recall")} == {
        "rel_frob": 0.0,
        "abs_spectral": 0.0,
        "precision": 1.0,
        "recall": 1.0,
    }
    m = graph_recovery_metrics(torch.full((3, 3), 0.2, dtype=DT), MV_HAWKES_G, threshold=0.05)
    assert m["recall"] == 1.0 and m["precision"] == pytest.approx(6 / 9) and m["rel_frob"] > 0


def test_score_contiguous_split_reproduces_true_nll():
    n = 400
    seq = simulate_omi("hawkes1", num_events=n, seed=2)
    assert seq.split_bounds("train") == (0, 256) and seq.split_bounds("test") == (320, 400)
    assert simulate_omi("hawkes1").split_bounds("val") == (64000, 80000)
    data = omi_sequences("hawkes1", num_events=n, seed=2)
    start = seq.split_bounds("test")[0]
    assert len(data["train"].time_points) == 256 and len(data["test_with_prefix"].time_points) == n
    model = _hawkes_model(0.2, 0.8, 1.0)
    got = score_contiguous_split(model, data["test_with_prefix"], start)
    want = seq.true_nll_per_event("test")
    print(f"test NLL model={got:.9f} true={want:.9f}")
    assert got == pytest.approx(want, abs=1e-6, rel=0)
    a, b = seq.split_bounds("val")
    got_val = score_contiguous_split(model, data["val_with_prefix"], a)
    assert got_val == pytest.approx(seq.true_nll_per_event("val"), abs=1e-6, rel=0)
    # a misspecified model scores worse than the truth
    bad = score_contiguous_split(_hawkes_model(0.5, 0.3, 1.0), data["test_with_prefix"], start)
    assert bad > want


def test_score_contiguous_split_uses_covariates():
    from torchpp.modules.covariates import CovariateEncoder, CovariateField
    from torchpp.tpp.baseline import CovariatePoissonProcess

    model = CovariatePoissonProcess(D=1, covariates=CovariateEncoder([CovariateField("x")]), seed=0).double().eval()
    with torch.no_grad():
        model.baseline.beta.fill_(1.0)
    t = torch.tensor([0.5, 1.0, 1.7, 2.2, 3.0], dtype=DT)
    ty = torch.zeros(5, dtype=torch.long)
    def ll(n, cov):
        seq = MVEventData(t[:n], ty[:n], covariates=cov, T_obs=float(t[n - 1]))
        return float(model.likelihood(BatchedMVEventData(mv_events=[seq])).sum())

    with torch.no_grad():
        for x in (2.0, -2.0):
            cov = {"x": torch.tensor([x], dtype=DT)}
            want = -(ll(5, cov) - ll(2, cov)) / 3
            got = score_contiguous_split(model, MVEventData(t, ty, covariates=cov, T_obs=3.0), 2)
            assert got == pytest.approx(want, abs=1e-10, rel=0)
        bare = score_contiguous_split(model, MVEventData(t, ty, T_obs=3.0), 2)
        assert bare != pytest.approx(got, abs=1e-3)


def test_score_contiguous_split_long():
    n = 3000
    seq = simulate_omi("hawkes1", num_events=n, seed=2)
    start = seq.split_bounds("test")[0]
    got = score_contiguous_split(_hawkes_model(0.2, 0.8, 1.0), seq.to_event_data(), start)
    want = seq.true_nll_per_event("test")
    assert got == pytest.approx(want, abs=1e-10, rel=0)


def test_score_contiguous_split_is_deterministic_and_restores_mode():
    from helpers import transformer_model
    from torchpp.modules.nn.transformer import TransformerConfig

    seq = simulate_omi("hawkes1", num_events=60, seed=2)
    cfg = TransformerConfig(num_event_types=1, n_layer=1, n_head=2, n_embd=16, dropout=0.5)
    model = transformer_model("spline", config=cfg, num_bins=5, t_max=4.0, seed=0)
    model.train()
    data = seq.to_event_data()
    data = MVEventData(data.time_points.float(), data.event_types, T_obs=float(data.time_points[-1]))
    vals = [score_contiguous_split(model, data, 40) for _ in range(3)]
    assert vals[0] == vals[1] == vals[2]
    assert model.training


def test_simulate_mv_hawkes_rejects_negative_inputs():
    with pytest.raises(ValueError, match="non-negative"):
        simulate_mv_hawkes(num_sequences=1, T=1.0, G=[[0.5, -0.1], [0.0, 0.2]], mu=[0.3, 0.3], seed=0)
    with pytest.raises(ValueError, match="non-negative"):
        simulate_mv_hawkes(num_sequences=1, T=5.0, G=np.zeros((2, 2)), mu=[-0.1, 0.3], seed=0)

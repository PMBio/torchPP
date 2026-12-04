"""ExpKernelModule linear-time scan against the pairwise path and independent references."""

import resource
import time

import numpy as np
import pytest
import torch

from torchpp.data.synthetic import omi_sequences, simulate_omi
from torchpp.evaluation.contiguous_split import score_contiguous_split
from torchpp.modules.intensity import ConstantBaselineParams, ExpKernelModule, ExpKernelParams
from torchpp.tpp.hawkes import ConstBaselineExpKernelHawkesProcess, InhibitiveConstBaselineExpKernelHawkesProcess
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit
DT = torch.float64


def _kernel(D, constrained=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    alpha = torch.rand(D, D, generator=g, dtype=DT) * 0.8 + 0.1
    if not constrained:
        alpha = alpha * (torch.rand(D, D, generator=g, dtype=DT) - 0.4) * 3
    beta = torch.rand(D, D, generator=g, dtype=DT) * 3 + 0.3
    k = ExpKernelModule(D, params=ExpKernelParams(alpha=alpha.abs(), beta=beta), seed=seed, constrained=constrained)
    if not constrained:
        with torch.no_grad():
            k.alpha.copy_(alpha / k._alpha_scale)
    return k.to(DT)


def _batch(D, lengths, seed=0, ties=True):
    g = np.random.default_rng(seed)
    evs = []
    for n in lengths:
        t = np.sort(g.uniform(0, n / 3, size=n))
        if ties and n >= 12:
            t[3:6] = t[3]  # triple tie
            t[7] = t[6]  # pair tie
            t[-1] = t[-2]  # tie at the last event
            t[0] = 0.0  # event at the origin
        evs.append(MVEventData(torch.tensor(t, dtype=DT), torch.tensor(g.integers(0, D, size=n)), T_obs=float(t[-1]) + 1))
    return BatchedMVEventData(mv_events=evs)


def _queries(batch, Q=60, seed=1):
    g = np.random.default_rng(seed)
    out = []
    for b in range(len(batch)):
        t = batch.time_points[b][batch.event_mask[b]].numpy()
        q = np.concatenate([g.uniform(-1, t[-1] + 3, size=Q - 20), t[g.integers(0, len(t), size=15)], [-2.0, t[0], t[0] - 1e-9, t[-1], t[-1] + 1e-9]])
        out.append(q)
    return torch.tensor(np.stack(out), dtype=DT)


@pytest.mark.parametrize("D", [1, 3])
@pytest.mark.parametrize("constrained", [True, False])
@pytest.mark.parametrize("chunk", [512, 7])
def test_scan_matches_pairwise_and_gradients(D, constrained, chunk):
    kernel = _kernel(D, constrained)
    batch = _batch(D, [300, 250, 41, 5, 1])  # ragged: padded batch
    q = _queries(batch)
    ref_params = [p for p in kernel.parameters()]

    def run(use_scan):
        kernel.scan_min_events = 0 if use_scan else 10**9
        kernel.scan_chunk = chunk
        kernel.zero_grad()
        ev = kernel.event_intensities(batch)
        qi = kernel.intensities_at_queries(q, batch)
        (ev.pow(2).sum() + qi.pow(2).sum()).backward()
        return ev.detach(), qi.detach(), [p.grad.clone() for p in ref_params]

    calls = []
    orig = kernel._decayed_prefix_sums
    kernel._decayed_prefix_sums = lambda *a, **k: calls.append(1) or orig(*a, **k)
    ev0, qi0, g0 = run(False)
    assert not calls
    ev1, qi1, g1 = run(True)
    assert len(calls) == 2
    torch.testing.assert_close(ev1, ev0, rtol=1e-11, atol=1e-13)
    torch.testing.assert_close(qi1, qi0, rtol=1e-11, atol=1e-13)
    for a, b in zip(g1, g0):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-11)
    assert torch.isfinite(torch.cat([g.flatten() for g in g1])).all()
    # padded event slots carry exactly zero
    assert (ev1[~batch.event_mask] == 0).all()


@pytest.mark.parametrize("has_origin", [True, False])
@pytest.mark.parametrize("inhibitive", [False, True])
def test_scan_model_level_origin_and_inhibitive(has_origin, inhibitive):
    D = 3
    kernel = _kernel(D, constrained=not inhibitive)
    base = ConstantBaselineParams(mu=torch.tensor([0.3, 0.5, 0.2], dtype=DT))
    if inhibitive:
        model = InhibitiveConstBaselineExpKernelHawkesProcess(D, baseline_params=base, kernel_params=None)
        model.kernel = kernel
    else:
        model = ConstBaselineExpKernelHawkesProcess(D, baseline_params=base, kernel_params=None)
        model.kernel = kernel
    model = model.to(DT)
    model.has_origin = has_origin
    batch = _batch(D, [200, 150, 30])
    q = _queries(batch)
    out = {}
    calls = []
    orig = kernel._decayed_prefix_sums
    kernel._decayed_prefix_sums = lambda *a, **k: calls.append(1) or orig(*a, **k)
    for use_scan in (False, True):
        kernel.scan_min_events = 0 if use_scan else 10**9
        model.zero_grad()
        ev = model._event_intensities(batch)
        qi = model._intensities_at_queries(q, batch)
        (ev.log().sum() + qi.sum()).backward()
        out[use_scan] = (ev.detach(), qi.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None])
    assert len(calls) == 2
    torch.testing.assert_close(out[True][0], out[False][0], rtol=1e-11, atol=1e-13)
    torch.testing.assert_close(out[True][1], out[False][1], rtol=1e-11, atol=1e-13)
    assert len(out[True][2]) == len(out[False][2]) > 0
    for a, b in zip(out[True][2], out[False][2]):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-11)
    if not inhibitive:
        kernel.scan_min_events = 0
        ll1 = model.likelihood(batch)
        kernel.scan_min_events = 10**9
        ll0 = model.likelihood(batch)
        torch.testing.assert_close(ll1, ll0, rtol=1e-11, atol=1e-9)


def test_dispatch_thresholds():
    k = _kernel(3)
    assert not k._uses_scan(2047)
    assert k._uses_scan(2048)
    assert not k._uses_scan(9)  # D*D < N required (also at lowered threshold)
    k.scan_min_events = 0
    assert not k._uses_scan(9) and k._uses_scan(10)


def _ogata_reference(t, alpha, beta):
    """Kernel intensity at each event, ``alpha*beta*sum_{t_j < t_i} exp(-beta (t_i - t_j))``, numpy float64."""
    out = np.zeros(len(t))
    a, pending, prev = 0.0, 0.0, t[0]
    for i in range(len(t)):
        if t[i] > prev:
            a = (a + pending) * np.exp(-beta * (t[i] - prev))
            pending = 0.0
        out[i] = alpha * beta * a
        pending += 1.0
        prev = t[i]
    return out


def test_scan_long_sequence_matches_numpy_reference():
    n = 100_000
    g = np.random.default_rng(3)
    t = np.cumsum(g.exponential(0.7, size=n))
    t[1000:1003] = t[1000]
    alpha, beta = 0.8, 1.7
    ref = _ogata_reference(t, alpha, beta)
    kernel = ExpKernelModule(1, params=ExpKernelParams(alpha=torch.tensor([[alpha]], dtype=DT), beta=torch.tensor([[beta]], dtype=DT))).to(DT)
    batch = BatchedMVEventData(mv_events=[MVEventData(torch.tensor(t, dtype=DT), torch.zeros(n, dtype=torch.long), T_obs=float(t[-1]))])
    with torch.no_grad():
        got = kernel.event_intensities(batch)[0].numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)


def test_omi_hawkes1_100k_true_nll_end_to_end():
    from torchpp.tpp.hawkes import ConstBaselineExpKernelHawkesProcess as M

    seq = simulate_omi("hawkes1", num_events=100_000, seed=1)
    data = omi_sequences("hawkes1", num_events=100_000, seed=1)
    start = seq.split_bounds("test")[0]
    model = M(
        D=1,
        baseline_params=ConstantBaselineParams(mu=torch.tensor([0.2], dtype=DT)),
        kernel_params=ExpKernelParams(alpha=torch.tensor([[0.8]], dtype=DT), beta=torch.tensor([[1.0]], dtype=DT)),
    ).eval()
    t0 = time.time()
    got = score_contiguous_split(model, data["test_with_prefix"], start)
    dt = time.time() - t0
    want = seq.true_nll_per_event("test")
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"1e5 omi hawkes1: model={got:.10f} true={want:.10f} diff={got - want:.2e} time={dt:.3f}s peak_rss={rss_mb:.0f}MB")
    assert got == pytest.approx(want, abs=1e-8, rel=0)

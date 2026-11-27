"""``lowrank_exp_hawkes``: non-negative low-rank exponential kernel against the full-matrix Hawkes process."""

import resource
import time

import numpy as np
import pytest
import torch

import torchpp as t
from torchpp.data.synthetic import hawkes_recovery_metrics, simulate_mv_hawkes
from torchpp.modules.intensity import LowRankExpKernelModule, LowRankExpKernelParams
from torchpp.tpp.hawkes import LowRankExpKernelHawkesProcess
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit

D = 4
F64 = torch.float64


def _seqs(seed=0, n=5, D=D, kmax=40):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        k = int(torch.randint(3, kmax, (1,), generator=g))
        tm = torch.cumsum(torch.rand(k, generator=g, dtype=F64) * 0.5 + 0.01, 0)
        out.append(MVEventData(tm, torch.randint(0, D, (k,), generator=g)))
    return out


def _pair(beta=1.7, seed=0):
    """A full-matrix model and a rank-D low-rank model with the same alpha, beta and mu."""
    full = t.create_model("const_exp_hawkes", D, seed=seed).double().eval()
    g = torch.Generator().manual_seed(seed + 5)
    alpha = torch.rand(D, D, generator=g, dtype=F64) * 0.4 + 0.02
    mu = torch.rand(D, generator=g, dtype=F64) + 0.1
    with torch.no_grad():
        full.kernel.log_alpha.copy_(t.utils.math.inverse_softplus(alpha))
        full.kernel.log_beta.copy_(t.utils.math.inverse_softplus(torch.full((D, D), beta, dtype=F64)))
        full.baseline.mu.copy_(t.utils.math.inverse_softplus(mu))
    low = LowRankExpKernelHawkesProcess(
        D, rank=D, kernel_params=LowRankExpKernelParams(U=alpha, V=torch.eye(D, dtype=F64), beta=torch.tensor(beta, dtype=F64)),
        seed=seed,
    ).double().eval()
    with torch.no_grad():
        low.baseline.mu.copy_(full.baseline.mu)
    return full, low, alpha


@pytest.mark.parametrize("scan_chunk", [512, 3])
def test_rank_D_matches_full_matrix_model(scan_chunk):
    full, low, alpha = _pair()
    low.kernel.scan_chunk = scan_chunk
    batch = BatchedMVEventData.from_sequences(_seqs())
    with torch.no_grad():
        torch.testing.assert_close(low.likelihood(batch), full.likelihood(batch), rtol=1e-10, atol=1e-10)
        q = batch.time_points[:, :6] + 0.013
        torch.testing.assert_close(
            low._intensities_at_queries(q, batch), full._intensities_at_queries(q, batch), rtol=1e-10, atol=1e-12
        )
        torch.testing.assert_close(
            low.kernel.event_intensities(batch), full.kernel.event_intensities(batch), rtol=1e-10, atol=1e-12
        )
        T = batch.time_points[:, :5] + 0.2
        torch.testing.assert_close(
            low.kernel.cumulative_intensity_at(T, batch), full.kernel.cumulative_intensity_at(T, batch),
            rtol=1e-10, atol=1e-12,
        )
        Td = T.unsqueeze(-1).expand(-1, -1, D) + torch.arange(D, dtype=F64) * 0.05
        torch.testing.assert_close(
            low.kernel.cumulative_intensity_at(Td, batch), full.kernel.cumulative_intensity_at(Td, batch),
            rtol=1e-10, atol=1e-12,
        )
        lo, hi = low._interval_bounds(batch, None, low._last_event_time(batch).double() + 0.3)
        torch.testing.assert_close(low._interval_ci(batch, lo, hi), full._interval_ci(batch, lo, hi), rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(low.branching_matrix(), alpha, rtol=1e-10, atol=1e-11)


def test_gradients_match_full_matrix_model():
    full, low, alpha = _pair()
    batch = BatchedMVEventData.from_sequences(_seqs())
    low.likelihood(batch).sum().backward()
    full.likelihood(batch).sum().backward()
    # d ll / d alpha through the factors: dU = g_alpha V (V = I) up to the softplus chain rule.
    U, V, _ = low.kernel.transform_params()
    g_alpha = full.kernel.log_alpha.grad / torch.sigmoid(full.kernel.log_alpha)
    g_U = low.kernel.log_U.grad / torch.sigmoid(low.kernel.log_U)
    torch.testing.assert_close(g_U, g_alpha @ V.detach(), rtol=1e-6, atol=1e-8)


def test_stable_over_long_gaps_and_ties_and_padding():
    low = LowRankExpKernelHawkesProcess(3, rank=2, seed=0).double().eval()
    low.kernel.scan_chunk = 2
    with torch.no_grad():
        low.kernel.log_beta.fill_(t.utils.math.inverse_softplus(torch.tensor(50.0, dtype=F64)))
    seqs = [
        MVEventData(torch.tensor([0.1, 0.1, 5.0, 40.0, 40.5, 900.0], dtype=F64), torch.tensor([0, 1, 2, 0, 1, 2])),
        MVEventData(torch.tensor([1.0, 2.0], dtype=F64), torch.tensor([2, 2])),
    ]
    batch = BatchedMVEventData.from_sequences(seqs)
    with torch.no_grad():
        ev = low.kernel.event_intensities(batch)
        assert torch.isfinite(ev).all()
        U, V, beta = low.kernel.transform_params()
        for b, s in enumerate(seqs):
            for i in range(len(s.time_points)):
                tj, mj = s.time_points[:i], s.event_types[:i]
                keep = tj < s.time_points[i]
                ref = (
                    (U[s.event_types[i]] * V[mj[keep]]).sum(1) * beta * torch.exp(-beta * (s.time_points[i] - tj[keep]))
                ).sum()
                torch.testing.assert_close(ev[b, i], ref.reshape(()), rtol=1e-10, atol=1e-14)
        assert (ev[1, 2:] == 0).all()


def test_prefix_independence():
    """Intensities at the first k events do not change when later events are present."""
    _, low, _ = _pair()
    seq = _seqs(n=1, kmax=30)[0]
    k = len(seq.time_points) // 2
    with torch.no_grad():
        full = low.kernel.event_intensities(BatchedMVEventData.from_sequences([seq]))[0, :k]
        pre = low.kernel.event_intensities(
            BatchedMVEventData.from_sequences([MVEventData(seq.time_points[:k], seq.event_types[:k])])
        )[0]
    torch.testing.assert_close(full, pre, rtol=1e-12, atol=1e-14)


def test_dense_branching_matrix_is_guarded():
    m = LowRankExpKernelModule(30, rank=3, seed=0)
    U, V = m.branching_factors()
    torch.testing.assert_close(m.branching_matrix(), U @ V.T)
    with pytest.raises(ValueError, match="max_dense_types"):
        m.branching_matrix(max_dense_types=10)
    big = LowRankExpKernelHawkesProcess(5000, rank=2, seed=0)
    assert big.branching_factors()[0].shape == (5000, 2)
    with pytest.raises(ValueError, match="branching_factors"):
        big.branching_matrix()


def test_registry_and_param_count():
    m = t.create_model("lowrank_exp_hawkes", 100, arch={"kernel": {"rank": 3}}, seed=0)
    assert isinstance(m, LowRankExpKernelHawkesProcess) and m.kernel.rank == 3
    assert sum(p.numel() for p in m.kernel.parameters()) == 2 * 100 * 3 + 1


def test_recovers_rank_two_branching_matrix():
    Dm, r = 20, 2
    rng = np.random.default_rng(0)
    U0 = np.zeros((Dm, r))
    V0 = np.zeros((Dm, r))
    for d in range(Dm):
        U0[d, d % r] = rng.uniform(0.5, 1.5)
        V0[d, (d // 2) % r] = rng.uniform(0.5, 1.5)
        V0[d, (d + 1) % r] += 0.2
    G = U0 @ V0.T
    G *= 0.5 / max(abs(np.linalg.eigvals(G)))
    beta = 2.0
    data = simulate_mv_hawkes(num_sequences=120, T=40.0, G=G, mu=np.full(Dm, 0.15), beta=beta, seed=0)
    batch = BatchedMVEventData.from_sequences(data.sequences)
    model = LowRankExpKernelHawkesProcess(Dm, rank=r, seed=0).double()
    with torch.no_grad():
        model.kernel.log_beta.fill_(t.utils.math.inverse_softplus(torch.tensor(beta, dtype=F64)))
    model.kernel.log_beta.requires_grad_(False)
    opt = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=400, history_size=20, line_search_fn="strong_wolfe",
        tolerance_grad=1e-9, tolerance_change=1e-12,
    )

    def closure():
        opt.zero_grad()
        loss = -model.likelihood(batch).sum() / batch.event_mask.sum()
        loss.backward()
        return loss

    for _ in range(3):
        opt.step(closure)
    G_hat = model.branching_matrix().detach()
    assert hawkes_recovery_metrics(G_hat, G)["rel_frob"] < 0.3


def test_large_vocabulary_scales_without_dense_matrix():
    Dl, N = 2000, 500
    model = LowRankExpKernelHawkesProcess(Dl, rank=8, seed=0).double()
    g = torch.Generator().manual_seed(0)
    tm = torch.cumsum(torch.rand(N, generator=g, dtype=F64), 0)
    batch = BatchedMVEventData.from_sequences([MVEventData(tm, torch.randint(0, Dl, (N,), generator=g))])
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # kB
    start = time.perf_counter()
    ll = model.likelihood(batch)
    ll.sum().backward()
    elapsed = time.perf_counter() - start
    grown_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    assert torch.isfinite(ll).all()
    assert all(p.grad is not None and p.grad.shape == p.shape for p in model.kernel.parameters())
    # A dense D x D float64 matrix alone is 32 MB; D x D per event would be 16 GB.
    assert grown_mb < 1024
    assert elapsed < 20
    for p in model.kernel.parameters():
        assert p.numel() <= 2 * Dl * 8 + 1

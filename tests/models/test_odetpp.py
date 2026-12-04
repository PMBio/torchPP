"""Neural-ODE TPP oracles: RK4 against the matrix exponential, the f = 0 reduction to a hand-written
GRU loop, left-limit consistency, numerical CI against Simpson, causality, single pass against
per-prefix evaluation, checkpoints and stability."""

import pytest
import torch

import torchpp as tpp
from torchpp.modules.nn.encoder import ODEEncoder
from torchpp.modules.nn.heads import ODEHead
from torchpp.tpp.base_tpp import CIConfig
from torchpp.tpp.neural import ODETPPProcess
from torchpp.evaluation.next_event import evaluate_tpp
from torchpp.utils.event_data import BatchedMVEventData
from torchpp.utils.math import rk4_evolve

D = 3
F64 = torch.float64


def _model(*, f_scale=0.0, hidden=8, max_step=0.25, max_steps=8, readout="linear", seed=0, **kw):
    """float64 model; ``f_scale > 0`` randomises the last dynamics layer (zero-initialised by default)."""
    torch.manual_seed(seed)
    enc = ODEEncoder(
        num_event_types=D, hidden_dim=hidden, func_hidden=16, max_step=max_step, max_steps=max_steps,
        has_origin=kw.pop("has_origin", False),
    )
    model = ODETPPProcess(enc, readout=readout, readout_hidden=16, **kw).double()
    if f_scale > 0:
        last = enc.dynamics.net[-1]
        with torch.no_grad():
            last.weight.copy_(torch.randn_like(last.weight) * f_scale)
            last.bias.copy_(torch.randn_like(last.bias) * f_scale)
    return model


def _batch(times=(0.3, 0.9, 1.4, 2.6), types=(0, 2, 1, 0)):
    return BatchedMVEventData([torch.tensor(times, dtype=F64)], [torch.tensor(types)])


# --- RK4 -------------------------------------------------------------------------------------


def _linear_field():
    g = torch.Generator().manual_seed(0)
    M = torch.randn(4, 4, generator=g, dtype=F64) * 0.5
    A = M - 1.5 * torch.eye(4, dtype=F64)  # stable
    return A, (lambda h: h @ A.T)


def _exact(A, h, tau):
    return torch.stack([torch.linalg.matrix_exp(A * t) @ x for x, t in zip(h, tau)])


def test_rk4_matches_matrix_exponential_and_is_fourth_order():
    A, f = _linear_field()
    h = torch.randn(5, 4, dtype=F64, generator=torch.Generator().manual_seed(1))
    tau = torch.tensor([0.0, 0.003, 0.4, 1.0, 1.7], dtype=F64)
    err = (rk4_evolve(f, h, tau, max_step=0.01, max_steps=10_000) - _exact(A, h, tau)).abs().max().item()
    assert err < 1e-8, err
    tau1 = torch.full((5,), 1.0, dtype=F64)
    errs = [
        (rk4_evolve(f, h, tau1, max_step=s, max_steps=10_000) - _exact(A, h, tau1)).abs().max().item()
        for s in (0.2, 0.1, 0.05)
    ]
    assert errs[0] / errs[1] >= 12 and errs[1] / errs[2] >= 12, errs


def test_rk4_mixed_tau_batch_is_per_element_and_tau_zero_is_exact():
    _, f = _linear_field()
    h = torch.randn(6, 4, dtype=F64, generator=torch.Generator().manual_seed(2))
    tau = torch.tensor([0.0, 0.01, 0.3, 0.9, 5.0, 0.0], dtype=F64)  # 5.0 hits the step cap
    kw = dict(max_step=0.1, max_steps=12)
    batch = rk4_evolve(f, h, tau, **kw)
    single = torch.cat([rk4_evolve(f, h[i : i + 1], tau[i : i + 1], **kw) for i in range(6)])
    torch.testing.assert_close(batch, single, rtol=0, atol=1e-14)
    assert torch.equal(batch[0], h[0]) and torch.equal(batch[5], h[5])


def test_rk4_handles_non_finite_tau():
    _, f = _linear_field()
    h = torch.ones(3, 4, dtype=F64)
    out = rk4_evolve(f, h, torch.tensor([float("nan"), float("inf"), 0.2], dtype=F64), max_step=0.25, max_steps=4)
    assert torch.isfinite(out).all() and torch.equal(out[0], h[0])


# --- f = 0 reduction -------------------------------------------------------------------------


def test_zero_field_encoder_is_a_hand_written_gru_loop():
    model = _model()
    enc = model.encoder
    ts = _batch()
    emb = enc.type_emb(ts.event_types_idx_safe)
    h = torch.zeros(1, enc.hidden_dim, dtype=F64)
    manual = []
    for i in range(emb.shape[1]):
        h = enc.jump(emb[:, i], h)
        manual.append(h)
    with torch.no_grad():
        out = enc(ts)
    torch.testing.assert_close(out, torch.stack(manual, 1), rtol=0, atol=1e-12)


def test_zero_field_intensity_is_constant_and_cumulative_is_rate_times_gap():
    model = _model().eval()
    ts = _batch()
    with torch.no_grad():
        full = model._full_params_cached(ts)  # (1, L+1, H)
        lam_i = model.head.intensity(full[:, 1:], torch.zeros(1, 4, dtype=F64))  # rate after each event
        for tau in (0.1, 1.3):
            torch.testing.assert_close(model.head.intensity(full[:, 1:], torch.full((1, 4), tau, dtype=F64)), lam_i)
        t = torch.tensor([2.6], dtype=F64)
        ci = model.cumulative_intensity(
            t, ts, T_low=torch.tensor([0.3], dtype=F64), ci_config=CIConfig(n_points=7, rule="trapezoidal")
        )
    gaps = torch.tensor([0.6, 0.5, 1.2], dtype=F64)
    expected = (lam_i[0, :3] * gaps[:, None]).sum(0)
    torch.testing.assert_close(ci[0], expected, rtol=1e-10, atol=1e-12)


# --- left limits, CI, causality ---------------------------------------------------------------


@pytest.mark.parametrize("readout", ["linear", "mlp"])
def test_left_limit_consistency(readout):
    model = _model(f_scale=0.8, readout=readout).eval()
    ts = _batch()
    tp = ts.time_points
    with torch.no_grad():
        seq = model._sequence_intensities(ts)  # (1, L, D)
        at_q = model._intensities_at_queries(tp, ts)  # strictly-before conditioning at each event time
        h = model.encoder(ts)  # right-limit states
        prev = torch.cat([torch.zeros_like(tp[:, :1]), tp[:, :-1]], 1)
        manual = model.head.intensity(h[:, :-1], (tp - prev)[:, 1:])  # events 1..L-1 from h_{i-1}
    with torch.no_grad():  # the flow is not the identity: the rate moves inside an interval
        moved = model.head.intensity(h[:, :1], torch.tensor([[0.0]], dtype=F64)) - model.head.intensity(
            h[:, :1], torch.tensor([[0.5]], dtype=F64)
        )
    assert moved.abs().max().item() > 1e-3
    torch.testing.assert_close(seq, at_q, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(seq[:, 1:], manual, rtol=1e-10, atol=1e-12)


def _simpson(model, ts, lo, hi, n=4000):
    """Simpson integral of lambda over [lo, hi] inside one inter-event interval (events at the ends excluded)."""
    x = torch.linspace(lo, hi, n + 1, dtype=F64)
    eps = 1e-12 * max(1.0, abs(hi))
    x = x.clone()
    x[0] = x[0] + eps  # right limit at the interval start
    with torch.no_grad():
        lam = model._intensities_at_queries(x[None], ts)[0]  # (n+1, D)
    w = torch.ones(n + 1, dtype=F64)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return (lam * w[:, None]).sum(0) * (hi - lo) / n / 3.0


def test_numerical_ci_matches_simpson():
    model = _model(f_scale=0.8).eval()
    ts = _batch()
    edges = [0.3, 0.9, 1.4, 2.6]
    simpson = sum(_simpson(model, ts, a, b) for a, b in zip(edges[:-1], edges[1:]))
    with torch.no_grad():
        ci = model.cumulative_intensity(
            torch.tensor([2.6], dtype=F64), ts, T_low=torch.tensor([0.3], dtype=F64),
            ci_config=CIConfig(n_points=100, rule="trapezoidal"),
        )[0]
    assert ((ci - simpson).abs() / simpson).max().item() < 1e-3


def test_intensity_and_ci_ignore_later_events():
    model = _model(f_scale=0.8).eval()
    full = _batch((0.2, 0.8, 2.0, 2.3, 3.1), (0, 0, 1, 0, 1))
    other = _batch((0.2, 0.8, 2.0, 2.7, 3.6, 4.4), (0, 0, 1, 1, 0, 1))
    q = torch.tensor([[0.1, 0.5, 1.0, 1.9, 2.0]], dtype=F64)
    with torch.no_grad():
        torch.testing.assert_close(
            model._intensities_at_queries(q, full), model._intensities_at_queries(q, other), rtol=1e-12, atol=1e-14
        )
        T = torch.tensor([2.0], dtype=F64)
        torch.testing.assert_close(
            model.cumulative_intensity(T, full), model.cumulative_intensity(T, other), rtol=1e-10, atol=1e-12
        )
    shifted = _batch((0.4, 0.9, 2.0, 2.3, 3.1), (0, 0, 1, 0, 1))
    with torch.no_grad():
        assert not torch.allclose(model._intensities_at_queries(q, full), model._intensities_at_queries(q, shifted))


# --- evaluation, checkpoints, structure ------------------------------------------------------


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("has_origin", [False, True])
def test_single_pass_matches_per_prefix(has_origin):
    g = torch.Generator().manual_seed(0)
    data = []
    for _ in range(4):
        k = int(torch.randint(2, 7, (1,), generator=g))
        t = torch.cumsum(torch.rand(k, generator=g, dtype=F64) * 0.6 + 0.02, 0)
        data.append(tpp.MVEventData(t, torch.randint(0, D, (k,), generator=g), T_obs=float(t[-1]) + 0.3))
    kw = {"token_roles": tpp.TokenRoles(has_origin=True)} if has_origin else {}
    model = _model(f_scale=0.8, **kw).eval()
    a = evaluate_tpp(model, data, compute_marginals=False, method="per_prefix")
    b = evaluate_tpp(model, data, compute_marginals=False, method="single_pass")
    for k in ("joint_ll", "marginal_time_ll", "cond_type_ll"):
        assert b[k] == pytest.approx(a[k], abs=1e-8), k


def test_checkpoint_round_trip(tmp_path):
    model = tpp.create_model("odetpp", D, seed=0, arch={"encoder": {"hidden_dim": 8, "func_hidden": 16, "max_steps": 8},
                                                        "head": {"readout": "mlp"}})
    with torch.no_grad():  # leave the zero-field initialisation
        last = model.encoder.dynamics.net[-1]
        last.weight.normal_(0, 0.5)
    path = tmp_path / "odetpp.pth"
    tpp.save_model(path, model)
    loaded = tpp.load_model(path)
    seq = tpp.MVEventData(torch.tensor([0.3, 1.1, 2.0]), torch.tensor([0, 2, 1]), T_obs=2.5)
    with torch.no_grad():
        assert torch.equal(model.likelihood(seq), loaded.likelihood(seq))
    assert loaded.head._encoder is loaded.encoder
    assert loaded.encoder.max_steps == 8


def test_head_shares_encoder_weights_without_duplicate_state():
    model = _model()
    assert not any(k.startswith("head.") and "dynamics" in k for k in model.state_dict())
    assert model.head._encoder is model.encoder
    assert not any(m is model.encoder for m in model.head.modules())


def test_unbound_head_raises():
    head = ODEHead(4, D)
    with pytest.raises(RuntimeError, match="bind"):
        head.intensity(torch.zeros(2, 4), torch.zeros(2))


def test_extreme_batch_is_finite_forward_and_backward():
    model = _model(f_scale=3.0, hidden=8, max_steps=16)
    L = 120
    gaps = torch.full((L,), 1e-7, dtype=F64)
    gaps[::20] = 40.0  # long gaps hit the step cap
    ts = BatchedMVEventData([torch.cumsum(gaps, 0)], [(torch.arange(L) % D).long()])
    loss = -model.likelihood(ts).sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


# --- non-zero field variants of the shared-list checks ------------------------------------------


@pytest.mark.parametrize("c", [1.0, 37.0])
def test_time_scale_invariance_with_moving_field(c):
    base = _model(f_scale=0.8, max_steps=8)
    scaled = _model(f_scale=0.8, max_steps=8)
    scaled.load_state_dict(base.state_dict())
    with torch.no_grad():
        scaled.time_scale.fill_(c)
    t = [0.3, 0.9, 1.4, 2.6, 9.0]  # the last gap exceeds max_step * max_steps
    k = [0, 2, 1, 0, 1]
    q = [0.1, 0.5, 1.2, 2.0, 5.0, 8.9]
    with torch.no_grad():
        lam1 = torch.cat([base.intensity(torch.tensor([x], dtype=F64), _batch(t, k)) for x in q])
        lamc = torch.cat(
            [scaled.intensity(torch.tensor([c * x], dtype=F64), _batch([c * v for v in t], k)) for x in q]
        )
    torch.testing.assert_close(lamc * c, lam1, rtol=1e-10, atol=1e-12)


def test_sampler_matches_cdf_with_moving_field():
    import numpy as np

    model = _model(f_scale=0.8).float().eval()
    g = torch.Generator().manual_seed(3)
    ctxs = []
    for _ in range(60):
        k = int(torch.randint(2, 7, (1,), generator=g))
        ctxs.append(tpp.MVEventData(torch.cumsum(torch.rand(k, generator=g) + 0.05, 0), torch.randint(0, D, (k,), generator=g)))
    batch = BatchedMVEventData([c.time_points for c in ctxs], [c.event_types for c in ctxs])
    with torch.no_grad():
        drawn = torch.stack(
            [model.sample(c, num_steps=1, rng=1000 + i)[0].time_points[-1] for i, c in enumerate(ctxs)]
        ).float()
        pit = np.clip(model.cdf_time(drawn, batch, log=False).double().numpy(), 0.0, 1.0)
    ks = np.max(np.abs(np.sort(pit) - (np.arange(1, len(pit) + 1) - 0.5) / len(pit)))
    assert np.isfinite(pit).all() and ks < 0.30, ks


def test_encoder_swap_rebinds_the_head():
    model = _model(f_scale=0.8)
    new = ODEEncoder(num_event_types=D, hidden_dim=8, func_hidden=16, max_steps=8).double()
    model.encoder = new
    assert model.head._encoder is new

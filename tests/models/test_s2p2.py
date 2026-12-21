"""S2P2 oracles: the parallel scan against the sequential recurrence, the closed-form state evolution
against the matrix exponential and fine Euler steps, numerical equivalence with EasyTPP's S2P2 layers on
copied weights, left-limit consistency, numerical CI against Simpson, causality, single pass against
per-prefix evaluation, checkpoints and stability."""

import importlib
import os
import sys

import pytest
import torch

import torchpp as tpp
from helpers import encoder_model
from torchpp.modules.nn.s2p2 import S2P2Encoder, S2P2Head, _complex, _scan_decay
from torchpp.tpp.base_tpp import CIConfig
from torchpp.evaluation.next_event import evaluate_tpp
from torchpp.utils.event_data import BatchedMVEventData

D = 3
F64 = torch.float64


def _model(*, hidden=8, state=8, n_layers=2, input_dependent=False, seed=0, has_origin=False, enc_kw=None, **kw):
    """float64 model with the small initial state of the original enlarged so the state matters."""
    torch.manual_seed(seed)
    enc = S2P2Encoder(
        num_event_types=D, hidden_dim=hidden, state_dim=state, n_layers=n_layers, input_dependent=input_dependent,
        has_origin=has_origin, **(enc_kw or {}),
    )
    model = encoder_model(enc, "s2p2", **kw).double()
    with torch.no_grad():
        for layer in enc.layers:
            layer.initial_state.normal_(0, 0.3)
            layer.imag.mul_(0.3)  # slower oscillation, so that the quadrature checks are cheap
    return model


def _batch(times=(0.3, 0.9, 1.4, 2.6), types=(0, 2, 1, 0)):
    return BatchedMVEventData([torch.tensor(times, dtype=F64)], [torch.tensor(types)])


# --- parallel scan ----------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 5, 8, 13])
def test_scan_matches_sequential_recurrence(n):
    g = torch.Generator().manual_seed(n)
    decay = torch.exp(torch.complex(-torch.rand(2, n, 3, generator=g, dtype=F64), torch.randn(2, n, 3, generator=g, dtype=F64)))
    drive = torch.complex(torch.randn(2, n, 3, generator=g, dtype=F64), torch.randn(2, n, 3, generator=g, dtype=F64))
    x0 = torch.complex(torch.randn(2, 3, generator=g, dtype=F64), torch.randn(2, 3, generator=g, dtype=F64))
    x, ref = x0, []
    for i in range(n):
        x = decay[:, i] * x + drive[:, i]
        ref.append(x)
    torch.testing.assert_close(_scan_decay(decay, drive, x0), torch.stack(ref, 1), rtol=1e-12, atol=1e-12)


# --- closed-form evolution --------------------------------------------------------------------


def test_state_evolution_matches_matrix_exponential_and_euler():
    model = _model(n_layers=1)
    layer = model.encoder.layers[0]
    lam = layer.eigenvalues.detach()
    x = _complex(torch.randn(8, 2, dtype=F64))
    tau = 0.7
    closed = x * torch.exp(lam * tau)
    expm = torch.linalg.matrix_exp(torch.diag(lam) * tau) @ x
    torch.testing.assert_close(closed, expm, rtol=1e-12, atol=1e-12)
    n = 200_000
    euler = x.clone()
    for _ in range(n):
        euler = euler + (tau / n) * lam * euler
    torch.testing.assert_close(closed, euler, rtol=1e-4, atol=1e-5)
    assert (lam.real < 0).all()


def test_features_match_manual_layer_stack_with_matrix_exponential():
    model = _model(n_layers=3)
    enc = model.encoder
    with torch.no_grad():
        params = enc(_batch())[0, 1:2]  # (1, W): the states after the second event
        tau = torch.tensor([0.45], dtype=F64)
        got = enc.features(params, tau)
        P, nl = enc.state_dim, enc.n_layers
        x = _complex(params[:, : nl * P * 2].reshape(1, nl, P, 2))
        u = None
        for i, layer in enumerate(enc.layers):
            xi = torch.linalg.matrix_exp(torch.diag(layer.eigenvalues) * 0.45) @ x[0, i]
            u = layer.readout(xi[None], u)
    torch.testing.assert_close(got, u, rtol=1e-12, atol=1e-12)


# --- EasyTPP oracle ---------------------------------------------------------------------------


def _easytpp_llh():
    root = os.environ.get("EASYTPP_ROOT", os.path.expanduser("~/projects/EasyTemporalPointProcess"))
    if not os.path.isdir(os.path.join(root, "easy_tpp", "ssm")):
        pytest.skip("EasyTPP checkout not found (set EASYTPP_ROOT)")
    sys.path.insert(0, root)
    try:
        return importlib.import_module("easy_tpp.ssm.models").LLH
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"EasyTPP SSM layers do not import: {exc}")
    finally:
        sys.path.remove(root)


def _copy_from_easytpp(enc, llhs):
    """Copy the weights of EasyTPP's LLH layers into the encoder (float64 / complex128)."""
    pair = lambda z: torch.view_as_real(z.detach().to(torch.complex128))
    with torch.no_grad():
        for mine, ref in zip(enc.layers, llhs):
            mine.log_neg_real.copy_(ref.Lambda_P_log_neg_real.detach())
            mine.imag.copy_(ref.Lambda_P_imag.detach())
            mine.initial_state.copy_(pair(ref.initial_state_P))
            mine.C.copy_(pair(ref.C_tilde_HP))
            mine.E.copy_(pair(ref.E_tilde_PH))
            if not mine.is_first:
                mine.B.copy_(pair(ref.B_tilde_PH))
                mine.D.copy_(ref.D_HH.detach())
            mine.norm.load_state_dict({k: v.double() for k, v in ref.norm.state_dict().items()})
            mine.act.load_state_dict({k: v.double() for k, v in ref.act_func.state_dict().items()})
            if mine.input_dependent:
                mine.delta_net.load_state_dict({k: v.double() for k, v in ref.delta_net.state_dict().items()})


def _easytpp_reference(llhs, emb, dt, tau):
    """EasyTPP's S2P2 forward (right limits) and its evolve-and-read-out at ``tau`` after every event.

    Returns the stack output ``u`` of shape ``(B, N, G, H)`` for ``tau`` of shape ``(B, N, G)``.
    """
    left_u, right_u, right_us, xs = None, None, [None], []
    for layer in llhs:
        x, left_u_next, right_u_next = layer.forward(left_u, right_u, emb, dt, None)
        xs.append(x)
        right_us.append(right_u_next)
        left_u, right_u = left_u_next, right_u_next
    xs = torch.stack(xs, dim=-2)  # (B, N, L, P)
    u = None
    for i, layer in enumerate(llhs):
        x = layer.get_left_limit(xs[..., i, :], tau, next_left_u_GH=u, current_right_u_H=right_us[i])
        u = layer.depth_pass(current_left_x_P=x, current_left_u_H=u, prev_right_u_H=right_us[i])
    return u


@pytest.mark.parametrize(
    "n_layers,input_dependent,post_norm,act",
    [(1, False, False, "full_glu"), (2, False, False, "full_glu"), (3, True, False, "full_glu"),
     (2, True, True, "gelu"), (2, False, True, "gelu")],
)
def test_matches_easytpp_llh_stack(n_layers, input_dependent, post_norm, act):
    LLH = _easytpp_llh()
    torch.manual_seed(1)
    llhs = [
        LLH(P=8, H=8, act_func=act, pre_norm=True, post_norm=post_norm, simple_mark=True, is_first_layer=i == 0,
            relative_time=input_dependent, complex_values=True)
        for i in range(n_layers)
    ]
    for layer in llhs:  # non-trivial dynamics and input maps
        layer.initial_state_P.data = layer.initial_state_P.data * 300
        if input_dependent:
            layer.delta_net.weight.data *= 0.5
    model = _model(n_layers=n_layers, input_dependent=input_dependent, enc_kw={"post_norm": post_norm, "act_func": act})
    enc = model.encoder
    _copy_from_easytpp(enc, llhs)
    enc32 = enc.float()  # EasyTPP runs in float32 / complex64
    # The first event is at time 0, so EasyTPP's padded first rate (dt = 0) equals the origin rate.
    times = torch.tensor([[0.0, 0.5, 0.9, 1.7, 2.1, 3.4]])
    types = torch.tensor([[0, 2, 1, 1, 0, 2]])
    ts = BatchedMVEventData([times[0]], [types[0]])
    dt = torch.diff(times, prepend=torch.zeros(1, 1))
    tau = torch.tensor([[[0.0, 0.2, 0.6]] * 6])  # (1, 6, 3)
    with torch.no_grad():
        emb = enc32.mark_emb(ts.event_types_idx_safe)
        ref = _easytpp_reference(llhs, emb, dt, tau)  # (1, 6, 3, H)
        params = enc32(ts)  # (1, 6, W)
        mine = torch.stack([enc32.features(params, tau[..., g]) for g in range(3)], dim=2)
    torch.testing.assert_close(mine, ref, rtol=2e-4, atol=2e-5)


# --- left limits, CI, causality ---------------------------------------------------------------


@pytest.mark.parametrize("input_dependent", [False, True])
def test_left_limit_consistency(input_dependent):
    model = _model(input_dependent=input_dependent).eval()
    ts = _batch()
    tp = ts.time_points
    with torch.no_grad():
        seq = model._sequence_intensities(ts)
        at_q = model._intensities_at_queries(tp, ts)
        h = model.encoder(ts)
        prev = torch.cat([torch.zeros_like(tp[:, :1]), tp[:, :-1]], 1)
        manual = model.head.intensity(h[:, :-1], (tp - prev)[:, 1:])
        moved = model.head.intensity(h[:, :1], torch.zeros(1, 1, dtype=F64)) - model.head.intensity(
            h[:, :1], torch.full((1, 1), 0.5, dtype=F64)
        )
    assert moved.abs().max().item() > 1e-3  # the intensity evolves inside an interval
    torch.testing.assert_close(seq, at_q, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(seq[:, 1:], manual, rtol=1e-10, atol=1e-12)


def _simpson(model, ts, lo, hi, n=2000):
    x = torch.linspace(lo, hi, n + 1, dtype=F64)
    x[0] = x[0] + 1e-12 * max(1.0, abs(hi))  # right limit at the interval start
    with torch.no_grad():
        lam = model._intensities_at_queries(x[None], ts)[0]
    w = torch.ones(n + 1, dtype=F64)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return (lam * w[:, None]).sum(0) * (hi - lo) / n / 3.0


@pytest.mark.parametrize("input_dependent", [False, True])
def test_numerical_ci_matches_simpson(input_dependent):
    model = _model(input_dependent=input_dependent).eval()
    ts = _batch()
    edges = [0.3, 0.9, 1.4, 2.6]
    simpson = sum(_simpson(model, ts, a, b) for a, b in zip(edges[:-1], edges[1:]))
    with torch.no_grad():
        ci = model.cumulative_intensity(
            torch.tensor([2.6], dtype=F64), ts, T_low=torch.tensor([0.3], dtype=F64),
            ci_config=CIConfig(n_points=100, rule="trapezoidal"),
        )[0]
    assert ((ci - simpson).abs() / simpson).max().item() < 1e-3


@pytest.mark.parametrize("input_dependent", [False, True])
def test_intensity_and_ci_ignore_later_events(input_dependent):
    model = _model(input_dependent=input_dependent).eval()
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


def test_origin_column_is_the_initial_state():
    model = _model(has_origin=True).eval()
    ts = _batch()
    with torch.no_grad():
        h = model.encoder(ts)
        assert h.shape[1] == 5
        before = model._intensities_at_queries(torch.tensor([[0.1]], dtype=F64), ts)
        manual = model.head.intensity(h[:, :1], torch.tensor([[0.1]], dtype=F64))
    torch.testing.assert_close(before[:, :1], manual, rtol=1e-12, atol=1e-14)


# --- evaluation, checkpoints, structure ------------------------------------------------------


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("has_origin,input_dependent", [(False, False), (True, False), (False, True)])
def test_single_pass_matches_per_prefix(has_origin, input_dependent):
    g = torch.Generator().manual_seed(0)
    data = []
    for _ in range(4):
        k = int(torch.randint(2, 7, (1,), generator=g))
        t = torch.cumsum(torch.rand(k, generator=g, dtype=F64) * 0.6 + 0.02, 0)
        data.append(tpp.MVEventData(t, torch.randint(0, D, (k,), generator=g), T_obs=float(t[-1]) + 0.3))
    kw = {"token_roles": tpp.TokenRoles(has_origin=True)} if has_origin else {}
    model = _model(input_dependent=input_dependent, has_origin=has_origin, **kw).eval()
    a = evaluate_tpp(model, data, compute_marginals=False, method="per_prefix")
    b = evaluate_tpp(model, data, compute_marginals=False, method="single_pass")
    for k in ("joint_ll", "marginal_time_ll", "cond_type_ll"):
        assert b[k] == pytest.approx(a[k], abs=1e-8), k


@pytest.mark.parametrize("input_dependent", [False, True])
def test_checkpoint_round_trip(tmp_path, input_dependent):
    model = tpp.create_model(
        "s2p2", D, seed=0, arch={"encoder": {"hidden_dim": 8, "state_dim": 8, "input_dependent": input_dependent}}
    )
    path = tmp_path / "s2p2.pth"
    tpp.save_model(path, model)
    loaded = tpp.load_model(path)
    seq = tpp.MVEventData(torch.tensor([0.3, 1.1, 2.0]), torch.tensor([0, 2, 1]), T_obs=2.5)
    with torch.no_grad():
        assert torch.equal(model.likelihood(seq), loaded.likelihood(seq))
    assert loaded.head._encoder is loaded.encoder
    assert loaded.encoder.input_dependent is input_dependent


def test_head_shares_encoder_weights_without_duplicate_state():
    model = _model()
    assert not any(k.startswith("head.") and "layers" in k for k in model.state_dict())
    assert model.head._encoder is model.encoder
    assert not any(m is model.encoder for m in model.head.modules())


def test_unbound_head_raises():
    head = S2P2Head(4, 2, D)
    with pytest.raises(RuntimeError, match="bind"):
        head.intensity(torch.zeros(2, 4), torch.zeros(2))


def test_encoder_swap_rebinds_the_head():
    model = _model()
    new = S2P2Encoder(num_event_types=D, hidden_dim=8, state_dim=8).double()
    model.encoder = new
    assert model.head._encoder is new


def test_extreme_batch_is_finite_forward_and_backward():
    model = _model(n_layers=3, input_dependent=True)
    L = 120
    gaps = torch.full((L,), 1e-7, dtype=F64)
    gaps[::20] = 400.0
    ts = BatchedMVEventData([torch.cumsum(gaps, 0)], [(torch.arange(L) % D).long()])
    loss = -model.likelihood(ts).sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("c", [1.0, 37.0])
@pytest.mark.parametrize("input_dependent", [False, True])
def test_time_scale_invariance(c, input_dependent):
    base = _model(input_dependent=input_dependent)
    scaled = _model(input_dependent=input_dependent)
    scaled.load_state_dict(base.state_dict())
    with torch.no_grad():
        scaled.time_scale.fill_(c)
    t = [0.3, 0.9, 1.4, 2.6, 9.0]
    k = [0, 2, 1, 0, 1]
    q = [0.1, 0.5, 1.2, 2.0, 5.0, 8.9]
    with torch.no_grad():
        lam1 = torch.cat([base.intensity(torch.tensor([x], dtype=F64), _batch(t, k)) for x in q])
        lamc = torch.cat(
            [scaled.intensity(torch.tensor([c * x], dtype=F64), _batch([c * v for v in t], k)) for x in q]
        )
    torch.testing.assert_close(lamc * c, lam1, rtol=1e-10, atol=1e-12)

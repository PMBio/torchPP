"""ANHN oracles: numerical equivalence with EasyTPP's ANHN on copied weights, the pairwise decay structure
against a loop, causality, the numerical CI against Simpson, single pass against per-prefix evaluation,
checkpoints and gradients."""

import importlib
import os
import sys

import pytest
import torch

import torchpp as tpp
from torchpp.modules.nn.anhn import ANHNEncoder
from torchpp.tpp.base_tpp import CIConfig
from torchpp.tpp.neural import ANHNProcess
from torchpp.evaluation.next_event import evaluate_tpp
from torchpp.utils.event_data import BatchedMVEventData

D = 3
F64 = torch.float64


def _model(*, hidden=8, n_heads=2, seed=0, **kw):
    torch.manual_seed(seed)
    return ANHNProcess(ANHNEncoder(num_event_types=D, hidden_dim=hidden), n_heads=n_heads, **kw).double().eval()


def _batch(times=(0.3, 0.9, 1.4, 2.6), types=(0, 2, 1, 0)):
    return BatchedMVEventData([torch.tensor(times, dtype=F64)], [torch.tensor(types)])


# --- EasyTPP oracle ---------------------------------------------------------------------------


class _Cfg(dict):
    __getattr__ = dict.__getitem__


def _easytpp_anhn(hidden):
    root = os.environ.get("EASYTPP_ROOT", os.path.expanduser("~/projects/EasyTemporalPointProcess"))
    if not os.path.isdir(os.path.join(root, "easy_tpp", "model", "torch_model")):
        pytest.skip("EasyTPP checkout not found (set EASYTPP_ROOT)")
    sys.path.insert(0, root)
    try:
        cls = importlib.import_module("easy_tpp.model.torch_model.torch_anhn").ANHN
        cfg = _Cfg(
            loss_integral_num_sample_per_step=5, hidden_size=hidden, num_event_types=D, num_event_types_pad=D + 1,
            pad_token_id=D, thinning=None, gpu=-1, use_mc_samples=False, time_emb_size=hidden, use_ln=False,
            num_layers=1, num_heads=2, dropout=0.0,
        )
        return cls(cfg).double().eval()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"EasyTPP ANHN does not import: {exc}")
    finally:
        sys.path.remove(root)


def _copy_from_easytpp(model, ref):
    enc, head = model.encoder, model.head
    with torch.no_grad():
        enc.type_emb.weight.copy_(ref.layer_type_emb.weight)
        enc.rnn.load_state_dict(ref.layer_rnn.state_dict())
        head.base.load_state_dict(ref.layer_base_intensity[0].state_dict())
        head.query.load_state_dict(ref.layer_att.linears[0].state_dict())
        head.key.load_state_dict(ref.layer_att.linears[1].state_dict())
        head.delta.load_state_dict(ref.layer_time_delta[0].state_dict())
        head.linear.load_state_dict(ref.layer_intensity[0].state_dict())


def _intended_cumsum_dtime(dtime_seqs):
    """EasyTPP's ``compute_cumsum_dtime`` with the elapsed times its docstring describes.

    ``base[i, j] = t_i - t_j`` and ``target[i, j] = t_{i+1} - t_j`` for ``dtime_seqs[k] = t_{k+1} - t_k``.
    The released function flips the cumulative sum only once, so its elapsed times mix in later gaps.
    """
    u = torch.cat([torch.zeros_like(dtime_seqs[:, :1]), torch.cumsum(dtime_seqs, dim=1)[:, :-1]], dim=1)
    base = (u[:, :, None] - u[:, None, :]).unsqueeze(-1)
    return base, base + dtime_seqs[:, :, None, None]


@pytest.mark.parametrize("hidden", [8, 16])
def test_matches_easytpp_anhn_on_copied_weights(hidden):
    ref = _easytpp_anhn(hidden)
    model = _model(hidden=hidden, seed=3)
    _copy_from_easytpp(model, ref)
    ref.compute_cumsum_dtime = _intended_cumsum_dtime
    times = torch.tensor([[0.2, 0.5, 1.1, 1.3, 2.4, 3.0]], dtype=F64)
    types = torch.tensor([[0, 2, 1, 1, 0, 2]])
    ts = BatchedMVEventData([times[0]], [types[0]])
    dt = (times[:, 1:] - times[:, :-1])
    mask = torch.triu(torch.ones(5, 5), diagonal=1).bool()[None]
    with torch.no_grad():
        imply, (mu, alpha, delta), (base, target) = ref.forward(dt, types[:, :-1], mask)
        lam_ref = ref.layer_intensity(imply)  # at the next event, from the events before it
        mu_m, alpha_m, delta_m = model.head.pair_terms(model.encoder(ts)[:, :-1])
        lam_mid = ref.layer_intensity(  # half-way through every interval
            ref.compute_states_at_event_times(mu, alpha, delta, base + 0.5 * dt[:, :, None, None])
        )
        mid = times[:, :-1] + 0.5 * dt
        lam_mine_mid = model._intensities_at_queries(mid, ts)
        lam_mine = model._sequence_intensities(ts)[:, 1:]
    torch.testing.assert_close(mu_m, mu, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(alpha_m, alpha, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(delta_m, delta, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(lam_mine, lam_ref, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(lam_mine_mid, lam_mid, rtol=1e-9, atol=1e-11)


def test_released_easytpp_elapsed_times_depend_on_later_gaps():
    """The released ``compute_cumsum_dtime`` is not causal, which is why the oracle above substitutes it."""
    ref = _easytpp_anhn(8)
    a = torch.tensor([[0.3, 0.6, 0.5, 1.2]], dtype=F64)
    b = torch.tensor([[0.3, 0.6, 0.5, 2.7]], dtype=F64)
    base_a, _ = ref.compute_cumsum_dtime(a)
    base_b, _ = ref.compute_cumsum_dtime(b)
    assert not torch.allclose(base_a[:, :3, :3], base_b[:, :3, :3])  # elapsed times among the first events change
    ia, _ = _intended_cumsum_dtime(a)
    ib, _ = _intended_cumsum_dtime(b)
    torch.testing.assert_close(ia[:, :3, :3], ib[:, :3, :3])


def test_unused_easytpp_parameters_do_not_exist_here():
    """EasyTPP's ``lambda_w``, ``lambda_b``, ``layer_temporal_emb`` and the value projection never reach its output."""
    ref = _easytpp_anhn(8)
    assert not isinstance(ref.lambda_w, torch.nn.Parameter) and not isinstance(ref.lambda_b, torch.nn.Parameter)
    assert "lambda_w" not in dict(ref.named_parameters())


# --- structure --------------------------------------------------------------------------------


def test_intensity_matches_explicit_loop():
    model = _model(seed=1)
    ts = _batch()
    tp = ts.time_points[0]
    r = model.encoder(ts)[0]
    head = model.head
    q = torch.tensor([[0.1, 0.5, 1.0, 1.4, 2.0, 3.5]], dtype=F64)
    with torch.no_grad():
        got = model._intensities_at_queries(q, ts)[0]
        for n, t in enumerate(q[0]):
            i = int((tp < t).sum()) - 1  # last event strictly before t
            if i < 0:
                state = torch.zeros(8, dtype=F64)
            else:
                nh, dk = head.n_heads, 8 // head.n_heads
                qq = head.query(r[i]).view(nh, dk)
                kk = head.key(r[: i + 1]).view(i + 1, nh, dk)
                w = torch.softmax(torch.einsum("hd,jhd->hj", qq, kk) / dk**0.5, dim=-1).sum(0)  # (i+1,)
                state = torch.sigmoid(head.base(r[i]))
                for j in range(i + 1):
                    delta = torch.nn.functional.softplus(head.delta(torch.cat([r[j], r[i]])))
                    state = state + w[j] * r[j] * torch.exp(-delta * (t - tp[j]))
            ref = head.softplus(head.linear(state))
            torch.testing.assert_close(got[n], ref, rtol=1e-10, atol=1e-12)


def test_head_intensity_needs_event_times():
    with pytest.raises(NotImplementedError):
        _model().head.intensity(torch.zeros(1, 8), torch.zeros(1))


def test_n_heads_must_divide_width():
    with pytest.raises(ValueError, match="divide"):
        _model(hidden=8, n_heads=3)


# --- causality, CI, evaluation ----------------------------------------------------------------


def test_intensity_and_ci_ignore_later_events():
    model = _model()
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


def test_intensity_decays_towards_the_baseline_inside_an_interval():
    model = _model(seed=2)
    ts = _batch()
    q = torch.tensor([[0.31, 0.5, 0.89]], dtype=F64)
    with torch.no_grad():
        lam = model._intensities_at_queries(q, ts)[0, :, 0]
    assert lam.max() - lam.min() > 1e-4


def _simpson(model, ts, lo, hi, n=2000):
    x = torch.linspace(lo, hi, n + 1, dtype=F64)
    x[0] = x[0] + 1e-12 * max(1.0, abs(hi))  # right limit at the interval start
    with torch.no_grad():
        lam = model._intensities_at_queries(x[None], ts)[0]
    w = torch.ones(n + 1, dtype=F64)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return (lam * w[:, None]).sum(0) * (hi - lo) / n / 3.0


def test_numerical_ci_matches_simpson():
    model = _model()
    ts = _batch()
    edges = [0.3, 0.9, 1.4, 2.6]
    simpson = sum(_simpson(model, ts, a, b) for a, b in zip(edges[:-1], edges[1:]))
    with torch.no_grad():
        ci = model.cumulative_intensity(
            torch.tensor([2.6], dtype=F64), ts, T_low=torch.tensor([0.3], dtype=F64),
            ci_config=CIConfig(n_points=100, rule="trapezoidal"),
        )[0]
    assert ((ci - simpson).abs() / simpson).max().item() < 1e-3


@pytest.mark.filterwarnings("ignore")
def test_single_pass_matches_per_prefix():
    g = torch.Generator().manual_seed(0)
    data = []
    for _ in range(4):
        k = int(torch.randint(2, 7, (1,), generator=g))
        t = torch.cumsum(torch.rand(k, generator=g, dtype=F64) * 0.6 + 0.02, 0)
        data.append(tpp.MVEventData(t, torch.randint(0, D, (k,), generator=g), T_obs=float(t[-1]) + 0.3))
    model = _model()
    a = evaluate_tpp(model, data, compute_marginals=False, method="per_prefix")
    b = evaluate_tpp(model, data, compute_marginals=False, method="single_pass")
    for k in ("joint_ll", "marginal_time_ll", "cond_type_ll"):
        assert b[k] == pytest.approx(a[k], abs=1e-8), k


def test_checkpoint_round_trip(tmp_path):
    model = tpp.create_model("anhn", D, seed=0, arch={"encoder": {"hidden_dim": 8}, "head": {"n_heads": 4}})
    path = tmp_path / "anhn.pth"
    tpp.save_model(path, model)
    loaded = tpp.load_model(path)
    seq = tpp.MVEventData(torch.tensor([0.3, 1.1, 2.0]), torch.tensor([0, 2, 1]), T_obs=2.5)
    with torch.no_grad():
        assert torch.equal(model.likelihood(seq), loaded.likelihood(seq))
    assert loaded.head.n_heads == 4


def test_gradients_are_finite_on_a_padded_batch():
    model = _model().train()
    a = tpp.MVEventData(torch.tensor([0.2, 0.9, 1.5, 2.2, 2.9], dtype=F64), torch.tensor([0, 1, 2, 0, 1]), T_obs=3.2)
    b = tpp.MVEventData(torch.tensor([0.4, 1.0], dtype=F64), torch.tensor([2, 0]), T_obs=1.5)
    loss = -model.likelihood(BatchedMVEventData([a.time_points, b.time_points], [a.event_types, b.event_types])).sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

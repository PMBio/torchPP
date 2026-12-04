"""HawkesProcess(baseline, kernel, link) composition and the batched module primitives."""

import pytest
import torch

import torchpp as t
from torchpp.modules.intensity import (
    ConstantBaselineModule,
    ExpKernelModule,
    PiecewiseConstantKernelModule,
    SplineBaselineModule,
    SplineKernelModule,
)
from torchpp.tpp.hawkes import HawkesProcess
from torchpp.training import load_model, save_model
from torchpp.evaluation.next_event import evaluate_tpp

D = 3
ADDITIVE = [
    "const_exp_hawkes",
    "loglinear_exp_hawkes",
    "spline_exp_hawkes",
    "piecewise_exp_hawkes",
    "const_spline_hawkes",
    "const_piecewise_hawkes",
    "spline_spline_hawkes",
    "lowrank_exp_hawkes",
]


def _seqs(dtype, seed=0, n=6, ties=False):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        k = int(torch.randint(2, 15, (1,), generator=g))
        tm = torch.cumsum(torch.rand(k, generator=g, dtype=torch.float64) * 0.5 + 0.01, 0)
        if ties and k > 3:
            tm[2] = tm[1]
        out.append(t.MVEventData(tm.to(dtype), torch.randint(0, D, (k,), generator=g)))
    return out


def _model(model_type, scale, terminating=False):
    m = t.create_model(model_type, D, seed=0, terminating=terminating)
    m.eval()
    m.time_scale.fill_(scale)
    return m


def test_direct_composition_matches_the_registered_model():
    named = t.create_model("const_exp_hawkes", D, seed=0)
    assert type(named) is HawkesProcess
    direct = HawkesProcess(named.baseline, named.kernel, D)
    batch = t.BatchedMVEventData.from_sequences(_seqs(torch.float64))
    with torch.no_grad():
        assert torch.equal(direct.likelihood(batch), named.likelihood(batch))


def test_link_composition_matches_the_registered_inhibitive_model():
    named = t.create_model("inhibitive_const_exp_hawkes", D, seed=0)
    assert type(named) is HawkesProcess
    direct = HawkesProcess(named.baseline, named.kernel, D, link="softplus")
    assert not direct.is_additive and direct.ci_config == named.ci_config
    batch = t.BatchedMVEventData.from_sequences(_seqs(torch.float64))
    with torch.no_grad():
        torch.manual_seed(1)
        a = named.likelihood(batch)
        torch.manual_seed(1)
        b = direct.likelihood(batch)
    assert torch.equal(a, b)


def test_additive_process_refuses_unconstrained_modules():
    with pytest.raises(ValueError, match="non-negative kernel"):
        HawkesProcess(ConstantBaselineModule(D), ExpKernelModule(D, constrained=False), D)
    with pytest.raises(ValueError, match="non-negative baseline"):
        HawkesProcess(ConstantBaselineModule(D, constrained=False), ExpKernelModule(D), D)
    HawkesProcess(ConstantBaselineModule(D), ExpKernelModule(D, constrained=False), D, link="softplus")


def test_linked_process_refuses_closed_form():
    m = HawkesProcess(ConstantBaselineModule(D), ExpKernelModule(D), D, link="relu")
    batch = t.BatchedMVEventData.from_sequences(_seqs(torch.float64)[:2])
    ts = m._scaled_ts(batch)
    T = m._last_event_time(ts).double()
    with pytest.raises(NotImplementedError, match="numerical CIConfig"):
        m._closed_form_ci(ts, None, T)


def test_direct_composition_checkpoint_roundtrip(tmp_path):
    m = HawkesProcess(SplineBaselineModule(D, num_knots=4, delta_t=0.5), SplineKernelModule(D, num_knots=5, delta_t=0.2), D)
    path = tmp_path / "m.pth"
    save_model(path, m)
    loaded = load_model(path)
    batch = t.BatchedMVEventData.from_sequences(_seqs(torch.float64))
    with torch.no_grad():
        assert torch.equal(loaded.likelihood(batch), m.likelihood(batch))


@pytest.mark.parametrize("module", [
    lambda: ExpKernelModule(D, seed=0),
    lambda: SplineKernelModule(D, num_knots=5, delta_t=0.2, seed=0),
    lambda: PiecewiseConstantKernelModule(D, num_knots=4, delta_t=0.3, seed=0),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kernel_batched_cumulative_intensity_matches_single_calls(module, dtype):
    kernel = module()
    batch = t.BatchedMVEventData.from_sequences(_seqs(dtype))
    q = batch.last_event_time.double().unsqueeze(1) * torch.linspace(0.1, 1.2, 7, dtype=torch.float64)
    with torch.no_grad():
        batched = kernel.cumulative_intensity_at(q, batch)
        single = torch.stack([kernel.cumulative_intensity(q[:, k], batch) for k in range(q.shape[1])], dim=1)
    torch.testing.assert_close(batched, single, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("model_type", ADDITIVE)
@pytest.mark.parametrize("scale", [1.0, 2.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("terminating", [False, True])
@pytest.mark.parametrize("ties", [False, True])
def test_interval_ci_sums_to_global_closed_form(model_type, scale, dtype, terminating, ties):
    m = _model(model_type, scale, terminating)
    batch = t.BatchedMVEventData.from_sequences(_seqs(dtype, ties=ties and not terminating))
    with torch.no_grad():
        ts = m._scaled_ts(batch)
        T = m._last_event_time(ts).double() + 0.3
        lo, hi = m._interval_bounds(ts, None, T)
        ci = m._interval_ci(ts, lo, hi)
        if terminating:
            ci = ci * m._active_interval_mask(ts, lo)
        glob = m._closed_form_ci(ts, None, T)
    torch.testing.assert_close(ci.sum(dim=1), glob, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("model_type", ADDITIVE)
@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_single_pass_matches_per_prefix_for_hawkes(model_type, scale):
    m = _model(model_type, scale)
    seqs = _seqs(torch.float32, seed=3, n=8)
    a = evaluate_tpp(m, seqs, compute_marginals=False, method="single_pass")
    b = evaluate_tpp(m, seqs, compute_marginals=False, method="per_prefix")
    # float32 data: the per-prefix path rounds its scaled query times differently (~1e-8).
    for key in ("joint_ll", "marginal_time_ll", "cond_type_ll", "cond_top1_accuracy"):
        assert a[key] == pytest.approx(b[key], abs=1e-7), key


def test_auto_uses_single_pass_for_additive_hawkes():
    from torchpp.evaluation.single_pass import single_pass_is_faster

    assert single_pass_is_faster(t.create_model("spline_spline_hawkes", D, seed=0))
    assert not single_pass_is_faster(t.create_model("inhibitive_const_exp_hawkes", D, seed=0))

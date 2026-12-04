"""Excitation-matrix penalties of Hawkes models: values, proximal operators, lam=0 identity, wiring."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from torchpp.modules.structure_penalty import StructurePenalty, penalty_value, prox
from torchpp.training import create_model, default_fit_config, fit, load_model, save_model
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit

A = torch.tensor([[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 4.0, 0.0]], dtype=torch.float64)


def _batch(model):
    ts = MVEventData(torch.tensor([0.3, 0.9, 1.4], dtype=torch.float64), torch.tensor([0, 1, 0]), T_obs=2.0)
    return BatchedMVEventData(mv_events=[ts])


def _toy_sequences(n, D=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    seqs = []
    for _ in range(n):
        L = int(torch.randint(3, 12, (1,), generator=g))
        times = torch.cumsum(torch.rand(L, generator=g, dtype=torch.float64) + 0.05, 0)
        seqs.append(MVEventData(times, torch.randint(0, D, (L,), generator=g), T_obs=float(times[-1]) + 0.5))
    return seqs


def test_penalty_values():
    v = lambda **kw: float(penalty_value(A, StructurePenalty(**kw)))  # noqa: E731
    assert v(kind="l1") == 8.0
    assert v(kind="l1", exclude_diagonal=True) == 4.0
    assert v(kind="group", groups="source") == pytest.approx(3.0 + (1 + 16) ** 0.5)
    assert v(kind="group", groups="target") == pytest.approx(3.0 + 1.0 + 4.0)
    assert v(kind="nuclear") == pytest.approx(float(torch.linalg.svdvals(A).sum()))
    with pytest.raises(ValueError):
        StructurePenalty(kind="l2")


def test_proximal_operators():
    s = StructurePenalty("l1", 1.0)
    assert prox(A, s, 1.0).tolist() == [[2.0, 0, 0], [0, 0.0, 0], [0, 3.0, 0]]
    g = prox(A, StructurePenalty("group", 1.0, "source"), 1.0)  # column norms 3 and sqrt(17)
    assert g[0, 0] == pytest.approx(2.0)
    assert g[2, 1] == pytest.approx(4.0 * (1 - 1 / 17**0.5))
    n = prox(torch.diag(torch.tensor([3.0, 1.0], dtype=torch.float64)), StructurePenalty("nuclear", 1.0), 1.0)
    assert torch.allclose(n, torch.diag(torch.tensor([2.0, 0.0], dtype=torch.float64)))
    d = prox(A, StructurePenalty("l1", 1.0, exclude_diagonal=True), 10.0)
    assert d.diagonal().tolist() == A.diagonal().tolist() and d.sum() == A.diagonal().sum()
    assert torch.equal(prox(A, s, 0.0), A)


def test_regularization_scales_with_lam_and_has_gradient():
    model = create_model("const_exp_hawkes", D=3, seed=0).double()
    ts = _batch(model)
    assert float(model.regularization(ts)) == 0.0
    model.set_structure_penalty("l1", 0.5)
    alpha = model.kernel.transform_params()[0]
    reg = model.regularization(ts)
    assert float(reg.detach()) == pytest.approx(0.5 * float(alpha.detach().sum()))
    reg.backward()
    assert model.kernel.log_alpha.grad.abs().sum() > 0
    model.set_structure_penalty(None)
    assert float(model.regularization(ts)) == 0.0


def _numeric_branching(model):
    """Integral of ``kernel_values`` over the kernel support by the trapezoid rule, ``(D, D)``."""
    top = float(model.kernel.breakpoints().max()) * float(model.time_scale)
    grid = torch.linspace(0.0, top, 20001, dtype=torch.float64)
    return torch.trapezoid(model.kernel_values(grid).detach(), grid, dim=0)


@pytest.mark.parametrize("model_type", ["const_spline_hawkes", "const_piecewise_hawkes"])
def test_penalty_value_matches_numeric_integral(model_type):
    model = create_model(model_type, D=3, seed=0).double()
    for kind, groups, want in (
        ("l1", "source", lambda A: A.abs().sum()),
        ("group", "source", lambda A: A.norm(dim=0).sum()),
        ("group", "target", lambda A: A.norm(dim=1).sum()),
        ("nuclear", "source", lambda A: torch.linalg.svdvals(A).sum()),
    ):
        model.set_structure_penalty(kind, 0.7, groups=groups)
        got = model._regularization(None).detach()
        assert float(got) == pytest.approx(0.7 * float(want(_numeric_branching(model))), rel=2e-3), (kind, groups)
        assert model.regularization(_batch(model)).requires_grad


def test_penalty_on_lowrank_matches_factors():
    model = create_model("lowrank_exp_hawkes", D=3, seed=0).double()
    model.set_structure_penalty("l1", 2.0)
    U, V = model.branching_factors()
    assert float(model._regularization(None)) == pytest.approx(2.0 * float((U @ V.T).sum()))


def test_penalty_is_unit_free_for_prelink_kernels():
    # The pre-link kernel integral scales with the time unit; the penalty acts on the internal one.
    model = create_model("inhibitive_spline_spline_hawkes", D=2, seed=0).double()
    model.set_structure_penalty("l1", 1.0)
    ref = float(model._regularization(None))
    with torch.no_grad():
        model.time_scale.fill_(3.0)
    assert float(model._regularization(None)) == pytest.approx(ref, rel=1e-9)


def test_kernel_without_closed_form_integral_is_refused():
    model = create_model("inhibitive_spline_mlp_hawkes", D=2, seed=0)
    with pytest.raises(ValueError, match="closed-form"):
        model.set_structure_penalty("l1", 1.0)


def _fit(penalty, optimizer="adamw"):
    torch.manual_seed(0)
    model = create_model("const_exp_hawkes", D=2, terminating=False, seed=0)
    if penalty is not None:
        model.set_structure_penalty(**penalty)
    kw = dict(optimizer="lbfgs", grad_clip=0.0) if optimizer == "lbfgs" else dict(grad_clip=1.0)
    config = default_fit_config(
        num_steps=15 if optimizer == "adamw" else 5,
        learning_rate=0.05 if optimizer == "adamw" else 1.0,
        eval_freq=5,
        batch_size=8,
        **kw,
    )
    result = fit(model, _toy_sequences(30), _toy_sequences(10, seed=1), config, device="cpu", seed=3)
    return result.model.state_dict(), result


@pytest.mark.parametrize("optimizer", ["adamw", "lbfgs"])
@pytest.mark.parametrize("kind", ["l1", "group", "nuclear"])
def test_lam_zero_is_bit_identical(kind, optimizer):
    ref, r0 = _fit(None, optimizer)
    got, r1 = _fit(dict(kind=kind, lam=0.0), optimizer)
    assert all(torch.equal(ref[k], got[k]) for k in ref)
    assert r0.train_ll == r1.train_ll


def test_penalty_changes_training():
    ref, _ = _fit(None)
    got, _ = _fit(dict(kind="l1", lam=0.5))
    assert not torch.equal(ref["kernel.log_alpha"], got["kernel.log_alpha"])
    assert got["kernel.log_alpha"].mean() < ref["kernel.log_alpha"].mean()


def test_nuclear_with_excluded_diagonal_is_refused():
    with pytest.raises(ValueError, match="nuclear"):
        StructurePenalty("nuclear", 1.0, exclude_diagonal=True)
    with pytest.raises(ValueError, match="nuclear"):
        create_model("const_exp_hawkes", D=3, seed=0).set_structure_penalty("nuclear", 1.0, exclude_diagonal=True)


def _spec_of(model):
    return None if model.structure_penalty is None else dataclasses.asdict(model.structure_penalty)


def test_penalty_round_trips_through_checkpoint(tmp_path):
    model = create_model("const_exp_hawkes", D=3, seed=0)
    model.set_structure_penalty("group", 0.3, groups="target", exclude_diagonal=True)
    save_model(tmp_path / "m.pt", model)
    assert _spec_of(load_model(tmp_path / "m.pt")) == _spec_of(model)
    assert _spec_of(load_model(tmp_path / "m.pt", ci={"n_points": 50})) == _spec_of(model)  # rebuilt via create_model
    plain = create_model("const_exp_hawkes", D=3, seed=0)
    save_model(tmp_path / "p.pt", plain)
    assert load_model(tmp_path / "p.pt").structure_penalty is None


def test_penalty_from_arch_config(tmp_path):
    arch = {"structure_penalty": {"kind": "l1", "lam": 0.1, "exclude_diagonal": True}}
    model = create_model("const_exp_hawkes", D=3, seed=0, arch=arch)
    assert _spec_of(model) == {"kind": "l1", "lam": 0.1, "groups": "source", "exclude_diagonal": True}
    save_model(tmp_path / "a.pt", model)
    assert _spec_of(load_model(tmp_path / "a.pt")) == _spec_of(model)
    assert create_model("lowrank_exp_hawkes", D=3, seed=0, arch={"structure_penalty": {"kind": "l1", "lam": 1.0}})


def test_load_model_arch_override_of_the_penalty_takes_effect(tmp_path):
    model = create_model("const_exp_hawkes", D=3, seed=0, arch={"structure_penalty": {"kind": "l1", "lam": 0.02}})
    save_model(tmp_path / "m.pt", model)
    changed = load_model(tmp_path / "m.pt", structure_penalty={"kind": "group", "lam": 0.5})
    assert (changed.structure_penalty.kind, changed.structure_penalty.lam) == ("group", 0.5)
    assert changed.arch_config.structure_penalty == {"kind": "group", "lam": 0.5}
    partial = load_model(tmp_path / "m.pt", structure_penalty={"lam": 0.5})
    assert (partial.structure_penalty.kind, partial.structure_penalty.lam) == ("l1", 0.5)
    assert load_model(tmp_path / "m.pt", structure_penalty={}).structure_penalty is None
    assert _spec_of(load_model(tmp_path / "m.pt", ci={"n_points": 50}))["lam"] == 0.02  # other overrides keep it

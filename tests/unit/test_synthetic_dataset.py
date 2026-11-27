"""The registered ``synthetic`` dataset: loading, seeding, splits and the true log-likelihood."""

from pathlib import Path

import pytest
import torch

from torchpp.data.synthetic import (
    MV_HAWKES_BETA,
    MV_HAWKES_G,
    MV_HAWKES_MU,
    SyntheticDataset,
    true_ll_per_event,
)
from torchpp.modules.intensity import ConstantBaselineParams, ExpKernelParams
from torchpp.tpp.hawkes import ConstBaselineExpKernelHawkesProcess
from torchpp.training.dataset_registry import DATASET_REGISTRY, load_split
from torchpp.utils.evaluation import evaluate_tpp
from torchpp.utils.event_data import TokenRoles

DT = torch.float64


def _model(mu, G, beta, *, has_origin):
    D = len(mu)
    return ConstBaselineExpKernelHawkesProcess(
        D=D,
        baseline_params=ConstantBaselineParams(mu=torch.as_tensor(mu, dtype=DT)),
        kernel_params=ExpKernelParams(
            alpha=torch.as_tensor(G, dtype=DT), beta=torch.full((D, D), float(beta), dtype=DT)
        ),
        token_roles=TokenRoles(has_origin=has_origin),
    ).double().eval()


def _load(cfg, split="test"):
    return load_split("synthetic", cfg, Path("."), split)


def test_registered_and_loadable():
    assert "synthetic" in DATASET_REGISTRY
    ds = _load({"process": "hawkes1", "num_events": 30, "num_sequences": {"train": 5, "val": 3, "test": 4}}, "val")
    assert len(ds) == 3 and ds.num_event_types == 1 and not ds.terminating
    assert ds.token_roles.has_origin is True
    assert all(len(s.time_points) == 30 and float(s.T_obs) == float(s.time_points[-1]) for s in ds)
    mv = _load({"process": "mv_hawkes", "T": 20.0, "num_sequences": 2})
    assert mv.num_event_types == 3 and len(mv) == 2 and all(s.T_obs == 20.0 for s in mv)
    assert _load({"process": "hawkes1", "num_events": 20, "has_origin": False}).token_roles.has_origin is False


def test_config_validation():
    with pytest.raises(ValueError, match="process"):
        _load({"num_events": 10})
    with pytest.raises(ValueError, match="one of"):
        _load({"process": "nope"})
    with pytest.raises(ValueError, match="Unknown key"):
        _load({"process": "hawkes1", "num_event": 10})
    with pytest.raises(ValueError, match="num_events"):
        _load({"process": "mv_hawkes", "num_events": 10})
    with pytest.raises(ValueError, match="dataset.T"):
        _load({"process": "hawkes1", "T": 10.0})


def test_limit_and_determinism_and_disjoint_splits():
    cfg = {"process": "self_correcting", "num_events": 25, "num_sequences": {"train": 6, "val": 4, "test": 5}, "seed": 3}
    a, b = _load(cfg, "train"), _load(cfg, "train")
    assert all(torch.equal(x.time_points, y.time_points) for x, y in zip(a, b))
    assert a.true_ll_per_event() == b.true_ll_per_event()
    other = _load({**cfg, "seed": 4}, "train")
    assert not torch.equal(a[0].time_points, other[0].time_points)
    splits = {s: _load(cfg, s) for s in ("train", "val", "test")}
    firsts = [tuple(seq.time_points[:3].tolist()) for ds in splits.values() for seq in ds]
    assert len(set(firsts)) == len(firsts) == 15
    # sequences are independent of the number requested
    small = _load({**cfg, "limit_train_size": 2}, "train")
    assert len(small) == 2 and torch.equal(small[1].time_points, a[1].time_points)


@pytest.mark.parametrize("has_origin", [True, False])
def test_hawkes1_reference_matches_library(has_origin):
    ds = _load({"process": "hawkes1", "num_events": 60, "num_sequences": 8, "seed": 1})
    model = _model([[0.2]][0], [[0.8]], 1.0, has_origin=has_origin)
    got = evaluate_tpp(model, ds, compute_marginals=False)["ll_per_event"]
    want = true_ll_per_event(ds, has_origin=has_origin)
    print(f"hawkes1 origin={has_origin} library={got:.12f} truth={want:.12f}")
    assert got == pytest.approx(want, abs=1e-8, rel=0)


@pytest.mark.parametrize("has_origin", [True, False])
@pytest.mark.parametrize("T, n, seed", [(40.0, 10, 2), (3.0, 40, 5)])
def test_mv_hawkes_reference_matches_library(has_origin, T, n, seed):
    ds = _load({"process": "mv_hawkes", "T": T, "num_sequences": n, "seed": seed})
    if T == 3.0:
        assert min(len(s.time_points) for s in ds) == 0  # empty windows are scored too
    model = _model(MV_HAWKES_MU, MV_HAWKES_G, MV_HAWKES_BETA, has_origin=has_origin)
    got = evaluate_tpp(model, ds, compute_marginals=False)["ll_per_event"]
    want = ds.true_ll_per_event(has_origin=has_origin)
    print(f"mv_hawkes origin={has_origin} library={got:.12f} truth={want:.12f}")
    assert got == pytest.approx(want, abs=1e-8, rel=0)


def test_reference_default_follows_dataset_roles_and_origin_changes_value():
    ds = _load({"process": "hawkes1", "num_events": 40, "num_sequences": 5})
    assert ds.true_ll_per_event() == ds.true_ll_per_event(has_origin=True)
    assert ds.true_ll_per_event(has_origin=False) != ds.true_ll_per_event(has_origin=True)

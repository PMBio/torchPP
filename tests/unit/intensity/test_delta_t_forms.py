"""Accepted forms of ``delta_t`` in the Hawkes knot modules."""

import pytest
import torch
from torchpp.modules.intensity import (
    MLPSplineKernelModule,
    PiecewiseConstantBaselineModule,
    PiecewiseConstantKernelModule,
    PiecewiseConstantKernelParams,
    SplineBaselineModule,
    SplineKernelModule,
    SplineKernelParams,
)

D, K = 2, 4


def _modules(delta_t):
    return {
        "spline_baseline": SplineBaselineModule(D, K, delta_t, seed=0),
        "pc_baseline": PiecewiseConstantBaselineModule(D, K, delta_t, seed=0),
        "spline_kernel": SplineKernelModule(D, K, delta_t, seed=0),
        "pc_kernel": PiecewiseConstantKernelModule(D, K, delta_t, seed=0),
        "mlp_kernel": MLPSplineKernelModule(D, K, delta_t, seed=0),
    }


@pytest.mark.parametrize("delta_t", [2, 2.0, torch.tensor(2.0), torch.tensor([2.0])])
def test_uniform_spacing_forms_agree(delta_t):
    reference = _modules(2.0)
    for name, module in _modules(delta_t).items():
        assert torch.equal(module.knot_locs, reference[name].knot_locs), name


def test_kernel_knots_come_from_delta_t_not_params():
    h = torch.rand(D, D, K)
    spline = SplineKernelModule(D, K, 1.0, params=SplineKernelParams(h, torch.full((K,), 5.0)))
    pc = PiecewiseConstantKernelModule(D, K, 1.0, params=PiecewiseConstantKernelParams(h, torch.full((K,), 5.0)))
    assert spline.knot_locs.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert pc.knot_locs.tolist() == [0.0, 1.0, 2.0, 3.0]

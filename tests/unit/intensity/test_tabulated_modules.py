"""Shared bases of the tabulated kernels and baselines: structure, state_dict keys, and values against a direct sum."""

import pytest
import torch

from torchpp.modules.intensity import (
    BaselineIntensityModule,
    ConstantBaselineModule,
    KernelIntensityModule,
    PiecewiseConstantBaselineModule,
    PiecewiseConstantKernelModule,
    SplineBaselineModule,
    SplineKernelModule,
    _IntensityComponent,
    _TabulatedBaselineModule,
    _TabulatedKernelModule,
)
from torchpp.utils.event_data import BatchedMVEventData, MVEventData
from torchpp.utils.math import LinearSpline, PiecewiseConstant

pytestmark = pytest.mark.unit

D = 3


def _batch():
    g = torch.Generator().manual_seed(1)
    seqs = []
    for n in (6, 3, 0):
        t = torch.sort(torch.rand(n, generator=g, dtype=torch.float64) * 4.0).values
        seqs.append(MVEventData(t, torch.randint(0, D, (n,), generator=g), T_obs=4.5))
    return BatchedMVEventData.from_sequences(seqs)


KERNELS = [
    (SplineKernelModule, LinearSpline, ["log_h_knots", "log_tail_delta", "knot_locs"]),
    (PiecewiseConstantKernelModule, PiecewiseConstant, ["log_h_knots", "log_tail_delta", "knot_locs", "bin_widths"]),
]


def test_class_hierarchy():
    assert issubclass(BaselineIntensityModule, _IntensityComponent)
    assert issubclass(KernelIntensityModule, _IntensityComponent)
    assert issubclass(_TabulatedKernelModule, KernelIntensityModule)
    assert issubclass(_TabulatedBaselineModule, BaselineIntensityModule)
    for cls in (SplineKernelModule, PiecewiseConstantKernelModule):
        assert issubclass(cls, _TabulatedKernelModule)
    for cls in (SplineBaselineModule, PiecewiseConstantBaselineModule):
        assert issubclass(cls, _TabulatedBaselineModule)


@pytest.mark.parametrize("cls,interp,keys", KERNELS)
def test_kernel_state_dict_keys_and_interpolant(cls, interp, keys):
    mod = cls(D, num_knots=4, delta_t=0.5, seed=0)
    assert mod._interp is interp
    assert sorted(mod.state_dict()) == sorted(keys)


@pytest.mark.parametrize("cls,interp", [(SplineBaselineModule, LinearSpline), (PiecewiseConstantBaselineModule, PiecewiseConstant)])
def test_baseline_state_dict_keys_and_interpolant(cls, interp):
    mod = cls(D, num_knots=4, delta_t=0.5, seed=0)
    assert mod._interp is interp
    assert sorted(mod.state_dict()) == ["h_knots", "knot_locs"]


@pytest.mark.parametrize("cls,interp,keys", KERNELS)
def test_kernel_values_match_direct_sum(cls, interp, keys):
    mod = cls(D, num_knots=4, delta_t=0.5, seed=0).double()
    ts = _batch()
    h, locs = mod.transform_params()
    h, locs = h.double(), locs.double()
    t = torch.tensor([4.5, 4.5, 4.5], dtype=torch.float64)
    T = t.unsqueeze(1).expand(3, D)
    want_lam = torch.zeros(3, D, dtype=torch.float64)
    want_cum = torch.zeros(3, D, dtype=torch.float64)
    want_ev = torch.zeros(3, ts.time_points.shape[1], dtype=torch.float64)
    for b in range(3):
        n = int(ts.event_mask[b].sum())
        for i in range(n):
            src = int(ts.event_types[b, i])
            dt = t[b] - ts.time_points[b, i]
            for d in range(D):
                row = h[d, src].unsqueeze(0)
                want_lam[b, d] += interp.interpolate_flat(locs, row, dt.view(1))[0]
                want_cum[b, d] += interp.integrate_flat(locs, row, dt.view(1))[0]
            for j in range(i):
                if ts.time_points[b, i] > ts.time_points[b, j]:
                    row = h[int(ts.event_types[b, i]), int(ts.event_types[b, j])].unsqueeze(0)
                    gap = (ts.time_points[b, i] - ts.time_points[b, j]).view(1)
                    want_ev[b, i] += interp.interpolate_flat(locs, row, gap)[0]
    torch.testing.assert_close(mod.intensity(t, ts), want_lam, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(mod.cumulative_intensity(T, ts), want_cum, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(mod.event_intensities(ts), want_ev, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("cls", [SplineBaselineModule, PiecewiseConstantBaselineModule])
def test_baseline_values_match_interpolant(cls):
    mod = cls(D, num_knots=4, delta_t=0.5, seed=0).double()
    ts = _batch()
    (h,) = mod.get_heights()
    h, locs = h.double(), mod.knot_locs.double()
    t = torch.tensor([0.3, 1.2, 5.0], dtype=torch.float64)
    torch.testing.assert_close(mod.intensity(t, ts), mod._interp.interpolate(locs, h, t))
    torch.testing.assert_close(
        mod.cumulative_intensity(t, ts), mod._interp.integrate(x_knots=locs, y_knots=h, t=t.unsqueeze(1).expand(3, D))
    )


def test_component_base_normalises_end_time_and_names_the_component():
    base = ConstantBaselineModule(D, seed=0)
    ts = _batch()
    full = base.cumulative_intensity(torch.tensor([1.0, 2.0, 3.0]), ts)
    assert full.shape == (3, D)
    assert torch.equal(base.cumulative_intensity(torch.tensor([[1.0], [2.0], [3.0]]), ts), full)
    with pytest.raises(NotImplementedError, match="kernels used with analytical CI"):
        KernelIntensityModule._cumulative_intensity(SplineKernelModule(D, num_knots=3, delta_t=0.5), torch.zeros(1, D), ts)
    with pytest.raises(NotImplementedError, match="baselines used with analytical CI"):
        BaselineIntensityModule._cumulative_intensity(base, torch.zeros(1, D), ts)

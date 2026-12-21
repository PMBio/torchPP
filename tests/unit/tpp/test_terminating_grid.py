"""Finished rows of a terminating process do not extend the grid or trigger the mass-at-infinity warning."""

import warnings

import pytest
import torch
from torchpp import create_model
from torchpp.utils.event_data import BatchedMVEventData, MVEventData
import torchpp.utils.intensity_grid as ig


def _seq(t, m):
    return MVEventData(torch.tensor(t, dtype=torch.float64), torch.tensor(m))


@pytest.mark.parametrize("name", ["const_exp_hawkes", "thp"])
def test_finished_row_is_resolved_without_warning_or_extension(name, monkeypatch):
    calls = []
    orig = ig.IntensityGrid.extend
    monkeypatch.setattr(ig.IntensityGrid, "extend", lambda self, *a, **k: calls.append(1) or orig(self, *a, **k))
    model = create_model(name, D=2, seed=0, terminating=True).eval()
    mixed = BatchedMVEventData(mv_events=[_seq([0.3, 0.7], [0, 1]), _seq([0.5], [0])])  # first row finished
    alone = BatchedMVEventData(mv_events=[_seq([0.5], [0])])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean = model.time_mean(mixed)
        n_mixed = len(calls)
        calls.clear()
        ref = model.time_mean(alone)
        n_alone = len(calls)
    assert torch.isinf(mean[0]) and torch.isfinite(mean[1])
    assert float(mean[1]) == pytest.approx(float(ref[0]), rel=1e-6)
    assert n_mixed == n_alone

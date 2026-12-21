"""History-lookup helpers of the neural models: column gather, interval starts, per-event parameters."""

import pytest
import torch

from helpers import create_model
from torchpp.tpp.neural import _gather_cols, _interval_starts
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit


def _batch():
    seqs = [
        MVEventData(torch.tensor([0.4, 1.1, 1.1, 2.0]), torch.tensor([0, 1, 2, 0]), T_obs=3.0),
        MVEventData(torch.tensor([0.7]), torch.tensor([1]), T_obs=3.0),
    ]
    return BatchedMVEventData.from_sequences(seqs)


def test_gather_cols_matches_loop():
    full = torch.randn(3, 5, 2, 4)
    col = torch.randint(0, 5, (3, 6))
    got = _gather_cols(full, col)
    assert got.shape == (3, 6, 2, 4)
    for b in range(3):
        for m in range(6):
            assert torch.equal(got[b, m], full[b, col[b, m]])


def test_gather_cols_plain_columns():
    full = torch.randn(2, 4)
    col = torch.tensor([[3, 0], [1, 1]])
    assert torch.equal(_gather_cols(full, col), torch.gather(full, 1, col))


def test_interval_starts_prepends_zero():
    tp = torch.tensor([[0.5, 1.0], [0.25, 2.0]], dtype=torch.float64)
    out = _interval_starts(tp)
    assert out.dtype == tp.dtype
    assert torch.equal(out, torch.tensor([[0.0, 0.5, 1.0], [0.0, 0.25, 2.0]]))
    assert _interval_starts(tp[:, :0]).shape == (2, 1)


@pytest.mark.parametrize("name", ["intensity_free", "quantile_tpp", "thp"])
def test_event_params_tau_is_time_since_previous_distinct_event(name):
    model = create_model(name).eval()
    ts = _batch()
    params, tau = model._event_params(ts)
    assert params.shape[:2] == ts.time_points.shape
    # Simultaneous events share a column: tau of the second 1.1 is measured from 0.4.
    assert torch.allclose(tau[0], torch.tensor([0.4, 0.7, 0.7, 0.9]), atol=1e-6)
    assert torch.allclose(tau[1, 0], torch.tensor(0.7), atol=1e-6)
    real = ts.event_mask
    assert torch.allclose(model._event_starts(ts)[real], (ts.time_points - tau)[real], atol=1e-6)

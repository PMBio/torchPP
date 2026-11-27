"""Test-split reporting."""

import pytest
import torch

from torchpp.data.benchmark_data import BenchmarkDataset
from torchpp.training.training_helpers import print_test_split_note, test_split_report
from torchpp.utils.event_data import MVEventData

pytestmark = pytest.mark.unit


def _seqs(gaps):
    """One sequence per entry of ``gaps``: three events with constant inter-event time ``g``,
    starting at an arbitrary offset."""
    out = []
    for g in gaps:
        t = 100.0 + torch.arange(3, dtype=torch.float64) * g
        out.append(MVEventData(t, torch.zeros(3, dtype=torch.long), T_obs=float(t[-1]) + 1.0))
    return out


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "taxi"
    d.mkdir()
    torch.save(_seqs([1.0, 1.0, 5.0, 5.0]), d / "train.pt")
    torch.save(_seqs([3.0, 3.0]), d / "test.pt")
    return d


def test_test_test_split_report(data_dir, capsys):
    full = BenchmarkDataset(data_dir, "train", "taxi")
    sub = BenchmarkDataset(data_dir, "train", "taxi", limit_size=2)
    assert test_split_report(full) == {"num_test_sequences": 4, "test_split_size": 4, "test_subsampled": False}
    rep = test_split_report(sub)
    assert rep == {"num_test_sequences": 2, "test_split_size": 4, "test_subsampled": True}
    print_test_split_note(rep)
    assert "2 of 4" in capsys.readouterr().out
    assert test_split_report([1, 2, 3])["test_subsampled"] is None

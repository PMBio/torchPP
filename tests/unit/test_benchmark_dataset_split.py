"""BenchmarkDataset time shift: computed per split, after ``limit_size``."""

import pytest
import torch

from torchpp.data.benchmark_data import BenchmarkDataset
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
    torch.save(_seqs([2.0, 2.0]), d / "test.pt")
    return d


def _first_times(ds):
    return [float(ds[i]["time_points"][0]) for i in range(len(ds))]


def test_shift_is_the_mean_inter_event_time_of_each_split(data_dir):
    train = BenchmarkDataset(data_dir, "train", "taxi")
    test = BenchmarkDataset(data_dir, "test", "taxi")
    assert _first_times(train) == pytest.approx([3.0] * 4)  # mean gap of the train split: (1+1+5+5)/4
    assert _first_times(test) == pytest.approx([2.0] * 2)


def test_shift_is_computed_after_limit_size(data_dir):
    limited = BenchmarkDataset(data_dir, "train", "taxi", limit_size=2)
    assert _first_times(limited) == pytest.approx([1.0, 1.0])  # mean gap of the first two sequences
    assert len(limited) == 2

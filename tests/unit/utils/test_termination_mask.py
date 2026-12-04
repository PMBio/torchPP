"""termination_mask on a terminating batch."""

import pytest
import torch

from torchpp.utils.event_data import BatchedMVEventData, MVEventData, termination_mask

pytestmark = pytest.mark.unit


def _batch():
    return BatchedMVEventData.from_sequences([MVEventData(torch.tensor([1.0, 2.0]), torch.tensor([0, 1]), T_obs=3.0)])


def test_mask_marks_the_types_that_have_not_occurred():
    assert termination_mask(_batch(), 3, True).tolist() == [[False, False, True]]


def test_query_times_restrict_to_earlier_events():
    assert termination_mask(_batch(), 3, True, t=torch.tensor([1.5])).tolist() == [[False, True, True]]

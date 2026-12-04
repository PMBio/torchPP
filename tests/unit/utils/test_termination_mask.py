"""termination_mask: the documented ``full`` parameter."""

import pytest
import torch

from torchpp.utils.event_data import BatchedMVEventData, MVEventData, termination_mask

pytestmark = pytest.mark.unit


def _batch():
    return BatchedMVEventData.from_sequences([MVEventData(torch.tensor([1.0, 2.0]), torch.tensor([0, 1]), T_obs=3.0)])


def test_full_is_accepted_and_does_not_change_the_result():
    ts = _batch()
    assert torch.equal(termination_mask(ts, 3, True, full=True), termination_mask(ts, 3, True))
    assert termination_mask(ts, 3, True).tolist() == [[False, False, True]]


def test_full_with_query_times_raises():
    with pytest.raises(ValueError, match="full=True"):
        termination_mask(_batch(), 3, True, t=torch.tensor([1.5]), full=True)

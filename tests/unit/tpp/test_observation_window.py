"""One observation-window rule for the likelihood and the objectives; one-row-batch unwrapping for ``sample``."""

from __future__ import annotations

import pytest
import torch

from helpers import create_model
from torchpp.tpp import objectives
from torchpp.utils.event_data import BatchedMVEventData, MVEventData, TokenRoles

pytestmark = pytest.mark.unit


def _mixed_batch():
    seqs = [
        MVEventData(torch.tensor([0.5, 1.2, 2.0], dtype=torch.float64), torch.tensor([0, 1, 0]), T_obs=3.0),
        MVEventData(torch.tensor([], dtype=torch.float64), torch.tensor([], dtype=torch.long), T_obs=2.0),
        MVEventData(torch.tensor([0.9], dtype=torch.float64), torch.tensor([1]), T_obs=1.5),
    ]
    return BatchedMVEventData.from_sequences(seqs)


def test_observation_start_follows_the_origin():
    batch = _mixed_batch()
    for has_origin in (True, False):
        model = create_model("const_exp_hawkes").double()
        model._has_origin = has_origin
        start = model._observation_start(batch)
        if has_origin:
            assert start is None
        else:
            assert torch.equal(start, torch.tensor([0.5, 0.0, 0.9], dtype=torch.float64))


def test_objective_windows_use_the_model_rule():
    batch = _mixed_batch()
    for has_origin in (True, False):
        model = create_model("const_exp_hawkes").double()
        model._has_origin = has_origin
        low, T = objectives._windows(model, batch)
        expected = torch.zeros(3, dtype=torch.float64) if has_origin else torch.tensor([0.5, 0.0, 0.9], dtype=torch.float64)
        assert torch.equal(low, expected) and torch.equal(T, batch.T_obs)


def test_no_events_batch_has_no_start_shift():
    model = create_model("const_exp_hawkes").double()
    model._has_origin = False
    empty = BatchedMVEventData.from_sequences(
        [MVEventData(torch.tensor([], dtype=torch.float64), torch.tensor([], dtype=torch.long), T_obs=1.0)]
    )
    assert model._observation_start(empty) is None


@pytest.mark.parametrize("name", ["const_exp_hawkes", "intensity_free"])
def test_sample_refuses_a_batch_with_the_same_message_in_both_families(name):
    model = create_model(name).double()
    batch = _mixed_batch()
    with pytest.raises(
        ValueError, match=r"sample\(\) rolls one sequence forward; got a batch of 3\. Pass an MVEventData or a one-row batch\."
    ):
        model.sample(batch)


def test_generative_sample_refuses_a_batch():
    model = create_model("add_thin", d=1)
    batch = BatchedMVEventData.from_sequences(
        [MVEventData(torch.tensor([0.5]), torch.tensor([0]), T_obs=1.0)] * 2
    )
    with pytest.raises(ValueError, match=r"^sample\(\) draws one sequence; got a batch of 2\.$"):
        model.sample(batch)

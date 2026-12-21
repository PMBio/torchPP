"""Heads declare their left-state property; composed neural models read it."""

import pytest
import torch

from helpers import MODEL_TYPES, create_model
from torchpp.modules.nn.encoder import GRUEncoder, ODEEncoder
from torchpp.modules.nn.heads import CTLSTMHead, ODEHead, PoissonHead
from torchpp.tpp.neural import NeuralTPP
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit

_LEFT_STATE = {"nhp", "odetpp", "s2p2", "anhn"}


def _batch():
    seq = MVEventData(torch.tensor([0.4, 1.1, 1.3]), torch.tensor([0, 1, 0]), T_obs=2.0)
    return BatchedMVEventData.from_sequences([seq])


def test_flag_values_of_registered_models():
    """The left-state flags of every registered model."""
    got_left = set()
    for name in MODEL_TYPES:
        model = create_model(name)
        if not hasattr(model, "_interval_hook_includes_left_event"):
            continue  # density models
        if model._interval_hook_includes_left_event:
            got_left.add(name)
    assert got_left == _LEFT_STATE


def test_head_flags():
    assert not PoissonHead(4, 2).params_are_left_state
    assert CTLSTMHead(4, 2).params_are_left_state
    assert ODEHead(4, 2).params_are_left_state


def test_composed_ode_model_binds_its_head():
    """``NeuralTPP(ODEEncoder, ODEHead)`` needs no manual ``bind`` and follows a replaced encoder."""
    enc = ODEEncoder(num_event_types=2, hidden_dim=8, func_hidden=16, max_steps=8)
    model = NeuralTPP(enc, ODEHead(enc.hidden_dim, 2))
    assert torch.isfinite(model.likelihood(_batch())).all()
    enc2 = ODEEncoder(num_event_types=2, hidden_dim=8, func_hidden=16, max_steps=8)
    model.encoder = enc2
    assert model.head.__dict__["_encoder"] is enc2


def test_neural_tpp_over_a_left_state_head_takes_its_interval_flag_from_the_head():
    from torchpp.modules.nn.encoder import ContTimeLSTMEncoder

    enc = ContTimeLSTMEncoder(num_event_types=2, hidden_dim=8)
    model = NeuralTPP(enc, CTLSTMHead(8, 2))
    assert isinstance(model, NeuralTPP)
    assert model._interval_hook_includes_left_event is True
    assert model._interval_hook_includes_left_event == model.head.params_are_left_state
    plain = NeuralTPP(GRUEncoder(num_event_types=2, n_embd=8), PoissonHead(8, 2))
    assert type(plain) is NeuralTPP and plain._interval_hook_includes_left_event is False

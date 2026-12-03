"""Component properties are declared by heads and intensity modules; composed models read them."""

import pytest
import torch

from helpers import MODEL_TYPES, create_model
from torchpp.modules.intensity import (
    ConstantBaselineModule,
    ExpKernelModule,
    PiecewiseConstantBaselineModule,
    PiecewiseConstantKernelModule,
)
from torchpp.modules.nn.encoder import GRUEncoder, ODEEncoder
from torchpp.modules.nn.heads import CTLSTMHead, ODEHead, PiecewiseConstantHead, PoissonHead
from torchpp.tpp.baseline import BaselineTPP
from torchpp.tpp.hawkes import HawkesProcess
from torchpp.tpp.neural import NeuralTPP
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit

_NOT_SMOOTH = {
    "neural_piecewise_constant", "piecewise_exp_hawkes", "const_piecewise_hawkes", "piecewise_poisson",
    "neural_spline", "spline_poisson", "spline_exp_hawkes", "const_spline_hawkes", "spline_spline_hawkes",
    "inhibitive_spline_exp_hawkes", "inhibitive_spline_mlp_hawkes", "inhibitive_spline_mlpspline_hawkes",
    "inhibitive_spline_spline_hawkes",
}
_LEFT_STATE = {"nhp", "odetpp", "s2p2", "anhn"}


def _batch():
    seq = MVEventData(torch.tensor([0.4, 1.1, 1.3]), torch.tensor([0, 1, 0]), T_obs=2.0)
    return BatchedMVEventData.from_sequences([seq])


def test_flag_values_of_registered_models():
    """The flags of every registered model are the values the named classes used to declare."""
    got_smooth, got_left = set(), set()
    for name in MODEL_TYPES:
        model = create_model(name)
        if not hasattr(model, "_interval_hook_includes_left_event"):
            continue  # density models
        if not model._smooth_in_time:
            got_smooth.add(name)
        if model._interval_hook_includes_left_event:
            got_left.add(name)
    assert got_smooth == _NOT_SMOOTH
    assert got_left == _LEFT_STATE


def test_composed_neural_piecewise_refuses_score_matching():
    enc = GRUEncoder(num_event_types=2, n_embd=8)
    model = NeuralTPP(enc, PiecewiseConstantHead(8, 2, num_bins=3, knot_gaps=torch.ones(3), t_max=3.0))
    assert not model._smooth_in_time
    model.set_objective("score_matching")
    with pytest.raises(ValueError, match="piecewise constant"):
        model.loss(_batch())


def test_composed_hawkes_piecewise_kernel_refuses_score_matching():
    model = HawkesProcess(
        ConstantBaselineModule(3), PiecewiseConstantKernelModule(3, num_knots=3, delta_t=0.5), 3
    )
    assert not model._smooth_in_time
    smooth = HawkesProcess(ConstantBaselineModule(3), ExpKernelModule(3), 3)
    assert smooth._smooth_in_time
    model.set_objective("score_matching")
    with pytest.raises(ValueError, match="piecewise constant"):
        model.loss(_batch())


@pytest.mark.parametrize("name", [
    "spline_poisson", "neural_spline", "const_spline_hawkes", "inhibitive_spline_mlpspline_hawkes",
])
def test_linear_spline_models_refuse_score_matching(name):
    model = create_model(name)
    assert not model._smooth_in_time
    model.set_objective("score_matching")
    with pytest.raises(ValueError, match="piecewise linear"):
        model.loss(_batch())


def test_composed_hawkes_piecewise_baseline_is_not_smooth():
    model = HawkesProcess(
        PiecewiseConstantBaselineModule(3, num_knots=3, delta_t=0.5), ExpKernelModule(3), 3
    )
    assert not model._smooth_in_time


def test_head_flags():
    assert PoissonHead(4, 2).smooth_in_time and not PoissonHead(4, 2).params_are_left_state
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


def test_plain_neural_tpp_over_a_left_state_head_agrees_with_the_head():
    from torchpp.modules.nn.encoder import ContTimeLSTMEncoder
    from torchpp.tpp.neural import NHPProcess

    enc = ContTimeLSTMEncoder(num_event_types=2, hidden_dim=8)
    model = NeuralTPP(enc, CTLSTMHead(8, 2))
    assert isinstance(model, NeuralTPP)
    assert model._interval_hook_includes_left_event is True
    assert model._interval_hook_includes_left_event == model.head.params_are_left_state
    named = NHPProcess(enc)
    named.head.load_state_dict(model.head.state_dict())
    ts = _batch()
    assert torch.equal(model.likelihood(ts), named.likelihood(ts))
    plain = NeuralTPP(GRUEncoder(num_event_types=2, n_embd=8), PoissonHead(8, 2))
    assert type(plain) is NeuralTPP and plain._interval_hook_includes_left_event is False

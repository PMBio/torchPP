"""Empty-interval skipping is declared by the model (``_interval_hook_is_positional``); user-facing pointers to the evaluation package."""

from __future__ import annotations

import pytest
import torch

from helpers import create_model
from torchpp.modules.nn.encoder import ContTimeLSTMEncoder, GRUEncoder
from torchpp.modules.nn.heads import CTLSTMHead, PoissonHead
from torchpp.tpp import neural
from torchpp.tpp.base_tpp import CIConfig, GenerativeTPP, IntensityBasedTPP
from torchpp.tpp.neural import NeuralTPP
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit


def _forecast_inputs():
    seq = MVEventData(torch.tensor([0.4, 1.1, 1.3, 2.0]), torch.tensor([0, 1, 0, 1]), T_obs=2.5)
    ts = BatchedMVEventData.from_sequences([seq])
    return ts, torch.tensor([2.0]), torch.tensor([2.5])  # window after the last event


def _spy_rows(model, ts, T_low, T):
    seen = []
    real = model._interval_intensities

    def spy(nodes, ts_):
        seen.append(nodes.shape[1])
        return real(nodes, ts_)

    model._interval_intensities = spy
    model._cumulative_intensity_scaled(T, ts, T_low=T_low, ci_config=CIConfig(mode="numerical", placement="interval", n_points=5))
    return seen


def test_no_class_swap_in_neural_tpp():
    assert "__new__" not in NeuralTPP.__dict__
    assert not hasattr(neural, "_LeftStateNeuralTPP")
    enc = ContTimeLSTMEncoder(num_event_types=2, hidden_dim=8)
    model = NeuralTPP(enc, CTLSTMHead(8, 2))
    assert type(model) is NeuralTPP
    assert model._interval_hook_includes_left_event and model._interval_hook_is_positional


def test_default_hook_skips_empty_intervals_positional_hook_does_not():
    ts, T_low, T = _forecast_inputs()
    plain = NeuralTPP(GRUEncoder(num_event_types=2, n_embd=8), PoissonHead(8, 2)).eval()
    assert not plain._interval_hook_is_positional
    assert _spy_rows(plain, ts, T_low, T) == [1]  # only the last interval has a width
    left = NeuralTPP(ContTimeLSTMEncoder(num_event_types=2, hidden_dim=8), CTLSTMHead(8, 2)).eval()
    assert _spy_rows(left, ts, T_low, T) == [ts.time_points.shape[1] + 1]


class _Base(IntensityBasedTPP):
    def __init__(self):
        super().__init__(D=1)

    def _intensities_at_queries(self, query_times, ts):
        return torch.ones(*query_times.shape, 1)


def test_hook_override_is_positional_unless_declared_otherwise():
    assert _Base._interval_hook_is_positional is False

    class Overrides(_Base):
        def _interval_intensities(self, query_times, ts):
            return super()._interval_intensities(query_times, ts)

    class Declares(_Base):
        _interval_hook_is_positional = False

        def _interval_intensities(self, query_times, ts):
            return super()._interval_intensities(query_times, ts)

    class Child(Overrides):
        pass

    assert Overrides._interval_hook_is_positional is True
    assert Child._interval_hook_is_positional is True
    assert Declares._interval_hook_is_positional is False


def test_generative_and_evaluation_messages_point_at_the_evaluation_package():
    from torchpp.benchmark import _reject_generative
    from torchpp.evaluation import evaluate_tpp

    model = create_model("add_thin", d=1)
    assert isinstance(model, GenerativeTPP)
    seq = MVEventData(torch.tensor([0.4, 1.1]), torch.tensor([0, 0]), T_obs=2.0)
    with pytest.raises(NotImplementedError, match=r"torchpp\.evaluation\.forecast\.forecast_samples"):
        model.likelihood(BatchedMVEventData.from_sequences([seq]))
    with pytest.raises(NotImplementedError, match=r"torchpp\.evaluation\.forecast\.forecast_samples"):
        evaluate_tpp(model, [seq])
    with pytest.raises(ValueError, match=r"torchpp\.evaluation\.forecast\.forecast_samples"):
        _reject_generative("m", "add_thin")


class _ShiftedHook(NeuralTPP):
    """A user subclass that overrides the interval hook over a plain head."""

    def _interval_intensities(self, query_times, ts):
        return super()._interval_intensities(query_times, ts)


class _PlainSubclass(NeuralTPP):
    pass


def test_neural_subclass_defining_the_hook_is_positional_and_sees_every_interval():
    ts, T_low, T = _forecast_inputs()
    model = _ShiftedHook(GRUEncoder(num_event_types=2, n_embd=8), PoissonHead(8, 2)).eval()
    assert model._interval_hook_is_positional is True
    assert _spy_rows(model, ts, T_low, T) == [ts.time_points.shape[1] + 1]  # as at the base: all rows
    assert _PlainSubclass(GRUEncoder(num_event_types=2, n_embd=8), PoissonHead(8, 2))._interval_hook_is_positional is False


def test_neural_subclass_over_a_left_state_head_takes_the_left_state_hook():
    # Behaviour change pinned: a subclass of NeuralTPP behaves like NeuralTPP and NHPProcess.
    from torchpp.tpp.neural import NHPProcess
    from torchpp.utils.seeding import seeded_init

    ts, _, _ = _forecast_inputs()
    cfg = CIConfig(mode="numerical", placement="interval", rule="trapezoidal", n_points=9)
    values = []
    for build in (
        lambda e, h: NeuralTPP(e, h),
        lambda e, h: _PlainSubclass(e, h),
    ):
        with seeded_init(3):
            enc, head = ContTimeLSTMEncoder(num_event_types=2, hidden_dim=8), CTLSTMHead(8, 2)
        m = build(enc, head).eval()
        assert m._interval_hook_includes_left_event and m._interval_hook_is_positional
        m.ci_config = cfg
        with torch.no_grad():
            values.append(m.likelihood(ts))
    assert torch.equal(values[0], values[1])

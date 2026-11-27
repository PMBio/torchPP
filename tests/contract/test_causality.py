"""Causality contract: events strictly after a time ``t`` do not influence the intensity or the
cumulative intensity at query times ``<= t``.

Two sequences share their first ``K`` events and differ afterwards (other times, other types,
extra events). With the full sequence passed as history, the model must give the same values for
queries up to the last shared event. A control checks that changing an event *before* the queries
does change the output, so the comparison is not vacuous.
"""

import pytest
import torch

from helpers import DEVICE, create_model, skip_if_density
from torchpp.utils.event_data import BatchedMVEventData

_TIMES = [0.2, 0.8, 2.0, 2.3, 3.1, 4.0]
_TYPES = [0, 0, 1, 0, 1, 0]
_K = 3  # events 0..K-1 are shared; t_shared_last = 2.0
_QUERY_TIMES = [0.1, 0.5, 1.0, 1.9, 2.0]
_HISTORY_FREE = {"piecewise_poisson"}  # intensity does not depend on the events


def _batch(times, types):
    return BatchedMVEventData(
        [torch.tensor(times, dtype=torch.float64)], [torch.tensor(types, dtype=torch.long)]
    ).to(DEVICE)


@pytest.fixture
def causal_model(representative_model):
    skip_if_density(representative_model)
    return representative_model.eval()


def _after_perturbed():
    return _batch(_TIMES[:_K] + [2.7, 3.6, 4.9, 5.5], _TYPES[:_K] + [1, 0, 1, 0])


def test_intensity_ignores_later_events(causal_model):
    full, other = _batch(_TIMES, _TYPES), _after_perturbed()
    q = torch.tensor([_QUERY_TIMES], dtype=torch.float64, device=DEVICE)
    with torch.no_grad():
        a = causal_model._intensities_at_queries(q, full)
        b = causal_model._intensities_at_queries(q, other)
    torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


def test_sequence_intensities_ignore_later_events(causal_model):
    full, other = _batch(_TIMES, _TYPES), _after_perturbed()
    with torch.no_grad():
        a = causal_model._sequence_intensities(full)[:, :_K]
        b = causal_model._sequence_intensities(other)[:, :_K]
    torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("T", _QUERY_TIMES)
def test_cumulative_intensity_ignores_later_events(causal_model, T):
    full, other = _batch(_TIMES, _TYPES), _after_perturbed()
    t = torch.tensor([T], dtype=torch.float64, device=DEVICE)
    with torch.no_grad():
        a = causal_model.cumulative_intensity(t, full)
        b = causal_model.cumulative_intensity(t, other)
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-9)


def test_control_earlier_events_matter(causal_model, archetype):
    if archetype in _HISTORY_FREE:
        pytest.skip("intensity does not depend on the history")
    full = _batch(_TIMES, _TYPES)
    earlier = _batch([0.4, 0.9] + _TIMES[2:], [1, 1] + _TYPES[2:])
    q = torch.tensor([[2.1]], dtype=torch.float64, device=DEVICE)
    with torch.no_grad():
        a = causal_model._intensities_at_queries(q, full)
        b = causal_model._intensities_at_queries(q, earlier)
    assert not torch.allclose(a, b, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("model_type", ["thp", "sahp", "attnhp", "mamba_hawkes", "local_thp"])
def test_attention_encoders_ignore_later_events(model_type):
    model = create_model(model_type).eval()
    full, other = _batch(_TIMES, _TYPES), _after_perturbed()
    q = torch.tensor([_QUERY_TIMES], dtype=torch.float64, device=DEVICE)
    t = torch.tensor([_QUERY_TIMES[-1]], dtype=torch.float64, device=DEVICE)
    with torch.no_grad():
        torch.testing.assert_close(
            model._intensities_at_queries(q, full), model._intensities_at_queries(q, other), rtol=1e-9, atol=1e-12
        )
        torch.testing.assert_close(
            model.cumulative_intensity(t, full), model.cumulative_intensity(t, other), rtol=1e-6, atol=1e-9
        )


@pytest.mark.parametrize("model_type", ["const_exp_hawkes", "thp", "nhp", "odetpp", "s2p2", "anhn", "mamba_hawkes", "local_thp"])
def test_padded_batch_ignores_later_events(model_type):
    """Two sequences of different length in one padded batch: the first sequence's intensities at
    queries up to its last shared event do not depend on the second sequence or on later events."""
    model = create_model(model_type).eval()
    short_a = (_TIMES[:_K] + [2.4], _TYPES[:_K] + [1])
    short_b = (_TIMES[:_K] + [3.0, 3.5, 4.4, 5.0], _TYPES[:_K] + [0, 1, 1, 0])
    other = ([0.3, 0.9, 1.5, 2.2, 2.8], [1, 0, 0, 1, 1])
    q = torch.tensor([_QUERY_TIMES, _QUERY_TIMES], dtype=torch.float64, device=DEVICE)

    def run(first):
        ts = BatchedMVEventData(
            [torch.tensor(first[0], dtype=torch.float64), torch.tensor(other[0], dtype=torch.float64)],
            [torch.tensor(first[1]), torch.tensor(other[1])],
        ).to(DEVICE)
        with torch.no_grad():
            return model._intensities_at_queries(q, ts)[0]

    torch.testing.assert_close(run(short_a), run(short_b), rtol=1e-5, atol=1e-6)  # padded length changes float32 rounding

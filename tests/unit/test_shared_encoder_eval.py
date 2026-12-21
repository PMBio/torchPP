"""Evaluation with grid metrics encodes each sequence once for NeuralTPP models; same metrics."""

import math

import pytest
import torch

import torchpp as t
import torchpp.evaluation.next_event as ev
from torchpp import MVEventData, TokenRoles, evaluate_tpp

D = 3
CASES = {
    "plain": ([[0.2, 0.8, 2.0, 2.3], [0.1, 0.5, 1.2, 1.8, 2.5]], [[0, 0, 1, 0], [1, 0, 1, 0, 1]], None, TokenRoles()),
    "ties_tobs": ([[0.2, 1.0, 1.0, 2.3], [0.5, 0.5, 0.5, 1.5]], [[0, 1, 2, 0], [0, 1, 2, 0]], [3.0, 2.5], TokenRoles()),
    "origin": ([[0.0, 0.0, 0.7, 1.9], [0.0, 1.1, 1.4]], [[1, 0, 2, 0], [2, 1, 1]], [2.5, 2.0], TokenRoles(has_origin=True)),
    "context": ([[0.2, 0.8, 2.0, 2.3, 2.6], [0.1, 0.5, 0.5, 1.8]], [[2, 0, 1, 2, 0], [1, 2, 0, 1]], [3.0, 2.2],
                TokenRoles(context_types=(2,), ignored_types=(1,))),
}


def _setup(model_type, case, dtype=torch.float32, scale=2.9):
    times, types, tobs, roles = CASES[case]
    model = t.create_model(
        model_type, D, token_roles=TokenRoles(has_origin=roles.has_origin, context_types=roles.context_types), seed=0
    ).eval()
    with torch.no_grad():
        model.time_scale.fill_(scale)
    seqs = [
        MVEventData(torch.tensor([x * scale for x in tt], dtype=dtype), torch.tensor(y),
                    T_obs=None if tobs is None else tobs[i] * scale)
        for i, (tt, y) in enumerate(zip(times, types))
    ]
    return model, seqs, roles


def _close(a, b, tol=1e-6):
    for k, u in a.items():
        if isinstance(u, float) and not (math.isnan(u) and math.isnan(b[k])):
            assert abs(u - b[k]) <= tol * max(1.0, abs(u)), (k, u, b[k])


@pytest.mark.parametrize("model_type", ["neural_spline", "thp", "nhp", "rmtpp", "neural_poisson"])
@pytest.mark.parametrize("case", list(CASES))
def test_grid_metrics_equal_per_prefix(model_type, case):
    model, seqs, roles = _setup(model_type, case)
    _close(evaluate_tpp(model, seqs, roles=roles, method="per_prefix"), evaluate_tpp(model, seqs, roles=roles))


def test_each_sequence_is_encoded_once(monkeypatch):
    model, seqs, roles = _setup("thp", "plain", torch.float64, 1.0)
    rows = {"n": 0}
    forward = model.encoder.forward

    def counted(ts, *args, **kwargs):
        rows["n"] += ts.time_points.shape[0]
        return forward(ts, *args, **kwargs)

    monkeypatch.setattr(model.encoder, "forward", counted)
    evaluate_tpp(model, seqs, roles=roles)
    # One pass for ll_per_event, one probe sequence and one pass for the history parameters.
    assert rows["n"] <= 2 * len(seqs) + 1


def test_small_memory_budget_splits_into_chunks_with_the_same_metrics(monkeypatch):
    model, seqs, roles = _setup("neural_spline", "ties_tobs")
    reference = evaluate_tpp(model, seqs, roles=roles, method="per_prefix")
    monkeypatch.setattr(ev, "_ENCODING_BUDGET_BYTES", 1)  # one sequence per chunk
    _close(reference, evaluate_tpp(model, seqs, roles=roles))


def test_non_causal_encoder_is_not_shared(monkeypatch):
    model, seqs, roles = _setup("neural_spline", "plain")
    monkeypatch.setattr(type(model.encoder), "causal", False)
    assert not ev._can_share_encoder(model)
    with pytest.raises(ValueError, match="single_pass"):
        evaluate_tpp(model, seqs, roles=roles, method="single_pass")

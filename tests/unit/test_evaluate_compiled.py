"""evaluate_tpp accepts torch.compile'd models."""

import pytest
import torch

from helpers import build_test_data, create_model
from torchpp.evaluation.next_event import evaluate_tpp

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("model_type", ["intensity_free", "const_exp_hawkes"])
def test_evaluate_tpp_compiled_matches_uncompiled(model_type):
    model = create_model(model_type, terminating=False).to("cpu")
    data = build_test_data(torch.device("cpu"))
    seqs = [data["seq1"], data["seq2"]]
    ref = evaluate_tpp(model, seqs, compute_marginals=False)
    compiled = torch.compile(model, backend="eager")
    out = evaluate_tpp(compiled, seqs, compute_marginals=False)
    assert out.keys() == ref.keys()
    for k, v in ref.items():
        assert out[k] == pytest.approx(v, rel=1e-6, abs=1e-8, nan_ok=True), k


def _setup():
    model = create_model("const_exp_hawkes", terminating=False).to("cpu")
    data = build_test_data(torch.device("cpu"))
    return model, [data["seq1"], data["seq2"]]


def test_evaluate_tpp_options_are_keyword_only():
    model, seqs = _setup()
    with pytest.raises(TypeError):
        evaluate_tpp(model, seqs, "cpu")
    with pytest.raises(TypeError):
        evaluate_tpp(model, seqs, num_event_types=model.D)

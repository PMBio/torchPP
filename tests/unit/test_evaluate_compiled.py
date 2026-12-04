"""evaluate_tpp accepts torch.compile'd models."""

import pytest
import torch

from helpers import build_test_data, create_model
from torchpp.utils.evaluation import evaluate_tpp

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


def test_evaluate_tpp_positional_args_warn_and_match_keywords():
    model, seqs = _setup()
    ref = evaluate_tpp(model, seqs, device="cpu", eval_batch_size=4, compute_marginals=False)
    with pytest.warns(FutureWarning, match="positionally"):
        out = evaluate_tpp(model, seqs, None, "cpu", None, 4, False)
    assert out == ref


def test_evaluate_tpp_positional_shim_errors():
    model, seqs = _setup()
    with pytest.raises(TypeError, match="multiple values"):
        evaluate_tpp(model, seqs, None, "cpu", device="cpu")
    with pytest.raises(TypeError, match="at most"):
        evaluate_tpp(model, seqs, *range(10))


def test_evaluate_tpp_num_event_types():
    model, seqs = _setup()
    ref = evaluate_tpp(model, seqs, compute_marginals=False)
    with pytest.warns(FutureWarning, match="ignored"):
        out = evaluate_tpp(model, seqs, num_event_types=model.D, compute_marginals=False)
    assert out == ref
    with pytest.warns(FutureWarning, match=rf"given {model.D + 1}.*D is {model.D}"):
        out = evaluate_tpp(model, seqs, num_event_types=model.D + 1, compute_marginals=False)
    assert out == ref

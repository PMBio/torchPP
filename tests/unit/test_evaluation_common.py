"""Shared evaluation helpers (torchpp.evaluation._common) and the loops that use them."""

import numpy as np
import pytest
import torch

from torchpp import MVEventData, create_model
from torchpp.evaluation import _common
from torchpp.evaluation.next_event import evaluate_tpp

pytestmark = pytest.mark.unit


def _seqs():
    rng = np.random.default_rng(0)
    out = []
    for n in (7, 3, 12, 5, 9):
        t = np.sort(rng.uniform(0, 4, n))
        out.append(MVEventData(torch.tensor(t), torch.tensor(rng.integers(0, 2, n)), T_obs=4.0))
    return out


@pytest.mark.parametrize("lengths", [[1], [5, 7, 9], [1000, 1], [0, 0, 3], list(range(1, 300))])
def test_sequence_batch_size_formula(lengths):
    median = max(int(np.median(lengths)), 1)
    assert _common.sequence_batch_size(lengths) == max(1, min(64, 10_000 // median))


def test_target_type_mask_drops_ignored_without_touching_input():
    pred = torch.tensor([True, False, True, True])
    out = _common.target_type_mask(pred, (3,))
    assert out.tolist() == [True, False, True, False]
    assert pred.tolist() == [True, False, True, True]
    assert _common.target_type_mask(pred, ()).tolist() == pred.tolist()


def test_model_eval_context_restores_mode_and_yields_device():
    model = create_model("poisson", D=2)
    model.train()
    with _common.eval_on_device(model, "cpu") as dev:
        assert not model.training and dev == torch.device("cpu")
    assert model.training
    with pytest.raises(RuntimeError):
        with _common.eval_on_device(model, "cpu"):
            raise RuntimeError
    assert model.training


def test_iter_sequence_likelihood_matches_per_sequence_likelihood():
    model = create_model("poisson", D=2).eval()
    seqs = _seqs()
    seen = {}
    for idx, ll, counts in _common.iter_sequence_likelihood(model, seqs, "cpu", None):
        for j, i in enumerate(idx):
            seen[i] = (float(ll[j]), int(counts[j]))
    assert sorted(seen) == list(range(len(seqs)))
    for i, s in enumerate(seqs):
        assert seen[i][0] == pytest.approx(float(model.likelihood(s.to_batch())[0].detach()), rel=1e-12)
        assert seen[i][1] == int(model.num_scored_events(s.to_batch())[0])


def test_benchmark_per_sequence_ll_sums_to_evaluate_tpp():
    from torchpp.benchmark import _per_sequence_ll

    model = create_model("poisson", D=2)
    seqs = _seqs()
    ll, n = _per_sequence_ll(model, seqs, "cpu")
    metrics = evaluate_tpp(model, seqs, device="cpu", compute_marginals=False)
    assert sum(n) == metrics["num_scored_events"]
    assert sum(ll) / sum(n) == pytest.approx(metrics["ll_per_event"], rel=1e-12)


def _auroc_by_rank_loop(score, label):
    """Mann-Whitney AUROC with average ranks from an explicit loop over tie groups."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    s = score[order]
    ranks = np.empty(len(s))
    starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    ends = np.r_[starts[1:], len(s)]
    for a, b in zip(starts, ends):
        ranks[a:b] = 0.5 * (a + b - 1) + 1.0
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def test_one_auroc_bit_identical_to_the_loop_implementation_on_ties():
    from torchpp.evaluation import auroc, forecast, graph_recovery, stats

    assert forecast.auroc is stats.auroc is graph_recovery.auroc is auroc
    rng = np.random.default_rng(0)
    for i in range(2000):
        n = int(rng.integers(2, 40))
        y = rng.random(n) < rng.random()
        s = np.round(rng.normal(size=n), int(rng.integers(0, 3))) if i % 2 else rng.integers(0, 4, n).astype(float)
        a, b = auroc(y, s), _auroc_by_rank_loop(s, y)
        assert a == b or (np.isnan(a) and np.isnan(b))


def test_auroc_rejects_nan_scores_and_matches_on_finite_input():
    from torchpp.evaluation import auroc
    from torchpp.evaluation.graph_recovery import auroc as g_auroc

    assert g_auroc is auroc
    with pytest.raises(ValueError, match="NaN"):
        auroc(np.array([1, 0, 1, 1, 0]), np.array([0.9, np.nan, 0.4, np.nan, 0.2]))
    assert auroc(np.array([1, 0, 1, 1, 0]), np.array([0.9, 0.1, 0.4, 0.5, 0.2])) == 1.0

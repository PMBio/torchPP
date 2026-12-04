"""``graph_recovery_metrics``: hand-computed values and degenerate cases."""

import numpy as np
import pytest
import torch

from torchpp.evaluation.graph_recovery import auprc, auroc, graph_recovery_metrics

pytestmark = pytest.mark.unit


def test_hand_computed_ranking():
    # scores .9 .8 .7 .6 ; labels 1 0 1 0: AUROC = 3/4; AP = (1 + 2/3)/2
    s, y = np.array([0.9, 0.8, 0.7, 0.6]), np.array([1, 0, 1, 0], bool)
    assert auroc(y, s) == pytest.approx(0.75)
    assert auprc(y, s) == pytest.approx((1.0 + 2.0 / 3.0) / 2)


def test_ties_count_half():
    s, y = np.array([1.0, 1.0, 1.0, 1.0]), np.array([1, 0, 1, 0], bool)
    assert auroc(y, s) == pytest.approx(0.5)
    assert auprc(y, s) == pytest.approx(0.5)


def test_perfect_estimate():
    A = np.array([[0.5, 0.0, 0.2], [0.0, 0.3, 0.0], [0.4, 0.0, 0.0]])
    m = graph_recovery_metrics(A, A, threshold=0.1)
    assert m["auroc"] == m["auprc"] == m["best_f1"] == 1.0
    assert m["hamming"] == 0 and m["rel_frob"] == 0.0


def test_threshold_metrics_and_hamming():
    At = np.array([[1.0, 0.0], [1.0, 0.0]])  # true edges (0,0), (1,0)
    Ah = np.array([[0.9, 0.2], [0.05, 0.0]])
    m = graph_recovery_metrics(Ah, At, threshold=0.1)  # predicted: (0,0), (0,1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["hamming"] == 2 and m["hamming_frac"] == 0.5
    assert m["rel_frob"] == pytest.approx(np.linalg.norm(Ah - At) / np.linalg.norm(At))


def test_ignore_diagonal_and_signs_and_tensors():
    At = np.array([[5.0, 0.0], [-1.0, 5.0]])
    Ah = np.array([[0.0, 0.1], [-0.8, 0.0]])  # diagonal entirely wrong
    m = graph_recovery_metrics(torch.tensor(Ah), torch.tensor(At), ignore_diagonal=True)
    assert m["auroc"] == 1.0 and m["hamming"] == 0  # |A_hat| scores the inhibitive edge


def test_degenerate_supports_are_nan():
    m = graph_recovery_metrics(np.eye(2), np.zeros((2, 2)))
    assert np.isnan(m["auroc"]) and np.isnan(m["auprc"]) and np.isnan(m["best_f1"]) and np.isnan(m["rel_frob"])


def test_shape_errors():
    with pytest.raises(ValueError):
        graph_recovery_metrics(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        graph_recovery_metrics(np.zeros((2, 2)), np.zeros((3, 3)))


def test_non_finite_inputs_raise():
    bad = np.array([[0.0, np.nan], [0.1, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        graph_recovery_metrics(bad, np.eye(2))
    with pytest.raises(ValueError, match="finite"):
        graph_recovery_metrics(np.eye(2), np.full((2, 2), np.inf))


def test_metrics_are_plain_floats():
    m = graph_recovery_metrics(np.array([[0.0, 0.3], [0.1, 0.0]]), np.array([[0.0, 1.0], [0.0, 0.0]]), threshold=0.05)
    assert all(type(v) is float for v in m.values())


def test_abs_spectral_is_the_difference_of_spectral_radii():
    At = np.diag([0.5, 0.2])
    m = graph_recovery_metrics(np.diag([0.8, 0.1]), At)
    assert m["abs_spectral"] == pytest.approx(0.3)

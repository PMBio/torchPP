"""Hand-computable cases for torchpp/evaluation/protocols/unmarked.py."""

import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from torchpp.evaluation.protocols.unmarked import (
    count_mape_addthin,
    count_mape_eventflow,
    count_wasserstein,
    counting_distance,
    forecast_wasserstein_addthin,
    forecast_wasserstein_eventflow,
    forecast_windows_addthin,
    forecast_metrics_editpp,
    forecast_windows_editpp,
    forecast_windows_eventflow,
    iet_wasserstein_editpp,
    match_shapes,
    mmd,
    optimal_transport_cost,
    wasserstein_1d,
)


def test_match_shapes_pads_with_t_max_and_drops_late_events():
    X, Y = match_shapes([np.array([1.0, 5.0, 12.0])], [np.array([2.0])], t_max=10.0)
    assert X.tolist() == [[1.0, 5.0]] and Y.tolist() == [[2.0, 10.0]]


def test_counting_distance_by_hand():
    # x = {0.1, 0.4}, y = {0.2, 0.5, 0.9} on [0, 1]: |0.1-0.2| + |0.4-0.5| + (1 - 0.9) = 0.3
    X, Y = match_shapes([np.array([0.1, 0.4])], [np.array([0.2, 0.5, 0.9])], 1.0)
    assert counting_distance(X[0], Y, 1.0) == pytest.approx([0.3])
    # symmetric: the longer sequence is swapped into second place
    assert counting_distance(Y[0], X, 1.0) == pytest.approx([0.3])
    # empty vs one event at 0.25 costs 1 - 0.25
    X, Y = match_shapes([np.array([])], [np.array([0.25])], 1.0)
    assert counting_distance(X[0], Y, 1.0) == pytest.approx([0.75])


def test_forecast_wasserstein_addthin_normalises_by_t_max():
    # pairs on [0, 4]: (|1-2| = 1) / 4 and (empty vs {3}: 4 - 3 = 1) / 4 -> mean 0.25
    got = forecast_wasserstein_addthin([np.array([1.0]), np.array([])], [np.array([2.0]), np.array([3.0])], t_max=4.0)
    assert got == pytest.approx(0.25)


def test_mmd_identical_sets_is_zero_and_sigma_is_median():
    X = [np.array([0.1]), np.array([0.5])]
    val, sigma = mmd(X, X, t_max=1.0)
    assert val == pytest.approx(0.0, abs=1e-7)
    # 12 distances: XX, XY, YY each {0, 0.4, 0.4, 0} -> median 0.2
    assert sigma == pytest.approx(0.2)


def test_mmd_by_hand():
    # X = {{0.1}}, Y = {{0.5}}: d_xx = d_yy = 0, d_xy = 0.4; median of [0, 0.4, 0] = 0
    # -> pass sigma explicitly: k = exp(-d / (2 s^2)), s = 1
    val, sigma = mmd([np.array([0.1])], [np.array([0.5])], t_max=1.0, sigma=1.0)
    assert sigma == 1.0
    assert val == pytest.approx(math.sqrt(2 - 2 * math.exp(-0.2)))


def test_count_wasserstein_by_hand():
    # counts {1, 3} vs {2, 2}, normaliser 2: W1 of {0.5, 1.5} vs {1, 1} = 0.5
    X = [np.array([0.1]), np.array([0.1, 0.2, 0.3])]
    Y = [np.array([0.1, 0.2]), np.array([0.4, 0.5])]
    assert count_wasserstein(X, Y, t_max=1.0, normaliser=2.0) == pytest.approx(0.5)


def test_count_mape_addthin():
    assert count_mape_addthin([3, 0], [1, 2]) == pytest.approx((2 / 4 + 2 / 1) / 2)


def test_forecast_windows_addthin_protocol():
    seq = np.linspace(0.05, 23.95, 240)  # 10 events per unit time
    hist, fut, starts = forecast_windows_addthin([seq], t_max=24.0, window=4.0, repeats=50, rng=np.random.default_rng(0))
    assert len(hist) == len(fut) == len(starts) == 50
    for h, f, s in zip(hist, fut, starts):
        assert 4.0 <= s <= 20.0
        assert (h < s).all() and ((f >= s) & (f < s + 4.0)).all()
        assert len(h) + len(f) == ((seq < s + 4.0)).sum()
    # sparse sequence: never more than 5 history events -> all windows dropped
    hist, _, _ = forecast_windows_addthin([np.array([1.0, 2.0, 10.0, 11.0])], 24.0, 4.0, rng=np.random.default_rng(0))
    assert hist == []


def test_forecast_wasserstein_eventflow_measures_inside_window():
    # window [10, 14): pair 1 |11-12| / 4 = 0.25; pair 2 forecast {13, 15}: 15 dropped, truth empty
    # -> 1 - (13-10)/4 = 0.25; mean 0.25
    got = forecast_wasserstein_eventflow(
        [np.array([11.0]), np.array([])], [np.array([12.0]), np.array([13.0, 15.0])], start=10.0, end=14.0
    )
    assert got == pytest.approx(0.25)


def test_count_mape_eventflow_by_hand():
    # group 1: |4-2|/4 = 0.5, zero-truth row: 3 / (mean(4, 0) + 1) = 1 -> 75 %; group 2: 0 %
    # (75 + 0) / (2 + 1) = 25
    assert count_mape_eventflow([[4, 0], [5, 5]], [[2, 3], [5, 5]]) == pytest.approx(25.0)


def test_forecast_windows_eventflow_shared_starts():
    seqs = [np.array([1.0, 5.0, 9.0, 13.0]), np.array([2.0, 6.0])]
    starts, hist, fut = forecast_windows_eventflow(seqs, t_max=24.0, window=4.0, n_starts=5, rng=np.random.default_rng(0))
    assert len(starts) == len(hist) == len(fut) == 5
    for s, H, F in zip(starts, hist, fut):
        assert 4.0 <= s <= 20.0 and len(H) == len(F) == 2
        for x, h, f in zip(seqs, H, F):
            assert (h <= s).all() and ((f > s) & (f < s + 4.0)).all()
            assert len(h) + len(f) == (x < s + 4.0).sum()


def test_wasserstein_1d_by_hand():
    assert wasserstein_1d(np.array([0.0, 1.0]), np.array([0.5, 1.5]), p=1) == pytest.approx(0.5)
    # {0} vs {0, 2}: half the mass moves 2 -> W2 = sqrt(0.5 * 4)
    assert wasserstein_1d(np.array([0.0]), np.array([0.0, 2.0]), p=2) == pytest.approx(math.sqrt(2))
    assert wasserstein_1d(np.array([]), np.array([])) == 0.0
    assert wasserstein_1d(np.array([]), np.array([1.0])) == np.inf


def test_optimal_transport_cost_matches_assignment_on_replicated_supports():
    rng = np.random.default_rng(0)
    M = rng.random((2, 3))
    # uniform 2 x 3 transport == assignment between rows repeated 3x and columns repeated 2x
    big = np.repeat(np.repeat(M, 3, axis=0), 2, axis=1)
    assert optimal_transport_cost(M) == pytest.approx(optimal_transport_cost(big))
    assert optimal_transport_cost(np.array([[0.0, 1.0], [1.0, 0.0]])) == pytest.approx(0.0)


@pytest.mark.parametrize("X,Y", [([[1.0]], [[1.0, 2.0]]), ([[1.0, 2.0]], []), ([], [[1.0]])])
def test_iet_wasserstein_editpp_rejects_a_set_without_two_event_sequences(X, Y):
    with pytest.raises(ValueError, match="two or more events"):
        iet_wasserstein_editpp(X, Y)


def test_iet_wasserstein_editpp_by_hand():
    # IETs {1} and {3} (single-event sequence skipped) -> one pair, cost |1 - 3| = 2
    X = [np.array([0.0, 1.0]), np.array([5.0])]
    Y = [np.array([1.0, 4.0])]
    assert iet_wasserstein_editpp(X, Y) == pytest.approx(2.0)


def test_forecast_windows_editpp_grid():
    seqs = [np.array([1.0, 5.0, 9.0, 13.0, 22.0])]
    starts, hist, targ = forecast_windows_editpp(seqs, t_max=24.0, window=4.0, n_starts=5)
    assert starts.tolist() == [4.0, 8.0, 12.0, 16.0, 20.0]
    assert hist[1][0].tolist() == [1.0, 5.0] and targ[1][0].tolist() == [9.0, 13.0, 22.0]


def test_forecast_metrics_editpp_by_hand():
    # T = 10: pair 1 forecast {6} vs target {7, 9}: (|6-7| + |10-9|) / 10 = 0.2, MRE 1/2, no IET
    # pair 2 forecast {6, 8} vs target {6, 9}: 1/10, MRE 0, IET W2({2}, {3}) = 1
    m = forecast_metrics_editpp([np.array([6.0]), np.array([6.0, 8.0])], [np.array([7.0, 9.0]), np.array([6.0, 9.0])], 10.0)
    assert m["xiao"] == pytest.approx([0.2, 0.1])
    assert m["mre"] == pytest.approx([0.5, 0.0])
    assert m["iet"] == pytest.approx([1.0])

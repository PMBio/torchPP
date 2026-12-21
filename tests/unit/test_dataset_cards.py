"""Dataset cards on hand-made sequences with known statistics."""

import math

import pytest
import torch

from torchpp.data.cards import CARD_FIELDS, card_markdown, dataset_card
from torchpp.utils.event_data import MVEventData

pytestmark = pytest.mark.unit


def _seq(t, y, T_obs=None):
    return MVEventData(torch.tensor(t, dtype=torch.float64), torch.tensor(y, dtype=torch.long), T_obs=T_obs)


@pytest.fixture
def seqs():
    return [
        _seq([0.0, 1.0, 1.0, 3.0], [0, 0, 1, 0], T_obs=5.0),  # origin 0, one tie, censored
        _seq([2.0, 4.0], [1, 0]),  # no tie, not censored
        _seq([], []),  # empty
        _seq([1.0], [0]),  # single event
    ]


def test_card_values(seqs):
    c = dataset_card(seqs, D=3, name="toy")
    assert c["name"] == "toy" and c["D"] == 3
    assert c["num_sequences"] == 4 and c["num_events"] == 7 and c["num_empty"] == 1
    assert (c["length_min"], c["length_max"]) == (0, 4)
    assert c["length_median"] == 1.5 and c["length_mean"] == 1.75
    assert c["length_p95"] == pytest.approx(3.7)
    # gaps: 1, 0, 2, 2 -> mean 1.25, median 1.5, one tie of four
    assert c["mean_gap"] == pytest.approx(1.25) and c["median_gap"] == pytest.approx(1.5)
    assert c["frac_zero_gaps"] == pytest.approx(0.25)
    assert c["frac_seqs_with_ties"] == pytest.approx(0.5)  # 2 sequences with >=2 events
    assert c["median_span"] == pytest.approx(2.0)  # spans 3, 2, 0
    assert c["frac_censored"] == pytest.approx(1 / 3)
    assert c["frac_origin_at_zero"] == pytest.approx(1 / 3)
    # types: 0 x5? counts = [4, 2, 0]... types: 0,0,1,0 | 1,0 | 0 -> [5, 2]
    p = torch.tensor([5.0, 2.0]) / 7
    assert c["top5_type_share"] == pytest.approx(1.0)
    assert c["effective_num_types"] == pytest.approx(math.exp(-(p * p.log()).sum().item()))


def test_default_D_and_degenerate():
    assert dataset_card([_seq([1.0], [2])])["D"] == 3
    c = dataset_card([_seq([], [])])
    assert c["num_events"] == 0 and math.isnan(c["mean_gap"]) and math.isnan(c["frac_censored"])
    assert dataset_card([])["num_sequences"] == 0


def test_markdown_renders_every_field(seqs):
    cards = [dataset_card(seqs, D=3, name="toy"), dataset_card(seqs[:2], D=3, name="other")]
    md = card_markdown(cards).splitlines()
    assert len(md) == 4
    for _, label in CARD_FIELDS:
        assert label in md[0]
    assert all(line.count("|") == md[0].count("|") for line in md)
    assert "toy" in md[2] and "other" in md[3]

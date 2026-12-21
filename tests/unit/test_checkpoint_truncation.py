"""The checkpoint records the training truncation settings and flags them for evaluation."""

import pytest

from torchpp.training import create_model, save_model
from torchpp.training.checkpoint import read_checkpoint, truncation_warning

pytestmark = pytest.mark.unit


def test_truncation_recorded_and_flagged(tmp_path):
    model = create_model("poisson", D=2, terminating=False, seed=0)
    path = save_model(
        tmp_path / "m.pth", model, batching={"max_sequence_length": 64, "truncation_strategy": "left"}
    )
    msg = truncation_warning(read_checkpoint(path))
    assert msg is not None and "max_sequence_length=64" in msg and "'left'" in msg


def test_no_truncation_no_warning(tmp_path):
    model = create_model("poisson", D=2, terminating=False, seed=0)
    plain = save_model(tmp_path / "a.pth", model)
    none_set = save_model(tmp_path / "b.pth", model, batching={"max_sequence_length": None})
    assert truncation_warning(read_checkpoint(plain)) is None
    assert truncation_warning(read_checkpoint(none_set)) is None

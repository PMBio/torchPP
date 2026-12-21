"""Entry points and the training layer import evaluation code from ``torchpp.evaluation``, not the old alias paths."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD_PATHS = re.compile(
    r"torchpp\.utils\.(evaluation|forecast|goodness_of_fit|ll_decomposition|single_pass|graph_recovery|"
    r"horizon_metrics|unmarked_metrics|fixed_count_forecast_metrics)\b"
)


def _sources():
    yield ROOT / "train.py"
    yield ROOT / "evaluate.py"
    yield from (ROOT / "scripts").rglob("*.py")
    yield from (ROOT / "torchpp" / "training").glob("*.py")
    yield ROOT / "torchpp" / "experiment.py"


def test_no_old_evaluation_paths_in_entry_points_and_training():
    offenders = [
        f"{p.relative_to(ROOT)}:{n}"
        for p in _sources()
        if p.exists()
        for n, line in enumerate(p.read_text().splitlines(), 1)
        if OLD_PATHS.search(line)
    ]
    assert offenders == []

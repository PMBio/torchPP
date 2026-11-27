"""Render the dataset catalogue of ``torchpp.datasets`` as the markdown tables of ``docs/datasets.md``.

The card statistics of the seven EasyTPP benchmarks are read from the card table in ``docs/data.md``
(produced by ``dataset_cards.py``), not recomputed.

Usage::

    python scripts/data_prep/datasets_table.py            # print the tables
    python scripts/data_prep/datasets_table.py --write    # replace the block between the markers in docs/datasets.md
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from torchpp import datasets  # noqa: E402

BEGIN, END = "<!-- datasets-table:begin -->", "<!-- datasets-table:end -->"


def card_rows(data_md: Path) -> dict[str, dict[str, str]]:
    """Card table of ``docs/data.md`` as ``{name: {column: cell}}``."""
    lines = data_md.read_text().splitlines()
    start = next(k for k, l in enumerate(lines) if l.startswith("| name | D | sequences"))
    head = [c.strip() for c in lines[start].strip("|").split("|")]
    rows = {}
    for l in lines[start + 2:]:
        if not l.startswith("|"):
            break
        cells = [c.strip() for c in l.strip("|").split("|")]
        rows[cells[0]] = dict(zip(head, cells))
    return rows


def _row(cells) -> str:
    return "| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |"


def render(data_md: Path = ROOT / "docs" / "data.md") -> str:
    cards = card_rows(data_md)
    out = []
    for family, title in (("benchmark", "EasyTPP benchmarks"), ("unmarked", "Unmarked benchmarks"), ("synthetic", "Synthetic presets")):
        out += [f"### {title}", ""]
        if family == "benchmark":
            cols = ["name", "D", "sequences (all splits)", "events (train)", "len mean (train)", "mean gap (train)", "source", "terms", "obtain"]
            rows = []
            for i in datasets.list_datasets(family):
                c = cards[i.name]
                rows.append([f"`{i.name}`", i.D, c["seqs (all splits)"], c["events"], c["len mean"], c["mean gap"], i.source, i.licence, f"`{i.obtain}`"])
        elif family == "unmarked":
            cols = ["name", "D", "sequences", "source", "citation", "terms", "obtain"]
            rows = [[f"`{i.name}`", i.D, f"{i.n_sequences:,}", i.source, i.citation, i.licence, f"`{i.obtain}`"] for i in datasets.list_datasets(family)]
        else:
            cols = ["name", "D", "description", "terms", "config"]
            rows = [[f"`{i.name}`", i.D, i.description, i.licence, f"`process: {i.config['dataset']['process']}`"] for i in datasets.list_datasets(family)]
        out += [_row(cols), "|" + "|".join("---" for _ in cols) + "|", *map(_row, rows), ""]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--write", action="store_true", help="update docs/datasets.md in place")
    args = p.parse_args()
    text = render()
    if not args.write:
        print(text)
        return
    path = ROOT / "docs" / "datasets.md"
    doc = path.read_text()
    new = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: f"{BEGIN}\n\n{text}\n{END}", doc, flags=re.S)
    path.write_text(new)


if __name__ == "__main__":
    main()

"""Render the model cards of every registered ``model_type`` as ``docs/model_cards.md``.

Usage::

    python scripts/model_cards.py           # print the page
    python scripts/model_cards.py --write   # write docs/model_cards.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from torchpp.training.model_cards import model_cards_markdown  # noqa: E402

PAGE = ROOT / "docs" / "model_cards.md"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write docs/model_cards.md instead of printing")
    args = parser.parse_args()
    text = model_cards_markdown()
    if args.write:
        PAGE.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()

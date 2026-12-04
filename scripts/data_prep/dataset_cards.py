#!/usr/bin/env python
"""Dataset cards for the seven benchmark datasets under $TORCHPPDATA/benchmarks.

Reads the train/dev/test splits (read only), prints a markdown table of the train-split cards
and the total number of sequences over the splits, and optionally writes all cards as JSON.

Usage:
    python scripts/data_prep/dataset_cards.py [--root DIR] [--json cards.json]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from torchpp.data import card_markdown, dataset_card, load_benchmark_sequences, num_event_types_for
from torchpp.training.dataset_registry import get_data_root

NAMES = ["taxi", "stackoverflow", "retweet", "amazon", "earthquake", "volcano", "taobao"]
SPLITS = ["train", "dev", "test"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="data root (default: $TORCHPPDATA)")
    ap.add_argument("--json", type=Path, default=None, help="write all split cards to this file")
    args = ap.parse_args()
    root = args.root or get_data_root()

    all_cards: dict[str, dict] = {}
    train_cards = []
    for name in NAMES:
        D = num_event_types_for(name)
        per_split = {}
        for split in SPLITS:
            seqs = load_benchmark_sequences(root / "benchmarks" / name, split)
            per_split[split] = dataset_card(seqs, D=D, name=name)
            del seqs
        all_cards[name] = per_split
        card = dict(per_split["train"])
        card["num_sequences_all_splits"] = sum(c["num_sequences"] for c in per_split.values())
        train_cards.append(card)

    print(card_markdown(train_cards))
    print()
    print("sequences over train/dev/test: " + ", ".join(
        f"{c['name']} {c['num_sequences_all_splits']:,}" for c in train_cards))
    if args.json:
        args.json.write_text(json.dumps(all_cards, indent=2))


if __name__ == "__main__":
    main()

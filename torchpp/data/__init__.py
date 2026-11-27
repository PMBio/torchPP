"""Data loading for temporal point process datasets."""

from torchpp.data.base_dataset import TPPDataset
from torchpp.data.io import (
    load_sequences,
    save_sequences,
    sequences_from_dataframe,
    sequences_from_records,
    sequences_to_dataframe,
    split_sequences,
)
from torchpp.data.cards import card_markdown, dataset_card
from torchpp.data.benchmark_data import (
    BenchmarkDataset,
    load_benchmark_sequences,
    num_event_types_for,
    BENCHMARK_NUM_TYPES,
)

__all__ = [
    "TPPDataset",
    "BenchmarkDataset",
    "load_benchmark_sequences",
    "num_event_types_for",
    "BENCHMARK_NUM_TYPES",
    "dataset_card",
    "card_markdown",
    "EventTableDataset",
    "MedsDataset",
    "MedsVocabulary",
    "read_meds",
    "sequences_from_dataframe",
    "sequences_from_records",
    "sequences_to_dataframe",
    "split_sequences",
    "save_sequences",
    "load_sequences",
    "synthetic",
    "SyntheticDataset",
    "UnmarkedDataset",
]

from torchpp.data import synthetic  # noqa: E402
from torchpp.data.event_table import EventTableDataset  # noqa: E402  (registers dataset_type "event_table")
from torchpp.data.synthetic import SyntheticDataset  # noqa: E402  (registers dataset_type "synthetic")
from torchpp.data.meds import MedsDataset, MedsVocabulary, read_meds  # noqa: E402  (registers dataset_type "meds")
from torchpp.data.unmarked_data import UnmarkedDataset  # noqa: E402  (registers dataset_type "unmarked")

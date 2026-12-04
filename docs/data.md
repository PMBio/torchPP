# Data

This page covers the in-memory event representations of `torchpp` (`MVEventData`,
`BatchedMVEventData`), the batching strategies, and the dataset loaders under `torchpp/data/`.

## `MVEventData`

`MVEventData` holds a single multivariate event sequence. It inherits from the shared
`EventSequence` base, which is itself a
[`tensordict.TensorDict`](https://pytorch.org/tensordict/), so it serializes and moves between
devices like a normal tensor container.

```python
from torchpp import MVEventData
import torch

seq = MVEventData(
    time_points=torch.tensor([0.10, 0.34, 0.57, 0.91]),  # shape (L,), float
    event_types=torch.tensor([0, 1, 0, 2]),               # shape (L,), int
    covariates={"sex": torch.tensor([1.0]), "age": torch.tensor([62.0])},  # optional, 1-D each
    sort=False,    # set True to sort events by time
    T_obs=1.0,     # optional observation window end; defaults to last event time
)
```

`__init__` runs the following checks and raises a `ValueError` or `TypeError` that names the
problem:

- `time_points` and `event_types` must be 1-D and of equal length. Lists and NumPy arrays are
  converted.
- Times must be non-decreasing. Unsorted input raises an error unless `sort=True`, in which case
  it is sorted.
- `event_types` must be non-negative integers.
- `T_obs`, if given, must not lie before the last event. An earlier value is raised to the last
  event time with a warning. A `T_obs` after the last event means that the sequence was observed
  without events up to `T_obs`, and predictions take this into account
  ([Notation → Forecasting](./notation.md#forecasting-from-t_obs)).
- Covariates are a `dict[str, 1-D Tensor]` of static per-sequence features. They are carried
  through batching, truncation, rescaling, saving, sampling and forecasting, and are used by the
  covariate-aware models `cov_poisson`, `cov_const_exp_hawkes`, `cov_rmtpp` and `cov_intensity_free` ([Models → Covariates](./models.md#covariates)).
  Categorical covariates are stored as a `(1,)` tensor with the integer level, numeric ones as
  floats; a batch needs the same keys on every sequence.

Defined in [`torchpp/utils/event_data.py`](../torchpp/utils/event_data.py).

## `BatchedMVEventData`

`BatchedMVEventData` is a right-padded batch of `MVEventData`. It is the input type accepted by
every TPP model.

```python
from torchpp import BatchedMVEventData

batch = BatchedMVEventData.from_sequences([seq1, seq2, seq3])
seqs = batch.to_sequences()   # back to unpadded single sequences (T_obs and covariates kept)
# or, equivalently, from raw tensors:
batch = BatchedMVEventData(
    time_points=[seq1.time_points, seq2.time_points, seq3.time_points],
    event_types=[seq1.event_types, seq2.event_types, seq3.event_types],
)
```

### Padding conventions

| Field | Padding value |
|---|---|
| `event_types` | `-1` (`BatchedMVEventData.EVENT_PADDING_VALUE`) |
| `time_points` | `max(last_event_time across batch) + PADDING_TIME_OFFSET` (`= 1.0`) |

Padded times are guaranteed to sort *after* every real event in the batch, so masks built on
`time_points < t` behave correctly. Padding exists only inside a batch, and a single
`MVEventData` rejects type `-1`. Use `event_mask` or `real_counts` (below) to tell real events
from padding, and use `last_event_time` or `T_obs` instead of reading padded times.

### Properties / helpers

| Property | Shape | What it returns |
|---|---|---|
| `time_points` | `(B, L)` | padded event times |
| `event_types` | `(B, L)` | padded event types (`-1` for padding) |
| `event_mask` | `(B, L)` | `True` where the entry is a real event |
| `event_types_idx_safe` | `(B, L)` | `event_types` with `-1 → 0`, safe for `gather` / `one_hot` |
| `real_counts` | `(B,)` | number of real events per sequence |
| `seq_lengths` | `list[int]` | original (unpadded) lengths |
| `last_event_time` | `(B,)` | last real-event time per sequence (0.0 if empty) |
| `T_obs` | `(B,)` | per-sequence observation window end |
| `covariates` | `dict[str, (B, dim)]` | stacked per-sequence covariates |

| Method | Returns | Use case |
|---|---|---|
| `time_points_before(t)` | `(B, L)` bool | mask of real events with `t_i < t` |
| `count_events_before(t)` | `(B,)` long | how many real events are before `t` |
| `event_time_before(t)` | `(B,)` | last real event time strictly before `t`, or `0.0` |
| `causal_indices` | `(B, L)` long | per-position index into a causal parameter cache, where simultaneous events share a column |
| `one_hot_event_types(D)` | `(B, L, D)` bool | one-hot with padding rows zeroed |
| `causal_mask()` | `(B, L, L)` bool | strict causal mask (`time[q] > time[k]`) |
| `attention_mask()` | `(B, L, L)` bool | inclusive causal mask (`time[q] >= time[k]`), used by the transformer encoder |

Neural TPPs use `causal_indices` to look up cached inter-event-interval parameters.
Simultaneous events deliberately share an index, so that they all see the same "before"
parameters.

## Batching strategies

The module [`torchpp/utils/batching.py`](../torchpp/utils/batching.py) provides the following
batching tools.

- `BucketBatchSampler` groups sequences of similar length to minimize padding. This is useful
  when sequence lengths vary a lot.
- Dynamic batching caps each batch by its total event count (`target_total_events`) instead of
  its number of sequences. It is configured with `BatchingConfig.dynamic_batch_size=True`.
- Truncation is applied to over-long sequences when `max_sequence_length` is set. Each strategy
  keeps a contiguous stretch of events with a valid observation window.
  - `right` keeps the first events, and the window ends at the last kept event.
  - `left` keeps the last events and the original `T_obs`.
  - `random` keeps a stretch at a random position, which is re-drawn each epoch. Its window
    ends at its last kept event unless the stretch reaches the end of the sequence.

  Without an origin, the first kept event is the conditioned-on start, so a stretch from the
  middle of a sequence is scored correctly. With an origin (`has_origin=True`), `left` and
  `random` drop the start of the time axis and print a warning. Use `right` in that case.
- `collate_batch_with_truncation(...)` is a drop-in `collate_fn` for
  `torch.utils.data.DataLoader` that produces a `BatchedMVEventData`.
- `analyze_length_distribution(...)` and `print_length_analysis(...)` give a quick diagnostic of
  the sequence lengths in a dataset.

The high-level configuration options live in `BatchingConfig` in
[`torchpp/training/config.py`](../torchpp/training/config.py).

## Datasets

All dataset classes implement `TPPDataset`
([`torchpp/data/base_dataset.py`](../torchpp/data/base_dataset.py)), a
`torch.utils.data.Dataset` whose `__getitem__` returns an `MVEventData`. The splits are stored
under `$TORCHPPDATA` (default `~/data/torchpp/`).

### Unmarked benchmark datasets

[`UnmarkedDataset`](../torchpp/data/unmarked_data.py) (`dataset_type: unmarked`, presets
`configs/data/unmarked_<name>.yaml`) holds the 13 unmarked benchmarks of the Add-Thin, EventFlow and
EdiTPP papers: the synthetic `hawkes1`, `hawkes2`, `nonstationary_poisson`, `nonstationary_renewal`,
`self_correcting` and `stationary_renewal` (Omi et al., 2019) and the real-world `pubg`,
`reddit_askscience_comments`, `reddit_politics_submissions`, `taxi`, `twitter`, `yelp_airport` and
`yelp_mississauga` (Shchur et al., 2020). Every sequence lives on a shared window `[0, t_max]`
(`T_obs = t_max`, origin at 0, `D = 1`). `dataset.split_protocol` is `addthin` (random 60/20/20, used
by Add-Thin and EventFlow) or `editpp` (length-stratified, used by EdiTPP).

```bash
python scripts/data_prep/prepare_unmarked_benchmarks.py --names taxi twitter   # default: all 13
```

TorchPP does not ship the data. The command above is the only place where anything is downloaded:
it fetches the `.pkl` files from https://github.com/shchur/triangular-tpp, checks pinned MD5
checksums and writes the splits to `$TORCHPPDATA/unmarked/<name>/<protocol>/`. The datasets are
third-party data; their terms are those of the original publishers (Omi et al., 2019; Shchur et
al., 2020, and the platforms behind the real-world data), not of TorchPP. Check them before
redistributing or publishing results. The `editpp` split needs scikit-learn.

### Benchmark datasets

[`BenchmarkDataset`](../torchpp/data/benchmark_data.py) (`dataset_type: benchmark`) reads the
standard TPP benchmarks, which are recurrent and non-terminating. Each benchmark has a preset
`-c data/<name>`.

| Name | D | Download |
|---|---|---|
| `taxi` | 10 | Hugging Face |
| `stackoverflow` | 22 | Hugging Face |
| `retweet` | 3 | Hugging Face |
| `amazon` | 16 | Hugging Face |
| `earthquake` | 7 | Hugging Face |
| `volcano` | 1 | Hugging Face |
| `taobao` | 17 | Hugging Face (json files, see below) |

We use the preprocessed splits distributed by the
[EasyTPP](https://github.com/ant-research/EasyTemporalPointProcess) project on the
[`easytpp` Hugging Face organization](https://huggingface.co/easytpp) and in its
[Google Drive folder](https://drive.google.com/drive/u/0/folders/1f8k82-NL6KFKuNMsUwozmbzDSFycYvz7).
TorchPP downloads and converts them. The datasets themselves come from their original
publications.

```bash
pip install "datasets>=4.8"   # or the `data` extra
python scripts/data_prep/download_benchmark_datasets.py                   # all seven datasets
python scripts/data_prep/download_benchmark_datasets.py --datasets taxi   # just one
```

For Taobao, the Hugging Face `datasets` loader only shows a preview. The script therefore
downloads `train.json`, `dev.json` and `test.json` directly and stores the times in float64.
Do not use the Taobao versions in the Google Drive folder. In `tb_v8`, the train/dev splits and
the test split come from two different preprocessings. The training gaps are on average about
17 times longer than the test gaps, and the two time fields disagree for 8% of the training
events. Stored in float32, the absolute times of `tb_v8` also fall on a 1/64 grid. The Hugging Face
release equals `tb_v7` with every sequence shifted to start at zero, and its test split is the
same as in `tb_v8`. You can convert local json files with
`--json_dir /path/to/json --name taobao --num_types 17`.

The splits are stored as `$TORCHPPDATA/benchmarks/<name>/{train,dev,test}.pt`, where `dev` is
the validation split. Data downloaded with an earlier version under `$TORCHPPDATA/easytpp/` can
be moved there. `num_event_types_for(name)` returns `D`. The `.pt` and `.pkl` files are
pickles, so only load them from sources you trust.

`BenchmarkDataset` removes each sequence's offset and then shifts all times of a split by that
split's mean inter-event time. The mean is taken over the sequences kept after `limit_*_size` is
applied, so the shift can differ between splits and between limited and full splits.

### Dataset cards

`dataset_card(sequences, *, D=None, name=None)` in
[`torchpp/data/cards.py`](../torchpp/data/cards.py) returns summary statistics of a list of
sequences in native time units: length quantiles, inter-event gaps, the share of zero gaps
(ties), the type mix (top-5 share and effective number of types, the exponential of the entropy),
the share of censored windows (`T_obs` after the last event) and the share of sequences whose
first event is at time 0. `card_markdown(cards)` renders cards as a table. "tie gaps" is the
share of zero gaps over all gaps and "seqs with ties" the share of sequences with at least one.

Cards of the train split of the seven benchmarks, produced with

```bash
python scripts/data_prep/dataset_cards.py [--json cards.json]
```

| name | D | sequences | events | len min | len median | len mean | len p95 | len max | empty | mean gap | median gap | median span | tie gaps | seqs with ties | top-5 type share | eff. types | censored | origin at 0 | seqs (all splits) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| taxi | 10 | 1,400 | 51,854 | 36 | 38 | 37.04 | 38 | 38 | 0 | 0.2246 | 0.1458 | 7.952 | 0 | 0 | 0.9847 | 3.187 | 0 | 1 | 2,000 |
| stackoverflow | 22 | 1,401 | 90,497 | 41 | 57 | 64.59 | 101 | 101 | 0 | 0.8891 | 0.5338 | 59.41 | 0.005141 | 0.242 | 0.8441 | 6.379 | 0 | 0 | 2,203 |
| retweet | 3 | 9,000 | 369,731 | 10 | 37 | 41.08 | 84 | 97 | 0 | 13.33 | 6 | 482 | 0.06728 | 0.7418 | 1 | 2.296 | 0 | 0 | 12,055 |
| amazon | 16 | 6,454 | 288,377 | 14 | 42 | 44.68 | 87 | 94 | 0 | 0.5218 | 0.7275 | 20.67 | 0 | 0 | 0.7333 | 9.657 | 0 | 0.0001549 | 9,227 |
| earthquake | 7 | 3,000 | 49,363 | 15 | 16 | 16.45 | 18 | 18 | 0 | 1.298 | 0.5842 | 17.93 | 0.0001078 | 0.001667 | 0.9886 | 3.959 | 0 | 1 | 4,300 |
| volcano | 1 | 400 | 5,904 | 1 | 5 | 14.76 | 65.05 | 244 | 0 | 817.2 | 63.07 | 4141 | 0.04869 | 0.2801 | 1 | 1 | 0 | 1 | 631 |
| taobao | 17 | 1,300 | 75,205 | 40 | 61 | 57.85 | 63 | 64 | 0 | 0.8081 | 0.01562 | 49.69 | 0.4119 | 0.9992 | 0.6858 | 8.7 | 0 | 0 | 2,000 |

The last column counts the sequences over train, dev and test; the script prints these totals on a separate
line below the table, not as a table column.

### Event tables

Most data comes as a table with one row per event. `torchpp.data` converts such tables:

| Function | What it does |
|---|---|
| `sequences_from_dataframe(df, sequence=, time=, type=, t_obs=None, types=None, time_offset=None, dtype=float64)` | one `MVEventData` per sequence (events sorted by time, ties keep row order) and the type vocabulary; `types[k]` is the label of event type `k` |
| `sequences_from_records(rows, ...)` | the same from plain Python dicts, without pandas |
| `sequences_to_dataframe(seqs, types)` | the inverse; with the default `types=None` the vocabulary is the types that occur, so integer codes that are already indices need `types=range(D)` when a type is absent |
| `split_sequences(seqs, fractions, seed=, group_by=None)` | reproducible split; `group_by` keeps groups (e.g. subjects) in one part |
| `save_sequences(path, seqs)` / `load_sequences(path)` | a split as plain tensors (loadable with `torch.load(weights_only=True)`, no pickled classes) |

`t_obs` is a column name or a dict `{seq_id: T_obs}` with an entry for every sequence (`None` =
the last event; an empty cell in the column means the same); `time_offset="sequence_start"` shifts each sequence (and its `T_obs`) so it
starts at 0. A `T_obs` before the last event is an error; events before time 0 (with
`time_offset=None`) give a warning, since models treat 0 as the start of observation. Each
sequence keeps its id as `seq.seq_id`. `split_sequences` returns one part per
fraction and refuses to produce an empty part for a non-zero fraction.

For `train.py`, `dataset_type: event_table` reads a CSV or Parquet file directly:

```yaml
dataset_type: event_table
dataset:
  path: my_events.csv          # relative to $TORCHPPDATA, or absolute
  sequence_column: patient     # defaults: seq_id, time, type
  time_column: ts
  type_column: code
  # t_obs_column: end_of_followup
  # split_column: fold         # rows marked train / val / test; otherwise:
  fractions: [0.8, 0.1, 0.1]
  split_seed: 0
  # group_column: subject      # keep a subject's sequences in one split
  # time_offset: sequence_start (default) | null
  # dtype: float64 (default) | float32
  # terminating: false
  # has_origin: false
```

`split_column` and `group_column` must be constant within a sequence (a sequence is never split
across train and test, a subject never across splits); `fractions` takes three values. With
`has_origin: true`, set `time_offset: null`: shifting to the first event would move every first
event to 0 (a warning says so).

### MEDS datasets

[MEDS](https://medical-event-data-standard.github.io/) directories (`data/**/*.parquet` shards with
`subject_id`, `time`, `code`, optional `numeric_value`; `metadata/subject_splits.parquet` with
`train` / `tuning` / `held_out`) are read with `pyarrow` (optional dependency, no pandas):

```python
from torchpp.data import read_meds

train, vocab = read_meds(root, split="train", min_code_count=50, top_k_codes=200, time_unit="days")
val, _ = read_meds(root, split="tuning", vocabulary=vocab)       # vocab from train only
test, _ = read_meds(root, split="held_out", vocabulary=vocab)
vocab.codes[k]                      # code of event type k
vocab.unknown_events                # events dropped because their code is not in the vocabulary
```

One sequence per subject, `seq.seq_id = subject_id`, times float64 in `time_unit` (`seconds`, `minutes`,
`hours`, `days`, `years`) relative to the subject's first timed event (`time_offset=None` gives time since
1970 in `time_unit`; a cast to float32 would round it to a few minutes, a warning says so). `T_obs` is the time of
the subject's last timed event of any code, before vocabulary filtering, so it does not depend on the vocabulary.
MEDS has no end-of-observation marker: the assumption is that follow-up ends at the last record, and time after
it is treated as unobserved. Rows with a null `time` are static: with `static_codes="covariates"`
(default) they become `seq.covariates["static"]`, a float32 vector over `vocab.static_codes`. A static code
whose train rows carry a `numeric_value` (`vocab.static_numeric`, e.g. height) holds the subject's last non-null
value, NaN when there is none; the other static codes hold 1 (present) or 0. `"drop"` ignores static rows. To use
the vector in a `cov_*` model, set `arch.covariates.fields: [{name: static, kind: numeric, dim: N}]` with
`N = len(vocab.static_codes)` (print it once from `read_meds(root, split="train")`) and
`arch.covariates.missing: zero` when numeric static codes can be absent. The `dim` is not inferred from the data.

`numeric_value` of timed rows is ignored: only the code becomes the event type (bin values into codes upstream
if needed). Subjects without a kept timed event are dropped and counted in `vocab.empty_subjects`
(`keep_empty=True` keeps them as empty sequences with their `T_obs`). Many ETLs emit `MEDS_BIRTH` as the first
timed row, which then sits at time 0 as a constant-type event; exclude it with `codes=` if it should not be an
event type (time 0 stays at birth, since the offset uses raw events).

Memory: the rows of the requested split are held in memory as numpy arrays (about 30 bytes per row for all codes,
plus sorting indices; budget roughly 50 bytes per row), and a `split=None` read holds every subject.
`dataset_type: meds` reads each shard once for the three splits and keeps the sequences of one dataset at a time
(`torchpp.data.meds.clear_meds_cache()` releases them). Subjects whose split label is not `train` / `tuning` /
`held_out` are not read, and a log warning names the label. Subjects missing from the split file are not
read either, without a message; only a `split=None` read keeps them (they are never `train`, and a warning
gives their number).

Leakage: the vocabulary (and the static-code list) is computed from the train subjects only. `tuning` and
`held_out` reads require `vocabulary=`, so their codes never define it; unknown codes are dropped and counted.
Time 0 is the first raw event, before vocabulary filtering, so it does not depend on the vocabulary.

Ties: events with the same timestamp are kept in row order (MEDS timestamps are often coarse, e.g. a whole
admission at one time). Continuous-time models treat them as simultaneous; check the tie fraction in the
[dataset card](#dataset-cards) before reading results.

For `train.py`, `dataset_type: meds` does the above for all three splits (with `time_offset: first_event` and `keep_empty: false`, both settable) (`tuning` is `val`, `held_out` is
`test`); `configs/data/meds_example.yaml` is a template:

```yaml
dataset_type: meds
dataset:
  root: /path/to/meds_dataset   # relative to $TORCHPPDATA, or absolute
  min_code_count: 100           # also: codes, top_k_codes
  time_unit: days
  static_codes: covariates      # or drop
```

The dataset exposes `num_event_types` and `vocabulary`.

### Your own dataset

There are two ways to use your own dataset.

1. From Python, build a list of `MVEventData` for each split and pass it to
   `torchpp.fit(model, train_seqs, val_seqs, config)` and `evaluate_tpp(model, test_seqs)`.
   No registration is needed.
2. For `train.py`, subclass `TPPDataset` and register it.

   ```python
   from torchpp.data import TPPDataset
   from torchpp.data.registry import register_dataset
   from torchpp import MVEventData

   @register_dataset("my_data")
   class MyDataset(TPPDataset):
       terminating = False              # each type at most once?
       cfg_keys = frozenset({"path"})   # accepted dataset.* keys; others raise

       def __init__(self, seqs, D):
           self.seqs, self._D = seqs, D

       @property
       def num_event_types(self):
           return self._D

       def __len__(self):
           return len(self.seqs)

       def __getitem__(self, i):
           return self.seqs[i]

       @classmethod
       def load(cls, cfg, root, split):  # split is "train", "val" or "test"
           # read root / cfg["path"] / split; raw native-unit times, one MVEventData per sequence
           seqs = [MVEventData(times, types, T_obs=T_obs), ...]   # 1-D tensors; T_obs: end of observation
           return cls(seqs, D=3)
   ```

   `MVEventData(time_points, event_types, covariates=None, sort=False, T_obs=None)` is described at
   the top of this page. From Python, a registered dataset loads with
   `load_split(dataset_type, cfg, root, split)` (`from torchpp.data.registry import load_split`):

   ```python
   train = load_split("my_data", {"path": "toy"}, root, "train")   # cfg: the dataset: block
   ```

   `root` is `$TORCHPPDATA`. `cfg_keys` lists the dataset's own `dataset.*` keys, and an empty
   `cfg_keys` accepts any key. The keys `context_types`, `ignored_types` and
   `limit_{train,val,test}_size` are always accepted. For the limit keys, the registry keeps the
   first `n` sequences of a split unless the loader declares the limit key itself. The optional
   class attribute `default_token_roles` sets the origin regime, context types and ignored types
   ([Notation → Token roles](./notation.md#token-roles)). With `dataset_module=<module>`,
   `train.py` and `evaluate.py` import the module (from the working directory or the Python
   path) before the dataset is resolved. A preset then selects the dataset.

   ```yaml
   # configs/data/my_data.yaml
   dataset_module: my_data     # my_data.py in the working directory
   dataset_type: my_data
   dataset:
     path: my_data
   ```

   `python scripts/data_prep/collect_dataset_stats.py` prints the `DatasetStats` of the
   registered datasets.

### Synthetic ground-truth processes

`torchpp.data.synthetic` simulates processes whose conditional intensity (or density) is known in
closed form, so a model's likelihood can be checked against the truth. The simulators are plain
NumPy/PyTorch code that does not use the library's samplers, which makes them independent
oracles. Everything is float64 and seeded with `numpy.random.default_rng(seed)` (default 0).

The six univariate processes are six of the seven of Omi et al. (2019), "Fully Neural Network
based Model for General Temporal Point Processes" (the selection of the TriTPP benchmark); the stationary
Poisson process S-Poisson ($\lambda = 1$) of the paper is not included. They are implemented from the published
parameters and formulas. The generator of the original work is unseeded, so the draws here differ
from its files; the processes are the same.

| name | process | parameters | conditional intensity / density |
|---|---|---|---|
| `hawkes1` | Hawkes, one exponential kernel | mu = 0.2, alpha = 0.8, beta = 1 | lambda(t) = mu + sum_j alpha beta exp(-beta (t - t_j)) |
| `hawkes2` | Hawkes, two exponential kernels | mu = 0.2, alpha = (0.4, 0.4), beta = (1, 20) | lambda(t) = mu + sum_j sum_c alpha_c beta_c exp(-beta_c (t - t_j)) |
| `self_correcting` | self-correcting | mu = 1, alpha = 1 | lambda(t) = exp(mu t - alpha N(t-)) |
| `nonstationary_poisson` | inhomogeneous Poisson | L = 20000, amp = 0.99 | lambda(t) = 1 + amp sin(2 pi t / L) |
| `stationary_renewal` | renewal, log-normal gaps | mean 1, sd 6 (sigma = sqrt(log 37)) | density of the gap |
| `nonstationary_renewal` | gamma renewal in the clock of the Poisson rate above | shape 4, mean 1, L = 20000, amp = 0.99 | density of the gap in the transformed time, times lambda(t) |

Here `alpha` is the branching ratio (the kernel is `alpha beta exp(-beta t)`), which matches
`ConstBaselineExpKernelHawkesProcess`: `model.branching_matrix()` returns `alpha`.

**The `omi` protocol.** Each process is one sequence of `num_events` events (100,000 by default)
starting at time 0. The split is contiguous: train `[0, 0.64 n)`, validation `[0.64 n, 0.8 n)`,
test `[0.8 n, n)` (64,000 / 16,000 / 20,000 events). The test split is Omi's; the original
work validated on a random 20% of its (shuffled) training windows, and the explicit 64/16 contiguous split
is TorchPP's choice. The test events are scored given the full
past, and times stay absolute because the non-stationary processes depend on them, so do not
shift or offset the splits per sequence. `true_nll_per_event(split)` is the mean over a split of
`-(log lambda(t_i) - integral over (t_{i-1}, t_i])` given the full past (for renewal processes,
the negative log density of the gap). The reported score is the difference
`MNLL_model - MNLL_true` on the test events.

`score_contiguous_split(model, full_seq, start_index)` (defined in `torchpp.evaluation.contiguous_split`, also importable from `torchpp.data.synthetic`) computes the model's side as
`-(LL(events[:n]) - LL(events[:start])) / (n - start)`, each log-likelihood taken up to its last
event with no tail beyond it. It needs the model to evaluate the likelihood of the whole sequence,
which is practical for Poisson models and for exponential-kernel Hawkes models (for example
`ConstBaselineExpKernelHawkesProcess`) at the canonical 10^5 events: the exponential kernel scans
long sequences in linear time and memory. Kernels without a recursion build pairwise matrices and
are limited to about 10^4 events. Neural models need windowing, which changes the conditioning set
and is not a canonical protocol, so it is not provided.

```python
from torchpp.data.synthetic import simulate_omi, omi_sequences, score_contiguous_split

seq = simulate_omi("hawkes1", num_events=5_000, seed=0)       # times, true log lambda, compensators
data = omi_sequences("hawkes1", num_events=5_000, seed=0)     # MVEventData: train, val, test_with_prefix, ...
start, _ = seq.split_bounds("test")
mnll = score_contiguous_split(model, data["test_with_prefix"], start)
score = mnll - seq.true_nll_per_event("test")
```

**Multivariate set (not canonical).** `simulate_mv_hawkes()` returns 200 sequences on `[0, 200]`
of a 3-type Hawkes process with `mu = 0.1`, a branching matrix `G` of spectral radius 0.6
(`G[target, source]`, kernel `G beta exp(-beta t)`, `beta = 1`) and the true parameters, using the
exact cluster construction. The stationary rate vector is `(I - G)^{-1} mu`.
`hawkes_recovery_metrics(G_hat, G)` returns `rel_frob`, `abs_spectral` (spectral radii) and the
precision and recall of the edges `G_hat > 0.05` against `G > 0`.

### Synthetic datasets for train.py and the benchmark runner

`dataset_type: synthetic` serves the processes above as ordinary train / val / test splits with a
known true log-likelihood. It is **not** the `omi` protocol: the `omi` protocol is one long sequence
split contiguously (`simulate_omi`, `omi_sequences`, `score_contiguous_split`).
Here every sequence is an independent simulation from time 0 with an empty history and its own seed,
derived from `seed`, the split and the sequence index, so the splits are disjoint and a run is
reproducible. Times are as simulated (no per-split shift). The window of an Omi process ends at its
last event (`T_obs` = last event, so there is no tail term); `mv_hawkes` is observed on `[0, T]`.

```yaml
# a synthetic dataset config, as in configs/data/synthetic_hawkes1.yaml (has_origin shown at its default)
dataset_type: synthetic
dataset:
  process: hawkes1            # an Omi name (D = 1) or mv_hawkes (D = 3)
  num_events: 200             # per sequence (Omi); mv_hawkes takes T instead
  num_sequences: {train: 400, val: 50, test: 100}
  seed: 0
  has_origin: true            # the wait for the first event is scored (default)
```

The reference is `true_ll_per_event(dataset, has_origin=...)`, in the convention of
`evaluate_tpp(...)["ll_per_event"]`: total log-likelihood (including the tail up to `T_obs`) over
the scored events, where with an origin every event is scored and without one the first event of each
sequence is conditioned on. Use the model's own `has_origin`. For a correctly parametrised model
the two agree to rounding (the tests check `const_exp_hawkes` on `hawkes1` and `mv_hawkes`, both
settings, to 1e-8 in float64).

```python
from pathlib import Path
from torchpp.data.registry import load_split
from torchpp.data.synthetic import true_ll_per_event
from torchpp.evaluation.next_event import evaluate_tpp

cfg = {"process": "hawkes1", "num_events": 200, "seed": 0}
test = load_split("synthetic", cfg, Path("."), "test")
ll = evaluate_tpp(model, test, compute_marginals=False)["ll_per_event"]
gap = true_ll_per_event(test, has_origin=model.token_roles.has_origin) - ll   # >= 0 up to sampling noise
```

In `run_benchmark`, pass `{"hawkes1": {"dataset_type": "synthetic", **cfg}}` as `datasets` and
subtract each run's reported `ll_per_event` (mean over seeds) from the reference of the test split.

## Time units

Datasets emit raw event times in their native units, and there is no dataset-level scaling. The
model owns the time normalization ([Notation → Time units](./notation.md#time-units)).
`DatasetStats.sequence_time_p95` gives a quick sense of the time scale of a dataset.

## `DatasetStats`

`DatasetStats` is a small `dataclass` that is computed from the training set and used by
`create_model(...)` to seed data-driven defaults. These are
`arch.baseline.T_factor × sequence_time_p95` for the spline anchors, a kernel decay calibrated
from inter-event time percentiles, and an $\alpha$ initialized from pair-occurrence counts.
For sequences with covariates it also holds the per-key mean and standard deviation
(`covariate_mean`, `covariate_std`, NaN ignored), which standardise numeric covariates.
`DatasetStats` is defined at the top of
[`torchpp/utils/event_data.py`](../torchpp/utils/event_data.py).

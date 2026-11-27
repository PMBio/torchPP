# Getting started

This page goes from a fresh checkout to a trained and evaluated model, on a benchmark dataset or
on your own data. If you are new to point processes, we recommend reading the
[introduction](./introduction.md) first.

## Install

```bash
uv sync --all-extras        # or: pip install -e ".[all]"
uv sync --group dev         # pytest, for the tests
```

The [README](../README.md#install) has the details on CPU-only PyTorch, the extras and the
environment variables. Datasets are stored in `$TORCHPPDATA` (default `~/data/torchpp/`) and
checkpoints in `$TORCHPPMODELS` (default `models/` in the repository).

## Train and evaluate on a benchmark

**1. Download one dataset.** This needs the `data` extra.

```bash
python scripts/data_prep/download_benchmark_datasets.py --datasets taxi
```

**2. Run a smoke test.** It runs 10 steps (about 10 seconds on CPU) and checks that the data and
the code work.

```bash
python train.py -c default_fit -c model/const_exp_hawkes -c data/taxi -c training/smoke \
    eval.limit_test_size=100 eval.compute_marginal_type=false device=cpu
```

Ten steps only check that everything runs. The printed metrics are not meaningful yet.

**3. Start a real run.** A model preset sets the training defaults of its model family (learning
rate, schedule, and up to 40k steps with early stopping).

```bash
python train.py -c default_fit -c model/spline_spline_hawkes -c data/taxi \
    save.path=models/ssk_taxi.pth
```

`--print` shows the merged configuration without training. Every model type has a preset
`configs/model/<model_type>.yaml`, listed in the [model catalog](./models.md). The rules for
combining configurations are described in [Configs](./configs.md).

**4. Evaluate the checkpoint.** The checkpoint stores the model type, architecture and dataset,
so its path is enough.

```bash
python evaluate.py -c default_eval -c eval/full model_path=models/ssk_taxi.pth
```

The metrics are written next to the checkpoint (`models/ssk_taxi.eval.json`) and explained in
[Metrics](./metrics.md). In Python, `torchpp.load_model(path)` rebuilds the model.

## Your own data

Most event data starts as a table with one row per event: a sequence id, a time and an event
type. `sequences_from_dataframe` turns it into sequences, and `split_sequences` splits them. The
example below reads a CSV file with pandas (`pip install pandas`). `sequences_from_records` does
the same from plain Python rows.

```python
import pandas as pd
import torchpp as tpp
from torchpp.data import sequences_from_dataframe, split_sequences
from torchpp.training import default_fit_config

df = pd.read_csv("events.csv")                 # columns: seq_id, time, type (any labels)
seqs, types = sequences_from_dataframe(
    df, sequence="seq_id", time="time", type="type",
    time_offset="sequence_start",              # each sequence starts at 0; see below
)                                              # types[k] is the label of event type k
train, val, test = split_sequences(seqs, (0.7, 0.15, 0.15), seed=0)
D = len(types)

stats = tpp.DatasetStats.from_sequences(train, D=D)   # time unit and initial values
model = tpp.create_model("spline_spline_hawkes", D, dataset_stats=stats, seed=0)
result = tpp.fit(model, train, val, default_fit_config(num_steps=2000, learning_rate=0.05))  # GPU: model.to("cuda") first, or fit(..., device="cuda")
print(tpp.evaluate_tpp(result.model, test))
tpp.save_model("my_model.pth", result.model)
```

To keep all sequences of one subject in the same split, pass `group_by={seq_id: subject}` to
`split_sequences`. `t_obs="<column>"` (a column name, or a dict `{seq_id: T_obs}`) sets the end of observation
per sequence. `save_sequences` and `load_sequences` store the splits as plain tensors. To train
on the same table with `train.py`, use the built-in `event_table` dataset, described in
[Data](./data.md#event-tables).

Three choices describe your data. You pass them to `create_model`, with `has_origin` given inside
`token_roles=TokenRoles(...)` and `terminating` also passed to `DatasetStats.from_sequences`.
Use the same values for every model you compare.

- **`T_obs`** is the time at which the observation of a sequence ended. If you know that nothing
  happened after the last event until some time, for example the end of follow-up, set `T_obs`
  to that time. The quiet tail then counts in the likelihood, and forecasts start after it. If
  you don't know, leave the default, which is the time of the last event.
- **`has_origin`** says whether time 0 means something, like admission or birth. In that case,
  set `token_roles=TokenRoles(has_origin=True)`. Every event is then predicted, including the
  wait for the first one. If time 0 is arbitrary (a calendar date or the start of a log file),
  keep the default `False`. The first event is then given, and prediction starts at the second.
- **`terminating`** says whether each event type can happen at most once per sequence, as with
  first diagnoses, a single failure or death. In that case, set `terminating=True`. With one
  type this is survival analysis, which is covered in
  [`examples/survival/`](../examples/survival/).

Times can be in any unit, and results are reported in that unit. Times are float64 by default.
With `dtype=torch.float32`, large absolute times such as Unix timestamps lose resolution. Passing
`time_offset="sequence_start"` avoids this, and a warning tells you when it is needed. We
recommend learning rates of about 0.05–0.1 for Poisson and Hawkes models and 0.001–0.01 for
neural models. For other file formats with `train.py`, register your dataset as described in
[Data](./data.md#your-own-dataset).

## Compare several models

To fit and evaluate several models on several datasets and seeds under one protocol, and to get
one table of mean ± sd, we use the benchmark runner:

```python
from torchpp.benchmark import run_benchmark

result = run_benchmark(["poisson", "const_exp_hawkes", "neural_spline"], ["taxi"], seeds=[0, 1],
                       training={"num_steps": 300}, out_dir="bench/taxi")
print(result.markdown)
```

The same run from a YAML file is `python -m torchpp.benchmark -c examples/benchmarks/taxi_demo.yaml`.
Finished runs are skipped when you run it again. See [Benchmarks](./benchmark.md).

## Tests

```bash
pytest tests/unit tests/contract -q            # fast
pytest tests/ -k "const_exp_hawkes and not inhibitive" -v   # one model across the matrix (-k matches substrings)
```

The model tests run over every registered model, so we recommend scoping them with `-k`. See
[CONTRIBUTING](../CONTRIBUTING.md) for more.

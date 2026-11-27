# Benchmarks: comparing models

`torchpp.benchmark` trains and evaluates several models on several datasets and seeds under one
protocol, and writes one table of mean ± sd over seeds. Every run uses the same steps:

1. load the train / val / test splits;
2. compute the training split's `DatasetStats` and build the model with
   `create_model(..., dataset_stats=stats, seed=seed)`;
3. train with `fit` (validation-based early stopping if configured, best weights restored);
4. evaluate on the test split with `evaluate_tpp` (the single-pass evaluation where a model
   supports it, otherwise the per-prefix one; both give the same numbers).

The seed fixes model initialisation, batching and dropout, so a run is reproducible.

## Python

```python
from torchpp.benchmark import run_benchmark

result = run_benchmark(
    models={
        "poisson": {},
        "const_exp_hawkes": {},
        "neural_spline": {"arch": {"encoder": {"n_layers": 1, "n_heads": 2, "n_embd": 16}}},
    },
    datasets=["taxi"],                       # registered benchmark names
    seeds=[0, 1],
    training={"num_steps": 300, "eval_freq": 50, "batch_size": 32},
    dataset_cfg={"limit_train_size": 300, "limit_val_size": 100, "limit_test_size": 200},
    out_dir="benchmark_results/taxi_demo",
)
print(result.markdown)
```

- **Models** are model types, or `{name: {model_type, arch, training}}`. The name defaults to the
  model type, so the same type can appear twice with different settings under two names.
- **Learning rate:** a model without an explicit `learning_rate` gets its family's default
  (0.1 for Poisson and Hawkes models, 0.01 for neural ones), as in the training presets.
- **Datasets** are benchmark names, `{name: {dataset_type, **cfg}}` for any registered dataset,
  or `{name: loader}` where `loader()` returns `(train, val, test, D)` for your own data.
- **Evaluation:** `eval={"compute_marginals": True}` adds the grid-based metrics (marginal
  accuracy, log p(d), RMSE); they are off by default because they are much slower.

## Command line

```bash
python -m torchpp.benchmark -c examples/benchmarks/taxi_demo.yaml
```

The YAML file has the same keys as the Python call (`models`, `datasets`, `seeds`, `training`,
`eval`, `dataset_cfg`, `out_dir`); see [`examples/benchmarks/taxi_demo.yaml`](../examples/benchmarks/taxi_demo.yaml).
`--out` changes the output directory, `--no-resume` re-runs finished runs, `--device cuda`
trains on the GPU.

## Output

| File | Content |
|---|---|
| `runs.jsonl` | One record per run: model, dataset, seed, status, all test metrics, fit and evaluation time, parameter count, best validation LL, the full run configuration and its hash. |
| `summary.csv` | One row per model × dataset (× settings, if one model name ran with different settings): mean and sd of every metric over the successful seeds, counts of successful and failed runs. |
| `summary.md` | One table per main metric (`ll_per_event`, `joint_ll`, `marginal_time_ll`, `cond_type_ll`, `cond_top1_accuracy`): models × datasets, mean ± sd and the number of seeds. |

Both summaries cover every run in the directory that was computed by the current code, also runs from
earlier calls, so a benchmark built up over several calls (more seeds, more models) gets one table.

Metrics are defined in [Metrics](./metrics.md).

- **Resume:** each run is identified by a hash of its configuration (model, architecture,
  training and evaluation settings, dataset, seed, and the code: the git commit with a hash of
  uncommitted and untracked changes when TorchPP runs from a git checkout of its own source,
  otherwise the installed TorchPP version). Repeating the command skips finished runs;
  changing a setting or the code starts new runs. A dataset given as a Python loader is identified
  by its name only, so give a changed loader a new name.
- **Failures** are recorded with their error (`status: failed` in `runs.jsonl`, "failed" in the
  table) and the benchmark continues. A failed run is retried on the next resume.
- Runs execute one after another. Each run is small enough to parallelise across processes by
  splitting the model or dataset list over several output directories.

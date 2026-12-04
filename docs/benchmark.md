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
- **Goodness of fit:** `eval={"gof": True}` (or a dict of options such as
  `{"max_events": 10000}`) adds `gof_time_rescaling` and `mark_calibration`
  scalars on the test split: `gof_ks_D`, `gof_pce`, `gof_mean_lambda`, `gof_n_events`,
  `gof_tie_fraction`, `mark_top_label_ece`, `mark_classwise_ece`, `mark_mrr`, `mark_macro_f1`.
  They appear in the run metrics and, where present, as extra summary tables. It is off by
  default and then changes nothing; switched on it changes the run id (the settings differ) but
  not `eval_protocol`, since the existing metrics are unaffected. Compare the `gof_*` and `mark_*`
  keys only between runs that all computed them. A failure in this step warns and leaves the run
  without these keys.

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
| `per_sequence/<run_id>.json` | Per-sequence test log-likelihood (`ll_seq`, native units) and scored-event counts (`n_seq`) of one run, in test-split order; written when `out_dir` is set. |
| `summary.csv` | One row per model × dataset (× settings, if one model name ran with different settings): mean and sd of every metric over the successful seeds, counts of successful and failed runs, and `<metric>_n`, the finite values behind each mean. |
| `summary.md` | One table per main metric (`ll_per_event`, `joint_ll`, `marginal_time_ll`, `cond_type_ll`, `cond_top1_accuracy`): models × datasets, mean ± sd and the number of finite values behind it (`n=`; below the number of seeds when a seed diverged or lacks the metric). |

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

## Comparing models fairly

**Evaluation protocol id.** Every run record has `eval_protocol`, a 10-character hash of what
determines the test numbers apart from the model: `compute_marginals` and `method` of the `eval`
settings (defaults normalised; `eval_batch_size` is not part of it), the dataset description
without file locations and without the train and validation size limits, a fingerprint of the test
sequences (times, types, `T_obs`), the number of event types and the token roles (origin, context
and ignored types). It excludes model, training settings and code version. Changes to the
evaluation code change the id only through `EVAL_PROTOCOL_VERSION`, which is raised by hand when
the evaluation semantics change. The summary tables carry it per row, `summary.md` prints it per
dataset, and a note appears when one summary mixes ids for the same dataset. Compare numbers only
within one protocol id.

**Per-sequence results.** `per_sequence/<run_id>.json` holds, for every test sequence, its
log-likelihood (events plus the censored tail up to `T_obs`) and its number of scored events, from
the same likelihood and batches as `evaluate_tpp`: `sum(ll_seq) / sum(n_seq)` equals `ll_per_event`.

**Paired comparison.** Models are evaluated on the same test sequences, so their differences can be
paired by sequence:

```python
from torchpp.benchmark import paired_comparison

r = paired_comparison("benchmark_results/taxi_demo", model_a="neural_spline", model_b="poisson",
                      dataset="taxi", num_bootstrap=2000, seed=0)
r["mean_diff"]       # ll_per_event(a) - ll_per_event(b), event-weighted
r["ci95"]            # seeded bootstrap 95% interval over test sequences
r["frac_a_better"]   # fraction of sequences with a higher log-likelihood under a
r["seed_diffs"]      # per-seed differences for the seeds both models have
```

Each model's per-sequence log-likelihood is averaged over its seeds first (`n_seeds_a`,
`n_seeds_b`). It raises if the two models differ in test-set length or per-sequence event counts,
or were evaluated under different protocol ids, and if one model name has finished runs with
different settings, tuning state or code versions in the directory (also when their seeds differ;
use separate output directories or model names). A failed per-sequence pass or write gives a warning and no file; the run stays ok.
The interval covers test-sequence sampling only, not the variation over training seeds; look at
`seed_diffs` for that.

Baselines use one fixed learning rate per family (0.1 classical, 0.01 neural) unless tuned, so a
difference reflects this protocol, not each model at its best setting.

## Tuning

Fixed per-family learning rates favour whichever family they suit. `tune` runs a seeded random
search per model and dataset, scored on the validation split only (the best validation
log-likelihood of each training run; the test split is never evaluated during tuning):

```python
from torchpp.benchmark import run_benchmark, tune, default_space

space = {"training.learning_rate": ("log_uniform", 1e-3, 3e-1),   # also ("uniform", lo, hi),
         "training.weight_decay": ("choice", [0.0, 1e-4, 1e-2])}  # ("int", lo, hi), "arch.<field>"
found = tune("const_exp_hawkes", "taxi", space=space, num_trials=20, seed=0,
             training={"num_steps": 300}, out_dir="results/taxi")
found.best_config, found.best_score

run_benchmark(["poisson", "neural_spline"], ["taxi"], seeds=[0, 1, 2], training={"num_steps": 300},
              tune={"num_trials": 20, "seed": 0}, out_dir="results/taxi")   # default_space(model_type)
```

With `tune=` in `run_benchmark`, the best configuration of each model is retrained for every
benchmark seed and evaluated on test as usual. Run records carry `tuned`, `tuned_config`,
`num_trials`, `tune_seed` and `space_hash`; the evaluation protocol id is unchanged, and summary
rows read `<model> (tuned)`. The defaults of `default_space` are learning rate log-uniform in
1e-3..3e-1 for classical models, and learning rate 1e-4..3e-2 plus weight decay 1e-6..1e-1 for
neural ones. Trials are written to `<out_dir>/tuning/<model>_<dataset>_<spacehash>.jsonl` and
finished trials are reused when the settings (training, architecture, dataset, seed, code version)
match; raising `num_trials` extends the same trial sequence.

Compare tuned with tuned: a tuned row against an untuned baseline measures the tuning budget, not
the model. Give every model in a comparison the same `num_trials` and the same kind of space.

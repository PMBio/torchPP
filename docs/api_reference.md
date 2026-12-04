# API reference

This page lists the public symbols of each subpackage with their signatures. Each section links
to the source, where every class and function has its full docstring. The concepts are explained
in [Notation](./notation.md), [Architecture](./architecture.md) and [Models](./models.md).

The symbols in the block below are re-exported from the package root. All other symbols are
imported from their subpackage, for example `from torchpp.training import default_fit_config`.

```python
from torchpp import (
    # data containers and batching
    MVEventData, BatchedMVEventData, DatasetStats, TokenRoles,
    BucketBatchSampler, TruncationStrategy, collate_batch_with_truncation,
    analyze_length_distribution, print_length_analysis,
    # base classes and configs
    TemporalPointProcess, AutoregressiveTPP, IntensityBasedTPP, DensityBasedTPP, GenerativeTPP,
    BaselineTPP, HawkesProcess, InhibitiveHawkesProcess, NeuralTPP,
    CIConfig, SamplingConfig, Sample,
    # Poisson processes
    PoissonProcess, LogLinearPoissonProcess, SplinePoissonProcess, PiecewisePoissonProcess,
    # Hawkes processes
    ConstBaselineExpKernelHawkesProcess, LogLinearBaselineExpKernelHawkesProcess,
    SplineBaselineExpKernelHawkesProcess, PiecewiseBaselineExpKernelHawkesProcess,
    ConstBaselineSplineKernelHawkesProcess, ConstBaselinePiecewiseKernelHawkesProcess,
    SplineBaselineSplineKernelHawkesProcess,
    InhibitiveConstBaselineExpKernelHawkesProcess, InhibitiveSplineBaselineExpKernelHawkesProcess,
    InhibitiveSplineBaselineSplineKernelHawkesProcess,
    InhibitiveSplineBaselineMLPKernelHawkesProcess, InhibitiveSplineBaselineMLPSplineKernelHawkesProcess,
    # neural TPPs
    NeuralPoissonProcess, NeuralLogLinearProcess, NeuralSplineProcess,
    NeuralPiecewiseConstantProcess, NeuralMLPProcess,
    THPProcess, SAHPProcess, IntensityFreeProcess, QuantileTPP, FullyNNProcess, RMTPPProcess, NHPProcess, AttNHPProcess,
    # model registry, training, checkpoints
    create_model, register_model, MODEL_REGISTRY, MODEL_ALIASES, VALID_MODEL_TYPES,
    fit, FitResult, save_model, load_model,
    # evaluation and input checks
    evaluate_tpp, forecast_samples, forecast_metrics, gof_time_rescaling, mark_calibration, ll_decomposition, dataset_tie_report,
    graph_recovery_metrics, laplace_posterior, auroc, auprc, crps_fair, score_contiguous_split, set_validation, validation, is_validating,
    # datasets
    TPPDataset, BenchmarkDataset,
)
from torchpp.benchmark import run_benchmark, BenchmarkResult, paired_comparison
from torchpp.data import (
    EventTableDataset, sequences_from_dataframe, sequences_from_records, sequences_to_dataframe,
    split_sequences, save_sequences, load_sequences,
)
```

## `torchpp.tpp`: models

### Base classes

[`torchpp/tpp/base_tpp.py`](../torchpp/tpp/base_tpp.py) (the root and autoregressive bases; the families are defined in `_intensity_family.py`, `_density_family.py` and `_generative_family.py` and re-exported there)

- **`TemporalPointProcess(D, *, seed=None, terminating=False, time_scale=1.0, token_roles=None, sampling_config=None)`**:
  the abstract root class with the contract that every model implements. Times are passed and
  returned in native units. Time arguments `t` have shape `(B,)` or `(B, Q)`. Distribution
  methods take the keyword-only `log=True` (`log=False` returns probabilities and densities).
  Each method also accepts a single `MVEventData` instead of a batch.
  - `likelihood(ts, T=None, *, log=True) -> (B,)`: per-sequence log-likelihood.
  - `num_scored_events(ts) -> (B,)`: number of scored events per sequence. Divide a summed
    log-likelihood by it to get the per-event value (see
    [Notation → Scored events](./notation.md#scored-events)).
  - `loss(ts) -> (B,)`: training objective (`-likelihood` for autoregressive models).
  - `sample(ts=None, num_steps=1, rng=None, sampling_config=None, t_max=None) -> Sample`: a NamedTuple
    `(sequence, times, mark_probs)` with the history extended by up to `num_steps` sampled
    events, their absolute times and the mark distribution at each sampled time. `t_max` is an
    absolute time limit in native units: no event after it is returned, and the result is the
    prefix of the unlimited draw with the same `rng`.
  - `density_joint(t, ts, *, log=True) -> (B, [Q,] D)`, `density_time(t, ts, *, log=True) -> (B, [Q])`.
  - `cdf_time(t, ts, *, log=True)`, `survival_time(t, ts, *, log=True) -> (B, [Q])`.
  - `prob_mark(ts, *, log=True) -> (B, D)`, `prob_mark_given_time(t, ts, *, log=True) -> (B, [Q,] D)`,
    `density_time_given_mark(t, ts, *, log=True) -> (B, [Q,] D)`.
  - `time_mean(ts) -> (B,)`, `time_quantile(u, ts) -> (B,)`. Both return `inf` when the next
    event may never occur.
  - `conditioned_on(ts)` is a context manager. Inside it, all queries on the same `ts` object
    share one computation of the history, which is one encoder pass for neural models. The
    outputs are identical with or without it. Each public call already does this for its own
    queries.

  Predictions start at `T_obs` when it lies after the last event
  ([Notation → Forecasting](./notation.md#forecasting-from-t_obs)). `token_roles`
  (`model.token_roles`, a `TokenRoles`) is explained under
  [Notation → Token roles](./notation.md#token-roles). `model.has_origin` is
  `model.token_roles.has_origin`.
- **`AutoregressiveTPP`**: the base class for models whose likelihood factorizes over events.
  It provides `likelihood` and `loss` from a per-event hook.
- **`IntensityBasedTPP(D, *, seed=None, terminating=False, time_scale=1.0, token_roles=None, ci_config=None, sampling_config=None)`**:
  models defined by an intensity.
  - `intensity(t, ts) -> (B, [Q,] D)`, with termination masking.
  - `cumulative_intensity(T, ts, T_low=None, ci_config=None) -> (B, D)`: Λ over `[T_low or 0, T]`.
  - `ci_config` / `use_ci(cfg)` and `sampling_config` / `use_sampling(cfg)`: the active
    configuration, and context managers that change it for a block.
  - The grid builders and inverse-Λ helpers are internal and work in the model's internal time
    units. Use the `time_*`, `prob_*`, `density_*` and `intensity` methods above instead, which
    take and return native time.

  Subclasses must implement the hook `_intensities_at_queries(query_times, ts) -> (B, Q, D)`
  ([Extending](./extending.md)). The optional hooks are
  `_closed_form_ci(ts, T_low, T) -> (B, D)` or `_interval_ci(ts, t_lo, t_hi) -> (B, L+1, D)`, `_default_ci_config()`,
  `_event_intensities(ts) -> (B, L)`, `_sequence_intensities(ts) -> (B, L, D)`,
  and `_interval_intensities(query_times, ts)`.
- **`HawkesProcess` / `InhibitiveHawkesProcess`**: `baseline_values(t) -> (Q, D)`, `kernel_values(dt) -> (Q, D, D)`
  and `branching_matrix(t_max=None) -> (D, D)`, in native time units, indexed `[target, source]`
  ([Models](./models.md#hawkes-processes)). **`BaselineTPP`** (Poisson models): `baseline_values(t)`.
  `transform_params()` returns the raw parameters in internal time units.
- **`DensityBasedTPP(D, *, seed=None, terminating=False, time_scale=1.0, token_roles=None, sampling_config=None)`**:
  models defined by an inter-event-time density and a mark distribution, without an
  intensity (`IntensityFreeProcess`). Its hooks are `_log_density_time_given_mark`,
  `_log_survival_time_given_mark`, `_log_prob_mark`, `_event_log_density_sum`, `_draw_next`.
- **`CIConfig(mode='numerical', placement='interval', rule='mc_trapezoidal', n_points=100, chunk_size=None, ...)`**:
  how Λ is computed. `mode` is `closed_form` or `numerical`. Numerical integration is set by
  `placement`, `rule` (`trapezoidal`, `mc`, `mc_trapezoidal`) and `n_points`. With
  `placement='interval'` we integrate per inter-event interval (second order), and with
  `placement='global'` we use one grid over the window. A call argument takes precedence over
  `use_ci`, which takes precedence over the model default. Predictive methods always use a
  deterministic rule.
- **`SamplingConfig(mode='inversion', inversion_method='auto', newton_tol=1e-6, newton_max_iters=50, bracket_width=0.1, grid_density=None, ...)`**:
  how `sample` draws events. The mode is either `inversion` (inverse CDF, with the method
  `auto`, `closed_form`, `newton` or `grid`) or `thinning` (Ogata).


### Model classes

The concrete models, their `model_type` strings and parameters are listed in
[Models](./models.md). Every argument after `D` (or `encoder`) is keyword-only. Every
model accepts `seed`, `terminating`, `time_scale`, `token_roles` and `sampling_config`. Models
in the intensity family also accept `ci_config`. The constructor signatures are listed below.

[`torchpp/tpp/baseline.py`](../torchpp/tpp/baseline.py)

- `PoissonProcess(D=None, *, params=None, seed=None, terminating=False, ...)`
- `LogLinearPoissonProcess(D=None, *, params=None, seed=None, terminating=False, ...)`
- `SplinePoissonProcess(D, *, baseline_num_knots, baseline_delta_t, params=None, seed=None, terminating=False, ...)`
- `PiecewisePoissonProcess(D, *, baseline_num_knots, baseline_delta_t, params=None, seed=None, terminating=False, ...)`

[`torchpp/tpp/hawkes.py`](../torchpp/tpp/hawkes.py)

- `HawkesProcess(baseline, kernel, D, *, link=None, seed=None, terminating=False, ...)` combines
  any baseline module with any kernel module. With `link=None` the process is additive, and Λ is
  closed-form when both modules have a closed form. A link (`"softplus"`, `"relu"`, `"exp"` or a
  callable) makes the sum positive and allows negative kernels, and Λ is then numerical.
  `InhibitiveHawkesProcess(baseline, kernel, D, *, link='softplus', ...)` is the same with a
  link, and the named inhibitive classes take `link=` too (`clamping_fn=` is a deprecated
  alias). The named classes below are fixed pairs. The process uses these module methods:
  `intensities_at_queries(q (B, Q), ts) -> (B, Q, D)`,
  `cumulative_intensity_at(T (B, Q), ts) -> (B, Q, D)` and, for kernels,
  `interval_cumulative_intensity(t_lo, t_hi, ts) -> (B, L+1, D)`.
- `ConstBaselineExpKernelHawkesProcess(D, *, baseline_params=None, kernel_params=None, seed=None, ...)`,
  likewise `LogLinearBaselineExpKernelHawkesProcess` and `InhibitiveConstBaselineExpKernelHawkesProcess`.
- `SplineBaselineExpKernelHawkesProcess(D, *, baseline_num_knots, baseline_delta_t, ...)`, likewise
  `PiecewiseBaselineExpKernelHawkesProcess`, `InhibitiveSplineBaselineExpKernelHawkesProcess`
  and `InhibitiveSplineBaselineMLPKernelHawkesProcess`.
- `ConstBaselineSplineKernelHawkesProcess(D, *, kernel_num_knots, kernel_delta_t, ...)`, likewise
  `ConstBaselinePiecewiseKernelHawkesProcess`.
- `SplineBaselineSplineKernelHawkesProcess(D, *, baseline_num_knots, kernel_num_knots, baseline_delta_t, kernel_delta_t, ...)`,
  likewise `InhibitiveSplineBaselineSplineKernelHawkesProcess`.
- `InhibitiveSplineBaselineMLPSplineKernelHawkesProcess(D, *, baseline_num_knots, baseline_delta_t, kernel_num_knots, kernel_delta_t, ...)`.

[`torchpp/tpp/neural.py`](../torchpp/tpp/neural.py)

- **`NeuralTPP(encoder, head, *, terminating=False, seed=None, time_scale=1.0, token_roles=None, ci_config=None, sampling_config=None)`**
  combines any `SequenceEncoder` with any `IntensityHead`. The `n_in` of the head must equal the
  `n_embd` of the encoder. Λ is closed-form when the head has an `integral`, and otherwise the
  `default_ci_config()` of the head is used. To get reproducible weights, build the encoder and
  the head inside `torchpp.utils.seeding.seeded_init(seed)`.
- The transformer-encoder models take `D` or `config=TransformerConfig(...)`, for example
  `NeuralSplineProcess(D=3, num_bins=5)`. These models are
  `NeuralPoissonProcess`, `NeuralLogLinearProcess`, `THPProcess`, `SAHPProcess`,
  `NeuralMLPProcess(..., n_hidden=128, n_layers=..., time_emb_dim=..., ...)`,
  `NeuralSplineProcess(D=None, *, config=None, num_bins=5, knot_gaps=None, t_max=1.0, ...)`,
  `NeuralPiecewiseConstantProcess(D=None, *, config=None, num_bins=5, knot_gaps=None, t_max=1.0, ...)`.
- `RMTPPProcess(encoder: SequenceEncoder, *, w_init=0.1, ...)` (a `GRUEncoder` in the registry),
  `FullyNNProcess(encoder: SequenceEncoder, *, n_hidden=32, ...)` (a `GRUEncoder` in the registry; `FullyNNHead` gives the monotone cumulative intensity),
  `NHPProcess(encoder: ContTimeLSTMEncoder, *, ...)`, `AttNHPProcess(encoder: AttNHPEncoder, *, ..., quadrature_chunk_size=10)`
  (the default `chunk_size` of its `CIConfig`),
  `IntensityFreeProcess(encoder: SequenceEncoder, *, num_mix_components=8, ...)`,
  `QuantileTPP(encoder: SequenceEncoder, *, num_bins=8, tail_start=0.95, ...)` (spline quantile function; the primitive is `torchpp.modules.nn.rq_quantile`).

## `torchpp.training`: building, training, checkpoints

- **`create_model(model_type, D, *, arch=None, terminating=False, seed=None, load_path=None, dataset_stats=None, token_roles=None, verbose=False)`**
  ([`model_factory.py`](../torchpp/training/model_factory.py)): builds a model from its
  `model_type` and that model's architecture config. The config is a nested dict such as
  `{"kernel": {"num_knots": 8}}` or the dataclass from `build_arch`, and its `ci` / `sampling`
  entries override fields of the model's `CIConfig` / `SamplingConfig`. The initialization is
  data-driven, and the time unit comes from `dataset_stats`. `seed` seeds the initialization
  without touching the global RNG. `load_path` takes a `save_model` checkpoint or a bare `state_dict` that stores
  `time_scale`. The descriptive run name is `model.run_name`, and `model.model_type` and
  `model.arch_config` record how the model was built.
- **`MODEL_REGISTRY`**, **`MODEL_ALIASES`**, **`VALID_MODEL_TYPES`**, `resolve_model_type(name)`
  ([`registry.py`](../torchpp/training/registry.py)): one `ModelSpec` per `model_type`, with
  the class, description, builder, run-name rule, experimental flag and training `family`
  (`classical`, `neural` or `generative`). `hawkes` is an alias of
  `const_exp_hawkes`.
- **`register_model(name, cls=None, *, build=None, description='', run_name=None, experimental=False, aliases=(), family=None)`**:
  adds your own model to the registry and can also be used as a class decorator. The model then
  works with `create_model`, checkpoints and the command line (`model_module=<module>`).
- **`fit(model, train, val=None, config=None, *, device=None, wandb_run=None, profiler=None, checkpoint_path=None, resume=False, checkpoint_freq=0, verbose=False, validate_every_step=False, seed=None) -> FitResult`**
  ([`trainer.py`](../torchpp/training/trainer.py)): AdamW (or, with `training.optimizer="lbfgs"`,
  full-batch L-BFGS for models with a closed-form cumulative intensity) with the configured schedule,
  gradient accumulation and clipping, periodic validation, early stopping, and the best
  validation weights restored at the end. `train`/`val` are `DataLoader`s or lists of
  `MVEventData`. Training runs on the model's device unless `device=` (or `config.device`) says
  otherwise. To train on a GPU, move the model with `model.to("cuda")`. `config` is not
  modified. `verbose=True` prints progress. `validate_every_step=True` keeps the input checks
  on in every training step; by default all data are checked once before training. `seed`
  makes the run reproducible: it seeds the global RNG and the training shuffle and restores the
  global RNG state afterwards. It does not change the initial weights; seed before building the
  model for that.
- **`FitResult(model, best_val_ll, train_ll, val_ll, steps)`**: `best_val_ll` is `None`
  without validation.
- **`default_fit_config(num_steps=1000, learning_rate=0.01, eval_freq=100, batch_size=32, **training) -> FitConfig`**:
  a complete config for Python use.
- **`save_model(path, model, *, model_type=None, D=None, arch=None, seed=None, dataset_type=None, dataset=None) -> Path`**
  (`model_type`, `D` and `arch` default to what `create_model` recorded and are checked against
  the model if given explicitly),
  **`load_model(path, device='cpu', **arch_overrides)`**, **`read_checkpoint(path) -> dict`**
  ([`checkpoint.py`](../torchpp/training/checkpoint.py)): checkpoints store the weights
  with the model class and its constructor arguments, the active `CIConfig` /
  `SamplingConfig`, and, for `create_model` models, the model type and architecture. They also
  store `D`, the terminating and origin flags, `time_scale`, the seed, the dataset and the
  TorchPP version. Any model is rebuilt exactly, however it was constructed. With
  `arch_overrides`, the model is rebuilt through `create_model`.
- Config dataclasses ([`config.py`](../torchpp/training/config.py)): `FitConfig`,
  `StandaloneEvalConfig` and their groups `BatchingConfig`, `TrainingConfig`,
  `EvalConfig`, `WandbConfig`, `SaveConfig`, `DatasetStatsConfig`, `ProfilingConfig`,
  `CompileConfig`. See [Configs](./configs.md).
- Architecture configs ([`arch.py`](../torchpp/training/arch.py)): one dataclass per model type,
  declared on its registry entry (`MODEL_REGISTRY[name].config_cls`). The base classes are
  `ArchConfig`, with the shared fields `seed` and `sampling`, and `IntensityArchConfig`, which
  adds `ci`. The component sections are `BaselineKnotsConfig`, `KernelKnotsConfig`, `MLPKernelConfig`, `MLPSplineKernelConfig`,
  `TransformerEncoderConfig`, `IntensityFreeEncoderConfig`, `CTLSTMEncoderConfig`,
  `AttNHPEncoderConfig`, `BinsHeadConfig`, `SplineHeadConfig`, `MLPHeadConfig`,
  `MixtureHeadConfig`. `build_arch(model_type, values=None)` validates a nested dict. Fields that
  the model does not have raise an error that lists the valid ones.
  `merge_arch(model_type, arch, overrides)` applies overrides.
- Dataset registry ([`data/registry.py`](../torchpp/data/registry.py)):
  `register_dataset(name)` (class decorator), `load_split(dataset_type, cfg, root, split)`,
  `get_data_root()` (`$TORCHPPDATA`, default `~/data/torchpp`).

## `torchpp.data`: datasets

- **`TPPDataset`** ([`base_dataset.py`](../torchpp/data/base_dataset.py)): abstract
  `Dataset` of `MVEventData` with class attributes `terminating`, `default_token_roles`
  and `cfg_keys`. `dataset.token_roles` applies per-run overrides. See
  [Data → Your own dataset](./data.md#your-own-dataset).
- **`BenchmarkDataset(data_dir, split, dataset_name, limit_size=None)`**,
  `load_benchmark_sequences(data_dir, split, limit_size=None) -> list[MVEventData]`,
  `num_event_types_for(dataset_name, data_dir=None) -> int`, `BENCHMARK_NUM_TYPES`
  ([`benchmark_data.py`](../torchpp/data/benchmark_data.py)).
- **Dataset cards** ([`cards.py`](../torchpp/data/cards.py)): `dataset_card(sequences, *, D=None, name=None) -> dict`
  (summary statistics in native time units) and `card_markdown(cards: list[dict]) -> str` (a table).
  `python scripts/data_prep/dataset_cards.py [--root ROOT] [--json PATH]` prints the cards of the
  benchmark train splits. See [Data → Dataset cards](./data.md#dataset-cards).

- **Event tables** ([`io.py`](../torchpp/data/io.py)): `sequences_from_dataframe(df, *, sequence="seq_id",
  time="time", type="type", t_obs=None, types=None, time_offset=None, dtype=torch.float64) -> (list[MVEventData], vocabulary)`,
  `sequences_from_records(rows, ...)` (same arguments, plain dicts), `sequences_to_dataframe(sequences, types=None, ...)`,
  `split_sequences(sequences, fractions=(0.8, 0.1, 0.1), *, seed=0, group_by=None) -> tuple[list[MVEventData], ...]`
  (one part per fraction; empty parts raise),
  `save_sequences(path, sequences)`, `load_sequences(path) -> list[MVEventData]`.
- **`EventTableDataset`** ([`event_table.py`](../torchpp/data/event_table.py)), `dataset_type: event_table`:
  a CSV/Parquet event table split into train/val/test. See [Data → Event tables](./data.md#event-tables).

- **Synthetic processes** ([`synthetic.py`](../torchpp/data/synthetic.py), `torchpp.data.synthetic`):
  simulators with known intensities, independent of the library's samplers. See
  [Data → Synthetic ground-truth processes](./data.md#synthetic-ground-truth-processes).
  - `simulate_omi(name, *, num_events=100000, seed=0) -> OmiSequence`: one of the six univariate
    processes of Omi et al. (2019), with `name` in `OMI_PROCESSES` (`hawkes1`, `hawkes2`,
    `self_correcting`, `nonstationary_poisson`, `stationary_renewal`, `nonstationary_renewal`).
    The result holds the event times, the true log intensity (log density for the renewal
    processes) and the compensator increments of every event.
  - `omi_sequences(name, *, num_events=100000, seed=0) -> dict[str, MVEventData]`: the train,
    validation and test data of one process as single-type sequences (keys `train`, `val`,
    `val_with_prefix`, `test_with_prefix`).
  - `score_contiguous_split(model, full_seq, start_index, *, end_index=None) -> float`: the mean
    negative log-likelihood per event of `full_seq.events[start_index:end_index]` given all
    earlier events.
  - `simulate_mv_hawkes(*, num_sequences=200, T=200.0, G=None, mu=None, beta=1.0, seed=0) -> MVHawkesData`:
    exponential-kernel Hawkes sequences with a known branching matrix `G` (`[target, source]`).
  - `hawkes_recovery_metrics(G_hat, G, *, threshold=0.05) -> dict[str, float]`: `rel_frob`,
    `abs_spectral`, `precision` and `recall` of an estimated branching matrix.

## `torchpp.utils`: data containers, batching, evaluation

[`event_data.py`](../torchpp/utils/event_data.py)

- **`MVEventData(time_points, event_types, covariates=None, sort=False, T_obs=None)`**: one
  sequence. Times must be non-decreasing (or pass `sort=True`). Types are non-negative
  integers. Lists and NumPy arrays are converted.
- **`BatchedMVEventData(time_points=None, event_types=None, covariates=None, mv_events=None, sort=False, T_obs=None)`**:
  a right-padded batch. `BatchedMVEventData.from_sequences(sequences)` builds one and
  `batch.to_sequences()` splits it again. `last_event_time` is the last real event per
  sequence, and `T_obs` is the end of observation (never earlier). See [Data](./data.md) for the
  padding convention.
- **`TokenRoles(has_origin=False, context_types=(), ignored_types=())`**: how time 0 and each
  event type are treated. The object is shared by datasets (`default_token_roles`,
  `dataset.token_roles`), models (`token_roles=`, `model.token_roles`) and
  `evaluate_tpp(roles=)`. `replace(**changes)` returns a modified copy, and `predictable_mask(D)`
  returns the `(D,)` mask of non-context types. See
  [Notation → Token roles](./notation.md#token-roles).
- **`DatasetStats`**: training-set statistics used for initialization.

[`batching.py`](../torchpp/utils/batching.py)

- **`BucketBatchSampler(data_source, batch_size, shuffle=True, drop_last=False, num_buckets=10, dynamic_batch_size=False, target_total_events=None, seed=None)`**:
  groups sequences of similar length and draws a new order every epoch.
- **`collate_batch_with_truncation(mv_l, max_length=None, truncation_strategy='right', seed=None) -> BatchedMVEventData`**:
  `truncation_strategy` is `right` (keep the earliest events), `left` (keep the latest) or
  `random`. `TruncationStrategy` holds the three functions.
- `analyze_length_distribution(sequences) -> dict`, `print_length_analysis(sequences)`.

[`evaluation.py`](../torchpp/evaluation/next_event.py)

- **`evaluate_tpp(model, sequences, *, num_event_types=None, device='cpu', roles=None, eval_batch_size=None, compute_marginals=True, integrate_marginal_via_grid=True, grid_points_per_unit_time=None, verbose=False, method='auto') -> dict`**:
  the full-sequence log-likelihood per scored event (`ll_per_event`) and the next-event
  metrics over a dataset or a list of `MVEventData`, in native units. See
  [Metrics](./metrics.md) for the definitions. `method="single_pass"` scores every target from
  one run over each sequence, and `"per_prefix"` re-runs the model on the history of each
  target. `"auto"` picks the single pass where it is faster. Both give the same numbers (see
  [Metrics → How targets are scored](./metrics.md#how-targets-are-scored)). Arguments after
  `sequences` are keywords; positional use emits a `FutureWarning`. `num_event_types` is
  deprecated and ignored (`FutureWarning`). The function accepts `torch.compile`d models.
- **`gof_time_rescaling(model, sequences, *, max_events=None, seed=0, per_type=True, num_levels=50, roles=None, batch_size=None, device=None) -> dict`**
  and **`mark_calibration(model, sequences, *, max_events=None, seed=0, num_bins=15, marginal=True, roles=None, batch_size=None, device=None) -> dict`**
  ([`goodness_of_fit.py`](../torchpp/evaluation/goodness_of_fit.py), also exported from `torchpp`):
  calibration of the predicted next-event time and type on the targets that `evaluate_tpp`
  scores, in native units. `max_events` scores a random subset drawn with `seed`. The returned
  keys (`ks_D`, `ks_pvalue`, `pce`, `top_label_ece`, `classwise_ece`, `mrr`, ...) are defined in
  [Metrics → Goodness of fit and calibration](./metrics.md#goodness-of-fit-and-calibration).
- **`ll_decomposition(model, sequences, *, gap_thresholds=(0.0, 1e-3), mean_gap=None, return_per_event=False, batch_size=None, device=None) -> dict`**
  and **`dataset_tie_report(sequences, *, gap_thresholds=(0.0, 1e-3)) -> dict`**
  ([`ll_decomposition.py`](../torchpp/evaluation/ll_decomposition.py), also exported from `torchpp`):
  per-event log-likelihood contributions grouped by the gap to the previous event (ties and
  near-zero gaps), and the data-only tie statistics. Keys in
  [Metrics → Ties and where the log-likelihood comes from](./metrics.md#ties-and-where-the-log-likelihood-comes-from).
- **`forecast_samples(model, sequences, *, horizon, num_samples=50, min_context=1, seed=0, cut='uniform_time', max_events=1000, sampling_config=None, max_sequences=None) -> list[ForecastRecord]`**
  and **`forecast_metrics(model, sequences, *, horizon, num_samples=50, seed=0, min_context=1, cut='uniform_time', max_events=1000, sampling_config=None, max_sequences=None, auroc_score='prob', min_positives=1) -> dict`**
  ([`forecast.py`](../torchpp/evaluation/forecast.py), also exported from `torchpp`): draw `num_samples`
  continuations of each sequence over `(t_cut, t_cut + horizon]` with `model.sample(t_max=...)`,
  and score them against the observed window (fair CRPS of the per-type counts and of the
  first-occurrence times, AUROC of the occurrence of each type). `horizon` is in native units.
  A `ForecastRecord` holds the truth and the samples of one window. See
  [Metrics → Long-horizon forecasting](./metrics.md#long-horizon-forecasting).
- `evaluate_at_time(model, T, ts, ignored_types=None, compute_marginals=True, integrate_marginal_via_grid=True, grid_points_per_unit_time=None) -> dict`:
  the predictive quantities of an intensity model at time `T`.
- `format_metrics(metrics, prefix='') -> str`.

[`validation.py`](../torchpp/utils/validation.py)

- **`set_validation(enabled)`**, **`validation(enabled)`** (context manager),
  **`is_validating()`**: switch the input value checks (event type < D, t ≥ `T_obs`,
  `0 ≤ T_low ≤ T`) on or off for the current thread or task. On by default; shape and type
  checks always run. `fit()` checks all data once and trains without them.

[`math.py`](../torchpp/utils/math.py)

- `LinearSpline`, `PiecewiseConstant`: spline evaluation and closed-form integrals.
- `inverse_softplus(x)`, `loglinear_cumulative_intensity(mu, slope, T)`, `right_limit(t, event_dtype)`.
- `numerical_integration(func, t_start, t_end, ts, method='trapezoidal', num_points=100, ...)`,
  `trapezoidal_integration(...)`, `monte_carlo_trapezoidal_integration(...)`, `monte_carlo_integration(...)`.
- `IntensityGrid` (`build`, `build_until`, `extend`, `total_ci`, `ci_at_t`, `intensity_at_t`):
  intensities on a time grid with trapezoidal prefix sums (defined in `torchpp/utils/intensity_grid.py`,
  re-exported from `torchpp.utils.math`).
- `invert_CI(...)`, `bracket_monotone(...)`, `invert_monotone_newton(...)`: bracketed
  Newton inversion of the cumulative intensity.
- `baseline_spline_knot_locs(T, K, schedule='uniform', power=2.0)`,
  `interaction_spline_knot_gaps(T, K, schedule='geometric', power=2.0)`.

## `torchpp.modules`: building blocks

[`intensity.py`](../torchpp/modules/intensity.py): baseline and kernel modules for
composite Hawkes models.

- `BaselineIntensityModule(D)` (abstract): `ConstantBaselineModule`, `LogLinearBaselineModule`,
  `SplineBaselineModule(D, num_knots, delta_t, ...)`, `PiecewiseConstantBaselineModule(D, num_knots, delta_t, ...)`.
- `KernelIntensityModule(D)` (abstract): `ExpKernelModule`,
  `SplineKernelModule(D, num_knots, delta_t, ...)`, `PiecewiseConstantKernelModule(D, num_knots, delta_t, ...)`,
  `MLPKernelModule(D, emb_dim=32, time_embd_dim=32, n_hidden=64, n_mlp_layers=2, seed=None)`,
  `MLPSplineKernelModule(D, num_knots, delta_t, emb_dim=32, n_hidden=64, n_mlp_layers=2, seed=None, ...)`.

[`nn/`](../torchpp/modules/nn/): history encoders.

- `SequenceEncoder(n_embd, num_event_types)` (abstract).
- `TransformerConfig(num_event_types, n_layer=4, n_head=4, n_embd=64, dropout=0.1, token_dropout=0.0, bias=False, add_bos=False)`,
  `Transformer(config, add_bos=False)`, `TransformerEncoder(config, has_origin=False)`.
- `GRUEncoder(num_event_types, n_embd=32, num_layers=2, dropout=0.0, eps=1e-8, has_origin=False)`.
- `ContTimeLSTMEncoder(num_event_types, hidden_dim=32, bias=True, has_origin=False, bos_event=True)` (NHP).
- `AttNHPEncoder(num_event_types, d_model=16, d_time=16, n_layers=2, n_head=2, dropout=0.0, use_norm=False, has_origin=False)`.
- **`IntensityHead(n_in, num_event_types)`** ([`heads.py`](../torchpp/modules/nn/heads.py)):
  base class of the heads. A head defines `forward(h)` (encoder state → parameters),
  `intensity(params, tau) -> (..., D)`, and, with `closed_form = True`,
  `integral(params, t_lo, t_hi) -> (..., D)`; otherwise `default_ci_config()` returns its
  numerical `CIConfig`. Optional: `has_regularization` / `regularization(full_params)`. Both
  methods must be finite at `params = 0`. `ScaledSoftplus(num_marks, threshold=20.0)` is the
  per-type scaled softplus used by THP, SAHP, NHP and AttNHP.
- Intensity heads for `NeuralTPP(encoder, head)`: `PoissonHead`,
  `LogLinearHead`, `FullyNNHead(n_in, num_event_types, n_hidden=32)`, `RMTPPHead(n_in, num_event_types, w_init=0.1)`, `SharedSlopeHead(n_in, num_event_types, w_init=0.1)` (per-type rates with one shared slope), `SplineHead`, `PiecewiseConstantHead`,
  `MLPHead`, `THPHead`, `SAHPHead`, `CTLSTMHead`.

## `torchpp.benchmark`: head-to-head comparisons

[`benchmark.py`](../torchpp/benchmark.py); see [Benchmark](./benchmark.md).

- **`run_benchmark(models, datasets, seeds=(0,), *, training=None, eval=None, dataset_cfg=None, out_dir=None, device=None, resume=True, verbose=True) -> BenchmarkResult`**:
  fits and evaluates every model × dataset × seed under one protocol. `models` is a list of
  model types or `{name: {"model_type", "arch", "training"}}`; `datasets` a list of benchmark
  names, `{name: {"dataset_type", **cfg}}` or `{name: loader}` with `loader() -> (train, val, test, D)`.
  Writes `runs.jsonl`, `summary.csv`, `summary.md` and `per_sequence/<run_id>.json` to `out_dir`; finished runs are skipped
  on resume (keyed by the config, the TorchPP version and the code commit).
- **`BenchmarkResult(runs, summary, markdown, out_dir)`**, `summarize(runs)`,
  `summary_markdown(summary, models=None, datasets=None, metrics=...)` (names fix the order).
- **`paired_comparison(out_dir, *, model_a, model_b, dataset, num_bootstrap=2000, seed=0) -> dict`**:
  compares two models of a finished benchmark on the same test sequences. It returns
  `mean_diff` (`a - b` in `ll_per_event`), `ci95` (bootstrap over sequences), `frac_a_better`,
  `n_sequences`, `n_events`, `n_seeds_a`, `n_seeds_b`, `eval_protocol` and `seed_diffs`. See
  [Benchmarks → Comparing models fairly](./benchmark.md#comparing-models-fairly). Every run
  record carries `eval_protocol`, an id of everything that determines the test numbers apart from
  the model.
- Command line: `python -m torchpp.benchmark -c <config.yaml> [--out DIR] [--no-resume] [--device cuda]`.

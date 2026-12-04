# Changelog

## 0.2.0 (2026-12-03)

**Added**

- `torchpp.evaluation`: the evaluation code (`next_event`, `single_pass`, `goodness_of_fit`,
  `ll_decomposition`, `forecast`, `graph_recovery`, `contiguous_split`, `stats`, and
  `protocols.{horizon,unmarked,fixed_count}`) as its own package above the models.
  `torchpp.utils` keeps the foundation modules. `torchpp.utils.evaluation` (the released path) is an
  alias of `torchpp.evaluation.next_event`. Every public evaluation function and
  class listed on the API pages is importable from `torchpp`.
- `torchpp.data.registry` holds the dataset registry (`torchpp.training.dataset_registry` is an
  alias), so importing `torchpp.data` no longer imports the trainer. Every subpackage can be
  imported first; a test pins the allowed import directions.
- Building blocks shared across models: `torchpp.modules.time_encoding` (sinusoidal and
  Nyquist time encodings), `torchpp.modules.point_sets` (the point-set primitives of AddThin,
  also used by Point Set Diffusion) and one linear scan for S2P2 and Mamba.
  `torchpp.training.registry.build_encoder` builds any encoder from its config.
- Capabilities come from the components: heads and intensity modules declare whether they are
  smooth in time and whether their parameters are left-limit states, so a hand-built
  `NeuralTPP(encoder, head)` or `HawkesProcess(baseline, kernel)` behaves like the registered
  model with the same parts (`score_matching` refuses piecewise-constant and piecewise-linear
  parts; a CT-LSTM, ODE or S2P2 head gets the left-state interval hook). `BaselineTPP(baseline=...)` builds a Poisson
  process from any baseline module. `MambaHawkesProcess` and `LocalTHPProcess` are exported.
- Training objectives are an extension point: the decorator
  `torchpp.tpp.register_objective(name, *, deterministic=True, prepare=None, check_batching=None,
  validate=None, overwrite=False)` adds an objective for intensity-based models without changing
  the trainer (the options declare whether it is deterministic, its batching requirements, option
  validation and a one-off `prepare` step). `KernelIntensityModule.total_mass()` gives the
  integrated kernel matrix used by `branching_matrix`.
- `torchpp.experiment`: the run pipeline behind `train.py` and `evaluate.py` (`run_fit`,
  `load_run_data`, `make_run_loaders`, `build_run_model`, `evaluate_split`), usable from Python.
  `ModelSpec.family` and `register_model(..., family=)` record the model family used by the
  benchmark.
- Config choices (`optimizer`, `scheduler_type`, `truncation_strategy`) are checked when a
  config is loaded and when `fit` starts.
- Linear-cost history encoders in `torchpp.modules.nn.backbones`: `MambaBackbone` (selective
  state-space layers in pure PyTorch with a chunked, checkpointed parallel scan) and
  `LocalAttentionBackbone` (blocked sliding-window attention, memory O(L·w)), each causal or
  bidirectional on `(B, L, d)` with a padding mask. `mamba_hawkes` (Mamba Hawkes Process,
  Dai et al.) with a learned floor on the step size so that tied events enter the state
  (`delta_floor="none"` gives the paper's model), and `local_thp` (THP intensity on a
  sliding-window encoder). `point_set_diffusion` takes `arch.backbone`
  (`transformer` default, `mamba`, `local_attention`).
- Sparse multivariate Hawkes: `HawkesProcess.set_structure_penalty(kind, lam, ...)` adds an
  `l1`, `group` (per source or per target) or `nuclear` penalty on the excitation matrix per
  scored event (AdamW and L-BFGS; saved in checkpoints; `arch.structure_penalty` for
  `const_exp_hawkes` and `lowrank_exp_hawkes`).
  `torchpp.evaluation.graph_recovery.graph_recovery_metrics` scores an estimated interaction
  matrix (AUROC, AUPRC, best and thresholded F1, support Hamming distance, relative
  Frobenius error).
- Training objectives for intensity-based models: `model.set_objective(...)` or
  `training.objective`. `nce` is the noise-contrastive estimator of Mei, Wan & Eisner (2020)
  with a homogeneous Poisson noise process; `score_matching` is the weighted autoregressive
  score matching of Cao et al. (2024). Neither evaluates the cumulative intensity. The
  default `mle` is unchanged; validation, early stopping and the reported train LL stay
  log-likelihoods.
- Laplace posterior for parametric models: `torchpp.utils.laplace.laplace_posterior(model,
  dataset)` gives a Gaussian over the unconstrained parameters from the Hessian of the summed
  negative log-likelihood (float64, batched and chunked), delta-method standard errors,
  parameter draws, bands for any function of the model, a stationarity check, and the
  Laplace evidence under a Gaussian prior.
- Quantile TPP (`quantile_tpp`, Ben Taieb 2022): the inter-event-time quantile function is a
  monotone rational-quadratic spline with an exponential tail, with closed-form CDF, density,
  quantiles and sampling, and an independent mark head. Trains by likelihood or by the
  closed-form CRPS (`objective="crps"`). Density-based models take `set_objective` like
  intensity-based ones.
- `fit_hawkes_em` also fits `const_piecewise_hawkes` and `const_spline_hawkes` by EM. The M-step is
  closed form (expected child count per kernel basis function over its exposure, window end respected);
  the log-likelihood is non-decreasing. The exponential-kernel path is unchanged.
- Single-pass evaluation: `evaluate_tpp(..., method="auto" | "single_pass" | "per_prefix")`.
  Single pass scores every target from one run over each sequence instead of one run per
  prefix (same numbers; 5–180× faster on long sequences); `auto` uses it where it is faster.
  With grid metrics (the default), neural models with a causal encoder encode each sequence
  once and reuse it for every target (2–5× faster default `evaluate_tpp` for neural models).
- Composable neural TPPs: `NeuralTPP(encoder, head)` with any `SequenceEncoder` and any
  `IntensityHead` (`PoissonHead`, `LogLinearHead`, `SplineHead`, `PiecewiseConstantHead`,
  `MLPHead`, `THPHead`, `SAHPHead`, `CTLSTMHead`, `RMTPPHead`, `SharedSlopeHead`). A new head is
  a small module with `forward`, `intensity` and, optionally, a closed-form `integral`. A head
  whose zero parameters give zero intensity sets `zero_params_have_intensity = False`; such a
  head with `has_origin=True` then needs an encoder with an origin column (`ValueError`).
- RMTPP (`rmtpp`, `RMTPPProcess`) as in Du et al. (2016): ground intensity times a type softmax.
- Composable Hawkes processes: `HawkesProcess(baseline, kernel, D, *, link=None)` with any
  baseline and kernel module; `link` (`"softplus"`, `"relu"`, `"exp"` or a callable) allows
  inhibition. Modules evaluate many query times and intervals at once
  (`intensities_at_queries`, `cumulative_intensity_at`, `interval_cumulative_intensity`); the
  exponential kernel's per-interval cumulative intensity costs O(L·D²).
- `model.conditioned_on(ts)`: several queries on the same history share one computation (one
  encoder pass for neural models); every public call does this for its own queries.
- Input checks on a switch: `torchpp.set_validation(False)`, `with torchpp.validation(False):`,
  `torchpp.is_validating()`. `fit()` checks all training and validation data once and then
  trains without per-step checks (`validate_every_step=True` keeps them).
- Benchmark runner: `torchpp.benchmark.run_benchmark(models, datasets, seeds, ...)` and
  `python -m torchpp.benchmark -c <config>`; one protocol, resumable, mean ± sd tables.
- Event tables: `sequences_from_dataframe` / `sequences_from_records` / `sequences_to_dataframe`,
  `split_sequences` (optionally grouped by subject), `save_sequences` / `load_sequences` (plain
  tensors), and the `event_table` dataset for CSV/Parquet files in `train.py`. Sequences built
  from a table keep their id as `seq.seq_id`.
- `fit(..., seed=...)` makes training reproducible: it seeds the global RNG and the shuffle
  generator and restores the global RNG state afterwards.
- `default_fit_config`, `register_dataset` and `format_metrics` are importable from `torchpp`, and
  the package ships `py.typed`.
- Checkpoints record `batching.max_sequence_length` and `truncation_strategy`; `evaluate.py` warns
  when the model was trained with truncation.
- `train.py` and `evaluate.py` record `n_test_sequences`, `test_split_size` and `test_subsampled`
  in their result files and print a note when the test split is subsampled.
- FullyNN (`fullynn`, `FullyNNProcess`, `FullyNNHead`) after Omi, Ueda and Aihara (2019), with
  a one-hidden-layer monotone network per type: a GRU encoder with a monotone neural cumulative
  intensity per type. The integral is closed form and the intensity is its analytic derivative.
- Goodness of fit and calibration: `gof_time_rescaling` (time-rescaling residuals with a
  Kolmogorov-Smirnov test and a probability calibration error) and `mark_calibration` (expected
  calibration error, accuracy, mean reciprocal rank and macro F1 of the predicted type), both
  importable from `torchpp`. See `docs/metrics.md`.
- Synthetic ground-truth processes in `torchpp.data.synthetic`: six of the seven univariate
  processes of Omi et al. (2019), without the stationary Poisson process (`simulate_omi`,
  `omi_sequences`, `score_contiguous_split`), and multivariate Hawkes processes with a known
  branching matrix (`simulate_mv_hawkes`, `hawkes_recovery_metrics`). The simulators share no code
  with the library's samplers, so they serve as independent oracles. See `docs/data.md`.
- Benchmark comparability: every run record carries `eval_protocol`, an id of everything that
  determines the test numbers apart from the model; the runner writes per-sequence test
  log-likelihoods to `per_sequence/<run_id>.json`; `torchpp.benchmark.paired_comparison(out_dir,
  model_a=..., model_b=..., dataset=...)` returns the mean difference with a bootstrap interval
  over sequences. See `docs/benchmark.md`.
- Dataset cards: `torchpp.data.dataset_card(sequences, *, D=None, name=None)` returns summary
  statistics of a list of sequences (length quantiles, inter-event gaps, ties, type mix,
  censoring) and `card_markdown(cards)` renders them as a table;
  `scripts/data_prep/dataset_cards.py` prints the cards of the benchmark splits. See `docs/data.md`.
- Linear-time exponential kernel for long sequences: `ExpKernelModule` evaluates event and query
  intensities with a chunked scan in O(N·D²) instead of the pairwise O(N²) form. Results agree
  with the pairwise path to float rounding. The scan is used for sequences of at least 2048 events
  with D² below the sequence length; shorter sequences (the longest benchmark sequence has 244)
  use the pairwise path unchanged.
- `training.optimizer: lbfgs` (preset `training/lbfgs`): full-batch L-BFGS with a strong-Wolfe
  line search for models with a closed-form cumulative intensity; `training.lbfgs_max_iter` and
  `training.lbfgs_history_size` set the inner iterations and the memory.
- `model.sample(..., t_max=)` stops sampling at an absolute time limit in native units, so the
  result is the prefix of the unlimited draw with the same `rng`; `t_max=None` is unchanged.
- Long-horizon forecasting: `forecast_samples` draws continuations of each sequence from a cut
  time and `forecast_metrics` scores them against the observed window (fair CRPS of the counts
  and of the first-occurrence times, AUROC of the occurrence of each type). See `docs/metrics.md`.
- Covariate-aware models `cov_poisson` (`CovariatePoissonProcess`) and `cov_const_exp_hawkes`
  (`CovConstBaselineExpKernelHawkesProcess`): a Cox-type baseline `mu_d(t | x) = mu_d(t) exp(x .
  beta_d)` for static covariates, configured through `arch.covariates`.
  `torchpp.modules.covariates` holds `CovariateField`, `CovariateEncoder` (standardisation,
  reference or one-hot coding of categorical covariates, `missing="error" | "zero"`) and
  `CovariateBaseline`, which wraps any baseline module. `DatasetStats` gains `covariate_mean` and
  `covariate_std`; dataset-stats caches are recomputed once.
- ODE-TPP (`odetpp`, experimental): a latent state flows under a learned autonomous ODE between
  events (fixed-step RK4, `arch.encoder.max_step` and `max_steps`) and is updated by a GRU cell at
  events; the intensity is a softplus readout of the state. `ODEEncoder`, `ODEHead`,
  `ODETPPProcess` and `torchpp.utils.math.rk4_evolve`.
- `torchpp.utils.event_data.single_batch(ts)`: the batch of one sequence, with its covariates.
- Experimental `cov_rmtpp` and `cov_intensity_free`: RMTPP and IntensityFree on a GRU whose
  initial hidden state is `tanh(W z + b)` of the encoded static covariates (`arch.covariates`).
  `GRUEncoder` takes an optional `covariates`; with `has_origin` the origin column is the initial
  state. The projection starts at zero, so a fresh model equals `rmtpp` / `intensity_free`;
  encoders without covariates are unchanged.
- MEDS datasets: `read_meds(root, split=, codes=, min_code_count=, top_k_codes=, vocabulary=,
  time_unit=, static_codes=)` reads Medical Event Data Standard parquet shards with pyarrow into
  one `MVEventData` per subject, and `dataset_type: meds` serves train / tuning / held-out as
  train / val / test. The code vocabulary comes from the train subjects only; static rows become
  covariates; `T_obs` is the subject's last raw timed event. See `docs/data.md` and
  `configs/data/meds_example.yaml`.
- `fit_hawkes_em` (also `torchpp.training.fit_hawkes_em`): branching-structure EM for
  `const_exp_hawkes` in native time units, optionally fitting the decay rates, with the
  log-likelihood per iteration. Its fixed point is a stationary point of the library's likelihood.
- Experimental generative baselines for unmarked sequences on a window `[0, T]`: `add_thin`
  (Add-Thin), `eventflow` (EventFlow) and `edit_tpp` (EdiTPP), following the authors' public code
  (MIT; `THIRD_PARTY_NOTICES.md`). They form the `GenerativeTPP` family: they train through `loss`
  and sample with `sample`, while `likelihood`, `intensity` and the density, probability and time
  methods raise `NotImplementedError`. `evaluate_tpp`, L-BFGS and the benchmark runner refuse
  them; `forecast_samples` accepts them when they condition on a history. `numba` (optional)
  speeds up EdiTPP.
- `UnmarkedDataset` (`dataset_type: unmarked`, `configs/data/unmarked_*.yaml`) for the 13 unmarked
  benchmarks used by those papers, `scripts/data_prep/prepare_unmarked_benchmarks.py` (downloads
  only when run; terms are the original publishers'), the papers' metrics in
  `torchpp.evaluation.protocols.unmarked` (needs scipy: extra `protocols`), `configs/training/generative.yaml` and
  `DatasetStats.max_events_per_sequence`.
- `torchpp.plot` (needs matplotlib): `plot_events`, `plot_intensity`, `plot_forecast`,
  `plot_kernels`, `plot_branching_matrix`, `plot_qq` and `plot_reliability`, with one
  colour-blind-safe palette for the event types; the axis label says "time" unless `time_unit` is
  given. `mark_calibration(..., return_bins=True)` also returns the reliability bins. The
  gallery is in `docs/assets/gallery/` (`scripts/make_gallery.py`). See `docs/plotting.md`.
- `torchpp.datasets`: a catalogue of the named datasets (EasyTPP, unmarked and synthetic) with
  source, citation, terms and download command, and one-call loading
  (`datasets.load("taxi", "train")`, `list_datasets`, `info`, `card`). Nothing is downloaded
  unless `download=True`. See `docs/datasets.md`.
- Documentation site built from `docs/` with MkDocs (`mkdocs.yml`; the API reference is
  generated from the docstrings, the notebooks are included unexecuted).
- Benchmark tuning: `tune(model, dataset, space=..., num_trials=...)` and `run_benchmark(...,
  tune={...})` run a seeded, resumable random search scored on the validation split only, with
  `default_space(model_type)`; tuned runs are marked `tuned` in the records and `(tuned)` in the
  summaries, and the evaluation protocol id is unchanged.
- Ties diagnostic: `ll_decomposition(model, sequences, *, gap_thresholds=(0.0, 1e-3))` splits the
  log-likelihood of an intensity- or density-based model into per-event contributions (time part
  and mark part) and reports how much of it, and of `ll_per_event`, comes from tied events (gap 0)
  and from gaps below a multiple of the dataset's mean gap; `dataset_tie_report(sequences)` gives
  the data-only tie statistics. Both are exported from `torchpp`; see Metrics → Ties and where the
  log-likelihood comes from.
- `lowrank_exp_hawkes` (`LowRankExpKernelHawkesProcess`, experimental) and
  `LowRankExpKernelModule`: Hawkes process for large vocabularies with a non-negative low-rank
  branching matrix `alpha = U V^T` (`arch.kernel.rank`) and one shared decay rate. Memory is `O(D
  r)`, the event intensities cost `O(N r)` per sequence, and no `D x D` tensor is built.
  `branching_factors()` returns `(U, V)`; `branching_matrix()` materialises `UV^T` only up to
  `max_dense_types` types. With `rank = D` it equals `const_exp_hawkes` to 1e-10.
- Model cards: `docs/model_cards.md` tabulates family, likelihood, cumulative intensity, sampling
  mode, termination and origin support, covariates and parameter count of every registered
  `model_type`. It is read from constructed models by `torchpp.training.model_cards` and
  regenerated with `python scripts/model_cards.py --write`.
- `point_set_diffusion` (`PointSetDiffusion`, experimental): Point Set Diffusion for unmarked
  sequences on `[0, T]` (Lüdke et al., ICLR 2025), implemented from the paper (the authors' code was
  compared against, not copied; it has no licence) and not checked against published numbers.
  Thinning plus Poisson-noise diffusion with a Transformer set encoder; unconditional training,
  forecasting by conditional sampling with the paper's mask (Algorithm 1) over the window
  `[start, T]`.
  `configs/model/point_set_diffusion.yaml`; the choices the paper leaves open are listed in the
  module docstring.
- `ufm_tpp` (`UFMTPP`, experimental): UFM-TPP (Shou, arXiv:2508.04843, 2025), a marked
  flow-matching model that forecasts a fixed number of future events (`forecast_n`;
  `ufm_forecast_samples` adapts it to `forecast_samples` as a labelled protocol mismatch).
  Implemented from the paper alone, not checked against its numbers. `GenerativeTPP._draw_events`
  may also return event types, which `sample()` sorts with the times and writes out with one-hot
  mark probabilities; unmarked generative models are unchanged.
  `torchpp.evaluation.protocols.fixed_count` holds the paper's RMSE_x, sMAPE and RMSE_y for
  reproduction only.
- `s2p2` (`S2P2Process`, `S2P2Encoder`, `S2P2Head`, experimental): the state-space point process
  of Chang et al. (NeurIPS 2025), a stack of latent linear Hawkes layers with a complex diagonal
  state that decays in closed form between events (optionally with input-dependent decay rates).
  Adapted from EasyTPP (`THIRD_PARTY_NOTICES.md`); the cumulative intensity is numerical.
- Long-horizon set metrics of the HoTPP benchmark in `torchpp.evaluation.protocols.horizon`: T-mAP and
  OTD (OTD only to reproduce HoTPP/CDiff-style tables), the HoTPP window protocol
  (`horizon_windows`, `evaluate_forecaster`). NumPy only; SciPy is used for the assignment when
  installed.
- `torchpp.forecast_baselines`: `MostPopular`, `HistoryDensity` and `LastK` of HoTPP. Not point
  processes (no likelihood or intensity, outside the model registry).
- `anhn` (`ANHNProcess`, `ANHNEncoder`, `ANHNHead`, experimental): the attentive neural Hawkes
  network of Xue et al. (IJCNN 2021), an LSTM encoder and an intensity of attention-weighted
  pairwise Hawkes terms. Adapted from EasyTPP (`THIRD_PARTY_NOTICES.md`) and checked numerically
  against it; the elapsed times follow the paper (t - t_j), because EasyTPP's are not causal. The
  cumulative intensity is numerical and the cost is quadratic in the sequence length.
- Trainable HoTPP forecasters `torchpp.forecasters.NextK` and `DeTPP` (GRU backbone, K-event
  heads, Hungarian-matched detection loss with calibrated presence thresholds, following HoTPP),
  `fit_forecaster`, usable with `evaluate_forecaster`.
- Trainable HoTPP forecasters `torchpp.forecasters.Hypro` (HYPRO: candidates from a fitted TorchPP
  process rescored by a contrastively trained energy model) and `Diffusion` (denoising diffusion
  over next-K event embeddings), usable with `fit_forecaster` and `evaluate_forecaster`.
- Docs: `TORCHPP_DOCS_EXECUTE=true mkdocs build` executes the example notebooks on CPU so the site
  shows their outputs; the default build does not execute them and the committed notebooks stay
  output-free. `scripts/check_notebooks.py` runs every notebook headless and prints a status and
  runtime table.

**Changed** (may need changes in your code)

- `torchpp.tpp.base_tpp` keeps `CIConfig`, `SamplingConfig`, `Sample` and the base classes;
  the family implementations live in private modules (`_intensity_family`, `_density_family`,
  `_generative_family` and the cumulative-intensity, grid, sampling and contract modules) and
  are re-exported from `base_tpp`. Both autoregressive families share one `sample()`, one
  objective switch and one rollout loop. Density models declare objectives through
  `_objective_table()`; the private `_validate_objective` / `_objective_loss` hooks are gone.
- A `NeuralTPP` subclass over a head whose parameters are left-limit states (CT-LSTM, ODE,
  S2P2) uses the left-state interval hook, as `NeuralTPP` and the registered models do.
- Training notices (skipped steps with non-finite gradients, non-finite validation terms,
  failed checkpoint writes, an existing output directory) are `warnings` instead of printed
  lines. Resuming an L-BFGS run warns on an objective mismatch, as AdamW does. An invalid
  `truncation_strategy` is an error even when no sequence is truncated.
- `graph_recovery.auroc` and `auprc` take `(labels, scores)`, the order of
  `forecast.auroc`; both use one implementation, which raises on NaN scores.
- `prepare_batch`, `clear_batch`, `fix_context` and `prime_for_likelihood` are removed; use
  `model.conditioned_on(ts)`. Caching is keyed by the batch object, the grad mode, the training
  flag and parameter/tensor versions, never by tensor content.
- Heads moved from `torchpp.modules.nn.transformer` to `torchpp.modules.nn.heads` and follow the
  `IntensityHead` protocol: `forward(h) -> params`, `intensity(params, tau)`, optional
  `integral(params, t_lo, t_hi)`. `MLPIntensityHead` is now `MLPHead`.
- Moved: `IntensityGrid` to `torchpp.utils.intensity_grid` (still importable from
  `torchpp.utils.math`), and `ScaledSoftplus` from `torchpp.modules.nn.transformer` to
  `torchpp.modules.nn.heads`. Head constructors take explicit sizes instead of
  `config` (`SplineHead(num_spline_bins=)` is `num_bins=`). `Inhibitive*ArchConfig(clamping_fn=...)`
  is gone (`arch.clamping_fn` in a config still works). `torchpp.tpp.base_tpp`,
  `torchpp.tpp.neural` and `torchpp.tpp.baseline` no longer re-export data containers and math
  helpers: import them from `torchpp`, `torchpp.utils` or `torchpp.modules.nn`.
- Removed: `resolve_clamping_fn` and `VALID_CLAMPING_FNS` (use `resolve_link` / `link=`),
  `NeuralSplineProcess.spline_smoothness_penalty` (now `SplineHead(smoothness_reg=...)`, applied
  through the model's regularization).
- `InhibitiveHawkesProcess` is a subclass of `HawkesProcess`: `isinstance(m, HawkesProcess)` is
  now true for inhibitive models too; use `m.is_additive` to tell them apart.
- An additive `HawkesProcess` (`link=None`) refuses an unconstrained baseline or kernel module
  (it could give negative intensities); pass a `link`.
- `TransformerParametrizedTPP` is removed, and `NeuralParametrizedTPP` and `NeuralEncoderMixin`
  are private. Write a custom neural model as an `IntensityHead` for `NeuralTPP`.
- Public methods are defined only on the family bases; a model implements hooks (defining a
  public method raises a `TypeError` naming the hook). Model-specific overrides became hooks:
  `PoissonProcess.sample` → `_sample_inversion`, IntensityFree's `intensity` / `time_mean` →
  `_hazard_scaled` / `_time_mean_scaled`, `NeuralTPP.regularization` → `_regularization`.
- Inhibitive Hawkes: `link=` replaces `clamping_fn=` (constructors and `arch.link`);
  `InhibitiveHawkesProcess(baseline, kernel, D, *, link="softplus")`. `clamping_fn` and
  `arch.clamping_fn` still work with a deprecation warning.
- Checkpoints: neural heads own their activation and knots, so the state-dict keys `softplus.*`,
  `knot_locs` and NHP's `linear.*` moved under `head.`; older checkpoints are renamed on load.
- AttNHP and the transformer encoder place `<bos>` at time 0 and show it to every event and
  query, also at t = 0 (with an origin). For origin sequences whose first event is at exactly 0
  the AttNHP log-likelihood changes noticeably (about 11% in our tests); other sequences are
  unchanged.
- Tied events: a target that shares its time with an earlier event is predicted from the
  events strictly before that time also by the density-based models (IntensityFree), matching
  the likelihood.
- Stricter data I/O: one split label and one group per sequence, a `t_obs` mapping must cover
  every sequence, `T_obs` before the last event raises, `split_sequences` returns one part per
  fraction and refuses empty parts. Warnings for events before time 0 and for `event_table`
  with `has_origin: true` and `time_offset: sequence_start`.
- `conditioned_on` / per-call caching also tracks reassigned batch fields (`time_points`,
  `event_types`, `T_obs`, `covariates`) and in-place buffer changes.
- Log-linear cumulative intensity uses `expm1` with a dtype-aware series threshold: accurate in
  float32 at small slopes (relative error now ≤1e-7; before, 0.1% at slope·T = 1e-5 and up
  to 100% just above the old 1e-8 switch).
- `fit()` checks a `DataLoader` / `IterableDataset` while training instead of iterating it an
  extra time up front.
- Benchmark runs are keyed also by the code version (the commit and a hash of uncommitted
  changes when torchpp is tracked by git, else the package version), so resuming after a code
  change re-runs. The summary covers every stored run of the current code, shows the number of
  seeds (`n=`), and keeps runs with different settings apart; `summary_markdown(summary,
  models=None, datasets=None, metrics=...)` takes the returned summary directly.
- `evaluate_tpp` takes its arguments after `sequences` as keywords; positional use emits a
  `FutureWarning`. `num_event_types` is ignored and emits a `FutureWarning`.
- The trainer reports the validation quantity of a generative model as a loss ("Val loss",
  `val/loss`, `best_val_loss`); other models are unchanged.
- The benchmark download script exposes `fetch_benchmark(name, out_dir)` for one dataset, which
  `main()` and `torchpp.datasets.load(..., download=True)` both call; command-line use is
  unchanged.
- `fixed_count.rmse_x` is the mean over forecasts of the per-forecast RMSE over the N events, as in
  the CDiff reference code and the published tables, instead of CDiff Eq. 25 as printed (which grows
  with sqrt(N)). Values are about sqrt(N) smaller and not a pure rescaling;
  `fixed_count_scores["rmse_x"]` changes too.
- `DeTPP(probs=...)` defaults to `"sigmoid"` (the presence probability, HoTPP's `PRESENCE_PROB`)
  instead of `"odds"` (`exp(logit)`). `HorizonPrediction.probs` and the T-mAP ranking change for
  default users; `probs="odds"` restores the old values.
- `nce` raises for a zero (or negative) `noise_rates` entry of a predictable type; such a rate left
  that type's intensity unidentified.
- `score_matching` with `weight="natural"`: the time term is dimensionless and no longer divided by
  `time_scale` (the distance weight is unchanged), so the loss does not depend on `time_scale`.
- `PointSetDiffusion` samples new points by an inverse-CDF truncated normal, so samples differ from
  earlier seeds (the sample law is exact for any component width).
- `nhp` with `has_origin=True` runs a `<bos>` event (type embedding row `D`) through the
  continuous-time LSTM at time 0, as in Mei & Eisner's code, so the intensity before the first event
  decays from a learned state instead of being constant. Log-likelihoods and metrics of NHP models
  with an origin change (a few tenths of a nat on short sequences); `has_origin=False` is unchanged.
  New `arch.encoder.bos_event` (default `true`); checkpoints saved without it load with `false` and
  behave as before. Bare state_dict files and trainer or benchmark resume of older NHP origin runs
  rebuild with `bos_event=true` without a warning; set `arch.encoder.bos_event: false` for them.

**Fixed**

- `sample()` and `forecast_samples()` keep the covariates of the conditioning sequence; outputs
  for sequences without covariates are unchanged.
- `evaluate_tpp` accepts `torch.compile`d models; `train.py` with `compile.enable=true` evaluates
  density models.
- The benchmark download script lists only the datasets it downloads.
- The exponential Hawkes kernel decays to zero for distant past events. Its exponent was bounded
  below at -20, so each past event added `alpha * beta * exp(-20)` to the intensity at later
  events; log-likelihoods change by about 1e-8 per event on typical benchmark sequences.
- Thinning sampler: the scan window shrinks when the intensity rises after the forecast origin (for
  example `loglinear_poisson` with a positive slope), so draws no longer come back empty; thinning
  runs in float64 and warns when the intensity exceeds its bound (the draw is exact only when the
  bound dominates).
- `PoissonProcess` closed-form sampling computes event times in float64, so times are not quantised,
  do not tie and do not fail at large absolute times; `Sample.times` entries are `(1,)` float64
  tensors.
- Intensity-based models: `time_quantile` accepts a 0-dim tensor `u`; forced `newton` /
  `closed_form` inversion on numerical models uses the deterministic predictive CI rule;
  `IntensityGrid.build_until(target_cdf=None, T_max=...)` grows to `T_max`; terminating rows with no
  remaining type no longer extend the grid or warn about mass at infinity.
- Spline and piecewise Hawkes modules accept an integer or 0-d tensor `delta_t`.
- `score_matching` refuses models with piecewise-linear parts (spline baselines, spline and
  MLP-spline kernels, `SplineHead`) as well as piecewise-constant ones; the objective has no lower
  bound for them. `nce` validates `num_noise` and `noise_rates` (a scalar applies to every type) when it
  is selected.
- CT-LSTM, ODE and S2P2 models no longer give NaN likelihoods or gradients for short rows batched
  with rows that end much later.
- `QuantileTPP` quantiles, mean and samples stay after the forecast origin when the event-free gap
  lies far in the exponential tail.
- The spline smoothness penalty is computed on the scaled history the likelihood uses.
- Transformer-based models (THP, SAHP and others) run in float64; `AttNHPEncoder` rejects an odd
  `d_time`.
- Generative models: a constructor with a default `seed` uses it when `seed` is omitted
  (`create_model(..., seed=None)` still draws from the global RNG); the extents derived from the
  training data (`t_max`, `n_max` / `max_len`, `mean_count`, `iet_scale`) are stored in the arch, so
  `load_model(path, **overrides)` and `create_model(..., arch=<saved arch>, load_path=...)` rebuild
  them without dataset statistics.
- `EditTPP.sample` and `forecast_samples(cut="event")` condition on the event at the start time and
  forecast strictly after it.
- `AddThin`: the loss is scaled like those of `EventFlow` and `EditTPP` under the trainer's
  per-event reduction; seeded sampling no longer reseeds the global CUDA RNG (also
  `PointSetDiffusion`); `forecast([])` and `generate(0)` return empty lists.
- `UFMTPP` runs in float64, gives zero loss for batches shorter than `min_context`, and warns when a
  forecast cannot place `n_forecast` events after the cut. `iet_wasserstein_editpp` raises a clear
  error when a set has no sequence with two events.
- `gof_time_rescaling` adds the compensator of a tied group once for density-based models with
  context or ignored types (it was counted twice); a scored tie then has u = 0, so `ks_D_with_ties`
  can change as well.
- `score_contiguous_split` keeps the sequence's covariates; slicing an `MVEventData` keeps them too.
- `EditTPP(seed=None)` draws its training noise from the global RNG instead of a fixed stream.
- `evaluate_tpp` honours `eval_batch_size` (sequences per batch, at most about 10 000 events) and
  `verbose` on the single-pass path.
- Trained forecasters (`NextK`, `DeTPP`, `Diffusion`, `Hypro`) keep absolute event times in float64,
  so predictions are correct for large timestamps; `Hypro` hands its base the float64 history
  unchanged; `fit_forecaster` without `val_seqs` keeps the last state; `Diffusion` rejects an `alpha`
  that is 0 or 1 at the precision of its schedule buffer (an alpha within about 6e-8 of 1 rounds to 1
  in float32 and gave NaN forecasts).
- Benchmark: summary tables show the number of finite values behind each mean (`n=`, and
  `<metric>_n` in `summary.csv`); `paired_comparison` raises when one model name has runs with
  different settings, tuning state or code versions; tuning nested architecture fields
  (`arch.encoder.n_embd`) works; a truncated line in `runs.jsonl` or a tuning log is skipped with a
  warning.
- `run_fit` does not modify the caller's config and finishes when no validation value is finite.
- The L-BFGS loop stops when the objective stops changing at the parameter dtype's resolution.
- `load_model(path, structure_penalty=...)` and `load_model(path, clamping_fn=...)` apply the
  override; `structure_penalty={}` removes the penalty. Model cards count `ufm_tpp` at D = 3 and list
  the MLP-kernel inhibitive Hawkes models as `neural`.
- Event tables: an empty `T_obs` cell means "the last event", as in the mapping form, and a
  non-finite `T_obs` is rejected. `datasets.load(..., split_protocol=...)` checks the files of the
  requested protocol; a MEDS directory without parquet files raises the file error.
- `conditioned_on` no longer returns a stale value after a covariate tensor of a sequence is
  replaced.
- `plot_intensity` works on sequences without `T_obs`; `plot_kernels` picks its default lag from
  `|alpha|`, so inhibitive exponential kernels get a finite horizon.
- `laplace_posterior` rejects a negative or non-finite `prior_precision` and a module without
  parameters; `simulate_mv_hawkes` rejects negative `G` or `mu`.
- The closed-form cumulative intensity of RMTPP, SharedSlope and the log-linear heads and
  baselines no longer overflows in float32 when the slope times the horizon exceeds about 88
  while the integral is representable (loss and slope gradient were inf/NaN).
- `QuantileTPP`: float32 gradients are finite for tail observations and peaked splines (a
  non-finite batch gradient made the trainer skip the step).
- `AddThin`: the mixture log-likelihood clamps the component weights at machine epsilon, so an
  underflowed softplus weight no longer gives NaN gradients.
- Point Set Diffusion: the location sampler no longer collapses onto component means for large
  sigma, and the Poisson count term stays finite when the rate underflows.
- Laplace: the Newton-decrement stationarity warning ignores the prior gradient, so a model at the
  maximum-likelihood estimate no longer warns when `prior_precision > 0`; `newton_decrement` is the
  likelihood-only decrement.


## 0.1.0

Initial public release.

**Models and interface**

- All models share one interface for the intensity, cumulative intensity, likelihood,
  next-event densities and type probabilities, survival, quantiles, sampling and evaluation.
  Public methods take and return native time units. The models normalize time internally.
- We include 26 models: Poisson processes, Hawkes processes with constant, log-linear, spline or
  piecewise baselines and exponential, spline or piecewise kernels, inhibitive Hawkes
  processes, transformer-encoder neural TPPs (including THP and SAHP), NHP, AttNHP and
  IntensityFree. Two MLP-kernel Hawkes models are marked experimental.
- `baseline_values`, `kernel_values` and `branching_matrix` read out a fitted Hawkes process
  in native units.
- We support terminating sequences (each event type at most once), right-censored
  observation windows with forecasts from `T_obs`, and context event types.
- The cumulative intensity is computed in closed form where available and by numerical
  integration otherwise. Sampling uses inversion or thinning. `sample` returns
  `Sample(sequence, times, mark_probs)`.
- Arguments after the essential ones (`model_type`, `D`) are keyword-only, and `log=` is passed
  as a keyword.

**Training, checkpoints, evaluation**

- `fit()` implements the training loop. It trains on the device the model is on unless told
  otherwise.
- Checkpoints are self-describing. `save_model` / `load_model` rebuild any model exactly from its
  recorded constructor arguments and integration settings.
- `register_model` adds your own models. The integration and sampling schemes (`CIConfig`,
  `SamplingConfig`) are constructor arguments and YAML fields (`arch.ci.*`, `arch.sampling.*`).
- The training loss and the validation and test log-likelihoods share one definition of scored
  events (`num_scored_events`). `evaluate_tpp` reports the full-sequence log-likelihood per event
  (`ll_per_event`, the training objective) and next-event metrics on the same events, with or
  without a meaningful time origin, including sequences with zero or one event.
- `TokenRoles` holds the origin regime, the context types and the ignored types. One object is
  shared by datasets (`default_token_roles`), models (`token_roles=`) and `evaluate_tpp(roles=)`.
- The data containers provide `last_event_time` (distinct from `T_obs`) and
  `BatchedMVEventData.from_sequences` / `to_sequences`. Padding happens only inside batches.
- Truncation of long sequences keeps the observation window consistent (`T_obs` is never
  dropped).
- Query times, `T`, `T_low` and `T_obs` are converted to internal units exactly like event
  times, so a query at an event time never sees events tied with it. Evaluation on float32
  data with ties is now consistent with float64 and with the likelihood. This includes the
  IntensityFree diagnostic `intensity()`.
- `neural_poisson`, `neural_spline` and `neural_piecewise_constant` with `has_origin=True` but an
  encoder built without an origin raise a clear `ValueError`. Their heads give zero intensity
  from the no-history state, so the likelihood would be meaningless.

**Configuration and data**

- Training and evaluation run from the command line with composable YAML presets. There is one
  preset per model, and its family (`training/classical`, `training/neural`) sets the training
  defaults. `configs/demo.yaml` lists every field with its default.
- Each model type declares its own `arch` fields, grouped by component (`baseline`, `kernel`,
  `encoder`, `head`) next to the shared `seed`, `ci` and `sampling`. Fields that a model does
  not have are rejected with the list of valid ones.
- We include a benchmark dataset loader (`BenchmarkDataset`) and a download script. The data are
  stored under `$TORCHPPDATA/benchmarks/`.
- Taobao is downloaded from the json files of the EasyTPP Hugging Face release and stored in
  float64. We do not use the Google Drive versions, whose train/dev and test splits come from
  different preprocessings.

**Documentation**

- The model and metric pages record differences from the papers and reference code for ANHN, S2P2,
  THP/SAHP, NHP, AttNHP, Mamba Hawkes, ODE-TPP, Quantile TPP, EventFlow, Point Set Diffusion,
  UFM-TPP, the HoTPP forecasters, NCE, score matching, EM and the Laplace evidence. THP, SAHP, NHP
  and AttNHP use fixed integration nodes; the original codes use Monte Carlo nodes (EasyTPP's
  trapezoid option is the match).
- The documentation contains an introduction to temporal point processes, a notation reference,
  a model-selection table, metric definitions, and notebooks from TPP basics to comparing models and survival analysis.

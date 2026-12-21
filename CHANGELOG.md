# Changelog

## 0.2.0 (2026-12-03)

**Added**

- 45 model types in the registry (26 in 0.1): composable Hawkes and neural models, linear-cost
  encoders, covariate-aware, low-rank, quantile, state-space, ODE and generative models (below).
- `torchpp.evaluation`: the evaluation code (`next_event`, `single_pass`, `goodness_of_fit`,
  `ll_decomposition`, `forecast`, `horizon`, `graph_recovery`, `contiguous_split`, `stats`, and
  `protocols.{unmarked,fixed_count}`) as its own package above the models. `torchpp.utils` keeps the
  foundation modules. `torchpp.evaluation` exports `evaluate_tpp`, `evaluate_at_time`,
  `format_metrics`, `forecast_samples`, `forecast_metrics`, `ForecastRecord`, `crps_fair`,
  `gof_time_rescaling`, `mark_calibration`, `ks_statistic`, `ks_pvalue`, `pce`,
  `expected_calibration_error`, `dataset_tie_report`, `graph_recovery_metrics`, `auroc`, `auprc`
  and `score_contiguous_split`; `ll_decomposition` is imported from its module.
- `torchpp.data.registry` holds the dataset registry (`register_dataset`), so importing
  `torchpp.data` does not import the trainer. Every subpackage can be imported first; a test pins
  the allowed import directions.
- Building blocks shared across models: `torchpp.modules.time_encoding` (sinusoidal and
  Nyquist time encodings), `torchpp.modules.point_sets` (the point-set primitives of AddThin,
  also used by Point Set Diffusion) and one linear scan for S2P2 and Mamba.
  `torchpp.training.registry.build_encoder` builds any encoder from its config.
  `torchpp.modules` exports the `*Params` dataclasses of the baseline and kernel modules, and
  `torchpp.modules.nn` exports `MambaEncoder`, `LocalAttentionEncoder` and
  `LogNormalMixtureDistribution`.
- Capabilities come from the components: heads and intensity modules declare whether they are
  smooth in time and whether their parameters are left-limit states, so a hand-built
  `NeuralTPP(encoder, head)` or `HawkesProcess(baseline, kernel, D)` behaves like the registered
  model with the same parts (`score_matching` refuses piecewise-constant and piecewise-linear
  parts; a CT-LSTM, ODE or S2P2 head gets the left-state interval hook). `BaselineTPP(baseline=...)`
  builds a Poisson process from any baseline module.
- Training objectives are an extension point: the decorator
  `torchpp.tpp.register_objective(name, *, deterministic=True, prepare=None, check_batching=None,
  validate=None, overwrite=False)` adds an objective for intensity-based models without changing
  the trainer (the options declare whether it is deterministic, its batching requirements, option
  validation and a one-off `prepare` step). `KernelIntensityModule.total_mass()` gives the
  integrated kernel matrix used by `branching_matrix`.
- `torchpp.experiment`: the run pipeline behind `train.py` and `evaluate.py` (`run_fit`,
  `evaluate_split`), usable from Python.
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
  `torchpp.evaluation.graph_recovery_metrics` scores an estimated interaction matrix (AUROC,
  AUPRC, best and thresholded F1, support Hamming distance, relative Frobenius error and the
  absolute difference of the spectral radii, `abs_spectral`).
- Training objectives for intensity-based models: `model.set_objective(...)` or
  `training.objective`. `nce` is the noise-contrastive estimator of Mei, Wan & Eisner (2020)
  with a homogeneous Poisson noise process; `score_matching` is the weighted autoregressive
  score matching of Cao et al. (2024). Neither evaluates the cumulative intensity. The
  default `mle` is unchanged; validation, early stopping and the reported train LL stay
  log-likelihoods. `nce` validates `num_noise` and `noise_rates` (a scalar applies to every type)
  and raises for a zero or negative rate of a predictable type.
- Laplace posterior for parametric models: `torchpp.utils.laplace_posterior(model, dataset)`
  gives a Gaussian over the unconstrained parameters from the Hessian of the summed negative
  log-likelihood (float64, batched and chunked), delta-method standard errors, parameter draws,
  bands for any function of the model, a stationarity check, and the Laplace evidence under a
  Gaussian prior.
- Quantile TPP (`quantile_tpp`, Ben Taieb 2022): the inter-event-time quantile function is a
  monotone rational-quadratic spline with an exponential tail, with closed-form CDF, density,
  quantiles and sampling, and an independent mark head. Trains by likelihood or by the
  closed-form CRPS (`objective="crps"`). Density-based models take `set_objective` like
  intensity-based ones.
- `fit_hawkes_em` (also `torchpp.training.fit_hawkes_em`): branching-structure EM for
  `const_exp_hawkes`, `const_piecewise_hawkes` and `const_spline_hawkes` in native time units,
  optionally fitting the exponential decay rates, with the log-likelihood per iteration. The
  M-step of the piecewise and spline kernels is closed form (expected child count per kernel basis
  function over its exposure, window end respected); the log-likelihood is non-decreasing up to
  rounding. Fitted decay rates are kept at or above 1/(10 x the longest observation window). A fixed
  point is a stationary point of the library's likelihood. Models are recognised by their baseline
  and kernel modules.
- Single-pass evaluation: `evaluate_tpp(..., method="auto" | "single_pass" | "per_prefix")`.
  Single pass scores every target from one run over each sequence instead of one run per
  prefix (same numbers; 5–180× faster on long sequences); `auto` uses it where it is faster.
  With grid metrics (the default), neural models with a causal encoder encode each sequence
  once and reuse it for every target (2–5× faster default `evaluate_tpp` for neural models).
  `evaluate_tpp` honours `eval_batch_size` (sequences per batch, at most about 10 000 events) and
  `verbose` on this path and accepts `torch.compile`d models.
- Composable neural TPPs: `NeuralTPP(encoder, head)` with any `SequenceEncoder` and any
  `IntensityHead` (`PoissonHead`, `LogLinearHead`, `SplineHead`, `PiecewiseConstantHead`,
  `MLPHead`, `THPHead`, `SAHPHead`, `CTLSTMHead`, `RMTPPHead`, `FullyNNHead`, `ODEHead`,
  `S2P2Head`, `ANHNHead`); `SplineHead(smoothness_reg=...)` adds a smoothness penalty on the
  spline. A new head is a small module with `forward`, `intensity` and,
  optionally, a closed-form `integral`. A head whose zero parameters give zero intensity sets
  `zero_params_have_intensity = False`; such a head with `has_origin=True` then needs an encoder
  with an origin column (`ValueError`).
- RMTPP (`rmtpp`, `RMTPPHead`) as in Du et al. (2016): ground intensity times a type softmax.
- Composable Hawkes processes: `HawkesProcess(baseline, kernel, D, *, link=None)` with any
  baseline and kernel module. `link` (`"softplus"`, `"relu"`, `"exp"` or a callable) allows
  inhibition; an additive process (`link=None`, `is_additive`) refuses an unconstrained baseline
  or kernel module, which could give negative intensities. Modules evaluate many query times and
  intervals at once (`intensities_at_queries`, `cumulative_intensity_at`,
  `interval_cumulative_intensity`); the exponential kernel's per-interval cumulative intensity
  costs O(L·D²).
- `model.conditioned_on(ts)`: several queries on the same history share one computation (one
  encoder pass for neural models); every public call does this for its own queries. Caching is
  keyed by the batch object, its fields (`time_points`, `event_types`, `T_obs`, `covariates`), the
  grad mode, the training flag and parameter and tensor versions, never by tensor content.
- Input checks on a switch: `torchpp.set_validation(False)`, `with torchpp.validation(False):`,
  `torchpp.is_validating()`. `fit()` checks all training and validation data once and then
  trains without per-step checks (`validate_every_step=True` keeps them).
- Event tables: `sequences_from_dataframe` / `sequences_from_records` / `sequences_to_dataframe`,
  `split_sequences` (optionally grouped by subject; one part per fraction, empty parts refused),
  `save_sequences` / `load_sequences` (plain tensors), and the `event_table` dataset for CSV/Parquet
  files in `train.py`. Sequences built from a table keep their id as `seq.seq_id`. Input is
  checked: one split label and one group per sequence, a `t_obs` mapping must cover every sequence
  (an empty `T_obs` cell means the last event), `T_obs` before the last event or a non-finite
  `T_obs` raises, and events before time 0 and `has_origin: true` with `time_offset:
  sequence_start` warn.
- `fit(..., seed=...)` makes training reproducible: it seeds the global RNG and the shuffle
  generator and restores the global RNG state afterwards.
- `default_fit_config` is importable from `torchpp`, and the package ships `py.typed`.
- `TemporalPointProcess.likelihood_kind` (`"exact"` or `"none"`) says whether a model has a
  likelihood, and `conditions_on_history` whether `sample` conditions on the history it is given.
  `FitResult` has `train_loss`, `val_loss` and `best_val_loss` (per event) for every model and
  `train_ll`, `val_ll`, `best_val_ll` only for models with an exact likelihood (`None` otherwise);
  the trainer writes the same keys, and W&B logs the loss keys for every model. Models without a
  likelihood are validated with fixed random numbers per fit, so validation values are comparable
  between steps.
- Checkpoints: `save_model` writes one self-describing file (format 3: class, constructor
  arguments, state, format and TorchPP version) and `load_model(path, device, *, ci=, sampling=,
  structure_penalty=)` rebuilds it, also for hand-composed models; `structure_penalty={}` removes
  the penalty. Files of another format raise `ValueError`. Checkpoints record
  `batching.max_sequence_length` and `truncation_strategy`; `evaluate.py` warns when the model was
  trained with truncation. Trainer resume files have one layout.
- `train.py` and `evaluate.py` record `n_test_sequences`, `test_split_size` and `test_subsampled`
  in their result files and print a note when the test split is subsampled.
- FullyNN (`fullynn`, `FullyNNHead`) after Omi, Ueda and Aihara (2019), with a one-hidden-layer
  monotone network per type: a GRU encoder with a monotone neural cumulative intensity per type.
  The integral is closed form and the intensity is its analytic derivative.
- Goodness of fit and calibration: `gof_time_rescaling` (time-rescaling residuals with a
  Kolmogorov-Smirnov test and a probability calibration error) and `mark_calibration` (expected
  calibration error, accuracy, mean reciprocal rank and macro F1 of the predicted type), both
  importable from `torchpp`. They, `ll_decomposition` and `dataset_tie_report` move the model to
  the `device` argument for the call and restore it afterwards. See `docs/metrics.md`.
- Synthetic ground-truth processes in `torchpp.data.synthetic`: six of the seven univariate
  processes of Omi et al. (2019), without the stationary Poisson process (`simulate_omi`,
  `omi_sequences`), and multivariate Hawkes processes with a known branching matrix
  (`simulate_mv_hawkes`). `torchpp.evaluation.score_contiguous_split` scores the contiguous test
  split of the Omi protocol. The simulators share no code with the library's samplers, so they
  serve as independent oracles. See `docs/data.md`.
- Dataset cards: `torchpp.data.dataset_card(sequences, *, D=None, name=None)` returns summary
  statistics of a list of sequences (length quantiles, inter-event gaps, ties, type mix,
  censoring) and `card_markdown(cards)` renders them as a table;
  `scripts/data_prep/dataset_cards.py` prints the cards of the benchmark splits. See `docs/data.md`.
- Linear-time exponential kernel for long sequences: `ExpKernelModule` evaluates event and query
  intensities with a chunked scan in O(N·D²) instead of the pairwise O(N²) form. Results agree
  with the pairwise path to float rounding. The scan is used for sequences of at least 2048 events
  with D² below the sequence length; shorter sequences (the longest benchmark sequence has 244)
  use the pairwise path.
- `training.optimizer: lbfgs` (preset `training/lbfgs`): full-batch L-BFGS with a strong-Wolfe
  line search for models with a closed-form cumulative intensity; `training.lbfgs_max_iter` and
  `training.lbfgs_history_size` set the inner iterations and the memory. The loop stops when the
  objective stops changing at the parameter dtype's resolution, and resuming warns on an
  objective mismatch, as AdamW does.
- `model.sample(..., t_max=)` stops sampling at an absolute time limit in native units, so the
  result is the prefix of the unlimited draw with the same `rng`.
- Long-horizon forecasting: `forecast_samples` draws continuations of each sequence from a cut
  time and `forecast_metrics` scores them against the observed window: fair CRPS of the counts
  and of the first-occurrence times, AUROC of the occurrence of each type, CRPS of the count
  curve on a time grid (`curve_grid`) and the optimal transport distance (OTD) between observed
  and sampled windows. It averages over several cuts per sequence (`cuts_per_sequence`) and
  reports cluster-robust standard errors over sequences (`*_se`, `n_windows`) and a bootstrap
  standard error of the macro AUROC (`auroc_macro_se`, `auroc_macro_se_n_boot`); every standard
  error is named `<key>_se`. `n_eligible` counts sequences. Fixed-count generative models are capped
  at `n_forecast` events per window (`n_capped_samples`), and samples that could not be conditioned
  on the cut are counted (`n_fallback_samples`, `ForecastRecord.fallback`). See `docs/metrics.md`.
- Covariate-aware models `cov_poisson` (`CovariatePoissonProcess`) and `cov_const_exp_hawkes`: a
  Cox-type baseline `mu_d(t | x) = mu_d(t) exp(x . beta_d)` for static covariates, configured
  through `arch.covariates`. `torchpp.modules.covariates` holds `CovariateField`,
  `CovariateEncoder` (standardisation, reference or one-hot coding of categorical covariates,
  `missing="error" | "zero"`) and `CovariateBaseline`, which wraps any baseline module.
  `DatasetStats` gains `covariate_mean` and `covariate_std`; dataset-stats caches are recomputed
  once. `sample()` and `forecast_samples()` keep the covariates of the conditioning sequence, and
  slicing an `MVEventData` keeps them too.
- ODE-TPP (`odetpp`, experimental): a latent state flows under a learned autonomous ODE between
  events (fixed-step RK4, `arch.encoder.max_step` and `max_steps`) and is updated by a GRU cell at
  events; the intensity is a softplus readout of the state. `ODEEncoder`, `ODEHead` and
  `torchpp.utils.math.rk4_evolve`.
- `torchpp.utils.event_data.single_batch(ts)`: the batch of one sequence, with its covariates.
- Experimental `cov_rmtpp` and `cov_intensity_free`: RMTPP and IntensityFree on a GRU whose
  initial hidden state is `tanh(W z + b)` of the encoded static covariates (`arch.covariates`).
  `GRUEncoder` takes an optional `covariates`; with `has_origin` the origin column is the initial
  state. The projection starts at zero, so a fresh model equals `rmtpp` / `intensity_free`.
- MEDS datasets: `read_meds(root, split=, codes=, min_code_count=, top_k_codes=, vocabulary=,
  time_unit=, static_codes=)` reads Medical Event Data Standard parquet shards with pyarrow into
  one `MVEventData` per subject, and `dataset_type: meds` serves train / tuning / held-out as
  train / val / test. The code vocabulary comes from the train subjects only; static rows become
  covariates; `T_obs` is the subject's last raw timed event. See `docs/data.md` and
  `configs/data/meds_example.yaml`.
- Experimental generative models, which have no likelihood (`likelihood_kind = "none"`): `add_thin`
  (Add-Thin), `eventflow` (EventFlow) and `edit_tpp` (EdiTPP) for unmarked sequences on a window
  `[0, T]`, following the authors' public code (MIT; `THIRD_PARTY_NOTICES.md`). They form the
  `GenerativeTPP` family: they train through `loss` and sample with `sample`, while `likelihood`,
  `intensity` and the density, probability and time methods raise `NotImplementedError`.
  `evaluate_tpp` and L-BFGS refuse them; `forecast_samples` accepts them when they condition on a
  history. `numba` (optional) speeds up EdiTPP. The trainer reports their validation quantity as a
  loss.
- `UnmarkedDataset` (`dataset_type: unmarked`, `configs/data/unmarked_*.yaml`) for the 13 unmarked
  benchmarks used by those papers, `scripts/data_prep/prepare_unmarked_benchmarks.py` (downloads
  only when run; terms are the original publishers'), the papers' metrics in
  `torchpp.evaluation.protocols.unmarked` (needs scipy: extra `protocols`),
  `configs/training/generative.yaml` and `DatasetStats.max_events_per_sequence`.
- `torchpp.plot` (needs matplotlib): `plot_events`, `plot_intensity`, `plot_forecast`,
  `plot_kernels`, `plot_branching_matrix`, `plot_qq` and `plot_reliability`, with one
  colour-blind-safe palette for the event types; the axis label says "time" unless `time_unit` is
  given. `mark_calibration(..., return_bins=True)` also returns the reliability bins. The
  gallery is in `docs/assets/gallery/` (`scripts/make_gallery.py`). See `docs/plotting.md`.
- `torchpp.datasets`: a catalogue of the named datasets (EasyTPP, unmarked and synthetic) with
  source, citation, terms and download command, and one-call loading
  (`datasets.load("taxi", "train")`, `list_datasets`, `info`, `card`). Nothing is downloaded
  unless `download=True`. The benchmark download script exposes `fetch_benchmark(name, out_dir)`
  for one dataset. See `docs/datasets.md`.
- Documentation site built from `docs/` with MkDocs (`mkdocs.yml`; the API reference is
  generated from the docstrings, the notebooks are included unexecuted).
- Ties diagnostic: `ll_decomposition(model, sequences, *, gap_thresholds=(0.0, 1e-3))` splits the
  log-likelihood of an intensity- or density-based model into per-event contributions (time part
  and mark part) and reports how much of it, and of `ll_per_event`, comes from tied events (gap 0)
  and from gaps below a multiple of the dataset's mean gap; `dataset_tie_report(sequences)` gives
  the data-only tie statistics. Both are in `torchpp.evaluation`; see Metrics → Ties and where
  the log-likelihood comes from.
- `lowrank_exp_hawkes` (experimental) and `LowRankExpKernelModule`: Hawkes process for large
  vocabularies with a non-negative low-rank branching matrix `alpha = U V^T` (`arch.kernel.rank`)
  and one shared decay rate. Memory is `O(D r)`, the event intensities cost `O(N r)` per sequence,
  and no `D x D` tensor is built. `model.kernel.branching_factors()` returns `(U, V)`;
  `branching_matrix()` materialises `UV^T` only up to `max_dense_types` types. With `rank = D` it
  equals `const_exp_hawkes` to 1e-10.
- `point_set_diffusion` (`PointSetDiffusion`, experimental): Point Set Diffusion for unmarked
  sequences on `[0, T]` (Lüdke et al., ICLR 2025), implemented from the paper (the authors' code was
  compared against, not copied; it has no licence) and not checked against published numbers.
  Thinning plus Poisson-noise diffusion with a Transformer set encoder; unconditional training,
  forecasting by conditional sampling with the paper's mask (Algorithm 1) over the window
  `[start, T]`. New points are drawn by an inverse-CDF truncated normal, so the sample law is exact
  for any component width. `configs/model/point_set_diffusion.yaml`; the choices the paper leaves
  open are listed in the module docstring.
- `ufm_tpp` (`UFMTPP`, experimental): UFM-TPP (Shou, arXiv:2508.04843, 2025), a marked
  flow-matching model that forecasts a fixed number of future events (`forecast_n`;
  `torchpp.tpp.fixed_count_forecast_samples` adapts it to `forecast_samples` as a labelled protocol
  mismatch). Implemented from the paper alone, not checked against its numbers.
  `GenerativeTPP._draw_events` may also return event types, which `sample()` sorts with the times
  and writes out with one-hot mark probabilities; unmarked generative models are unchanged.
  `torchpp.evaluation.protocols.fixed_count` holds the paper's RMSE_x, sMAPE and RMSE_y for
  reproduction only; `rmse_x` is the mean over forecasts of the per-forecast RMSE over the N
  events, as in the CDiff reference code and the published tables.
- `diffusion_tpp` (`DiffusionTPP`, experimental): a marked generative TPP that forecasts a fixed
  number of next events by joint diffusion over their embeddings (HoTPP's diffusion forecaster,
  Zhou et al. 2025), with a registry entry and a config. It shares `FixedCountTPP` and
  `fixed_count_forecast_samples` with UFM-TPP.
- `Hypro` (experimental, Python only; not in the model registry): a generative TPP after Xue et
  al. (NeurIPS 2022) that reweights the continuations of a fitted base TPP with a learned energy
  model. The base is frozen and conditioned on the cut time; `sample` draws candidates from it and
  resamples one by the energy (`selection="sample"`) or takes the lowest energy (`"best"`).
- `s2p2` (`S2P2Encoder`, `S2P2Head`, experimental): the state-space point process of Chang et al.
  (NeurIPS 2025), a stack of latent linear Hawkes layers with a complex diagonal state that decays
  in closed form between events (optionally with input-dependent decay rates). Adapted from EasyTPP
  (`THIRD_PARTY_NOTICES.md`); the cumulative intensity is numerical.
- Long-horizon set metrics of the HoTPP benchmark in `torchpp.evaluation.horizon`: T-mAP and OTD
  (OTD only to reproduce HoTPP/CDiff-style tables), computed on predicted event windows
  (`horizon_metrics`, `tmap`, `otd`) with the HoTPP window protocol (`horizon_windows`). NumPy
  only; SciPy is used for the assignment when installed.
- `anhn` (`ANHNProcess`, `ANHNEncoder`, `ANHNHead`, experimental): the attentive neural Hawkes
  network of Xue et al. (IJCNN 2021), an LSTM encoder and an intensity of attention-weighted
  pairwise Hawkes terms. Adapted from EasyTPP (`THIRD_PARTY_NOTICES.md`) and checked numerically
  against it; the elapsed times follow the paper (t - t_j), because EasyTPP's are not causal. The
  cumulative intensity is numerical and the cost is quadratic in the sequence length.
- Docs: `TORCHPP_DOCS_EXECUTE=true mkdocs build` executes the example notebooks on CPU so the site
  shows their outputs; the default build does not execute them and the committed notebooks stay
  output-free. `scripts/check_notebooks.py` runs every notebook headless and prints a status and
  runtime table. Example notebooks 08 (long-horizon forecasting), 09 (generative models and HYPRO)
  and 10 (own data and Hawkes structure learning).

**Changed** (may need changes in your code)

- 0.1 checkpoints do not load, and 0.1 trainer resume files cannot be resumed: `load_model`
  raises `ValueError` for a file of another format. Re-train, or rebuild the model and save it
  again with `save_model`. There are no converters.
- Named Hawkes and neural models are compositions, not classes. `create_model` returns
  `HawkesProcess(baseline, kernel, D, link=...)` or `NeuralTPP(encoder, head)`. These 0.1 classes
  are gone: `InhibitiveHawkesProcess`, `ConstBaselineExpKernelHawkesProcess`,
  `LogLinearBaselineExpKernelHawkesProcess`, `SplineBaselineExpKernelHawkesProcess`,
  `PiecewiseBaselineExpKernelHawkesProcess`, `ConstBaselineSplineKernelHawkesProcess`,
  `ConstBaselinePiecewiseKernelHawkesProcess`, `SplineBaselineSplineKernelHawkesProcess`, the five
  `Inhibitive*HawkesProcess` classes (`InhibitiveConstBaselineExpKernelHawkesProcess`,
  `InhibitiveSplineBaselineExpKernelHawkesProcess`,
  `InhibitiveSplineBaselineSplineKernelHawkesProcess`,
  `InhibitiveSplineBaselineMLPKernelHawkesProcess`,
  `InhibitiveSplineBaselineMLPSplineKernelHawkesProcess`), `NeuralPoissonProcess`,
  `NeuralLogLinearProcess`, `NeuralSplineProcess`, `NeuralPiecewiseConstantProcess`,
  `NeuralMLPProcess`, `THPProcess`, `SAHPProcess`, `NHPProcess`, `NeuralParametrizedTPP` and
  `TransformerParametrizedTPP`. Build the same models with `create_model(model_type, D)` or by
  composition (for example `NeuralTPP(encoder, THPHead(...))`); write a custom neural model as an
  `IntensityHead` for `NeuralTPP`. `isinstance(m, HawkesProcess)` is true for inhibitive models too;
  `m.is_additive` tells them apart. `PoissonProcess`, `LogLinearPoissonProcess`,
  `SplinePoissonProcess`, `PiecewisePoissonProcess`, `AttNHPProcess`, `IntensityFreeProcess` and
  `QuantileTPP` stay classes. The `model.config` of a transformer-encoder model is
  `model.encoder.config`.
- `clamping_fn` is `link`: `Inhibitive*ArchConfig(clamping_fn=...)` and `arch.clamping_fn` in a
  config become `arch.link`, and the constructors take `link=` (`"softplus"`, `"relu"`, `"exp"` or
  a callable; `HawkesProcess(baseline, kernel, D, *, link="softplus")` for inhibitive models).
  `resolve_clamping_fn` and `VALID_CLAMPING_FNS` are replaced by `resolve_link`.
- There is no backward compatibility with 0.1 in the import paths: `torchpp.utils.evaluation` is
  `torchpp.evaluation.next_event` (import `evaluate_tpp` from `torchpp` or `torchpp.evaluation`),
  and `torchpp.training.dataset_registry` is `torchpp.data.registry`. Old names are not aliased.
- Top-level names: `torchpp` exports the base classes, the model classes that remain, the
  data containers, `create_model`, `register_model`, `fit`, `FitResult`, `default_fit_config`,
  `evaluate_tpp`, `forecast_samples`, `forecast_metrics`, `gof_time_rescaling`,
  `mark_calibration`, `save_model`, `load_model`, `split_sequences`, `sequences_from_dataframe`,
  `TPPDataset`, `BenchmarkDataset` and the validation switch. Import `BucketBatchSampler`,
  `TruncationStrategy`, `collate_batch_with_truncation`, `analyze_length_distribution` and
  `print_length_analysis` from `torchpp.utils`; `FitConfig`, `ArchConfig`, `build_arch`,
  `MODEL_REGISTRY` and `MODEL_ALIASES` from `torchpp.training`. `VALID_MODEL_TYPES` is gone; use
  `MODEL_REGISTRY` (its keys). `torchpp.tpp.base_tpp`, `torchpp.tpp.neural` and
  `torchpp.tpp.baseline` do not re-export data containers and math helpers: import them from
  `torchpp`, `torchpp.utils` or `torchpp.modules.nn`.
- `evaluate_tpp(model, sequences, *, ...)`: the arguments after `sequences` are keyword-only and
  `num_event_types` is removed.
- `save_model(path, model, *, seed=, dataset_type=, dataset=, batching=)` has no `model_type`, `D`
  or `arch` arguments; they come from the model. `load_model(path, device, *, ci=, sampling=,
  structure_penalty=)` rebuilds the model as saved and changes only those settings.
  `create_model(load_path=)`, `merge_arch`, loading a bare `state_dict` and architecture overrides
  at load time do not exist. `evaluate.py` has no `model_type=` option and takes only `arch.ci.*`
  and `arch.sampling.*`; it also works for checkpoints of hand-composed models.
- `prepare_batch`, `clear_batch`, `fix_context` and `prime_for_likelihood` are replaced by
  `model.conditioned_on(ts)`.
- Heads moved from `torchpp.modules.nn.transformer` to `torchpp.modules.nn.heads` and follow the
  `IntensityHead` protocol: `forward(h) -> params`, `intensity(params, tau)`, optional
  `integral(params, t_lo, t_hi)`. `MLPIntensityHead` is `MLPHead`, and `SplineHead(num_spline_bins=)`
  is `num_bins=`. `ScaledSoftplus` lives in `torchpp.modules.nn.heads`; `IntensityGrid` in
  `torchpp.utils.intensity_grid` (still importable from `torchpp.utils.math`).
  `NeuralSplineProcess.spline_smoothness_penalty` is `SplineHead(smoothness_reg=...)`, applied
  through the model's regularization. Head constructors take explicit sizes instead of `config`.
  `NeuralEncoderMixin` is private.
- `torchpp.tpp.base_tpp` keeps `CIConfig`, `SamplingConfig`, `Sample` and the base classes;
  the family implementations live in private modules (`_intensity_family`, `_density_family`,
  `_generative_family` and the cumulative-intensity, grid, sampling and contract modules) and
  are re-exported from `base_tpp`. Both autoregressive families share one `sample()`, one
  objective switch and one rollout loop.
- Public methods are defined only on the family bases; a model implements hooks (defining a
  public method raises a `TypeError` naming the hook). Model-specific overrides became hooks:
  `PoissonProcess.sample` → `_sample_inversion`, IntensityFree's `intensity` / `time_mean` →
  `_hazard_scaled` / `_time_mean_scaled`, `NeuralTPP.regularization` → `_regularization`.
- `nhp` with `has_origin=True` runs a `<bos>` event (type embedding row `D`) through the
  continuous-time LSTM at time 0, as in Mei & Eisner's code, so the intensity before the first event
  decays from a learned state instead of being constant. Log-likelihoods and metrics of NHP models
  with an origin change (a few tenths of a nat on short sequences); without an origin nothing
  changes.
- AttNHP and the transformer encoder place `<bos>` at time 0 and show it to every event and
  query, also at t = 0 (with an origin). For origin sequences whose first event is at exactly 0
  the AttNHP log-likelihood changes noticeably (about 11% in our tests); other sequences are
  unchanged.
- Tied events: a target that shares its time with an earlier event is predicted from the
  events strictly before that time also by the density-based models (IntensityFree), matching
  the likelihood.
- Training notices (skipped steps with non-finite gradients, non-finite validation terms,
  failed checkpoint writes, an existing output directory) are `warnings` instead of printed
  lines. An invalid `truncation_strategy` is an error even when no sequence is truncated.
- `fit()` checks a `DataLoader` / `IterableDataset` while training instead of iterating it an
  extra time up front.

**Fixed**

- `evaluate_tpp` accepts `torch.compile`d models; `train.py` with `compile.enable=true` evaluates
  density models.
- The benchmark download script lists only the datasets it downloads.
- The exponential Hawkes kernel decays to zero for distant past events. Its exponent was bounded
  below at -20, so each past event added `alpha * beta * exp(-20)` to the intensity at later
  events; log-likelihoods change by about 1e-8 per event on typical benchmark sequences.
- The log-linear cumulative intensity uses `expm1` with a dtype-aware series threshold: accurate in
  float32 at small slopes (relative error ≤1e-7; the earlier form had 0.1% at slope·T = 1e-5 and
  up to 100% just above its 1e-8 switch).
- Thinning sampler: the scan window shrinks when the intensity rises after the forecast origin (for
  example `loglinear_poisson` with a positive slope), so draws do not come back empty; thinning
  runs in float64 and warns when the intensity exceeds its bound (the draw is exact only when the
  bound dominates).
- `PoissonProcess` closed-form sampling computes event times in float64, so times are not quantised,
  do not tie and do not fail at large absolute times; `Sample.times` entries are `(1,)` float64
  tensors.
- Intensity-based models: `time_quantile` accepts a 0-dim tensor `u`; forced `newton` /
  `closed_form` inversion on numerical models uses the deterministic predictive CI rule;
  `IntensityGrid.build_until(target_cdf=None, T_max=...)` grows to `T_max`; terminating rows with no
  remaining type do not extend the grid or warn about mass at infinity.
- The spline smoothness penalty is computed on the scaled history the likelihood uses.
- Spline and piecewise Hawkes modules accept an integer or 0-d tensor `delta_t`.
- CT-LSTM models (NHP) give finite likelihoods and gradients for short rows batched with rows that
  end much later.
- Transformer-based models (THP, SAHP and others) run in float64; `AttNHPEncoder` rejects an odd
  `d_time`.
- The closed-form cumulative intensity of the log-linear heads and baselines does not overflow in
  float32 when the slope times the horizon exceeds about 88 while the integral is representable
  (loss and slope gradient were inf/NaN).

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

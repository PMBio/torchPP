# Architecture

*This page is for contributors. Users should start with the [introduction](./introduction.md)
and the [notation](./notation.md).*

This page explains how `torchpp` is built. It covers the four layers from the public contract down
to the building blocks, the hooks that a model implements, how Hawkes and neural models are
composed, how evaluation, caching and validation fit in, and the handling of terminating
processes.

## Layers

```
contract   TemporalPointProcess / AutoregressiveTPP          public methods, defined once
             └─ validate input → native to internal time → open a cache scope → hook → convert back
families   IntensityBasedTPP          DensityBasedTPP         how the likelihood is built
             GenerativeTPP (experimental: whole-window generation, no likelihood)
composition  BaselineTPP · HawkesProcess(baseline, kernel, D, link=…) · NeuralTPP(encoder, head)
             AttNHPProcess · IntensityFreeProcess (special cases, see below)
modules    baselines · kernels (modules/intensity.py)    encoders · heads (modules/nn/)
utils      event data · splines · quadrature · grids · cache scope · validation
evaluation (above the models) next-event metrics · single pass · forecasts · goodness of fit
```

A model implements the hooks of its family. It never defines a public method, and doing so raises
a `TypeError` that names the hook. The hook table is in
[Extending](./extending.md#public-methods-and-their-hooks).

## Class hierarchy

```
TemporalPointProcess                (tpp/base_tpp.py — the contract)
└── AutoregressiveTPP               (tpp/base_tpp.py — next-event factorisation of the likelihood)
    ├── IntensityBasedTPP           (tpp/_intensity_family.py — intensity family)
    │   ├── BaselineTPP             (tpp/baseline.py — no history)
    │   │   ├── PoissonProcess · LogLinearPoissonProcess
    │   │   └── SplinePoissonProcess · PiecewisePoissonProcess
    │   ├── HawkesProcess           (tpp/hawkes.py — link(baseline + kernel); link=None is additive)
    │   │   ├── ConstBaselineExpKernelHawkesProcess · SplineBaselineSplineKernelHawkesProcess · …
    │   │   └── InhibitiveHawkesProcess (a HawkesProcess with a link)
    │   │       └── InhibitiveConstBaselineExpKernelHawkesProcess · …
    │   ├── NeuralTPP               (tpp/neural.py — encoder + IntensityHead)
    │   │   ├── NeuralPoissonProcess · NeuralLogLinearProcess · NeuralSplineProcess
    │   │   ├── NeuralPiecewiseConstantProcess · NeuralMLPProcess · THPProcess · SAHPProcess
    │   │   ├── NHPProcess          (continuous-time LSTM encoder + CTLSTMHead)
    │   │   └── RMTPPProcess        (GRU encoder + RMTPPHead)
    │   └── AttNHPProcess           (tpp/neural.py — attention re-run at the query time)
    └── DensityBasedTPP             (tpp/_density_family.py — inter-event density family)
        └── IntensityFreeProcess    (tpp/neural.py — log-normal mixture)
```

The diagram below shows the same tree as a [Mermaid](https://mermaid.js.org/) class diagram,
which renders in the GitHub and VS Code previews. The full list of named models is in
[Models](./models.md). The named Hawkes and neural classes are fixed compositions. They only
choose a baseline and a kernel, or an encoder and a head, and pass their settings on.

```mermaid
classDiagram
    class TemporalPointProcess {
        <<abstract nn.Module>>
        +likelihood() loss() sample()
        +density_joint() density_time()
        +cdf_time() survival_time()
        +prob_mark() prob_mark_given_time()
        +time_mean() time_quantile()
        +conditioned_on(ts)
    }
    class AutoregressiveTPP {
        <<abstract>>
        next-event factorisation
    }
    class IntensityBasedTPP {
        <<abstract>>
        +intensity() cumulative_intensity()
        +ci_config · sampling_config
    }
    class DensityBasedTPP {
        <<abstract>>
        p(tau) and p(type)
    }
    class HawkesProcess {
        baseline · kernel · link
    }
    class NeuralTPP {
        encoder · head
    }

    TemporalPointProcess <|-- AutoregressiveTPP
    AutoregressiveTPP <|-- IntensityBasedTPP
    AutoregressiveTPP <|-- DensityBasedTPP
    IntensityBasedTPP <|-- BaselineTPP
    IntensityBasedTPP <|-- HawkesProcess
    IntensityBasedTPP <|-- NeuralTPP
    IntensityBasedTPP <|-- AttNHPProcess
    DensityBasedTPP <|-- IntensityFreeProcess
    HawkesProcess <|-- InhibitiveHawkesProcess
    BaselineTPP <|-- PoissonProcess
    HawkesProcess <|-- ConstBaselineExpKernelHawkesProcess
    InhibitiveHawkesProcess <|-- InhibitiveConstBaselineExpKernelHawkesProcess
    NeuralTPP <|-- NeuralSplineProcess
    NeuralTPP <|-- THPProcess
    NeuralTPP <|-- NHPProcess
    NeuralTPP <|-- RMTPPProcess
```

`TemporalPointProcess` is the abstract `nn.Module` root. It holds only the part of the contract
that does not depend on the model family, namely the likelihood, sampling and the next-event
predictive distributions. `IntensityBasedTPP` realizes this contract through an intensity λ and a
cumulative intensity Λ. `DensityBasedTPP` realizes it directly from an inter-event-time density.
Every concrete model is a `torch.nn.Module` and can be trained with the standard PyTorch
optimization loop.

## What every model exposes

The uniform API is the **predictive, likelihood and sampling contract**, not the intensity. Every
model, whether intensity-based or density-based, answers the same calls. Their signatures are
listed in the [API reference](./api_reference.md#base-classes) and their definitions in
[Notation](./notation.md). Only `likelihood` and `sample` are abstract. The other methods have
generic fallbacks that follow from the decomposition identities, and each family base class
overrides the parts it can compute directly. The intensity family realizes them from
$\lambda_d(t \mid \mathcal{H}_t)$ as follows:

| Method | Intensity-family realisation |
|---|---|
| `likelihood` | $\sum_{i \in \mathcal{I}} \log \lambda_{m_i}(t_i) - \sum_d \Lambda_d(t_s, T)$ |
| `density_joint` | $\lambda_d(t)\,S(t)$ |
| `density_time` | $\sum_d \lambda_d(t)\,S(t)$ |
| `cdf_time` / `survival_time` | $1 - S(t)$ / $S(t)$ |
| `prob_mark` | $\int_{t_0}^{\infty} \lambda_d(s)\,S(s)\,ds$ on a grid, normalized |
| `prob_mark_given_time` | $\lambda_d(t) / \sum_{d'} \lambda_{d'}(t)$ |
| `time_mean` | $t_0 + \int_{t_0}^{\infty} S(s)\,ds$ on a grid |
| `time_quantile` | grid- or Newton-based inverse of `cdf_time` |
| `sample` | inversion or thinning (`SamplingConfig`) |

All of these methods forecast from $t_0$ (see
[Notation → Forecasting](./notation.md#forecasting-from-t_obs)). Integrals that start at an event
use the post-jump intensity $\lambda(t^+)$.

## Time units

Every model **owns its time normalization**. The public methods (`likelihood`, `density_*`,
`intensity`, `cumulative_intensity`, `time_mean`, `time_quantile`, `sample`) accept and return
times in the **native units** of the dataset, for example days. The hooks, however, run in
**internal units** $t / s$, where $s$ = `model.time_scale`.

- `time_scale` is a scalar float **buffer** on `TemporalPointProcess`. It is saved in the
  `state_dict` and moves with `.to(device)`. It defaults to `1.0`, which leaves all times
  unchanged.
- After construction, `create_model(..., dataset_stats=...)` sets $s$ to the **mean inter-event
  time of the training set**. It also expresses every data-driven initial value in internal
  units, so that spline knots and baselines are placed where the hooks evaluate them. A
  checkpoint that carries its own `time_scale` overrides this value on load. A checkpoint without
  the buffer keeps the value set by `create_model`.
- One conversion, `TemporalPointProcess._to_internal_time`, maps every native time (queries, `T`,
  `T_low`, `T_obs`) with exactly the same operation and dtype as the event times. Equal native
  times therefore stay equal, and a query at an event time never lands just before or after that
  event.
- Densities per unit time pick up a $-\log s$ term per scored event on the way out, while
  dimensionless quantities (survival, CDF, mark probabilities) are unchanged. `time_mean` and
  `time_quantile` return times in native units.

Because the model reports its quantities in native units directly, the evaluation metrics read
`model.time_scale` and not a dataset-level factor. Datasets emit **raw native-unit** times and
apply no scaling of their own (see [Data → Time units](./data.md#time-units)).

## Token roles and origin

A model carries `token_roles`, a `TokenRoles(has_origin, context_types, ignored_types)`. The
predictable types are stored as a `predictable_mask` buffer, a `(D,)` bool tensor that is `False`
for context types, and `has_origin` decides whether time 0 starts the history. Their meaning is
defined once in [Notation → Token roles](./notation.md#token-roles) and
[Notation → Origin](./notation.md#origin-first-event-conditioning). Without an origin, the
"no event yet" state of a neural model is a column of zeros that is never scored (a row without events integrates it over `[0, T_obs]`). With an origin,
encoders that prepend a `<bos>` token place it at time 0, and the attention masks always show it
to every event and query. Real events keep the strictly-before rule.

## Caching, validation and single pass

- **Cache scope** ([`utils/cache_scope.py`](../torchpp/utils/cache_scope.py)). Every public
  method opens a scope or joins the caller's scope, for example with
  `with model.conditioned_on(ts):`. Values computed from a batch, such as the rescaled batch, the
  encoder output of a neural model or the per-type table of the MLP-spline kernel, are stored
  under the identity of the batch object and reused within the scope. An entry is also bound to
  the grad mode, the training flag and the versions of the parameters and batch tensors, so
  changing any of them recomputes it. Nothing is keyed on tensor content, so a lookup never
  synchronizes with the GPU.
- **Validation** ([`utils/validation.py`](../torchpp/utils/validation.py)). The checks that read
  tensor values (event type < D, t ≥ `T_obs`, `T_low` ≤ T) can be switched off per thread with
  `torchpp.set_validation(False)` or `with torchpp.validation(False):`. Shape and type checks
  always run. `fit()` checks all data once and then trains without them.
- **Single-pass evaluation** ([`evaluation/single_pass.py`](../torchpp/evaluation/single_pass.py)).
  `evaluate_tpp(method="auto")` runs a model once over each full sequence and reads every
  next-event quantity from it (the intensity at each target and Λ over the interval before it),
  instead of running the model once per prefix. It supports every intensity model. `auto` uses it
  where it is faster, namely for Poisson models and for models with a per-interval Λ (additive
  Hawkes, `NeuralTPP` models, NHP and AttNHP). It keeps the per-prefix path for inhibitive Hawkes
  models, where the global quadrature costs the same either way (`method="single_pass"` forces
  the single pass), and for IntensityFree and the grid metrics.

## Subclass contract

An intensity model subclasses `IntensityBasedTPP` and implements one required hook.

- `_intensities_at_queries(query_times, ts) -> (B, Q, D)` computes the raw intensity at
  arbitrary query times, in internal units, before termination masking. The base class wraps it
  in [`intensity()`](../torchpp/tpp/_intensity_family.py) and applies the termination mask there. A
  single-query evaluation is computed as `_intensities_at_queries(t.unsqueeze(1), ts).squeeze(1)`.
  The hook is enforced at subclass creation.

The classical models (Hawkes and Baseline) additionally follow a
`transform_params() -> Tuple[Tensor, ...]` convention. This *optional* helper returns the
constrained form of the parameters. The raw parameters are stored unconstrained and mapped
through `softplus`/`exp` to enforce positivity. You can use
[`torchpp.utils.math.inverse_softplus`](../torchpp/utils/math.py) to set their initial values.
The helper is not part of the base contract, and the neural models do not define it.

Concrete models *should* override the following hooks when this is tractable:

- `_closed_form_ci(ts, T_low, T) -> (B, D)`, or the per-interval
  `_interval_ci(ts, t_lo, t_hi)`, computes the closed-form cumulative intensity over
  `[T_low or 0, T]`. It is selected when the `CIConfig` of the model is `closed_form`, which is
  the default. The base class folds termination into the per-type upper limit
  `min(T, t_term_d)`, so these hooks never need to inspect termination times. A model without a
  closed form returns a numerical `CIConfig` from `_default_ci_config()` instead (see below).
- `_event_intensities(ts) -> (B, L)` computes the intensity of the observed type at every
  position directly, when this is possible without materializing the full `(B, L, D)` tensor.
  The neural models override it for efficiency. The base class handles padding, log-clamping and
  the terminating-repeat penalty inside `likelihood`.

A density model subclasses `DensityBasedTPP` instead. It roots the family by implementing the
density hooks (`_log_density_time_given_mark`, `_log_survival_time_given_mark`,
`_log_prob_mark`, `_event_log_density_sum`, `_draw_next`, `_time_mean_scaled`), and no intensity is
involved. The complete hook table is in
[Extending](./extending.md#public-methods-and-their-hooks).

## Numerical vs closed-form cumulative intensity

The integration scheme is a value object, `CIConfig`. A call argument takes precedence over an
active `use_ci(cfg)` context, which takes precedence over the `ci_config` of the model
(a constructor argument, or `arch.ci.*` in configs), which in turn takes precedence over its
`_default_ci_config()`. The scheme is saved with the model. `cumulative_intensity` dispatches on
the resolved config.

- The closed-form mode (`CIConfig(mode="closed_form")`) dispatches to the analytic per-interval
  hook of the model (`_interval_ci` / `_closed_form_ci`). Poisson models, additive Hawkes models
  and the closed-form neural heads use it.
- The numerical mode (`CIConfig(mode="numerical", ...)`) uses quadrature via
  [`numerical_integration`](../torchpp/utils/math.py). `placement` selects either per-interval
  integration with knots at the events (`interval`) or a fixed budget of points over the whole
  window (`global`). `rule` ∈ `{"trapezoidal", "mc", "mc_trapezoidal"}` and `n_points` (default
  `100`) set the quadrature. We use it when the intensity has no closed-form integral, for
  example for `InhibitiveHawkesProcess`, the MLP-kernel composites and the numerical neural heads
  (NHP, AttNHP, MLP, THP/SAHP). The first node of an interval that starts at an event uses the
  post-jump intensity, so the interval rule converges at second order.

Each family sets its default through `_default_ci_config()`. Wrapping a block in
`with model.use_ci(cfg):` redirects every CI call inside the block without modifying the model.
The evaluation harness uses this to force a high-precision scheme. Predictive queries
(`density_*`, `survival_time`, `cdf_time`) use a deterministic rule even when training uses a
random one.

To invert a numerical CI (for sampling and quantile prediction), the base class builds an
[`IntensityGrid`](../torchpp/utils/intensity_grid.py) once and inverts it by linear interpolation in O(1)
per query. This avoids repeating the numerical integration inside a Newton loop.

## Hawkes composition

A Hawkes model is `HawkesProcess(baseline, kernel, D, *, link=None)` with two reusable building
blocks, which are defined in [`torchpp/modules/intensity.py`](../torchpp/modules/intensity.py).

- `BaselineIntensityModule` is the exogenous component $\mu_d(t)$. Its concrete subclasses are
  `ConstantBaselineModule`, `LogLinearBaselineModule`, `SplineBaselineModule` and
  `PiecewiseConstantBaselineModule`.
- `KernelIntensityModule` is the endogenous, self-exciting component
  $\sum_{i: t_i < t} \phi_{d, m_i}(t - t_i)$. Its concrete subclasses are `ExpKernelModule`,
  `SplineKernelModule`, `PiecewiseConstantKernelModule`, `MLPSplineKernelModule` and
  `MLPKernelModule`.

```
link=None    λ_d(t) = μ_d(t) + Σ φ_{d,m_i}(t − t_i)        Λ closed form (sum of module integrals)
link=g       λ_d(t) = g(μ_d(t) + Σ φ_{d,m_i}(t − t_i))     kernels may be negative; Λ numerical
```

`g` is `"softplus"`, `"relu"`, `"exp"` or a callable (`arch.link` in configs). The modules
evaluate many query times and many intervals at once (`intensities_at_queries`,
`cumulative_intensity_at`, `interval_cumulative_intensity`). The per-interval Λ of the exponential
kernel costs O(L·D²) with a running sum instead of one term per pair of events.

A concrete Hawkes class is essentially a declaration of which baseline and which kernel to
instantiate. The named classes (`ConstBaselineExpKernelHawkesProcess`,
`InhibitiveSplineBaselineSplineKernelHawkesProcess`, …) only select the modules. You build any
other pair directly with `HawkesProcess`. The combinatorial model zoo is generated from this
small set of orthogonal modules, and the models are not written by hand one by one.

`InhibitiveHawkesProcess` is a `HawkesProcess` with a link. The link wraps the *sum* in a
function that enforces positivity. The full list is in
[`hawkes.py::VALID_LINKS`](../torchpp/tpp/hawkes.py). Because the link is non-linear, the CI no
longer decomposes into the two modules and is computed numerically. This allows "inhibitive"
behavior, where some kernel weights are negative.

## Neural TPPs

`NeuralTPP(encoder, head)` ([`torchpp/tpp/neural.py`](../torchpp/tpp/neural.py)) combines any
[`SequenceEncoder`](../torchpp/modules/nn/encoder.py) with any
[`IntensityHead`](../torchpp/modules/nn/heads.py). After event $i$, the encoder gives a state
$h_i$. The head turns this state into parameters and defines $\lambda_d(t)$ as a function of
$\tau = t - t_i$. `NeuralTPP` implements the intensity hooks once. A head with a closed-form
`integral` gets a closed-form Λ, and the other heads are integrated with the
`default_ci_config()` of the head.

```mermaid
flowchart LR
    subgraph enc["SequenceEncoder (modules/nn)"]
        E1["TransformerEncoder"]
        E2["GRUEncoder"]
        E3["ContTimeLSTMEncoder"]
    end
    subgraph head["IntensityHead (modules/nn/heads.py)"]
        H1["closed-form Λ: Poisson · LogLinear · Spline · PiecewiseConstant · RMTPP"]
        H2["numerical Λ: MLP · THP · SAHP · CTLSTM"]
    end
    enc -->|"h_i"| NT["NeuralTPP: λ_d(t) = head(h_i, t − t_i)"]
    head --> NT
```

The named models are fixed pairs. They are the transformer encoder with the Poisson, log-linear,
spline, piecewise-constant, MLP, THP or SAHP head, the continuous-time LSTM with the CTLSTM head
(NHP), and a GRU with the RMTPP head.

Two neural models are not encoder/head pairs.

- `AttNHPProcess` gets the state at a query time by re-running attention with an embedding of that
  query time. Its intensity is therefore not a function of a per-event state and $\tau$, and the
  model implements the intensity hooks itself, with a numerical Λ.
- `IntensityFreeProcess` models the inter-event density $p(\tau)$ (a log-normal mixture) and the
  type distribution directly, as a `DensityBasedTPP`. There is no intensity head to plug in.

Both share the private encoder plumbing in `_NeuralEncoderMixin`, which holds the encoder, the
per-call parameter cache and the causal lookup. **Any change to the lookup must preserve causal
semantics for simultaneous events and for time queries between observed events.** Validate such
changes with the targeted neural-model tests, and not only with the generic matrix.

## Terminating mode

Setting `terminating=True` restricts each event type to occur at most once per sequence, as in
first-occurrence disease data. The computation is implemented as pure functions of the event data
in [`torchpp/utils/event_data.py`](../torchpp/utils/event_data.py). The model carries the
`terminating`/`D` configuration and calls these functions through thin method wrappers
(`_get_termination_mask`, `_get_termination_times`, …). Termination enters the math in three
places.

- `_get_termination_mask(ts, t)` returns a `(B, D)` tensor that is `True` where the type has
  *not* yet occurred strictly before $t$. `intensity()` multiplies by this mask, so
  $\lambda_d(t) = 0$ once type $d$ has occurred.
- `_get_termination_times(ts)` returns a `(B, D)` tensor with the first-occurrence time of each
  type, or `inf` for types that have not occurred. The closed-form CI path clamps the per-type
  upper integration bound to $\min(T, t_{\text{term},d})$. The numerical CI path inserts these
  termination times as exact grid knots.
- `likelihood` detects sequences with a repeated type and sets their log-likelihood to $-\infty$
  (via the positive term), since such sequences have probability zero under a terminating model.

Subclasses do **not** need to handle termination themselves. They implement the intensity and CI
hooks as if the process were non-terminating, and the base class adds the masking and the
effective upper limits.

## Tensor shape conventions

| Quantity | Shape |
|---|---|
| Time inputs (`t`, `T`) | `(B,)` |
| Per-batch, per-type | `(B, D)` |
| Per-event | `(B, L)` — padding marked by `event_types == -1` |
| Per-event, per-type | `(B, L, D)` |
| Per-sequence likelihood | `(B,)` |

Event types are padded with `-1`. Padded times are set to the largest time in the batch plus
`1.0`, which is a single value for the whole batch. Always derive masks from
[`BatchedMVEventData.event_mask`](../torchpp/utils/event_data.py) or `time_points_before(t)`
instead of relying on the raw padded values. `event_types_idx_safe` exists to avoid invalid
indexing on padded entries. It replaces `-1` with `0`, and the result is then masked out by
`event_mask`.

## Numerical-stability notes

- The argument to `log` in the positive likelihood term is floored at `finfo.tiny`. The raw
  intensity that enters the survival integral stays unclamped, so a rate that is structurally
  zero cannot add spurious mass to Λ.
- `LinearSpline` ([`torchpp/utils/math.py`](../torchpp/utils/math.py)) guards against `inf * 0`
  with a conditional `torch.where`.
- CI inversion uses a bracketed Newton method (`invert_CI`) for models with an analytical CI and
  grid-based linear interpolation for models with a numerical CI.
- For repeated CI queries during marginal computations, `IntensityGrid` caches a single pass of
  intensity evaluations and provides O(1) lookup.

## Repository layout and pipeline

The `torchpp/` library is the core of the repository. Everything else (`configs/`, `scripts/`,
`train.py`, `evaluate.py`, `tests/`) is tooling around it. The entry points stay thin. They parse
the config and call the run pipeline in `torchpp/experiment.py`, which loads the data, builds the
model, runs the training loop, saves it, evaluates it and writes the metrics. All
modeling logic lives in the library, where it can be imported and tested. A sweep driver can call
`torchpp.experiment.run_fit(config, root)` instead of copying `train.py`.

```mermaid
flowchart TB
    subgraph entry["Entry points (repo root)"]
        TRAIN["train.py"]
        EVAL["evaluate.py"]
    end
    subgraph cfg["configs/ — composable YAML presets"]
        C1["model/ · data/ · training/ · eval/ · wandb/"]
    end
    subgraph lib["torchpp/ — the library"]
        EXPERIMENT["experiment.py<br/>run pipeline"]
        TRAINING["training/<br/>config · registry · model_factory · trainer · checkpoint"]
        TPP["tpp/<br/>model classes"]
        MODULES["modules/<br/>intensity + nn building blocks"]
        DATA["data/<br/>dataset loaders · dataset registry"]
        EVALUATION["evaluation/<br/>next_event · single_pass · forecast · goodness_of_fit · protocols"]
        UTILS["utils/<br/>event_data · math · batching · cache_scope"]
    end
    subgraph ext["External artifacts"]
        DATASETS[("$TORCHPPDATA")]
        CKPT[("$TORCHPPMODELS")]
    end
    cfg -->|"-c presets, later wins"| TRAIN
    cfg --> EVAL
    TRAIN --> EXPERIMENT
    EVAL --> EXPERIMENT
    EXPERIMENT --> TRAINING
    EXPERIMENT --> EVALUATION
    TRAINING -->|create_model| TPP
    TRAINING -->|load_split| DATA
    EVALUATION --> TPP
    TPP --> MODULES
    TPP --> UTILS
    DATA --> DATASETS
    DATA --> UTILS
    TRAIN --> CKPT
    EVAL --> CKPT
```

Within the library, `utils/` is the foundation and has no module-level dependencies on the other subpackages (its
compatibility alias modules, below, resolve to `evaluation/` only when imported).
`data/` and `modules/` build on it, `tpp/` on `modules/`, `evaluation/` on `tpp/`, and `training/`
connects everything to the config. `experiment.py` and `benchmark.py` sit above `training/` and
`evaluation/`: the run pipeline and the benchmark use both, and `training/` imports no evaluation code. A test (`tests/unit/test_import_layering.py`)
pins these directions for module-level imports. A new metric that scores a model belongs in
`evaluation/`; code that `tpp/` or `modules/` needs belongs in `utils/`. The paths
`torchpp.utils.evaluation` and `torchpp.training.dataset_registry` are aliases of
`torchpp.evaluation.next_event` and `torchpp.data.registry`: the same module objects.

```mermaid
flowchart LR
    training["training/"]
    tpp["tpp/"]
    modules["modules/"]
    data["data/"]
    utils["utils/"]
    evaluation["evaluation/"]
    training --> tpp
    training --> data
    evaluation --> tpp
    evaluation --> data
    tpp --> modules
    tpp --> utils
    modules --> utils
    data --> utils
```

The following diagram shows the end-to-end training and evaluation flow.

```mermaid
sequenceDiagram
    participant CLI as train.py
    participant Cfg as FitConfig
    participant Reg as data.registry
    participant Fac as model_factory
    participant Fit as trainer.fit
    participant Model as TemporalPointProcess
    participant Eval as evaluation.next_event
    CLI->>Cfg: merge defaults ← YAML -c presets ← key=value
    CLI->>Reg: load_split(dataset_type, cfg, root, split)
    Reg-->>CLI: TPPDataset (+ DatasetStats)
    CLI->>Fac: create_model(model_type, arch, D, dataset_stats, seed)
    Fac-->>CLI: model (knots placed from stats; time_scale + roles stamped)
    CLI->>Fit: fit(model, train, val, config)
    loop num_steps
        Fit->>Model: −likelihood (NLL) → backprop
        Fit->>Model: periodic val likelihood (early-stop best)
    end
    Fit-->>CLI: FitResult (best weights restored)
    CLI->>CLI: save_model(path, model, model_type, arch, …)
    CLI->>Eval: evaluate_tpp(model, test_sequences)
    Eval-->>CLI: LL + next-event-type / next-time metrics
```

### API design principles (summary)

| Principle | Where it shows up | Why |
|---|---|---|
| Contract root + family realizations | `TemporalPointProcess` → `IntensityBasedTPP` / `DensityBasedTPP` (and the experimental `GenerativeTPP`, which has no likelihood) | New models implement only their parametrization and roots. Likelihood, sampling and evaluation are inherited. |
| Analytical *or* numerical CI behind one call | `cumulative_intensity` + `CIConfig` | Closed-form and integration models share one likelihood path. |
| Public methods defined once | contract layer + hooks | Unit conversion, checks and caching live in one place, and a model writes only hooks. |
| Composition over inheritance | `HawkesProcess(baseline, kernel, D, *, link=None)`; `NeuralTPP(encoder, head)` | The model zoo is built combinatorially from a few orthogonal modules. |
| Model-owned time normalization | `time_scale` buffer | Data stays in raw native units, and the same config generalizes across time scales. |
| Causality-aware tensor container | `BatchedMVEventData` (`EventSequence`/TensorDict) | The masking and padding contract is defined in one place and not re-derived in each model. |
| String → class registries | `register_model`, `register_dataset` | The CLI and configs stay declarative, and extending the library means registering a class. |
| Typed, composable, fail-loud config | `FitConfig` + OmegaConf presets | Runs are reproducible, presets can be stacked, and typos are rejected up front. |

## File map (where things live)

| Concern | Location |
|---|---|
| Abstract base, likelihood, sampling shell, `CIConfig`/`SamplingConfig` (also the import path of the families) | [`torchpp/tpp/base_tpp.py`](../torchpp/tpp/base_tpp.py) |
| The three families (`IntensityBasedTPP`, `DensityBasedTPP`, `GenerativeTPP`) | `torchpp/tpp/_intensity_family.py`, `_density_family.py`, `_generative_family.py` |
| Intensity family parts: cumulative intensity, intensity grid, samplers | `torchpp/tpp/_intensity_ci.py`, `_grid_mixin.py`, `_intensity_sampling.py` (private mixins of `IntensityBasedTPP`) |
| Public-contract metaprogramming (entry wrappers, override guard) | `torchpp/tpp/_contract.py` |
| Training objectives and `register_objective` | [`torchpp/tpp/objectives.py`](../torchpp/tpp/objectives.py) |
| Poisson family | [`torchpp/tpp/baseline.py`](../torchpp/tpp/baseline.py) |
| Hawkes composites | [`torchpp/tpp/hawkes.py`](../torchpp/tpp/hawkes.py) |
| Neural TPPs | [`torchpp/tpp/neural.py`](../torchpp/tpp/neural.py) |
| Hawkes accessors (kernel values, branching matrix) | [`torchpp/tpp/_inspection.py`](../torchpp/tpp/_inspection.py) |
| Baseline/kernel modules | [`torchpp/modules/intensity.py`](../torchpp/modules/intensity.py) |
| Encoders | [`torchpp/modules/nn/`](../torchpp/modules/nn/) |
| Intensity heads | [`torchpp/modules/nn/heads.py`](../torchpp/modules/nn/heads.py) |
| Cache scope | [`torchpp/utils/cache_scope.py`](../torchpp/utils/cache_scope.py) |
| Validation switch | [`torchpp/utils/validation.py`](../torchpp/utils/validation.py) |
| Single-pass evaluation | [`torchpp/evaluation/single_pass.py`](../torchpp/evaluation/single_pass.py) |
| Event containers, padding/masks | [`torchpp/utils/event_data.py`](../torchpp/utils/event_data.py) |
| Bucket/dynamic batching | [`torchpp/utils/batching.py`](../torchpp/utils/batching.py) |
| Math utilities | [`torchpp/utils/math.py`](../torchpp/utils/math.py) |
| Intensity grid (`IntensityGrid`) | [`torchpp/utils/intensity_grid.py`](../torchpp/utils/intensity_grid.py) |
| Evaluation metrics | [`torchpp/evaluation/next_event.py`](../torchpp/evaluation/next_event.py) |
| Datasets, event-table I/O | [`torchpp/data/`](../torchpp/data/) |
| Benchmark runner | [`torchpp/benchmark.py`](../torchpp/benchmark.py) |
| Run pipeline (`train.py`) | [`torchpp/experiment.py`](../torchpp/experiment.py) |
| Config schema, factory | [`torchpp/training/`](../torchpp/training/) |

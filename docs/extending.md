# Extending torchpp

This page describes how to add a new model from start to finish. The steps are the same for a new
Hawkes composition, a new neural head or an entirely standalone TPP.

## 1. Decide what to subclass

Pick the smallest base class that already does what you need.

- For a standalone parametric intensity TPP, subclass
  [`IntensityBasedTPP`](../torchpp/tpp/_intensity_family.py) directly, for example next to
  `PoissonProcess` in [`torchpp/tpp/baseline.py`](../torchpp/tpp/baseline.py).
  `TemporalPointProcess` itself is the contract root shared by all families. Subclass it only for
  an entirely new family.
- For a Hawkes-style model, you do not need a new class. Compose
  `HawkesProcess(baseline, kernel, D, *, link=None)` from any `BaselineIntensityModule` and
  `KernelIntensityModule`. With `link="softplus"` (or `"relu"`, `"exp"`, or a callable), kernels
  may be negative, so they can inhibit, and the cumulative intensity is computed numerically.
  Write a new module only for a new baseline or kernel shape. A named model such as
  `const_exp_hawkes` is the registry's pairing of a constant baseline and an exponential kernel.
- For a neural TPP with a new intensity shape, write an
  [`IntensityHead`](../torchpp/modules/nn/heads.py) and combine it with any encoder as
  `NeuralTPP(encoder, head)`. The head implements `forward(h)`, which returns its parameters, and
  `intensity(params, tau)`. If the integral has a closed form, it also implements
  `integral(params, t_lo, t_hi)` and sets `closed_form = True`. Otherwise it defines
  `default_ci_config()` for numerical integration. No model class is needed. The example below
  shows this.
- For a neural TPP whose intensity is not a function of a per-event state and the elapsed time,
  for example attention that is re-run at the query time as in `AttNHPProcess`, subclass
  `IntensityBasedTPP` and implement the intensity hooks directly. `AttNHPProcess` in
  [`torchpp/tpp/neural.py`](../torchpp/tpp/neural.py) is the worked example.
- For an inter-event-density TPP without an intensity, subclass
  [`DensityBasedTPP`](../torchpp/tpp/_density_family.py) and root the family with the density hooks
  (`_log_density_time_given_mark` / `_log_survival_time_given_mark` / `_log_prob_mark` /
  `_event_log_density_sum` / `_draw_next` / `_time_mean_scaled`), as `IntensityFreeProcess` does.

```python
import torch
from torchpp import NeuralTPP
from torchpp.modules.nn import GRUEncoder, IntensityHead

class ExpDecayHead(IntensityHead):
    """lambda_d(tau) = a_d exp(-b_d tau) + c_d, with a, b, c > 0 from the encoder state.

    The floor c_d keeps the total intensity from decaying to zero, so the time to the next event
    is a proper distribution (without it the integral of the intensity is finite and the process
    may never produce another event).
    """
    closed_form = True
    zero_params_have_intensity = False   # the zeros column has a = b = c = 0, i.e. zero intensity

    def __init__(self, n_in, num_event_types):
        super().__init__(n_in, num_event_types)
        self.linear = torch.nn.Linear(n_in, 3 * num_event_types)

    def forward(self, h):
        return torch.nn.functional.softplus(self.linear(h)).unflatten(-1, (3, self.num_event_types))

    def intensity(self, params, tau):
        a, b, c = params[..., 0, :], params[..., 1, :], params[..., 2, :]
        return a * torch.exp(-b * tau.unsqueeze(-1)) + c

    def integral(self, params, t_lo, t_hi):
        a, b, c = params[..., 0, :], params[..., 1, :].clamp_min(1e-6), params[..., 2, :]  # finite on the zeros column
        dt = t_hi - t_lo
        return a / b * (1 - torch.exp(-b * dt)) + c * dt

model = NeuralTPP(GRUEncoder(num_event_types=3, n_embd=16), ExpDecayHead(16, 3))
```

`intensity` and `integral` must stay finite at `params = 0`. The column for "no event yet" is all
zeros. It is never scored without an origin, but it is still evaluated, and a row without events
integrates it over `[0, T_obs]`. A head whose zero parameters give zero intensity (as `ExpDecayHead` above does) must set `zero_params_have_intensity = False`, so that `has_origin=True`
with an encoder that has no origin raises instead of scoring the first event at zero intensity.

To select the head from `create_model` and the command line, register the combination with a
builder. `build_encoder` constructs the encoder from the `encoder` section of the architecture
dataclass, and `ctx.kw` carries the shared arguments (`terminating`, `seed`, `time_scale`,
`token_roles`).

```python
from dataclasses import dataclass, field
import torchpp
from torchpp.training.arch import GRUEncoderConfig, IntensityArchConfig
from torchpp.training.registry import build_encoder

@dataclass
class ExpDecayArch(IntensityArchConfig):
    encoder: GRUEncoderConfig = field(default_factory=GRUEncoderConfig)

torchpp.register_model(
    "exp_decay_gru", NeuralTPP, config_cls=ExpDecayArch, description="GRU with an exponential-decay head",
    build=lambda arch, ctx: NeuralTPP(
        build_encoder(arch.encoder, ctx.D, ctx.has_origin),
        ExpDecayHead(arch.encoder.n_embd, ctx.D),
        **ctx.kw,
    ),
)
model = torchpp.create_model("exp_decay_gru", D=3, arch={"encoder": {"n_embd": 16}})
```

The remaining steps (a test configuration in `_BUILDERS`, `model_module=` on the command line) are
those of section 4.

A new encoder subclasses `SequenceEncoder` ([`torchpp/modules/nn/encoder.py`](../torchpp/modules/nn/encoder.py)),
whose docstring defines the contract. `forward(ts)` maps a batch to `(B, L, n_embd)` (or
`(B, L + 1, n_embd)` when the encoder prepends the origin column; then `prepends_origin = True`),
and the output at position `l` must depend only on the history up to event `l`. The class
attributes `has_origin`, `prepends_origin` and `causal` declare how the model treats the origin
token and whether evaluation may encode each sequence once. Pass an instance to `NeuralTPP` or
construct it in a `register_model` builder. The encoder types that the YAML `arch.encoder` section
selects are those that `build_encoder` knows (`GRUEncoderConfig`, `TransformerEncoderConfig` and
the other encoder sections of `torchpp.training.arch`); a custom encoder has no YAML hook.

A Hawkes model with an existing or a new module is a direct composition.

```python
from torchpp import HawkesProcess
from torchpp.modules.intensity import SplineBaselineModule, ExpKernelModule

model = HawkesProcess(
    SplineBaselineModule(3, num_knots=10, delta_t=0.5),
    ExpKernelModule(3, constrained=False),   # alpha may be negative
    D=3,
    link="softplus",                          # lambda = softplus(baseline + kernel)
)
```

A new kernel subclasses `KernelIntensityModule` ([`torchpp/modules/intensity.py`](../torchpp/modules/intensity.py)).
A new baseline subclasses `BaselineIntensityModule` in the same way. A module works in the model's
internal (scaled) time units. The members to implement or override are these.

| Member | Contract |
|---|---|
| `transform_params()` | Abstract. Returns the parameters of the module in constrained form (a tuple; the structure is yours). The Hawkes accessors and the parameter readers call it, so it is required for a module, unlike for a standalone TPP. |
| `intensity(t, ts)` | Abstract. The contribution to the intensity at times `t` `(B,)` given the history `ts`, shape `(B, D)`. |
| `_cumulative_intensity(T, ts)` | The closed-form integral `Λ_d(T)` from 0 for the history `ts`, shape `(B, D)`; the public `cumulative_intensity` normalises `T` and calls it. Without it, a Hawkes process with the default identity link raises `NotImplementedError`; it integrates numerically when a `link=` is set (e.g. `"softplus"`) or with `ci_config=CIConfig(mode="numerical")`. `T` can be float64 (evaluation and sampling cast it), so cast to `T`'s dtype. |
| `total_mass()` | Optional. `∫_0^∞ φ` in closed form, `(D, D)`; `branching_matrix` uses it. |
| `breakpoints()` | Optional. The lags where the kernel's slope or value changes; they bound the thinning sampler. |
| `smooth_in_time` | Class flag, `True` by default. Set it to `False` for a module with jumps or kinks in time (piecewise constant or piecewise linear). `score_matching` refuses a model that is not smooth in time. |
| `intensities_at_queries`, `cumulative_intensity_at` | Looped defaults for the batched forms. Override them with vectorised versions for speed. |
| `_pair_integral(dt, source)` | Optional. The integral over a lag for (lag, source type) pairs; it gives the interval path a faster route. |

```python
import torch
from torchpp.modules.intensity import KernelIntensityModule

class ConstKernel(KernelIntensityModule):
    """phi_{d,j}(dt) = alpha_{d,j} for dt > 0 (a step: smooth_in_time is False)."""
    smooth_in_time = False

    def __init__(self, D):
        super().__init__(D)
        self.raw = torch.nn.Parameter(torch.zeros(D, D))

    def transform_params(self):
        return (torch.nn.functional.softplus(self.raw),)           # alpha (D, D)

    def intensity(self, t, ts):
        (alpha,) = self.transform_params()
        past = ts.event_mask & (ts.time_points < t.unsqueeze(1))   # (B, N)
        onehot = torch.nn.functional.one_hot(ts.event_types_idx_safe, self.D).to(alpha.dtype)
        return torch.einsum("bn,bnj,dj->bd", past.to(alpha.dtype), onehot, alpha)

    def _cumulative_intensity(self, T, ts):
        (alpha,) = self.transform_params()
        dt = (T.unsqueeze(1) - ts.time_points.unsqueeze(-1)).clamp_min(0.0)   # (B, N, D)
        dt = dt * ts.event_mask.unsqueeze(-1)    # T may be float64 (evaluation, sampling)
        onehot = torch.nn.functional.one_hot(ts.event_types_idx_safe, self.D).to(dt.dtype)
        return torch.einsum("bnd,bnj,dj->bd", dt, onehot, alpha.to(dt.dtype))
```

If your model needs new shared infrastructure, such as a new spline variant or a new kernel
module, put it in [`torchpp/modules/intensity.py`](../torchpp/modules/intensity.py) or
[`torchpp/utils/math.py`](../torchpp/utils/math.py) so that it can be reused. We prefer reuse over
duplication, and many utilities for shapes and integration already exist.

## 2. Implement the required hooks

```python
class MyTPP(IntensityBasedTPP):
    def __init__(self, D, ..., terminating=False):
        super().__init__(D=D, terminating=terminating)   # closed-form CI by default
        # Store *unconstrained* parameters; transform_params() applies
        # the constraint (softplus / exp) to enforce positivity.
        # Use inverse_softplus(initial_value) to seed unconstrained params
        # so that softplus(raw) starts at the desired value.
        self.raw_mu = nn.Parameter(inverse_softplus(torch.full((D,), 0.1)))

    def transform_params(self):
        return (F.softplus(self.raw_mu),)        # (D,)

    def _intensities_at_queries(self, query_times, ts):
        (mu,) = self.transform_params()               # (D,)
        B, Q = query_times.shape
        return mu.view(1, 1, -1).expand(B, Q, -1)      # (B, Q, D)

    def _closed_form_ci(self, ts, T_low, T):
        # Optional but recommended: closed-form Λ over [T_low or 0, T].
        # _effective_T folds in the terminating per-type upper limit min(T, t_term_d).
        (mu,) = self.transform_params()
        hi = self._effective_T(T, ts)             # (B, D)
        lo = self._effective_T(T_low, ts) if T_low is not None else 0.0
        return mu.unsqueeze(0) * (hi - lo)        # (B, D)
```

Only one hook is required.

- `_intensities_at_queries(query_times, ts) -> (B, Q, D)` returns the raw intensity (before
  termination masking) at arbitrary query times. The base class wraps it in `intensity()` and
  applies the termination mask. A single-query evaluation is computed as
  `_intensities_at_queries(t.unsqueeze(1), ts).squeeze(1)`. The hook is enforced at subclass
  creation.

The example above uses `transform_params() -> Tuple[Tensor, ...]`. For a standalone model this is
an *optional* convention that the classical Hawkes and Baseline models follow to return their
parameters in constrained form; it is not part of the base contract. The baseline and kernel
*modules* of a Hawkes composition are different: there `transform_params()` is abstract (see the
kernel table above).

A closed-form CI hook (`_closed_form_ci`, or the per-interval `_interval_ci`) is optional, but we
strongly recommend it whenever a closed-form integral exists. It is selected by the default
`CIConfig(mode="closed_form")`. Without such a hook, declare numerical integration by overriding
`_default_ci_config()` to return a
`CIConfig(mode="numerical", placement=..., rule=..., n_points=...)`. This is slower, but it is the
only option when the intensity has no closed-form integral.

For neural and transformer-based heads, also consider overriding
`_event_intensities(ts) -> (B, L)`. It lets you compute the intensities of the observed types
directly from the cached encoder output, without materializing the full `(B, L, D)` tensor.

### Public methods and their hooks

The public methods (`likelihood`, `intensity`, `density_joint`, `time_mean`, `sample`, …)
are defined once on the family bases. Each one checks its input, converts native times to
the model's internal units (the same conversion as the event times), shares one cache scope for the whole call, calls
a hook, and converts the result back. A model implements only hooks, which receive and return
**internal (scaled) units**. Defining a public method on a model raises a `TypeError` that
names the hook to implement instead.

| Public method | Intensity family hook | Density family hook |
|---|---|---|
| `intensity(t, ts)` | `_intensities_at_queries(query_times, ts)` (required) | `_hazard_scaled(t, ts)` (optional, diagnostic) |
| `cumulative_intensity(T, ts, T_low)` | `_closed_form_ci` / `_interval_ci`, or a numerical `_default_ci_config()` | — |
| `likelihood` | built from the intensity and Λ hooks | `_event_log_density_sum`, `_log_survival_time_given_mark`, `_log_prob_mark` |
| `loss` | `-likelihood`, or an objective registered with `register_objective` ([Adding an objective](./models.md#training-objectives)) | `-likelihood`, or an objective of `_objective_table()` |
| `density_*`, `prob_mark*`, `survival_time`, `cdf_time` | built from the intensity and Λ hooks | `_log_density_time_given_mark`, `_log_survival_time_given_mark`, `_log_prob_mark` |
| `time_mean` | grid over the predictive density | `_time_mean_scaled(ts)` (required) |
| `time_quantile` | grid or closed-form inverse (`_inverse_marginal_cumulative_intensity`) | bisection on the CDF |
| `sample` | `_sample_inversion` / `_sample_thinning` (override for a closed-form sampler) | `_draw_next(ts, rng)` (required) |
| quadrature of a per-interval hook | `_interval_hook_includes_left_event` (class flag: the hook already conditions on the event at the interval's left end, so the first node needs no right-limit shift) and `_interval_hook_is_positional` (the hook reads interval state by column, so it must see every interval; a class that defines `_interval_intensities` is positional unless it declares otherwise) | — |
| `regularization` | `_regularization(ts)` (optional, default 0) | `_regularization(ts)` |

A new model *family* — a different way to define the likelihood — is a new base class that
sets `_defines_contract = "all"` and defines the public methods itself.
A family without a likelihood sets the class attribute `likelihood_kind = "none"` (the default is `"exact"`):
the trainer then reports the per-event loss instead of a log-likelihood, and `evaluate_tpp` and L-BFGS refuse the
model. A model that cannot condition on a history overrides the property `conditions_on_history`, which
`forecast_samples` reads.

Input value checks (`t >= T_obs`, event types below `D`, `0 <= T_low <= T`) need a host sync
on GPU. Switch them off for the current thread with `torchpp.set_validation(False)` or for a
block with `with torchpp.validation(False):`. `fit()` checks the training and validation data
once before training and then trains without them (`fit(..., validate_every_step=True)` keeps
them on every step). With checks off, an event type `>= D` is an `IndexError` on CPU and a
device-side assert on CUDA.

## 3. Respect the terminating contract

If the model should work with `terminating=True`, **do not inspect the termination state inside
the intensity or CI hooks**. The base class already does the following:

- It multiplies the output of `_intensities_at_queries` by the termination mask in `intensity()`.
- It clamps the per-type upper limit of the closed-form CI hook to `min(T, t_term_d)` (via
  `_effective_T`).
- It inserts the termination times as exact knots in the numerical CI grid.
- It penalizes sequences with a repeated **predictable** type inside `likelihood` by setting their
  positive term to $-\infty$. Context (read-only) types, declared via `context_types`, are outside
  the competing-risks set. They may repeat, they are never suppressed after they occur, and they
  never enter the survival competition. The role mask is applied first, and termination then acts
  within the predictable subset.

If your model really changes its functional form under termination (which is rare), document
this clearly and add tests in `tests/models/test_terminating_values.py`.

## 4. Register the new model

In your own code, you register the class with `register_model`.

```python
import torch
import torch.nn.functional as F
import torchpp
from torch import nn

@torchpp.register_model("my_tpp", description="My TPP")
class MyTPP(torchpp.IntensityBasedTPP):
    def __init__(self, D, *, num_basis=8, seed=None, terminating=False, time_scale=1.0,
                 token_roles=None, ci_config=None, sampling_config=None):
        super().__init__(D, seed=seed, terminating=terminating, time_scale=time_scale,
                         token_roles=token_roles, ci_config=ci_config,
                         sampling_config=sampling_config)
        self.num_basis = num_basis  # a model with an architecture dataclass reads it in its layers
        self.raw_mu = nn.Parameter(torch.zeros(D))

    def _intensities_at_queries(self, query_times, ts):
        B, Q = query_times.shape
        return F.softplus(self.raw_mu).view(1, 1, -1).expand(B, Q, -1)

    def _closed_form_ci(self, ts, T_low, T):
        hi = self._effective_T(T, ts)
        lo = self._effective_T(T_low, ts) if T_low is not None else 0.0
        return F.softplus(self.raw_mu).unsqueeze(0) * (hi - lo)

model = torchpp.create_model("my_tpp", D=3)
```

The default builder calls
`MyTPP(D, terminating=..., seed=..., time_scale=..., token_roles=...)`. A model with its own
settings declares an architecture dataclass and a builder that reads it.

```python
from dataclasses import dataclass
from torchpp.training.arch import IntensityArchConfig

@dataclass
class MyTPPArch(IntensityArchConfig):
    num_basis: int = 8

torchpp.register_model(
    "my_tpp_arch", MyTPP, config_cls=MyTPPArch,
    build=lambda arch, ctx: MyTPP(ctx.D, num_basis=arch.num_basis, **ctx.kw),
)
model = torchpp.create_model("my_tpp_arch", D=3, arch={"num_basis": 16})
```

The `arch:` section in YAML then accepts exactly these fields, plus the shared `seed`, `ci` and
`sampling`. `ctx.baseline_spacing(section)` and `ctx.knot_gaps(section, num_knots)` convert knot
sections into spacings that are scaled by the dataset statistics, as in the built-in models. The
model then works with `create_model`, with `save_model` / `load_model` (constructor arguments are
recorded automatically) and with the command line, for example
`python train.py -c default_fit -c data/taxi model_module=my_pkg.my_tpp model_type=my_tpp
training_preset=classical`. `model_module` is imported before the config is validated, and a
model without a preset needs `training_preset`.

### A built-in model

A model that ships with the library touches these files:

1. [`torchpp/training/registry.py`](../torchpp/training/registry.py): one entry in `MODEL_REGISTRY`
   with the class, a one-line description, its architecture dataclass, a builder
   (`(arch, ctx) -> model`) and a run-name rule. `create_model`, the list of valid `model_type`
   values and the config validation are derived from it.
2. [`torchpp/training/arch.py`](../torchpp/training/arch.py): the architecture dataclass (reuse a
   section such as `BaselineKnotsConfig` where it fits).
3. [`configs/model/<name>.yaml`](../configs/model/): the `-c model/<name>` preset. It sets
   `model_type`, the `arch:` fields and `training_preset` (`classical`, `neural` or `generative`,
   the file in `configs/training/` that `train.py` uses), for example:

   ```yaml
   # configs/model/my_tpp.yaml
   model_type: my_tpp
   training_preset: classical

   arch:
     num_basis: 8                # the fields of the model's architecture dataclass
   ```

   Where a YAML value differs from the dataclass default, add the model to `PINNED` in
   [`tests/unit/test_preset_defaults_pinned.py`](../tests/unit/test_preset_defaults_pinned.py): the
   test fails until the difference is declared.
4. [`tests/helpers.py`](../tests/helpers.py): a small configuration of the model in `_BUILDERS`.
   Importing the helpers fails until every registered model has an entry, and the parametrized
   test matrix then covers the new model.
5. [`torchpp/tpp/__init__.py`](../torchpp/tpp/__init__.py): export the class if it is user-facing
   (`torchpp` re-exports everything in `torchpp.tpp.__all__`).
6. [`docs/models.md`](./models.md) and the [API reference](./api_reference.md): a table row and the
   signature.

## 5. Test it

The parametrized model tests take their list of models from the registry, so a new registry entry
with its `_BUILDERS` configuration is covered automatically. The full matrix is large, so we
recommend running the targeted files with `-k`.

```bash
# Smoke + likelihood / CI consistency
pytest tests/contract/test_model_contract.py -k "my_tpp" -v
pytest tests/contract/test_intensity_consistency.py -k "my_tpp" -v

# Terminating behaviour, if applicable
pytest tests/models/test_terminating_values.py -k "my_tpp" -v

# If you added new spline / kernel infrastructure
pytest tests/unit/intensity/test_spline_kernel.py -v
```

For neural heads, also run the targeted tests for neural models and simultaneous events
(`tests/models/test_neural_simultaneous.py`). The generic matrix does not exercise the
causal-cache lookup carefully.

## 6. Numerical-stability checklist

- Clamp intensities before they are passed to `log`. The base class already does this in the
  positive term of `likelihood`.
- Initialize unconstrained parameters with `inverse_softplus`, so that `softplus(raw)` starts at
  a meaningful value.
- For an analytical CI that involves exponentials of large arguments, prefer `expm1` / `log1p`
  and clamp the arguments before the exponential to avoid overflow.
- For any new spline or piecewise-constant component, look at how `LinearSpline` and
  `PiecewiseConstant` handle inf-times-zero cases before writing your own.

## 7. Document it

- Add a short entry to [`docs/models.md`](./models.md) that describes the model in one sentence
  and points to the class.
- If the change introduces broader infrastructure, such as a new module type or a new dataset
  loader, add a note under `docs/` and link it from [`docs/index.md`](./index.md).

## Adding an objective

A training objective for intensity-based models is a function registered with `register_objective`;
[Models → Training objectives](./models.md#training-objectives) has the recipe, the units of the
returned loss and the hooks (`prepare`, `check_batching`, `validate`). A density family with
objectives of its own overrides `_objective_table()`.

## Adding a dataset

A dataset is a `TPPDataset` subclass that is registered under a `dataset_type` string, in the
same way as the models are registered. This takes two steps.

1. Subclass `TPPDataset` ([`torchpp/data/base_dataset.py`](../torchpp/data/base_dataset.py)) and
   implement the classmethod `load(cls, cfg, root, split) -> TPPDataset`. It receives the
   `dataset:` config dict, the `$TORCHPPDATA` root and the split name (`"train"` / `"val"` /
   `"test"`). It returns a dataset whose `__getitem__` yields `MVEventData` items with times in
   **raw native units**. The model owns the time normalization, so do not pre-scale the times
   (see [Architecture → Time units](./architecture.md#time-units)). Declare the fixed properties
   of the data and the task as ClassVars (`num_event_types` may also be a property that reads the loaded
   data, as in [Data → Your own dataset](./data.md#your-own-dataset)).
   - `num_event_types` and `terminating` give the vocabulary size `D` and whether each type
     occurs at most once.
   - `default_token_roles` (`TokenRoles`) specifies whether sequences carry a real origin
     (`has_origin`), which types are context types (read but never predicted) and which types the
     evaluation ignores. The type lists can be overridden per run via `dataset.context_types` and
     `dataset.ignored_types` ([Notation → Token roles](./notation.md#token-roles)).
   - `cfg_keys` (a frozenset) lists the `dataset.*` keys that the dataset accepts. Any other key
     raises an error; an empty `cfg_keys` accepts any key.

2. Register it with the `@register_dataset("<name>")` decorator
   ([`torchpp/data/registry.py`](../torchpp/data/registry.py)). The name
   becomes the `dataset_type` string that `load_split` dispatches on. A `data/<name>.yaml` preset
   can then select the dataset with `dataset_type: <name>`, together with the `dataset:` block
   that its `load()` expects.

[`BenchmarkDataset`](../torchpp/data/benchmark_data.py) is a worked example.
[Data → Your own dataset](./data.md#your-own-dataset) shows a minimal one and explains how
`train.py` finds it.

## Common pitfalls

- Returning shape `(B, Q)` from `_intensities_at_queries` instead of `(B, Q, D)`. The base class
  strictly expects per-type intensities.
- Inspecting the termination state in subclass code. This is the job of the base class, and doing
  it a second time masks the intensity twice.
- Registering the model without a test configuration. Importing `tests/helpers.py` fails until
  `_BUILDERS` has an entry for every registered model.
- Skipping `inverse_softplus` for initialization. Setting `raw_mu = 0.1` gives
  `softplus(0.1) ≈ 0.74`, not `0.1`.
- Implementing the CI by numerical quadrature when an analytical form exists. The effect is
  subtle, but it adds a 2-10× cost during training, and the gradients through the trapezoidal
  grid are noisier.

# Model catalog

Every model can be selected in a YAML config by its `model_type` string, or constructed in
Python by importing its class. The registry in
[`torchpp/training/registry.py`](../torchpp/training/registry.py) defines every `model_type`
together with its class, description and builder. `VALID_MODEL_TYPES` and `create_model` are
derived from it. `hawkes` is accepted as a short alias of `const_exp_hawkes`.

The Λ column reports how the model computes the cumulative intensity Λ by default.
"Analytical" means that $\Lambda(t)$ has a closed form, and "numerical" means that it is
computed by quadrature (see
[Architecture](./architecture.md#numerical-vs-closed-form-cumulative-intensity)).

Classical models are named `<baseline>_<kernel>_hawkes`, or `<baseline>_poisson` if they have
no kernel. The baselines are `const`, `loglinear`, `spline` and `piecewise`, and the kernels are
`exp`, `spline`, `piecewise`, `mlp` and `mlpspline`. The prefix `inhibitive_` marks models that
apply the positivity map to the sum of baseline and kernel. Neural heads on the shared
transformer encoder are named `neural_<head>`, and published architectures use their acronym.

## Which model to use

All models support terminating sequences (`terminating=True`) and both origin settings. The cost
is relative and assumes the same sequence length. "Low" means that training takes seconds to
minutes on a CPU, and "high" means that realistic data needs a GPU.

| Family | Example `model_type` | Depends on history | Inhibition | Closed-form Λ | Cost | Use when |
|---|---|---|---|---|---|---|
| Poisson | `poisson`, `spline_poisson` | no | no | yes | low | a lower bound, or rates that change only with time |
| Additive Hawkes | `const_exp_hawkes`, `spline_spline_hawkes` | yes, pairwise | no | yes | low–medium | events trigger later events, and you want readable kernels and a branching matrix |
| Inhibitive Hawkes | `inhibitive_spline_spline_hawkes` | yes, pairwise | yes | no (quadrature) | medium | some event types make others less likely |
| Neural, closed-form head | `neural_spline`, `neural_log_linear` | yes, learned | yes | yes | medium | interactions beyond pairwise, with an exact likelihood |
| Neural, numerical head | `thp`, `sahp`, `neural_mlp` | yes, learned | yes | no (quadrature) | medium–high | comparison with published transformer TPPs |
| Recurrent, closed-form head | `rmtpp`, `fullynn` | yes, learned | yes | yes | low–medium | a classic recurrent baseline with an exact likelihood |
| Recurrent / attention | `nhp`, `attnhp` | yes, learned | yes | no (quadrature) | high | comparison with NHP / AttNHP |
| Neural ODE (experimental) | `odetpp` | yes, learned | yes | no (quadrature) | high | a latent state with learned continuous dynamics between events |
| State-space (experimental) | `s2p2` | yes, learned | yes | no (quadrature) | medium–high | long histories with a latent state that decays in closed form between events |
| Linear-cost encoders | `mamba_hawkes`, `local_thp` | yes, learned | yes | no (quadrature) | medium (linear in the sequence length) | long event histories with a state-space or sliding-window encoder |
| Attentive Hawkes (experimental) | `anhn` | yes, learned | yes | no (quadrature) | medium (quadratic in the sequence length) | comparison with the attentive neural Hawkes network of Xue et al. |
| Density-based | `intensity_free`, `quantile_tpp` | yes, learned | yes | density instead of Λ | low–medium | fast, flexible next-event times when no intensity is needed; `quantile_tpp` also gives closed-form quantiles and prediction intervals |
| Generative (experimental) | `add_thin`, `eventflow`, `edit_tpp`, `point_set_diffusion`, `ufm_tpp` (marked, fixed-count) | yes, as a conditioning window | n/a | no likelihood | high | comparison with published diffusion and flow-matching baselines on unmarked data |

"Inhibition" means that an event can lower the intensity of another type. Hawkes models are
interpretable (see [Reading a fitted model](#reading-a-fitted-model)). Neural models are more
flexible but have no readable parameters.

## Poisson processes

| `model_type` | Class | Λ | Intensity |
|---|---|---|---|
| `poisson` | `PoissonProcess` | analytical | $\lambda_d(t) = \mu_d$ |
| `loglinear_poisson` | `LogLinearPoissonProcess` | analytical | $\lambda_d(t) = \exp(a_d + b_d t)$ |
| `spline_poisson` | `SplinePoissonProcess` | analytical | linear spline over positive knot heights (`arch.baseline.num_knots` knots) |
| `piecewise_poisson` | `PiecewisePoissonProcess` | analytical | piecewise-constant over `arch.baseline.num_knots` time bins |

Defined in [`torchpp/tpp/baseline.py`](../torchpp/tpp/baseline.py).

## Hawkes processes

A Hawkes intensity is the sum of a baseline and a kernel (Hawkes, 1971):

$$\lambda_d(t) = \mu_d(t) + \sum_{i: t_i < t} \phi_{d, m_i}(t - t_i),$$

where $\phi_{d,j}$ is the effect of a type-$j$ event on the intensity of type $d$.
The exponential kernel is $\phi_{d,j}(\Delta t) = \alpha_{d,j}\,\beta_{d,j}\,e^{-\beta_{d,j}\Delta t}$.
Here $\alpha_{d,j} \ge 0$ is the expected number of type-$d$ events that one type-$j$ event
triggers, and $1/\beta_{d,j}$ is how long the effect lasts. Spline and piecewise-constant kernels
replace this shape with a flexible one over `arch.kernel.num_knots` knots. All `(D, D)` arrays
are indexed `[target d, source j]`.

Every Hawkes model is `HawkesProcess(baseline, kernel, D, *, link=None)` with one
[`BaselineIntensityModule`](../torchpp/modules/intensity.py) and one
[`KernelIntensityModule`](../torchpp/modules/intensity.py). Λ is analytical when both modules
support it. The named classes below fix a pair. Any other pair works directly with
`HawkesProcess` ([Extending](./extending.md#1-decide-what-to-subclass)).

| `model_type` | Class | Λ | Baseline + kernel |
|---|---|---|---|
| `const_exp_hawkes` | `ConstBaselineExpKernelHawkesProcess` | analytical | constant $\mu_d$ + exponential kernel |
| `loglinear_exp_hawkes` | `LogLinearBaselineExpKernelHawkesProcess` | analytical | $\mu_d(t) = \exp(a_d + b_d t)$ + exponential kernel |
| `spline_exp_hawkes` | `SplineBaselineExpKernelHawkesProcess` | analytical | spline baseline (`arch.baseline.num_knots` knots) + exponential kernel |
| `piecewise_exp_hawkes` | `PiecewiseBaselineExpKernelHawkesProcess` | analytical | piecewise-constant baseline (`arch.baseline.num_knots` bins) + exponential kernel |
| `const_spline_hawkes` | `ConstBaselineSplineKernelHawkesProcess` | analytical | constant baseline + spline kernel (`arch.kernel.num_knots` knots) |
| `const_piecewise_hawkes` | `ConstBaselinePiecewiseKernelHawkesProcess` | analytical | constant baseline + piecewise-constant kernel (`arch.kernel.num_knots` bins) |
| `spline_spline_hawkes` | `SplineBaselineSplineKernelHawkesProcess` | analytical | spline baseline + spline kernel |

Inhibitive variants allow negative kernel values and apply a positivity map, the *link*, to
$\mu(t) + \sum \phi$. It is set with `link=` in Python and `arch.link` in configs (`softplus`,
`relu` or `exp`, see [`hawkes.py::VALID_LINKS`](../torchpp/tpp/hawkes.py)). `clamping_fn` is a
deprecated alias. With the link, the integral is no longer decomposable, so Λ is numerical.

| `model_type` | Class | Λ | Baseline + kernel |
|---|---|---|---|
| `inhibitive_const_exp_hawkes` | `InhibitiveConstBaselineExpKernelHawkesProcess` | numerical | constant + exponential |
| `inhibitive_spline_exp_hawkes` | `InhibitiveSplineBaselineExpKernelHawkesProcess` | numerical | spline + exponential |
| `inhibitive_spline_spline_hawkes` | `InhibitiveSplineBaselineSplineKernelHawkesProcess` | numerical | spline + spline |

The two models with MLP kernels are experimental. Their kernel is a small MLP of the
source-type embedding (and of a sinusoidal encoding of the elapsed time), and they have no
history encoder. These models pass the shared contract tests but have not been benchmarked.

| `model_type` | Class | Λ | Kernel |
|---|---|---|---|
| `inhibitive_spline_mlp_hawkes` | `InhibitiveSplineBaselineMLPKernelHawkesProcess` | numerical | MLP of `[type embedding; sin(Δt)]` |
| `inhibitive_spline_mlpspline_hawkes` | `InhibitiveSplineBaselineMLPSplineKernelHawkesProcess` | numerical | spline in Δt whose knot heights an MLP predicts from the type embedding |

Defined in [`torchpp/tpp/hawkes.py`](../torchpp/tpp/hawkes.py).

### Reading a fitted model

All values are in native time units and indexed `[target d, source j]`.

```python
model.baseline_values(t)    # (Q, D)     μ_d(t)
model.kernel_values(dt)     # (Q, D, D)  φ_{d,j}(Δt)
model.branching_matrix()    # (D, D)     ∫ φ_{d,j}: expected type-d events triggered by one type-j event
```

For the exponential kernel $\phi_{d,j}(\Delta t) = \alpha_{d,j}\beta_{d,j} e^{-\beta_{d,j}\Delta t}$,
the branching matrix is $\alpha$. For inhibitive models, these values are the signed terms inside
the positivity map and not rates, and the branching matrix is their signed integral. Kernels
without a closed-form integral (MLP) need `branching_matrix(t_max=...)`. The Poisson models only
have `baseline_values`.

### Fitting by EM

`fit_hawkes_em` fits `const_exp_hawkes` by the branching-structure EM (Veen & Schoenberg 2008; Lewis & Mohler 2011) instead of gradient descent. Each iteration is closed form: the E-step gives every event the posterior probability of being an immigrant or the child of each strictly earlier event, and the M-step sets $\mu_d$ to the immigrant count over the observation time and $\alpha_{d,k}$ to the expected number of type-$d$ children of type-$k$ events over the exact kernel compensator $\sum_j (1 - e^{-\beta(T - t_j)})$ (finite windows and `T_obs` are respected; without an origin the first event is conditioned on, as in `model.likelihood`).

```python
model = create_model("const_exp_hawkes", D=3, terminating=False, seed=0).double()
out = fit_hawkes_em(model, sequences, num_iters=200)   # fits in place
out["history"], out["iterations"], out["converged"]    # log-likelihood per iteration (native units)
model.branching_matrix()                               # fitted alpha
```

The decay rates $\beta$ stay at their current values unless `fit_beta=True`, which updates each $\beta_{d,k}$ separately by a one-dimensional search on the expected complete-data log-likelihood. The search is a shrinking log-grid (6 rounds, finest step about $10^{-4}$ in $\log\beta$), so this update is a generalised EM step and not the exact M-step; EM then stalls slightly short of the optimum (about $6\cdot10^{-4}$ relative in $\beta$ and $10^{-6}$ nats in the log-likelihood in the tested case). The log-likelihood is non-decreasing, and a fixed point of the EM is a stationary point of the library's likelihood in $\mu$ and $\alpha$ for fixed $\beta$. The tests check this against the gradient of `model.likelihood` and against L-BFGS, and recovery of the true branching matrix on `simulate_mv_hawkes` data. EM converges linearly; for large data it is a good initialiser for the gradient-based fit.

`fit_hawkes_em` also fits the step kernel (`const_piecewise_hawkes`) and the linear-spline kernel (`const_spline_hawkes`). The kernel is $\phi_{d,k}(s)=\sum_b h_{d,k,b}B_b(s)$ with non-negative basis functions (bin indicators, or hat functions of the knots; Lewis & Mohler 2011, Zhou, Zha & Song 2013). The M-step is $h_{d,k,b}=N_{d,k,b}/\sum_{j:\,m_j=k}\int_0^{T_j-t_j}B_b(s)\,ds$, where $N$ is the expected number of type-$d$ children of type-$k$ parents whose lag is attributed to $B_b$ (exact for bins; for splines the attribution is a second latent variable with posterior proportional to $h_bB_b(s)$). The tail width and knot positions are fixed and `fit_beta` does not apply. The log-likelihood is non-decreasing and the fixed point matches the L-BFGS optimum. `converged` in the result means the per-iteration gain fell below `tol`; EM converges sublinearly (spline kernels most visibly), so use `tol=0` with more iterations or polish with L-BFGS when a tight optimum matters.

### Low-rank Hawkes for many event types

With $D$ in the thousands (diagnosis or medication codes) the $D\times D$ branching matrix of `const_exp_hawkes` is too large to store, fit or interpret. `lowrank_exp_hawkes` (`LowRankExpKernelHawkesProcess`, experimental) restricts it to a non-negative low-rank form:

$$\lambda_d(t) = \mu_d + \sum_{t_i<t} (UV^\top)_{d,m_i}\,\beta\,e^{-\beta(t-t_i)},\qquad U,V\in\mathbb{R}_{\ge0}^{D\times r},$$

with $r$ set by `arch.kernel.rank` (default 8).

- **Non-negative factors.** `U` and `V` go through a softplus, so $\alpha=UV^\top\ge0$: the process stays additive (closed-form cumulative intensity, branching-ratio reading) and the factors read as loadings on $r$ latent groups. A signed `U V^T + b` would need a link and a numerical integral. The price is that a non-negative matrix can have non-negative rank above its rank; `rank=D` removes the restriction.
- **One shared decay rate $\beta$.** The history enters every intensity through the $r$-dimensional state $z(t)=\sum_{t_j<t}V_{m_j}\beta e^{-\beta(t-t_j)}$, so $\lambda_d(t)=\mu_d+U_d\cdot z(t)$. A scan over the events gives the intensity at every event in $O(Nr)$ time and memory per sequence, with $O(Dr)$ parameters and no $D\times D$ tensor. A decay per source type (or pair) needs one state per distinct rate, $O(ND)$ or more, so it is not offered; the cost is a single time scale for all type pairs. Fit heterogeneous time scales with `const_exp_hawkes` on a smaller vocabulary.
- **Readout.** `model.branching_factors()` returns `(U, V)`, each `(D, rank)`. `model.branching_matrix()` and `kernel_values` materialise $D\times D$ and `branching_matrix()` raises above `kernel.max_dense_types` (4096). A structure penalty acts on this dense matrix: it forms $UV^\top$ ($O(D^2 r)$ memory, plus an $O(D^3)$ SVD for `"nuclear"`), so `set_structure_penalty` raises for $D$ above that limit. The $O(Nr)$ cost and the absence of a $D\times D$ tensor hold for the likelihood and intensities only.

```python
model = create_model("lowrank_exp_hawkes", D=5000, arch={"kernel": {"rank": 16}}, seed=0)
U, V = model.branching_factors()   # (5000, 16) each
```

The intensities, cumulative intensity and interval integrals agree with `const_exp_hawkes` (same $\alpha$ and $\beta$) to 1e-10 in float64 when `rank = D`. `fit_hawkes_em` does not apply to it.

## Covariates

Sequences can carry static covariates (`MVEventData.covariates`, see [Data](./data.md)). Two
models use them, both Cox-type: the covariates scale the baseline intensity by a constant factor,

$$\mu_d(t \mid x) = \mu_d(t)\,\exp(x^\top \beta_d),$$

so a closed-form cumulative intensity stays closed-form. `x` is the encoded covariate vector of
the sequence: numeric covariates are standardised, categorical ones are coded against level 0.
A sequence without covariates has `x = 0` (the reference subject), and `beta` starts at zero, so
a freshly built model equals its base model. The kernel of the Hawkes variant is not affected.

| `model_type` | Class | Λ | Intensity |
|---|---|---|---|
| `cov_poisson` | `CovariatePoissonProcess` | analytical | $\mu_d\,e^{x^\top\beta_d}$ |
| `cov_const_exp_hawkes` | `CovConstBaselineExpKernelHawkesProcess` | analytical | $\mu_d\,e^{x^\top\beta_d}$ + exponential kernel |

The covariates are configured in `arch.covariates`:

```yaml
model_type: cov_poisson
arch:
  covariates:
    fields:
      - {name: age, kind: numeric}
      - {name: sex, kind: categorical, num_categories: 2}
    standardize: true   # mean and std from the training data (DatasetStats)
    missing: error      # or zero: NaN -> 0 in the encoded space (numeric; the training mean only when standardised with fitted statistics) or the all-zero row (categorical: the reference level; under onehot coding no level)
```

In Python, build a `CovariateEncoder([CovariateField("age"), CovariateField("sex", "categorical",
num_categories=2)])`, call `encoder.fit_standardization(train_sequences)` (or pass a `DatasetStats` of the training split; without it the covariates are used unstandardised), and pass it as `covariates=`. With standardisation the reference subject `x = 0` is a sequence at the training mean of every numeric covariate and at level 0 of every categorical one, so `mu` and `baseline_values` describe that subject. With `standardize: false`, or when the model is built without covariate statistics, a missing numeric value under `missing: zero` becomes a raw 0, which is not the mean. A covariate configured on the model but absent
from a batch that does carry covariates raises a `KeyError`; a batch without covariates is treated
as `x = 0`. A categorical covariate is stored as a `(1,)` tensor holding the integer level. The
coefficients are `model.baseline.beta` `(out_dim, D)`; `model.baseline.coefficients(native=True)`
divides them by the covariate standard deviations, and `model.baseline.covariates.column_names()`
labels the rows. Sampling and forecasting condition on the covariates of the history they are given. In float32 the event term underflows when $x^\top\beta$ is below about $-87$ (a relative hazard under $10^{-38}$): the log-likelihood saturates and its gradient is exactly zero; float64 is exact. This lies far outside any fit on standardised covariates.

Any baseline can be wrapped with `CovariateBaseline(base, encoder)` and used in a
`HawkesProcess`. Defined in
[`torchpp/modules/covariates.py`](../torchpp/modules/covariates.py).

### Covariates in neural models (experimental)

`GRUEncoder(..., covariates=encoder)` starts the GRU from a covariate-dependent state: the initial
hidden state of layer $k$ is $h_0^{(k)} = \tanh(W_k z + b_k)$, with $z$ the encoded covariates of the
sequence ($z = 0$ without covariates). With `has_origin=True` the origin position is $h_0$ of the
last layer. $W$ and $b$ (`encoder.h0_weight`, `encoder.h0_bias`) start at zero and the other
parameters keep their seeded values, so a freshly built model equals the covariate-free one
exactly. The covariates then reach the intensity only through the recurrent state; unlike a Cox
factor, their effect on later events is not constrained to persist.

| `model_type` | Class | Λ | Head |
|---|---|---|---|
| `cov_rmtpp` | `RMTPPProcess` | analytical | RMTPP head on a covariate GRU |
| `cov_intensity_free` | `IntensityFreeProcess` | density instead of Λ | log-normal mixture on a covariate GRU |

Configure them with `arch.covariates` as above, plus `arch.encoder` (`n_embd`, `n_layers`,
`dropout`) of the GRU; `cov_intensity_free` needs `arch.encoder.type: gru`.

## Neural TPPs on the shared transformer encoder

A neural TPP is `NeuralTPP(encoder, head)`. The encoder turns the history after each
event into a state, and an [`IntensityHead`](../torchpp/modules/nn/heads.py) turns the state into
$\lambda_d$ on the following interval, as a function of $\tau$, the time since that event. Any
encoder works with any head ([Extending](./extending.md#1-decide-what-to-subclass)). The models
below use the transformer encoder ([`torchpp/modules/nn/`](../torchpp/modules/nn/)) with a fixed
head. You can construct them with a `TransformerConfig`, or with `D=` to use the default encoder
sizes.

| `model_type` | Class | Λ | Head |
|---|---|---|---|
| `neural_poisson` | `NeuralPoissonProcess` | analytical | constant $\lambda_d$ per inter-event interval |
| `neural_log_linear` | `NeuralLogLinearProcess` | analytical | $\lambda_d(\tau) = \exp(a_d + b_d \tau)$ |
| `neural_spline` | `NeuralSplineProcess` | analytical | linear spline in $\tau$ over positive knot heights, `arch.head.num_bins` knots |
| `neural_piecewise_constant` | `NeuralPiecewiseConstantProcess` | analytical | piecewise-constant in $\tau$, `arch.head.num_bins` bins |
| `neural_mlp` | `NeuralMLPProcess` | numerical | MLP of the encoder state and $\tau$ |
| `thp` | `THPProcess` | numerical | Transformer Hawkes Process head (Zuo et al., 2020) |
| `sahp` | `SAHPProcess` | numerical | Self-Attentive Hawkes Process head (Zhang et al., 2020) |

The THP and SAHP heads use a scaled-softplus intensity with a numerical Λ, and they run on the
shared TorchPP transformer encoder. The THP head follows EasyTPP: the current-interval term is
$w_d \tau$ with $\tau = t - t_i$. The paper's eq. 6 uses $\alpha (t - t_j)/t_j$ and the authors' code
divides by $(t_j + 1)$ with one scalar $\alpha$, so there the slope shrinks as absolute time grows. Here it
does not, and the slope is learnable through $w_d$, so a change of time unit is absorbed. Λ is a 100-node trapezoid (see
[Hyper-parameters](#hyper-parameters)); the authors' THP code uses 100 and their SAHP code 20 uniformly
random nodes per interval.

Defined in [`torchpp/tpp/neural.py`](../torchpp/tpp/neural.py).

### No-history state and origin regimes

Neural models have no learned prior parameter. Instead, the state before any event has been
seen comes from the data.

- With an origin (`has_origin=True`), the encoder emits a state at time 0, the first real event is
  scored, and the gap `[0, t_first]` is modeled. NHP and AttNHP process a learned `<bos>` event at
  time 0. In NHP the `<bos>` event (embedding row `D`) enters the continuous-time LSTM cell from
  the zero state, as in Mei & Eisner's code. The intensity on `[0, t_first]` is the readout of the
  state decaying from that right limit, and the first event's update starts from the decayed state.
  The transformer encoder (the `neural_*` heads, `thp`, `sahp`, and `intensity_free`/`quantile_tpp` with
  `encoder.type: transformer`) and `attnhp` also process a learned `<bos>`. The GRU encoder starts from zeros (with
  covariates: the covariate h0), `odetpp`, `mamba_hawkes` and `local_thp` from a zero column, and `s2p2` from its
  learned initial state.
  `arch.encoder.bos_event: false` gives NHP a zero start with a constant intensity before the
  first event; checkpoints whose arch lacks the field load with it set to `false`.
- Without an origin (`has_origin=False`, as for the benchmark datasets), the first event *is*
  the origin. It is conditioned on but not scored, so the likelihood begins at the second
  event. The no-history column is neither scored nor integrated.

`has_origin` is a property of the dataset and applies to every model. Likelihoods are
therefore comparable within one regime but not across the two. See
[Notation → Origin](./notation.md#origin-first-event-conditioning) and
[Notation → Token roles](./notation.md#token-roles).

## Other neural TPPs

| `model_type` | Class | Λ | Model |
|---|---|---|---|
| `intensity_free` | `IntensityFreeProcess` | density | log-normal mixture over the inter-event time + categorical mark head (Shchur et al., 2020) |
| `quantile_tpp` | `QuantileTPP` | density | Quantile TPP (Ben Taieb, 2022): the quantile function of the inter-event time is a monotone rational-quadratic spline (`arch.head.num_bins` bins up to probability `arch.head.tail_start`) with an exponential tail that matches value and slope at the last knot, so the CDF reaches 1. The CDF is the closed-form inverse of the spline, the density is $1/Q'(F(\tau))$ and sampling evaluates $Q$ at a uniform draw. The mark is a categorical independent of the time given the history, as in `intensity_free` (the paper treats unmarked processes). The parametrisation adds a learned last knot height $y_K$ (the paper leaves it unspecified) and scales the knot derivatives by the mean slope $y_K/x_K$ instead of using a softplus in absolute units, which makes it equivariant under a rescaling of time. `time_quantile` is evaluated in closed form. Trained by likelihood by default; the paper's CRPS objective is `objective="crps"` (the spline integrals use Gauss-Legendre quadrature, see Training objectives). The authors' released experiments (RQS-QF) fit the spline on $\log(1+\tau)/\hat\sigma$ and map back with $\tau = \exp(\hat\sigma q) - 1$, which gives a power-law tail in $\tau$, and train it with a 100-point trapezoid CRPS. This implementation follows the paper text (spline and exponential tail directly on the scaled $\tau$), so it reproduces the equations but not the released experiments. Same encoder options as `intensity_free` |
| `rmtpp` | `RMTPPProcess` | closed form | Recurrent Marked TPP (Du et al., 2016): GRU encoder on event types and log inter-event times, ground intensity $\exp(v^\top h_i + b + w\,(t - t_i))$ times a type softmax $p(d \mid h_i)$; $w$ is one learnable scalar. The paper uses a plain RNN. `SharedSlopeHead` is a variant with per-type rates $\exp(v_d^\top h_i + b_d + w\,\tau)$ and one shared slope, for use with `NeuralTPP` |
| `fullynn` | `FullyNNProcess` | closed form | FullyNN (Omi, Ueda & Aihara, 2019), marked variant: GRU encoder, per type a network $\Phi_d(h_i, \tau) = \sum_k \mathrm{softplus}(a_{dk}) \tanh(z_{dk}(h_i) + \mathrm{softplus}(b_{dk})\,\tau) + \mathrm{softplus}(c_d)\,\tau$ that is increasing in $\tau$. The cumulative intensity is $\Phi_d(h_i, \tau) - \Phi_d(h_i, 0)$ and the intensity its derivative; the linear term makes the next event certain. This implementation differs from the paper in five ways: the encoder is a GRU over the full history on log inter-event times plus a type embedding (the paper and its code use a tanh RNN over the last $d$ standardised log intervals, times only); the monotone network has one hidden layer, with the history only shifting its pre-activations; the network is per type, so marks are modelled (the paper models times only), $\Phi_d(h_i, 0)$ is subtracted so that $\Lambda_d(0) = 0$ holds by construction, and the linear term is added so that $\Lambda_d \to \infty$. `arch.head.n_hidden` sets $K$ |
| `nhp` | `NHPProcess` | numerical | Neural Hawkes Process, continuous-time LSTM (Mei & Eisner, 2017) |
| `attnhp` | `AttNHPProcess` | numerical | Attentive Neural Hawkes Process, continuous-time attention (Yang et al., 2022) |
| `odetpp` | `ODETPPProcess` | numerical | Neural-ODE TPP (experimental), see below |
| `s2p2` | `S2P2Process` | numerical | State-space point process (experimental), see below |
| `mamba_hawkes` | `MambaHawkesProcess` | numerical | Mamba Hawkes Process (Dai et al., 2024), see below |
| `local_thp` | `LocalTHPProcess` | numerical | THP intensity on a sliding-window attention encoder, see below |
| `anhn` | `ANHNProcess` | numerical | Attentive Neural Hawkes Network (experimental), see below |

`nhp` is the neural Hawkes process of Mei & Eisner (2017) on the continuous-time LSTM, adapted from EasyTPP; with `has_origin=False` it equals EasyTPP's NHP, and cell and decay equal the original code. Two differences from the paper and the original code. (1) The readout $\lambda_d = \mathrm{softplus}_\beta(W h(t) + b)_d$ has a bias $b$, inherited from EasyTPP; the paper's eq. 4a and the original `W_alpha` have none. (2) $\Lambda$ is a fixed 100-node trapezoid per interval, as in EasyTPP; the original code draws uniform Monte Carlo times over the whole window (10 per event). With `has_origin=True` a `BOS` event (type-embedding row $D$) enters the cell from the zero state at $t=0$, as in the original code, so $\lambda$ on $[0, t_1]$ is the readout of the decaying state and the first event starts from the decayed state; `arch.encoder.bos_event: false` gives the zero start (a constant $\lambda = \mathrm{softplus}_\beta(b)$ on $[0, t_1]$ and $\bar c = 0$ at the first event). Without an origin the first event is conditioned on, as in EasyTPP.

`attnhp` follows the authors' fast code (and EasyTPP) with identical outputs in float64. Differences from it: (1) an event attends to every event with time $\le$ its own, including later events of a tie, whereas the original masks by index; this is causal, but it changes the event representations that later queries read (the tied target itself is predicted from strictly earlier events). (2) The `<bos>` type embedding is a free parameter, while the original uses $\tanh(\mathrm{Emb}[\mathrm{bos}])$; the two agree at initialisation. (3) $\Lambda$ is a fixed 100-node trapezoid, whereas the original draws 100 uniform Monte Carlo times per interval and EasyTPP defaults to Monte Carlo. Its per-head stacks follow the authors' code, not the paper's eq. 1 (no "+1" denominator, one type-agnostic query).

`odetpp` carries a latent state $h$ that follows a learned autonomous ODE $\mathrm{d}h/\mathrm{d}s = f(h)$
between events and is updated by a GRU cell with the event-type embedding at each event. The
intensity after event $i$ is $\lambda_d(t) = \mathrm{softplus}_\beta(W\,h(t - t_i))_d$ (`arch.head.readout=mlp`
replaces $W$ by a small MLP), so it is continuous inside an interval and jumps at events. The
flow is fixed-step RK4 with $\lceil \tau / \texttt{max\_step} \rceil$ steps per interval, capped at
`max_steps`, in the model's scaled time; intervals longer than `max_step * max_steps` use coarser
steps. $f$ is $\tanh$ of an MLP whose last layer starts at zero, so at initialisation the state is
constant between events. The same flow is used by the encoder and by the head, and the cumulative
intensity is integrated numerically per interval (trapezoid). The idea of a state that flows
between events and jumps at them follows the neural jump ODE/SDE of Jia & Benson (2019) and is related to the ODE-RNN of Rubanova et al. (2019) and to the
neural spatio-temporal point processes of Chen et al. (2021); this implementation is
independent of these, and has not been benchmarked.

Cost: every quadrature point integrates the ODE from the interval's left event, so one interval
costs about `n_points` x (RK4 steps) x 4 MLP passes, unlike the closed-form decay of NHP. Only
rows that still have steps left are integrated, and the default is 20 points per interval. The
encoder runs a Python loop over events with one host sync per interval. Intervals longer than
`max_step * max_steps` scaled time units use steps larger than `max_step`, so there the intensity
(and any forecast or quantile over such horizons) depends on `max_steps` and not only on the ODE.
The step count changes with $\tau$, so the computed $\lambda(\tau)$ has tiny jumps where $\lceil \tau / \texttt{max\_step} \rceil$ changes (the size of the RK4 error; the adaptive solver of the reference code has the same kind of artefact at its tolerance). Two further differences from the reference implementations of Chen et al. and Jia & Benson: the initial state is a fixed zero vector, whereas they learn it (only the readout bias and $f(0)$ adapt to the time before the first event), and there is no kinetic-energy regulariser on the ODE (their code adds one, default strength $10^{-4}$ in the training script).

`s2p2` is the state-space point process of Chang et al. (2025). A stack of latent linear Hawkes layers
holds, per layer, a complex diagonal state $x \in \mathbb{C}^P$ that decays between events as
$x(t) = e^{\Lambda (t - t_i)} x(t_i^+)$ ($\mathrm{Re}\,\Lambda < 0$, HiPPO initialisation) and jumps at an event by
$E m_i$ (event-type embedding $m_i$) plus $B u$ for layers above the first, with $u$ the output of the layer
below. A layer returns $\mathrm{act}(2\,\mathrm{Re}(C x) + D \odot \mathrm{norm}(u)) + u$, and the intensity is
$\lambda_d(t) = \mathrm{softplus}_\beta(W\,u(t))_d$, read from the left-limit states, so the state evolution
between events is closed form and no ODE is integrated. `arch.encoder.input_dependent=true` scales the decay rates
of the interval after an event by $\mathrm{softplus}(W\,\mathrm{norm}(u) + b)$. The states over a history are
computed with a log-step parallel scan. The cumulative intensity is integrated numerically per interval. The
implementation is adapted from the authors' code in EasyTPP (`THIRD_PARTY_NOTICES.md`) and matches its layers
numerically on copied weights (`tests/models/test_s2p2.py`). It covers EasyTPP's default LLH layer with complex
values and `simple_mark`; its integral-forward and integral-backward variants, real-valued states and the
`half_glu` activation are not implemented. The first interval evolves the learned initial state from time 0, and
`has_origin` exposes that state as the no-event column. Unlike EasyTPP, which sets the first time step to 0 and never scores the first event, the initial state sits at time 0 and decays to the first event. It has not been benchmarked here.

Differences from the paper and the authors' configuration (all inherited from EasyTPP's defaults). (1) *Input path.* The paper (eqs. 8 and 12, App. B.4, D.6) feeds the output $u$ of the layer below into the state through the interval, as $A B u\,dt$ with a backward zero-order hold, and all its main experiments use that variant (`int_backward_variant: True` in the authors' and in EasyTPP's shipped model config). TorchPP adds $B\,\mathrm{norm}(u)$ once as a jump at the event, as EasyTPP's default LLH layer does. For the first layer this is the same, since the event input is $E m_i$; for deeper layers it is a different model. (2) *Defaults.* TorchPP uses `act_func=full_glu`, `pre_norm=true`, `post_norm=false`, `input_dependent=false` and `dropout=0`. The paper (eq. 14, App. C.1) and the authors' configuration use GELU, post-norm only, input-dependent ("relative time") decay and dropout 0.1. Set these in `arch.encoder` to approach the paper's setting. (3) *Integral.* The paper and the authors' code estimate $\int\lambda$ with 10 uniformly random points per interval; TorchPP uses a fixed trapezoid in training and evaluation: 20 nodes for a directly built `S2P2Process`, 100 through `create_model('s2p2', ...)` and config runs (`NUMERICAL_CI_POINTS`); `arch.ci.rule=mc_trapezoidal` switches training to random nodes. The HiPPO modes oscillate fast ($|\mathrm{Im}\,\Lambda|$ is about 80, 325 and 1300 at $P=16, 32, 64$), so fixed nodes undersample them; the aliasing error is about 0.5% at 20 nodes and about 0.04% at 100. At initialisation the integral error is below 1%; it is mostly an underestimate of the integral, which is the direction a flexible model could exploit in training.

`mamba_hawkes` is the Mamba Hawkes Process of Dai et al. (2024). The event-type embeddings $x_j$ run through
selective state-space layers $h_j = \bar A_j h_{j-1} + \bar B_j x_j$ with $\bar A_j = \exp(\Delta_j A)$ and the
inter-event time $\Delta_j = t_j - t_{j-1}$ as the step size (`arch.encoder.delta_mode=time`); $B_j$ and $C_j$ are linear in
the input and the input term is discretised with zero-order hold. After event $i$ the intensity is the THP read-out
$\lambda_d(t) = \mathrm{softplus}_\beta(\alpha_d (t - t_i) + (W h_i)_d + b_d)$, integrated numerically per interval. Cost
and memory are linear in the sequence length; the scan is pure PyTorch (a chunked log-step parallel scan, tested against
the sequential recurrence). The Mamba layers around the scan (in-projection, causal depthwise convolution, gate, residual
and norm) follow the Mamba block, not the authors' code (yuyangshen-02/Mamba-Hawkes-Process, which has no licence and was only compared against, commit 1e7adac). `delta_mode=selective` is the
original input-dependent step size, with a $\log\Delta_j$ input so that the history is not blind to time;
`time_selective` scales the inter-event time with a learned gate, a simpler cousin of the paper's adaptive A-MHP,
not its exact gate. Differences from the paper (1, 2) and from the authors' code (3 to 6). (1) With $\Delta_j = 0$ (events with equal times, such as the codes of one visit) the paper's
state neither decays nor takes input, so such an event reaches later positions only through the convolution. The default
`arch.encoder.delta_floor=learned` adds a learned positive per-channel floor $\mathrm{softplus}(c)$ to $\Delta_j$
(initially 0.05, also in the reversed pass of a bidirectional backbone) so that every event enters the state; `none` is
the paper. (2) The paper approximates $\int\lambda$ by Monte Carlo; here it is a trapezoid rule per interval
(`arch.ci.n_points`). (3) The authors' code does not use the raw gap as the step: it uses $\Delta = \mathrm{clamp}(\mathrm{softplus}(\text{gap}), 10^{-3}, 1)$, which stays in $[0.693, 1]$ for non-negative gaps, so its state hardly depends on elapsed time and tied events do enter the state (that code does not have the zero-gap problem of point 1). TorchPP follows the paper's raw $\Delta_j$. (4) The authors' code discretises the input term with Euler ($\Delta B$); TorchPP's default is the paper's zero-order hold, and `arch.encoder.zoh=false` gives Euler. (5) Residual blocks: TorchPP uses pre-LayerNorm with a final LayerNorm, 2 layers and `n_embd=32` by default; the authors use pre-RMSNorm with no final norm, 4 layers and widths of 64 to 512. (6) Training: the paper's eq. 21 and the authors' code add a type cross-entropy and a squared-time-error term from two auxiliary linear heads to the likelihood. TorchPP trains the likelihood only and has no such heads; predictions come from the intensity, so the paper's reported Acc and RMSE are not reproduced. The model was written from the arXiv text. The
parallel scan recomputes each chunk in the backward pass (`checkpoint_scan`), which cuts the training memory of a
long sequence by about 3x. It has not been benchmarked here.

`local_thp` is the THP intensity on a causal sliding-window attention encoder: each event attends to the `window`
events before it (and itself), with blocked computation, so time and memory are linear in the sequence length.
Both encoders are built on the backbones in `torchpp.modules.nn.backbones` (`MambaBackbone`, `LocalAttentionBackbone`),
which work on any `(B, L, d)` embeddings with a padding mask and also run bidirectionally (the second pass reverses each
sequence within its true length), for use in generative models.

`anhn` is the attentive neural Hawkes network of Xue et al. (2021), the variant without the graph
regularizer. An LSTM over the event-type embeddings gives $r_j$ per event. In the interval after event $i$,
$$s_i(t) = \mu_i + \sum_{j \le i} a_{ij}\, r_j\, e^{-\delta_{ij}(t - t_j)},\qquad \lambda_d(t) = \mathrm{softplus}_\beta(W s_i(t) + b)_d,$$
with $\mu_i = \sigma(W_\mu r_i)$, $a_{ij}$ the multi-head attention weights of $r_i$ over $r_1,\dots,r_i$
(summed over the heads, `arch.head.n_heads`, so each row sums to `n_heads`) and $\delta_{ij} = \mathrm{softplus}(W_\delta [r_j ; r_i])$. The
event times enter only through the decay. The intensity is continuous inside an interval and jumps at
events; the cumulative intensity is integrated numerically per interval. Every interval depends on each past
event through its own amplitude and rate, so the head holds $O(L^2 H)$ terms per sequence of $L$ events and
a long sequence is expensive. Before the first event the state is zero, so the intensity is the readout
bias. Two differences from the paper that EasyTPP shares: the paper's attention (eq. 4) is additive,
$\omega = V\tanh(W[h_i;h_j])$, with one weight set normalised to sum to 1, whereas here it is scaled
dot-product multi-head attention, softmax per head and summed over the heads; and the paper sums over
$j = 0..i-1$ (the sum reads ambiguously), whereas here the sum includes $j = i$, so the current event also
contributes its own excitation term.

The implementation is adapted from EasyTPP's `ANHN` (`THIRD_PARTY_NOTICES.md`) and matches its intensities
numerically on copied weights (`tests/models/test_anhn.py`), with three differences. (1) EasyTPP's
`compute_cumsum_dtime` flips the cumulative sum only once, so the elapsed time $t - t_j$ it feeds the decay
is built from later inter-event gaps and its intensity is not causal; the test substitutes the elapsed times
its docstring describes, and TorchPP uses $t - t_j$. (2) EasyTPP's intensity-sampling path skips the output
projection and returns hidden-width vectors; only its likelihood path, which TorchPP follows, is
consistent. (3) EasyTPP allocates `lambda_w` and `lambda_b` (initialised with `xavier_normal_`, which works on
their 2-D shapes) as plain tensors that are neither parameters nor used, and projects the attention values
and a time embedding that never reach the output; none of these exists here. The output nonlinearity is a
per-type softplus with a learnable scale that starts at 1, as in the other numerical heads. It has not been
benchmarked here.

In terminating mode, a type can no longer fire in IntensityFree once it has occurred. Let
$A = \sum_{d \text{ still active}} p(d \mid H)$ be the share of the type distribution on the
active types. The restricted process then has survival $S(\tau)^A$ and time density
$A\,f(\tau)\,S(\tau)^{A-1}$, and the type distribution is renormalized to $p(d \mid H)/A$ over
the active types. This holds because all per-type hazards share the factor $f/S$, so dropping
types scales the total hazard by $A$. $A = 1$ gives the non-terminating model, and $A = 0$
(every type has occurred) means that there is no next event.

`intensity_free` and `quantile_tpp` are [`DensityBasedTPP`]s; the text below describes `intensity_free`, and `quantile_tpp` replaces the log-normal mixture by the spline quantile function and keeps the rest (the terminating mode included). Each is a [`DensityBasedTPP`](./architecture.md#class-hierarchy). Its contract is
computed from an inter-event-time density and a mark head, and no intensity is used on the
contract path. A diagnostic hazard is exposed for plotting only. The encoder is set by
`arch.encoder.type` and is either a GRU (as in Shchur et al.) or the shared transformer. `nhp`
and `attnhp` follow the original models, with the differences listed above. The origins of the code are listed in
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

All three are defined in [`torchpp/tpp/neural.py`](../torchpp/tpp/neural.py).

## Generative (non-autoregressive) models — experimental

`add_thin` (Lüdke et al., NeurIPS 2023), `eventflow` (Kerrigan et al., AISTATS 2026) and `edit_tpp`
(Lüdke et al., ICLR 2026) are published baselines that follow the authors' public code (see
`THIRD_PARTY_NOTICES.md`). They generate a whole event window at once, by diffusion or flow
matching, and train on a simulation loss. They derive from `GenerativeTPP`
([`torchpp/tpp/_generative_family.py`](../torchpp/tpp/_generative_family.py)), a third family next to the intensity and
density families. All three are registered with `experimental=True`.

What they can do:

- Train through `loss` with `fit` / `train.py` (`-c model/add_thin -c data/unmarked_taxi`). The
  trainer reports the per-event validation loss, not a log-likelihood, and `train.py` writes
  `best_val_loss`. The validation loss is a Monte Carlo estimate (random diffusion or flow times),
  so best-model selection by it is noisy; early stopping is off by default.
- Sample with `model.sample(history, rng=..., t_max=..., num_steps=...)`, which returns a
  `Sample`. `num_steps` caps the number of returned events (it does not set the integration
  steps; those are `arch.steps` / `arch.num_steps`). Unconditional models ignore `history` and
  return a whole sequence on `[0, T]`. Forecasting models (`arch.forecast_window` for Add-Thin,
  `arch.horizon` for EventFlow; EdiTPP whenever a history is given) generate the window after the
  last event, or after `start=` / `history.T_obs`, up to the end of their window. A `t_max` beyond
  that window raises `ValueError`; generated events outside the window are dropped.
- Evaluate on samples with `torchpp.evaluation.forecast.forecast_samples` / `forecast_metrics` (the
  forecast `horizon` must not exceed the model's window; a model without a forecast window cannot
  be forecast and `forecast_samples` raises). Paper metrics (MMD, Wasserstein, MAPE
  and others, in the protocol of each paper) are in `torchpp.evaluation.protocols.unmarked`, which needs
  scipy (`pip install "torchpp[protocols]"`; scikit-learn for the `editpp` split and `numba` for EdiTPP are optional and not dependencies).

What they cannot do: `likelihood`, `intensity`, `cumulative_intensity`, `density_*`, `prob_*`,
`survival_time`, `cdf_time` and `time_*` raise `NotImplementedError` naming the model, so
`evaluate_tpp`, `evaluate.py`, `run_benchmark`, the goodness-of-fit tools and L-BFGS do not apply. They are
unmarked (`D = 1`) (except `ufm_tpp`, below), not terminating, work in native time units (`time_scale` plays no role) and
expect sequences observed on a shared window `[0, T]`; `arch.t_max` and `arch.n_max` /
`arch.max_len` default to the largest observation window and the longest sequence of the training
data. `edit_tpp` updates its EMA weights on every training `loss()` call, before the optimizer step. `edit_tpp` runs faster with the optional `numba` package; without it a pure-Python
alignment runs and a warning says so. The training preset `training/generative.yaml` is a
starting point, not the recipes of the papers.

Differences from the papers and reference code that matter when comparing numbers:

- **Add-Thin.** The history of a forecast is cut at `start`; the training split keeps events strictly before `start`, while `sample()` also conditions on an event exactly at `start` (the library convention: the default `start` is the last history event, and `cut="event"` lands on one). With random starts the two agree with probability 1.
- **EventFlow.** The count encoder has `n_layers // 2` layers (3 by default), as in the authors' code; the paper's Table 7 states 6. The count pooling divides by the padded batch width, as in the reference, so $p(n \mid H)$ depends on the batch the sequence is in. The reference evaluates in batches of 16; `sample()` and `forecast_samples` here pad each sequence to its own length, so they do not reproduce the reference's count distribution (a total variation distance up to 0.16 in an untrained model).
- **Point Set Diffusion.** See the paragraph below.

`point_set_diffusion` (D. Lüdke, E. Rabasseda Raventós, M. Kollovieh, S. Günnemann, "Unlocking Point
Processes through Point Set Diffusion", ICLR 2025, arXiv:2410.22493) is the exception to the
"authors' public code" rule above: it was written from the paper, not adapted from the authors' code
(davecasp/point-set-diffusion, released in May 2025 with a TPP configuration and no licence, so it was
compared against and not copied), and has not been checked against published numbers. It diffuses a whole sequence on `[0, T]` by
thinning plus a homogeneous Poisson noise process, with a Transformer set encoder, a per-point
classifier and a Gaussian-mixture head for the re-added points (`torchpp/tpp/point_set_diffusion.py`;
the module docstring lists every choice the paper leaves open: number of steps, schedule, encoder
depth, count head, loss weights). It is trained unconditionally. Forecasting conditions at sampling
time (the paper's Algorithm 1): `sample(history, start=...)` regenerates the window `[start, T]`
given the events before `start` (strictly: an event exactly at `start` is not conditioned on, so use
`cut="uniform_time"`, not `cut="event"`, for window metrics); `forecast_samples(horizon=h)` cuts it at `start + h`. The paper's
sample-based early stopping is not implemented; model selection uses the generic validation loss.
The paper evaluates spatial and spatio-temporal data only, so no temporal benchmark number comes from it.

Differences from the authors' code, where the paper leaves the choice open:

- *Noise schedule.* The Nichol cosine schedule (offset 0.008, $\beta$ clipped at 0.999) of Add-Thin; the reference uses the pure $\bar\alpha_n = \cos^2(\pi n / 2T)$ (largest $|\Delta\bar\alpha|$ 0.007; the posterior keep probability differs by up to 0.11 at step 2).
- *Loss reduction.* The generic trainer divides the summed per-sequence loss by the batch's event count; the reference averages over sequences, so its loss is not rescaled by the batch's mean count.
- *Count law.* The count is $K = \texttt{mean\_count} \cdot \mathrm{softplus}(\cdot)$ from a separate output; the reference has $\Lambda = (|X_n|+1)\sum_k \mathrm{softplus}(v_k)$ tied to the mixture weights. Both are an inhomogeneous Poisson process with a positive rate times a mixture on $[0,1]$, so the model family is the same and only the parametrisation (and training dynamics) differ.
- *Number of points at sampling.* Poisson($K$), consistent with the training likelihood; the reference draws the deterministic $\mathrm{round}(\Lambda \cdot \text{mass})$, which has no spread in the count.
- *Architecture.* The reference maps a raw $[-1,1]$ coordinate through a small MLP into one post-LN Transformer layer (width 16, 1 head, dropout 0.1), concatenates the size embedding after the encoder, and uses a 4-layer classifier and a 64-64-48 mixture MLP. Here the time features are Nyquist embeddings of native time, step and size embeddings are added to every token, there are 2 pre-LN layers with 4 heads and no dropout, a learned empty token is pooled, and the classifier has 3 linear layers. The paper fixes none of these beyond width 32, 16 components, a 3-layer classifier and a 2-layer mixture MLP.
- *Time unit.* The Nyquist encoding uses `max_rate = period = T`, so its frequencies run from 1/8 to about $T/(4\varphi)$ cycles per window, and rescaling the time unit changes the model (a large $T$ gives aliased fine features). The reference normalises times to $[-1,1]$ and is unit-free. The choice is inherited from Add-Thin.

### UFM-TPP (`ufm_tpp`): marked, fixed-count forecasting

`ufm_tpp` implements X. Shou, "Unified Flow Matching for Long Horizon Event Forecasting",
arXiv:2508.04843 (2025). It is implemented from the paper alone, without reference code, and has
not been checked against the published numbers. Unlike the models above it is marked
(`D` event types) and forecasts a fixed number of events, not a time window: a GRU encodes the
context, and the next `arch.n_forecast` (default 20) inter-event times and marks are generated
jointly by continuous flow matching (times) and a discrete mixture-path flow (marks), treated as
i.i.d. given the context. The paper leaves the denoiser, the base rate, the training windows, the
sampler step count and the units open; the choices made are listed in the module docstring of
[`torchpp/tpp/ufm_tpp.py`](../torchpp/tpp/ufm_tpp.py) under "Choices not fixed by the paper".
`arch.position_embedding` adds the index of the forecast event and is a deviation from the paper. At the defaults the model has about 44K (D=3) to 47K (D=22) parameters; the paper reports 150K to 155K, which needs a larger hidden width (about 128).

- `model.sample(history)` returns the history plus `n_forecast` events with real types (one-hot
  `mark_probs`). The first forecast gap is measured from the last history event. The draw is conditioned on no event
  between the last history event and `start`, and `t_max` truncates without raising (the model has no window end).
- `model.forecast_n(histories, n, num_samples, seed)` is the fixed-count protocol of the paper:
  absolute times and types `(B, S, n)`.
- `torchpp.tpp.ufm_tpp.ufm_forecast_samples` adapts the model to `forecast_samples` (a time
  window). That is a protocol mismatch: the model cannot generate more than `n_forecast` events, a
  window in which all of them fall inside the horizon is flagged `capped`, and the scores are not
  comparable with the paper's. Count-based metrics on capped windows are biased low.
- The paper's metrics (RMSE_x, sMAPE, RMSE_y in the CDiff reading) are in
  `torchpp.evaluation.protocols.fixed_count`, for reproduction only and not part of the headline
  forecast metrics; OTD is not implemented. RMSE_x follows the CDiff reference code and the published tables (the per-sequence RMSE over events, averaged over sequences) rather than Eq. 25 as printed, which grows with $\sqrt{N}$; sMAPE follows Zeng et al., ICML 2024 (Eq. 27); RMSE_y is read as their per-type count RMSE (RMSE_e), which the UFM-TPP paper does not confirm (its CDiff row does equal CDiff's RMSE_e, e.g. Taxi 1.131, so the reading holds). RMSE_y follows the equation as printed, which gives slightly larger values than the reference code behind the published tables; see [Fixed-count reproduction metrics](metrics.md#fixed-count-reproduction-metrics).

## Forecast baselines

`torchpp.forecast_baselines` holds the statistical baselines of the HoTPP benchmark. They are not temporal
point processes: no intensity, density or likelihood, no parameters, and they are outside the model
registry (`create_model`, `fit`, the benchmark runner). Calling `likelihood`, `intensity`,
`cumulative_intensity`, `loss` or `sample` raises `NotImplementedError`. Each has
`predict(history, horizon)` returning the predicted events after the last event of the history, and plugs into
the [HoTPP protocol](metrics.md#long-horizon-set-metrics-hotpp-protocol). Import it explicitly:
`from torchpp.forecast_baselines import MostPopular`.

| Baseline | Prediction |
|---|---|
| `MostPopular(D, k)` | `k` events at the mean (or median, or moving-average) inter-event time, labelled by the mode, a sample or a histogram-matching sequence of the history label frequencies |
| `HistoryDensity(D, horizons)` | per horizon interval, one event per seen type with occurrence probability from the label density over time; maximises T-mAP |
| `LastK(D, k)` | replays the last `k` events (their inter-event times and types) |

Short histories use what is available; HoTPP's `LastK` wraps around the padded sequence instead.
Two more differences from HoTPP. `HistoryDensity` takes its active classes from the types seen in the
history of each sequence; HoTPP takes them over the whole evaluation batch and also emits zero-probability
events for unseen types (score $-100$ in T-mAP, and they take positions in OTD), so its numbers depend on
the batch. `MostPopular` with `exp_moving_avg` replaces the median delta by the moving average; HoTPP uses
the moving average for the delta only with the mean aggregation and keeps the prefix median otherwise
(at length 30 the first step is 0.917 here and 0.817 in HoTPP).
These baselines rank first on several of HoTPP's long-horizon tasks, so report them next to any forecaster.

## Trainable forecasters

`torchpp.forecasters` holds the trainable horizon forecasters of HoTPP: `NextK`, `DeTPP`, `Hypro` and `Diffusion`. Like the
baselines above they are not temporal point processes (no intensity or likelihood, outside the registry) and plug
into `evaluate_forecaster` through `predict(history, horizon)`. They are a sibling module because they are
trained, carry parameters and have a loss, which the stateless `ForecastBaseline` family deliberately does not.
Import explicitly: `from torchpp.forecasters import NextK, DeTPP, Hypro, Diffusion, fit_forecaster`.

| Forecaster | Prediction and loss |
|---|---|
| `NextK(D, k)` | a GRU state after each event predicts the next `k` events at once: time offsets (cumulative positive increments) with mean absolute error, types with cross-entropy |
| `DeTPP(D, k, horizon=...)` | `k` heads, each with a presence logit, type logits and a time offset. The events of the next `horizon` are assigned to heads by minimum-cost matching (Hungarian), matched heads get MAE and cross-entropy and presence 1, the others presence 0. Inference keeps heads above a per-head threshold calibrated during training and sorts them by time |
| `Hypro(base, D, k)` | HYPRO. `base` is a fitted TorchPP process; its `sample` gives `num_candidates` continuations of `k` events. A small GRU energy model reads the last `context` events plus a continuation and the lowest-energy candidate is predicted. Trained with HoTPP's contrastive loss `-[log sigmoid(-E_true) + sum_s log sigmoid(E_s)]` against sampled negatives; only the energy model has parameters (the base is not trained or saved) |
| `Diffusion(D, k)` | HoTPP's `DiffusionLoss`: a bidirectional-GRU denoiser, conditioned on the history state, turns noise into the embeddings of the next `k` events (`generation_steps`, `alpha`); a linear decoder gives time gaps and type logits. Loss: embedding MSE + gap MAE + cross-entropy + embedding regulariser. `prediction="sample"` or `"mode"` |

`fit_forecaster(model, train_seqs, val_seqs, *, steps, lr, seed)` is a minimal seeded Adam loop with early stopping
on the validation loss. Both follow HoTPP's `NextKLoss` and `DetectionLoss` (full windows only for Next-K; matching
cost from the pairwise MAE, cross-entropy and presence likelihood ratio, with `match_weights` as in HoTPP; the loss is
the mean time MAE and mean cross-entropy over matched pairs plus the mean presence BCE over all heads; per-head
thresholds from moving averages of match frequencies and presence-logit quantiles over full-window positions).
`DeTPP.predict` returns `sigmoid(presence logit)` as `probs` (default), equal to HoTPP's `PRESENCE_PROB`
(`exp(logsigmoid(raw))`); `probs="odds"` returns `exp(presence logit)`. Intentional deviations: a small GRU backbone instead of the Lightning modules; the time loss is a plain
MAE on a scaled softplus output (and cumulative increments for `NextK`), without HoTPP's smoothing and `max_delta`;
no `loss_subset`, `prefetch_factor` or next-item auxiliary loss; SciPy/NumPy assignment (one per position, so use
small `k` and short windows); `predict` keeps at least the most probable head. Further differences: `NextK` trains on the cumulative offset from the evaluation event to each of the next `k` events, which is HoTPP's `next_k_start` objective; HoTPP's default `next_k` trains each head on the single gap `t_{i+j} - t_{i+j-1}` (the two MAEs differ for `k > 1`, 1.97 against 1.08 on the same inputs). `DeTPP` calibrates and thresholds the raw presence logits, whereas HoTPP uses `logsigmoid` of them; the priors are equal, but the averaging of two quantiles and the moving average over batches do not commute with that map, so the thresholds and the kept head sets differ slightly. With `select="threshold"` (default) only the heads above the threshold go to T-mAP; HoTPP scores all `k` heads for T-mAP and, for OTD, takes the heads above the threshold and tops up with the most probable ones. No single `select`/`probs` setting reproduces HoTPP for both metrics (`select="all"` with `probs="sigmoid"` matches its T-mAP protocol).

`Hypro` and `Diffusion` use the same `fit_forecaster` loop (`Hypro` needs `max_positions` and `num_candidates` small on a
CPU because each training step draws `batch * max_positions * num_candidates` base samples; `fit_forecaster`'s
validation loss is stochastic for both). `Hypro.predict` returns the selected candidate's times and types with `log`
base mark probabilities as label scores (`prediction="mean-prob"` mixes them by `softmax(-energy)`). Intentional
deviations of `Hypro`: a GRU energy model of HoTPP's size class without its 256-dimensional label embedding, context
padding with a dedicated type, candidates are `k` events rather than a time window, random positions per sequence,
and no checkpoint loading (pass a fitted `base`). `Hypro` has only the Binary-NCE loss, as in HoTPP; the paper and the authors' code also offer Multi-NCE (eq. 4, the paper's `hypro-a-m` variant) and the distance-margin (hinge) regulariser $\Omega$ (eq. 5), which are not implemented. Its candidates are full `base.sample` draws (times and types), as in the paper's Algorithm 1; HoTPP's `hypro_rmtpp` uses conditional-mean times and sampled labels. Of `Diffusion`: the denoiser is conditioned on the raw GRU state, whereas HoTPP passes it through a head (hidden 64 with batch norm). The reverse step multiplies $x_s$ by $\sqrt{\bar\alpha_s}\,(1-\bar\alpha_{s-1})/(1-\bar\alpha_s)$ as HoTPP's `_denoising_step` does, while the paper's eqs. 9, 21 and 27 and the DDPM posterior have $\sqrt{\alpha_s}$ there. With a constant $\alpha$ the two differ for every $s \ge 2$, so the reverse chain does not reproduce the training marginals (the intermediate states are off-distribution for the denoiser); only $s=1$ is unaffected. Further, for `Diffusion`: the event embedding is `[log1p(gap / scale), type
embedding]` shared with the history GRU, the decoder maps directly to gap and logits, and the gap loss has no
smoothing. See the module docstring for the full list.

## Training objectives

Intensity-based models train by maximum likelihood (`objective="mle"`, the default). Two further
objectives avoid the cumulative intensity $\Lambda$, which helps when it needs numerical quadrature:

```python
model.set_objective("nce", num_noise=10)       # or "score_matching"
# or in a fit:
cfg = default_fit_config(num_steps=300, objective="nce", objective_kwargs={"num_noise": 10})
```

`fit` applies the objective for the run and restores the model's previous one. Validation and test
metrics, early stopping, best-model selection and the reported `train_ll` stay log-likelihoods (with a
non-default objective each training step also evaluates the log-likelihood once without gradient).
`objective="mle"` in a config leaves a model that was put on another objective with `set_objective`
on that objective. Checkpoints record the objective and a resume under another one warns. `nce` and `score_matching` are for intensity-based models; others raise an error. `quantile_tpp` offers `crps` instead (below).

- **`nce`** is the noise-contrastive estimator of Mei, Wan and Eisner (2020) (their Eq. 5 and 6, up to
  a constant per noise event) with homogeneous Poisson noise (`noise="poisson"`). Each real event is
  contrasted with noise events of intensity $\nu_k = M r_k$ per type ($M$ = `num_noise`, $r_k$ the
  per-type event rates, estimated once from the training data at the start of `fit` unless
  `noise_rates` is given, and must be $> 0$ for every predictable type; called outside `fit` without `noise_rates`, the loss estimates them from the batch it
  scores, so they depend on future events of the same sequences, with a bias of order 1 over the number of events
  in the batch, while the paper needs a noise process that depends on the history only). The loss $-\sum_i \log\frac{\lambda_{m_i}(t_i)}{\lambda_{m_i}(t_i)+\nu_{m_i}}
  -\sum_j \log\frac{\nu_{k_j}}{\lambda_{k_j}(z_j)+\nu_{k_j}}$ is minimised by the true conditional
  intensity. The loss is stochastic, so `optimizer="lbfgs"` refuses it.
- **`score_matching`** is the weighted autoregressive score matching of Cao et al. (2024). It
  needs $\partial_t\log\lambda$ and $\partial_t^2\log\lambda$ (autograd in the event time) and a fixed,
  known window end `T_obs` after the last event (an error otherwise, and with right or random truncation).
  It refuses context types and models with piecewise-constant or piecewise-linear parts (the spline
  baselines, kernels and heads); the guard checks the baseline and the kernel, not the link, so `link="relu"`
  of the inhibitive Hawkes models is accepted although it is kinked. Where $\lambda = 0$ at an observed event the
  clamped log gives a finite loss with zero kernel gradient, which the objective cannot tell from a good fit
  (maximum likelihood would give $-\infty$). It drops the time term of an event tied with
  its predecessor. The time term is in native time units, so `mark_weight` does not depend on `time_scale` for either weight; with `weight="natural"` the weight $h$ has units time$^2$ and the time term is dimensionless, so it is not rescaled. Plain score matching is biased for point processes because the density of an event time
  on $[t_{n-1}, T]$ does not vanish at the ends; the weight `h` (`weight="distance"` or `"natural"`)
  vanishes there and removes the boundary terms. Event types use a cross-entropy term
  (`mark_weight`).

- **`crps`** (`quantile_tpp` only) is the training loss of Ben Taieb (2022): the continuous ranked
  probability score $\int_0^\infty (F(t)-\mathbb 1\{t\ge\tau\})^2\,dt$ of each inter-event time,
  for the spline quantile function: the tail integrals are closed form (paper eqs. 29, 30), the spline integrals
  $\int Q$ and $\int \alpha Q$ use 8-node Gauss-Legendre quadrature per bin, not the closed forms (20) to (28)
  (the maximum relative error against high precision is 6e-5 at logit scale 1 and 3e-3 for peaked splines at scale 3),
  summed over the scored events. The paper is unmarked; here each event's mark adds
  `mark_weight` times its negative log-probability (default 1.0). The CRPS is in scaled time units, so
  `mark_weight` is tied to `time_scale`. The censored interval after the last event has no term, so the objective
  ignores `T_obs`. A terminating `quantile_tpp` refuses it.

  ```python
  model.set_objective("crps", mark_weight=1.0)
  cfg = default_fit_config(num_steps=300, objective="crps", objective_kwargs={"mark_weight": 1.0})
  ```

**Adding an objective.** Register a function `fn(model, ts, **options) -> (B,)` of a native-unit batch
with `register_objective` (`from torchpp.tpp import register_objective`); the options are its keyword-only
parameters. The registry serves intensity-based models; the name `mle` is reserved and a name that is already
registered (`nce`, `score_matching`) raises unless `overwrite=True`. The function receives a native-unit
batch and returns the per-sequence loss in the units it chooses: the trainer divides the sum by the scored
events and minimises it as returned, so `-model.likelihood(ts)` is a native-unit loss. A registration made
at import time of a module that `model_module=` or `dataset_module=` imports is in place before `fit`
runs, but the CLI has no dedicated plugin hook for objectives.

```python
from torchpp.tpp.objectives import register_objective

@register_objective("my_loss", deterministic=True)
def my_loss(model, ts, *, weight: float = 1.0):
    return -weight * model.likelihood(ts)

model.set_objective("my_loss", weight=0.5)      # or objective="my_loss" in a fit config
```

The registration also tells `fit` what the objective needs, so the trainer does not know objective
names: `deterministic=False` makes `optimizer="lbfgs"` refuse it, `prepare(model, loader, options)`
completes the options from the training data once before the first step, on the options as given (this is how `nce` estimates its
noise rates; the options are validated afterwards, when `set_objective` runs), `check_batching(batching_config)` refuses batching it cannot train under (as
`score_matching` does for right truncation), and `validate(model, options)` replaces the default check of
the option names. A model family with objectives of its own overrides `_objective_table()` to return
`{name: ObjectiveSpec}` (`quantile_tpp` does this for `crps`; a density family has no registry).

## Hyper-parameters

Each model type has its own architecture config
([`torchpp/training/arch.py`](../torchpp/training/arch.py)). The full table is in
[Configs → Architecture fields](./configs.md#architecture-fields). The sections are described
below.

- `arch.baseline.{num_knots, T_factor}` sets the knots of spline and piecewise baselines. The
  extent is `T_factor × sequence_time_p95` of the training data.
- `arch.kernel.{num_knots, T_factor, knot_schedule, knot_power}` sets the knots of spline and
  piecewise kernels. Their extent is `T_factor × inter_event_time_p95`. The MLP kernels have
  their own `arch.kernel` fields (`emb_dim`, `n_hidden`, `n_layers`, …).
- `arch.head.{num_bins, T_factor, knot_schedule, knot_power}` sets the knots over the time since
  the last event for `neural_spline` (which also has `smoothness_reg`) and
  `neural_piecewise_constant`. The extent follows the same rule as for kernels. `neural_mlp` and
  `intensity_free` have their own `arch.head` fields.
- `create_model` turns these settings into knot spacings. Baselines get equal gaps
  `baseline_delta_t = extent / (num_knots − 1)`. Kernels and heads get `num_knots − 1` (or
  `num_bins − 1`) gaps that start at 0 and follow `knot_schedule`, which is either `uniform` or
  `geometric` (denser near 0). Without dataset statistics, the `T_factor` values are used
  directly as extents.
- When you construct a class directly, `baseline_delta_t` and `kernel_delta_t` are these
  spacings in the model's internal time unit, which is native time divided by `time_scale`
  (see [Architecture → Time units](./architecture.md#time-units)). With the default
  `time_scale=1`, this is the native unit.
- `arch.ci.*` sets any `CIConfig` field (rule, placement, `n_points`, `chunk_size`), and
  `arch.sampling.*` sets any `SamplingConfig` field. Numerically integrated models use 100
  quadrature points per interval unless `arch.ci.n_points` is set. `neural_mlp`, the MLP-kernel
  models and the inhibitive Hawkes models train with random quadrature nodes (`mc_trapezoidal`).
  THP, SAHP, NHP, AttNHP and S2P2 use fixed nodes (`trapezoidal`; 100 nodes through `create_model`, 20 for a directly built `S2P2Process`), as in EasyTPP's
  trapezoid option. The original codes use random nodes instead (uniform Monte Carlo times: 100 per interval for
  THP and AttNHP, 20 for SAHP, 10 per event over the whole window for NHP, 10 per interval for S2P2), and
  EasyTPP defaults to Monte Carlo as well. The estimand is the same. With fixed nodes, a flexible head can learn intensity spikes between the
  nodes that the survival term never sees, which inflates the training likelihood. Setting
  `arch.ci.rule=mc_trapezoidal` switches to random nodes. Predictions and evaluation always use
  fixed nodes, so they are deterministic.
- `arch.link` sets the positivity map of the inhibitive models.
- `arch.encoder.*` sets the encoder geometry (`n_layers`, `n_heads`, `n_embd` and `dropout` for
  the transformer, `hidden_dim` for NHP, and `n_embd`, `n_layers` and `dropout` for the GRU of
  RMTPP).
- `arch.head.w_init` sets the initial time slope of RMTPP.

## References

- A. G. Hawkes. Spectra of some self-exciting and mutually exciting point processes. *Biometrika*, 1971.
- N. Du, H. Dai, R. Trivedi, U. Upadhyay, M. Gomez-Rodriguez, L. Song. Recurrent Marked Temporal Point Processes: Embedding Event History to Vector. *KDD*, 2016.
- H. Mei and J. Eisner. The Neural Hawkes Process. *NeurIPS*, 2017.
- S. Zuo, H. Jiang, Z. Li, T. Zhao, H. Zha. Transformer Hawkes Process. *ICML*, 2020.
- Q. Zhang, A. Lipani, O. Kirnap, E. Yilmaz. Self-Attentive Hawkes Process. *ICML*, 2020.
- D. Lüdke, M. Lienen, M. Kollovieh, S. Günnemann. Edit-Based Flow Matching for Temporal Point Processes. *ICLR*, 2026.
- D. Lüdke et al. Add and Thin: Diffusion for Temporal Point Processes. *NeurIPS*, 2023.
- G. Kerrigan, K. Nelson, P. Smyth. EventFlow: Forecasting Temporal Point Processes with Flow Matching. *AISTATS*, 2026.
- O. Shchur, M. Biloš, S. Günnemann. Intensity-Free Learning of Temporal Point Processes. *ICLR*, 2020.
- C. Yang, H. Mei, J. Eisner. Transformer Embeddings of Irregularly Spaced Events and Their Applications. *ICLR*, 2022.
- Y. Chang, A. Boyd, C. Xiao, T. Kass-Hout, P. Bhatia, A. Warrington, P. Smyth. Deep Continuous-Time State-Space Models for Marked Event Sequences. *NeurIPS*, 2025 (arXiv:2412.19634).
- S. Xue, X. Shi, H. Hao, L. Ma, S. Wang, S. Wang, J. Zhang. A Graph Regularized Point Process Model For Event Propagation Sequence. *IJCNN*, 2021 (arXiv:2211.11758).
- J. Jia and A. R. Benson. Neural Jump Stochastic Differential Equations. *NeurIPS*, 2019.
- Y. Rubanova, R. T. Q. Chen and D. Duvenaud. Latent Ordinary Differential Equations for Irregularly-Sampled Time Series. *NeurIPS*, 2019.
- R. T. Q. Chen, B. Amos and M. Nickel. Neural Spatio-Temporal Point Processes. *ICLR*, 2021.

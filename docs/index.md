# TorchPP

TorchPP is a PyTorch library for multivariate temporal point processes (TPPs): models of event
sequences in continuous time, where each event has a time and a type. Classical Poisson and
Hawkes processes, neural TPPs and hybrids share one interface for the intensity, cumulative
intensity, likelihood, next-event predictions, sampling and evaluation, so they can be compared
directly on the same data and metrics.

<div class="grid cards" markdown>

- **One interface**

    Intensity-based and density-based models expose the same calls, from `likelihood` to
    `sample`. See the [model catalog](models.md).

- **Exact likelihoods, flexible intensities**

    Spline baselines, Hawkes kernels and neural heads, with tested numerical integration and
    generic samplers. See [Notation](notation.md).

- **Data handling included**

    `MVEventData` handles padding, batching, covariates and time units. See [Data](data.md).

- **Terminating and censored sequences**

    Survival analysis and competing risks through the same models, with observation windows
    that end after the last event.

- **Evaluation and benchmarks**

    Log-likelihood, next-event metrics, goodness of fit and paired model comparisons under one
    protocol. See [Metrics](metrics.md) and [Benchmark](benchmark.md).

- **Extensible**

    Add a model with one registry entry and a test configuration. See [Extending](extending.md).

</div>

<div class="gallery-strip" markdown>

<figure markdown>
  ![Hawkes intensity](assets/gallery/intensity.png)
  <figcaption>Conditional intensities with the events</figcaption>
</figure>

<figure markdown>
  ![Q-Q plot](assets/gallery/qq.png)
  <figcaption>Goodness of fit by time rescaling</figcaption>
</figure>

<figure markdown>
  ![Branching matrix](assets/gallery/branching_matrix.png)
  <figcaption>Branching matrix of a fitted Hawkes model</figcaption>
</figure>

</div>

See [Plotting](plotting.md) for the full gallery.

## Install

```bash
git clone https://github.com/PMBio/torchPP.git torchpp && cd torchpp
uv sync --all-extras   # or: pip install -e ".[all]"
```

## Example

```python
import torch
from torchpp import MVEventData, create_model, fit, evaluate_tpp
from torchpp.training import default_fit_config

truth = create_model("const_exp_hawkes", D=2, seed=1)
with torch.no_grad():
    seqs = [truth.sample(MVEventData(torch.zeros(1), torch.tensor([i % 2])), num_steps=30, rng=i).sequence
            for i in range(200)]
train, test = seqs[:160], seqs[160:]

model = create_model("spline_spline_hawkes", D=2, seed=0)
result = fit(model, train, test, default_fit_config(num_steps=300, learning_rate=0.05))
print(evaluate_tpp(result.model, test, compute_marginals=False)["ll_per_event"])
```

## Where next

- New to TPPs: the [introduction](introduction.md), then [Getting started](getting_started.md).
- Hands-on: the [notebooks](notebooks.md).
- Reference: [Metrics](metrics.md), [Configs](configs.md), [Notation](notation.md) and the
  [API reference](api_reference.md).
- Contributing a model: [Extending](extending.md) and [Architecture](architecture.md).
- Source and issues: [GitHub](https://github.com/PMBio/torchPP).

## Glossary

- **Event type** (also *mark*): the category of an event, an integer in `0 … D−1`. `D` is the
  number of event types.
- **Intensity** $\lambda_d(t)$: the expected rate of type-$d$ events at time $t$, given the past.
- **Cumulative intensity** $\Lambda$: the intensity integrated over time, with $S = e^{-\Lambda}$.
- **Survival** $S(t)$: the probability that no event happens before $t$.
- **Terminating**: each event type occurs at most once per sequence (survival analysis,
  competing risks).
- **Origin** (`has_origin`): whether time 0 is meaningful. Without it, the first event is given
  and scoring starts at the second.
- **`T_obs`**: the end of the observation window. It can be later than the last event.
- **Scored events**: the events whose log-intensity enters the likelihood
  ([Notation → Scored events](./notation.md#scored-events)).

## FAQ

- **My log-likelihood is `-inf`.** An event received zero intensity. Usually a terminating model
  (`terminating=True`) saw an event type twice. After a type has occurred, its intensity is zero.
  Use `terminating=False` for data where types repeat.
- **A query before `T_obs` raises an error.** Predictions are for the next event after the
  observation window. For the density between the last event and `T_obs`, pass the history without
  `T_obs` ([Notation → Forecasting](./notation.md#forecasting-from-t_obs)).
- **Can I compare log-likelihoods across settings?** Only with the same time unit and the same
  `has_origin`. Densities carry the time unit, and the two origin settings score different events.
- **Which unit are the metrics in?** The data's native time unit ([Metrics](./metrics.md)).
- **Evaluation is slow on CPU.** The grid-based metrics (RMSE, marginal accuracy) dominate the
  runtime. `eval.compute_marginal_type=false` skips them, and `eval.limit_test_size` evaluates a
  subset.


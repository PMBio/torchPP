# Parameter uncertainty (Laplace approximation)

`torchpp.utils.laplace.laplace_posterior` approximates the posterior of a fitted parametric model
(Poisson and Hawkes families, anything with a differentiable `likelihood` and a few hundred
parameters) by a Gaussian over the model's stored, unconstrained parameters. The covariance is the
inverse Hessian of the summed negative log-likelihood of the dataset, computed with
`torch.func.hessian` in float64. The model you pass in is copied, not modified.

```python
import numpy as np
import torch
from torchpp.data.synthetic import simulate_mv_hawkes
from torchpp.utils.event_data import TokenRoles
from torchpp.training import create_model, fit_hawkes_em
from torchpp.utils.laplace import laplace_posterior

G_true = np.array([[0.3, 0.2, 0.1], [0.1, 0.4, 0.2], [0.2, 0.1, 0.3]])  # no entries near zero
data = simulate_mv_hawkes(num_sequences=60, T=60.0, G=G_true, mu=np.full(3, 0.2), seed=0)
model = create_model("const_exp_hawkes", D=3, terminating=False, token_roles=TokenRoles(has_origin=False), seed=0).double()
with torch.no_grad():  # fix the decay rate at the truth, fit mu and alpha by EM
    model.kernel.log_beta.copy_(torch.log(torch.expm1(torch.full((3, 3), data.beta, dtype=torch.float64))))
model.kernel.log_beta.requires_grad_(False)
fit_hawkes_em(model, data.sequences)

post = laplace_posterior(model, data.sequences)

# Delta-method standard errors of a constrained quantity: any function of the model.
G, G_se = post.std_errors(lambda m: m.branching_matrix())          # (3, 3) each, [target, source]

# Bands for a function of the model: evaluate it under posterior draws.
lags = torch.linspace(0.0, 5.0, 50, dtype=torch.float64)
draws = post.evaluate(lambda m: m.kernel_values(lags)[:, 0, 0], 300,
                      generator=torch.Generator().manual_seed(0))   # (300, 50)
lo, hi = draws.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64), dim=0)
```

`post.sample(n)` returns raw parameter draws `(n, P)`, `post.sample_models(n)` yields the model
carrying each draw, and `with post.using(theta) as m:` evaluates anything (a likelihood on held-out
data, an intensity) under one parameter vector. The mean is restored afterwards.

Things to know:

- The objective is the sum over all sequences of `-model.likelihood`, in native time units. It is
  not the per-event mean the trainer minimises, so the covariance shrinks with the amount of data.
- The model must be at a maximum of the likelihood. If the Hessian is not positive definite
  (not at a maximum, an unidentified parameter, a parameter on a boundary) `laplace_posterior`
  raises a `ValueError` naming the smallest eigenvalue; `on_indefinite="clip"` lifts those
  eigenvalues to a floor and warns. The smallest eigenvalue is `post.min_eigenvalue`.
- Parameters pinned at zero by the fit (for example a branching entry that EM drove to zero) have
  a degenerate Gaussian in the stored space; their delta-method interval is not meaningful.
- Parameters with `requires_grad=False` stay fixed and are left out of the posterior.
- The dense Hessian is `P x P`; models with more than `max_parameters` (default 2000) trainable
  scalars are refused. Neural models are out of scope.
- Stationarity is checked: if the Newton decrement `post.newton_decrement` (`g^T H^-1 g` at the mean, with `g` the gradient of the summed negative log-likelihood without the
  prior term, so a model at the maximum-likelihood fit does not warn under `prior_precision > 0`)
  exceeds `newton_tol` (default 1e-3) a warning says the model is not at an optimum of the summed
  objective (early stopping, a per-event or regularised objective, a different dataset). Fit
  tightly first; the standard errors are not valid otherwise.
- Memory: the Hessian is accumulated over batches of `batch_size` sequences (default 8) and
  differentiated `hessian_chunk` parameters at a time (default 4), so the peak scales with the
  batch and the squared sequence length, not with the dataset. A 6-type exponential Hawkes model
  (78 parameters, 64 sequences of up to 287 events) peaks at about 1 GB; lower `batch_size` for
  longer sequences.
- `post.log_posterior_evidence()` needs a proper Gaussian prior (`prior_precision > 0`) and includes
  the prior terms; the expansion is around the fitted parameters, not the MAP under that prior. At that point the log-posterior gradient is not zero and the value also omits the $+\tfrac12 g^\top H^{-1} g$ term of a second-order expansion at a non-stationary point. The error is small for a weak prior and grows with it: in a two-parameter exponential Hawkes example it is about $-10$ nats at `prior_precision=30` and $-390$ at 300 (against numerical integration). Keep the prior weak before relying on the value.
  Without a prior it raises unless `allow_improper=True` (a value defined only up to a constant).

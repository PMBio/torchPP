# Hawkes structure learning

For many event types the interesting output of a multivariate Hawkes fit is the excitation graph: which source type $j$ excites which target type $d$, i.e. the support of the branching matrix $\alpha_{d,j} = \int_0^\infty \phi_{d,j}$. With little data, an unpenalised fit spreads small positive mass over all $D^2$ entries. `set_structure_penalty` adds a penalty on the excitation matrix to the training loss.

## Penalties

| `kind` | penalty | effect |
|---|---|---|
| `"l1"` | $\sum_{d,j} \lvert\alpha_{d,j}\rvert$ | individual edges vanish |
| `"group"` | $\sum_g \lVert\alpha_g\rVert_2$ over columns (`groups="source"`) or rows (`groups="target"`) | a source type stops exciting anything, or a target type is not excited by anything |
| `"nuclear"` | $\sum_i \sigma_i(\alpha)$ | low-rank excitation |

`lam` is the strength per scored event: the trainer minimises the negative log-likelihood per scored event, and `lam * penalty(alpha)` is added to it, so the same `lam` is comparable across dataset sizes. `exclude_diagonal=True` leaves self-excitation unpenalised (not available for `"nuclear"`). The penalty acts on `model.branching_matrix()` (for exponential kernels on $\alpha$ itself; for the low-rank model this forms the dense $D\times D$ matrix, so setting a penalty raises above `kernel.max_dense_types` = 4096) and needs the kernel integral in closed form: exponential, low-rank exponential, spline and piecewise kernels. The penalty is saved in the checkpoint (`save_model` / `load_model`). In a config it is the arch field `structure_penalty` of `const_exp_hawkes` and `lowrank_exp_hawkes`, e.g. `arch: {structure_penalty: {kind: l1, lam: 0.02, exclude_diagonal: true}}`. With `lam=0` training is bit-identical to an unpenalised model.

```python
import numpy as np
from torchpp.data.synthetic import simulate_mv_hawkes
from torchpp.training import create_model, default_fit_config, fit
from torchpp.evaluation.graph_recovery import graph_recovery_metrics

data = simulate_mv_hawkes(num_sequences=10, T=30.0, G=G_true, mu=np.full(8, 0.15), seed=0)
model = create_model("const_exp_hawkes", D=8, seed=0).double()
model.set_structure_penalty("l1", 0.02, exclude_diagonal=True)
config = default_fit_config(num_steps=3, learning_rate=1.0, optimizer="lbfgs", grad_clip=0.0, batch_size=10)
fit(model, data.sequences, None, config, device="cpu")
graph_recovery_metrics(model.branching_matrix().detach(), G_true, ignore_diagonal=True)
```

The penalty enters through `model.regularization`, so it works with AdamW and with full-batch L-BFGS. `fit_hawkes_em` ignores it.

## Reading the support

An l1 penalty added to the loss shrinks small entries towards zero but does not produce exact zeros. Read the support by a threshold on $\lvert\alpha\rvert$: pass `threshold` to `graph_recovery_metrics` for the thresholded scores, or use the threshold-free scores (AUROC, AUPRC, best F1), which need no threshold. The loss-term penalty with full-batch L-BFGS (`optimizer="lbfgs"`) is the recommended route: it converges in a few outer steps and recovers the graph in the tests.

A proximal step after each AdamW step is not offered. With Adam and the softplus storage of a non-negative kernel it prunes by current magnitude rather than by likelihood evidence. The proximal operators are available in `torchpp.modules.structure_penalty.prox`; a FISTA-type proximal-gradient solver with a linearly stored, non-negative $\alpha$ is a possible future addition.

## Recovery metrics

`torchpp.evaluation.graph_recovery.graph_recovery_metrics(A_hat, A_true, ...)` scores $\lvert\hat\alpha\rvert$ against the true support: AUROC, AUPRC (average precision), best F1 over thresholds, F1 / precision / recall at a threshold, support Hamming distance and relative Frobenius error. `ignore_diagonal=True` excludes self-excitation.

"""Oracle: a penalised fit recovers the support of a sparse 8-type exponential Hawkes graph better than an
unpenalised fit at the same budget (few short sequences, full-batch L-BFGS)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from torchpp.data.synthetic import simulate_mv_hawkes
from torchpp.training import create_model, default_fit_config, fit
from torchpp.evaluation.graph_recovery import graph_recovery_metrics

pytestmark = pytest.mark.unit

D = 8
G = np.zeros((D, D))
G[np.arange(D), np.arange(D)] = 0.25
for _tgt, _src in [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6), (0, 7), (3, 0), (5, 1)]:
    G[_tgt, _src] = 0.35


def _auprc(seqs, val, penalty):
    torch.manual_seed(0)
    model = create_model("const_exp_hawkes", D=D, seed=0).double()
    if penalty is not None:
        model.set_structure_penalty(**penalty)
    config = default_fit_config(
        num_steps=3, learning_rate=1.0, eval_freq=3, batch_size=len(seqs), grad_clip=0.0,
        optimizer="lbfgs", lbfgs_max_iter=20,
    )
    fit(model, seqs, val, config, device="cpu", seed=0)
    return graph_recovery_metrics(model.branching_matrix().detach(), G, ignore_diagonal=True)["auprc"]


def test_l1_recovers_support_better_than_unpenalised():
    plain, l1 = [], []
    for seed in range(4):
        data = simulate_mv_hawkes(num_sequences=10, T=30.0, G=G, mu=np.full(D, 0.15), beta=1.0, seed=seed)
        val = simulate_mv_hawkes(num_sequences=4, T=30.0, G=G, mu=np.full(D, 0.15), beta=1.0, seed=100 + seed)
        plain.append(_auprc(data.sequences, val.sequences, None))
        l1.append(_auprc(data.sequences, val.sequences, dict(kind="l1", lam=0.02, exclude_diagonal=True)))
    assert all(b > a for a, b in zip(plain, l1)), (plain, l1)
    assert np.mean(l1) - np.mean(plain) > 0.15, (plain, l1)

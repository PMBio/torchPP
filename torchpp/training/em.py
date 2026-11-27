"""Expectation-maximisation fit of the exponential-kernel Hawkes process.

:func:`fit_hawkes_em` maximises the exact likelihood of
:class:`~torchpp.tpp.hawkes.ConstBaselineExpKernelHawkesProcess` by the branching-structure EM
(Veen & Schoenberg 2008; Lewis & Mohler 2011): every event is either an immigrant or the child
of one earlier event, and the E-step computes the posterior of that latent parent.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import torch

from torchpp.tpp.hawkes import ConstBaselineExpKernelHawkesProcess
from torchpp.utils.event_data import BatchedMVEventData, MVEventData
from torchpp.utils.math import inverse_softplus

_PAIR_BUDGET = 2_000_000  # candidate (child, parent) pairs per chunk
_CACHE_PAIRS = 30_000_000  # chunks are kept in memory up to this many pairs in total
_ALPHA_FLOOR = 1e-12
_LL_BATCH = 256  # sequences per likelihood evaluation


class _Chunk:
    """Candidate pairs of a contiguous range of events (all events of whole row blocks)."""

    __slots__ = ("types", "scored", "child", "dt", "dtype_d", "dtype_k")

    def __init__(self, types, scored, child, dt, src_types):
        self.types = types  # (E,) type of each event of the range
        self.scored = scored  # (E,) bool: event is a child (target of a responsibility)
        self.child = child  # (P,) local index of the child event of each pair
        self.dt = dt  # (P,) lag t_child - t_parent > 0 (scaled time)
        self.dtype_d = types[child]  # (P,) child type
        self.dtype_k = src_types  # (P,) parent type


def _sequence_arrays(seq: MVEventData, has_origin: bool, s: float):
    t = seq.time_points.detach().double().cpu() / s
    m = seq.event_types.detach().long().cpu()
    T = getattr(seq, "T_obs", None)
    T = float(t[-1]) if T is None and len(t) else (0.0 if T is None else float(T) / s)
    scored = torch.ones(len(t), dtype=torch.bool)
    if len(t) and not has_origin:
        scored = t != t[0]
    start = 0.0 if has_origin or not len(t) else float(t[0])
    return t, m, T, scored, T - start


def _chunks(arrays, budget: int):
    """Yield :class:`_Chunk` objects; row blocks never split an event's candidate parents."""
    types, scored, child, dt, src = [], [], [], [], []
    n_events = n_pairs = 0

    def flush():
        nonlocal types, scored, child, dt, src, n_events, n_pairs
        if n_events:
            c = _Chunk(
                torch.cat(types),
                torch.cat(scored),
                torch.cat(child),
                torch.cat(dt),
                torch.cat(src),
            )
            types, scored, child, dt, src, n_events, n_pairs = [], [], [], [], [], 0, 0
            return c
        return None

    for t, m, _, sc, _ in arrays:
        L = len(t)
        rows = max(1, budget // max(L, 1))
        for a in range(0, L, rows):
            b = min(L, a + rows)
            past = (t[None, :b] < t[a:b, None]) & sc[a:b, None]  # (b-a, b)
            i, j = past.nonzero(as_tuple=True)
            types.append(m[a:b])
            scored.append(sc[a:b])
            child.append(i + n_events)
            dt.append(t[a:b][i] - t[j])
            src.append(m[j])
            n_events += b - a
            n_pairs += len(i)
            if n_pairs >= budget:
                yield flush()
    c = flush()
    if c is not None:
        yield c


def _likelihood(model, sequences: Sequence[MVEventData]) -> float:
    dev = model.time_scale.device
    total = 0.0
    with torch.no_grad():
        for a in range(0, len(sequences), _LL_BATCH):
            batch = BatchedMVEventData.from_sequences(list(sequences[a : a + _LL_BATCH]))
            total += float(model.likelihood(batch.to(dev)).double().sum())
    return total


def _beta_update(beta, P, S, w_by_type, grid_n: int = 41, rounds: int = 6):
    """Maximise ``P log b - P log C(b) - b S`` per ``(d, k)`` (the profile of the expected complete-data
    log-likelihood over ``alpha = P / C(b)``) by shrinking log-grids around the incumbent."""
    D = beta.shape[0]
    out = beta.clone()
    half = 2.0
    for _ in range(rounds):
        offs = torch.linspace(-half, half, grid_n, dtype=beta.dtype)
        cand = out[..., None] * torch.exp(offs)  # (D, D, G)
        cand = torch.cat([out[..., None], cand], dim=-1)
        f = torch.empty_like(cand)
        for k in range(D):
            w = w_by_type[k]  # (n_k,)
            C = (-torch.expm1(-cand[:, k, :, None] * w)).sum(-1) if len(w) else torch.zeros_like(cand[:, k])
            f[:, k] = P[:, k, None] * (torch.log(cand[:, k]) - torch.log(C.clamp_min(1e-300))) - cand[:, k] * S[:, k, None]
        best = f.argmax(-1, keepdim=True)
        out = torch.gather(cand, -1, best).squeeze(-1)
        half /= 4.0
    live = P > 0
    return torch.where(live, out, beta)


def fit_hawkes_em(
    model: ConstBaselineExpKernelHawkesProcess,
    sequences: Sequence[MVEventData],
    *,
    num_iters: int = 200,
    tol: float = 1e-8,
    fit_beta: bool = False,
    verbose: bool = False,
) -> Dict[str, object]:
    """Fit a ``const_exp_hawkes`` model by branching-structure EM, in place.

    The intensity is ``lambda_d(t) = mu_d + sum_{t_j < t} alpha[d, m_j] beta[d, m_j] exp(-beta[d, m_j] (t - t_j))``.
    The E-step gives each scored event ``i`` the posterior probability of being an immigrant
    (``mu`` share) or the child of each strictly earlier event ``j`` (kernel share; ties are
    excluded as in :meth:`model.likelihood`). The M-step is closed form:

    ``mu_d = sum_i p_i0 / window``  and
    ``alpha[d, k] = sum_{i of type d, j of type k} p_ij / sum_{j of type k} (1 - exp(-beta[d, k] (T_j - t_j)))``,

    where ``window`` is the total observation time (``T_obs``; from the first event on when the
    model has no origin, whose first event is conditioned on and not scored) and ``T_j`` the end
    of the window of the sequence of ``j``. The denominator is the exact kernel compensator.

    With ``fit_beta=True`` each ``beta[d, k]`` is also updated by maximising the expected
    complete-data log-likelihood with ``alpha[d, k]`` profiled out (a 1-D search on log-spaced
    grids around the current value, which never decreases the objective); ``beta`` is therefore not
    shared across pairs. Every update is an exact EM step, so the log-likelihood is non-decreasing.

    Args:
        model: A :class:`~torchpp.tpp.hawkes.ConstBaselineExpKernelHawkesProcess`; its parameters
            are overwritten (through their unconstrained storage). Use ``model.double()`` for
            float64 accuracy.
        sequences: Sequences of :class:`~torchpp.utils.event_data.MVEventData` in native time units
            (``time_points`` ``(L,)``, ``event_types`` ``(L,)``, optional ``T_obs``).
        num_iters: Maximum number of EM iterations.
        tol: Stop when the log-likelihood gain of an iteration is below ``tol * (|ll| + 1)``.
        fit_beta: Also fit the decay rates.
        verbose: Print the log-likelihood per iteration.

    Returns:
        ``{"history": [ll_0, ll_1, ...], "iterations": int, "converged": bool}`` where ``ll_0``
        is the log-likelihood of the starting parameters and ``history[n]`` that after ``n``
        iterations (sum over sequences, native units, as ``model.likelihood``).

    Raises:
        TypeError: If ``model`` is not a ``ConstBaselineExpKernelHawkesProcess``.
    """
    if not isinstance(model, ConstBaselineExpKernelHawkesProcess):
        raise TypeError(
            "fit_hawkes_em supports only ConstBaselineExpKernelHawkesProcess ('const_exp_hawkes'), "
            f"got {type(model).__name__}."
        )
    if model.terminating or not bool(model.predictable_mask.all()):
        raise NotImplementedError("fit_hawkes_em needs a non-terminating model without context types.")
    D = model.D
    s = float(model.time_scale)
    arrays = [_sequence_arrays(q, model.has_origin, s) for q in sequences]
    windows = sum(a[4] for a in arrays)
    # compensator terms: remaining window of every event, grouped by type (scaled time)
    w_by_type: List[torch.Tensor] = []
    allm = torch.cat([a[1] for a in arrays]) if arrays else torch.zeros(0, dtype=torch.long)
    allw = torch.cat([a[2] - a[0] for a in arrays]) if arrays else torch.zeros(0, dtype=torch.float64)
    for k in range(D):
        w_by_type.append(allw[allm == k])
    n_pairs = sum(len(a[0]) ** 2 // 2 for a in arrays)
    cache = list(_chunks(arrays, _PAIR_BUDGET)) if n_pairs <= _CACHE_PAIRS else None

    mu_p, log_alpha, log_beta = model.baseline.mu, model.kernel.log_alpha, model.kernel.log_beta
    f64 = torch.float64
    mu = torch.nn.functional.softplus(mu_p.detach().cpu().to(f64))
    alpha = torch.nn.functional.softplus(log_alpha.detach().cpu().to(f64)).clamp_min(_ALPHA_FLOOR)
    beta = torch.nn.functional.softplus(log_beta.detach().cpu().to(f64))

    def write_back():
        with torch.no_grad():
            mu_p.copy_(inverse_softplus(mu).to(mu_p))
            log_alpha.copy_(inverse_softplus(alpha).to(log_alpha))
            log_beta.copy_(inverse_softplus(beta).to(log_beta))

    history = [_likelihood(model, sequences)]
    converged = False
    iterations = 0
    for it in range(1, num_iters + 1):
        bg = torch.zeros(D, dtype=f64)
        P = torch.zeros(D, D, dtype=f64)
        S = torch.zeros(D, D, dtype=f64)
        for c in cache if cache is not None else _chunks(arrays, _PAIR_BUDGET):
            E = len(c.types)
            w = alpha[c.dtype_d, c.dtype_k] * beta[c.dtype_d, c.dtype_k] * torch.exp(-beta[c.dtype_d, c.dtype_k] * c.dt)
            base = torch.where(c.scored, mu[c.types], torch.zeros((), dtype=f64))
            tot = base.clone().index_add_(0, c.child, w)
            inv = torch.where(c.scored, 1.0 / tot.clamp_min(1e-300), torch.zeros((), dtype=f64))
            bg.index_add_(0, c.types, base * inv)
            p = w * inv[c.child]
            flat = c.dtype_d * D + c.dtype_k
            P.view(-1).index_add_(0, flat, p)
            S.view(-1).index_add_(0, flat, p * c.dt)
        mu = (bg / windows).clamp_min(_ALPHA_FLOOR)
        if fit_beta:
            beta = _beta_update(beta, P, S, w_by_type)
        comp = torch.stack([(-torch.expm1(-beta[:, k, None] * w_by_type[k])).sum(-1) for k in range(D)], dim=1)
        alpha = torch.where(comp > 0, P / comp.clamp_min(1e-300), alpha).clamp_min(_ALPHA_FLOOR)
        write_back()
        history.append(_likelihood(model, sequences))
        iterations = it
        if verbose:
            print(f"em iter {it}: ll = {history[-1]:.6f}")
        if history[-1] - history[-2] <= tol * (abs(history[-1]) + 1.0):
            converged = True
            break
    return {"history": history, "iterations": iterations, "converged": converged}

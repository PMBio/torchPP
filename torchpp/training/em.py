"""Expectation-maximisation fit of constant-baseline Hawkes processes.

:func:`fit_hawkes_em` maximises the exact likelihood of
:class:`~torchpp.tpp.hawkes.HawkesProcess` of a constant baseline and an exponential, a step or a
linear-spline kernel (``const_exp_hawkes``, ``const_piecewise_hawkes``, ``const_spline_hawkes``) by the
branching-structure EM (Veen & Schoenberg 2008; Lewis & Mohler 2011; Zhou, Zha & Song 2013): every
event is either an immigrant or the child of one earlier event, and the E-step computes the
posterior of that latent parent.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from torchpp.modules.intensity import (
    ConstantBaselineModule,
    ExpKernelModule,
    PiecewiseConstantKernelModule,
    SplineKernelModule,
)
from torchpp.tpp.hawkes import HawkesProcess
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


def _record_iteration(model, sequences, history: List[float], it: int, tol: float, verbose: bool) -> bool:
    """Append the likelihood after EM iteration ``it`` to ``history``; ``True`` once the gain is within ``tol``."""
    history.append(_likelihood(model, sequences))
    if verbose:
        print(f"em iter {it}: ll = {history[-1]:.6f}")
    return history[-1] - history[-2] <= tol * (abs(history[-1]) + 1.0)


def _beta_update(beta, P, S, w_by_type, beta_min: float = 0.0, grid_n: int = 41, rounds: int = 6):
    """Maximise ``P log b - P log C(b) - b S`` per ``(d, k)`` (the profile of the expected complete-data
    log-likelihood over ``alpha = P / C(b)``) by shrinking log-grids around the incumbent, never below ``beta_min``."""
    D = beta.shape[0]
    out = beta.clone().clamp_min(beta_min)
    half = 2.0
    for _ in range(rounds):
        offs = torch.linspace(-half, half, grid_n, dtype=beta.dtype)
        cand = (out[..., None] * torch.exp(offs)).clamp_min(beta_min)  # (D, D, G)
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


def _basis_exposure(w_by_type, edges: torch.Tensor, spline: bool) -> torch.Tensor:
    """``E[k, b] = sum_{j of type k} int_0^{w_j} B_b(s) ds`` for the kernel basis (scaled time).

    ``edges`` ``(K+1,)`` are the segment edges including the end of the support. Step basis: bin ``b`` is
    the indicator of ``[edges[b], edges[b+1])``. Spline basis: hat function of knot ``b`` (knot ``K`` has
    height zero and is not a free parameter).
    """
    K = len(edges) - 1
    widths = edges[1:] - edges[:-1]
    out = torch.zeros(len(w_by_type), K, dtype=edges.dtype)
    for k, w in enumerate(w_by_type):
        for a in range(0, len(w), 200_000):
            u = (w[a : a + 200_000, None] - edges[None, :-1]).clamp_min(0.0)
            u = torch.minimum(u, widths)  # (n, K) time spent in each segment
            if not spline:
                out[k] += u.sum(0)
            else:
                rise = u * u / (2.0 * widths)
                out[k] += (u - rise).sum(0)
                out[k, 1:] += rise[:, :-1].sum(0)
    return out


def _basis_lookup(dt: torch.Tensor, edges: torch.Tensor, spline: bool):
    """Two-term basis expansion of the lag ``dt``: indices ``(i0, i1)`` and values ``(v0, v1)``.

    Index ``K`` addresses an all-zero height (outside the support, or the zero tail knot of the spline).
    """
    K = len(edges) - 1
    i = (torch.bucketize(dt, edges, right=True) - 1).clamp(max=K)
    inside = i < K
    if not spline:
        return i, torch.where(inside, 1.0, 0.0).to(dt.dtype), i, torch.zeros_like(dt)
    ic = i.clamp(max=K - 1)
    frac = (dt - edges[ic]) / (edges[ic + 1] - edges[ic])
    frac = torch.where(inside, frac, torch.zeros_like(frac))
    v0 = torch.where(inside, 1.0 - frac, torch.zeros_like(frac))
    return i, v0, torch.where(inside, ic + 1, K), frac


def _fit_basis_kernel(model, sequences, *, spline: bool, num_iters: int, tol: float, verbose: bool):
    """EM for a constant baseline and a kernel that is a nonnegative combination of basis functions.

    The latent variable of an event is its parent and, given the parent, the basis function that generated
    the lag. The M-step is closed form: ``h[d, k, b] = N[d, k, b] / E[k, b]`` with ``N`` the expected number
    of type-``d`` children of type-``k`` parents whose lag was generated by basis ``b`` and ``E`` the
    exposure :func:`_basis_exposure`. Heights outside the data (``E = 0``) are kept.
    """
    kernel = model.kernel
    if not kernel.constrained:
        raise NotImplementedError("fit_hawkes_em needs a kernel with constrained (positive) heights.")
    D = model.D
    s = float(model.time_scale)
    arrays = [_sequence_arrays(q, model.has_origin, s) for q in sequences]
    windows = sum(a[4] for a in arrays)
    allm = torch.cat([a[1] for a in arrays]) if arrays else torch.zeros(0, dtype=torch.long)
    allw = torch.cat([a[2] - a[0] for a in arrays]) if arrays else torch.zeros(0, dtype=torch.float64)
    w_by_type = [allw[allm == k] for k in range(D)]
    f64 = torch.float64
    # Segment edges on the lag axis; the end of the support is fixed during the fit.
    edges = kernel.knot_locs_with_tail.detach().cpu().to(f64)
    if not spline:
        edges = torch.cat([edges[:-2], edges[-1:]])  # the tail segment shares the height of the last bin
    K = len(edges) - 1
    expo = _basis_exposure(w_by_type, edges, spline)  # (D, K)
    n_pairs = sum(len(a[0]) ** 2 // 2 for a in arrays)
    cache = list(_chunks(arrays, _PAIR_BUDGET)) if n_pairs <= _CACHE_PAIRS else None

    mu_p, log_h = model.baseline.mu, kernel.log_h_knots
    mu = torch.nn.functional.softplus(mu_p.detach().cpu().to(f64))
    h = torch.nn.functional.softplus(log_h.detach().cpu().to(f64)).clamp_min(_ALPHA_FLOOR)  # (D, D, K)

    def write_back():
        with torch.no_grad():
            mu_p.copy_(inverse_softplus(mu).to(mu_p))
            log_h.copy_(inverse_softplus(h).to(log_h))

    history = [_likelihood(model, sequences)]
    converged = False
    iterations = 0
    for it in range(1, num_iters + 1):
        bg = torch.zeros(D, dtype=f64)
        N = torch.zeros(D * D * (K + 1), dtype=f64)
        hp = torch.cat([h, torch.zeros(D, D, 1, dtype=f64)], dim=-1).reshape(-1)  # zero column K
        for c in cache if cache is not None else _chunks(arrays, _PAIR_BUDGET):
            i0, v0, i1, v1 = _basis_lookup(c.dt, edges, spline)
            flat = (c.dtype_d * D + c.dtype_k) * (K + 1)
            w0 = hp[flat + i0] * v0
            w1 = hp[flat + i1] * v1
            base = torch.where(c.scored, mu[c.types], torch.zeros((), dtype=f64))
            tot = base.clone().index_add_(0, c.child, w0 + w1)
            inv = torch.where(c.scored, 1.0 / tot.clamp_min(1e-300), torch.zeros((), dtype=f64))
            bg.index_add_(0, c.types, base * inv)
            r = inv[c.child]
            N.index_add_(0, flat + i0, w0 * r)
            N.index_add_(0, flat + i1, w1 * r)
        mu = (bg / windows).clamp_min(_ALPHA_FLOOR)
        N = N.view(D, D, K + 1)[..., :K]
        h = torch.where(expo[None] > 0, N / expo[None].clamp_min(1e-300), h).clamp_min(_ALPHA_FLOOR)
        write_back()
        iterations = it
        if _record_iteration(model, sequences, history, it, tol, verbose):
            converged = True
            break
    return {"history": history, "iterations": iterations, "converged": converged}


def fit_hawkes_em(
    model: HawkesProcess,
    sequences: Sequence[MVEventData],
    *,
    num_iters: int = 200,
    tol: float = 1e-8,
    fit_beta: bool = False,
    verbose: bool = False,
) -> Dict[str, object]:
    """Fit a ``const_exp_hawkes``, ``const_piecewise_hawkes`` or ``const_spline_hawkes`` model by EM, in place.

    For the step kernel (``const_piecewise_hawkes``) and the linear-spline kernel (``const_spline_hawkes``)
    the kernel is ``phi[d, k](s) = sum_b h[d, k, b] B_b(s)`` with nonnegative basis functions ``B_b``
    (bin indicators, or hat functions of the knots). The M-step is closed form,
    ``h[d, k, b] = N[d, k, b] / sum_{j of type k} int_0^{T_j - t_j} B_b(s) ds``, where ``N`` is the
    expected number of type-``d`` children of type-``k`` parents whose lag is attributed to ``B_b``
    (for the step kernel the lag lies in exactly one bin; for the spline kernel the attribution is a
    second latent variable with posterior proportional to ``h_b B_b(s)``). The tail segment of the
    step kernel shares the height of its last bin; the end of the support (the tail width) and the knot
    positions are not fitted, and ``fit_beta`` does not apply. The rest of this docstring describes the
    exponential kernel.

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
    shared across pairs. Each ``beta[d, k]`` stays above ``1 / (10 L)`` with ``L`` the longest remaining
    observation window of an event: for a pair without real excitation the likelihood otherwise prefers
    ``beta -> 0`` with ``alpha -> inf``, a kernel that is a constant rate over the window and not
    identified apart from the baseline. The ``mu`` and ``alpha`` updates are the closed-form EM steps; with ``fit_beta`` the ``beta`` update is the grid
    search above, which keeps the expected complete-data log-likelihood from decreasing, so the log-likelihood is
    non-decreasing in either case (up to rounding error).

    Args:
        model: A :class:`~torchpp.tpp.hawkes.HawkesProcess` with a
            :class:`~torchpp.modules.intensity.ConstantBaselineModule` and an
            :class:`~torchpp.modules.intensity.ExpKernelModule`,
            :class:`~torchpp.modules.intensity.PiecewiseConstantKernelModule` or
            :class:`~torchpp.modules.intensity.SplineKernelModule`; its parameters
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
        iterations (sum over sequences, native units, as ``model.likelihood``). ``converged`` means
        that the gain of an iteration fell below ``tol``, not that the optimum is reached: EM converges
        sublinearly, most visibly for spline kernels, where a run can stop some 1e-2 nats short. For a
        tighter fit use ``tol=0`` with more iterations, or polish with L-BFGS on ``model.likelihood``.

    Raises:
        TypeError: If ``model`` is not a Hawkes process of one of the three supported module pairings.
        NotImplementedError: If the model is terminating, has context types, has a link (non-additive
            intensity), or (step and spline kernels) has unconstrained heights.
        ValueError: If ``fit_beta`` is set for a step or spline kernel.
    """
    kernel_types = (ExpKernelModule, PiecewiseConstantKernelModule, SplineKernelModule)
    if not (
        isinstance(model, HawkesProcess)
        and isinstance(model.baseline, ConstantBaselineModule)
        and isinstance(model.kernel, kernel_types)
    ):
        raise TypeError(
            "fit_hawkes_em supports only a HawkesProcess of a ConstantBaselineModule and an ExpKernelModule "
            "('const_exp_hawkes'), a PiecewiseConstantKernelModule ('const_piecewise_hawkes') or a "
            f"SplineKernelModule ('const_spline_hawkes'), got {type(model).__name__} with baseline "
            f"{type(getattr(model, 'baseline', None)).__name__} and kernel {type(getattr(model, 'kernel', None)).__name__}."
        )
    basis = not isinstance(model.kernel, ExpKernelModule)
    if model.terminating or not bool(model.predictable_mask.all()):
        raise NotImplementedError("fit_hawkes_em needs a non-terminating model without context types.")
    if not model.is_additive:
        raise NotImplementedError("fit_hawkes_em needs an additive intensity (no link function).")
    if basis:
        if fit_beta:
            raise ValueError("fit_beta applies only to the exponential kernel.")
        return _fit_basis_kernel(
            model,
            sequences,
            spline=isinstance(model.kernel, SplineKernelModule),
            num_iters=num_iters,
            tol=tol,
            verbose=verbose,
        )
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
    # fit_beta: decay rates stay above 1 / (10 longest window); below that the kernel is a constant rate
    beta_min = 0.1 / float(allw.max()) if len(allw) else 0.0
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
            beta = _beta_update(beta, P, S, w_by_type, beta_min)
        comp = torch.stack([(-torch.expm1(-beta[:, k, None] * w_by_type[k])).sum(-1) for k in range(D)], dim=1)
        alpha = torch.where(comp > 0, P / comp.clamp_min(1e-300), alpha).clamp_min(_ALPHA_FLOOR)
        write_back()
        iterations = it
        if _record_iteration(model, sequences, history, it, tol, verbose):
            converged = True
            break
    return {"history": history, "iterations": iterations, "converged": converged}

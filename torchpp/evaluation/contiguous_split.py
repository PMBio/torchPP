"""Scoring a model on a contiguous block of a long sequence (the ``omi`` test score)."""

from __future__ import annotations

import contextlib
from typing import Optional

import torch

from ..tpp.base_tpp import IntensityBasedTPP
from ..utils.compile_utils import unwrap_compiled
from ..utils.event_data import BatchedMVEventData, MVEventData


@torch.no_grad()
def score_contiguous_split(model, full_seq: MVEventData, start_index: int, *, end_index: Optional[int] = None) -> float:
    """Mean NLL per event of ``full_seq.events[start_index:end_index]`` given all earlier events.

    Computed as ``-(LL(events[:end]; T_obs = t_{end-1}) - LL(events[:start]; T_obs = t_{start-1})) /
    (end - start)`` with ``model.likelihood``: the sum over events of ``log lambda`` minus the
    compensator, with no censored tail beyond the last event. This is the ``omi`` test score;
    subtract :meth:`OmiSequence.true_nll_per_event` to get ``MNLL_model - MNLL_true``.

    The model sees the whole sequence, so this is feasible for models whose likelihood scales to
    long sequences: Poisson and exponential-kernel Hawkes models (e.g.
    ``ConstBaselineExpKernelHawkesProcess``) score the canonical 10^5 events in linear time and
    memory. Kernels without a recursion build pairwise (N, N) matrices and are limited to about
    10^4 events. Neural models need windowing, which changes the conditioning set and is not a
    canonical protocol; it is not provided here.

    Args:
        model: A torchpp model with ``likelihood``; use float64 for long sequences. It is scored in
            eval mode without gradients and with its predictive CI configuration; the training flag
            is restored.
        full_seq: Single-type sequence containing the prefix and the scored events; its
            covariates, if any, condition both likelihood terms.
        start_index: Index of the first scored event, at least 1.
        end_index: One past the last scored event; defaults to the end of ``full_seq``.
    """
    n = len(full_seq.time_points)
    end = n if end_index is None else end_index
    if not 1 <= start_index < end <= n:
        raise ValueError(f"need 1 <= start_index < end_index <= {n}, got {start_index}, {end}")
    full = full_seq[:end]
    cov = getattr(full_seq, "covariates", None)
    full = MVEventData(full.time_points, full.event_types, covariates=cov, T_obs=float(full.time_points[-1]))
    pre = full_seq[:start_index]
    pre = MVEventData(pre.time_points, pre.event_types, covariates=cov, T_obs=float(pre.time_points[-1]))

    model = unwrap_compiled(model)
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), contextlib.ExitStack() as stack:
            if isinstance(model, IntensityBasedTPP):
                stack.enter_context(model.use_ci(model._predictive_ci_config()))
            ll_full = model.likelihood(BatchedMVEventData(mv_events=[full]).to(dev))
            ll_pre = model.likelihood(BatchedMVEventData(mv_events=[pre]).to(dev))
    finally:
        model.train(was_training)
    return float(-(ll_full - ll_pre).sum().item() / (end - start_index))

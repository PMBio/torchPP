"""Single-pass next-event evaluation for intensity-based models.

The per-prefix evaluation builds one history per target event and re-runs the model on
each. Here every sequence is processed once: the intensity at each target and the
cumulative intensity over each inter-event window are read from the full sequence. The
strictly-before conditioning convention makes these equal to the per-prefix quantities:
the intensity at ``t_i`` conditions on the events before ``t_i``, and the window
``[t_{i-1}, t_i]`` contains no event in its interior.
"""

from typing import List

import torch

from ..tpp.base_tpp import IntensityBasedTPP
from ..utils.event_data import BatchedMVEventData, MVEventData, scored_event_mask
from ..utils.math import right_limit
from ..utils.cache_scope import scoped

_COND_TYPE_INTENSITY_FLOOR = 1e-12  # as in evaluation.next_event
_EXPANSION_ELEMENTS = 20_000_000  # rows x events x types per expansion chunk


def supports_single_pass(model) -> bool:
    """True for intensity-based models (every CI mode and placement is covered)."""
    return isinstance(model, IntensityBasedTPP)


def single_pass_is_faster(model) -> bool:
    """Whether ``method="auto"`` should use single pass for this model.

    Single pass saves the per-target history rebuild and re-encoding. It wins where Λ comes
    per interval (neural heads, NHP, AttNHP, additive Hawkes, interval quadrature) or does not
    depend on the history (Poisson-family baselines). Global quadrature (Hawkes with a link)
    costs the same on both paths, so those models stay per-prefix.
    """
    from ..tpp.baseline import BaselineTPP

    if not supports_single_pass(model):
        return False
    return isinstance(model, BaselineTPP) or _uses_interval_route(model, model._predictive_ci_config())


def _window_ci_by_interval(model, ts_s: BatchedMVEventData, T_end: torch.Tensor, cfg) -> torch.Tensor:
    """Per-interval Λ ``(B, L+1, D)`` from the interval hooks (one pass per batch)."""
    lo, hi = model._interval_bounds(ts_s, None, T_end)
    if cfg.mode == "closed_form":
        ci = model._interval_ci(ts_s, lo, hi)
    else:
        nodes, weights = model._interval_quadrature_grid(lo, hi, cfg)
        if cfg.rule != "mc" and not model._interval_hook_includes_left_event:
            nodes[..., 0] = right_limit(nodes[..., 0], model._time_compare_dtype(ts_s))
        P = nodes.shape[2]
        chunk = cfg.chunk_size or P
        ci = None
        for c0 in range(0, P, chunk):
            lam = model._interval_intensities(nodes[..., c0 : c0 + chunk], ts_s)
            part = (lam * weights[..., c0 : c0 + chunk].unsqueeze(-1)).sum(dim=2)
            ci = part if ci is None else ci + part
    if model.terminating:
        ci = ci * model._active_interval_mask(ts_s, lo)
    return ci


def _window_ci_by_expansion(model, ts_s, rows, T, T_low, cfg) -> torch.Tensor:
    """Λ over ``[T_low, T]`` for selected rows, one expanded batch per chunk.  ``(R, D)``.

    Used where Λ is a global (non-interval) function of the history: the closed-form
    Hawkes/Baseline modules and the global numerical placement. Each target row carries
    the full history; events at or after ``T`` do not enter Λ(T). The cost is the same
    pairwise sum as per-prefix evaluation, so this route only saves the history rebuild.
    """
    N = max(ts_s.time_points.shape[1], 1)
    per_chunk = max(1, _EXPANSION_ELEMENTS // (N * model.D))
    out = []
    for r0 in range(0, rows.shape[0], per_chunk):
        sl = slice(r0, r0 + per_chunk)
        out.append(model._cumulative_intensity_scaled(T[sl], ts_s[rows[sl]], T_low=T_low[sl], ci_config=cfg))
    return torch.cat(out, dim=0)


def _uses_interval_route(model, cfg) -> bool:
    if cfg.mode == "closed_form":
        return type(model)._interval_ci is not IntensityBasedTPP._interval_ci
    return cfg.placement == "interval"


@scoped
def single_pass_batch(model, batch: BatchedMVEventData, ignore: List[int], ignore_indices: List[int]):
    """Next-event quantities for every scored target of a batch of full sequences.

    Returns a dict of flat per-target tensors (one entry per scored, non-ignored target):
    ``joint``, ``time``, ``cond`` log-likelihoods, ``type_dist`` (B_t, D), ``target_type``,
    and ``num_floored``.
    """
    s = model.time_scale
    ts_s = model._scaled_ts(batch)
    B, N = batch.time_points.shape
    device = batch.time_points.device

    scored = scored_event_mask(batch, model.predictable_mask.to(device), model.has_origin)  # (B, N)
    if ignore_indices:
        ign = torch.zeros(model.D, dtype=torch.bool, device=device)
        ign[ignore_indices] = True
        scored = scored & ~ign[batch.event_types_idx_safe]
    rows, cols = scored.nonzero(as_tuple=True)
    if rows.numel() == 0:
        return None

    # Target times and window starts in scaled units, taken from the scaled batch itself: a
    # query recomputed as t_native / s can round past its own event and see it as history.
    t_s = ts_s.time_points.double()
    prev = torch.cat([torch.zeros(B, 1, dtype=t_s.dtype, device=device), t_s[:, :-1]], dim=1)  # t_{i-1}, 0 first
    T_t, lo_t = t_s[rows, cols], prev[rows, cols]

    # Intensity at every event time, strictly-before conditioning, termination applied.
    lam = model._intensity_scaled(t_s, ts_s) / s  # (B, N, D)
    lam = lam[rows, cols]  # (R, D)

    cfg = model._predictive_ci_config()
    if _uses_interval_route(model, cfg):
        T_end = model._last_event_time(ts_s).double()
        ci = _window_ci_by_interval(model, ts_s, T_end, cfg)[rows, cols]  # interval i = [t_{i-1}, t_i]
    else:
        ci = _window_ci_by_expansion(model, ts_s, rows, T_t, lo_t, cfg)

    if ignore:
        valid_mask = torch.ones(1, model.D, dtype=lam.dtype, device=device)
        valid_mask[0, ignore] = 0.0
        lam = lam * valid_mask
        ci = ci * valid_mask

    target_type = batch.event_types[rows, cols]
    idx = torch.arange(rows.shape[0], device=device)
    tiny = torch.finfo(lam.dtype).tiny
    num_floored = int((lam[idx, target_type] < tiny).sum())
    total_ci = ci.sum(dim=1)
    if ignore_indices:
        log_target = torch.log(lam[idx, target_type].clamp(min=tiny))
        log_total = torch.log(lam.sum(dim=1).clamp(min=tiny))
        joint, time_ll, cond = log_target - total_ci, log_total - total_ci, log_target - log_total
    else:
        log_joint = torch.log(lam.clamp(min=tiny)) - total_ci.unsqueeze(1)
        time_ll = torch.logsumexp(log_joint, dim=1)
        joint = log_joint[idx, target_type]
        cond = joint - time_ll
    type_dist = lam / lam.sum(dim=1, keepdim=True).clamp(min=_COND_TYPE_INTENSITY_FLOOR)
    return {
        "joint": joint,
        "time": time_ll,
        "cond": cond,
        "type_dist": type_dist,
        "target_type": target_type,
        "num_floored": num_floored,
    }


def evaluate_single_pass(model, sequences: List[MVEventData], device, ignore: List[int], ignore_indices: List[int]):
    """Accumulate next-event metrics over whole sequences, batched by length."""
    order = sorted(range(len(sequences)), key=lambda i: -len(sequences[i]))
    lengths = [max(len(sequences[i]), 1) for i in order]
    out = {k: [] for k in ("joint", "time", "cond", "top1", "top5")}
    num_floored = 0
    start = 0
    while start < len(order):
        # ~10k events per batch, as the per-prefix evaluation targets.
        bs = max(1, min(64, 10_000 // lengths[start]))
        idx = order[start : start + bs]
        start += bs
        batch = BatchedMVEventData(mv_events=[sequences[i] for i in idx]).to(device)
        with torch.no_grad(), model.use_ci(model._predictive_ci_config()):
            res = single_pass_batch(model, batch, ignore, ignore_indices)
        if res is None:
            continue
        num_floored += res["num_floored"]
        tt = res["target_type"]
        dist = res["type_dist"]
        k5 = min(5, dist.shape[1])
        out["joint"].append(res["joint"].cpu())
        out["time"].append(res["time"].cpu())
        out["cond"].append(res["cond"].cpu())
        out["top1"].append((dist.argmax(dim=1) == tt).cpu())
        out["top5"].append((dist.topk(k5, dim=1).indices == tt.unsqueeze(1)).any(dim=1).cpu())
    return out, num_floored

"""Shared setup of the evaluation metrics.

The definition of a scored event lives in :func:`torchpp.utils.event_data.scored_event_mask`. This module
holds what every metric around it repeats: the prediction items, the batching heuristics, the
strict-history rule of density-based models, the predictive CI choice, the full-sequence likelihood
loop and the eval-mode/device context. A new next-event metric builds on these instead of copying them.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..tpp.base_tpp import DensityBasedTPP
from ..utils.event_data import BatchedMVEventData, MVEventData, scored_event_mask


COND_TYPE_INTENSITY_FLOOR = 1e-12  # floor on the divisor of the conditional type distribution
EVENTS_PER_BATCH = 10_000  # events one evaluation batch aims at
MAX_SEQUENCES_PER_BATCH = 64


def uses_strict_history(model) -> bool:
    """Whether the history of a target tied with earlier events holds only events strictly before it.

    This is the tie convention of the likelihood of density-based models.
    """
    return isinstance(model, DensityBasedTPP)


def predictive_ci_config(model):
    """The CI configuration for evaluating ``model``: ``None`` for density-based models (no CI)."""
    return None if isinstance(model, DensityBasedTPP) else model._predictive_ci_config()


def sequences_per_batch(length: int, cap: int = MAX_SEQUENCES_PER_BATCH) -> int:
    """Number of full sequences of ``length`` events per batch: about ``EVENTS_PER_BATCH`` events, between 1 and ``cap``."""
    return max(1, min(cap, EVENTS_PER_BATCH // max(int(length), 1)))


def sequence_batch_size(lengths: Sequence[int]) -> int:
    """Number of full sequences per batch for sequences of these lengths (their median sets the size)."""
    return sequences_per_batch(int(np.median(list(lengths))))


def conditional_type_distribution(intensity: torch.Tensor) -> torch.Tensor:
    """``intensity / intensity.sum(-1)`` for ``(..., D)`` intensities, with the divisor floored."""
    return intensity / intensity.sum(dim=-1, keepdim=True).clamp(min=COND_TYPE_INTENSITY_FLOOR)


def next_event_log_likelihoods(
    intensity: torch.Tensor, ci: torch.Tensor, target_type: torch.Tensor, restricted: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Per-target log-likelihoods from ``(B, D)`` intensities at the targets and window cumulative intensities.

    Both inputs already have the ignored and context columns zeroed. Returns ``(joint, time, cond,
    num_floored)``: ``log p(t, m | H)``, ``log p(t | H)``, ``log p(m | t, H)`` and the number of targets whose
    intensity is below the smallest normal number (they are floored there). Quantities stay in log space
    (``log lambda - Lambda``), so a large ``Lambda`` does not underflow. ``restricted`` is True when a type
    is ignored: the time and type factors are then built from the retained totals.
    """
    idx = torch.arange(intensity.shape[0], device=intensity.device)
    tiny = torch.finfo(intensity.dtype).tiny
    num_floored = int((intensity[idx, target_type] < tiny).sum())
    total_ci = ci.sum(dim=1)
    if restricted:
        log_target = torch.log(intensity[idx, target_type].clamp(min=tiny))
        log_total = torch.log(intensity.sum(dim=1).clamp(min=tiny))
        return log_target - total_ci, log_total - total_ci, log_target - log_total, num_floored
    log_joint = torch.log(intensity.clamp(min=tiny)) - total_ci.unsqueeze(1)
    time_ll = torch.logsumexp(log_joint, dim=1)
    joint = log_joint[idx, target_type]
    return joint, time_ll, joint - time_ll, num_floored


def target_type_mask(predictable: torch.Tensor, ignored_types: Sequence[int]) -> torch.Tensor:
    """``(D,)`` bool mask of the types scored as targets: predictable and not ignored."""
    mask = predictable.clone()
    if ignored_types:
        mask[list(ignored_types)] = False
    return mask


@contextmanager
def eval_on_device(model, device, *, no_grad: bool = False) -> Iterator[torch.device]:
    """Eval mode on ``device`` inside the block, with gradients off if ``no_grad``.

    The caller's mode and device are restored afterwards.
    """
    was_training = model.training
    first = next(iter(model.buffers()), None)
    first = first if first is not None else next(iter(model.parameters()), None)
    original_device = first.device if first is not None else None
    try:
        with torch.no_grad() if no_grad else nullcontext():
            model.eval()
            target = torch.device(device)
            model.to(target)
            yield target
    finally:
        model.train(was_training)
        if original_device is not None:
            model.to(original_device)


def iter_sequence_likelihood(model, sequences: Sequence[MVEventData], device, ci_config) -> Iterator[Tuple]:
    """Full-sequence log-likelihood (events plus the censored tail up to ``T_obs``) per length-sorted batch.

    Yields ``(indices, ll, counts)``: the positions in ``sequences`` of the batch, the ``(B,)`` log-likelihoods
    and the ``(B,)`` scored-event counts. Batches follow descending sequence length with
    :func:`sequence_batch_size` sequences each. ``ci_config`` selects the quadrature (``None`` keeps the model's).
    The model must be in eval mode on ``device``; native time units.
    """
    order = sorted(range(len(sequences)), key=lambda i: -len(sequences[i]))
    batch_size = sequence_batch_size([len(s) for s in sequences])
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = BatchedMVEventData(mv_events=[sequences[i] for i in idx]).to(device)
        with torch.no_grad():
            if ci_config is not None:
                with model.use_ci(ci_config):
                    ll = model.likelihood(batch)
            else:
                ll = model.likelihood(batch)
        yield idx, ll, model.num_scored_events(batch)


def _build_prediction_items(
    sequences: List[MVEventData],
    ignore_indices: Optional[List[int]] = None,
    has_origin: bool = False,
    predictable_mask: Optional[torch.Tensor] = None,
    strict_history: bool = False,
) -> List[dict]:
    """Flatten sequences into next-event prediction items, one per scored event.

    The targets are exactly the events the likelihood scores
    (:func:`~torchpp.utils.event_data.scored_event_mask`): real events of predictable
    types; with ``has_origin=True`` this includes the first event (its history is
    empty and the wait is measured from the origin at 0), without an origin the first
    event and events tied with it are history only. Context types stay in the history
    but are never targets.

    With ``strict_history=True`` (density-based models) the history of a target tied with
    earlier events holds only the events strictly before its time, the convention their
    likelihood uses for ties; otherwise it holds every event before the target's position.

    Each item holds ``history`` (the events before the target), ``target_time``,
    ``target_type``, ``valid`` (False for a type in ``ignore_indices``), ``history_length``,
    ``seq_index``, ``event_index`` (position of the target in its sequence) and ``shareable`` (whether the history's encoding can be read from the full
    sequence's). Items are sorted by descending history length so batches pad little.
    """
    _ignore = set(ignore_indices) if ignore_indices else set()
    items = []
    for seq_index, ts_all in enumerate(sequences):
        if len(ts_all) == 0:
            continue
        predictable = predictable_mask
        if predictable is None:
            predictable = torch.ones(int(ts_all.event_types.max()) + 1, dtype=torch.bool)
        device = ts_all.event_types.device
        scored = scored_event_mask(ts_all.to_batch(), predictable.to(device), has_origin)[0]
        for idx in torch.nonzero(scored, as_tuple=False).flatten().tolist():
            target_type = ts_all.event_types[idx]
            n_hist = idx
            if strict_history:
                n_hist = int((ts_all.time_points[:idx] < ts_all.time_points[idx]).sum())
            items.append(
                {
                    "history": MVEventData(
                        ts_all.time_points[:n_hist],
                        ts_all.event_types[:n_hist],
                        covariates=getattr(ts_all, "covariates", None),
                    ),
                    "target_time": ts_all.time_points[idx],
                    "target_type": target_type,
                    # int(): a 0-d tensor never compares equal to the ints in the set.
                    "valid": bool(int(target_type) not in _ignore),
                    "history_length": n_hist,
                    "seq_index": seq_index,
                    "event_index": idx,
                    # The full-sequence encoding of the history equals the history's own one
                    # unless the last history event is tied with the target (an inclusive time
                    # mask then lets it see the target).
                    "shareable": n_hist == 0 or bool(ts_all.time_points[n_hist - 1] < ts_all.time_points[idx]),
                }
            )

    items.sort(key=lambda x: -x["history_length"])
    return items


def resolve_device(model, device) -> torch.device:
    """``device`` if given, else the device of the model's first parameter (or its ``time_scale`` buffer)."""
    if device is not None:
        return torch.device(device)
    for p in model.parameters():
        return p.device
    return model.time_scale.device


def item_batch_size(items, batch_size) -> int:
    """Prediction items per batch: ``batch_size`` if given, else about ``EVENTS_PER_BATCH`` history events (4 to 512 items)."""
    if batch_size is not None:
        return max(1, int(batch_size))
    median_hist = np.median([it["history_length"] for it in items]) if items else 1
    return int(min(512, max(4, EVENTS_PER_BATCH / max(median_hist, 1))))


def iter_item_batches(model, items, batch_size, device):
    """Yield ``(start, stop, batch, t, m, t_last)`` over ``items`` with one shared history computation."""
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        batch = BatchedMVEventData(mv_events=[it["history"] for it in chunk]).to(device)
        t = torch.tensor([float(it["target_time"]) for it in chunk], dtype=torch.float64, device=device)
        m = torch.tensor([int(it["target_type"]) for it in chunk], dtype=torch.long, device=device)
        t_last = torch.tensor(
            [float(it["history"].time_points[-1]) if len(it["history"]) else 0.0 for it in chunk],
            dtype=torch.float64,
            device=device,
        )
        with model.conditioned_on(batch):
            yield start, start + len(chunk), batch, t, m, t_last

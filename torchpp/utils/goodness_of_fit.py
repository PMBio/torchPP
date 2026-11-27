"""Goodness of fit and calibration of a fitted point process.

Time: the probability integral transform of every scored next-event time,
``u_i = F(t_i | H_i) = 1 - exp(-Lambda_i)`` with ``Lambda_i`` the compensator of the ground process
(the predictable types) since the previous scored event. If the model is calibrated, ``u`` is
uniform on [0, 1] (the time-rescaling theorem). Per-type residuals (Meyer) rescale each type's own
event stream.

Marks: expected calibration error, accuracy, macro-F1 and MRR of ``p(m | t_i, H_i)`` and, where the
model provides it, of ``p(m | H_i)``.

All quantities are unit-free; times go in and out in the model's native units. The scored events are
those of :func:`torchpp.utils.evaluation._build_prediction_items`: the censored tail is never
scored, and the first event and events tied with it are scored only when the model has an origin.

Cost: every target is predicted from its own history, so a sequence of ``L`` events costs
``O(L^2)`` history events per call (``mark_calibration`` with ``marginal=True`` adds a grid
computation per target). Measured on a constant-exponential Hawkes process, one sequence takes 0.17 s
at ``L = 200``, 0.43 s at 400 and 1.74 s at 800. For long sequences score a random subset with
``max_events``.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..tpp.base_tpp import DensityBasedTPP, IntensityBasedTPP
from .compile_utils import unwrap_compiled
from .evaluation import _build_prediction_items
from .event_data import BatchedMVEventData, MVEventData, TokenRoles

__all__ = [
    "gof_time_rescaling",
    "mark_calibration",
    "ks_statistic",
    "ks_pvalue",
    "pce",
    "expected_calibration_error",
]


# ---------------------------------------------------------------------------
# Pure array helpers
# ---------------------------------------------------------------------------
def ks_statistic(u) -> float:
    """Two-sided Kolmogorov-Smirnov distance of the samples ``u``, shape ``(N,)``, to Uniform(0, 1).

    Values are clipped to [0, 1]. Returns ``nan`` for an empty input.
    """
    u = np.sort(np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0))
    n = u.size
    if n == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - u), np.max(u - (i - 1) / n)))


def ks_pvalue(D: float, n: int) -> float:
    """Asymptotic p-value of a KS distance ``D`` from ``n`` samples (Kolmogorov series, Stephens' correction).

    Both arguments are positional.
    """
    if n <= 0 or not np.isfinite(D):
        return float("nan")
    root = np.sqrt(n)
    lam = (root + 0.12 + 0.11 / root) * D
    if lam < 0.2:  # the series is 1 to within 1e-9 and oscillates in finite precision
        return 1.0
    k = np.arange(1, 101)
    p = 2.0 * np.sum((-1.0) ** (k - 1) * np.exp(-2.0 * k**2 * lam**2))
    return float(min(max(p, 0.0), 1.0))


def pce(u, num_levels: int = 50) -> float:
    """Probability calibration error of PIT values ``u``, shape ``(N,)``.

    ``(1/M) sum_j | a_j - mean_i 1{u_i <= a_j} |`` with levels ``a_j = j / M``, ``j = 1..M``.
    """
    u = np.asarray(u, dtype=np.float64).ravel()
    if u.size == 0:
        return float("nan")
    levels = np.arange(1, num_levels + 1) / num_levels
    emp = np.searchsorted(np.sort(u), levels, side="right") / u.size
    return float(np.mean(np.abs(levels - emp)))


class _BinAccumulator:
    """Equal-width bins on [0, 1] holding the count, summed confidence and summed outcome."""

    def __init__(self, num_bins: int = 15):
        self.num_bins = num_bins
        self.edges = np.linspace(0.0, 1.0, num_bins + 1)
        self.conf = np.zeros(num_bins)
        self.hit = np.zeros(num_bins)
        self.count = np.zeros(num_bins, dtype=np.int64)

    def update(self, conf, outcome) -> None:
        conf = np.asarray(conf, dtype=np.float64).ravel()
        outcome = np.asarray(outcome, dtype=np.float64).ravel()
        idx = np.clip(np.digitize(conf, self.edges) - 1, 0, self.num_bins - 1)
        np.add.at(self.conf, idx, conf)
        np.add.at(self.hit, idx, outcome)
        np.add.at(self.count, idx, 1)

    def bins(self) -> Dict[str, np.ndarray]:
        """Edges, counts, mean confidence and mean outcome per bin (NaN where a bin is empty)."""
        n = np.maximum(self.count, 1)
        empty = self.count == 0
        return {
            "edges": self.edges.copy(),
            "count": self.count.copy(),
            "confidence": np.where(empty, np.nan, self.conf / n),
            "accuracy": np.where(empty, np.nan, self.hit / n),
        }

    def ece(self) -> float:
        total = self.count.sum()
        if total == 0:
            return float("nan")
        used = self.count > 0
        gap = np.abs(self.hit[used] - self.conf[used]) / total
        return float(gap.sum())


def expected_calibration_error(conf, correct, num_bins: int = 15) -> float:
    """Expected calibration error with ``num_bins`` equal-width bins on [0, 1].

    ``sum_b (n_b / N) |acc_b - conf_b|`` for confidences ``conf`` and 0/1 outcomes ``correct``.
    Passing all (probability, indicator) pairs of all classes gives the classwise ECE.
    """
    acc = _BinAccumulator(num_bins)
    acc.update(conf, correct)
    return acc.ece()


# ---------------------------------------------------------------------------
# Item pipeline
# ---------------------------------------------------------------------------
def _resolve_device(model, device) -> torch.device:
    if device is not None:
        return torch.device(device)
    for p in model.parameters():
        return p.device
    return model.time_scale.device


def _sequence_order(items) -> np.ndarray:
    """Item indices ordered by sequence, then by position in the sequence (the sort is stable)."""
    seq = np.array([it["seq_index"] for it in items])
    hist = np.array([it["history_length"] for it in items])
    return np.lexsort((hist, seq))


def _mark_ties(items, sequences, strict: bool, has_origin: bool) -> None:
    """Set ``item["tie"]``: the target's time does not exceed the previous event's time in its sequence.

    The previous event is read from the full sequence, so the flag does not depend on which items
    are scored. With a strict history the position of a target in a tied group follows from the
    order of the group's items.
    """
    seen: Dict[Tuple[int, float], int] = {}
    for i in _sequence_order(items):
        it = items[i]
        s, tau = it["seq_index"], float(it["target_time"])
        pos = it["history_length"]
        if strict:
            k = seen.get((s, tau), 0)
            seen[(s, tau)] = k + 1
            pos += k
        if pos > 0:
            it["tie"] = tau <= float(sequences[s].time_points[pos - 1])
        else:
            it["tie"] = has_origin and tau <= 0.0


def _select_items(model, sequences, roles, max_events, seed):
    """Prediction items and the indices of the scored ones.

    Every event after the conditioning start is an item, context-type targets included, so that
    the compensator of the window ending at it can enter a path sum. An item is ``valid`` (scored)
    when its type is predictable and not ignored. A subsample draws from the valid items only
    (``default_rng(seed).choice(n, max_events, False)``, sorted), which equals the paper's
    calibration script when no type is ignored.

    Returns ``(items, valid_idx, subsampled, roles, retained)``, ``retained`` being the ``(D,)`` mask of
    predictable, non-ignored types.
    """
    roles = model.token_roles if roles is None else roles
    predictable = roles.predictable_mask(model.D)
    retained = predictable.clone()
    if roles.ignored_types:
        retained[list(roles.ignored_types)] = False
    strict = isinstance(model, DensityBasedTPP)
    items = _build_prediction_items(
        list(sequences),
        list(roles.ignored_types) or None,
        has_origin=roles.has_origin,
        predictable_mask=torch.ones(model.D, dtype=torch.bool),
        strict_history=strict,
    )
    for it in items:
        it["valid"] = it["valid"] and bool(predictable[int(it["target_type"])])
    _mark_ties(items, sequences, strict, roles.has_origin)
    valid_idx = [i for i, it in enumerate(items) if it["valid"]]
    subsampled = False
    if max_events is not None and len(valid_idx) > max_events:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(len(valid_idx), size=max_events, replace=False))
        valid_idx = [valid_idx[i] for i in sel]
        subsampled = True
    return items, valid_idx, subsampled, roles, retained


def _batch_size(items, batch_size) -> int:
    if batch_size is not None:
        return max(1, int(batch_size))
    median_hist = np.median([it["history_length"] for it in items]) if items else 1
    return int(min(512, max(4, 10_000 / max(median_hist, 1))))


def _iter_batches(model, items, batch_size, device):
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


class _EvalMode:
    """Put ``model`` in eval mode and gradients off, restoring the previous mode."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.was_training = self.model.training
        self.model.eval()
        self._ctx = torch.no_grad()
        self._ctx.__enter__()

    def __exit__(self, *exc):
        self._ctx.__exit__(*exc)
        self.model.train(self.was_training)


# ---------------------------------------------------------------------------
# Time rescaling
# ---------------------------------------------------------------------------
def gof_time_rescaling(
    model,
    sequences: Sequence[MVEventData],
    *,
    max_events: Optional[int] = None,
    seed: int = 0,
    per_type: bool = True,
    num_levels: int = 50,
    roles: Optional[TokenRoles] = None,
    batch_size: Optional[int] = None,
    device=None,
) -> Dict[str, Any]:
    """Time-rescaling goodness of fit of ``model`` on ``sequences`` (native time units).

    For every scored event ``i`` the ground PIT is ``u_i = 1 - exp(-Lambda_i)``, with ``Lambda_i``
    the compensator of the retained types (predictable and not ignored) accumulated along the
    observed path since the previous scored event. Without context or ignored types this is the
    window ``(t_{i-1}, t_i]`` and ``Lambda_i = -log S(t_i | H_i)`` from ``model.survival_time``;
    with them, the windows of the intervening context and ignored events are summed, so those
    events do not restart the clock. ``u`` is uniform for a calibrated model. A target whose time
    does not exceed the time it is measured from (a tie) has ``u = 0``; ties are excluded from the
    statistics and counted. Cumulative intensities use the deterministic predictive rule.

    Args:
        model: A fitted :class:`~torchpp.tpp.base_tpp.TemporalPointProcess`.
        sequences: Event sequences in the model's native time units.
        max_events: Score a random subset of this many events (``default_rng(seed).choice``
            without replacement, sorted). ``None`` scores all.
        seed: Seed of the subset draw.
        per_type: Also compute per-type residuals (needs an intensity model and all events,
            so it is skipped when ``max_events`` selects a subset).
        num_levels: Number ``M`` of levels of the probability calibration error.
        roles: Token roles overriding ``model.token_roles`` for event selection, context and
            ignored types.
        batch_size: Events per forward pass; ``None`` picks about 10 000 history events.
        device: Device to evaluate on; default the model's.

    Returns:
        Dict with ``n_events`` (tie-free), ``n_ties``, ``tie_fraction``, ``ks_D``,
        ``ks_D_with_ties``, ``ks_pvalue`` (asymptotic, secondary), ``pce``, ``mean_lambda``,
        ``var_lambda`` (1 and 1 for a calibrated model), ``qq`` (``(200,)`` empirical quantiles of the
        tie-free ``u`` at ``(j - 0.5) / 200``), ``u`` (tie-free PIT, ``(n_events,)`` float64 array),
        ``ground_reason`` (``None``, or why the ground statistics are ``nan``: a density model with
        ignored types has no retained compensator) and ``per_type``: ``None`` with ``per_type_reason``,
        or a dict with ``ks_D``, ``n``, ``n_zero_gap`` per type, ``pooled_ks_D`` and ``pooled_n`` of the
        Meyer residuals.
    """
    model = unwrap_compiled(model)
    device = _resolve_device(model, device)
    items, valid_idx, subsampled, roles, retained = _select_items(model, sequences, roles, max_events, seed)
    is_intensity = isinstance(model, IntensityBasedTPP)
    plain = bool(retained.all())
    if plain:
        items, pos = [items[i] for i in valid_idx], np.arange(len(valid_idx))
    else:
        pos = np.array(valid_idx, dtype=np.int64)
    ground_reason = None
    if not plain and not is_intensity and roles.ignored_types:
        ground_reason = "a density-based model has no compensator restricted to the retained types"

    reason = None
    want_ci = per_type
    if per_type and not is_intensity:
        reason, want_ci = "the model has no per-type cumulative intensity (density-based)", False
    elif per_type and subsampled:
        reason, want_ci = "per-type residuals need complete sequences; max_events selected a subset", False
    elif not per_type:
        reason = "per_type=False"

    n = len(items)
    cols = np.flatnonzero(retained.numpy())
    log_surv = np.zeros(n)
    window = np.zeros(n)  # retained compensator of each item's own window
    last_np = np.zeros(n)
    ci = np.zeros((n, cols.size)) if want_ci else None
    keep = retained.to(device)
    cols_t = torch.as_tensor(cols, device=device)
    bs = _batch_size(items, batch_size)
    cfg = model._predictive_ci_config() if is_intensity else None
    with _EvalMode(model):
        for lo, hi, batch, t, _, t_last in _iter_batches(model, items, bs, device):
            c = None
            if is_intensity and (not plain or want_ci):
                c = model.cumulative_intensity(t, batch, T_low=t_last, ci_config=cfg).double()
            if plain:
                log_surv[lo:hi] = model.survival_time(t, batch, log=True).double().cpu().numpy()
            elif is_intensity:
                window[lo:hi] = c.masked_fill(~keep, 0.0).sum(dim=1).cpu().numpy()
            elif ground_reason is None:
                window[lo:hi] = -model.survival_time(t, batch, log=True).double().cpu().numpy()
            if want_ci:
                ci[lo:hi] = c.index_select(1, cols_t).cpu().numpy()
            last_np[lo:hi] = t_last.cpu().numpy()

    if plain:
        lam_all = -log_surv
        tie_all = np.array([it["tie"] for it in items], dtype=bool)
    elif ground_reason is None:
        lam_all, tie_all = _bridge_windows(items, window, last_np)
    else:
        lam_all, tie_all = np.full(n, np.nan), np.zeros(n, dtype=bool)
    lam, tie = lam_all[pos], tie_all[pos]
    u = -np.expm1(-lam)
    u_all, u_tf, lam_tf = u, u[~tie], lam[~tie]
    n_scored = int(u.size)
    n_ties = int(tie.sum())

    pg = (np.arange(1, 201) - 0.5) / 200.0
    ks = ks_statistic(u_tf)
    out = {
        "n_events": int(u_tf.size),
        "n_ties": n_ties,
        "tie_fraction": n_ties / n_scored if n_scored else 0.0,
        "ks_D": ks,
        "ks_D_with_ties": ks_statistic(u_all),
        "ks_pvalue": ks_pvalue(ks, u_tf.size),
        "pce": pce(u_tf, num_levels),
        "mean_lambda": float(lam_tf.mean()) if lam_tf.size else float("nan"),
        "var_lambda": float(lam_tf.var()) if lam_tf.size else float("nan"),
        "qq": np.quantile(u_tf, pg) if u_tf.size else np.full(pg.shape, np.nan),
        "u": u_tf,
        "ground_reason": ground_reason,
        "per_type": None,
        "per_type_reason": reason,
    }
    if want_ci:
        out["per_type"] = _meyer_residuals(items, ci, cols, roles.has_origin)
    return out


def _bridge_windows(items, window: np.ndarray, last_time: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Retained compensator along the path from the previous scored event, and the tie flags.

    ``window[i]`` is the retained compensator of item ``i``'s own window. Items that are not scored
    (ignored or context targets) add their window to the running sum, which a scored item reads and
    resets. The first window of a sequence starts at its conditioning start (the origin, or the last
    event of the first item's history).
    """
    lam = np.zeros(len(items))
    tie = np.zeros(len(items), dtype=bool)
    current = None
    for i in _sequence_order(items):
        it = items[i]
        if it["seq_index"] != current:
            current, acc, start = it["seq_index"], 0.0, last_time[i]
        acc += window[i]
        if it["valid"]:
            tau = float(it["target_time"])
            lam[i], tie[i] = acc, tau <= start
            acc, start = 0.0, tau
    return lam, tie


def _meyer_residuals(items, ci: np.ndarray, cols: np.ndarray, has_origin: bool) -> Dict[str, Any]:
    """Per-type KS distance of ``1 - exp(-r)``, ``r`` the type's compensator between its own events.

    ``ci[i, j]`` is the cumulative intensity of type ``cols[j]`` over item ``i``'s window (last
    history event, target]; every event after the conditioning start is an item, so the windows
    chain along the observed path. The increments are summed between a type's consecutive events;
    the stretch before its first event (from the origin when the model has one, otherwise from the
    first event) and the censored tail are dropped. A zero gap between two events of the type is
    excluded and counted.
    """
    col_of = {int(k): j for j, k in enumerate(cols)}
    resid: Dict[int, List[float]] = {k: [] for k in col_of}
    zero_gap = {k: 0 for k in col_of}
    current = None
    for i in _sequence_order(items):
        it = items[i]
        if it["seq_index"] != current:
            current = it["seq_index"]
            acc = np.zeros(cols.size)
            seen = np.full(cols.size, has_origin)
            last_s = np.zeros(cols.size)
            hist = it["history"]
            for k, s in zip(hist.event_types.tolist(), hist.time_points.tolist()):
                if k in col_of:
                    seen[col_of[k]], last_s[col_of[k]] = True, s
        acc += ci[i]
        k = int(it["target_type"])
        if k not in col_of:
            continue
        j, s = col_of[k], float(it["target_time"])
        if seen[j]:
            if s - last_s[j] <= 0.0:
                zero_gap[k] += 1
            else:
                resid[k].append(acc[j])
        seen[j], last_s[j], acc[j] = True, s, 0.0
    u_k = {k: -np.expm1(-np.asarray(r)) for k, r in resid.items()}
    pooled = np.concatenate(list(u_k.values())) if u_k else np.zeros(0)
    return {
        "ks_D": {k: ks_statistic(v) for k, v in u_k.items()},
        "n": {k: int(v.size) for k, v in u_k.items()},
        "n_zero_gap": zero_gap,
        "pooled_ks_D": ks_statistic(pooled),
        "pooled_n": int(pooled.size),
    }


# ---------------------------------------------------------------------------
# Mark calibration
# ---------------------------------------------------------------------------
def _restrict(p: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Zero the non-retained columns of ``p`` and renormalise rows."""
    p = p.double().masked_fill(~keep.unsqueeze(0), 0.0)
    return p / p.sum(dim=1, keepdim=True).clamp_min(1e-300)


class _MarkStats:
    """Streaming top-label / classwise ECE, accuracy, MRR and per-type counts for one distribution."""

    def __init__(self, D: int, num_bins: int):
        self.top = _BinAccumulator(num_bins)
        self.cw = _BinAccumulator(num_bins)
        self.rr_sum = 0.0
        self.n = 0
        self.correct = 0
        self.tp = np.zeros(D, dtype=np.int64)
        self.support = np.zeros(D, dtype=np.int64)
        self.predicted = np.zeros(D, dtype=np.int64)

    def update(self, p: np.ndarray, target: np.ndarray, keep: np.ndarray) -> None:
        pred = p.argmax(axis=1)
        hit = pred == target
        self.top.update(p.max(axis=1), hit)
        onehot = np.zeros_like(p)
        onehot[np.arange(len(target)), target] = 1.0
        self.cw.update(p[:, keep], onehot[:, keep])
        p_true = p[np.arange(len(target)), target][:, None]
        in_set = keep[None, :]
        greater = ((p > p_true) & in_set).sum(axis=1)
        equal = ((p == p_true) & in_set).sum(axis=1)  # includes the true type itself
        self.rr_sum += float((1.0 / (1.0 + greater + 0.5 * (equal - 1))).sum())
        self.n += len(target)
        self.correct += int(hit.sum())
        np.add.at(self.tp, target[hit], 1)
        np.add.at(self.support, target, 1)
        np.add.at(self.predicted, pred, 1)

    def result(self, keep: np.ndarray, prefix: str) -> Dict[str, Any]:
        tp, support, predicted = self.tp.astype(float), self.support, self.predicted
        present = keep & (support > 0)
        f1 = 2 * tp[present] / (support[present] + predicted[present])
        return {
            prefix + "top_label_ece": self.top.ece(),
            prefix + "classwise_ece": self.cw.ece(),
            prefix + "top1_accuracy": self.correct / self.n if self.n else float("nan"),
            prefix + "macro_f1": float(f1.mean()) if f1.size else float("nan"),
            prefix + "n_types_excluded_macro_f1": int(keep.sum() - present.sum()),
            prefix + "mrr": self.rr_sum / self.n if self.n else float("nan"),
        }


def mark_calibration(
    model,
    sequences: Sequence[MVEventData],
    *,
    max_events: Optional[int] = None,
    seed: int = 0,
    num_bins: int = 15,
    marginal: bool = True,
    roles: Optional[TokenRoles] = None,
    batch_size: Optional[int] = None,
    device=None,
    return_bins: bool = False,
) -> Dict[str, Any]:
    """Calibration and accuracy of the predicted event type on ``sequences``.

    The type distribution at the true event time, ``p(m | t_i, H_i)`` from
    ``model.prob_mark_given_time``, has its ignored and context types set to zero and is
    renormalised. Ties are kept. Reported:

    * ``top_label_ece``: confidence ``max_m p`` against the indicator that the argmax is the true
      type, ``num_bins`` equal-width bins on [0, 1].
    * ``classwise_ece``: all (``p_m``, ``1{m = true}``) pairs over events and retained types pooled
      into the same bins.
    * ``top1_accuracy``, ``mrr`` (mean reciprocal rank of the true type, ties share their average
      rank), ``macro_f1`` over the types present among the targets, and
      ``n_types_excluded_macro_f1``, the retained types absent from the targets.

    With ``marginal=True`` the same metrics are returned under a ``marginal_`` prefix for
    ``p(m | H_i)`` (``model.prob_mark``, a time-integrated grid computation), or ``None`` when the
    model does not provide it.

    Args:
        model: A fitted :class:`~torchpp.tpp.base_tpp.TemporalPointProcess`.
        sequences: Event sequences in the model's native time units.
        max_events: Score a random subset of this many events (as in :func:`gof_time_rescaling`).
        seed: Seed of the subset draw.
        num_bins: Number of ECE bins.
        marginal: Also score ``p(m | H)``.
        roles: Token roles overriding ``model.token_roles``.
        batch_size: Events per forward pass; ``None`` picks about 10 000 history events.
        device: Device to evaluate on; default the model's.
        return_bins: Also return the top-label reliability bins under ``bins`` (and
            ``marginal_bins`` when ``marginal=True`` and available), each a dict of arrays
            ``edges`` ``(num_bins + 1,)``, ``count``, ``confidence`` (mean confidence) and
            ``accuracy`` ``(num_bins,)``; empty bins have NaN ``confidence`` and ``accuracy``.

    Returns:
        Dict with ``n_events`` and the metrics above (``top_label_ece``, ``classwise_ece``,
        ``top1_accuracy``, ``macro_f1``, ``n_types_excluded_macro_f1``, ``mrr``), plus the same
        keys with the ``marginal_`` prefix when ``marginal=True``.
    """
    model = unwrap_compiled(model)
    device = _resolve_device(model, device)
    items, valid_idx, _, roles, retained = _select_items(model, sequences, roles, max_events, seed)
    items = [items[i] for i in valid_idx]
    keep_t = retained.to(device)
    keep = retained.numpy()

    stats = _MarkStats(model.D, num_bins)
    marg = _MarkStats(model.D, num_bins) if marginal else None
    bs = _batch_size(items, batch_size)
    with _EvalMode(model):
        for _, _, batch, t, m, _ in _iter_batches(model, items, bs, device):
            target = m.cpu().numpy()
            stats.update(_restrict(model.prob_mark_given_time(t, batch, log=False), keep_t).cpu().numpy(), target, keep)
            if marg is not None:
                try:
                    pm = model.prob_mark(batch, log=False)
                except NotImplementedError:
                    marg = None
                else:
                    marg.update(_restrict(pm, keep_t).cpu().numpy(), target, keep)

    out = {"n_events": stats.n}
    out.update(stats.result(keep, ""))
    if return_bins:
        out["bins"] = stats.top.bins()
    if marginal:
        if marg is not None and marg.n:
            out.update(marg.result(keep, "marginal_"))
        else:
            out.update({"marginal_" + k: None for k in
                        ("top_label_ece", "classwise_ece", "top1_accuracy", "macro_f1",
                         "n_types_excluded_macro_f1", "mrr")})
        if return_bins:
            out["marginal_bins"] = marg.top.bins() if marg is not None and marg.n else None
    return out

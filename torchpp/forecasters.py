"""Trainable long-horizon forecasters: Next-K and DeTPP.

Adapted from the HoTPP benchmark (https://github.com/ivan-chai/hotpp-benchmark, Apache License 2.0;
``hotpp/modules/next_k.py``, ``hotpp/losses/next_k.py``, ``hotpp/losses/detection.py`` and the DeTPP method
configs ``experiments/methods/detection.yaml``, commit a3431c76088924182464d5531d1be1bc6b524098) and from
Karpukhin and Savchenko, "DeTPP: Leveraging Object Detection for Robust Long-Horizon Event Prediction"
(arXiv:2408.13131). The Apache-2.0 LICENSE of that repository carries no copyright line; credit goes to Ivan
Karpukhin and the HoTPP contributors. See ``THIRD_PARTY_NOTICES.md``. The code is a PyTorch re-implementation of the
loss definitions for single sequences, not a copy of the Lightning modules.

Like the statistical baselines of ``torchpp.forecast_baselines`` these are not temporal point processes: no
intensity, density or likelihood, and they are outside the TPP registry. Unlike them they are trained
(``fit_forecaster``). Each has ``predict(history, horizon)`` returning a ``HorizonPrediction``, so it plugs into
``torchpp.utils.horizon_metrics.evaluate_forecaster``.

Both read a sequence with a GRU over ``(dt / time_scale, type embedding)``, where ``dt`` is the gap to the previous
event (0 for the first). The state after event ``i`` forecasts the events ``i+1 .. i+K``. Predicted times are
offsets from ``t_i`` in native units (``time_scale`` times a positive network output).

* ``NextK``: ``K`` heads, head ``j`` predicts the ``j``-th next event position-aligned (time offset and type).
  Loss: mean absolute error of the time offset (in units of ``time_scale``) plus cross-entropy of the type.
  Only positions with all ``K`` later events contribute, as in HoTPP's ``NextKLoss``. Remaining deviations: the
  time offsets are cumulative softplus increments (monotone in ``j``) scaled by ``time_scale``, and the time loss
  is a plain MAE (HoTPP's ``TimeMAELoss`` smoothing and ``max_delta`` were not available to compare).
* ``DeTPP``: ``K`` heads, each with a presence logit, type logits and a time offset. The targets of a position are
  the next events inside ``horizon`` (at most ``K``); they are assigned to heads one-to-one by minimum-cost
  matching, the matched heads get the MAE and cross-entropy terms and a presence target of 1, all others a
  presence target of 0. Inference keeps the heads whose presence logit exceeds a per-head threshold calibrated
  during training, sorted by time. The loss, matching cost, calibration and
  inference follow HoTPP's ``DetectionLoss``; see the ``DeTPP`` docstring for the remaining deviations.
"""

from copy import deepcopy
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .utils.horizon_metrics import HorizonPrediction, linear_sum_assignment

__all__ = ["NextK", "DeTPP", "fit_forecaster", "detection_assignment"]


def _batch(sequences: Sequence[Any], max_len: Optional[int] = None, offsets: Optional[Sequence[int]] = None):
    """Right-padded ``times (B, L)``, ``types (B, L)`` and ``mask (B, L)`` of event sequences."""
    ts, ys = [], []
    for i, s in enumerate(sequences):
        t = torch.as_tensor(s.time_points, dtype=torch.float32)
        y = torch.as_tensor(s.event_types, dtype=torch.long)
        if max_len is not None and len(t) > max_len:
            o = 0 if offsets is None else int(offsets[i]) % (len(t) - max_len + 1)
            t, y = t[o:o + max_len], y[o:o + max_len]
        ts.append(t)
        ys.append(y)
    L = max(len(t) for t in ts)
    times = torch.zeros(len(ts), L)
    types = torch.zeros(len(ts), L, dtype=torch.long)
    mask = torch.zeros(len(ts), L, dtype=torch.bool)
    for b, (t, y) in enumerate(zip(ts, ys)):
        times[b, :len(t)] = t
        types[b, :len(t)] = y
        mask[b, :len(t)] = True
    return times, types, mask


def _targets(times: Tensor, types: Tensor, mask: Tensor, k: int):
    """Next ``k`` events after every position. Returns offsets ``(B, L, k)``, types and validity masks.

    Position ``i`` of a row is valid when it is an event; target ``j`` is valid when event ``i + 1 + j`` exists.
    """
    B, L = times.shape
    idx = torch.arange(L)[:, None] + 1 + torch.arange(k)[None, :]  # (L, k)
    inside = idx < L
    idx = idx.clamp(max=L - 1)
    t = times[:, idx]  # (B, L, k)
    y = types[:, idx]
    valid = mask[:, idx] & inside[None] & mask[:, :, None]
    return t - times[:, :, None], y, valid


class _Forecaster(nn.Module):
    """GRU backbone shared by the forecasters; heads are defined by subclasses."""

    def __init__(self, num_types: int, k: int, out_per_head: int, *, hidden: int = 32, num_layers: int = 1):
        super().__init__()
        if num_types < 1 or k < 1:
            raise ValueError("num_types and k must be >= 1.")
        self.num_types, self.k, self.hidden = num_types, k, hidden
        self.emb = nn.Embedding(num_types, hidden)
        self.rnn = nn.GRU(1 + hidden, hidden, num_layers=num_layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, k * out_per_head))
        self.register_buffer("time_scale", torch.ones(()))

    def set_time_scale(self, scale: float) -> None:
        """Unit of the time offsets, native units; fit_forecaster sets it to the mean training gap."""
        if not scale > 0:
            raise ValueError("time scale must be positive.")
        self.time_scale.fill_(float(scale))

    def _encode(self, times: Tensor, types: Tensor) -> Tensor:
        """Hidden state after every event, ``(B, L, hidden)``; causal, so right padding does not leak."""
        dt = torch.zeros_like(times)
        dt[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp(min=0)
        x = torch.cat([torch.log1p(dt / self.time_scale)[..., None], self.emb(types)], dim=-1)
        return self.rnn(x)[0]

    def _history(self, history: Any):
        t = torch.as_tensor(history.time_points, dtype=torch.float32)
        y = torch.as_tensor(history.event_types, dtype=torch.long)
        if len(t) == 0:
            raise ValueError("The history must contain at least one event.")
        return t[None], y[None]

    def training_loss(self, times: Tensor, types: Tensor, mask: Tensor):
        """Loss over the padded batch; returns ``(loss, parts)`` with detached floats in ``parts``."""
        raise NotImplementedError

    def predict(self, history: Any, horizon: float) -> HorizonPrediction:
        """Predicted events after the last event of ``history``.

        Args:
            history: Object with ``time_points`` ``(L,)`` and ``event_types`` ``(L,)``, ``L >= 1``.
            horizon: Window length, native units; accepted for the ``evaluate_forecaster`` interface (the
                forecast does not depend on it).

        Returns:
            ``HorizonPrediction`` with absolute native times sorted ascending and integer types.
        """
        raise NotImplementedError


class NextK(_Forecaster):
    """Predict the next ``k`` events at once (HoTPP's IFTPP-K / RMTPP-K with MAE + cross-entropy).

    Head ``j`` outputs the time offset of the ``j``-th next event from the last event, as the cumulative sum of
    positive increments (so offsets increase with ``j``), and the logits of its type.

    Args:
        num_types: Number of event types.
        k: Number of predicted events.
        hidden: GRU and head width.
        num_layers: GRU layers.
    """

    def __init__(self, num_types: int, k: int, *, hidden: int = 32, num_layers: int = 1):
        super().__init__(num_types, k, 1 + num_types, hidden=hidden, num_layers=num_layers)

    def _heads(self, h: Tensor):
        out = self.head(h).reshape(*h.shape[:-1], self.k, 1 + self.num_types)
        offsets = torch.cumsum(F.softplus(out[..., 0]), dim=-1) * self.time_scale
        return offsets, out[..., 1:]

    def training_loss(self, times, types, mask):
        offsets, logits = self._heads(self._encode(times, types))
        tgt_dt, tgt_y, valid = _targets(times, types, mask, self.k)
        valid = valid & valid[..., -1:]  # full windows only: all k targets exist
        n = valid.sum().clamp(min=1)
        mae = ((offsets - tgt_dt).abs() / self.time_scale * valid).sum() / n
        ce = (F.cross_entropy(logits.reshape(-1, self.num_types), tgt_y.reshape(-1), reduction="none")
              .reshape(valid.shape) * valid).sum() / n
        return mae + ce, {"mae": float(mae.detach()), "ce": float(ce.detach())}

    @torch.no_grad()
    def predict(self, history, horizon):
        was = self.training
        self.eval()
        try:
            t, y = self._history(history)
            offsets, logits = self._heads(self._encode(t, y)[:, -1])
        finally:
            self.train(was)
        times = t[0, -1].double().numpy() + offsets[0].double().numpy()
        scores = torch.log_softmax(logits[0], dim=-1).double().numpy()
        order = np.argsort(times, kind="stable")
        return HorizonPrediction(times[order], scores[order].argmax(-1).astype(np.int64), scores[order])


def detection_assignment(cost: np.ndarray) -> np.ndarray:
    """Minimum-cost one-to-one assignment of ``T`` targets to ``K >= T`` heads.

    Args:
        cost: ``(T, K)`` cost of assigning target ``t`` to head ``h``.

    Returns:
        ``(T,)`` int array, the head of every target.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.shape[0] > cost.shape[1]:
        raise ValueError("More targets than heads.")
    rows, cols = linear_sum_assignment(cost)
    out = np.full(cost.shape[0], -1, dtype=np.int64)
    out[rows] = cols
    return out


class DeTPP(_Forecaster):
    """Detection-style forecaster: ``k`` heads with presence, type and time offset, trained by matching.

    Follows HoTPP's ``DetectionLoss``. At every event the targets are the next events with offset below ``horizon``
    (at most ``k``). The matching cost of target ``t`` and head ``h`` is ``w_time * |offset_h - dt_t| / time_scale +
    w_label * CE(type_h, y_t) + w_presence * (BCE_pos(h) - BCE_neg(h))``; the assignment is the minimum-cost
    one-to-one matching. The loss is the sum of three means: the time MAE and the type cross-entropy over matched
    pairs of the batch, and the presence BCE over all heads of all positions (target 1 for matched heads, 0 for the
    others; positions without a target train every presence to 0). A batch without any matched pair has zero loss.

    During training each head keeps an exponential moving average (``momentum``) of its match frequency and of the
    ``1 - prior`` quantile (interpolated between neighbouring order statistics, with the previous prior) of its
    presence logits, both over positions with a full window of ``k`` later events, from priors 1 and thresholds 0.
    ``predict`` keeps the heads above that threshold.

    Remaining deviations from HoTPP: GRU backbone and head instead of its Lightning modules; the time loss is
    ``|offset - dt| / time_scale`` on a ``softplus`` output (HoTPP's ``TimeMAELoss`` smoothing and ``max_delta`` were
    not available to compare); no ``loss_subset``, ``prefetch_factor`` or next-item auxiliary loss (HoTPP's default
    weight is 0); SciPy/NumPy assignment instead of ``torch_linear_assignment``; ``predict`` keeps at least the
    most probable head.

    Args:
        num_types: Number of event types.
        k: Number of heads.
        horizon: Targets farther than this from the position are not matched, native units; ``None`` for all
            ``k`` next events.
        hidden: GRU and head width.
        num_layers: GRU layers.
        match_weights: Weights of the matching cost terms keyed ``"_presence"``, ``"timestamps"``, ``"labels"``
            as in HoTPP: ``None`` weighs all three by 1, a dict uses only the listed terms. The training loss is
            not weighted.
        momentum: Calibration moving-average weight of a new batch.
        select: ``"threshold"`` returns the heads above their threshold, ``"all"`` returns all ``k`` heads (OTD with
            ``otd_steps`` above the thresholded count needs this). With ``"threshold"``, at least the most probable
            head is returned.
        probs: ``"odds"`` returns ``exp(presence logit)`` as ``HorizonPrediction.probs`` like HoTPP's
            ``PRESENCE_PROB`` (T-mAP then ranks by label score plus the presence logit), ``"sigmoid"`` returns the
            presence probability.
    """

    def __init__(self, num_types: int, k: int, *, horizon: Optional[float] = None, hidden: int = 32,
                 num_layers: int = 1, match_weights: Optional[Dict[str, float]] = None, momentum: float = 0.1,
                 select: str = "threshold", probs: str = "odds"):
        super().__init__(num_types, k, 2 + num_types, hidden=hidden, num_layers=num_layers)
        if select not in ("threshold", "all"):
            raise ValueError("select must be 'threshold' or 'all'.")
        if probs not in ("odds", "sigmoid"):
            raise ValueError("probs must be 'odds' or 'sigmoid'.")
        w = {"_presence": 1.0, "timestamps": 1.0, "labels": 1.0} if match_weights is None else dict(match_weights)
        if set(w) - {"_presence", "timestamps", "labels"}:
            raise ValueError("match_weights keys must be '_presence', 'timestamps', 'labels'.")
        self.horizon, self.momentum, self.select, self.probs = horizon, momentum, select, probs
        self.w_presence, self.w_time, self.w_label = (w.get("_presence", 0.0), w.get("timestamps", 0.0),
                                                      w.get("labels", 0.0))
        self.register_buffer("thresholds", torch.zeros(k))
        self.register_buffer("priors", torch.ones(k))

    def _heads(self, h: Tensor):
        out = self.head(h).reshape(*h.shape[:-1], self.k, 2 + self.num_types)
        return out[..., 0], out[..., 1:1 + self.num_types], F.softplus(out[..., -1]) * self.time_scale

    def _pairwise_cost(self, pres, logits, offsets, tgt_dt, tgt_y):
        """``(P, T, K)`` matching cost for positions ``P`` with ``T`` target slots."""
        mae = (offsets[:, None, :] - tgt_dt[:, :, None]).abs() / self.time_scale
        logp = torch.log_softmax(logits, dim=-1)  # (P, K, C)
        ce = -torch.gather(logp, 2, tgt_y[:, None, :].expand(-1, self.k, -1)).transpose(1, 2)  # (P, T, K)
        presence = -F.logsigmoid(pres) + F.logsigmoid(-pres)  # BCE_pos - BCE_neg
        return self.w_time * mae + self.w_label * ce + self.w_presence * presence[:, None, :]

    def training_loss(self, times, types, mask):
        h = self._encode(times, types)
        tgt_dt, tgt_y, valid = _targets(times, types, mask, self.k)
        if self.horizon is not None:
            valid = valid & (tgt_dt < self.horizon)
        pos = mask
        pres, logits, offsets = (x[pos] for x in self._heads(h))  # (P, K), (P, K, C), (P, K)
        tgt_dt, tgt_y, valid = tgt_dt[pos], tgt_y[pos], valid[pos]
        P = pres.shape[0]
        assign = torch.full((P, self.k), -1, dtype=torch.long)
        with torch.no_grad():
            cost = self._pairwise_cost(pres, logits, offsets, tgt_dt, tgt_y).cpu().numpy()
            counts = valid.sum(-1).tolist()
            for p in range(P):
                n = counts[p]
                if n:
                    assign[p, :n] = torch.from_numpy(detection_assignment(cost[p, :n]))
        pair = assign >= 0
        pi, ti = pair.nonzero(as_tuple=True)
        hi = assign[pi, ti]
        target = torch.zeros_like(pres)
        target[pi, hi] = 1.0
        n_pairs = max(int(pair.sum()), 1)
        mae = ((offsets[pi, hi] - tgt_dt[pi, ti]).abs() / self.time_scale).sum() / n_pairs
        ce = F.cross_entropy(logits[pi, hi], tgt_y[pi, ti], reduction="sum") / n_pairs
        bce = F.binary_cross_entropy_with_logits(pres, target, reduction="mean")
        if self.training:
            lengths = mask.sum(1)
            pos_index = torch.cat([torch.arange(n) for n in lengths.tolist()])
            full = pos_index + self.k < torch.repeat_interleave(lengths, lengths)
            self._calibrate(pres.detach(), target, full)
        if not bool(pair.any()):
            return (pres.sum() + logits.sum() + offsets.sum()) * 0, {"mae": 0.0, "ce": 0.0, "presence": 0.0}
        loss = mae + ce + bce
        return loss, {"mae": float(mae.detach()), "ce": float(ce.detach()), "presence": float(bce.detach())}

    @torch.no_grad()
    def _calibrate(self, pres: Tensor, matched: Tensor, full: Tensor) -> None:
        """Moving averages of head match frequencies and presence-logit quantiles over full-window positions."""
        pres, matched = pres[full], matched[full]
        V = pres.shape[0]
        if V == 0:
            return
        m = self.momentum
        sorted_logits = torch.sort(pres, dim=0)[0]  # (V, K)
        idx = (1 - self.priors) * V
        lo = idx.floor().long().clip(max=V - 1)
        hi = idx.ceil().long().clip(max=V - 1)
        q = 0.5 * (sorted_logits.take_along_dim(lo[None], 0)[0] + sorted_logits.take_along_dim(hi[None], 0)[0])
        self.thresholds.copy_(self.thresholds * (1 - m) + q * m)
        self.priors.copy_(self.priors * (1 - m) + matched.mean(0) * m)

    @torch.no_grad()
    def predict(self, history, horizon):
        was = self.training
        self.eval()
        try:
            t, y = self._history(history)
            pres, logits, offsets = (x[0] for x in self._heads(self._encode(t, y)[:, -1]))
        finally:
            self.train(was)
        keep = torch.ones(self.k, dtype=torch.bool) if self.select == "all" else pres > self.thresholds
        if not keep.any():
            keep[pres.argmax()] = True
        idx = keep.nonzero(as_tuple=True)[0]
        times = t[0, -1].double().numpy() + offsets[idx].double().numpy()
        scores = torch.log_softmax(logits[idx], dim=-1).double().numpy()
        logit = pres[idx].double()
        probs = (torch.exp(logit) if self.probs == "odds" else torch.sigmoid(logit)).numpy()
        order = np.argsort(times, kind="stable")
        return HorizonPrediction(times[order], scores[order].argmax(-1).astype(np.int64), scores[order], probs[order])


def fit_forecaster(
    model: _Forecaster,
    train_seqs: Sequence[Any],
    val_seqs: Sequence[Any],
    *,
    steps: int,
    lr: float = 1e-2,
    seed: int = 0,
    batch_size: int = 16,
    max_len: int = 128,
    eval_every: int = 25,
    patience: Optional[int] = None,
) -> Dict[str, Any]:
    """Train a ``NextK`` or ``DeTPP`` with Adam; the best validation state is restored.

    Batches are random sequences of ``train_seqs`` (random crops of ``max_len`` events); the validation loss is the
    model's training loss on ``val_seqs`` every ``eval_every`` steps. The time scale of the model is set to the mean
    positive gap of ``train_seqs``. Sampling uses ``seed`` only; construct the model after ``torch.manual_seed`` to
    make its initialisation reproducible too. Runs on the CPU.

    Args:
        model: Forecaster; trained in place.
        train_seqs: ``MVEventData`` sequences (or objects with ``time_points`` and ``event_types``).
        val_seqs: Sequences for early stopping; may be empty, then the last state is kept.
        steps: Optimiser steps.
        lr: Adam learning rate.
        seed: Sampling seed.
        batch_size: Sequences per step.
        max_len: Longest training window, events.
        eval_every: Steps between validation evaluations.
        patience: Stop after this many evaluations without improvement (``None``: never).

    Returns:
        ``{"best_val": float, "best_step": int, "steps": int, "history": [(step, train_loss, val_loss)]}``.
    """
    gaps = np.concatenate([np.diff(np.asarray(s.time_points, dtype=np.float64)) for s in train_seqs])
    gaps = gaps[gaps > 0]
    model.set_time_scale(float(gaps.mean()) if len(gaps) else 1.0)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if len(val_seqs):
        vt, vy, vm = _batch(val_seqs, max_len)
    best, best_step, best_state, bad = float("inf"), 0, None, 0
    log = []
    done = 0
    for step in range(1, steps + 1):
        idx = torch.randint(len(train_seqs), (batch_size,), generator=gen).tolist()
        off = torch.randint(1 << 30, (batch_size,), generator=gen).tolist()
        times, types, mask = _batch([train_seqs[i] for i in idx], max_len, off)
        model.train()
        loss, _ = model.training_loss(times, types, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        done = step
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val = float(model.training_loss(vt, vy, vm)[0]) if len(val_seqs) else float(loss.detach())
            log.append((step, float(loss.detach()), val))
            if val < best:
                best, best_step, bad = val, step, 0
                best_state = deepcopy(model.state_dict())
            else:
                bad += 1
                if patience is not None and bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"best_val": best, "best_step": best_step, "steps": done, "history": log}

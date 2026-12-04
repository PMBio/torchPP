"""Trainable long-horizon forecasters: Next-K, DeTPP, HYPRO and a diffusion forecaster.

Adapted from the HoTPP benchmark (https://github.com/ivan-chai/hotpp-benchmark, Apache License 2.0;
``hotpp/modules/next_k.py``, ``hotpp/losses/next_k.py``, ``hotpp/losses/detection.py`` and the DeTPP method
configs ``experiments/methods/detection.yaml``, commit a3431c76088924182464d5531d1be1bc6b524098) and from
Karpukhin and Savchenko, "DeTPP: Leveraging Object Detection for Robust Long-Horizon Event Prediction"
(arXiv:2408.13131). ``Hypro`` follows ``hotpp/modules/hypro.py``, ``hotpp/losses/hypro/bce.py`` and
``experiments/methods/hypro_rmtpp.yaml`` of the same commit and Xue et al., "HYPRO: A Hybridly Normalized
Probabilistic Model for Long-Horizon Prediction of Event Sequences" (NeurIPS 2022, arXiv:2210.01753). ``Diffusion``
follows ``hotpp/losses/diffusion.py``, ``hotpp/nn/denoiser/gru_denoiser.py`` and
``experiments/methods/diffusion_gru.yaml`` and Zhou et al., "Non-autoregressive diffusion-based temporal point
processes for continuous-time long-term event prediction" (Expert Systems with Applications, 2025), the paper
that file cites. The Apache-2.0 LICENSE of that repository carries no copyright line; credit goes to Ivan
Karpukhin and the HoTPP contributors. See ``THIRD_PARTY_NOTICES.md``. The code is a PyTorch re-implementation of the
loss definitions for single sequences, not a copy of the Lightning modules.

Like the statistical baselines of ``torchpp.forecast_baselines`` these are not temporal point processes: no
intensity, density or likelihood, and they are outside the TPP registry. Unlike them they are trained
(``fit_forecaster``). Each has ``predict(history, horizon)`` returning a ``HorizonPrediction``, so it plugs into
``torchpp.evaluation.protocols.horizon.evaluate_forecaster``.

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
  during training, sorted by time. The loss, matching cost and inference follow HoTPP's ``DetectionLoss``;
  calibration and thresholding act on the raw presence logits; see the ``DeTPP`` docstring for the remaining
  deviations.
* ``Hypro``: candidate continuations of a frozen TorchPP base process (``base.sample``) rescored by a small
  energy model; see its docstring.
* ``Diffusion``: a denoising diffusion over the embeddings of the next ``K`` events given the history state,
  decoded to times and types; see its docstring.
"""

from copy import deepcopy
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .utils.event_data import MVEventData
from .evaluation.protocols.horizon import HorizonPrediction, linear_sum_assignment

__all__ = ["NextK", "DeTPP", "Hypro", "Diffusion", "fit_forecaster", "detection_assignment"]


def _batch(sequences: Sequence[Any], max_len: Optional[int] = None, offsets: Optional[Sequence[int]] = None):
    """Right-padded ``times (B, L)`` (float64, absolute), ``types (B, L)`` and ``mask (B, L)`` of event sequences."""
    ts, ys = [], []
    for i, s in enumerate(sequences):
        t = torch.as_tensor(s.time_points, dtype=torch.float64)
        y = torch.as_tensor(s.event_types, dtype=torch.long)
        if max_len is not None and len(t) > max_len:
            o = 0 if offsets is None else int(offsets[i]) % (len(t) - max_len + 1)
            t, y = t[o:o + max_len], y[o:o + max_len]
        ts.append(t)
        ys.append(y)
    L = max(len(t) for t in ts)
    times = torch.zeros(len(ts), L, dtype=torch.float64)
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
    return (t - times[:, :, None]).float(), y, valid


class _Forecaster(nn.Module):
    """GRU backbone shared by the forecasters; heads are defined by subclasses."""

    def __init__(self, num_types: int, k: int, out_per_head: int, *, hidden: int = 32, num_layers: int = 1):
        super().__init__()
        if num_types < 1 or k < 1:
            raise ValueError("num_types and k must be >= 1.")
        self.num_types, self.k, self.hidden = num_types, k, hidden
        self.emb = nn.Embedding(num_types, hidden)
        self.rnn = nn.GRU(1 + hidden, hidden, num_layers=num_layers, batch_first=True)
        self.head = (nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, k * out_per_head))
                     if out_per_head else None)
        self.register_buffer("time_scale", torch.ones(()))

    def set_time_scale(self, scale: float) -> None:
        """Unit of the time offsets, native units; fit_forecaster sets it to the mean training gap."""
        if not scale > 0:
            raise ValueError("time scale must be positive.")
        self.time_scale.fill_(float(scale))

    def _embed(self, dt: Tensor, types: Tensor) -> Tensor:
        """Event embedding ``(..., 1 + hidden)``: ``log1p(dt / time_scale)`` and the type embedding."""
        return torch.cat([torch.log1p(dt / self.time_scale)[..., None], self.emb(types)], dim=-1)

    def _encode(self, times: Tensor, types: Tensor) -> Tensor:
        """Hidden state after every event, ``(B, L, hidden)``; causal, so right padding does not leak."""
        dt = torch.zeros(times.shape, dtype=torch.float32)
        dt[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp(min=0).float()  # gaps in the times' precision
        return self.rnn(self._embed(dt, types))[0]

    def _history(self, history: Any):
        t = torch.as_tensor(history.time_points, dtype=torch.float64)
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
    The logits are the raw head outputs (HoTPP uses ``logsigmoid`` of them), so the initial threshold 0 means
    presence probability 0.5 and the averaged thresholds differ slightly from HoTPP's. ``predict`` keeps the heads
    above that threshold.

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
        probs: ``"sigmoid"`` returns the presence probability ``sigmoid(presence logit)`` as
            ``HorizonPrediction.probs``, equal to HoTPP's ``PRESENCE_PROB`` (T-mAP then ranks by label score plus
            the log presence probability). ``"odds"`` returns ``exp(presence logit)``, the unbounded odds.
    """

    def __init__(self, num_types: int, k: int, *, horizon: Optional[float] = None, hidden: int = 32,
                 num_layers: int = 1, match_weights: Optional[Dict[str, float]] = None, momentum: float = 0.1,
                 select: str = "threshold", probs: str = "sigmoid"):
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
    """Train a ``NextK``, ``DeTPP``, ``Hypro`` or ``Diffusion`` with Adam; the best validation state is restored.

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
        patience: Stop after this many evaluations without improvement (``None``: never); ignored
            without ``val_seqs``.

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
            if not len(val_seqs):  # the training loss of one batch is no selection criterion: keep the last state
                best, best_step = val, step
            elif val < best:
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


class _ScaleGradient(torch.autograd.Function):
    """Identity in the forward pass; the gradient is multiplied by ``weight`` (HoTPP's ``ScaleGradient``)."""

    @staticmethod
    def forward(ctx, src, weight):
        ctx.weight = weight
        return src.view_as(src)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.weight, None


class Diffusion(_Forecaster):
    """Diffusion forecaster over the next ``k`` event embeddings (HoTPP's ``DiffusionLoss`` with a GRU denoiser).

    The history state ``h_i`` after event ``i`` conditions a denoiser that turns Gaussian noise into the embeddings
    of events ``i+1 .. i+k``; a linear decoder maps each embedding to a time gap (in units of ``time_scale``) and
    type logits. An event embedding is ``[log1p(dt / time_scale), type embedding]`` (width ``1 + hidden``) and is
    shared with the history GRU, as HoTPP shares the sequence-encoder embedder. ``dt`` is the gap to the previous
    event of the window (0 for the window's first event, which is event ``i`` itself and is not predicted).

    Forward process with ``alpha_s = alpha`` for ``s = 1 .. N`` (``N = generation_steps``), ``alpha_0 = 1`` and
    ``abar_s = prod_{u<=s} alpha_u``: ``x_s = sqrt(abar_s) x_0 + sqrt(1 - abar_s) eps``. Reverse step ``s -> s-1``
    with the denoiser output ``r``: mean ``sqrt(abar_s) (1 - abar_{s-1}) / (1 - abar_s) x_s + sqrt(abar_{s-1})
    (1 - alpha_s) / (1 - abar_s) r`` and variance ``(1 - alpha_s)(1 - abar_{s-1}) / (1 - abar_s)``; at ``s = 1`` the
    output is exactly ``r``.

    Loss (positions with a full window of ``k`` later events, one denoising step ``s ~ U{1..N}`` per window, one
    window forced to ``s = 1``): ``diffusion`` = mean squared error between ``r`` and the clean embeddings (the
    embeddings are detached for ``s > detach_embeddings_from_step``), ``decoder_timestamps`` = mean absolute error
    of the decoded gap in units of ``time_scale``, ``decoder_labels`` = cross-entropy, and ``embedder_regularizer``
    = ``abar_N * mean(x_0^2)``. The terms are weighted by scaling their gradients, so the returned loss is their
    plain sum. ``predict`` runs the reverse process, decodes, accumulates the gaps into times and sorts by time.

    Remaining deviations from HoTPP: the embedder is ``log1p`` of the gap plus a type embedding (no batch norm on
    the numeric part, and its full width is used as the embedding size, while HoTPP's ``Embedder.output_size``
    as read counts the categorical widths only); the decoder is a linear layer on the denoiser output (HoTPP's
    ``Head`` with ``hidden_dims: []``) and decodes straight to ``(gap, type logits)`` instead of routing through
    ``NextItemLoss``; the gap loss is a plain MAE (no ``smoothing``); no ``loss_step`` and the first window event
    uses the zero gap; the bidirectional GRU denoiser takes ``hidden`` as its size, and the conditioning state
    initialises its hidden state as in HoTPP's ``GRUDenoiser``. Defaults follow ``diffusion_gru.yaml``.

    Args:
        num_types: Number of event types.
        k: Number of predicted events.
        hidden: GRU, embedding and denoiser width.
        num_layers: Layers of the history GRU and the denoiser GRU.
        generation_steps: Number of denoising steps ``N``.
        alpha: ``1 -`` the corruption noise level of each step, in ``(0, 1)``.
        detach_embeddings_from_step: The reconstruction target is detached for steps above this value; ``None``
            never detaches.
        detach_decoder: Do not propagate the decoder loss into the denoiser and embeddings.
        diffusion_loss_weight, decoder_loss_weight, embedder_regularizer: Gradient weights of the loss terms.
        clamp_from_step: From this step on (inclusive, counted down) the type part of the reconstruction is
            snapped to the nearest type embedding; ``None`` disables it.
        max_time_delta: Gaps are clipped at this value, native units; ``None`` for no clipping.
        categorical_noise: Std of Gaussian noise added to type embeddings while training.
        prediction: ``"sample"`` starts from Gaussian noise and adds the reverse-step noise; ``"mode"`` starts from
            zeros and is deterministic.
    """

    def __init__(self, num_types: int, k: int, *, hidden: int = 32, num_layers: int = 1, generation_steps: int = 15,
                 alpha: float = 0.5, detach_embeddings_from_step: Optional[int] = 1, detach_decoder: bool = False,
                 diffusion_loss_weight: float = 1.0, decoder_loss_weight: float = 1.0,
                 embedder_regularizer: float = 1.0, clamp_from_step: Optional[int] = None,
                 max_time_delta: Optional[float] = None, categorical_noise: float = 0.1, prediction: str = "sample"):
        super().__init__(num_types, k, 0, hidden=hidden, num_layers=num_layers)
        if generation_steps < 1 or not 0 < alpha < 1:
            raise ValueError("generation_steps must be >= 1 and alpha in (0, 1).")
        if prediction not in ("sample", "mode"):
            raise ValueError("prediction must be 'sample' or 'mode'.")
        self.generation_steps, self.prediction = generation_steps, prediction
        self.detach_embeddings_from_step, self.detach_decoder = detach_embeddings_from_step, detach_decoder
        self.w_diffusion, self.w_decoder, self.w_regularizer = (diffusion_loss_weight, decoder_loss_weight,
                                                                embedder_regularizer)
        self.clamp_from_step, self.max_time_delta, self.categorical_noise = (clamp_from_step, max_time_delta,
                                                                             categorical_noise)
        self.dim = 1 + hidden
        a = torch.full((1 + generation_steps,), float(alpha))
        if not 0 < float(a[1]) < 1:
            raise ValueError(f"alpha={alpha} is not in (0, 1) at the precision of the schedule buffer.")
        a[0] = 1.0
        self.register_buffer("alpha", a)
        self.register_buffer("alpha_prods", a.cumprod(0))
        self.step_emb = nn.Embedding(generation_steps + 1, self.dim)
        self.denoiser_rnn = nn.GRU(self.dim, hidden, num_layers=num_layers, batch_first=True, bidirectional=True)
        self.denoiser_out = nn.Linear(hidden, self.dim)
        self.decoder = nn.Linear(self.dim, 1 + num_types)

    def _embed(self, dt, types):
        e = self.emb(types)
        if self.training and self.categorical_noise > 0:
            e = e + torch.randn_like(e) * self.categorical_noise
        return torch.cat([torch.log1p(dt / self.time_scale)[..., None], e], dim=-1)

    def _denoise(self, x: Tensor, cond: Tensor, steps: Tensor) -> Tensor:
        """Denoiser output ``(B, k, dim)`` for noisy embeddings ``x`` ``(B, k, dim)``, state ``cond`` ``(B, hidden)``
        and per-row steps ``(B,)``."""
        layers = 2 * self.rnn.num_layers
        h0 = cond[None].expand(layers, *cond.shape).contiguous()
        out = self.denoiser_rnn(x + self.step_emb(steps)[:, None, :], h0)[0]
        out = out.reshape(*out.shape[:2], 2, self.hidden).sum(2)
        return self.denoiser_out(out)

    def _clamp(self, x: Tensor) -> Tensor:
        """Snap the type part of ``x`` to the nearest type embedding; the time part is kept."""
        centroids = self.emb.weight[None].expand(x.shape[0], -1, -1)
        idx = torch.cdist(x[..., 1:], centroids).argmin(-1)
        return torch.cat([x[..., :1], self.emb(idx)], dim=-1)

    def _corrupt(self, x0: Tensor, steps: Tensor, noise: Tensor) -> Tensor:
        ab = self.alpha_prods[steps][:, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def _reverse_step(self, x: Tensor, cond: Tensor, step: int, noise: Optional[Tensor] = None) -> Tensor:
        """One step ``step -> step - 1`` (``step >= 1``); ``noise`` ``(B, k, dim)`` is drawn when sampling."""
        steps = torch.full((x.shape[0],), step, dtype=torch.long)
        r = self._denoise(x, cond, steps)
        if self.clamp_from_step is not None and step <= self.clamp_from_step:
            r = self._clamp(r)
        ab, ab_prev, a = self.alpha_prods[step], self.alpha_prods[step - 1], self.alpha[step]
        den = 1 - ab
        out = ab.sqrt() * (1 - ab_prev) / den * x + ab_prev.sqrt() * (1 - a) / den * r
        if self.prediction == "sample" or self.training:
            noise = torch.randn_like(x) if noise is None else noise
            out = out + noise * ((1 - a) * (1 - ab_prev) / den).sqrt()
        return out

    def _window_losses(self, cond: Tensor, dt: Tensor, y: Tensor, steps: Optional[Tensor] = None,
                       noise: Optional[Tensor] = None):
        """Loss terms for ``V`` windows. ``cond`` ``(V, hidden)``; ``dt``, ``y`` ``(V, k + 1)`` are the gaps (native
        units, 0 for the first) and types of the window ``i .. i + k``; ``steps`` ``(V,)`` and ``noise``
        ``(V, k, dim)`` are drawn when omitted. Returns the dict of unweighted terms."""
        V = cond.shape[0]
        dt = dt.clamp(min=0, max=self.max_time_delta)
        x0 = self._embed(dt, y)[:, 1:]  # (V, k, dim)
        if steps is None:
            steps = torch.randint(1, self.generation_steps + 1, (V,))
            steps[int(torch.randint(V, (1,)))] = 1  # at least one window at step 1
        if noise is None:
            noise = torch.randn_like(x0)
        r = self._denoise(self._corrupt(x0, steps, noise), cond, steps)
        if self.detach_embeddings_from_step is None:
            target = x0
        else:
            target = torch.where(steps[:, None, None] > self.detach_embeddings_from_step, x0.detach(), x0)
        dec = self.decoder(r.detach() if self.detach_decoder else r)  # (V, k, 1 + C)
        gap = (dec[..., 0] - dt[:, 1:] / self.time_scale).abs().mean()
        ce = F.cross_entropy(dec[..., 1:].reshape(-1, self.num_types), y[:, 1:].reshape(-1))
        reg = self.alpha_prods[self.generation_steps] * x0.square().mean()
        return {
            "diffusion": _ScaleGradient.apply((r - target).square().mean(), self.w_diffusion),
            "decoder_timestamps": _ScaleGradient.apply(gap, self.w_decoder),
            "decoder_labels": _ScaleGradient.apply(ce, self.w_decoder),
            "embedder_regularizer": _ScaleGradient.apply(reg, self.w_regularizer),
        }

    def training_loss(self, times, types, mask):
        h = self._encode(times, types)
        B, L = times.shape
        lengths = mask.sum(1)
        valid = torch.arange(L)[None] + self.k < lengths[:, None]  # (B, L): all k later events exist
        if not bool(valid.any()):
            return h.sum() * 0, {}
        idx = (torch.arange(L)[:, None] + torch.arange(self.k + 1)[None, :]).clamp(max=L - 1)
        wt, wy = times[:, idx][valid], types[:, idx][valid]  # (V, k + 1)
        dt = torch.zeros(wt.shape, dtype=torch.float32)
        dt[:, 1:] = (wt[:, 1:] - wt[:, :-1]).float()
        terms = self._window_losses(h[valid], dt, wy)
        return sum(terms.values()), {k: float(v.detach()) for k, v in terms.items()}

    @torch.no_grad()
    def predict(self, history, horizon):
        was = self.training
        self.eval()
        try:
            t, y = self._history(history)
            cond = self._encode(t, y)[:, -1]
            x = (torch.randn(1, self.k, self.dim) if self.prediction == "sample" else torch.zeros(1, self.k, self.dim))
            for step in range(self.generation_steps, 0, -1):
                x = self._reverse_step(x, cond, step)
            dec = self.decoder(x)[0]
        finally:
            self.train(was)
        gaps = dec[:, 0].clamp(min=0) * self.time_scale
        times = (t[0, -1].double() + torch.cumsum(gaps.double(), 0)).numpy()
        scores = torch.log_softmax(dec[:, 1:], dim=-1).double().numpy()
        order = np.argsort(times, kind="stable")
        return HorizonPrediction(times[order], scores[order].argmax(-1).astype(np.int64), scores[order])


class _Energy(nn.Module):
    """GRU energy model over an event sequence: scalar energy from the state at a given position."""

    def __init__(self, num_types: int, hidden: int, emb_dim: int, max_time_delta: Optional[float]):
        super().__init__()
        self.max_time_delta = max_time_delta
        self.emb = nn.Embedding(num_types + 1, emb_dim)  # the last index pads missing context
        self.rnn = nn.GRU(1 + emb_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, times: Tensor, types: Tensor, last: Tensor, scale: Tensor) -> Tensor:
        """Energies ``(S,)`` of ``(S, n)`` sequences, read at index ``last`` ``(S,)`` of each."""
        dt = torch.zeros(times.shape, dtype=scale.dtype)
        dt[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp(min=0, max=self.max_time_delta).to(scale.dtype)
        x = torch.cat([torch.log1p(dt / scale)[..., None], self.emb(types)], dim=-1)
        h = self.rnn(x)[0][torch.arange(len(times)), last]
        return self.head(h).squeeze(-1)


class Hypro(nn.Module):
    """HYPRO: rescore candidate continuations of a frozen base process with a learned energy model.

    ``base`` is any TorchPP process with ``sample(history, num_steps=..., rng=...)`` (for example a trained
    intensity model). At a position ``i`` it generates ``num_candidates`` continuations of ``k`` events. The energy
    model reads the last ``context`` events up to ``i`` followed by a continuation and returns a scalar; the
    continuation with the lowest energy is the prediction (HoTPP: the argmax of ``softmax(-energy)``).

    Training follows HoTPP's ``HyproBCELoss``: the positive is the true continuation ``i+1 .. i+k``, the negatives are
    sampled continuations, and
    ``loss = -mean_positions[log sigmoid(-E_pos) + sum_s log sigmoid(E_neg_s)]``.
    Only the energy model is trained; ``base`` is not a parameter or submodule of this module (it is not part of its
    ``state_dict`` or optimiser) and stays in eval mode during sampling. Sampling runs on the CPU, so the training
    step costs ``batch * max_positions * num_candidates`` base samples.

    ``predict`` returns the types and times of the selected candidate. ``label_scores`` are ``log`` of the base
    mark distribution at the sampled times of that candidate (``prediction="best"``, HoTPP's ``best``) or the
    energy-weighted mixture of the candidates' mark distributions per step (``"mean-prob"``), both clipped at
    ``1e-6``. ``probs`` is not set.

    Remaining deviations from HoTPP: positions are the grid ``loss_step, 2 loss_step, ...`` with ``i + k`` an
    existing event (HoTPP's grid stops one position earlier) of which at most ``max_positions`` random ones per
    sequence are used per step; the energy model is a GRU on ``(log1p(dt / time_scale), type embedding)`` with
    an MLP head (HoTPP: 256-dimensional label embedding, identity time feature, GRU of 16 and a hidden-16 head);
    missing context events at the start of a sequence repeat the first event's time with a dedicated padding type
    (HoTPP zero-fills time and label); candidates are ``k`` events (``num_steps``) without a time horizon, so a
    terminating base can give shorter ones; the base process is not retrained here and HoTPP's checkpoint loading
    is replaced by passing a fitted ``base``. Candidate sampling and the ``Hypro`` random choices use the global
    torch generator, so seed with ``torch.manual_seed``.

    Args:
        base: Fitted TorchPP process used to sample candidates (on the CPU).
        num_types: Number of event types.
        k: Number of events per candidate and per ground-truth window.
        context: Number of history events the energy model sees before the continuation (default ``k``, as HoTPP).
        num_candidates: Candidates ``S`` per position (HoTPP: ``hypro_sample_size``, default 20).
        loss_step: Spacing of the training positions, events.
        max_positions: Random positions per sequence and loss evaluation; ``None`` uses all.
        hidden: Energy GRU width.
        emb_dim: Type embedding width of the energy model.
        max_time_delta: Gaps are clipped at this value, native units; ``None`` for no clipping.
        prediction: ``"best"`` or ``"mean-prob"``.
    """

    def __init__(self, base: Any, num_types: int, k: int, *, context: Optional[int] = None,
                 num_candidates: int = 20, loss_step: int = 1, max_positions: Optional[int] = 2, hidden: int = 16,
                 emb_dim: int = 16, max_time_delta: Optional[float] = None, prediction: str = "best"):
        super().__init__()
        context = k if context is None else context
        if num_types < 1 or k < 1 or context < 1 or num_candidates < 1 or loss_step < 1:
            raise ValueError("num_types, k, context, num_candidates and loss_step must be >= 1.")
        if prediction not in ("best", "mean-prob"):
            raise ValueError("prediction must be 'best' or 'mean-prob'.")
        self._base = [base]  # a list keeps the process out of parameters() and state_dict()
        self.num_types, self.k, self.context, self.num_candidates = num_types, k, context, num_candidates
        self.loss_step, self.max_positions, self.prediction = loss_step, max_positions, prediction
        self.energy = _Energy(num_types, hidden, emb_dim, max_time_delta)
        self.register_buffer("time_scale", torch.ones(()))

    @property
    def base(self):
        return self._base[0]

    def set_time_scale(self, scale: float) -> None:
        """Unit of the energy model's gaps, native units; fit_forecaster sets it to the mean training gap."""
        if not scale > 0:
            raise ValueError("time scale must be positive.")
        self.time_scale.fill_(float(scale))

    def _pack(self, ctx_t: Tensor, ctx_y: Tensor, c_t: Tensor, c_y: Tensor):
        """Energy-model input ``(context + k,)`` of context events (left-padded) and a continuation of ``n <= k``
        events (right-padded), and the index of the continuation's last event."""
        P, n = self.context, len(c_t)
        ctx_t, ctx_y = ctx_t[-P:], ctx_y[-P:]
        m = len(ctx_t)
        t = torch.cat([ctx_t[:1].expand(P - m), ctx_t, c_t, (c_t[-1:] if n else ctx_t[-1:]).expand(self.k - n)])
        y = torch.cat([torch.full((P - m,), self.num_types, dtype=torch.long), ctx_y, c_y,
                       torch.zeros(self.k - n, dtype=torch.long)])
        return t, y, P + n - 1

    def _energy_values(self, packed) -> Tensor:
        """Energies ``(len(packed),)`` of packed ``(times, types, last)`` triples."""
        t = torch.stack([p[0] for p in packed])
        y = torch.stack([p[1] for p in packed])
        last = torch.tensor([p[2] for p in packed])
        return self.energy(t, y, last, self.time_scale)

    @torch.no_grad()
    def _sample(self, t: Tensor, y: Tensor, count: int):
        """``count`` base continuations of the history ``(t, y)``: lists of ``(times, types, mark_probs)``."""
        base = self.base
        history = MVEventData(t, y)
        was = base.training
        base.eval()
        out = []
        try:
            for _ in range(count):
                s = base.sample(history, num_steps=self.k, rng=int(torch.randint(1 << 31, (1,))))
                n = len(s.sequence.time_points) - len(t)
                ct = torch.as_tensor(s.sequence.time_points[len(t):]).double().reshape(n)
                cy = torch.as_tensor(s.sequence.event_types[len(t):]).long().reshape(n)
                probs = (torch.stack([torch.as_tensor(p).reshape(-1) for p in s.mark_probs]).float() if n
                         else torch.zeros(0, self.num_types))
                out.append((ct, cy, probs))
        finally:
            base.train(was)
        return out

    def training_loss(self, times, types, mask):
        lengths = mask.sum(1).tolist()
        items = []
        for b, L in enumerate(lengths):
            pos = list(range(self.loss_step, L - self.k, self.loss_step))
            if self.max_positions is not None and len(pos) > self.max_positions:
                pos = [pos[j] for j in torch.randperm(len(pos))[:self.max_positions].tolist()]
            items += [(b, i) for i in pos]
        if not items:
            return sum(p.sum() for p in self.parameters()) * 0, {}
        S = self.num_candidates
        pos_in, neg_in = [], []
        for b, i in items:
            ctx_t, ctx_y = times[b, :i + 1], types[b, :i + 1]
            pos_in.append(self._pack(ctx_t, ctx_y, times[b, i + 1:i + 1 + self.k], types[b, i + 1:i + 1 + self.k]))
            neg_in += [self._pack(ctx_t, ctx_y, ct, cy) for ct, cy, _ in self._sample(ctx_t, ctx_y, S)]
        e_pos = self._energy_values(pos_in)  # (V,)
        e_neg = self._energy_values(neg_in).reshape(len(items), S)
        loss = -(F.logsigmoid(-e_pos) + F.logsigmoid(e_neg).sum(1)).mean()
        return loss, {"target_energy": float(e_pos.detach().mean()), "noise_energy": float(e_neg.detach().mean())}

    @torch.no_grad()
    def predict(self, history, horizon):
        """Lowest-energy candidate continuation after the last event of ``history``.

        Args:
            history: Object with ``time_points`` ``(L,)`` and ``event_types`` ``(L,)``, ``L >= 1``.
            horizon: Window length, native units; accepted for the ``evaluate_forecaster`` interface.

        Returns:
            ``HorizonPrediction`` with absolute native times and integer types of the selected candidate.
        """
        t = torch.as_tensor(history.time_points, dtype=torch.float64)
        y = torch.as_tensor(history.event_types, dtype=torch.long)
        if len(t) == 0:
            raise ValueError("The history must contain at least one event.")
        was = self.training
        self.eval()
        try:
            cands = self._sample(t, y, self.num_candidates)
            e = self._energy_values([self._pack(t, y, ct, cy) for ct, cy, _ in cands])
        finally:
            self.train(was)
        w = torch.softmax(-e.double(), 0).numpy()
        best = int(np.argmax(w))
        ct, cy, probs = cands[best]
        n = len(ct)
        p = probs.double().numpy()
        if self.prediction == "mean-prob" and n:
            num, den = np.zeros((n, self.num_types)), np.zeros(n)
            for wi, (_, cyi, pi) in zip(w, cands):
                m = len(cyi)
                num[:m] += wi * pi[:m].double().numpy()
                den[:m] += wi
            p = num / den[:, None]
        scores = np.log(np.clip(p, 1e-6, None)).reshape(n, self.num_types)
        return HorizonPrediction(ct.double().numpy(), cy.numpy().astype(np.int64), scores)

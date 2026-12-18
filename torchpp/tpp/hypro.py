"""HYPRO: reweight the continuations of a fitted base TPP with a learned energy model (Xue et al., 2022).

Adapted from the HoTPP benchmark (https://github.com/ivan-chai/hotpp-benchmark, Apache License 2.0;
``hotpp/modules/hypro.py``, ``hotpp/losses/hypro/bce.py`` and the method config
``experiments/methods/hypro_rmtpp.yaml``, commit a3431c76088924182464d5531d1be1bc6b524098) and from Xue et al.,
"HYPRO: A Hybridly Normalized Probabilistic Model for Long-Horizon Prediction of Event Sequences" (NeurIPS 2022,
arXiv:2210.01753). The Apache-2.0 LICENSE of that repository carries no copyright line; credit goes to Ivan
Karpukhin and the HoTPP contributors. See ``THIRD_PARTY_NOTICES.md``. The code is a PyTorch re-implementation of the
loss definitions, not a copy of the Lightning modules.

:class:`Hypro` is a generative TPP (:class:`~torchpp.tpp.base_tpp.GenerativeTPP`) that wraps a fitted ``base`` TPP
and an energy model ``E`` over a window of ``K = n_forecast`` events. It targets ``p_base(x | history) exp(-E(x))``
(normalised): there is no tractable likelihood, and no density is evaluated.

* Training (:meth:`Hypro.loss`, HoTPP's ``HyproBCELoss``): at a position ``i`` the positive is the true continuation
  ``i+1 .. i+K`` and the negatives are ``num_candidates`` continuations of ``K`` events sampled from the base given
  the events up to ``i``; ``loss = -[log sigmoid(-E_pos) + sum_s log sigmoid(E_neg_s)]``. The base is frozen: its
  parameters do not require gradients and it stays in evaluation mode, so the trainer optimises the energy model
  only. :meth:`Hypro.loss` returns the sum over the sampled positions of each sequence.
* Sampling (:meth:`Hypro.sample`): ``num_candidates`` continuations are drawn from the base and one is chosen with
  weights ``softmax(-E)`` (``selection="sample"``, importance resampling: an approximate sample of
  ``p_base exp(-E)``), or the one with the lowest energy is returned (``selection="best"``, HoTPP's ``best``).

The base is a registered submodule: its weights are part of ``state_dict`` (so a checkpoint is self-contained) and
:func:`~torchpp.training.checkpoint.save_model` records its constructor arguments as a component of this model's.
The model is not in the registry, because a fitted base cannot be given in a config; build it in Python
(``Hypro(base=fitted_model, ...)``) and train it with :func:`~torchpp.training.trainer.fit`.

Remaining deviations from HoTPP: positions are the grid ``loss_step, 2 loss_step, ...`` with ``i + K`` an existing
event (HoTPP's grid stops one position earlier), of which at most ``max_positions`` random ones per sequence are
used per loss evaluation; the energy model is a GRU on ``(log1p(gap / iet_scale), type embedding)`` with an MLP head
(HoTPP: 256-dimensional label embedding, identity time feature, GRU of 16 and a hidden-16 head); missing context
events at the start of a sequence repeat the first event's time with a dedicated padding type (HoTPP zero-fills
time and label); candidates are ``K`` events (``num_steps``) without a time horizon, so a terminating base can give
shorter ones, and a forecast window that holds more than ``n_forecast`` events is cut after ``n_forecast`` (choose
``n_forecast`` to cover the horizon); HoTPP's checkpoint loading of the base is replaced by passing a fitted ``base``. The ``"mean-prob"``
prediction of HoTPP is not implemented: samples carry the base's drawn types. Candidate draws and the positions use
the global torch generator in training; sampling uses the generator given by ``rng``. ``fit`` evaluates the validation loss with fixed random numbers (the same candidates and positions at every
validation), so validation values are comparable between steps; the estimate itself still carries the noise of one draw. Sampling runs the base once per
candidate, so a training step costs ``batch * max_positions * num_candidates`` base samples.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ._fixed_count import make_generator
from .base_tpp import GenerativeTPP, TemporalPointProcess
from ..utils.event_data import BatchedMVEventData, MVEventData

__all__ = ["Hypro"]


class _Energy(nn.Module):
    """GRU energy model over an event sequence: scalar energy from the state at a given position."""

    def __init__(self, num_types: int, hidden: int, emb_dim: int, max_time_delta: Optional[float], iet_scale: float):
        super().__init__()
        self.max_time_delta, self.iet_scale = max_time_delta, iet_scale
        self.emb = nn.Embedding(num_types + 1, emb_dim)  # the last index pads missing context
        self.rnn = nn.GRU(1 + emb_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, times: Tensor, types: Tensor, last: Tensor) -> Tensor:
        """Energies ``(S,)`` of ``(S, n)`` sequences (absolute native times), read at index ``last`` ``(S,)`` of each."""
        dt = torch.zeros_like(times)
        dt[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp(min=0, max=self.max_time_delta)
        dt = (dt / self.iet_scale).to(self.rnn.weight_ih_l0.dtype)
        x = torch.cat([torch.log1p(dt)[..., None], self.emb(types)], dim=-1)
        h = self.rnn(x)[0][torch.arange(len(times), device=times.device), last]
        return self.head(h).squeeze(-1)


class Hypro(GenerativeTPP):
    """HYPRO: a fitted base TPP reweighted by a learned energy model over windows of ``n_forecast`` events.

    Args:
        base: Fitted TPP whose ``sample(history, num_steps=..., rng=...)`` generates the candidates. Its parameters
            are frozen and it is put in evaluation mode in place: the passed object is modified.
        n_forecast: Events ``K`` per candidate and per ground-truth window.
        context: History events the energy model sees before the continuation (default ``n_forecast``, as HoTPP).
        num_candidates: Candidates ``S`` per position (HoTPP: ``hypro_sample_size``, default 20).
        loss_step: Spacing of the training positions, events.
        max_positions: Random positions per sequence and loss evaluation; ``None`` uses all.
        hidden_size: Energy GRU width.
        emb_dim: Type embedding width of the energy model.
        max_time_delta: Gaps are clipped at this value in the energy model, native units; ``None`` for no clipping.
        iet_scale: Native-unit scale of the gaps seen by the energy model (the training mean inter-event time).
            ``None``: the ``time_scale`` of ``base``, which is the data scale for a model built with dataset statistics;
            set it explicitly when the base has the default ``time_scale`` of 1 and the data is not on a unit scale.
        selection: ``"sample"`` (resample a candidate with weights ``softmax(-E)``) or ``"best"`` (lowest energy).
        seed: Seed of the weight initialisation of the energy model.
    """

    _MAX_REDRAWS = 16
    """Draws of a candidate whose events must lie after a cut that follows the last history event."""

    def __init__(
        self,
        *,
        base: TemporalPointProcess,
        n_forecast: int = 20,
        context: Optional[int] = None,
        num_candidates: int = 20,
        loss_step: int = 1,
        max_positions: Optional[int] = 2,
        hidden_size: int = 16,
        emb_dim: int = 16,
        max_time_delta: Optional[float] = None,
        iet_scale: Optional[float] = None,
        selection: str = "sample",
        seed: Optional[int] = 42,
    ):
        if not isinstance(base, TemporalPointProcess):
            raise TypeError(f"base must be a TemporalPointProcess, got {type(base).__name__}.")
        context = n_forecast if context is None else context
        if n_forecast < 1 or context < 1 or num_candidates < 1 or loss_step < 1:
            raise ValueError("n_forecast, context, num_candidates and loss_step must be at least 1.")
        if max_positions is not None and max_positions < 1:
            raise ValueError("max_positions must be at least 1 or None.")
        iet_scale = float(base.time_scale) if iet_scale is None else iet_scale
        if not iet_scale > 0:
            raise ValueError(f"iet_scale must be positive, got {iet_scale}.")
        super().__init__(D=base.D, seed=seed, token_roles=base.token_roles)
        self.n_forecast, self.context, self.num_candidates = int(n_forecast), int(context), int(num_candidates)
        self.loss_step = int(loss_step)
        self.max_positions = None if max_positions is None else int(max_positions)
        self.selection, self.iet_scale = selection, float(iet_scale)  # selection is validated by its setter
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.eval()
        self.energy = _Energy(
            base.D, hidden_size, emb_dim, None if max_time_delta is None else float(max_time_delta), self.iet_scale
        )

    @property
    def selection(self) -> str:
        """How a draw picks a candidate: ``"sample"`` (resample with weights ``softmax(-E)``) or ``"best"`` (lowest
        energy). May be changed after fitting."""
        return self._selection

    @selection.setter
    def selection(self, value: str) -> None:
        if value not in ("sample", "best"):
            raise ValueError(f"selection must be 'sample' or 'best', got {value!r}.")
        self._selection = value

    def train(self, mode: bool = True):
        """Set the mode of the energy model; the base stays in evaluation mode."""
        super().train(mode)
        self.base.eval()
        return self

    # ------------------------------------------------------------------ energy
    def _pack(self, ctx_t: Tensor, ctx_y: Tensor, c_t: Tensor, c_y: Tensor) -> Tuple[Tensor, Tensor, int]:
        """Energy-model input ``(context + K,)`` of context events (left-padded) and a continuation of ``n <= K``
        events (right-padded), and the index of the continuation's last event."""
        P, n = self.context, len(c_t)
        ctx_t, ctx_y = ctx_t[-P:], ctx_y[-P:]
        m = len(ctx_t)
        dev = ctx_t.device
        t = torch.cat([ctx_t[:1].expand(P - m), ctx_t, c_t, (c_t[-1:] if n else ctx_t[-1:]).expand(self.n_forecast - n)])
        y = torch.cat([
            torch.full((P - m,), self.D, dtype=torch.long, device=dev), ctx_y, c_y,
            torch.zeros(self.n_forecast - n, dtype=torch.long, device=dev),
        ])
        return t, y, P + n - 1

    def _energy_values(self, packed: List[Tuple[Tensor, Tensor, int]]) -> Tensor:
        """Energies ``(len(packed),)`` of packed ``(times, types, last)`` triples."""
        t = torch.stack([p[0] for p in packed])
        y = torch.stack([p[1] for p in packed])
        last = torch.tensor([p[2] for p in packed], device=t.device)
        return self.energy(t, y, last)

    # ------------------------------------------------------------------ candidates
    @torch.no_grad()
    def _sample(self, t: Tensor, y: Tensor, count: int, gen: Optional[torch.Generator] = None, start: Optional[float] = None):
        """``count`` base continuations of the history ``(t, y)``: lists of ``(times, types)``.

        With ``start`` set the base is given the history with ``T_obs=start``, so a base that honours the
        observation end draws only events after ``start``. A continuation whose first event is nevertheless not after
        ``start`` (a base that ignores ``T_obs``) is drawn again, at most ``_MAX_REDRAWS`` times, and a warning is
        issued only when that fallback runs out.
        """
        dev = t.device
        history = MVEventData(t, y, T_obs=start)
        seed_device = "cpu" if gen is None else gen.device
        out, failed = [], False
        for _ in range(count):
            for attempt in range(self._MAX_REDRAWS + 1):
                seed = int(torch.randint(1 << 31, (1,), generator=gen, device=seed_device))
                s = self.base.sample(history, num_steps=self.n_forecast, rng=seed)
                n = len(s.sequence.time_points) - len(t)
                ct = torch.as_tensor(s.sequence.time_points[len(t):]).to(dev, torch.float64).reshape(n)
                cy = torch.as_tensor(s.sequence.event_types[len(t):]).to(dev, torch.long).reshape(n)
                if start is None or n == 0 or float(ct[0]) > start:
                    break
            else:
                failed = True
            out.append((ct, cy))
        if failed:
            warnings.warn(
                f"Hypro: some candidates keep events before start={start} after {self._MAX_REDRAWS} redraws; "
                "those events are dropped.", RuntimeWarning, stacklevel=3,
            )
        return out

    # ------------------------------------------------------------------ training
    def _generative_loss(self, ts: BatchedMVEventData) -> Tensor:
        """Per-sequence sum of the contrastive losses of the sampled positions, ``(B,)``; 0 where there is none."""
        K, S = self.n_forecast, self.num_candidates
        dev = self.time_scale.device
        times = ts.time_points.to(dev, torch.float64)
        types = ts.event_types.to(dev).clamp_min(0)
        lengths = ts.real_counts.tolist()
        items = []
        for b, L in enumerate(lengths):
            pos = list(range(self.loss_step, L - K, self.loss_step))
            if self.max_positions is not None and len(pos) > self.max_positions:
                pos = [pos[j] for j in torch.randperm(len(pos))[: self.max_positions].tolist()]
            items += [(b, i) for i in pos]
        if not items:
            self._warn_nothing_scored(f"more than n_forecast = {K} events after position loss_step")
            return torch.zeros(len(lengths), device=dev) + sum(p.sum() for p in self.energy.parameters()) * 0
        pos_in, neg_in = [], []
        for b, i in items:
            ctx_t, ctx_y = times[b, : i + 1], types[b, : i + 1]
            pos_in.append(self._pack(ctx_t, ctx_y, times[b, i + 1: i + 1 + K], types[b, i + 1: i + 1 + K]))
            neg_in += [self._pack(ctx_t, ctx_y, ct, cy) for ct, cy in self._sample(ctx_t, ctx_y, S)]
        e_pos = self._energy_values(pos_in)  # (V,)
        e_neg = self._energy_values(neg_in).reshape(len(items), S)
        per_item = -(F.logsigmoid(-e_pos) + F.logsigmoid(e_neg).sum(1))
        rows = torch.tensor([b for b, _ in items], device=dev)
        return torch.zeros(len(lengths), device=dev, dtype=per_item.dtype).index_add(0, rows, per_item)

    # ------------------------------------------------------------------ sampling
    def _history_mode(self) -> str:
        return "required"

    @torch.no_grad()
    def _draw_events(self, history: Optional[MVEventData], start: Optional[float], rng):
        """The chosen candidate of ``num_candidates`` base continuations of the history up to ``start`` (``+inf`` window)."""
        keep = history.time_points <= start
        if not bool(keep.any()):
            raise ValueError("Hypro needs at least one history event up to the start.")
        dev = self.time_scale.device
        t = history.time_points[keep].to(dev, torch.float64)
        y = history.event_types[keep].to(dev, torch.long)
        gen = make_generator(rng, dev)
        was = self.training
        self.eval()
        try:
            cands = self._sample(t, y, self.num_candidates, gen, start=start if start > float(t[-1]) else None)
            energy = self._energy_values([self._pack(t, y, ct, cy) for ct, cy in cands])
        finally:
            self.train(was)
        if self.selection == "best":
            j = int(energy.argmin())
        else:
            j = int(torch.multinomial(torch.softmax(-energy.double(), 0), 1, generator=gen))
        ct, cy = cands[j]
        return ct, cy, float("inf")

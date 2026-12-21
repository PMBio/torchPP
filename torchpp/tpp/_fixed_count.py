"""Generative models that forecast a fixed number of next events: ``FixedCountTPP`` and its sampling adapter.

:class:`~torchpp.tpp.ufm_tpp.UFMTPP` and :class:`~torchpp.tpp.diffusion_tpp.DiffusionTPP` generate the next
``n_forecast`` events jointly from a history. This module holds what they share: the context handling
(inter-event times standardised by ``iet_scale``), the fixed-count forecast ``forecast_n``, and the draw behind
:meth:`~torchpp.tpp.base_tpp.GenerativeTPP.sample`, including the conditioning on a silent interval since the
last event. A subclass implements ``_sample_gaps`` (the joint draw) and ``_generative_loss``.
"""

from __future__ import annotations

import warnings
from abc import abstractmethod
from typing import List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .base_tpp import GenerativeTPP
from ..utils.event_data import MVEventData, TokenRoles

__all__ = ["FixedCountTPP", "fixed_count_forecast_samples"]


def make_generator(rng, device) -> Optional[torch.Generator]:
    """``rng`` as a generator: ``None`` and generators pass through, an integer seeds a new one on ``device``."""
    if rng is None or isinstance(rng, torch.Generator):
        return rng
    return torch.Generator(device=device).manual_seed(int(rng))


class FixedCountTPP(GenerativeTPP):
    """Generative TPP that draws exactly ``n_forecast`` next events per sample.

    Inter-event times are divided by ``iet_scale`` inside the networks; the public interface is in native units.
    The first gap of a forecast is measured from the last event of the history, and absolute times are
    ``t_last + cumsum(gaps)``. A forecast from a cut after the last event conditions the first gap to end after the
    cut (the draw is repeated until it does), so all ``n_forecast`` events lie after ``start``.

    Args:
        name: Class name used in error messages.
        num_event_types: Number of event types ``D``.
        n_forecast: Number of future events ``N`` generated per draw and used as the training target.
        iet_scale: Native-unit scale of the inter-event times (the training mean).
        min_context: Smallest context length used in training.
        seed: As for :class:`~torchpp.tpp.base_tpp.GenerativeTPP`.
        terminating: Must be False.
        token_roles: As for :class:`~torchpp.tpp.base_tpp.GenerativeTPP`.
    """

    _MAX_REDRAWS = 16
    """Redraw rounds when conditioning a forecast on a silent interval since the last event; the candidate batch of a
    round starts at 64 and doubles up to ``_MAX_REDRAW_BATCH``."""
    _MAX_REDRAW_BATCH = 1024
    """Candidates per redraw round at most. A model whose draws never qualify (for example zero gaps) spends
    64 + 128 + 256 + 512 + 12 * 1024 candidates per sample before the fallback."""
    _fallback_sink: Optional[list] = None  # set by forecast_samples to count fallback draws instead of warning

    _first_gap_from_origin = True
    """Whether the first gap of a sequence is ``t_1 - 0`` (True) or 0 (False)."""

    def __init__(
        self,
        name: str,
        *,
        num_event_types: int,
        n_forecast: int,
        iet_scale: float,
        min_context: int,
        seed: Optional[int],
        terminating: bool,
        token_roles: Optional[TokenRoles],
    ):
        self._check_generative_config(name, terminating=terminating)
        if n_forecast < 1 or min_context < 1:
            raise ValueError("n_forecast and min_context must be at least 1.")
        if not iet_scale > 0:
            raise ValueError(f"iet_scale must be positive, got {iet_scale}.")
        super().__init__(D=num_event_types, seed=seed, terminating=False, token_roles=token_roles)
        self.n_forecast, self.min_context = int(n_forecast), int(min_context)
        self.iet_scale = float(iet_scale)

    # ------------------------------------------------------------------ data plumbing
    def _gaps(self, times: Tensor) -> Tensor:
        """Standardised inter-event times ``(B, L)`` (``time_scale`` dtype) of padded sorted times, differenced in float64."""
        if self._first_gap_from_origin:
            prev = torch.cat([torch.zeros_like(times[:, :1]), times[:, :-1]], dim=1)
        else:
            prev = torch.cat([times[:, :1], times[:, :-1]], dim=1)
        return ((times - prev) / self.iet_scale).clamp_min(0.0).to(self.time_scale.dtype)

    def _context(self, histories: Sequence[MVEventData]) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Padded context ``(gaps, types, c, t_last)`` of native-unit histories (all events used)."""
        dev = self.time_scale.device
        lens = [len(h.time_points) for h in histories]
        if min(lens) < 1:
            raise ValueError("Every history needs at least one event.")
        times = torch.zeros(len(histories), max(lens), dtype=torch.float64)
        types = torch.zeros(len(histories), max(lens), dtype=torch.long)
        for i, h in enumerate(histories):
            times[i, : lens[i]] = h.time_points.detach().cpu().to(torch.float64)
            types[i, : lens[i]] = h.event_types.detach().cpu()
        c = torch.tensor(lens, device=dev)
        t_last = times[torch.arange(len(lens)), c.cpu() - 1]
        return self._gaps(times.to(dev)), types.to(dev), c, t_last

    # ------------------------------------------------------------------ sampling
    @abstractmethod
    def _sample_gaps(
        self, gaps: Tensor, types: Tensor, c: Tensor, num_samples: int, n: int, gen: Optional[torch.Generator]
    ) -> Tuple[Tensor, Tensor]:
        """``n`` future events after the first ``c[b]`` events of every padded row, ``num_samples`` times.

        Returns standardised gaps ``(B * num_samples, n)`` and types ``(B * num_samples, n)``, the samples of a
        row consecutive (``repeat_interleave`` order).
        """

    def _check_forecast_length(self, n: int) -> None:
        """Raise ``ValueError`` if the model cannot generate ``n`` events (default: any ``n >= 1`` works)."""

    @torch.no_grad()
    def forecast_n(
        self, histories: Sequence[MVEventData], n: Optional[int] = None, num_samples: int = 1, seed: Optional[int] = 0
    ) -> Tuple[Tensor, Tensor]:
        """Fixed-count forecast: the next ``n`` events after each history, ``num_samples`` times.

        Args:
            histories: Context sequences in native time units; every event is context.
            n: Events to generate (default ``n_forecast``).
            num_samples: Samples per history ``S``.
            seed: Seed of the draw (``None`` uses the global RNG); the result is deterministic given it.

        Returns:
            ``(times, types)``: absolute times ``(B, S, n)`` float64 in native units (``t_c + cumsum`` of the
            sampled inter-event times, ``t_c`` the last event of the history) and event types ``(B, S, n)`` long.
        """
        n = self.n_forecast if n is None else int(n)
        if n < 1:
            raise ValueError("n must be at least 1.")
        self._check_forecast_length(n)
        return self._forecast(list(histories), n, int(num_samples), make_generator(seed, self.time_scale.device))

    @torch.no_grad()
    def _forecast(
        self, histories: List[MVEventData], n: int, S: int, gen: Optional[torch.Generator]
    ) -> Tuple[Tensor, Tensor]:
        gaps, types, c, t_last = self._context(histories)
        x, y = self._sample_gaps(gaps, types, c, S, n, gen)
        B = len(c)
        x = x.reshape(B, S, n).to(torch.float64).cpu() * self.iet_scale
        return t_last[:, None, None] + x.cumsum(-1), y.reshape(B, S, n).cpu()

    def _history_mode(self) -> str:
        return "required"

    def _draw_events(self, history: Optional[MVEventData], start: Optional[float], rng):
        """``n_forecast`` events after the history events up to ``start``; the window never ends (``+inf``)."""
        name = type(self).__name__
        keep = history.time_points <= start
        if not bool(keep.any()):
            raise ValueError(f"{name} needs at least one history event up to the start.")
        ctx = MVEventData(history.time_points[keep], history.event_types[keep])
        gen = make_generator(rng, self.time_scale.device)
        times, types = self._forecast([ctx], self.n_forecast, 1, gen)
        if float(times[0, 0, 0]) <= start:
            # Condition on "no event in (t_c, start]": redrawing whole samples until the first event lies after
            # ``start`` is exact rejection sampling of the joint draw, and all ``n_forecast`` events then lie after
            # ``start``. The redraw is bounded (the candidate batch doubles each round): if no draw qualifies, a warning is issued and the first draw is
            # returned; the base class drops its events before ``start``.
            batch = 64
            for _ in range(self._MAX_REDRAWS):
                cand_t, cand_y = self._forecast([ctx], self.n_forecast, batch, gen)
                batch = min(2 * batch, self._MAX_REDRAW_BATCH)
                ok = (cand_t[0, :, 0] > start).nonzero()
                if len(ok):
                    return cand_t[0, ok[0, 0]], cand_y[0, ok[0, 0]], float("inf")
            # The returned draw ignores the silence after the last history event: a sample of the wrong conditional.
            if self._fallback_sink is not None:
                self._fallback_sink.append(1)  # counted by forecast_samples, which warns once per call
            else:
                warnings.warn(
                    f"{name}: no redraw put the first event after start={start}; the sample ignores the silence "
                    f"after the last history event and has fewer than n_forecast={self.n_forecast} events after "
                    "the start (possibly none).",
                    RuntimeWarning, stacklevel=4,
                )
        return times[0, 0], types[0, 0], float("inf")


def fixed_count_forecast_samples(model: FixedCountTPP, sequences: Sequence[MVEventData], *, horizon: float, **kwargs):
    """:func:`~torchpp.evaluation.forecast.forecast_samples` for a fixed-count model: a protocol mismatch.

    TorchPP's forecast metrics score a time window ``(t_cut, t_cut + horizon]``, while a fixed-count model generates
    ``N = model.n_forecast`` events from the last context event. This adapter cuts the ``N`` generated events at the
    horizon and sets ``max_events = N``, so ``ForecastRecord.capped[s]`` is True exactly when all ``N`` events of
    sample ``s`` lie inside the horizon: the model cannot produce more, and a count-based metric on such windows is
    biased low. The first gap is measured from the last event at or before the cut and is conditioned to end after
    ``t_cut``, so all ``N`` events lie after the cut. When the cut lies so far after the last event that bounded
    redrawing fails to place the first event after it, the sample is an unconditioned draw (flagged in
    ``ForecastRecord.fallback``, counted as ``n_fallback_samples``, one warning per call) that holds fewer than ``N``
    events (often none). Scores are not comparable with the paper protocols of the fixed-count models.

    Args and returns as :func:`~torchpp.evaluation.forecast.forecast_samples`; ``max_events`` is fixed.
    """
    from ..evaluation.forecast import forecast_samples

    if "max_events" in kwargs:
        raise TypeError("max_events is fixed to model.n_forecast by this adapter.")
    return forecast_samples(model, sequences, horizon=horizon, max_events=model.n_forecast, **kwargs)

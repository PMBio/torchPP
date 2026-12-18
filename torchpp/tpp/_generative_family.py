"""The generative family: ``GenerativeTPP`` (re-exported by ``torchpp.tpp.base_tpp``)."""

import inspect
import warnings
from abc import abstractmethod
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

from ..utils.event_data import MVEventData, BatchedMVEventData
from .base_tpp import Sample, TemporalPointProcess
from ._contract import _checked_entry, _scoped_entry
from ._intensity_family import IntensityBasedTPP


class GenerativeTPP(TemporalPointProcess):
    """Root for generative TPPs that model a whole event window jointly.

    A third family next to :class:`IntensityBasedTPP` and :class:`DensityBasedTPP`. The
    models generate every event of a window at once (diffusion or flow matching over event
    sets), train with a simulation objective, and sample by running the learned dynamics.
    No per-event density or intensity exists, so everything built on one raises
    ``NotImplementedError`` naming this family: ``likelihood``, ``intensity``, ``cumulative_intensity``, the ``density_*`` /
    ``prob_*`` / ``survival_time`` / ``cdf_time`` / ``time_*`` methods. Models are trained
    through :meth:`loss` and evaluated on samples, e.g. with
    :func:`torchpp.evaluation.forecast.forecast_samples`.

    A model implements two hooks, both in native time units (``time_scale`` plays no role):

    * ``_generative_loss(ts)``: per-sequence training objective ``(B,)``, normalised so that
      ``loss(ts).sum() / ts.real_counts.sum()`` is the objective the trainer minimises.
    * ``_draw_events(history, start, rng)``: one sampled window, see :meth:`sample`.

    The reported validation quantity of the trainer is ``-loss`` per event: a loss, not a
    log-likelihood. Models are unmarked (``D = 1``) unless :meth:`_draw_events` returns event types.

    Constructor conventions differ from the intensity and density families: the constructors
    take ``num_event_types`` instead of ``D`` (it must be 1 for the unmarked models), ``seed`` defaults to 42 (the other
    families default to ``None``), and terminating mode is not supported.
    """

    _defines_contract = "all"

    likelihood_kind = "none"

    @property
    def conditions_on_history(self) -> bool:
        return self._history_mode() != "none"

    @staticmethod
    def _check_generative_config(
        name: str, *, terminating: bool, num_event_types: int = 1, unmarked_message: Optional[str] = None
    ) -> None:
        """Constructor guard shared by the generative models.

        Raises ``ValueError`` when ``num_event_types`` is not 1 (the model is unmarked;
        ``unmarked_message`` overrides the default text) or when ``terminating`` is set.
        """
        if num_event_types != 1:
            raise ValueError(unmarked_message or f"{name} models unmarked sequences (num_event_types=1).")
        if terminating:
            raise ValueError(f"{name} does not support terminating mode.")

    _FAMILY_MESSAGE = (
        "{name} is a generative model that produces a whole event window jointly; it has no "
        "tractable per-event density or intensity, so {method}() is not available. Train it "
        "through loss() and evaluate it on samples (see torchpp.evaluation.forecast.forecast_samples)."
    )

    def _unavailable(self, method: str):
        raise NotImplementedError(self._FAMILY_MESSAGE.format(name=type(self).__name__, method=method))

    def _warn_nothing_scored(self, needed: str) -> None:
        """Warn once per model that a batch had no sequence long enough to be scored (its loss is 0, no signal)."""
        if not getattr(self, "_warned_nothing_scored", False):
            self._warned_nothing_scored = True
            warnings.warn(
                f"{type(self).__name__}: no sequence in the batch has {needed}, so the loss of this batch is 0 and "
                "gives no training signal. Use longer sequences or a smaller window; this warning is shown once.",
                RuntimeWarning, stacklevel=3,
            )

    @abstractmethod
    def _generative_loss(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-sequence training objective ``(B,)`` for a batch in native time units."""

    @abstractmethod
    def _draw_events(
        self, history: Optional[MVEventData], start: Optional[float], rng
    ) -> Union[Tuple[torch.Tensor, float], Tuple[torch.Tensor, torch.Tensor, float]]:
        """Draw one window of events.

        Args:
            history: The conditioning sequence in native units, or ``None`` for unconditional
                generation. Never given when :meth:`_history_mode` is ``"none"``.
            start: Window start in native units (events of ``history`` up to ``start`` are
                conditioned on); ``None`` when unconditional.
            rng: ``None`` (global RNG), an ``int`` seed or a ``torch.Generator``.

        Returns:
            ``(times, window_end)``: 1-D absolute event times (the base class drops those outside
            ``[start, window_end]``, or ``[0, window_end]`` unconditionally, and sorts) and the
            latest time the model can generate (native units). A marked model returns
            ``(times, types, window_end)`` with ``types`` the integer event types ``(n,)``; they are
            sorted, filtered and truncated together with the times.
        """

    def _history_mode(self) -> str:
        """``"none"`` (generates whole sequences), ``"optional"`` (a non-empty ``ts`` is conditioned on,
        otherwise generates from scratch) or ``"required"`` (forecasting)."""
        return "none"

    def transform_params(self) -> Tuple[torch.Tensor, ...]:
        """Not defined: the dynamics are network weights, there is no static parameter transform."""
        self._unavailable("transform_params")

    @_checked_entry
    def likelihood(
        self, ts: BatchedMVEventData, T: Optional[torch.Tensor] = None, *, log: bool = True
    ) -> torch.Tensor:
        """Unavailable: generative TPPs have no tractable likelihood (raises ``NotImplementedError``)."""
        self._unavailable("likelihood")

    @_checked_entry
    def loss(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Per-sequence training objective ``(B,)`` to minimise (a simulation loss, not ``-likelihood``)."""
        return self._generative_loss(ts)

    @_scoped_entry
    @torch.no_grad()
    def sample(
        self,
        ts=None,
        num_steps: Optional[int] = None,
        rng=None,
        sampling_config=None,
        t_max: Optional[float] = None,
        *,
        start: Optional[float] = None,
    ) -> Sample:
        """Draw one window of events; returns a :class:`Sample`.

        Without a forecast window (unconditional model) the window is a whole sequence on
        ``[0, T]`` and ``ts`` is ignored. Otherwise the window begins at ``start`` and is
        conditioned on the events of ``ts`` up to ``start``; the model generates it up to its
        own limit (forecast horizon or ``T``).

        Args:
            ts: Conditioning history, one ``MVEventData`` or a one-row batch, native units.
            num_steps: Keep at most this many sampled events (the earliest); ``None`` keeps all.
                Unlike autoregressive models, the number of events is not generated one by one.
            rng: ``None`` (global RNG), an ``int`` seed or a ``torch.Generator``.
            sampling_config: Ignored (generative models have no ``SamplingConfig`` modes).
            t_max: Drop sampled events after this time. A ``t_max`` beyond the end of the window
                the model can generate raises ``ValueError`` instead of truncating silently.
            start: Window start; default ``ts.T_obs`` if set, else the last event of ``ts``.

        Returns:
            :class:`Sample` ``(sequence, times, mark_probs)``: the history up to ``start``
            followed by the sampled events (just the sampled events when unconditional), their
            absolute times, and a mark distribution ``(D,)`` per event: trivial for unmarked models,
            the one-hot vector of the drawn type for marked ones (generative models have no
            per-event predictive distribution).
        """
        ts = self._single_sequence(ts, "draws one sequence")
        dev = self.time_scale.device
        mode = self._history_mode()
        has_history = ts is not None and ts.time_points.numel() > 0
        if mode == "required" and not has_history:
            raise ValueError(f"{type(self).__name__} forecasts a window and needs a non-empty history.")
        history = ts if has_history and mode != "none" else None
        if history is None and start is not None:
            raise ValueError(f"{type(self).__name__} is generating a whole sequence; `start` does not apply.")
        if history is not None:
            if start is None:
                t_obs = getattr(ts, "T_obs", None)
                start = float(ts.time_points[-1]) if t_obs is None else float(t_obs)
            start = float(start)
        drawn = self._draw_events(history, start, rng)
        times, window_end = drawn[0], drawn[-1]
        types = drawn[1] if len(drawn) == 3 else None
        times = times.detach().to(torch.float64)
        in_window = (times >= (start if history is not None else 0.0)) & (times <= window_end)
        if types is None:
            times = torch.sort(times[in_window]).values
        else:
            order = torch.sort(times[in_window], stable=True)
            times, types = order.values, types.detach().reshape(-1).to(torch.long)[in_window][order.indices]
        if t_max is not None:
            if float(t_max) > window_end + 1e-6 * max(1.0, abs(window_end)):
                raise ValueError(
                    f"t_max={float(t_max):g} lies beyond the window end {window_end:g} that {type(self).__name__} "
                    "can generate from this start; shorten the window or build the model for a longer horizon."
                )
            within = times <= float(t_max)
            times = times[within]
            types = None if types is None else types[within]
        if num_steps is not None:
            times = times[: max(int(num_steps), 0)]
            types = None if types is None else types[: max(int(num_steps), 0)]
        dtype = torch.float64
        times = times.to(dev, dtype)
        if history is not None:
            kept = history.time_points[history.time_points <= start].to(dev, dtype)
            all_times = torch.cat([kept, times])
        else:
            all_times = times
        if types is None:
            new_types = torch.zeros(len(times), dtype=torch.long, device=dev)
            marks = [torch.ones(1, device=dev) for _ in times]
        else:
            new_types = types.to(dev)
            marks = list(F.one_hot(new_types, self.D).to(dev, torch.get_default_dtype()))
        if history is not None:
            kept_types = history.event_types[: len(kept)].to(dev, torch.long)
            event_types = torch.cat([kept_types if types is not None else torch.zeros_like(kept_types), new_types])
        else:
            event_types = new_types
        events = MVEventData(all_times, event_types)
        return Sample(events, [t.reshape(1) for t in times], marks)


def _unavailable_method(name: str):
    def method(self, *args, **kwargs):
        self._unavailable(name)

    method.__name__ = name
    method.__qualname__ = f"GenerativeTPP.{name}"
    method.__doc__ = "Unavailable for generative models (raises ``NotImplementedError``)."
    root = getattr(TemporalPointProcess, name, None) or getattr(IntensityBasedTPP, name)
    method.__signature__ = inspect.signature(root)
    return method


for _name in (
    "intensity",
    "cumulative_intensity",
    "density_joint",
    "density_time",
    "prob_mark_given_time",
    "density_time_given_mark",
    "prob_mark",
    "survival_time",
    "cdf_time",
    "time_mean",
    "time_quantile",
):
    setattr(GenerativeTPP, _name, _unavailable_method(_name))
del _name

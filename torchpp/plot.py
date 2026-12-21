"""Plots for models, sequences and model checks.

Every function returns the matplotlib ``Axes`` it drew on (an array of ``Axes`` where it draws
several panels) and never calls ``plt.show``. Pass ``ax=`` to draw into an existing axes; otherwise a
new figure is created (``ax.figure`` is the figure). Times are in the model's native units;
``time_unit`` only labels the axis. Event types share one colour-blind-safe palette
(:data:`PALETTE`), indexed by type and cycled beyond its length.

matplotlib is an optional dependency (``pip install "torchpp[examples]"``); it is imported inside
the functions, so ``import torchpp`` never needs it.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch

from torchpp.utils.event_data import BatchedMVEventData, MVEventData

__all__ = [
    "PALETTE",
    "plot_intensity",
    "plot_events",
    "plot_qq",
    "plot_reliability",
    "plot_branching_matrix",
    "plot_kernels",
    "plot_forecast",
]

#: Okabe-Ito palette without black and yellow; one colour per event type.
PALETTE: Tuple[str, ...] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#D55E00",  # vermillion
    "#56B4E9",  # sky blue
    "#CC79A7",  # reddish purple
)
_NEUTRAL = "#4d4d4d"
_LIGHT = "#bdbdbd"
_LW = 1.1
_LINESTYLES = ("-", "--", ":", "-.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - exercised only without matplotlib
        raise ImportError(
            "torchpp.plot needs matplotlib. Install it with `pip install matplotlib` or "
            '`pip install "torchpp[examples]"`.'
        ) from e
    return plt


def _color(k: int) -> str:
    return PALETTE[int(k) % len(PALETTE)]


def _axes(ax, figsize=(6.0, 3.0)):
    if ax is None:
        _, ax = _plt().subplots(figsize=figsize, constrained_layout=True)
    _style(ax)
    return ax


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(_NEUTRAL)
    ax.tick_params(labelsize=8, width=0.8, length=3, colors=_NEUTRAL)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)


def _time_label(time_unit: Optional[str]) -> str:
    return "time" if not time_unit else f"time [{time_unit}]"


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _num_types(sequences: Sequence[MVEventData]) -> int:
    top = [int(_np(s.event_types).max()) for s in sequences if len(s.time_points)]
    return max(top) + 1 if top else 1


def _type_legend(ax, types: Sequence[int], **kw) -> None:
    if len(types) > 8:
        return
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=_color(k), lw=_LW, marker="|", ms=0, label=f"type {k}") for k in types
    ]
    ax.legend(handles=handles, fontsize=7, frameon=False, **kw)


def _require_intensity_model(model, who: str) -> None:
    from torchpp.tpp.base_tpp import IntensityBasedTPP

    if not isinstance(model, IntensityBasedTPP):
        raise TypeError(
            f"{who} needs an intensity-based model (got {type(model).__name__}); density-based and "
            "generative models have no intensity function to draw."
        )


def _rugs(ax, times: np.ndarray, types: np.ndarray, y0: float, y1: float, *, alpha: float = 1.0, lw: float = 0.8):
    """Vertical ticks from ``y0`` to ``y1`` (data coordinates) coloured by type."""
    for k in np.unique(types):
        ax.vlines(times[types == k], y0, y1, color=_color(k), lw=lw, alpha=alpha)


# ---------------------------------------------------------------------------
# Intensity
# ---------------------------------------------------------------------------
def plot_intensity(
    model,
    sequence: MVEventData,
    *,
    t_max: Optional[float] = None,
    types: Optional[Sequence[int]] = None,
    num_points: int = 500,
    time_unit: Optional[str] = None,
    ax=None,
):
    """Conditional intensity ``lambda_d(t)`` of every type along one sequence.

    The intensity is evaluated given the events of ``sequence`` before each ``t`` on a grid of
    ``num_points`` points over ``[0, t_max]`` plus both sides of every event time, so jumps are
    drawn. Events appear as ticks under the curves, coloured by type.

    Args:
        model: An intensity-based model (:class:`~torchpp.tpp.base_tpp.IntensityBasedTPP`).
            Density-based and generative models raise ``TypeError``.
        sequence: One sequence in native time units.
        t_max: End of the plotted window, native units. Default: ``T_obs`` of the sequence, or its last
            event time when ``T_obs`` is ``None``.
        types: Event types to draw; default all of the model's types.
        num_points: Grid points over ``[0, t_max]``.
        time_unit: Name of the native time unit for the axis label.
        ax: Axes to draw on; a new figure when ``None``.

    Returns:
        The ``Axes``. Intensities are in events per native time unit.
    """
    _require_intensity_model(model, "plot_intensity")
    if t_max is not None:
        t_end = float(t_max)
    elif sequence.T_obs is not None:
        t_end = float(sequence.T_obs)
    else:  # T_obs=None means the last event time
        t_end = float(sequence.time_points.max()) if sequence.time_points.numel() else 0.0
    if not t_end > 0:
        raise ValueError("t_max must be positive (the sequence has no extent; pass t_max).")
    D = int(model.D)
    sel = list(range(D)) if types is None else [int(k) for k in types]
    if any(k < 0 or k >= D for k in sel):
        raise ValueError(f"types must lie in 0..{D - 1}, got {sel}.")

    times = _np(sequence.time_points)
    ev_types = _np(sequence.event_types)
    inside = times <= t_end
    eps = 1e-6 * t_end
    grid = np.unique(
        np.concatenate([np.linspace(0.0, t_end, num_points), times[inside], np.minimum(times[inside] + eps, t_end)])
    )
    p = sequence.time_points
    dev = model.time_scale.device
    hist = MVEventData(
        sequence.time_points.to(dev),
        sequence.event_types.to(dev),
        covariates=None
        if sequence.covariates is None
        else {k: v.to(dev) for k, v in sequence.covariates.items()},
        T_obs=sequence.T_obs,
    )
    q = torch.as_tensor(grid, dtype=p.dtype if p.is_floating_point() else torch.get_default_dtype(), device=dev)
    with torch.no_grad():
        lam = _np(model.intensity(q.unsqueeze(0), BatchedMVEventData(mv_events=[hist])))[0]  # (Q, D)

    ax = _axes(ax)
    for k in sel:
        ax.plot(grid, lam[:, k], color=_color(k), lw=_LW, label=f"type {k}")
    top = float(np.nanmax(lam[:, sel])) if lam.size else 1.0
    top = top if top > 0 else 1.0
    band = 0.06 * top
    shown = np.isin(ev_types, sel) & inside
    _rugs(ax, times[shown], ev_types[shown], -1.6 * band, -0.4 * band)
    ax.set_xlim(0.0, t_end)
    ax.set_ylim(-1.8 * band, 1.08 * top)
    ax.axhline(0.0, color=_LIGHT, lw=0.6)
    ax.set_xlabel(_time_label(time_unit))
    ax.set_ylabel("intensity (events per unit time)")
    _type_legend(ax, sel, loc="upper right", ncol=min(len(sel), 3))
    return ax


# ---------------------------------------------------------------------------
# Raster of sequences
# ---------------------------------------------------------------------------
def plot_events(
    sequences: Union[MVEventData, Sequence[MVEventData]],
    *,
    max_sequences: int = 20,
    time_unit: Optional[str] = None,
    ax=None,
):
    """Raster of event times, one row per sequence, ticks coloured by type.

    Args:
        sequences: One sequence or a list of them, native time units.
        max_sequences: Plot the first ``max_sequences`` sequences.
        time_unit: Name of the native time unit for the axis label.
        ax: Axes to draw on; a new figure when ``None``.

    Returns:
        The ``Axes``; row ``i`` (top to bottom) is sequence ``i``.
    """
    seqs = [sequences] if isinstance(sequences, MVEventData) else list(sequences)
    seqs = seqs[: max(int(max_sequences), 0)]
    if not seqs:
        raise ValueError("no sequences to plot.")
    ax = _axes(ax, figsize=(6.0, 0.9 + 0.22 * len(seqs)))
    for i, s in enumerate(seqs):
        _rugs(ax, _np(s.time_points), _np(s.event_types), i - 0.38, i + 0.38)
    ax.set_ylim(len(seqs) - 0.5, -0.5)
    ax.set_yticks(range(len(seqs)) if len(seqs) <= 10 else [])
    ax.set_xlim(left=0.0)
    ax.set_xlabel(_time_label(time_unit))
    ax.set_ylabel("sequence")
    _type_legend(ax, list(range(_num_types(seqs))), loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return ax


# ---------------------------------------------------------------------------
# Goodness of fit
# ---------------------------------------------------------------------------
def _labelled(results, default: str):
    if isinstance(results, dict):
        return [(default, results)]
    out = []
    for item in results:
        if isinstance(item, dict):
            out.append((default, item))
        else:
            label, res = item
            out.append((str(label), res))
    if not out:
        raise ValueError("no results to plot.")
    return out


def plot_qq(gof_result, *, ax=None):
    """QQ plot of the time-rescaled residuals against Uniform(0, 1) with the KS band.

    Args:
        gof_result: Output of :func:`torchpp.gof_time_rescaling`, or a list of
            ``(label, output)`` pairs to overlay.
        ax: Axes to draw on; a new figure when ``None``.

    Returns:
        The ``Axes``. A curve on the diagonal means calibrated time rescaling. The shaded band is
        the 5 % Kolmogorov-Smirnov band ``+-1.36 / sqrt(n)`` around the diagonal; with several
        results it uses the smallest ``n_events`` (the widest band).
    """
    runs = _labelled(gof_result, "model")
    for _, g in runs:
        if "qq" not in g:
            raise ValueError("expected the output of gof_time_rescaling (missing the 'qq' key).")
    ax = _axes(ax, figsize=(3.6, 3.6))
    n = min((int(g["n_events"]) for _, g in runs), default=0)
    x = np.linspace(0.0, 1.0, 101)
    if n > 0:
        w = 1.36 / np.sqrt(n)
        ax.fill_between(x, np.clip(x - w, 0, 1), np.clip(x + w, 0, 1), color=_LIGHT, alpha=0.35, lw=0, label="KS band")
    ax.plot([0, 1], [0, 1], color=_NEUTRAL, lw=0.7, ls="--")
    for i, (label, g) in enumerate(runs):
        q = np.asarray(g["qq"], dtype=float)
        p = (np.arange(q.size) + 0.5) / q.size
        d = g.get("ks_D")
        tag = label if d is None else f"{label} (KS D = {float(d):.3f})"
        ax.plot(p, q, color=_color(i), lw=_LW, label=tag)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("uniform quantile")
    ax.set_ylabel("residual quantile")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    return ax


def plot_reliability(calibration, *, marginal: bool = False, ax=None):
    """Reliability diagram of the predicted event type (top-label confidence against accuracy).

    The bins come from ``mark_calibration(..., return_bins=True)``; the diagram does not recompute
    them, so a result without ``bins`` raises ``ValueError``.

    Args:
        calibration: Output of :func:`torchpp.mark_calibration` with ``return_bins=True``, or a
            list of ``(label, output)`` pairs to overlay.
        marginal: Draw the bins of ``p(m | H)`` (``marginal_bins``) instead of ``p(m | t, H)``.
        ax: Axes to draw on; a new figure when ``None``.

    Returns:
        The ``Axes``. Points are non-empty bins, sized by their share of the events; the diagonal
        is perfect calibration.
    """
    key = "marginal_bins" if marginal else "bins"
    runs = _labelled(calibration, "model")
    for _, c in runs:
        if c.get(key) is None:
            raise ValueError(
                f"result has no {key!r}; call mark_calibration(..., return_bins=True)"
                + (" with marginal=True on a model that provides p(m | H)." if marginal else ".")
            )
    ax = _axes(ax, figsize=(3.6, 3.6))
    ax.plot([0, 1], [0, 1], color=_NEUTRAL, lw=0.7, ls="--")
    for i, (label, c) in enumerate(runs):
        b = c[key]
        used = np.asarray(b["count"]) > 0
        share = np.asarray(b["count"])[used] / max(int(np.sum(b["count"])), 1)
        ece = c.get("marginal_top_label_ece" if marginal else "top_label_ece")
        tag = label if ece is None else f"{label} (ECE = {float(ece):.3f})"
        x, y = np.asarray(b["confidence"])[used], np.asarray(b["accuracy"])[used]
        ax.plot(x, y, color=_color(i), lw=_LW, label=tag)
        ax.scatter(x, y, s=8 + 90 * share, color=_color(i), zorder=3, lw=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("confidence (top-label probability)")
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    return ax


# ---------------------------------------------------------------------------
# Hawkes structure
# ---------------------------------------------------------------------------
def _heatmap(ax, M: np.ndarray, title: str, *, signed: bool, vmax: float):
    im = ax.imshow(M, cmap="RdBu_r" if signed else "Blues", vmin=-vmax if signed else 0.0, vmax=vmax)
    D = M.shape[0]
    for (i, j), v in np.ndenumerate(M):
        dark = abs(v) > 0.6 * vmax
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8 if D <= 6 else 6,
                color="white" if dark else "#222222")
    ax.set_xticks(range(D))
    ax.set_yticks(range(D))
    ax.set_xlabel("source type")
    ax.set_title(title, fontsize=9, color=_NEUTRAL)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(labelsize=8, length=0)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
    return im


def plot_branching_matrix(matrix, *, true=None, t_max: Optional[float] = None, ax=None):
    """Heatmap of the branching matrix ``G[target, source]`` (expected offspring counts).

    Args:
        matrix: A model with ``branching_matrix`` (Hawkes models) or a ``(D, D)`` array / tensor
            indexed ``[target, source]``.
        true: Optional ground truth, a ``(D, D)`` array or a model. With it three panels are drawn:
            true, estimated and estimated minus true.
        t_max: Integration horizon in native units for kernels without a closed-form integral.
        ax: Axes to draw on; a new figure when ``None``. With ``true`` it must be a sequence of
            three axes.

    Returns:
        The ``Axes`` (one heatmap), or an array of three ``Axes`` when ``true`` is given.
    """

    def as_matrix(x, name):
        if hasattr(x, "branching_matrix"):
            x = x.branching_matrix(t_max=t_max)
        elif isinstance(x, torch.nn.Module):
            raise TypeError(f"{type(x).__name__} has no branching_matrix; only Hawkes-type models do.")
        M = _np(x).astype(float)
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError(f"{name} must be a square (D, D) matrix, got shape {M.shape}.")
        return M

    est = as_matrix(matrix, "matrix")
    plt = _plt()
    if true is None:
        ax = _axes(ax, figsize=(3.4, 3.0))
        _heatmap(ax, est, "branching matrix", signed=False, vmax=max(float(est.max()), 1e-12))
        ax.set_ylabel("target type")
        return ax
    ref = as_matrix(true, "true")
    if ref.shape != est.shape:
        raise ValueError(f"shape mismatch: {est.shape} against {ref.shape}.")
    if ax is None:
        _, axs = plt.subplots(1, 3, figsize=(9.0, 3.0), constrained_layout=True)
    else:
        axs = np.asarray(ax, dtype=object).ravel()
        if axs.size != 3:
            raise ValueError("with true=..., ax must be a sequence of three axes.")
    vmax = max(float(ref.max()), float(est.max()), 1e-12)
    dmax = max(float(np.abs(est - ref).max()), 1e-12)
    _heatmap(axs[0], ref, "true", signed=False, vmax=vmax)
    _heatmap(axs[1], est, "estimated", signed=False, vmax=vmax)
    _heatmap(axs[2], est - ref, "estimated - true", signed=True, vmax=dmax)
    axs[0].set_ylabel("target type")
    return axs


def _default_max_lag(model) -> float:
    kernel = model.kernel
    s = float(model.time_scale)
    params = kernel.transform_params()
    if type(kernel).__name__ == "ExpKernelModule" and len(params) == 2:
        alpha, beta = _np(params[0]), _np(params[1])
        weight = np.abs(alpha)  # inhibitive kernels have signed alpha
        mean_decay = float((weight / beta).sum() / max(weight.sum(), 1e-300))  # weighted by branching mass
        return 6.0 * mean_decay * s
    bp = kernel.breakpoints()
    if bp is not None:
        return float(_np(bp).max()) * s
    raise ValueError("max_lag is required for this kernel (no default horizon can be inferred).")


def plot_kernels(model, *, max_lag: Optional[float] = None, num_points: int = 300, time_unit: Optional[str] = None, ax=None):
    """Hawkes kernel shapes ``phi_{d,j}(dt)`` against the lag since a type-``j`` event.

    Colour encodes the source type ``j`` and the line style the target type ``d``.

    Args:
        model: A Hawkes-type model with ``kernel_values`` (others raise ``TypeError``).
        max_lag: Largest lag, native units. Default: six mean decay times (weighted by branching mass) for exponential kernels, the
            last knot for knot-based kernels; other kernels need it.
        num_points: Number of lags.
        time_unit: Name of the native time unit for the axis label.
        ax: Axes to draw on; a new figure when ``None``.

    Returns:
        The ``Axes``; values are in the units of ``model.kernel_values`` (a rate for additive
        models, the pre-link term otherwise).
    """
    if not hasattr(model, "kernel_values"):
        raise TypeError(f"{type(model).__name__} has no kernel_values; plot_kernels needs a Hawkes-type model.")
    lag = _default_max_lag(model) if max_lag is None else float(max_lag)
    if not lag > 0:
        raise ValueError("max_lag must be positive.")
    dt = torch.linspace(0.0, lag, num_points, dtype=model.time_scale.dtype, device=model.time_scale.device)
    with torch.no_grad():
        phi = _np(model.kernel_values(dt))  # (Q, D target, D source)
    x = _np(dt)
    D = phi.shape[1]
    ax = _axes(ax)
    for j in range(D):
        for d in range(D):
            ax.plot(x, phi[:, d, j], color=_color(j), ls=_LINESTYLES[d % len(_LINESTYLES)], lw=_LW,
                    label=f"{j} → {d}")
    ax.axhline(0.0, color=_LIGHT, lw=0.6)
    ax.set_xlim(0.0, lag)
    ax.set_xlabel("lag" if not time_unit else f"lag [{time_unit}]")
    ax.set_ylabel("kernel $\\phi_{d,j}$ (rate per unit time)")
    if D <= 4:
        ax.legend(fontsize=7, frameon=False, ncol=D, title="source → target", title_fontsize=7)
    return ax


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------
def plot_forecast(
    model,
    sequence: MVEventData,
    *,
    t_cut: float,
    horizon: float,
    num_samples: int = 20,
    seed: int = 0,
    max_events: int = 1000,
    time_unit: Optional[str] = None,
    ax=None,
):
    """History, observed window and sampled continuations after a cut.

    The model sees only the events at or before ``t_cut``. ``num_samples`` futures are drawn on
    ``(t_cut, t_cut + horizon]``; sample ``s`` uses a generator seeded from ``(seed, s)``.

    Args:
        model: Any model with ``sample(history, t_max=...)``; generative models must support a history.
        sequence: One sequence in native time units.
        t_cut: Forecast origin, native units.
        horizon: Window length, native units, positive.
        num_samples: Number of sampled futures, drawn as thin semi-transparent rows.
        seed: Seed of the sampler.
        max_events: Cap on events per sampled window.
        time_unit: Name of the native time unit for the axis label.
        ax: Axes to draw on; a new figure when ``None``.

    Returns:
        The ``Axes``. The top row holds the observed events (history, then the true window);
        rows below hold the samples. The shaded band is the forecast window.
    """
    from torchpp.evaluation.forecast import _sample_seed, _sampling_config

    if not horizon > 0:
        raise ValueError(f"horizon must be positive, got {horizon}.")
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1.")
    times, types = _np(sequence.time_points), _np(sequence.event_types)
    n_hist = int((times <= t_cut).sum())
    dev = model.time_scale.device
    history = MVEventData(
        sequence.time_points[:n_hist].to(dev),
        sequence.event_types[:n_hist].to(dev),
        covariates=None
        if sequence.covariates is None
        else {k: v.to(dev) for k, v in sequence.covariates.items()},
        T_obs=float(t_cut),
    )
    t_end = float(t_cut) + float(horizon)
    cfg = _sampling_config(model, None)
    kw = {} if cfg is None else {"sampling_config": cfg}
    samples = []
    for s in range(num_samples):
        out = model.sample(history, num_steps=max_events, rng=_sample_seed(seed, 0, s), t_max=t_end, **kw)
        samples.append((_np(out.sequence.time_points)[n_hist:], _np(out.sequence.event_types)[n_hist:]))

    ax = _axes(ax, figsize=(6.0, 1.2 + 0.07 * num_samples))
    ax.axvspan(t_cut, t_end, color=_LIGHT, alpha=0.25, lw=0)
    ax.axvline(t_cut, color=_NEUTRAL, lw=0.7, ls="--")
    seen = times <= t_end
    _rugs(ax, times[seen], types[seen], -0.4, 0.4)
    for s, (t_s, k_s) in enumerate(samples, start=1):
        _rugs(ax, t_s, k_s, s - 0.35, s + 0.35, alpha=0.55, lw=0.6)
    ax.set_ylim(num_samples + 0.7, -0.7)
    ax.set_yticks([0, num_samples])
    ax.set_yticklabels(["observed", f"{num_samples} samples"])
    lo = float(times[0]) if len(times) else 0.0
    ax.set_xlim(min(lo, t_cut), t_end)
    ax.set_xlabel(_time_label(time_unit))
    all_types = sorted(set(types[seen].tolist()) | {int(k) for _, ks in samples for k in ks})
    _type_legend(ax, all_types or [0], loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return ax

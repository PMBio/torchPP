"""Alternative training objectives of intensity-based models.

An objective is a function ``f(model, ts, **options) -> (B,)`` of a native-unit batch returning a
per-sequence loss; the trainer normalises it per scored event and minimises it as returned. Each
objective chooses the units of its value: ``mle`` is the native-unit negative log-likelihood, and a
change of time unit shifts such a value by a constant per event without moving the minimiser.
:meth:`IntensityBasedTPP.set_objective` selects one by name and
``training.objective`` / ``training.objective_kwargs`` select it in a fit; :func:`register_objective`
adds one.
Validation and test metrics always remain log-likelihoods.
"""

from __future__ import annotations

import inspect
import numbers
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

import torch
import torch.nn.functional as F

# Objective names other than "mle" that intensity-based models offer are registered here
# (``IntensityBasedTPP._objective_table``); a family with objectives of its own overrides that hook.
OBJECTIVES: Dict[str, "ObjectiveSpec"] = {}


@dataclass(frozen=True)
class ObjectiveSpec:
    """An objective together with what the trainer needs to know about it.

    Attributes:
        fn: ``fn(model, ts, **options) -> (B,)``: the per-sequence loss of a native-unit batch; the
            options are the keyword-only parameters of ``fn``.
        deterministic: ``False`` when a call draws random numbers (``fit`` refuses it with L-BFGS).
        prepare: ``prepare(model, loader, options) -> options``: completes the options from the
            training data once, before the first step (for example estimating a noise rate).
        check_batching: ``check_batching(batching_config)``: raises ``ValueError`` for a batching
            setup the objective cannot train under.
        validate: ``validate(model, options) -> options``: replaces the default option check
            (unknown keyword names) for an objective with value or model constraints.
    """

    fn: Callable[..., Any]
    deterministic: bool = True
    prepare: Optional[Callable[[Any, Any, dict], dict]] = None
    check_batching: Optional[Callable[[Any], None]] = None
    validate: Optional[Callable[[Any, dict], dict]] = None


def register_objective(
    name: str,
    *,
    deterministic: bool = True,
    prepare: Optional[Callable[[Any, Any, dict], dict]] = None,
    check_batching: Optional[Callable[[Any], None]] = None,
    validate: Optional[Callable[[Any, dict], dict]] = None,
    overwrite: bool = False,
):
    """Decorator registering ``fn(model, ts, **options) -> (B,)`` as the objective ``name`` of intensity-based models.

    ``fn`` receives the batch in native time units and returns the per-sequence loss in the units
    of its choice (see the module docstring); its keyword-only parameters are the options. See :class:`ObjectiveSpec` for the other
    arguments. ``set_objective(name, ...)`` and ``training.objective`` then select it by name.
    The name ``"mle"`` is reserved, and a name already registered (``nce``, ``score_matching``) raises
    unless ``overwrite=True``. A fit applies ``check_batching``, then ``prepare`` (on the unvalidated
    options), then validates the options when it selects the objective.
    """
    if name == "mle":
        raise ValueError("The objective name 'mle' is reserved for the negative log-likelihood.")

    def deco(fn):
        if name in OBJECTIVES and not overwrite:
            raise ValueError(f"Objective {name!r} is already registered; pass overwrite=True to replace it.")
        OBJECTIVES[name] = ObjectiveSpec(
            fn, deterministic=deterministic, prepare=prepare, check_batching=check_batching, validate=validate
        )
        return fn

    return deco


def validate_objective(
    name: str,
    kwargs: dict,
    table: Optional[Mapping[str, ObjectiveSpec]] = None,
    *,
    owner: Optional[str] = None,
    model: Any = None,
) -> dict:
    """Check an objective name and its options against ``table`` (default :data:`OBJECTIVES`); returns the options as a dict.

    ``owner`` names the model class in the unknown-name message when its table is its own.
    """
    table = OBJECTIVES if table is None else table
    if name == "mle":
        if kwargs:
            raise ValueError(f"Objective 'mle' takes no options, got {sorted(kwargs)}.")
        return {}
    if name not in table:
        names = ["mle", *sorted(table)]
        expected = repr(names[0]) if len(names) == 1 else f"one of {names}"
        raise ValueError(f"Unknown objective {name!r}{'' if owner is None else f' for {owner}'}; expected {expected}.")
    spec = table[name]
    if spec.validate is not None:
        return spec.validate(model, dict(kwargs))
    allowed = {
        p.name for p in inspect.signature(spec.fn).parameters.values() if p.kind is p.KEYWORD_ONLY
    }
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise ValueError(f"Objective {name!r} got unknown options {unknown}; allowed: {sorted(allowed)}.")
    return dict(kwargs)


def _windows(model, ts):
    """Observation windows ``(low, T)`` ``(B,)`` of a native-unit batch: from time 0 with an origin, else from the first event."""
    T = ts.T_obs
    low = model._observation_start(ts)
    return (torch.zeros_like(T) if low is None else low), T


def _type_counts(model, ts):
    """Scored events per type ``(D,)`` of a batch."""
    scored = model._scored_mask(ts)
    counts = torch.zeros(model.D, dtype=ts.time_points.dtype, device=ts.time_points.device)
    return counts.scatter_add_(0, ts.event_types_idx_safe[scored], torch.ones_like(ts.time_points[scored]))


def estimate_noise_rates(model, batches):
    """Per-type event rates ``(D,)`` in events per native time unit, pooled over ``batches``.

    The rate of type ``k`` is ``(n_k + 0.5) / W`` for the scored events ``n_k`` and the total window
    length ``W``; non-predictable types get 0. Used as the noise rates of ``nce``.
    """
    counts, width = None, 0.0
    for b in batches:
        b = b.to(model.predictable_mask.device)
        low, T = _windows(model, b)
        c = _type_counts(model, b)
        counts = c if counts is None else counts + c
        width += float((T - low).clamp(min=0).sum())
    if counts is None:
        raise ValueError("Cannot estimate noise rates from empty data.")
    rates = (counts + 0.5) / max(width, torch.finfo(counts.dtype).tiny)
    return (rates * model.predictable_mask.to(device=rates.device, dtype=rates.dtype)).tolist()


def _prepare_nce(model, loader, options: dict) -> dict:
    """Fill ``noise_rates`` from the training data when the options leave it unset."""
    if options.get("noise_rates") is None:
        options = {**options, "noise_rates": estimate_noise_rates(model, loader)}
    return options


def _check_score_matching_batching(batching) -> None:
    """Score matching needs a fixed window end: refuse right and random truncation."""
    if batching.max_sequence_length is not None and batching.truncation_strategy in ("right", "random"):
        raise ValueError(
            "objective='score_matching' needs a fixed window end; truncation_strategy "
            f"{batching.truncation_strategy!r} ends the window at the last kept event. Use 'left' or no truncation."
        )


def _validate_nce(model, kwargs: dict) -> dict:
    """Options of ``nce``: known names, ``num_noise`` an integer >= 1, ``noise_rates`` a scalar or of length ``D``, >= 0 and > 0 for every predictable type."""
    allowed = ["noise", "noise_rates", "num_noise"]
    unknown = sorted(set(kwargs) - set(allowed))
    if unknown:
        raise ValueError(f"Objective 'nce' got unknown options {unknown}; allowed: {allowed}.")
    num_noise = kwargs.get("num_noise", 10)
    if isinstance(num_noise, bool) or not isinstance(num_noise, numbers.Integral) or num_noise < 1:
        raise ValueError(f"Objective 'nce' needs num_noise to be an integer >= 1, got {num_noise!r}.")
    rates = kwargs.get("noise_rates")
    if rates is not None:
        r = torch.as_tensor(rates, dtype=torch.float64)
        D = getattr(model, "D", None)
        if r.ndim == 0 and D is not None:
            r = r.expand(D)
        if r.ndim != 1 or (D is not None and r.numel() != D):
            raise ValueError(f"Objective 'nce' needs noise_rates of length D={D}, got shape {tuple(r.shape)}.")
        if not bool(torch.isfinite(r).all()) or bool((r < 0).any()):
            raise ValueError(f"Objective 'nce' needs finite, non-negative noise_rates, got {rates!r}.")
        mask = getattr(model, "predictable_mask", None)
        if mask is not None and r.numel() == mask.numel() and bool((r[mask.cpu()] <= 0).any()):
            raise ValueError(
                "Objective 'nce' needs noise_rates > 0 for every predictable type (the noise law must cover "
                f"the support of the data; a zero rate leaves that type's intensity unidentified), got {rates!r}."
            )
    return dict(kwargs)


@register_objective("nce", deterministic=False, prepare=_prepare_nce, validate=_validate_nce)
def nce_loss(model, ts, *, num_noise: int = 10, noise: str = "poisson", noise_rates=None):
    r"""Noise-contrastive estimation of the conditional intensity (Mei, Wan and Eisner, 2020), without the cumulative intensity.

    Real events are contrasted with noise events of a homogeneous Poisson process whose intensity
    :math:`\nu_k = M r_k` of type :math:`k` is a multiple (:math:`M` = ``num_noise``) of a fixed per-type
    rate :math:`r_k`. Mei et al. apply ranking NCE over infinitesimal intervals; the interval
    lengths cancel and each real event :math:`(t_i, m_i)` and each noise event :math:`(z_j, k_j)`
    contributes (their Eq. 5 and 6), up to a constant per noise event,

    .. math::
        \mathcal L = -\sum_i \log\frac{\lambda_{m_i}(t_i)}{\lambda_{m_i}(t_i)+\nu_{m_i}}
        -\sum_j \log\frac{\nu_{k_j}}{\lambda_{k_j}(z_j)+\nu_{k_j}} .

    :math:`\lambda` is the model intensity given the real history; noise events never enter a
    history. Noise times are uniform on the observation window (from time 0 with an origin, else
    from the first event), the count is Poisson with mean :math:`\sum_k\nu_k` times the window length, and
    the types follow :math:`\nu_k`. The minimiser over :math:`\lambda` is the true conditional intensity
    at every time and history, so the compensator is never evaluated.

    The loss is stochastic (fresh noise per call), so L-BFGS refuses it.

    Args:
        model: An :class:`~torchpp.tpp.base_tpp.IntensityBasedTPP`.
        ts: Batched sequences, native time units, ``(B, L)``.
        num_noise: ``M``, the noise intensity as a multiple of the real rate.
        noise: Noise process; only ``"poisson"`` (homogeneous Poisson).
        noise_rates: Per-type rates ``r_k`` ``(D,)`` (a scalar applies to every type) in events per native time unit. ``fit``
            estimates them once from the training data; ``None`` estimates them from the batch, so the noise law then
            depends on the batch (call it with fixed rates to compare values across batches).
            Every predictable type needs a rate above zero: with ``r_k = 0`` the loss is flat in that type's intensity.

    Returns:
        ``(B,)`` loss per sequence (a sum of log-ratios over real and noise events; no time units).
    """
    if noise != "poisson":
        raise ValueError(f"Unknown noise process {noise!r}; expected 'poisson'.")
    ts_s = model._scaled_ts(ts)
    dt = ts_s.time_points.dtype
    low_n, T_n = _windows(model, ts)
    scale = float(model.time_scale)
    width = ((T_n - low_n) / scale).clamp(min=0.0).to(dt)  # (B,) internal units
    low = (low_n / scale).to(dt)
    scored = model._scored_mask(ts)  # (B, L)
    tiny = torch.finfo(dt).tiny
    if noise_rates is None:
        w = (T_n - low_n).clamp(min=0).sum().to(dt)
        r = (_type_counts(model, ts).to(dt) + 0.5) / w.clamp(min=tiny)
    else:
        r = torch.as_tensor(noise_rates, dtype=dt, device=width.device)
        if r.ndim == 0:
            r = r.expand(model.D)
    r = r * model.predictable_mask.to(dt)
    nu_k = (num_noise * r * scale).detach()  # (D,) per internal time unit
    nu_total = nu_k.sum()

    # Real events.
    lam = model._event_intensities(ts_s)  # (B, L), raw
    log_lam = torch.log(lam.clamp(min=tiny))
    log_nu_obs = torch.log(nu_k[ts_s.event_types_idx_safe].clamp(min=tiny))  # (B, L)
    obs = F.softplus(log_nu_obs - log_lam).masked_fill(~scored, 0.0).sum(dim=1)  # (B,)

    # Noise events from a Poisson process.
    counts = torch.poisson((nu_total * width).detach())  # (B,)
    m_max = int(counts.max().item()) if counts.numel() else 0
    if m_max == 0:
        return obs
    B = width.shape[0]
    z = low.unsqueeze(1) + torch.rand(B, m_max, dtype=dt, device=width.device) * width.unsqueeze(1)  # (B, M)
    valid = torch.arange(m_max, device=width.device).unsqueeze(0) < counts.unsqueeze(1)  # (B, M)
    kind = torch.multinomial(nu_k / nu_total, B * m_max, replacement=True).view(B, m_max)  # (B, M)
    lam_z = model._intensity_scaled(z, ts_s).gather(2, kind.unsqueeze(-1)).squeeze(-1)  # (B, M)
    log_nu_z = torch.log(nu_k[kind].clamp(min=tiny))
    noise_term = F.softplus(torch.log(lam_z.clamp(min=tiny)) - log_nu_z).masked_fill(~valid, 0.0).sum(dim=1)
    return obs + noise_term


_WEIGHT_TIME_POWER = {"distance": 1, "natural": 2}  # time dimension of h


def _weight(kind: str, t, prev, T):
    """Weight ``h(t)`` and its derivative on the support ``[prev, T]`` of an event time (all ``(B, L)``)."""
    if kind == "distance":
        mid = 0.5 * (T + prev)
        return 0.5 * (T - prev) - (t - mid).abs(), -torch.sign(t - mid)
    if kind == "natural":
        return (t - prev) * (T - t), T + prev - 2.0 * t
    raise ValueError(f"Unknown weight {kind!r}; expected 'distance' or 'natural'.")


@register_objective("score_matching", check_batching=_check_score_matching_batching)
def score_matching_loss(model, ts, *, weight: str = "distance", mark_weight: float = 1.0):
    r"""Weighted autoregressive score matching (AWSM) of Cao et al. (2024), without the compensator.

    The conditional density of the next event time :math:`t_n` on its support :math:`[t_{n-1}, T]`
    is :math:`p(t) = \lambda(t)\, e^{-\Lambda(t)}` with :math:`\lambda` the total intensity given the
    history before :math:`t_n`. Its score is :math:`\psi(t) = \partial_t \log p(t) =
    \partial_t \log\lambda(t) - \lambda(t)`; the integral cancels. With the model score
    :math:`\psi_\theta` the implicit objective (Cao et al. 2024, Theorem 4.3, Eq. 17) is

    .. math::
        J(\theta) = \sum_n \Big[\tfrac12\,\psi_\theta(t_n)^2\, h_n(t_n)
        + \partial_t\psi_\theta(t_n)\, h_n(t_n) + \psi_\theta(t_n)\, \partial_t h_n(t_n)\Big],

    where :math:`\partial_t\psi_\theta = \partial_t^2\log\lambda - \partial_t\lambda`. Both derivatives
    are taken by autograd with respect to the query time (the history is held fixed), so the model
    intensity must be twice differentiable in time.

    The weight :math:`h_n` must vanish at both ends of the support. Plain (Hyvarinen) score
    matching and its autoregressive version drop the boundary terms
    :math:`p\,\psi_\theta |_{t_n=t_{n-1}}^{t_n=T}` of the integration by parts. A point process
    density does not vanish at the window ends (it is a truncated density on :math:`[t_{n-1}, T]`),
    so the dropped terms still depend on :math:`\theta` and the plain objective is biased. The weight
    removes them (Cao et al. 2024, Prop. 3.1 and 4.1, Eq. 15).

    ``weight="distance"`` is the near-optimal choice of their Theorem 5.5,
    :math:`h(t) = (T - t_{n-1})/2 - |t - (T + t_{n-1})/2|`, the distance of :math:`t` to the
    boundary; ``"natural"`` is :math:`h(t) = (t - t_{n-1})(T - t)`. The window end :math:`T` is the
    sequence's ``T_obs``, so every sequence needs one. For marked processes the types are fit by
    the cross-entropy :math:`-\log \lambda_{m_n}(t_n)/\lambda(t_n)` (Eq. 18) scaled by ``mark_weight``.
    The time score uses the total intensity of the predictable types. The time term is computed in
    native time units (the internal-unit value divided by ``time_scale ** (2 - p)``, where ``h`` has
    the dimension of time to the power ``p``: 1 for ``"distance"``, 2 for ``"natural"``), so
    ``mark_weight`` does not depend on the time scale. The natural weight makes the time term
    dimensionless.

    Requirements, each checked with a clear error: a fixed window end ``T_obs`` that lies after the
    last event of every sequence (Cao et al., Sec. 7; a window that ends at the last event, as after
    right truncation, makes the last event sit on the boundary and biases the estimate); no
    context or ignored types; an intensity without jumps or kinks in time (no piecewise constant or
    piecewise linear parts, which includes the spline baselines, kernels and heads). An event tied
    with its predecessor lies on the lower boundary of its support, so its time term is dropped
    (its type term is kept).

    Args:
        model: An :class:`~torchpp.tpp.base_tpp.IntensityBasedTPP`.
        ts: Batched sequences, native time units, ``(B, L)``.
        weight: ``"distance"`` or ``"natural"``.
        mark_weight: Weight of the type cross-entropy term (``alpha``).

    Returns:
        ``(B,)`` loss per sequence (time term in native time units, see above).
    """
    if not getattr(model, "_smooth_in_time", True):
        raise ValueError(
            f"objective='score_matching' needs an intensity that is twice differentiable in time; "
            f"{type(model).__name__} has a piecewise constant or piecewise linear part."
        )
    if not bool(model.predictable_mask.all()):
        raise ValueError(
            "objective='score_matching' does not support context or ignored event types: the event "
            "time density is censored by them and the identity of Cao et al. (2024) does not hold."
        )
    last = ts.last_event_time
    has_events = ts.event_mask.any(dim=1)
    if bool(((ts.T_obs <= last) & has_events).any()):
        raise ValueError(
            "objective='score_matching' needs a fixed, known window end T_obs. Some sequence ends at its "
            "last event (T_obs missing, or the window was truncated on the right), so the last event "
            "sits on the boundary where the weight's derivative does not vanish and the objective is biased."
        )
    with torch.enable_grad():
        return _score_matching(model, ts, weight, mark_weight)


def _score_matching(model, ts, weight, mark_weight):
    ts_s = model._scaled_ts(ts)
    T = model._to_internal(ts.T_obs, ts).to(ts_s.time_points.dtype).unsqueeze(1)  # (B, 1)
    scored = model._scored_mask(ts)  # (B, L)
    tp = ts_s.time_points
    prev = torch.cat([torch.zeros_like(tp[:, :1]), tp[:, :-1]], dim=1)
    t = torch.where(scored, tp, torch.zeros_like(tp)).detach().requires_grad_(True)  # (B, L)

    lam_all = model._intensity_scaled(t, ts_s)  # (B, L, D)
    pred = model.predictable_mask
    lam = lam_all[..., pred].sum(dim=-1)  # (B, L) total intensity
    tiny = torch.finfo(lam.dtype).tiny
    log_lam = torch.log(lam.clamp(min=tiny))

    def d_dt(y, create_graph=True):
        (g,) = torch.autograd.grad(y.sum(), t, create_graph=create_graph, allow_unused=True)
        return torch.zeros_like(t) if g is None else g

    psi = d_dt(log_lam) - lam  # (B, L)
    dpsi = d_dt(psi)  # (B, L)

    h, dh = _weight(weight, t.detach(), prev, T)
    # An event tied with its predecessor lies on the lower boundary of its support, where h' does not
    # vanish: its time term is dropped (its type term stays).
    tied = tp <= prev
    per_event = (0.5 * psi**2 * h + dpsi * h + psi * dh).masked_fill(~scored | tied, 0.0)
    # Native time units. psi ~ 1/s and h ~ s**p (p = 1 distance, 2 natural), so every term of the sum scales
    # as s**(p - 2) between internal and native units.
    loss = per_event.sum(dim=1) / float(model.time_scale) ** (2 - _WEIGHT_TIME_POWER[weight])  # (B,)

    if mark_weight and int(pred.sum()) > 1:
        lam_k = lam_all.gather(2, ts_s.event_types_idx_safe.unsqueeze(-1)).squeeze(-1)
        ce = -(torch.log(lam_k.clamp(min=tiny)) - log_lam)
        loss = loss + mark_weight * ce.masked_fill(~scored, 0.0).sum(dim=1)
    return loss

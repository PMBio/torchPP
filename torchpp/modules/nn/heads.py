# ScaledSoftplus, THPHead, SAHPHead and CTLSTMHead are adapted from EasyTPP
# (https://github.com/ant-research/EasyTemporalPointProcess), Copyright 2022 The EasyTPP Authors, Apache License 2.0;
# modified for TorchPP. See THIRD_PARTY_NOTICES.md.
"""Intensity heads for :class:`~torchpp.tpp.neural.NeuralTPP`.

An encoder maps the history after each event to a state ``h``. A head turns that state into
the intensity on the interval that follows, as a function of the time since the event
``tau = t - t_i``:

* ``forward(h)`` — the head's parameters for one interval, ``(..., n_in) -> (..., *param_shape)``.
* ``intensity(params, tau)`` — ``lambda_d(t)``, ``(..., *param_shape), (...) -> (..., D)``.
* ``integral(params, t_lo, t_hi)`` — the closed-form cumulative intensity of an interval
  that starts at its event, ``int_0^{t_hi - t_lo} lambda_d(tau) dtau`` per type, only when
  ``closed_form`` is ``True``; other heads are integrated numerically with
  :meth:`default_ci_config`.
* ``regularization(full_params)`` — an optional penalty on the parameters of all intervals.

Any head works with any :class:`~torchpp.modules.nn.encoder.SequenceEncoder` whose output
width equals the head's ``n_in``. ``intensity`` and ``integral`` must be finite at
``params = 0``: the column for "no event yet" holds zeros.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchpp.modules.time_encoding import sinusoidal_div_term, sinusoidal_features

from torchpp.modules.nn.encoder import ContTimeLSTMCell
from torchpp.utils.init_record import records_init
from torchpp.utils.math import LinearSpline, inverse_softplus, PiecewiseConstant, loglinear_cumulative_intensity

# Finite upper bound on the CT-LSTM head's intensity, so a pathological pre-activation cannot
# put inf into the log-likelihood. Far above healthy intensities.
_CTLSTM_INTENSITY_MAX = 1e30


class ScaledSoftplus(nn.Module):
    """Per-type softplus with a learnable scale: ``f_d(x) = log(1 + exp(beta_d x)) / beta_d``.

    ``beta_d = exp(log_beta_d)`` starts at 1 (plain softplus); above ``threshold`` the output
    is ``x`` to avoid overflow.
    """

    def __init__(self, num_marks: int, threshold: float = 20.0):
        super().__init__()
        self.threshold = threshold
        self.log_beta = nn.Parameter(torch.zeros(num_marks))  # (D,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(..., D)``."""
        # Lower bound keeps 1/beta finite if log_beta is driven towards -inf.
        beta = self.log_beta.clamp(min=-30.0).exp()
        beta_x = beta * x
        # The clamp only guards the gradient of the branch that `where` discards.
        return torch.where(
            beta_x <= self.threshold,
            torch.log1p(beta_x.clamp(max=self.threshold).exp()) / beta,
            x,
        )


class IntensityHead(nn.Module):
    """Base class of the intensity heads (see the module docstring for the contract)."""

    _tpp_recorded = True  # constructor arguments are recorded for checkpoints
    closed_form: bool = False
    # Whether zero parameters (the "no event yet" column of an encoder without an origin) give a
    # usable intensity. Heads whose parameters are the rates themselves give lambda = 0 there.
    zero_params_have_intensity: bool = True
    # False for intensities that are piecewise constant in time (``score_matching`` refuses them).
    smooth_in_time: bool = True
    # True when the parameters are the state right after the left event of an interval and
    # ``intensity(params, tau)`` evolves that state to the query (decay / flow heads).
    params_are_left_state: bool = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        records_init(cls)

    def __init__(self, n_in: int, num_event_types: int):
        super().__init__()
        self.n_in = n_in
        self.num_event_types = num_event_types

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def integral(self, params: torch.Tensor, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(f"{type(self).__name__} has no closed-form integral.")

    def default_ci_config(self):
        """Integration setting the model uses by default; ``None`` means closed form."""
        return None

    @property
    def has_regularization(self) -> bool:
        return False

    def regularization(self, full_params: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def _interval_trapezoid(n_points: int = 100, rule: str = "trapezoidal"):
    from torchpp.tpp.base_tpp import CIConfig  # deferred: torchpp.tpp imports this module

    return CIConfig("numerical", "interval", rule, n_points=n_points)


class PoissonHead(IntensityHead):
    """Constant rate per interval: ``lambda_d = softplus(W h)_d``."""

    closed_form = True
    zero_params_have_intensity = False

    def __init__(self, n_in: int, num_event_types: int):
        super().__init__(n_in, num_event_types)
        self.linear = nn.Linear(n_in, num_event_types)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.linear(h))  # (..., D)

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return params

    def integral(self, params: torch.Tensor, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        return params * (t_hi - t_lo)


class LogLinearHead(IntensityHead):
    """Log-linear rate: ``lambda_d(tau) = exp(a_d + b_d tau)`` with ``(a, b)`` from ``h``."""

    closed_form = True

    def __init__(self, n_in: int, num_event_types: int):
        super().__init__(n_in, num_event_types)
        self.linear_b = nn.Linear(n_in, num_event_types)
        self.linear_s = nn.Linear(n_in, num_event_types)
        # Start with a history-independent slope.
        nn.init.zeros_(self.linear_s.weight)
        nn.init.constant_(self.linear_s.bias, 0.3)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.linear_b(h), self.linear_s(h)], dim=-2)  # (..., 2, D)

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        b, s = params[..., 0, :], params[..., 1, :]
        return torch.exp(b + s * tau.unsqueeze(-1))

    def integral(self, params: torch.Tensor, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        b, s = params[..., 0, :], params[..., 1, :]
        return loglinear_cumulative_intensity(b, s, t_hi - t_lo)


class RMTPPHead(IntensityHead):
    """RMTPP intensity (Du et al., 2016): ``lambda_d(tau) = p(d | h) * exp(v . h + b + w tau)``.

    As in the paper, a ground intensity ``exp(v . h + b + w tau)`` gives the time of the next
    event and a softmax ``p(d | h)`` over ``V h + c`` its type; ``w`` is one learnable scalar.
    The cumulative intensity is closed form. A negative ``w`` makes the rate decay, so the next
    event may never occur.
    """

    closed_form = True

    def __init__(self, n_in: int, num_event_types: int, w_init: float = 0.1):
        super().__init__(n_in, num_event_types)
        self.ground = nn.Linear(n_in, 1)
        self.marks = nn.Linear(n_in, num_event_types)
        self.w = nn.Parameter(torch.tensor(float(w_init)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.ground(h), self.marks(h)], dim=-1)  # (..., 1 + D)

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        log_ground, logits = params[..., :1], params[..., 1:]
        ground = torch.exp(log_ground + self.w.to(params.dtype) * tau.unsqueeze(-1))  # (..., 1)
        return torch.softmax(logits, dim=-1) * ground  # (..., D)

    def integral(self, params: torch.Tensor, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        dt = t_hi - t_lo  # (..., D)
        log_ground = params[..., :1].expand_as(dt)
        ground = loglinear_cumulative_intensity(log_ground, self.w.to(params.dtype).expand_as(dt), dt)
        return torch.softmax(params[..., 1:], dim=-1) * ground


class FullyNNHead(IntensityHead):
    """Fully neural network cumulative intensity (Omi, Aoki & Shinomoto, 2019), marked variant.

    For each type ``d`` the state ``h`` sets the hidden pre-activations ``z_d = W h`` (``(D, H)``) of a
    monotone network in ``tau``::

        Phi_d(tau) = sum_k softplus(a_dk) tanh(z_dk + softplus(b_dk) tau) + softplus(c_d) tau.

    ``Phi_d`` is increasing in ``tau`` (positive weights on the ``tau`` path, monotone ``tanh``), the
    cumulative intensity of the interval is ``Phi_d(tau) - Phi_d(0)`` and the intensity is its
    derivative, ``sum_k softplus(a_dk) softplus(b_dk) (1 - tanh^2(.)) + softplus(c_d) > 0``. The linear
    term makes the cumulative intensity diverge, so the next event always occurs. The parameters of an
    interval are ``z`` with shape ``(D, H)``.
    """

    closed_form = True

    def __init__(self, n_in: int, num_event_types: int, n_hidden: int = 32):
        super().__init__(n_in, num_event_types)
        self.n_hidden = n_hidden
        D, H = num_event_types, n_hidden
        self.linear = nn.Linear(n_in, D * H)
        # Start with a moderate rate: sum_k softplus(a) softplus(b) ~ 1 and a small linear floor.
        self.a_raw = nn.Parameter(inverse_softplus(torch.full((D, H), 1.0 / H)))
        self.b_raw = nn.Parameter(inverse_softplus(torch.full((D, H), 1.0)))
        self.c_raw = nn.Parameter(inverse_softplus(torch.full((D,), 0.1)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = self.linear(h)
        return out.view(*out.shape[:-1], self.num_event_types, self.n_hidden)  # (..., D, H)

    def _phi(self, z: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """``Phi_d(tau)``: ``z`` ``(..., D, H)``, ``tau`` ``(..., D)`` -> ``(..., D)``."""
        a, b, c = (F.softplus(p.to(z.dtype)) for p in (self.a_raw, self.b_raw, self.c_raw))
        return (a * torch.tanh(z + b * tau.unsqueeze(-1))).sum(-1) + c * tau

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        a, b, c = (F.softplus(p.to(params.dtype)) for p in (self.a_raw, self.b_raw, self.c_raw))
        u = torch.tanh(params + b * tau.unsqueeze(-1).unsqueeze(-1))  # (..., D, H)
        return (a * b * (1.0 - u * u)).sum(-1) + c  # d Phi / d tau, (..., D)

    def integral(self, params: torch.Tensor, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        # tanh(z + d) - tanh(z) = tanh(d) (1 - tanh(z) tanh(z + d)): no cancellation at small tau.
        a, b, c = (F.softplus(p.to(params.dtype)) for p in (self.a_raw, self.b_raw, self.c_raw))
        dt = t_hi - t_lo
        bd = b * dt.unsqueeze(-1)  # (..., D, H)
        return (a * torch.tanh(bd) * (1.0 - torch.tanh(params) * torch.tanh(params + bd))).sum(-1) + c * dt


class SharedSlopeHead(IntensityHead):
    """Per-type log-linear rates with one shared slope: ``lambda_d(tau) = exp(v_d . h + b_d + w tau)``.

    A variant of :class:`RMTPPHead` in which the history sets one log-rate per type instead of
    a ground rate and a type softmax. The cumulative intensity is closed form.
    """

    closed_form = True

    def __init__(self, n_in: int, num_event_types: int, w_init: float = 0.1):
        super().__init__(n_in, num_event_types)
        self.linear = nn.Linear(n_in, num_event_types)
        self.w = nn.Parameter(torch.tensor(float(w_init)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h)  # (..., D) log-rates at tau = 0

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return torch.exp(params + self.w.to(params.dtype) * tau.unsqueeze(-1))

    def integral(self, params: torch.Tensor, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        return loglinear_cumulative_intensity(params, self.w.to(params.dtype).expand_as(params), t_hi - t_lo)


class _KnotHead(IntensityHead):
    """Shared parts of the spline and piecewise-constant heads: ``K`` heights per type."""

    closed_form = True
    zero_params_have_intensity = False
    _interp = LinearSpline

    def __init__(
        self,
        n_in: int,
        num_event_types: int,
        num_bins: int = 5,
        knot_gaps: Optional[torch.Tensor] = None,
        t_max: float = 1.0,
    ):
        super().__init__(n_in, num_event_types)
        self.num_bins = num_bins
        self.linear = nn.Linear(n_in, num_event_types * num_bins)
        if knot_gaps is None:
            knot_gaps = torch.full((num_bins - 1,), t_max / (num_bins - 1))
        self.register_buffer("knot_locs", torch.cat([torch.zeros(1), knot_gaps.float().cumsum(0)]))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = self.linear(h)
        return torch.exp(out.view(*out.shape[:-1], self.num_event_types, self.num_bins))  # (..., D, K)

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        K = params.shape[-1]
        dt = tau.unsqueeze(-1).expand(*tau.shape, self.num_event_types)  # (..., D)
        flat = self._interp.interpolate_flat(self.knot_locs, params.reshape(-1, K), dt.reshape(-1))
        return flat.view(*dt.shape)

    def integral(self, params: torch.Tensor, t_lo: torch.Tensor, t_hi: torch.Tensor) -> torch.Tensor:
        K = params.shape[-1]
        dt = t_hi - t_lo  # (..., D)
        flat = self._interp.integrate_flat(self.knot_locs, params.reshape(dt.numel(), K), dt.reshape(dt.numel()))
        return flat.view(*dt.shape)


class SplineHead(_KnotHead):
    """Linear spline in ``tau`` through ``K`` knots ``0 = x_1 < … < x_K``, constant after ``x_K``.

    ``smoothness_reg`` weights a penalty on second differences of the heights (P-spline style;
    independent of the knot spacing).
    """

    smooth_in_time = False

    def __init__(
        self,
        n_in: int,
        num_event_types: int,
        num_bins: int = 5,
        knot_gaps: Optional[torch.Tensor] = None,
        t_max: float = 1.0,
        smoothness_reg: float = 0.0,
    ):
        super().__init__(n_in, num_event_types, num_bins=num_bins, knot_gaps=knot_gaps, t_max=t_max)
        self.smoothness_reg = float(smoothness_reg)

    @property
    def has_regularization(self) -> bool:
        return self.smoothness_reg > 0.0

    def regularization(self, full_params: torch.Tensor) -> torch.Tensor:
        h_dd = full_params[..., 2:] - 2.0 * full_params[..., 1:-1] + full_params[..., :-2]
        return self.smoothness_reg * (h_dd**2).mean()


class PiecewiseConstantHead(_KnotHead):
    """Step function in ``tau``: height ``h_k`` on ``[x_k, x_{k+1})``."""

    _interp = PiecewiseConstant
    smooth_in_time = False


class THPHead(IntensityHead):
    """Transformer Hawkes Process head (Zuo et al., 2020).

    ``lambda_d(tau) = softplus_beta(w_d tau + (W h)_d + b_d)`` with per-type ``w`` and ``b``.
    No closed form; integrated per interval with the trapezoidal rule.
    """

    def __init__(self, n_in: int, num_event_types: int):
        super().__init__(n_in, num_event_types)
        self.layer_intensity_hidden = nn.Linear(n_in, num_event_types)
        self.factor_intensity_base = nn.Parameter(torch.empty(1, num_event_types))
        self.factor_intensity_decay = nn.Parameter(torch.empty(1, num_event_types))
        nn.init.xavier_normal_(self.factor_intensity_base)
        nn.init.xavier_normal_(self.factor_intensity_decay)
        self.softplus = ScaledSoftplus(num_event_types)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.layer_intensity_hidden(h)  # (..., D)

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return self.softplus(self.factor_intensity_decay * tau.unsqueeze(-1) + params + self.factor_intensity_base)

    def default_ci_config(self):
        return _interval_trapezoid()


class SAHPHead(IntensityHead):
    """Self-Attentive Hawkes Process head (Zhang et al., 2020).

    ``lambda_d(tau) = softplus_beta(mu_d + (eta_d - mu_d) exp(-gamma_d tau))`` with
    ``mu, eta = GELU(W h)`` and ``gamma = softplus(W h)``.
    """

    def __init__(self, n_in: int, num_event_types: int):
        super().__init__(n_in, num_event_types)
        D = num_event_types
        self.mu_head = nn.Sequential(nn.Linear(n_in, D, bias=False), nn.GELU())
        self.eta_head = nn.Sequential(nn.Linear(n_in, D, bias=False), nn.GELU())
        self.gamma_head = nn.Sequential(nn.Linear(n_in, D, bias=False), nn.Softplus())
        self.softplus = ScaledSoftplus(D)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.mu_head(h), self.eta_head(h), self.gamma_head(h)], dim=-2)  # (..., 3, D)

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        mu, eta, gamma = params[..., 0, :], params[..., 1, :], params[..., 2, :]
        return self.softplus(mu + (eta - mu) * torch.exp(-gamma * tau.unsqueeze(-1)))

    def default_ci_config(self):
        return _interval_trapezoid()


class MLPHead(IntensityHead):
    """``lambda(tau) = softplus_beta(MLP([h ; sin_enc(tau)]))``.

    The parameters are the encoder state itself; only the MLP runs per query. Integrated with
    randomised trapezoid nodes, so the MLP cannot hide intensity spikes between fixed nodes.
    """

    def __init__(
        self,
        n_in: int,
        num_event_types: int,
        n_hidden: int = 128,
        n_layers: int = 2,
        time_emb_dim: Optional[int] = None,
    ):
        super().__init__(n_in, num_event_types)
        time_emb_dim = n_in if time_emb_dim is None else time_emb_dim
        if time_emb_dim % 2 != 0:
            raise ValueError(f"time_emb_dim must be even, got {time_emb_dim}.")
        self.time_emb_dim = time_emb_dim
        self.register_buffer("div_term", sinusoidal_div_term(time_emb_dim))
        layers: list[nn.Module] = []
        for i in range(n_layers):
            layers += [nn.Linear(n_in + time_emb_dim if i == 0 else n_hidden, n_hidden), nn.GELU()]
        layers.append(nn.Linear(n_hidden, num_event_types))
        self.mlp = nn.Sequential(*layers)
        self.softplus = ScaledSoftplus(num_event_types)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h

    def time_encode(self, tau: torch.Tensor) -> torch.Tensor:
        """Sinusoidal encoding ``(...) -> (..., time_emb_dim)``."""
        return sinusoidal_features(tau.unsqueeze(-1), self.div_term, dtype=tau.dtype)

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        x = torch.cat([params, self.time_encode(tau.to(params.dtype))], dim=-1)
        return self.softplus(self.mlp(x))

    def default_ci_config(self):
        return _interval_trapezoid(rule="mc_trapezoidal")


class CTLSTMHead(IntensityHead):
    """Neural Hawkes Process head: decay the continuous-time LSTM state, then project.

    The parameters are the right-limit state ``(c, c_bar, delta, o)`` after each event
    (width ``4 H``); ``lambda(tau) = softplus_beta(W h(tau))`` with ``h(tau)`` the decayed state.
    """

    params_are_left_state = True

    def __init__(self, hidden_dim: int, num_event_types: int):
        super().__init__(4 * hidden_dim, num_event_types)
        self.hidden_dim = hidden_dim
        self.linear = nn.Linear(hidden_dim, num_event_types)
        self.softplus = ScaledSoftplus(num_event_types)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        c, c_bar, delta, o = torch.chunk(params, 4, dim=-1)
        _, h = ContTimeLSTMCell.decay(c, c_bar, delta, o, tau.unsqueeze(-1))
        h = h.to(self.linear.weight.dtype)
        return self.softplus(self.linear(h)).clamp(max=_CTLSTM_INTENSITY_MAX)

    def default_ci_config(self):
        return _interval_trapezoid()


class _EncoderBoundHead:
    """Mixin of heads that evaluate through their encoder (a flow or a state evolution).

    The encoder is kept outside ``_modules``, so its weights appear once in a state dict.
    """

    def bind(self, encoder):
        """Attach the encoder that defines the evolution; returns ``self``."""
        self.__dict__["_encoder"] = encoder
        return self


class ODEHead(_EncoderBoundHead, IntensityHead):
    """Neural-ODE head: flow the post-event state to the query time, then read out the rates.

    The parameters are the right-limit state ``h`` after each event (width ``hidden_dim``);
    ``lambda(tau) = softplus_beta(readout(evolve(h, tau)))``. The flow is the encoder's
    :meth:`~torchpp.modules.nn.encoder.ODEEncoder.evolve`, so the head must be bound to its
    encoder with :meth:`bind` before use. The reference is not a submodule: the encoder's weights
    appear once in a state dict.

    Args:
        hidden_dim: State width.
        num_event_types: Number of event types.
        readout: ``"linear"`` or ``"mlp"`` (one hidden layer with GELU).
        readout_hidden: Hidden width of the ``"mlp"`` readout.
    """

    params_are_left_state = True

    def __init__(self, hidden_dim: int, num_event_types: int, readout: str = "linear", readout_hidden: int = 64):
        super().__init__(hidden_dim, num_event_types)
        if readout == "linear":
            self.readout = nn.Linear(hidden_dim, num_event_types)
        elif readout == "mlp":
            self.readout = nn.Sequential(
                nn.Linear(hidden_dim, readout_hidden), nn.GELU(), nn.Linear(readout_hidden, num_event_types)
            )
        else:
            raise ValueError(f"readout must be 'linear' or 'mlp', got '{readout}'.")
        self.softplus = ScaledSoftplus(num_event_types)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h

    def intensity(self, params: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        encoder = self.__dict__.get("_encoder")
        if encoder is None:
            raise RuntimeError("ODEHead is not bound to an encoder; call bind(encoder) first.")
        h = encoder.evolve(params, tau)
        w = next(self.readout.parameters())
        return self.softplus(self.readout(h.to(w.dtype))).clamp(max=_CTLSTM_INTENSITY_MAX)

    def default_ci_config(self):
        # Every quadrature point integrates the ODE, so the default is coarser than for other heads.
        return _interval_trapezoid(n_points=20)

"""Monotone rational-quadratic spline quantile function with an exponential tail.

Parametrisation of Ben Taieb, *Learning Quantile Functions for Temporal Point Processes with
Recurrent Neural Splines* (AISTATS 2022): the quantile function ``Q(alpha)`` of the inter-event
time ``tau`` is a monotone rational-quadratic spline (Gregory & Delbourgo 1982; Durkan et al.
2019) on ``alpha in [0, x_K]`` through the knots ``(x_k, y_k)`` with positive knot derivatives
``delta_k = dQ/dalpha``. Beyond the last knot the quantile function continues with the exponential
tail that matches value and derivative at ``(x_K, y_K)``::

    Q(alpha) = y_K - delta_K (1 - x_K) log((1 - alpha) / (1 - x_K)),   alpha in [x_K, 1)

so the CDF reaches 1 as ``tau -> inf``. The CDF is the inverse of ``Q`` (closed form per bin) and
the density is ``1 / Q'(F(tau))``.

All times are in the units of the knots ``y`` (the model's internal, scaled time).

Two choices go beyond the paper's ``3K + 1`` free values (``K`` widths, ``K`` heights, ``K + 1``
derivatives), which leave ``y_K`` unspecified: ``y_K = exp(log y_K)`` is a learned output
(:func:`rq_spline_params`, clamped), and the knot derivatives are ``y_K / x_K`` times a softplus,
i.e. relative to the mean slope, instead of a softplus in absolute units. Both keep the
parametrisation equivariant under a rescaling of time.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

_EPS = 1e-12
# softplus(x + _SOFTPLUS_UNIT_SHIFT) = 1 at x = 0, so zero logits give unit relative derivatives.
_SOFTPLUS_UNIT_SHIFT = float(np.log(np.expm1(1.0)))


def rq_spline_params(
    raw: torch.Tensor,
    num_bins: int,
    *,
    tail_start: float = 0.95,
    min_bin_size: float = 1e-3,
    min_derivative: float = 1e-3,
    log_scale_range: Tuple[float, float] = (-12.0, 12.0),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map unconstrained parameters to spline knots and knot derivatives.

    Args:
        raw: ``(..., 3 * num_bins + 2)`` unconstrained values laid out as ``[width logits (K),
            height logits (K), derivative logits (K + 1), log y_K (1)]``.
        num_bins: Number of spline bins ``K``.
        tail_start: ``x_K``, the probability level where the spline hands over to the exponential
            tail, in ``(0, 1)``.
        min_bin_size: Minimum share of each bin in the x and y extents.
        min_derivative: Minimum knot derivative relative to the mean slope ``y_K / x_K``.
        log_scale_range: Clamp for ``log y_K``.

    Returns:
        ``(x, y, delta)``: the ``(..., K + 1)`` knot coordinates in probability (``x``) and time
        (``y``, in the units of ``exp(log y_K)``) and the strictly positive derivatives
        ``delta = dQ/dalpha`` at the knots. ``x_0 = y_0 = 0``, ``x_K = tail_start``.
    """
    K = int(num_bins)
    if raw.shape[-1] != 3 * K + 2:
        raise ValueError(f"expected last dim {3 * K + 2}, got {raw.shape[-1]}")
    if not 0.0 < tail_start < 1.0:
        raise ValueError("tail_start must lie in (0, 1)")
    if min_bin_size * K >= 1.0:
        raise ValueError("min_bin_size * num_bins must be below 1")

    def knots(logits: torch.Tensor) -> torch.Tensor:
        frac = min_bin_size + (1.0 - min_bin_size * K) * torch.softmax(logits, dim=-1)
        cum = torch.cumsum(frac, dim=-1)
        cum = cum / cum[..., -1:]  # exact 1 at the last knot
        return F.pad(cum, (1, 0))  # (..., K + 1), starts at 0

    x = knots(raw[..., :K]) * tail_start
    y_unit = knots(raw[..., K : 2 * K])
    log_ys = raw[..., 3 * K + 1].clamp(*log_scale_range)
    y_scale = log_ys.exp().unsqueeze(-1)
    y = y_unit * y_scale
    mean_slope = y_scale / tail_start
    delta = mean_slope * (min_derivative + F.softplus(raw[..., 2 * K : 3 * K + 1] + _SOFTPLUS_UNIT_SHIFT))
    return x, y, delta


def _rq(xi: torch.Tensor, y0, dy, s, d0, d1) -> torch.Tensor:
    """Rational-quadratic ``r(xi)`` on one bin (Durkan et al. 2019, eq. 4), ``xi in [0, 1]``."""
    num = dy * (s * xi**2 + d0 * xi * (1 - xi))
    den = s + (d1 + d0 - 2 * s) * xi * (1 - xi)
    return y0 + num / den


class RQSplineQuantileDistribution:
    """Distribution on ``tau > 0`` defined by a spline quantile function with an exponential tail.

    Args:
        x: ``(..., K + 1)`` increasing probability knots, ``x_0 = 0``, ``x_K < 1``.
        y: ``(..., K + 1)`` increasing time knots, ``y_0 = 0``.
        delta: ``(..., K + 1)`` positive derivatives ``dQ/dalpha`` at the knots.

    Methods take ``tau`` / ``alpha`` with the batch shape ``x.shape[:-1]`` (or broadcastable to
    it) and return the same shape. ``tau`` is in the units of ``y``.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, delta: torch.Tensor):
        self.x, self.y, self.delta = x, y, delta
        self.K = x.shape[-1] - 1
        self.dx = x[..., 1:] - x[..., :-1]
        self.dy = y[..., 1:] - y[..., :-1]
        self.s = self.dy / self.dx
        self.x_K = x[..., -1]
        self.y_K = y[..., -1]
        self.tail_scale = delta[..., -1] * (1.0 - self.x_K)  # 1 / lambda of the exponential tail

    # -- helpers -------------------------------------------------------------

    def _bin(self, v: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
        """Bin index in ``[0, K - 1]`` of ``v`` for the knot vector ``knots``; ``v`` broadcast to the batch."""
        idx = (v.unsqueeze(-1) >= knots[..., 1:-1]).sum(dim=-1)
        return idx.clamp(0, self.K - 1)

    def _take(self, k: torch.Tensor):
        """Per-bin constants for bin index ``k`` (batch shape)."""
        ki = k.unsqueeze(-1)
        g = lambda a, off=0: a.expand(*k.shape, a.shape[-1]).gather(-1, ki + off).squeeze(-1)  # noqa: E731
        return dict(
            x0=g(self.x), dx=g(self.dx), y0=g(self.y), dy=g(self.dy), s=g(self.s), d0=g(self.delta), d1=g(self.delta, 1)
        )

    # -- quantile function -----------------------------------------------------

    def quantile(self, alpha: torch.Tensor) -> torch.Tensor:
        """``Q(alpha)`` for ``alpha in [0, 1)``."""
        a_sp = torch.minimum(alpha, self.x_K)
        c = self._take(self._bin(a_sp, self.x))
        xi = ((a_sp - c["x0"]) / c["dx"]).clamp(0.0, 1.0)
        spline = _rq(xi, c["y0"], c["dy"], c["s"], c["d0"], c["d1"])
        a_tail = torch.maximum(alpha, self.x_K)
        tail = self.y_K - self.tail_scale * (torch.log1p(-a_tail) - torch.log1p(-self.x_K))
        return torch.where(alpha <= self.x_K, spline, tail)

    def quantile_from_log_survival(self, log_s: torch.Tensor) -> torch.Tensor:
        """``Q`` at the survival level ``exp(log_s)`` (``log_s <= 0``), exact when the survival underflows.

        In the tail ``tau = y_K + tail_scale (log(1 - x_K) - log_s)``, so a level far below
        ``1 - alpha`` machine precision still maps to its own time.
        """
        log_tail = torch.log1p(-self.x_K)
        in_tail = log_s < log_tail
        alpha = (-torch.expm1(log_s)).clamp(min=0.0)
        spline = self.quantile(torch.minimum(alpha, self.x_K))
        tail = self.y_K + self.tail_scale * (log_tail - log_s)
        return torch.where(in_tail, tail, spline)

    # -- CDF / density ----------------------------------------------------------

    def _cdf_parts(self, tau: torch.Tensor):
        """Return ``(alpha, log dQ/dalpha at alpha, in_tail)`` for ``tau`` (``tau <= 0`` maps to alpha = 0)."""
        in_tail = tau > self.y_K
        # Tail observations evaluate the spline at a mid-bin point of the last bin instead of y_K, where
        # the discriminant cancels to zero in low precision and sqrt'(0) would poison the gradient.
        t_sp = torch.minimum(tau, self.y_K).clamp(min=0.0)
        t_sp = torch.where(in_tail, 0.5 * (self.y[..., -2] + self.y_K), t_sp)
        c = self._take(self._bin(t_sp, self.y))
        z = t_sp - c["y0"]
        w = c["d1"] + c["d0"] - 2 * c["s"]
        a = c["dy"] * (c["s"] - c["d0"]) + z * w
        b = c["dy"] * c["d0"] - z * w
        cc = -c["s"] * z
        # Below eps * b^2 the discriminant is rounding noise; the floor keeps sqrt differentiable.
        disc = torch.maximum(b * b - 4 * a * cc, torch.finfo(b.dtype).eps * b * b)
        # xi = 2c / (-b - sqrt(disc)) in the form that avoids cancellation (Durkan et al., eq. 29).
        xi = (2 * cc / (-b - torch.sqrt(disc))).clamp(0.0, 1.0)
        # a + b = dy * s > 0, so a < 0 implies b > 0, and for a >= 0 the root is at least |b|: the
        # denominator is strictly negative for z > 0.
        xi = torch.where(z <= 0, torch.zeros_like(xi), xi)
        alpha_sp = c["x0"] + c["dx"] * xi
        om = xi * (1 - xi)
        den = c["s"] + w * om
        dq = c["s"] ** 2 * (c["d1"] * xi**2 + 2 * c["s"] * om + c["d0"] * (1 - xi) ** 2) / den**2
        alpha_tail = 1.0 - (1.0 - self.x_K) * torch.exp(-(tau - self.y_K).clamp(min=0.0) / self.tail_scale)
        alpha = torch.where(in_tail, alpha_tail, alpha_sp)
        # Exact in the tail: dQ/dalpha = tail_scale / (1 - alpha) with 1 - alpha = (1 - x_K) exp(-m).
        m = (tau - self.y_K).clamp(min=0.0) / self.tail_scale
        log_dq_tail = torch.log(self.tail_scale) - torch.log1p(-self.x_K) + m
        log_dq = torch.where(in_tail, log_dq_tail, torch.log(dq.clamp(min=_EPS)))
        return alpha, log_dq, in_tail

    def cdf(self, tau: torch.Tensor) -> torch.Tensor:
        """``F(tau) = Q^{-1}(tau)``."""
        return self._cdf_parts(tau)[0]

    def log_prob(self, tau: torch.Tensor) -> torch.Tensor:
        """``log f(tau) = -log Q'(F(tau))``."""
        return -self._cdf_parts(tau)[1]

    def log_survival_function(self, tau: torch.Tensor) -> torch.Tensor:
        """``log S(tau) = log(1 - F(tau))``, exact in the tail."""
        alpha, _, in_tail = self._cdf_parts(tau)
        tail = torch.log1p(-self.x_K) - (tau - self.y_K).clamp(min=0.0) / self.tail_scale
        return torch.where(in_tail, tail, torch.log1p(-alpha.clamp(max=1.0 - _EPS)))

    def log_cdf(self, tau: torch.Tensor) -> torch.Tensor:
        """``log F(tau)``."""
        return torch.log(self.cdf(tau).clamp(min=_EPS))

    # -- moments ----------------------------------------------------------------

    def partial_mean(self, alpha0: torch.Tensor, *, order: int = 8) -> torch.Tensor:
        """``int_{alpha0}^{1} Q(alpha) d alpha`` = ``E[tau * 1(F(tau) > alpha0)]``.

        Gauss-Legendre of ``order`` nodes per spline bin (the integrand is smooth within a bin) plus
        the closed-form tail integral. ``alpha0`` has the batch shape; ``alpha0 = 0`` gives ``E[tau]``.
        """
        z, w = np.polynomial.legendre.leggauss(order)
        z = torch.as_tensor(z, dtype=self.x.dtype, device=self.x.device)
        w = torch.as_tensor(w, dtype=self.x.dtype, device=self.x.device)
        a0 = alpha0.unsqueeze(-1)  # (..., 1)
        lo = torch.maximum(self.x[..., :-1], a0)
        lo = torch.minimum(lo, self.x[..., 1:])  # (..., K)
        hi = self.x[..., 1:]
        half = 0.5 * (hi - lo)
        nodes = (0.5 * (hi + lo)).unsqueeze(-1) + half.unsqueeze(-1) * z  # (..., K, n)
        xi = (nodes - self.x[..., :-1].unsqueeze(-1)) / self.dx.unsqueeze(-1)
        q = _rq(
            xi,
            self.y[..., :-1].unsqueeze(-1),
            self.dy.unsqueeze(-1),
            self.s.unsqueeze(-1),
            self.delta[..., :-1].unsqueeze(-1),
            self.delta[..., 1:].unsqueeze(-1),
        )
        spline = (half * (q * w).sum(dim=-1)).sum(dim=-1)
        c = (1.0 - self.x_K)
        u0 = ((1.0 - torch.maximum(alpha0, self.x_K)) / c).clamp(min=0.0, max=1.0)
        u0s = u0.clamp(min=_EPS)
        xlogx = torch.where(u0 > 0, u0 * torch.log(u0s), torch.zeros_like(u0))
        tail = c * (self.y_K * u0 - self.tail_scale * (xlogx - u0))
        return spline + tail

    def mean(self) -> torch.Tensor:
        """``E[tau]``."""
        return self.partial_mean(torch.zeros_like(self.x_K))

    # -- CRPS -------------------------------------------------------------------

    def alpha_moment(self, *, order: int = 8) -> torch.Tensor:
        """``int_0^1 alpha Q(alpha) d alpha``, in closed form for the tail and by Gauss-Legendre per bin."""
        z, w = np.polynomial.legendre.leggauss(order)
        z = torch.as_tensor(z, dtype=self.x.dtype, device=self.x.device)
        w = torch.as_tensor(w, dtype=self.x.dtype, device=self.x.device)
        lo, hi = self.x[..., :-1], self.x[..., 1:]
        half = 0.5 * (hi - lo)
        nodes = (0.5 * (hi + lo)).unsqueeze(-1) + half.unsqueeze(-1) * z  # (..., K, n)
        xi = (nodes - lo.unsqueeze(-1)) / self.dx.unsqueeze(-1)
        q = _rq(
            xi,
            self.y[..., :-1].unsqueeze(-1),
            self.dy.unsqueeze(-1),
            self.s.unsqueeze(-1),
            self.delta[..., :-1].unsqueeze(-1),
            self.delta[..., 1:].unsqueeze(-1),
        )
        spline = (half * (nodes * q * w).sum(dim=-1)).sum(dim=-1)
        c = 1.0 - self.x_K
        tail = c * (self.y_K * (1.0 - 0.5 * c) + self.tail_scale * (1.0 - 0.25 * c))
        return spline + tail

    def crps(self, tau: torch.Tensor) -> torch.Tensor:
        """Continuous ranked probability score ``int_0^inf (F(t) - 1{t >= tau})^2 dt`` of ``tau``.

        Equals ``int_0^1 2 (1{tau <= Q(alpha)} - alpha)(Q(alpha) - tau) d alpha`` (Gneiting and
        Raftery 2007; Ben Taieb 2022, eq. 17-18) and is evaluated as
        ``2 [tau (F(tau) - 1/2) - int_0^1 alpha Q + int_{F(tau)}^1 Q]``, with the integrals of
        :meth:`alpha_moment` and :meth:`partial_mean`. In the units of ``tau``.
        """
        alpha = self.cdf(tau)
        return 2.0 * (tau * (alpha - 0.5) - self.alpha_moment() + self.partial_mean(alpha))

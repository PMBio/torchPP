"""Laplace approximation of the parameter posterior of a fitted parametric model.

The posterior over the model's raw (unconstrained) ``nn.Parameter`` entries is approximated by
a Gaussian centred at the fitted values, with covariance equal to the inverse Hessian of the
summed negative log-likelihood of the dataset (plus an optional isotropic Gaussian prior
precision). Constrained quantities (rates, branching ratios, intensities) get standard errors by
the delta method through the model's own transform, and any function of the model can be
evaluated under posterior draws to obtain bands.

Conventions: the objective is the *sum* of ``-model.likelihood`` over all sequences in native time
units, not the per-event mean the trainer minimises. Computation runs on a float64 copy of the
model; the model passed in is not modified. The model must sit at (a stationary point of) the
maximum likelihood; the approximation is only meaningful there.
"""
from __future__ import annotations

import contextlib
import copy
import math
import warnings
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
from torch.func import functional_call, grad, jacrev

from torchpp.utils.event_data import BatchedMVEventData, MVEventData

__all__ = ["LaplacePosterior", "laplace_posterior"]


class _Bound(nn.Module):
    """Calls ``fn(model, *args)`` as ``forward`` so ``functional_call`` can swap the parameters."""

    def __init__(self, model: nn.Module, fn: Callable):
        super().__init__()
        self.model = model
        self.fn = fn

    def forward(self, *args):
        return self.fn(self.model, *args)


def _nll(model, batch):
    return -model.likelihood(batch).sum()


class LaplacePosterior:
    """Gaussian posterior over the unconstrained parameters of a model; build with :func:`laplace_posterior`.

    Attributes:
        model: The float64 copy the posterior is defined on (parameters hold the mean).
        names: Names of the parameter tensors, in flattening order.
        mean: ``(P,)`` flattened unconstrained parameters.
        hessian: ``(P, P)`` Hessian of the summed negative log-likelihood (plus prior precision).
        covariance: ``(P, P)`` inverse of :attr:`hessian` (float64).
        min_eigenvalue: Smallest eigenvalue of :attr:`hessian`.
        num_events: Number of events in the dataset.
        prior_precision: Precision of the isotropic zero-mean Gaussian prior (``0``: flat).
        gradient: ``(P,)`` gradient of the summed negative log-likelihood (plus prior) at the mean.
        newton_decrement: ``g^T H^{-1} g`` at the mean with ``g`` the gradient of the summed negative
            log-likelihood alone (without the prior term, which does not vanish at the maximum-likelihood
            centre) and ``H`` as :attr:`hessian`; near ``0`` when the model is at the maximum.
    """

    def __init__(
        self, model, names, shapes, mean, hessian_matrix, covariance, min_eigenvalue, batches, num_events,
        prior_precision=0.0, gradient=None, newton_decrement=0.0,
    ):
        self.model = model
        self.names: List[str] = names
        self._shapes: List[torch.Size] = shapes
        self.mean = mean
        self.hessian = hessian_matrix
        self.covariance = covariance
        self.min_eigenvalue = min_eigenvalue
        self._batches = batches
        self.num_events = num_events
        self.prior_precision = prior_precision
        self.gradient = gradient
        self.newton_decrement = newton_decrement

    @property
    def num_parameters(self) -> int:
        return self.mean.numel()

    # -- parameter vector <-> model -------------------------------------------------------------

    def _unflatten(self, theta: torch.Tensor) -> Dict[str, torch.Tensor]:
        return _unflatten(theta, self.names, self._shapes)

    @contextlib.contextmanager
    def using(self, theta: torch.Tensor) -> Iterator[nn.Module]:
        """Context in which :attr:`model` carries the unconstrained parameter vector ``theta`` ``(P,)``.

        The mean is restored on exit.
        """
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, value in self._unflatten(theta.to(self.mean)).items():
                params[name].copy_(value)
        try:
            yield self.model
        finally:
            with torch.no_grad():
                for name, value in self._unflatten(self.mean).items():
                    params[name].copy_(value)

    # -- sampling ---------------------------------------------------------------------------------

    def sample(self, n: int, *, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """``n`` draws ``(n, P)`` of the unconstrained parameter vector from ``N(mean, covariance)``."""
        L = torch.linalg.cholesky(self.covariance)
        z = torch.randn(n, self.num_parameters, dtype=self.mean.dtype, generator=generator, device=self.mean.device)
        return self.mean + z @ L.T

    def sample_models(self, n: int, *, generator: Optional[torch.Generator] = None) -> Iterator[nn.Module]:
        """Yield :attr:`model` ``n`` times, each time carrying one posterior draw (mean restored afterwards).

        The yielded object is the same module every time; read what you need before advancing.
        """
        for theta in self.sample(n, generator=generator):
            with self.using(theta) as m:
                yield m

    def evaluate(
        self, fn: Callable[[nn.Module], torch.Tensor], n: int = 200, *, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Stack ``fn(model)`` over ``n`` posterior draws: ``(n, *fn_shape)``.

        ``fn`` maps the model to a tensor in native units, e.g. ``lambda m: m.branching_matrix()`` or
        ``lambda m: m.kernel_values(lags)``. Take quantiles over dim 0 for bands.
        """
        outs = []
        for m in self.sample_models(n, generator=generator):
            with torch.no_grad():
                outs.append(torch.as_tensor(fn(m)).detach().clone())
        return torch.stack(outs)

    # -- delta method ----------------------------------------------------------------------------

    def jacobian(self, fn: Callable[[nn.Module], torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Value ``(Q,)`` and Jacobian ``(Q, P)`` of the flattened ``fn(model)`` at the mean.

        ``fn`` must be differentiable in the model's parameters (e.g. ``kernel.transform_params()[0]``,
        ``model.branching_matrix()``, ``model.baseline_values(t)``).
        """
        bound = _Bound(self.model, lambda m: torch.as_tensor(fn(m)).reshape(-1))

        def f(theta):
            return functional_call(bound, {"model." + k: v for k, v in self._unflatten(theta).items()}, ())

        theta = self.mean.detach()
        return f(theta).detach(), jacrev(f)(theta)

    def delta_method(self, fn: Callable[[nn.Module], torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Delta-method value and covariance of ``fn(model)``: ``(Q,)`` and ``(Q, Q)``, ``Q = fn(model).numel()``.

        ``Cov = J covariance J^T`` with ``J`` the Jacobian at the mean. Reshape ``diag(Cov).sqrt()``
        to the shape of ``fn(model)`` for standard errors.
        """
        value, J = self.jacobian(fn)
        return value, J @ self.covariance @ J.T

    def std_errors(self, fn: Callable[[nn.Module], torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Value and delta-method standard error of ``fn(model)``, both in the shape of ``fn(model)``."""
        value, cov = self.delta_method(fn)
        shape = torch.as_tensor(fn(self.model)).shape
        return value.reshape(shape), cov.diagonal().clamp_min(0).sqrt().reshape(shape)

    def parameter_std_errors(self) -> Dict[str, torch.Tensor]:
        """Posterior standard deviation of each unconstrained parameter tensor, keyed by name."""
        return self._unflatten(self.covariance.diagonal().clamp_min(0).sqrt())

    def log_posterior_evidence(self, *, allow_improper: bool = False) -> torch.Tensor:
        """Laplace log marginal likelihood ``log p(D)`` for the Gaussian prior ``N(0, 1/prior_precision I)``.

        ``-nll(mean) + log p(mean) + (P/2) log 2 pi - (1/2) log det H`` with ``H`` the Hessian of the
        negative log-posterior (:attr:`hessian`, prior included). The expansion is around the stored
        parameters, which are the fitted ones and not re-optimised under the prior, so the value is
        exact only for a weak prior at the maximum-likelihood fit. With ``prior_precision == 0`` the
        prior is improper and this is not an evidence; it raises unless ``allow_improper=True``, which
        drops the prior terms (defined only up to an additive constant, comparable only between models
        with the same raw parametrisation and data). Uses the clipped Hessian if ``on_indefinite="clip"``
        was applied.
        """
        a = self.prior_precision
        if a == 0 and not allow_improper:
            raise ValueError("prior_precision is 0 (improper prior): no evidence; pass allow_improper=True for a constant-offset value")
        nll = _total_nll(self.model, self._batches, self.mean, self.names, self._shapes)
        ll = -nll
        P = self.num_parameters
        two_pi = torch.log(torch.tensor(2 * torch.pi, dtype=ll.dtype, device=ll.device))
        _, logdet = torch.linalg.slogdet(self.hessian)
        out = ll + 0.5 * P * two_pi - 0.5 * logdet
        if a > 0:
            log_prior = 0.5 * P * (torch.log(torch.tensor(float(a), dtype=ll.dtype, device=ll.device)) - two_pi)
            out = out + log_prior - 0.5 * a * (self.mean**2).sum()
        return out


def _unflatten(theta, names, shapes) -> Dict[str, torch.Tensor]:
    out, i = {}, 0
    for name, shape in zip(names, shapes):
        n = shape.numel()
        out[name] = theta[i : i + n].reshape(shape)
        i += n
    return out


def _total_nll(model, batches, theta, names, shapes):
    bound = _Bound(model, _nll)
    params = {"model." + k: v for k, v in _unflatten(theta, names, shapes).items()}
    return sum(functional_call(bound, params, (b,)) for b in batches)


def _cast_times(s: MVEventData, device, dtype) -> MVEventData:
    """``s`` on ``device`` with float event times of ``dtype`` (types and ``T_obs`` unchanged)."""
    s = s.to(device)
    return MVEventData(s.time_points.to(dtype), s.event_types, covariates=s.covariates, T_obs=s.T_obs)


def _as_batches(dataset, batch_size, dtype, device) -> Tuple[List[BatchedMVEventData], int]:
    seqs = dataset.to_sequences() if isinstance(dataset, BatchedMVEventData) else list(dataset)
    if not seqs or not all(isinstance(s, MVEventData) for s in seqs):
        raise TypeError("dataset must be a BatchedMVEventData or a non-empty sequence of MVEventData")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    seqs = [_cast_times(s, device, dtype) for s in seqs]
    batches = [BatchedMVEventData.from_sequences(seqs[i : i + batch_size]) for i in range(0, len(seqs), batch_size)]
    n_events = int(sum(b.event_mask.sum() for b in batches))
    return batches, n_events


def laplace_posterior(
    model: nn.Module,
    dataset: Union[BatchedMVEventData, Sequence[MVEventData]],
    *,
    batch_size: int = 8,
    hessian_chunk: int = 4,
    prior_precision: float = 0.0,
    max_parameters: int = 2000,
    eig_floor: float = 1e-8,
    on_indefinite: str = "raise",
    newton_tol: float = 1e-3,
) -> LaplacePosterior:
    """Laplace approximation of the posterior of ``model``'s parameters given ``dataset``.

    The Hessian of ``sum_sequences -model.likelihood`` (native time units; a sum, not the trainer's
    per-event mean) is taken with respect to the model's trainable ``nn.Parameter`` entries (the
    unconstrained, stored values) in float64 and summed over batches of ``batch_size`` sequences
    (a ``BatchedMVEventData`` is split the same way). Event data is cast to float64. The model
    should be a maximum of the likelihood on ``dataset`` (not a subset); frozen parameters are held
    fixed and excluded. The Gaussian is centred at the given parameters, not re-optimised under the prior.

    Memory: the Hessian is built by reverse-over-reverse differentiation in chunks of ``hessian_chunk``
    parameters, so the peak is about ``hessian_chunk`` times the memory of one batch's backward pass
    (which grows with ``batch_size`` and the squared sequence length for Hawkes models), plus the
    ``P x P`` Hessian. Lower ``batch_size`` or ``hessian_chunk`` for long sequences.

    Args:
        model: A fitted model with a differentiable ``likelihood``. Copied; not modified.
        dataset: ``BatchedMVEventData`` or a sequence of ``MVEventData`` (all, not a subset).
        batch_size: Sequences per Hessian evaluation.
        hessian_chunk: Parameters differentiated at once per batch (memory/speed trade-off).
        prior_precision: Precision of an isotropic zero-mean Gaussian prior on the unconstrained
            parameters, added to the Hessian diagonal (``0``: flat prior).
        max_parameters: Refuse models with more trainable scalars than this (the dense Hessian is
            ``P x P``).
        eig_floor: Smallest admissible Hessian eigenvalue relative to the largest.
        on_indefinite: ``"raise"`` (default) raises ``ValueError`` when the Hessian has an
            eigenvalue below ``eig_floor`` times the largest (not at a minimum, or an unidentified
            or boundary parameter); ``"clip"`` lifts those eigenvalues to the floor with a warning.
        newton_tol: Warn when the Newton decrement ``g^T H^{-1} g`` at the mean exceeds this, with ``g`` the
            gradient of the summed negative log-likelihood (without the prior term, which does not vanish at the
            maximum-likelihood centre), i.e. the model is not at an optimum of the summed objective (for example it was stopped early or
            fitted on a different objective or subset).

    Returns:
        A :class:`LaplacePosterior`.
    """
    if on_indefinite not in ("raise", "clip"):
        raise ValueError("on_indefinite must be 'raise' or 'clip'")
    if not (prior_precision >= 0 and math.isfinite(float(prior_precision))):
        raise ValueError(f"prior_precision must be finite and >= 0, got {prior_precision}.")
    m = copy.deepcopy(model).double()
    named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    P = sum(p.numel() for _, p in named)
    if P == 0:
        raise ValueError("model has no trainable parameters")
    device = named[0][1].device
    if P > max_parameters:
        raise ValueError(
            f"{P} trainable parameters exceed max_parameters={max_parameters}; the dense Hessian is "
            "too large. Freeze parameters (requires_grad_(False)) or raise max_parameters."
        )
    m.eval()
    names = [n for n, _ in named]
    shapes = [p.shape for _, p in named]
    batches, n_events = _as_batches(dataset, batch_size, torch.float64, device)
    mean = torch.cat([p.detach().reshape(-1) for _, p in named]).clone()

    bound = _Bound(m, _nll)
    H = torch.zeros(P, P, dtype=torch.float64, device=device)
    g = torch.zeros(P, dtype=torch.float64, device=device)
    for b in batches:
        def f(theta, b=b):
            return functional_call(bound, {"model." + k: v for k, v in _unflatten(theta, names, shapes).items()}, (b,))

        g = g + grad(f)(mean)
        H = H + jacrev(jacrev(f), chunk_size=hessian_chunk)(mean)
    H = 0.5 * (H + H.T)
    g_lik = g
    if prior_precision:
        H = H + prior_precision * torch.eye(P, dtype=H.dtype, device=device)
        g = g + prior_precision * mean
    if not torch.isfinite(H).all():
        raise ValueError("Hessian contains non-finite values")
    evals, evecs = torch.linalg.eigh(H)
    floor = eig_floor * float(evals.max().clamp_min(0)) if evals.max() > 0 else eig_floor
    min_eig = float(evals.min())
    if min_eig < floor:
        msg = (
            f"Hessian of the negative log-likelihood is not positive definite: smallest eigenvalue "
            f"{min_eig:.3e} (floor {floor:.3e}, largest {float(evals.max()):.3e}). The model is probably "
            "not at a maximum, or a parameter is unidentified or at a boundary."
        )
        if on_indefinite == "raise":
            raise ValueError(msg)
        n_clipped = int((evals < floor).sum())
        warnings.warn(msg + f" {n_clipped} of {P} eigenvalues clipped to the floor.", stacklevel=2)
        evals = evals.clamp_min(floor)
        H = (evecs * evals) @ evecs.T
    cov = (evecs / evals) @ evecs.T
    cov = 0.5 * (cov + cov.T)
    decrement = float(g_lik @ cov @ g_lik)
    if decrement > newton_tol:
        warnings.warn(
            f"The model is not at an optimum of the summed negative log-likelihood on this dataset "
            f"(Newton decrement g^T H^-1 g = {decrement:.3e} > {newton_tol:g}); the covariance is not "
            "a valid posterior. Typical causes: training stopped early, a per-event or regularised "
            "objective, or a different dataset than the one passed here.",
            stacklevel=2,
        )
    return LaplacePosterior(m, names, shapes, mean, H, cov, min_eig, batches, n_events, prior_precision, g, decrement)

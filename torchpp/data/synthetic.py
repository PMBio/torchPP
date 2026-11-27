"""Synthetic point-process data with known ground truth.

The simulators are plain NumPy/PyTorch code with no dependence on the model samplers in
:mod:`torchpp.tpp`, so they serve as independent oracles for the library: their closed-form
log-likelihoods can be compared with the models' and their samples can be used for recovery
studies.

Two families are provided.

* The six canonical univariate processes of Omi et al. (2019, "Fully Neural Network based Model
  for General Temporal Point Processes", NeurIPS): ``hawkes1``, ``hawkes2``, ``self_correcting``,
  ``nonstationary_poisson``, ``stationary_renewal`` and ``nonstationary_renewal``. Each is one
  sequence of ``num_events`` events (100,000 by default) starting at time 0, evaluated with the
  ``omi`` protocol: a contiguous split into train / validation / test events
  ``[0, 0.64 n)`` / ``[0.64 n, 0.8 n)`` / ``[0.8 n, n)``, the test events scored given the full
  past. The processes and parameters are those of the paper; this code is written from the
  formulas, not from the authors' code. The generators here are seeded (default ``seed=0``), so
  the draws differ from the files produced by the authors' unseeded generator.
* ``torchpp_mv_hawkes`` (not canonical): a 3-type exponential-kernel Hawkes process with a known
  branching matrix, simulated by the exact cluster construction, with recovery metrics.

A third entry point, :class:`SyntheticDataset` (``dataset_type: synthetic``), serves independent
sequences of these processes to ``train.py`` and :func:`torchpp.benchmark.run_benchmark` together
with their true log-likelihood.

All times are float64 and in native units.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import torch

from torchpp.data.base_dataset import TPPDataset
from torchpp.training.dataset_registry import register_dataset
from torchpp.utils.event_data import BatchedMVEventData, MVEventData, TokenRoles

OMI_PROCESSES = (
    "hawkes1",
    "hawkes2",
    "self_correcting",
    "nonstationary_poisson",
    "stationary_renewal",
    "nonstationary_renewal",
)

_DT = torch.float64
_TRAIN_FRACTION = 0.64
_VAL_END_FRACTION = 0.8

# Hawkes: lambda(t) = mu + sum_j sum_c alpha_c beta_c exp(-beta_c (t - t_j)); alpha_c is the
# branching ratio of component c.
_HAWKES_PARAMS = {
    "hawkes1": dict(mu=0.2, alpha=(0.8,), beta=(1.0,)),
    "hawkes2": dict(mu=0.2, alpha=(0.4, 0.4), beta=(1.0, 20.0)),
}
_SC_MU, _SC_ALPHA = 1.0, 1.0
_NS_PERIOD, _NS_AMP = 20000.0, 0.99
_LOGNORMAL_SD, _LOGNORMAL_MEAN = 6.0, 1.0
_LN_SIGMA = math.sqrt(math.log(1.0 + (_LOGNORMAL_SD / _LOGNORMAL_MEAN) ** 2))
_LN_MU = math.log(_LOGNORMAL_MEAN) - 0.5 * _LN_SIGMA**2
_GAMMA_SHAPE = 4


# ---------------------------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------------------------


@dataclass
class OmiSequence:
    """One simulated sequence with the exact conditional quantities of its generating process.

    Attributes:
        name: Process name, one of :data:`OMI_PROCESSES`.
        seed: Seed of the simulation.
        times: Event times ``(n,)``, float64, increasing, starting from an origin at 0.
        log_intensity_or_density: ``(n,)``. For the intensity-defined processes (Hawkes, self-correcting,
            Poisson) the log conditional intensity ``log lambda(t_i)`` just before event ``i``. For the
            renewal processes the log conditional density ``log p(t_i | t_{i-1})`` of the gap.
        compensator_increments: ``(n,)``. The integral of the intensity over ``(t_{i-1}, t_i]``
            (``t_0 = 0``); for the renewal processes the equivalent ``-log S`` of the gap. Both are
            Exp(1) distributed under the true process (time rescaling).
        is_renewal: Whether ``log_intensity_or_density`` is a density (renewal) or an intensity.
    """

    name: str
    seed: int
    times: torch.Tensor
    log_intensity_or_density: torch.Tensor
    compensator_increments: torch.Tensor
    is_renewal: bool = False
    _bounds: Tuple[int, int, int] = field(default=(0, 0, 0), repr=False)

    def __len__(self) -> int:
        return int(self.times.numel())

    @property
    def log_density_per_event(self) -> torch.Tensor:
        """Conditional log density of each event given its full past, ``(n,)``.

        ``log lambda(t_i) - integral`` for intensity processes, the stored log density for
        renewal processes.
        """
        if self.is_renewal:
            return self.log_intensity_or_density
        return self.log_intensity_or_density - self.compensator_increments

    def split_bounds(self, split: str) -> Tuple[int, int]:
        """Event index range ``[start, end)`` of ``'train'``, ``'val'`` or ``'test'``.

        The ``omi`` protocol uses ``[0, 0.64 n)``, ``[0.64 n, 0.8 n)`` and ``[0.8 n, n)``
        (64,000 / 16,000 / 20,000 events for ``n = 100,000``).
        """
        a, b, n = self._bounds
        try:
            return {"train": (0, a), "val": (a, b), "test": (b, n)}[split]
        except KeyError:
            raise ValueError(f"split must be 'train', 'val' or 'test', got {split!r}") from None

    def true_nll_per_event(self, split: str = "test") -> float:
        """Mean over the split's events of ``-(log lambda(t_i) - integral since t_{i-1})``.

        Every event is conditioned on the full past, including the events of earlier splits.
        Together with a model's mean NLL on the same events, the ``omi`` score is
        ``MNLL_model - MNLL_true``.
        """
        s, e = self.split_bounds(split)
        return float(-self.log_density_per_event[s:e].mean())

    def to_event_data(self, start: int = 0, end: Optional[int] = None) -> MVEventData:
        """Events ``[start, end)`` as a single-type :class:`MVEventData`; ``T_obs`` is the last event time."""
        end = len(self) if end is None else end
        return MVEventData(self.times[start:end].clone(), torch.zeros(end - start, dtype=torch.long))


# ---------------------------------------------------------------------------------------------
# Block draws from one generator, for speed in the Python loops
# ---------------------------------------------------------------------------------------------


class _Stream:
    """Iterator over standard-exponential and uniform draws taken in blocks from one generator."""

    def __init__(self, rng: np.random.Generator, block: int = 8192):
        self.rng, self.block = rng, block
        self._e = iter(())
        self._u = iter(())

    def exp(self) -> float:
        try:
            return next(self._e)
        except StopIteration:
            self._e = iter(self.rng.standard_exponential(self.block).tolist())
            return next(self._e)

    def uniform(self) -> float:
        try:
            return next(self._u)
        except StopIteration:
            self._u = iter(self.rng.random(self.block).tolist())
            return next(self._u)


# ---------------------------------------------------------------------------------------------
# The six processes
# ---------------------------------------------------------------------------------------------


def _simulate_hawkes(n: int, rng: np.random.Generator, mu: float, alpha, beta):
    """Exponential-kernel Hawkes by Ogata thinning; the intensity just after an event is its bound."""
    ab = [a * b for a, b in zip(alpha, beta)]
    K = len(ab)
    stream = _Stream(rng)
    times = np.empty(n)
    loglam = np.empty(n)
    comp = np.empty(n)
    s = [0.0] * K  # excitation state right after the last event
    t_last = 0.0
    t = 0.0
    lam_bar = mu
    i = 0
    while i < n:
        t = t + stream.exp() / lam_bar
        dt = t - t_last
        decay = [math.exp(-beta[c] * dt) for c in range(K)]
        lam = mu + sum(s[c] * decay[c] for c in range(K))
        if stream.uniform() * lam_bar <= lam:
            times[i] = t
            loglam[i] = math.log(lam)
            comp[i] = mu * dt + sum(s[c] * (1.0 - decay[c]) / beta[c] for c in range(K))
            s = [s[c] * decay[c] + ab[c] for c in range(K)]
            t_last = t
            lam_bar = mu + sum(s)
            i += 1
        else:
            lam_bar = lam  # non-increasing between events
    return times, loglam, comp


def _simulate_self_correcting(n: int, rng: np.random.Generator, mu: float, alpha: float):
    """Self-correcting process lambda(t) = exp(mu t - alpha N(t-)) by exact inversion of the compensator."""
    e = rng.standard_exponential(n)
    times = np.empty(n)
    loglam = np.empty(n)
    t, x = 0.0, 0.0  # x = log lambda just after the last event (log lambda(0) = 0)
    for i in range(n):
        tau = math.log1p(e[i] * mu / math.exp(x)) / mu  # solves (e^x/mu)(e^{mu tau} - 1) = e
        t += tau
        x += mu * tau
        times[i], loglam[i] = t, x
        x -= alpha
    return times, loglam, e


def _ns_rate(t, period=_NS_PERIOD, amp=_NS_AMP):
    return 1.0 + amp * np.sin(2.0 * np.pi * t / period)


def _ns_cum(t, period=_NS_PERIOD, amp=_NS_AMP):
    """Cumulative intensity of the non-stationary Poisson rate from 0."""
    return t - period / (2.0 * np.pi) * amp * (np.cos(2.0 * np.pi * t / period) - 1.0)


def _ns_cum_inverse(y: np.ndarray, period=_NS_PERIOD, amp=_NS_AMP) -> np.ndarray:
    """Solve ``_ns_cum(t) = y`` for increasing ``y`` by bisection followed by Newton steps."""
    lo = y / (1.0 + amp)
    hi = y / (1.0 - amp)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        below = _ns_cum(mid, period, amp) < y
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    t = 0.5 * (lo + hi)
    for _ in range(3):
        t = t - (_ns_cum(t, period, amp) - y) / _ns_rate(t, period, amp)
    return t


def _simulate_nonstationary_poisson(n: int, rng: np.random.Generator):
    """Inhomogeneous Poisson by thinning a rate-2 homogeneous process (2 bounds the intensity)."""
    chunks: List[np.ndarray] = []
    have, t0 = 0, 0.0
    while have < n:
        m = max(2 * (n - have) + 1000, 10000)
        cand = t0 + np.cumsum(rng.standard_exponential(m) / 2.0)
        keep = cand[rng.random(m) * 2.0 <= _ns_rate(cand)]
        chunks.append(keep)
        have += len(keep)
        t0 = cand[-1]
    times = np.concatenate(chunks)[:n]
    prev = np.concatenate([[0.0], times[:-1]])
    return times, np.log(_ns_rate(times)), _ns_cum(times) - _ns_cum(prev)


def _simulate_stationary_renewal(n: int, rng: np.random.Generator):
    gaps = rng.lognormal(mean=_LN_MU, sigma=_LN_SIGMA, size=n)
    times = np.cumsum(gaps)
    g = torch.from_numpy(gaps)
    z = (torch.log(g) - _LN_MU) / _LN_SIGMA
    logpdf = -torch.log(g) - math.log(_LN_SIGMA) - 0.5 * math.log(2 * math.pi) - 0.5 * z**2
    neg_log_surv = -torch.special.log_ndtr(-z)
    return times, logpdf.numpy(), neg_log_surv.numpy()


def _simulate_nonstationary_renewal(n: int, rng: np.random.Generator):
    """Gamma(4) renewal (mean 1) in the time-changed clock of the non-stationary Poisson rate."""
    r = rng.gamma(shape=_GAMMA_SHAPE, scale=1.0 / _GAMMA_SHAPE, size=n)
    times = _ns_cum_inverse(np.cumsum(r))
    k = _GAMMA_SHAPE
    x = torch.from_numpy(r) * k  # Gamma(k, 1) variate
    # log density of r (scale 1/k): log k + (k-1) log x - x - lgamma(k)
    log_f_r = math.log(k) + (k - 1) * torch.log(x) - x - math.lgamma(k)
    # Erlang survival: S = exp(-x) sum_{j<k} x^j / j!
    j = torch.arange(k, dtype=_DT)
    log_surv = torch.logsumexp(j * torch.log(x)[:, None] - torch.lgamma(j + 1.0) - x[:, None], dim=1)
    log_density = log_f_r.numpy() + np.log(_ns_rate(times))
    return times, log_density, (-log_surv).numpy()


def simulate_omi(name: str, *, num_events: int = 100_000, seed: int = 0) -> OmiSequence:
    """Simulate one of the canonical processes of Omi et al. (2019).

    Args:
        name: One of :data:`OMI_PROCESSES`.
        num_events: Length ``n`` of the single sequence, which starts at time 0.
        seed: Seed of ``numpy.random.default_rng``. The draws differ from the files produced
            by the authors' unseeded generator; the processes are the same.

    Returns:
        An :class:`OmiSequence` carrying the times (float64, native units) and, for every event,
        the true conditional log intensity (or log density for renewal processes) and the
        compensator increment, plus the ``omi`` split bounds
        (train ``[0, 0.64 n)``, val ``[0.64 n, 0.8 n)``, test ``[0.8 n, n)``).
    """
    if name not in OMI_PROCESSES:
        raise ValueError(f"unknown process {name!r}; choose from {OMI_PROCESSES}")
    if num_events < 10:
        raise ValueError("num_events must be at least 10")
    rng = np.random.default_rng(seed)
    n = int(num_events)
    renewal = name.endswith("renewal")
    if name in _HAWKES_PARAMS:
        p = _HAWKES_PARAMS[name]
        t, ll, c = _simulate_hawkes(n, rng, p["mu"], p["alpha"], p["beta"])
    elif name == "self_correcting":
        t, ll, c = _simulate_self_correcting(n, rng, _SC_MU, _SC_ALPHA)
    elif name == "nonstationary_poisson":
        t, ll, c = _simulate_nonstationary_poisson(n, rng)
    elif name == "stationary_renewal":
        t, ll, c = _simulate_stationary_renewal(n, rng)
    else:
        t, ll, c = _simulate_nonstationary_renewal(n, rng)
    bounds = (int(round(_TRAIN_FRACTION * n)), int(round(_VAL_END_FRACTION * n)), n)
    return OmiSequence(
        name=name,
        seed=seed,
        times=torch.from_numpy(np.ascontiguousarray(t)).to(_DT),
        log_intensity_or_density=torch.from_numpy(np.ascontiguousarray(ll)).to(_DT),
        compensator_increments=torch.from_numpy(np.ascontiguousarray(c)).to(_DT),
        is_renewal=renewal,
        _bounds=bounds,
    )


def omi_sequences(name: str, *, num_events: int = 100_000, seed: int = 0) -> Dict[str, MVEventData]:
    """The ``omi`` protocol's data for one process as single-type (``D = 1``) sequences.

    Times are absolute (never shifted per split), because the non-stationary processes depend on
    absolute time. Keys:

    * ``'train'``: events ``[0, a)``, ``T_obs`` = last train event.
    * ``'val'``: events ``[a, b)`` with absolute times. As a standalone sequence the first
      interval of a model with an origin is measured from 0, so score it with
      :func:`score_contiguous_split` (``start_index=a``, ``end_index=b``) instead.
    * ``'val_with_prefix'``: events ``[0, b)``.
    * ``'test_with_prefix'``: events ``[0, n)`` with ``T_obs`` = last test event; the test events
      start at index ``b`` (:meth:`OmiSequence.split_bounds`).

    Use :func:`simulate_omi` for the true quantities and the split indices.
    """
    seq = simulate_omi(name, num_events=num_events, seed=seed)
    a, b = seq.split_bounds("val")
    return {
        "train": seq.to_event_data(0, a),
        "val": seq.to_event_data(a, b),
        "val_with_prefix": seq.to_event_data(0, b),
        "test_with_prefix": seq.to_event_data(0, len(seq)),
    }


@torch.no_grad()
def score_contiguous_split(model, full_seq: MVEventData, start_index: int, *, end_index: Optional[int] = None) -> float:
    """Mean NLL per event of ``full_seq.events[start_index:end_index]`` given all earlier events.

    Computed as ``-(LL(events[:end]; T_obs = t_{end-1}) - LL(events[:start]; T_obs = t_{start-1})) /
    (end - start)`` with ``model.likelihood``: the sum over events of ``log lambda`` minus the
    compensator, with no censored tail beyond the last event. This is the ``omi`` test score;
    subtract :meth:`OmiSequence.true_nll_per_event` to get ``MNLL_model - MNLL_true``.

    The model sees the whole sequence, so this is feasible for models whose likelihood scales to
    long sequences: Poisson and exponential-kernel Hawkes models (e.g.
    ``ConstBaselineExpKernelHawkesProcess``) score the canonical 10^5 events in linear time and
    memory. Kernels without a recursion build pairwise (N, N) matrices and are limited to about
    10^4 events. Neural models need windowing, which changes the conditioning set and is not a
    canonical protocol; it is not provided here.

    Args:
        model: A torchpp model with ``likelihood``; use float64 for long sequences. It is scored in
            eval mode without gradients and with its predictive CI configuration; the training flag
            is restored.
        full_seq: Single-type sequence containing the prefix and the scored events.
        start_index: Index of the first scored event, at least 1.
        end_index: One past the last scored event; defaults to the end of ``full_seq``.
    """
    n = len(full_seq.time_points)
    end = n if end_index is None else end_index
    if not 1 <= start_index < end <= n:
        raise ValueError(f"need 1 <= start_index < end_index <= {n}, got {start_index}, {end}")
    full = full_seq[:end]
    full = MVEventData(full.time_points, full.event_types, T_obs=float(full.time_points[-1]))
    pre = full_seq[:start_index]
    pre = MVEventData(pre.time_points, pre.event_types, T_obs=float(pre.time_points[-1]))
    from torchpp.tpp.base_tpp import IntensityBasedTPP
    from torchpp.utils.compile_utils import unwrap_compiled

    model = unwrap_compiled(model)
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), contextlib.ExitStack() as stack:
            if isinstance(model, IntensityBasedTPP):
                stack.enter_context(model.use_ci(model._predictive_ci_config()))
            ll_full = model.likelihood(BatchedMVEventData(mv_events=[full]).to(dev))
            ll_pre = model.likelihood(BatchedMVEventData(mv_events=[pre]).to(dev))
    finally:
        model.train(was_training)
    return float(-(ll_full - ll_pre).sum().item() / (end - start_index))


# ---------------------------------------------------------------------------------------------
# Multivariate Hawkes (not canonical)
# ---------------------------------------------------------------------------------------------

#: Branching matrix ``G[target, source]`` of ``torchpp_mv_hawkes``: the expected number of
#: type-``target`` events triggered by one type-``source`` event. Spectral radius 0.6.
MV_HAWKES_G = np.array([[0.4, 0.2, 0.0], [0.0, 0.4, 0.2], [0.2, 0.0, 0.4]])
MV_HAWKES_MU = np.full(3, 0.1)
MV_HAWKES_BETA = 1.0


@dataclass
class MVHawkesData:
    """Sequences and true parameters of ``torchpp_mv_hawkes``.

    The intensity is ``lambda_d(t) = mu_d + sum_j G[d, s_j] * beta * exp(-beta (t - t_j))`` over
    events ``(t_j, s_j)`` before ``t``; ``G`` is the branching matrix ``[target, source]``.
    """

    sequences: List[MVEventData]
    G: np.ndarray
    mu: np.ndarray
    beta: float
    T: float


def simulate_mv_hawkes(
    *,
    num_sequences: int = 200,
    T: float = 200.0,
    G: Optional[np.ndarray] = None,
    mu: Optional[np.ndarray] = None,
    beta: float = MV_HAWKES_BETA,
    seed: int = 0,
) -> MVHawkesData:
    """Simulate independent exponential-kernel Hawkes sequences on ``[0, T]`` by the cluster construction.

    Immigrants of type ``d`` arrive as a Poisson process of rate ``mu[d]``. Every event of type
    ``j`` gives Poisson(``G[d, j]``) children of each type ``d`` after Exp(``beta``) delays. This
    is exact and shares no code with the library's samplers.

    Args:
        num_sequences: Number of sequences, each starting empty at time 0.
        T: Observation window ``[0, T]`` in native units; ``T_obs = T``.
        G: Branching matrix ``(D, D)`` ``[target, source]`` with spectral radius below 1
            (default: :data:`MV_HAWKES_G`).
        mu: Immigrant rates ``(D,)`` (default 0.1 per type).
        beta: Decay rate of the kernel ``G * beta * exp(-beta t)``.
        seed: Seed of ``numpy.random.default_rng``.
    """
    G = MV_HAWKES_G.copy() if G is None else np.asarray(G, dtype=float)
    mu = MV_HAWKES_MU.copy() if mu is None else np.asarray(mu, dtype=float)
    D = len(mu)
    if G.shape != (D, D) or max(abs(np.linalg.eigvals(G))) >= 1:
        raise ValueError("G must be (D, D) with spectral radius below 1")
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(num_sequences):
        times, types = [], []
        gen_t = []
        gen_k = []
        for d in range(D):
            m = rng.poisson(mu[d] * T)
            gen_t.append(rng.uniform(0.0, T, m))
            gen_k.append(np.full(m, d))
        pt, pk = np.concatenate(gen_t), np.concatenate(gen_k)
        while len(pt):
            times.append(pt)
            types.append(pk)
            counts = rng.poisson(G[:, pk].T)  # (P, D) children of each type per parent
            parent = np.repeat(np.arange(len(pt)), counts.sum(1))
            kid_type = np.repeat(np.tile(np.arange(D), len(pt)), counts.ravel())
            ct = pt[parent] + rng.standard_exponential(len(parent)) / beta
            keep = ct <= T
            pt, pk = ct[keep], kid_type[keep].astype(int)
        t = np.concatenate(times) if times else np.empty(0)
        k = np.concatenate(types) if types else np.empty(0, int)
        order = np.argsort(t, kind="stable")
        seqs.append(
            MVEventData(torch.from_numpy(t[order]).to(_DT), torch.from_numpy(k[order]).long(), T_obs=float(T))
        )
    return MVHawkesData(sequences=seqs, G=G, mu=mu, beta=float(beta), T=float(T))


def hawkes_recovery_metrics(G_hat, G, *, threshold: float = 0.05) -> Dict[str, float]:
    """Compare an estimated branching matrix with the true one.

    Args:
        G_hat: Estimate ``(D, D)`` (array or tensor), ``[target, source]``.
        G: True branching matrix, same layout.
        threshold: Entries of ``G_hat`` above it count as predicted edges; entries of ``G`` above 0
            are the true edges.

    Returns:
        ``rel_frob`` = ``||G_hat - G||_F / ||G||_F``; ``abs_spectral`` = ``|rho(G_hat) - rho(G)|``
        with ``rho`` the spectral radius; ``precision`` and ``recall`` of the predicted edge set
        (0 when its denominator is empty).
    """
    Gh = np.asarray(G_hat.detach().cpu() if torch.is_tensor(G_hat) else G_hat, dtype=float)
    Gt = np.asarray(G.detach().cpu() if torch.is_tensor(G) else G, dtype=float)
    rho = lambda M: float(max(abs(np.linalg.eigvals(M))))  # noqa: E731
    pred, true = Gh > threshold, Gt > 0
    tp = float((pred & true).sum())
    return {
        "rel_frob": float(np.linalg.norm(Gh - Gt) / np.linalg.norm(Gt)),
        "abs_spectral": abs(rho(Gh) - rho(Gt)),
        "precision": tp / pred.sum() if pred.sum() else 0.0,
        "recall": tp / true.sum() if true.sum() else 0.0,
    }


# ---------------------------------------------------------------------------------------------
# Independent sequences as a registered dataset
# ---------------------------------------------------------------------------------------------

_SPLITS = ("train", "val", "test")
_DEFAULT_NUM_SEQUENCES = {"train": 400, "val": 50, "test": 100}
_DEFAULT_NUM_EVENTS = 200
_DEFAULT_T = 100.0
SYNTHETIC_PROCESSES = OMI_PROCESSES + ("mv_hawkes",)


def mv_hawkes_log_lik_terms(
    times: np.ndarray, types: np.ndarray, G: np.ndarray, mu: np.ndarray, beta: float, T: float
) -> Tuple[np.ndarray, float]:
    """Exact log-likelihood terms of one exponential-kernel Hawkes sequence started empty at time 0.

    Args:
        times: Event times ``(n,)``, increasing, in ``(0, T]``.
        types: Event types ``(n,)``, integers in ``0 ... D-1``.
        G: Branching matrix ``(D, D)``, ``[target, source]``; the kernel is ``G beta exp(-beta t)``.
        mu: Constant baselines ``(D,)``.
        beta: Kernel decay rate.
        T: End of the observation window.

    Returns:
        ``(terms, tail)``: ``terms[i]`` is ``log lambda_{k_i}(t_i)`` minus the integral of the total
        intensity over ``(t_{i-1}, t_i]`` (``t_0 = 0``); ``tail`` is that integral over
        ``(t_n, T]``. The log-likelihood is ``terms.sum() - tail``.
    """
    D = len(mu)
    h = np.zeros(D)  # sum_j G[:, k_j] exp(-beta (t_prev - t_j))
    t_prev = 0.0
    total_mu = float(mu.sum())
    terms = np.empty(len(times))
    for i, (t, k) in enumerate(zip(times, types)):
        dt = t - t_prev
        decay = math.exp(-beta * dt)
        lam = mu[k] + beta * h[k] * decay
        terms[i] = math.log(lam) - (total_mu * dt + h.sum() * (1.0 - decay))
        h = h * decay + G[:, k]
        t_prev = t
    dt = T - t_prev
    tail = total_mu * dt + h.sum() * (1.0 - math.exp(-beta * dt))
    return terms, float(tail)


def _sequence_seed(seed: int, split: str, index: int) -> int:
    """Seed of sequence ``index`` of ``split``: deterministic in all three, distinct across them."""
    return int(np.random.SeedSequence([int(seed), _SPLITS.index(split), int(index)]).generate_state(1, dtype=np.uint64)[0])


@register_dataset("synthetic")
class SyntheticDataset(TPPDataset):
    """Independent sequences of a synthetic process with known ground truth, for one split.

    Every sequence is a fresh simulation from time 0 with an empty history and its own seed derived
    from ``seed``, the split and the sequence index, so the splits are disjoint. This is not the
    ``omi`` protocol, which uses one long sequence (:func:`omi_sequences`). Times are as simulated,
    never shifted. The window of an ``omi`` process ends at its last event (``T_obs`` = last event, no
    tail term); the window of ``mv_hawkes`` is ``[0, T]``.

    Config keys (``dataset.*``):

    * ``process`` (required) -- one of :data:`OMI_PROCESSES` (``D = 1``) or ``mv_hawkes`` (``D = 3``).
    * ``num_sequences`` -- sequences per split: an int or ``{train, val, test}``
      (default 400 / 50 / 100). ``limit_{train,val,test}_size`` caps a split.
    * ``num_events`` -- events per sequence of an ``omi`` process (default 200).
    * ``T`` -- window length of ``mv_hawkes`` (default 100).
    * ``seed`` -- default 0.
    * ``has_origin`` -- whether time 0 is an origin, so that the wait for the first event is scored
      (default true, as simulated).

    Attributes:
        process, seed, split: The configuration of this split.
        sequences: The simulated :class:`MVEventData` sequences.
        G, mu, beta: True parameters of ``mv_hawkes`` (``None`` for the ``omi`` processes).
    """

    cfg_keys: ClassVar[frozenset] = frozenset({
        "process", "num_sequences", "num_events", "T", "seed", "has_origin",
        "limit_train_size", "limit_val_size", "limit_test_size",
    })
    terminating: ClassVar[bool] = False

    def __init__(self, process: str, split: str, *, num_sequences: int, num_events: Optional[int] = None,
                 T: Optional[float] = None, seed: int = 0, has_origin: bool = True):
        if process not in SYNTHETIC_PROCESSES:
            raise ValueError(f"dataset.process must be one of {SYNTHETIC_PROCESSES}, got {process!r}.")
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {split!r}.")
        mv = process == "mv_hawkes"
        if mv and num_events is not None:
            raise ValueError("dataset.num_events applies to the omi processes; mv_hawkes uses dataset.T.")
        if not mv and T is not None:
            raise ValueError("dataset.T applies to mv_hawkes; the omi processes use dataset.num_events.")
        self.process, self.split, self.seed = process, split, int(seed)
        self.num_events = None if mv else int(_DEFAULT_NUM_EVENTS if num_events is None else num_events)
        self.T = float(_DEFAULT_T if T is None else T) if mv else None
        self.G = MV_HAWKES_G.copy() if mv else None
        self.mu = MV_HAWKES_MU.copy() if mv else None
        self.beta = MV_HAWKES_BETA if mv else None
        self.token_roles = TokenRoles(has_origin=bool(has_origin))
        self.sequences: List[MVEventData] = []
        self._terms: List[np.ndarray] = []  # per sequence: log density (or intensity) minus compensator, per event
        self._tails: List[float] = []
        for i in range(int(num_sequences)):
            s = _sequence_seed(self.seed, split, i)
            if mv:
                data = simulate_mv_hawkes(num_sequences=1, T=self.T, seed=s)
                seq = data.sequences[0]
                terms, tail = mv_hawkes_log_lik_terms(
                    seq.time_points.numpy(), seq.event_types.numpy(), self.G, self.mu, self.beta, self.T
                )
            else:
                om = simulate_omi(process, num_events=self.num_events, seed=s)
                seq = MVEventData(om.times.clone(), torch.zeros(len(om), dtype=torch.long), T_obs=float(om.times[-1]))
                terms, tail = om.log_density_per_event.numpy(), 0.0
            self.sequences.append(seq)
            self._terms.append(np.asarray(terms, dtype=float))
            self._tails.append(tail)

    @property
    def num_event_types(self) -> int:
        return 3 if self.process == "mv_hawkes" else 1

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> MVEventData:
        return self.sequences[idx]

    @classmethod
    def load(cls, cfg: dict, root: Path, split: str) -> "SyntheticDataset":
        if "process" not in cfg:
            raise ValueError(f"dataset.process is required for dataset_type=synthetic; one of {SYNTHETIC_PROCESSES}.")
        n = cfg.get("num_sequences", _DEFAULT_NUM_SEQUENCES)
        if isinstance(n, Mapping):
            unknown = set(n) - set(_SPLITS)
            if unknown:
                raise ValueError(f"dataset.num_sequences has unknown splits {sorted(unknown)}; expected {list(_SPLITS)}.")
            n = {**_DEFAULT_NUM_SEQUENCES, **n}[split]
        n = int(n)
        limit = cfg.get(f"limit_{split}_size")
        if limit is not None and limit > 0:
            n = min(n, int(limit))
        return cls(
            cfg["process"], split, num_sequences=n, num_events=cfg.get("num_events"), T=cfg.get("T"),
            seed=cfg.get("seed", 0), has_origin=cfg.get("has_origin", True),
        )

    def true_ll_per_event(self, *, has_origin: Optional[bool] = None) -> float:
        """True log-likelihood per scored event of this split, in :func:`evaluate_tpp`'s convention.

        The numerator is the log-likelihood of every sequence given its full past up to ``T_obs``
        (the tail term is 0 for the ``omi`` processes, whose window ends at the last event). With
        ``has_origin`` every event is scored and the first one is measured from time 0; without it
        the first event of a sequence is conditioned on and not scored. The result is total
        log-likelihood over total scored events, as ``evaluate_tpp(...)["ll_per_event"]``.

        Args:
            has_origin: Defaults to this dataset's ``token_roles.has_origin``; give the value of the
                model being compared (``model.token_roles.has_origin``).
        """
        origin = self.token_roles.has_origin if has_origin is None else bool(has_origin)
        total, scored = 0.0, 0
        for terms, tail in zip(self._terms, self._tails):
            part = terms if origin else terms[1:]
            total += float(part.sum()) - tail
            scored += len(part)
        if scored == 0:
            raise ValueError("no scored events in this split")
        return total / scored


def true_ll_per_event(dataset: SyntheticDataset, *, has_origin: Optional[bool] = None) -> float:
    """True log-likelihood per scored event of a loaded :class:`SyntheticDataset` split.

    See :meth:`SyntheticDataset.true_ll_per_event`; compare it with
    ``evaluate_tpp(model, dataset)["ll_per_event"]`` of a model with the same ``has_origin``.
    """
    return dataset.true_ll_per_event(has_origin=has_origin)

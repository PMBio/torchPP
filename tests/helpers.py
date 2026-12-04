"""Shared test helpers: constants, the model factory, and event-data builders.

Importable from any test module (``pythonpath = tests`` in ``pytest.ini``), so
files in ``tests/unit/…``, ``tests/contract/…`` etc. all share one source of
truth for the model matrix and the synthetic sequences. Pytest *fixtures* live
in ``conftest.py``; plain values and constructors live here.
"""

import os
from dataclasses import replace

import torch

from torchpp.training.config import VALID_MODEL_TYPES
from torchpp.utils.event_data import MVEventData, BatchedMVEventData
from torchpp.modules.covariates import CovariateEncoder, CovariateField
from torchpp.tpp.baseline import (
    CovariatePoissonProcess,
    PoissonProcess,
    LogLinearPoissonProcess,
    SplinePoissonProcess,
    PiecewisePoissonProcess,
)
from torchpp.tpp.base_tpp import CIConfig
from torchpp.tpp.hawkes import HawkesProcess
from torchpp.tpp.neural import (
    ANHNProcess,
    AttNHPProcess,
    IntensityFreeProcess,
    NeuralTPP,
    QuantileTPP,
)
from torchpp.modules.covariates import CovariateBaseline
from torchpp.modules.intensity import (
    ConstantBaselineModule,
    ExpKernelModule,
    LogLinearBaselineModule,
    LowRankExpKernelModule,
    MLPKernelModule,
    MLPSplineKernelModule,
    PiecewiseConstantBaselineModule,
    PiecewiseConstantKernelModule,
    SplineBaselineModule,
    SplineKernelModule,
)
from torchpp.modules.nn.heads import (
    CTLSTMHead,
    FullyNNHead,
    LogLinearHead,
    MLPHead,
    ODEHead,
    PiecewiseConstantHead,
    PoissonHead,
    RMTPPHead,
    SAHPHead,
    SplineHead,
    THPHead,
)
from torchpp.modules.nn.transformer import TransformerEncoder
from torchpp.modules.nn.s2p2 import S2P2Head
from torchpp.utils.seeding import seeded_init
from torchpp.tpp.add_thin import AddThin
from torchpp.tpp.point_set_diffusion import PointSetDiffusion
from torchpp.tpp.edit_tpp import EditTPP
from torchpp.tpp.eventflow import EventFlow
from torchpp.tpp.diffusion_tpp import DiffusionTPP
from torchpp.tpp.ufm_tpp import UFMTPP
from torchpp.modules.nn.transformer import TransformerConfig
from torchpp.modules.nn.encoder import GRUEncoder, ContTimeLSTMEncoder, ODEEncoder
from torchpp.modules.nn.s2p2 import S2P2Encoder
from torchpp.modules.nn.sequence_encoders import LocalAttentionEncoder, MambaEncoder
from torchpp.modules.nn.anhn import ANHNEncoder
from torchpp.modules.nn.attnhp import AttNHPEncoder


# =============================================================================
# Model composition
# =============================================================================
# A named Hawkes or neural model is a pairing of modules; these build the pairings the tests use
# (the registry's builders in torchpp.training.registry make the same ones from a model_type).


def hawkes(
    D: int,
    baseline: str = "const",
    kernel: str = "exp",
    *,
    link=None,
    seed=None,
    terminating: bool = False,
    time_scale: float = 1.0,
    token_roles=None,
    ci_config=None,
    sampling_config=None,
    dataset_stats=None,
    baseline_params=None,
    kernel_params=None,
    baseline_num_knots=None,
    baseline_delta_t=None,
    kernel_num_knots=None,
    kernel_delta_t=None,
    rank: int = 8,
    covariates=None,
    kernel_emb_dim: int = 32,
    kernel_time_emb_dim: int = 32,
    kernel_n_hidden: int = 64,
    kernel_n_layers: int = 2,
) -> HawkesProcess:
    """A :class:`HawkesProcess` of ``baseline`` (``const``, ``loglinear``, ``spline``, ``piecewise``, ``cov_const``)
    and ``kernel`` (``exp``, ``spline``, ``piecewise``, ``lowrank``, ``mlp``, ``mlpspline``).

    The kernel module is seeded one after the baseline; with a ``link`` the kernels are signed and the
    baseline is positive only for ``relu``. A neural kernel is integrated per interval by default."""
    kseed = None if seed is None else seed + 1
    base_ok = link is None or link.lower() == "relu"
    kern_ok = link is None
    if baseline in ("const", "cov_const"):
        base = ConstantBaselineModule(D, baseline_params, seed=seed, constrained=base_ok, dataset_stats=dataset_stats)
        if baseline == "cov_const":
            base = CovariateBaseline(base, covariates)
    elif baseline == "loglinear":
        base = LogLinearBaselineModule(baseline_params, D, seed, dataset_stats=dataset_stats)
    elif baseline in ("spline", "piecewise"):
        cls = SplineBaselineModule if baseline == "spline" else PiecewiseConstantBaselineModule
        extra = {"constrained": base_ok} if baseline == "spline" else {}
        base = cls(
            D, num_knots=baseline_num_knots, delta_t=baseline_delta_t, params=baseline_params, seed=seed,
            dataset_stats=dataset_stats, **extra,
        )
    else:
        raise ValueError(baseline)
    if kernel == "exp":
        kern = ExpKernelModule(D, kernel_params, kseed, constrained=kern_ok, dataset_stats=dataset_stats)
    elif kernel in ("spline", "piecewise"):
        cls = SplineKernelModule if kernel == "spline" else PiecewiseConstantKernelModule
        kern = cls(
            D, num_knots=kernel_num_knots, delta_t=kernel_delta_t, params=kernel_params, seed=kseed,
            constrained=kern_ok, dataset_stats=dataset_stats,
        )
    elif kernel == "lowrank":
        kern = LowRankExpKernelModule(D, rank, kernel_params, kseed, dataset_stats=dataset_stats)
    elif kernel == "mlp":
        kern = MLPKernelModule(
            D, emb_dim=kernel_emb_dim, time_embd_dim=kernel_time_emb_dim, n_hidden=kernel_n_hidden,
            n_mlp_layers=kernel_n_layers, seed=kseed,
        )
    elif kernel == "mlpspline":
        kern = MLPSplineKernelModule(
            D, num_knots=kernel_num_knots, delta_t=kernel_delta_t, emb_dim=kernel_emb_dim, n_hidden=kernel_n_hidden,
            n_mlp_layers=kernel_n_layers, seed=kseed,
        )
    else:
        raise ValueError(kernel)
    if ci_config is None and kernel in ("mlp", "mlpspline"):
        ci_config = CIConfig("numerical", "interval", "mc_trapezoidal", n_points=100)
    return HawkesProcess(
        base, kern, D, link=link, seed=seed, terminating=terminating, time_scale=time_scale,
        token_roles=token_roles, ci_config=ci_config, sampling_config=sampling_config,
    )


def const_exp_hawkes(D: int, **kw) -> HawkesProcess:
    """Constant baseline and exponential kernel, the ``const_exp_hawkes`` model."""
    return hawkes(D, "const", "exp", **kw)


def transformer_model(head: str, D=None, config=None, *, seed=None, token_roles=None, **kw) -> NeuralTPP:
    """A :class:`NeuralTPP` of the shared transformer encoder and an intensity head, weights drawn under ``seed``.

    ``head`` is ``poisson``, ``log_linear``, ``spline``, ``piecewise_constant``, ``mlp``, ``thp`` or ``sahp``; the
    options of the head (``num_bins``, ``knot_gaps``, ``t_max``, ``smoothness_reg``, ``n_hidden``, ``n_layers``,
    ``time_emb_dim``) are keywords. The other keywords go to the model.
    """
    if config is None:
        config = TransformerConfig(num_event_types=D)
    head_keys = {"num_bins", "knot_gaps", "t_max", "smoothness_reg", "n_hidden", "n_layers", "time_emb_dim"}
    head_kw = {k: kw.pop(k) for k in list(kw) if k in head_keys}
    makers = {
        "poisson": PoissonHead,
        "log_linear": LogLinearHead,
        "spline": SplineHead,
        "piecewise_constant": PiecewiseConstantHead,
        "mlp": MLPHead,
        "thp": THPHead,
        "sahp": SAHPHead,
    }
    with seeded_init(seed):  # encoder before head: the order of the draws defines the weights
        encoder = TransformerEncoder(config, has_origin=token_roles is not None and token_roles.has_origin)
        model = NeuralTPP(
            encoder, makers[head](config.n_embd, config.num_event_types, **head_kw), seed=seed, token_roles=token_roles,
            **kw,
        )
    return model


def encoder_model(encoder, head: str = "thp", *, seed=None, **kw) -> NeuralTPP:
    """A :class:`NeuralTPP` of ``encoder`` and the intensity head of a published model, sized from the encoder.

    ``head`` is ``thp`` (also the head of the Mamba and local-attention encoders), ``rmtpp``, ``fullynn``,
    ``nhp`` (continuous-time LSTM), ``odetpp`` or ``s2p2``. ``w_init``, ``n_hidden``, ``readout``,
    ``readout_hidden`` and ``bias`` are options of the head; the other keywords go to the model. The head draws its weights
    under ``seed``.
    """
    D = encoder.num_event_types
    head_keys = {"w_init", "n_hidden", "readout", "readout_hidden", "bias"}
    head_kw = {k: kw.pop(k) for k in list(kw) if k in head_keys}
    with seeded_init(seed):
        if head == "thp":
            h = THPHead(encoder.n_embd, D)
        elif head == "rmtpp":
            h = RMTPPHead(encoder.n_embd, D, **head_kw)
        elif head == "fullynn":
            h = FullyNNHead(encoder.n_embd, D, **head_kw)
        elif head == "nhp":
            h = CTLSTMHead(encoder.hidden_dim, D)
        elif head == "odetpp":
            h = ODEHead(encoder.hidden_dim, D, **head_kw)
        elif head == "s2p2":
            h = S2P2Head(encoder.n_embd, encoder.hidden_dim, D, **head_kw)
        else:
            raise ValueError(head)
        return NeuralTPP(encoder, h, seed=seed, **kw)


# =============================================================================
# Test Configuration Constants
# =============================================================================

D = 3  # Number of event types
SEED = 42
SPLINE_K = 15
SPLINE_DELTA_T = 4.0 / SPLINE_K


def _resolve_device() -> torch.device:
    """Test device: ``TPP_TEST_DEVICE`` env override, else cuda-if-available.

    Set ``TPP_TEST_DEVICE=cpu`` to run the device-stable unit/contract gate
    anywhere (the default picks CUDA when present).
    """
    requested = os.environ.get("TPP_TEST_DEVICE")
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = _resolve_device()

# Tolerances
TIGHT_TOLERANCE = 1e-4
STANDARD_TOLERANCE = 1e-2
SAMPLING_TOLERANCE = 0.1

# Numerical settings
NUM_INTEGRATION_STEPS = 500
NUM_SAMPLING_ITERATIONS = 500
NUMERICAL_CI_POINTS = 200
NUMERICAL_CI_METHOD = "trapezoidal"
EPSILON = 1e-4

# Numerical-CI models whose tests pin *both* the integration method and the point
# count (create_model forces rule + n_points on their CIConfig).  All
# other numerical models keep their natural rule and only override n_points.
_CI_METHOD_FORCED_MODEL_TYPES = {
    "inhibitive_const_exp_hawkes",
    "inhibitive_spline_exp_hawkes",
    "inhibitive_spline_spline_hawkes",
    "inhibitive_spline_mlp_hawkes",
    "inhibitive_spline_mlpspline_hawkes",
}


# =============================================================================
# Model matrix
# =============================================================================

# Generative family (``GenerativeTPP``): unmarked (D = 1), no likelihood, intensity or
# per-event density; trained through ``loss`` and evaluated on samples. The generic fans
# below (likelihood, density, CI and termination contracts, the registry smoke test) assume
# an autoregressive model and an event-type count D = 3, so they run over MODEL_TYPES, which
# leaves this family out. Its tests are tests/unit/tpp/test_{add_thin,eventflow,edit_tpp,point_set_diffusion,ufm_tpp,diffusion_tpp}.py
# and tests/models/test_generative_models.py.
GENERATIVE_MODEL_TYPES = {"add_thin", "eventflow", "edit_tpp", "point_set_diffusion", "ufm_tpp", "diffusion_tpp"}

# The full registry minus the generative family. Any other model added to the registry is
# automatically exercised (``_BUILDERS`` below must grow a matching entry for every registered
# type, generative ones included; importing this module fails on a missing type).
MODEL_TYPES = [m for m in VALID_MODEL_TYPES if m not in GENERATIVE_MODEL_TYPES]

# Contract archetypes: a representative model per distinct base-class branch.
# Relation/shape contracts run over THIS set instead of the full model fan;
# the fan is reserved for genuine per-backend numerical (CI-value) checks.
#
# The set is chosen to span the CI-taxonomy dispatch (CIConfig =
# mode {closed_form|numerical} x placement {interval|global}) plus the
# density-based branch, so every ``cumulative_intensity`` code path is exercised:
#   const_exp_hawkes             -> closed_form CI (analytic _interval_ci); d/dt Λ ≈ λ valid
#   piecewise_poisson            -> closed_form CI, step intensity (piecewise-linear CI / kink)
#   neural_log_linear            -> closed_form CI on a neural (log-linear/exp) head
#   inhibitive_const_exp_hawkes  -> numerical CI, placement="global" (uniform-window quadrature)
#   nhp                          -> numerical CI, placement="interval" (encoder-backed, event-knotted quadrature)
#   intensity_free               -> density-based (DensityBasedTPP); native log-normal density x mark head
# (attnhp — numerical interval + multi-query/chunk backend — is NOT an archetype;
#  its hook overrides are covered per-backend in tests/models/, which fan the full matrix.)
ARCHETYPES = [
    "const_exp_hawkes",
    "inhibitive_const_exp_hawkes",
    "piecewise_poisson",
    "nhp",
    "intensity_free",
    "neural_log_linear",
]

# Further models that run through the archetype contract suites (the ``archetype`` fixture) but not
# through the number-preservation snapshot, which is frozen over ``ARCHETYPES``.
#   quantile_tpp -> density-based; spline quantile function (closed-form inverse) x mark head
EXTRA_CONTRACT_MODEL_TYPES = ["quantile_tpp"]

# ---------------------------------------------------------------------------
# Numerical-property families (per-model NUMERICAL tests in tests/models/ use
# these to skip ill-posed cases). Relation/shape contracts are universal and do
# NOT consult these sets.
# ---------------------------------------------------------------------------

# Step-function intensity (piecewise-constant baseline or kernel): cumulative
# intensity is piecewise-linear with kinks, so a finite-difference derivative of
# the CI does not approximate the intensity near the knots.
STEP_INTENSITY_MODEL_TYPES = {
    "piecewise_poisson",
    "piecewise_exp_hawkes",
    "const_piecewise_hawkes",
    "neural_piecewise_constant",
}

# Heavy-tailed log-normal density: coarse trapezoid grids undershoot the
# marginal mass / CDF boundary (closed-form quantities are correct).
HEAVY_TAIL_DENSITY_MODEL_TYPES = {
    "intensity_free",
    "quantile_tpp",
    "cov_intensity_free",
}

# No genuine per-type intensities (IntensityFree = shared hazard * p(d|H)), so
# the partial-termination "CDF -> 1" invariant is ill-posed.
NO_PER_TYPE_INTENSITY_MODEL_TYPES = {
    "intensity_free",
    "quantile_tpp",
    "cov_intensity_free",
}

# Defective inter-event density at random init: the active-type intensity decays
# toward zero, so the survival function never reaches 0 and the partial-termination
# CDF plateaus below 1. The "CDF -> 1 as t -> inf" invariant is ill-posed for these.
DEFECTIVE_CDF_MODEL_TYPES = {
    "thp",
}

# Log-linear (exponential) tail extrapolation: with a positive tail slope
# lambda(t) ~ exp(b*t) genuinely diverges, so lambda and Lambda overflow float32
# far before T=1e6 — finiteness at extreme T is mathematically unsatisfiable.
DIVERGENT_INTENSITY_MODEL_TYPES = {
    "neural_log_linear",
    "rmtpp",
}

# Heads whose parameters ARE the rate (no exp remapping of column 0): the zeros
# no-history column 0 is a literal-zero no-history intensity.
# Column 0 is structurally never scored (no-origin) nor integrated ([0, t₁] excluded), so
# a zero there is the correct contract — not a floored rate. (Contrast neural_log_linear,
# whose exp head maps the zeros column to exp(0)=1, so its no-history intensity is positive.)
ZERO_NO_HISTORY_INTENSITY_MODEL_TYPES = {
    "neural_poisson",
    "neural_spline",
    "neural_piecewise_constant",
}


# =============================================================================
# Contract-fan helper
# =============================================================================


def skip_if_density(model):
    """Skip an intensity/CI-specific assertion for density-based models.

    The universal predictive contract (likelihood / density_* / prob_* / sample / time_*) runs for
    every archetype; assertions that reach into ``intensity`` / ``cumulative_intensity`` or
    the intensity hooks are intensity-family-specific and do not apply to a
    :class:`~torchpp.tpp.base_tpp.DensityBasedTPP` (e.g. ``intensity_free``).
    """
    import pytest
    from torchpp.tpp.base_tpp import IntensityBasedTPP

    if not isinstance(model, IntensityBasedTPP):
        pytest.skip("intensity/CI-specific assertion; not applicable to density-based models")


# =============================================================================
# Model factory
# =============================================================================


def _tiny_transformer(d):
    return TransformerConfig(num_event_types=d, n_layer=1, n_head=2, n_embd=16, dropout=0.0)


# Small test configurations per model_type: (d, seed, terminating) -> model.
def _cov_encoder() -> CovariateEncoder:
    """Encoder of the covariate-aware test models (one numeric and one 3-level categorical covariate)."""
    return CovariateEncoder([CovariateField("x", "numeric"), CovariateField("g", "categorical", num_categories=3)])


_SPLINE_BASE = dict(baseline_num_knots=SPLINE_K, baseline_delta_t=SPLINE_DELTA_T)
_SPLINE_KERNEL = dict(kernel_num_knots=SPLINE_K, kernel_delta_t=SPLINE_DELTA_T)
_MLP_KERNEL = dict(baseline_num_knots=4, baseline_delta_t=0.2, kernel_emb_dim=8, kernel_n_hidden=16, kernel_n_layers=1)


def _gru(d, **kw):
    return GRUEncoder(num_event_types=d, n_embd=16, num_layers=1, dropout=0.0, **kw)


_BUILDERS = {
    "poisson": lambda d, s, t: PoissonProcess(D=d, seed=s, terminating=t),
    "loglinear_poisson": lambda d, s, t: LogLinearPoissonProcess(D=d, seed=s, terminating=t),
    "spline_poisson": lambda d, s, t: SplinePoissonProcess(
        d, baseline_num_knots=SPLINE_K, baseline_delta_t=SPLINE_DELTA_T, seed=s, terminating=t
    ),
    "piecewise_poisson": lambda d, s, t: PiecewisePoissonProcess(
        d, baseline_num_knots=SPLINE_K, baseline_delta_t=SPLINE_DELTA_T, seed=s, terminating=t
    ),
    "const_exp_hawkes": lambda d, s, t: hawkes(d, "const", "exp", seed=s, terminating=t),
    "loglinear_exp_hawkes": lambda d, s, t: hawkes(d, "loglinear", "exp", seed=s, terminating=t),
    "spline_exp_hawkes": lambda d, s, t: hawkes(d, "spline", "exp", **_SPLINE_BASE, seed=s, terminating=t),
    "piecewise_exp_hawkes": lambda d, s, t: hawkes(d, "piecewise", "exp", **_SPLINE_BASE, seed=s, terminating=t),
    "const_spline_hawkes": lambda d, s, t: hawkes(d, "const", "spline", **_SPLINE_KERNEL, seed=s, terminating=t),
    "const_piecewise_hawkes": lambda d, s, t: hawkes(d, "const", "piecewise", **_SPLINE_KERNEL, seed=s, terminating=t),
    "spline_spline_hawkes": lambda d, s, t: hawkes(
        d, "spline", "spline", **_SPLINE_BASE, **_SPLINE_KERNEL, seed=s, terminating=t
    ),
    "inhibitive_const_exp_hawkes": lambda d, s, t: hawkes(d, "const", "exp", link="softplus", seed=s, terminating=t),
    "inhibitive_spline_exp_hawkes": lambda d, s, t: hawkes(
        d, "spline", "exp", **_SPLINE_BASE, link="softplus", seed=s, terminating=t
    ),
    "inhibitive_spline_spline_hawkes": lambda d, s, t: hawkes(
        d, "spline", "spline", **_SPLINE_BASE, **_SPLINE_KERNEL, link="softplus", seed=s, terminating=t
    ),
    "inhibitive_spline_mlp_hawkes": lambda d, s, t: hawkes(
        d, "spline", "mlp", **_MLP_KERNEL, kernel_time_emb_dim=8, link="softplus", seed=s, terminating=t
    ),
    "inhibitive_spline_mlpspline_hawkes": lambda d, s, t: hawkes(
        d, "spline", "mlpspline", **_MLP_KERNEL, kernel_num_knots=4, kernel_delta_t=0.2, link="softplus",
        seed=s, terminating=t,
    ),
    "neural_poisson": lambda d, s, t: transformer_model("poisson", config=_tiny_transformer(d), terminating=t, seed=s),
    "neural_log_linear": lambda d, s, t: transformer_model("log_linear", config=_tiny_transformer(d), terminating=t, seed=s),
    "neural_spline": lambda d, s, t: transformer_model(
        "spline", config=_tiny_transformer(d), num_bins=5, t_max=4.0, terminating=t, seed=s
    ),
    "neural_mlp": lambda d, s, t: transformer_model("mlp", config=_tiny_transformer(d), terminating=t, seed=s),
    "neural_piecewise_constant": lambda d, s, t: transformer_model(
        "piecewise_constant", config=_tiny_transformer(d), num_bins=5, t_max=4.0, terminating=t, seed=s
    ),
    "thp": lambda d, s, t: transformer_model("thp", config=_tiny_transformer(d), terminating=t, seed=s),
    "sahp": lambda d, s, t: transformer_model("sahp", config=_tiny_transformer(d), terminating=t, seed=s),
    "intensity_free": lambda d, s, t: IntensityFreeProcess(_gru(d), num_mix_components=4, terminating=t, seed=s),
    "quantile_tpp": lambda d, s, t: QuantileTPP(_gru(d), num_bins=5, terminating=t, seed=s),
    "nhp": lambda d, s, t: encoder_model(ContTimeLSTMEncoder(num_event_types=d, hidden_dim=16), "nhp", terminating=t, seed=s),
    "rmtpp": lambda d, s, t: encoder_model(_gru(d), "rmtpp", terminating=t, seed=s),
    "fullynn": lambda d, s, t: encoder_model(_gru(d), "fullynn", n_hidden=8, terminating=t, seed=s),
    "attnhp": lambda d, s, t: AttNHPProcess(
        AttNHPEncoder(num_event_types=d, d_model=16, d_time=8, n_layers=1, n_head=2), terminating=t, seed=s
    ),
    "odetpp": lambda d, s, t: encoder_model(
        ODEEncoder(num_event_types=d, hidden_dim=8, func_hidden=16, max_steps=8), "odetpp", terminating=t, seed=s
    ),
    "s2p2": lambda d, s, t: encoder_model(
        S2P2Encoder(num_event_types=d, hidden_dim=8, state_dim=8, n_layers=2), "s2p2", terminating=t, seed=s
    ),
    "mamba_hawkes": lambda d, s, t: encoder_model(
        MambaEncoder(num_event_types=d, n_embd=16, n_layers=2, d_state=4), "thp", terminating=t, seed=s
    ),
    "local_thp": lambda d, s, t: encoder_model(
        LocalAttentionEncoder(num_event_types=d, n_embd=16, n_layers=2, n_heads=2, window=3), "thp",
        terminating=t, seed=s,
    ),
    "anhn": lambda d, s, t: ANHNProcess(ANHNEncoder(num_event_types=d, hidden_dim=8), terminating=t, seed=s),
    "cov_rmtpp": lambda d, s, t: encoder_model(_gru(d, covariates=_cov_encoder()), "rmtpp", terminating=t, seed=s),
    "cov_intensity_free": lambda d, s, t: IntensityFreeProcess(
        _gru(d, covariates=_cov_encoder()), num_mix_components=4, terminating=t, seed=s,
    ),
    "cov_poisson": lambda d, s, t: CovariatePoissonProcess(D=d, covariates=_cov_encoder(), seed=s, terminating=t),
    "cov_const_exp_hawkes": lambda d, s, t: hawkes(d, "cov_const", "exp", covariates=_cov_encoder(), seed=s, terminating=t),
    "lowrank_exp_hawkes": lambda d, s, t: hawkes(d, "const", "lowrank", rank=2, seed=s, terminating=t),
    # Generative family: unmarked, so ``d`` is ignored (D = 1); small networks.
    "add_thin": lambda d, s, t: AddThin(
        max_time=10.0, n_max=8, steps=4, hidden_dims=16, encoder_layer=1, mix_components=2, seed=s, terminating=t
    ),
    "eventflow": lambda d, s, t: EventFlow(
        t_max=10.0, n_max=8, d_model=16, d_ff=32, n_heads=2, n_layers=2, dropout=0.0, num_steps=3,
        seed=s, terminating=t,
    ),
    "edit_tpp": lambda d, s, t: EditTPP(
        T=10.0, max_len=8, hidden_size=16, num_layers=1, num_heads=2, n_ins_bins=8, n_sub_bins=8,
        num_steps=3, seed=s, terminating=t,
    ),
    "point_set_diffusion": lambda d, s, t: PointSetDiffusion(
        max_time=10.0, n_max=8, mean_count=6.0, steps=4, hidden_dims=16, encoder_layers=1, n_heads=2, ff_dims=32,
        mix_components=2, seed=s, terminating=t,
    ),
    # Marked: honours ``d``.
    "ufm_tpp": lambda d, s, t: UFMTPP(
        num_event_types=d, n_forecast=4, steps=3, embed_dim=8, hidden_size=16, denoiser_width=16, denoiser_layers=2,
        seed=s, terminating=t,
    ),
    "diffusion_tpp": lambda d, s, t: DiffusionTPP(
        num_event_types=d, n_forecast=3, hidden_size=8, generation_steps=3, seed=s, terminating=t,
    ),
}
assert set(_BUILDERS) == set(VALID_MODEL_TYPES), sorted(set(VALID_MODEL_TYPES) ^ set(_BUILDERS))


def create_model(model_type: str, d: int = D, seed: int = SEED, terminating: bool = False):
    """Construct a TPP model by registry name (small test configuration), moved onto :data:`DEVICE`.

    Args:
        model_type: A name from :data:`MODEL_TYPES`.
        d: Number of event types.
        seed: Initialisation seed.
        terminating: If True, each event type can occur at most once per sequence.
    """
    if model_type not in _BUILDERS:
        raise ValueError(f"Unknown model type: {model_type}")
    # Neural encoders/heads init from the GLOBAL torch RNG at construction; pin it here so a given
    # ``seed`` yields reproducible weights regardless of ambient RNG / collection order.
    torch.manual_seed(seed)
    model = _BUILDERS[model_type](d, seed, terminating)

    # Pin the numerical-CI settings the tests rely on: the methods-forced group pins rule +
    # n_points, the rest only n_points (natural rule kept). Closed-form models keep their
    # default (no-op here). Density models (DensityBasedTPP, e.g. intensity_free) have no
    # CIConfig — skip.
    if hasattr(model, "ci_config") and model.ci_config.mode == "numerical":
        if model_type in _CI_METHOD_FORCED_MODEL_TYPES:
            model.ci_config = replace(model.ci_config, n_points=NUMERICAL_CI_POINTS, rule=NUMERICAL_CI_METHOD)
        else:
            model.ci_config = replace(model.ci_config, n_points=NUMERICAL_CI_POINTS)

    return model.to(DEVICE)


def create_model_pair(model_type: str, d: int = D, seed: int = SEED):
    """A (terminating, non-terminating) pair sharing identical parameters.

    Parameters are copied from the terminating model so the two differ only in
    the termination semantics — the basis for the trust-chain comparisons.
    """
    model_term = create_model(model_type, d, seed, terminating=True)
    model_non_term = create_model(model_type, d, seed, terminating=False)
    model_non_term.load_state_dict(model_term.state_dict())
    return model_term, model_non_term


# =============================================================================
# Event-data builders
# =============================================================================


def build_test_data(device: torch.device = DEVICE) -> dict:
    """Standard non-terminating sequences (single, batched, padded, simultaneous)."""
    empty_seq = MVEventData(torch.tensor([]), torch.tensor([], dtype=int)).to(device)

    seq1 = MVEventData(
        torch.tensor([0.2, 0.8, 2.0, 2.3], dtype=float), torch.tensor([0, 0, 1, 0], dtype=int)
    ).to(device)

    seq2 = MVEventData(
        torch.tensor([0.1, 0.5, 1.2, 1.8, 2.5], dtype=float), torch.tensor([1, 0, 1, 0, 1], dtype=int)
    ).to(device)

    # Trailing -1 entries are padding; padding exists only inside a batch.
    padded_times = torch.tensor([0.2, 0.8, 2.0, 2.3, 2.5, 2.8], dtype=float)
    padded_types = torch.tensor([0, 0, 1, 0, -1, -1], dtype=int)

    # Two simultaneous events: types 1 and 2 at t=1.0
    simul_seq = MVEventData(
        torch.tensor([0.2, 1.0, 1.0, 2.3], dtype=float),
        torch.tensor([0, 1, 2, 0], dtype=int),
    ).to(device)

    # A run of three simultaneous events right at the start
    simul_leading_seq = MVEventData(
        torch.tensor([0.5, 0.5, 0.5, 1.5], dtype=float),
        torch.tensor([0, 1, 2, 0], dtype=int),
    ).to(device)

    return {
        "empty_seq": empty_seq,
        "seq1": seq1,
        "seq2": seq2,
        "simul_seq": simul_seq,
        "simul_leading_seq": simul_leading_seq,
        "batch_single": BatchedMVEventData([seq1.time_points], [seq1.event_types]).to(device),
        "batch_multi": BatchedMVEventData(
            [seq1.time_points, seq2.time_points], [seq1.event_types, seq2.event_types]
        ).to(device),
        "empty_batch": BatchedMVEventData([empty_seq.time_points], [empty_seq.event_types]).to(device),
        "padded_batch": BatchedMVEventData([padded_times], [padded_types]).to(device),
        "simul_batch": BatchedMVEventData([simul_seq.time_points], [simul_seq.event_types]).to(device),
        "simul_leading_batch": BatchedMVEventData(
            [simul_leading_seq.time_points], [simul_leading_seq.event_types]
        ).to(device),
        "simul_multi_batch": BatchedMVEventData(
            [simul_seq.time_points, seq1.time_points],
            [simul_seq.event_types, seq1.event_types],
        ).to(device),
    }


def build_terminating_test_data(device: torch.device = DEVICE, d: int = D) -> dict:
    """Sequences for terminating tests (single, partial/full termination, repeated, padded)."""
    empty_seq = MVEventData(torch.tensor([]), torch.tensor([], dtype=torch.long)).to(device)

    single_event = MVEventData(
        torch.tensor([0.5], dtype=torch.float64), torch.tensor([0], dtype=torch.long)
    ).to(device)

    # Partial termination: types 0 and 2 occurred, type 1 still active
    partial_seq = MVEventData(
        torch.tensor([0.5, 1.5], dtype=torch.float64), torch.tensor([0, 2], dtype=torch.long)
    ).to(device)

    # Full termination: all d types occurred
    full_seq = MVEventData(
        torch.tensor([0.3, 0.8, 1.5][:d], dtype=torch.float64),
        torch.tensor(list(range(d)), dtype=torch.long),
    ).to(device)

    # Repeated types: type 0 appears twice
    repeated_seq = MVEventData(
        torch.tensor([0.3, 0.8, 1.2], dtype=torch.float64), torch.tensor([0, 1, 0], dtype=torch.long)
    ).to(device)

    out_of_order_seq = MVEventData(
        torch.tensor([0.4, 0.9, 1.3][:d], dtype=torch.float64),
        torch.tensor([d - 1, 0, d // 2][:d], dtype=torch.long),
    ).to(device)

    batched_padded_seq = BatchedMVEventData(
        [torch.tensor([0.5, 1.5, 2.0, 2.5], dtype=torch.float64)], [torch.tensor([0, 2, -1, -1], dtype=torch.long)]
    ).to(device)
    # event_types [0, 2, -1, -1] already yield real_counts == 2 (derived seq_lengths).

    seq2 = MVEventData(
        torch.tensor([0.2, 0.7, 1.1], dtype=torch.float64),
        torch.tensor([1, 0, 2][:d] if d >= 3 else [1, 0][:d], dtype=torch.long),
    ).to(device)

    return {
        "empty_seq": empty_seq,
        "single_event": single_event,
        "partial_seq": partial_seq,
        "full_seq": full_seq,
        "repeated_seq": repeated_seq,
        "out_of_order_seq": out_of_order_seq,
        "seq2": seq2,
        "empty_batch": BatchedMVEventData([empty_seq.time_points], [empty_seq.event_types]).to(device),
        "single_batch": BatchedMVEventData([single_event.time_points], [single_event.event_types]).to(device),
        "partial_batch": BatchedMVEventData([partial_seq.time_points], [partial_seq.event_types]).to(device),
        "full_batch": BatchedMVEventData([full_seq.time_points], [full_seq.event_types]).to(device),
        "repeated_batch": BatchedMVEventData([repeated_seq.time_points], [repeated_seq.event_types]).to(device),
        "padded_batch": batched_padded_seq,
        "multi_batch": BatchedMVEventData(
            [partial_seq.time_points, seq2.time_points], [partial_seq.event_types, seq2.event_types]
        ).to(device),
    }

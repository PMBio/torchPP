"""Model registry: the single place that defines every ``model_type``.

Each entry maps a ``model_type`` string to its class, a one-line description, its
architecture config class (:mod:`torchpp.training.arch`), a builder (arch config →
model) and the run-name rule used for default save paths. ``VALID_MODEL_TYPES``,
:func:`~torchpp.training.model_factory.create_model` and the test matrix are all
derived from :data:`MODEL_REGISTRY`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from torchpp.modules.nn.attnhp import AttNHPEncoder
from torchpp.modules.nn.encoder import ContTimeLSTMEncoder, GRUEncoder, ODEEncoder
from torchpp.modules.nn.s2p2 import S2P2Encoder, S2P2Head
from torchpp.modules.nn.anhn import ANHNEncoder
from torchpp.modules.nn.sequence_encoders import LocalAttentionEncoder, MambaEncoder
from torchpp.modules.nn.transformer import TransformerConfig, TransformerEncoder
from torchpp.modules.covariates import CovariateBaseline, CovariateEncoder, CovariateField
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
from torchpp.tpp.add_thin import AddThin
from torchpp.tpp.edit_tpp import EditTPP
from torchpp.tpp.eventflow import EventFlow
from torchpp.tpp.point_set_diffusion import PointSetDiffusion
from torchpp.tpp.diffusion_tpp import DiffusionTPP
from torchpp.tpp.ufm_tpp import UFMTPP
from torchpp.tpp.baseline import (
    CovariatePoissonProcess,
    LogLinearPoissonProcess,
    PiecewisePoissonProcess,
    PoissonProcess,
    SplinePoissonProcess,
)
from torchpp.tpp.base_tpp import CIConfig
from torchpp.tpp.hawkes import HawkesProcess
from torchpp.tpp.neural import ANHNProcess, AttNHPProcess, IntensityFreeProcess, NeuralTPP, QuantileTPP
from torchpp.training import arch as A
from torchpp.utils.math import interaction_spline_knot_gaps

if TYPE_CHECKING:
    from torchpp.utils.event_data import DatasetStats


@dataclass
class BuildContext:
    """Everything a builder needs besides the architecture config.

    ``stats`` are the dataset statistics in scaled time units (``None`` without data).
    ``kw`` holds the arguments shared by every model (terminating, seed, time_scale,
    token_roles).
    """

    D: int
    stats: Optional["DatasetStats"]
    kw: dict = field(default_factory=dict)

    @property
    def seed(self) -> Optional[int]:
        return self.kw.get("seed")

    @property
    def kernel_seed(self) -> Optional[int]:
        """Seed of the kernel module: one after the baseline's, so the two draw different weights."""
        return self.seed + 1 if self.seed is not None else None

    @property
    def has_origin(self) -> bool:
        roles = self.kw.get("token_roles")
        return bool(roles is not None and roles.has_origin)

    def baseline_spacing(self, baseline: A.BaselineKnotsConfig) -> float:
        """Uniform baseline knot spacing: extent ``T_factor × sequence_time_p95`` over ``num_knots - 1`` gaps."""
        stats = self.stats
        T = baseline.T_factor * stats.sequence_time_p95 if stats is not None and stats.sequence_time_p95 > 0 else baseline.T_factor
        return T / (baseline.num_knots - 1)

    def knot_gaps(self, section, num_knots: int):
        """Knot gaps over the time since an event: extent ``T_factor × inter_event_time_p95``."""
        stats = self.stats
        T = section.T_factor * stats.inter_event_time_p95 if stats is not None and stats.inter_event_time_p95 > 0 else section.T_factor
        return interaction_spline_knot_gaps(T, num_knots, schedule=section.knot_schedule, power=section.knot_power)


@dataclass(frozen=True)
class ModelSpec:
    """Registry entry for one ``model_type``."""

    cls: type
    description: str
    config_cls: type
    build: Callable[[Any, BuildContext], Any]
    run_name: Callable[[Any], str]
    experimental: bool = False
    family: str = ""
    """Model family: ``"classical"``, ``"neural"`` or ``"generative"``. A test keeps it equal to the
    ``training_preset`` of the built-in YAML model presets; ``train.py`` takes the training preset from the YAML
    ``training_preset``. Empty: inferred from the model class and its architecture config (see
    :func:`infer_family`)."""

    def __post_init__(self) -> None:
        if not self.family:
            try:
                family = infer_family(self.cls, self.config_cls)
            except TypeError:  # an arch config with required fields cannot be instantiated: inspect the class only
                family = "generative" if self.cls.likelihood_kind != "exact" else "classical"
            object.__setattr__(self, "family", family)
        elif self.family not in MODEL_FAMILIES:
            raise ValueError(f"family must be one of {MODEL_FAMILIES}, got {self.family!r}.")


MODEL_FAMILIES = ("classical", "neural", "generative")


def infer_family(cls: type, config_cls: type) -> str:
    """``"generative"`` for models without a likelihood (``likelihood_kind != "exact"``), ``"neural"`` for models whose
    architecture config has a neural encoder or an MLP kernel, else ``"classical"``. An arch config that cannot
    be built without arguments raises ``TypeError``; :class:`ModelSpec` then falls back to ``"classical"``
    (pass ``family=`` to ``register_model`` for another value)."""
    if cls.likelihood_kind != "exact":
        return "generative"
    arch = config_cls()
    if hasattr(arch, "encoder"):
        return "neural"
    kernel = getattr(arch, "kernel", None)
    return "neural" if kernel is not None and hasattr(kernel, "emb_dim") else "classical"


def _transformer_config(enc: A.TransformerEncoderConfig, D: int) -> TransformerConfig:
    return TransformerConfig(
        num_event_types=D, n_layer=enc.n_layers, n_head=enc.n_heads, n_embd=enc.n_embd, dropout=enc.dropout
    )


def _neural_name(head: str, with_bins: bool = False):
    def name(arch):
        tag = f"neural_{arch.encoder.n_layers}l_{arch.encoder.n_embd}d_{head}"
        return f"{tag}_kK{arch.head.num_bins}" if with_bins else tag

    return name


def _gru_encoder(enc, D, has_origin, covariates=None):
    return GRUEncoder(
        num_event_types=D, n_embd=enc.n_embd, num_layers=enc.n_layers, dropout=enc.dropout,
        has_origin=has_origin, covariates=covariates,
    )


def _transformer_encoder(enc, D, has_origin, covariates=None):
    if covariates is not None:
        raise ValueError("The transformer encoder takes no covariates.")
    return TransformerEncoder(_transformer_config(enc, D), has_origin=has_origin)


def _density_family_encoder(enc, D, has_origin, covariates=None):
    """``arch.encoder.type`` ``'gru'`` or ``'transformer'`` of the density models."""
    builders = {"gru": _gru_encoder, "transformer": _transformer_encoder}
    if enc.type not in builders:
        raise ValueError(f"Unknown encoder type '{enc.type}' (expected one of {sorted(builders)}).")
    return builders[enc.type](enc, D, has_origin, covariates)


def _ct_lstm_encoder(enc, D, has_origin, covariates=None):
    return ContTimeLSTMEncoder(num_event_types=D, hidden_dim=enc.hidden_dim, has_origin=has_origin)


def _ode_encoder(enc, D, has_origin, covariates=None):
    return ODEEncoder(
        num_event_types=D,
        hidden_dim=enc.hidden_dim,
        func_hidden=enc.func_hidden,
        func_layers=enc.func_layers,
        max_step=enc.max_step,
        max_steps=enc.max_steps,
        has_origin=has_origin,
    )


def _s2p2_encoder(enc, D, has_origin, covariates=None):
    return S2P2Encoder(
        num_event_types=D,
        hidden_dim=enc.hidden_dim,
        state_dim=enc.state_dim,
        n_layers=enc.n_layers,
        input_dependent=enc.input_dependent,
        act_func=enc.act_func,
        dropout=enc.dropout,
        pre_norm=enc.pre_norm,
        post_norm=enc.post_norm,
        has_origin=has_origin,
    )


def _mamba_encoder(enc, D, has_origin, covariates=None):
    return MambaEncoder(
        num_event_types=D, n_embd=enc.n_embd, n_layers=enc.n_layers, d_state=enc.d_state, d_conv=enc.d_conv,
        expand=enc.expand, delta_mode=enc.delta_mode, zoh=enc.zoh, delta_floor=enc.delta_floor, dropout=enc.dropout,
        has_origin=has_origin,
    )


def _local_attention_encoder(enc, D, has_origin, covariates=None):
    return LocalAttentionEncoder(
        num_event_types=D, n_embd=enc.n_embd, n_layers=enc.n_layers, n_heads=enc.n_heads, window=enc.window,
        dropout=enc.dropout, has_origin=has_origin,
    )


def _anhn_encoder(enc, D, has_origin, covariates=None):
    return ANHNEncoder(num_event_types=D, hidden_dim=enc.hidden_dim)  # no origin column


def _attnhp_encoder(enc, D, has_origin, covariates=None):
    return AttNHPEncoder(
        num_event_types=D,
        d_model=enc.n_embd,
        d_time=enc.time_emb_dim,
        n_layers=enc.n_layers,
        n_head=enc.n_heads,
        dropout=enc.dropout,
        use_norm=enc.use_layer_norm,
        has_origin=has_origin,
    )


#: Encoder constructor by encoder config class (looked up along the config's MRO).
_ENCODER_BUILDERS: dict[type, Callable] = {
    A.IntensityFreeEncoderConfig: _density_family_encoder,
    A.GRUEncoderConfig: _gru_encoder,
    A.CTLSTMEncoderConfig: _ct_lstm_encoder,
    A.ODEEncoderConfig: _ode_encoder,
    A.S2P2EncoderConfig: _s2p2_encoder,
    A.MambaEncoderConfig: _mamba_encoder,
    A.LocalAttentionEncoderConfig: _local_attention_encoder,
    A.ANHNEncoderConfig: _anhn_encoder,
    A.AttNHPEncoderConfig: _attnhp_encoder,
    A.TransformerEncoderConfig: _transformer_encoder,
}


#: Encoder config classes whose encoder accepts ``covariates``; every other builder rejects them.
_COVARIATE_ENCODERS = (A.GRUEncoderConfig, A.IntensityFreeEncoderConfig)


def build_encoder(enc, D: int, has_origin: bool, *, covariates: Optional[CovariateEncoder] = None):
    """Sequence encoder of an arch's encoder config (``arch.encoder``).

    Args:
        enc: An encoder config of :mod:`torchpp.training.arch`; its class selects the encoder.
        D: Number of event types.
        has_origin: Whether the model has an origin column (ignored by encoders without one).
        covariates: Covariate encoder, for the GRU encoder only.

    Returns:
        The constructed :class:`~torchpp.modules.nn.encoder.SequenceEncoder`, with its weights drawn
        from the global RNG at this point (call inside ``seeded_init``).
    """
    for klass in type(enc).__mro__:
        if klass in _ENCODER_BUILDERS:
            if covariates is not None and klass not in _COVARIATE_ENCODERS:
                raise ValueError(f"{klass.__name__} builds an encoder that takes no covariates.")
            return _ENCODER_BUILDERS[klass](enc, D, has_origin, covariates)
    raise ValueError(
        f"No encoder is registered for {type(enc).__name__} (expected one of "
        f"{sorted(k.__name__ for k in _ENCODER_BUILDERS)})."
    )


def _density_encoder(arch, c, model_type):
    enc = arch.encoder
    if enc.type not in ("gru", "transformer"):
        raise ValueError(f"Unknown arch.encoder.type '{enc.type}' for {model_type} (expected 'gru' or 'transformer').")
    return build_encoder(enc, c.D, c.has_origin)


def _intensity_free(arch, c):
    encoder = _density_encoder(arch, c, "intensity_free")
    return IntensityFreeProcess(encoder, num_mix_components=arch.head.num_mix_components, **c.kw)


def _quantile_tpp(arch, c):
    encoder = _density_encoder(arch, c, "quantile_tpp")
    return QuantileTPP(encoder, num_bins=arch.head.num_bins, tail_start=arch.head.tail_start, **c.kw)


def _anhn(arch, c):
    encoder = build_encoder(arch.encoder, c.D, c.has_origin)
    return ANHNProcess(encoder, n_heads=arch.head.n_heads, dropout=arch.head.dropout, **c.kw)


def _cov_gru(arch, c) -> GRUEncoder:
    return build_encoder(arch.encoder, c.D, c.has_origin, covariates=_covariate_encoder(arch, c))


def _cov_intensity_free(arch, c):
    if arch.encoder.type != "gru":
        raise ValueError("cov_intensity_free needs arch.encoder.type 'gru'.")
    return IntensityFreeProcess(_cov_gru(arch, c), num_mix_components=arch.head.num_mix_components, **c.kw)


def _attnhp(arch, c):
    return AttNHPProcess(build_encoder(arch.encoder, c.D, c.has_origin), **c.kw)


def _baseline_kw(arch, c) -> dict:
    return dict(baseline_num_knots=arch.baseline.num_knots, baseline_delta_t=c.baseline_spacing(arch.baseline))


def _baseline_model(cls):
    return lambda arch, c: cls(D=c.D, **_baseline_kw(arch, c), dataset_stats=c.stats, **c.kw)


# --- Hawkes pairings: a baseline module factory and a kernel module factory, each ``(arch, c, link)``. ---


def _constrained_baseline(link) -> bool:
    """A baseline is positive unless a link other than relu follows it."""
    return link is None or link.lower() == "relu"


def _const_baseline(arch, c, link):
    return ConstantBaselineModule(c.D, seed=c.seed, constrained=_constrained_baseline(link), dataset_stats=c.stats)


def _loglinear_baseline(arch, c, link):
    return LogLinearBaselineModule(D=c.D, seed=c.seed, dataset_stats=c.stats)


def _spline_baseline(arch, c, link):
    return SplineBaselineModule(
        c.D, num_knots=arch.baseline.num_knots, delta_t=c.baseline_spacing(arch.baseline), seed=c.seed,
        constrained=_constrained_baseline(link), dataset_stats=c.stats,
    )


def _piecewise_baseline(arch, c, link):
    return PiecewiseConstantBaselineModule(
        c.D, num_knots=arch.baseline.num_knots, delta_t=c.baseline_spacing(arch.baseline), seed=c.seed,
        dataset_stats=c.stats,
    )


def _covariate_const_baseline(arch, c, link):
    return CovariateBaseline(_const_baseline(arch, c, link), _covariate_encoder(arch, c))


def _exp_kernel(arch, c, link):
    return ExpKernelModule(c.D, seed=c.kernel_seed, constrained=link is None, dataset_stats=c.stats)


def _lowrank_exp_kernel(arch, c, link):
    return LowRankExpKernelModule(c.D, arch.kernel.rank, seed=c.kernel_seed, dataset_stats=c.stats)


def _tabulated_kernel(module_cls):
    def make(arch, c, link):
        return module_cls(
            c.D, num_knots=arch.kernel.num_knots, delta_t=c.knot_gaps(arch.kernel, arch.kernel.num_knots),
            seed=c.kernel_seed, constrained=link is None, dataset_stats=c.stats,
        )

    return make


def _mlp_kernel(arch, c, link):
    k = arch.kernel
    return MLPKernelModule(
        c.D, emb_dim=k.emb_dim, time_embd_dim=k.time_emb_dim, n_hidden=k.n_hidden, n_mlp_layers=k.n_layers,
        seed=c.kernel_seed,
    )


def _mlpspline_kernel(arch, c, link):
    k = arch.kernel
    return MLPSplineKernelModule(
        c.D, num_knots=k.num_knots, delta_t=c.knot_gaps(k, k.num_knots), emb_dim=k.emb_dim, n_hidden=k.n_hidden,
        n_mlp_layers=k.n_layers, seed=c.kernel_seed,
    )


def _interval_ci() -> CIConfig:
    """Integration of the pre-link sum of a neural kernel: smooth within an interval and jumping only at events,
    so it is integrated per event-knotted interval (the default of a model with a link is one global window)."""
    return CIConfig("numerical", "interval", "mc_trapezoidal", n_points=100)


def _hawkes(baseline: Callable, kernel: Callable, *, inhibitive: bool = False, ci: Optional[Callable] = None):
    """Builder of a :class:`~torchpp.tpp.hawkes.HawkesProcess` of one baseline and one kernel module.

    With ``inhibitive`` the process applies ``arch.link`` to the sum and its kernels are signed.
    ``ci`` returns the model's default :class:`~torchpp.tpp.base_tpp.CIConfig`.
    """

    def build(arch, c):
        link = arch.link if inhibitive else None
        return HawkesProcess(
            baseline(arch, c, link), kernel(arch, c, link), c.D, link=link,
            ci_config=ci() if ci is not None else None, **c.kw,
        )

    return build


# --- Neural pairings: an encoder from ``arch.encoder`` and one intensity head. ---


def _encoder_head(make_head: Callable, *, covariates: bool = False):
    """Builder of a :class:`~torchpp.tpp.neural.NeuralTPP`: the encoder first, then ``make_head(arch, c, encoder)``
    (the order of the RNG draws defines the initial weights)."""

    def build(arch, c):
        cov = _covariate_encoder(arch, c) if covariates else None
        encoder = build_encoder(arch.encoder, c.D, c.has_origin, covariates=cov)
        return NeuralTPP(encoder, make_head(arch, c, encoder), **c.kw)

    return build


def _knot_gaps(arch, c):
    return c.knot_gaps(arch.head, arch.head.num_bins)


def _poisson_head(arch, c, e):
    return PoissonHead(e.n_embd, c.D)


def _log_linear_head(arch, c, e):
    return LogLinearHead(e.n_embd, c.D)


def _spline_head(arch, c, e):
    h = arch.head
    return SplineHead(e.n_embd, c.D, num_bins=h.num_bins, knot_gaps=_knot_gaps(arch, c), smoothness_reg=h.smoothness_reg)


def _piecewise_constant_head(arch, c, e):
    return PiecewiseConstantHead(e.n_embd, c.D, num_bins=arch.head.num_bins, knot_gaps=_knot_gaps(arch, c))


def _mlp_head(arch, c, e):
    h = arch.head
    return MLPHead(e.n_embd, c.D, n_hidden=h.n_hidden, n_layers=h.n_layers, time_emb_dim=h.time_emb_dim)


def _thp_head(arch, c, e):
    """Also the head of the Mamba and local-attention encoders."""
    return THPHead(e.n_embd, c.D)


def _sahp_head(arch, c, e):
    return SAHPHead(e.n_embd, c.D)


def _ct_lstm_head(arch, c, e):
    return CTLSTMHead(e.hidden_dim, c.D)


def _rmtpp_head(arch, c, e):
    return RMTPPHead(e.n_embd, c.D, w_init=arch.head.w_init)


def _fullynn_head(arch, c, e):
    return FullyNNHead(e.n_embd, c.D, n_hidden=arch.head.n_hidden)


def _ode_head(arch, c, e):
    return ODEHead(e.hidden_dim, c.D, readout=arch.head.readout, readout_hidden=arch.head.readout_hidden)


def _s2p2_head(arch, c, e):
    return S2P2Head(e.n_embd, e.hidden_dim, c.D, bias=arch.head.bias)


def _covariate_encoder(arch, c) -> CovariateEncoder:
    cfg = arch.covariates
    encoder = CovariateEncoder([CovariateField(**f) for f in cfg.fields], standardize=cfg.standardize, missing=cfg.missing)
    if c.stats is not None and c.stats.covariate_mean is not None:
        encoder.fit_standardization(c.stats)
    elif cfg.fields:
        warnings.warn(
            "Covariate model built without covariate statistics (stats disabled or the training "
            "sequences carry no covariates): numeric covariates are not standardised"
            + ("" if c.stats is None else ", and the training data has no covariates to use")
            + ".",
            stacklevel=2,
        )
    return encoder


def _unmarked_extent(arch, c, name: str, *, count_field: str) -> tuple[float, int]:
    """Window end ``T`` (native units) and longest sequence of an unmarked model.

    ``arch.t_max`` and ``arch.<count_field>`` win; otherwise they come from the training
    statistics (the largest observation window and the longest sequence).
    """
    stats = c.stats
    t_max = arch.t_max
    if t_max is None:
        if stats is None or stats.sequence_time_p100 <= 0:
            raise ValueError(f"{name} needs the window end: set arch.t_max or build the model with dataset_stats.")
        t_max = float(f"{stats.sequence_time_p100 * float(c.kw.get('time_scale', 1.0)):.12g}")
    n_max = getattr(arch, count_field)
    if n_max is None:
        if stats is None or stats.max_events_per_sequence <= 0:
            raise ValueError(f"{name} needs the longest sequence: set arch.{count_field} or build with dataset_stats.")
        n_max = int(stats.max_events_per_sequence)
    return float(t_max), int(n_max)


def _generative_kw(c) -> dict:
    """Shared arguments of the generative models, which work in native time units."""
    return {**c.kw, "time_scale": 1.0}


def _add_thin(arch, c):
    t_max, n_max = _unmarked_extent(arch, c, "add_thin", count_field="n_max")
    return AddThin(
        max_time=t_max, n_max=n_max, num_event_types=c.D, steps=arch.steps, hidden_dims=arch.hidden_dims,
        encoder_layer=arch.encoder_layers, classifier_layer=arch.classifier_layers,
        mix_components=arch.mix_components, kernel_size=arch.kernel_size,
        forecast_window=arch.forecast_window, min_history=arch.min_history, min_future=arch.min_future,
        **_generative_kw(c),
    )


def _point_set_diffusion(arch, c):
    t_max, n_max = _unmarked_extent(arch, c, "point_set_diffusion", count_field="n_max")
    mean_count = arch.mean_count
    if mean_count is None:
        if c.stats is None or c.stats.mean_events_per_sequence <= 0:
            raise ValueError("point_set_diffusion needs arch.mean_count or a model built with dataset_stats.")
        mean_count = float(c.stats.mean_events_per_sequence)
    return PointSetDiffusion(
        max_time=t_max, n_max=n_max, mean_count=mean_count, num_event_types=c.D, steps=arch.steps,
        hidden_dims=arch.hidden_dims, encoder_layers=arch.encoder_layers, n_heads=arch.n_heads, ff_dims=arch.ff_dims,
        classifier_layers=arch.classifier_layers, mix_components=arch.mix_components, count_head=arch.count_head,
        backbone=arch.backbone, window=arch.window, **_generative_kw(c),
    )


def _eventflow(arch, c):
    t_max, n_max = _unmarked_extent(arch, c, "eventflow", count_field="n_max")
    return EventFlow(
        t_max=t_max, horizon=arch.horizon, n_max=n_max, d_model=arch.d_model, d_ff=arch.d_ff, n_heads=arch.n_heads,
        n_layers=arch.n_layers, dropout=arch.dropout, count_d_model=arch.count_d_model,
        count_d_ff=arch.count_d_ff, count_n_heads=arch.count_n_heads, count_n_layers=arch.count_n_layers,
        count_dropout=arch.count_dropout, alpha=arch.alpha, sigma=arch.sigma, num_steps=arch.num_steps,
        count_decode=arch.count_decode, count_pool=arch.count_pool, train_target=arch.train_target,
        num_event_types=c.D, **_generative_kw(c),
    )


def _edit_tpp(arch, c):
    t_max, max_len = _unmarked_extent(arch, c, "edit_tpp", count_field="max_len")
    return EditTPP(
        T=t_max, max_len=max_len, num_event_types=c.D, hidden_size=arch.hidden_size, num_layers=arch.num_layers,
        num_heads=arch.num_heads, num_head_layers=arch.num_head_layers, n_ins_bins=arch.n_ins_bins,
        n_sub_bins=arch.n_sub_bins, delta=arch.delta, max_log_lambda=arch.max_log_lambda,
        noise_rate=arch.noise_rate, kappa=arch.kappa, low_discrepancy=arch.low_discrepancy,
        rate_penalty_weight=arch.rate_penalty_weight, num_steps=arch.num_steps,
        sample_batch_size=arch.sample_batch_size, dropout=arch.dropout, ema_beta=arch.ema_beta,
        ema_update_after_step=arch.ema_update_after_step, ema_power=arch.ema_power,
        per_sequence_mean=arch.per_sequence_mean, eval_seed=arch.eval_seed, **_generative_kw(c),
    )


def _iet_scale(arch, c) -> float:
    """``arch.iet_scale``, or the training mean inter-event time (1 without statistics) times the model's ``time_scale``."""
    scale = arch.iet_scale
    if scale is None:
        stats = c.stats
        scale = 1.0 if stats is None or stats.mean_inter_event_time <= 0 else float(stats.mean_inter_event_time)
        scale *= float(c.kw.get("time_scale", 1.0))
    return scale


def _ufm_tpp(arch, c):
    return UFMTPP(
        num_event_types=c.D, n_forecast=arch.n_forecast, steps=arch.steps, embed_dim=arch.embed_dim,
        hidden_size=arch.hidden_size, denoiser_width=arch.denoiser_width, denoiser_layers=arch.denoiser_layers,
        alpha=arch.alpha, base_rate=arch.base_rate, iet_scale=_iet_scale(arch, c), eps_time=arch.eps_time,
        eps_prob=arch.eps_prob, position_embedding=arch.position_embedding, min_context=arch.min_context,
        **_generative_kw(c),
    )


def _diffusion_tpp(arch, c):
    return DiffusionTPP(
        num_event_types=c.D, n_forecast=arch.n_forecast, hidden_size=arch.hidden_size, num_layers=arch.num_layers,
        generation_steps=arch.generation_steps, alpha=arch.alpha,
        detach_embeddings_from_step=arch.detach_embeddings_from_step, detach_decoder=arch.detach_decoder,
        diffusion_loss_weight=arch.diffusion_loss_weight, decoder_loss_weight=arch.decoder_loss_weight,
        embedder_regularizer=arch.embedder_regularizer, clamp_from_step=arch.clamp_from_step,
        max_time_delta=arch.max_time_delta, categorical_noise=arch.categorical_noise, prediction=arch.prediction,
        iet_scale=_iet_scale(arch, c), min_context=arch.min_context, **_generative_kw(c),
    )


def _spec(cls, description, config_cls, build, run_name, experimental=False) -> ModelSpec:
    return ModelSpec(cls, description, config_cls, build, run_name, experimental)


def _K(arch) -> int:
    return arch.baseline.num_knots


def _kK(arch) -> int:
    return arch.kernel.num_knots


MODEL_REGISTRY: dict[str, ModelSpec] = {
    # --- Poisson processes ---
    "poisson": _spec(
        PoissonProcess, "Homogeneous Poisson process", A.IntensityArchConfig,
        lambda arch, c: PoissonProcess(D=c.D, dataset_stats=c.stats, **c.kw),
        lambda arch: "const_poisson",
    ),
    "loglinear_poisson": _spec(
        LogLinearPoissonProcess, "Log-linear Poisson process", A.IntensityArchConfig,
        lambda arch, c: LogLinearPoissonProcess(D=c.D, dataset_stats=c.stats, **c.kw),
        lambda arch: "loglinear_poisson",
    ),
    "spline_poisson": _spec(
        SplinePoissonProcess, "Spline Poisson process", A.SplineBaselineArchConfig,
        _baseline_model(SplinePoissonProcess),
        lambda arch: f"spline_K{_K(arch)}_poisson",
    ),
    "piecewise_poisson": _spec(
        PiecewisePoissonProcess, "Piecewise-constant Poisson process", A.SplineBaselineArchConfig,
        _baseline_model(PiecewisePoissonProcess),
        lambda arch: f"piecewise_K{_K(arch)}_poisson",
    ),
    # --- Hawkes processes (additive, positive kernels) ---
    "const_exp_hawkes": _spec(
        HawkesProcess, "Hawkes process, constant baseline + exponential kernel",
        A.HawkesPenaltyArchConfig,
        _hawkes(_const_baseline, _exp_kernel),
        lambda arch: "const_exp_hawkes",
    ),
    "loglinear_exp_hawkes": _spec(
        HawkesProcess, "Hawkes process, log-linear baseline + exponential kernel",
        A.IntensityArchConfig,
        _hawkes(_loglinear_baseline, _exp_kernel),
        lambda arch: "loglinear_exp_hawkes",
    ),
    "spline_exp_hawkes": _spec(
        HawkesProcess, "Hawkes process, spline baseline + exponential kernel",
        A.SplineBaselineArchConfig,
        _hawkes(_spline_baseline, _exp_kernel),
        lambda arch: f"spline_K{_K(arch)}_exp_hawkes",
    ),
    "piecewise_exp_hawkes": _spec(
        HawkesProcess, "Hawkes process, piecewise-constant baseline + exponential kernel",
        A.SplineBaselineArchConfig,
        _hawkes(_piecewise_baseline, _exp_kernel),
        lambda arch: f"piecewise_K{_K(arch)}_exp_hawkes",
    ),
    "const_spline_hawkes": _spec(
        HawkesProcess, "Hawkes process, constant baseline + spline kernel",
        A.SplineKernelArchConfig,
        _hawkes(_const_baseline, _tabulated_kernel(SplineKernelModule)),
        lambda arch: f"const_spline_kK{_kK(arch)}_hawkes",
    ),
    "const_piecewise_hawkes": _spec(
        HawkesProcess, "Hawkes process, constant baseline + piecewise-constant kernel",
        A.SplineKernelArchConfig,
        _hawkes(_const_baseline, _tabulated_kernel(PiecewiseConstantKernelModule)),
        lambda arch: f"const_piecewise_kK{_kK(arch)}_hawkes",
    ),
    "spline_spline_hawkes": _spec(
        HawkesProcess, "Hawkes process, spline baseline + spline kernel",
        A.SplineBaselineSplineKernelArchConfig,
        _hawkes(_spline_baseline, _tabulated_kernel(SplineKernelModule)),
        lambda arch: f"spline_K{_K(arch)}_spline_kK{_kK(arch)}_hawkes",
    ),
    # --- Inhibitive Hawkes processes (signed kernels, positivity applied to the sum) ---
    "inhibitive_const_exp_hawkes": _spec(
        HawkesProcess, "Inhibitive Hawkes process, constant baseline + exponential kernel",
        A.InhibitiveArchConfig,
        _hawkes(_const_baseline, _exp_kernel, inhibitive=True),
        lambda arch: f"inhibitive_{arch.link}_const_exp_hawkes",
    ),
    "inhibitive_spline_exp_hawkes": _spec(
        HawkesProcess, "Inhibitive Hawkes process, spline baseline + exponential kernel",
        A.InhibitiveSplineBaselineArchConfig,
        _hawkes(_spline_baseline, _exp_kernel, inhibitive=True),
        lambda arch: f"inhibitive_{arch.link}_spline_K{_K(arch)}_exp_hawkes",
    ),
    "inhibitive_spline_spline_hawkes": _spec(
        HawkesProcess, "Inhibitive Hawkes process, spline baseline + spline kernel",
        A.InhibitiveSplineSplineArchConfig,
        _hawkes(_spline_baseline, _tabulated_kernel(SplineKernelModule), inhibitive=True),
        lambda arch: f"inhibitive_{arch.link}_spline_K{_K(arch)}_spline_kK{_kK(arch)}_hawkes",
    ),
    "inhibitive_spline_mlp_hawkes": _spec(
        HawkesProcess, "Inhibitive Hawkes process, spline baseline + MLP kernel (experimental)",
        A.InhibitiveMLPKernelArchConfig,
        _hawkes(_spline_baseline, _mlp_kernel, inhibitive=True, ci=_interval_ci),
        lambda arch: f"inhibitive_{arch.link}_spline_K{_K(arch)}_mlp_hawkes",
        experimental=True,
    ),
    "inhibitive_spline_mlpspline_hawkes": _spec(
        HawkesProcess, "Inhibitive Hawkes process, spline baseline + MLP-predicted spline kernel (experimental)",
        A.InhibitiveMLPSplineKernelArchConfig,
        _hawkes(_spline_baseline, _mlpspline_kernel, inhibitive=True, ci=_interval_ci),
        lambda arch: f"inhibitive_{arch.link}_spline_K{_K(arch)}_mlpspline_kK{_kK(arch)}_hawkes",
        experimental=True,
    ),
    # --- Neural TPPs: shared transformer encoder + intensity head ---
    "neural_poisson": _spec(
        NeuralTPP, "Neural TPP, constant intensity per interval", A.NeuralArchConfig,
        _encoder_head(_poisson_head),
        _neural_name("poisson"),
    ),
    "neural_log_linear": _spec(
        NeuralTPP, "Neural TPP, log-linear intensity per interval", A.NeuralArchConfig,
        _encoder_head(_log_linear_head),
        _neural_name("log_linear"),
    ),
    "neural_spline": _spec(
        NeuralTPP, "Neural TPP, linear-spline intensity per interval", A.NeuralSplineArchConfig,
        _encoder_head(_spline_head),
        _neural_name("spline", with_bins=True),
    ),
    "neural_mlp": _spec(
        NeuralTPP, "Neural TPP, MLP intensity of the elapsed time", A.NeuralMLPArchConfig,
        _encoder_head(_mlp_head),
        _neural_name("mlp"),
    ),
    "neural_piecewise_constant": _spec(
        NeuralTPP, "Neural TPP, piecewise-constant intensity per interval", A.NeuralPiecewiseArchConfig,
        _encoder_head(_piecewise_constant_head),
        _neural_name("piecewise_constant"),
    ),
    # --- Published neural architectures ---
    "thp": _spec(
        NeuralTPP, "Transformer Hawkes Process (Zuo et al., 2020)", A.NeuralArchConfig,
        _encoder_head(_thp_head),
        lambda arch: f"transformer_{arch.encoder.n_layers}l_{arch.encoder.n_embd}d_thp",
    ),
    "sahp": _spec(
        NeuralTPP, "Self-Attentive Hawkes Process (Zhang et al., 2020)", A.NeuralArchConfig,
        _encoder_head(_sahp_head),
        lambda arch: f"transformer_{arch.encoder.n_layers}l_{arch.encoder.n_embd}d_sahp",
    ),
    "intensity_free": _spec(
        IntensityFreeProcess, "IntensityFree, log-normal mixture (Shchur et al., 2020)", A.IntensityFreeArchConfig,
        _intensity_free, lambda arch: "intensity_free",
    ),
    "quantile_tpp": _spec(
        QuantileTPP, "Quantile TPP, rational-quadratic spline quantile function (Ben Taieb, 2022)", A.QuantileArchConfig,
        _quantile_tpp, lambda arch: f"quantile_tpp_{arch.head.num_bins}bins",
    ),
    "nhp": _spec(
        NeuralTPP, "Neural Hawkes Process, continuous-time LSTM (Mei & Eisner, 2017)", A.NHPArchConfig,
        _encoder_head(_ct_lstm_head),
        lambda arch: "nhp",
    ),
    "rmtpp": _spec(
        NeuralTPP, "Recurrent Marked TPP, GRU + exponential rate (Du et al., 2016)", A.RMTPPArchConfig,
        _encoder_head(_rmtpp_head),
        lambda arch: f"rmtpp_{arch.encoder.n_layers}l_{arch.encoder.n_embd}d",
    ),
    "fullynn": _spec(
        NeuralTPP, "FullyNN, monotone neural cumulative intensity (Omi et al., 2019)", A.FullyNNArchConfig,
        _encoder_head(_fullynn_head),
        lambda arch: f"fullynn_{arch.encoder.n_layers}l_{arch.encoder.n_embd}d",
    ),
    "attnhp": _spec(
        AttNHPProcess, "Attentive Neural Hawkes Process (Yang et al., 2022)", A.AttNHPArchConfig,
        _attnhp, lambda arch: "attnhp",
    ),
    "odetpp": _spec(
        NeuralTPP, "Neural-ODE TPP, latent state flowing between events with GRU jumps (experimental)", A.ODETPPArchConfig,
        _encoder_head(_ode_head),
        lambda arch: f"odetpp_{arch.encoder.hidden_dim}d",
        experimental=True,
    ),
    "s2p2": _spec(
        NeuralTPP, "State-space point process, deep latent linear Hawkes layers (Chang et al., 2025) (experimental)", A.S2P2ArchConfig,
        _encoder_head(_s2p2_head),
        lambda arch: f"s2p2_{arch.encoder.n_layers}l_{arch.encoder.state_dim}p",
        experimental=True,
    ),
    "mamba_hawkes": _spec(
        NeuralTPP, "Mamba Hawkes Process, selective state-space encoder + THP intensity (Dai et al., 2024)", A.MambaHawkesArchConfig,
        _encoder_head(_thp_head),
        lambda arch: f"mamba_hawkes_{arch.encoder.n_layers}l_{arch.encoder.n_embd}d",
    ),
    "local_thp": _spec(
        NeuralTPP, "THP intensity on a sliding-window (local) attention encoder, linear cost in the sequence length", A.LocalTHPArchConfig,
        _encoder_head(_thp_head),
        lambda arch: f"local_thp_{arch.encoder.n_layers}l_{arch.encoder.n_embd}d_w{arch.encoder.window}",
    ),
    "anhn": _spec(
        ANHNProcess, "Attentive Neural Hawkes Network, attention-weighted Hawkes sums (Xue et al., 2021) (experimental)",
        A.ANHNArchConfig, _anhn, lambda arch: f"anhn_{arch.encoder.hidden_dim}d", experimental=True,
    ),
    # --- covariate-aware models (static covariates scale the baseline) ---
    "cov_poisson": _spec(
        CovariatePoissonProcess, "Cox-type Poisson process, constant rate scaled by exp(x . beta)",
        A.CovariateArchConfig,
        lambda arch, c: CovariatePoissonProcess(
            D=c.D, covariates=_covariate_encoder(arch, c), dataset_stats=c.stats, **c.kw
        ),
        lambda arch: "cov_poisson",
    ),
    "cov_const_exp_hawkes": _spec(
        HawkesProcess, "Hawkes process, covariate-scaled constant baseline + exponential kernel",
        A.CovariateArchConfig,
        _hawkes(_covariate_const_baseline, _exp_kernel),
        lambda arch: "cov_const_exp_hawkes",
    ),
    "cov_rmtpp": _spec(
        NeuralTPP, "RMTPP on a GRU whose initial state is set by static covariates (experimental)", A.CovariateRMTPPArchConfig,
        _encoder_head(_rmtpp_head, covariates=True),
        lambda arch: f"cov_rmtpp_{arch.encoder.n_layers}l_{arch.encoder.n_embd}d",
        experimental=True,
    ),
    "cov_intensity_free": _spec(
        IntensityFreeProcess, "IntensityFree on a GRU whose initial state is set by static covariates (experimental)",
        A.CovariateIntensityFreeArchConfig, _cov_intensity_free, lambda arch: "cov_intensity_free", experimental=True,
    ),
    "lowrank_exp_hawkes": _spec(
        HawkesProcess, "Hawkes process for many event types, constant baseline + non-negative low-rank exponential kernel (experimental)",
        A.LowRankKernelArchConfig,
        _hawkes(_const_baseline, _lowrank_exp_kernel),
        lambda arch: f"lowrank_r{arch.kernel.rank}_exp_hawkes",
        experimental=True,
    ),
    # --- Generative (non-autoregressive) models; unmarked, no likelihood ---
    "add_thin": _spec(
        AddThin, "Add-Thin diffusion for unmarked TPPs (Lüdke et al., 2023; generative, experimental)",
        A.AddThinArchConfig, _add_thin, lambda arch: f"add_thin_{arch.steps}s_{arch.hidden_dims}d",
        experimental=True,
    ),
    "eventflow": _spec(
        EventFlow, "EventFlow flow matching for unmarked TPPs (Kerrigan et al., 2026; generative, experimental)",
        A.EventFlowArchConfig, _eventflow, lambda arch: f"eventflow_{arch.n_layers}l_{arch.d_model}d",
        experimental=True,
    ),
    "edit_tpp": _spec(
        EditTPP, "EdiTPP edit-based flow matching for unmarked TPPs (Lüdke et al., 2026; generative, experimental)",
        A.EditTPPArchConfig, _edit_tpp, lambda arch: f"edit_tpp_{arch.num_layers}l_{arch.hidden_size}d",
        experimental=True,
    ),
    "point_set_diffusion": _spec(
        PointSetDiffusion,
        "Point Set Diffusion for unmarked TPPs (Lüdke et al., ICLR 2025; generative, experimental, reimplemented from the paper)",
        A.PointSetDiffusionArchConfig, _point_set_diffusion,
        lambda arch: f"point_set_diffusion_{arch.steps}s_{arch.hidden_dims}d", experimental=True,
    ),
    "ufm_tpp": _spec(
        UFMTPP, "UFM-TPP flow matching, marked fixed-count forecasting (Shou, 2025; generative, experimental, "
        "reimplemented from the paper)",
        A.UFMTPPArchConfig, _ufm_tpp, lambda arch: f"ufm_tpp_{arch.n_forecast}n_{arch.hidden_size}d",
        experimental=True,
    ),
    "diffusion_tpp": _spec(
        DiffusionTPP, "Diffusion TPP, marked fixed-count forecasting (after HoTPP's diffusion; generative, experimental)",
        A.DiffusionTPPArchConfig, _diffusion_tpp,
        lambda arch: f"diffusion_tpp_{arch.n_forecast}n_{arch.hidden_size}d", experimental=True,
    ),
}

MODEL_ALIASES: dict[str, str] = {"hawkes": "const_exp_hawkes"}
"""Short names accepted wherever a ``model_type`` is expected."""

VALID_MODEL_TYPES: list[str] = list(MODEL_REGISTRY)


def resolve_model_type(model_type: str) -> str:
    """Canonical ``model_type`` for a registered name or alias; raises ``ValueError`` otherwise."""
    name = MODEL_ALIASES.get(model_type, model_type)
    if name not in MODEL_REGISTRY:
        valid = ", ".join(VALID_MODEL_TYPES + list(MODEL_ALIASES))
        raise ValueError(f"Unknown model_type '{model_type}'. Valid choices: {valid}")
    return name


def register_model(
    name: str,
    cls: Optional[type] = None,
    *,
    build: Optional[Callable[[Any, BuildContext], Any]] = None,
    config_cls: Optional[type] = None,
    description: str = "",
    run_name: Optional[Callable[[Any], str]] = None,
    experimental: bool = False,
    aliases: tuple = (),
    family: Optional[str] = None,
):
    """Register a model class under ``model_type`` ``name``; usable as a class decorator.

    Once registered, the model works with :func:`~torchpp.training.model_factory.create_model`,
    the command line (``model_type=name``; import the defining module with
    ``model_module=...``) and checkpoints.

    Args:
        name: The new ``model_type``.
        cls: A :class:`~torchpp.tpp.base_tpp.TemporalPointProcess` subclass. Omit it to use
            ``register_model`` as a decorator.
        build: ``build(arch, ctx) -> model``. Default: ``cls(ctx.D, **ctx.kw)``, where
            ``ctx.kw`` holds ``terminating``, ``seed``, ``time_scale`` and ``token_roles``.
        config_cls: The model's architecture dataclass (fields read by ``build``); it should
            subclass :class:`~torchpp.training.arch.IntensityArchConfig` (intensity-based models)
            or :class:`~torchpp.training.arch.ArchConfig`. Default: the matching base, i.e. only
            the shared fields.
        description: One-line description.
        run_name: ``run_name(arch) -> str`` for default save paths. Default: ``name``.
        experimental: Mark the model as experimental.
        aliases: Further names accepted for this ``model_type``.
        family: ``"classical"``, ``"neural"`` or ``"generative"``; ``train.py`` takes its
            training preset from the model YAML. Default: inferred (a generative class is ``"generative"``; an
            architecture config with an ``encoder`` field or an MLP kernel is ``"neural"``; otherwise
            ``"classical"``).

    Example:
        >>> @register_model("my_poisson", description="Poisson with a custom prior")
        ... class MyPoisson(PoissonProcess):
        ...     pass
    """
    from torchpp.tpp.base_tpp import TemporalPointProcess

    def register(model_cls):
        if not (isinstance(model_cls, type) and issubclass(model_cls, TemporalPointProcess)):
            raise TypeError(f"register_model expects a TemporalPointProcess subclass, got {model_cls!r}.")
        for key in (name, *aliases):
            if key in MODEL_REGISTRY or key in MODEL_ALIASES:
                raise ValueError(f"model_type '{key}' is already registered.")
        from torchpp.tpp.base_tpp import IntensityBasedTPP

        builder = build if build is not None else (lambda arch, c: model_cls(c.D, **c.kw))
        default_cfg = A.IntensityArchConfig if issubclass(model_cls, IntensityBasedTPP) else A.ArchConfig
        MODEL_REGISTRY[name] = ModelSpec(
            model_cls,
            description or model_cls.__name__,
            config_cls if config_cls is not None else default_cfg,
            builder,
            run_name if run_name is not None else (lambda arch: name),
            experimental=experimental,
            family=family or "",
        )
        VALID_MODEL_TYPES.append(name)
        for alias in aliases:
            MODEL_ALIASES[alias] = name
        return model_cls

    return register(cls) if cls is not None else register

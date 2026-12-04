"""Per-model architecture configs.

Every ``model_type`` declares its own architecture dataclass in the registry
(:attr:`~torchpp.training.registry.ModelSpec.config_cls`). The fields shared by all
models sit at the top level (``seed``, ``sampling`` and, for intensity-based models,
``ci``); the components a model is built from have their own sections::

    arch:
      seed: 0
      baseline: {num_knots: 20, T_factor: 1.0}          # spline / piecewise baselines
      kernel:   {num_knots: 8, T_factor: 5.0}           # spline / piecewise / MLP kernels
      encoder:  {n_layers: 2, n_heads: 2, n_embd: 32}   # neural models
      head:     {num_bins: 10}                           # neural intensity heads

A field the selected model does not have raises a ``ValueError`` that lists the valid ones.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

from torchpp.training._schema import ConfigError, check_type, did_you_mean, rename_deprecated_key


# ---------------------------------------------------------------------------
# Component sections
# ---------------------------------------------------------------------------


@dataclass
class BaselineKnotsConfig:
    """Spline or piecewise-constant baseline."""

    num_knots: int = 5
    T_factor: float = 1.0
    """Extent = ``T_factor × sequence_time_p95`` of the training data (absolute extent
    without dataset statistics). Knots are uniform."""


@dataclass
class KernelKnotsConfig:
    """Spline or piecewise-constant kernel over the time since the triggering event."""

    num_knots: int = 4
    T_factor: float = 5.0
    """Extent = ``T_factor × inter_event_time_p95`` of the training data (absolute extent
    without dataset statistics)."""
    knot_schedule: str = "geometric"
    """``uniform`` (equidistant over [0, T]) or ``geometric`` (x_k = T·(k/(K-1))^p, denser near 0)."""
    knot_power: float = 2.0
    """Exponent p of the geometric schedule."""


@dataclass
class MLPKernelConfig:
    """MLP kernel over [type embedding; time embedding of the lag]."""

    emb_dim: int = 32
    time_emb_dim: int = 32
    n_hidden: int = 64
    n_layers: int = 2


@dataclass
class MLPSplineKernelConfig(KernelKnotsConfig):
    """Spline kernel whose knot heights an MLP predicts from the type pair."""

    emb_dim: int = 32
    n_hidden: int = 64
    n_layers: int = 2


@dataclass
class TransformerEncoderConfig:
    """The shared causal transformer encoder."""

    n_layers: int = 4
    n_heads: int = 4
    n_embd: int = 64
    dropout: float = 0.1


@dataclass
class IntensityFreeEncoderConfig(TransformerEncoderConfig):
    """History encoder of IntensityFree; ``n_heads`` applies to the transformer only."""

    type: str = "gru"
    """``gru`` (as in Shchur et al.) or ``transformer`` (the shared TorchPP encoder)."""


@dataclass
class CTLSTMEncoderConfig:
    """Continuous-time LSTM encoder of NHP."""

    hidden_dim: int = 64
    bos_event: bool = True
    """With an origin, feed a ``<bos>`` event to the cell at time 0 (Mei & Eisner), so that the intensity
    before the first event decays from a learned state. ``False`` starts from the all-zero state with a constant
    intensity until the first event. Checkpoints saved without this field load with ``False``."""


@dataclass
class GRUEncoderConfig:
    """GRU history encoder."""

    n_embd: int = 32
    """Hidden size of the GRU and of the type embedding."""
    n_layers: int = 1
    dropout: float = 0.0


@dataclass
class RMTPPHeadConfig:
    """RMTPP head."""

    w_init: float = 0.1
    """Initial value of the shared time slope ``w``."""


@dataclass
class FullyNNHeadConfig:
    """FullyNN head."""

    n_hidden: int = 32
    """Width of the monotone cumulative-intensity network per type."""


@dataclass
class AttNHPEncoderConfig(TransformerEncoderConfig):
    """Attention encoder of AttNHP; ``n_embd`` is its model width."""

    time_emb_dim: int = 16
    """Size of the sinusoidal temporal embedding."""
    use_layer_norm: bool = False
    """Apply LayerNorm after each attention layer."""


@dataclass
class BinsHeadConfig:
    """Knots (or bins) of a neural head over the time since the last event."""

    num_bins: int = 4
    T_factor: float = 5.0
    """Extent = ``T_factor × inter_event_time_p95`` of the training data."""
    knot_schedule: str = "geometric"
    knot_power: float = 2.0


@dataclass
class SplineHeadConfig(BinsHeadConfig):
    """Linear-spline head of ``neural_spline``."""

    smoothness_reg: float = 0.0
    """Weight of the penalty on second differences of the knot heights; 0 disables it."""


@dataclass
class MLPHeadConfig:
    """MLP head of ``neural_mlp``."""

    n_hidden: int = 128
    n_layers: int = 2
    time_emb_dim: Optional[int] = None
    """Time-embedding size; None → the encoder's ``n_embd``."""


@dataclass
class MixtureHeadConfig:
    """Log-normal mixture head of IntensityFree."""

    num_mix_components: int = 8


@dataclass
class RQSplineHeadConfig:
    """Spline quantile head of the quantile TPP."""

    num_bins: int = 8
    """Rational-quadratic bins of the quantile function."""
    tail_start: float = 0.95
    """Probability level where the spline hands over to the exponential tail."""


# ---------------------------------------------------------------------------
# Model configs
# ---------------------------------------------------------------------------


@dataclass
class ArchConfig:
    """Fields every model has. Also the config of models without further settings."""

    seed: Optional[int] = None
    """Seed for parameter initialisation. None → randomised at startup by train.py."""
    sampling: Dict[str, Any] = field(default_factory=dict)
    """Overrides of the model's ``SamplingConfig`` fields, e.g. ``{mode: thinning}``."""


@dataclass
class IntensityArchConfig(ArchConfig):
    """Fields of every intensity-based model."""

    ci: Dict[str, Any] = field(default_factory=dict)
    """Overrides of the model's ``CIConfig`` fields, e.g. ``{n_points: 200, rule: trapezoidal}``.
    Models with a numerical cumulative intensity use ``n_points: 100`` unless set here."""


@dataclass
class HawkesPenaltyArchConfig(IntensityArchConfig):
    """Fields of Hawkes models with a penalisable excitation matrix."""

    structure_penalty: Dict[str, Any] = field(default_factory=dict)
    """Arguments of ``set_structure_penalty``, e.g. ``{kind: l1, lam: 0.02, exclude_diagonal: true}``.
    Empty: no penalty."""


@dataclass
class SplineBaselineArchConfig(IntensityArchConfig):
    baseline: BaselineKnotsConfig = field(default_factory=BaselineKnotsConfig)


@dataclass
class SplineKernelArchConfig(IntensityArchConfig):
    kernel: KernelKnotsConfig = field(default_factory=KernelKnotsConfig)


@dataclass
class SplineBaselineSplineKernelArchConfig(IntensityArchConfig):
    baseline: BaselineKnotsConfig = field(default_factory=BaselineKnotsConfig)
    kernel: KernelKnotsConfig = field(default_factory=KernelKnotsConfig)


@dataclass
class InhibitiveArchConfig(IntensityArchConfig):
    link: str = "softplus"
    """Positivity map applied to baseline + kernel sum: ``softplus``, ``relu`` or ``exp``."""


@dataclass
class InhibitiveSplineBaselineArchConfig(InhibitiveArchConfig):
    baseline: BaselineKnotsConfig = field(default_factory=BaselineKnotsConfig)


@dataclass
class InhibitiveSplineSplineArchConfig(InhibitiveArchConfig):
    baseline: BaselineKnotsConfig = field(default_factory=BaselineKnotsConfig)
    kernel: KernelKnotsConfig = field(default_factory=KernelKnotsConfig)


@dataclass
class InhibitiveMLPKernelArchConfig(InhibitiveArchConfig):
    baseline: BaselineKnotsConfig = field(default_factory=BaselineKnotsConfig)
    kernel: MLPKernelConfig = field(default_factory=MLPKernelConfig)


@dataclass
class InhibitiveMLPSplineKernelArchConfig(InhibitiveArchConfig):
    baseline: BaselineKnotsConfig = field(default_factory=BaselineKnotsConfig)
    kernel: MLPSplineKernelConfig = field(default_factory=MLPSplineKernelConfig)


@dataclass
class LowRankKernelConfig:
    """Non-negative low-rank branching matrix ``alpha = U V^T``."""

    rank: int = 8
    """Number of factors ``r``; parameters grow as ``2 D r``."""


@dataclass
class LowRankKernelArchConfig(HawkesPenaltyArchConfig):
    kernel: LowRankKernelConfig = field(default_factory=LowRankKernelConfig)


@dataclass
class NeuralArchConfig(IntensityArchConfig):
    """Transformer encoder with a head that has no settings."""

    encoder: TransformerEncoderConfig = field(default_factory=TransformerEncoderConfig)


@dataclass
class NeuralSplineArchConfig(NeuralArchConfig):
    head: SplineHeadConfig = field(default_factory=SplineHeadConfig)


@dataclass
class NeuralPiecewiseArchConfig(NeuralArchConfig):
    head: BinsHeadConfig = field(default_factory=BinsHeadConfig)


@dataclass
class NeuralMLPArchConfig(NeuralArchConfig):
    head: MLPHeadConfig = field(default_factory=MLPHeadConfig)


@dataclass
class IntensityFreeArchConfig(ArchConfig):
    encoder: IntensityFreeEncoderConfig = field(default_factory=IntensityFreeEncoderConfig)
    head: MixtureHeadConfig = field(default_factory=MixtureHeadConfig)


@dataclass
class QuantileArchConfig(ArchConfig):
    encoder: IntensityFreeEncoderConfig = field(default_factory=IntensityFreeEncoderConfig)
    head: RQSplineHeadConfig = field(default_factory=RQSplineHeadConfig)


@dataclass
class NHPArchConfig(IntensityArchConfig):
    encoder: CTLSTMEncoderConfig = field(default_factory=CTLSTMEncoderConfig)


@dataclass
class RMTPPArchConfig(IntensityArchConfig):
    encoder: GRUEncoderConfig = field(default_factory=GRUEncoderConfig)
    head: RMTPPHeadConfig = field(default_factory=RMTPPHeadConfig)


@dataclass
class FullyNNArchConfig(IntensityArchConfig):
    encoder: GRUEncoderConfig = field(default_factory=GRUEncoderConfig)
    head: FullyNNHeadConfig = field(default_factory=FullyNNHeadConfig)


@dataclass
class AttNHPArchConfig(IntensityArchConfig):
    encoder: AttNHPEncoderConfig = field(default_factory=AttNHPEncoderConfig)


@dataclass
class ODEEncoderConfig:
    """Neural-ODE encoder of ``odetpp``."""

    hidden_dim: int = 32
    """State width."""
    func_hidden: int = 64
    """Hidden width of the dynamics MLP."""
    func_layers: int = 2
    """Hidden layers of the dynamics MLP."""
    max_step: float = 0.25
    """Target RK4 step in scaled time."""
    max_steps: int = 32
    """Cap on RK4 steps per interval; longer gaps use coarser steps."""


@dataclass
class ODEHeadConfig:
    """Readout of ``odetpp``."""

    readout: str = "linear"
    """``linear`` or ``mlp`` (one hidden layer)."""
    readout_hidden: int = 64
    """Hidden width of the ``mlp`` readout."""


@dataclass
class ODETPPArchConfig(IntensityArchConfig):
    encoder: ODEEncoderConfig = field(default_factory=ODEEncoderConfig)
    head: ODEHeadConfig = field(default_factory=ODEHeadConfig)


@dataclass
class S2P2EncoderConfig:
    """State-space encoder of ``s2p2``."""

    hidden_dim: int = 32
    """Width of the residual stream and the event-type embedding."""
    state_dim: int = 32
    """Width of each layer's complex state."""
    n_layers: int = 2
    """Number of latent linear Hawkes layers."""
    input_dependent: bool = False
    """Input-dependent decay rates."""
    act_func: str = "full_glu"
    """``full_glu`` or ``gelu``."""
    dropout: float = 0.0
    """Dropout inside the activation blocks."""
    pre_norm: bool = True
    """Layer-normalise the input of each layer above the first."""
    post_norm: bool = False
    """Layer-normalise each layer's output."""


@dataclass
class S2P2HeadConfig:
    """Readout of ``s2p2``."""

    bias: bool = True
    """Bias of the linear readout."""


@dataclass
class S2P2ArchConfig(IntensityArchConfig):
    encoder: S2P2EncoderConfig = field(default_factory=S2P2EncoderConfig)
    head: S2P2HeadConfig = field(default_factory=S2P2HeadConfig)


@dataclass
class MambaEncoderConfig:
    """Selective state-space encoder of ``mamba_hawkes``."""

    n_embd: int = 32
    """Width of the type embedding and of the output."""
    n_layers: int = 2
    d_state: int = 16
    """State size per channel."""
    d_conv: int = 4
    """Kernel of the causal depthwise convolution."""
    expand: int = 2
    """Inner width is ``expand * n_embd``."""
    delta_mode: str = "time"
    """Step size of the state-space layers: ``time`` (the inter-event time, as in the Mamba Hawkes Process),
    ``selective`` (input-dependent, plus a log inter-event-time input) or ``time_selective``."""
    zoh: bool = True
    """Zero-order-hold discretisation of the input term."""
    delta_floor: str = "learned"
    """``learned`` adds a learned positive floor to the step size so that simultaneous events (``dt = 0``) enter the
    state; ``none`` is the paper's step size, which ignores them."""
    dropout: float = 0.0


@dataclass
class MambaHawkesArchConfig(IntensityArchConfig):
    encoder: MambaEncoderConfig = field(default_factory=MambaEncoderConfig)


@dataclass
class LocalAttentionEncoderConfig(TransformerEncoderConfig):
    """Sliding-window attention encoder of ``local_thp``; ``n_embd`` is even."""

    n_layers: int = 2
    n_embd: int = 32
    window: int = 32
    """Number of preceding events each position attends to."""
    dropout: float = 0.0


@dataclass
class LocalTHPArchConfig(IntensityArchConfig):
    encoder: LocalAttentionEncoderConfig = field(default_factory=LocalAttentionEncoderConfig)


@dataclass
class ANHNEncoderConfig:
    """LSTM encoder of ``anhn``."""

    hidden_dim: int = 32
    """Event-type embedding and LSTM width."""


@dataclass
class ANHNHeadConfig:
    """Attentive Hawkes readout of ``anhn``."""

    n_heads: int = 2
    """Attention heads (divide ``hidden_dim``); their weights are summed."""
    dropout: float = 0.0
    """Dropout on the attention weights."""


@dataclass
class ANHNArchConfig(IntensityArchConfig):
    encoder: ANHNEncoderConfig = field(default_factory=ANHNEncoderConfig)
    head: ANHNHeadConfig = field(default_factory=ANHNHeadConfig)


@dataclass
class CovariatesConfig:
    """Static covariates of a covariate-aware model (see :class:`~torchpp.modules.covariates.CovariateEncoder`)."""

    fields: list[dict] = field(default_factory=list)
    """One mapping per covariate: ``{name, kind: numeric|categorical, dim, num_categories}``."""
    standardize: bool = True
    """Standardise numeric covariates with the training-data mean and std."""
    missing: str = "error"
    """``error`` raises on NaN covariates; ``zero`` replaces a numeric NaN by 0 (the stored mean when ``standardize`` is on) and a missing category by the all-zero row."""


@dataclass
class CovariateArchConfig(IntensityArchConfig):
    covariates: CovariatesConfig = field(default_factory=CovariatesConfig)


@dataclass
class CovariateRMTPPArchConfig(RMTPPArchConfig):
    covariates: CovariatesConfig = field(default_factory=CovariatesConfig)


@dataclass
class CovariateIntensityFreeArchConfig(IntensityFreeArchConfig):
    covariates: CovariatesConfig = field(default_factory=CovariatesConfig)


@dataclass
class AddThinArchConfig(ArchConfig):
    """Add-Thin (generative, unmarked). ``t_max`` and ``n_max`` default to the training data."""

    t_max: Optional[float] = None
    """Window end ``T`` (native units). ``None``: the largest observation window of the training data."""
    n_max: Optional[int] = None
    """Longest training sequence (divides the loss). ``None``: taken from the training data."""
    forecast_window: Optional[float] = None
    """Forecast window ``W`` (native units). ``None``: unconditional generation."""
    steps: int = 100
    """Diffusion steps."""
    hidden_dims: int = 32
    encoder_layers: int = 3
    """Dilated CNN layers."""
    classifier_layers: int = 1
    mix_components: int = 8
    """Gaussian components of the intensity of the added events."""
    kernel_size: int = 5
    min_history: int = 5
    """Forecast training windows need more than this many history events."""
    min_future: int = 1
    """Forecast training windows need more than this many events in the window."""


@dataclass
class PointSetDiffusionArchConfig(ArchConfig):
    """Point Set Diffusion (generative, unmarked). ``t_max``, ``n_max`` and ``mean_count`` default to the training data."""

    t_max: Optional[float] = None
    """Window end ``T`` (native units). ``None``: the largest observation window of the training data."""
    n_max: Optional[int] = None
    """Longest training sequence (divides the loss). ``None``: taken from the training data."""
    mean_count: Optional[float] = None
    """Mean events per training sequence; the noise intensity is ``mean_count / t_max``. ``None``: from the training data."""
    steps: int = 100
    """Diffusion steps."""
    hidden_dims: int = 32
    encoder_layers: int = 2
    """Transformer encoder layers."""
    n_heads: int = 4
    ff_dims: int = 64
    classifier_layers: int = 3
    mix_components: int = 16
    """Gaussian components of the density of the generated points."""
    count_head: str = "poisson"
    """``"poisson"`` or ``"categorical"`` law of the number of generated points."""
    backbone: str = "transformer"
    """Set encoder: ``transformer``, ``mamba`` or ``local_attention`` (bidirectional, linear cost)."""
    window: int = 16
    """Attention window of ``backbone=local_attention`` (points on each side)."""


@dataclass
class EventFlowArchConfig(ArchConfig):
    """EventFlow (generative, unmarked). ``t_max`` and ``n_max`` default to the training data."""

    t_max: Optional[float] = None
    """Window end ``T`` (native units). ``None``: the largest observation window of the training data."""
    n_max: Optional[int] = None
    """Largest event count. ``None``: the longest training sequence."""
    horizon: Optional[float] = None
    """Forecast window ``W`` (native units), ``0 < 2 W < T``. ``None``: unconditional generation."""
    d_model: int = 512
    d_ff: int = 2048
    n_heads: int = 8
    n_layers: int = 6
    dropout: float = 0.1
    count_d_model: Optional[int] = None
    count_d_ff: Optional[int] = None
    count_n_heads: Optional[int] = None
    count_n_layers: Optional[int] = None
    count_dropout: Optional[float] = 0.2
    alpha: float = 1000.0
    """Weight of the optimal-transport smoothness penalty of the count head."""
    sigma: Optional[float] = None
    """Interpolant noise std. ``None``: 1e-5 forecasting, 1e-9 unconditional."""
    num_steps: int = 25
    """Euler steps of the sampler."""
    count_decode: str = "argmax_plus_one"
    count_pool: str = "padded_mean"
    train_target: str = "both"
    """``both``, ``flow`` or ``count``: which network ``loss`` trains."""


@dataclass
class EditTPPArchConfig(ArchConfig):
    """EdiTPP (generative, unmarked). ``t_max`` and ``max_len`` default to the training data."""

    t_max: Optional[float] = None
    """Window end ``T`` (native units). ``None``: the largest observation window of the training data."""
    max_len: Optional[int] = None
    """Longest sequence (normalises the length token). ``None``: the longest training sequence."""
    hidden_size: int = 64
    num_layers: int = 2
    num_heads: int = 4
    num_head_layers: int = 1
    n_ins_bins: int = 64
    n_sub_bins: int = 64
    delta: float = 0.01
    """Maximum substitution distance and alignment cut-off, as a fraction of ``T``."""
    max_log_lambda: float = 32.0
    noise_rate: float = 1.0
    """Rate of the Poisson noise per native time unit."""
    kappa: str = "cosine"
    low_discrepancy: bool = True
    rate_penalty_weight: float = 1.0
    num_steps: int = 100
    """Euler steps of the sampler."""
    sample_batch_size: int = 512
    dropout: float = 0.0
    ema_beta: float = 0.9999
    ema_update_after_step: int = 100
    ema_power: float = 0.6666666666666666
    per_sequence_mean: bool = True
    eval_seed: int = 0


@dataclass
class UFMTPPArchConfig(ArchConfig):
    """UFM-TPP (generative, marked, fixed-count forecasting). ``iet_scale`` defaults to the training data."""

    n_forecast: int = 20
    """Future events ``N`` generated per draw and used as the training target."""
    steps: int = 10
    """Flow steps of the sampler."""
    embed_dim: int = 32
    hidden_size: int = 64
    """GRU hidden size (context code)."""
    denoiser_width: int = 64
    denoiser_layers: int = 3
    alpha: float = 1.0
    """Weight of the mark loss."""
    base_rate: Any = "context"
    """``"context"`` (1 / mean context inter-event time) or a float rate in standardised units."""
    iet_scale: Optional[float] = None
    """Native-unit scale of inter-event times. ``None``: the training mean inter-event time (1 without statistics)."""
    eps_time: float = 1e-6
    eps_prob: float = 1e-8
    position_embedding: bool = False
    """Embed the index of the future event (a deviation from the paper)."""
    min_context: int = 1


# ---------------------------------------------------------------------------
# Building and validating
# ---------------------------------------------------------------------------


def field_names(cls: type, prefix: str = "") -> list[str]:
    """Dotted names of every leaf field of an arch config class."""
    hints = typing.get_type_hints(cls)
    names = []
    for f in dataclasses.fields(cls):
        if dataclasses.is_dataclass(hints[f.name]):
            names.extend(field_names(hints[f.name], f"{prefix}{f.name}."))
        else:
            names.append(f"{prefix}{f.name}")
    return names


def _section_build(cls: type, values: dict, path: str, model_type: str) -> Any:
    hints = typing.get_type_hints(cls)
    known = {f.name: f for f in dataclasses.fields(cls)}
    kwargs = {}
    for key, value in values.items():
        if key not in known:
            dotted = f"{path}{key}"
            valid = field_names(cls, path)
            hint = did_you_mean(dotted, valid, cutoff=0.75)
            raise ValueError(
                f"model_type '{model_type}' has no architecture field '{dotted}'.{hint} "
                f"Valid fields: {', '.join(valid)}."
            )
        ann = hints[key]
        if dataclasses.is_dataclass(ann):
            if dataclasses.is_dataclass(value):
                value = dataclasses.asdict(value)
            if not isinstance(value, dict):
                raise ValueError(f"'{path}{key}' must be a mapping of {ann.__name__} fields, got {value!r}.")
            kwargs[key] = _section_build(ann, value, f"{path}{key}.", model_type)
        else:
            try:
                check_type(value, ann, f"{path}{key}")
            except ConfigError as exc:
                raise ValueError(str(exc)) from exc
            kwargs[key] = dict(value) if isinstance(value, dict) else value
    return cls(**kwargs)


def build_arch(model_type: str, values: Union[None, dict, ArchConfig] = None, prefix: str = "arch.") -> ArchConfig:
    """The architecture config of ``model_type`` from a (nested) dict, a config, or None (defaults).

    Raises:
        ValueError: A field the model does not have, or a value of the wrong type.
    """
    from torchpp.training.registry import MODEL_REGISTRY, resolve_model_type

    model_type = resolve_model_type(model_type)
    cls = MODEL_REGISTRY[model_type].config_cls
    if values is None:
        return cls()
    if dataclasses.is_dataclass(values):
        if type(values) is cls:
            return values
        values = dataclasses.asdict(values)
    values = dict(values)
    if "clamping_fn" in values and "link" in {f.name for f in dataclasses.fields(cls)}:
        rename_deprecated_key(values, "clamping_fn", "link", prefix=prefix, stacklevel=2)
    return _section_build(cls, values, prefix, model_type)


def merge_arch(model_type: str, arch: ArchConfig, overrides: dict) -> ArchConfig:
    """``arch`` with (nested) ``overrides`` applied, validated like :func:`build_arch`.

    Nested sections merge field by field, including ``structure_penalty``; an empty ``structure_penalty``
    override (``{}``) sets the section to ``{}`` and so removes the penalty. The deprecated ``clamping_fn`` key counts as ``link``.
    """

    def merge(base: dict, new: dict) -> dict:
        out = dict(base)
        for key, value in new.items():
            clear = key == "structure_penalty" and value == {}
            out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) and not clear else value
        return out

    overrides = dict(overrides)
    if "clamping_fn" in overrides and "link" in {f.name for f in dataclasses.fields(arch)}:
        rename_deprecated_key(overrides, "clamping_fn", "link", prefix="arch.", stacklevel=2)
    return build_arch(model_type, merge(dataclasses.asdict(arch), overrides))


def arch_dict(arch: ArchConfig) -> dict:
    """Plain nested dict of an arch config (for checkpoints and printing)."""
    return dataclasses.asdict(arch)

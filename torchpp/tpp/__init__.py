"""Temporal point process model classes.

The abstract bases, the integration/sampling configs and every model of the
registry (Poisson, Hawkes, inhibitive Hawkes and neural TPPs).
"""

from torchpp.tpp.base_tpp import (
    AutoregressiveTPP,
    CIConfig,
    DensityBasedTPP,
    GenerativeTPP,
    IntensityBasedTPP,
    Sample,
    SamplingConfig,
    TemporalPointProcess,
)
from torchpp.tpp.objectives import ObjectiveSpec, register_objective
from torchpp.tpp.add_thin import AddThin
from torchpp.tpp.edit_tpp import EditTPP
from torchpp.tpp.point_set_diffusion import PointSetDiffusion
from torchpp.tpp.eventflow import EventFlow
from torchpp.tpp.ufm_tpp import UFMTPP
from torchpp.tpp.diffusion_tpp import DiffusionTPP
from torchpp.tpp.hypro import Hypro
from torchpp.tpp._fixed_count import FixedCountTPP, fixed_count_forecast_samples
from torchpp.tpp.baseline import (
    CovariatePoissonProcess,
    BaselineTPP,
    LogLinearPoissonProcess,
    PiecewisePoissonProcess,
    PoissonProcess,
    SplinePoissonProcess,
)
from torchpp.tpp.hawkes import (
    CovConstBaselineExpKernelHawkesProcess,
    ConstBaselineExpKernelHawkesProcess,
    LowRankExpKernelHawkesProcess,
    ConstBaselinePiecewiseKernelHawkesProcess,
    ConstBaselineSplineKernelHawkesProcess,
    HawkesProcess,
    InhibitiveConstBaselineExpKernelHawkesProcess,
    InhibitiveHawkesProcess,
    InhibitiveSplineBaselineExpKernelHawkesProcess,
    InhibitiveSplineBaselineMLPKernelHawkesProcess,
    InhibitiveSplineBaselineMLPSplineKernelHawkesProcess,
    InhibitiveSplineBaselineSplineKernelHawkesProcess,
    LogLinearBaselineExpKernelHawkesProcess,
    PiecewiseBaselineExpKernelHawkesProcess,
    SplineBaselineExpKernelHawkesProcess,
    SplineBaselineSplineKernelHawkesProcess,
)
from torchpp.tpp.neural import (
    AttNHPProcess,
    IntensityFreeProcess,
    LocalTHPProcess,
    MambaHawkesProcess,
    QuantileTPP,
    NeuralLogLinearProcess,
    NeuralMLPProcess,
    NeuralPiecewiseConstantProcess,
    NeuralPoissonProcess,
    NeuralSplineProcess,
    NeuralTPP,
    NHPProcess,
    ODETPPProcess,
    S2P2Process,
    ANHNProcess,
    FullyNNProcess,
    RMTPPProcess,
    SAHPProcess,
    THPProcess,
)

__all__ = [
    # Bases and configs
    "TemporalPointProcess",
    "AutoregressiveTPP",
    "IntensityBasedTPP",
    "DensityBasedTPP",
    "GenerativeTPP",
    "CIConfig",
    "SamplingConfig",
    "ObjectiveSpec",
    "register_objective",
    "Sample",
    "BaselineTPP",
    "HawkesProcess",
    "InhibitiveHawkesProcess",
    "NeuralTPP",
    # Poisson processes
    "PoissonProcess",
    "LogLinearPoissonProcess",
    "SplinePoissonProcess",
    "PiecewisePoissonProcess",
    # Hawkes processes
    "ConstBaselineExpKernelHawkesProcess",
    "LowRankExpKernelHawkesProcess",
    "LogLinearBaselineExpKernelHawkesProcess",
    "SplineBaselineExpKernelHawkesProcess",
    "PiecewiseBaselineExpKernelHawkesProcess",
    "ConstBaselineSplineKernelHawkesProcess",
    "ConstBaselinePiecewiseKernelHawkesProcess",
    "SplineBaselineSplineKernelHawkesProcess",
    # Inhibitive Hawkes processes
    "InhibitiveConstBaselineExpKernelHawkesProcess",
    "InhibitiveSplineBaselineExpKernelHawkesProcess",
    "InhibitiveSplineBaselineSplineKernelHawkesProcess",
    "InhibitiveSplineBaselineMLPKernelHawkesProcess",
    "InhibitiveSplineBaselineMLPSplineKernelHawkesProcess",
    # Neural TPPs
    "NeuralPoissonProcess",
    "NeuralLogLinearProcess",
    "NeuralSplineProcess",
    "NeuralPiecewiseConstantProcess",
    "NeuralMLPProcess",
    "THPProcess",
    "SAHPProcess",
    "MambaHawkesProcess",
    "LocalTHPProcess",
    "IntensityFreeProcess",
    "QuantileTPP",
    "NHPProcess",
    "FullyNNProcess",
    "RMTPPProcess",
    "AttNHPProcess",
    "ODETPPProcess",
    "S2P2Process",
    "ANHNProcess",
    # Generative (non-autoregressive; no likelihood)
    "AddThin",
    "EventFlow",
    "EditTPP",
    "PointSetDiffusion",
    "UFMTPP",
    "DiffusionTPP",
    "Hypro",
    "FixedCountTPP",
    "fixed_count_forecast_samples",
    # Covariate-aware
    "CovariatePoissonProcess",
    "CovConstBaselineExpKernelHawkesProcess",
]

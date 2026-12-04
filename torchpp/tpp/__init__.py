"""Temporal point process model classes.

The abstract bases, the integration/sampling configs and the model classes of the registry. The
Hawkes and neural models that pair modules are ``HawkesProcess`` and ``NeuralTPP``; build a named
model with :func:`~torchpp.training.model_factory.create_model`.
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
from torchpp.tpp.hawkes import HawkesProcess
from torchpp.tpp.neural import (
    ANHNProcess,
    AttNHPProcess,
    IntensityFreeProcess,
    NeuralTPP,
    QuantileTPP,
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
    "NeuralTPP",
    # Poisson processes
    "PoissonProcess",
    "LogLinearPoissonProcess",
    "SplinePoissonProcess",
    "PiecewisePoissonProcess",
    # Neural TPPs with their own intensity or density
    "IntensityFreeProcess",
    "QuantileTPP",
    "AttNHPProcess",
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
]

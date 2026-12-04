"""Reusable intensity building blocks for Hawkes-family models.

Provides the abstract baseline and kernel module interfaces together with
all concrete implementations (constant, log-linear, spline, piecewise-constant
baselines; exponential, spline, piecewise-constant and MLP kernels) and the ``*Params``
dataclasses that carry the parameters of the concrete modules.
"""

from torchpp.modules.intensity import (
    BaselineIntensityModule,
    KernelIntensityModule,
    ConstantBaselineModule,
    LogLinearBaselineModule,
    SplineBaselineModule,
    PiecewiseConstantBaselineModule,
    ExpKernelModule,
    SplineKernelModule,
    PiecewiseConstantKernelModule,
    MLPKernelModule,
    MLPSplineKernelModule,
    LowRankExpKernelModule,
    ConstantBaselineParams,
    LogLinearBaselineParams,
    SplineBaselineParams,
    PiecewiseConstantBaselineParams,
    ExpKernelParams,
    SplineKernelParams,
    PiecewiseConstantKernelParams,
    LowRankExpKernelParams,
)

from torchpp.modules.covariates import CovariateBaseline, CovariateEncoder, CovariateField

__all__ = [
    # Abstract interfaces
    "BaselineIntensityModule",
    "KernelIntensityModule",
    # Baseline implementations
    "ConstantBaselineModule",
    "LogLinearBaselineModule",
    "SplineBaselineModule",
    "PiecewiseConstantBaselineModule",
    # Kernel implementations
    "ExpKernelModule",
    "SplineKernelModule",
    "PiecewiseConstantKernelModule",
    "MLPKernelModule",
    "MLPSplineKernelModule",
    "LowRankExpKernelModule",
    # Parameter containers of the concrete modules
    "ConstantBaselineParams",
    "LogLinearBaselineParams",
    "SplineBaselineParams",
    "PiecewiseConstantBaselineParams",
    "ExpKernelParams",
    "SplineKernelParams",
    "PiecewiseConstantKernelParams",
    "LowRankExpKernelParams",
    # Covariates
    "CovariateField",
    "CovariateEncoder",
    "CovariateBaseline",
]

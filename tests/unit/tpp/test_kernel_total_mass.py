"""``KernelIntensityModule.total_mass``: the closed-form integral a kernel declares; ``branching_matrix`` reads it."""

from __future__ import annotations

import inspect

import pytest
import torch

from helpers import create_model
from torchpp.tpp import _inspection

pytestmark = pytest.mark.unit


def test_exp_kernel_mass_is_alpha():
    model = create_model("const_exp_hawkes")
    alpha, _ = model.kernel.transform_params()
    assert torch.equal(model.kernel.total_mass(), alpha)


def test_low_rank_kernel_mass_is_the_dense_branching_matrix():
    model = create_model("lowrank_exp_hawkes")
    assert torch.equal(model.kernel.total_mass(), model.kernel.branching_matrix())


def test_kernels_without_a_declared_mass_return_none():
    assert create_model("const_spline_hawkes").kernel.total_mass() is None
    assert create_model("const_piecewise_hawkes").kernel.total_mass() is None


def test_branching_matrix_uses_a_kernel_that_declares_its_mass():
    model = create_model("const_spline_hawkes").double()
    expected = torch.full((model.D, model.D), 0.25, dtype=torch.float64)
    model.kernel.total_mass = lambda: expected
    got = model.branching_matrix()
    assert torch.equal(got, expected)  # additive model, internal == native mass


def test_inspection_does_not_dispatch_on_kernel_classes():
    src = inspect.getsource(_inspection)
    assert "ExpKernelModule" not in src and "isinstance(kernel" not in src

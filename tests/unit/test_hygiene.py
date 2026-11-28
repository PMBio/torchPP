"""Small hygiene guarantees: warning attribution, no mutable default arguments, shared helpers."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest

from torchpp.tpp import edit_tpp
from torchpp.utils import math as tpp_math

pytestmark = pytest.mark.unit


def test_numba_fallback_warning_points_at_the_caller(monkeypatch):
    monkeypatch.setattr(edit_tpp, "numba", None)
    monkeypatch.setattr(edit_tpp, "_warned_no_numba", False)
    x = np.array([0.1, 0.5], dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        edit_tpp.align_delta(x, x, 0.1)
    (w,) = [c for c in caught if "numba" in str(c.message)]
    assert w.filename == __file__


@pytest.mark.parametrize("fn", [tpp_math.bracket_monotone, tpp_math.invert_monotone_newton])
def test_root_finding_helpers_have_no_mutable_defaults(fn):
    for p in inspect.signature(fn).parameters.values():
        assert not isinstance(p.default, (dict, list, set)), p.name


def test_intensity_grid_lives_in_its_own_module_and_is_reexported_from_math():
    from torchpp.utils.intensity_grid import IntensityGrid

    assert IntensityGrid.__module__ == "torchpp.utils.intensity_grid"
    assert tpp_math.IntensityGrid is IntensityGrid


@pytest.mark.parametrize("first", ["torchpp.utils.intensity_grid", "torchpp.utils.math"])
def test_intensity_grid_import_order_has_no_cycle(first):
    import subprocess
    import sys

    code = f"import {first}; from torchpp.utils.math import IntensityGrid; from torchpp.utils.intensity_grid import IntensityGrid as G; assert G is IntensityGrid"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "cls, subject",
    [(tpp_math.LinearSpline, "The spline"), (tpp_math.PiecewiseConstant, "The piecewise-constant function")],
)
def test_knot_lookup_error_names_the_function(cls, subject):
    import torch

    with pytest.raises(ValueError, match=rf"^Query time precedes the first knot .*\)\. {subject} is undefined there — "):
        cls._get_knot_info(torch.tensor([0.5, 1.0]), torch.tensor([0.1]))


_GUARD_CASES = [
    ("AddThin", dict(max_time=1.0, n_max=4)),
    ("EditTPP", dict(T=1.0, max_len=4)),
    ("PointSetDiffusion", dict(max_time=1.0, n_max=4, mean_count=2.0)),
    ("EventFlow", dict(t_max=1.0)),
]


@pytest.mark.parametrize("name, kw", _GUARD_CASES)
def test_generative_constructor_guard_texts(name, kw):
    import torchpp.tpp as tpp

    cls = getattr(tpp, name)
    marked = "EventFlow is unmarked (num_event_types = 1)." if name == "EventFlow" else f"{name} models unmarked sequences (num_event_types=1)."
    with pytest.raises(ValueError) as e:
        cls(num_event_types=2, **kw)
    assert str(e.value) == marked
    with pytest.raises(ValueError) as e:
        cls(num_event_types=1, terminating=True, **kw)
    assert str(e.value) == f"{name} does not support terminating mode."


def test_generative_guard_helper_is_shared():
    from torchpp.tpp._generative_family import GenerativeTPP

    GenerativeTPP._check_generative_config("X", terminating=False)
    with pytest.raises(ValueError, match="^X does not support terminating mode.$"):
        GenerativeTPP._check_generative_config("X", terminating=True)


def test_log1mexp_lives_in_utils_math():
    import math

    import torch

    x = torch.tensor([-1e-8, -0.5, -0.9, -50.0], dtype=torch.float64)
    want = torch.tensor(
        [math.log(1e-8), math.log(1 - math.exp(-0.5)), math.log(1 - math.exp(-0.9)), -math.exp(-50.0)], dtype=torch.float64
    )
    assert torch.allclose(tpp_math._log1mexp(x), want, rtol=1e-7, atol=0)

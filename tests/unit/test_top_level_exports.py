"""Top-level names and the typing marker."""

from pathlib import Path

import pytest

import torchpp

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["default_fit_config", "register_dataset", "format_metrics"])
def test_name_exported(name):
    assert callable(getattr(torchpp, name))
    assert name in torchpp.__all__


def test_py_typed_present():
    assert (Path(torchpp.__file__).parent / "py.typed").is_file()

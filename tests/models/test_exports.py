"""Every registered model class is importable from ``torchpp.tpp`` and ``torchpp``."""

import pytest

import torchpp
import torchpp.tpp
from torchpp.training.registry import MODEL_REGISTRY

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_registered_class_is_exported(name):
    cls = MODEL_REGISTRY[name].cls
    assert getattr(torchpp.tpp, cls.__name__) is cls
    assert cls.__name__ in torchpp.tpp.__all__
    assert getattr(torchpp, cls.__name__) is cls
    assert cls.__name__ in torchpp.__all__

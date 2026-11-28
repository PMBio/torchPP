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


def _documented_public_names():
    """Public functions and classes of the modules on the Evaluation API pages (``__all__`` where defined)."""
    import importlib
    import inspect
    import re

    api = Path(torchpp.__file__).resolve().parents[1] / "docs" / "api"
    if not api.is_dir():
        pytest.skip("docs are not part of this checkout")
    pages = ["evaluation", "goodness_of_fit", "ll_decomposition", "graph_recovery", "laplace", "forecast"]
    names = {}
    for page in pages:
        for module in re.findall(r"^::: (\S+)", (api / f"{page}.md").read_text(), flags=re.M):
            mod = importlib.import_module(module)
            declared = getattr(mod, "__all__", None)
            if declared is None:
                declared = [
                    n
                    for n, obj in vars(mod).items()
                    if not n.startswith("_")
                    and (inspect.isfunction(obj) or inspect.isclass(obj))
                    and obj.__module__ == mod.__name__
                ]
            for n in declared:
                names[n] = module
    return names


def test_every_function_on_an_evaluation_api_page_is_importable_from_the_root():
    missing = {n: m for n, m in _documented_public_names().items() if n not in torchpp.__all__ or not hasattr(torchpp, n)}
    assert not missing, missing

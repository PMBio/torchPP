"""Structural guarantees on the package layering and import order."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2] / "torchpp"

SUBPACKAGES = [
    "torchpp.utils",
    "torchpp.utils.event_data",
    "torchpp.modules",
    "torchpp.tpp",
    "torchpp.data",
    "torchpp.data.synthetic",
    "torchpp.datasets",
    "torchpp.evaluation",
    "torchpp.training",
    "torchpp.benchmark",
    "torchpp.plot",
    "torchpp.forecasters",
]


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300
    )


@pytest.mark.parametrize("module", SUBPACKAGES)
def test_subpackage_imports_first_with_stub_root(module):
    """Each subpackage imports on its own, without the root ``__init__`` fixing the import order."""
    code = f"""
        import importlib, sys, types
        root = types.ModuleType("torchpp")
        root.__path__ = [{str(ROOT)!r}]
        sys.modules["torchpp"] = root
        importlib.import_module({module!r})
    """
    res = _run(code)
    assert res.returncode == 0, res.stderr[-2000:]


def test_utils_lazy_evaluation_names():
    code = """
        import importlib, sys, types
        root = types.ModuleType("torchpp")
        root.__path__ = [%r]
        sys.modules["torchpp"] = root
        import torchpp.utils as u
        assert "torchpp.tpp" not in sys.modules
        assert "evaluate_tpp" in dir(u)
        from torchpp.utils import evaluate_tpp, format_metrics
        import torchpp.evaluation as ev
        assert evaluate_tpp is ev.evaluate_tpp and format_metrics is ev.format_metrics
        try:
            u.nonexistent
        except AttributeError:
            pass
        else:
            raise SystemExit("missing AttributeError")
    """ % str(ROOT)
    res = _run(code)
    assert res.returncode == 0, res.stderr[-2000:]


def test_dataset_registry_old_path_is_same_module():
    from torchpp.data import registry
    from torchpp.training import dataset_registry

    assert dataset_registry is registry
    assert dataset_registry.DATASET_REGISTRY is registry.DATASET_REGISTRY


def test_data_layer_does_not_import_training():
    code = f"""
        import importlib, sys, types
        root = types.ModuleType("torchpp")
        root.__path__ = [{str(ROOT)!r}]
        sys.modules["torchpp"] = root
        import torchpp.data.synthetic
        import torchpp.data
        bad = [m for m in sys.modules if m.startswith("torchpp.training") or m == "torchpp.tpp.base_tpp"]
        assert not bad, bad
        assert "synthetic" in torchpp.data.registry.DATASET_REGISTRY
    """
    res = _run(code)
    assert res.returncode == 0, res.stderr[-2000:]


# Allowed module-level import directions between subpackages. Function-local imports are not checked.
ALLOWED = {
    "utils": set(),
    "data": {"utils"},
    "modules": {"utils"},
    "tpp": {"utils", "modules"},
    "evaluation": {"utils", "data", "modules", "tpp"},
    "training": {"utils", "data", "modules", "tpp", "evaluation"},
}

ALIAS_MARK = "sys.modules[__name__]"


def _module_level_imports(path: Path):
    """Absolute dotted names imported at module level (outside functions and classes)."""
    import ast

    tree = ast.parse(path.read_text())
    pkg = ["torchpp"] + list(path.relative_to(ROOT).parts[:-1])
    found = []

    def visit(nodes):
        for node in nodes:
            if isinstance(node, ast.Import):
                found.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = pkg[: len(pkg) - node.level + 1]
                    mod = ".".join(base + ([node.module] if node.module else []))
                else:
                    mod = node.module or ""
                found.append(mod)
                found.extend(f"{mod}.{a.name}" for a in node.names)
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                for field in ("body", "orelse", "finalbody"):
                    visit(getattr(node, field, []))
                for h in getattr(node, "handlers", []):
                    visit(h.body)

    visit(tree.body)
    return found


def _resolve_alias(name: str) -> str:
    """Replace a compatibility path (or a name below it) by the module it aliases."""
    aliases = {**OLD_TO_NEW, "torchpp.training.dataset_registry": "torchpp.data.registry"}
    for old, new in aliases.items():
        if name == old or name.startswith(old + "."):
            return new + name[len(old):]
    return name


def test_resolve_alias_sees_upward_import_through_old_path():
    assert _resolve_alias("torchpp.utils.forecast.forecast_samples") == "torchpp.evaluation.forecast.forecast_samples"
    assert _resolve_alias("torchpp.utils.math") == "torchpp.utils.math"


def test_import_directions():
    violations = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if len(rel.parts) < 2 or rel.parts[0] not in ALLOWED:
            continue
        if ALIAS_MARK in path.read_text():
            continue
        layer = rel.parts[0]
        for name in _module_level_imports(path):
            name = _resolve_alias(name)
            parts = name.split(".")
            if parts[0] != "torchpp" or len(parts) < 2:
                continue
            target = parts[1]
            if target in ALLOWED and target != layer and target not in ALLOWED[layer]:
                violations.append(f"{rel}: imports {name}")
    assert not violations, "\n".join(violations)


OLD_TO_NEW = {
    "torchpp.utils.evaluation": "torchpp.evaluation.next_event",
    "torchpp.utils.single_pass": "torchpp.evaluation.single_pass",
    "torchpp.utils.goodness_of_fit": "torchpp.evaluation.goodness_of_fit",
    "torchpp.utils.ll_decomposition": "torchpp.evaluation.ll_decomposition",
    "torchpp.utils.forecast": "torchpp.evaluation.forecast",
    "torchpp.utils.graph_recovery": "torchpp.evaluation.graph_recovery",
    "torchpp.utils.horizon_metrics": "torchpp.evaluation.protocols.horizon",
    "torchpp.utils.unmarked_metrics": "torchpp.evaluation.protocols.unmarked",
    "torchpp.utils.fixed_count_forecast_metrics": "torchpp.evaluation.protocols.fixed_count",
}


@pytest.mark.parametrize("old,new", sorted(OLD_TO_NEW.items()))
def test_old_module_path_is_same_module(old, new):
    import importlib

    if "unmarked" in new:
        pytest.importorskip("scipy")
    assert importlib.import_module(old) is importlib.import_module(new)


def test_score_contiguous_split_old_path_resolves_lazily():
    from torchpp.data import synthetic
    from torchpp.evaluation import contiguous_split

    assert synthetic.score_contiguous_split is contiguous_split.score_contiguous_split
    with pytest.raises(AttributeError):
        synthetic.no_such_name


@pytest.mark.parametrize("old,new", sorted(OLD_TO_NEW.items()))
def test_old_module_is_an_attribute_of_utils_after_import_torchpp(old, new):
    name = old.rsplit(".", 1)[1]
    code = f"""
        import importlib, torchpp
        try:
            importlib.import_module({new!r})
        except ImportError:
            assert not hasattr(torchpp.utils, {name!r})  # optional dependency missing: AttributeError, not ImportError
        else:
            assert getattr(torchpp.utils, {name!r}) is importlib.import_module({new!r})
            assert {name!r} in dir(torchpp.utils)
    """
    res = _run(code)
    assert res.returncode == 0, res.stderr[-2000:]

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
    "torchpp.plot",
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


def test_import_directions():
    violations = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if len(rel.parts) < 2 or rel.parts[0] not in ALLOWED:
            continue
        layer = rel.parts[0]
        for name in _module_level_imports(path):
            parts = name.split(".")
            if parts[0] != "torchpp" or len(parts) < 2:
                continue
            target = parts[1]
            if target in ALLOWED and target != layer and target not in ALLOWED[layer]:
                violations.append(f"{rel}: imports {name}")
    assert not violations, "\n".join(violations)


def test_intensity_grid_is_listed_on_the_math_module():
    from torchpp.utils import intensity_grid, math

    assert "IntensityGrid" in dir(math)
    assert math.IntensityGrid is intensity_grid.IntensityGrid

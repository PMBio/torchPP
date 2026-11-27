"""Head-to-head benchmarks: models × datasets × seeds under one training and evaluation protocol.

Each run builds a model with :func:`~torchpp.training.model_factory.create_model` (initialised
from the training split's :class:`~torchpp.utils.event_data.DatasetStats`), trains it with
:func:`~torchpp.training.trainer.fit` and evaluates it on the test split with
:func:`~torchpp.utils.evaluation.evaluate_tpp`. Every finished run is appended to
``<out_dir>/runs.jsonl``; the per model × dataset summary (mean ± sd over seeds) is written to
``summary.csv`` and ``summary.md``. Runs are identified by a hash of their full configuration,
so an interrupted benchmark resumes where it stopped.

Python::

    from torchpp.benchmark import run_benchmark
    result = run_benchmark(
        models=["poisson", "const_exp_hawkes", "neural_spline"],
        datasets=["taxi"],
        seeds=[0, 1],
        training={"num_steps": 300},
        out_dir="results/taxi",
    )
    print(result.markdown)

Command line::

    python -m torchpp.benchmark -c examples/benchmarks/taxi_demo.yaml
"""

from __future__ import annotations

__all__ = ["BenchmarkResult", "run_benchmark", "summarize", "summary_markdown", "main"]

import argparse
import hashlib
import json
import math
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

import torchpp
from torchpp.training.dataset_registry import get_data_root, load_split
from torchpp.training.model_factory import create_model
from torchpp.training.registry import MODEL_REGISTRY, resolve_model_type
from torchpp.training.trainer import default_fit_config, fit
from torchpp.utils.evaluation import evaluate_tpp
from torchpp.utils.event_data import DatasetStats

# Learning rates of the training presets (configs/training/{classical,neural}.yaml).
_FAMILY_LEARNING_RATE = {"classical": 0.1, "neural": 0.01}

SUMMARY_METRICS = ("ll_per_event", "joint_ll", "marginal_time_ll", "cond_type_ll", "cond_top1_accuracy")
"""Metrics shown in ``summary.md``; ``summary.csv`` holds every numeric metric."""

SplitLoader = Callable[[], Tuple[Sequence, Sequence, Sequence, int]]


@dataclass
class ModelEntry:
    """One model of a benchmark."""

    name: str
    model_type: str
    arch: Dict[str, Any] = field(default_factory=dict)
    training: Dict[str, Any] = field(default_factory=dict)
    """Overrides of the shared training settings for this model (e.g. ``learning_rate``)."""


@dataclass
class DatasetEntry:
    """One dataset of a benchmark: a registered dataset config or a loader returning splits."""

    name: str
    dataset_type: str = "benchmark"
    cfg: Dict[str, Any] = field(default_factory=dict)
    loader: Optional[SplitLoader] = None
    """``loader() -> (train, val, test, D)``; used instead of the registry when given."""

    def describe(self) -> Dict[str, Any]:
        if self.loader is not None:
            return {"name": self.name, "loader": getattr(self.loader, "__qualname__", "loader")}
        return {"name": self.name, "dataset_type": self.dataset_type, "cfg": self.cfg}


@dataclass
class BenchmarkResult:
    """Outcome of :func:`run_benchmark`."""

    runs: List[Dict[str, Any]]
    """One record per (model, dataset, seed): status, metrics, runtimes, parameter count."""
    summary: List[Dict[str, Any]]
    """One row per (model, dataset): mean and sd of each metric over the successful seeds."""
    markdown: str
    out_dir: Optional[Path]


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------


def _model_entries(models: Union[Sequence, Mapping]) -> List[ModelEntry]:
    if isinstance(models, Mapping):
        items = list(models.items())
    else:
        items = [(m, {}) if isinstance(m, str) else (m.name, m) for m in models]
    entries = []
    for name, spec in items:
        if isinstance(spec, ModelEntry):
            entries.append(spec)
            continue
        spec = dict(spec or {})
        entries.append(
            ModelEntry(
                name=name,
                model_type=resolve_model_type(spec.pop("model_type", name)),
                arch=dict(spec.pop("arch", {}) or {}),
                training=dict(spec.pop("training", {}) or {}),
            )
        )
        if spec:
            raise ValueError(f"Model {name!r}: unknown keys {sorted(spec)} (expected model_type, arch, training).")
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"Model names must be unique, got {names}.")
    return entries


def _dataset_entries(datasets: Union[Sequence, Mapping], common_cfg: Mapping[str, Any]) -> List[DatasetEntry]:
    if isinstance(datasets, Mapping):
        items = list(datasets.items())
    else:
        items = [(d, None) if isinstance(d, str) else (d.name, d) for d in datasets]
    entries = []
    for name, spec in items:
        if isinstance(spec, DatasetEntry):
            entries.append(spec)
        elif callable(spec):
            entries.append(DatasetEntry(name=name, loader=spec))
        else:
            spec = dict(spec or {})
            dataset_type = spec.pop("dataset_type", "benchmark")
            cfg = {**common_cfg, **spec}
            if dataset_type == "benchmark":
                cfg.setdefault("dataset_name", name)
            entries.append(DatasetEntry(name=name, dataset_type=dataset_type, cfg=cfg))
    return entries


def model_family(model_type: str) -> str:
    """``"neural"`` for models with a neural encoder or MLP kernel, else ``"classical"``."""
    arch = MODEL_REGISTRY[resolve_model_type(model_type)].config_cls()
    if hasattr(arch, "encoder"):
        return "neural"
    kernel = getattr(arch, "kernel", None)
    return "neural" if kernel is not None and hasattr(kernel, "emb_dim") else "classical"


def _training_settings(shared: Mapping[str, Any], entry: ModelEntry) -> Dict[str, Any]:
    settings = {"num_steps": 1000, "eval_freq": 100, "batch_size": 32, **shared, **entry.training}
    settings.setdefault("learning_rate", _FAMILY_LEARNING_RATE[model_family(entry.model_type)])
    return settings


def _code_version() -> str:
    """Identity of the TorchPP code that computes the results, for the run key.

    Inside a git checkout that tracks this package: the commit, plus a hash of uncommitted and
    untracked changes under ``torchpp/``. Otherwise (an installed package, or a checkout of
    some other repository that merely contains the environment) the package version.
    """
    from . import __version__

    pkg = Path(__file__).resolve().parent
    root = pkg.parent

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              check=True, timeout=10).stdout

    try:
        # The package must be tracked by the repository it sits in.
        git("ls-files", "--error-unmatch", "--", f"{pkg.name}/__init__.py")
        commit = git("rev-parse", "HEAD").strip()
        diff = git("diff", "HEAD", "--", pkg.name)
        untracked = git("ls-files", "--others", "--exclude-standard", "--", pkg.name).split()
    except (OSError, subprocess.SubprocessError):
        return f"torchpp-{__version__}"
    digest = hashlib.sha256(diff.encode())
    for rel in sorted(untracked):
        path = root / rel
        if path.suffix == ".py" and path.is_file():
            digest.update(rel.encode())
            digest.update(path.read_bytes())
    dirty = bool(diff) or any((root / rel).suffix == ".py" for rel in untracked)
    return commit if not dirty else f"{commit}+{digest.hexdigest()[:12]}"


def _run_id(config: Mapping[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------


def _load_splits(entry: DatasetEntry, root: Path):
    if entry.loader is not None:
        train, val, test, D = entry.loader()
        return train, val, test, D, getattr(train, "terminating", False), getattr(train, "token_roles", None)
    train, val, test = (load_split(entry.dataset_type, dict(entry.cfg), root, s) for s in ("train", "val", "test"))
    return train, val, test, train.num_event_types, bool(train.terminating), train.token_roles


def _one_run(model: ModelEntry, splits, seed: int, settings: Dict[str, Any], eval_cfg: Dict[str, Any], device):
    train, val, test, D, terminating, roles = splits
    torch.manual_seed(seed)
    context = list(roles.context_types) if roles is not None else None
    stats = DatasetStats.from_sequences(train, D=D, terminating=terminating, context_types=context)
    kwargs = {"token_roles": roles} if roles is not None else {}
    tpp = create_model(
        model.model_type, D, arch=model.arch or None, terminating=terminating, seed=seed, dataset_stats=stats, **kwargs
    )
    settings = dict(settings)
    cfg = default_fit_config(
        num_steps=settings.pop("num_steps"),
        learning_rate=settings.pop("learning_rate"),
        eval_freq=settings.pop("eval_freq"),
        batch_size=settings.pop("batch_size"),
        **settings,
    )
    cfg.arch.seed = seed
    t0 = time.perf_counter()
    fitted = fit(tpp, train, val, cfg, device=device)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    metrics = evaluate_tpp(
        fitted.model,
        test,
        device=str(next(fitted.model.parameters(), torch.empty(0)).device),
        compute_marginals=eval_cfg.get("compute_marginals", False),
        eval_batch_size=eval_cfg.get("eval_batch_size"),
        method=eval_cfg.get("method", "auto"),
    )
    eval_s = time.perf_counter() - t0
    numeric = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return {
        "metrics": numeric,
        "fit_seconds": round(fit_s, 3),
        "eval_seconds": round(eval_s, 3),
        "n_params": int(sum(p.numel() for p in fitted.model.parameters())),
        "best_val_ll": fitted.best_val_ll,
        "steps": fitted.steps,
    }


def _read_runs(path: Path) -> Dict[str, Dict[str, Any]]:
    runs: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                runs[record["run_id"]] = record  # the latest record of a run wins
    return runs


def run_benchmark(
    models: Union[Sequence, Mapping],
    datasets: Union[Sequence, Mapping],
    seeds: Sequence[int] = (0,),
    *,
    training: Optional[Mapping[str, Any]] = None,
    eval: Optional[Mapping[str, Any]] = None,
    dataset_cfg: Optional[Mapping[str, Any]] = None,
    out_dir: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
    resume: bool = True,
    verbose: bool = True,
) -> BenchmarkResult:
    """Train and evaluate every model on every dataset for every seed, one run at a time.

    Args:
        models: Model types (``["poisson", "thp"]``) or ``{name: {model_type, arch, training}}``.
            Without an explicit ``learning_rate`` a model gets its family's default (0.1 for
            Poisson/Hawkes models, 0.01 for neural ones).
        datasets: Benchmark names (``["taxi"]``), ``{name: {dataset_type, **cfg}}``, or
            ``{name: loader}`` with ``loader() -> (train, val, test, D)``.
        seeds: Seeds; each seeds model initialisation, batching and dropout.
        training: Shared training settings: ``num_steps``, ``learning_rate``, ``eval_freq``,
            ``batch_size`` and any :class:`~torchpp.training.config.TrainingConfig` field.
        eval: ``compute_marginals`` (default ``False``: no grid metrics, much faster),
            ``eval_batch_size``, ``method``. The same protocol is used for every model.
        dataset_cfg: Config keys added to every registered dataset (e.g. ``limit_train_size``).
        out_dir: Directory for ``runs.jsonl``, ``summary.csv`` and ``summary.md``; ``None``
            keeps everything in memory.
        device: Training device (default: wherever the model is, i.e. CPU).
        resume: Skip runs whose configuration hash already finished in ``runs.jsonl``.
        verbose: Print one line per run.

    Returns:
        A :class:`BenchmarkResult`. A failing run is recorded with ``status="failed"`` and its
        error; the benchmark continues.
    """
    model_entries = _model_entries(models)
    dataset_entries = _dataset_entries(datasets, dict(dataset_cfg or {}))
    shared_training = dict(training or {})
    code_version = _code_version()  # resume never reuses results computed by other code
    eval_cfg = {"compute_marginals": False, **dict(eval or {})}
    out = Path(out_dir) if out_dir is not None else None
    runs_path = out / "runs.jsonl" if out is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    done = _read_runs(runs_path) if (runs_path is not None and resume) else {}
    root = get_data_root()
    records: Dict[str, Dict[str, Any]] = dict(done)
    order: List[str] = []

    for ds in dataset_entries:
        splits = None
        for model in model_entries:
            settings = _training_settings(shared_training, model)
            for seed in seeds:
                config = {
                    "model": model.name,
                    "model_type": model.model_type,
                    "arch": model.arch,
                    "training": settings,
                    "eval": eval_cfg,
                    "dataset": ds.describe(),
                    "seed": int(seed),
                    "torchpp_version": torchpp.__version__,
                    "code_version": code_version,
                }
                run_id = _run_id(config)
                order.append(run_id)
                if done.get(run_id, {}).get("status") == "ok":
                    if verbose:
                        print(f"[skip] {model.name:<24} {ds.name:<14} seed={seed} (finished)")
                    continue
                record = {"run_id": run_id, "model": model.name, "model_type": model.model_type,
                          "dataset": ds.name, "seed": int(seed), "config": config}
                try:
                    if splits is None:
                        splits = _load_splits(ds, root)
                    record.update(status="ok", **_one_run(model, splits, int(seed), settings, eval_cfg, device))
                except Exception as exc:  # recorded, not fatal
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                                  traceback=traceback.format_exc(limit=5))
                records[run_id] = record
                if runs_path is not None:
                    with runs_path.open("a") as f:
                        f.write(json.dumps(record, default=str) + "\n")
                if verbose:
                    tail = (f"ll_per_event={record['metrics'].get('ll_per_event', float('nan')):.4f} "
                            f"fit={record['fit_seconds']:.1f}s") if record["status"] == "ok" else record["error"]
                    print(f"[{record['status']:>6}] {model.name:<24} {ds.name:<14} seed={seed}  {tail}")

    runs = [records[r] for r in dict.fromkeys(order)]
    # The tables cover every run of this code in the output directory, not only this call's.
    table_runs = list(runs)
    if runs_path is not None:
        seen = set(order)
        table_runs += [r for rid, r in _read_runs(runs_path).items()
                       if rid not in seen and r.get("config", {}).get("code_version") == code_version]
    summary = summarize(table_runs)
    markdown = summary_markdown(summary)
    if out is not None:
        _write_summary_csv(out / "summary.csv", summary)
        (out / "summary.md").write_text(markdown)
    return BenchmarkResult(runs=runs, summary=summary, markdown=markdown, out_dir=out)


# ---------------------------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------------------------


def _settings_key(run: Mapping[str, Any]) -> str:
    """Hash of a run's configuration without its seed: runs that differ only by seed share it."""
    config = {k: v for k, v in run.get("config", {}).items() if k != "seed"}
    return _run_id(config)[:6]


def summarize(runs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Mean and sample sd of every metric per (model, dataset, settings) over successful runs.

    Runs of one model name with different settings (e.g. two learning rates from two calls) form
    separate rows; their model label then carries the settings hash.
    """
    groups: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for r in runs:
        groups.setdefault((r["model"], r["dataset"], _settings_key(r)), []).append(r)
    variants: Dict[Tuple[str, str], int] = {}
    for model, dataset, _ in groups:
        variants[(model, dataset)] = variants.get((model, dataset), 0) + 1
    rows = []
    for (model, dataset, key), group in groups.items():
        ok = [r for r in group if r.get("status") == "ok"]
        label = model if variants[(model, dataset)] == 1 else f"{model} [{key}]"
        row: Dict[str, Any] = {"model": label, "dataset": dataset, "n_ok": len(ok), "n_failed": len(group) - len(ok)}
        if ok:
            row["n_params"] = ok[0]["n_params"]
            row["fit_seconds_mean"] = sum(r["fit_seconds"] for r in ok) / len(ok)
            keys = sorted({k for r in ok for k in r["metrics"]})
            for k in keys:
                vals = [r["metrics"][k] for r in ok if k in r["metrics"] and math.isfinite(r["metrics"][k])]
                if not vals:
                    continue
                mean = sum(vals) / len(vals)
                sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
                row[f"{k}_mean"], row[f"{k}_sd"] = mean, sd
        rows.append(row)
    return rows


def _fmt(row: Mapping[str, Any], metric: str) -> str:
    if f"{metric}_mean" not in row:
        return "failed" if row.get("n_failed") else "–"
    n = row.get("n_ok", 0)
    if n < 2:
        return f"{row[f'{metric}_mean']:.4f} (n=1)"
    return f"{row[f'{metric}_mean']:.4f} ± {row[f'{metric}_sd']:.4f} (n={n})"


def summary_markdown(
    summary: Sequence[Mapping[str, Any]],
    models: Optional[Sequence[str]] = None,
    datasets: Optional[Sequence[str]] = None,
    metrics: Sequence[str] = SUMMARY_METRICS,
) -> str:
    """One Markdown table per metric: rows are models, columns are datasets.

    Cells show the mean ± sample sd over seeds and the number of seeds. ``models`` and
    ``datasets`` fix the row and column order (names); by default the order of ``summary``.
    """
    by_key = {(r["model"], r["dataset"]): r for r in summary}
    model_names = list(models) if models is not None else list(dict.fromkeys(r["model"] for r in summary))
    ds_names = list(datasets) if datasets is not None else list(dict.fromkeys(r["dataset"] for r in summary))
    lines = []
    for metric in metrics:
        lines += [f"### {metric}", "", "| model | " + " | ".join(ds_names) + " |",
                  "|---|" + "---|" * len(ds_names)]
        for m in model_names:
            cells = [_fmt(by_key.get((m, d), {}), metric) for d in ds_names]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    counts = [f"{r['model']}/{r['dataset']}: {r['n_ok']} ok, {r['n_failed']} failed" for r in summary if r["n_failed"]]
    if counts:
        lines += ["Failed runs: " + "; ".join(counts), ""]
    return "\n".join(lines)


def _write_summary_csv(path: Path, summary: Sequence[Mapping[str, Any]]) -> None:
    import csv

    keys = ["model", "dataset", "n_ok", "n_failed", "n_params", "fit_seconds_mean"]
    keys += sorted({k for r in summary for k in r} - set(keys))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary)


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m torchpp.benchmark",
        description="Train and evaluate models × datasets × seeds under one protocol.",
    )
    parser.add_argument("-c", "--config", required=True, help="benchmark YAML (see examples/benchmarks/)")
    parser.add_argument("--out", help="output directory (overrides out_dir in the YAML)")
    parser.add_argument("--no-resume", action="store_true", help="re-run finished runs")
    parser.add_argument("--device", help="training device, e.g. cuda")
    args = parser.parse_args(argv)

    from omegaconf import OmegaConf

    spec = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    allowed = {"models", "datasets", "seeds", "training", "eval", "dataset_cfg", "out_dir"}
    unknown = set(spec) - allowed
    if unknown:
        parser.error(f"unknown keys in {args.config}: {sorted(unknown)} (allowed: {sorted(allowed)})")
    result = run_benchmark(
        models=spec["models"],
        datasets=spec["datasets"],
        seeds=spec.get("seeds", [0]),
        training=spec.get("training"),
        eval=spec.get("eval"),
        dataset_cfg=spec.get("dataset_cfg"),
        out_dir=args.out or spec.get("out_dir", "benchmark_results"),
        device=args.device,
        resume=not args.no_resume,
    )
    print()
    print(result.markdown)
    print(f"Results: {result.out_dir}")


if __name__ == "__main__":
    main()

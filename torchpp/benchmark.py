"""Head-to-head benchmarks: models × datasets × seeds under one training and evaluation protocol.

Each run builds a model with :func:`~torchpp.training.model_factory.create_model` (initialised
from the training split's :class:`~torchpp.utils.event_data.DatasetStats`), trains it with
:func:`~torchpp.training.trainer.fit` and evaluates it on the test split with
:func:`~torchpp.utils.evaluation.evaluate_tpp`. Every finished run is appended to
``<out_dir>/runs.jsonl``; the per model × dataset summary (mean ± sd over seeds) is written to
``summary.csv`` and ``summary.md``. Each run record carries an ``eval_protocol`` id (a hash of
the evaluation settings, dataset settings, test sequences and token roles; compare numbers only
within one id), and with an ``out_dir`` the per-sequence test log-likelihoods are stored in
``per_sequence/<run_id>.json`` for :func:`paired_comparison`. Runs are identified by a hash of
their full configuration, so an interrupted benchmark resumes where it stopped.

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

__all__ = ["BenchmarkResult", "run_benchmark", "summarize", "summary_markdown", "paired_comparison", "main"]

import argparse
import hashlib
import json
import math
import subprocess
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

import torchpp
from torchpp.training.dataset_registry import get_data_root, load_split
from torchpp.training.model_factory import create_model
from torchpp.tpp.base_tpp import GenerativeTPP
from torchpp.training.registry import MODEL_REGISTRY, resolve_model_type
from torchpp.training.trainer import default_fit_config, fit
from torchpp.utils.compile_utils import unwrap_compiled
from torchpp.utils.evaluation import evaluate_tpp
from torchpp.utils.goodness_of_fit import gof_time_rescaling, mark_calibration
from torchpp.utils.event_data import BatchedMVEventData, DatasetStats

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


def _reject_generative(name: str, model_type: str) -> None:
    if model_family(model_type) == "generative":
        raise ValueError(
            f"Model {name!r} ({model_type}) is a generative model without a likelihood; the benchmark scores "
            "likelihood-based metrics. Evaluate it with torchpp.utils.forecast.forecast_samples instead."
        )


def _model_entries(models: Union[Sequence, Mapping]) -> List[ModelEntry]:
    if isinstance(models, Mapping):
        items = list(models.items())
    else:
        items = [(m, {}) if isinstance(m, str) else (m.name, m) for m in models]
    entries = []
    for name, spec in items:
        if isinstance(spec, ModelEntry):
            entries.append(spec)
            _reject_generative(spec.name, spec.model_type)
            continue
        spec = dict(spec or {})
        model_type = resolve_model_type(spec.pop("model_type", name))
        _reject_generative(name, model_type)
        entries.append(
            ModelEntry(
                name=name,
                model_type=model_type,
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
    """``"generative"`` for :class:`~torchpp.tpp.base_tpp.GenerativeTPP` models, ``"neural"`` for models with a
    neural encoder or MLP kernel, else ``"classical"``."""
    spec = MODEL_REGISTRY[resolve_model_type(model_type)]
    if issubclass(spec.cls, GenerativeTPP):
        return "generative"
    arch = spec.config_cls()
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


def _one_run(model: ModelEntry, ds: DatasetEntry, splits, seed: int, settings: Dict[str, Any],
             eval_cfg: Dict[str, Any], device):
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
    gof_metrics = _gof_metrics(fitted.model, test, eval_cfg.get("gof"), label=f"{model.name} seed {seed}")
    eval_device = str(next(fitted.model.parameters(), torch.empty(0)).device)
    try:
        per_sequence = dict(zip(("ll_seq", "n_seq"), _per_sequence_ll(fitted.model, test, eval_device)))
    except Exception as exc:  # the run stays ok, without a sidecar
        warnings.warn(f"per-sequence log-likelihood failed for {model.name} seed {seed}: {exc}")
        per_sequence = None
    numeric = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    numeric.update(gof_metrics)
    return {
        "metrics": numeric,
        "fit_seconds": round(fit_s, 3),
        "eval_seconds": round(eval_s, 3),
        "n_params": int(sum(p.numel() for p in fitted.model.parameters())),
        "best_val_ll": fitted.best_val_ll,
        "steps": fitted.steps,
        "eval_protocol": _eval_protocol(ds, eval_cfg, splits),
        "_per_sequence": per_sequence,
    }


# Options of the opt-in ``gof`` evaluation and the function each one is passed to.
_GOF_SHARED_OPTIONS = ("max_events", "seed", "batch_size")
_GOF_RESCALING_OPTIONS = ("num_levels",)
_GOF_MARK_OPTIONS = ("num_bins",)
_GOF_OPTIONS = _GOF_SHARED_OPTIONS + _GOF_RESCALING_OPTIONS + _GOF_MARK_OPTIONS
_GOF_RESCALING_KEYS = {"ks_D": "gof_ks_D", "pce": "gof_pce", "mean_lambda": "gof_mean_lambda",
                       "n_events": "gof_n_events", "tie_fraction": "gof_tie_fraction"}
_GOF_MARK_KEYS = {"top_label_ece": "mark_top_label_ece", "classwise_ece": "mark_classwise_ece",
                  "mrr": "mark_mrr", "macro_f1": "mark_macro_f1"}
GOF_METRICS = tuple(_GOF_RESCALING_KEYS.values()) + tuple(_GOF_MARK_KEYS.values())


def _gof_options(value: Any) -> Optional[Dict[str, Any]]:
    """Normalise the ``gof`` eval entry: ``None`` when off, else the validated option dict."""
    if value is None or value is False:
        return None
    if value is True:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"eval: gof must be a bool or a dict of options, got {type(value).__name__}.")
    unknown = set(value) - set(_GOF_OPTIONS)
    if unknown:
        raise ValueError(f"eval: unknown gof options {sorted(unknown)} (expected {', '.join(_GOF_OPTIONS)}).")
    return dict(value)


def _gof_metrics(model, test: Sequence, value: Any, *, label: str) -> Dict[str, float]:
    """Scalar time-rescaling and mark-calibration metrics on ``test``; ``{}`` when off or failing."""
    opts = _gof_options(value)
    if opts is None:
        return {}
    shared = {k: opts[k] for k in _GOF_SHARED_OPTIONS if k in opts}
    try:
        rescaling = gof_time_rescaling(
            model, test, per_type=False,
            **shared, **({"num_levels": opts["num_levels"]} if "num_levels" in opts else {}))
        marks = mark_calibration(
            model, test, marginal=False,
            **shared, **({"num_bins": opts["num_bins"]} if "num_bins" in opts else {}))
        out = {new: float(rescaling[old]) for old, new in _GOF_RESCALING_KEYS.items()}
        out.update({new: float(marks[old]) for old, new in _GOF_MARK_KEYS.items()})
    except Exception as exc:  # the run stays ok, without gof keys
        warnings.warn(f"goodness-of-fit evaluation failed for {label}: {exc}")
        return {}
    return out


def _split_fingerprint(sequences: Sequence) -> str:
    """Hash of the event times (rounded to 1e-9), types and ``T_obs`` of every sequence, in order."""
    digest = hashlib.sha256()
    for s in sequences:
        digest.update(np.round(s.time_points.double().cpu().numpy(), 9).tobytes())
        digest.update(s.event_types.long().cpu().numpy().tobytes())
        T_obs = getattr(s, "T_obs", None)
        digest.update(b"none" if T_obs is None else repr(round(float(T_obs), 9)).encode())
    return digest.hexdigest()[:16]


# Dataset config keys that do not change the test numbers: file locations (the test fingerprint
# covers the content) and the sizes of the training and validation splits.
_PROTOCOL_IGNORED_CFG = ("path", "benchmark_root", "limit_train_size", "limit_val_size")

# Raised by hand when a change to the evaluation code changes the test numbers.
EVAL_PROTOCOL_VERSION = 1


def _eval_protocol(ds: DatasetEntry, eval_cfg: Mapping[str, Any], splits) -> str:
    """Short stable hash of everything that determines the test numbers except model and training.

    Covers ``compute_marginals`` and ``method`` of the evaluation settings (defaults normalised;
    ``eval_batch_size`` only changes the computation), the dataset description without file
    locations and train/val limits, a fingerprint of the test sequences, the number of event types
    and the token roles (origin, context and ignored types) that define which events are scored.
    """
    _, _, test, D, terminating, roles = splits
    roles_desc = None if roles is None else {
        "has_origin": bool(roles.has_origin),
        "context_types": list(roles.context_types),
        "ignored_types": list(roles.ignored_types),
    }
    dataset = ds.describe()
    if "cfg" in dataset:
        dataset = {**dataset, "cfg": {k: v for k, v in dataset["cfg"].items() if k not in _PROTOCOL_IGNORED_CFG}}
    evaluation = {"compute_marginals": bool(eval_cfg.get("compute_marginals", False)),
                  "method": eval_cfg.get("method") or "auto"}
    blob = {"version": EVAL_PROTOCOL_VERSION, "eval": evaluation, "dataset": dataset, "test": _split_fingerprint(test), "D": int(D),
            "terminating": bool(terminating), "roles": roles_desc}
    return _run_id(blob)[:10]


def _per_sequence_ll(model, sequences: Sequence, device: str) -> Tuple[List[float], List[int]]:
    """Full-sequence log-likelihood and scored-event count of each sequence, in input order.

    Uses the model's ``likelihood`` and ``num_scored_events`` on the length-sorted batches of
    :func:`~torchpp.utils.evaluation.evaluate_tpp`, so the sums equal its ``ll_per_event`` terms.
    The batching mirrors ``evaluation._sequence_log_likelihood``. Native time units.
    """
    from torchpp.tpp.base_tpp import DensityBasedTPP

    model = unwrap_compiled(model)
    sequences = list(sequences)
    ci_config = None if isinstance(model, DensityBasedTPP) else model._predictive_ci_config()
    order = sorted(range(len(sequences)), key=lambda i: -len(sequences[i]))
    median_len = max(int(np.median([len(s) for s in sequences])), 1)
    batch_size = max(1, min(64, 10_000 // median_len))
    ll = [0.0] * len(sequences)
    n = [0] * len(sequences)
    was_training = model.training
    first = next(iter(model.parameters()), None)
    original_device = first.device if first is not None else None
    model.eval()
    model.to(torch.device(device))
    try:
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = BatchedMVEventData(mv_events=[sequences[i] for i in idx]).to(torch.device(device))
            with torch.no_grad():
                if ci_config is not None:
                    with model.use_ci(ci_config):
                        values = model.likelihood(batch)
                else:
                    values = model.likelihood(batch)
            counts = model.num_scored_events(batch)
            for j, i in enumerate(idx):
                ll[i] = float(values[j])
                n[i] = int(counts[j])
    finally:
        model.train(was_training)
        if original_device is not None:
            model.to(original_device)
    return ll, n


def _write_per_sequence(out: Path, record: Mapping[str, Any], per_sequence: Mapping[str, Any]) -> None:
    directory = out / "per_sequence"
    directory.mkdir(parents=True, exist_ok=True)
    payload = {k: record[k] for k in ("run_id", "model", "dataset", "seed", "eval_protocol")}
    payload.update(per_sequence)
    (directory / f"{record['run_id']}.json").write_text(json.dumps(payload))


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
            ``eval_batch_size``, ``method``, and ``gof`` (default off; ``True`` or a dict of options
            ``max_events``, ``seed``, ``batch_size``, ``num_levels``, ``num_bins``): adds the scalars of
            :func:`~torchpp.gof_time_rescaling` and :func:`~torchpp.mark_calibration` on the test
            split, see ``GOF_METRICS``). The same protocol is used for every model.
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
    unknown = set(eval_cfg) - {"compute_marginals", "eval_batch_size", "method", "gof"}
    if unknown:
        raise ValueError(
            f"eval: unknown keys {sorted(unknown)} (expected compute_marginals, eval_batch_size, method, gof).")
    gof_opts = _gof_options(eval_cfg.pop("gof", None))
    if gof_opts is not None:
        eval_cfg["gof"] = gof_opts  # absent when off, so it does not enter the run id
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
                    result = _one_run(model, ds, splits, int(seed), settings, eval_cfg, device)
                    per_sequence = result.pop("_per_sequence")
                    record.update(status="ok", **result)
                    if out is not None and per_sequence is not None:
                        try:
                            _write_per_sequence(out, record, per_sequence)
                        except OSError as exc:
                            warnings.warn(f"could not write per-sequence results of {model.name} seed {seed}: {exc}")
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
            protocols = sorted({r["eval_protocol"] for r in ok if r.get("eval_protocol")})
            if protocols:
                row["eval_protocol"] = "+".join(protocols)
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
    metrics: Optional[Sequence[str]] = None,
) -> str:
    """One Markdown table per metric: rows are models, columns are datasets.

    Cells show the mean ± sample sd over seeds and the number of seeds. ``models`` and
    ``datasets`` fix the row and column order (names); by default the order of ``summary``.
    ``metrics`` defaults to ``SUMMARY_METRICS`` plus the ``GOF_METRICS`` present in ``summary``.
    """
    if metrics is None:
        metrics = SUMMARY_METRICS + tuple(m for m in GOF_METRICS if any(f"{m}_mean" in r for r in summary))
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
    protocols: Dict[str, set] = {}
    for r in summary:
        if r.get("eval_protocol"):
            protocols.setdefault(r["dataset"], set()).update(r["eval_protocol"].split("+"))
    if protocols:
        lines += ["Evaluation protocol: " + "; ".join(
            f"{d}: {', '.join(sorted(ids))}" for d, ids in protocols.items() if d in ds_names), ""]
    for d, ids in protocols.items():
        if len(ids) > 1 and d in ds_names:
            lines += [f"Note: {d} mixes evaluation protocols ({', '.join(sorted(ids))}); "
                      "compare numbers only within one protocol id.", ""]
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
# Paired comparison
# ---------------------------------------------------------------------------------------------


def _load_per_sequence(out: Path, model: str, dataset: str) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], set]:
    """``{seed: (ll_seq, n_seq)}`` of the successful runs of a model on a dataset, and their protocol ids."""
    runs = _read_runs(out / "runs.jsonl")
    found: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    protocols = set()
    for r in runs.values():
        if r.get("model") != model or r.get("dataset") != dataset or r.get("status") != "ok":
            continue
        path = out / "per_sequence" / f"{r['run_id']}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        seed = int(r["seed"])
        if seed in found:
            raise ValueError(f"Model {model!r} on dataset {dataset!r} has several finished runs with seed {seed} "
                             "(different settings or code versions); use separate output directories or model names.")
        found[seed] = (np.asarray(data["ll_seq"], dtype=np.float64), np.asarray(data["n_seq"], dtype=np.int64))
        if r.get("eval_protocol"):
            protocols.add(r["eval_protocol"])
    if not found:
        raise ValueError(f"No per-sequence results for model {model!r} on dataset {dataset!r} in {out}.")
    return found, protocols


def _seed_average(model: str, per_seed: Mapping[int, Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    lls = [ll for ll, _ in per_seed.values()]
    counts = [n for _, n in per_seed.values()]
    if any(not np.array_equal(c, counts[0]) for c in counts):
        raise ValueError(f"Model {model!r}: seeds disagree on the per-sequence scored-event counts.")
    return np.mean(lls, axis=0), counts[0]


def paired_comparison(
    out_dir: Union[str, Path],
    *,
    model_a: str,
    model_b: str,
    dataset: str,
    num_bootstrap: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Paired comparison of two models' test log-likelihood over the same test sequences.

    Reads ``runs.jsonl`` and ``per_sequence/*.json`` of a benchmark ``out_dir``. Sequences are
    paired by index, so both models must have been evaluated on the same test split (equal
    length and equal per-sequence scored-event counts, else ``ValueError``). Each model's
    per-sequence log-likelihood is averaged over its seeds first.

    Args:
        out_dir: Benchmark output directory.
        model_a: Model name as in ``runs.jsonl``; differences are ``a - b``.
        model_b: Model name as in ``runs.jsonl``.
        dataset: Dataset name.
        num_bootstrap: Number of bootstrap resamples of the sequences.
        seed: Seed of the bootstrap resampling.

    Returns:
        A dict with ``mean_diff`` (difference of ``ll_per_event``, event-weighted, native
        units), ``ci95`` (percentile bootstrap interval over sequences), ``frac_a_better``
        (fraction of sequences with a higher log-likelihood under ``a``), ``n_sequences``,
        ``n_events``, ``n_seeds_a``, ``n_seeds_b``, ``eval_protocol`` and ``seed_diffs``
        (``{seed: ll_per_event difference}`` for the seeds both models have, else ``None``).
    """
    if num_bootstrap < 1:
        raise ValueError(f"num_bootstrap must be >= 1, got {num_bootstrap}.")
    out = Path(out_dir)
    per_a, proto_a = _load_per_sequence(out, model_a, dataset)
    per_b, proto_b = _load_per_sequence(out, model_b, dataset)
    protocols = proto_a | proto_b
    if len(protocols) > 1:
        raise ValueError(f"Runs use different evaluation protocols {sorted(protocols)}; they are not comparable.")
    ll_a, n_a = _seed_average(model_a, per_a)
    ll_b, n_b = _seed_average(model_b, per_b)
    if len(n_a) != len(n_b):
        raise ValueError(f"Test sets differ in length: {len(n_a)} vs {len(n_b)} sequences.")
    if not np.array_equal(n_a, n_b):
        raise ValueError("Per-sequence scored-event counts differ between the models: not the same test split.")
    n_events = int(n_a.sum())
    if n_events == 0:
        raise ValueError("No scored events.")
    diff = ll_a - ll_b
    rng = np.random.default_rng(seed)
    num = len(diff)
    stats = np.empty(num_bootstrap)
    chunk = max(1, 2_000_000 // max(num, 1))
    for start in range(0, num_bootstrap, chunk):
        idx = rng.integers(0, num, size=(min(chunk, num_bootstrap - start), num))
        denom = n_a[idx].sum(axis=1)
        stats[start : start + len(idx)] = np.where(denom > 0, diff[idx].sum(axis=1) / np.maximum(denom, 1), np.nan)
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    seed_diffs = None
    common = sorted(set(per_a) & set(per_b))
    if common:
        seed_diffs = {s: float((per_a[s][0] - per_b[s][0]).sum() / n_events) for s in common}
    return {
        "model_a": model_a,
        "model_b": model_b,
        "dataset": dataset,
        "mean_diff": float(diff.sum() / n_events),
        "ci95": (float(lo), float(hi)),
        "frac_a_better": float(np.mean(diff > 0)),
        "n_sequences": int(num),
        "n_events": n_events,
        "n_seeds_a": len(per_a),
        "n_seeds_b": len(per_b),
        "eval_protocol": next(iter(protocols), None),
        "seed_diffs": seed_diffs,
    }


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

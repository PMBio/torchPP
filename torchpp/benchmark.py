"""Head-to-head benchmarks: models × datasets × seeds under one training and evaluation protocol.

Each run builds a model with :func:`~torchpp.training.model_factory.create_model` (initialised
from the training split's :class:`~torchpp.utils.event_data.DatasetStats`), trains it with
:func:`~torchpp.training.trainer.fit` and evaluates it on the test split with
:func:`~torchpp.evaluation.next_event.evaluate_tpp`. Every finished run is appended to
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

__all__ = ["BenchmarkResult", "TuneResult", "default_space", "tune", "run_benchmark", "summarize", "summary_markdown", "paired_comparison", "main"]

import argparse
import copy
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
from torchpp.data.registry import get_data_root, load_split
from torchpp.training.model_factory import create_model
from torchpp.training.registry import MODEL_REGISTRY, resolve_model_type
from torchpp.training.trainer import default_fit_config, fit
from torchpp.utils.compile_utils import unwrap_compiled
from torchpp.evaluation._common import iter_sequence_likelihood, eval_on_device, predictive_ci_config
from torchpp.evaluation.next_event import evaluate_tpp
from torchpp.evaluation.goodness_of_fit import gof_time_rescaling, mark_calibration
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


def _reject_generative(name: str, model_type: str) -> None:
    if model_family(model_type) == "generative":
        raise ValueError(
            f"Model {name!r} ({model_type}) is a generative model without a likelihood; the benchmark scores "
            "likelihood-based metrics. Evaluate it with torchpp.evaluation.forecast.forecast_samples instead."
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
    """Training family of ``model_type``: ``"classical"``, ``"neural"`` or ``"generative"``
    (:attr:`~torchpp.training.registry.ModelSpec.family`)."""
    return MODEL_REGISTRY[resolve_model_type(model_type)].family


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
    """One (model, dataset, seed) run: fit, then evaluate on the test split.

    The protocol is the benchmark's own and differs from ``train.py`` (:func:`torchpp.experiment.run_fit`) on
    purpose: statistics come from the full training split (no cache, no ``max_sequences`` cap), batches are
    plain shuffled batches of ``settings["batch_size"]``, the learning rate defaults to the family's training
    preset (:data:`_FAMILY_LEARNING_RATE`), and evaluation uses the ``eval`` options of the benchmark
    (``compute_marginals`` off by default, no truncation policy), calling ``evaluate_tpp`` directly.
    """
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
        warnings.warn(f"per-sequence log-likelihood failed for {model.name} seed {seed}: {exc}", stacklevel=2)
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
        warnings.warn(f"goodness-of-fit evaluation failed for {label}: {exc}", stacklevel=2)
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

    Uses the model's ``likelihood`` and ``num_scored_events`` on the batches of
    :func:`~torchpp.evaluation._common.iter_sequence_likelihood`, the loop behind
    :func:`~torchpp.evaluation.next_event.evaluate_tpp`, so the sums equal its ``ll_per_event`` terms.
    Native time units.
    """
    model = unwrap_compiled(model)
    sequences = list(sequences)
    ll = [0.0] * len(sequences)
    n = [0] * len(sequences)
    with eval_on_device(model, device) as dev:
        for idx, values, counts in iter_sequence_likelihood(model, sequences, dev, predictive_ci_config(model)):
            for j, i in enumerate(idx):
                ll[i] = float(values[j])
                n[i] = int(counts[j])
    return ll, n


def _write_per_sequence(out: Path, record: Mapping[str, Any], per_sequence: Mapping[str, Any]) -> None:
    directory = out / "per_sequence"
    directory.mkdir(parents=True, exist_ok=True)
    payload = {k: record[k] for k in ("run_id", "model", "dataset", "seed", "eval_protocol")}
    payload.update(per_sequence)
    (directory / f"{record['run_id']}.json").write_text(json.dumps(payload))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Records of a JSON-lines file; a line that does not parse (a write cut short) is skipped with a warning."""
    records: List[Dict[str, Any]] = []
    if path.exists():
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                warnings.warn(f"{path}: skipping line {number}, which is not valid JSON.", stacklevel=3)
    return records


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    """Append one record on its own line, also when the file ends in a partially written line."""
    lead = ""
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as f:
            f.seek(-1, 2)
            lead = "" if f.read(1) == b"\n" else "\n"
    with path.open("a") as f:
        f.write(lead + json.dumps(record, default=str) + "\n")


def _read_runs(path: Path) -> Dict[str, Dict[str, Any]]:
    runs: Dict[str, Dict[str, Any]] = {}
    for record in _read_jsonl(path):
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
    tune: Optional[Mapping[str, Any]] = None,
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
        tune: ``None`` (fixed family learning rates) or ``{"num_trials": N, "space": {...}, "seed": 0}``
            (``space`` and ``seed`` optional; the space defaults to :func:`default_space`). Per model
            and dataset, a seeded random search (:func:`tune`) picks the configuration with the best
            validation log-likelihood; it is then trained for every seed and scored on the test split
            as usual. Run records carry ``tuned``, ``tuned_config``, ``num_trials``, ``tune_seed`` and
            ``space_hash``; summary rows read ``"<model> (tuned)"``. The evaluation protocol id is
            unchanged. Trials are stored under ``<out_dir>/tuning`` and reused on resume. A model
            with an explicit ``training`` override of a tuned key keeps the tuned value.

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
    tune_cfg = _tune_options(tune)
    root = get_data_root()
    records: Dict[str, Dict[str, Any]] = dict(done)
    order: List[str] = []

    for ds in dataset_entries:
        splits = None
        for model in model_entries:
            tuning_info = None
            if tune_cfg is not None:
                try:
                    if splits is None:
                        splits = _load_splits(ds, root)
                    space = tune_cfg["space"] or default_space(model.model_type)
                    found = _tune_entry(model, ds, splits, shared_training, space=space,
                                        num_trials=tune_cfg["num_trials"], seed=tune_cfg["seed"],
                                        out=out if resume else None, device=device, metric="val_ll",
                                        code_version=code_version, verbose=verbose)
                    model = _apply_config(model, found.best_config)
                    tuning_info = {"tuned": True, "tuned_config": found.best_config, "num_trials": found.num_trials,
                                   "tune_seed": tune_cfg["seed"], "space_hash": found.space_hash}
                except Exception as exc:  # the model's runs are recorded as failed
                    tuning_info = {"tuned": True, "error": f"{type(exc).__name__}: {exc}",
                                   "traceback": traceback.format_exc(limit=5)}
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
                if tuning_info is not None:
                    config["tuning"] = {k: v for k, v in tuning_info.items() if k not in ("error", "traceback")}
                run_id = _run_id(config)
                order.append(run_id)
                if done.get(run_id, {}).get("status") == "ok":
                    if verbose:
                        print(f"[skip] {model.name:<24} {ds.name:<14} seed={seed} (finished)")
                    continue
                record = {"run_id": run_id, "model": model.name, "model_type": model.model_type,
                          "dataset": ds.name, "seed": int(seed), "config": config}
                if tuning_info is not None:
                    record.update({k: v for k, v in tuning_info.items() if k not in ("error", "traceback")})
                try:
                    if tuning_info is not None and "error" in tuning_info:
                        raise RuntimeError(f"tuning failed: {tuning_info['error']}")
                    if splits is None:
                        splits = _load_splits(ds, root)
                    result = _one_run(model, ds, splits, int(seed), settings, eval_cfg, device)
                    per_sequence = result.pop("_per_sequence")
                    record.update(status="ok", **result)
                    if out is not None and per_sequence is not None:
                        try:
                            _write_per_sequence(out, record, per_sequence)
                        except OSError as exc:
                            warnings.warn(f"could not write per-sequence results of {model.name} seed {seed}: {exc}", stacklevel=2)
                except Exception as exc:  # recorded, not fatal
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                                  traceback=traceback.format_exc(limit=5))
                records[run_id] = record
                if runs_path is not None:
                    _append_jsonl(runs_path, record)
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
    separate rows; their model label then carries the settings hash. Non-finite values and runs
    that lack a metric are left out of that metric's mean and sd; ``<metric>_n`` counts the values
    that entered them.
    """
    groups: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for r in runs:
        name = f"{r['model']} (tuned)" if r.get("tuned") else r["model"]
        groups.setdefault((name, r["dataset"], _settings_key(r)), []).append(r)
    variants: Dict[Tuple[str, str], int] = {}
    for model, dataset, _ in groups:
        variants[(model, dataset)] = variants.get((model, dataset), 0) + 1
    rows = []
    for (model, dataset, key), group in groups.items():
        ok = [r for r in group if r.get("status") == "ok"]
        label = model if variants[(model, dataset)] == 1 else f"{model} [{key}]"
        row: Dict[str, Any] = {"model": label, "dataset": dataset, "n_ok": len(ok), "n_failed": len(group) - len(ok)}
        if group[0].get("tuned"):
            row["tuned"] = True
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
                row[f"{k}_mean"], row[f"{k}_sd"], row[f"{k}_n"] = mean, sd, len(vals)
        rows.append(row)
    return rows


def _fmt(row: Mapping[str, Any], metric: str) -> str:
    if f"{metric}_mean" not in row:
        return "failed" if row.get("n_failed") else "–"
    n = row.get(f"{metric}_n", row.get("n_ok", 0))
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

    Cells show the mean ± sample sd over seeds and the number of finite values behind it (which
    is below the number of seeds when a seed diverged or lacks the metric). ``models`` and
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
    variants = set()
    for r in runs.values():
        if r.get("model") != model or r.get("dataset") != dataset or r.get("status") != "ok":
            continue
        path = out / "per_sequence" / f"{r['run_id']}.json"
        if not path.exists():
            continue
        variants.add((_settings_key(r), bool(r.get("tuned")), r.get("config", {}).get("code_version")))
        if len(variants) > 1:
            raise ValueError(f"Model {model!r} on dataset {dataset!r} has finished runs with different settings, "
                             "tuning state or code versions; they are not seeds of one model. Use separate "
                             "output directories or model names.")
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
    per-sequence log-likelihood is averaged over its seeds first. All finished runs of a model
    name must share one configuration (settings, tuning state, code version), else ``ValueError``.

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
# Tuning
# ---------------------------------------------------------------------------------------------

_SPACE_KINDS = ("log_uniform", "uniform", "choice", "int")
_CONFIG_SECTIONS = ("training", "arch")


@dataclass
class TuneResult:
    """Outcome of :func:`tune`."""

    best_config: Dict[str, Any]
    """Dotted config key -> value of the trial with the best validation score."""
    best_score: float
    trials: List[Dict[str, Any]]
    """One record per trial: ``index``, ``config``, ``score`` (``None`` if the trial failed), ``status``."""
    space_hash: str
    num_trials: int
    seed: int
    metric: str = "val_ll"


def default_space(model_type: str) -> Dict[str, Tuple]:
    """Small default search space: learning rate per family, plus weight decay for neural models.

    Classical models: learning rate log-uniform in [1e-3, 3e-1]. Neural models: learning rate
    log-uniform in [1e-4, 3e-2] and weight decay log-uniform in [1e-6, 1e-1].
    """
    family = model_family(model_type)
    if family == "classical":
        return {"training.learning_rate": ("log_uniform", 1e-3, 3e-1)}
    if family == "neural":
        return {"training.learning_rate": ("log_uniform", 1e-4, 3e-2),
                "training.weight_decay": ("log_uniform", 1e-6, 1e-1)}
    raise ValueError(f"No default search space for {family} model {model_type!r}.")


def _validate_space(space: Any) -> Dict[str, Tuple]:
    if not isinstance(space, Mapping) or not space:
        raise ValueError("space must be a non-empty dict of config key -> spec.")
    out: Dict[str, Tuple] = {}
    for key, spec in space.items():
        if not isinstance(key, str) or not key or key.startswith(".") or key.endswith("."):
            raise ValueError(f"space: invalid key {key!r}.")
        if key.split(".")[0] in _CONFIG_SECTIONS and "." not in key:
            raise ValueError(f"space: key {key!r} names a section, not a setting.")
        if not isinstance(spec, (tuple, list)) or not spec or spec[0] not in _SPACE_KINDS:
            raise ValueError(f"space[{key!r}]: spec must start with one of {_SPACE_KINDS}, got {spec!r}.")
        kind = spec[0]
        if kind == "choice":
            if len(spec) != 2 or not isinstance(spec[1], (list, tuple)) or len(spec[1]) == 0:
                raise ValueError(f"space[{key!r}]: ('choice', [values]) needs a non-empty list.")
            out[key] = ("choice", list(spec[1]))
            continue
        if len(spec) != 3:
            raise ValueError(f"space[{key!r}]: ({kind!r}, lo, hi) expected, got {spec!r}.")
        lo, hi = spec[1], spec[2]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (lo, hi)):
            raise ValueError(f"space[{key!r}]: bounds must be finite numbers, got {spec!r}.")
        if not lo < hi:
            raise ValueError(f"space[{key!r}]: need lo < hi, got {lo} and {hi}.")
        if kind == "log_uniform" and lo <= 0:
            raise ValueError(f"space[{key!r}]: log_uniform needs lo > 0, got {lo}.")
        if kind == "int" and not (float(lo).is_integer() and float(hi).is_integer()):
            raise ValueError(f"space[{key!r}]: int bounds must be integers, got {spec!r}.")
        out[key] = (kind, lo, hi)
    return out


def _space_hash(space: Mapping[str, Tuple]) -> str:
    return _run_id({"space": {k: list(v) for k, v in space.items()}})[:8]


def _sample_trials(space: Mapping[str, Tuple], num_trials: int, seed: int) -> List[Dict[str, Any]]:
    """``num_trials`` configurations drawn in order from one generator; a prefix does not depend on the total."""
    rng = np.random.default_rng(seed)
    keys = sorted(space)
    trials = []
    for _ in range(num_trials):
        cfg: Dict[str, Any] = {}
        for key in keys:
            kind, *args = space[key]
            if kind == "log_uniform":
                cfg[key] = float(math.exp(rng.uniform(math.log(args[0]), math.log(args[1]))))
            elif kind == "uniform":
                cfg[key] = float(rng.uniform(args[0], args[1]))
            elif kind == "int":
                cfg[key] = int(rng.integers(int(args[0]), int(args[1]) + 1))
            else:
                cfg[key] = args[0][int(rng.integers(0, len(args[0])))]
        trials.append(cfg)
    return trials


def _apply_config(model: ModelEntry, config: Mapping[str, Any]) -> ModelEntry:
    """Copy of ``model`` with dotted ``config`` keys set (``training.*``, ``arch.*``, nested arch fields as ``arch.encoder.n_embd``; a bare key is a training key)."""
    arch, training = copy.deepcopy(dict(model.arch)), dict(model.training)
    for key, value in config.items():
        section, _, rest = key.partition(".")
        if section == "arch" and rest:
            *parents, leaf = rest.split(".")
            node = arch
            for part in parents:
                if not isinstance(node.get(part), dict):
                    node[part] = {}
                node = node[part]
            node[leaf] = value
        elif section == "training" and rest:
            training[rest] = value
        else:
            training[key] = value
    return ModelEntry(name=model.name, model_type=model.model_type, arch=arch, training=training)


def _tune_options(tune: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if tune is None:
        return None
    if not isinstance(tune, Mapping):
        raise ValueError("tune must be None or a dict with num_trials and optionally space and seed.")
    unknown = set(tune) - {"num_trials", "space", "seed"}
    if unknown:
        raise ValueError(f"tune: unknown keys {sorted(unknown)} (expected num_trials, space, seed).")
    num_trials = int(tune.get("num_trials", 20))
    if num_trials < 1:
        raise ValueError(f"tune: num_trials must be >= 1, got {num_trials}.")
    space = _validate_space(tune["space"]) if tune.get("space") is not None else None
    return {"num_trials": num_trials, "space": space, "seed": int(tune.get("seed", 0))}


def _fit_trial(model: ModelEntry, splits, seed: int, settings: Dict[str, Any], device) -> float:
    """Train on the train split and return the best validation log-likelihood; never reads the test split."""
    train, val, _, D, terminating, roles = splits
    torch.manual_seed(seed)
    context = list(roles.context_types) if roles is not None else None
    stats = DatasetStats.from_sequences(train, D=D, terminating=terminating, context_types=context)
    kwargs = {"token_roles": roles} if roles is not None else {}
    tpp = create_model(model.model_type, D, arch=model.arch or None, terminating=terminating, seed=seed,
                       dataset_stats=stats, **kwargs)
    settings = dict(settings)
    cfg = default_fit_config(num_steps=settings.pop("num_steps"), learning_rate=settings.pop("learning_rate"),
                             eval_freq=settings.pop("eval_freq"), batch_size=settings.pop("batch_size"), **settings)
    cfg.arch.seed = seed
    fitted = fit(tpp, train, val, cfg, device=device)
    score = fitted.best_val_ll
    return float(score) if score is not None and math.isfinite(score) else float("-inf")


def _tune_entry(model: ModelEntry, ds: DatasetEntry, splits, shared_training: Mapping[str, Any], *,
                space: Mapping[str, Tuple], num_trials: int, seed: int,
                out: Optional[Path], device, metric: str, code_version: str, verbose: bool = False) -> TuneResult:
    if metric != "val_ll":
        raise ValueError(f"metric must be 'val_ll', got {metric!r}.")
    space = _validate_space(space)
    space_hash = _space_hash(space)
    # Trials are reusable only for the same training settings, architecture, data, seed and code.
    context = _run_id({"model": model.model_type, "arch": model.arch,
                       "training": _training_settings(shared_training, model),
                       "dataset": ds.describe(), "seed": seed, "metric": metric, "code_version": code_version})
    path = None
    stored: Dict[int, Dict[str, Any]] = {}
    if out is not None:
        path = out / "tuning" / f"{model.name}_{ds.name}_{space_hash}.jsonl"
        if path.exists():
            for rec in _read_jsonl(path):
                if rec.get("context") == context and rec.get("status") in ("ok", "failed"):
                    stored[int(rec["index"])] = rec
        path.parent.mkdir(parents=True, exist_ok=True)
    configs = _sample_trials(space, num_trials, seed)
    trials = []
    for i, config in enumerate(configs):
        rec = stored.get(i)
        if rec is not None and rec["config"] == config:
            trials.append(rec)
            continue
        entry = _apply_config(model, config)
        rec = {"index": i, "config": config, "context": context}
        try:
            rec.update(score=_fit_trial(entry, splits, seed, _training_settings(shared_training, entry), device),
                       status="ok")
        except Exception as exc:  # a diverging configuration does not end the search
            rec.update(score=None, status="failed", error=f"{type(exc).__name__}: {exc}")
        if path is not None:
            _append_jsonl(path, rec)
        trials.append(rec)
        if verbose:
            print(f"[tune {i + 1:>3}/{num_trials}] {model.name:<24} {ds.name:<14} score={rec['score']}")
    scored = [t for t in trials if t["status"] == "ok" and t["score"] is not None and math.isfinite(t["score"])]
    if not scored:
        raise RuntimeError(f"All {num_trials} tuning trials of {model.name!r} on {ds.name!r} failed.")
    best = max(scored, key=lambda t: (t["score"], -t["index"]))
    public = [{k: v for k, v in t.items() if k != "context"} for t in trials]
    return TuneResult(best_config=dict(best["config"]), best_score=float(best["score"]), trials=public,
                      space_hash=space_hash, num_trials=num_trials, seed=seed, metric=metric)


def tune(
    model: Union[str, Mapping[str, Any], ModelEntry],
    dataset: Union[str, Mapping[str, Any], Callable, DatasetEntry],
    *,
    space: Optional[Mapping[str, Tuple]] = None,
    num_trials: int = 20,
    seed: int = 0,
    training: Optional[Mapping[str, Any]] = None,
    dataset_cfg: Optional[Mapping[str, Any]] = None,
    eval: Optional[Mapping[str, Any]] = None,
    out_dir: Optional[Union[str, Path]] = None,
    device: Optional[str] = "cpu",
    metric: str = "val_ll",
) -> TuneResult:
    """Seeded random search for one model on one dataset, scored on the validation split only.

    Every trial trains on the train split with a sampled configuration and is scored by the best
    validation log-likelihood per event of that training run (higher is better). The test split is
    never evaluated. Trials are drawn from ``numpy.random.default_rng(seed)`` and are therefore
    deterministic; the first ``k`` trials do not depend on ``num_trials``.

    Args:
        model: Model type, ``{model_type, arch, training}`` dict or :class:`ModelEntry`.
        dataset: Benchmark name, ``{dataset_type, **cfg}``, loader ``() -> (train, val, test, D)`` or
            :class:`DatasetEntry`.
        space: Dotted config key -> spec: ``("log_uniform", lo, hi)``, ``("uniform", lo, hi)``,
            ``("choice", [values])`` or ``("int", lo, hi)`` (inclusive). Keys are ``training.<field>``
            (or a bare training field) and ``arch.<field>``. Default: :func:`default_space`.
        num_trials: Number of configurations tried.
        seed: Seed of the search and of the model initialisation in every trial.
        training: Shared training settings as in :func:`run_benchmark` (``num_steps`` etc.).
        dataset_cfg: Config keys added to a registered dataset.
        eval: Accepted for symmetry with :func:`run_benchmark`; tuning does not evaluate on test.
        out_dir: If given, trials are stored in ``<out_dir>/tuning/<model>_<dataset>_<spacehash>.jsonl``
            and finished trials are reused on a repeated call with the same settings.
        device: Training device.
        metric: ``"val_ll"``.

    Returns:
        A :class:`TuneResult` with the best configuration (``{key: value}``) and all trials.
    """
    if isinstance(model, Mapping):
        model_entry = _model_entries({str(model.get("name", model.get("model_type", "model"))): {
            k: v for k, v in model.items() if k != "name"}})[0]
    else:
        model_entry = _model_entries([model])[0]
    if isinstance(dataset, Mapping):
        (ds,) = _dataset_entries({str(dataset.get("name", dataset.get("dataset_name", "dataset"))): {
            k: v for k, v in dataset.items() if k != "name"}}, dict(dataset_cfg or {}))
    elif isinstance(dataset, str) or isinstance(dataset, DatasetEntry):
        (ds,) = _dataset_entries([dataset], dict(dataset_cfg or {}))
    else:
        (ds,) = _dataset_entries({getattr(dataset, "__name__", "dataset"): dataset}, dict(dataset_cfg or {}))
    if num_trials < 1:
        raise ValueError(f"num_trials must be >= 1, got {num_trials}.")
    space = _validate_space(space if space is not None else default_space(model_entry.model_type))
    out = Path(out_dir) if out_dir is not None else None
    return _tune_entry(model_entry, ds, _load_splits(ds, get_data_root()), dict(training or {}), space=space,
                       num_trials=num_trials, seed=seed, out=out, device=device,
                       metric=metric, code_version=_code_version())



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
    allowed = {"models", "datasets", "seeds", "training", "eval", "dataset_cfg", "out_dir", "tune"}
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
        tune=spec.get("tune"),
        out_dir=args.out or spec.get("out_dir", "benchmark_results"),
        device=args.device,
        resume=not args.no_resume,
    )
    print()
    print(result.markdown)
    print(f"Results: {result.out_dir}")


if __name__ == "__main__":
    main()

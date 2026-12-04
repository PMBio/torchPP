"""The run pipeline behind ``train.py``: data, statistics, model, fit, save, test evaluation, metrics file.

``train.py`` is a thin command-line wrapper around :func:`run_fit`; a sweep driver can call it from
Python with a :class:`~torchpp.training.config.FitConfig` instead of copying the script. The module
sits above ``torchpp.training`` and ``torchpp.evaluation`` (the training layer imports no evaluation
code). :func:`evaluate_split` and :func:`eval_options` are the single place that maps an evaluation
config onto :func:`~torchpp.evaluation.next_event.evaluate_tpp`; ``evaluate.py`` uses them as well. Only
``train.py``, ``evaluate.py`` and tests import this module.

.. code-block:: python

    from torchpp.experiment import run_fit
    from torchpp.training.config_utils import load_config
    from torchpp.training.config import FitConfig

    config = load_config(FitConfig, ["-c", "default_fit", "-c", "model/thp", "-c", "data/taxi"])
    outcome = run_fit(config, root=".")
    outcome.result.best_val_ll, outcome.test_metrics
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
from omegaconf import OmegaConf

from torchpp.data.base_dataset import TPPDataset
from torchpp.data.registry import get_data_root
from torchpp.evaluation.next_event import evaluate_tpp, format_metrics
from torchpp.tpp.base_tpp import GenerativeTPP, TemporalPointProcess
from torchpp.training.checkpoint import save_model
from torchpp.training.config import EvalConfig, FitConfig
from torchpp.training.model_factory import create_model
from torchpp.training.registry import resolve_model_type
from torchpp.training.trainer import FitResult, fit
from torchpp.training.training_helpers import (
    eval_split_report,
    init_wandb_run,
    load_dataset_stats,
    load_test_dataset,
    load_train_val_datasets,
    make_collate_fns,
    make_train_val_dataloaders,
    print_dataset_stats,
    print_test_split_note,
    resolve_save_path,
    truncate_sequences_for_eval,
)
from torchpp.utils.batching import print_length_analysis
from torchpp.utils.compile_utils import unwrap_compiled
from torchpp.utils.event_data import DatasetStats, MVEventData

try:
    import wandb
except ImportError:  # pragma: no cover
    wandb = None


@dataclass
class RunData:
    """Training and validation splits of a run with the quantities derived from them."""

    train: TPPDataset
    val: TPPDataset
    D: int
    """Number of event types."""
    stats: Optional[DatasetStats]
    """Dataset statistics for model initialisation (``None`` with ``stats.enable=false``)."""


@dataclass
class RunOutcome:
    """Result of :func:`run_fit`."""

    result: FitResult
    """Training outcome; ``result.model`` holds the best validation weights."""
    model: TemporalPointProcess
    save_path: Path
    """The saved model file. Beside it: ``.yaml`` (the config), ``.metrics.json`` and the resume ``.ckpt``."""
    generative: bool
    """A generative model reports a loss instead of a log-likelihood and has no test log-likelihood."""
    test_metrics: Optional[dict] = None
    test_report: dict = field(default_factory=dict)
    """How much of the test split was evaluated (:func:`~torchpp.training.training_helpers.eval_split_report`)."""
    wandb_run: Any = None
    metrics_path: Optional[Path] = None


def eval_options(eval_cfg: EvalConfig) -> dict[str, Any]:
    """The :func:`~torchpp.evaluation.next_event.evaluate_tpp` keyword arguments that an ``EvalConfig`` sets."""
    return dict(
        eval_batch_size=eval_cfg.eval_batch_size,
        compute_marginals=eval_cfg.compute_marginal_type,
        integrate_marginal_via_grid=eval_cfg.integrate_marginal_via_grid,
        grid_points_per_unit_time=eval_cfg.grid_points_per_unit_time,
    )


def evaluate_split(
    model: TemporalPointProcess,
    sequences: Union[TPPDataset, Sequence[MVEventData]],
    *,
    device: str,
    verbose: bool = False,
    **options: Any,
) -> dict:
    """Test metrics of ``model`` on ``sequences``: :func:`~torchpp.evaluation.next_event.evaluate_tpp`.

    ``options`` are ``evaluate_tpp`` keyword arguments (``eval_batch_size``, ``compute_marginals``,
    ``integrate_marginal_via_grid``, ``grid_points_per_unit_time``, ``method``); ``eval_options(config.eval)``
    gives the ones of an ``EvalConfig``. ``train.py`` and ``evaluate.py`` evaluate with the config's options.
    """
    return evaluate_tpp(model=model, sequences=sequences, device=device, verbose=verbose, **options)


def load_run_data(config: FitConfig, root: Path, *, data_root: Optional[Path] = None) -> RunData:
    """Load the train and validation splits and the dataset statistics (cached under ``root``); prints a summary."""
    data_root = get_data_root() if data_root is None else data_root
    dataset_train, dataset_val, D = load_train_val_datasets(config.dataset_type, dict(config.dataset), data_root)
    stats = load_dataset_stats(config.stats, root, dataset_train, D, config.dataset_type, dict(config.dataset))
    if stats is not None:
        print_dataset_stats(stats, dataset_train)
    if config.batching.analyze_lengths:
        print_length_analysis(list(dataset_train))
        if len(dataset_val) > 0:
            print("\nValidation set:")
            print_length_analysis(list(dataset_val))
    return RunData(train=dataset_train, val=dataset_val, D=D, stats=stats)


def make_run_loaders(config: FitConfig, data: RunData):
    """Train and validation dataloaders for the batching and truncation settings of ``config``."""
    collate_fn_train, collate_fn_val = make_collate_fns(
        config.batching, config.arch.seed, has_origin=data.train.token_roles.has_origin
    )
    if config.batching.max_sequence_length is not None:
        print(
            f"\nSequence truncation: max_length={config.batching.max_sequence_length}, "
            f"strategy='{config.batching.truncation_strategy}'"
        )
    return make_train_val_dataloaders(
        data.train, data.val, config.batching, config.arch.seed, collate_fn_train, collate_fn_val
    )


def build_run_model(config: FitConfig, data: RunData) -> TemporalPointProcess:
    """The model of ``config`` for ``data`` (compiled when ``compile.enable``); seeds the global RNG for training."""
    model = create_model(
        model_type=config.model_type,
        D=data.D,
        arch=config.arch,
        terminating=data.train.terminating,
        seed=config.arch.seed,
        dataset_stats=data.stats,
        token_roles=data.train.token_roles,
        verbose=True,
    )
    # Global RNG draws during training (dropout, Monte-Carlo integration) follow the same seed.
    torch.manual_seed(config.arch.seed)
    if config.compile.enable:
        print(f"\ntorch.compile(mode='{config.compile.mode}', backend='{config.compile.backend}')…")
        model = torch.compile(model, mode=config.compile.mode, backend=config.compile.backend)  # type: ignore
    return model


def _fit_with_profiler(model, loaders, config: FitConfig, **kwargs) -> FitResult:
    """:func:`~torchpp.training.trainer.fit` inside a ``torch.profiler`` session (``profiling.*``)."""
    from torch.profiler import ProfilerActivity, profile

    print(f"\nProfiling enabled: {config.profiling.steps} steps after 5 warmup steps")
    print(f"Profile output: {config.profiling.output}")
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=1, warmup=5, active=config.profiling.steps, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler("./profiler_logs"),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        result = fit(model, *loaders, config, profiler=prof, **kwargs)
    prof.export_chrome_trace(config.profiling.output)
    print(f"\nProfile trace saved to: {config.profiling.output}")
    print("\n" + "=" * 60)
    print("Profiler Summary (sorted by CUDA time):")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
    print("\n" + "=" * 60)
    print("Profiler Summary (sorted by CPU time):")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))
    return result


def _evaluate_test_split(model, config: FitConfig, data: RunData, data_root: Path) -> tuple[dict, dict]:
    """``(metrics, report)`` of the test split, under the truncation policy of training."""
    print("\n" + "=" * 60)
    print("Running Test Evaluation")
    print("=" * 60)
    test_dataset = load_test_dataset(config.dataset_type, dict(config.dataset), data_root, config.eval.limit_test_size)
    eval_sequences: Union[TPPDataset, list[MVEventData]] = test_dataset
    if config.batching.max_sequence_length is not None:
        print(
            "Applying training truncation policy to test split: "
            f"max_length={config.batching.max_sequence_length}, "
            f"strategy='{config.batching.truncation_strategy}'"
        )
        eval_sequences = truncate_sequences_for_eval(
            list(test_dataset),
            max_length=config.batching.max_sequence_length,
            strategy=config.batching.truncation_strategy,
            seed=config.arch.seed,
            has_origin=data.train.token_roles.has_origin,
        )
    report = eval_split_report(test_dataset)
    print_test_split_note(report)

    print("\nEvaluating model on test set…")
    metrics = evaluate_split(model, eval_sequences, device=config.device, verbose=True, **eval_options(config.eval))
    print("\n" + "=" * 60)
    print("Test Evaluation Results:")
    print("=" * 60)
    print(format_metrics(metrics, prefix="  "))
    return metrics, report


def run_fit(config: FitConfig, root: Union[str, Path], *, data_root: Optional[Path] = None) -> RunOutcome:
    """Train the model of ``config``, save it, evaluate it on the test split and write the metrics file.

    Args:
        config: A loaded :class:`~torchpp.training.config.FitConfig` (``load_config`` resolves ``arch.seed``
            and ``device``).
        root: Directory that holds the statistics cache and the default model directory (``train.py`` passes
            the repository root).
        data_root: Dataset root; default :func:`~torchpp.data.registry.get_data_root`.

    ``config`` is not modified, so one object can serve several calls.

    Writes ``<save path>``, ``.yaml``, ``.metrics.json`` and the resume checkpoint beside it, and prints
    progress to stdout.
    """
    config = copy.deepcopy(config)  # the caller's config is not modified (W&B run name, ...)
    root = Path(root)
    data_root = get_data_root() if data_root is None else data_root
    data = load_run_data(config, root, data_root=data_root)
    loaders = make_run_loaders(config, data)
    model = build_run_model(config, data)
    run_name = model.run_name

    dataset_name = config.dataset.get("dataset_name")
    save_subdir = f"{config.dataset_type}/{dataset_name}" if dataset_name else config.dataset_type
    save_path = resolve_save_path(config.save, root, run_name, save_subdir)
    print(f"Model will be saved to: {save_path}")
    # The resume checkpoint lives beside the model file. It is stable only when the save path is stable
    # across launches (save.overwrite=true); auto_increment would move it and defeat resume.
    checkpoint_path = save_path.with_suffix(".ckpt")
    if config.save.checkpoint_freq > 0:
        print(f"Resumable checkpoint every {config.save.checkpoint_freq} steps → {checkpoint_path}"
              f"{' (resume enabled)' if config.save.resume else ''}")

    if config.wandb.run_name is None:
        config.wandb.run_name = run_name
    wandb_run = init_wandb_run(config.wandb, config)

    num_epochs = (config.training.num_steps * config.batching.batch_size) / max(len(data.train), 1)
    print(f"\nApprox. epochs: {num_epochs:.2f}")
    print("Starting training…")
    generative = isinstance(unwrap_compiled(model), GenerativeTPP)
    if generative:
        print(
            "(Generative model: no likelihood exists. 'Val loss (per event)' is the training objective on the "
            "validation set per event; lower is better. No test log-likelihood is computed.)\n"
        )
    else:
        print(
            "('Val LL (per event)' is the validation-set log-likelihood per scored event: full sequences, "
            "survival term included. The test reports the same quantity as ll_per_event.)\n"
        )

    fit_kwargs = dict(
        wandb_run=wandb_run,
        checkpoint_path=checkpoint_path,
        resume=config.save.resume,
        checkpoint_freq=config.save.checkpoint_freq,
        verbose=True,
    )
    if config.profiling.enable:
        result = _fit_with_profiler(model, loaders, config, **fit_kwargs)
    else:
        result = fit(model, *loaders, config, **fit_kwargs)

    save_model(
        save_path,
        result.model,
        model_type=resolve_model_type(config.model_type),
        arch=config.arch,
        D=data.D,
        seed=config.arch.seed,
        dataset_type=config.dataset_type,
        dataset=dict(config.dataset),
        batching={
            "max_sequence_length": config.batching.max_sequence_length,
            "truncation_strategy": config.batching.truncation_strategy,
        },
    )
    save_path.with_suffix(".yaml").write_text(OmegaConf.to_yaml(OmegaConf.structured(config)))
    print(f"\nModel saved to {save_path} (config: {save_path.with_suffix('.yaml')})")

    print("\nTraining complete!")
    lbl, sign = ("loss", -1.0) if generative else ("LL", 1.0)
    if result.train_ll:
        print(f"  Final train {lbl}: {sign * result.train_ll[-1]:.4f}")
    if result.val_ll:
        print(f"  Final val {lbl}  : {sign * result.val_ll[-1]:.4f}")
        if result.best_val_ll is None:
            print(f"  Best  val {lbl}  : none (no finite validation value)")
        else:
            print(f"  Best  val {lbl}  : {sign * result.best_val_ll:.4f}")

    test_metrics: Optional[dict] = None
    test_report: dict = {}
    if config.eval.run_test_eval and generative:
        print(
            "\nSkipping the test evaluation: it reports likelihood-based metrics, which a generative model "
            "does not have. Evaluate samples instead (torchpp.evaluation.forecast.forecast_samples)."
        )
    elif config.eval.run_test_eval:
        test_metrics, test_report = _evaluate_test_split(result.model, config, data, data_root)

    best_val_ll = result.best_val_ll
    metrics_path = save_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(
        {
            **({"best_val_loss": None if best_val_ll is None else -best_val_ll} if generative else {"best_val_ll": best_val_ll}),
            "steps": result.steps,
            "test": test_metrics,
            **test_report,
        },
        indent=2,
        default=float,
    ))
    print(f"Metrics written to {metrics_path}")
    return RunOutcome(
        result=result,
        model=result.model,
        save_path=save_path,
        generative=generative,
        test_metrics=test_metrics,
        test_report=test_report,
        wandb_run=wandb_run,
        metrics_path=metrics_path,
    )


def log_wandb_summary(outcome: RunOutcome) -> None:
    """Log the final metrics of a run to its W&B run and finish it (no-op without a run)."""
    if outcome.wandb_run is None or wandb is None:
        return
    result, best_val_ll = outcome.result, outcome.result.best_val_ll
    final_train_ll = float(result.train_ll[-1]) if result.train_ll else None
    final_val_ll = float(result.val_ll[-1]) if result.val_ll else None

    if outcome.generative:  # a loss, not a log-likelihood
        wandb.summary["best_val_loss"] = None if best_val_ll is None else -best_val_ll
        wandb.summary["final_val_loss"] = None if final_val_ll is None else -final_val_ll
        wandb.summary["final_train_loss"] = None if final_train_ll is None else -final_train_ll
    else:
        wandb.summary["best_val_ll"] = best_val_ll
        wandb.summary["final_val_ll"] = final_val_ll
        wandb.summary["final_train_ll"] = final_train_ll

    if outcome.test_metrics is not None:
        for key, value in outcome.test_metrics.items():
            wandb.summary[f"test_{key}"] = value

    if outcome.generative:
        payload = {
            "final/train_loss": None if final_train_ll is None else -final_train_ll,
            "final/val_loss": None if final_val_ll is None else -final_val_ll,
            "final/best_val_loss": None if best_val_ll is None else -best_val_ll,
            "artifact/save_path": str(outcome.save_path),
        }
    else:
        payload = {
            "final/train_log_likelihood": final_train_ll,
            "final/val_log_likelihood": final_val_ll,
            "final/best_val_log_likelihood": best_val_ll,
            "artifact/save_path": str(outcome.save_path),
        }
    if outcome.test_metrics is not None:
        for key, value in outcome.test_metrics.items():
            payload[f"test/{key}"] = value

    wandb.log(payload)
    wandb.finish()

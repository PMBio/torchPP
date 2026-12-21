"""Standalone evaluation entry point for trained TPP models.

A checkpoint written by ``train.py`` (or :func:`torchpp.training.save_model`) records its
model and dataset, so ``model_path`` is enough. A data preset or ``dataset.*`` on the command
line selects another dataset, and ``arch.ci.*=...`` / ``arch.sampling.*=...`` change the
integration or sampling settings of the loaded model (e.g. a finer integration grid). The model
itself is rebuilt from the file; any other ``arch.*`` key is an error.

Usage examples
--------------
.. code-block:: bash

    python evaluate.py -c default_eval model_path=models/benchmark/taxi/thp.pth

    # finer integration grid
    python evaluate.py -c default_eval model_path=models/benchmark/taxi/thp.pth arch.ci.n_points=500
"""

import json
import warnings
import sys
from pathlib import Path

from omegaconf.errors import MissingMandatoryValue

# Importing the data package triggers @register_dataset decorators for all
# built-in dataset classes.
import torchpp.data  # noqa: F401
from torchpp.training.checkpoint import load_model, read_checkpoint, truncation_warning
from torchpp.training.config import StandaloneEvalConfig
from torchpp.training.config_utils import load_config, print_config
from torchpp.data.registry import get_data_root
from torchpp.training.training_helpers import load_test_dataset, print_test_split_note, eval_split_report
from torchpp.evaluation.next_event import format_metrics
from torchpp.utils.init_record import decode_init
from torchpp.experiment import eval_options, evaluate_split


def _arch_settings(arch) -> dict:
    """``ci`` / ``sampling`` settings from ``arch`` (CLI keys and ``-c`` files); any other key is an error."""
    settings = {}
    for key, value in dict(arch).items():
        if key not in ("ci", "sampling"):
            raise ValueError(
                f"arch.{key}: the model is rebuilt from the checkpoint; only arch.ci.<field> and "
                "arch.sampling.<field> can be set."
            )
        if value:
            settings[key] = dict(value)
    return settings


def main() -> None:
    argv = sys.argv[1:]
    try:
        run(argv)
    except MissingMandatoryValue as err:
        key = getattr(err, "full_key", "") or str(err)
        sys.exit(f"error: missing required value '{key}' (set {key}=...).")
    except (ValueError, FileNotFoundError, RuntimeError) as err:
        sys.exit(f"error: {err}")


def run(argv: list[str]) -> None:
    config: StandaloneEvalConfig = load_config(
        StandaloneEvalConfig,
        argv=argv,
        configs_dir=Path(__file__).resolve().parent / "configs",
        description="Evaluate a saved checkpoint on a test set (model_path=<file>).",
    )
    print_config(config, title="Evaluation Configuration")

    model_path = Path(config.model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"model_path={model_path} does not exist.")
    ckpt = read_checkpoint(model_path)
    truncation_msg = truncation_warning(ckpt)
    if truncation_msg is not None:
        warnings.warn(truncation_msg, stacklevel=2)

    settings = _arch_settings(config.arch)
    if config.dataset:
        dataset_type, dataset_cfg = config.dataset_type, dict(config.dataset)
    else:
        dataset_type = ckpt["dataset_type"] or config.dataset_type
        dataset_cfg = dict(ckpt["dataset"] or {})

    test_dataset = load_test_dataset(
        dataset_type,
        dataset_cfg,
        get_data_root(),
        limit_test_size=config.eval.limit_test_size,
    )
    D = test_dataset.num_event_types
    if ckpt["D"] != D:
        raise ValueError(f"{model_path} was trained with D={ckpt['D']} event types; the test set has {D}.")
    terminating, roles = test_dataset.terminating, test_dataset.token_roles
    for key, saved, data_value in (
        ("terminating", ckpt["terminating"], terminating),
        ("has_origin", decode_init(ckpt["token_roles"]).has_origin, roles.has_origin),
    ):
        if bool(saved) != bool(data_value):
            raise ValueError(f"{model_path} was trained with {key}={saved}; the test set has {key}={data_value}.")
    print(f"  {D} event types, terminating={terminating}")

    model = load_model(model_path, device=config.device, **settings)
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} parameters)")

    test_report = eval_split_report(test_dataset)
    print_test_split_note(test_report)

    print("\nEvaluating model on test set…")
    metrics = evaluate_split(model, test_dataset, device=config.device, verbose=True, **eval_options(config.eval))

    print("\n" + "=" * 60)
    print("Test Evaluation Results:")
    print("=" * 60)
    print(format_metrics(metrics, prefix="  "))
    print("=" * 60)

    out = Path(config.output_path) if config.output_path else model_path.with_suffix(".eval.json")
    out.write_text(json.dumps(
        {
            "model_path": str(model_path),
            "model_type": ckpt["model_type"] or ckpt["class"],
            "dataset_type": dataset_type,
            "dataset": dataset_cfg,
            **test_report,
            "metrics": metrics,
        },
        indent=2,
        default=float,
    ))
    print(f"Metrics written to {out}")


if __name__ == "__main__":
    main()

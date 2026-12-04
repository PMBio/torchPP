"""Unified training entry point for TorchPP.

Dataset selection is controlled by the ``dataset_type`` field in the config
(built in: ``"benchmark"``); the same script covers every registered dataset.

Usage examples
--------------
.. code-block:: bash

    # spline-baseline Hawkes on Taxi
    python train.py -c default_fit -c model/spline_exp_hawkes -c data/taxi

    # SAHP on Retweet
    python train.py -c default_fit -c model/sahp -c data/retweet

    # CPU run with a short schedule
    python train.py -c default_fit -c model/const_exp_hawkes -c data/taxi \\
        training.num_steps=500 device=cpu

Datasets must be available locally. For the benchmark datasets run::

    python scripts/data_prep/download_benchmark_datasets.py
"""

import sys
from pathlib import Path

from omegaconf.errors import MissingMandatoryValue

# Importing the data package triggers @register_dataset decorators for all
# built-in dataset classes.
import torchpp.data  # noqa: F401
from torchpp.experiment import log_wandb_summary, run_fit
from torchpp.training.config import FitConfig
from torchpp.training.config_utils import load_config, print_config


def main() -> None:
    """Unified training entry point. Dataset selection is driven by config."""
    try:
        run()
    except MissingMandatoryValue as err:
        key = getattr(err, "full_key", "") or str(err)
        hint = " Add -c model/<type>." if "model_type" in key else ""
        sys.exit(f"error: missing required value '{key}' (set {key}=...).{hint}")
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"error: {err}")


def run() -> None:
    """Load the config, train, save and evaluate (see :func:`main` for error handling)."""
    root = Path(__file__).resolve().parent
    config: FitConfig = load_config(
        FitConfig,
        configs_dir=root / "configs",
        description="Train a TPP model from YAML presets and key=value overrides, save it and evaluate it.",
    )
    print_config(config, title="Training Configuration")
    log_wandb_summary(run_fit(config, root))


if __name__ == "__main__":
    main()

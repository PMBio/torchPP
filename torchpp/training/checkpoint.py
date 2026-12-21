"""Self-describing model checkpoints.

A checkpoint written by :func:`save_model` stores the weights, the model class with the
arguments it was constructed with, its integration / sampling configs, the format version and
the TorchPP version; when the model was built by
:func:`~torchpp.training.model_factory.create_model` it also stores the ``model_type`` and
architecture. :func:`load_model` rebuilds the model from the file alone.

A file that holds only a ``state_dict`` is not a checkpoint: build the model and load it with
``model.load_state_dict(torch.load(path))``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, Union

import torch

from torchpp.training._schema import check_overrides
from torchpp.training.arch import build_arch
from torchpp.utils.compile_utils import unwrap_compiled
from torchpp.utils.init_record import resolve_ref, decode_init, encode_init

CHECKPOINT_FORMAT = 3
"""Version of the file layout written by :func:`save_model` and read by :func:`read_checkpoint`."""


_unwrap = unwrap_compiled


def _torchpp_version() -> str:
    import torchpp

    return torchpp.__version__


def _registered_type_of(model: torch.nn.Module) -> Optional[str]:
    """The registered ``model_type`` whose class is exactly ``type(model)``, if unique."""
    from torchpp.training.registry import MODEL_REGISTRY

    matches = [name for name, spec in MODEL_REGISTRY.items() if spec.cls is type(model)]
    return matches[0] if len(matches) == 1 else None


def _penalty_spec(model) -> Optional[dict[str, Any]]:
    """The model's excitation-matrix penalty as a dict, or ``None``."""
    spec = getattr(model, "structure_penalty", None)
    return dataclasses.asdict(spec) if spec is not None else None


def save_model(
    path: Union[str, Path],
    model: torch.nn.Module,
    *,
    seed: Optional[int] = None,
    dataset_type: Optional[str] = None,
    dataset: Optional[dict] = None,
    batching: Optional[dict] = None,
) -> Path:
    """Write ``model`` and everything needed to rebuild it to ``path``; return the path.

    The model's recorded constructor arguments and its integration / sampling configs are
    stored, so :func:`load_model` rebuilds any model exactly, however it was constructed. The
    ``model_type`` and architecture that :func:`create_model` recorded on the model are stored as
    well. ``seed``, ``dataset_type`` and ``dataset`` record how the model was trained, and
    ``batching`` the training truncation settings (``max_sequence_length``, ``truncation_strategy``).
    """
    model = _unwrap(model)
    if getattr(model, "_init_args", None) is None:
        raise ValueError(f"{type(model).__name__} does not record its constructor arguments and cannot be saved.")
    model_type = getattr(model, "model_type", None) or _registered_type_of(model)
    arch = getattr(model, "arch_config", None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "torchpp_version": _torchpp_version(),
        "state_dict": model.state_dict(),
        "class": f"{type(model).__module__}:{type(model).__qualname__}",
        "init_args": encode_init(model._init_args),
        "ci_config": encode_init(getattr(model, "_ci_config_override", None)),
        "sampling_config": encode_init(getattr(model, "_sampling_config_override", None)),
        "structure_penalty": _penalty_spec(model),
        "model_type": model_type,
        "arch": dataclasses.asdict(arch) if arch is not None else None,
        "run_name": getattr(model, "run_name", None),
        "D": int(model.D),
        "terminating": bool(getattr(model, "terminating", False)),
        "token_roles": encode_init(model.token_roles),
        "seed": seed,
        "dataset_type": dataset_type,
        "dataset": dict(dataset) if dataset is not None else None,
        "batching": dict(batching) if batching is not None else None,
    }
    torch.save(payload, str(path))
    return path


def truncation_warning(ckpt: dict[str, Any]) -> Optional[str]:
    """Message naming the training truncation setting of ``ckpt``, or ``None`` if it set none."""
    batching = ckpt.get("batching") or {}
    max_len = batching.get("max_sequence_length")
    if max_len is None:
        return None
    return (
        f"the model was trained with batching.max_sequence_length={max_len} "
        f"(truncation_strategy={batching.get('truncation_strategy', 'right')!r}), which evaluate.py does not "
        "apply to the test sequences; the metrics are on full sequences and can differ from the "
        "test metrics train.py reported."
    )


def read_checkpoint(path: Union[str, Path]) -> dict[str, Any]:
    """Read the file written by :func:`save_model` (``weights_only``), checking its format version.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: The file is not a checkpoint of the current format (for example a bare
            ``state_dict``, or a file written by another TorchPP release).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if not (isinstance(obj, dict) and "state_dict" in obj and "class" in obj and "init_args" in obj):
        raise ValueError(
            f"{path} is not a checkpoint written by save_model. For a bare state_dict, build the model "
            "with create_model(...) and call model.load_state_dict(torch.load(path))."
        )
    if obj.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            f"{path} has checkpoint format {obj.get('format')!r} (TorchPP {obj.get('torchpp_version', 'unknown')}); "
            f"this TorchPP reads format {CHECKPOINT_FORMAT}. Rebuild the model and save it again with save_model."
        )
    return obj


def _rebuild(ckpt: dict[str, Any]):
    """Construct the model class of ``ckpt`` from its recorded arguments and configs."""
    from torchpp.tpp.base_tpp import TemporalPointProcess
    from torchpp.training.registry import MODEL_REGISTRY

    registered = [spec.cls for spec in MODEL_REGISTRY.values() if f"{spec.cls.__module__}:{spec.cls.__qualname__}" == ckpt["class"]]
    try:
        cls = registered[0] if registered else resolve_ref(ckpt["class"])
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"Cannot rebuild the saved model: {exc}") from exc
    if not (isinstance(cls, type) and issubclass(cls, TemporalPointProcess)):
        raise ValueError(f"{ckpt['class']} is not a TorchPP model class.")
    model = cls(**decode_init(ckpt["init_args"]))
    if ckpt.get("ci_config") is not None:
        model.ci_config = decode_init(ckpt["ci_config"])
    if ckpt.get("sampling_config") is not None:
        model.sampling_config = decode_init(ckpt["sampling_config"])
    return model


def _apply_settings(model, ci: Optional[dict], sampling: Optional[dict], structure_penalty: Optional[dict]) -> None:
    """Change fields of the model's integration, sampling and structure-penalty settings."""
    from torchpp.tpp.base_tpp import CIConfig, IntensityBasedTPP, SamplingConfig

    if ci is not None:
        fields = check_overrides(CIConfig, ci, "ci")
        if not isinstance(model, IntensityBasedTPP):
            raise ValueError(f"{type(model).__name__} has no cumulative intensity; ci does not apply.")
        model.ci_config = replace(model.ci_config, **fields)
    if sampling is not None:
        model.sampling_config = replace(model.sampling_config, **check_overrides(SamplingConfig, sampling, "sampling"))
    if structure_penalty is not None:
        if not hasattr(model, "set_structure_penalty"):
            raise ValueError(f"{type(model).__name__} has no structure penalty.")
        if structure_penalty == {}:
            model.set_structure_penalty(None)
            return
        current = getattr(model, "structure_penalty", None)
        merged = {**(dataclasses.asdict(current) if current is not None else {}), **structure_penalty}
        if "kind" not in merged:
            raise ValueError("structure_penalty needs a 'kind' when the model has no penalty.")
        model.set_structure_penalty(**merged)


def load_model(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    *,
    ci: Optional[dict] = None,
    sampling: Optional[dict] = None,
    structure_penalty: Optional[dict] = None,
):
    """Rebuild the model saved by :func:`save_model` and load its weights.

    The model is rebuilt from the constructor arguments stored in the file; its shape cannot be
    changed at load time. Only settings that apply after construction can be changed:

    Args:
        path: Checkpoint file.
        device: Device to move the model to.
        ci: Fields of :class:`~torchpp.tpp.base_tpp.CIConfig` to change, e.g. ``{"n_points": 500}``
            for a finer evaluation quadrature. They are merged into the saved config.
        sampling: Fields of :class:`~torchpp.tpp.base_tpp.SamplingConfig` to change.
        structure_penalty: Fields of the excitation-matrix penalty to change (merged into the saved
            one); ``{}`` removes it.

    Returns:
        The model in eval mode.

    Raises:
        ValueError: The file is not a checkpoint of the current format (see :func:`read_checkpoint`).
    """
    ckpt = read_checkpoint(path)
    model = _rebuild(ckpt)
    model.load_state_dict(ckpt["state_dict"])
    spec = ckpt.get("structure_penalty")
    if spec:
        model.set_structure_penalty(**spec)
    for name in ("model_type", "run_name"):
        if ckpt.get(name) is not None:
            setattr(model, name, ckpt[name])
    if ckpt.get("arch") is not None and ckpt.get("model_type") is not None:
        model.arch_config = build_arch(ckpt["model_type"], ckpt["arch"])
    _apply_settings(model, ci, sampling, structure_penalty)
    return model.to(device).eval()

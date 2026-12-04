"""Single authoritative entry point for instantiating any supported TPP model
from a ``model_type`` string and an architecture config."""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from typing import Optional


from torchpp.tpp.base_tpp import CIConfig, IntensityBasedTPP, SamplingConfig, TemporalPointProcess
from torchpp.training._schema import check_overrides
from torchpp.training.arch import ArchConfig, build_arch
from torchpp.training.registry import MODEL_REGISTRY, BuildContext, resolve_model_type
from torchpp.utils.event_data import DatasetStats, TokenRoles
from torchpp.utils.seeding import seeded_init

NUMERICAL_CI_POINTS = 100
"""Quadrature points per interval of models with a numerical cumulative intensity, unless
``arch.ci.n_points`` sets them."""


def create_model(
    model_type: str,
    D: int,
    *,
    arch: Optional[ArchConfig | dict] = None,
    terminating: bool = False,
    seed: Optional[int] = None,
    load_path: Optional[Path] = None,
    dataset_stats: Optional[DatasetStats] = None,
    token_roles: Optional[TokenRoles] = None,
    verbose: bool = False,
) -> TemporalPointProcess:
    """Instantiate a TPP model by name.

    Args:
        model_type:     One of the strings in ``VALID_MODEL_TYPES``.
        D:              Number of event types (dimension).
        arch:           Architecture of this model type (see :mod:`torchpp.training.arch`):
                        its config dataclass or a nested dict of its fields, e.g.
                        ``{"baseline": {"num_knots": 20}}``. Fields the model does not have
                        raise. ``None`` uses the defaults.
        terminating:    Whether each event type can occur at most once.
        seed:           Seed for parameter initialisation; the global RNG is left untouched.
                        ``None`` draws from the global RNG (set it with ``torch.manual_seed``).
                        The value is irrelevant when loading weights from a checkpoint.
        load_path:      If given, load the weights from this file after construction:
                        a :func:`~torchpp.training.checkpoint.save_model` checkpoint or a
                        bare ``state_dict``.
        dataset_stats:  Optional empirical statistics computed from the training
                        sequences.  When provided, Hawkes kernel/baseline modules
                        use data-driven initialisation (beta calibrated to observed
                        inter-event times, alpha seeded from pair-occurrence counts).
                        Pass ``None`` to use the default ranges.
        token_roles:    :class:`~torchpp.utils.event_data.TokenRoles` of the data
                        (origin regime, context and ignored types), e.g.
                        ``dataset.token_roles``. ``None``: no origin, every type predictable.
        verbose:        Print what is built and loaded.

    Returns:
        The constructed model. ``model.run_name`` is a descriptive name encoding the
        model type and architecture (e.g. ``"spline_K5_exp_hawkes"``), used as the
        default save filename and W&B run name.

    Raises:
        ValueError: For unknown ``model_type``.
    """
    model_type = resolve_model_type(model_type)
    arch = build_arch(model_type, arch)
    spec = MODEL_REGISTRY[model_type]

    run_name = spec.run_name(arch)
    if verbose:
        print(f"Creating {spec.description} (run_name={run_name})...")

    # ── Time-unit scale ──────────────────────────────
    # The model computes in scaled units t/s, where s = the training-set mean inter-event
    # time (native units). Data-driven initialisation statistics are rescaled into the same
    # units, so knots and baselines land where the scaled core evaluates them. Without
    # statistics s = 1 and the T_factor fields are absolute extents.
    time_scale = float(dataset_stats.mean_inter_event_time) if dataset_stats is not None else 1.0
    scaled_stats = dataset_stats.rescale_time(1.0 / time_scale) if dataset_stats is not None else None

    kw: dict = dict(terminating=terminating)
    kw["seed"] = seed
    kw["time_scale"] = time_scale
    kw["token_roles"] = token_roles if token_roles is not None else TokenRoles()

    # Encoders built outside the model class draw from the same seeded RNG; the global RNG is untouched.
    with seeded_init(seed), warnings.catch_warnings():
        if load_path is not None:
            # The standardisation buffers of a covariate model come from the checkpoint.
            warnings.filterwarnings("ignore", message="Covariate model built without covariate statistics")
        model = spec.build(arch, BuildContext(D=D, stats=scaled_stats, kw=kw))
    _apply_scheme_overrides(model, arch, model_type)
    # Extents derived from the training statistics are recorded in the arch, so that a rebuild
    # without statistics (load_model with overrides, create_model(load_path=...)) reproduces them.
    extents = model.__dict__.pop("_arch_extents", None)
    if extents:
        arch = replace(arch, **{k: v for k, v in extents.items() if getattr(arch, k) is None})

    # The time-unit scale and the token roles are set at construction; a checkpoint carrying
    # its own ``time_scale`` / ``predictable_mask`` overrides them on load.

    if load_path is not None:
        from torchpp.training.checkpoint import read_checkpoint

        if verbose:
            print(f"Loading weights from {load_path}...")
        ckpt = read_checkpoint(load_path)  # accepts save_model() files and bare state_dicts
        if "model_type" in ckpt and resolve_model_type(ckpt["model_type"]) != model_type:
            raise ValueError(f"{load_path} holds a '{ckpt['model_type']}' model, not '{model_type}'.")
        state = ckpt["state_dict"]
        saved_encoder = (ckpt.get("arch") or {}).get("encoder")
        if (
            model_type == "nhp" and isinstance(saved_encoder, dict) and "bos_event" not in saved_encoder
            and model.has_origin and arch.encoder.bos_event
        ):
            warnings.warn(
                f"{load_path} stores no arch.encoder.bos_event, so its NHP weights were trained without a <bos> "
                "event at the origin. Pass arch={'encoder': {'bos_event': False}} to reproduce the saved model.",
                stacklevel=2,
            )
        if "time_scale" not in state:
            raise ValueError(
                f"{load_path} stores no time_scale, so the time units of the saved model are unknown. "
                "It was saved by an incompatible TorchPP version."
            )
        if "predictable_mask" not in state:
            # Checkpoint without a stored mask: keep the mask stamped above (all-True unless overridden)
            # so the load does not fail on the missing buffer.
            state["predictable_mask"] = model.predictable_mask
        model.load_state_dict(state)

    model.run_name = run_name
    model.model_type = model_type  # canonical name and architecture, read by save_model
    model.arch_config = arch
    return model


def _apply_scheme_overrides(model: TemporalPointProcess, arch: ArchConfig, model_type: str) -> None:
    """Apply ``arch.ci``, ``arch.sampling`` and ``arch.structure_penalty`` to a built model."""
    ci = check_overrides(CIConfig, getattr(arch, "ci", None) or {}, "arch.ci")
    if isinstance(model, IntensityBasedTPP):
        updates = {"n_points": NUMERICAL_CI_POINTS} if model.ci_config.mode == "numerical" else {}
        updates.update(ci)
        if updates:
            model.ci_config = replace(model.ci_config, **updates)
    elif ci:
        raise ValueError(f"model_type '{model_type}' has no cumulative intensity; arch.ci does not apply.")
    penalty = getattr(arch, "structure_penalty", None)
    if penalty:
        model.set_structure_penalty(**penalty)
    sampling = check_overrides(SamplingConfig, arch.sampling or {}, "arch.sampling")
    if sampling:
        model.sampling_config = replace(model.sampling_config, **sampling)

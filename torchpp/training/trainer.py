"""Training loop: optimiser, LR schedule, gradient accumulation, early stopping, resume.

:func:`fit` trains any :class:`~torchpp.tpp.base_tpp.TemporalPointProcess` on a training
set and returns the model with the best validation weights.  ``train.py`` is a thin
command-line wrapper around it.

.. code-block:: python

    from torchpp.training import create_model, default_fit_config, fit

    model = create_model("const_exp_hawkes", D=dataset.num_event_types)
    config = default_fit_config(num_steps=2000, learning_rate=0.05)
    result = fit(model, train_sequences, val_sequences, config)
    result.model, result.best_val_loss
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from torchpp.tpp.base_tpp import TemporalPointProcess
from torchpp.utils.validation import is_validating, set_validation
from omegaconf import MISSING

from torchpp.training.arch import ArchConfig
from torchpp.training.config import BatchingConfig, FitConfig, TrainingConfig, check_choices
from torchpp.training.training_helpers import make_collate_fns, make_train_val_dataloaders
from torchpp.utils.compile_utils import unwrap_compiled

try:
    import wandb
except ImportError:  # pragma: no cover
    wandb = None


# Number of recent steps over which the training moving average of the tracked quantity is computed.
_LL_MA_WINDOW = 50


@dataclass
class FitResult:
    """Outcome of :func:`fit`."""

    model: TemporalPointProcess
    """The trained model, with the best validation weights restored (if validation ran)."""

    best_val_loss: Optional[float]
    """Best per-event validation loss (``None`` without validation); the loss is ``model.loss`` per scored event."""

    train_loss: list[float] = field(default_factory=list)
    """Per-step per-event training loss (the negative log-likelihood when the objective is the likelihood)."""

    val_loss: list[float] = field(default_factory=list)
    """Per-event validation loss at every validation step."""

    steps: int = 0
    """Number of optimiser steps run."""

    best_val_ll: Optional[float] = None
    """Best per-event validation log-likelihood, ``-best_val_loss``. Only for ``likelihood_kind == "exact"``;
    ``None`` for models without a likelihood."""

    train_ll: Optional[list[float]] = None
    """Per-step per-event training log-likelihood (``-train_loss``); ``None`` for models without a likelihood."""

    val_ll: Optional[list[float]] = None
    """Per-event validation log-likelihood at every validation step (``-val_loss``); ``None`` for models without
    a likelihood."""


_unwrap = unwrap_compiled


def _quantity(model) -> tuple[str, str, float]:
    """``(log label, W&B metric stem, sign)`` of the per-event quantity that is tracked.

    Training maximises ``-loss`` per scored event. For a model with an exact likelihood
    (``likelihood_kind == "exact"``) that is the log-likelihood. Any other model is reported as a loss
    (``sign = -1`` turns ``-loss`` back into ``loss``).
    Early stopping and best-model selection use ``-loss`` in both cases.
    """
    if _unwrap(model).likelihood_kind != "exact":
        return "loss", "loss", -1.0
    return "LL", "log_likelihood", 1.0


# ---------------------------------------------------------------------------
# Resumable checkpointing
# ---------------------------------------------------------------------------
# A periodic checkpoint bundles everything needed to continue a run (model, optimiser,
# scheduler, step/epoch/early-stop counters, RNG). It is written atomically (tmp file +
# os.replace), so a kill mid-write cannot corrupt it.


def _save_checkpoint(path: Path, **state: Any) -> None:
    """Atomically write a resume checkpoint to ``path``.

    A write failure (full disk, quota) is warned and swallowed rather than crashing an
    otherwise healthy run.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001 — checkpointing must never kill training
        warnings.warn(f"checkpoint write to {path} failed ({e}); continuing without it.", RuntimeWarning, stacklevel=2)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _load_checkpoint(path: Path, model, optim, scheduler, device, optimizer: str = "adamw") -> Optional[dict]:
    """Restore model/optimiser (and scheduler, if given) in place from ``path``; return the bookkeeping
    state (global_step, epoch, best_val_loss, train_loss, val_loss, val_noise_seed, …), or ``None`` if no checkpoint exists.

    ``optimizer`` is the optimiser tag the loop runs with; a checkpoint written by another one is refused.
    """
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location=device)
    if "optimizer" not in ckpt or "rng_cpu" not in ckpt:
        raise ValueError(f"{path} is not a resume file of this TorchPP; delete it or start without save.resume.")
    written_by = ckpt["optimizer"]
    if written_by != optimizer:
        raise ValueError(f"{path} was written by the {written_by!r} optimiser; cannot resume it with {optimizer!r}.")
    _unwrap(model).load_state_dict(ckpt["model"])
    saved, active = ckpt["objective"], getattr(_unwrap(model), "objective", "mle")
    if saved != active:
        warnings.warn(f"{path} was written under objective {saved!r}; resuming under {active!r}.", stacklevel=2)
    optim.load_state_dict(ckpt["optim"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    torch.set_rng_state(ckpt["rng_cpu"].cpu())
    if device.type == "cuda" and ckpt["rng_cuda"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_cuda"]])
    return ckpt


# ---------------------------------------------------------------------------
# Validation aggregation + early stopping
# ---------------------------------------------------------------------------


def _num_scored_events(model, batch) -> torch.Tensor:
    """Per-sequence count of scored events ``(B,)``; ``real_counts`` for models without the method."""
    counter = getattr(model, "num_scored_events", None)
    return counter(batch) if counter is not None else batch.real_counts


def _likelihood_scope(model):
    """Context in which ``model.loss`` is the negative log-likelihood, whatever training objective is active."""
    base = _unwrap(model)
    scope = getattr(base, "likelihood_objective", None)
    return scope() if scope is not None else contextlib.nullcontext()


def _aggregate_val_ll(model, test_events, device, noise_seed: Optional[int] = None) -> tuple[float, int]:
    """Per-event mean validation reward ``-loss()`` (higher is better), NaN-safe.

    Runs in eval mode (dropout off) and restores the previous mode. Early stopping and
    best-model selection use this quantity. For a model with an exact likelihood it is the per-event
    log-likelihood, even when the training objective is another one; any other model gives ``-loss``.
    It excludes the regulariser. A model whose loss is stochastic (``likelihood_kind != "exact"``) is
    evaluated with ``noise_seed`` fixed, so validation steps compare like with like.

    Non-finite per-sequence values are excluded from both the summed reward and the event
    count, so a single bad batch cannot poison the validation number. Returns
    ``(current_val_ll, n_nonfinite)``; ``current_val_ll`` is ``nan`` only when no finite
    events remain.
    """
    total_val_ll = 0.0
    total_val_events = 0
    n_nonfinite = 0
    is_module = isinstance(model, torch.nn.Module)
    was_training = model.training if is_module else False
    if is_module:
        model.eval()
    stochastic = noise_seed is not None and _unwrap(model).likelihood_kind != "exact"
    with torch.no_grad(), _likelihood_scope(model), torch.random.fork_rng(enabled=stochastic):
        if stochastic:
            torch.manual_seed(noise_seed)
        for val_batch in test_events:
            val_batch = val_batch.to(device)
            ll = -model.loss(val_batch)  # (B,)
            finite = torch.isfinite(ll)
            n_nonfinite += int((~finite).sum().item())
            total_val_ll += ll[finite].sum().item()
            total_val_events += int(_num_scored_events(model, val_batch)[finite].sum().item())
    if is_module:
        model.train(was_training)
    if total_val_events == 0 and n_nonfinite > 0:
        return float("nan"), n_nonfinite
    return total_val_ll / max(total_val_events, 1), n_nonfinite


def _early_stopping_step(
    current_val_ll: float,
    best_val_ll: float,
    early_stop_counter: int,
    min_delta: float,
    patience: int,
) -> tuple[float, bool, int, bool]:
    """Early-stopping state transition for one validation step.

    Returns ``(best_val_ll, improved, early_stop_counter, triggered)``. A non-finite
    ``current_val_ll`` leaves the best value and the patience counter unchanged.
    """
    if not math.isfinite(current_val_ll):
        return best_val_ll, False, early_stop_counter, False
    threshold = best_val_ll + min_delta * abs(best_val_ll) if best_val_ll != float("-inf") else float("-inf")
    if current_val_ll > threshold:
        return current_val_ll, True, 0, False
    if patience > 0:
        early_stop_counter += 1
        return best_val_ll, False, early_stop_counter, early_stop_counter >= patience
    return best_val_ll, False, early_stop_counter, False


def _make_scheduler(optim: torch.optim.Optimizer, training) -> torch.optim.lr_scheduler.LRScheduler:
    """Learning-rate schedule from a :class:`~torchpp.training.config.TrainingConfig`.

    ``scheduler_type``: ``step``, ``cosine``, ``linear_warmup_cosine`` or ``none``.
    """
    if training.scheduler_type == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer=optim, step_size=training.scheduler_step_size, gamma=training.scheduler_gamma
        )
    if training.scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optim, T_max=training.num_steps, eta_min=training.scheduler_eta_min
        )
    if training.scheduler_type == "linear_warmup_cosine":
        warmup_steps = training.scheduler_warmup_steps
        total_steps = training.num_steps
        eta_min_ratio = training.scheduler_eta_min / training.learning_rate

        def _warmup_cosine_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return eta_min_ratio + 0.5 * (1.0 - eta_min_ratio) * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer=optim, lr_lambda=_warmup_cosine_lambda)
    if training.scheduler_type == "none":
        return torch.optim.lr_scheduler.LambdaLR(optimizer=optim, lr_lambda=lambda _: 1.0)
    raise ValueError(f"Unknown scheduler type: {training.scheduler_type}")


# ---------------------------------------------------------------------------
# Shared loop machinery
# ---------------------------------------------------------------------------


@dataclass
class _LoopOptions:
    """Options of one optimisation loop that are independent of the optimiser (see :func:`fit`).

    ``check_train_stream`` / ``check_val_stream``: the data could not be checked up front (a
    dataloader or iterable dataset), so the value checks stay on during the first epoch of the
    training data and the first validation pass.
    """

    wandb_run: Any = None
    profiler: Any = None
    checkpoint_path: Optional[Path] = None
    resume: bool = False
    checkpoint_freq: int = 0
    verbose: bool = True
    validate_every_step: bool = False
    check_train_stream: bool = False
    check_val_stream: bool = False

    def log(self, *args, **kwargs) -> None:
        if self.verbose:
            print(*args, **kwargs)


class _LoopState:
    """Bookkeeping shared by the AdamW and L-BFGS loops: counters, validation, early stopping, resume and finish.

    A loop owns its optimiser step. This object owns everything around it, so validation, early-stopping
    and checkpoint semantics exist once. ``optimizer`` (``"adamw"`` or ``"lbfgs"``) is the optimiser tag the
    resume checkpoint carries and accepts.
    """

    def __init__(self, model, config: FitConfig, opts: _LoopOptions, test_events: Optional[DataLoader], optimizer: str):
        self.model, self.t, self.opts, self.test_events, self.optimizer = model, config.training, opts, test_events, optimizer
        self.device = config.device
        self.validating = is_validating()
        self.lbl, self.stem, self.sign = _quantity(model)
        # One fixed draw per fit for models without a likelihood; exact models draw nothing, so their RNG stream is untouched.
        self.val_noise_seed = None if _unwrap(model).likelihood_kind == "exact" else int(torch.randint(1 << 31, (1,)))
        _unwrap(model)._warned_nothing_scored = False  # the no-scorable-sequence warning is once per fit
        self.likelihoods: list[float] = []
        self.test_likelihoods: list[float] = []
        self.global_step = 0
        self.epoch = 0
        self.best_val_ll: float = float("-inf")
        self.best_model_state = None
        self.early_stop_counter = 0
        self.early_stopping_triggered = False

    def resume(self, optim, scheduler=None) -> None:
        """Continue from ``opts.checkpoint_path`` when ``opts.resume`` is set and the file exists."""
        opts, log = self.opts, self.opts.log
        if not (opts.resume and opts.checkpoint_path is not None):
            return
        ckpt = _load_checkpoint(
            opts.checkpoint_path, self.model, optim, scheduler, torch.device(self.device), optimizer=self.optimizer
        )
        if ckpt is None:
            log(f"\n  save.resume=true but no checkpoint at {opts.checkpoint_path}; starting fresh.")
            return
        self.global_step = ckpt["global_step"]
        self.epoch = ckpt["epoch"]
        self.best_val_ll = -ckpt["best_val_loss"]
        self.best_model_state = ckpt["best_model_state"]
        self.early_stop_counter = ckpt["early_stop_counter"]
        self.val_noise_seed = ckpt["val_noise_seed"]
        self.likelihoods = [-v for v in ckpt["train_loss"]]
        self.test_likelihoods = [-v for v in ckpt["val_loss"]]
        log(f"\n  Resumed from {opts.checkpoint_path} at step {self.global_step} "
            f"(best val {self.lbl} = {self.sign * self.best_val_ll:.6f}).")

    def log_train(self, last_ll: float) -> None:
        """Send the per-step training quantity to W&B."""
        if self.opts.wandb_run is not None and wandb is not None:
            wandb.log({f"train/{self.stem}": self.sign * last_ll}, step=self.global_step)

    def validate(self) -> None:
        """One validation pass: log, W&B, best-weights copy and the early-stopping transition."""
        t, log, lbl, sign = self.t, self.opts.log, self.lbl, self.sign
        if self.opts.check_val_stream:  # the first validation pass checks the streamed data
            set_validation(self.validating)
            self.opts.check_val_stream = False
        current_val_ll, n_nonfinite_val = _aggregate_val_ll(self.model, self.test_events, self.device, self.val_noise_seed)
        if n_nonfinite_val > 0:
            warnings.warn(
                f"{n_nonfinite_val} non-finite val contribution(s) at step "
                f"{self.global_step}; excluded from the val {lbl}.",
                RuntimeWarning,
                stacklevel=5 + (self.optimizer == "lbfgs"),  # the caller of fit()
            )
        log(f" Step {self.global_step}, Val {lbl} (per event): {sign * current_val_ll}")
        self.test_likelihoods.append(current_val_ll)
        if self.opts.wandb_run is not None and wandb is not None:
            wandb.log({f"val/{self.stem}": sign * current_val_ll}, step=self.global_step)

        self.best_val_ll, improved, self.early_stop_counter, triggered = _early_stopping_step(
            current_val_ll,
            self.best_val_ll,
            self.early_stop_counter,
            t.early_stopping_min_delta,
            t.early_stopping_patience,
        )
        if improved:
            self.best_model_state = {k: v.cpu().clone() for k, v in _unwrap(self.model).state_dict().items()}
            log(f"   → New best val {lbl}: {sign * self.best_val_ll:.6f}  (best weights kept in memory)")
        elif not math.isfinite(current_val_ll):
            log(f"   → Non-finite val {lbl}; uninformative eval (best-val and patience unchanged).")
        elif t.early_stopping_patience > 0:
            log(f"   → No improvement ({self.early_stop_counter}/{t.early_stopping_patience})")
        if triggered:
            log(f"\nEarly stopping triggered at step {self.global_step} (patience={t.early_stopping_patience}).")
            self.early_stopping_triggered = True

    def end_of_step(self, optim, scheduler=None) -> None:
        """Count the step, advance the profiler and write the periodic resume checkpoint."""
        self.global_step += 1
        if self.opts.profiler is not None:
            self.opts.profiler.step()
        self._maybe_checkpoint(optim, scheduler)

    def _maybe_checkpoint(self, optim, scheduler) -> None:
        o = self.opts
        if o.checkpoint_freq > 0 and o.checkpoint_path is not None and self.global_step % o.checkpoint_freq == 0:
            self.write_checkpoint(optim, scheduler)

    def write_checkpoint(self, optim, scheduler=None) -> None:
        """Write the resume checkpoint: model, optimiser (and scheduler), counters, early-stopping state and RNG."""
        base = _unwrap(self.model)
        _save_checkpoint(
            self.opts.checkpoint_path,
            optimizer=self.optimizer,
            model=base.state_dict(),
            optim=optim.state_dict(),
            scheduler=scheduler.state_dict() if scheduler is not None else None,
            global_step=self.global_step,
            epoch=self.epoch,
            best_val_loss=-self.best_val_ll,
            best_model_state=self.best_model_state,
            early_stop_counter=self.early_stop_counter,
            val_noise_seed=self.val_noise_seed,
            train_loss=[-v for v in self.likelihoods],
            val_loss=[-v for v in self.test_likelihoods],
            objective=getattr(base, "objective", "mle"),
            rng_cpu=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all() if torch.device(self.device).type == "cuda" else None,
        )

    def finish(self) -> FitResult:
        """Drop the resume checkpoint, restore the best weights and build the :class:`FitResult`."""
        o = self.opts
        # A clean exit (finished or early-stopped) drops the resume checkpoint, so launching the
        # finished job again does not continue it. A wall-clock kill leaves it for resume.
        if o.checkpoint_freq > 0 and o.checkpoint_path is not None and o.checkpoint_path.exists():
            o.checkpoint_path.unlink()
        if self.best_model_state is not None:
            _unwrap(self.model).load_state_dict(self.best_model_state)
            o.log(f"\nRestored best model (val {self.lbl} = {self.sign * self.best_val_ll:.6f}).")
        best = self.best_val_ll if math.isfinite(self.best_val_ll) else None
        train_loss, val_loss = [-v for v in self.likelihoods], [-v for v in self.test_likelihoods]
        exact = _unwrap(self.model).likelihood_kind == "exact"
        return FitResult(
            model=self.model,
            best_val_loss=None if best is None else -best,
            train_loss=train_loss,
            val_loss=val_loss,
            steps=self.global_step,
            best_val_ll=best if exact else None,
            train_ll=list(self.likelihoods) if exact else None,
            val_ll=list(self.test_likelihoods) if exact else None,
        )


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def _train_loop(
    model: TemporalPointProcess,
    events_batch: DataLoader,
    config: FitConfig,
    test_events: Optional[DataLoader] = None,
    *,
    opts: _LoopOptions,
) -> FitResult:
    """Optimisation loop behind :func:`fit` (data already in dataloaders); ``opts`` as in :class:`_LoopOptions`."""
    if config.training.optimizer == "lbfgs":
        return _lbfgs_loop(model, events_batch, config, test_events=test_events, opts=opts)
    if config.training.optimizer != "adamw":
        raise ValueError(f"Unknown optimizer {config.training.optimizer!r}; expected 'adamw' or 'lbfgs'.")
    log = opts.log
    device = config.device
    model = model.to(device=device)
    model.train()
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = _make_scheduler(optim, config.training)

    st = _LoopState(model, config, opts, test_events, "adamw")
    lbl, sign = st.lbl, st.sign
    last_ll = 0.0
    ll_window: deque[float] = deque(maxlen=_LL_MA_WINDOW)
    st.resume(optim, scheduler)

    accumulate_gradients = config.batching.accumulate_gradients
    log(f"\n  Fixed gradient accumulation: {accumulate_gradients} steps")

    progress_bar = tqdm(total=config.training.num_steps, initial=st.global_step, disable=not opts.verbose)
    # The dataloader is not fast-forwarded on resume: it restarts from a fresh shuffle.
    data_iter = iter(events_batch)

    # fit() checks the data once up front; per-step value checks run only when asked
    # (they force host syncs).
    validating = st.validating
    while st.global_step < config.training.num_steps:
        optim.zero_grad()
        accumulated_ll = 0.0
        accumulated_events = 0

        set_validation(validating and (opts.validate_every_step or (opts.check_train_stream and st.epoch == 0)))
        for _ in range(accumulate_gradients):
            try:
                batch = next(data_iter)
            except StopIteration:
                st.epoch += 1
                log(f"Starting epoch {st.epoch}...")
                data_iter = iter(events_batch)
                batch = next(data_iter)

            batch = batch.to(device)
            N = _num_scored_events(model, batch).float()

            # The model owns its objective (default: negative log-likelihood) and regulariser.
            per_seq_loss = model.loss(batch)  # (B,)
            # Per scored event, like the validation and test LL; keeps lr and grad_clip
            # independent of sequence length.
            nll = per_seq_loss.sum() / (N.sum().clamp(min=1) * accumulate_gradients)
            nll = nll + model.regularization(batch) / accumulate_gradients

            nll.backward()

            accumulated_events += N.sum().item()
            if getattr(_unwrap(model), "objective", "mle") == "mle":
                accumulated_ll += (-per_seq_loss).sum().item()
            else:  # the reported train_ll is the log-likelihood, not the training objective
                with torch.no_grad(), _likelihood_scope(model):
                    accumulated_ll += (-model.loss(batch)).sum().item()

        if config.training.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)

        grads = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
        grad_ok = not grads or bool(torch.stack(grads).all())  # one host sync
        if not grad_ok:
            warnings.warn(
                f"NaN/Inf gradient at step {st.global_step}, skipping optimizer step.", RuntimeWarning, stacklevel=4
            )
            optim.zero_grad()
        else:
            optim.step()
        scheduler.step()

        last_ll = accumulated_ll / max(accumulated_events, 1)
        st.likelihoods.append(last_ll)
        ll_window.append(last_ll)
        ll_ma = sum(ll_window) / len(ll_window)
        st.log_train(last_ll)

        if test_events is not None and (
            st.global_step % config.training.eval_freq == 0 or st.global_step == config.training.num_steps - 1
        ):
            st.validate()

        progress_bar.set_postfix(epoch=st.epoch, **{f"{lbl}_ma50": f"{sign * ll_ma:.4f}"}, refresh=True)
        progress_bar.update(1)
        st.end_of_step(optim, scheduler)
        if st.early_stopping_triggered:
            break

    progress_bar.close()
    return st.finish()


# ---------------------------------------------------------------------------
# L-BFGS loop
# ---------------------------------------------------------------------------

# Consecutive non-finite objective evaluations after which L-BFGS gives up.
_LBFGS_MAX_NONFINITE = 20


def _lbfgs_train_loader(events_batch: DataLoader) -> DataLoader:
    """A fixed-order loader over the data of ``events_batch`` (same collation, no shuffling)."""
    from torch.utils.data import IterableDataset

    if isinstance(events_batch.dataset, IterableDataset):
        return events_batch
    return DataLoader(
        events_batch.dataset,
        batch_size=events_batch.batch_size or 128,
        shuffle=False,
        collate_fn=events_batch.collate_fn,
    )


def _check_lbfgs_model(model: TemporalPointProcess, config: FitConfig) -> None:
    """Refuse models L-BFGS cannot optimise reliably; warn about settings it ignores."""
    if model.likelihood_kind != "exact":
        raise ValueError(
            f"optimizer='lbfgs' needs a deterministic likelihood objective; {type(model).__name__} has no "
            "likelihood and trains on a sampled loss. Use optimizer='adamw'."
        )
    ci = getattr(model, "ci_config", None)
    if ci is not None and ci.mode != "closed_form":
        raise ValueError(
            f"optimizer='lbfgs' needs a closed-form cumulative intensity; {type(model).__name__} integrates "
            f"numerically (ci mode {ci.mode!r}), which makes the objective too noisy for the line search. "
            "Use optimizer='adamw'."
        )
    spec = model._objective_spec(model.objective) if hasattr(model, "_objective_spec") else None
    if spec is not None and not spec.deterministic:
        raise ValueError(
            f"optimizer='lbfgs' needs a deterministic objective; objective={model.objective!r} draws fresh noise at every "
            "evaluation. Use optimizer='adamw'."
        )
    if config.batching.max_sequence_length is not None and config.batching.truncation_strategy == "random":
        raise ValueError("optimizer='lbfgs' needs a deterministic objective; random truncation is not allowed.")
    if any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules()):
        warnings.warn("optimizer='lbfgs' with dropout: the objective is stochastic and the line search may fail.", stacklevel=6)
    t, b = config.training, config.batching
    ignored = []
    if t.scheduler_type != "none":
        ignored.append(f"scheduler_type={t.scheduler_type!r}")
    if t.grad_clip > 0.0:
        ignored.append(f"grad_clip={t.grad_clip}")
    if t.weight_decay != 0.0:
        ignored.append(f"weight_decay={t.weight_decay}")
    if b.accumulate_gradients != 1:
        ignored.append(f"accumulate_gradients={b.accumulate_gradients}")
    if ignored:
        warnings.warn(f"optimizer='lbfgs' ignores: {', '.join(ignored)}.", stacklevel=6)


def _lbfgs_loop(
    model: TemporalPointProcess,
    events_batch: DataLoader,
    config: FitConfig,
    test_events: Optional[DataLoader] = None,
    *,
    opts: _LoopOptions,
) -> FitResult:
    """Full-batch L-BFGS counterpart of the AdamW loop (``training.optimizer="lbfgs"``).

    The objective is the per-scored-event training loss over the whole training set, evaluated
    in a fixed order, plus the mean per-batch regulariser. One step is one ``LBFGS.step`` call
    (up to ``training.lbfgs_max_iter`` iterations with a strong-Wolfe line search); validation,
    early stopping, best-weights restore and resume checkpoints work per step as in the AdamW
    loop. A non-finite objective is returned as a finite penalty so the line search backtracks. The loop
    ends early once L-BFGS makes no further progress: a step that stops after one evaluation (gradient
    below tolerance) or a training log-likelihood that changed by at most the dtype's machine epsilon
    (relative) over one step.
    """
    log = opts.log
    device = config.device
    model = model.to(device=device)
    _check_lbfgs_model(_unwrap(model), config)
    model.train()
    t = config.training
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.LBFGS(
        params,
        lr=t.learning_rate,
        max_iter=t.lbfgs_max_iter,
        history_size=t.lbfgs_history_size,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )
    loader = _lbfgs_train_loader(events_batch)

    st = _LoopState(model, config, opts, test_events, "lbfgs")
    lbl, sign = st.lbl, st.sign
    st.resume(optim)

    validating = st.validating
    set_validation(validating and (opts.validate_every_step or opts.check_train_stream))
    with torch.no_grad():
        n_batches = 0
        total_events = 0.0
        for batch in loader:
            batch = batch.to(device)
            total_events += float(_num_scored_events(model, batch).float().sum())
            n_batches += 1
    total_events = max(total_events, 1.0)
    log(f"\n  L-BFGS on {n_batches} batch(es), {int(total_events)} scored events per objective evaluation")

    state = {"nonfinite": 0, "last_finite": None}

    def closure() -> torch.Tensor:
        optim.zero_grad()
        total = 0.0
        for batch in loader:
            batch = batch.to(device)
            nll = model.loss(batch).sum() / total_events
            nll = nll + model.regularization(batch) / n_batches
            nll.backward()
            total += float(nll.detach())
        grads = [torch.isfinite(p.grad).all() for p in params if p.grad is not None]
        if not math.isfinite(total) or (grads and not bool(torch.stack(grads).all())):
            state["nonfinite"] += 1
            if state["nonfinite"] >= _LBFGS_MAX_NONFINITE:
                raise RuntimeError(
                    f"L-BFGS objective was non-finite in {_LBFGS_MAX_NONFINITE} consecutive evaluations."
                )
            optim.zero_grad()
            # A finite penalty keeps the strong-Wolfe interpolation finite (inf turns the next trial step into nan).
            penalty = (state["last_finite"] if state["last_finite"] is not None else 0.0) + 1e3
            return torch.tensor(penalty, dtype=params[0].dtype, device=params[0].device)
        state["nonfinite"] = 0
        state["last_finite"] = total
        return torch.tensor(total, dtype=params[0].dtype, device=params[0].device)

    def train_ll() -> float:
        total_ll = 0.0
        with torch.no_grad(), _likelihood_scope(model):
            for batch in loader:
                total_ll += float((-model.loss(batch.to(device))).sum())
        return total_ll / total_events

    def func_evals() -> int:
        return optim.state[params[0]].get("func_evals", 0) if params else 0

    progress_bar = tqdm(total=t.num_steps, initial=st.global_step, disable=not opts.verbose)
    eps = torch.finfo(params[0].dtype).eps if params else 0.0
    previous_ll: Optional[float] = None
    while st.global_step < t.num_steps:
        evals_before = func_evals()
        optim.step(closure)
        set_validation(validating and opts.validate_every_step)

        last_ll = train_ll()
        st.likelihoods.append(last_ll)
        st.log_train(last_ll)

        if state["nonfinite"] > 0 and func_evals() - evals_before <= 1:
            raise RuntimeError("L-BFGS objective is non-finite at the current parameters.")
        converged = func_evals() - evals_before <= 1  # one evaluation only: gradient below tolerance
        # The objective did not move beyond the dtype's resolution (the gradient tolerance is out of reach in float32).
        stalled = previous_ll is not None and abs(last_ll - previous_ll) <= eps * max(1.0, abs(last_ll))
        previous_ll = last_ll
        converged = converged or stalled

        if test_events is not None and (
            st.global_step % t.eval_freq == 0 or st.global_step == t.num_steps - 1 or converged
        ):
            st.validate()

        progress_bar.set_postfix(**{lbl: f"{sign * last_ll:.6f}"}, refresh=True)
        progress_bar.update(1)
        st.end_of_step(optim)
        if converged:
            log(f"\nL-BFGS converged at step {st.global_step}.")
            break
        if st.early_stopping_triggered:
            break

    progress_bar.close()
    return st.finish()


def default_fit_config(
    num_steps: int = 1000,
    learning_rate: float = 0.01,
    eval_freq: int = 100,
    batch_size: int = 32,
    **training: Any,
) -> FitConfig:
    """A :class:`FitConfig` for Python use: AdamW without a schedule, early stopping off.

    Extra keyword arguments set further :class:`~torchpp.training.config.TrainingConfig`
    fields (e.g. ``scheduler_type="cosine"``, ``early_stopping_patience=5``).
    """
    return FitConfig(
        model_type="",
        training=TrainingConfig(
            num_steps=num_steps,
            learning_rate=learning_rate,
            eval_freq=eval_freq,
            scheduler_type=training.pop("scheduler_type", "none"),
            scheduler_step_size=training.pop("scheduler_step_size", num_steps),
            scheduler_gamma=training.pop("scheduler_gamma", 1.0),
            **training,
        ),
        batching=BatchingConfig(batch_size=batch_size, analyze_lengths=False),
        arch=ArchConfig(),
    )


def _check_required(config: FitConfig) -> None:
    unset = [
        f"{section}.{name}"
        for section in ("training", "batching")
        for name, value in vars(getattr(config, section)).items()
        if value == MISSING
    ]
    if unset:
        raise ValueError(f"Unset required config fields: {unset}. Use default_fit_config() or set them.")


def _is_map_style(data) -> bool:
    """A list or an indexable dataset (iterating it twice is cheap and gives the same items)."""
    from torch.utils.data import IterableDataset

    if data is None or isinstance(data, (list, tuple)):
        return True
    if isinstance(data, (DataLoader, IterableDataset)):
        return False
    return hasattr(data, "__len__") and hasattr(data, "__getitem__")


def _check_data(model: TemporalPointProcess, data, name: str) -> None:
    """One pass over ``data`` with the value checks the training loop then skips.

    Raises ``ValueError`` for event types outside ``[0, D)``, negative or non-finite times,
    and an observation end before the last event.
    """
    if data is None:
        return
    D = model.D
    for i, item in enumerate(data):
        types, times, mask = item.event_types, item.time_points, None
        if hasattr(item, "event_mask"):  # a padded batch: padding (type -1) is not checked
            mask = item.event_mask
            types, times = types[mask], times[mask]
        if types.numel() and (int(types.min()) < 0 or int(types.max()) >= D):
            raise ValueError(f"{name} item {i}: event types must lie in [0, {D}); got {int(types.min())}..{int(types.max())}.")
        if times.numel() and not bool((torch.isfinite(times) & (times >= 0)).all()):
            raise ValueError(f"{name} item {i}: event times must be finite and >= 0.")
        T_obs = getattr(item, "T_obs", None)
        if T_obs is not None and times.numel():
            last = item.last_event_time
            if not bool((torch.as_tensor(T_obs, dtype=last.dtype, device=last.device) >= last).all()):
                raise ValueError(f"{name} item {i}: T_obs lies before the last event.")


def _as_loaders(
    train,
    val,
    config: FitConfig,
    verbose: bool = False,
    has_origin: bool = False,
    generator: Optional[torch.Generator] = None,
) -> tuple[DataLoader, Optional[DataLoader]]:
    """Dataloaders from datasets/sequence lists (honouring ``config.batching``), or pass through."""
    if isinstance(train, DataLoader):
        if val is not None and not isinstance(val, DataLoader):
            raise TypeError("Pass either dataloaders for both train and val, or datasets/sequence lists for both.")
        return train, val
    collate_train, collate_val = make_collate_fns(config.batching, config.arch.seed, has_origin=has_origin)
    loader_train, loader_val = make_train_val_dataloaders(
        train,
        val if val is not None else train,
        config.batching,
        config.arch.seed,
        collate_train,
        collate_val,
        verbose=verbose,
        generator=generator,
    )
    return loader_train, (loader_val if val is not None else None)


def fit(
    model: TemporalPointProcess,
    train: Union[DataLoader, Sequence],
    val: Optional[Union[DataLoader, Sequence]] = None,
    config: Optional[FitConfig] = None,
    *,
    device: Optional[str] = None,
    wandb_run=None,
    profiler=None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    resume: bool = False,
    checkpoint_freq: int = 0,
    verbose: bool = False,
    validate_every_step: bool = False,
    seed: Optional[int] = None,
) -> FitResult:
    """Train ``model`` and return it with the best validation weights.

    Uses AdamW, the learning-rate schedule, gradient accumulation, gradient clipping and
    early stopping of ``config`` (``config.training`` and ``config.batching``).  With
    ``config.training.optimizer="lbfgs"`` it runs full-batch L-BFGS instead (one step is an
    outer L-BFGS step; models with a numerical cumulative intensity are refused).  Validation
    runs every ``training.eval_freq`` steps and at the last step; the weights with the best
    per-event validation ``-loss`` (the log-likelihood when ``model.likelihood_kind == "exact"``) are
    restored at the end.

    Args:
        model:  Any TemporalPointProcess (e.g. from :func:`~torchpp.training.create_model`).
        train:  Training data: a ``DataLoader`` yielding ``BatchedMVEventData``, or a
            dataset / list of ``MVEventData`` (batched with ``config.batching``).
        val:    Validation data, same kinds as ``train``.  ``None`` trains without
            validation or early stopping.
        config: A :class:`~torchpp.training.config.FitConfig`; ``None`` uses
            :func:`default_fit_config`.
        device: Device to train on. Defaults to ``config.device``; when that is ``"auto"``
            (the default), the model trains where it already is, so move it with
            ``model.to("cuda")`` or pass ``device="cuda"`` to train on a GPU. The returned
            model stays on the training device.
        wandb_run: An active W&B run to log to, or ``None``.
        profiler: A ``torch.profiler.profile`` to step once per optimiser step.
        checkpoint_path: File for resumable checkpoints (with ``checkpoint_freq > 0``).
        resume: Continue from ``checkpoint_path`` if it exists.
        checkpoint_freq: Steps between resumable checkpoints; 0 disables them.
        verbose: Print progress (a progress bar, validation results, epochs).
        validate_every_step: Check model inputs on every training step instead of checking the
            training and validation data once before training (the checks need host syncs; see
            :func:`torchpp.validation`). Lists and map-style datasets are checked up front;
            dataloaders and iterable datasets are not iterated twice, they are checked during
            the first training epoch and the first validation pass. Nothing is checked when
            validation is switched off.
        seed: If given, training is reproducible: the loop runs with the global torch RNG
            seeded by ``seed`` (dropout, Monte-Carlo integration) and the standard training
            loader shuffles with a generator seeded by ``seed``. Bucket batching and random
            truncation are seeded by ``config.arch.seed``, which takes ``seed`` when it is unset;
            DataLoaders passed in keep their own
            shuffling. The global RNG state is restored afterwards. ``None`` leaves the global
            RNG in charge. The model's initial weights are not affected; seed before building
            the model for that. A resumed run restarts the shuffle order and so differs from
            an uninterrupted one.

    Returns:
        :class:`FitResult`.  ``config`` is not modified.
    """
    config = copy.deepcopy(config) if config is not None else default_fit_config()
    _check_required(config)
    check_choices(config)
    if device is not None:
        config.device = device
    if config.device == "auto":
        first = next(iter(model.parameters()), None)
        config.device = str(first.device) if first is not None else "cpu"
    if isinstance(config.arch, dict):  # a FitConfig built by hand; the trainer reads only the seed
        config.arch = ArchConfig(seed=config.arch.get("seed"))
    if config.arch.seed is None:
        config.arch.seed = 0 if seed is None else seed
    kwargs = dict(
        wandb_run=wandb_run,
        profiler=profiler,
        checkpoint_path=checkpoint_path,
        resume=resume,
        checkpoint_freq=checkpoint_freq,
        verbose=verbose,
        validate_every_step=validate_every_step,
    )
    if seed is None:
        return _fit_impl(model, train, val, config, generator=None, **kwargs)
    on_cuda = torch.device(config.device).type == "cuda" or torch.cuda.is_initialized()
    devices = list(range(torch.cuda.device_count())) if on_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        return _fit_impl(model, train, val, config, generator=generator, **kwargs)


def _apply_objective(model, config, loader) -> Callable[[], None]:
    """Select ``training.objective`` on the model for the run; returns a function that restores the previous one.

    ``objective="mle"`` leaves the model's own setting untouched (a model put on another objective
    with ``set_objective`` trains with it). The objective's ``prepare`` hook completes its options from
    the training data once (``nce`` estimates the per-type noise rates) and its ``check_batching`` hook
    refuses unsuitable batching (score matching refuses right and random truncation).
    """
    t = config.training
    base = _unwrap(model)
    if t.objective == "mle" and not t.objective_kwargs:
        return lambda: None
    if not hasattr(base, "set_objective"):
        raise ValueError(
            f"training.objective={t.objective!r} is defined for intensity-based models; "
            f"{type(base).__name__} trains with its own objective."
        )
    kwargs = dict(t.objective_kwargs)
    spec = base._objective_spec(t.objective)
    if spec is not None:
        if spec.check_batching is not None:
            spec.check_batching(config.batching)
        if spec.prepare is not None:
            kwargs = spec.prepare(base, loader, kwargs)
    previous = (base.objective, dict(base._objective_kwargs))
    base.set_objective(t.objective, **kwargs)
    return lambda: base.set_objective(previous[0], **previous[1])


def _fit_impl(
    model,
    train,
    val,
    config,
    *,
    generator,
    wandb_run,
    profiler,
    checkpoint_path,
    resume,
    checkpoint_freq,
    verbose,
    validate_every_step,
) -> FitResult:
    """Build the loaders and run the loop for :func:`fit`."""
    loader_train, loader_val = _as_loaders(
        train, val, config, verbose=verbose, has_origin=getattr(model, "has_origin", False), generator=generator
    )
    validating = is_validating()
    restore_objective = lambda: None  # noqa: E731
    # Lists and map-style datasets are checked once up front; a dataloader or an iterable dataset
    # is not iterated twice, it is checked while the first epoch streams through.
    stream_train, stream_val = not _is_map_style(train), val is not None and not _is_map_style(val)
    try:
        restore_objective = _apply_objective(model, config, loader_train)
        if validating and not validate_every_step:
            if not stream_train:
                _check_data(model, train, "train")
            if not stream_val:
                _check_data(model, val, "val")
        return _train_loop(
            model,
            loader_train,
            config,
            test_events=loader_val,
            opts=_LoopOptions(
                wandb_run=wandb_run,
                profiler=profiler,
                checkpoint_path=Path(checkpoint_path) if checkpoint_path is not None else None,
                resume=resume,
                checkpoint_freq=checkpoint_freq,
                verbose=verbose,
                validate_every_step=validate_every_step,
                check_train_stream=validating and stream_train,
                check_val_stream=validating and stream_val,
            ),
        )
    finally:
        set_validation(validating)
        restore_objective()

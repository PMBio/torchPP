"""Shared bookkeeping of the AdamW and L-BFGS loops: resume checkpoint layout, resume warnings, EM convergence."""

from __future__ import annotations

import pytest
import torch

import torchpp.training.trainer as trainer
from torchpp.training import create_model, default_fit_config, fit
from torchpp.training.em import _record_iteration
from torchpp.utils.event_data import MVEventData

RESUME_KEYS = [
    "optimizer", "model", "optim", "scheduler", "global_step", "epoch", "best_val_loss", "best_model_state",
    "early_stop_counter", "val_noise_seed", "train_loss", "val_loss", "objective", "rng_cpu", "rng_cuda",
]


def _seqs(n: int, seed: int = 0) -> list[MVEventData]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        L = int(torch.randint(3, 12, (1,), generator=g))
        t = torch.cumsum(torch.rand(L, generator=g, dtype=torch.float64) + 0.05, 0)
        out.append(MVEventData(t, torch.randint(0, 2, (L,), generator=g), T_obs=float(t[-1]) + 0.5))
    return out


def _config(optimizer: str):
    kw = dict(optimizer="lbfgs", grad_clip=0.0, learning_rate=1.0) if optimizer == "lbfgs" else dict(learning_rate=0.1)
    return default_fit_config(num_steps=3, eval_freq=1, batch_size=8, **kw)


def _interrupted_checkpoint(tmp_path, optimizer: str):
    """The resume checkpoint after step 1, written by a run that is then interrupted."""
    ckpt = tmp_path / f"{optimizer}.ckpt"

    class _Stop(Exception):
        pass

    real = trainer._save_checkpoint

    def save_then_stop(path, **state):
        real(path, **state)
        raise _Stop

    trainer._save_checkpoint = save_then_stop
    try:
        with pytest.raises(_Stop):
            fit(create_model("poisson", D=2, terminating=False, seed=0), _seqs(20), _seqs(8, 1), _config(optimizer),
                device="cpu", checkpoint_path=ckpt, checkpoint_freq=1)
    finally:
        trainer._save_checkpoint = real
    return ckpt


@pytest.mark.parametrize("optimizer", ["adamw", "lbfgs"])
def test_resume_checkpoint_layout_is_pinned(tmp_path, optimizer):
    ckpt = _interrupted_checkpoint(tmp_path, optimizer)
    state = torch.load(ckpt, weights_only=False)
    assert list(state) == RESUME_KEYS and state["optimizer"] == optimizer
    assert (state["scheduler"] is None) == (optimizer == "lbfgs")


@pytest.mark.parametrize("optimizer", ["adamw", "lbfgs"])
def test_resume_warns_when_the_objective_differs(tmp_path, optimizer):
    ckpt = _interrupted_checkpoint(tmp_path, optimizer)
    state = torch.load(ckpt, weights_only=False)
    state["objective"] = "score_matching"
    torch.save(state, ckpt)
    with pytest.warns(UserWarning, match="written under objective 'score_matching'; resuming under 'mle'"):
        fit(create_model("poisson", D=2, terminating=False, seed=0), _seqs(20), _seqs(8, 1), _config(optimizer),
            device="cpu", checkpoint_path=ckpt, resume=True, checkpoint_freq=1)


def test_record_iteration_appends_and_tests_the_gain(capsys):
    model = create_model("const_exp_hawkes", D=2, terminating=False, seed=0)
    data = _seqs(5)
    history = [-1e9]  # a huge gain: not converged
    assert _record_iteration(model, data, history, 1, 1e-8, verbose=True) is False
    assert len(history) == 2 and "em iter 1: ll =" in capsys.readouterr().out
    assert _record_iteration(model, data, history, 2, 1e-8, verbose=False) is True  # unchanged model: no gain
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# Conditions a user should act on are warnings, not prints
# ---------------------------------------------------------------------------


def test_nan_gradient_step_is_a_runtime_warning(capsys):
    model = create_model("poisson", D=2, terminating=False, seed=0)
    original = model.loss
    model.loss = lambda batch: original(batch) * float("nan")
    with pytest.warns(RuntimeWarning, match="NaN/Inf gradient at step 0, skipping optimizer step"):
        fit(model, _seqs(10), config=default_fit_config(num_steps=1, batch_size=8), device="cpu")
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.parametrize("optimizer", ["adamw", "lbfgs"])
def test_non_finite_validation_contribution_is_a_runtime_warning(monkeypatch, optimizer):
    monkeypatch.setattr(trainer, "_aggregate_val_ll", lambda model, loader, device, noise_seed=None: (-1.0, 2))
    with pytest.warns(RuntimeWarning, match="2 non-finite val contribution"):
        fit(create_model("poisson", D=2, terminating=False, seed=0), _seqs(10), _seqs(6, 1), _config(optimizer),
            device="cpu")


def test_failed_checkpoint_write_is_a_runtime_warning(tmp_path):
    missing = tmp_path / "no_such_dir" / "run.ckpt"
    with pytest.warns(RuntimeWarning, match="checkpoint write to .* failed"):
        trainer._save_checkpoint(missing, model={})


def test_requested_overwrite_is_a_notice_not_a_warning(tmp_path, capsys, recwarn):
    from torchpp.training.config import SaveConfig
    from torchpp.training.training_helpers import resolve_save_path

    target = tmp_path / "m.pth"
    target.write_text("old")
    resolve_save_path(SaveConfig(path=str(target), overwrite=True), tmp_path, "run", "ds")
    assert "exists and will be overwritten" in capsys.readouterr().out
    assert not [w for w in recwarn if "overwritten" in str(w.message)]


def test_fit_warnings_point_at_the_caller_of_fit():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    original = model.loss
    model.loss = lambda batch: original(batch) * float("nan")
    with pytest.warns(RuntimeWarning, match="NaN/Inf gradient") as rec:
        fit(model, _seqs(10), config=default_fit_config(num_steps=1, batch_size=8), device="cpu")
    assert rec[0].filename == __file__
    with pytest.warns(UserWarning, match="ignores") as rec:
        fit(create_model("poisson", D=2, terminating=False, seed=0), _seqs(10),
            config=default_fit_config(num_steps=1, batch_size=8, optimizer="lbfgs", learning_rate=1.0), device="cpu")
    assert rec[0].filename == __file__


@pytest.mark.parametrize(
    "optimizer, arch, stop_after", [("adamw", {"encoder": {"dropout": 0.1}}, 3), ("lbfgs", None, 1)]
)
def test_interrupted_then_resumed_run_equals_the_uninterrupted_one(tmp_path, optimizer, arch, stop_after):
    model_type = "thp" if arch else "poisson"
    cfg = default_fit_config(num_steps=6, eval_freq=1, batch_size=8, **(
        dict(optimizer="lbfgs", grad_clip=0.0, learning_rate=1.0) if optimizer == "lbfgs" else dict(learning_rate=0.01)))
    real = trainer._save_checkpoint

    class _Stop(Exception):
        pass

    def run(ckpt, stop_after=None, resume=False):
        torch.manual_seed(123)
        writes = []

        def save(path, **state):
            real(path, **state)
            writes.append(1)
            if len(writes) == stop_after:
                raise _Stop

        trainer._save_checkpoint = save
        try:
            torch.manual_seed(0)
            model = create_model(model_type, D=2, terminating=False, seed=0, arch=arch)
            return fit(model, _seqs(20), _seqs(8, 1), cfg, device="cpu", checkpoint_path=ckpt, resume=resume,
                       checkpoint_freq=1)
        except _Stop:
            return None
        finally:
            trainer._save_checkpoint = real

    full = run(tmp_path / "full.ckpt")
    assert run(tmp_path / "c.ckpt", stop_after=stop_after) is None
    torch.manual_seed(999)  # a different global RNG at the restart
    resumed = run(tmp_path / "c.ckpt", resume=True)
    a, b = full.model.state_dict(), resumed.model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_resume_file_of_another_layout_raises_a_clear_error(tmp_path):
    ckpt = _interrupted_checkpoint(tmp_path, "adamw")
    state = torch.load(ckpt, weights_only=False)
    del state["optimizer"]
    torch.save(state, ckpt)
    with pytest.raises(ValueError, match="not a resume file"):
        fit(create_model("poisson", D=2, terminating=False, seed=0), _seqs(20), _seqs(8, 1), _config("adamw"),
            device="cpu", checkpoint_path=ckpt, resume=True, checkpoint_freq=1)


def test_loop_state_leaves_the_global_rng_alone_for_an_exact_model():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    before = torch.get_rng_state()
    trainer._LoopState(model, _config("adamw"), trainer._LoopOptions(), None, "adamw")
    assert torch.equal(before, torch.get_rng_state())


def test_seeded_thp_fit_matches_the_numbers_of_the_release_base():
    # An exact-likelihood model's training must not depend on validation-noise handling. The values are those of
    # the 0.2.0 release commit d79af10; one intra-op thread makes the float32 sums independent of the machine.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(0)
        model = create_model("thp", D=2, seed=0)
        config = default_fit_config(num_steps=6, eval_freq=2, batch_size=8, learning_rate=0.05)
        result = fit(model, _seqs(24), _seqs(8, seed=3), config, seed=0)
    finally:
        torch.set_num_threads(threads)
    assert result.train_ll[2] == pytest.approx(-1.7778704899198705, rel=1e-12)
    assert result.best_val_ll == pytest.approx(-1.0640199088286817, rel=1e-12)

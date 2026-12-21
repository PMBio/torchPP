"""``training.optimizer="lbfgs"``: full-batch L-BFGS for models with a closed-form cumulative intensity."""

from __future__ import annotations

import warnings

import pytest
import torch

from torchpp.data.synthetic import simulate_mv_hawkes
from torchpp.tpp.base_tpp import CIConfig
from torchpp.training import create_model, default_fit_config, fit
from torchpp.utils.event_data import MVEventData


def _toy_sequences(n: int, D: int = 2, seed: int = 0) -> list[MVEventData]:
    g = torch.Generator().manual_seed(seed)
    seqs = []
    for _ in range(n):
        L = int(torch.randint(3, 12, (1,), generator=g))
        times = torch.cumsum(torch.rand(L, generator=g, dtype=torch.float64) + 0.05, 0)
        types = torch.randint(0, D, (L,), generator=g)
        seqs.append(MVEventData(times, types, T_obs=float(times[-1]) + 0.5))
    return seqs


def _lbfgs_config(**kw):
    kw.setdefault("grad_clip", 0.0)
    return default_fit_config(num_steps=kw.pop("num_steps", 10), learning_rate=1.0, eval_freq=1,
                              batch_size=kw.pop("batch_size", 8), optimizer="lbfgs", **kw)


# ---------------------------------------------------------------------------
# AdamW stays as it was
# ---------------------------------------------------------------------------

# State after a fixed-seed AdamW fit; the AdamW path must reproduce it exactly.
_ADAM_REFERENCE = {
    "baseline.mu": [4.252925395965576, 6.954172611236572],
    "kernel.log_alpha": [-4.679171562194824, -1.4884551763534546, -2.268098831176758, -1.5504671335220337],
    "kernel.log_beta": [-2.6533432006835938, -1.5785720348358154, -1.9904085397720337, -2.623631477355957],
}


def test_adamw_default_unchanged():
    torch.manual_seed(0)
    model = create_model("const_exp_hawkes", D=2, terminating=False, seed=0)
    config = default_fit_config(num_steps=15, learning_rate=0.05, eval_freq=5, batch_size=8, grad_clip=1.0)
    assert config.training.optimizer == "adamw"
    result = fit(model, _toy_sequences(30), _toy_sequences(10, seed=1), config, device="cpu", seed=3)
    state = result.model.state_dict()
    for name, want in _ADAM_REFERENCE.items():
        assert state[name].double().flatten().tolist() == want, name
    assert result.train_ll[-1] == -4.695946009895353
    assert result.best_val_ll == -4.924637947966507


# ---------------------------------------------------------------------------
# Oracles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
def test_poisson_reaches_closed_form_mle(seed):
    D = 2
    seqs = _toy_sequences(40, D=D)
    # The first event of a sequence conditions the process and is not scored; its window starts there.
    counts = torch.zeros(D, dtype=torch.float64)
    window = 0.0
    for s in seqs:
        counts += torch.bincount(s.event_types[1:], minlength=D).double()
        window += float(s.T_obs) - float(s.time_points[0])
    model = create_model("poisson", D=D, terminating=False, seed=seed).double()
    fit(model, seqs, config=_lbfgs_config(num_steps=20), device="cpu")
    mu = model.transform_params()[0].detach()
    torch.testing.assert_close(mu, counts / window, rtol=1e-6, atol=0.0)


def _grad_norm(model, seqs, batch_size=1000):
    from torchpp.training.training_helpers import make_collate_fns
    from torchpp.training.config import BatchingConfig

    collate, _ = make_collate_fns(BatchingConfig(batch_size=batch_size), 0)
    batch = collate(seqs)
    model.zero_grad()
    (model.loss(batch).sum() / model.num_scored_events(batch).sum()).backward()
    return torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)).item()


def _hawkes_fit(optimizer: str):
    data = simulate_mv_hawkes(num_sequences=30, T=40.0, seed=0)
    model = create_model("const_exp_hawkes", D=3, terminating=False, seed=0).double()
    if optimizer == "lbfgs":
        config = _lbfgs_config(num_steps=30)
    else:
        config = default_fit_config(num_steps=200, learning_rate=0.05, eval_freq=200, batch_size=10)
    result = fit(model, data.sequences, config=config, device="cpu", seed=0)
    return model, data.sequences, result


def test_hawkes_lbfgs_at_least_as_good_as_adam_and_stationary():
    lbfgs_model, seqs, _ = _hawkes_fit("lbfgs")
    adam_model, _, _ = _hawkes_fit("adamw")
    assert -_full_nll(lbfgs_model, seqs) >= -_full_nll(adam_model, seqs) - 1e-6
    assert _grad_norm(lbfgs_model, seqs) < 1e-5


def _full_nll(model, seqs):
    from torchpp.training.training_helpers import make_collate_fns
    from torchpp.training.config import BatchingConfig

    collate, _ = make_collate_fns(BatchingConfig(batch_size=1000), 0)
    batch = collate(seqs)
    with torch.no_grad():
        return (model.loss(batch).sum() / model.num_scored_events(batch).sum()).item()


def test_lbfgs_is_deterministic():
    states = []
    for _ in range(2):
        model = create_model("const_exp_hawkes", D=2, terminating=False, seed=0)
        fit(model, _toy_sequences(30), config=_lbfgs_config(num_steps=3), device="cpu", seed=5)
        states.append({k: v.clone() for k, v in model.state_dict().items()})
    for k in states[0]:
        assert torch.equal(states[0][k], states[1][k]), k


def test_lbfgs_batch_size_does_not_change_the_objective():
    out = []
    for bs in (4, 100):
        model = create_model("poisson", D=2, terminating=False, seed=0).double()
        fit(model, _toy_sequences(30), config=_lbfgs_config(num_steps=20, batch_size=bs), device="cpu")
        out.append(model.transform_params()[0].detach())
    torch.testing.assert_close(out[0], out[1], rtol=1e-6, atol=0.0)


def test_lbfgs_validation_and_best_weights():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    result = fit(model, _toy_sequences(30), _toy_sequences(10, seed=1), _lbfgs_config(num_steps=4), device="cpu")
    assert result.val_ll and result.best_val_ll == max(result.val_ll)
    assert result.train_ll[-1] >= result.train_ll[0]


# ---------------------------------------------------------------------------
# Refusals and warnings
# ---------------------------------------------------------------------------


def test_refuses_numerical_cumulative_intensity():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    model.ci_config = CIConfig(mode="numerical")
    with pytest.raises(ValueError, match="closed-form cumulative intensity"):
        fit(model, _toy_sequences(10), config=_lbfgs_config(), device="cpu")


def test_warns_about_ignored_settings():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    config = default_fit_config(
        num_steps=2, learning_rate=1.0, eval_freq=1, batch_size=8, optimizer="lbfgs",
        scheduler_type="cosine", grad_clip=1.0, weight_decay=0.1,
    )
    with pytest.warns(UserWarning, match=r"ignores:.*scheduler_type.*grad_clip.*weight_decay"):
        fit(model, _toy_sequences(10), config=config, device="cpu")


def test_no_warning_with_clean_lbfgs_config():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit(model, _toy_sequences(10), config=_lbfgs_config(num_steps=2), device="cpu")


def test_unknown_optimizer_is_rejected():
    model = create_model("poisson", D=2, terminating=False, seed=0)
    config = default_fit_config(num_steps=2, optimizer="sgd")
    with pytest.raises(ValueError, match="Unknown optimizer"):
        fit(model, _toy_sequences(10), config=config, device="cpu")


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def test_checkpoint_records_optimizer_and_refuses_cross_resume(tmp_path):
    ckpt = tmp_path / "run.ckpt"
    seqs = _toy_sequences(20)

    class _Stop(Exception):
        pass

    model = create_model("poisson", D=2, terminating=False, seed=0)
    config = _lbfgs_config(num_steps=3)
    # Write a checkpoint after step 1, then interrupt before the clean exit removes it.
    import torchpp.training.trainer as trainer

    real_save = trainer._save_checkpoint

    def save_then_stop(path, **state):
        real_save(path, **state)
        raise _Stop

    trainer._save_checkpoint = save_then_stop
    try:
        with pytest.raises(_Stop):
            fit(model, seqs, config=config, device="cpu", checkpoint_path=ckpt, checkpoint_freq=1)
    finally:
        trainer._save_checkpoint = real_save
    assert torch.load(ckpt)["optimizer"] == "lbfgs"

    adam_cfg = default_fit_config(num_steps=3, learning_rate=0.1, batch_size=8)
    with pytest.raises(ValueError, match="cannot resume"):
        fit(create_model("poisson", D=2, terminating=False, seed=0), seqs, config=adam_cfg, device="cpu",
            checkpoint_path=ckpt, resume=True, checkpoint_freq=1)

    resumed = create_model("poisson", D=2, terminating=False, seed=0)
    result = fit(resumed, seqs, config=config, device="cpu", checkpoint_path=ckpt, resume=True, checkpoint_freq=1)
    assert result.steps == 3 and len(result.train_ll) == 3


def _poisson_with_nan_region(bound=0.1):
    """Poisson model whose loss is nan once a raw parameter drops below ``bound`` (the optimum is above it)."""
    model = create_model("poisson", D=2, terminating=False, seed=0).double()
    original = model.loss

    def loss(batch):
        out = original(batch)
        if any(bool((p < bound).any()) for p in model.parameters()):
            return out * float("nan")
        return out

    model.loss = loss
    return model


def test_lbfgs_survives_non_finite_region():
    seqs = _toy_sequences(40)
    model = _poisson_with_nan_region()
    result = fit(model, seqs, config=_lbfgs_config(num_steps=15), device="cpu")
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert torch.isfinite(torch.tensor(result.train_ll[-1]))


def test_lbfgs_non_finite_start_raises():
    seqs = _toy_sequences(10)
    model = create_model("poisson", D=2, terminating=False, seed=0).double()
    original = model.loss
    model.loss = lambda batch: original(batch) * float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        fit(model, seqs, config=_lbfgs_config(num_steps=3), device="cpu")


def test_lbfgs_stops_once_the_float32_objective_stalls():
    model = create_model("const_exp_hawkes", D=2, terminating=False, seed=0)
    assert model.baseline.mu.dtype == torch.float32
    result = fit(model, _toy_sequences(40), _toy_sequences(10, seed=1), _lbfgs_config(num_steps=40), device="cpu", seed=0)
    assert result.steps < 15
    assert result.train_ll[-1] == pytest.approx(-1.2218280, abs=1e-5)

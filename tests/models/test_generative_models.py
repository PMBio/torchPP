"""Generative family (add_thin, eventflow, edit_tpp): registry, unavailable APIs, sampling, trainer labels.

These models have no likelihood, so the generic likelihood/density/CI fans in ``tests/`` leave them
out (``helpers.GENERATIVE_MODEL_TYPES``); this file covers their shared contract. Model internals
are tested in ``tests/unit/tpp/test_{add_thin,eventflow,edit_tpp}.py``.
"""

import numpy as np
import pytest
import torch

from helpers import GENERATIVE_MODEL_TYPES, MODEL_TYPES, _BUILDERS
from torchpp.tpp.base_tpp import GenerativeTPP, Sample
from torchpp.training import trainer
from torchpp.training.model_factory import create_model
from torchpp.training.registry import MODEL_REGISTRY
from torchpp.training.trainer import fit
from torchpp.training.config import BatchingConfig
from torchpp.utils.event_data import BatchedMVEventData, DatasetStats, MVEventData
from torchpp.evaluation.forecast import forecast_samples

T = 10.0
GEN = sorted(GENERATIVE_MODEL_TYPES)
FIXED_COUNT = ("ufm_tpp", "diffusion_tpp")  # marked, forecast a fixed event count
UNMARKED_GEN = [m for m in GEN if m not in FIXED_COUNT]


def _sequences(n=12, seed=0, t_max=T):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        k = int(torch.randint(4, 9, (1,), generator=g))
        t = torch.sort(torch.rand(k, generator=g) * t_max).values.double()
        out.append(MVEventData(t, torch.zeros(k, dtype=torch.long), T_obs=t_max))
    return out


def _forecasting(model_type):
    """A tiny model of ``model_type`` that forecasts windows of length 2 on [0, 10]."""
    arch = {
        "add_thin": {"forecast_window": 2.0, "steps": 4, "hidden_dims": 16, "encoder_layers": 1, "mix_components": 2,
                     "min_history": 1, "min_future": 0},
        "eventflow": {"horizon": 2.0, "d_model": 16, "d_ff": 32, "n_heads": 2, "n_layers": 2, "num_steps": 3},
        "edit_tpp": {"hidden_size": 16, "num_layers": 1, "num_heads": 2, "n_ins_bins": 8, "n_sub_bins": 8,
                     "num_steps": 3},
        "point_set_diffusion": {"steps": 4, "hidden_dims": 16, "encoder_layers": 1, "n_heads": 2, "ff_dims": 32,
                                "mix_components": 2},
        "ufm_tpp": {"n_forecast": 3, "steps": 3, "embed_dim": 8, "hidden_size": 16, "denoiser_width": 16,
                    "denoiser_layers": 2},
        "diffusion_tpp": {"n_forecast": 3, "hidden_size": 8, "generation_steps": 3},
    }[model_type]
    stats = DatasetStats.from_sequences(_sequences(), D=1, T_obs=T)
    return create_model(model_type, 1, arch=arch, dataset_stats=stats, seed=0)


def test_family_is_registered_experimental_and_outside_the_generic_fans():
    assert GENERATIVE_MODEL_TYPES == {name for name, spec in MODEL_REGISTRY.items() if issubclass(spec.cls, GenerativeTPP)}
    assert GENERATIVE_MODEL_TYPES <= set(_BUILDERS)
    assert not GENERATIVE_MODEL_TYPES & set(MODEL_TYPES)
    assert all(MODEL_REGISTRY[m].experimental for m in GEN)


@pytest.mark.parametrize("model_type", UNMARKED_GEN)
def test_factory_reads_window_and_length_from_dataset_stats(model_type):
    model = _forecasting(model_type)
    assert isinstance(model, GenerativeTPP) and model.D == 1
    assert model.T == T if hasattr(model, "T") else model.t_max == T
    assert float(model.time_scale) in (1.0, T / 2.0)  # eventflow normalises by T / 2, the others do not rescale


@pytest.mark.parametrize("model_type", UNMARKED_GEN)
def test_marked_data_is_rejected(model_type):
    with pytest.raises(ValueError):
        create_model(model_type, 3, arch={"t_max": T, **({"n_max": 5} if model_type != "edit_tpp" else {"max_len": 5})})


@pytest.mark.parametrize("model_type", GEN)
def test_likelihood_and_density_apis_raise_naming_the_family(model_type):
    model = _BUILDERS[model_type](1, 0, False)
    ts = BatchedMVEventData(mv_events=_sequences(2))
    t = torch.tensor([1.0, 1.0])
    calls = [
        lambda: model.likelihood(ts),
        lambda: model.intensity(t, ts),
        lambda: model.cumulative_intensity(t, ts),
        lambda: model.density_joint(t, ts),
        lambda: model.density_time(t, ts),
        lambda: model.prob_mark(ts),
        lambda: model.survival_time(t, ts),
        lambda: model.cdf_time(t, ts),
        lambda: model.time_mean(ts),
        lambda: model.time_quantile(0.5, ts),
    ]
    for call in calls:
        with pytest.raises(NotImplementedError, match="generative model"):
            call()
    with pytest.raises(NotImplementedError, match=type(model).__name__):
        model.likelihood(ts)


def test_evaluate_tpp_refuses_generative_models():
    from torchpp.evaluation.next_event import evaluate_tpp

    with pytest.raises(NotImplementedError, match="has no likelihood"):
        evaluate_tpp(_BUILDERS["add_thin"](1, 0, False), _sequences(2))


@pytest.mark.parametrize("model_type", GEN)
def test_loss_is_per_sequence_and_finite(model_type):
    model = _forecasting(model_type)
    ts = BatchedMVEventData(mv_events=_sequences(4))
    loss = model.loss(ts)
    assert loss.shape == (4,) and torch.isfinite(loss).all()


@pytest.mark.parametrize("model_type", GEN)
def test_sample_unconditional_or_forecast_returns_a_sample(model_type):
    model = _forecasting(model_type).eval()
    hist = MVEventData(torch.tensor([1.0, 2.5, 4.0], dtype=torch.float64), torch.zeros(3, dtype=torch.long), T_obs=4.5)
    out = model.sample(hist, rng=3)
    assert isinstance(out, Sample)
    n_new = len(out.times)
    assert out.sequence.time_points.numel() == 3 + n_new and len(out.mark_probs) == n_new
    assert torch.equal(out.sequence.time_points[:3], hist.time_points)
    new = torch.stack(out.times).reshape(-1) if n_new else torch.zeros(0)
    window_end = {"edit_tpp": getattr(model, "T", None), "point_set_diffusion": getattr(model, "T", None),
                  "ufm_tpp": float("inf"), "diffusion_tpp": float("inf")}.get(model_type, 4.5 + 2.0)
    assert ((new >= 4.5) & (new <= window_end)).all()
    assert torch.equal(out.sequence.time_points, torch.sort(out.sequence.time_points).values)
    assert model.sample(hist, rng=3).sequence.time_points.tolist() == out.sequence.time_points.tolist()


@pytest.mark.parametrize("model_type", ["add_thin", "eventflow"])
def test_t_max_beyond_the_forecast_window_raises(model_type):
    model = _forecasting(model_type).eval()
    hist = MVEventData(torch.tensor([1.0, 2.5, 4.0], dtype=torch.float64), torch.zeros(3, dtype=torch.long), T_obs=4.0)
    with pytest.raises(ValueError, match="beyond the window end"):
        model.sample(hist, t_max=4.0 + 2.0 + 1.0)
    out = model.sample(hist, t_max=4.5, num_steps=2, rng=0)
    assert len(out.times) <= 2 and all(float(t) <= 4.5 for t in out.times)


@pytest.mark.parametrize("model_type", GEN)
def test_forecast_samples_runs_on_generative_models(model_type):
    model = _forecasting(model_type).eval()
    records = forecast_samples(model, _sequences(3, seed=1), horizon=2.0, num_samples=2, min_context=2, seed=0)
    assert records
    for rec in records:
        assert len(rec.sample_times) == 2
        for s in rec.sample_times:
            assert ((s >= rec.t_cut) & (s <= rec.t_cut + 2.0 + 1e-6)).all()


def _fit_log(model, capsys):
    cfg_kw = dict(num_steps=2, eval_freq=1, batch_size=4)
    from torchpp.training.trainer import default_fit_config

    config = default_fit_config(**cfg_kw)
    fit(model, _sequences(8), _sequences(4, seed=5), config, verbose=True)
    return capsys.readouterr().out


def test_trainer_labels_the_validation_quantity_of_generative_models_as_a_loss(capsys):
    out = _fit_log(_forecasting("add_thin"), capsys)
    assert "Val loss (per event)" in out and "New best val loss" in out
    assert "Val LL" not in out and "val LL" not in out


def test_trainer_still_labels_likelihood_models_as_log_likelihood(capsys):
    model = create_model("poisson", 1, seed=0)
    out = _fit_log(model, capsys)
    assert "Val LL (per event)" in out
    assert "Val loss" not in out


def test_likelihood_kind_and_history_capability():
    assert create_model("poisson", 1, seed=0).likelihood_kind == "exact"
    assert create_model("poisson", 1, seed=0).conditions_on_history
    assert all(spec.cls.likelihood_kind == "none" for spec in MODEL_REGISTRY.values() if issubclass(spec.cls, GenerativeTPP))
    assert not _BUILDERS["add_thin"](1, 0, False).conditions_on_history
    assert _forecasting("add_thin").conditions_on_history


def test_trainer_quantity_signs():
    assert trainer._quantity(_BUILDERS["add_thin"](1, 0, False)) == ("loss", "loss", -1.0)
    assert trainer._quantity(create_model("poisson", 1, seed=0)) == ("LL", "log_likelihood", 1.0)


def test_lbfgs_is_refused_for_generative_models():
    from torchpp.training.trainer import default_fit_config

    config = default_fit_config(optimizer="lbfgs")
    with pytest.raises(ValueError, match="lbfgs"):
        fit(_BUILDERS["add_thin"](1, 0, False), _sequences(4), None, config)


@pytest.mark.parametrize("model_type", GEN)
def test_checkpoint_round_trip(model_type, tmp_path):
    from torchpp.training import load_model, save_model

    model = _forecasting(model_type)
    path = tmp_path / "m.pt"
    save_model(path, model)
    loaded = load_model(path)
    assert type(loaded) is type(model)
    for (k, a), (_, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(a, b), k


@pytest.mark.parametrize("model_type", GEN)
def test_load_model_needs_no_dataset_statistics(model_type, tmp_path):
    from torchpp.training import load_model, save_model

    model = _forecasting(model_type)
    path = tmp_path / "m.pt"
    save_model(path, model)
    loaded = load_model(path, sampling={})
    assert loaded.arch_config == model.arch_config
    if model_type in FIXED_COUNT:
        assert model.iet_scale != 1.0 and loaded.iet_scale == model.iet_scale


@pytest.mark.parametrize("model_type", ["add_thin", "eventflow"])
def test_forecast_samples_refuses_unconditional_generative_models(model_type):
    model = _BUILDERS[model_type](1, 0, False).eval()  # no forecast window: generates whole sequences
    with pytest.raises(ValueError, match="cannot condition on a history"):
        forecast_samples(model, _sequences(2), horizon=2.0, num_samples=1)


def test_add_thin_conditions_on_events_up_to_the_start():
    model = _forecasting("add_thin").eval()
    one = MVEventData(torch.tensor([3.0], dtype=torch.float64), torch.zeros(1, dtype=torch.long), T_obs=3.0)
    out = model.sample(one, rng=0)  # a one-event history works
    assert out.sequence.time_points[0] == 3.0
    records = forecast_samples(model, _sequences(4, seed=2), horizon=2.0, num_samples=1, cut="event", seed=1)
    assert records


def test_unmarked_guard_rejects_none_and_marked_counts_but_not_the_default():
    check = GenerativeTPP._check_generative_config
    for bad in (None, 3):
        with pytest.raises(ValueError, match="num_event_types=1"):
            check("AddThin", terminating=False, num_event_types=bad)
    check("AddThin", terminating=False, num_event_types=1)
    check("UFMTPP", terminating=False)  # marked model: never passes the argument


@pytest.fixture
def float64_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("model_type", GEN)
def test_fit_and_forecast_under_float64_default(model_type, float64_default):
    from torchpp.training.trainer import default_fit_config

    model = _forecasting(model_type)
    config = default_fit_config(num_steps=2, eval_freq=1, batch_size=4)
    fit(model, _sequences(8), _sequences(4, seed=5), config)
    records = forecast_samples(model, _sequences(3, seed=1), horizon=2.0, num_samples=2, min_context=2, seed=0)
    assert len(records) > 0


@pytest.mark.parametrize("model_type", FIXED_COUNT)
def test_fixed_count_forecasts_from_event_cuts_need_no_redraw(model_type):
    import warnings

    model = _forecasting(model_type)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        records = forecast_samples(model, _sequences(4, seed=2), horizon=2.0, num_samples=3, min_context=2,
                                   cut="event", seed=0)
    assert records and all((s > r.t_cut).all() for r in records for s in r.sample_times if len(s))


def _val_batches():
    return [BatchedMVEventData(mv_events=_sequences(4, seed=5))]


def test_validation_loss_of_a_stochastic_model_uses_fixed_random_numbers():
    from torchpp.training.trainer import _aggregate_val_ll

    model = _forecasting("add_thin")
    batches = _val_batches()
    a, _ = _aggregate_val_ll(model, batches, "cpu", noise_seed=3)
    state = torch.get_rng_state()
    b, _ = _aggregate_val_ll(model, batches, "cpu", noise_seed=3)
    assert a == b
    assert torch.equal(state, torch.get_rng_state())  # the global generator is left as it was
    c, _ = _aggregate_val_ll(model, batches, "cpu")
    d, _ = _aggregate_val_ll(model, batches, "cpu")
    assert c != d  # without a seed the estimate is noisy


def test_validation_of_an_exact_model_ignores_the_noise_seed():
    from torchpp.training.trainer import _aggregate_val_ll

    model = _BUILDERS["poisson"](1, 0, False)
    batches = _val_batches()
    assert _aggregate_val_ll(model, batches, "cpu") == _aggregate_val_ll(model, batches, "cpu", noise_seed=7)


def test_fit_result_provides_ll_fields_only_for_exact_models():
    from torchpp.training.trainer import default_fit_config

    config = default_fit_config(num_steps=2, eval_freq=1, batch_size=4)
    gen = fit(_forecasting("add_thin"), _sequences(8), _sequences(4, seed=5), config)
    assert gen.best_val_ll is None and gen.train_ll is None and gen.val_ll is None
    assert len(gen.train_loss) == 2 and len(gen.val_loss) >= 1 and gen.best_val_loss == min(gen.val_loss)
    exact = fit(_BUILDERS["poisson"](1, 0, False), _sequences(8), _sequences(4, seed=5), config)
    assert exact.train_ll == [-v for v in exact.train_loss] and exact.val_ll == [-v for v in exact.val_loss]
    assert exact.best_val_ll == -exact.best_val_loss


@pytest.mark.parametrize("model_type", FIXED_COUNT)
def test_a_batch_without_a_scorable_sequence_warns_once(model_type):
    model = _forecasting(model_type)
    short = BatchedMVEventData(mv_events=[_sequences(1, seed=9)[0].__class__(
        torch.tensor([1.0, 2.0], dtype=torch.float64), torch.zeros(2, dtype=torch.long), T_obs=T)])
    with pytest.warns(RuntimeWarning, match="no sequence in the batch"):
        loss = model.loss(short)
    assert float(loss.sum()) == 0.0
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.loss(short)  # only the first batch warns


@pytest.mark.parametrize("model_type", FIXED_COUNT)
def test_fixed_count_models_are_capped_at_n_forecast_without_max_events(model_type):
    from torchpp.evaluation.forecast import forecast_metrics

    model = _forecasting(model_type)
    records = forecast_samples(model, _sequences(4, seed=2), horizon=6.0, num_samples=4, min_context=1,
                               cut="uniform_time", seed=0)
    assert records and all(len(s) <= model.n_forecast for r in records for s in r.sample_times)
    # a window holding all n_forecast events is flagged, and only those
    assert model_type != "ufm_tpp" or any(any(r.capped) for r in records)
    assert all(c == (len(s) == model.n_forecast) for r in records for s, c in zip(r.sample_times, r.capped))
    out = forecast_metrics(model, _sequences(4, seed=2), horizon=2.0, num_samples=2, min_context=2, seed=0)
    assert "n_fallback_samples" in out


def test_fallback_draws_are_counted_and_warned_once_per_call(monkeypatch):
    import warnings

    model = _forecasting("ufm_tpp")
    monkeypatch.setattr(type(model), "_MAX_REDRAWS", 0)
    monkeypatch.setattr(type(model), "_forecast", lambda self, ctx, n, S, gen: (
        torch.zeros(1, S, n, dtype=torch.float64), torch.zeros(1, S, n, dtype=torch.long)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        records = forecast_samples(model, _sequences(3, seed=2), horizon=2.0, num_samples=3, min_context=2, seed=0)
    fallback = sum(sum(r.fallback) for r in records)
    assert fallback == 3 * len(records) and fallback > 0
    messages = [x for x in w if "could not be conditioned" in str(x.message)]
    assert len(messages) == 1 and str(fallback) in str(messages[0].message)
    assert not [x for x in w if "no redraw put" in str(x.message)]


def test_resume_restores_the_validation_noise_seed(tmp_path):
    from torchpp.training.trainer import default_fit_config

    class _Stop(Exception):
        pass

    real = trainer._save_checkpoint
    ckpt = tmp_path / "gen.ckpt"

    def save_then_stop(path, **state):
        real(path, **state)
        raise _Stop

    config = default_fit_config(num_steps=4, eval_freq=1, batch_size=4)
    trainer._save_checkpoint = save_then_stop
    try:
        with pytest.raises(_Stop):
            fit(_forecasting("add_thin"), _sequences(8), _sequences(4, seed=5), config,
                checkpoint_path=ckpt, checkpoint_freq=1)
    finally:
        trainer._save_checkpoint = real
    saved = torch.load(ckpt, weights_only=False)["val_noise_seed"]
    assert isinstance(saved, int)
    seen = []
    real_agg = trainer._aggregate_val_ll
    trainer._aggregate_val_ll = lambda m, e, d, noise_seed=None: (seen.append(noise_seed), real_agg(m, e, d, noise_seed))[1]
    try:
        torch.manual_seed(123)  # a different global stream than the interrupted run
        fit(_forecasting("add_thin"), _sequences(8), _sequences(4, seed=5), config,
            checkpoint_path=ckpt, resume=True, checkpoint_freq=1)
    finally:
        trainer._aggregate_val_ll = real_agg
    assert seen and set(seen) == {saved}


def test_hypro_warns_once_when_nothing_is_scorable():
    from torchpp.tpp.hypro import Hypro

    base = _BUILDERS["poisson"](1, 0, False)
    model = Hypro(base=base, n_forecast=50, num_candidates=2, context=2, seed=0)
    short = BatchedMVEventData(mv_events=_sequences(2))
    with pytest.warns(RuntimeWarning, match="no sequence in the batch"):
        model.loss(short)


def test_redraw_candidate_batch_doubles_up_to_the_cap(monkeypatch):
    model = _forecasting("ufm_tpp")
    sizes = []

    def forecast(self, ctx, n, S, gen):
        sizes.append(S)
        return torch.zeros(1, S, n, dtype=torch.float64), torch.zeros(1, S, n, dtype=torch.long)

    monkeypatch.setattr(type(model), "_forecast", forecast)
    seq = _sequences(1)[0]
    hist = type(seq)(seq.time_points[:3], seq.event_types[:3], T_obs=float(seq.time_points[2]) + 5)
    with pytest.warns(RuntimeWarning):
        model._draw_events(hist, float(seq.time_points[2]) + 5, 0)
    redraws = sizes[1:]  # sizes[0] is the first draw
    assert redraws[:5] == [64, 128, 256, 512, 1024] and max(redraws) == type(model)._MAX_REDRAW_BATCH
    assert len(redraws) == type(model)._MAX_REDRAWS

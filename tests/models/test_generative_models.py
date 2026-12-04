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
UNMARKED_GEN = [m for m in GEN if m != "ufm_tpp"]  # ufm_tpp is marked and forecasts a fixed event count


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
    from torchpp.utils.evaluation import evaluate_tpp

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
                  "ufm_tpp": float("inf")}.get(model_type, 4.5 + 2.0)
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
    save_model(path, model, model_type=model_type, arch=model.arch_config, D=1)
    loaded = load_model(path)
    assert type(loaded) is type(model)
    for (k, a), (_, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(a, b), k


@pytest.mark.parametrize("model_type", GEN)
def test_rebuild_without_statistics_keeps_the_data_derived_extents(model_type, tmp_path):
    from dataclasses import asdict, replace
    from torchpp.training import load_model, save_model

    model = _forecasting(model_type)
    fields = {"add_thin": ["t_max", "n_max"], "eventflow": ["t_max", "n_max"], "edit_tpp": ["t_max", "max_len"],
              "point_set_diffusion": ["t_max", "n_max", "mean_count"], "ufm_tpp": ["iet_scale"]}[model_type]
    arch = asdict(model.arch_config)
    assert all(arch[f] is not None for f in fields)
    path = tmp_path / "m.pt"
    save_model(path, model, model_type=model_type, arch=replace(model.arch_config, **dict.fromkeys(fields)), D=1)  # extents unset, as in a config
    rebuilt = [load_model(path, sampling={}), create_model(model_type, 1, arch=arch, load_path=path)]
    for m in rebuilt:
        assert {f: asdict(m.arch_config)[f] for f in fields} == {f: arch[f] for f in fields}
        assert m.arch_config == model.arch_config
    if model_type == "ufm_tpp":
        assert model.iet_scale != 1.0 and all(m.iet_scale == model.iet_scale for m in rebuilt)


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

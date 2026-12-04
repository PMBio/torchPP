"""Single-pass evaluation equals the per-prefix evaluation of the next-event metrics."""

import pytest
import torch

import torchpp as t
from torchpp import MVEventData, TokenRoles
from torchpp.evaluation.next_event import evaluate_tpp

D = 3
KEYS = ["joint_ll", "marginal_time_ll", "cond_type_ll", "cond_top1_accuracy", "cond_top5_accuracy",
        "num_predictions", "num_floored_intensity"]
MODELS = ["poisson", "spline_poisson", "const_exp_hawkes", "spline_spline_hawkes",
          "inhibitive_const_exp_hawkes", "neural_spline", "neural_poisson", "thp", "sahp", "nhp", "attnhp"]


def _sequences(n=6, max_len=12, seed=0, terminating=False):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        if terminating:
            k = int(torch.randint(1, D + 1, (1,), generator=g))
            types = torch.randperm(D, generator=g)[:k]
        else:
            k = int(torch.randint(1, max_len + 1, (1,), generator=g))
            types = torch.randint(0, D, (k,), generator=g)
        times = torch.cumsum(torch.rand(k, generator=g, dtype=torch.float64) * 0.5 + 0.01, 0).float()
        out.append(MVEventData(times, types, T_obs=float(times[-1]) + 0.3))
    return out


def _both(model, data, **kw):
    a = evaluate_tpp(model, data, compute_marginals=False, method="per_prefix", **kw)
    b = evaluate_tpp(model, data, compute_marginals=False, method="single_pass", **kw)
    return a, b


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("case", ["plain", "origin", "terminating", "context_ignored", "time_scale"])
def test_single_pass_matches_per_prefix(model_type, case):
    kw, eval_kw, data = {}, {}, _sequences()
    if case == "origin":
        kw["token_roles"] = TokenRoles(has_origin=True)
    elif case == "terminating":
        kw["terminating"] = True
        data = _sequences(seed=1, terminating=True)
    elif case == "context_ignored":
        kw["token_roles"] = TokenRoles(context_types=(0,))
        eval_kw["roles"] = TokenRoles(context_types=(0,), ignored_types=(2,))
    elif case == "time_scale":  # data-driven scale: queries must not round past their own event
        kw["dataset_stats"] = t.DatasetStats.from_sequences(data, D=D)
    torch.manual_seed(0)
    model = t.create_model(model_type, D=D, seed=0, **kw)
    if case == "time_scale":
        assert abs(float(model.time_scale) - 1.0) > 0.1
    a, b = _both(model, data, **eval_kw)
    for k in KEYS:
        assert b[k] == pytest.approx(a[k], abs=1e-6), k


def _edge_sequences(dtype, scale):
    """Ties, events at exactly t = 0 and T_obs past the last event."""
    raw = [
        ([0.0, 0.0, 0.4, 0.4, 1.1, 1.7], [0, 2, 1, 0, 2, 0], 2.3),
        ([0.0, 0.9, 0.9, 0.9], [1, 2, 0, 1], 1.6),
        ([0.3, 1.0], [2, 1], 1.9),
        ([0.0], [1], 0.8),
    ]
    return [MVEventData(torch.tensor(tt, dtype=dtype) * scale, torch.tensor(mm), T_obs=o * scale)
            for tt, mm, o in raw]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("has_origin", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [1.0, 2.9])
def test_single_pass_matches_per_prefix_on_ties_and_t0(model_type, has_origin, dtype, scale):
    data = _edge_sequences(dtype, scale)
    stats = t.DatasetStats.from_sequences(data, D=D) if scale != 1.0 else None
    torch.manual_seed(0)
    model = t.create_model(model_type, D=D, seed=0, dataset_stats=stats,
                           token_roles=TokenRoles(has_origin=has_origin))
    a, b = _both(model, data)
    classical = model_type in ("poisson", "spline_poisson", "const_exp_hawkes", "spline_spline_hawkes",
                               "inhibitive_const_exp_hawkes")
    tol = 1e-9 if classical and dtype == torch.float64 else 1e-6  # neural weights are float32
    for k in KEYS:
        assert b[k] == pytest.approx(a[k], abs=tol), k


def test_auto_uses_single_pass_without_marginals(monkeypatch):
    import torchpp.evaluation.next_event as ev

    calls = []
    real = ev._single_pass_metrics
    monkeypatch.setattr(ev, "_single_pass_metrics", lambda *a, **k: calls.append(1) or real(*a, **k))
    model = t.create_model("neural_spline", D=D, seed=0)
    evaluate_tpp(model, _sequences(), compute_marginals=False)
    assert calls == [1]
    evaluate_tpp(model, _sequences(n=2), compute_marginals=True)  # grid metrics -> per prefix
    assert calls == [1]
    hawkes = t.create_model("const_exp_hawkes", D=D, seed=0)  # per-interval closed form -> single pass
    evaluate_tpp(hawkes, _sequences(), compute_marginals=False)
    assert calls == [1, 1]
    inhibitive = t.create_model("inhibitive_const_exp_hawkes", D=D, seed=0)  # global quadrature -> per prefix
    evaluate_tpp(inhibitive, _sequences(n=2), compute_marginals=False)
    assert calls == [1, 1]


def test_single_pass_rejects_grid_metrics_and_density_models():
    model = t.create_model("const_exp_hawkes", D=D, seed=0)
    with pytest.raises(ValueError):
        evaluate_tpp(model, _sequences(n=2), compute_marginals=True, method="single_pass")
    density = t.create_model("intensity_free", D=D, seed=0)
    with pytest.raises(ValueError):
        evaluate_tpp(density, _sequences(n=2), compute_marginals=False, method="single_pass")


def test_single_pass_honours_eval_batch_size_and_verbose(monkeypatch, capsys):
    import torchpp.evaluation.single_pass as sp

    sizes = []
    real = sp.single_pass_batch

    def spy(model, batch, *a, **k):
        sizes.append(int(batch.time_points.shape[0]))
        return real(model, batch, *a, **k)

    monkeypatch.setattr(sp, "single_pass_batch", spy)
    model = t.create_model("const_exp_hawkes", D=D, seed=0)
    data = [MVEventData(torch.arange(1, 11, dtype=torch.float32), torch.zeros(10, dtype=torch.long), T_obs=11.0) for _ in range(6)]
    ref = evaluate_tpp(model, data, compute_marginals=False)
    assert sizes == [6]
    sizes.clear()
    capsys.readouterr()
    got = evaluate_tpp(model, data, compute_marginals=False, eval_batch_size=2, verbose=True)
    assert sizes == [2, 2, 2]
    assert "Evaluating" in capsys.readouterr().err
    assert got["joint_ll"] == pytest.approx(ref["joint_ll"], abs=1e-6)
    evaluate_tpp(model, data, compute_marginals=False)
    assert "Evaluating" not in capsys.readouterr().err


def test_single_pass_batches_sequences_up_to_eval_batch_size_and_the_event_cap(monkeypatch):
    import torchpp.evaluation.single_pass as sp

    sizes = []
    real = sp.single_pass_batch

    def spy(model, batch, *a, **k):
        sizes.append(int(batch.time_points.shape[0]))
        return real(model, batch, *a, **k)

    monkeypatch.setattr(sp, "single_pass_batch", spy)
    model = t.create_model("const_exp_hawkes", D=D, seed=0)
    short = [MVEventData(torch.arange(1, 6, dtype=torch.float32), torch.zeros(5, dtype=torch.long), T_obs=6.0)
             for _ in range(8)]
    evaluate_tpp(model, short, compute_marginals=False, eval_batch_size=512)
    assert sizes == [8]
    sizes.clear()
    long = [MVEventData(torch.arange(1, 4001, dtype=torch.float32), torch.zeros(4000, dtype=torch.long), T_obs=4001.0)
            for _ in range(5)]
    evaluate_tpp(model, long, compute_marginals=False, eval_batch_size=512)
    assert sizes == [2, 2, 1]

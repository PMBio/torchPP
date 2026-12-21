"""RMTPP: closed-form cumulative intensity, evaluation paths, checkpoints, training."""

from pathlib import Path

import pytest
import torch

import torchpp as tpp
from helpers import encoder_model
from torchpp.modules.nn.encoder import GRUEncoder
from torchpp.training import default_fit_config


def _model(time_scale=1.0, D=3, seed=0, terminating=False):
    enc = GRUEncoder(num_event_types=D, n_embd=8, num_layers=1)
    return encoder_model(enc, "rmtpp", time_scale=time_scale, terminating=terminating, seed=seed).double()


def _seqs(D=3, n=6, seed=1, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        L = int(torch.randint(2, 9, (1,), generator=g))
        t = torch.rand(L, generator=g, dtype=torch.float64).mul(3.0).cumsum(0).to(dtype)
        out.append(tpp.MVEventData(t, torch.randint(0, D, (L,), generator=g), T_obs=float(t[-1]) + 0.5))
    return out


@pytest.mark.parametrize("time_scale", [1.0, 2.5])
def test_closed_form_matches_quadrature(time_scale):
    torch.manual_seed(0)
    model = _model(time_scale)
    with torch.no_grad():
        for w in (-0.3, 0.4):  # both slope signs
            model.head.w.fill_(w)
            seq = _seqs(n=1)[0]
            lo, hi = float(seq.time_points[1]), float(seq.T_obs)
            ci = model.cumulative_intensity(torch.tensor([hi], dtype=torch.float64), seq,
                                            T_low=torch.tensor([lo], dtype=torch.float64))
            grid = torch.linspace(lo, hi, 4001, dtype=torch.float64)
            lam = torch.cat([model.intensity(g.view(1), seq) for g in grid[1:]])
            # midpoint-free check: trapezoid over a fine grid, lambda right-continuous between events
            lam_lo = torch.cat([model.intensity(g.view(1), seq) for g in grid[:-1] + 1e-12])
            quad = ((lam + lam_lo) / 2).sum(0) * (hi - lo) / 4000
            assert torch.allclose(ci.squeeze(0), quad, rtol=2e-4, atol=1e-6)


@pytest.mark.parametrize("time_scale", [1.0, 2.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_single_pass_equals_per_prefix(time_scale, dtype):
    torch.manual_seed(0)
    model = _model(time_scale)
    seqs = _seqs(dtype=dtype)
    a = tpp.evaluate_tpp(model, seqs, compute_marginals=False, method="single_pass")
    b = tpp.evaluate_tpp(model, seqs, compute_marginals=False, method="per_prefix")
    for key in ("joint_ll", "marginal_time_ll", "cond_type_ll", "cond_top1_accuracy"):
        assert a[key] == pytest.approx(b[key], abs=1e-6), key


def test_auto_uses_single_pass():
    from torchpp.evaluation.single_pass import supports_single_pass

    assert supports_single_pass(_model())


def test_checkpoint_round_trip(tmp_path: Path):
    model = tpp.create_model("rmtpp", 3, seed=0, arch={"encoder": {"n_embd": 8}})
    seqs = _seqs(dtype=torch.float32)
    path = tmp_path / "rmtpp.pth"
    tpp.save_model(path, model)
    loaded = tpp.load_model(path)
    with torch.no_grad():
        for s in seqs:
            assert torch.equal(model.likelihood(s), loaded.likelihood(s))
    assert loaded.head.w.item() == model.head.w.item()


def test_terminating_likelihood_finite():
    model = _model(terminating=True)
    seq = tpp.MVEventData(torch.tensor([0.3, 1.1, 2.0], dtype=torch.float64), torch.tensor([0, 2, 1]))
    with torch.no_grad():
        assert torch.isfinite(model.likelihood(seq)).all()


def test_short_fit_improves_likelihood():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(3)
    train = []
    for _ in range(40):  # self-exciting toy data: bursts of type 0 followed by type 1
        t = torch.rand(12, generator=g, dtype=torch.float64).mul(0.4).cumsum(0)
        train.append(tpp.MVEventData(t, (torch.arange(12) % 2)))
    model = tpp.create_model("rmtpp", 2, seed=0, arch={"encoder": {"n_embd": 8}})
    before = tpp.evaluate_tpp(model, train, compute_marginals=False)["ll_per_event"]
    result = tpp.fit(model, train, None, default_fit_config(num_steps=60, learning_rate=0.05, batch_size=16))
    after = tpp.evaluate_tpp(result.model, train, compute_marginals=False)["ll_per_event"]
    assert after > before + 0.1


def test_short_fit_on_taxi_improves_likelihood():
    from torchpp.data.registry import get_data_root, load_split

    root = get_data_root()
    if not (root / "benchmarks" / "taxi" / "train.pt").exists():
        pytest.skip("Taxi benchmark data not downloaded")
    cfg = {"dataset_name": "taxi", "limit_train_size": 100, "limit_test_size": 50}
    train = list(load_split("benchmark", cfg, root, "train"))
    test = list(load_split("benchmark", cfg, root, "test"))
    stats = tpp.DatasetStats.from_sequences(train, D=10)
    model = tpp.create_model("rmtpp", 10, seed=0, dataset_stats=stats, arch={"encoder": {"n_embd": 16}})
    before = tpp.evaluate_tpp(model, test, compute_marginals=False)["ll_per_event"]
    result = tpp.fit(model, train, None, default_fit_config(num_steps=80, learning_rate=0.01, batch_size=32))
    after = tpp.evaluate_tpp(result.model, test, compute_marginals=False)["ll_per_event"]
    assert after > before + 0.1

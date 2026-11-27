"""``sample(t_max=...)``: stop when the next event would exceed the time limit."""

import numpy as np
import pytest
import torch

import torchpp as t
from torchpp.modules.intensity import ConstantBaselineParams, ExpKernelParams
from torchpp.tpp import PoissonProcess, SamplingConfig
from torchpp.tpp.baseline import PoissonProcessParams
from torchpp.tpp.hawkes import ConstBaselineExpKernelHawkesProcess

pytestmark = pytest.mark.unit

MODES = ["inversion", "thinning"]


def _poisson(mu, scale=1.0):
    m = PoissonProcess(params=PoissonProcessParams(mu=torch.tensor(mu, dtype=torch.float64)), time_scale=scale)
    return m.eval()


def _hawkes(mu=0.5, alpha=0.5, beta=2.0):
    p = dict(
        baseline_params=ConstantBaselineParams(mu=torch.tensor([mu], dtype=torch.float64)),
        kernel_params=ExpKernelParams(
            alpha=torch.tensor([[alpha]], dtype=torch.float64), beta=torch.tensor([[beta]], dtype=torch.float64)
        ),
    )
    return ConstBaselineExpKernelHawkesProcess(1, **p).eval()


def _hist(n=3, scale=1.0):
    return t.MVEventData(torch.arange(1, n + 1, dtype=torch.float64) * scale, torch.zeros(n, dtype=torch.long))


def _intensity_free(scale):
    seqs = [_hist(6, scale) for _ in range(8)]
    stats = t.DatasetStats.from_sequences(seqs, 2, terminating=False)
    arch = {"encoder": {"type": "gru", "n_layers": 1, "n_embd": 8}, "head": {"num_mix_components": 4}}
    return t.create_model("intensity_free", 2, arch=arch, terminating=False, seed=0, dataset_stats=stats).eval()


def _cases():
    yield "poisson-inv", _poisson([0.7, 0.3]), SamplingConfig(mode="inversion")
    yield "poisson-thin", _poisson([0.7, 0.3]), SamplingConfig(mode="thinning")
    yield "poisson-scaled", _poisson([0.7, 0.3], scale=0.25), SamplingConfig(mode="inversion")
    yield "hawkes-inv", _hawkes(), SamplingConfig(mode="inversion")
    yield "hawkes-thin", _hawkes(), SamplingConfig(mode="thinning")
    yield "density", _intensity_free(1.0), None
    yield "density-scaled", _intensity_free(5.0), None


CASES = list(_cases())
IDS = [c[0] for c in CASES]


def _T(times):
    return torch.tensor([float(x) for x in times], dtype=torch.float64)


def _kw(cfg):
    return {} if cfg is None else {"sampling_config": cfg}


@pytest.mark.parametrize("name,model,cfg", CASES, ids=IDS)
def test_t_max_equals_unlimited_draw_cut_at_t_max(name, model, cfg):
    scale = float(model.time_scale)
    hist = _hist(3, scale if name.startswith("density") else 1.0)
    t0 = float(hist.time_points[-1])
    for seed in range(4):
        long = model.sample(hist, num_steps=60, rng=seed, **_kw(cfg))
        tt = _T(long.times).numpy()
        t_max = t0 + (tt[10] - t0) + 0.3 * (tt[11] - tt[10])  # strictly between events 10 and 11
        cut = model.sample(hist, num_steps=60, rng=seed, t_max=float(t_max), **_kw(cfg))
        keep = int((tt <= t_max).sum())
        assert keep == 11
        assert len(cut.times) == keep
        assert torch.equal(_T(cut.times), _T(long.times[:keep]))
        assert torch.equal(cut.sequence.event_types, long.sequence.event_types[: len(hist.event_types) + keep])
        assert len(cut.mark_probs) == keep


@pytest.mark.parametrize("name,model,cfg", CASES, ids=IDS)
def test_t_max_none_is_unchanged(name, model, cfg):
    hist = _hist(3, float(model.time_scale) if name.startswith("density") else 1.0)
    a = model.sample(hist, num_steps=7, rng=5, **_kw(cfg))
    b = model.sample(hist, num_steps=7, rng=5, t_max=None, **_kw(cfg))
    assert torch.equal(_T(a.times), _T(b.times))
    assert torch.equal(a.sequence.event_types, b.sequence.event_types)


@pytest.mark.parametrize("name,model,cfg", CASES, ids=IDS)
def test_events_never_after_t_max_and_num_steps_caps(name, model, cfg):
    hist = _hist(2, float(model.time_scale) if name.startswith("density") else 1.0)
    t0 = float(hist.time_points[-1])
    out = model.sample(hist, num_steps=3, rng=1, t_max=t0 + 1e6, **_kw(cfg))
    assert len(out.times) <= 3
    for seed in range(5):
        out = model.sample(hist, num_steps=500, rng=seed, t_max=t0 + 2.0, **_kw(cfg))
        assert all(float(x) <= t0 + 2.0 for x in out.times)
    none = model.sample(hist, num_steps=5, rng=0, t_max=t0, **_kw(cfg))
    assert len(none.times) == 0


@pytest.mark.parametrize("mode", MODES)
def test_poisson_window_count_matches_rate_times_horizon(mode):
    mu, h = [0.7, 0.3], 6.0
    model = _poisson(mu, scale=0.5)
    hist = _hist(2)
    t0 = float(hist.time_points[-1])
    cfg = SamplingConfig(mode=mode)
    n = 400
    counts = np.array(
        [len(model.sample(hist, num_steps=500, rng=s, t_max=t0 + h, sampling_config=cfg).times) for s in range(n)]
    )
    expect = sum(mu) * h / float(model.time_scale)  # native rate = internal rate / time_scale
    assert abs(counts.mean() - expect) < 4 * np.sqrt(expect / n)
    assert abs(counts.var(ddof=1) - expect) < 5 * np.sqrt(2.0 / (n - 1)) * expect  # Poisson dispersion


def test_inversion_clamped_draw_never_exceeds_t_max(monkeypatch):
    """A draw before the origin is clamped into the jitter window; the horizon still bounds it."""
    model = _hawkes()
    hist = _hist(3)
    t0 = float(hist.time_points[-1])
    monkeypatch.setattr(model, "_inverse_CDF", lambda u, batched: torch.zeros_like(u))
    cfg = SamplingConfig(mode="inversion")
    for seed in range(20):
        out = model.sample(hist, num_steps=20, rng=seed, t_max=t0 + 0.01, sampling_config=cfg)
        assert all(float(x) <= t0 + 0.01 for x in out.times)

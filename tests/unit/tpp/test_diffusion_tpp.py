"""Diffusion TPP (torchpp/tpp/diffusion_tpp.py): loss terms and reverse process against hand computations, a
fixed-seed regression against a standalone implementation of the HoTPP diffusion forecaster, shapes, the fixed-count interface and training."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from torchpp.evaluation.forecast import forecast_samples
from torchpp.evaluation.protocols import fixed_count as fcm
from torchpp.tpp import fixed_count_forecast_samples
from torchpp.tpp.diffusion_tpp import DiffusionTPP
from torchpp.training.trainer import default_fit_config, fit
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

pytestmark = pytest.mark.unit


def _periodic(n, D=4, gap=1.0):
    t = torch.tensor([gap * (i + 1) for i in range(n)], dtype=torch.float64)
    return MVEventData(t, torch.tensor([i % D for i in range(n)]))


def _model(D=2, **kw):
    kw = {"n_forecast": 2, "hidden_size": 3, "generation_steps": 3, "alpha": 0.5, "categorical_noise": 0.0, "seed": 0, **kw}
    return DiffusionTPP(num_event_types=D, **kw)


def test_schedule():
    m = _model()
    assert m.alpha.tolist() == [1.0, 0.5, 0.5, 0.5]
    assert m.alpha_prods.tolist() == [1.0, 0.5, 0.25, 0.125]


def test_window_losses_by_hand():
    m = _model(iet_scale=0.5)
    V, K, dim = 2, 2, m.dim
    cond = torch.zeros(V, 3)
    gaps = torch.tensor([[0.0, 1.0, 3.0], [0.0, 2.0, 0.5]])  # standardised: native gaps / iet_scale
    y = torch.tensor([[1, 0, 1], [0, 1, 1]])
    steps = torch.tensor([2, 1])
    noise, R = torch.randn(V, K, dim), torch.randn(V, K, dim)
    seen = {}

    def denoiser(x, c, s):
        seen["x"] = x
        return R

    m._denoise = denoiser
    terms = m._window_losses(cond, gaps, y, steps=steps, noise=noise)
    w = m.emb.weight.detach()
    x0 = torch.zeros(V, K, dim)
    for v in range(V):
        for j in range(K):
            x0[v, j, 0] = math.log1p(gaps[v, 1 + j].item())
            x0[v, j, 1:] = w[y[v, 1 + j]]
    ab = torch.tensor([0.25, 0.5])[:, None, None]  # abar at steps 2 and 1
    assert torch.allclose(seen["x"], ab.sqrt() * x0 + (1 - ab).sqrt() * noise, atol=1e-6)
    assert torch.allclose(terms["diffusion"], (R - x0).square().mean((-1, -2)), atol=1e-6)
    dec = R @ m.decoder.weight.detach().T + m.decoder.bias.detach()
    assert torch.allclose(terms["decoder_timestamps"], (dec[..., 0] - gaps[:, 1:]).abs().mean(-1), atol=1e-6)
    ce = F.cross_entropy(dec[..., 1:].reshape(-1, 2), y[:, 1:].reshape(-1), reduction="none").reshape(V, K).mean(-1)
    assert torch.allclose(terms["decoder_labels"], ce, atol=1e-6)
    assert torch.allclose(terms["embedder_regularizer"], 0.125 * x0.square().mean((-1, -2)), atol=1e-6)


def test_clean_target_is_detached_above_the_detach_step():
    m = _model()
    R = torch.randn(2, 2, m.dim)
    m._denoise = lambda x, c, s: R
    gaps, y = torch.tensor([[0.0, 1.0, 2.0]] * 2), torch.tensor([[0, 1, 1]] * 2)
    for steps, expect in ((torch.tensor([2, 3]), False), (torch.tensor([1, 3]), True)):
        m.zero_grad()
        m._window_losses(torch.zeros(2, 3), gaps, y, steps=steps, noise=torch.zeros(2, 2, m.dim))["diffusion"].sum().backward()
        assert (m.emb.weight.grad is not None and bool(m.emb.weight.grad.abs().sum() > 0)) is expect


def test_gradient_weights_scale_each_term():
    gaps, y = torch.tensor([[0.0, 1.0, 2.0]] * 2), torch.tensor([[0, 1, 1]] * 2)
    steps, noise = torch.tensor([2, 3]), torch.randn(2, 2, 4)
    grads = []
    for w in (1.0, 3.0):
        m = _model(decoder_loss_weight=w, diffusion_loss_weight=0.0, embedder_regularizer=0.0)
        terms = m._window_losses(torch.zeros(2, 3), gaps, y, steps=steps, noise=noise)
        sum(terms.values()).sum().backward()
        grads.append(m.decoder.weight.grad.clone())
    assert torch.allclose(grads[1], 3 * grads[0], atol=1e-6)


def test_reverse_with_perfect_denoiser_recovers_the_clean_embedding():
    m = _model()
    x0 = torch.randn(4, 2, m.dim)
    m._denoise = lambda x, c, s: x0
    for mode in ("sample", "mode"):
        m.prediction = mode
        x = torch.randn(4, 2, m.dim)
        for step in range(m.generation_steps, 0, -1):
            x = m._reverse_step(x, torch.zeros(4, 3), step)
        assert torch.allclose(x, x0, atol=1e-6)
    m.prediction = "mode"  # posterior mean of step 3 -> 2, by hand
    xs = torch.randn(4, 2, m.dim)
    ab3, ab2, a3 = 0.125, 0.25, 0.5
    expected = math.sqrt(ab3) * (1 - ab2) / (1 - ab3) * xs + math.sqrt(ab2) * (1 - a3) / (1 - ab3) * x0
    assert torch.allclose(m._reverse_step(xs, torch.zeros(4, 3), 3), expected, atol=1e-6)


def test_clamp_snaps_to_type_embeddings():
    m = _model(clamp_from_step=1)
    x = torch.randn(1, 2, m.dim)
    c = m._clamp(x)
    assert torch.equal(c[..., :1], x[..., :1])
    for j in range(2):
        d = torch.cdist(x[0, j, None, 1:], m.emb.weight.detach())
        assert torch.allclose(c[0, j, 1:], m.emb.weight[d.argmin()].detach())


def test_matches_a_standalone_hotpp_forecaster_at_a_fixed_seed():
    """Values of a standalone implementation of the HoTPP diffusion forecaster (same weights from seed 0, same inputs).

    The window losses and the deterministic reverse process are the same computation as that implementation's
    window losses and reverse step; the constants were produced by running it once.
    """
    m = DiffusionTPP(num_event_types=3, n_forecast=2, hidden_size=4, generation_steps=3, alpha=0.5,
                     categorical_noise=0.0, iet_scale=0.5, seed=0)
    times = torch.tensor([[0.3, 0.9, 1.4, 2.6, 3.0, 4.1]], dtype=torch.float64)
    types = torch.tensor([[0, 2, 1, 1, 0, 2]])
    gaps = m._gaps(times)
    h = m._encode(gaps, types)
    assert h[0, -1].tolist() == pytest.approx([0.5586705207824707, 0.700385570526123, 0.6747692823410034, -0.8129146695137024], abs=1e-6)
    idx = [1, 2]
    g = torch.stack([gaps[0, i:i + 3] for i in idx])
    y = torch.stack([types[0, i:i + 3] for i in idx])
    noise = torch.randn(2, 2, m.dim, generator=torch.Generator().manual_seed(7))
    terms = m._window_losses(h[0, idx], g, y, steps=torch.tensor([2, 1]), noise=noise)
    expected = {"diffusion": 1.4361598491668701, "decoder_timestamps": 1.398292899131775,
                "decoder_labels": 1.0692574977874756, "embedder_regularizer": 0.1458994448184967}
    for k, v in expected.items():
        assert terms[k].mean().item() == pytest.approx(v, abs=1e-6), k
    # whole-batch loss: the standalone implementation gives 4.139289855957031 (seed 11, 4 windows); the per-sequence
    # loss is the sum of its windows, so it is 4 times that
    m.train()
    torch.manual_seed(11)
    loss = m.loss(BatchedMVEventData(mv_events=[MVEventData(times[0], types[0])]))
    assert loss.item() / 4 == pytest.approx(4.139289855957031, abs=1e-5)
    m.prediction = "mode"
    x = torch.zeros(1, 2, m.dim)
    for step in range(3, 0, -1):
        x = m._reverse_step(x, h[:, -1], step)
    dec = m.decoder(x)[0]
    assert dec[0].tolist() == pytest.approx([0.048073381185531616, 0.23752646148204803, 0.5862201452255249, 0.5544326305389404], abs=1e-6)
    assert dec[1].tolist() == pytest.approx([0.03637465834617615, 0.30130240321159363, 0.5148321390151978, 0.4502379894256592], abs=1e-6)


def test_loss_is_a_sum_over_windows_per_sequence():
    m = DiffusionTPP(num_event_types=3, n_forecast=2, hidden_size=4, generation_steps=3, seed=0)
    seqs = [_periodic(6, 3), _periodic(2, 3), _periodic(5, 3)]  # 4, 0 and 3 windows
    ts = BatchedMVEventData(mv_events=seqs)
    seen = {}
    original = m._window_losses

    def spy(cond, gaps, y, steps=None, noise=None):
        seen["V"] = cond.shape[0]
        seen["terms"] = original(cond, gaps, y, steps, noise)
        return seen["terms"]

    m._window_losses = spy
    loss = m.loss(ts)
    assert seen["V"] == 7 and loss.shape == (3,) and loss[1] == 0 and bool((loss[[0, 2]] > 0).all())
    per_window = sum(seen["terms"].values()).detach()  # windows ordered by sequence, then position
    assert loss[0].item() == pytest.approx(per_window[:4].sum().item(), rel=1e-5)
    assert loss[2].item() == pytest.approx(per_window[4:].sum().item(), rel=1e-5)
    loss.sum().backward()
    assert m.step_emb.weight.grad is not None and m.decoder.weight.grad is not None
    assert m.loss(BatchedMVEventData(mv_events=[_periodic(2, 3)])).tolist() == [0.0]


def test_loss_is_finite_and_invariant_to_a_large_time_shift():
    base = _periodic(8, 3)
    big = MVEventData(base.time_points.double() + 1.0e8, base.event_types)
    m = DiffusionTPP(num_event_types=3, n_forecast=3, hidden_size=4, generation_steps=3, seed=0)
    torch.manual_seed(1)
    a = m.loss(BatchedMVEventData(mv_events=[base])).item()
    torch.manual_seed(1)
    assert m.loss(BatchedMVEventData(mv_events=[big])).item() == pytest.approx(a, rel=1e-5)
    f0 = m.forecast_n([base], seed=3)[0]
    f1 = m.forecast_n([big], seed=3)[0]
    np.testing.assert_allclose((f1 - 1.0e8).numpy(), f0.numpy(), atol=1e-4)


def test_forecast_shapes_determinism_and_types():
    m = DiffusionTPP(num_event_types=3, n_forecast=4, hidden_size=4, generation_steps=3, seed=0)
    hist = [_periodic(5, 3), _periodic(7, 3)]
    t, y = m.forecast_n(hist, num_samples=5, seed=1)
    assert t.shape == (2, 5, 4) and y.shape == (2, 5, 4) and y.dtype == torch.long
    assert bool((torch.diff(t, dim=-1) >= 0).all()) and bool((t[0] >= 5.0).all()) and bool((t[1] >= 7.0).all())
    assert int(y.max()) < 3
    t2, y2 = m.forecast_n(hist, num_samples=5, seed=1)
    assert torch.equal(t, t2) and torch.equal(y, y2)
    assert not torch.equal(t, m.forecast_n(hist, num_samples=5, seed=2)[0])
    with pytest.raises(ValueError, match="n_forecast"):
        m.forecast_n(hist, n=3)
    m.prediction = "mode"
    a, b = m.forecast_n(hist, seed=1)[0], m.forecast_n(hist, seed=9)[0]
    assert torch.equal(a, b)


def test_forecasting_does_not_change_the_training_mode_or_the_global_rng():
    m = DiffusionTPP(num_event_types=3, n_forecast=2, hidden_size=4, generation_steps=3, seed=0)
    m.train()
    state = torch.get_rng_state()
    m.forecast_n([_periodic(5, 3)], seed=0)
    assert m.training and torch.equal(state, torch.get_rng_state())


def test_sample_and_forecast_samples_use_the_generative_interface():
    m = DiffusionTPP(num_event_types=4, n_forecast=3, hidden_size=4, generation_steps=2, seed=0).eval()
    out = m.sample(_periodic(6), rng=0)
    assert len(out.sequence.time_points) == 6 + 3 and out.sequence.event_types.max() < 4
    assert len(out.mark_probs) == 3 and out.mark_probs[0].shape == (4,)
    recs = fixed_count_forecast_samples(m, [_periodic(14)], horizon=3.5, num_samples=2, seed=0, cut="event")
    assert recs
    with pytest.raises(TypeError, match="max_events"):
        fixed_count_forecast_samples(m, [_periodic(14)], horizon=3.5, max_events=2)
    res = fcm.fixed_count_scores(m, [_periodic(14)], n=3, num_samples=2)
    assert np.isfinite(res["rmse_x"]) and res["num_sequences"] == 1.0


def test_constructor_validation():
    for kw, match in (({"alpha": 0.0}, "alpha"), ({"alpha": 1.0}, "alpha"), ({"alpha": 1 - 1e-8}, "alpha"),
                      ({"alpha": 1e-50}, "alpha"), ({"generation_steps": 0}, "generation_steps"),
                      ({"prediction": "x"}, "prediction"), ({"n_forecast": 0}, "n_forecast"),
                      ({"iet_scale": 0.0}, "iet_scale"), ({"terminating": True}, "terminating")):
        with pytest.raises(ValueError, match=match):
            DiffusionTPP(num_event_types=2, **kw)


def test_no_likelihood():
    m = _model()
    with pytest.raises(NotImplementedError, match="generative"):
        m.likelihood(BatchedMVEventData(mv_events=[_periodic(5, 2)]))


def test_fit_through_the_trainer_lowers_the_loss_on_a_periodic_process():
    torch.manual_seed(0)
    m = DiffusionTPP(num_event_types=4, n_forecast=4, hidden_size=16, generation_steps=5, prediction="mode",
                     iet_scale=1.0, seed=0)
    seqs = [_periodic(40) for _ in range(6)]
    cfg = default_fit_config()
    cfg.training.num_steps, cfg.training.learning_rate, cfg.training.eval_freq = 120, 1e-2, 40
    cfg.batching.batch_size = 6
    events = sum(len(s.time_points) for s in seqs)
    with torch.no_grad():
        before = float(m.loss(BatchedMVEventData(mv_events=seqs)).sum() / events)
    fit(m, seqs, seqs, cfg, seed=0)
    with torch.no_grad():
        after = float(m.loss(BatchedMVEventData(mv_events=seqs)).sum() / events)
    assert after < 0.7 * before
    t, y = m.forecast_n([MVEventData(seqs[0].time_points[:10], seqs[0].event_types[:10])], seed=0)
    assert t.shape == (1, 1, 4)

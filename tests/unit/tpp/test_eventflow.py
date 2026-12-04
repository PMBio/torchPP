import os

import pytest
import torch

from torchpp.tpp.eventflow import EventFlow
from torchpp.training.dataset_registry import get_data_root
from torchpp.utils.event_data import BatchedMVEventData, MVEventData

T, H, N_MAX = 24.0, 4.0, 60
# Optional checkout of github.com/GavinKerrigan/eventflow for the network-equivalence test.
REF_DIR = os.environ.get("EVENTFLOW_REF", "")


def _batch(lens=(40, 25, 60, 1), seed=0):
    g = torch.Generator().manual_seed(seed)
    times = [torch.sort(torch.rand(n, generator=g) * T).values for n in lens]
    return BatchedMVEventData(time_points=times, event_types=[torch.zeros(n, dtype=torch.long) for n in lens])


def _model(horizon=H, **kw):
    torch.manual_seed(0)
    kw = {"d_model": 32, "d_ff": 64, "n_heads": 4, "n_layers": 2, **kw}
    return EventFlow(t_max=T, horizon=horizon, n_max=N_MAX, **kw)


def _grads(model, prefix):
    return [p.grad for n, p in model.named_parameters() if n.startswith(prefix)]


@pytest.mark.parametrize("horizon", [H, None])
def test_loss_shape_finite_and_gradients(horizon):
    model = _model(horizon)
    loss = model.loss(_batch())
    assert loss.shape == (4,) and torch.isfinite(loss).all()
    loss.sum().backward()
    prefixes = ("flow_net", "count_net") if horizon else ("flow_net",)
    for prefix in prefixes:
        grads = _grads(model, prefix)
        assert any(g is not None and g.abs().sum() > 0 for g in grads), prefix
        assert all(g is None or torch.isfinite(g).all() for g in grads), prefix


@pytest.mark.parametrize("target,trained,frozen", [("flow", "flow_net", "count_net"), ("count", "count_net", "flow_net")])
def test_train_target_selects_network(target, trained, frozen):
    model = _model(train_target=target)
    model.loss(_batch()).sum().backward()
    assert any(g is not None and g.abs().sum() > 0 for g in _grads(model, trained))
    assert all(g is None or g.abs().sum() == 0 for g in _grads(model, frozen))


def test_loss_handles_empty_windows_and_histories():
    model = _model()
    ts = BatchedMVEventData(time_points=[torch.tensor([0.5]), torch.tensor([23.9])],
                            event_types=[torch.zeros(1, dtype=torch.long)] * 2)
    loss = model.loss(ts)
    assert torch.isfinite(loss).all()
    loss.sum().backward()


def test_count_model_is_a_distribution():
    model = _model().eval()
    ts = _batch()
    logp = model.count_log_probs(ts.time_points, ts.event_mask, torch.tensor([5.0, 10.0, 15.0, 19.0]))
    assert logp.shape == (4, N_MAX + 1)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(4), atol=1e-5)


def test_count_loss_is_zero_mass_penalty_at_target():
    model = _model(alpha=5.0)
    logits = torch.full((1, N_MAX + 1), -50.0)
    logits[0, 7] = 50.0
    assert model.count_loss(logits, torch.tensor([7])).item() < 1e-3
    assert model.count_loss(logits, torch.tensor([30])).item() > model.count_loss(logits, torch.tensor([8])).item()


@pytest.mark.parametrize("decode", ["argmax_plus_one", "argmax", "sample"])
def test_forecast_shapes_sorted_and_counts(decode):
    model = _model(count_decode=decode).eval()
    ts = _batch()
    T0 = torch.tensor([5.0, 10.0, 15.0, 19.0])
    logp = model.count_log_probs(ts.time_points, ts.event_mask, T0)
    t, m = model.forecast(ts.time_points, ts.event_mask, T0, num_steps=3, rng=torch.Generator().manual_seed(0))
    n = m.sum(-1)
    assert t.shape == m.shape and (n >= 0).all() and (n <= N_MAX + 1).all()
    if decode != "sample":
        assert torch.equal(n, logp.argmax(-1) + (1 if decode == "argmax_plus_one" else 0))
    big = t.masked_fill(~m, float("inf"))
    assert (big[:, 1:] >= big[:, :-1]).all() or m[:, 1:].logical_not().all()
    assert (t[~m] == 0).all()


def test_forecast_with_given_counts():
    model = _model().eval()
    ts = _batch()
    n = torch.tensor([3, 0, 5, 1])
    t, m = model.forecast(ts.time_points, ts.event_mask, torch.full((4,), 8.0), n=n, num_steps=2)
    assert torch.equal(m.sum(-1), n) and m.shape[1] == 5


def test_sample_api_forecast_and_unconditional():
    model = _model().eval()
    hist = MVEventData(torch.tensor([1.0, 2.0, 7.0]), torch.zeros(3, dtype=torch.long))
    events, times, dists = model.sample(hist, rng=0, start=6.0)
    assert len(times) == len(dists) == len(events.time_points) - 2  # events after start are dropped
    assert all(0 < float(t) - 6.0 < H for t in times)
    capped = model.sample(hist, rng=0, start=6.0, num_steps=1)
    assert len(capped.times) == min(1, len(times))
    with pytest.raises(ValueError, match="beyond the window end"):
        model.sample(hist, start=6.0, t_max=6.0 + 2 * H)
    unc = _model(None).eval()
    with pytest.raises(RuntimeError):
        unc.sample()
    unc.set_count_distribution(torch.tensor([3, 3, 5]))
    events, times, _ = unc.sample(rng=0)
    assert len(times) <= 5  # the flow may leave [0, T]; those events are dropped
    assert all(0.0 <= float(t) <= unc.t_max for t in times)


def test_unconditional_counts_follow_training_histogram():
    model = _model(None)
    model.train()
    model.loss(_batch(lens=(4, 4, 9)))
    assert model.count_hist[4] == 2 and model.count_hist[9] == 1 and model.count_hist.sum() == 3
    model.eval()
    t, m = model.generate(64, num_steps=2, rng=torch.Generator().manual_seed(0))
    assert set(m.sum(-1).tolist()) <= {4, 9}
    big = t.masked_fill(~m, float("inf"))
    assert (big[:, 1:] >= big[:, :-1]).all()


def test_likelihood_raises_and_state_dict_roundtrip():
    model = _model()
    with pytest.raises(NotImplementedError):
        model.likelihood(_batch())
    other = _model()
    other.load_reference_state_dict({"model." + k: v for k, v in model.flow_net.state_dict().items()},
                                    {"model." + k: v for k, v in model.count_net.state_dict().items()})
    for a, b in zip(model.parameters(), other.parameters()):
        assert torch.equal(a, b)


def test_overfits_a_regular_grid():
    """Events every 0.5 on (0, 24): the forecast of (T0, T0 + 4) must hold 7-8 events inside the window."""
    torch.manual_seed(0)
    grid = torch.arange(1, 48) * 0.5
    ts = BatchedMVEventData(time_points=[grid] * 16, event_types=[torch.zeros(47, dtype=torch.long)] * 16)
    model = EventFlow(t_max=T, horizon=H, n_max=50, d_model=32, d_ff=64, n_heads=4, n_layers=2, dropout=0.0,
                      alpha=1000.0, count_decode="argmax")
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # tiny model: threading only adds contention
    try:
        for _ in range(800):
            opt.zero_grad()
            (model.loss(ts).sum() / ts.real_counts.sum()).backward()
            opt.step()
    finally:
        torch.set_num_threads(threads)
    model.eval()
    T0 = torch.linspace(4.1, 19.9, 16)
    t, m = model.forecast(ts.time_points, ts.event_mask, T0, num_steps=10)
    n = m.sum(-1)
    assert ((n >= 7) & (n <= 9)).float().mean() >= 0.8
    inside = (t > T0[:, None] - 0.5) & (t < T0[:, None] + H + 0.5)
    assert inside[m].float().mean() >= 0.9


@pytest.mark.skipif(not REF_DIR or not os.path.isdir(os.path.join(REF_DIR, "nn")), reason="set EVENTFLOW_REF to the reference code")
def test_matches_reference_networks():
    pytest.importorskip("einops")
    import sys

    sys.path.insert(0, REF_DIR)
    from nn.transformer import make_encoder_model, make_model

    torch.manual_seed(0)
    ref_flow, ref_cnt = make_model(N=2, d_model=32, d_ff=64, h=4, dropout=0.1, n_max=N_MAX, alpha=3.0)
    ref_unc = make_encoder_model(N=2, d_model=32, d_ff=64, h=4, dropout=0.1)
    model, unc = _model(alpha=3.0), _model(None)
    model.load_reference_state_dict({"model." + k: v for k, v in ref_flow.state_dict().items()},
                                    {"model." + k: v for k, v in ref_cnt.state_dict().items()})
    unc.load_reference_state_dict({"model." + k: v for k, v in ref_unc.state_dict().items()})
    for net in (ref_flow, ref_cnt, ref_unc, model, unc):
        net.eval()

    ts = _batch(lens=(12, 7, 3, 1))
    times, mask = ts.time_points * ts.event_mask, ts.event_mask
    L = times.shape[1]
    T0 = torch.tensor([5.0, 10.0, 12.0, 15.0])
    norm = model.normalize
    cond = (times <= T0[:, None]) & mask
    xc_ref = norm(times) * cond
    xc, cc, _, pc = model._split(times, mask, T0)
    W = pc.shape[1]
    pred_ref = torch.arange(L)[None] < pc.sum(-1, keepdim=True)
    xt, s = torch.randn(4, L) * pred_ref, torch.rand(4)
    with torch.no_grad():
        v_ref = ref_flow(xt, pred_ref, xc_ref, cond, s, norm(T0))
        v = model.flow_net(xt[:, :W], pc, norm(xc) * cc, cc, s, norm(T0))
        assert torch.allclose(v_ref[:, :W][pc], v[pc], atol=1e-5)
        lg_ref = ref_cnt.point_logits(xc_ref, cond, norm(T0))
        lg = model._count_logits(xc, cc, T0, L + 1)
        assert torch.allclose(lg_ref, lg, atol=1e-5)
        n = pc.sum(-1)
        assert torch.allclose(ref_cnt.loss(xc_ref, cond, norm(T0), n), model.count_loss(lg, n).mean(), atol=1e-5)
        xu = norm(times) * mask
        assert torch.allclose(ref_unc(xu, mask, s)[mask], unc.flow_net(xu, mask, s)[mask], atol=1e-5)


_TAXI = os.path.join(str(get_data_root()), "unmarked", "taxi")


@pytest.mark.skipif(not os.path.isfile(os.path.join(_TAXI, "metadata.pt")), reason="unmarked benchmark data not prepared")
def test_taxi_smoke():
    meta = torch.load(os.path.join(_TAXI, "metadata.pt"), weights_only=False)
    train = torch.load(os.path.join(_TAXI, "addthin", "train.pt"), weights_only=False)
    n_max = max(len(s.time_points) for s in train)
    torch.manual_seed(0)
    model = EventFlow(t_max=meta["t_max"], horizon=meta["forecast_horizon"], n_max=n_max,
                      d_model=32, d_ff=64, n_heads=4, n_layers=2)
    ts = BatchedMVEventData.from_sequences(train[:8])
    loss = model.loss(ts)
    assert loss.shape == (8,) and torch.isfinite(loss).all()
    model.eval()
    T0 = torch.full((8,), 10.0)
    t, m = model.forecast(ts.time_points, ts.event_mask, T0, num_steps=2)
    assert t.shape[0] == 8 and (m.sum(-1) <= n_max + 1).all()

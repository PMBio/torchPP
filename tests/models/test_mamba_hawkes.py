"""Mamba Hawkes Process and the local-attention THP: encoder causality at the model level, the THP intensity
read-out from the encoder state, the time-aware step size, single pass against per-prefix evaluation, checkpoints
and a short fit."""

import pytest
import torch

import torchpp as tpp
from torchpp.modules.nn.sequence_encoders import LocalAttentionEncoder, MambaEncoder
from torchpp.tpp.neural import LocalTHPProcess, MambaHawkesProcess
from torchpp.evaluation.next_event import evaluate_tpp
from torchpp.utils.event_data import BatchedMVEventData

pytestmark = pytest.mark.models

D = 3
F64 = torch.float64


def _batch(times, types):
    return BatchedMVEventData([torch.tensor(times, dtype=F64)], [torch.tensor(types)])


def _mamba(seed=0, **kw):
    torch.manual_seed(seed)
    return MambaHawkesProcess(MambaEncoder(D, n_embd=8, n_layers=2, d_state=4, **kw)).double().eval()


def _local(seed=0):
    torch.manual_seed(seed)
    return LocalTHPProcess(LocalAttentionEncoder(D, n_embd=8, n_layers=2, n_heads=2, window=2)).double().eval()


@pytest.mark.parametrize("make", [_mamba, _local])
@pytest.mark.parametrize("has_origin", [False, True])
def test_encoder_is_causal_and_origin_column(make, has_origin):
    model = make()
    enc = model.encoder
    if has_origin:
        enc = type(enc)(D, **{**({"n_embd": 8, "n_layers": 2} | ({"d_state": 4} if make is _mamba else {"n_heads": 2, "window": 2})), "has_origin": True}).double().eval()
    ts = _batch([0.3, 0.9, 1.4, 2.6, 3.1], [0, 2, 1, 0, 2])
    other = _batch([0.3, 0.9, 1.4, 2.0, 5.0], [0, 2, 1, 1, 0])
    a, b = enc(ts), enc(other)
    off = 1 if has_origin else 0
    assert a.shape == (1, 5 + off, 8)
    assert torch.equal(a[:, : 3 + off], b[:, : 3 + off])
    assert not torch.equal(a[:, 4 + off :], b[:, 4 + off :])
    if has_origin:
        assert a[:, 0].abs().max() == 0


def test_intensity_is_the_thp_readout_of_the_encoder_state():
    model = _mamba()
    ts = _batch([0.3, 0.9, 1.4], [0, 2, 1])
    t_query = torch.tensor([[1.0]], dtype=F64)  # after the event at 0.9
    h = model.encoder(ts)[:, 1]  # state after the second event
    head = model.head
    expect = head.softplus(head.factor_intensity_decay * (1.0 - 0.9) + head.layer_intensity_hidden(h) + head.factor_intensity_base)
    got = model.intensity(t_query, ts) if hasattr(model, "intensity") else None
    assert got is not None
    torch.testing.assert_close(got.reshape(-1), expect.reshape(-1), rtol=1e-10, atol=1e-12)


def test_time_aware_step_size_responds_to_the_inter_event_time():
    # Same types, different gaps: the time-aware encoder must give different states, the selective one with
    # delta_mode="time" depends on the gaps only through delta.
    enc = _mamba().encoder
    a = enc(_batch([0.3, 0.9, 1.4], [0, 2, 1]))
    b = enc(_batch([0.5, 2.9, 3.4], [0, 2, 1]))
    assert (a[:, 0] - b[:, 0]).abs().max() > 1e-6  # dt_0 = t_0 differs
    assert (a[:, 1] - b[:, 1]).abs().max() > 1e-6


@pytest.mark.parametrize("delta_mode", ["selective", "time_selective"])
def test_delta_modes_run_and_are_causal(delta_mode):
    model = _mamba(delta_mode=delta_mode)
    ts = _batch([0.3, 0.9, 1.4, 2.6], [0, 2, 1, 0])
    other = _batch([0.3, 0.9, 1.4, 2.0], [0, 2, 1, 1])
    assert torch.equal(model.encoder(ts)[:, :3], model.encoder(other)[:, :3])
    assert torch.isfinite(model.likelihood(tpp.MVEventData(ts.time_points[0], ts.event_types[0], T_obs=3.0))).all()


@pytest.mark.parametrize("make", [_mamba, _local])
def test_single_pass_equals_per_prefix(make):
    g = torch.Generator().manual_seed(3)
    data = []
    for _ in range(4):
        k = int(torch.randint(2, 7, (1,), generator=g))
        t = torch.cumsum(torch.rand(k, generator=g, dtype=F64) * 0.6 + 0.02, 0)
        data.append(tpp.MVEventData(t, torch.randint(0, D, (k,), generator=g), T_obs=float(t[-1]) + 0.3))
    model = make()
    a = evaluate_tpp(model, data, compute_marginals=False, method="per_prefix")
    b = evaluate_tpp(model, data, compute_marginals=False, method="single_pass")
    for k in ("joint_ll", "marginal_time_ll", "cond_type_ll"):
        assert b[k] == pytest.approx(a[k], abs=1e-8), k


@pytest.mark.parametrize("model_type,arch", [
    ("mamba_hawkes", {"encoder": {"n_embd": 8, "d_state": 4, "delta_mode": "time_selective"}}),
    ("local_thp", {"encoder": {"n_embd": 8, "n_heads": 2, "window": 3}}),
])
def test_checkpoint_round_trip(tmp_path, model_type, arch):
    model = tpp.create_model(model_type, D, seed=0, arch=arch)
    path = tmp_path / "m.pth"
    tpp.save_model(path, model)
    loaded = tpp.load_model(path)
    seq = tpp.MVEventData(torch.tensor([0.3, 1.1, 2.0]), torch.tensor([0, 2, 1]), T_obs=2.5)
    with torch.no_grad():
        assert torch.equal(model.likelihood(seq), loaded.likelihood(seq))


@pytest.mark.parametrize("make", [_mamba, _local])
def test_gradients_are_finite_on_a_padded_batch(make):
    model = make().train()
    a, b = ([0.2, 0.9, 1.5, 2.2, 2.9], [0, 1, 2, 0, 1]), ([0.4, 1.0], [2, 0])
    batch = BatchedMVEventData([torch.tensor(a[0], dtype=F64), torch.tensor(b[0], dtype=F64)],
                               [torch.tensor(a[1]), torch.tensor(b[1])])
    loss = -model.likelihood(batch).sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("make", [_mamba, _local])
def test_short_fit_improves_the_likelihood(make):
    g = torch.Generator().manual_seed(5)
    seqs = []
    for _ in range(8):
        t = torch.cumsum(torch.rand(12, generator=g, dtype=F64) * 0.4 + 0.05, 0)
        seqs.append(([float(x) for x in t], [int(i % 2) for i in range(12)]))  # strictly alternating types 0,1
    batch = BatchedMVEventData([torch.tensor(s[0], dtype=F64) for s in seqs], [torch.tensor(s[1]) for s in seqs])
    model = make().train()
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = -model.likelihood(batch).mean()
        first = float(loss.detach()) if first is None else first
        loss.backward()
        opt.step()
    assert float(loss.detach()) < first - 0.5

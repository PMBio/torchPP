"""Oracles of the linear-cost backbones: parallel scan against the sequential recurrence, causality,
padding invariance, reversal equivariance of the bidirectional Mamba, local attention against a full
band mask, and a long-sequence run."""

import pytest
import torch

from torchpp.modules.nn.backbones import (
    LocalAttentionBackbone,
    MambaBackbone,
    flip_padded,
    local_attention,
    local_attention_reference,
    selective_scan,
    selective_scan_reference,
)

pytestmark = pytest.mark.unit

d_model = 16


def _inputs(B=3, L=37, dtype=torch.float32, seed=0, lengths=(37, 30, 12)):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, L, d_model, generator=g, dtype=dtype)
    mask = torch.arange(L).unsqueeze(0) < torch.tensor(lengths[:B]).unsqueeze(1)
    gaps = torch.rand(B, L, generator=g, dtype=dtype) * 2 * mask
    gaps[:, 0] = 0.0
    return x, mask, gaps


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float64, 1e-10)])
@pytest.mark.parametrize("zoh", [True, False])
@pytest.mark.parametrize("chunk", [1, 5, 256])
def test_parallel_scan_equals_sequential(dtype, tol, zoh, chunk):
    g = torch.Generator().manual_seed(1)
    b, L, d, N = 2, 41, 6, 4
    u = torch.randn(b, L, d, generator=g, dtype=dtype)
    delta = torch.rand(b, L, d, generator=g, dtype=dtype) * 1.5
    A = -torch.rand(d, N, generator=g, dtype=dtype) * 3 - 0.1
    B, C = (torch.randn(b, L, N, generator=g, dtype=dtype) for _ in range(2))
    D = torch.randn(d, generator=g, dtype=dtype)
    ref = selective_scan_reference(u, delta, A, B, C, D, zoh=zoh)
    out = selective_scan(u, delta, A, B, C, D, zoh=zoh, chunk=chunk)
    assert (out - ref).abs().max() < tol


def test_float32_scan_with_large_steps_tiny_rates_and_long_sequence_matches_float64():
    g = torch.Generator().manual_seed(4)
    b, L, d, N = 2, 700, 4, 3
    u = torch.randn(b, L, d, generator=g, dtype=torch.float64)
    delta = torch.rand(b, L, d, generator=g, dtype=torch.float64) * 50
    A = -(10 ** (torch.rand(d, N, generator=g, dtype=torch.float64) * 7 - 6))  # |A| from 1e-6 to 10
    B, C = (torch.randn(b, L, N, generator=g, dtype=torch.float64) for _ in range(2))
    ref = selective_scan_reference(u, delta, A, B, C)
    out = selective_scan(*(t.float() for t in (u, delta, A, B, C)), chunk=64).double()
    assert (out - ref).abs().max() / ref.abs().max() < 1e-4


def test_scan_handles_empty_sequence():
    u = torch.zeros(2, 0, 3)
    out = selective_scan(u, u, -torch.ones(3, 2), torch.zeros(2, 0, 2), torch.zeros(2, 0, 2))
    assert out.shape == (2, 0, 3)


def test_flip_padded_reverses_inside_length():
    x = torch.arange(10.0).view(2, 5, 1)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    out = flip_padded(x, mask)[..., 0]
    assert out[0].tolist() == [2, 1, 0, 3, 4] and out[1].tolist() == [9, 8, 7, 6, 5]
    assert torch.equal(flip_padded(out.unsqueeze(-1), mask), x)


MAMBA_VARIANTS = [
    dict(delta_mode="selective"),
    dict(delta_mode="time"),
    dict(delta_mode="time_selective"),
    dict(delta_mode="time", bidirectional=True),
    dict(delta_mode="selective", bidirectional=True, combine="concat"),
]


def _mamba(**kw):
    torch.manual_seed(0)
    return MambaBackbone(d_model, 2, d_state=4, expand=2, chunk=8, **kw).double().eval()


@pytest.mark.parametrize("kw", MAMBA_VARIANTS)
def test_mamba_parallel_equals_sequential_backbone(kw):
    x, mask, gaps = _inputs(dtype=torch.float64)
    a, b = _mamba(**kw), _mamba(sequential=True, **kw)
    assert (a(x, mask, gaps) - b(x, mask, gaps)).abs().max() < 1e-10


@pytest.mark.parametrize("kw", [k for k in MAMBA_VARIANTS if not k.get("bidirectional")])
def test_causal_mamba_ignores_the_future(kw):
    x, mask, gaps = _inputs(dtype=torch.float64)
    model = _mamba(**kw)
    base = model(x, mask, gaps)
    cut = 20
    x2, g2 = x.clone(), gaps.clone()
    x2[:, cut + 1 :] += torch.randn_like(x2[:, cut + 1 :])
    g2[:, cut + 1 :] *= 3
    out = model(x2, mask, g2)
    assert torch.equal(out[:, : cut + 1], base[:, : cut + 1])
    assert not torch.equal(out[:, cut + 1 : 30], base[:, cut + 1 : 30])


@pytest.mark.parametrize("kw", MAMBA_VARIANTS)
def test_mamba_padding_does_not_change_real_positions(kw):
    x, mask, gaps = _inputs(dtype=torch.float64)
    model = _mamba(**kw)
    base = model(x, mask, gaps)
    extra = 9
    xp = torch.cat([x, torch.randn(x.shape[0], extra, d_model, dtype=x.dtype)], dim=1)
    mp = torch.cat([mask, torch.zeros(x.shape[0], extra, dtype=torch.bool)], dim=1)
    gp = torch.cat([gaps, torch.rand(x.shape[0], extra, dtype=x.dtype)], dim=1)
    out = model(xp, mp, gp)
    assert (out[:, : x.shape[1]] - base).abs().max() < 1e-12
    assert out[~mp].abs().max() == 0


def test_bidirectional_mamba_is_equivariant_to_reversal_with_shared_weights():
    x, mask, gaps = _inputs(dtype=torch.float64)
    torch.manual_seed(0)
    model = MambaBackbone(
        d_model, 2, d_state=4, delta_mode="time", bidirectional=True, share_weights=True, chunk=8
    ).double().eval()
    out = model(x, mask, gaps)
    nxt = torch.cat([gaps[:, 1:], torch.zeros_like(gaps[:, :1])], dim=1) * mask
    rev = model(flip_padded(x, mask), mask, flip_padded(nxt, mask))
    assert (rev - flip_padded(out, mask)).abs().max() < 1e-10


def test_bidirectional_mamba_sees_the_future_and_unidirectional_does_not():
    x, mask, gaps = _inputs(dtype=torch.float64)
    x2 = x.clone()
    x2[:, 30:] += torch.randn_like(x2[:, 30:])
    bi, uni = _mamba(bidirectional=True), _mamba()
    assert (bi(x2, mask, gaps)[:, :20] - bi(x, mask, gaps)[:, :20]).abs().max() > 1e-6
    assert torch.equal(uni(x2, mask, gaps)[:, :20], uni(x, mask, gaps)[:, :20])


def test_time_aware_mamba_requires_gaps():
    x, mask, _ = _inputs()
    with pytest.raises(ValueError, match="inter-event times"):
        _mamba(delta_mode="time").float()(x, mask)


# ---------------------------------------------------------------------------
# Local attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("window", [1, 4, 7, 64])
def test_blocked_local_attention_equals_band_mask(bidirectional, window):
    g = torch.Generator().manual_seed(2)
    B, H, L, dh = 3, 2, 29, 8
    q, k, v = (torch.randn(B, H, L, dh, generator=g, dtype=torch.float64) for _ in range(3))
    mask = torch.arange(L).unsqueeze(0) < torch.tensor([29, 20, 3]).unsqueeze(1)
    ref = local_attention_reference(q, k, v, mask, window, bidirectional)
    out = local_attention(q, k, v, mask, window, bidirectional)
    assert (out - ref).abs().max() < 1e-12


@pytest.mark.parametrize("bidirectional", [False, True])
def test_local_backbone_float32_matches_reference_path(bidirectional):
    x, mask, _ = _inputs()
    torch.manual_seed(0)
    model = LocalAttentionBackbone(d_model, 2, 2, window=5, bidirectional=bidirectional).eval()
    assert (model(x, mask) - model(x, mask, reference=True)).abs().max() < 1e-5


def test_causal_local_backbone_ignores_the_future_and_padding():
    x, mask, _ = _inputs(dtype=torch.float64)
    torch.manual_seed(0)
    model = LocalAttentionBackbone(d_model, 2, 2, window=5).double().eval()
    base = model(x, mask)
    x2 = x.clone()
    x2[:, 21:] += torch.randn_like(x2[:, 21:])
    assert torch.equal(model(x2, mask)[:, :21], base[:, :21])
    xp = torch.cat([x, torch.randn(3, 11, d_model, dtype=x.dtype)], dim=1)
    mp = torch.cat([mask, torch.zeros(3, 11, dtype=torch.bool)], dim=1)
    assert (model(xp, mp)[:, : x.shape[1]] - base).abs().max() < 1e-12


def test_bidirectional_local_backbone_reversal_equivariant():
    x, mask, _ = _inputs(dtype=torch.float64)
    torch.manual_seed(0)
    model = LocalAttentionBackbone(d_model, 2, 2, window=4, bidirectional=True).double().eval()
    out = model(x, mask)
    assert (model(flip_padded(x, mask), mask) - flip_padded(out, mask)).abs().max() < 1e-10


def test_local_attention_window_limits_the_receptive_field():
    x, mask, _ = _inputs(B=1, L=40, lengths=(40,), dtype=torch.float64)
    torch.manual_seed(0)
    model = LocalAttentionBackbone(d_model, 1, 2, window=3, bidirectional=True).double().eval()
    x2 = x.clone()
    x2[:, 30] += 5.0 * torch.randn_like(x2[:, 30])
    diff = (model(x2, mask) - model(x, mask)).abs().amax(-1)[0]
    assert diff[:27].max() == 0 and diff[27:34].min() > 0 and diff[34:].max() == 0


# ---------------------------------------------------------------------------
# Long sequences
# ---------------------------------------------------------------------------


class _MaxNumel(torch.utils._python_dispatch.TorchDispatchMode):
    """Records the largest tensor (elements) any op produces."""

    def __init__(self):
        super().__init__()
        self.max_numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor):
                self.max_numel = max(self.max_numel, t.numel())
        return out


@pytest.mark.parametrize("name", ["mamba", "local"])
def test_long_sequence_forward_and_backward_never_materialise_an_LxL_tensor(name):
    L = 4096
    torch.manual_seed(0)
    x = torch.randn(1, L, 32, requires_grad=True)
    mask = torch.ones(1, L, dtype=torch.bool)
    dt = torch.rand(1, L)
    if name == "mamba":
        model = MambaBackbone(32, 1, d_state=8, delta_mode="time", bidirectional=True)
    else:
        model = LocalAttentionBackbone(32, 1, 4, window=32, bidirectional=True)
    with _MaxNumel() as rec:
        out = model(x, mask, dt) if name == "mamba" else model(x, mask)
        out.square().sum().backward()
    assert out.shape == (1, L, 32) and torch.isfinite(out).all() and torch.isfinite(x.grad).all()
    assert rec.max_numel < L * L // 4, rec.max_numel  # a full L x L score matrix has 16.8M elements per head


def test_checkpointed_scan_gives_the_same_gradients():
    g = torch.Generator().manual_seed(6)
    b, L, d, N = 2, 50, 3, 4
    base = [torch.randn(b, L, d, generator=g, dtype=torch.float64), torch.rand(b, L, d, generator=g, dtype=torch.float64),
            -torch.rand(d, N, generator=g, dtype=torch.float64) - 0.1, torch.randn(b, L, N, generator=g, dtype=torch.float64),
            torch.randn(b, L, N, generator=g, dtype=torch.float64)]
    grads = []
    for ck in (False, True):
        xs = [t.clone().requires_grad_() for t in base]
        selective_scan(*xs, chunk=8, checkpoint=ck).square().sum().backward()
        grads.append([t.grad for t in xs])
    for a, c in zip(*grads):
        torch.testing.assert_close(a, c, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# Ties: simultaneous events carry no time step
# ---------------------------------------------------------------------------


def _tied_visit_effect(**kw):
    """Per-position max |change| of a MambaEncoder when the 2nd code of a 10-code visit changes type."""
    from torchpp.modules.nn.sequence_encoders import MambaEncoder
    from torchpp.utils.event_data import BatchedMVEventData

    torch.manual_seed(0)
    enc = MambaEncoder(3, n_embd=8, n_layers=2, d_state=4, **kw).double().eval()
    times = [0.5] + [1.0] * 10 + [1.5, 2.0]
    a = BatchedMVEventData([torch.tensor(times, dtype=torch.float64)], [torch.tensor([0] * 13)])
    types = [0] * 13
    types[2] = 1
    b = BatchedMVEventData([torch.tensor(times, dtype=torch.float64)], [torch.tensor(types)])
    return (enc(a) - enc(b)).abs().amax(-1)[0]


def test_tied_events_reach_the_state_after_the_visit_by_default():
    diff = _tied_visit_effect()
    assert (diff[9:] > 0).all()  # the visit's 2nd code is felt by every later position


def test_delta_floor_none_follows_the_paper_and_drops_tied_events():
    diff = _tied_visit_effect(delta_floor="none")
    assert (diff[9:] == 0).all()  # zero step: no decay and no input, the code only reaches 3 positions via the conv

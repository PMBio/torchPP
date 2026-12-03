"""The set-encoder switch of Point Set Diffusion: the default path is unchanged, the linear-cost backbones are
bidirectional and padding-invariant, and the model trains and samples with them."""

import pytest
import torch

from torchpp.tpp.add_thin import pack
from torchpp.tpp.point_set_diffusion import PointSetDiffusion

pytestmark = pytest.mark.unit

KW = dict(hidden_dims=16, encoder_layers=1, n_heads=2, ff_dims=32, mix_components=3)


def _model(**kw):
    kw.setdefault("seed", 0)
    return PointSetDiffusion(max_time=1.0, n_max=60, mean_count=20.0, steps=10, **KW, **kw).eval()


def _x0(n=12, B=4):
    g = torch.Generator().manual_seed(1)
    return pack(torch.rand(B, n, generator=g), torch.ones(B, n, dtype=torch.bool), 1.0)


def test_default_backbone_is_unchanged():
    # Loss recorded from the transformer path before the switch existed.
    m = _model()
    torch.manual_seed(7)
    loss = m._loss_terms(_x0())
    expect = torch.tensor([0.2644364535808563, 0.2967468202114105, 0.36182576417922974, 0.29732856154441833])
    assert torch.equal(loss, expect)
    assert sum(p.numel() for p in m.parameters()) == 6395
    assert m.backbone == "transformer"


def test_unknown_backbone_is_rejected():
    with pytest.raises(ValueError, match="backbone"):
        _model(backbone="lstm")


@pytest.mark.parametrize("backbone", ["mamba", "local_attention"])
def test_linear_cost_backbones_are_bidirectional_and_padding_invariant(backbone):
    m = _model(backbone=backbone, window=3)
    x = _x0()
    t = torch.full((4,), 5, dtype=torch.long)
    h, _ = m._embed(t, x)
    # Changing a late point moves the features of an early one (bidirectional), within the window for local attention.
    time = x.time.clone()
    time[:, 4] = (time[:, 4] + 0.31) % 1.0
    h2, _ = m._embed(t, pack(time, x.mask, 1.0))
    assert not torch.allclose(h, h2)
    # Padding length does not change real positions: embed the same set with extra padding columns.
    pad = pack(x.time, x.mask, 1.0)
    longer = type(pad)(
        torch.cat([pad.time, torch.zeros(4, 5)], 1), torch.cat([pad.mask, torch.zeros(4, 5, dtype=torch.bool)], 1),
        torch.cat([pad.tau, torch.zeros(4, 5)], 1),
    )
    h3, _ = m._embed(t, longer)
    n = pad.time.shape[1]
    real = pad.mask
    torch.testing.assert_close(h3[:, :n][real], h[real], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backbone", ["mamba", "local_attention"])
def test_trains_and_samples_with_a_linear_cost_backbone(backbone):
    m = _model(backbone=backbone, window=3).train()
    loss = m._loss_terms(_x0()).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    out = m._reverse(3)
    assert out.time.shape[0] == 3 and torch.isfinite(out.time).all()

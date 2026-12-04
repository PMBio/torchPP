"""Shared building blocks: sinusoidal time encoding, Nyquist embedding, linear scan, point-set primitives.

Each encoding is compared with the construction it replaced (written out here), bit for bit.
"""

import math

import numpy as np
import pytest
import torch

import torchpp.tpp.add_thin as add_thin
import torchpp.modules.point_sets as point_sets
from torchpp.modules.intensity import MLPKernelModule
from torchpp.modules.nn.attnhp import AttNHPEncoder
from torchpp.modules.nn.backbones import linear_scan
from torchpp.modules.nn.heads import MLPHead
from torchpp.modules.nn.s2p2 import _scan_decay
from torchpp.modules.nn.sequence_encoders import _SinusoidalTime
from torchpp.modules.time_encoding import NyquistEmbedding, interleave_sin_cos, sinusoidal_div_term
from torchpp.modules.nn.transformer import TimeEmbedding
from torchpp.tpp.edit_tpp import NyquistEmbedding as EditNyquist

pytestmark = pytest.mark.unit

DTYPES = [torch.float32, torch.float64]


def _ref_div(n, wavelen=10000.0):
    return torch.exp(torch.arange(0, n, 2) * (-math.log(wavelen) / n))


def _ref_interleave(angle, dtype):
    out = torch.zeros(*angle.shape[:-1], 2 * angle.shape[-1], device=angle.device, dtype=dtype)
    out[..., 0::2] = torch.sin(angle)
    out[..., 1::2] = torch.cos(angle)
    return out


@pytest.mark.parametrize("n,w", [(8, 10000.0), (32, 10000.0), (16, 500.0)])
def test_div_term_matches_reference(n, w):
    assert torch.equal(sinusoidal_div_term(n, w), _ref_div(n, w))


@pytest.mark.parametrize("dtype", DTYPES)
def test_time_embedding(dtype):
    mod = TimeEmbedding(n_embd=8)
    x = torch.rand(2, 5, 1, dtype=dtype) * 10
    ref = torch.zeros(2, 5, 8)
    ref[..., 0::2] = torch.sin(x * mod.div_term)
    ref[..., 1::2] = torch.cos(x * mod.div_term)
    assert torch.equal(mod(x), mod.linear(ref))
    assert "div_term" in mod.state_dict()


@pytest.mark.parametrize("dtype", DTYPES)
def test_mlp_head_time_encode(dtype):
    head = MLPHead(8, 2, time_emb_dim=8)
    tau = torch.rand(3, 4, dtype=dtype)
    want = _ref_interleave(tau.unsqueeze(-1) * head.div_term, dtype)
    got = head.time_encode(tau)
    assert got.dtype == dtype and torch.equal(got, want)
    assert "div_term" in head.state_dict()


@pytest.mark.parametrize("dtype", DTYPES)
def test_attnhp_temporal_embedding(dtype):
    enc = AttNHPEncoder(num_event_types=2, d_model=8, d_time=8).to(dtype)
    t = torch.rand(2, 5, dtype=dtype) * 3
    want = _ref_interleave(t.unsqueeze(-1) * enc.div_term.to(dtype), dtype)
    assert torch.equal(enc.temporal_embedding(t), want)
    assert enc.div_term.shape == (1, 1, 4) and "div_term" in enc.state_dict()


@pytest.mark.parametrize("dtype", DTYPES)
def test_sinusoidal_time_encoder(dtype):
    mod = _SinusoidalTime(8).to(dtype)
    t = torch.rand(2, 5, dtype=dtype) * 3
    angle = t.unsqueeze(-1) * mod.div_term.to(dtype)
    want = mod.linear(torch.stack([angle.sin(), angle.cos()], dim=-1).flatten(-2))
    assert torch.equal(mod(t), want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_mlp_kernel_time_encode(dtype):
    mod = MLPKernelModule(3, time_embd_dim=8)
    dt = torch.rand(7, dtype=dtype)
    want = _ref_interleave(dt.unsqueeze(-1) * mod.div_term, dtype)
    assert torch.equal(mod._time_encode(dt), want)
    assert "div_term" in mod.state_dict()


def test_interleave_default_dtype_is_angle_dtype():
    a = torch.rand(2, 3, dtype=torch.float64)
    assert interleave_sin_cos(a).dtype == torch.float64
    assert interleave_sin_cos(a, dtype=torch.float32).dtype == torch.float32


def _ref_nyquist(dim, max_rate, period):
    k = dim // 2
    freqs = np.geomspace(1 / 8, max_rate / 2 / (2 * ((1 + np.sqrt(5)) / 2)), num=k)
    scale = np.repeat(2 * np.pi * freqs / period, 2).astype(np.float32)
    bias = np.tile(np.array([0, np.pi / 2]), k).astype(np.float32)
    return torch.from_numpy(scale), torch.from_numpy(bias)


def test_nyquist_variants_match_reference_and_have_no_state():
    for mod, (dim, rate, period) in (
        (add_thin.NyquistFrequencyEmbedding(16, 40.0), (16, 40.0, 40.0)),
        (EditNyquist(16, 50), (16, 50, 1.0)),
        (NyquistEmbedding(8, 3.0, 2.0), (8, 3.0, 2.0)),
    ):
        scale, bias = _ref_nyquist(dim, rate, period)
        assert torch.equal(mod.scale, scale) and torch.equal(mod.bias, bias)
        assert list(mod.state_dict()) == []
        t = torch.rand(4, 3)
        assert torch.equal(mod(t), torch.addcmul(bias, scale, t[..., None]).sin())


@pytest.mark.parametrize("complex_", [False, True])
def test_linear_scan_matches_recurrence(complex_):
    g = torch.Generator().manual_seed(0)
    shape = (2, 9, 3, 4)
    a = torch.randn(*shape, dtype=torch.float64, generator=g) * 0.5
    b = torch.randn(*shape, dtype=torch.float64, generator=g)
    h0 = torch.randn(2, 3, 4, dtype=torch.float64, generator=g)
    if complex_:
        a, b, h0 = (torch.complex(x, x.flip(-1)) for x in (a, b, h0))
    h, ref = h0, []
    for i in range(shape[1]):
        h = a[:, i] * h + b[:, i]
        ref.append(h)
    torch.testing.assert_close(linear_scan(a, b, h0), torch.stack(ref, 1), rtol=1e-12, atol=1e-12)
    assert torch.equal(_scan_decay(a[..., 0], b[..., 0], h0[..., 0]), linear_scan(a[..., 0], b[..., 0], h0[..., 0]))


@pytest.mark.parametrize(
    "name", ["Points", "pack", "thin", "superpose", "hpp", "cosine_betas", "MixtureIntensity", "NyquistFrequencyEmbedding", "_seeded"]
)
def test_point_set_primitives_keep_the_add_thin_import_path(name):
    assert getattr(add_thin, name) is getattr(point_sets, name)
    import torchpp.tpp.point_set_diffusion as psd

    assert getattr(psd, name) is getattr(point_sets, name)


# score_matching differentiates through the time encoding; values recorded with the code before the
# shared encoding (hub da5026a), float64 batch, create_model seed 42, torch.set_num_threads(1).
_SM_HEX = {
    "neural_mlp": ["0x1.5695c8b3b67d9p+2", "0x1.411675566b682p+2"],
    "inhibitive_spline_mlp_hawkes": ["0x1.8b52e50f576f8p+3", "0x1.5b6b4a4d2fcdep+3"],
}


@pytest.mark.parametrize("name", sorted(_SM_HEX))
def test_score_matching_loss_is_bit_identical_to_the_recorded_values(name, monkeypatch):
    from helpers import create_model
    from torchpp.utils.event_data import BatchedMVEventData, MVEventData

    seqs = [
        MVEventData(torch.tensor([0.2, 0.8, 2.0, 2.3], dtype=torch.float64), torch.tensor([0, 0, 1, 0]), T_obs=3.0),
        MVEventData(torch.tensor([0.1, 0.5, 1.2, 1.8, 2.5], dtype=torch.float64), torch.tensor([1, 0, 1, 0, 1]), T_obs=3.0),
    ]
    batch = BatchedMVEventData(mv_events=seqs)
    model = create_model(name)
    # The spline baseline is refused by score_matching; the recorded value is the MLP kernel's time
    # derivative, so the guard is lifted for this comparison only.
    monkeypatch.setattr(type(model), "_smooth_in_time", True)
    model.set_objective("score_matching")
    torch.manual_seed(0)
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        got = [float(x.detach()).hex() for x in model.loss(batch)]
    finally:
        torch.set_num_threads(prev)
    assert got == _SM_HEX[name]


def test_time_encodings_keep_separate_products_for_sin_and_cos():
    """Time-derivatives through MLPHead.time_encode equal those of the inline sin/cos construction."""
    head = MLPHead(8, 2, time_emb_dim=8)
    tau = (torch.rand(5, dtype=torch.float64) * 3).requires_grad_()
    div = head.div_term.double()
    t = tau.unsqueeze(-1)
    ref = torch.zeros(5, 8, dtype=torch.float64)
    ref[..., 0::2] = torch.sin(t * head.div_term)
    ref[..., 1::2] = torch.cos(t * head.div_term)
    w = torch.arange(8, dtype=torch.float64)
    (g_ref,) = torch.autograd.grad((ref * w).sum(), tau)
    (g_new,) = torch.autograd.grad((head.time_encode(tau) * w).sum(), tau)
    assert torch.equal(g_ref, g_new)


def test_transformer_models_run_in_float64():
    from helpers import create_model
    from torchpp.utils.event_data import BatchedMVEventData, MVEventData

    seq = MVEventData(torch.tensor([0.2, 0.8, 2.0], dtype=torch.float64), torch.tensor([0, 1, 2]), T_obs=3.0)
    batch = BatchedMVEventData(mv_events=[seq])
    for name in ("thp", "sahp"):
        model = create_model(name).double()
        ll = model.likelihood(batch)
        assert ll.dtype == torch.float64 and torch.isfinite(ll).all()


def test_attnhp_encoder_refuses_an_odd_time_width():
    from torchpp.modules.nn.attnhp import AttNHPEncoder

    with pytest.raises(ValueError, match="d_time"):
        AttNHPEncoder(num_event_types=3, d_model=16, d_time=7, n_layers=1, n_head=2)


def test_mixture_log_likelihood_gradient_is_finite_when_a_weight_underflows():
    mix = point_sets.MixtureIntensity(3, 4)
    v = torch.tensor([[0.0, 0.0, -120.0]], requires_grad=True)  # softplus(-120) underflows in float32
    loc = torch.zeros(1, 3, requires_grad=True)

    def params(event_emb, dif_emb, mask):
        weight = torch.nn.functional.softplus(v)
        return weight / weight.sum(-1, keepdim=True), loc.sigmoid(), torch.full((1, 3), 0.3), weight.sum(-1) * 3

    mix.parameters_for = params
    u = torch.tensor([[0.3, 0.6]])
    ll = mix.log_likelihood(u, torch.ones(1, 2, dtype=torch.bool), None, None, torch.ones(1, 2, dtype=torch.bool))
    ll.sum().backward()
    assert torch.isfinite(ll).all() and torch.isfinite(v.grad).all() and torch.isfinite(loc.grad).all()

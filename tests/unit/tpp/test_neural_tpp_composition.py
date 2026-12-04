"""``NeuralTPP(encoder, head)``: any encoder with any intensity head, without a new class."""

from __future__ import annotations

import pytest
import torch

import torchpp as t
from torchpp.modules.nn import (
    ContTimeLSTMEncoder,
    GRUEncoder,
    PoissonHead,
    SplineHead,
    THPHead,
)
from torchpp.tpp.base_tpp import CIConfig
from torchpp.utils.evaluation import evaluate_tpp
from torchpp.utils.seeding import seeded_init

D = 3


def _sequences(n: int, seed: int) -> list[t.MVEventData]:
    """Short self-exciting-looking sequences: bursts after each event."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        k = int(torch.randint(4, 14, (1,), generator=g))
        gaps = torch.where(torch.rand(k, generator=g) < 0.5, 0.05, 0.6) * torch.rand(k, generator=g, dtype=torch.float64).add(0.1)
        out.append(t.MVEventData(torch.cumsum(gaps.double(), 0), torch.randint(0, D, (k,), generator=g)))
    return out


def _gru_spline() -> t.NeuralTPP:
    with seeded_init(0):
        enc = GRUEncoder(num_event_types=D, n_embd=16, num_layers=1)
        head = SplineHead(16, D, num_bins=6, t_max=2.0)
    return t.NeuralTPP(enc, head)


def _ctlstm_poisson() -> t.NeuralTPP:
    with seeded_init(0):
        enc = ContTimeLSTMEncoder(num_event_types=D, hidden_dim=8)
        head = PoissonHead(enc.n_embd, D)
    return t.NeuralTPP(enc, head)


@pytest.mark.parametrize("build", [_gru_spline, _ctlstm_poisson], ids=["gru+spline", "ctlstm+poisson"])
def test_new_combination_trains_and_evaluates(build):
    model = build()
    train, val, test = _sequences(48, 0), _sequences(12, 1), _sequences(12, 2)
    cfg = t.training.default_fit_config(num_steps=20, learning_rate=0.02, eval_freq=10, batch_size=8)
    before = evaluate_tpp(model, test, compute_marginals=False)["ll_per_event"]
    res = t.fit(model, train, val, cfg, device="cpu")
    after = evaluate_tpp(res.model, test, compute_marginals=False)["ll_per_event"]
    assert after > before
    single = evaluate_tpp(res.model, test, compute_marginals=False, method="single_pass")
    prefix = evaluate_tpp(res.model, test, compute_marginals=False, method="per_prefix")
    for key in ("joint_ll", "marginal_time_ll", "cond_type_ll", "cond_top1_accuracy"):
        assert single[key] == pytest.approx(prefix[key], abs=1e-6)


def test_closed_form_head_matches_numerical_integration():
    """A closed-form head on any encoder: Lambda equals a fine numerical integral."""
    model = _gru_spline().double()
    batch = t.BatchedMVEventData.from_sequences(_sequences(4, 3))
    with torch.no_grad():
        exact = model.likelihood(batch)
        model.ci_config = CIConfig("numerical", "interval", "trapezoidal", n_points=4001)
        numeric = model.likelihood(batch)
    torch.testing.assert_close(exact, numeric, rtol=1e-6, atol=1e-6)


def test_numerical_head_integrates_by_default():
    with seeded_init(0):
        enc = GRUEncoder(num_event_types=D, n_embd=16, num_layers=1)
        head = THPHead(16, D)
    model = t.NeuralTPP(enc, head)
    assert model.ci_config.mode == "numerical"
    with torch.no_grad():
        assert torch.isfinite(model.likelihood(t.BatchedMVEventData.from_sequences(_sequences(3, 4)))).all()


def test_save_load_round_trip(tmp_path):
    model = _gru_spline()
    path = t.save_model(tmp_path / "gru_spline.pth", model)
    loaded = t.load_model(path)
    assert isinstance(loaded, t.NeuralTPP) and isinstance(loaded.head, SplineHead)
    batch = t.BatchedMVEventData.from_sequences(_sequences(4, 5))
    with torch.no_grad():
        torch.testing.assert_close(model.likelihood(batch), loaded.likelihood(batch), rtol=0, atol=0)


def test_mismatched_encoder_and_head_raise():
    enc = GRUEncoder(num_event_types=D, n_embd=16, num_layers=1)
    with pytest.raises(ValueError, match="event types"):
        t.NeuralTPP(enc, PoissonHead(16, D + 1))
    with pytest.raises(ValueError, match="width"):
        t.NeuralTPP(enc, PoissonHead(8, D))


def test_named_models_are_compositions():
    for model_type, head_cls in [("neural_spline", SplineHead), ("thp", THPHead)]:
        model = t.create_model(model_type, D, seed=0)
        assert isinstance(model, t.NeuralTPP) and isinstance(model.head, head_cls)


def test_legacy_state_dict_keys_load():
    """Checkpoints written before heads owned their softplus / knots / NHP linear still load."""
    for model_type in ("thp", "neural_spline", "nhp"):
        model = t.create_model(model_type, D, seed=0)
        legacy = {}
        for key, value in model.state_dict().items():
            for new, old in (("head.softplus.", "softplus."), ("head.knot_locs", "knot_locs")):
                if key.startswith(new):
                    key = old + key[len(new) :]
            if model_type == "nhp" and key.startswith("head.linear."):
                key = "linear." + key[len("head.linear.") :]
            legacy[key] = value
        fresh = t.create_model(model_type, D, seed=1)
        fresh.load_state_dict(legacy)
        for (k, a), b in zip(model.state_dict().items(), fresh.state_dict().values()):
            assert torch.equal(a, b), k


@pytest.mark.parametrize("make_head, raises", [
    (lambda: PoissonHead(16, D), True),
    (lambda: SplineHead(16, D, num_bins=4), True),
    (lambda: THPHead(16, D), False),
])
def test_origin_needs_an_origin_encoder_for_zero_rate_heads(make_head, raises):
    """Heads whose zero parameters give lambda = 0 refuse an origin the encoder cannot represent."""
    roles = t.TokenRoles(has_origin=True)
    with seeded_init(0):
        enc = GRUEncoder(num_event_types=D, n_embd=16, num_layers=1)
        head = make_head()
    if raises:
        with pytest.raises(ValueError, match="origin"):
            t.NeuralTPP(enc, head, token_roles=roles)
    else:
        model = t.NeuralTPP(enc, head, token_roles=roles)
        assert torch.isfinite(model.likelihood(_sequences(2, 0)[0]))
    with seeded_init(0):
        enc_o = GRUEncoder(num_event_types=D, n_embd=16, num_layers=1, has_origin=True)
        head = make_head()
    model = t.NeuralTPP(enc_o, head, token_roles=roles)
    assert torch.isfinite(model.likelihood(_sequences(2, 0)[0]))

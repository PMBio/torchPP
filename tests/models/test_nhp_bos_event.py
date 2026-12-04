"""NHP with an origin processes a ``<bos>`` event at time 0 (Mei & Eisner, 2017).

The reference below is an independent float64 NumPy transcription of the CT-LSTM recurrence
(paper Eq. 4-7, original code ``rnn_unit``): a ``<bos>`` event with type-embedding row ``K`` enters the
cell from the zero state at time 0, the state decays to each event, and the log-likelihood is
``sum_i log lambda_{k_i}(t_i) - integral_0^T sum_k lambda_k``. The weights are copied from the model.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest
import torch

from torchpp.modules.nn.encoder import ContTimeLSTMEncoder
from torchpp.tpp.base_tpp import CIConfig
from torchpp.tpp.neural import NHPProcess
from torchpp.training.checkpoint import load_model, save_model
from torchpp.training.model_factory import create_model
from torchpp.utils.event_data import BatchedMVEventData, TokenRoles

D = 3
H = 6


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


class _Reference:
    """Mei & Eisner CT-LSTM from the weights of a TorchPP NHP model, in float64 NumPy."""

    def __init__(self, model: NHPProcess):
        sd = {k: v.detach().double().numpy() for k, v in model.state_dict().items()}
        self.emb = sd["encoder.type_emb.weight"]
        self.W = sd["encoder.cell.linear_layer.weight"]
        self.b = sd["encoder.cell.linear_layer.bias"]
        self.Wo = sd["head.linear.weight"]
        self.bo = sd["head.linear.bias"]
        self.beta = np.exp(sd["head.softplus.log_beta"])

    def cell(self, x, h, c, c_bar):
        z = self.W @ np.concatenate([x, h]) + self.b
        i, i_bar, f, f_bar, zz, o, d = np.split(z, 7)
        i, i_bar, f, f_bar, o = _sig(i), _sig(i_bar), _sig(f), _sig(f_bar), _sig(o)
        zz = np.tanh(zz)
        return f * c + i * zz, f_bar * c_bar + i_bar * zz, _softplus(d), o

    @staticmethod
    def decay(state, dt):
        c, c_bar, d, o = state
        c_t = c_bar + (c - c_bar) * np.exp(-d * dt)
        return c_t, o * np.tanh(c_t)

    def rates(self, state, dt):
        _, h = self.decay(state, dt)
        x = self.Wo @ h + self.bo
        return _softplus(self.beta * x) / self.beta

    def log_likelihood(self, times, types, T, bos: bool, n_nodes: int = 200):
        zero = np.zeros(H)
        if bos:
            state = self.cell(self.emb[D], zero, zero, zero)
        else:
            state = (zero, zero, zero, zero)
        nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
        ll, last = 0.0, 0.0
        for t, k in zip(times, types):
            ll += np.log(self.rates(state, t - last)[k])
            ll -= self._integral(state, last, t, nodes, weights)
            c_t, h_t = self.decay(state, t - last)
            state = self.cell(self.emb[k], h_t, c_t, state[1])
            last = t
        return ll - self._integral(state, last, T, nodes, weights)

    def _integral(self, state, a, b, nodes, weights):
        tau = 0.5 * (b - a) * (nodes + 1.0)
        return 0.5 * (b - a) * sum(w * self.rates(state, s).sum() for w, s in zip(weights, tau))


def _batch(seed: int, n_events: int = 8):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.exponential(0.7, n_events))
    k = rng.integers(0, D, n_events)
    T = float(t[-1] + rng.exponential(0.5))
    return t, k, T


def _model(has_origin: bool, bos_event: bool = True, seed: int = 0) -> NHPProcess:
    torch.manual_seed(seed)
    enc = ContTimeLSTMEncoder(D, H, has_origin=has_origin, bos_event=bos_event)
    model = NHPProcess(enc, token_roles=TokenRoles(has_origin=has_origin)).double()
    with torch.no_grad():  # a non-trivial readout, so that lambda is not flat
        model.head.linear.weight.mul_(3.0)
        model.head.linear.bias.normal_(0.0, 0.5)
    model.ci_config = dataclasses.replace(model.ci_config, rule="trapezoidal", n_points=4000)
    return model


def _ts(t, k, T):
    return BatchedMVEventData([torch.tensor(t)], [torch.tensor(k)], T_obs=torch.tensor([T], dtype=torch.float64))


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_origin_likelihood_matches_the_bos_reference(seed):
    t, k, T = _batch(seed)
    model = _model(has_origin=True, seed=seed)
    ref = _Reference(model).log_likelihood(t, k, T, bos=True)
    got = model.likelihood(_ts(t, k, T)).item()
    assert got == pytest.approx(ref, abs=1e-7)


def test_bos_changes_the_likelihood_against_the_zero_start():
    t, k, T = _batch(0)
    ref = _Reference(_model(has_origin=True))
    with_bos = ref.log_likelihood(t, k, T, bos=True)
    without = ref.log_likelihood(t, k, T, bos=False)
    assert abs(with_bos - without) > 0.01


def test_zero_start_matches_the_reference_without_bos():
    t, k, T = _batch(1)
    model = _model(has_origin=True, bos_event=False)
    ref = _Reference(model).log_likelihood(t, k, T, bos=False)
    assert model.likelihood(_ts(t, k, T)).item() == pytest.approx(ref, abs=1e-7)


def test_intensity_before_the_first_event_decays_from_the_bos_state():
    t, k, T = _batch(2)
    model = _model(has_origin=True)
    ts = _ts(t, k, T)
    ref = _Reference(model)
    zero = np.zeros(H)
    state = ref.cell(ref.emb[D], zero, zero, zero)
    for s in (0.1 * t[0], 0.5 * t[0], 0.9 * t[0]):
        expected = ref.rates(state, s)
        got = model.intensity(torch.tensor([s], dtype=torch.float64), ts)
        assert np.allclose(got.detach().numpy().reshape(-1), expected, atol=1e-12)
    rates = [ref.rates(state, s)[0] for s in (0.0, 0.5 * t[0])]
    assert rates[0] != pytest.approx(rates[1], abs=1e-6)  # time-varying, not constant


def test_encoder_origin_column_is_the_bos_right_limit_state():
    model = _model(has_origin=True)
    enc = model.encoder
    t, k, T = _batch(0)
    out = enc(_ts(t, k, T))
    assert out.shape == (1, len(t) + 1, 4 * H)
    ref = _Reference(model)
    zero = np.zeros(H)
    state = ref.cell(ref.emb[D], zero, zero, zero)
    np.testing.assert_allclose(out[0, 0].detach().numpy(), np.concatenate(state), atol=1e-12)
    empty = BatchedMVEventData([torch.zeros(0, dtype=torch.float64)], [torch.zeros(0, dtype=torch.long)])
    np.testing.assert_allclose(enc(empty)[0, 0].detach().numpy(), np.concatenate(state), atol=1e-12)


def test_without_origin_the_flag_has_no_effect():
    t, k, T = _batch(0)
    a = _model(has_origin=False, bos_event=True)
    b = _model(has_origin=False, bos_event=False)
    ts = _ts(t, k, T)
    assert torch.equal(a.encoder(ts), b.encoder(ts))
    assert torch.equal(a.likelihood(ts), b.likelihood(ts))


def test_bos_row_receives_a_gradient_only_with_the_bos_event():
    t, k, T = _batch(0)
    for bos, expect in ((True, True), (False, False)):
        model = _model(has_origin=True, bos_event=bos)
        model.likelihood(_ts(t, k, T)).sum().backward()
        grad = model.encoder.type_emb.weight.grad[D]
        assert bool((grad != 0).any()) is expect


def test_new_model_defaults_to_the_bos_event():
    model = create_model("nhp", D, token_roles=TokenRoles(has_origin=True))
    assert model.encoder.bos_event is True
    assert model.arch_config.encoder.bos_event is True
    model = create_model("nhp", D, arch={"encoder": {"bos_event": False}}, token_roles=TokenRoles(has_origin=True))
    assert model.encoder.bos_event is False


def test_bos_flag_round_trips_through_a_checkpoint(tmp_path):
    for flag in (True, False):
        model = create_model(
            "nhp", D, arch={"encoder": {"hidden_dim": H, "bos_event": flag}}, token_roles=TokenRoles(has_origin=True)
        ).double()
        path = tmp_path / f"nhp_{flag}.pt"
        save_model(path, model)
        loaded = load_model(path)
        assert loaded.encoder.bos_event is flag
        assert loaded.arch_config.encoder.bos_event is flag
        again = load_model(path, ci={"n_points": 50})
        assert again.encoder.bos_event is flag


def _as_saved_before_the_flag(path):
    """Rewrite a checkpoint so that it lacks the ``bos_event`` field, like one saved by earlier code."""
    ckpt = torch.load(path, weights_only=True)
    ckpt["arch"]["encoder"].pop("bos_event")

    def strip(value):
        if isinstance(value, dict):
            if value.get("__torchpp__") == "component" and value["cls"].endswith("ContTimeLSTMEncoder"):
                value["args"]["items"].pop("bos_event", None)
            for v in value.values():
                strip(v)

    strip(ckpt["init_args"])
    torch.save(ckpt, path)


def test_checkpoint_without_the_flag_keeps_the_zero_start(tmp_path):
    t, k, T = _batch(3)
    model = create_model(
        "nhp", D, arch={"encoder": {"hidden_dim": H, "bos_event": False}}, token_roles=TokenRoles(has_origin=True)
    ).double()
    expected = model.likelihood(_ts(t, k, T)).item()
    path = tmp_path / "old.pt"
    save_model(path, model)
    _as_saved_before_the_flag(path)
    for loaded in (load_model(path), load_model(path, ci={"n_points": model.ci_config.n_points})):
        assert loaded.encoder.bos_event is False
        assert loaded.arch_config.encoder.bos_event is False
        assert loaded.double().likelihood(_ts(t, k, T)).item() == pytest.approx(expected, abs=1e-12)


def test_create_model_load_path_warns_for_a_checkpoint_without_the_flag(tmp_path):
    model = create_model(
        "nhp", D, arch={"encoder": {"hidden_dim": H, "bos_event": False}}, token_roles=TokenRoles(has_origin=True)
    )
    path = tmp_path / "old.pt"
    save_model(path, model)
    _as_saved_before_the_flag(path)
    roles = TokenRoles(has_origin=True)
    with pytest.warns(UserWarning, match="bos_event"):
        create_model("nhp", D, arch={"encoder": {"hidden_dim": H}}, token_roles=roles, load_path=path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        create_model(
            "nhp", D, arch={"encoder": {"hidden_dim": H, "bos_event": False}}, token_roles=roles, load_path=path
        )


def test_checkpoint_without_bos_event_field_reproduces_its_likelihood():
    """A checkpoint whose arch has no ``bos_event`` field (``has_origin=True``, H=6, D=3)."""
    from pathlib import Path

    path = Path(__file__).parent / "data" / "nhp_origin_saved_before_bos_event.pt"
    model = load_model(path)
    assert model.encoder.bos_event is False
    model.ci_config = dataclasses.replace(model.ci_config, rule="trapezoidal")
    ts = BatchedMVEventData(
        [torch.tensor([0.4, 0.9, 1.7, 2.0])], [torch.tensor([0, 2, 1, 1])], T_obs=torch.tensor([2.5])
    )
    assert model.likelihood(ts).item() == pytest.approx(-7.387101650238037, abs=1e-6)


def test_hand_built_encoder_without_the_flag_argument_round_trips(tmp_path):
    torch.manual_seed(0)
    enc = ContTimeLSTMEncoder(D, H, has_origin=True)
    model = NHPProcess(enc, token_roles=TokenRoles(has_origin=True)).double()
    model.ci_config = dataclasses.replace(model.ci_config, rule="trapezoidal")
    t, k, T = _batch(0)
    expected = model.likelihood(_ts(t, k, T)).item()
    path = tmp_path / "hand_built.pt"
    save_model(path, model)
    loaded = load_model(path)
    assert loaded.encoder.bos_event is True
    assert loaded.double().likelihood(_ts(t, k, T)).item() == pytest.approx(expected, abs=1e-12)

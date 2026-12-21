"""Covariate-conditioned GRU models: ``cov_rmtpp`` and ``cov_intensity_free``.

The static covariates set the initial hidden state ``h0 = tanh(W z + b)`` of the GRU. ``W`` and ``b``
start at zero, so a fresh model equals its covariate-free counterpart exactly.
"""

import numpy as np
import pytest
import torch

from helpers import create_model as helper_model, encoder_model
from torchpp.modules.covariates import CovariateEncoder, CovariateField
from torchpp.modules.nn.encoder import GRUEncoder
from torchpp.tpp import SamplingConfig
from torchpp.modules.nn.heads import RMTPPHead
from torchpp.tpp.neural import IntensityFreeProcess
from torchpp.training import create_model
from torchpp.training.checkpoint import load_model, save_model
from torchpp.evaluation.next_event import evaluate_tpp
from torchpp.utils.event_data import BatchedMVEventData, DatasetStats, MVEventData

pytestmark = pytest.mark.unit

PAIRS = [("cov_rmtpp", "rmtpp"), ("cov_intensity_free", "intensity_free")]
ARCH = {"covariates": {"fields": [{"name": "x"}, {"name": "g", "kind": "categorical", "num_categories": 3}]}}


def _batch(with_cov=True, scale=1.0):
    mk = lambda t, k, x, g: MVEventData(
        torch.tensor(t) * scale,
        torch.tensor(k),
        covariates={"x": torch.tensor([x]), "g": torch.tensor([float(g)])} if with_cov else None,
        T_obs=3.0 * scale,
    )
    return BatchedMVEventData(
        mv_events=[mk([0.4, 1.1, 2.0], [0, 1, 0], 0.7, 2), mk([0.3, 0.9], [1, 1], -1.2, 0), mk([0.6, 1.5, 2.2], [0, 0, 1], 0.1, 1)]
    )


def _activate(model, seed=0, std=0.5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in (model.encoder.h0_weight, model.encoder.h0_bias):
            p.copy_(torch.randn(p.shape, generator=g) * std)
    return model.eval()


def _outputs(model, batch):
    t = torch.tensor([3.5, 3.2, 3.9])
    out = {"ll": model.likelihood(batch), "dt": model.density_time(t, batch, log=True), "pm": model.prob_mark(batch, log=True)}
    if isinstance(getattr(model, "head", None), RMTPPHead):
        out["int"] = model.intensity(t, batch)
        out["ci"] = model.cumulative_intensity(torch.full((3,), 4.0), batch)
    return out


@pytest.mark.parametrize("cov_type,base_type", PAIRS)
def test_zero_projection_and_absent_covariates_equal_the_base_model(cov_type, base_type):
    base = helper_model(base_type).eval()
    cov = helper_model(cov_type).eval()
    assert float(cov.encoder.h0_weight.detach().abs().sum()) == 0.0
    for batch in (_batch(), _batch(with_cov=False)):
        with torch.no_grad():
            a, b = _outputs(cov, batch), _outputs(base, batch)
        for k in a:
            assert float((a[k] - b[k]).abs().max()) == 0.0, k
    # with a non-zero projection, covariate-free batches still equal the base model only if
    # the bias is zero: the reference subject then has h0 = 0
    with torch.no_grad():
        cov.encoder.h0_weight.normal_(std=0.5)
        a, b = _outputs(cov, _batch(with_cov=False)), _outputs(base, _batch(with_cov=False))
    for k in a:
        assert float((a[k] - b[k]).abs().max()) == 0.0, k
    # the base weights are those of the same seed
    cov_params = dict(cov.named_parameters())
    for n1, p1 in base.named_parameters():
        assert torch.equal(p1, cov_params[n1]), n1
    assert set(cov_params) - set(dict(base.named_parameters())) == {"encoder.h0_weight", "encoder.h0_bias"}


@pytest.mark.parametrize("cov_type,base_type", PAIRS)
def test_sampling_is_identical_to_the_base_model_at_zero_projection(cov_type, base_type):
    base, cov = helper_model(base_type).eval(), helper_model(cov_type).eval()
    h = MVEventData(torch.tensor([0.0, 0.5]), torch.tensor([0, 1]), covariates={"x": torch.tensor([2.0]), "g": torch.tensor([1.0])}, T_obs=0.6)
    h_bare = MVEventData(h.time_points, h.event_types, T_obs=0.6)
    with torch.no_grad():
        a = cov.sample(h, num_steps=6, rng=11).sequence
        b = base.sample(h_bare, num_steps=6, rng=11).sequence
    assert torch.equal(a.time_points, b.time_points) and torch.equal(a.event_types, b.event_types)


@pytest.mark.parametrize("cov_type,_", PAIRS)
def test_covariates_change_the_outputs_and_permutation_matters(cov_type, _):
    model = _activate(helper_model(cov_type))
    batch = _batch()
    with torch.no_grad():
        ll = model.likelihood(batch)
        assert not torch.allclose(ll, model.likelihood(_batch(with_cov=False)))
        perm = BatchedMVEventData(
            mv_events=[
                MVEventData(s.time_points, s.event_types, covariates=batch.to_sequences()[(i + 1) % 3].covariates, T_obs=s.T_obs)
                for i, s in enumerate(batch.to_sequences())
            ]
        )
        assert not torch.allclose(ll, model.likelihood(perm))


@pytest.mark.parametrize("cov_type,_", PAIRS)
def test_gradient_reaches_the_projection_from_zero(cov_type, _):
    model = helper_model(cov_type).train()
    model.loss(_batch()).sum().backward()
    assert float(model.encoder.h0_weight.grad.abs().sum()) > 0
    assert float(model.encoder.h0_bias.grad.abs().sum()) > 0


@pytest.mark.parametrize("cov_type,_", PAIRS)
def test_sampling_carries_the_covariates(cov_type, _):
    model = _activate(helper_model(cov_type), std=1.0)
    mk = lambda cov: MVEventData(torch.tensor([0.0, 0.5]), torch.tensor([0, 1]), covariates=cov, T_obs=0.6)
    with torch.no_grad():
        draw = lambda h: model.sample(h, num_steps=8, rng=5).sequence.time_points
        ref = draw(mk(None))
        zero = draw(mk({"x": torch.tensor([0.0]), "g": torch.tensor([0.0])}))
        other = draw(mk({"x": torch.tensor([2.0]), "g": torch.tensor([2.0])}))
    assert torch.equal(ref, zero)
    assert other.shape != ref.shape or not torch.allclose(other, ref)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("cov_type,_", PAIRS[:1])  # single_pass needs an intensity-based model
def test_single_pass_matches_per_prefix_with_covariates(cov_type, _):
    model = _activate(helper_model(cov_type))
    data = _batch().to_sequences()
    keys = ["joint_ll", "marginal_time_ll", "cond_type_ll", "num_predictions"]
    a = evaluate_tpp(model, data, compute_marginals=False, method="per_prefix")
    b = evaluate_tpp(model, data, compute_marginals=False, method="single_pass")
    for k in keys:
        assert b[k] == pytest.approx(a[k], abs=1e-5), k
    bare = [MVEventData(s.time_points, s.event_types, T_obs=s.T_obs) for s in data]
    assert evaluate_tpp(model, bare, compute_marginals=False, method="per_prefix")["joint_ll"] != a["joint_ll"]


@pytest.mark.parametrize("has_origin", [False, True])
@pytest.mark.parametrize("make", [lambda e: encoder_model(e, "rmtpp", seed=0), lambda e: IntensityFreeProcess(e, seed=0)], ids=["rmtpp", "intensity_free"])
def test_origin_column_is_the_last_layer_initial_state(make, has_origin):
    enc = CovariateEncoder([CovariateField("x")], standardize=False)
    gru = GRUEncoder(2, n_embd=8, num_layers=2, has_origin=has_origin, covariates=enc)
    with torch.no_grad():
        gru.h0_weight.normal_()
        gru.h0_bias.normal_(std=0.1)
    batch = BatchedMVEventData(
        mv_events=[MVEventData(torch.tensor([0.5, 1.0]), torch.tensor([0, 1]), covariates={"x": torch.tensor([v])}, T_obs=2.0) for v in (0.5, -1.0)]
    )
    out = gru(batch)
    if has_origin:
        z = torch.tensor([[0.5], [-1.0]])
        h0 = torch.tanh(z @ gru.h0_weight.t() + gru.h0_bias).view(2, 2, 8)[:, -1]
        assert torch.allclose(out[:, 0], h0, atol=1e-6)
        assert out.shape[1] == 3
        empty = gru(BatchedMVEventData(mv_events=[MVEventData(torch.zeros(0), torch.zeros(0, dtype=torch.long), covariates={"x": torch.tensor([0.5])}, T_obs=1.0)]))
        assert torch.allclose(empty[0, 0], h0[0], atol=1e-6)
    else:
        assert out.shape[1] == 2
    model = make(gru).eval()
    assert torch.isfinite(model.likelihood(batch)).all()


@pytest.mark.parametrize("cov_type,_", PAIRS)
def test_checkpoint_round_trip_is_exact(cov_type, _, tmp_path):
    seqs = _batch().to_sequences()
    stats = DatasetStats.from_sequences(seqs, D=2)
    model = _activate(create_model(cov_type, D=2, arch=ARCH, seed=0, dataset_stats=stats))
    path = save_model(tmp_path / "m.pt", model)
    loaded = load_model(path).eval()
    for k, v in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v), k
    batch = _batch()
    with torch.no_grad():
        assert float((model.likelihood(batch) - loaded.likelihood(batch)).abs().max()) == 0.0
    assert float(loaded.encoder.covariates.mean_x) == pytest.approx(float(stats.covariate_mean["x"]))


def test_registry_entries_are_experimental():
    from torchpp.training.registry import MODEL_REGISTRY

    assert MODEL_REGISTRY["cov_rmtpp"].experimental and MODEL_REGISTRY["cov_intensity_free"].experimental
    with pytest.raises(ValueError, match="gru"):
        create_model("cov_intensity_free", D=2, arch={**ARCH, "encoder": {"type": "transformer"}})


# ---------------------------------------------------------------------------------------------
# synthetic task: the next-event rate depends on a binary covariate
# ---------------------------------------------------------------------------------------------


def _make_data(n, rng, rates=(0.4, 2.5), n_events=3):
    out = []
    for _ in range(n):
        g = int(rng.integers(2))
        gaps = rng.exponential(1.0 / rates[g], size=n_events)
        t = np.cumsum(gaps)
        out.append(MVEventData(torch.tensor(t, dtype=torch.float32), torch.zeros(n_events, dtype=torch.long), covariates={"g": torch.tensor([float(g)])}, T_obs=float(t[-1])))
    return out


def _fit(model, train, steps=120, lr=1e-2):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    batch = BatchedMVEventData(mv_events=train)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        model.loss(batch).mean().backward()
        opt.step()
    return model.eval()


def _test_ll(model, seqs):
    with torch.no_grad():
        return float(model.likelihood(BatchedMVEventData(mv_events=seqs)).mean())


def _synthetic_models(cov_type, base_type):
    enc_fields = [CovariateField("g", "categorical", num_categories=2)]
    if cov_type == "cov_rmtpp":
        mk = lambda e: encoder_model(e, "rmtpp", seed=0)
    else:
        mk = lambda e: IntensityFreeProcess(e, num_mix_components=4, seed=0)
    cov = mk(GRUEncoder(1, n_embd=16, num_layers=1, covariates=CovariateEncoder(enc_fields)))
    base = mk(GRUEncoder(1, n_embd=16, num_layers=1))
    return cov, base


@pytest.mark.parametrize("cov_type,base_type", PAIRS)
def test_covariate_model_beats_the_base_model_and_permuting_removes_the_gain(cov_type, base_type):
    rng = np.random.default_rng(0)
    train, test = _make_data(300, rng), _make_data(300, rng)
    torch.manual_seed(0)
    cov, base = _synthetic_models(cov_type, base_type)
    _fit(cov, train)
    _fit(base, train)
    ll_cov, ll_base = _test_ll(cov, test), _test_ll(base, test)
    shuffled_g = rng.permutation([int(s.covariates["g"]) for s in test])
    permuted = [MVEventData(s.time_points, s.event_types, covariates={"g": torch.tensor([float(g)])}, T_obs=s.T_obs) for s, g in zip(test, shuffled_g)]
    ll_perm = _test_ll(cov, permuted)
    print(f"{cov_type}: cov {ll_cov:.4f} base {ll_base:.4f} permuted {ll_perm:.4f}")
    assert ll_cov > ll_base + 0.15
    assert ll_perm < ll_base + 0.05 and ll_perm < ll_cov - 0.15


# ---------------------------------------------------------------------------------------------
# cache scope and checkpoint warning
# ---------------------------------------------------------------------------------------------


def test_conditioned_on_tracks_in_place_covariate_edits():
    model = _activate(helper_model("cov_rmtpp"))
    calls = []
    model.encoder.register_forward_hook(lambda *_: calls.append(1))
    batch = _batch()
    with torch.no_grad(), model.conditioned_on(batch):
        a = model.likelihood(batch)
        model.likelihood(batch)
        assert len(calls) == 1  # unchanged batch: one shared encoder pass
        batch.covariates["x"].add_(1.0)
        b = model.likelihood(batch)
        assert len(calls) == 2
    assert not torch.allclose(a, b)
    with torch.no_grad():
        assert torch.equal(b, model.likelihood(batch))


def test_loading_a_covariate_checkpoint_does_not_warn(tmp_path):
    import warnings

    stats = DatasetStats.from_sequences(_batch().to_sequences(), D=2)
    path = save_model(tmp_path / "m.pt", create_model("cov_rmtpp", D=2, arch=ARCH, seed=0, dataset_stats=stats))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = load_model(path)
    assert float(loaded.encoder.covariates.mean_x) == pytest.approx(float(stats.covariate_mean["x"]))

"""The per-call cache scope never returns a value computed under a different state."""

import pytest
import torch

import torchpp as t
from torchpp import BatchedMVEventData, MVEventData
from torchpp.utils import cache_scope as cs

D = 3
MODELS = ["neural_spline", "thp", "nhp", "intensity_free", "inhibitive_spline_mlpspline_hawkes"]


def _batch():
    seqs = [
        MVEventData(torch.tensor([0.2, 0.6, 1.3, 2.0]), torch.tensor([0, 1, 2, 0]), T_obs=2.4),
        MVEventData(torch.tensor([0.5, 0.9]), torch.tensor([2, 1]), T_obs=1.5),
    ]
    return BatchedMVEventData.from_sequences(seqs)


def _model(model_type):
    torch.manual_seed(0)
    model = t.create_model(model_type, D=D, seed=0)
    model.eval()
    return model


def _ll(model, batch):
    torch.manual_seed(1)  # Monte-Carlo integration nodes of some models
    return model.likelihood(batch)


@pytest.mark.parametrize("model_type", MODELS)
def test_in_place_change_of_the_batch_is_not_served_stale(model_type):
    model, batch = _model(model_type), _batch()
    with torch.no_grad(), model.conditioned_on(batch):
        _ll(model, batch)
        batch.time_points.mul_(0.8)  # stays inside the observation window
        inside = _ll(model, batch)
    with torch.no_grad():
        fresh = _ll(model, batch)
    assert torch.equal(inside, fresh)


@pytest.mark.parametrize("model_type", MODELS)
def test_train_eval_switch_and_weight_update_are_not_served_stale(model_type):
    model, batch = _model(model_type), _batch()
    with torch.no_grad(), model.conditioned_on(batch):
        _ll(model, batch)
        for p in model.parameters():
            p.add_(0.01)
        after_update = _ll(model, batch)
        model.train()
        torch.manual_seed(2)
        train_mode = model.likelihood(batch)
    with torch.no_grad():
        model.eval()
        fresh_update = _ll(model, batch)
        model.train()
        torch.manual_seed(2)
        fresh_train = model.likelihood(batch)
    assert torch.equal(after_update, fresh_update)
    assert torch.equal(train_mode, fresh_train)


@pytest.mark.parametrize("model_type", MODELS)
def test_no_grad_then_grad_keeps_the_graph(model_type):
    model, batch = _model(model_type), _batch()
    with model.conditioned_on(batch):
        with torch.no_grad():
            _ll(model, batch)
        ll = _ll(model, batch)
    assert ll.requires_grad
    ll.sum().backward()


def test_sample_keeps_the_scope_small():
    model = _model("neural_spline")
    seq = MVEventData(torch.tensor([0.2, 0.6]), torch.tensor([0, 1]))
    sizes = []
    original = cs.CacheScope.get_or_compute

    def spy(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        sizes.append(len(self._store))
        return out

    cs.CacheScope.get_or_compute = spy
    try:
        with torch.no_grad():
            model.sample(seq, num_steps=30, rng=0)
    finally:
        cs.CacheScope.get_or_compute = original
    assert max(sizes) < 15  # bounded per step, not growing with the number of steps


@pytest.mark.parametrize("model_type", MODELS)
def test_reassigned_field_and_buffer_change_are_not_served_stale(model_type):
    """A new tensor in a batch field, or an edited buffer, computes a fresh value."""
    model, batch = _model(model_type), _batch()
    with torch.no_grad(), model.conditioned_on(batch):
        _ll(model, batch)
        batch["time_points"] = batch.time_points * 0.8  # reassigned, not edited in place
        reassigned = _ll(model, batch)
        model.time_scale.fill_(2.0)
        rescaled = _ll(model, batch)
    with torch.no_grad():
        fresh_rescaled = _ll(model, batch)
        model.time_scale.fill_(1.0)
        fresh_reassigned = _ll(model, batch)
    assert torch.equal(reassigned, fresh_reassigned)
    assert torch.equal(rescaled, fresh_rescaled)


def test_replaced_covariate_tensor_stays_alive_while_the_scope_is_open():
    import gc
    import weakref

    seq = MVEventData(torch.tensor([0.5, 1.0]), torch.tensor([0, 1]), covariates={"x": torch.tensor([0.0])})
    scope = cs.CacheScope()
    owner = torch.nn.Linear(1, 1)
    old = weakref.ref(seq.covariates["x"])
    scope.get_or_compute(owner, "tag", seq, lambda: 1)
    seq.covariates["x"] = torch.tensor([3.0])
    gc.collect()
    assert old() is not None  # a freed tensor could hand its id to the next one and match a stale key


def test_covariate_sweep_inside_conditioned_on_matches_uncached_values():
    from tests.helpers import _BUILDERS

    model = _BUILDERS["cov_rmtpp"](3, 0, False).eval()
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    seq = MVEventData(
        torch.tensor([0.5, 1.0, 2.0]), torch.tensor([0, 1, 2]), covariates={"x": torch.tensor([0.0]), "g": torch.tensor([1.0])}
    )
    tt = torch.tensor([2.5])
    values = [0.0, 3.0, -3.0, 5.0]
    with torch.no_grad():
        ref = {}
        for v in values:
            seq.covariates["x"] = torch.tensor([v])
            ref[v] = model.intensity(tt, seq).sum().item()
        with model.conditioned_on(seq):
            for v in values * 10:
                seq.covariates["x"] = torch.tensor([v])
                assert model.intensity(tt, seq).sum().item() == pytest.approx(ref[v], abs=1e-6)

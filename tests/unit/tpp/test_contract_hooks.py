"""The public contract is defined once on the family bases; models implement hooks."""

from abc import abstractmethod

import pytest
import torch

import torchpp as t
from torchpp.tpp.base_tpp import _CONTRACT_METHODS, DensityBasedTPP, IntensityBasedTPP
from torchpp.training.registry import MODEL_REGISTRY


def _seq(times, types, T_obs=None):
    return t.MVEventData(torch.tensor(times, dtype=torch.float64), torch.tensor(types), T_obs=T_obs)


def test_overriding_a_public_method_is_rejected_with_the_hook_name():
    with pytest.raises(TypeError, match=r"overrides the public method 'sample'.*_sample_inversion"):

        class MyPoisson(t.PoissonProcess):
            def sample(self, ts=None, num_steps=1, rng=None, sampling_config=None):
                return None

    with pytest.raises(TypeError, match=r"'intensity'.*_intensities_at_queries"):

        class MyModel(IntensityBasedTPP):
            def intensity(self, t, ts):
                return t

            def _intensities_at_queries(self, query_times, ts):
                return query_times


def test_a_mixin_cannot_replace_a_public_method():
    class Mixin:
        def intensity(self, t, ts):
            return t

    with pytest.raises(TypeError, match=r"through .*Mixin.*'intensity'"):

        class Patched(Mixin, t.PoissonProcess):
            pass


def test_a_new_family_base_may_define_the_contract():
    class MyFamily(IntensityBasedTPP):
        _defines_contract = "all"

        def intensity(self, t, ts):
            return t

        @abstractmethod
        def _my_hook(self): ...

    assert "intensity" in MyFamily.__dict__


def test_registered_models_only_define_contract_methods_on_the_owners():
    for spec in MODEL_REGISTRY.values():
        for cls in spec.cls.__mro__:
            if not cls.__module__.startswith("torchpp"):
                continue
            owned = cls.__dict__.get("_defines_contract", ())
            defined = _CONTRACT_METHODS & set(cls.__dict__)
            assert owned == "all" or defined <= set(owned), (cls.__qualname__, defined)


def test_validation_switch_skips_value_checks_only():
    m = t.create_model("poisson", 2, seed=0)
    s = _seq([0.2, 0.5], [0, 1], T_obs=1.0)
    with pytest.raises(ValueError, match="t >= T_obs"):
        m.density_joint(torch.tensor([0.8]), s)
    assert t.is_validating()
    with t.validation(False):
        assert not t.is_validating()
        out = m.density_joint(torch.tensor([0.8]), s)  # no check, no host sync
        assert out.shape == (1, 2)
    assert t.is_validating()  # restored


def test_event_type_check_is_a_value_check():
    m = t.create_model("poisson", 2, seed=0)
    bad = _seq([0.2, 0.4], [0, 3])
    with pytest.raises(ValueError, match="out of range"):
        m.likelihood(bad)
    with t.validation(False):
        with pytest.raises(Exception):  # no friendly message; the index itself fails
            m.likelihood(bad)


def test_fit_checks_all_training_and_validation_data_once_and_restores_the_switch():
    m = t.create_model("poisson", 2, seed=0)
    good = [_seq([0.2, 0.4], [0, 1])] * 4
    cfg = t.training.default_fit_config(num_steps=2, learning_rate=1e-2, eval_freq=100, batch_size=2)
    bad_last = good + [_seq([0.2, 0.4], [0, 3])]  # a later item, never in the first batch
    with pytest.raises(ValueError, match=r"train item 4: event types must lie in \[0, 2\)"):
        t.fit(m, bad_last, None, cfg, device="cpu")
    assert t.is_validating()
    with pytest.raises(ValueError, match=r"val item 1: event types"):
        t.fit(m, good, [good[0], _seq([0.2, 0.4], [2, 1])], cfg, device="cpu")
    t.fit(m, good, good, cfg, device="cpu")
    assert t.is_validating()


def test_density_family_hooks():
    m = t.create_model("intensity_free", 2, seed=0)
    m.eval()
    m.time_scale.fill_(2.5)
    batch = t.BatchedMVEventData.from_sequences([_seq([0.2, 0.5, 0.9], [0, 1, 0])])
    with torch.no_grad():
        mean = m.time_mean(batch)
        hook = m._time_mean_scaled(m._scaled_ts(batch)) * m.time_scale
    assert torch.equal(mean, hook)

    class NoHazard(DensityBasedTPP):
        def _log_density_time_given_mark(self, t, ts): ...
        def _log_survival_time_given_mark(self, t, ts): ...
        def _log_prob_mark(self, ts): ...
        def _event_log_density_sum(self, ts): ...
        def _draw_next(self, ts_current, rng): ...
        def _time_mean_scaled(self, ts): ...

    with pytest.raises(NotImplementedError, match="no diagnostic hazard"):
        NoHazard(D=2).intensity(torch.tensor([0.5]), batch.to_sequences()[0])


def test_default_seed_of_a_constructor_seeds_the_initialisation():
    """A constructor declaring ``seed=42`` is initialised from it when the argument is omitted."""
    import torch.nn as nn

    from torchpp.tpp._contract import _seeded_constructor

    class _Tiny(nn.Module):
        @_seeded_constructor
        def __init__(self, n=4, seed=42):
            super().__init__()
            self.lin = nn.Linear(n, n)

    torch.manual_seed(1)
    a = _Tiny()
    torch.manual_seed(2)
    b = _Tiny()
    torch.manual_seed(3)
    c = _Tiny(seed=42)
    torch.manual_seed(3)
    d = _Tiny(seed=7)
    assert torch.equal(a.lin.weight, b.lin.weight)
    assert torch.equal(a.lin.weight, c.lin.weight)
    assert not torch.equal(a.lin.weight, d.lin.weight)

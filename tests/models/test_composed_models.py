"""Models composed by hand from components: ``BaselineTPP(baseline=...)`` and the shared seed helper."""

import pytest
import torch

from torchpp.modules.intensity import ConstantBaselineModule, SplineBaselineModule
from torchpp.tpp.baseline import BaselineTPP, PoissonProcess, SplinePoissonProcess
from torchpp.training.registry import BuildContext
from torchpp.utils.event_data import BatchedMVEventData, MVEventData
from torchpp.utils.init_record import decode_init, encode_init

pytestmark = pytest.mark.unit

D = 3


def _batch():
    seqs = [
        MVEventData(torch.tensor([0.4, 1.1, 1.3], dtype=torch.float64), torch.tensor([0, 1, 2]), T_obs=2.0),
        MVEventData(torch.tensor([0.7], dtype=torch.float64), torch.tensor([1]), T_obs=2.0),
    ]
    return BatchedMVEventData.from_sequences(seqs)


def test_baseline_tpp_from_module_equals_named_class():
    named = SplinePoissonProcess(D, baseline_num_knots=4, baseline_delta_t=0.5, seed=3).double()
    composed = BaselineTPP(baseline=SplineBaselineModule(D, 4, 0.5, seed=3), seed=3).double()
    ts = _batch()
    assert torch.equal(composed.likelihood(ts), named.likelihood(ts))
    assert composed.D == D
    assert sorted(composed.state_dict()) == sorted(named.state_dict())


def test_baseline_tpp_flags_follow_the_module():
    assert BaselineTPP(baseline=ConstantBaselineModule(D, seed=0))._smooth_in_time


def test_baseline_tpp_checks_dimensions():
    with pytest.raises(ValueError, match="D"):
        BaselineTPP(D + 1, baseline=ConstantBaselineModule(D, seed=0))
    with pytest.raises(ValueError, match="Either D or baseline"):
        BaselineTPP()


def test_baseline_tpp_records_its_module_for_checkpoints():
    model = BaselineTPP(baseline=ConstantBaselineModule(D, seed=1), seed=1)
    args = decode_init(encode_init(model._init_args))
    rebuilt = BaselineTPP(**args)
    assert torch.equal(rebuilt.baseline.transform_params()[0], model.baseline.transform_params()[0])


def test_named_poisson_still_builds_with_seed():
    a = PoissonProcess(D, seed=5)
    b = PoissonProcess(D, seed=5)
    assert torch.equal(a.baseline.transform_params()[0], b.baseline.transform_params()[0])


def test_kernel_seed_is_next_to_the_baseline_seed():
    assert BuildContext(D, None, {"seed": 4}).kernel_seed == 5
    assert BuildContext(D, None, {}).kernel_seed is None

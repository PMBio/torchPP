"""``build_encoder``: one encoder constructor per encoder config class, used by the registry builders."""

import pytest
import torch

from torchpp.modules.covariates import CovariateEncoder, CovariateField
from torchpp.modules.nn.anhn import ANHNEncoder
from torchpp.modules.nn.attnhp import AttNHPEncoder
from torchpp.modules.nn.encoder import ContTimeLSTMEncoder, GRUEncoder, ODEEncoder
from torchpp.modules.nn.s2p2 import S2P2Encoder
from torchpp.modules.nn.sequence_encoders import LocalAttentionEncoder, MambaEncoder
from torchpp.modules.nn.transformer import TransformerEncoder
from torchpp.training import arch as A
from torchpp.training.registry import MODEL_REGISTRY, _ENCODER_BUILDERS, build_encoder
from torchpp.utils.seeding import seeded_init

pytestmark = pytest.mark.unit

CASES = [
    (A.GRUEncoderConfig(), GRUEncoder),
    (A.CTLSTMEncoderConfig(), ContTimeLSTMEncoder),
    (A.ODEEncoderConfig(), ODEEncoder),
    (A.S2P2EncoderConfig(), S2P2Encoder),
    (A.MambaEncoderConfig(), MambaEncoder),
    (A.LocalAttentionEncoderConfig(), LocalAttentionEncoder),
    (A.ANHNEncoderConfig(), ANHNEncoder),
    (A.AttNHPEncoderConfig(), AttNHPEncoder),
    (A.TransformerEncoderConfig(), TransformerEncoder),
    (A.IntensityFreeEncoderConfig(type="gru"), GRUEncoder),
    (A.IntensityFreeEncoderConfig(type="transformer"), TransformerEncoder),
]


@pytest.mark.parametrize("cfg,cls", CASES, ids=lambda x: getattr(x, "__name__", type(x).__name__))
def test_build_encoder_returns_the_encoder_of_the_config(cfg, cls):
    enc = build_encoder(cfg, 3, False)
    assert isinstance(enc, cls) and enc.num_event_types == 3


def test_build_encoder_is_deterministic_under_seeded_init():
    cfg = A.GRUEncoderConfig()
    with seeded_init(7):
        a = build_encoder(cfg, 3, False)
    with seeded_init(7):
        b = build_encoder(cfg, 3, False)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_origin_flag_reaches_the_encoder_except_for_anhn():
    assert build_encoder(A.GRUEncoderConfig(), 3, True).has_origin
    assert not build_encoder(A.ANHNEncoderConfig(), 3, True).has_origin


def test_covariates_only_for_the_gru_encoder():
    cov = CovariateEncoder([CovariateField(name="age", kind="numeric")])
    assert build_encoder(A.GRUEncoderConfig(), 3, False, covariates=cov).covariates is cov
    with pytest.raises(ValueError, match="no covariates"):
        build_encoder(A.IntensityFreeEncoderConfig(type="transformer"), 3, False, covariates=cov)


def test_unknown_config_is_rejected():
    with pytest.raises(ValueError, match="No encoder is registered"):
        build_encoder(object(), 3, False)


def test_unknown_encoder_type_lists_the_choices():
    with pytest.raises(ValueError, match=r"\['gru', 'transformer'\]"):
        build_encoder(A.IntensityFreeEncoderConfig(type="lstm"), 3, False)


@pytest.mark.parametrize("cfg", [A.CTLSTMEncoderConfig(), A.ODEEncoderConfig(), A.MambaEncoderConfig(), A.ANHNEncoderConfig()])
def test_covariates_are_rejected_by_encoders_that_cannot_use_them(cfg):
    cov = CovariateEncoder([CovariateField(name="age", kind="numeric")])
    with pytest.raises(ValueError, match="no covariates"):
        build_encoder(cfg, 3, False, covariates=cov)


def test_every_registered_encoder_config_has_a_builder():
    for spec in MODEL_REGISTRY.values():
        enc = getattr(spec.config_cls(), "encoder", None)
        if enc is not None:
            assert any(k in _ENCODER_BUILDERS for k in type(enc).__mro__), spec.config_cls

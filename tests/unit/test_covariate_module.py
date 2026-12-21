"""CovariateEncoder, CovariateBaseline and the covariate statistics of DatasetStats."""

import pytest
import torch

from torchpp.modules.covariates import CovariateBaseline, CovariateEncoder, CovariateField
from torchpp.modules.intensity import ConstantBaselineModule, ConstantBaselineParams
from torchpp.training.training_helpers import _dataset_stats_from_state, _dataset_stats_to_state
from torchpp.utils.event_data import BatchedMVEventData, DatasetStats, MVEventData

pytestmark = pytest.mark.unit

DT = torch.float64
FIELDS = [CovariateField("age", "numeric"), CovariateField("sex", "categorical", num_categories=3)]


def _seq(times, types, age, sex, T=3.0):
    return MVEventData(
        torch.tensor(times, dtype=DT),
        torch.tensor(types),
        covariates={"age": torch.tensor([age], dtype=DT), "sex": torch.tensor([float(sex)], dtype=DT)},
        T_obs=T,
    )


def _batch():
    return BatchedMVEventData(
        mv_events=[_seq([0.5, 1.0], [0, 1], 60.0, 2), _seq([0.7], [1], 40.0, 0), _seq([0.2, 0.4, 2.5], [1, 1, 0], 50.0, 1)]
    )


# --- encoder -----------------------------------------------------------------------------------


def test_out_dim_and_columns():
    enc = CovariateEncoder(FIELDS)
    assert enc.out_dim == 1 + 2
    assert enc.column_names() == ["age", "sex=1", "sex=2"]
    onehot = CovariateEncoder(FIELDS, categorical_coding="onehot")
    assert onehot.out_dim == 1 + 3


def test_none_gives_reference_subject():
    out = CovariateEncoder(FIELDS)(None, 4, "cpu", DT)
    assert out.shape == (4, 3) and out.dtype == DT and bool((out == 0).all())


def test_forward_values_and_standardisation_buffers():
    enc = CovariateEncoder(FIELDS)
    enc.fit_standardization(_seqs := [_seq([1.0], [0], a, s) for a, s in [(40, 0), (50, 1), (60, 2)]])
    assert {"mean_age", "std_age"} <= set(enc.state_dict())
    mean, std = 50.0, (200.0 / 3) ** 0.5
    x = enc(_batch().covariates, 3, "cpu", DT)
    expect_age = torch.tensor([60.0, 40.0, 50.0], dtype=DT)
    assert torch.allclose(x[:, 0], (expect_age - mean) / std)
    assert x[:, 1:].tolist() == [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]
    assert len(_seqs) == 3


def test_fit_from_dataset_stats_equals_fit_from_sequences():
    seqs = [_seq([1.0], [0], a, 0) for a in (1.0, 2.0, 6.0)]
    stats = DatasetStats.from_sequences(seqs, D=2)
    a, b = CovariateEncoder(FIELDS), CovariateEncoder(FIELDS)
    a.fit_standardization(stats)
    b.fit_standardization(seqs)
    assert torch.equal(a.mean_age, b.mean_age) and torch.equal(a.std_age, b.std_age)


def test_std_floor_for_constant_covariate():
    enc = CovariateEncoder(FIELDS).fit_standardization([_seq([1.0], [0], 5.0, 0)] * 3)
    assert float(enc.std_age) == pytest.approx(1e-6)


def test_missing_configured_key_raises_keyerror():
    enc = CovariateEncoder(FIELDS)
    other = BatchedMVEventData(
        mv_events=[MVEventData(torch.tensor([1.0]), torch.tensor([0]), covariates={"age": torch.tensor([1.0])})]
    )
    with pytest.raises(KeyError, match="sex"):
        enc(other.covariates, 1, "cpu", torch.float32)


def test_nan_numeric_error_vs_zero():
    cov = BatchedMVEventData(
        mv_events=[_seq([1.0], [0], float("nan"), 1), _seq([1.0], [0], 3.0, 1)]
    ).covariates
    with pytest.raises(ValueError, match="age"):
        CovariateEncoder(FIELDS)(cov, 2, "cpu", DT)
    enc = CovariateEncoder(FIELDS, missing="zero").fit_standardization([_seq([1.0], [0], 3.0, 1), _seq([1.0], [0], 5.0, 1)])
    x = enc(cov, 2, "cpu", DT)
    assert float(x[0, 0]) == 0.0 and float(x[1, 0]) == pytest.approx(-1.0)


def test_categorical_cast_and_range_check():
    enc = CovariateEncoder(FIELDS)
    bad = BatchedMVEventData(mv_events=[_seq([1.0], [0], 1.0, 3)]).covariates
    with pytest.raises(ValueError, match="outside"):
        enc(bad, 1, "cpu", DT)
    frac = BatchedMVEventData(mv_events=[_seq([1.0], [0], 1.0, 1)]).covariates
    frac["sex"] = torch.tensor([[1.5]], dtype=DT)
    with pytest.raises(ValueError, match="integer"):
        enc(frac, 1, "cpu", DT)


def test_missing_category_is_reference_with_zero_policy():
    cov = BatchedMVEventData(mv_events=[_seq([1.0], [0], 1.0, 1)]).covariates
    cov["sex"] = torch.tensor([[float("nan")]], dtype=DT)
    x = CovariateEncoder(FIELDS, missing="zero")(cov, 1, "cpu", DT)
    assert x[0, 1:].tolist() == [0.0, 0.0]


# --- baseline ----------------------------------------------------------------------------------


def _baseline(beta=None, D=2):
    base = ConstantBaselineModule(D, ConstantBaselineParams(mu=torch.tensor([0.7, 1.3], dtype=DT)))
    mod = CovariateBaseline(base, CovariateEncoder(FIELDS)).to(DT)
    if beta is not None:
        with torch.no_grad():
            mod.beta.copy_(beta)
    return mod


def test_all_entry_points_scale_by_exp_x_beta():
    torch.manual_seed(0)
    mod = _baseline(torch.randn(3, 2, dtype=DT) * 0.5)
    ts = _batch()
    x = mod.covariates(ts.covariates, 3, "cpu", DT)
    f = (x @ mod.beta).exp()  # (B, D)
    mu = mod.base.transform_params()[0]
    T = torch.tensor([[1.0, 2.0], [0.5, 0.5], [3.0, 1.0]], dtype=DT)
    q = torch.rand(3, 4, dtype=DT) * 3
    assert torch.allclose(mod.intensity(torch.ones(3, dtype=DT), ts), mu * f)
    assert torch.allclose(mod.intensities_at_queries(q, ts), (mu * f)[:, None, :].expand(3, 4, 2))
    assert torch.allclose(mod._cumulative_intensity(T, ts), mu * f * T)
    assert torch.allclose(mod.cumulative_intensity(T, ts), mu * f * T)
    assert torch.allclose(mod.cumulative_intensity(T[:, 0], ts), mu * f * T[:, :1])
    assert torch.allclose(mod.cumulative_intensity_at(q, ts), mu * f[:, None, :] * q[..., None])
    ev = mod.event_intensities(ts)
    manual = torch.zeros_like(ev)
    for b, seq in enumerate(ts.to_sequences()):
        for i, k in enumerate(seq.event_types.tolist()):
            manual[b, i] = mu[k] * f[b, k]
    assert torch.allclose(ev, manual)


def test_zero_beta_and_absent_covariates_equal_base_exactly():
    mod = _baseline()
    ts = _batch()
    bare = BatchedMVEventData(mv_events=[MVEventData(s.time_points, s.event_types, T_obs=3.0) for s in ts.to_sequences()])
    T = torch.tensor([[1.0, 2.0], [0.5, 0.5], [3.0, 1.0]], dtype=DT)
    for batch in (ts, bare):
        assert torch.equal(mod._cumulative_intensity(T, batch), mod.base._cumulative_intensity(T, batch))
        assert torch.equal(mod.event_intensities(batch), mod.base.event_intensities(batch))
        assert torch.equal(mod.intensities_at_queries(T, batch), mod.base.intensities_at_queries(T, batch))
    # nonzero beta, no covariates: still the reference subject
    mod2 = _baseline(torch.ones(3, 2, dtype=DT))
    assert torch.equal(mod2._cumulative_intensity(T, bare), mod.base._cumulative_intensity(T, bare))


def test_intensity_requires_one_time_per_sequence():
    mod = _baseline()
    with pytest.raises(ValueError, match="one time per sequence"):
        mod.intensity(torch.ones(6, dtype=DT), _batch())


def test_transform_params_and_native_coefficients():
    beta = torch.tensor([[0.2, -0.1], [0.3, 0.4], [0.0, 0.5]], dtype=DT)
    mod = _baseline(beta)
    mod.covariates.fit_standardization([_seq([1.0], [0], a, 0) for a in (40.0, 50.0, 60.0)])
    params = mod.transform_params()
    assert len(params) == 2 and torch.allclose(params[1], beta.exp())
    native = mod.coefficients(native=True)
    std = float(mod.covariates.std_age)
    assert torch.allclose(native[0], beta[0] / std) and torch.equal(native[1:], beta[1:])
    assert torch.equal(mod.coefficients(native=False), beta)


def test_gradient_reaches_beta():
    mod = _baseline()
    ts = _batch()
    loss = mod.event_intensities(ts).sum() + mod._cumulative_intensity(torch.ones(3, 2, dtype=DT), ts).sum()
    loss.backward()
    assert mod.beta.grad is not None and float(mod.beta.grad.abs().sum()) > 0
    assert mod.base.mu.grad is not None


# --- statistics --------------------------------------------------------------------------------


def test_dataset_stats_covariate_moments_ignore_nan():
    seqs = [_seq([1.0], [0], 2.0, 0), _seq([1.0], [0], 4.0, 1), _seq([1.0], [0], float("nan"), 1)]
    s = DatasetStats.from_sequences(seqs, D=2)
    assert float(s.covariate_mean["age"]) == pytest.approx(3.0)
    assert float(s.covariate_std["age"]) == pytest.approx(1.0)
    assert DatasetStats.from_sequences([MVEventData(torch.tensor([1.0]), torch.tensor([0]))], D=2).covariate_mean is None
    r = s.rescale_time(2.0)
    assert torch.equal(r.covariate_mean["age"], s.covariate_mean["age"])
    back = _dataset_stats_from_state(_dataset_stats_to_state(s))
    assert torch.equal(back.covariate_std["age"], s.covariate_std["age"])


def test_missing_category_is_the_all_zero_row_in_both_codings():
    x = {"g": torch.tensor([[0.0], [float("nan")], [2.0]], dtype=DT)}
    field = [CovariateField("g", "categorical", num_categories=3)]
    ref = CovariateEncoder(field, missing="zero", categorical_coding="reference")(x, 3, "cpu", DT)
    hot = CovariateEncoder(field, missing="zero", categorical_coding="onehot")(x, 3, "cpu", DT)
    assert ref.tolist() == [[0, 0], [0, 0], [0, 1]]  # the missing row equals level 0
    assert hot.tolist() == [[1, 0, 0], [0, 0, 0], [0, 0, 1]]  # no level is active

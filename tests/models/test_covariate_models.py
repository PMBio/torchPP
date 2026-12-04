"""Covariate-aware models: construction, oracles, equivalences and robustness.

The models are Cox-type: ``mu_d(t | x) = mu_d(t) * exp(x . beta_d)`` on the baseline, so a
sequence without covariates (or ``beta = 0``) is the base model exactly.
"""

import math

import numpy as np
import pytest
import torch

from helpers import create_model as helper_model
from helpers import hawkes
from torchpp.modules.covariates import CovariateBaseline, CovariateEncoder, CovariateField
from torchpp.tpp import CIConfig, PoissonProcess, SamplingConfig
from torchpp.tpp.baseline import CovariatePoissonProcess
from torchpp.training import create_model, default_fit_config, fit
from torchpp.training.checkpoint import load_model, save_model
from torchpp.evaluation.next_event import evaluate_tpp
from torchpp.utils.event_data import BatchedMVEventData, DatasetStats, MVEventData

pytestmark = pytest.mark.unit

DT = torch.float64
COV_MODELS = ["cov_poisson", "cov_const_exp_hawkes"]
ARCH_NUMERIC = {"covariates": {"fields": [{"name": "x", "kind": "numeric"}], "standardize": False}}
ARCH_CAT = {"covariates": {"fields": [{"name": "g", "kind": "categorical", "num_categories": 2}]}}


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------


def _poisson_seq(rng, rate, T, cov):
    """An event of type 0 at time 0 (it conditions the process) and Poisson(rate) events on (0, T]."""
    n = rng.poisson(rate * T)
    times = np.sort(rng.uniform(0.0, T, size=n))
    return MVEventData(
        torch.tensor(np.concatenate([[0.0], times]), dtype=DT),
        torch.zeros(n + 1, dtype=torch.long),
        covariates=cov,
        T_obs=T,
    )


def _categorical_data(n_per_group=(60, 60), mu=0.8, beta=0.6, T=5.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for g, n in enumerate(n_per_group):
        rate = mu * math.exp(beta * g)
        out += [_poisson_seq(rng, rate, T, {"g": torch.tensor([float(g)], dtype=DT)}) for _ in range(n)]
    return out


def _numeric_data(n=300, mu=1.2, beta=0.4, T=8.0, seed=1):
    rng = np.random.default_rng(seed)
    xs = rng.normal(size=n)
    seqs = [_poisson_seq(rng, mu * math.exp(beta * x), T, {"x": torch.tensor([x], dtype=DT)}) for x in xs]
    return seqs, xs


def _lbfgs(num_steps=60):
    return default_fit_config(
        num_steps=num_steps, learning_rate=1.0, eval_freq=1, batch_size=64, optimizer="lbfgs", grad_clip=0.0
    )


def _fit_poisson(seqs, arch, steps=60):
    model = create_model("cov_poisson", D=1, arch=arch, seed=0, dataset_stats=None).double()
    fit(model, seqs, config=_lbfgs(steps), device="cpu")
    return model


def _small_batch(with_cov=True, scale=1.0):
    mk = lambda t, k, x, g: MVEventData(
        torch.tensor(t, dtype=DT) * scale,
        torch.tensor(k),
        covariates={"x": torch.tensor([x], dtype=DT), "g": torch.tensor([float(g)], dtype=DT)} if with_cov else None,
        T_obs=3.0 * scale,
    )
    return BatchedMVEventData(
        mv_events=[mk([0.4, 1.1, 2.0], [0, 1, 0], 0.7, 2), mk([0.3, 0.9], [1, 1], -1.2, 0), mk([0.6, 1.5, 2.2], [0, 0, 1], 0.1, 1)]
    )


def _const_exp_hawkes(D, seed=0, **kw):
    return hawkes(D, "const", "exp", seed=seed, **kw)


def _cov_const_exp_hawkes(D, covariates, seed=0, **kw):
    return hawkes(D, "cov_const", "exp", covariates=covariates, seed=seed, **kw)


def _cov_model(cls, D=2, beta_scale=0.0, seed=0, **kw):
    enc = CovariateEncoder([CovariateField("x"), CovariateField("g", "categorical", num_categories=3)])
    model = cls(D=D, covariates=enc, seed=seed, **kw).double()
    if beta_scale:
        torch.manual_seed(seed + 100)
        with torch.no_grad():
            model.baseline.beta.normal_(std=beta_scale)
    return model.eval()


# ---------------------------------------------------------------------------------------------
# registry and arch config
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", COV_MODELS)
def test_registry_builds_encoder_from_arch_and_stats(model_type):
    seqs = [
        MVEventData(
            torch.tensor([0.5, 1.5]), torch.tensor([0, 0]), covariates={"x": torch.tensor([v]), "g": torch.tensor([float(i % 2)])}, T_obs=2.0
        )
        for i, v in enumerate([10.0, 20.0, 30.0, 40.0])
    ]
    arch = {"covariates": {"fields": [{"name": "x"}, {"name": "g", "kind": "categorical", "num_categories": 2}]}}
    stats = DatasetStats.from_sequences(seqs, D=1)
    model = create_model(model_type, D=1, arch=arch, seed=0, dataset_stats=stats)
    enc = model.baseline.covariates
    assert enc.out_dim == 2 and enc.column_names() == ["x", "g=1"]
    assert float(enc.mean_x) == pytest.approx(25.0)
    assert float(enc.std_x) == pytest.approx(float(stats.covariate_std["x"]))
    with pytest.raises(ValueError, match="covariates"):
        create_model(model_type, D=1, arch={"covariates": {"bogus": 1}})


@pytest.mark.parametrize("model_type", COV_MODELS)
def test_registry_warns_when_standardisation_cannot_be_fitted(model_type):
    arch = {"covariates": {"fields": [{"name": "x"}]}}
    with pytest.warns(UserWarning, match="not standardised"):
        create_model(model_type, D=1, arch=arch, seed=0)
    bare = [MVEventData(torch.tensor([0.5]), torch.tensor([0]), T_obs=1.0)]
    with pytest.warns(UserWarning, match="no covariates"):
        create_model(model_type, D=1, arch=arch, seed=0, dataset_stats=DatasetStats.from_sequences(bare, D=1))
    with_cov = [MVEventData(torch.tensor([0.5]), torch.tensor([0]), covariates={"x": torch.tensor([3.0])}, T_obs=1.0)]
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        create_model(model_type, D=1, arch=arch, seed=0, dataset_stats=DatasetStats.from_sequences(with_cov, D=1))


@pytest.mark.parametrize("model_type", COV_MODELS)
def test_without_fields_the_model_is_the_base_model(model_type):
    model = helper_model(model_type, d=2)
    assert model.baseline.covariates.out_dim == 3
    batch = _small_batch(with_cov=False)
    base = helper_model("poisson" if model_type == "cov_poisson" else "const_exp_hawkes", d=2)
    batch = batch.to(next(model.parameters()).device)
    with torch.no_grad():
        assert torch.equal(model.likelihood(batch), base.likelihood(batch))


# ---------------------------------------------------------------------------------------------
# oracles
# ---------------------------------------------------------------------------------------------


def test_categorical_mle_matches_closed_form():
    seqs = _categorical_data()
    N = [0.0, 0.0]
    n = [0, 0]
    for s in seqs:
        g = int(s.covariates["g"])
        N[g] += len(s.time_points) - 1  # the event at 0 is not scored
        n[g] += 1
    T = 5.0
    mu_hat = N[0] / (n[0] * T)
    beta_hat = math.log(N[1] * n[0] / (N[0] * n[1]))
    model = _fit_poisson(seqs, ARCH_CAT)
    mu = float(model.baseline.base.transform_params()[0].detach())
    beta = float(model.baseline.beta.detach())
    assert abs(mu - mu_hat) < 1e-4
    assert abs(beta - beta_hat) < 1e-4


def test_numeric_coefficients_recovered_within_three_se():
    seqs, xs = _numeric_data()
    T = 8.0
    model = _fit_poisson(seqs, ARCH_NUMERIC)
    mu = float(model.baseline.base.transform_params()[0].detach())
    beta = float(model.baseline.beta.detach())
    mu0, beta0 = 1.2, 0.4
    lam = mu0 * np.exp(beta0 * xs) * T
    design = np.stack([np.ones_like(xs), xs], axis=1)  # parameters (log mu, beta)
    fisher = (design * lam[:, None]).T @ design
    se = np.sqrt(np.diag(np.linalg.inv(fisher)))
    assert abs(math.log(mu) - math.log(mu0)) < 3 * se[0]
    assert abs(beta - beta0) < 3 * se[1]


@pytest.mark.parametrize(
    "cls,base_cls",
    [(CovariatePoissonProcess, PoissonProcess), (_cov_const_exp_hawkes, _const_exp_hawkes)],
)
def test_absent_covariates_and_zero_beta_equal_base_model(cls, base_cls):
    batch, bare = _small_batch(), _small_batch(with_cov=False)
    base = base_cls(D=2, seed=0).double().eval()
    zero = _cov_model(cls)
    nonzero = _cov_model(cls, beta_scale=0.7)
    T = torch.tensor([3.0, 3.0, 3.0], dtype=DT)
    t = torch.tensor([2.5, 2.0, 2.9], dtype=DT)
    with torch.no_grad():
        for model, ts in [(zero, batch), (zero, bare), (nonzero, bare)]:
            assert float((model.likelihood(ts) - base.likelihood(ts)).abs().max()) == 0.0
            assert float((model.intensity(t, ts) - base.intensity(t, ts)).abs().max()) == 0.0
            assert float((model.cumulative_intensity(T, ts) - base.cumulative_intensity(T, ts)).abs().max()) == 0.0
    if cls is _cov_const_exp_hawkes:
        h = MVEventData(torch.tensor([0.0, 0.5], dtype=DT), torch.tensor([0, 1]), covariates={"x": torch.tensor([2.0], dtype=DT), "g": torch.tensor([1.0], dtype=DT)}, T_obs=0.6)
        for mode in ("inversion", "thinning"):
            cfg = SamplingConfig(mode=mode)
            a = zero.sample(h, num_steps=6, rng=11, sampling_config=cfg).sequence
            b = base.sample(MVEventData(h.time_points, h.event_types, T_obs=0.6), num_steps=6, rng=11, sampling_config=cfg).sequence
            assert torch.equal(a.time_points, b.time_points) and torch.equal(a.event_types, b.event_types)


@pytest.mark.parametrize("cls", [CovariatePoissonProcess, _cov_const_exp_hawkes])
def test_permuting_covariates_changes_per_sequence_ll_and_true_pairing_wins(cls):
    seqs = _categorical_data(n_per_group=(40, 40), beta=1.0, seed=3)
    # a model that knows the truth: only the g=1 level matters
    enc = CovariateEncoder([CovariateField("g", "categorical", num_categories=2)])
    model = cls(D=1, covariates=enc, seed=0).double().eval()
    with torch.no_grad():
        model.baseline.beta.fill_(1.0)
        model.baseline.base.mu.fill_(math.log(math.expm1(0.8)))  # softplus^-1(0.8)
        batch = BatchedMVEventData(mv_events=seqs)
        ll = model.likelihood(batch)
        perm = torch.roll(torch.arange(len(seqs)), 40)
        shuffled = BatchedMVEventData(
            mv_events=[
                MVEventData(s.time_points, s.event_types, covariates=seqs[int(j)].covariates, T_obs=s.T_obs) for s, j in zip(seqs, perm)
            ]
        )
        ll_perm = model.likelihood(shuffled)
    assert not torch.allclose(ll, ll_perm)
    assert float(ll.sum()) > float(ll_perm.sum())


@pytest.mark.parametrize("cls", [CovariatePoissonProcess, _cov_const_exp_hawkes])
def test_gradient_flows_to_beta_and_baseline(cls):
    model = _cov_model(cls, beta_scale=0.3).train()
    batch = _small_batch()
    model.loss(batch).sum().backward()
    assert float(model.baseline.beta.grad.abs().sum()) > 0
    assert float(model.baseline.base.mu.grad.abs().sum()) > 0


# ---------------------------------------------------------------------------------------------
# missing data
# ---------------------------------------------------------------------------------------------


def test_missing_data_behaviours_through_the_model():
    nan_batch = BatchedMVEventData(
        mv_events=[
            MVEventData(torch.tensor([0.4, 1.0], dtype=DT), torch.tensor([0, 1]), covariates={"x": torch.tensor([float("nan")], dtype=DT), "g": torch.tensor([1.0], dtype=DT)}, T_obs=2.0)
        ]
    )
    model = _cov_model(CovariatePoissonProcess, beta_scale=0.3)
    with pytest.raises(ValueError, match="NaN"):
        model.likelihood(nan_batch)
    enc = CovariateEncoder([CovariateField("x"), CovariateField("g", "categorical", num_categories=3)], missing="zero")
    zero_model = CovariatePoissonProcess(D=2, covariates=enc, seed=0).double().eval()
    assert torch.isfinite(zero_model.likelihood(nan_batch)).all()
    wrong_key = BatchedMVEventData(
        mv_events=[MVEventData(torch.tensor([0.4, 1.0], dtype=DT), torch.tensor([0, 1]), covariates={"x": torch.tensor([1.0], dtype=DT)}, T_obs=2.0)]
    )
    with pytest.raises(KeyError, match="g"):
        model.likelihood(wrong_key)


# ---------------------------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", COV_MODELS)
def test_checkpoint_round_trip_is_exact(model_type, tmp_path):
    arch = {"covariates": {"fields": [{"name": "x"}, {"name": "g", "kind": "categorical", "num_categories": 3}]}}
    seqs = [s for s in _small_batch().to_sequences()]
    stats = DatasetStats.from_sequences(seqs, D=2)
    model = create_model(model_type, D=2, arch=arch, seed=0, dataset_stats=stats).eval()  # checkpoints load as float32
    with torch.no_grad():
        model.baseline.beta.normal_(std=0.5)
    path = save_model(tmp_path / "m.pt", model)
    loaded = load_model(path).eval()
    assert isinstance(loaded.baseline, CovariateBaseline)
    for k, v in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v), k
    batch = _small_batch()
    with torch.no_grad():
        assert float((model.likelihood(batch) - loaded.likelihood(batch)).abs().max()) == 0.0


# ---------------------------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["inversion", "thinning"])
def test_exp_beta_shifts_the_expected_count(mode):
    mu, beta, horizon, draws = 1.0, 0.7, 3.0, 400
    enc = CovariateEncoder([CovariateField("x")], standardize=False)
    model = CovariatePoissonProcess(
        D=1, covariates=enc, seed=0
    ).double().eval()
    with torch.no_grad():
        model.baseline.base.mu.fill_(math.log(math.expm1(mu)))
        model.baseline.beta.fill_(beta)
    means = {}
    for x in (0.0, 1.0):
        hist = MVEventData(torch.zeros(1, dtype=DT), torch.zeros(1, dtype=torch.long), covariates={"x": torch.tensor([x], dtype=DT)}, T_obs=0.0)
        counts = [
            len(model.sample(hist, num_steps=500, rng=1000 * int(x) + s, t_max=horizon, sampling_config=SamplingConfig(mode=mode)).sequence.time_points) - 1
            for s in range(draws)
        ]
        expected = mu * math.exp(beta * x) * horizon
        sigma = math.sqrt(expected / draws)
        assert abs(np.mean(counts) - expected) < 5 * sigma, (x, np.mean(counts), expected)
        means[x] = np.mean(counts)
    assert means[1.0] > means[0.0]


# ---------------------------------------------------------------------------------------------
# single pass and time scale
# ---------------------------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("cls", [CovariatePoissonProcess, _cov_const_exp_hawkes])
def test_single_pass_matches_per_prefix_with_covariates(cls):
    model = _cov_model(cls, beta_scale=0.6)
    data = _small_batch().to_sequences()
    keys = ["joint_ll", "marginal_time_ll", "cond_type_ll", "num_predictions"]
    a = evaluate_tpp(model, data, compute_marginals=False, method="per_prefix")
    b = evaluate_tpp(model, data, compute_marginals=False, method="single_pass")
    for k in keys:
        assert b[k] == pytest.approx(a[k], abs=1e-9), k
    with_cov = a["joint_ll"]
    bare = [MVEventData(s.time_points, s.event_types, T_obs=s.T_obs) for s in data]
    assert evaluate_tpp(model, bare, compute_marginals=False, method="per_prefix")["joint_ll"] != with_cov


@pytest.mark.parametrize("cls", [CovariatePoissonProcess, _cov_const_exp_hawkes])
def test_closed_form_ci_matches_numerical_with_nonzero_beta(cls):
    from dataclasses import replace

    model = _cov_model(cls, beta_scale=0.6)
    batch = _small_batch()
    with torch.no_grad():
        closed = model.likelihood(batch)
        model.ci_config = CIConfig("numerical", "interval", "mc_trapezoidal", n_points=4000)
        numeric = model.likelihood(batch)
    assert float((closed - numeric).abs().max()) < 1e-6

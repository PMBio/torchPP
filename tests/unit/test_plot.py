"""torchpp.plot: returned artists, ``ax=`` handling and errors for unsupported models."""

import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("matplotlib")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import torchpp as tpp  # noqa: E402
from torchpp import plot  # noqa: E402
from torchpp.data.synthetic import simulate_mv_hawkes  # noqa: E402
from torchpp.modules.intensity import ConstantBaselineParams, ExpKernelParams  # noqa: E402
from helpers import const_exp_hawkes  # noqa: E402

pytestmark = pytest.mark.unit

F64 = torch.float64
G = np.array([[0.4, 0.1], [0.2, 0.3]])


@pytest.fixture(scope="module")
def data():
    return simulate_mv_hawkes(num_sequences=6, T=40.0, G=G, mu=np.array([0.3, 0.2]), seed=0)


@pytest.fixture(scope="module")
def hawkes(data):
    m = const_exp_hawkes(
        D=2,
        baseline_params=ConstantBaselineParams(mu=torch.tensor(data.mu, dtype=F64)),
        kernel_params=ExpKernelParams(alpha=torch.tensor(G, dtype=F64), beta=torch.ones(2, 2, dtype=F64)),
        token_roles=tpp.TokenRoles(has_origin=True),
    )
    return m.double().eval()


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_import_does_not_import_matplotlib():
    code = "import sys, torchpp; assert 'matplotlib' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


def test_plot_intensity(hawkes, data):
    seq = data.sequences[0]
    ax = plot.plot_intensity(hawkes, seq, num_points=100)
    assert len(ax.lines) == 3  # one curve per type and the zero line
    assert len(ax.collections) == len(set(seq.event_types.tolist()))  # one tick set per observed type
    assert ax.get_xlim()[1] == pytest.approx(40.0)
    assert "time" in ax.get_xlabel() and "intensity" in ax.get_ylabel()
    # the curves are the model's intensities: at t = 0 the Hawkes intensity is mu
    assert ax.lines[0].get_ydata()[0] == pytest.approx(data.mu[0])


def test_plot_intensity_types_ax_and_unit(hawkes, data):
    fig, ax = plt.subplots()
    out = plot.plot_intensity(hawkes, data.sequences[1], t_max=10.0, types=[1], num_points=50, time_unit="days", ax=ax)
    assert out is ax and len(ax.lines) == 2 and ax.get_xlabel() == "time [days]"
    assert ax.get_xlim()[1] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        plot.plot_intensity(hawkes, data.sequences[1], types=[5])


def test_plot_intensity_rejects_density_model(data):
    model = tpp.create_model("intensity_free", 2, seed=0)
    assert not isinstance(model, tpp.tpp.base_tpp.IntensityBasedTPP)
    with pytest.raises(TypeError, match="intensity-based"):
        plot.plot_intensity(model, data.sequences[0])


def test_plot_events(data):
    ax = plot.plot_events(data.sequences, max_sequences=4)
    assert len(ax.collections) <= 8 and len(ax.collections) >= 2  # LineCollections, one per row and type
    assert ax.get_ylim()[0] == pytest.approx(3.5)
    fig, ax2 = plt.subplots()
    assert plot.plot_events(data.sequences[0], ax=ax2) is ax2
    with pytest.raises(ValueError):
        plot.plot_events([])


def _gof(model, data):
    return tpp.gof_time_rescaling(model, data.sequences, max_events=300, seed=0)


def test_plot_qq(hawkes, data):
    g = _gof(hawkes, data)
    ax = plot.plot_qq(g)
    assert len(ax.lines) == 2 and len(ax.collections) == 1  # diagonal + curve, KS band
    xy = ax.lines[1].get_ydata()
    np.testing.assert_allclose(xy, g["qq"])
    ax = plot.plot_qq([("a", g), ("b", g)])
    assert len(ax.lines) == 3
    fig, ax2 = plt.subplots()
    assert plot.plot_qq(g, ax=ax2) is ax2
    with pytest.raises(ValueError, match="qq"):
        plot.plot_qq({"n_events": 3})


def test_plot_reliability(hawkes, data):
    cal = tpp.mark_calibration(hawkes, data.sequences, marginal=False, return_bins=True, num_bins=5)
    ax = plot.plot_reliability(cal)
    assert len(ax.lines) == 2 and len(ax.collections) == 1
    fig, ax2 = plt.subplots()
    assert plot.plot_reliability([("x", cal)], ax=ax2) is ax2
    plain = tpp.mark_calibration(hawkes, data.sequences, marginal=False)
    with pytest.raises(ValueError, match="return_bins"):
        plot.plot_reliability(plain)


def test_plot_branching_matrix(hawkes):
    ax = plot.plot_branching_matrix(hawkes)
    assert len(ax.images) == 1 and len(ax.texts) == 4
    np.testing.assert_allclose(ax.images[0].get_array(), G, atol=1e-6)
    axs = plot.plot_branching_matrix(hawkes, true=G)
    assert axs.shape == (3,) and all(len(a.images) == 1 for a in axs)
    np.testing.assert_allclose(axs[2].images[0].get_array(), 0.0, atol=1e-6)
    fig, ax2 = plt.subplots()
    assert plot.plot_branching_matrix(G, ax=ax2) is ax2
    with pytest.raises(ValueError):
        plot.plot_branching_matrix(G, true=np.eye(3))
    with pytest.raises(TypeError, match="branching_matrix"):
        plot.plot_branching_matrix(tpp.create_model("poisson", 2, seed=0))


def test_plot_kernels(hawkes):
    ax = plot.plot_kernels(hawkes, num_points=50)
    assert len(ax.lines) == 4 + 1  # D*D curves and the zero line
    assert ax.lines[0].get_ydata()[0] == pytest.approx(G[0, 0])  # phi(0+) = alpha * beta
    fig, ax2 = plt.subplots()
    assert plot.plot_kernels(hawkes, max_lag=3.0, ax=ax2) is ax2 and ax2.get_xlim()[1] == pytest.approx(3.0)
    with pytest.raises(TypeError, match="kernel_values"):
        plot.plot_kernels(tpp.create_model("poisson", 2, seed=0))


def test_plot_forecast(hawkes, data):
    ax = plot.plot_forecast(hawkes, data.sequences[0], t_cut=20.0, horizon=10.0, num_samples=4, seed=1)
    assert ax.get_ylim()[0] == pytest.approx(4.7)
    assert len(ax.collections) >= 2  # shaded window and rasters
    fig, ax2 = plt.subplots()
    assert plot.plot_forecast(hawkes, data.sequences[0], t_cut=20.0, horizon=10.0, num_samples=2, ax=ax2) is ax2
    with pytest.raises(ValueError):
        plot.plot_forecast(hawkes, data.sequences[0], t_cut=20.0, horizon=-1.0)


def test_plot_intensity_without_t_obs_uses_the_last_event(hawkes):
    from torchpp.utils.event_data import MVEventData

    seq = MVEventData(torch.tensor([0.5, 1.0, 2.0], dtype=F64), torch.tensor([0, 1, 0]))
    assert seq.T_obs is None
    ax = plot.plot_intensity(hawkes, seq, num_points=50)
    assert ax.get_xlim()[1] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="t_max"):
        plot.plot_intensity(hawkes, MVEventData(torch.zeros(0, dtype=F64), torch.zeros(0, dtype=torch.long)))


def test_plot_kernels_default_lag_for_signed_alpha():
    m = tpp.create_model("inhibitive_const_exp_hawkes", 2, seed=0)
    with torch.no_grad():
        m.kernel.alpha.copy_(torch.tensor([[0.5, -0.9], [0.2, -0.4]]))
    assert (m.kernel.transform_params()[0] < 0).any()
    lag = plot._default_max_lag(m)
    assert 0 < lag < 1e4
    assert plot.plot_kernels(m, num_points=20).get_xlim()[1] == pytest.approx(lag)

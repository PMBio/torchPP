"""Build the plotting gallery in docs/assets/gallery/ from small seeded examples (CPU, under a minute).

Usage: python scripts/make_gallery.py [output_dir]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import torchpp as tpp
from torchpp import plot
from torchpp.data.synthetic import simulate_mv_hawkes
from torchpp.training import default_fit_config

DPI = 110


def fit(name, train, val, stats, lr, steps):
    roles = tpp.TokenRoles(has_origin=True)
    model = tpp.create_model(name, 3, dataset_stats=stats, token_roles=roles, seed=0)
    cfg = default_fit_config(num_steps=steps, learning_rate=lr, eval_freq=steps, batch_size=32)
    return tpp.fit(model, train, val, cfg, seed=0).model.eval()


def save(fig_or_ax, out: Path, name: str) -> None:
    fig = fig_or_ax.figure if hasattr(fig_or_ax, "figure") else fig_or_ax.ravel()[0].figure
    fig.savefig(out / f"{name}.png", dpi=DPI)
    plt.close(fig)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    truth = simulate_mv_hawkes(num_sequences=160, T=60.0, seed=0)
    train, val, test = truth.sequences[:100], truth.sequences[100:120], truth.sequences[120:]
    stats = tpp.DatasetStats.from_sequences(train, D=3)
    hawkes = fit("const_exp_hawkes", train, val, stats, 0.05, 150)
    poisson = fit("poisson", train, val, stats, 0.05, 60)

    save(plot.plot_events(test, max_sequences=15, time_unit="days"), out, "events")
    seq = max(test[:10], key=lambda s: len(s.time_points))
    save(plot.plot_intensity(hawkes, seq, t_max=40.0, time_unit="days"), out, "intensity")

    gof = [(n, tpp.gof_time_rescaling(m, test, max_events=1500, seed=0)) for n, m in
           (("poisson", poisson), ("const_exp_hawkes", hawkes))]
    save(plot.plot_qq(gof), out, "qq")

    cal = [(n, tpp.mark_calibration(m, test, max_events=1500, seed=0, marginal=False, return_bins=True))
           for n, m in (("poisson", poisson), ("const_exp_hawkes", hawkes))]
    save(plot.plot_reliability(cal), out, "reliability")

    save(plot.plot_branching_matrix(hawkes, true=truth.G), out, "branching_matrix")
    save(plot.plot_kernels(hawkes, time_unit="days"), out, "kernels")
    save(plot.plot_forecast(hawkes, seq, t_cut=30.0, horizon=15.0, num_samples=20, seed=0, time_unit="days"),
         out, "forecast")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs/assets/gallery")

# Examples

These notebooks are self-contained. Each one builds or simulates its own small dataset, so no
dataset download is needed. Most run in under a minute, and the model comparison (06) takes a few
minutes. Open them with Jupyter (the `examples` extra installs JupyterLab).

```bash
jupyter lab examples/00_tpp_introduction.ipynb
```

We recommend reading them in order, since each one builds on the previous one.

| Notebook | What it teaches | Runtime |
|---|---|---|
| [`00_tpp_introduction.ipynb`](./00_tpp_introduction.ipynb) | What a TPP is: the intensity, cumulative intensity, survival, next-event densities, the log-likelihood and sampling, each computed with TorchPP and checked against its formula on a hand-set Hawkes process. Optional sliders (`pip install ipywidgets`) change the parameters. | ~10 s |
| [`01_quickstart.ipynb`](./01_quickstart.ipynb) | The data structures (`MVEventData`, `BatchedMVEventData`) and the interface every model shares: `density_*`, `prob_*`, `time_*`, `likelihood`, `sample`, and the intensity view, on a Poisson process. | ~5 s |
| [`02_fit_evaluate.ipynb`](./02_fit_evaluate.ipynb) | Fit a Poisson process with `fit`, recover the true rates, and score held-out data with `evaluate_tpp`. | ~10 s |
| [`03_intensity_and_sampling.ipynb`](./03_intensity_and_sampling.ipynb) | Forecasting with a Hawkes process: the intensity on a history, many sampled futures, and how an event-free observation window (`T_obs`) changes the forecast. | ~5 s |
| [`04_add_a_model.ipynb`](./04_add_a_model.ipynb) | Write your own model as an `IntensityBasedTPP` subclass (an intensity hook plus a closed-form or numerical cumulative intensity), then train and evaluate it like a built-in model. Companion to [`docs/extending.md`](../docs/extending.md). | ~10 s |
| [`05_neural_piecewise_constant.ipynb`](./05_neural_piecewise_constant.ipynb) | Build a neural TPP as `NeuralTPP(encoder, head)`: write a small intensity head (a step function in the time since the last event), pair it with the transformer encoder, fit it to Hawkes data and compare it with a Poisson process. | ~25 s |
| [`06_compare_models.ipynb`](./06_compare_models.ipynb) | Simulate from a known Hawkes process, fit a Poisson process, two Hawkes processes and a neural TPP, compare them on held-out data, and recover the excitation matrix and kernel shapes. | ~2–4 min |
| [`07_model_checking.ipynb`](./07_model_checking.ipynb) | Simulate ground-truth processes, fit a Poisson process, a Hawkes process and FullyNN, and check them against the truth: log-likelihood gap, time-rescaling QQ plots, calibration and branching-matrix recovery. | ~2 min |
| [`08_long_horizon_forecasting.ipynb`](./08_long_horizon_forecasting.ipynb) | Long-horizon forecasting as evaluation for every model kind: a Poisson baseline, a Hawkes process, RMTPP and the generative UFM-TPP scored with `forecast_metrics` (count and count-curve CRPS, first-occurrence CRPS, AUROC over the window, OTD) over many rollouts and several cuts per sequence, with standard errors and a paired comparison. | ~5 min |
| [`09_generative_models.ipynb`](./09_generative_models.ipynb) | Generative models without a likelihood: train Add-Thin with `fit`, sample and score it on forecast windows; then HYPRO, which reranks samples of a fitted base process with a learned energy model, compared with its base. | ~3–4 min |
| [`10_own_data_and_hawkes_structure.ipynb`](./10_own_data_and_hawkes_structure.ipynb) | From a pandas table of events to sequences (`sequences_from_dataframe`, `split_sequences`), then the excitation graph of a multivariate Hawkes process: a sparsity penalty, EM, graph recovery against the truth, Laplace standard errors and an inhibitive (softplus-link) model. | ~2 min |

### Survival analysis

[`survival/`](./survival/) is a separate series on survival and competing-risks models built on
TorchPP. It covers Cox models, a spline hazard, the density-based route and a neural covariate
model. See [`survival/README.md`](./survival/README.md) for details.

For calibration checks see [metrics](../docs/metrics.md#goodness-of-fit-and-calibration), for
simulated data with known intensities see
[synthetic processes](../docs/data.md#synthetic-ground-truth-processes).

For training on the benchmark datasets with `train.py`, or on your own data, see
[getting started](../docs/getting_started.md). The [introduction](../docs/introduction.md) gives
the background on the quantities.

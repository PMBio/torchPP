<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img alt="TorchPP" src="docs/assets/logo.svg" width="420">
  </picture>
</p>

# TorchPP

TorchPP is a PyTorch library for marked temporal point processes (TPPs): models of event
sequences in continuous time, where each event has a time and a type. We implement classical
Poisson and Hawkes processes, neural TPPs and hybrids through a shared interface for the
intensity, cumulative intensity, likelihood, next-event predictions, sampling and evaluation, so
they can be compared directly.

<p align="center">
  <img alt="Conditional intensities of a three-type Hawkes process with its events" src="docs/assets/gallery/intensity.png" width="640">
</p>

**Why TorchPP**

- **One interface for 44 model types.** Classical (Poisson, Hawkes, inhibitive Hawkes), neural
  (THP, SAHP, NHP, AttNHP, RMTPP, FullyNN, IntensityFree, an experimental neural-ODE TPP, an experimental state-space TPP (S2P2), an experimental attentive Hawkes network (ANHN)) and
  experimental generative models (Add-Thin, EventFlow, EdiTPP, Point Set Diffusion for unmarked data;
  UFM-TPP and a diffusion TPP for marked fixed-count forecasts, no likelihood; HYPRO, for Python use, reweights a fitted model's continuations) share the calls for intensity, likelihood and sampling. Intensity-based and
  density-based models sit behind the same interface.
- **Composable and exact.** `HawkesProcess(baseline, kernel, D, link=...)` and
  `NeuralTPP(encoder, head)` combine any baseline with any kernel and any encoder with any
  intensity head. Spline baselines, Hawkes kernels and neural heads come with exact likelihoods,
  tested numerical integration and generic samplers.
- **Data handling included.** `MVEventData` handles padding, batching, sequence-level covariates
  and time units, and models convert to numerically stable units internally. Sources: the EasyTPP
  benchmarks, 13 unmarked benchmarks, synthetic processes with known intensities, MEDS
  datasets and your own event tables.
- **Terminating and censored sequences.** Each event type can be restricted to occur at most
  once (survival analysis, competing risks), and observation windows can end after the last
  event.
- **Evaluation.** Next-event metrics from one pass over each sequence, goodness of fit and
  calibration (`gof_time_rescaling`, `mark_calibration`), long-horizon forecasts
  (`forecast_metrics`).
- **Plots.** `torchpp.plot` draws intensities, events, kernels, the branching matrix, Q-Q and
  reliability diagrams.

```python
import torch
from torchpp import MVEventData, create_model, fit, evaluate_tpp
from torchpp.training import default_fit_config

# Simulate 200 sequences from a 2-type Hawkes process (every model can generate data).
truth = create_model("const_exp_hawkes", D=2, seed=1)
with torch.no_grad():
    seqs = [truth.sample(MVEventData(torch.zeros(1), torch.tensor([i % 2])), num_steps=30, rng=i).sequence
            for i in range(200)]
train, test = seqs[:160], seqs[160:]

# Fit a flexible spline-kernel Hawkes process, then score next-event prediction on held-out data.
model = create_model("spline_spline_hawkes", D=2, seed=0)
result = fit(model, train, test, default_fit_config(num_steps=300, learning_rate=0.05))
for name, m in [("fitted", result.model), ("true", truth)]:
    r = evaluate_tpp(m, test, compute_marginals=False)
    print(name, {k: round(r[k], 3) for k in ["ll_per_event", "cond_top1_accuracy"]})
```

```
fitted {'ll_per_event': 0.834, 'cond_top1_accuracy': 0.708}
true {'ll_per_event': 0.851, 'cond_top1_accuracy': 0.708}
```

`ll_per_event` is the test log-likelihood per scored event, and `cond_top1_accuracy` is the
accuracy of the predicted type of the next event. Both are described in
[docs/metrics.md](docs/metrics.md).

If you are new to temporal point processes, we recommend starting with the
[introduction](docs/introduction.md). It explains the intensity, survival function, densities and
likelihood, how they follow from each other, and which TorchPP call computes each of them. The
other entry points are:

- [Getting started](docs/getting_started.md) covers installation, a first training run and
  using your own data.
- [Datasets](docs/datasets.md) lists the named datasets with sources and terms and loads them with
  `torchpp.datasets.load("taxi")`.
- [Models](docs/models.md) explains which model to use when.
- [Plotting](docs/plotting.md) shows the plot functions with a gallery.
- [Metrics](docs/metrics.md) defines the evaluation metrics and the
  [goodness-of-fit and calibration](docs/metrics.md#goodness-of-fit-and-calibration) checks.
- [Synthetic processes](docs/data.md#synthetic-ground-truth-processes) have known intensities for
  testing models against the truth.
- The [notebooks](examples/README.md) cover [TPP basics](examples/00_tpp_introduction.ipynb),
  [comparing models](examples/06_compare_models.ipynb), intensities and sampling, and adding a
  model. There is also a [survival-analysis series](examples/survival/README.md).

In TorchPP, event types are categorical. Sequences can carry static covariates. `cov_poisson` and
`cov_const_exp_hawkes` use them (Cox-type scaling of the baseline), and so do `cov_rmtpp` and
`cov_intensity_free` (covariates set the initial state of the GRU), see
[docs/models.md](docs/models.md#covariates); the other models carry them without using them, and the
survival notebooks show how to write further models that do. Continuous or
spatial marks are not (yet) supported.

## Documentation

The documentation is the `docs/` directory, which you can read on GitHub starting at
[docs/index.md](docs/index.md). It is built as a site with `mkdocs build` (see `mkdocs.yml`), with
the API reference generated from the docstrings. Once published, the site is at
https://pmbio.github.io/torchPP/.

## Install

```bash
git clone https://github.com/PMBio/torchPP.git torchpp && cd torchpp
uv sync --all-extras   # or: pip install -e ".[all]"
```

The core install needs only PyTorch and a few small packages. There are four optional extras.
`wandb` adds experiment logging, `examples` adds matplotlib and JupyterLab for the notebooks, and
`data` adds Hugging Face `datasets` for the benchmark download script, and `protocols` adds SciPy for the
unmarked-benchmark metrics (`torchpp.evaluation.protocols.unmarked`). `all` installs all four.
The development tools (pytest) are installed with `uv sync --group dev` or
`pip install pytest pytest-xdist`. TorchPP requires Python ≥ 3.11 and is tested with PyTorch 2.9.

PyTorch is installed from PyPI. On a CPU-only machine, install the CPU build first with
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

`train.py`, `evaluate.py` and the `configs/` presets are part of the repository, not of the
installed package, so you need a clone to use the command line.

The storage locations are set by two environment variables.

- `TORCHPPDATA` (default `~/data/torchpp/`) holds the dataset splits.
- `TORCHPPMODELS` (default `models/` in the repository) is where `train.py` writes checkpoints
  when no `save.path` is given.

## Python API in more detail

```python
import torch
from torchpp import BatchedMVEventData, MVEventData, create_model

# Two sequences with D=2 event types, observed on [0, T_obs].
seqs = [
    MVEventData(torch.tensor([0.4, 1.1, 1.3, 2.7]), torch.tensor([0, 1, 1, 0]), T_obs=3.0),
    MVEventData(torch.tensor([0.2, 0.9, 2.2]), torch.tensor([1, 0, 1]), T_obs=3.0),
]
batch = BatchedMVEventData(mv_events=seqs)

model = create_model("const_exp_hawkes", D=2, seed=0)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for _ in range(200):
    opt.zero_grad()
    loss = model.loss(batch).sum() / model.num_scored_events(batch).sum() + model.regularization(batch)
    loss.backward()
    opt.step()

with torch.no_grad():
    t = batch.last_event_time + 0.1
    print(model.intensity(t, batch))       # λ_d(t | history), shape (B, D)
    print(model.likelihood(batch))         # log-likelihood per sequence, shape (B,)
    future = model.sample(seqs[0], num_steps=3).sequence  # the history plus 3 sampled events
    print(future.time_points, future.event_types)
```

For real datasets, `torchpp.fit` adds mini-batching, a learning-rate schedule, gradient
clipping, validation and early stopping, and returns the model with the best validation weights.
`save_model` and `load_model` save and load a model together with its configuration. When
`create_model` is given `dataset_stats`, it sets the model's time unit (the mean inter-event time)
and a data-driven initialization, as `train.py` does.

```python
from torchpp import DatasetStats, create_model, fit, load_model, save_model
from torchpp.training import default_fit_config

stats = DatasetStats.from_sequences(seqs, D=2)
model = create_model("const_exp_hawkes", D=2, dataset_stats=stats, seed=0)
config = default_fit_config(num_steps=100, learning_rate=0.05, eval_freq=50)
result = fit(model, seqs, seqs, config)  # validation set: use held-out sequences in practice
save_model("hawkes.pth", result.model)    # model type, D and architecture are recorded
model = load_model("hawkes.pth")
```

`fit(..., verbose=True)` prints progress. `fit` trains on the device the model is on. To train
on a GPU, call `model.to("cuda")` first or pass `device="cuda"`. If your own data is a table with
one row per event, see [Getting started](docs/getting_started.md#your-own-data). The notebooks in
`examples/` ([overview](examples/README.md)) cover the basics of TPPs, the data structures and
the model interface, fitting and evaluation, comparing models, intensities and sampling, adding a
model, and survival analysis.

## Command line

```bash
# download the benchmark datasets to $TORCHPPDATA/benchmarks/ (needs the `data` extra)
python scripts/data_prep/download_benchmark_datasets.py

# train Spline/Spline Hawkes on Taxi: a short 3000-step run (the model's default preset trains up
# to 40k steps with early stopping)
python train.py -c default_fit -c model/spline_spline_hawkes -c data/taxi training.num_steps=3000 \
    save.path=models/ssk_taxi.pth

# evaluate the checkpoint (model type, architecture and dataset are read from it)
python evaluate.py -c default_eval model_path=models/ssk_taxi.pth
```

Training writes the checkpoint (the weights plus the model type, architecture, dataset and seed),
the resolved configuration (`ssk_taxi.yaml`) and the final metrics (`ssk_taxi.metrics.json`).
`evaluate.py` writes `ssk_taxi.eval.json`. Relative paths in `save.path` and `model_path` are
resolved against the directory you run the command from.

The evaluation reports next-event metrics in native time units
([docs/metrics.md](docs/metrics.md)). Its grid-based metrics (RMSE, marginal accuracy) are slow
on CPU, and `eval.compute_marginal_type=false` skips them. By default, the first 1000 test
sequences are used. `-c eval/full` evaluates all of them.

The configuration is a composable stack of YAML presets (`-c preset`, later presets win) plus
dotted `key=value` overrides. `--print` shows the merged configuration without training, and
`--help` lists the presets. `default_fit` is the base. A model preset adds the training defaults
of its model family, and a data preset (`-c data/<name>`) selects the dataset.
`configs/demo.yaml` lists every field with a typical value. The details are in
[docs/configs.md](docs/configs.md). Weights & Biases logging is off by default and is turned on
with `-c wandb/offline` or `-c wandb/online`.

## Models

Each model has a `model_type`, and its configuration is in `configs/model/<model_type>.yaml`.
The table below lists a selection of the models.

| Family | `model_type` | Class and parts | Intensity |
|---|---|---|---|
| Poisson | `poisson` | `PoissonProcess` | constant rate per event type |
| | `spline_poisson` | `SplinePoissonProcess` | linear-spline rate over time |
| Hawkes (Hawkes, 1971) | `const_exp_hawkes` | `HawkesProcess`: constant baseline, exponential kernel | constant baseline + exponential kernel |
| | `spline_exp_hawkes` | `HawkesProcess`: spline baseline, exponential kernel | spline baseline + exponential kernel |
| | `const_spline_hawkes` | `HawkesProcess`: constant baseline, spline kernel | constant baseline + spline kernel |
| | `spline_spline_hawkes` | `HawkesProcess`: spline baseline, spline kernel | spline baseline + spline kernel |
| Inhibitive Hawkes | `inhibitive_const_exp_hawkes` | `HawkesProcess` with a softplus link: constant baseline, exponential kernel | softplus(constant + exponential): kernels may inhibit |
| | `inhibitive_spline_spline_hawkes` | `HawkesProcess` with a softplus link: spline baseline, spline kernel | softplus(spline + spline): kernels may inhibit |
| Neural (transformer encoder) | `neural_poisson` | `NeuralTPP`: transformer encoder, `PoissonHead` | constant rate per inter-event interval |
| | `neural_spline` | `NeuralTPP`: transformer encoder, `SplineHead` | linear spline in the time since the last event |
| | `thp` | `NeuralTPP`: transformer encoder, `THPHead` | Transformer Hawkes Process (Zuo et al., 2020) |
| | `sahp` | `NeuralTPP`: transformer encoder, `SAHPHead` | Self-Attentive Hawkes Process (Zhang et al., 2020) |
| Neural (recurrent / attention) | `rmtpp` | `NeuralTPP`: GRU encoder, `RMTPPHead` | Recurrent Marked TPP, GRU + exponential rate (Du et al., 2016) |
| | `fullynn` | `NeuralTPP`: GRU encoder, `FullyNNHead` | FullyNN, monotone neural cumulative intensity (Omi et al., 2019) |
| | `nhp` | `NeuralTPP`: continuous-time LSTM encoder, `CTLSTMHead` | Neural Hawkes Process, continuous-time LSTM (Mei & Eisner, 2017) |
| | `attnhp` | `AttNHPProcess` | Attentive Neural Hawkes Process (Yang et al., 2022) |
| | `odetpp` | `NeuralTPP`: ODE encoder, `ODEHead` | Neural-ODE TPP: latent state flowing between events, GRU jump at events (experimental) |
| | `s2p2` | `NeuralTPP`: state-space encoder, `S2P2Head` | State-space point process: stacked latent linear Hawkes layers (Chang et al., 2025, experimental) |
| | `mamba_hawkes` | `NeuralTPP`: Mamba encoder, `THPHead` | Mamba Hawkes Process: selective state-space encoder with the inter-event time as step size, THP intensity (Dai et al., 2024) |
| | `local_thp` | `NeuralTPP`: local-attention encoder, `THPHead` | THP intensity on a sliding-window attention encoder, linear in the sequence length |
| | `anhn` | `ANHNProcess` | Attentive Neural Hawkes Network: LSTM encoder, attention-weighted pairwise Hawkes terms (Xue et al., 2021, experimental) |
| | `cov_rmtpp` | `NeuralTPP`: covariate GRU encoder, `RMTPPHead` | RMTPP on a GRU whose initial state is set by static covariates (experimental) |
| Density-based | `intensity_free` | `IntensityFreeProcess` | log-normal mixture over inter-event times (Shchur et al., 2020) |
| | `quantile_tpp` | `QuantileTPP` | rational-quadratic spline quantile function of the inter-event time (Ben Taieb, 2022) |
| | `cov_intensity_free` | `IntensityFreeProcess` | IntensityFree on a covariate-initialised GRU (experimental) |

`create_model("<model_type>", D=...)` builds a model. A Hawkes or neural model is a composition:
`HawkesProcess(baseline, kernel, D, link=...)` pairs a baseline module with a kernel module, and
`NeuralTPP(encoder, head)` pairs a sequence encoder with an intensity head, so any other pairing
is built the same way.

All 44 types are defined in the model registry (`torchpp/training/registry.py`,
`MODEL_REGISTRY`) and are described in [docs/models.md](docs/models.md). To add a model, see
[docs/extending.md](docs/extending.md).

## Datasets

| Dataset | Access | Preparation |
|---|---|---|
| Taxi, StackOverflow, Retweet, Amazon, Taobao, Earthquake, Volcano | public (Hugging Face) | `scripts/data_prep/download_benchmark_datasets.py` |
| 13 unmarked benchmarks (6 synthetic, 7 real-world) | public (GitHub, original publishers' terms) | `scripts/data_prep/prepare_unmarked_benchmarks.py` |

The download sources and attribution are listed in
[docs/data.md](docs/data.md#benchmark-datasets).

**Taobao** comes from the EasyTPP Hugging Face release (`easytpp/taobao`) and is stored in
float64. Avoid the Google Drive versions of Taobao: their train/dev and test splits do not match
(see [docs/data.md](docs/data.md#benchmark-datasets)).

Every model can also generate synthetic data. `model.sample(...)` extends a history, so a fitted
or hand-parametrized model generates data with known ground truth.

Any list of `MVEventData` works with the Python API. To use your own data with `train.py`,
subclass `TPPDataset` and register it, as described in
[docs/data.md](docs/data.md#your-own-dataset).

## Tests

```bash
pytest tests/unit tests/contract -q           # fast
pytest tests/ -k "poisson and not neural"     # the model matrix, scoped to one model
```

The model tests are parametrized over `MODEL_REGISTRY`. The full matrix takes a while, so we
recommend scoping it with `-k`. See [CONTRIBUTING.md](CONTRIBUTING.md) for more.

## Layout

```
torchpp/     library: tpp/ (models), modules/ (intensity + neural blocks), data/ (loaders, registry), evaluation/ (metrics), utils/ (foundation), training/
configs/     composable YAML presets (model / data / training / eval / wandb)
scripts/     data_prep/ (dataset download and preparation)
examples/    notebooks
docs/        documentation (start at docs/index.md; definitions in docs/notation.md)
tests/       unit, contract and model tests
train.py     training entry point
evaluate.py  evaluation of a saved checkpoint
```

## Citation

If you use TorchPP, please cite the paper in which it was introduced,
[Flexible Intensities Matter](https://arxiv.org/abs/2611.06348) (NeurIPS 2026), and the software as
given in [CITATION.cff](CITATION.cff). The code for the paper is on the
[`neurips2026`](https://github.com/PMBio/torchPP/tree/neurips2026) branch.

```bibtex
@inproceedings{mehrtens2026flexible,
  title     = {Flexible Intensities Matter: A Comprehensive Re-evaluation of Hawkes
               Processes and Neural Temporal Point Processes},
  author    = {Mehrtens, Hendrik and B{\"u}ttner, Florian and Stegle, Oliver},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.06348}
}
```

## License

TorchPP is released under the MIT license (see [LICENSE](LICENSE)). Some modules are adapted
from EasyTPP (Apache-2.0) and nanoGPT/Delphi (MIT). Their notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

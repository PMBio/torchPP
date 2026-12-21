# Notebooks

!!! note "Outputs"
    The notebooks are stored without outputs. The deployed site executes them on CPU when it is
    built, so the pages show the plots and printed results. To get the outputs locally, run a
    notebook (`jupyter lab examples/00_tpp_introduction.ipynb`, with the `examples` extra installed).

The notebooks are self-contained. Each one builds or simulates its own small dataset, so no
download is needed. We recommend reading them in order.

| Notebook | What it teaches |
|---|---|
| [00 TPP introduction](examples/00_tpp_introduction.ipynb) | The intensity, survival, densities and likelihood, each computed with TorchPP and checked against its formula. |
| [01 Quickstart](examples/01_quickstart.ipynb) | The data structures and the interface every model shares. |
| [02 Fit and evaluate](examples/02_fit_evaluate.ipynb) | Fit a Poisson process, recover the rates, score held-out data. |
| [03 Intensity and sampling](examples/03_intensity_and_sampling.ipynb) | Forecasting with a Hawkes process and the effect of `T_obs`. |
| [04 Add a model](examples/04_add_a_model.ipynb) | Write your own `IntensityBasedTPP` subclass. |
| [05 Neural piecewise constant](examples/05_neural_piecewise_constant.ipynb) | A neural TPP from a shared encoder and a small head. |
| [06 Compare models](examples/06_compare_models.ipynb) | Poisson, Hawkes and neural models on held-out data. |
| [07 Model checking](examples/07_model_checking.ipynb) | Check fitted models against a known truth. |
| [08 Long-horizon forecasting](examples/08_long_horizon_forecasting.ipynb) | Score sampled forecasts of any model with `forecast_metrics`. |
| [09 Generative models](examples/09_generative_models.ipynb) | Train and evaluate models without a likelihood; HYPRO reranking. |
| [10 Own data and Hawkes structure](examples/10_own_data_and_hawkes_structure.ipynb) | From a DataFrame to sequences; recover a Hawkes excitation graph. |

The survival-analysis series covers
[Cox and competing risks](examples/survival/01_cox_competing_risks.ipynb),
[a spline hazard](examples/survival/02_spline_hazard.ipynb),
[the density route](examples/survival/03_density_route.ipynb) and
[neural covariates](examples/survival/04_neural_covariates.ipynb).

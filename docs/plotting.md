# Plotting

`torchpp.plot` draws the figures most TPP work needs. matplotlib is optional (`pip install
"torchpp[examples]"`); it is imported inside the functions, so `import torchpp` never needs it.

Every function returns the matplotlib `Axes` (an array of `Axes` for multi-panel figures), takes
`ax=` to draw into an existing axes, and never calls `plt.show()`. Times are in the model's native
units; `time_unit="days"` only labels the axis. Event types share one colour-blind-safe palette
(`torchpp.plot.PALETTE`, cycled beyond six types). The images below are produced by
[`scripts/make_gallery.py`](../scripts/make_gallery.py) (seeded synthetic `mv_hawkes` data, quick
CPU fits of `poisson` and `const_exp_hawkes`).

```python
from torchpp import plot
ax = plot.plot_intensity(model, sequence, t_max=40.0, time_unit="days")
ax.figure.savefig("intensity.png", dpi=150)
```

## Event rasters: `plot_events`

`plot_events(sequences, *, max_sequences=20, ax=None)` draws one row per sequence, one tick per
event, coloured by type.

![event raster](assets/gallery/events.png)

## Intensity: `plot_intensity`

`plot_intensity(model, sequence, *, t_max=None, types=None, num_points=500, ax=None)` draws
$\lambda_d(t)$ of every type given the events of one sequence, with the events as ticks below the
curves. The grid includes both sides of every event time, so jumps are drawn. It needs an
intensity-based model; density-based and generative models raise `TypeError`.

![intensity](assets/gallery/intensity.png)

## Time-rescaling QQ: `plot_qq`

`plot_qq(gof_result, *, ax=None)` takes the output of `torchpp.gof_time_rescaling`, or a list of
`(label, output)` pairs, and plots the residual quantiles against the uniform quantiles with the
5 % KS band $\pm 1.36/\sqrt{n}$ shaded. See [goodness of fit](./metrics.md#goodness-of-fit-and-calibration).

![QQ plot](assets/gallery/qq.png)

## Reliability: `plot_reliability`

`plot_reliability(calibration, *, marginal=False, ax=None)` draws top-label confidence against
accuracy. `mark_calibration` returns the bins when called with `return_bins=True`; the plot reads
them from the result and raises `ValueError` if they are missing.

```python
cal = torchpp.mark_calibration(model, test, marginal=False, return_bins=True)
plot.plot_reliability([("const_exp_hawkes", cal)])
```

![reliability diagram](assets/gallery/reliability.png)

## Branching matrix: `plot_branching_matrix`

`plot_branching_matrix(matrix, *, true=None, t_max=None, ax=None)` takes a Hawkes model or a
`(D, D)` array indexed `[target, source]`. With `true=` it draws true, estimated and the
difference.

![branching matrix](assets/gallery/branching_matrix.png)

## Kernels: `plot_kernels`

`plot_kernels(model, *, max_lag=None, ax=None)` draws $\phi_{d,j}(\Delta t)$ from
`model.kernel_values`: colour is the source type $j$, line style the target type $d$.

![kernels](assets/gallery/kernels.png)

## Forecasts: `plot_forecast`

`plot_forecast(model, sequence, *, t_cut, horizon, num_samples=20, seed=0, ax=None)` shows the
observed events (top row) and sampled continuations of the window $(t_{cut}, t_{cut}+h]$ as thin
semi-transparent rows. The model sees only the events up to `t_cut`.

![forecast](assets/gallery/forecast.png)

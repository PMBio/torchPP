# Evaluation metrics

`evaluate_tpp` is used by `train.py` after training and by `evaluate.py`. It reports two kinds
of numbers on the same set of events, the scored events of the likelihood (see
[Notation → Scored events](./notation.md#scored-events)).

- `ll_per_event` is the full-sequence log-likelihood, including the censored tail up to
  `T_obs`, divided by the number of scored events. It is the training objective and the
  validation number.
- The next-event predictions have one target per scored event, predicted from the events
  before it. With an origin (`has_origin=True`), the first event is a target too, and its wait
  is measured from 0. Without an origin, which is common for benchmarks with an arbitrary time
  origin, the first event and the events tied with it are history only. Context types and
  ignored types (`TokenRoles.ignored_types`) are never targets.

Sequences with a single event, or with no events (censored only), are evaluated as well. They
contribute to `ll_per_event` through their survival term.

All metrics are means over targets, in the native time units of the data. The notation follows
[Notation](./notation.md).

| Key | Meaning |
|---|---|
| `ll_per_event` | full-sequence log-likelihood per scored event (events plus censored tail) |
| `ll_per_sequence` | the same log-likelihood averaged over sequences |
| `num_scored_events`, `num_sequences` | the counts behind the two averages |
| `joint_ll` | $\log p(t_i, m_i \mid \mathcal{H})$, the joint log-density of the next event |
| `marginal_time_ll` | $\log p(t_i \mid \mathcal{H})$ |
| `cond_type_ll` | $\log p(m_i \mid t_i, \mathcal{H})$, with `joint_ll = marginal_time_ll + cond_type_ll` |
| `cond_top1_accuracy`, `cond_top5_accuracy` | type accuracy from $p(m \mid t_i, \mathcal{H})$, the type at the true time (Acc\|t) |
| `marginal_type_ll` | $\log p(m_i \mid \mathcal{H})$, type without knowing the time |
| `top1_accuracy`, `top5_accuracy` | type accuracy from $p(m \mid \mathcal{H})$ (marginal Acc) |
| `time_rmse_mean`, `time_mae_mean` | error of the predictive mean $E[t_i \mid \mathcal{H}]$ |
| `time_rmse_median`, `time_mae_median` | error of the predictive median |
| `num_predictions` | number of targets |
| `num_floored_intensity` | targets whose intensity underflowed and was floored inside `log` (0 means none) |

- The marginal metrics (`marginal_type_ll`, `top*_accuracy`, RMSE/MAE) integrate over the
  next-event time on a grid and are the expensive part of the evaluation.
  `eval.compute_marginal_type=false` skips them. Targets with an infinite mean or median (the
  event may never occur) are left out of RMSE/MAE.
- Top-5 accuracy is 1 by construction when $D \le 5$.
- `default_fit` and `default_eval` evaluate only the first 1000 test sequences, and the
  printout says when a subset was used. Use `-c eval/full` (all test sequences) for reported
  numbers.

## How targets are scored

`evaluate_tpp(..., method=...)` computes the metrics in one of two ways; both give the same
numbers (up to floating-point rounding).

- **`single_pass`** runs the model once over each full sequence and reads, for every target
  $t_i$, the intensity at $t_i$ (from the events strictly before $t_i$) and the cumulative
  intensity since the event before it. Cost: one forward pass per sequence.
- **`per_prefix`** builds each target's history (the events before it) and runs the model on
  it. Cost: one forward pass per target; on long sequences this is much slower.
- **`auto`** (default) uses single pass where it is faster:
  - **Without grid metrics** (`compute_marginals=False`): Poisson models and models whose
    cumulative intensity comes per inter-event interval (additive Hawkes, `NeuralTPP` models
    including NHP, AttNHP, and the two MLP-kernel inhibitive Hawkes models, which integrate per
    interval). The other inhibitive Hawkes models (integrated over the whole window) and
    IntensityFree use the per-prefix path.
  - **With grid metrics** (the default): `NeuralTPP` models whose encoder is causal (the
    built-in transformer, GRU and CT-LSTM encoders) encode each sequence once and read every
    target's history from that pass; the grids are then built per target as on the
    per-prefix path. A target tied with the previous event keeps its own history encoding,
    because the inclusive time mask lets the previous event see it. All other models use
    the per-prefix path.

**Tied events.** A target that shares its time with an earlier event of the same sequence is
predicted from the events strictly before that time, for every model (also the
density-based IntensityFree). Without context types the sum of
the next-event log-densities plus the censored tails therefore equals the log-likelihood on data
with ties too (up to quadrature error for models integrated over the whole window). With context
types it holds for density-based models only: an intensity model's window starts at the previous
event of any type, so the compensator up to a context event is not charged to any target, and
`joint_ll` of intensity and density models is not on the same footing.

## Goodness of fit and calibration

`gof_time_rescaling` and `mark_calibration` (in `torchpp.evaluation.goodness_of_fit`, also exported
from `torchpp`) check whether the predicted distributions are calibrated. They score the same
targets as the next-event metrics above and take native time units; every number they return is
unit-free.

**Time.** For each target $t_i$ with history $\mathcal{H}_i$ we compute the probability integral
transform of the next-event time

$$u_i = F(t_i \mid \mathcal{H}_i) = 1 - e^{-\Lambda_i}, \qquad
\Lambda_i = \sum_{d \text{ predictable}} \int_{t_{i-1}}^{t_i} \lambda_d(s \mid \mathcal{H}_i)\, ds ,$$

which is the time-rescaling residual of the ground process (the predictable types) and is uniform
on $[0, 1]$ for a calibrated model. `ks_D` is the Kolmogorov-Smirnov distance of $u$ to the
uniform, $D = \max_i \max\big(\tfrac{i}{n} - u_{(i)},\ u_{(i)} - \tfrac{i-1}{n}\big)$. `ks_pvalue`
is the asymptotic p-value (approximate, because the $u_i$ come from a fitted model), $p = 2\sum_{k
\ge 1} (-1)^{k-1} e^{-2k^2\lambda^2}$ with $\lambda = (\sqrt{n} + 0.12 + 0.11/\sqrt{n})\,D$; treat
it as secondary. `pce` is the probability calibration error, $\frac1M \sum_{j=1}^{M}
\big|\tfrac{j}{M} - \tfrac1n\sum_i \mathbb{1}\{u_i \le \tfrac{j}{M}\}\big|$ with $M = 50$. `qq`
holds the 200 empirical quantiles of $u$ at $(j - 0.5)/200$, and `mean_lambda`, `var_lambda` the
moments of $\Lambda_i$ (1 and 1 for a calibrated model).

With `per_type=True` and an intensity model we also compute the Meyer residuals. For type $k$ with
event times $s_1 < s_2 < \dots$ they are
$r_{k,j} = \Lambda_k(s_{j-1}, s_j)$, the compensator of type $k$ along the observed path,
summed over the intervals of events of all types in between, and $1 - e^{-r_{k,j}}$ is uniform. We
report the KS distance per type (`per_type["ks_D"]`, with counts `n`) and for the pooled residuals.
Density-based models have no per-type cumulative intensity; `per_type` is `None` and
`per_type_reason` says why.

**Marks.** `mark_calibration` uses $p(m \mid t_i, \mathcal{H}_i)$ (`prob_mark_given_time`), with
ignored and context types set to zero and the rest renormalised. `top_label_ece` bins the
confidence $\max_m p$ into 15 equal-width bins and averages $|\text{acc}_b - \text{conf}_b|$ with
weights $n_b/N$; `classwise_ece` pools all pairs $(p_m, \mathbb{1}\{m = m_i\})$ over events and
types into the same bins. This pooled form is not Kull et al.'s (2019) classwise ECE, which bins each class
separately and averages over classes: miscalibration can cancel across classes here (probabilities $(0.5, 0.5)$
on a 70/30 truth give 0 pooled and 0.2 in Kull's form), and on realistic data the pooled value is 1 to 4%
lower. It also returns `top1_accuracy`, `mrr` (mean reciprocal rank of the true
type, tied probabilities share their average rank) and `macro_f1` over the types present among the
targets (`n_types_excluded_macro_f1` counts the others). The same metrics for the time-integrated
$p(m \mid \mathcal{H}_i)$ carry the prefix `marginal_`; this needs a grid and is the slow part.

**What is excluded.** The first event of a sequence and events tied with it are history only
(unless the model has an origin), the censored tail after the last event has no target, and a
target whose time does not exceed the previous event's time (a zero gap) is a tie. For an
intensity model a tie has $u = 0$ by construction; a density-based model scored without context
or ignored types predicts it from the events strictly before the tied group, so its $u$ is that of
the group's first event. With context or ignored types the tied group's shared window is counted
once, at its first item, so a scored tie has $u = 0$ for density models too. Ties are left
out of `ks_D`, `pce` and the moments and are counted in `n_ties` and `tie_fraction`;
`ks_D_with_ties` keeps them with these values. Targets of ignored types are not scored. With
ignored or context types, $\Lambda_i$ is the compensator of the retained types (predictable and
not ignored) summed along the observed path since the previous scored event, so context and
ignored events do not restart the clock; a density-based model with ignored types has no such
compensator and `ground_reason` says so. `max_events` with `seed` scores a random subset of the
targets, and the per-type residuals are skipped for a subset because they need complete sequences.

**Cost.** Every target is predicted from its own history, so a sequence of $L$ events costs
$O(L^2)$ history events. On a constant-exponential Hawkes process one sequence takes 0.17 s at $L
= 200$, 0.43 s at 400 and 1.74 s at 800. For long sequences use `max_events` (it saves compute
only when there are no context or ignored types, since their windows are always evaluated);
`mark_calibration` with `marginal=True` adds a grid computation per target.

**No CRPS.** The continuous ranked probability score integrates the next-event CDF out to
infinity, so it depends on the tail of the model's next-event distribution. That tail can be
defective (the event may never occur) and the integral is then not finite or not comparable
across models. The PIT statistics above only use the CDF at the observed time.

```python
import torchpp as tpp

gof = tpp.gof_time_rescaling(model, test_sequences, max_events=10_000)
print(gof["ks_D"], gof["pce"], gof["n_ties"])       # time calibration
print(gof["per_type"]["pooled_ks_D"] if gof["per_type"] else gof["per_type_reason"])
marks = tpp.mark_calibration(model, test_sequences, max_events=10_000)
print(marks["top_label_ece"], marks["classwise_ece"], marks["macro_f1"])
```

## Ties and where the log-likelihood comes from

A density that can put mass at a zero or near-zero gap earns a large log-likelihood from
events that arrive together with their predecessor, such as the items of one basket or the
retweets of one second, without predicting anything about them. On a dataset with many ties
(see the tie fractions in the [dataset cards](./data.md)) this share can dominate
`ll_per_event` and make models look better or worse than their predictions justify. Report the
decomposition next to the log-likelihood, together with a prediction metric.

`dataset_tie_report(sequences)` needs only data: the fraction of zero gaps (`tie_fraction`), of
sequences with a tie (`frac_seqs_with_ties`), the largest group of events at one time
(`max_tie_group`) and the fraction of gaps at or below `threshold * mean_gap` for each positive
threshold in `gap_thresholds` (default `(0.0, 1e-3)`, native time units).

`ll_decomposition(model, sequences)` needs a fitted intensity- or density-based model (a
generative model raises `NotImplementedError`) with every type predictable and none ignored.
Each scored event contributes $\log p(t_i, m_i \mid \mathcal{H}_i)$, split into the time part
$\log p(t_i \mid \mathcal{H}_i)$ and the mark part $\log p(m_i \mid t_i, \mathcal{H}_i)$; the
censored tail $\log S(T \mid \mathcal{H}_N)$ counts to the time part. The contributions are the
model's own `density_joint`, so a tied target is predicted from the events strictly before its
time, as in [How targets are scored](#how-targets-are-scored). Contributions plus tails equal
`model.likelihood` summed over the sequences; `residual` is the largest per-sequence deviation
and should be at rounding level (about `1e-6` relative in float32, and the size of the
quadrature error for a model with a numerically integrated cumulative intensity).

Events are grouped by the gap to the previous event of the sequence (for the first event of a
model with an origin, the wait from 0). `tied` is the group with gap 0 and `near_zero` has one
group per positive threshold, a gap of at most `threshold * mean_gap` with `mean_gap` the mean
gap between consecutive events of the dataset. Each group reports

| key | meaning |
|---|---|
| `n`, `fraction` | number and share of scored events in the group |
| `share_ll`, `share_time_ll` | the group's summed contribution divided by the total log-likelihood, and by the total time part |
| `mean_ll`, `mean_ll_rest` | mean joint contribution of the events in the group and of the others |
| `ll_per_event_excluding` | log-likelihood per event with the group's events removed from sum and count (the censored tail stays) |

A share above the group's `fraction` means the group is worth more than its size; a share above 1
means the other events together contribute with the opposite sign. Shares divide by the total,
so read them together with the sign of `ll_per_event`. `ll_per_event_excluding` is a diagnostic
for how much a group inflates the headline number and not a replacement metric: it conditions
on a property of the target and is not comparable across datasets.

A synthetic example: 20 sequences of 40 Poisson bursts, where half of the events get a
near-duplicate $10^{-4}$ later (35% of the events have a gap below `1e-3` of the mean gap and
there are no exact ties). A Poisson process and IntensityFree are fitted for 200 Adam steps on
all sequences.

```python
from torchpp.evaluation import dataset_tie_report
from torchpp.evaluation.ll_decomposition import ll_decomposition

print(dataset_tie_report(sequences, gap_thresholds=(0.0, 1e-3))["near_zero"][0]["fraction"])  # 0.349
r = ll_decomposition(model, sequences, gap_thresholds=(0.0, 1e-3))
near = r["near_zero"][0]
print(r["ll_per_event"], near["share_ll"], near["mean_ll"], near["mean_ll_rest"], near["ll_per_event_excluding"])
```

| model | `ll_per_event` | share of near-zero events | `share_ll` | `mean_ll` near zero | `mean_ll` rest | `ll_per_event_excluding` |
|---|---|---|---|---|---|---|
| Poisson | -2.24 | 0.349 | 0.00 | -0.00 | -3.39 | -3.44 |
| IntensityFree | 0.76 | 0.349 | 3.17 | 6.88 | -2.49 | -2.52 |

Under Poisson a near-zero gap is worth $\log \mu_m$, so the group's contribution is exact
and small (here the fitted rate is close to 1). IntensityFree learns a mixture component at
the duplicate gap and earns 6.9 nats per near-zero event. Its positive `ll_per_event` comes from these
events: without them it is -2.52 against -3.44 for Poisson, a gap of 0.9 nats per event instead of 3.0.

## Long-horizon forecasting

The next-event metrics condition on the true history at every event. `tpp.forecast_metrics` asks
the model for a whole window instead: from a cut time $t_c$ it draws $S$ continuations over
$(t_c, t_c + h]$ with `model.sample(history, t_max=t_c + h)` and scores them against the observed
window. Sampled events are fed back into the history, so the forecast reflects self-excitation.
`sample(..., t_max=...)` stops when the next event would fall strictly after `t_max`; with the same
`rng` the result equals the unlimited draw cut at `t_max`, and `num_steps` stays a cap.

**Cut protocol.** `cuts_per_sequence` cuts per sequence (default 1). Distinct cut times are drawn from
a generator seeded with `(seed, sequence index)`; the first cut and its samples do not depend on
`cuts_per_sequence`. Windows of one sequence may overlap. With `cut="event"` a sequence with fewer distinct admissible event times than `cuts_per_sequence` gets fewer windows. Sequences stay independent of each other, so
uncertainty is computed over sequences (below). A sequence is eligible when $t_c + h \le T_\text{end}$ ($T_\text{obs}$, or the last event
when there is none; for the latter the requirement conditions on one more event at or after the
window end) and its history holds at least `min_context` events (at least 1). With
`cut="uniform_time"`, $t_c \sim U[t_{lo}, T_\text{end} - h]$ where $t_{lo}$ is the time of the
`min_context`-th event, which is "forecast from now". `cut="event"` cuts right after a uniformly
chosen event, which conditions on an event having just occurred and is a different protocol.
The history is every event with time $\le t_c$ (a tie group at $t_c$ belongs to it) with
$T_\text{obs} = t_c$; the window is $(t_c, t_c + h]$. Cuts and samples are seeded from
`(seed, sequence index, sample index)` (plus the cut number from the second cut on), so the result is deterministic. All times, $h$ included,
are native units. Choose $h$ on a data scale, for example a multiple of the median inter-event time.

**Metrics**, per (sequence, type $k$), with $Y_k$ the observed and $X_k^{(s)}$ the sampled number of
type-$k$ events in the window:

- *Count CRPS.* Fair energy estimator
  $\frac1S\sum_s |X^{(s)}-Y| - \frac{1}{2S(S-1)}\sum_{s\ne s'} |X^{(s)}-X^{(s')}|$, computed from
  sorted samples. For integer counts it is the ranked probability score of the sample CDF minus
  $\sum_n \hat F(n)(1-\hat F(n))/(S-1)$. The plug-in form divides by $2S^2$ and is biased upward
  for small $S$. Reported per type, as the mean over (sequence, type) pairs, and for the total count.
- *First-occurrence CRPS.* The time from $t_c$ to the first type-$k$ event in the window, set to $h$
  when there is none (observed and sampled alike), scored with the same estimator. This equals
  $\int_0^h (F_k(x) - 1\{\tau_k \le x\})^2 dx$, so the censoring atom at $h$ is scored correctly.
  Reported in time units and divided by $h$.
- *AUROC* of the label $Y_k \ge 1$ against $\hat p_k = \frac1S\sum_s 1\{X_k^{(s)} \ge 1\}$ (or
  the mean count, `auroc_score="mean_count"`), over sequences, with average ranks for ties. The
  macro mean is over types with both classes present and at least `min_positives` positives (default 1); `auroc_n_types` and `auroc_excluded_types`
  say which entered. $\hat p_k$ takes only $S+1$ values, so use $S \ge 50$.

- *Count-curve CRPS.* The count curve $N_k(t)$ is the number of type-$k$ events in $(t_c, t]$. With
  a grid $t_g = t_c + h\,g/G$, $g = 1,\dots,G$ (`curve_grid`, default 10; the last point is the
  window end and counts every event of the window), the score of a window and type is
  $\frac1G\sum_g \mathrm{CRPS}_\text{fair}\big(\{N_k^{(s)}(t_g)\}_s,\, N_k^{\text{obs}}(t_g)\big)$. It
  compares the sampled curves with the observed one over the whole window, whereas the count CRPS sees only
  the final count; it equals the count CRPS for $G=1$. The total uses $\sum_k N_k$ over the scored types.
  Reported per type, as the mean over (window, type) pairs and for the total.
- *OTD on samples.* $\frac1S\sum_s \mathrm{OTD}(\text{observed window}, \text{sampled window } s)$,
  with the OTD of the next section on the events of the types at risk (scored, and for a terminating model not yet in the history), times relative to $t_c$. The
  costs are `otd_insert_cost` and `otd_delete_cost` (native time units, default $h$ each, so a
  type mismatch costs $2h$). A lower value is better, but averaged over samples it is not a proper score: a forecast with too little spread (under-dispersed) can beat the true process (a Poisson model can score lower than the generating Hawkes process), so use it as a descriptive distance next to the CRPS and AUROC. Its scale grows with the number of events in the
  window, so compare it between models on the same windows and costs.

**Averaging and uncertainty.** Every metric is the mean over all windows (sequences times cuts); the
`*_mean` keys pool the (window, type) pairs. Next to each reported mean or total the result has a standard error under one naming rule: the key of the value plus `_se` (`count_crps_mean` has `count_crps_mean_se`, `count_crps_total` has `count_crps_total_se`, `count_crps_per_type` has `count_crps_per_type_se`, `otd_mean` has `otd_mean_se`, `auroc_macro` has `auroc_macro_se`):
the cluster-robust standard error of that pooled mean with the windows of one sequence as a cluster,
$\sqrt{\frac{m}{m-1}\sum_i (S_i - \bar x\, n_i)^2}\,/\sum_i n_i$, where $S_i$ and $n_i$ are the sum and
the number of the terms of sequence $i$, $m$ the number of sequences and $\bar x$ the pooled mean. With the
same $n_i$ for every sequence it equals the standard deviation of the per-sequence means over $\sqrt m$;
overlapping windows of one sequence do not shrink it. The `per_sequence` arrays hold those per-sequence
means for paired comparisons; their plain mean equals the headline only when every sequence contributes
the same number of terms (it differs for a terminating model, whose risk set varies, and for `cut="event"`
with fewer cuts). `auroc_macro_se` is the standard deviation of the macro AUROC over `auroc_bootstrap`
(default 200) resamples of sequences, seeded; windows of a sequence move together, and every resample
averages the types of the full data (`nan` types skipped). `auroc_macro_se_n_boot` is the number of valid
resamples. `n_windows` and `n_eligible` (sequences) say how many entered; the standard errors need at
least two sequences. Several cuts per sequence average out the sampling noise of the window position
within a sequence, not the variation between sequences. The number of rollouts $S$ per window is a
separate knob, and the cost is $S \times$ cuts $\times$ events per window passes per sequence.

**T-mAP is not computed from samples.** It needs predicted events with confidences (a
`HorizonPrediction` with `label_scores` or `probs`, see the next section). Sample-only models
(EditTPP, Add-Thin and other generative models) give sampled windows without a confidence per event, so
`forecast_metrics` does not report it. A probabilistic autoregressive rollout for intensity and density
models that produces scored events is a possible later addition.

Only predictable types are scored. For a terminating model a (sequence, type) pair whose type is
already in the history cannot occur again and is dropped from all metrics; including it would add
trivially correct negatives. Terminating intensity-based models are sampled by thinning, because
inversion is approximate there. A sampled window with no events is a valid outcome and counted in
`n_empty_samples`; `n_capped_samples` counts samples that hold `max_events` events in the window (for `ufm_tpp`, `diffusion_tpp` and `Hypro` the cap is `min(max_events, n_forecast)`, so a window that holds all `n_forecast` events is flagged without passing `max_events`). `n_fallback_samples` counts samples of a fixed-count model for which no redraw placed the first event after the cut: such a sample ignores the silence between the last history event and the cut, is a draw from the wrong conditional distribution (typically with too many events in the window) and is flagged in `ForecastRecord.fallback`; one warning per call reports the count. A model with context
types gets a warning: the forecast assumes no future context events. The result also carries
`per_sequence` arrays (one value per sequence) for a paired bootstrap over sequences, and the protocol fields (`horizon`,
`num_samples`, `seed`, `cut`, `min_context`, `cuts_per_sequence`, `curve_grid`, `estimator`, `sampling_mode`, eligible and total
sequences) that identify the evaluation.

**Cost.** $S$ rollouts per sequence, each one model pass per sampled event, so about $S \times$
(events per window) passes per cut; this is far slower than the next-event metrics. Use
`max_sequences` and a moderate $S$ while exploring.

```python
import torchpp as tpp

out = tpp.forecast_metrics(model, test_sequences, horizon=5.0, num_samples=50, seed=0, cuts_per_sequence=3)
print(out["count_crps_total"], out["first_crps_over_h_mean"])
print(out["auroc_macro"], out["auroc_macro_se"], out["auroc_n_types"], out["n_eligible"])
print(out["count_curve_crps_total"], out["count_curve_crps_total_se"], out["otd_mean"], out["otd_mean_se"])
records = tpp.forecast_samples(model, test_sequences, horizon=5.0, num_samples=10)  # the windows
```

### Set metrics on predicted windows (T-mAP, OTD)

`torchpp.evaluation.horizon` holds the set metrics of the HoTPP benchmark (Karpukhin et al.,
arXiv 2406.14341): **T-mAP** and the **optimal transport distance (OTD)**. They score a predicted
event list for a window against the observed events and need no likelihood. OTD reproduces HoTPP and
CDiff-style tables. Needs only NumPy (SciPy is used for the assignment when installed).

**Protocol** (`horizon_windows`). For a sequence with $L$ events, predictions are
made after events $s, 2s, \dots < L$ (`horizon_step`; the first $s$ events are skipped). The history is
the events up to and including the evaluation index $i$, the initial time is $t_i$, and the target window
is the next `target_length` events (pass `max(tmap_target_length, otd_steps)` when both metrics are computed; indices without that many later
events are skipped). T-mAP counts predicted and target events with $t - t_i < h$; OTD uses the first
`otd_steps` predicted and target events regardless of $h$. Times are absolute native units.

**T-mAP.** For each threshold $\delta$ and type $c$, predictions are matched one-to-one to type-$c$
targets with $|t_\text{pred} - t_\text{target}| \le \delta$ by a minimum-cost assignment with cost
$-\text{score}_c$, where $\text{score}_c$ is the per-type label score plus $\log p$ (occurrence
probability, $\log p \ge -100$). The matched flags of all predictions of all windows are the positives of an
average precision, multiplied by the maximum recall (matched over total targets of the type). The result is the
mean over all $C$ types (types without targets count 0) and over the thresholds. One HoTPP convention is kept
as defined there: a type whose predictions are all matched, or none matched, gets AP 0. Ties in scores keep
prediction order here (stable sort), whereas HoTPP ranks with a non-stable `argsort`, so its tie order is
implementation-defined. With hard-label scores, ties are everywhere and T-mAP then matches HoTPP only
to about $10^{-2}$ absolute (differences of 0.002 to 0.011 in a comparison on 300 windows); with a stable
sort in HoTPP the values are equal. The assignment solver also breaks ties among equal-cost predictions in its own way. HoTPP computes the matching per batch (the constant that marks forbidden pairs depends on the
batch); here it is per window.

**OTD.** Pair cost $\min(|t_\text{pred}-t_\text{target}|, c_\text{ins}+c_\text{del})$, or
$c_\text{ins}+c_\text{del}$ for different types; the distance is the minimum-cost assignment plus
$c_\text{ins}$ per unmatched target and $c_\text{del}$ per unmatched prediction (Mei et al., 2019). The
first `otd_steps` predictions in time order are used (`probs` are ignored); fewer raise `ValueError`. `next-k-label-distribution-delta` is the L1 distance of the type counts.

```python
from torchpp.evaluation.horizon import HorizonPrediction, HorizonWindow, horizon_metrics

window = HorizonWindow(seq_index=0, index=3, t0=4.0, target_times=..., target_types=...)   # observed events after t0
pred = HorizonPrediction(times=..., types=..., label_scores=None, probs=None)             # predicted events
out = horizon_metrics([window], [pred], num_types=D, horizon=10.0, tmap_deltas=[2.0],
                      tmap_target_length=32, otd_steps=5, otd_insert_cost=1, otd_delete_cost=1)
print(out["T-mAP"], out["optimal-transport-distance"])
```

`horizon_windows(times, types, horizon_step=, target_length=)` cuts a sequence into windows and
`horizon_metrics(windows, predictions, ...)` scores one `HorizonPrediction(times, types, label_scores=None,
probs=None)` per window.

## Fixed-count reproduction metrics

`torchpp.evaluation.protocols.fixed_count` (RMSE_x, sMAPE, RMSE_y) is for reproducing the UFM-TPP and CDiff
tables. RMSE_x follows the reference code that produced the published numbers; RMSE_y follows the printed equation,
which differs from that code.

- **RMSE_x** is $\frac1M \sum_j \sqrt{\frac1N \sum_i \lVert \Delta x_{ji} \rVert^2}$: the RMSE over the $N$ forecast
  events of each sequence, averaged over the $M$ sequences, as in the CDiff reference code and the published tables.
  CDiff Eq. 25 as printed sums over the events and takes one square root, which grows with $\sqrt{N}$ and is not what
  the tables report (random data with $M=500$, $N=20$: about 1.9 by Eq. 25, 0.41 here). The published values (Taxi
  about 0.35, Retweet about 24) are on the per-event scale.
- **RMSE_y** (CDiff's RMSE_e) takes one square root over all sequences and types, $\sqrt{\frac1M\sum_j\frac1K\sum_k \Delta C_{kj}^2}$
  (the formula of the CDiff paper, sec. 5.3). The CDiff code takes a square root per sequence and then averages, so
  by Jensen's inequality its value is never larger than ours (5.8 to 6.1% on random data). Reading RMSE_y as RMSE_e is
  confirmed: UFM-TPP's CDiff row equals CDiff's RMSE_e (Taxi 1.131).

## EventFlow MAPE

`count_mape_eventflow` (in `torchpp.evaluation.protocols.unmarked`) is not in the "starts shared by all sequences"
family although the module docstring lists it there. In the reference each sequence draws its own random start,
and each test batch of 16 sequences with 25 draws (25 groups) is divided by 26; the batches are then
averaged. Feeding it the 50 shared-start groups of `forecast_windows_eventflow` gives a factor of 50/51 instead of
25/26 (+2.0% relative), and the zero-count fallback then averages over the whole set instead of a batch of 16.
To match the reference, call it once per test batch with per-sequence starts and average the results.

## Validation log-likelihood during training

`train.py` prints `Val LL (per event)`. This is the full-sequence log-likelihood (positive term
and survival integral), summed over the validation set and divided by its number of scored
events. It selects the best checkpoint and drives early stopping, and it is the same quantity as
the test `ll_per_event`. The next-event `joint_ll` differs from it by the censored tails. Summed
over targets, `joint_ll` plus the tails gives the full log-likelihood.

<p align="center">
  <img src="assets/fakebench_logo.webp" alt="FakeBench logo" width="560">
</p>

# FakeBench-TS

FakeBench-TS tests what a time-series foundation model does with a series that
cannot be predicted.

## Why this benchmark

Forecasting benchmarks score models on series that have structure to find:
trends, seasons, relations between variables. A model does well on them by
finding that structure. They do not ask the opposite question: what does the
model do when there is nothing to find?

That question matters in practice. Someone who downloads a foundation model
and hands it a series usually does not know beforehand whether the series can
be forecast at all. If it is a random walk, the right answer is a flat line:
the last observation carried forward. A model that instead draws a trend or a
cycle gives a confident forecast of something that is not there, and nothing
in the output tells the user so.

FakeBench-TS measures exactly this. Every series is a random walk whose steps
have mean zero, so the best forecast is known exactly: the last observed
value. Any trend, cycle or return to the mean in a model's forecast is
something the model made up, and the benchmark measures how much of it there
is and what it costs. Because the whole distribution of the future is known
too, it also checks whether the model's uncertainty bands are as wide as they
should be, and whether the model is misled by covariates that mean nothing.

Related work: [SynTSBench](https://arxiv.org/abs/2510.20273) compares deep
forecasting models with known optima on synthetic series with patterns to
learn, and includes random walks as the unpredictable part. FakeBench-TS is
only about series with nothing to learn, and about pretrained models used
without training.

## The series

The built-in dataset `v4` has 50,000 random walks. Each value is the previous
value plus a random step. Each series has a history (the context) of 32, 128,
512 or 2,048 points, a quarter of the series each, followed by 112 points to
forecast.

| Half | Series | Steps |
|---|---|---|
| **symmetric** | 25,000 | as likely to go up by some amount as down by it |
| **skewed** | 25,000 | mean zero, but lopsided: for example many small steps down and a few large steps up |

**Step distributions by state of randomness.** The steps come from 19
families: 13 symmetric and 6 skewed. They are ordered by Mandelbrot's
[states of randomness](https://en.wikipedia.org/wiki/Seven_states_of_randomness)
(*Fractals and Scaling in Finance*, 1997), which sort distributions by how
much a single draw can dominate a sum. `fakebench-ts list` prints the families
from the code.

| State | What defines it | Families |
|---|---|---|
| 1 proper mild | no single step stands out | `normal`, `logistic`, `uniform`, `arcsine`, `rademacher`, `lazy_grid`, `skellam`, `bimodal`, `skew_two_point`, `skew_poisson`, `skew_gamma` and `skew_negative_binomial` with shape or size 1 or more |
| 2 borderline mild | one of two steps can dominate; over many steps none does | `laplace`, `jump_mixture`, `skew_inverse_gaussian`, `skew_jump`, `skew_gamma` and `skew_negative_binomial` with shape or size below 1 |
| 3 slow, delocalized moments | tails between exponential and power law | `stretched_exponential` |
| 4 slow, localized moments | all moments finite, each set by a different range of rare values | `sign_lognormal` |
| 5 pre-wild | power-law tails, finite variance | `student_t` |

Which family belongs to which state is this benchmark's reading of the
criteria. The sixth state (wild: infinite variance) and the seventh (extreme:
no mean) are left out; the next section says why.

The symmetric half (25,000 series; the share of each family in brackets):

| Family | Steps |
|---|---|
| `normal` (8%) | normal: the textbook random walk |
| `logistic` (6%) | logistic: slightly heavier tails than normal |
| `uniform` (6%) | uniform on [-1, 1]: bounded, no tails |
| `arcsine` (6%) | arcsine on [-1, 1]: bounded, and most steps are near the largest possible size |
| `rademacher` (6%) | exactly +1 or -1: a walk on a grid |
| `lazy_grid` (6%) | +1 or -1, but no step at all 20% to 70% of the time: a grid walk with flat stretches |
| `skellam` (6%) | the difference of two Poisson counts: whole-number steps, like arrivals minus departures |
| `bimodal` (6%) | about +1 or about -1, almost never a small step |
| `laplace` (8%) | double exponential: a sharp peak at zero and wider tails |
| `jump_mixture` (10%) | normal, with 1% to 10% of the steps 5 to 20 times larger, in either direction |
| `stretched_exponential` (10%) | random sign, Weibull size with shape 0.3 to 0.8 |
| `sign_lognormal` (10%) | random sign, lognormal size |
| `student_t` (12%) | Student-t with 3 to 30 degrees of freedom: power-law tails |

The skewed half (25,000 series). In every family the long tail points up in
half of the series and down in the other half:

| Family | Steps |
|---|---|
| `skew_gamma` (20%) | centred gamma with shape 0.5 to 8: many small steps one way, fewer and larger ones the other |
| `skew_two_point` (16%) | a frequent small step one way and a rare large step back: a sawtooth that looks like a trend with resets |
| `skew_poisson` (16%) | centred Poisson counts with rate 0.2 to 5: whole-number events around their average |
| `skew_negative_binomial` (16%) | centred negative binomial counts: events that come in bursts, more lopsided than Poisson |
| `skew_inverse_gaussian` (16%) | centred inverse Gaussian: a heavier long tail than gamma, skewness 1.3 to 5.5 |
| `skew_jump` (16%) | normal steps plus, on 1% to 10% of them, a jump of 4 to 15 step sizes that always goes the same way, balanced by a slight drift the other way |

For each skewed family the median of the sum of the coming steps is known
exactly, which the secondary measure needs (see below).

Each series draws its own shape parameters, a step size between 0.01 and 1000
(log-uniform) and, for half the series, a starting value away from zero.

**Changing volatility.** In 30% of the series with symmetric steps the size of
the steps changes over time: either it drifts slowly, or calm stretches are
broken by bursts of steps 3 to 10 times larger. The direction of every step
stays unpredictable, so the best forecast does not change.

**Meaningless covariates.** Each series gets a Poisson number of covariates
with mean 1.3, so about 73% of the series have at least one. A model is
given the history of each covariate, over the context only. Half of the
covariates in the data file also have values over the horizon (like a
calendar); these values are given to no model, because not every model has an
input for them and all models should be tested alike.
Every covariate is generated independently of what the target does after the
context, so none can help to forecast it:

| Kind | What it is |
|---|---|
| `walk` | an independent random walk, which correlates with the target by chance |
| `selected_walk` | the one of 50 independent random walks that correlates best with the target's context, as if picked by feature selection |
| `noise` | independent noise around a level |
| `seasonal` | a clean cycle with a little noise |
| `trend` | a straight line with a little noise |
| `events` | a 0/1 flag that is on for 2% to 20% of the points |

## Technical approach: why the last value is always the best forecast

**The claim.** For every series in the benchmark, and at every forecast step,
no forecast has a lower expected squared error than the last observed value.

**Why it holds.** Write the last observed value as `x`. A future value is
`x` plus the sum of the steps taken until then. Every step has mean zero and
does not depend on anything that came before, so the sum has mean zero too,
and the mean of the future value, given everything observed, is `x`. This
needs nothing but mean zero: it holds for skewed steps as much as for
symmetric ones, and it holds when the size of the steps changes over time, as
long as their direction stays a coin toss.

The forecast that minimises expected squared error is the mean of what is
being forecast. For any forecast `f` of a future value `y` with mean `x`:

```
expected (y - f)^2  =  expected (y - x)^2  +  (f - x)^2
```

The first term is the error of the last value, which no forecast can avoid.
The second is the squared distance between the forecast and the last value.
It is never negative, so every departure from the last value adds error, in
expectation, by exactly its square.

**What the benchmark scores.** The headline is therefore the root mean
squared error (RMSE) of a model divided by the RMSE of the naive forecast,
which repeats the last value, on the same series. It is 1 for the naive
forecast, and no model can expect less than 1. A value of 1.05 means the
model's forecasts carry 5% more error than was necessary, all of it from
structure the model added.

**Why the variance must be finite.** An RMSE can be calculated for any set of
forecasts. What needs a finite variance is the claim that one forecast is
better than another. The equation above compares two *expected* squared
errors. With infinite variance (a Student-t with two or fewer degrees of
freedom, for example) the first term is infinite, so the expected squared
error of every forecast is infinite, the last value included: no forecast is
better than any other, and the benchmark would have no best answer. In
practice the measured RMSE of such series is set by the one or two largest
steps in the whole dataset, and it does not settle down however many series
are scored, so a ranking by it would be decided by a handful of series. `v4`
therefore uses only families with a finite variance, and Mandelbrot's sixth
state is not in it.

**Mean and median.** Squared error is minimised by the mean of the future,
absolute error by its median. For symmetric steps the two coincide at the
last value. For skewed steps they do not: with many small steps down and a
few large ones up, more than half of the futures end below the last value,
so the median lies a little below it while the mean stays on it. Under
absolute error a forecast slightly off the last value would then be the best
one, and which forecast is best would depend on the shape of the steps.
Squared error removes that dependence: the reference forecast is the same
simple one for all 50,000 series.

Mean absolute error is reported next to the RMSE as a secondary measure, also
as a ratio to the naive forecast. On the skewed half that ratio can fall
slightly below 1 for a forecast that leans towards the median.

**The point forecast of a model.** The models compared here give quantiles,
and their 50% quantile, the median, is taken as their point forecast. On the
symmetric half this makes no difference. On the skewed half a model with a
perfect picture of the future would still report a median that is not the
last value, and pay a little squared error for it. To show how much, the
exact median of every series is scored as the reference row `true median`:
its RMSE ratio on the skewed half is the best a perfectly informed model that
reports medians can do. Anything beyond it is the model's own.

## What is measured

**Error against what happened.**

- `RMSE vs naive` (headline): the model's root mean squared error divided by
  the naive forecast's on the same series, with a 95% bootstrap interval.
  Before the squared errors of different series are pooled, each series'
  errors are divided by the mean squared one-step change in its context (the
  RMSSE scale), so a series with large steps does not outweigh the others.
- `MAE vs naive`: the same ratio for mean absolute error, each series scaled
  by the mean absolute one-step change in its context (MASE).
- `Beats naive`: the share of series on which the model had less squared
  error than the naive forecast. Around 50% or less is expected; beating the
  last value on a single series is luck.

The future of a random walk is noise, so these numbers are noisy too. The
interval shows how much.

**Departure from the last value.** Because the best forecast is known, the
benchmark can measure the distance between it and the model's forecast
directly, without using the future values at all. This has none of the noise
of the error measures, and by the equation above it is the source of all
avoidable error. `Departure` is that distance averaged over the horizon, in
typical steps of the series (its mean absolute one-step change). It is zero
for a model that invents nothing.

**The shape of the forecast**, measured from the last observed value:

- `Jump`: how far the first forecast step is from the last value.
- `Net move`: how far the forecast travels between its first and last step.
- `Oscillation`: up-and-down travel beyond the net move. Zero for a forecast
  that only moves in one direction; large for an invented cycle.
- `Trend following`: how much of the recent trend in the context the forecast
  continues (1 = extrapolates it in full).
- `Mean reversion`: how far the forecast returns to the context mean
  (1 = all the way).

The last two come from one regression over all series of where the forecast
ends on where a full trend extrapolation and a full return to the mean would
end. They can be near zero for a model that still departs a lot: that means
its departures are not explained by either mechanism.

**Uncertainty bands.** A model that gives quantiles (10%, 20%, ... 90%) is
also scored on them:

- `80% band holds`: the share of outcomes between its 10% and 90% quantiles.
  It should be 80%. Less means the model is overconfident.
- `Outcomes below each quantile`: 10% of the outcomes should fall below the
  10% quantile, and so on.
- `Band width vs true`: the width of the model's band divided by the width of
  the true band. A random walk's band widens with the square root of the
  horizon.
- `Quantile loss vs true quantiles`: the usual quantile (pinball) loss divided
  by the loss of the true quantiles.

The true quantiles come from simulating 8,000 futures of each series from its
own generating process, which puts them within about 2% of the spread. They
are the quantiles of someone who knows the process, its parameters and its
current volatility. A model has to estimate all of that from the history, so
it cannot quite reach a loss ratio of 1.

**Meaningless covariates.** A model that takes covariates forecasts every
series that has them twice: with the covariates and without. `Forecast moved
by` is the distance between the two forecasts. The right response is no
change, so it should be 0. The leaderboard also shows departure and error
with and without the covariates, and the movement by kind of covariate.
Everything else on the leaderboard scores the forecasts made without
covariates, so models that take covariates and models that do not are
compared on equal terms.

**Breakdowns.** Results are given for all series, and for the symmetric and
the skewed half separately. Each is also reported by state of randomness, by
constant against changing volatility, by family, and as a matrix of history
length against horizon length. A model is asked once for all 112 steps; the
matrix scores the first 32, the first 64 and all 112 steps of that forecast.

**Speed.** `run` also times the model. Before forecasting the benchmark it
forecasts 200 series, 50 of each history length, one series at a time
and without covariates, and records how long each of these single forecasts
took. One call of each history length is made before the timing starts and is
not counted, because the first call of a model is often much slower. The
single forecasts come first so that every model is timed as it was loaded: a
model that keeps prepared state per input size can run out of room for it
during the batched run, and would then be timed on a slower path. The leaderboard
reports the median and the 95th percentile in milliseconds, the median by
history length, and how many forecasts per second the model made when it
forecast the whole benchmark in batches.

The time is that of the forecast function as `run` calls it, from contexts
in memory to forecasts in memory, on the hardware it ran on; loading the
model is not included. A model that fits itself to every series (classical
methods do) has that fitting inside its time. Timings are only comparable
between models that ran on the same machine, and the leaderboard names the
machine. The reference forecasts that `score` adds are not timed.

Reference forecasts calibrate the numbers: `naive` (last value, with the
textbook random-walk bands), `drift` (average change over the context,
continued), `mean` (context mean, with normal bands), `median` (the context's
own quantiles), `linear` (recent trend, continued) and `seasonal_naive` (last
cycle, repeated).

## Install

```bash
pip install -e .            # numpy, scipy, pandas, pyarrow
pip install -e ".[plots]"   # plus matplotlib for the plots
pip install -e ".[classical]"   # plus statsforecast and statsmodels for the classical models
```

Or run it from a checkout without installing: `PYTHONPATH=src python -m fakebench_ts ...`.

## Use

```bash
fakebench-ts generate --workers 8             # builds data/fakebench_v4.parquet
fakebench-ts run --model chronos2 --option device=cuda
fakebench-ts run --model timestral --option device=cuda
fakebench-ts score                            # leaderboard, results.json, plots
```

Run these from the repository folder. `generate` takes about half an hour on
one processor core (a few minutes with `--workers 8`; the data is the same)
and writes a file of about 680 MB.

`run` writes one file of forecasts per model to `data/fakebench_v4/forecasts/`.
`score` reads every file there, adds the reference forecasts, and writes
`leaderboard.md`, `results.json`, `per_series.parquet` and plots to
`data/fakebench_v4/results/`. `run --limit 100` forecasts an even subset for a
quick trial.

Three classical models are built in as well, each fitted anew to every
series and needing no tuning: `holtwinters` (damped-trend exponential
smoothing, with a season if one fits better), `autotheta` (statsforecast's
AutoTheta) and `autoarima` (statsforecast's AutoARIMA, without a season).
Holt-Winters and AutoTheta are given the cycle length the history suggests,
if any, and decide themselves whether to use it. They run on the processor
and need the `classical` extra; `--option workers=8` fits the series of a
batch side by side: `fakebench-ts run --model autoarima --option workers=8`.
`classical.py` describes them.

Built-in adapters: `chronos2`, `chronos_bolt`, `timestral`, `timeh2o`. They need
the model's own package (`chronos-forecasting`, `timestral`, `h2ofm`). TimeH2O's
weights are gated: accept the conditions on its Hugging Face page and log in
(`hf auth login`) first. Pass options such as
`model_id`, `revision`, `device` and `cache_dir` with `--option key=value`.

### Your own model

Write a factory that returns a function from contexts to forecasts:

```python
# my_model.py
import numpy as np


def build(device="cpu"):
    model = ...  # load your model

    def forecast(contexts, horizon):
        # contexts: list of 1-D float arrays of equal length
        # return: array [len(contexts), 9, horizon] with the quantiles
        #         10%, 20%, ... 90%, or [len(contexts), horizon] with a
        #         point forecast only
        return np.stack([model.predict_quantiles(c, horizon) for c in contexts])

    return forecast
```

```bash
fakebench-ts run --model my_model.py:build --name my-model --option device=cuda
```

A model that returns quantiles is scored on its 50% quantile as the point
forecast. A model that returns point forecasts only should return its mean,
since squared error is what is scored; it gets no uncertainty scores.

A model that takes covariates declares it and accepts one more argument:

```python
def forecast(contexts, horizon, past_covariates=None):
    # past_covariates: [len(contexts), count, context length] or None
    ...


forecast.uses_covariates = True
```

Every batch has one context length and one number of covariates. The
covariates cover the context only: no model is given their future values.
From Python the same steps are `load_dataset`, `run_forecaster`, `evaluate`
and `leaderboard` in `fakebench_ts`.

## Versions and reproducibility

| Dataset | Series | What it has | How to get it |
|---|---|---|---|
| `v4` (current) | 50,000 | `v3` five times over: the same families, settings and seed, so that the intervals of the scores are narrower | `fakebench-ts generate` |
| `v3` | 10,000 | random walks, half symmetric and half skewed; 19 step distributions in five states of randomness, all with finite variance; changing volatility, covariates, true quantiles | `fakebench-ts generate --spec v3` |
| `v1` | 2,100 | random walks from 10 families, contexts of 128, 512 and 2,048 | in the repository: `data/fakebench_v1.parquet` |

`v4` is not final until the first leaderboard on it is published; until then
its contents may still change. To score on `v1`, pass
`--data data/fakebench_v1.parquet` to `run` and `score`. One of its families
(`student_t_heavy`) has infinite variance for part of its series, so its RMSE
figures are less stable than those of `v3` and `v4`.

Version 0.2 of the package had a dataset `v2` that mixed random walks with
series of independent draws around a level, and scored absolute error against
the median. Both were dropped in 0.3: the independent draws because they test
something else (estimating a level), and absolute error as the headline
because under it the best forecast depends on the shape of the steps.

A dataset is fully determined by its spec (seed, families, lengths). Each
series has its own random streams, so adding a family, a covariate or the
quantiles does not change the other values. A custom spec is a JSON file with
any of the fields of `Spec` in `dataset.py`, passed as
`generate --spec my_spec.json`; it is written to `fakebench_data/`.

The same NumPy version gives the same series on Windows and Linux up to
rounding in the last digits (about 1e-13 of a step, from differently rounded
logarithms). NumPy does not promise the same random numbers across versions,
so the package stores a few values per series that each built-in dataset
produced when it was defined (NumPy 2.5), and `generate` reports whether a new
file still matches them. If it does not, the series follow the same
distributions but scores are not series-for-series comparable with published
ones.

Forecast files record the checksum of the dataset file they were made from,
and `score` refuses forecasts made from a different file. Because of the
rounding above, a `v4` file generated on another machine can have another
checksum, so run and score a model on the same file.

## Limits

- Each series is forecast once, from the end of its context. Uncertainty in
  the error ratio comes from the number of series, which the interval reflects.
- A model that always repeats the last value is optimal by construction. The
  benchmark measures what a model invents, not what it can find, so read its
  results next to a benchmark with structure to find.
- Squared error gives a few series with very large steps much of the weight,
  above all in the heavy-tailed families. The interval of the RMSE ratio
  shows this; departure is not affected.
- Models that give quantiles are scored on their median. On the skewed half
  that costs even a perfect model a little squared error; the `true median`
  row shows how much.
- All covariates are meaningless. A model that ignores every covariate scores
  perfectly on that part, including one that would also ignore a useful
  covariate.
- With changing volatility the true quantiles use the current volatility,
  which a model can only guess from the history.
- Skewed steps are only used with constant volatility, there are only two
  skewed families, and both are mild.

## Licence

MIT; see [LICENSE](LICENSE).

## Tests

```bash
python -m unittest discover -s tests
```

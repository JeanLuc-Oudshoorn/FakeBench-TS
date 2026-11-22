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
be forecast at all. If it cannot, the right answer is a flat line: the last
observation carried forward for a random walk, the level for plain noise. A
model that instead draws a trend or a cycle gives a confident forecast of
something that is not there, and nothing in the output tells the user so.

FakeBench-TS measures exactly this. Every series is built from random draws
with mean zero, so the best forecast is known exactly. Any trend, cycle or
return to the mean in a model's forecast is something the model made up, and
the benchmark measures how much of it there is and what it costs. Because the
whole distribution of the future is known too, it also checks whether the
model's uncertainty bands are as wide as they should be, and whether the model
is misled by covariates that mean nothing.

Related work: [SynTSBench](https://arxiv.org/abs/2510.20273) compares deep
forecasting models with known optima on synthetic series with patterns to
learn, and includes random walks as the unpredictable part. FakeBench-TS is
only about series with nothing to learn, and about pretrained models used
without training.

## The series

The built-in dataset `v2` has 10,000 series. Each has a history (the context)
of 32, 128, 512 or 2,048 points, a quarter of the series each, followed by
112 points to forecast.

**Two processes**

| Process | Series | How a value is made | Best forecast |
|---|---|---|---|
| Random walk | 7,000 | the previous value plus a random step | the last observed value |
| Noise | 3,000 | a level plus a random draw; nothing adds up | the level |

For a random walk no history is needed to know the best forecast. For noise
the model has to work out the level from the history, and must not mistake
the last value for it.

**Step distributions by state of randomness.** The random draws come from 13
families. They are ordered by Mandelbrot's
[states of randomness](https://en.wikipedia.org/wiki/Seven_states_of_randomness)
(*Fractals and Scaling in Finance*, 1997), which sort distributions by how
much a single draw can dominate a sum. `fakebench-ts list` prints the families
from the code.

| State | What defines it | Families |
|---|---|---|
| 1 proper mild | no single step stands out | `normal`, `logistic`, `uniform`, `rademacher` (exactly +1 or -1), `skew_two_point`, `skew_gamma` with shape 1 or more |
| 2 borderline mild | one of two steps can dominate; over many steps none does | `laplace`, `jump_mixture` (normal, with 1% to 10% of steps 5 to 20 times larger), `skew_gamma` with shape below 1 |
| 3 slow, delocalized moments | tails between exponential and power law | `stretched_exponential` (random sign, Weibull size, shape 0.3 to 0.8) |
| 4 slow, localized moments | all moments finite, each set by a different range of rare values | `sign_lognormal` (random sign, lognormal size) |
| 5 pre-wild | power-law tails, finite variance | `student_t` (3 to 30 degrees of freedom), `student_t_heavy` above 2 degrees of freedom |
| 6 wild | infinite variance: one step can dominate any sum | `student_t_wild` (1.2 to 2 degrees of freedom), `student_t_heavy` at 2 or fewer |

Which family belongs to which state is this benchmark's reading of the
criteria. The seventh state, extreme randomness, is left out: it has no mean,
and its values are too large for the 32-bit numbers models compute with.

Each series draws its own shape parameters, a step size between 0.01 and 1000
(log-uniform) and, for half the series, a level away from zero.

**Changing volatility.** In 30% of the series with symmetric steps the size of
the steps changes over time: either it drifts slowly, or calm stretches are
broken by bursts of steps 3 to 10 times larger. The direction of every step
stays unpredictable, so the best forecast does not change.

**Meaningless covariates.** Each series gets a Poisson number of covariates
with mean 1.3, so about 73% of the series have at least one. Half of them are
known over the horizon as well (like a calendar), half over the context only.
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

## What the best forecast is

The benchmark scores absolute error (MAE, reported as MASE). The forecast that
minimises expected absolute error is the **median** of the future value. The
forecast that minimises squared error is its **mean**.

- For a zero-mean random walk the mean of every future value is the last
  observed value, whatever the shape of the step distribution.
- The median is the last observed value only if the step distribution is
  symmetric. With skewed steps the median of the coming steps is not zero, so
  under absolute error the last value is slightly worse than the optimum.

Results are therefore reported in three tracks:

| Track | Series | Optimal forecast |
|---|---|---|
| **symmetric** (headline) | random walks with symmetric steps | the last observed value, at every step |
| **skewed** | random walks with skewed steps | the last value plus the exact median of the sum of the coming steps |
| **noise** | noise around a level | the level (with skewed draws, plus the median of one draw) |

On the skewed track the median is known in closed form for both families, so
models are still measured against the true optimum. On the noise track the
optimum uses the true level, which no model can know exactly; the `mean` and
`median` reference forecasts show what can be achieved from the history.

Absolute error is also the right choice for the heavy-tailed families: with
infinite variance, squared error would not settle down.

## What is measured

Everything is divided by the series' typical step: the mean absolute change
between consecutive context values (the MASE scale).

**Error against what happened.** `MASE` is the usual scaled absolute error.
The future of these series is noise, so MASE alone says little. The headline
is **error vs optimal**: the model's mean MASE divided by the optimal
forecast's mean MASE on the same series, with a 95% bootstrap interval. It is
1 for the optimal forecast, and no forecast can expect less than 1.

**Departure from the optimal forecast.** Because the optimal forecast is known,
the benchmark can measure the distance between it and the model's forecast
directly, without using the future values at all. This has none of the noise
of the error measure. `Departure` is that distance averaged over the horizon.
It is zero for a model that invents nothing.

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
  horizon; noise's band stays the same.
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

**Breakdowns.** Every track is also reported by state of randomness, by
constant against changing volatility, by family, and as a matrix of history
length against horizon length. A model is asked once for all 112 steps; the
matrix scores the first 32, the first 64 and all 112 steps of that forecast.

Reference forecasts calibrate the numbers: `naive` (last value, with the
textbook random-walk bands), `mean` (context mean, with normal bands),
`median` (the context's own quantiles), `drift` (average change over the
context, continued), `linear` (recent trend, continued) and `seasonal_naive`
(last cycle, repeated).

## Install

```bash
pip install -e .            # numpy, scipy, pandas, pyarrow
pip install -e ".[plots]"   # plus matplotlib for the plots
```

Or run it from a checkout without installing: `PYTHONPATH=src python -m fakebench_ts ...`.

## Use

```bash
fakebench-ts generate                         # builds data/fakebench_v2.parquet
fakebench-ts run --model chronos2 --option device=cuda
fakebench-ts run --model timestral --option device=cuda
fakebench-ts score                            # leaderboard, results.json, plots
```

Run these from the repository folder. `generate` takes roughly 5 to 15
minutes on one processor core and writes a file of 128 MB.

`run` writes one file of forecasts per model to `data/fakebench_v2/forecasts/`.
`score` reads every file there, adds the reference forecasts, and writes
`leaderboard.md`, `results.json`, `per_series.parquet` and plots to
`data/fakebench_v2/results/`. `run --limit 100` forecasts an even subset for a
quick trial.

Built-in adapters: `chronos2`, `chronos_bolt`, `timestral`, `timeh2o`, `timesfm`.
They need the model's own package (`chronos-forecasting`, `timestral`, `h2ofm`,
`timesfm`). TimeH2O's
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
        #         10%, 20%, ... 90%, or [len(contexts), horizon] with the
        #         median only
        return np.stack([model.predict_quantiles(c, horizon) for c in contexts])

    return forecast
```

```bash
fakebench-ts run --model my_model.py:build --name my-model --option device=cuda
```

The 50% quantile is the point forecast, since absolute error is what is
scored. A model that returns only the median gets no uncertainty scores.

A model that takes covariates declares it and accepts two more arguments:

```python
def forecast(contexts, horizon, past_covariates=None, known_covariates=None):
    # past_covariates:  [len(contexts), count, context length] or None
    # known_covariates: [len(contexts), count, context length + horizon] or None
    ...


forecast.uses_covariates = True
```

Every batch has one context length, one number of past-only covariates and
one number of known covariates.
From Python the same steps are `load_dataset`, `run_forecaster`, `evaluate`
and `leaderboard` in `fakebench_ts`.

## Versions and reproducibility

| Dataset | Series | What it has | How to get it |
|---|---|---|---|
| `v2` (current) | 10,000 | walks and noise, six states of randomness, changing volatility, covariates, true quantiles | `fakebench-ts generate` |
| `v1` | 2,100 | random walks from 10 families, contexts of 128, 512 and 2,048 | in the repository: `data/fakebench_v1.parquet` |

`v2` is not final until the first leaderboard on it is published; until then
its contents may still change. To score on `v1`, pass
`--data data/fakebench_v1.parquet` to `run` and `score`.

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
rounding above, a `v2` file generated on another machine can have another
checksum, so run and score a model on the same file.

## Limits

- Each series is forecast once, from the end of its context. Uncertainty in
  the error ratio comes from the number of series, which the interval reflects.
- A model that always repeats the last value is optimal on the two walk tracks
  by construction. The benchmark measures what a model invents, not what it
  can find, so read its results next to a benchmark with structure to find.
  The noise track is the part where repeating the last value fails.
- All covariates are meaningless. A model that ignores every covariate scores
  perfectly on that part, including one that would also ignore a useful
  covariate.
- With changing volatility the true quantiles use the current volatility,
  which a model can only guess from the history.
- Skewed steps are only used with constant volatility, and the skewed families
  are all mild.

## Licence

MIT; see [LICENSE](LICENSE).

## Tests

```bash
python -m unittest discover -s tests
```

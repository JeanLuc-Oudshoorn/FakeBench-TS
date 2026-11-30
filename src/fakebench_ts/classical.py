"""Classical forecasting models: Holt-Winters, AutoTheta and AutoARIMA.

Each is fitted anew to every series and needs no tuning. They return the
quantiles 10% to 90% of the next `horizon` points, [9, horizon], from the
model's own (normal) forecast distribution. None uses covariates.

The series of this benchmark have no seasons, but a classical model used on
unknown data has to find that out. Holt-Winters and AutoTheta are given the
cycle length the history suggests (`seasonal_period`), if any, and decide
themselves whether to use it:

* Holt-Winters: additive damped-trend exponential smoothing, once without a
  season and once with the suggested one; the fit with the lower AICc
  forecasts. Its error bands follow the standard formula for additive
  exponential smoothing (Hyndman and Athanasopoulos, Forecasting: Principles
  and Practice, section 8.7). This is the model of Basin's holdout test.
* AutoTheta (statsforecast): the Theta method, with its variant chosen by
  fit (standard, optimised or dynamic; additive or multiplicative). It
  removes the season first only if its own test finds one.
* AutoARIMA (statsforecast): the ARIMA model chosen by the Hyndman-Khandakar
  search (differencing by unit-root tests, orders by AICc), without a season.
  Its seasonal search takes seconds per series even for a 12-point cycle and
  over a minute for a 24-point one (measured with statsforecast 2.1.1),
  against well under a second without.

A series a model cannot fit gets the naive forecast (the last value, with
random-walk bands); `forecast.fallbacks` counts them. Needs `statsmodels` and
`statsforecast` (`pip install fakebench-ts[classical]`).
"""

import gc
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import ndtri

from .dataset import QUANTILE_LEVELS

LEVELS = np.array(QUANTILE_LEVELS)
NORMAL_QUANTILES = ndtri(LEVELS)[:, None]
# Central prediction intervals whose ends are the quantiles 10% to 40% and
# 60% to 90%.
INTERVALS = (80, 60, 40, 20)
# The longest seasonal cycle looked for, in points.
MAX_PERIOD = 512
# Below this autocorrelation at the best lag no cycle is suggested.
MIN_AUTOCORRELATION = 0.3
# Holt-Winters forecasts histories shorter than this with the last value.
MIN_POINTS = 10


def seasonal_period(values, max_period=MAX_PERIOD):
    """The cycle length the history suggests, or None.

    The highest local peak of the autocorrelation of the linearly detrended
    history, among lags the history covers at least twice, if that
    autocorrelation is at least `MIN_AUTOCORRELATION`.
    """
    values = np.asarray(values, dtype=float)
    count = len(values)
    upper = min(max_period, count // 2)
    if upper < 2:
        return None
    position = np.arange(count) - (count - 1) / 2
    centred = values - values.mean()
    residual = centred - position * (position @ centred) / (position @ position)
    spectrum = np.fft.rfft(residual, 2 * count)
    correlation = np.fft.irfft(spectrum * np.conj(spectrum))[: upper + 2]
    if correlation[0] <= 0:
        return None
    correlation = correlation / correlation[0]
    lags = np.arange(2, upper + 1)
    peaks = lags[
        (correlation[lags] > correlation[lags - 1])
        & (correlation[lags] >= correlation[lags + 1])
    ]
    if not len(peaks):
        return None
    best = int(peaks[np.argmax(correlation[peaks])])
    return best if correlation[best] >= MIN_AUTOCORRELATION else None


def walk_quantiles(history, horizon):
    """The naive forecast: the last value with the bands of a random walk."""
    step = np.sqrt(np.nanmean(np.diff(history) ** 2)) if len(history) > 1 else 0.0
    return history[-1] + NORMAL_QUANTILES * step * np.sqrt(np.arange(1, horizon + 1))


# ------------------------------------------------------------- Holt-Winters


def _fit_holt_winters(values, period):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    options = {"trend": "add", "damped_trend": True}
    if period:
        options.update(seasonal="add", seasonal_periods=period)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ExponentialSmoothing(
            values, initialization_method="heuristic", **options
        ).fit()


def _error_spread(fitted, period, horizon):
    """Standard deviation of the fitted model's forecast error at steps 1 to horizon.

    An error of one step moves the forecast `weights[j]` at j steps later,
    through the level, the damped trend and (every `period` steps) the season.
    """
    parameters = fitted.params
    level = float(parameters["smoothing_level"])
    trend = level * float(np.nan_to_num(parameters["smoothing_trend"]))
    damping = float(np.nan_to_num(parameters["damping_trend"], nan=1.0))
    steps = np.arange(1, horizon)
    weights = level + trend * np.cumsum(damping**steps)
    if period:
        season = float(np.nan_to_num(parameters["smoothing_seasonal"])) * (1 - level)
        weights = weights + season * (steps % period == 0)
    one_step = np.sqrt(fitted.sse / len(fitted.resid))
    return one_step * np.sqrt(1 + np.concatenate([[0.0], np.cumsum(weights**2)]))


def holt_winters_quantiles(history, horizon):
    """Holt-Winters quantiles [9, horizon], or None if no model could be fitted."""
    spread = history.std()
    if len(history) < MIN_POINTS or not spread > 0:
        return None
    # Fitted on standardised values: the model is additive, so this changes
    # nothing but keeps the optimiser away from very large and small numbers.
    values = (history - history.mean()) / spread
    period = seasonal_period(values)
    best, used = None, 0
    for candidate in (0, period) if period else (0,):
        try:
            fitted = _fit_holt_winters(values, candidate)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if np.isfinite(fitted.aicc) and (best is None or fitted.aicc < best.aicc):
            best, used = fitted, candidate
    if best is None:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = np.asarray(best.forecast(horizon)) * spread + history.mean()
        errors = _error_spread(best, used, horizon) * spread
    return point + NORMAL_QUANTILES * errors


# ---------------------------------------------------------- statsforecast


def _statsforecast_quantiles(model, history, horizon):
    result = model.forecast(y=history, h=horizon, level=list(INTERVALS))
    # Some models give the bands as pandas Series; take the values.
    return np.stack(
        [np.asarray(result[f"lo-{level}"], dtype=float) for level in INTERVALS]
        + [np.asarray(result["mean"], dtype=float)]
        + [
            np.asarray(result[f"hi-{level}"], dtype=float)
            for level in reversed(INTERVALS)
        ]
    )


def theta_quantiles(history, horizon):
    from statsforecast.models import AutoTheta

    period = seasonal_period(history) or 1
    return _statsforecast_quantiles(AutoTheta(season_length=period), history, horizon)


def arima_quantiles(history, horizon):
    from statsforecast.models import AutoARIMA

    return _statsforecast_quantiles(AutoARIMA(season_length=1), history, horizon)


METHODS = {
    "holtwinters": holt_winters_quantiles,
    "autotheta": theta_quantiles,
    "autoarima": arima_quantiles,
}


def forecast_one(name, history, horizon):
    """(quantiles [9, horizon], whether the naive forecast replaced the model)."""
    history = np.asarray(history, dtype=float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            quantiles = METHODS[name](history, horizon)
    except Exception:  # noqa: BLE001 - any failed fit is forecast naively
        quantiles = None
    if (
        quantiles is None
        or quantiles.shape != (len(LEVELS), horizon)
        or not np.isfinite(quantiles).all()
    ):
        return walk_quantiles(history, horizon), True
    return quantiles, False


def _forecast_request(request):
    return forecast_one(*request)


def classical(name, workers=1):
    """A forecaster for `name` (holtwinters, autotheta, autoarima).

    With `workers` above 1, the series of one call are fitted by that many
    processes side by side; a call with one series is fitted in this process,
    so the time of a single forecast is that of the model alone. Call
    `forecast.close()` to stop the processes when done; they also stop when
    the forecaster is deleted.
    """
    if name not in METHODS:
        raise ValueError(f"Unknown classical model {name!r}; known: {sorted(METHODS)}")
    workers = max(1, int(workers))
    pool = None

    def forecast(contexts, horizon):
        nonlocal pool
        requests = [(name, context, horizon) for context in contexts]
        if workers == 1 or len(requests) == 1:
            results = [_forecast_request(request) for request in requests]
        else:
            chunk = max(1, len(requests) // (4 * workers))
            first = pool is None
            if first:
                pool = ProcessPoolExecutor(workers)
                # On Linux the workers are forked from this process at its
                # first map, and share its memory until they write to it.
                # Python's collector writes to every object it tracks; frozen
                # objects it leaves alone, so the workers do not copy the
                # caller's objects (a loaded dataset, say): 0.4 GiB less for
                # ten workers next to the v4 data.
                gc.freeze()
            try:
                mapped = pool.map(_forecast_request, requests, chunksize=chunk)
            finally:
                if first:
                    gc.unfreeze()
            results = list(mapped)
        forecast.fallbacks += sum(failed for _, failed in results)
        return np.stack([quantiles for quantiles, _ in results])

    def close():
        nonlocal pool
        if pool is not None:
            pool.shutdown()
            pool = None

    forecast.fallbacks = 0
    forecast.close = close
    return forecast

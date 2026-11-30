"""Forecasters: reference baselines, a classical model, adapters for published
models, and the runner.

A forecaster is any callable ``forecast(contexts, horizon)`` that takes a list
of equal-length 1-D float arrays and returns one forecast per context, either

* point forecasts, shape ``[len(contexts), horizon]``, or
* quantiles at ``QUANTILE_LEVELS`` (10% to 90%), shape
  ``[len(contexts), 9, horizon]``; the 50% quantile is the point forecast.

The headline scores squared error, whose best forecast is the mean of the
future. A forecaster that returns point forecasts should return its mean. One
that returns quantiles is scored on its 50% quantile; for symmetric steps
that is the same thing.

A forecaster that can use covariates sets ``forecast.uses_covariates = True``
and accepts one more keyword argument, ``past_covariates`` of shape
``[len(contexts), count, context length]``. It is then asked for each series
with covariates twice, with and without them. Every covariate is given as its
history only. No model is given a covariate's values over the horizon, so
models with and without an input for future values are tested alike.

A factory builds a forecaster from keyword options. ``MODELS`` maps names to
factories; ``load_factory`` also accepts ``path/to/file.py:factory`` or
``package.module:factory`` for models that are not built in.
"""

import importlib
import importlib.util
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import ndtri

from .dataset import METADATA_KEY, QUANTILE_LEVELS
from .metrics import COVARIATE_SUFFIX, recent_slope

LEVELS = np.array(QUANTILE_LEVELS)
# How many standard deviations each quantile of a normal distribution is out.
NORMAL_QUANTILES = ndtri(LEVELS)[:, None]
# Single forecasts timed per model (see `measure_latency`).
LATENCY_REQUESTS = 200

# ---------------------------------------------------------------- baselines


def naive():
    """Repeat the last value, with the textbook random-walk bands around it.

    The best point forecast of every series. The bands are normal with the
    spread of the context's steps, widening with the square root of the horizon.
    """

    def forecast(contexts, horizon):
        ahead = np.sqrt(np.arange(1, horizon + 1))
        return np.array(
            [
                c[-1] + NORMAL_QUANTILES * np.sqrt(np.mean(np.diff(c) ** 2)) * ahead
                for c in contexts
            ]
        )

    return forecast


def mean():
    """Forecast the context mean, with normal bands of the context's spread."""

    def forecast(contexts, horizon):
        flat = np.ones(horizon)
        return np.array(
            [
                np.mean(c)
                + NORMAL_QUANTILES * np.std(c, ddof=1) * np.sqrt(1 + 1 / len(c)) * flat
                for c in contexts
            ]
        )

    return forecast


def median():
    """Forecast the context's own quantiles: as if the values were plain noise."""

    def forecast(contexts, horizon):
        return np.array(
            [np.repeat(np.quantile(c, LEVELS)[:, None], horizon, 1) for c in contexts]
        )

    return forecast


def _line(last, slope, horizon):
    return last + slope * np.arange(1, horizon + 1)


def drift():
    """Continue the average change over the whole context (random walk with drift)."""
    return lambda contexts, horizon: np.array(
        [_line(c[-1], (c[-1] - c[0]) / (len(c) - 1), horizon) for c in contexts]
    )


def linear():
    """Continue the least-squares trend of the last two horizons from the last value."""
    return lambda contexts, horizon: np.array(
        [_line(c[-1], recent_slope(c, horizon), horizon) for c in contexts]
    )


def seasonal_naive(period=24):
    """Repeat the last `period` values: an invented cycle."""
    period = int(period)
    return lambda contexts, horizon: np.array(
        [np.resize(c[-period:], horizon) for c in contexts]
    )


# ---------------------------------------------------------- classical model

# Central prediction intervals whose ends are the quantiles 10% to 40% and
# 60% to 90%.
INTERVALS = (80, 60, 40, 20)


def autotheta(season_length=1):
    """AutoTheta (needs `statsforecast`). Quantiles; no covariates.

    The Theta method, the M3 competition's winner, with its variant chosen by
    fit (standard, optimised or dynamic; additive or multiplicative), fitted
    anew to every series: a well-known classical model that needs no tuning.
    `season_length` 1 (the default) gives it no season, which these series do
    not have. The quantiles are the ends of its 20% to 80% prediction
    intervals; the 50% quantile is its point forecast. A series it cannot fit
    gets the naive forecast instead, counted in `forecast.fallbacks`.
    """
    from statsforecast.models import AutoTheta

    season_length = int(season_length)
    fallback = naive()

    def one(context, horizon):
        try:
            result = AutoTheta(season_length=season_length).forecast(
                y=np.asarray(context, dtype=float), h=horizon, level=list(INTERVALS)
            )
            quantiles = np.stack(
                [result[f"lo-{level}"] for level in INTERVALS]
                + [result["mean"]]
                + [result[f"hi-{level}"] for level in reversed(INTERVALS)]
            ).astype(float)
        except Exception:  # noqa: BLE001 - any failed fit is forecast naively
            quantiles = None
        if quantiles is None or not np.isfinite(quantiles).all():
            forecast.fallbacks += 1
            return fallback([context], horizon)[0]
        return quantiles

    def forecast(contexts, horizon):
        return np.stack([one(context, horizon) for context in contexts])

    forecast.fallbacks = 0
    return forecast


# ----------------------------------------------------------------- adapters


def _device(device):
    if device:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def at_quantile_levels(values, levels):
    """Quantiles [..., model levels] at `QUANTILE_LEVELS`, [..., 9].

    A level the model has is taken as it is; one it lacks is interpolated
    between its neighbours.
    """
    values, levels = np.asarray(values), np.asarray(levels, dtype=float)
    picked = np.empty(values.shape[:-1] + (len(LEVELS),), dtype=values.dtype)
    for position, level in enumerate(LEVELS):
        exact = np.flatnonzero(np.abs(levels - level) < 1e-9)
        if len(exact):
            picked[..., position] = values[..., exact[0]]
            continue
        above = int(np.searchsorted(levels, level))
        if above == 0 or above == len(levels):
            raise ValueError(f"The model's quantiles {levels} do not reach {level}")
        weight = (level - levels[above - 1]) / (levels[above] - levels[above - 1])
        picked[..., position] = (1 - weight) * values[..., above - 1] + weight * values[
            ..., above
        ]
    return picked


def chronos2(
    model_id="amazon/chronos-2",
    revision=None,
    device=None,
    batch_size=32,
    cache_dir=None,
):
    """Chronos-2 (needs `chronos-forecasting` 2.x). Quantiles; uses covariates."""
    import torch
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained(
        model_id,
        revision=revision,
        device_map=_device(device),
        torch_dtype=torch.float32,
        cache_dir=cache_dir,
    )

    def forecast(contexts, horizon, past_covariates=None):
        inputs = []
        for index, context in enumerate(contexts):
            item = {"target": np.asarray(context, dtype=np.float32)}
            if past_covariates is not None:
                item["past_covariates"] = {
                    f"past_{number}": np.asarray(values, dtype=np.float32)
                    for number, values in enumerate(past_covariates[index])
                }
            inputs.append(item)
        quantiles, _ = pipeline.predict_quantiles(
            inputs,
            prediction_length=horizon,
            quantile_levels=list(QUANTILE_LEVELS),
            batch_size=int(batch_size),
            cross_learning=False,
        )
        # Each element is [variate, step, level].
        return np.stack([q[0].T.float().cpu().numpy() for q in quantiles])

    forecast.uses_covariates = True
    return forecast


def chronos_bolt(
    model_id="amazon/chronos-bolt-base", revision=None, device=None, cache_dir=None
):
    """Chronos-Bolt (needs `chronos-forecasting`). Quantiles; no covariates."""
    import torch
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(
        model_id, revision=revision, device_map=_device(device), cache_dir=cache_dir
    )

    def forecast(contexts, horizon):
        quantiles, _ = pipeline.predict_quantiles(
            torch.tensor(np.asarray(contexts), dtype=torch.float32),
            prediction_length=horizon,
            quantile_levels=list(QUANTILE_LEVELS),
        )
        # [series, step, level]
        return quantiles.float().cpu().numpy().transpose(0, 2, 1)

    return forecast


def timestral(
    model_id="mistralai/Timestral-209M",
    revision=None,
    device=None,
    max_context=None,
    cache_dir=None,
):
    """Timestral (needs the `timestral` package). Quantiles; uses covariates."""
    from timestral import TimestralForecaster

    forecaster = TimestralForecaster.from_pretrained(
        model_id,
        revision=revision,
        device=_device(device),
        max_context=None if max_context is None else int(max_context),
        cache_dir=cache_dir,
    )

    def forecast(contexts, horizon, past_covariates=None):
        covariates = {}
        if past_covariates is not None:
            covariates["past_covariates"] = np.asarray(
                past_covariates, dtype=np.float32
            )
        result = forecaster.forecast(
            np.asarray(contexts, dtype=np.float32),
            prediction_length=horizon,
            **covariates,
        )
        # [series, variate, step, level] for the one target variate.
        quantiles = np.asarray(result.quantiles[:, 0].float().cpu())
        return at_quantile_levels(quantiles, result.quantile_levels).transpose(0, 2, 1)

    forecast.uses_covariates = True
    return forecast


def timeh2o(
    model_id="h2oai/timeh2o-v1",
    revision=None,
    device=None,
    batch_size=64,
    cache_dir=None,
):
    """TimeH2O (needs `h2ofm` and a Hugging Face login: the weights are gated).

    Quantiles. It takes covariates only together with their future values,
    which the benchmark gives to no model, so it forecasts without covariates.
    """
    from h2ofm import TimeH2O

    model = TimeH2O.from_pretrained(
        model_id,
        revision=revision,
        device=_device(device),
        cache_dir=cache_dir,
        batch_size=int(batch_size),
    )

    def forecast(contexts, horizon):
        results = model.forecast_many(
            np.asarray(contexts, dtype=np.float32),
            horizon,
            quantile_levels=list(QUANTILE_LEVELS),
        )
        # Each result is [step, level].
        return np.stack([result.quantiles.T for result in results])

    return forecast


MODELS = {
    "naive": naive,
    "mean": mean,
    "median": median,
    "drift": drift,
    "linear": linear,
    "seasonal_naive": seasonal_naive,
    "autotheta": autotheta,
    "chronos2": chronos2,
    "chronos_bolt": chronos_bolt,
    "timestral": timestral,
    "timeh2o": timeh2o,
}
BASELINES = ("naive", "mean", "median", "drift", "linear", "seasonal_naive")


def load_factory(name):
    """A built-in name, `file.py:factory` or `package.module:factory`."""
    if name in MODELS:
        return MODELS[name]
    location, separator, attribute = name.rpartition(":")
    if not separator:
        raise ValueError(
            f"Unknown model {name!r}. Built in: {', '.join(MODELS)}. For your own "
            "model pass path/to/file.py:factory or package.module:factory."
        )
    if location.endswith(".py"):
        path = Path(location).resolve()
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(location)
    return getattr(module, attribute)


# ------------------------------------------------------------------- runner


# How covariates reach a model; saved with the forecasts, so that forecasts
# made when models were also given future values are not mixed with these.
COVARIATES_GIVEN = "history only"


def _stack(series, length):
    """The history of a batch's covariates as [series, count, length].

    Some covariates in the data also have values over the horizon; those
    values are left out, so that every model is given the same.
    """
    rows = [[c.values[:length] for c in s.covariates] for s in series]
    return np.array(rows, dtype=np.float32)


def run_forecaster(forecaster, dataset, *, batch_size=64, limit=None, progress=None):
    """Forecast every series. Returns {series id: forecast}.

    Each series is forecast from its context alone. A forecaster that uses
    covariates also forecasts every series that has covariates a second time,
    with them; that forecast is stored under the series id plus `+cov`.

    Series are sent in batches of one context length (and, with covariates,
    one number of covariates). `limit` keeps an evenly spaced
    subset (for a quick trial); models then only compare on that subset.
    """
    selected = list(dataset)
    if limit is not None and limit < len(selected):
        picks = np.linspace(0, len(selected) - 1, int(limit)).round().astype(int)
        selected = [selected[i] for i in sorted(set(picks))]
    horizon = dataset.horizon
    groups = {}
    for series in selected:
        groups.setdefault((series.context_length, None), []).append(series)
    if getattr(forecaster, "uses_covariates", False):
        for series in selected:
            if series.covariates:
                key = (series.context_length, len(series.covariates))
                groups.setdefault(key, []).append(series)
    total = sum(len(group) for group in groups.values())
    shapes = {(horizon,), (len(QUANTILE_LEVELS), horizon)}
    forecasts, done = {}, 0
    for (length, *given), group in groups.items():
        for start in range(0, len(group), batch_size):
            batch = group[start : start + batch_size]
            # A copy, so a model cannot change the data it is scored against.
            contexts = [series.context.copy() for series in batch]
            if given == [None]:
                output, suffix = forecaster(contexts, horizon), ""
            else:
                output = forecaster(
                    contexts, horizon, past_covariates=_stack(batch, length)
                )
                suffix = COVARIATE_SUFFIX
            output = np.asarray(output)
            if output.dtype != np.float32:
                output = output.astype(float)
            if len(output) != len(batch) or output.shape[1:] not in shapes:
                raise ValueError(
                    f"The forecaster returned shape {output.shape}; expected "
                    f"{(len(batch), horizon)} or "
                    f"{(len(batch), len(QUANTILE_LEVELS), horizon)}"
                )
            if not np.isfinite(output).all():
                raise ValueError("The forecaster returned values that are not finite")
            forecasts.update(zip((s.series_id + suffix for s in batch), output))
            done += len(batch)
            if progress:
                progress(done, total)
    if len({forecast.ndim for forecast in forecasts.values()}) > 1:
        raise ValueError("The forecaster returned quantiles for some series only")
    return forecasts


def save_forecasts(forecasts, path, *, model, dataset, details=None):
    """Write forecasts with the precision the model gave them (32 or 64 bit)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = list(forecasts.values())
    single = all(forecast.dtype == np.float32 for forecast in values)
    table = pa.table(
        {
            "series_id": list(forecasts),
            "forecast": pa.array(
                [forecast.ravel() for forecast in values],
                pa.list_(pa.float32() if single else pa.float64()),
            ),
        }
    )
    metadata = {
        "model": model,
        "dataset_sha256": dataset.sha256,
        "covariates": COVARIATES_GIVEN,
        **(details or {}),
    }
    if values and values[0].ndim == 2:
        metadata["quantile_levels"] = list(QUANTILE_LEVELS)
    pq.write_table(
        table.replace_schema_metadata({METADATA_KEY: json.dumps(metadata)}), path
    )
    return path


def load_forecasts(path):
    """Returns (metadata, {series id: forecast})."""
    table = pq.read_table(path)
    metadata = json.loads((table.schema.metadata or {}).get(METADATA_KEY, b"{}"))
    metadata.setdefault("model", Path(path).stem)
    levels = metadata.get("quantile_levels")
    if levels is not None and tuple(levels) != QUANTILE_LEVELS:
        raise ValueError(f"{path} has quantiles at {levels}, not {QUANTILE_LEVELS}")
    column = table.column("forecast").combine_chunks()
    flat = column.values.to_numpy(zero_copy_only=False)
    offsets = column.offsets.to_numpy()
    forecasts = {}
    for index, series_id in enumerate(table.column("series_id").to_pylist()):
        forecast = flat[offsets[index] : offsets[index + 1]]
        forecasts[series_id] = forecast.reshape(len(levels), -1) if levels else forecast
    return metadata, forecasts


def measure_latency(forecaster, dataset, *, requests=LATENCY_REQUESTS):
    """Time single forecasts: one series, no covariates, the whole horizon.

    `requests` series are taken evenly from every context length and forecast
    one at a time, after one call of every context length that is not
    counted (the first call of a model is often much slower). The time is that of the forecaster as it is
    called here: from contexts in memory to forecasts in memory, on whatever
    hardware it runs on. Returns None when `requests` is 0.
    """
    lengths = sorted({series.context_length for series in dataset})
    chosen = []
    for length in lengths:
        group = [series for series in dataset if series.context_length == length]
        count = min(len(group), max(1, requests // len(lengths)))
        picks = np.linspace(0, len(group) - 1, count).round().astype(int)
        chosen += [group[i] for i in sorted(set(picks))]
    if not requests or not chosen:
        return None
    # One request of every context length that is not counted: the first
    # call for a new input size can include one-off preparation.
    for length in lengths:
        first = next(series for series in chosen if series.context_length == length)
        forecaster([first.context.copy()], dataset.horizon)
    rows = []
    for series in chosen:
        context = [series.context.copy()]
        started = perf_counter()
        forecaster(context, dataset.horizon)
        rows.append((series.context_length, 1000 * (perf_counter() - started)))
    times = np.array([row[1] for row in rows])
    return {
        "unit": "milliseconds for one forecast of one series without "
        "covariates, one request at a time",
        "requests": len(rows),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "by_context_length": {
            str(length): float(np.median([t for n, t in rows if n == length]))
            for length in lengths
        },
        "machine": platform.processor() or platform.machine(),
    }


def timed_run(forecaster, dataset, *, latency_requests=LATENCY_REQUESTS, **options):
    """Forecast every series, and time the model.

    Returns (forecasts, timing). `timing` holds the seconds the batched run
    took, the series it forecast per second, and under "latency" the time of
    single forecasts (see `measure_latency`).

    The single forecasts are timed first, on the model as it was loaded. A
    model may keep prepared state per input size within a memory budget (a
    cache of compiled or captured graphs, say); after the batched run, with
    its many batch sizes, such a budget can be used up and single requests
    would be timed on a slower path than a service that only gets single
    requests would use.
    """
    latency = measure_latency(forecaster, dataset, requests=latency_requests)
    started = perf_counter()
    forecasts = run_forecaster(forecaster, dataset, **options)
    seconds = perf_counter() - started
    timing = {
        "seconds": seconds,
        "forecasts_per_second": len(forecasts) / seconds if seconds > 0 else None,
        "batch_size": options.get("batch_size", 64),
    }
    if latency is not None:
        timing["latency"] = latency
    return forecasts, timing

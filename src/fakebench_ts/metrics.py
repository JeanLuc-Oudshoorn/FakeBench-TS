"""Score forecasts against the forecast that is known to be best.

Every series is a random walk whose steps have mean zero, so the mean of
every future value is the last observed value. Under squared error no
forecast can expect to do better than that value: the naive forecast.

Two kinds of measurement come out of this:

* **Error** against the values that actually followed. The headline is the
  root mean squared error as a ratio to the naive forecast's on the same
  series, with a bootstrap interval. It is noisy, because the future of a
  random walk is noise. Mean absolute error is reported next to it.
* **Departure** of the forecast from the last value. This needs no future
  values and has no noise from them: it is zero for a model that invents
  nothing. The expected squared error of a forecast is that of the naive
  forecast plus its squared departure, so departure is the part of the error
  that is the model's own doing.

Squared errors are divided by the mean squared one-step change of the context
(the RMSSE scale), absolute errors and distances by its mean absolute one-step
change (the MASE scale, called a typical step).

A forecast with quantiles is also scored on its uncertainty: how often the
outcomes fall inside its bands, and how its bands and its quantile loss
compare with the true quantiles of the generating process.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .dataset import MEDIAN, QUANTILE_LEVELS

# The recent trend a model might extrapolate is measured over this many
# horizons at the end of the context.
TREND_WINDOW_HORIZONS = 2
# Name under which the true distribution appears among the scored models: the
# true quantiles, with the exact median as the point forecast.
TRUE_MEDIAN = "true_median"
# All tracks together, where a dataset has more than one.
ALL = "all"
# A model that takes covariates forecasts a series with covariates twice. The
# forecast made with them is stored under the series id plus this suffix.
COVARIATE_SUFFIX = "+cov"
_LEVELS = np.array(QUANTILE_LEVELS)[:, None]
_BELOW = [f"below_{round(100 * level)}" for level in QUANTILE_LEVELS]
# Bootstrap draws made at a time (resamples x series). All 2,000 resamples
# of 50,000 series at once take 0.8 GB, and every resampled column as much.
_BOOTSTRAP_BLOCK = 1 << 22

DEFINITIONS = {
    "rmse_ratio": "Root mean squared error divided by that of the naive forecast "
    "(the last observed value) on the same series. The naive forecast is the "
    "mean of the future, so no forecast can expect less than 1; 1.10 means 10% "
    "more error than necessary. Each series' squared errors are divided by the "
    "mean squared one-step change in its context before they are pooled. The "
    "interval is a 95% bootstrap over series.",
    "rmsse": "Root mean squared scaled error: the root of the pooled scaled "
    "squared errors.",
    "mae_ratio": "Mean absolute error divided by that of the naive forecast, each "
    "series scaled by the mean absolute one-step change in its context (MASE). "
    "Under absolute error the best forecast is the median of the future, which "
    "for skewed steps lies a little away from the last value, so values just "
    "below 1 are possible there.",
    "mase": "Mean absolute error over the horizon divided by the mean absolute "
    "one-step change in the context; averaged over series.",
    "beats_naive": "Share of series where the model had less squared error than "
    "the naive forecast (ties count half). Around 0.5 or less is expected; "
    "beating it is luck.",
    "departure": "Mean absolute distance between the forecast and the last "
    "observed value over the horizon, in typical steps. 0 means nothing was "
    "invented.",
    "jump": "Absolute distance of the first forecast step from the last observed "
    "value.",
    "net_move": "Absolute net movement of the forecast between its first and last "
    "step: a trend or a reversion.",
    "oscillation": "Movement of the forecast beyond its net move (total up-and-down "
    "travel minus net move): cycles and wiggles. 0 for any forecast that moves in "
    "one direction only.",
    "trend_following": "How much of the context's recent trend the forecast "
    "continues: 1 means it extrapolates the trend of the last two horizons in "
    "full, 0 not at all, negative means it reverses it.",
    "mean_reversion": "How far the forecast returns to the context mean by the "
    "last step: 1 means all the way, 0 not at all.",
    "structure_r2": "Share of the variation in where forecasts end that trend "
    "following and mean reversion explain together.",
    "quantile_loss": "Mean quantile (pinball) loss over the nine quantiles from "
    "10% to 90% and the horizon, doubled so that the 50% quantile counts as "
    "absolute error, in typical steps.",
    "quantile_loss_ratio": "quantile_loss divided by the same loss for the true "
    "quantiles. The true quantiles are those of someone who knows the generating "
    "process, its parameters and its current volatility, so 1 is a floor that a "
    "model working from the history alone cannot quite reach.",
    "coverage_80": "Share of outcomes between the model's 10% and 90% quantiles. "
    "It should be 0.80; less means the band is too narrow (overconfident).",
    "calibration": "For each quantile from 10% to 90%, the share of outcomes "
    "below it (an outcome equal to it counts half). It should equal the level.",
    "band_width_ratio": "Width of the model's 10%-90% band divided by the width "
    "of the true band; median over series. 1 is the right width.",
    "covariate_shift": "Mean absolute distance between the forecast made with "
    "the covariates and the one made without, in typical steps. The covariates "
    "say nothing about the target, so 0 is correct.",
}


def mase_scale(context):
    """The typical step: the mean absolute one-step change."""
    return float(np.mean(np.abs(np.diff(context))))


def rmsse_scale(context):
    """The root mean squared one-step change."""
    return float(np.sqrt(np.mean(np.diff(context) ** 2)))


def recent_slope(context, horizon):
    """Least-squares slope per step over the end of the context."""
    window = np.asarray(context[-TREND_WINDOW_HORIZONS * horizon :], dtype=float)
    steps = np.arange(len(window)) - (len(window) - 1) / 2
    return float(steps @ (window - window.mean()) / (steps @ steps))


def split_forecast(forecast, horizon):
    """(point forecast, quantiles or None) from [horizon] or [levels, horizon]."""
    forecast = np.asarray(forecast, dtype=float)
    if not np.isfinite(forecast).all():
        raise ValueError("it has values that are not finite")
    if forecast.shape == (horizon,):
        return forecast, None
    if forecast.shape == (len(QUANTILE_LEVELS), horizon):
        return forecast[MEDIAN], forecast
    raise ValueError(
        f"its shape must be ({horizon},) or ({len(QUANTILE_LEVELS)}, {horizon}), "
        f"not {forecast.shape}"
    )


def _quantile_loss(quantiles, future):
    error = future - quantiles
    return 2 * float(np.mean(np.maximum(_LEVELS * error, (_LEVELS - 1) * error)))


def score_forecasts(dataset, forecasts, *, series_ids=None, steps=None):
    """Per-series scores and per-step curves for one model.

    `forecasts` maps series id to the forecast: the point forecast for each
    horizon step, or the quantiles [level, step] at `QUANTILE_LEVELS`, whose
    median is then the point forecast. `steps` scores only the first so many
    steps of each forecast, as if the horizon were that short. Returns a frame
    with one row per series and a dict of [series, step] arrays.
    """
    selected = [
        series
        for series in dataset
        if series_ids is None or series.series_id in series_ids
    ]
    rows, curves, filled = [], {}, {}

    def curve(name, values):
        # Each curve is one [series, step] array, filled row by row.
        if name not in curves:
            curves[name] = np.empty((len(selected), len(values)), values.dtype)
            filled[name] = 0
        curves[name][filled[name]] = values
        filled[name] += 1

    for series in selected:
        try:
            forecast, quantiles = split_forecast(
                forecasts[series.series_id], series.horizon
            )
        except ValueError as error:
            raise ValueError(f"Forecast for {series.series_id}: {error}") from None
        horizon = series.horizon if steps is None else steps
        forecast = forecast[:horizon]
        future = series.future[:horizon]
        scale = mase_scale(series.context)
        squared_scale = rmsse_scale(series.context) ** 2
        last = series.context[-1]
        distance = np.abs(forecast - last) / scale
        squared = (future - forecast) ** 2 / squared_scale
        naive_squared = (future - last) ** 2 / squared_scale
        # The shape the model drew, measured from the last observed value.
        path = (forecast - last) / scale
        net_move = path[-1] - path[0]
        uncertainty = {}
        if quantiles is not None:
            quantiles = quantiles[:, :horizon]
            width = (quantiles[-1] - quantiles[0]) / scale
            inside = (future >= quantiles[0]) & (future <= quantiles[-1])
            below = (future < quantiles) + 0.5 * (future == quantiles)
            uncertainty = {
                "quantile_loss": _quantile_loss(quantiles, future) / scale,
                "optimal_quantile_loss": np.nan,
                "coverage_80": inside.mean(),
                "band_width": width.mean(),
                "optimal_band_width": np.nan,
                **dict(zip(_BELOW, below.mean(axis=1))),
            }
            curve("coverage_80", inside.astype(float))
            true = series.quantile_forecast
            if true is not None:
                true = true[:, :horizon]
                true_width = (true[-1] - true[0]) / scale
                uncertainty["optimal_quantile_loss"] = (
                    _quantile_loss(true, future) / scale
                )
                uncertainty["optimal_band_width"] = true_width.mean()
                curve("band_width", width)
                curve("optimal_band_width", true_width)
        rows.append(
            {
                "series_id": series.series_id,
                "track": series.track,
                "family": series.family,
                "state": series.state,
                "volatility": series.volatility,
                "context_length": series.context_length,
                "msse": squared.mean(),
                "naive_msse": naive_squared.mean(),
                "mase": np.abs(future - forecast).mean() / scale,
                "naive_mase": np.abs(future - last).mean() / scale,
                "departure": distance.mean(),
                "jump": path[0],
                "net_move": net_move,
                "oscillation": np.abs(np.diff(path)).sum() - abs(net_move),
                "end_shift": path[-1],
                # What a model would add by the last step if it extrapolated the
                # recent trend, or returned to the context mean, in full.
                "trend_pull": recent_slope(series.context, horizon) * horizon / scale,
                "mean_pull": (series.context.mean() - last) / scale,
                **uncertainty,
            }
        )
        curve("squared_error", squared)
        curve("naive_squared_error", naive_squared)
        curve("departure", distance)
    if filled.get("coverage_80", len(rows)) != len(rows):
        raise ValueError("Either every forecast of a model has quantiles or none has")
    if any(count != len(rows) for count in filled.values()):
        raise ValueError("Some series have true quantiles and some have not")
    return pd.DataFrame(rows), curves


def _structure(frame):
    """Regress where forecasts end on the trend and mean-reversion pulls."""
    ends = frame["end_shift"].to_numpy()
    if len(ends) < 4 or np.ptp(ends) == 0:
        return {"trend_following": 0.0, "mean_reversion": 0.0, "structure_r2": 0.0}
    design = np.column_stack(
        [np.ones(len(ends)), frame["trend_pull"], frame["mean_pull"]]
    )
    coefficients, *_ = np.linalg.lstsq(design, ends, rcond=None)
    residual = ends - design @ coefficients
    return {
        "trend_following": float(coefficients[1]),
        "mean_reversion": float(coefficients[2]),
        "structure_r2": float(max(0.0, 1 - residual.var() / ends.var())),
    }


def _bootstrap_means(columns, *, bootstrap, seed=0):
    """The mean of every column in each of `bootstrap` resamples of its rows.

    `columns` maps names to arrays of the same length; returns the same names
    with an array of `bootstrap` means each. The resamples are drawn a block
    at a time from one generator, which gives the same draws, and the same
    means, as drawing them all at once.
    """
    count = len(next(iter(columns.values())))
    rng = np.random.default_rng(seed)
    block = max(1, _BOOTSTRAP_BLOCK // max(count, 1))
    means = {name: [] for name in columns}
    for start in range(0, bootstrap, block):
        picks = rng.integers(0, count, size=(min(block, bootstrap - start), count))
        for name, values in columns.items():
            means[name].append(values[picks].mean(1))
    return {name: np.concatenate(parts) for name, parts in means.items()}


def _uncertainty(frame, means):
    """The quantile part of a summary; empty for a model without quantiles."""
    if "quantile_loss" not in frame:
        return {}
    loss = frame["quantile_loss"].to_numpy()
    summary = {
        "quantile_loss": float(loss.mean()),
        "coverage_80": float(frame["coverage_80"].mean()),
        "calibration": [float(frame[name].mean()) for name in _BELOW],
        "band_width": float(frame["band_width"].mean()),
    }
    best = frame["optimal_quantile_loss"].to_numpy()
    if not np.isfinite(best).all():
        return summary  # a dataset without true quantiles
    ratios = means["quantile_loss"] / means["optimal_quantile_loss"]
    width = frame["band_width"].to_numpy()
    true_width = frame["optimal_band_width"].to_numpy()
    wide = true_width > 0
    return {
        **summary,
        "optimal_quantile_loss": float(best.mean()),
        "quantile_loss_ratio": float(loss.mean() / best.mean()),
        "quantile_loss_ratio_ci95": [
            float(v) for v in np.quantile(ratios, [0.025, 0.975])
        ],
        "band_width_ratio": float(np.median(width[wide] / true_width[wide]))
        if wide.any()
        else None,
    }


def _interval(values):
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def summarise(frame, *, bootstrap=2000, seed=0):
    """Aggregate one model's per-series scores."""
    msse = frame["msse"].to_numpy()
    naive_msse = frame["naive_msse"].to_numpy()
    mase = frame["mase"].to_numpy()
    naive_mase = frame["naive_mase"].to_numpy()
    columns = {"msse": msse, "naive_msse": naive_msse, "mase": mase}
    columns["naive_mase"] = naive_mase
    if "optimal_quantile_loss" in frame:
        best = frame["optimal_quantile_loss"].to_numpy()
        if np.isfinite(best).all():  # a dataset with true quantiles
            columns["quantile_loss"] = frame["quantile_loss"].to_numpy()
            columns["optimal_quantile_loss"] = best
    means = _bootstrap_means(columns, bootstrap=bootstrap, seed=seed)
    return {
        "series": len(frame),
        "rmse_ratio": float(np.sqrt(msse.mean() / naive_msse.mean())),
        "rmse_ratio_ci95": _interval(np.sqrt(means["msse"] / means["naive_msse"])),
        "rmsse": float(np.sqrt(msse.mean())),
        "naive_rmsse": float(np.sqrt(naive_msse.mean())),
        "mae_ratio": float(mase.mean() / naive_mase.mean()),
        "mae_ratio_ci95": _interval(means["mase"] / means["naive_mase"]),
        "mase": float(mase.mean()),
        "naive_mase": float(naive_mase.mean()),
        "beats_naive": float(np.mean((msse < naive_msse) + 0.5 * (msse == naive_msse))),
        "departure": float(frame["departure"].mean()),
        "departure_median": float(frame["departure"].median()),
        "departure_p90": float(frame["departure"].quantile(0.9)),
        "jump": float(frame["jump"].abs().mean()),
        "net_move": float(frame["net_move"].abs().mean()),
        "oscillation": float(frame["oscillation"].mean()),
        **_structure(frame),
        **_uncertainty(frame, means),
    }


def _by_horizon(curves, index):
    """Per-step curves over the series at `index`."""
    values = {
        "rmse": np.sqrt(curves["squared_error"][index].mean(0)).tolist(),
        "naive_rmse": np.sqrt(curves["naive_squared_error"][index].mean(0)).tolist(),
        "departure": curves["departure"][index].mean(0).tolist(),
    }
    if "coverage_80" in curves:
        values["coverage_80"] = curves["coverage_80"][index].mean(0).tolist()
    if "optimal_band_width" in curves:
        true = curves["optimal_band_width"][index]
        ratio = np.full(true.shape, np.nan)
        np.divide(curves["band_width"][index], true, out=ratio, where=true > 0)
        if np.isfinite(ratio).any(axis=0).all():
            values["band_width_ratio"] = np.nanmedian(ratio, axis=0).tolist()
    return values


def _covariate_effect(without, given, shift, covariates, *, bootstrap, seed=0):
    """What being given meaningless covariates did, on the same series.

    `without` and `given` are score frames with the same rows; `shift` is the
    distance between the two forecasts of each series; `covariates` holds the
    covariates of each series.
    """
    count = len(given)
    change = (given["departure"] - without["departure"]).to_numpy()
    msse, plain = given["msse"].to_numpy(), without["msse"].to_numpy()
    means = _bootstrap_means(
        {"msse": msse, "plain": plain, "change": change}, bootstrap=bootstrap, seed=seed
    )
    ratios = np.sqrt(means["msse"] / means["plain"])
    best = given["naive_msse"].mean()

    def part(mask):
        return {
            "series": int(mask.sum()),
            "covariate_shift": float(shift[mask].mean()),
            "departure_without": float(without["departure"][mask].mean()),
            "departure_with": float(given["departure"][mask].mean()),
        }

    kinds = sorted({c.kind for cs in covariates for c in cs})
    effect = {
        **part(np.ones(count, dtype=bool)),
        "covariate_shift_median": float(np.median(shift)),
        "departure_change": float(change.mean()),
        "departure_change_ci95": _interval(means["change"]),
        "rmse_ratio_without": float(np.sqrt(plain.mean() / best)),
        "rmse_ratio_with": float(np.sqrt(msse.mean() / best)),
        "error_with_vs_without": float(np.sqrt(msse.mean() / plain.mean())),
        "error_with_vs_without_ci95": _interval(ratios),
        # A series counts under every kind of covariate it has.
        "by_kind": {
            kind: part(np.array([any(c.kind == kind for c in cs) for cs in covariates]))
            for kind in kinds
        },
    }
    if "coverage_80" in given and "coverage_80" in without:
        effect["coverage_80_without"] = float(without["coverage_80"].mean())
        effect["coverage_80_with"] = float(given["coverage_80"].mean())
    return effect


def _parts(frame):
    """(name, rows) for all series together and for each track.

    A dataset with a single track has no separate `all`.
    """
    tracks = list(frame.groupby("track", sort=True))
    if len(tracks) > 1:
        yield ALL, frame
    yield from tracks


class _TrueForecasts(Mapping):
    """The true distribution of every series as a forecast, made when asked for.

    Made up front for every series, the true quantiles of v4 take 0.4 GB.
    """

    def __init__(self, dataset, with_quantiles):
        self._series = {series.series_id: series for series in dataset}
        self._with_quantiles = with_quantiles

    def __getitem__(self, series_id):
        series = self._series[series_id]
        if self._with_quantiles:
            return series.quantile_forecast
        return series.median_forecast

    def __iter__(self):
        return iter(self._series)

    def __len__(self):
        return len(self._series)


def evaluate(dataset, forecasts_by_model, *, bootstrap=2000, horizons=(32, 64)):
    """Score several models on the series all of them forecast.

    Results are given for all series together (`all`) and for each track.
    Besides the full horizon, each model is scored on the first `horizons`
    steps of the same forecasts, for every context length: the matrix under
    `by_horizon_length` (horizon, then context length or `all`).

    The true distribution is always scored too, as the model `true_median`:
    the true quantiles where the dataset has them, with the exact median as
    the point forecast. With symmetric steps that is the naive forecast. With
    skewed steps it shows what a perfect model that reports its median scores.

    A model's forecasts made with covariates (ids ending in `+cov`) are
    compared with its own forecasts of the same series without them, under
    `covariates`. Everything else scores the forecasts made without.

    Returns (results, per_series): a nested dict ready for JSON and one frame
    with a row per model and series.
    """
    if TRUE_MEDIAN in forecasts_by_model:
        raise ValueError(f"The model name {TRUE_MEDIAN!r} is reserved")
    with_quantiles = all(series.quantile_offset is not None for series in dataset)
    plain = {TRUE_MEDIAN: _TrueForecasts(dataset, with_quantiles)}
    given = {}
    for model, forecasts in forecasts_by_model.items():
        plain[model] = {
            key: value
            for key, value in forecasts.items()
            if not key.endswith(COVARIATE_SUFFIX)
        }
        given[model] = {
            key[: -len(COVARIATE_SUFFIX)]: value
            for key, value in forecasts.items()
            if key.endswith(COVARIATE_SUFFIX)
        }
    shared = set.intersection(*(set(f) for f in plain.values()))
    if not shared:
        raise ValueError("The models have no forecast series in common")
    cuts = sorted(h for h in set(horizons) if 2 <= h < dataset.horizon)
    cuts.append(dataset.horizon)
    results = {
        "benchmark": {
            "name": dataset.spec["name"],
            "sha256": dataset.sha256,
            "horizon": dataset.horizon,
            "horizons": cuts,
            "quantile_levels": list(QUANTILE_LEVELS),
            "series": len(dataset),
            "scored_series": len(shared),
            "primary_metric": "rmse_ratio",
        },
        "definitions": DEFINITIONS,
        "models": {},
    }
    by_id = {series.series_id: series for series in dataset}
    groups = (
        ("track", True),
        ("family", False),
        ("state", True),
        ("volatility", True),
        ("context_length", True),
    )
    frames = []
    for model, forecasts in plain.items():
        frame, curves = score_forecasts(dataset, forecasts, series_ids=shared)
        tracks = {}
        for track, rows in _parts(frame):
            tracks[track] = {
                "overall": summarise(rows, bootstrap=bootstrap),
                **{
                    f"by_{column}": {
                        str(name): summarise(group, bootstrap=bootstrap)
                        for name, group in rows.groupby(column, sort=ordered)
                    }
                    for column, ordered in groups
                    if column != "track" or track == ALL
                },
                "by_horizon": _by_horizon(curves, rows.index.to_numpy()),
            }
        for steps in cuts:
            cut = (
                frame
                if steps == dataset.horizon
                else score_forecasts(
                    dataset, forecasts, series_ids=shared, steps=steps
                )[0]
            )
            for track, rows in _parts(cut):
                tracks[track].setdefault("by_horizon_length", {})[str(steps)] = {
                    "all": summarise(rows, bootstrap=bootstrap),
                    **{
                        str(length): summarise(group, bootstrap=bootstrap)
                        for length, group in rows.groupby("context_length", sort=True)
                    },
                }
        frames.append(frame.assign(model=model, covariates_given=False))
        twice = shared & set(given.get(model, ()))
        if twice:
            # The same series again, forecast with their covariates.
            other, _ = score_forecasts(dataset, given[model], series_ids=twice)
            same = frame[frame["series_id"].isin(twice)].reset_index(drop=True)
            shift = np.array(
                [
                    np.mean(
                        np.abs(
                            split_forecast(given[model][i], dataset.horizon)[0]
                            - split_forecast(forecasts[i], dataset.horizon)[0]
                        )
                    )
                    / mase_scale(by_id[i].context)
                    for i in other["series_id"]
                ]
            )
            for track, rows in _parts(other):
                index = rows.index.to_numpy()
                tracks[track]["covariates"] = _covariate_effect(
                    same.loc[index].reset_index(drop=True),
                    rows.reset_index(drop=True),
                    shift[index],
                    [by_id[i].covariates for i in rows["series_id"]],
                    bootstrap=bootstrap,
                )
            frames.append(other.assign(model=model, covariates_given=True))
        results["models"][model] = {"tracks": tracks}
    return results, pd.concat(frames, ignore_index=True)

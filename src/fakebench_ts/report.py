"""Leaderboard tables and plots from scored results."""

import numpy as np

from .dataset import QUANTILE_LEVELS
from .distributions import STATES
from .metrics import ALL, TRUE_MEDIAN, split_forecast

TRACK_ORDER = (ALL, "symmetric", "skewed")
TRACK_NOTES = {
    ALL: "Every series is a random walk whose steps have mean zero, so the mean "
    "of every future value is the last observed value. Under squared error no "
    "forecast can expect to beat the last value (`naive`).",
    "symmetric": "Random walks whose step distributions are symmetric around "
    "zero. The last observed value is both the mean and the median of every "
    "future value, so it is the best forecast under squared and under absolute "
    "error.",
    "skewed": "Random walks whose step distributions have mean zero but are "
    "skewed. The last value is still the mean of every future value and so "
    "the best forecast under squared error. The median of the future lies a "
    "little away from it; `true median` shows what a forecast of the exact "
    "median scores.",
}

# Categorical colours in a fixed order; a model keeps its colour across plots.
SERIES_COLOURS = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)
SURFACE, INK, INK_SECONDARY, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
STATE_TICKS = {
    1: "1 proper\nmild",
    2: "2 borderline\nmild",
    3: "3 slow,\ndelocalized",
    4: "4 slow,\nlocalized",
    5: "5 pre-wild",
    6: "6 wild",
}


def _label(name):
    return "*true median, true quantiles*" if name == TRUE_MEDIAN else name


def _cell(row):
    return f"{row['rmse_ratio']:.3f} ({row['departure']:.2f})"


def _matrix(results, track, names):
    """Context length against horizon length: error ratio and departure."""
    horizons = results["benchmark"]["horizons"]
    any_model = results["models"][names[0]]["tracks"][track]["by_horizon_length"]
    lengths = [k for k in any_model[str(horizons[-1])] if k != "all"]
    label = "all series" if track == ALL else f"{track} track"
    lines = [
        "",
        f"### History length against horizon length ({label})",
        "",
        "Rows are the number of points the model was given, columns the number "
        "of forecast steps scored (the first steps of the same "
        f"{horizons[-1]}-step forecast). Each cell: RMSE vs naive, with "
        "departure in brackets.",
    ]
    for name in names:
        if name == TRUE_MEDIAN:
            continue
        cells = results["models"][name]["tracks"][track]["by_horizon_length"]
        lines += [
            "",
            f"**{name}**",
            "",
            "| History | " + " | ".join(f"{h} steps" for h in horizons) + " |",
            "|---|" + "---|" * len(horizons),
        ]
        for length in [*lengths, "all"]:
            row = (_cell(cells[str(h)][length]) for h in horizons)
            label = "all lengths" if length == "all" else f"{length} points"
            lines.append(f"| {label} | " + " | ".join(row) + " |")
    return lines


def _bands(scored, names):
    """How well each model's quantiles describe the uncertainty."""
    names = [n for n in names if "coverage_80" in scored[n]["overall"]]
    if not names:
        return []
    lines = [
        "",
        "### Uncertainty bands",
        "",
        "For models that give quantiles. The band between a model's 10% and 90% "
        "quantiles should hold 80% of the outcomes, and 10%, 50% and 90% of the "
        "outcomes should fall below those three quantiles.",
        "",
        "| Model | Quantile loss vs true quantiles (95% interval) | 80% band holds "
        "| Band width vs true | Outcomes below the 10% / 50% / 90% quantile |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        row = scored[name]["overall"]
        loss, width = "n/a", "n/a"
        if "quantile_loss_ratio" in row:
            low, high = row["quantile_loss_ratio_ci95"]
            loss = f"{row['quantile_loss_ratio']:.3f} ({low:.3f} to {high:.3f})"
            if row["band_width_ratio"] is not None:
                width = f"{row['band_width_ratio']:.2f}"
        below = " / ".join(f"{row['calibration'][i]:.0%}" for i in (0, 4, 8))
        lines.append(
            f"| {_label(name)} | {loss} | {row['coverage_80']:.1%} | {width} "
            f"| {below} |"
        )
    return lines


def _groups(scored, names, key, title, note, label):
    """One column per group of series: error ratio, departure in brackets."""
    groups = list(scored[names[0]][key])
    if len(groups) < 2:
        return []
    counts = scored[names[0]][key]
    header = " | ".join(f"{label(g)} ({counts[g]['series']})" for g in groups)
    lines = [
        "",
        f"### {title}",
        "",
        note + " Each cell: RMSE vs naive, with departure in brackets; the "
        "column heads give the number of series.",
        "",
        f"| Model | {header} |",
        "|---|" + "---|" * len(groups),
    ]
    for name in names:
        if name == TRUE_MEDIAN:
            continue
        cells = " | ".join(_cell(scored[name][key][g]) for g in groups)
        lines.append(f"| {name} | {cells} |")
    return lines


def _covariates(scored, names):
    """What being given meaningless covariates did to each model's forecasts."""
    names = [n for n in names if "covariates" in scored[n]]
    if not names:
        return []
    lines = [
        "",
        "### Meaningless covariates",
        "",
        "For models that take covariates. Each series with covariates was "
        "forecast twice by the same model, with and without them. The "
        "covariates say nothing about the target, so the right response is no "
        "change at all.",
        "",
        "| Model | Series | Forecast moved by | Departure without | Departure with "
        "| RMSE with vs without (95% interval) |",
        "|---|---|---|---|---|---|",
    ]
    for name in names:
        row = scored[name]["covariates"]
        low, high = row["error_with_vs_without_ci95"]
        lines.append(
            f"| {name} | {row['series']} | {row['covariate_shift']:.2f} "
            f"| {row['departure_without']:.2f} | {row['departure_with']:.2f} "
            f"| {row['error_with_vs_without']:.3f} ({low:.3f} to {high:.3f}) |"
        )
    kinds = list(scored[names[0]]["covariates"]["by_kind"])
    roles = list(scored[names[0]]["covariates"]["by_role"])
    lines += [
        "",
        "How far the forecast moved, for the series that have a covariate of "
        "each kind, and by whether any covariate was known into the future:",
        "",
        "| Model | " + " | ".join(kinds + [r.replace("_", " ") for r in roles]) + " |",
        "|---|" + "---|" * (len(kinds) + len(roles)),
    ]
    for name in names:
        row = scored[name]["covariates"]
        cells = [f"{row['by_kind'][k]['covariate_shift']:.2f}" for k in kinds]
        cells += [f"{row['by_role'][r]['covariate_shift']:.2f}" for r in roles]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def _speed(results):
    """How long one forecast takes, for the models that were timed."""
    speed = results.get("speed")
    if not speed:
        return []
    lengths = sorted(
        {int(n) for row in speed.values() for n in row["by_context_length"]}
    )
    lines = [
        "",
        "## Speed",
        "",
        "The time for one forecast of one series, without covariates, one "
        "request at a time (median of the timed requests), and how many "
        "forecasts per second the model made when it forecast the whole "
        "benchmark in batches. Each model was timed on the machine that made "
        "its forecasts, so compare models only when that was the same machine.",
        "",
        "| Model | One forecast (median) | 95% within | "
        + " | ".join(f"History {n}" for n in lengths)
        + " | Forecasts per second, batched | Timed on |",
        "|---|---|---|" + "---|" * len(lengths) + "---|---|",
    ]
    for name in sorted(speed, key=lambda name: speed[name]["median_ms"]):
        row = speed[name]
        by_length = " | ".join(
            f"{row['by_context_length'][str(n)]:.1f} ms"
            if str(n) in row["by_context_length"]
            else "-"
            for n in lengths
        )
        rate = row.get("forecasts_per_second")
        batched = (
            "-" if rate is None else f"{rate:,.0f} (batches of {row['batch_size']})"
        )
        lines.append(
            f"| {_label(name)} | {row['median_ms']:.1f} ms | {row['p95_ms']:.1f} ms | "
            f"{by_length} | {batched} | {row.get('machine') or '-'} |"
        )
    return lines


def leaderboard(results):
    """Markdown: all series, then one section per track, best RMSE ratio first."""
    info = results["benchmark"]
    lines = [
        f"# FakeBench-TS {info['name']} results",
        "",
        f"{info['scored_series']} of {info['series']} series scored, "
        f"{info['horizon']} forecast steps each. The headline is the root mean "
        "squared error against that of the naive forecast (the last observed "
        "value), which no forecast can expect to beat. All distances are in "
        "typical steps of the series (its mean absolute one-step change).",
    ]
    found = {t for m in results["models"].values() for t in m["tracks"]}
    used = {"rmse_ratio", "mae_ratio", "beats_naive", "departure", "jump", "net_move"}
    used |= {"oscillation", "trend_following", "mean_reversion"}
    for track in [t for t in TRACK_ORDER if t in found] + sorted(
        found - set(TRACK_ORDER)
    ):
        scored = {
            name: model["tracks"][track]
            for name, model in results["models"].items()
            if track in model["tracks"]
        }
        names = sorted(
            scored,
            key=lambda name: (
                name != TRUE_MEDIAN,
                scored[name]["overall"]["rmse_ratio"],
                scored[name]["overall"]["departure"],
            ),
        )
        title = "All series" if track == ALL else f"{track.capitalize()} track"
        lines += [
            "",
            f"## {title} ({scored[names[0]]['overall']['series']} series)",
            "",
            TRACK_NOTES.get(track, ""),
            "",
            "| Model | RMSE vs naive (95% interval) | MAE vs naive | Beats naive | "
            "Departure | Jump | Net move | Oscillation | Trend following | "
            "Mean reversion |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name in names:
            row = scored[name]["overall"]
            low, high = row["rmse_ratio_ci95"]
            # Adding 0.0 turns a rounded -0.0 into 0.0.
            shape = " | ".join(
                f"{round(row[key], 2) + 0.0:.2f}"
                for key in (
                    "departure",
                    "jump",
                    "net_move",
                    "oscillation",
                    "trend_following",
                    "mean_reversion",
                )
            )
            lines.append(
                f"| {_label(name)} | {row['rmse_ratio']:.3f} ({low:.3f} to "
                f"{high:.3f}) | {row['mae_ratio']:.3f} | {row['beats_naive']:.0%} "
                f"| {shape} |"
            )
        bands = _bands(scored, names)
        covariates = _covariates(scored, names)
        if bands:
            used |= {"quantile_loss_ratio", "coverage_80", "band_width_ratio"}
        if covariates:
            used.add("covariate_shift")
        lines += bands
        if track == ALL:
            lines += _groups(
                scored,
                names,
                "by_track",
                "Symmetric against skewed steps",
                "The two halves of the benchmark; each has its own section below.",
                lambda name: name,
            )
        lines += _groups(
            scored,
            names,
            "by_state",
            "By state of randomness",
            "Step distributions ordered by how much a single step can dominate a "
            "sum (Mandelbrot's states of randomness), from mild to wild.",
            lambda state: f"{state} {STATES[int(state)][0]}",
        )
        lines += _groups(
            scored,
            names,
            "by_volatility",
            "Constant against changing volatility",
            "In the `dynamic` series the size of the steps changes over time; "
            "their direction stays unpredictable.",
            lambda kind: kind,
        )
        lines += covariates
        lines += _matrix(results, track, names)
    lines += _speed(results)
    lines += ["", "## What the columns mean", ""]
    labels = {
        "rmse_ratio": "RMSE vs naive",
        "mae_ratio": "MAE vs naive",
        "beats_naive": "Beats naive",
        "departure": "Departure",
        "jump": "Jump",
        "net_move": "Net move",
        "oscillation": "Oscillation",
        "trend_following": "Trend following",
        "mean_reversion": "Mean reversion",
        "quantile_loss_ratio": "Quantile loss vs true quantiles",
        "coverage_80": "80% band holds",
        "band_width_ratio": "Band width vs true",
        "covariate_shift": "Forecast moved by",
    }
    lines += [
        f"- **{label}**: {results['definitions'][key]}"
        for key, label in labels.items()
        if key in used
    ]
    return "\n".join(lines) + "\n"


def _axes(plt, width, height, **options):
    figure, axes = plt.subplots(figsize=(width, height), facecolor=SURFACE, **options)
    for axis in np.atleast_1d(axes).ravel():
        axis.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(AXIS)
        axis.tick_params(colors=MUTED, length=0, labelsize=9)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    return figure, axes


def _save(figure, path):
    figure.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    return path


def _lines(plt, curves, colours, *, x, title, xlabel, ylabel, reference=None):
    """One line per model over shared x positions, with an optional reference."""
    figure, axis = _axes(plt, 7.5, 4.2)
    positions = np.arange(len(x)) if isinstance(x[0], str) else np.asarray(x)
    if reference is not None:
        axis.plot(
            positions,
            reference,
            color=INK,
            linewidth=1.2,
            linestyle=(0, (4, 3)),
            label="correct",
        )
    markers = {"marker": "o", "markersize": 6} if len(x) <= 12 else {}
    # Names at the line ends only where the ends are far enough apart to read.
    ends = sorted(curve[-1] for curve in curves.values())
    spread = max(max(map(max, curves.values())) - min(map(min, curves.values())), 1e-12)
    apart = all(b - a > 0.06 * spread for a, b in zip(ends, ends[1:]))
    for name, curve in curves.items():
        axis.plot(
            positions, curve, color=colours[name], linewidth=2, label=name, **markers
        )
        if len(curves) <= 4 and apart:
            axis.annotate(
                name,
                (positions[-1], curve[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK,
            )
    if isinstance(x[0], str):
        axis.set_xticks(positions, x)
    axis.set_xlim(positions[0], positions[-1])
    axis.margins(x=0.02)
    axis.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=9)
    axis.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    axis.set_title(title, loc="left", color=INK, fontsize=11)
    if len(curves) > 1 or reference is not None:
        axis.legend(frameon=False, fontsize=9, labelcolor=INK, loc="best")
    return figure, axis


def write_plots(results, dataset, forecasts_by_model, directory, *, highlight=None):
    """Write PNG plots for each track. Returns the paths written.

    `highlight` names the models to draw (default: all, at most eight). The
    last observed value is the reference in every plot, not one of the models.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Helvetica Neue", "DejaVu Sans"]
    names = [
        n
        for n in (highlight or results["models"])
        if n in results["models"] and n != TRUE_MEDIAN
    ][: len(SERIES_COLOURS)]
    if not names:
        return []
    colours = dict(zip(names, SERIES_COLOURS))
    written = []
    found = {t for n in names for t in results["models"][n]["tracks"]}
    for track in [t for t in TRACK_ORDER if t in found] + sorted(
        found - set(TRACK_ORDER)
    ):
        scored = {n: results["models"][n]["tracks"][track] for n in names}

        # Extra error over the naive forecast: one hue, sorted, with intervals.
        label = "all series" if track == ALL else f"{track} track"
        order = sorted(names, key=lambda n: scored[n]["overall"]["rmse_ratio"])
        figure, axis = _axes(plt, 7.5, 0.5 * len(order) + 1.4)
        values = [100 * (scored[n]["overall"]["rmse_ratio"] - 1) for n in order]
        bounds = [
            [100 * (b - 1) for b in scored[n]["overall"]["rmse_ratio_ci95"]]
            for n in order
        ]
        positions = np.arange(len(order))[::-1]
        axis.barh(positions, values, height=0.5, color=SERIES_COLOURS[0])
        for position, value, (low, high) in zip(positions, values, bounds):
            axis.plot([low, high], [position] * 2, color=INK_SECONDARY, linewidth=1.2)
            axis.annotate(
                f"{value:+.1f}%",
                (max(high, value), position),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK,
            )
        axis.axvline(0, color=AXIS, linewidth=1)
        axis.set_yticks(positions, order)
        axis.tick_params(axis="y", labelcolor=INK, labelsize=10)
        axis.grid(False)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.margins(x=0.15)
        axis.set_xlabel(
            "Extra RMSE over the naive forecast (%), with 95% interval",
            color=INK_SECONDARY,
            fontsize=9,
        )
        axis.set_title(
            f"Cost of forecasting structure that is not there ({label})",
            loc="left",
            color=INK,
            fontsize=11,
        )
        written.append(_save(figure, directory / f"error_vs_optimal_{track}.png"))
        plt.close(figure)

        # Distance from the optimal forecast at each step ahead.
        curves = {n: scored[n]["by_horizon"]["departure"] for n in names}
        steps = list(range(1, len(curves[names[0]]) + 1))
        figure, axis = _lines(
            plt,
            curves,
            colours,
            x=steps,
            title=f"How far forecasts stray from the last value ({label})",
            xlabel="Forecast step",
            ylabel="Mean distance from the last observed value\n"
            "(typical steps of the series)",
        )
        axis.set_ylim(bottom=0)
        written.append(_save(figure, directory / f"departure_by_horizon_{track}.png"))
        plt.close(figure)

        # Departure by state of randomness, from mild to wild.
        states = list(scored[names[0]]["by_state"])
        if len(states) > 1:
            figure, axis = _lines(
                plt,
                {
                    n: [scored[n]["by_state"][s]["departure"] for s in states]
                    for n in names
                },
                colours,
                x=[STATE_TICKS[int(s)] for s in states],
                title=f"Departure by state of randomness ({label})",
                xlabel="State of randomness of the steps, from mild to wild",
                ylabel="Mean distance from the last observed value\n"
                "(typical steps of the series)",
            )
            axis.set_ylim(bottom=0)
            written.append(_save(figure, directory / f"departure_by_state_{track}.png"))
            plt.close(figure)

        # Calibration: the share of outcomes below each stated quantile.
        banded = [n for n in names if "calibration" in scored[n]["overall"]]
        if banded:
            levels = [100 * level for level in QUANTILE_LEVELS]
            figure, axis = _lines(
                plt,
                {
                    n: [100 * v for v in scored[n]["overall"]["calibration"]]
                    for n in banded
                },
                colours,
                x=levels,
                reference=levels,
                title=f"Do the quantiles mean what they say? ({label})",
                xlabel="Quantile the model states (%)",
                ylabel="Outcomes that fell below it (%)",
            )
            written.append(_save(figure, directory / f"calibration_{track}.png"))
            plt.close(figure)

        # Band width against the true band at each step ahead.
        widths = {
            n: scored[n]["by_horizon"]["band_width_ratio"]
            for n in banded
            if "band_width_ratio" in scored[n]["by_horizon"]
        }
        if widths:
            figure, axis = _lines(
                plt,
                widths,
                colours,
                x=steps,
                reference=[1.0] * len(steps),
                title=f"Width of the 10%-90% band against the true band ({label})",
                xlabel="Forecast step",
                ylabel="Model band width / true band width\n(median over series)",
            )
            axis.set_ylim(bottom=0)
            written.append(
                _save(figure, directory / f"band_width_by_horizon_{track}.png")
            )
            plt.close(figure)

        # Example forecasts: one series per family with constant volatility,
        # at the middle context length.
        examples, seen = [], set()
        lengths = sorted({s.context_length for s in dataset})
        middle = lengths[len(lengths) // 2]
        for series in dataset:
            if (
                series.track == track
                and series.context_length == middle
                and series.volatility == "constant"
                and series.family not in seen
                and all(series.series_id in forecasts_by_model[n] for n in names)
            ):
                seen.add(series.family)
                examples.append(series)
        if not examples:
            continue
        columns = 2
        rows = -(-len(examples) // columns)
        figure, grid = _axes(
            plt, 11, 2.6 * rows + 0.6, nrows=rows, ncols=columns, squeeze=False
        )
        for axis, series in zip(grid.ravel(), examples):
            shown = min(series.context_length, 3 * series.horizon)
            past = np.arange(-shown + 1, 1)
            ahead = np.arange(1, series.horizon + 1)
            axis.plot(past, series.context[-shown:], color=INK, linewidth=1.2)
            axis.plot(
                ahead,
                series.future,
                color=MUTED,
                linewidth=1.2,
                label="what happened",
            )
            axis.plot(
                ahead,
                series.optimal_forecast,
                color=INK,
                linewidth=1.2,
                linestyle=(0, (4, 3)),
                label="last value (best forecast)",
            )
            for name in names:
                point, _ = split_forecast(
                    forecasts_by_model[name][series.series_id], series.horizon
                )
                axis.plot(ahead, point, color=colours[name], linewidth=2, label=name)
            axis.axvline(0.5, color=AXIS, linewidth=1)
            axis.set_title(series.family, loc="left", color=INK, fontsize=10)
        for axis in grid.ravel()[len(examples) :]:
            axis.set_visible(False)
        handles, labels = grid[0, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="upper center",
            ncol=min(len(labels), 6),
            frameon=False,
            fontsize=9,
            labelcolor=INK,
            bbox_to_anchor=(0.5, 1.0),
        )
        figure.suptitle(
            f"Example forecasts, context of {middle} points ({track} track); "
            "forecasts start at step 1",
            x=0.01,
            y=1.04,
            ha="left",
            color=INK,
            fontsize=11,
        )
        figure.tight_layout()
        written.append(_save(figure, directory / f"examples_{track}.png"))
        plt.close(figure)
    return written

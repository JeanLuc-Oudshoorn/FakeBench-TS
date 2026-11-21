"""Changing volatility and meaningless covariates.

Both leave the optimal forecast where it was. Volatility only changes the
size of the steps, never their direction. A covariate is generated without
reference to anything the target does after the context, so it cannot help
to forecast the target.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

# ---------------------------------------------------------------- volatility


def sample_volatility(rng):
    """Parameters of one series' volatility process: one of two kinds."""
    if rng.random() < 0.5:
        # The log of the step size follows a slow autoregression.
        return {
            "kind": "stochastic",
            "persistence": 1 - 10 ** rng.uniform(-2.5, -1.0),
            "log_sd": rng.uniform(0.4, 1.0),
        }
    # Calm stretches broken by bursts of larger steps.
    return {
        "kind": "regimes",
        "ratio": rng.uniform(3.0, 10.0),
        "calm_duration": 10 ** rng.uniform(1.3, 2.5),
        "burst_duration": 10 ** rng.uniform(0.7, 1.8),
    }


def volatility_paths(rng, params, steps, state=None, paths=1):
    """Step-size multipliers [paths, steps] and the state after the last step.

    `state` continues each path from where an earlier call ended; without it
    every path starts from the long-run distribution. The mean square of the
    multiplier is 1, so volatility does not change the overall step size.
    """
    if params["kind"] == "stochastic":
        persistence, spread = params["persistence"], params["log_sd"]
        if state is None:
            state = rng.standard_normal(paths) * spread
        state = np.asarray(state, dtype=float)
        shocks = rng.standard_normal((len(state), steps))
        shocks *= spread * math.sqrt(1 - persistence**2)
        logs, _ = lfilter(
            [1.0], [1.0, -persistence], shocks, zi=(persistence * state)[:, None]
        )
        return np.exp(logs - spread**2), logs[:, -1]
    enter, leave = 1 / params["calm_duration"], 1 / params["burst_duration"]
    share = enter / (enter + leave)
    if state is None:
        state = rng.random(paths) < share
    burst = np.asarray(state, dtype=bool)
    draws = rng.random((len(burst), steps))
    bursts = np.empty((len(burst), steps), dtype=bool)
    for step in range(steps):
        burst = np.where(burst, draws[:, step] >= leave, draws[:, step] < enter)
        bursts[:, step] = burst
    ratio = params["ratio"]
    multipliers = np.where(bursts, ratio, 1.0)
    return multipliers / math.sqrt(1 - share + share * ratio**2), burst


# ---------------------------------------------------------------- covariates


@dataclass(frozen=True)
class Covariate:
    kind: str
    # Known over the horizon too (like a calendar), or over the context only.
    known_future: bool
    # 32-bit values: the context, followed by the horizon if `known_future`.
    values: np.ndarray


# Kind -> (probability, description).
COVARIATE_KINDS = {
    "walk": (0.25, "an independent random walk, which correlates by chance"),
    "selected_walk": (
        0.15,
        "the one of 50 independent random walks that correlates best with the "
        "target's context, as if picked by feature selection",
    ),
    "noise": (0.15, "independent noise around a level"),
    "seasonal": (0.15, "a clean cycle with a little noise"),
    "trend": (0.15, "a straight line with a little noise"),
    "events": (0.15, "a 0/1 flag that is on for 2% to 20% of the points"),
}
SELECTION_CANDIDATES = 50


def _shape(rng, kind, context, length):
    steps = np.arange(length)
    if kind == "walk":
        return np.cumsum(rng.standard_normal(length))
    if kind == "selected_walk":
        walks = np.cumsum(rng.standard_normal((SELECTION_CANDIDATES, length)), axis=1)
        past = walks[:, : len(context)]
        past = past - past.mean(axis=1, keepdims=True)
        target = context - context.mean()
        correlation = (past @ target) / (
            np.linalg.norm(past, axis=1) * np.linalg.norm(target) + 1e-300
        )
        return walks[np.argmax(np.abs(correlation))]
    if kind == "noise":
        return rng.standard_normal(length)
    if kind == "seasonal":
        period = 10 ** rng.uniform(math.log10(4), math.log10(256))
        phase = rng.uniform(0, 2 * math.pi)
        cycle = np.sin(2 * math.pi * steps / period + phase)
        return cycle + 0.1 * rng.standard_normal(length)
    if kind == "trend":
        direction = 1.0 if rng.random() < 0.5 else -1.0
        line = direction * steps / len(context)
        return line + 0.05 * rng.standard_normal(length)
    if kind == "events":
        return (rng.random(length) < rng.uniform(0.02, 0.2)).astype(float)
    raise ValueError(f"Unknown covariate kind {kind!r}")


def generate_covariates(rng, context, horizon, rate):
    """A Poisson number of covariates that say nothing about the target's future."""
    kinds = list(COVARIATE_KINDS)
    probabilities = [COVARIATE_KINDS[kind][0] for kind in kinds]
    covariates = []
    for _ in range(rng.poisson(rate)):
        kind = kinds[rng.choice(len(kinds), p=probabilities)]
        known_future = bool(rng.random() < 0.5)
        values = _shape(rng, kind, context, len(context) + horizon)
        if kind != "events":
            scale = 10.0 ** rng.uniform(-2.0, 3.0)
            level = 5.0 * rng.standard_normal() if rng.random() < 0.5 else 0.0
            values = scale * (values + level)
        if not known_future:
            values = values[: len(context)]
        covariates.append(Covariate(kind, known_future, values.astype(np.float32)))
    return tuple(covariates)

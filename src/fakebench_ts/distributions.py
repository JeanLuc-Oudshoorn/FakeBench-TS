"""Step distributions for the random walks.

Every family has mean zero, so the expected value of every future point of a
walk is its last observed value. The benchmark scores squared error, whose
best forecast is that expected value, whatever the shape of the steps. This
needs a finite variance, which the built-in dataset keeps to.

Absolute error is reported next to it. Its best forecast is the *median* of
the future value. The two agree for the symmetric families. For the skewed
families they differ, and ``median_of_sum`` gives the exact median of the sum
of the next ``h`` steps.

Each family also has a place in Mandelbrot's states of randomness (Fractals
and Scaling in Finance, 1997), which order distributions by how much a single
draw can dominate a sum. The seventh state, extreme randomness, has no mean
and produces values too large for 32-bit numbers, so no family covers it.
"""

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import optimize, special, stats

SYMMETRIC = "symmetric"
SKEWED = "skewed"

# State number -> (name, what defines it).
STATES = {
    1: ("proper mild", "no single step stands out, even among two"),
    2: (
        "borderline mild",
        "one of two steps can dominate; over many steps none does",
    ),
    3: (
        "slow, delocalized moments",
        "tails heavier than exponential, lighter than any power law "
        "(stretched exponential)",
    ),
    4: (
        "slow, localized moments",
        "all moments finite, but each one is set by a different range of "
        "rare values (lognormal)",
    ),
    5: ("pre-wild", "power-law tails with finite variance"),
    6: ("wild", "infinite variance: one step can dominate any sum"),
}


def _zero_median(params, horizon):
    return np.zeros(horizon)


@dataclass(frozen=True)
class Family:
    """One family of zero-mean step distributions, in units of the walk's scale."""

    name: str
    track: str
    summary: str
    # Draws the family's shape parameters for one series.
    sample_params: Callable[[np.random.Generator], dict]
    # Draws ``count`` steps at scale 1.
    draw: Callable[[np.random.Generator, dict, int], np.ndarray]
    # Median of the sum of the next 1..horizon steps at scale 1.
    median_of_sum: Callable[[dict, int], np.ndarray] = _zero_median
    # The state of randomness (a key of STATES) of a series with these parameters.
    state: Callable[[dict], int] = lambda params: 1


def _no_params(std):
    return lambda rng: {"std": std}


def _student_t_params(low, high, *, log_uniform):
    def sample(rng):
        if log_uniform:
            df = math.exp(rng.uniform(math.log(low), math.log(high)))
        else:
            df = rng.uniform(low, high)
        # The variance is infinite at two degrees of freedom or fewer.
        return {"df": df, "std": math.sqrt(df / (df - 2)) if df > 2 else None}

    return sample


def _jump_params(rng):
    probability = rng.uniform(0.01, 0.1)
    size = rng.uniform(5.0, 20.0)
    return {
        "jump_probability": probability,
        "jump_size": size,
        "std": math.sqrt(1 - probability + probability * size**2),
    }


def _jump_draw(rng, params, count):
    steps = rng.standard_normal(count)
    jumps = rng.random(count) < params["jump_probability"]
    steps[jumps] *= params["jump_size"]
    return steps


def _sign(rng):
    return 1.0 if rng.random() < 0.5 else -1.0


def _random_signs(rng, sizes):
    """Sizes with a random sign each: symmetric around zero whatever the sizes."""
    return np.where(rng.random(len(sizes)) < 0.5, sizes, -sizes)


def _weibull_params(rng):
    shape = rng.uniform(0.3, 0.8)
    return {"shape": shape, "std": math.sqrt(math.gamma(1 + 2 / shape))}


def _lognormal_params(rng):
    sigma = rng.uniform(0.5, 1.5)
    return {"sigma": sigma, "std": math.exp(sigma**2)}


def _gamma_params(rng):
    shape = math.exp(rng.uniform(math.log(0.5), math.log(8.0)))
    sign = _sign(rng)
    return {
        "shape": shape,
        "long_tail": "up" if sign > 0 else "down",
        "sign": sign,
        "std": math.sqrt(shape),
        "skewness": sign * 2 / math.sqrt(shape),
    }


def _gamma_draw(rng, params, count):
    return params["sign"] * (
        rng.standard_gamma(params["shape"], count) - params["shape"]
    )


def _gamma_median(params, horizon):
    # The sum of h Gamma(shape) draws is Gamma(h * shape).
    total = params["shape"] * np.arange(1, horizon + 1)
    return params["sign"] * (special.gammaincinv(total, 0.5) - total)


def _two_point_sizes(probability):
    # A rare large step one way, a frequent small step the other; variance 1.
    return (
        math.sqrt((1 - probability) / probability),
        math.sqrt(probability / (1 - probability)),
    )


def _two_point_params(rng):
    probability = rng.uniform(0.05, 0.3)
    sign = _sign(rng)
    large, small = _two_point_sizes(probability)
    return {
        "rare_step_probability": probability,
        "rare_step": sign * large,
        "common_step": -sign * small,
        "sign": sign,
        "std": 1.0,
        "skewness": sign
        * (1 - 2 * probability)
        / math.sqrt(probability * (1 - probability)),
    }


def _two_point_draw(rng, params, count):
    rare = rng.random(count) < params["rare_step_probability"]
    return np.where(rare, params["rare_step"], params["common_step"])


def _two_point_median(params, horizon):
    # The number of rare steps among h is binomial; its median fixes the sum's.
    steps = np.arange(1, horizon + 1)
    rare = stats.binom.ppf(0.5, steps, params["rare_step_probability"])
    return rare * params["rare_step"] + (steps - rare) * params["common_step"]


def _lazy_params(rng):
    stay = rng.uniform(0.2, 0.7)
    return {"stay_probability": stay, "std": math.sqrt(1 - stay)}


def _lazy_draw(rng, params, count):
    moves = rng.integers(0, 2, count) * 2.0 - 1.0
    return np.where(rng.random(count) < params["stay_probability"], 0.0, moves)


def _rate_params(low, high, spread):
    def sample(rng):
        rate = math.exp(rng.uniform(math.log(low), math.log(high)))
        return {"rate": rate, "std": math.sqrt(spread * rate)}

    return sample


def _skellam_draw(rng, params, count):
    return (
        rng.poisson(params["rate"], count) - rng.poisson(params["rate"], count)
    ).astype(float)


def _bimodal_params(rng):
    spread = rng.uniform(0.1, 0.4)
    return {"spread": spread, "std": math.sqrt(1 + spread**2)}


def _poisson_params(rng):
    rate = math.exp(rng.uniform(math.log(0.2), math.log(5.0)))
    sign = _sign(rng)
    return {
        "rate": rate,
        "long_tail": "up" if sign > 0 else "down",
        "sign": sign,
        "std": math.sqrt(rate),
        "skewness": sign / math.sqrt(rate),
    }


def _poisson_draw(rng, params, count):
    return params["sign"] * (rng.poisson(params["rate"], count) - params["rate"])


def _poisson_median(params, horizon):
    # The sum of h Poisson(rate) counts is Poisson(h * rate).
    total = params["rate"] * np.arange(1, horizon + 1)
    return params["sign"] * (stats.poisson.ppf(0.5, total) - total)


def _negative_binomial_params(rng):
    size = math.exp(rng.uniform(math.log(0.5), math.log(5.0)))
    probability = rng.uniform(0.2, 0.7)
    sign = _sign(rng)
    return {
        "size": size,
        "probability": probability,
        "long_tail": "up" if sign > 0 else "down",
        "sign": sign,
        "std": math.sqrt(size * (1 - probability)) / probability,
        "skewness": sign * (2 - probability) / math.sqrt(size * (1 - probability)),
    }


def _negative_binomial_mean(params):
    return params["size"] * (1 - params["probability"]) / params["probability"]


def _negative_binomial_draw(rng, params, count):
    counts = rng.negative_binomial(params["size"], params["probability"], count)
    return params["sign"] * (counts - _negative_binomial_mean(params))


def _negative_binomial_median(params, horizon):
    # The sum of h counts with the same probability adds up the sizes.
    steps = np.arange(1, horizon + 1)
    total = stats.nbinom.ppf(0.5, steps * params["size"], params["probability"])
    return params["sign"] * (total - steps * _negative_binomial_mean(params))


def _inverse_gaussian_params(rng):
    shape = math.exp(rng.uniform(math.log(0.3), math.log(5.0)))
    sign = _sign(rng)
    return {
        "shape": shape,
        "long_tail": "up" if sign > 0 else "down",
        "sign": sign,
        "std": 1 / math.sqrt(shape),
        "skewness": sign * 3 / math.sqrt(shape),
    }


def _inverse_gaussian_draw(rng, params, count):
    return params["sign"] * (rng.wald(1.0, params["shape"], count) - 1.0)


def _inverse_gaussian_median(params, horizon):
    # The sum of h inverse Gaussian(mean 1, shape) draws is inverse
    # Gaussian(mean h, shape h * h * shape).
    steps = np.arange(1, horizon + 1)
    scale = steps**2 * params["shape"]
    return params["sign"] * (
        stats.invgauss.ppf(0.5, steps / scale, scale=scale) - steps
    )


def _one_sided_jump_params(rng):
    probability = rng.uniform(0.01, 0.1)
    size = rng.uniform(4.0, 15.0)
    sign = _sign(rng)
    spread = size**2 * probability * (1 - probability)
    return {
        "jump_probability": probability,
        "jump_size": size,
        "long_tail": "up" if sign > 0 else "down",
        "sign": sign,
        "std": math.sqrt(1 + spread),
        "skewness": sign
        * size**3
        * probability
        * (1 - probability)
        * (1 - 2 * probability)
        / (1 + spread) ** 1.5,
    }


def _one_sided_jump_draw(rng, params, count):
    # Normal steps plus an occasional jump, always the same way; the jumps'
    # mean is taken off every step, so the quiet steps drift the other way.
    jumps = rng.random(count) < params["jump_probability"]
    return rng.standard_normal(count) + params["sign"] * params["jump_size"] * (
        jumps - params["jump_probability"]
    )


def _one_sided_jump_median(params, horizon):
    # Given k jumps among h steps the sum is normal, and k is binomial: the
    # median is where that mixture's distribution function reaches a half.
    probability, size = params["jump_probability"], params["jump_size"]
    medians = np.empty(horizon)
    for h in range(1, horizon + 1):
        jumps = np.arange(h + 1)
        weights = stats.binom.pmf(jumps, h, probability)
        centres = size * (jumps - h * probability)
        spread = math.sqrt(h)

        def excess(x):
            return weights @ special.ndtr((x - centres) / spread) - 0.5

        medians[h - 1] = optimize.brentq(
            excess, centres[0] - 10 * spread, centres[-1] + 10 * spread, xtol=1e-12
        )
    return params["sign"] * medians


FAMILIES = {
    family.name: family
    for family in (
        Family(
            "normal",
            SYMMETRIC,
            "Normal steps: the textbook random walk.",
            _no_params(1.0),
            lambda rng, params, count: rng.standard_normal(count),
        ),
        Family(
            "student_t",
            SYMMETRIC,
            "Student-t steps with 3 to 30 degrees of freedom: heavier tails, finite variance.",
            _student_t_params(3.0, 30.0, log_uniform=True),
            lambda rng, params, count: rng.standard_t(params["df"], count),
            state=lambda params: 5,
        ),
        Family(
            "student_t_heavy",
            SYMMETRIC,
            "Student-t steps with 1.5 to 3 degrees of freedom: occasional very large "
            "steps; the variance is infinite at 2 or fewer.",
            _student_t_params(1.5, 3.0, log_uniform=False),
            lambda rng, params, count: rng.standard_t(params["df"], count),
            state=lambda params: 6 if params["df"] <= 2 else 5,
        ),
        Family(
            "laplace",
            SYMMETRIC,
            "Laplace (double exponential) steps.",
            _no_params(math.sqrt(2.0)),
            lambda rng, params, count: rng.laplace(0.0, 1.0, count),
            state=lambda params: 2,
        ),
        Family(
            "logistic",
            SYMMETRIC,
            "Logistic steps.",
            _no_params(math.pi / math.sqrt(3.0)),
            lambda rng, params, count: rng.logistic(0.0, 1.0, count),
        ),
        Family(
            "uniform",
            SYMMETRIC,
            "Uniform steps on [-1, 1]: bounded, no tails.",
            _no_params(1 / math.sqrt(3.0)),
            lambda rng, params, count: rng.uniform(-1.0, 1.0, count),
        ),
        Family(
            "rademacher",
            SYMMETRIC,
            "Steps of exactly +1 or -1 with equal probability: a walk on a grid.",
            _no_params(1.0),
            lambda rng, params, count: rng.integers(0, 2, count) * 2.0 - 1.0,
        ),
        Family(
            "jump_mixture",
            SYMMETRIC,
            "Normal steps, with 1% to 10% of them 5 to 20 times larger: quiet "
            "stretches broken by sudden jumps in either direction.",
            _jump_params,
            _jump_draw,
            state=lambda params: 2,
        ),
        Family(
            "stretched_exponential",
            SYMMETRIC,
            "Steps of random sign whose size is Weibull with shape 0.3 to 0.8: "
            "tails between exponential and power law.",
            _weibull_params,
            lambda rng, params, count: _random_signs(
                rng, rng.weibull(params["shape"], count)
            ),
            state=lambda params: 3,
        ),
        Family(
            "sign_lognormal",
            SYMMETRIC,
            "Steps of random sign whose size is lognormal (sigma 0.5 to 1.5).",
            _lognormal_params,
            lambda rng, params, count: _random_signs(
                rng, rng.lognormal(0.0, params["sigma"], count)
            ),
            state=lambda params: 4,
        ),
        Family(
            "lazy_grid",
            SYMMETRIC,
            "Steps of +1 or -1, but 20% to 70% of the time no step at all: a walk "
            "on a grid with flat stretches.",
            _lazy_params,
            _lazy_draw,
        ),
        Family(
            "skellam",
            SYMMETRIC,
            "The difference of two Poisson counts (rate 0.3 to 5): whole-number "
            "steps of varying size, like arrivals minus departures.",
            _rate_params(0.3, 5.0, 2.0),
            _skellam_draw,
        ),
        Family(
            "bimodal",
            SYMMETRIC,
            "Steps of about +1 or about -1 (normal around each, spread 0.1 to "
            "0.4): almost never a small step.",
            _bimodal_params,
            lambda rng, params, count: _random_signs(
                rng, 1.0 + params["spread"] * rng.standard_normal(count)
            ),
        ),
        Family(
            "arcsine",
            SYMMETRIC,
            "Arcsine steps on [-1, 1]: bounded, and most steps are near the "
            "largest possible size.",
            _no_params(1 / math.sqrt(2.0)),
            lambda rng, params, count: np.cos(rng.uniform(0.0, math.pi, count)),
        ),
        Family(
            "student_t_wild",
            SYMMETRIC,
            "Student-t steps with 1.2 to 2 degrees of freedom: the mean exists, "
            "the variance is infinite.",
            _student_t_params(1.2, 2.0, log_uniform=False),
            lambda rng, params, count: rng.standard_t(params["df"], count),
            state=lambda params: 6,
        ),
        Family(
            "skew_gamma",
            SKEWED,
            "Centred gamma steps (shape 0.5 to 8), long tail up or down.",
            _gamma_params,
            _gamma_draw,
            _gamma_median,
            # A gamma density is log-concave from shape 1 upwards.
            state=lambda params: 1 if params["shape"] >= 1 else 2,
        ),
        Family(
            "skew_two_point",
            SKEWED,
            "A frequent small step one way and a rare large step back (5% to 30% of "
            "steps): a sawtooth that looks like a trend with resets.",
            _two_point_params,
            _two_point_draw,
            _two_point_median,
        ),
        Family(
            "skew_poisson",
            SKEWED,
            "Centred Poisson counts (rate 0.2 to 5), long tail up or down: "
            "whole-number events around their average.",
            _poisson_params,
            _poisson_draw,
            _poisson_median,
        ),
        Family(
            "skew_negative_binomial",
            SKEWED,
            "Centred negative binomial counts (size 0.5 to 5): counts that "
            "come in bursts, more lopsided than Poisson.",
            _negative_binomial_params,
            _negative_binomial_draw,
            _negative_binomial_median,
            # The counts' distribution is log-concave from size 1 upwards.
            state=lambda params: 1 if params["size"] >= 1 else 2,
        ),
        Family(
            "skew_inverse_gaussian",
            SKEWED,
            "Centred inverse Gaussian steps (shape 0.3 to 5): a heavier long "
            "tail than gamma, skewness 1.3 to 5.5.",
            _inverse_gaussian_params,
            _inverse_gaussian_draw,
            _inverse_gaussian_median,
            state=lambda params: 2,
        ),
        Family(
            "skew_jump",
            SKEWED,
            "Normal steps plus, on 1% to 10% of them, a jump of 4 to 15 step "
            "sizes that always goes the same way; a slight drift the other way "
            "balances it.",
            _one_sided_jump_params,
            _one_sided_jump_draw,
            _one_sided_jump_median,
            state=lambda params: 2,
        ),
    )
}

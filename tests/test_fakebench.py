"""Run with `python -m unittest discover -s tests` (or pytest)."""

import dataclasses
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fakebench_ts import (  # noqa: E402
    FAMILIES,
    MODELS,
    QUANTILE_LEVELS,
    STATES,
    Spec,
    evaluate,
    generate_dataset,
    leaderboard,
    load_dataset,
    load_forecasts,
    metrics,  # noqa: E402
    run_forecaster,
    save_dataset,
    save_forecasts,
)
from fakebench_ts import dataset as dataset_module  # noqa: E402
from fakebench_ts.cli import main  # noqa: E402
from fakebench_ts.dataset import (  # noqa: E402
    SPECS,
    generate_series,
    matches_reference,
    reference_differences,
    series_plan,
)
from fakebench_ts.distributions import SKEWED, SYMMETRIC  # noqa: E402
from fakebench_ts.metrics import ALL, TRUE_MEDIAN  # noqa: E402
from fakebench_ts.models import CLASSICAL, at_quantile_levels  # noqa: E402
from fakebench_ts.processes import (  # noqa: E402
    COVARIATE_KINDS,
    sample_volatility,
    volatility_paths,
)

SMALL = Spec(name="small", seed=3, context_lengths=(160, 400), series_per_weight=20)
# The current built-in spec at a small part of its size: 800 series.
SMALL3 = dataclasses.replace(
    SPECS["v3"], name="small3", series_per_weight=2, quantile_paths=300
)
NORMAL = np.array(
    [-1.2816, -0.8416, -0.5244, -0.2533, 0, 0.2533, 0.5244, 0.8416, 1.2816]
)


class Distributions(unittest.TestCase):
    def draws(self, family, count=400_000):
        rng = np.random.default_rng(11)
        params = family.sample_params(rng)
        return params, family.draw(rng, params, count)

    def test_symmetric_families_are_symmetric_around_zero(self):
        for family in FAMILIES.values():
            if family.track != SYMMETRIC:
                continue
            with self.subTest(family.name):
                params, steps = self.draws(family)
                self.assertAlmostEqual(
                    np.mean(steps > 0) + np.mean(steps == 0) / 2, 0.5, 2
                )
                low, high = np.quantile(steps, [0.1, 0.9])
                self.assertAlmostEqual(low / high, -1.0, 1)
                self.assertTrue((family.median_of_sum(params, 8) == 0).all())

    def test_finite_variance_families_have_mean_zero_and_stated_spread(self):
        for family in FAMILIES.values():
            params, steps = self.draws(family)
            # From the slow states on, a sample's spread settles too slowly to test.
            if params["std"] is None or family.state(params) >= 3:
                continue
            with self.subTest(family.name):
                self.assertLess(abs(steps.mean()), 0.01 * params["std"])
                self.assertAlmostEqual(steps.std() / params["std"], 1.0, 1)

    def test_skewed_families_state_the_median_of_the_coming_steps(self):
        for family in FAMILIES.values():
            if family.track != SKEWED:
                continue
            with self.subTest(family.name):
                rng = np.random.default_rng(5)
                params = family.sample_params(rng)
                steps = family.draw(rng, params, 200_000 * 20).reshape(-1, 20)
                sums = np.cumsum(steps, axis=1)
                stated = family.median_of_sum(params, 20)
                self.assertTrue(np.any(stated != 0))
                for h in (1, 5, 20):
                    # The stated value must split the simulated sums in half.
                    # The margin absorbs rounding where sums take few values.
                    below = np.mean(sums[:, h - 1] < stated[h - 1] - 1e-9)
                    at_most = np.mean(sums[:, h - 1] <= stated[h - 1] + 1e-9)
                    self.assertLessEqual(below, 0.51)
                    self.assertGreaterEqual(at_most, 0.49)

    def test_every_family_has_a_state_of_randomness(self):
        rng = np.random.default_rng(2)
        found = set()
        for family in FAMILIES.values():
            for _ in range(40):
                params = family.sample_params(rng)
                state = family.state(params)
                self.assertIn(state, STATES)
                found.add(state)
                if family.name == "student_t_heavy":
                    # Infinite variance is what separates wild from pre-wild.
                    self.assertEqual(state, 6 if params["df"] <= 2 else 5)
        self.assertEqual(found, set(STATES))

    def test_volatility_changes_size_and_continues_from_its_state(self):
        rng = np.random.default_rng(8)
        kinds = set()
        while kinds != {"stochastic", "regimes"}:
            params = sample_volatility(rng)
            kinds.add(params["kind"])
            path, _ = volatility_paths(rng, params, 200_000)
            self.assertEqual(path.shape, (1, 200_000))
            self.assertTrue((path > 0).all())
            self.assertGreater(path.max() / path.min(), 2)
            # The mean square is 1: volatility leaves the overall step size alone.
            self.assertAlmostEqual(np.mean(path**2), 1.0, delta=0.35)
            # A path made in two parts is the path made in one go.
            whole, _ = volatility_paths(np.random.default_rng(4), params, 60)
            parts = np.random.default_rng(4)
            first, state = volatility_paths(parts, params, 25)
            second, _ = volatility_paths(parts, params, 35, state=state)
            np.testing.assert_allclose(np.hstack([first, second]), whole, rtol=1e-12)
            many, states = volatility_paths(rng, params, 7, state=np.repeat(state, 5))
            self.assertEqual((many.shape, len(states)), ((5, 7), 5))


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = generate_dataset(SMALL)

    def test_same_spec_gives_same_data(self):
        self.assertEqual(self.dataset.sha256, generate_dataset(SMALL).sha256)

    def test_a_series_does_not_depend_on_the_rest_of_the_spec(self):
        alone = generate_series(SMALL, "laplace", 400, 7)
        match = next(s for s in self.dataset if s.series_id == alone.series_id)
        np.testing.assert_array_equal(alone.context, match.context)
        np.testing.assert_array_equal(alone.future, match.future)

    def test_counts_shapes_and_tracks(self):
        weights = sum(SMALL.families.values())
        self.assertEqual(len(self.dataset), weights * 20 * 2)
        for series in self.dataset:
            self.assertIn(series.context_length, (160, 400))
            self.assertEqual(series.future.shape, (112,))
            self.assertEqual(series.median_offset.shape, (112,))
            self.assertTrue(np.isfinite(series.context).all())
            self.assertEqual(series.context[0], series.start)
            self.assertEqual(series.covariates, ())
            self.assertIsNone(series.quantile_forecast)
            # The best forecast is the last value, whatever the steps look like.
            self.assertTrue((series.optimal_forecast == series.context[-1]).all())
            if series.track == SYMMETRIC:
                self.assertTrue((series.median_offset == 0).all())
            else:
                self.assertTrue((series.median_offset != 0).any())

    def test_file_round_trip_is_exact(self):
        with tempfile.TemporaryDirectory() as folder:
            path = save_dataset(self.dataset, Path(folder) / "data.parquet")
            loaded = load_dataset(path)
        self.assertEqual(loaded.sha256, self.dataset.sha256)
        self.assertEqual(loaded.spec, self.dataset.spec)
        self.assertEqual(loaded.series[5].params, self.dataset.series[5].params)

    def test_v1_produces_its_reference_data(self):
        # A NumPy version that draws different numbers is a warning for users,
        # but this test pins the versions the benchmark is developed on.
        self.assertIs(matches_reference(generate_dataset(SPECS["v1"])), True)

    def test_v3_produces_its_reference_data(self):
        # The whole dataset takes minutes to generate; every 53rd series
        # covers every family and context length.
        spec = SPECS["v3"]
        plan = list(series_plan(spec))
        self.assertEqual(len(plan), 10_000)
        tracks = [FAMILIES[family].track for family, _, _ in plan]
        self.assertEqual(tracks.count(SYMMETRIC), 5_000)
        self.assertEqual(tracks.count(SKEWED), 5_000)
        sample = [
            generate_series(spec, family, context_length, replicate)
            for family, context_length, replicate in plan[::53]
        ]
        self.assertEqual({s.family for s in sample}, set(spec.families))
        self.assertEqual(reference_differences("v3", sample), [])
        with_covariates = next(s for s in sample if s.covariates)
        with_covariates.covariates[0].values[0] += 1.0
        self.assertEqual(
            reference_differences("v3", sample), [with_covariates.series_id]
        )

    def test_v4_is_v3_five_times_over_and_produces_its_reference_data(self):
        spec = SPECS["v4"]
        self.assertEqual(
            dataclasses.replace(spec, name="v3", series_per_weight=25), SPECS["v3"]
        )
        plan = list(series_plan(spec))
        self.assertEqual(len(plan), 50_000)
        tracks = [FAMILIES[family].track for family, _, _ in plan]
        self.assertEqual(tracks.count(SYMMETRIC), 25_000)
        sample = [
            generate_series(spec, family, context_length, replicate)
            for family, context_length, replicate in plan[::251]
        ]
        self.assertEqual({s.family for s in sample}, set(spec.families))
        self.assertEqual(reference_differences("v4", sample), [])

    def test_workers_generate_the_same_data(self):
        spec = dataclasses.replace(SMALL, name="small_workers", series_per_weight=1)
        self.assertEqual(
            generate_dataset(spec).sha256, generate_dataset(spec, workers=2).sha256
        )

    def test_squared_error_is_defined_for_every_family_of_v3(self):
        # A finite variance is what makes the last value the best forecast
        # under squared error; the wild families are left out for that reason.
        rng = np.random.default_rng(6)
        for name in SPECS["v3"].families:
            for _ in range(200):
                params = FAMILIES[name].sample_params(rng)
                self.assertIsNotNone(params["std"], name)
                self.assertLess(FAMILIES[name].state(params), 6)

    def test_the_dataset_in_the_repository_is_the_reference_data(self):
        path = Path(__file__).resolve().parents[1] / "data" / "fakebench_v1.parquet"
        published = load_dataset(path)
        self.assertEqual(published.spec, SPECS["v1"].to_dict())
        self.assertIs(matches_reference(published), True)

    def test_changed_data_does_not_match_the_reference(self):
        self.assertIsNone(matches_reference(self.dataset))
        changed = generate_dataset(SPECS["v1"])
        series = changed.series[40]
        series.future[-1] += 1e-6 * series.scale
        self.assertIs(matches_reference(changed), False)


class ThirdVersion(unittest.TestCase):
    """Symmetric and skewed walks, changing volatility, covariates, true quantiles."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = generate_dataset(SMALL3)

    def test_counts(self):
        self.assertEqual(len(self.dataset), 800)
        tracks = [s.track for s in self.dataset]
        self.assertEqual(tracks.count(SYMMETRIC), 400)
        self.assertEqual(tracks.count(SKEWED), 400)
        lengths = [s.context_length for s in self.dataset]
        self.assertEqual(
            {n: lengths.count(n) for n in set(lengths)},
            dict.fromkeys((32, 128, 512, 2048), 200),
        )
        # Every state but the wild one, which has no variance.
        self.assertEqual({s.state for s in self.dataset}, set(STATES) - {6})

    def test_the_steps_have_mean_zero(self):
        # Over many series the walk ends, on average, where the context ended.
        for track in (SYMMETRIC, SKEWED):
            with self.subTest(track):
                moves = np.array(
                    [
                        (s.future[-1] - s.context[-1]) / (s.scale * s.params["std"])
                        for s in self.dataset
                        if s.track == track and s.volatility == "constant"
                    ]
                )
                error = moves.std() / np.sqrt(len(moves))
                self.assertLess(abs(moves.mean()), 4 * error)
                # 112 steps of unit variance.
                self.assertAlmostEqual(moves.std() / np.sqrt(112), 1.0, delta=0.25)

    def test_a_third_of_the_symmetric_series_have_changing_volatility(self):
        symmetric = [s for s in self.dataset if s.track == SYMMETRIC]
        dynamic = [s for s in symmetric if s.volatility == "dynamic"]
        self.assertAlmostEqual(len(dynamic) / len(symmetric), 0.3, delta=0.03)
        skewed = [s for s in self.dataset if s.track == SKEWED]
        self.assertTrue(all(s.volatility == "constant" for s in skewed))
        for series in dynamic:
            # The direction stays unpredictable: mean and median do not move.
            self.assertTrue((series.median_offset == 0).all())

    def test_extras_do_not_change_the_target(self):
        plain = dataclasses.replace(SMALL3, covariate_rate=0.0, quantile_paths=0)
        for family, length, replicate in (
            ("student_t", 128, 3),
            ("skew_gamma", 32, 1),
            ("normal", 512, 0),
        ):
            with self.subTest(family=family):
                bare = generate_series(plain, family, length, replicate)
                full = generate_series(SMALL3, family, length, replicate)
                np.testing.assert_array_equal(bare.context, full.context)
                np.testing.assert_array_equal(bare.future, full.future)
                self.assertEqual(bare.covariates, ())
                self.assertIsNone(bare.quantile_offset)

    def test_covariates(self):
        counts = [len(s.covariates) for s in self.dataset]
        self.assertAlmostEqual(np.mean(counts), 1.3, delta=0.15)
        self.assertIn(0, counts)
        kinds = set()
        for series in self.dataset:
            for covariate in series.covariates:
                kinds.add(covariate.kind)
                expected = series.context_length
                if covariate.known_future:
                    expected += series.horizon
                self.assertEqual(covariate.values.shape, (expected,))
                self.assertEqual(covariate.values.dtype, np.float32)
                self.assertTrue(np.isfinite(covariate.values).all())
        self.assertEqual(kinds, set(COVARIATE_KINDS))

    def test_covariates_say_nothing_about_the_coming_steps(self):
        # Even the walk picked for its correlation with the context: over many
        # series, its coming move is unrelated to the target's coming move.
        spec = dataclasses.replace(
            SMALL3, covariate_rate=8.0, quantile_paths=0, dynamic_volatility=0.0
        )
        pairs = []
        for replicate in range(300):
            series = generate_series(spec, "normal", 128, replicate)
            for covariate in series.covariates:
                if covariate.kind == "selected_walk" and covariate.known_future:
                    past = np.corrcoef(covariate.values[:128], series.context)[0, 1]
                    move = (covariate.values[-1] - covariate.values[127]) * np.sign(
                        past
                    )
                    pairs.append((past, move, series.future[-1] - series.context[-1]))
        past, moves, target = map(np.array, zip(*pairs))
        self.assertGreater(len(pairs), 100)
        self.assertGreater(np.mean(np.abs(past)), 0.6)  # picked for correlation
        self.assertLess(abs(np.corrcoef(moves, target)[0, 1]), 0.2)

    def test_true_quantiles(self):
        spec = dataclasses.replace(SMALL3, quantile_paths=4000)
        # A normal walk with constant volatility has quantiles in closed form.
        series = next(
            s
            for s in (generate_series(spec, "normal", 128, r) for r in range(10))
            if s.volatility == "constant"
        )
        spread = series.scale * np.sqrt(np.arange(1, 113))
        error = np.abs(series.quantile_offset - NORMAL[:, None] * spread) / spread
        self.assertLess(error.max(), 0.1)
        self.assertLess(error.mean(), 0.02)
        for series in self.dataset:
            quantiles = series.quantile_forecast
            self.assertEqual(quantiles.shape, (9, 112))
            np.testing.assert_array_equal(quantiles[4], series.median_forecast)
            self.assertTrue((np.diff(quantiles[[0, 3, 5, 8]], axis=0) >= 0).all())

    def test_file_round_trip_keeps_covariates_and_quantiles(self):
        with tempfile.TemporaryDirectory() as folder:
            path = save_dataset(self.dataset, Path(folder) / "data.parquet")
            # Read in several batches, as a large file is.
            with mock.patch.object(dataset_module, "LOAD_BATCH", 300):
                loaded = load_dataset(path)
        self.assertEqual(loaded.sha256, self.dataset.sha256)
        self.assertEqual(loaded.spec, SMALL3.to_dict())
        for before, after in zip(self.dataset, loaded):
            self.assertEqual(before.volatility, after.volatility)
            self.assertEqual(len(before.covariates), len(after.covariates))
            for old, new in zip(before.covariates, after.covariates):
                self.assertEqual(
                    (old.kind, old.known_future), (new.kind, new.known_future)
                )
                np.testing.assert_array_equal(old.values, new.values)
            np.testing.assert_array_equal(before.quantile_offset, after.quantile_offset)


class Bootstrap(unittest.TestCase):
    def test_drawing_in_blocks_gives_the_intervals_of_one_draw(self):
        rng = np.random.default_rng(3)
        columns = {name: rng.random(1001) for name in ("a", "b")}
        whole = metrics._bootstrap_means(columns, bootstrap=50)
        with mock.patch.object(metrics, "_BOOTSTRAP_BLOCK", 7 * 1001):
            blocks = metrics._bootstrap_means(columns, bootstrap=50)
        picks = np.random.default_rng(0).integers(0, 1001, size=(50, 1001))
        for name, values in columns.items():
            self.assertEqual(len(blocks[name]), 50)
            np.testing.assert_array_equal(blocks[name], whole[name])
            np.testing.assert_array_equal(whole[name], values[picks].mean(1))


class Scores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = generate_dataset(SMALL)
        forecasts = {
            name: run_forecaster(MODELS[name](), cls.dataset)
            for name in ("naive", "mean", "drift", "linear", "seasonal_naive")
        }
        cls.forecasts = forecasts
        cls.results, cls.per_series = evaluate(cls.dataset, forecasts, bootstrap=200)

    def overall(self, model, track):
        return self.results["models"][model]["tracks"][track]["overall"]

    def test_naive_is_the_reference_on_every_track(self):
        for track in (ALL, SYMMETRIC, SKEWED):
            with self.subTest(track):
                row = self.overall("naive", track)
                self.assertEqual(row["rmse_ratio"], 1.0)
                self.assertEqual(row["rmse_ratio_ci95"], [1.0, 1.0])
                self.assertEqual(row["mae_ratio"], 1.0)
                self.assertEqual(row["beats_naive"], 0.5)
                for key in (
                    "departure",
                    "jump",
                    "net_move",
                    "oscillation",
                    "structure_r2",
                ):
                    self.assertEqual(row[key], 0.0)
        self.assertEqual(
            self.overall("naive", ALL)["series"],
            self.overall("naive", SYMMETRIC)["series"]
            + self.overall("naive", SKEWED)["series"],
        )
        self.assertEqual(self.results["benchmark"]["primary_metric"], "rmse_ratio")

    def test_the_true_median_leaves_the_last_value_only_with_skewed_steps(self):
        row = self.overall(TRUE_MEDIAN, SYMMETRIC)
        self.assertEqual((row["rmse_ratio"], row["departure"], row["jump"]), (1, 0, 0))
        row = self.overall(TRUE_MEDIAN, SKEWED)
        self.assertGreater(row["departure"], 0.05)
        self.assertGreater(row["jump"], 0.05)

    def test_mean_and_median_are_each_best_under_their_own_error(self):
        # More series than a single run scores, so luck averages out.
        dataset = generate_dataset(
            Spec(
                name="skew",
                seed=9,
                context_lengths=(128,),
                series_per_weight=1500,
                families={"skew_gamma": 1, "skew_two_point": 1},
            )
        )
        naive = run_forecaster(MODELS["naive"](), dataset)
        results, per_series = evaluate(dataset, {"naive": naive}, bootstrap=500)
        # A dataset with one track has no separate `all`.
        self.assertEqual(list(results["models"]["naive"]["tracks"]), [SKEWED])
        row = results["models"][TRUE_MEDIAN]["tracks"][SKEWED]["overall"]
        # The exact median has less absolute error than the last value...
        self.assertLess(row["mae_ratio_ci95"][1], 1.0)
        # ...and pays for it in squared error, by the square of its distance
        # from the last value: the mean, which is the best there.
        rows = per_series[per_series["model"] == TRUE_MEDIAN]
        by_id = {s.series_id: s for s in dataset}
        extra = np.mean(
            [
                np.mean(by_id[i].median_offset ** 2)
                / np.mean(np.diff(by_id[i].context) ** 2)
                for i in rows["series_id"]
            ]
        )
        difference = (rows["msse"] - rows["naive_msse"]).to_numpy()
        spread = float(difference.std() / np.sqrt(len(difference)))
        self.assertGreater(extra, 0)
        self.assertAlmostEqual(float(difference.mean()), extra, delta=4 * spread)

    def test_the_name_of_the_true_distribution_is_reserved(self):
        with self.assertRaises(ValueError):
            evaluate(self.dataset, {TRUE_MEDIAN: self.forecasts["naive"]})

    def test_invented_structure_costs_error(self):
        for model in ("mean", "drift", "linear", "seasonal_naive"):
            with self.subTest(model):
                row = self.overall(model, SYMMETRIC)
                self.assertGreater(row["rmse_ratio"], 1.0)
                self.assertGreater(row["mae_ratio_ci95"][0], 1.0)
                self.assertLess(row["beats_naive"], 0.5)
                self.assertGreater(row["departure"], 0.5)

    def test_structure_measures_identify_the_reference_forecasts(self):
        trend = self.overall("linear", SYMMETRIC)
        self.assertAlmostEqual(trend["trend_following"], 1.0)
        self.assertAlmostEqual(trend["mean_reversion"], 0.0)
        self.assertAlmostEqual(trend["structure_r2"], 1.0)
        self.assertAlmostEqual(trend["oscillation"], 0.0)
        revert = self.overall("mean", SYMMETRIC)
        self.assertAlmostEqual(revert["mean_reversion"], 1.0)
        self.assertAlmostEqual(revert["trend_following"], 0.0)
        self.assertAlmostEqual(revert["net_move"], 0.0)
        self.assertGreater(revert["jump"], 1.0)
        cycle = self.overall("seasonal_naive", SYMMETRIC)
        self.assertGreater(cycle["oscillation"], 10.0)

    def test_horizon_curves_and_groups(self):
        track = self.results["models"]["drift"]["tracks"][SYMMETRIC]
        self.assertEqual(len(track["by_horizon"]["departure"]), 112)
        self.assertEqual(self.results["benchmark"]["horizons"], [32, 64, 112])
        matrix = track["by_horizon_length"]
        self.assertEqual(sorted(matrix), ["112", "32", "64"])
        self.assertEqual(sorted(matrix["32"]), ["160", "400", "all"])
        self.assertEqual(matrix["112"]["all"], track["overall"])
        self.assertEqual(matrix["112"]["400"], track["by_context_length"]["400"])
        # A cut scores the first steps of the same forecast.
        self.assertAlmostEqual(
            matrix["32"]["all"]["departure"],
            float(np.mean(track["by_horizon"]["departure"][:32])),
        )
        self.assertLess(
            matrix["32"]["all"]["departure"], matrix["64"]["all"]["departure"]
        )
        self.assertEqual(sorted(track["by_context_length"]), ["160", "400"])
        self.assertIn("student_t_heavy", track["by_family"])
        # Drift departs further from the last value at every step.
        self.assertTrue(np.all(np.diff(track["by_horizon"]["departure"]) > 0))
        self.assertEqual(len(self.per_series), 6 * len(self.dataset))

    def test_states_of_randomness_are_reported(self):
        track = self.results["models"]["drift"]["tracks"][SYMMETRIC]
        # v1: mild families, Student-t (pre-wild) and its heavy half (wild).
        self.assertEqual(sorted(track["by_state"]), ["1", "2", "5", "6"])
        self.assertEqual(
            sum(row["series"] for row in track["by_state"].values()),
            track["overall"]["series"],
        )
        self.assertEqual(list(track["by_volatility"]), ["constant"])
        self.assertIn("By state of randomness", leaderboard(self.results))

    def test_bad_forecasts_are_rejected(self):
        with self.assertRaises(ValueError):
            run_forecaster(lambda c, h: np.zeros((len(c), h - 1)), self.dataset)
        with self.assertRaises(ValueError):
            run_forecaster(lambda c, h: np.full((len(c), h), np.nan), self.dataset)
        with self.assertRaises(ValueError):
            run_forecaster(lambda c, h: np.zeros((len(c), 5, h)), self.dataset)


def narrow():
    """The last value with bands a quarter as wide as the textbook ones."""
    base = MODELS["naive"]()

    def forecast(contexts, horizon):
        bands = base(contexts, horizon)
        return bands[:, 4:5] + 0.25 * (bands - bands[:, 4:5])

    return forecast


def swayed(strength):
    """The textbook naive forecast, pushed around by the first covariate."""
    base = MODELS["naive"]()

    def forecast(contexts, horizon, past_covariates=None):
        output = base(contexts, horizon)
        if past_covariates is not None:
            for index, context in enumerate(contexts):
                covariate = past_covariates[index][0]
                # The benchmark gives the history of a covariate, never more.
                assert covariate.shape == (len(context),)
                move = covariate[-1] - covariate.mean()
                unit = np.std(np.diff(context)) / (np.std(covariate) + 1e-9)
                output[index] += strength * unit * move
        return output.astype(np.float32)

    forecast.uses_covariates = True
    return forecast


class Uncertainty(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = generate_dataset(SMALL3)
        cls.forecasts = {
            "naive": run_forecaster(MODELS["naive"](), cls.dataset),
            "mean": run_forecaster(MODELS["mean"](), cls.dataset),
            "median": run_forecaster(MODELS["median"](), cls.dataset),
            "drift": run_forecaster(MODELS["drift"](), cls.dataset),
            "narrow": run_forecaster(narrow(), cls.dataset),
            "unmoved": run_forecaster(swayed(0.0), cls.dataset),
            "swayed": run_forecaster(swayed(1.0), cls.dataset),
        }
        cls.results, cls.per_series = evaluate(
            cls.dataset, cls.forecasts, bootstrap=200
        )

    def track(self, model, track):
        return self.results["models"][model]["tracks"][track]

    def test_the_true_quantiles_are_the_floor(self):
        for track in (ALL, SYMMETRIC, SKEWED):
            with self.subTest(track):
                row = self.track(TRUE_MEDIAN, track)["overall"]
                self.assertEqual(row["quantile_loss_ratio"], 1.0)
                self.assertEqual(row["band_width_ratio"], 1.0)
                self.assertAlmostEqual(row["coverage_80"], 0.8, delta=0.06)
                for name in ("naive", "mean", "median", "narrow"):
                    ratio = self.track(name, track)["overall"]["quantile_loss_ratio"]
                    self.assertGreater(ratio, 1.0)

    def test_point_only_models_have_no_quantile_scores(self):
        row = self.track("drift", SYMMETRIC)["overall"]
        self.assertNotIn("coverage_80", row)
        self.assertNotIn("coverage_80", self.track("drift", SYMMETRIC)["by_horizon"])

    def test_a_band_that_is_too_narrow_is_caught(self):
        good = self.track("naive", SYMMETRIC)["overall"]
        bad = self.track("narrow", SYMMETRIC)["overall"]
        self.assertAlmostEqual(good["coverage_80"], 0.8, delta=0.08)
        self.assertAlmostEqual(good["band_width_ratio"], 1.0, delta=0.15)
        self.assertLess(bad["coverage_80"], 0.4)
        self.assertAlmostEqual(
            bad["band_width_ratio"], good["band_width_ratio"] / 4, places=6
        )
        self.assertGreater(bad["calibration"][0], 0.25)  # stated 10%
        self.assertLess(bad["calibration"][8], 0.75)  # stated 90%
        self.assertGreater(bad["quantile_loss_ratio"], good["quantile_loss_ratio"])
        # Same point forecast, so the same error.
        self.assertEqual(bad["rmse_ratio"], good["rmse_ratio"])
        curve = self.track("narrow", SYMMETRIC)["by_horizon"]
        self.assertEqual(len(curve["band_width_ratio"]), 112)
        self.assertEqual(len(curve["coverage_80"]), 112)

    def test_returning_to_the_mean_costs_error_on_both_halves(self):
        for track in (ALL, SYMMETRIC, SKEWED):
            with self.subTest(track):
                mean = self.track("mean", track)["overall"]
                self.assertGreater(mean["rmse_ratio_ci95"][0], 1.0)
                self.assertGreater(mean["mae_ratio_ci95"][0], 1.0)
                self.assertGreater(mean["departure"], 1.0)

    def test_groups(self):
        track = self.track("naive", SYMMETRIC)
        self.assertEqual(sorted(track["by_state"]), ["1", "2", "3", "4", "5"])
        self.assertEqual(sorted(track["by_volatility"]), ["constant", "dynamic"])
        self.assertEqual(
            sorted(track["by_context_length"], key=int), ["32", "128", "512", "2048"]
        )
        self.assertEqual(
            list(self.track("naive", SKEWED)["by_volatility"]), ["constant"]
        )
        halves = self.track("naive", ALL)["by_track"]
        self.assertEqual(
            {name: row["series"] for name, row in halves.items()},
            {SKEWED: 400, SYMMETRIC: 400},
        )
        self.assertNotIn("by_track", track)

    def test_meaningless_covariates(self):
        given = sum(bool(s.covariates) for s in self.dataset)
        self.assertEqual(len(self.forecasts["swayed"]), len(self.dataset) + given)
        self.assertEqual(len(self.forecasts["naive"]), len(self.dataset))
        self.assertNotIn("covariates", self.track("naive", SYMMETRIC))
        total = 0
        self.assertEqual(self.track("swayed", ALL)["covariates"]["series"], given)
        for track in (SYMMETRIC, SKEWED):
            with self.subTest(track):
                still = self.track("unmoved", track)["covariates"]
                moved = self.track("swayed", track)["covariates"]
                total += moved["series"]
                self.assertEqual(still["covariate_shift"], 0.0)
                self.assertEqual(still["departure_change"], 0.0)
                self.assertEqual(still["error_with_vs_without"], 1.0)
                self.assertGreater(moved["covariate_shift"], 0.2)
                self.assertGreater(moved["departure_change_ci95"][0], 0.0)
                self.assertGreater(moved["departure_with"], moved["departure_without"])
                self.assertEqual(set(moved["by_kind"]), set(COVARIATE_KINDS))
                self.assertNotIn("by_role", moved)
        self.assertEqual(total, given)
        # The headline scores the forecasts made without covariates.
        self.assertEqual(
            self.track("swayed", SYMMETRIC)["overall"]["departure"],
            self.track("unmoved", SYMMETRIC)["overall"]["departure"],
        )
        rows = self.per_series[self.per_series["model"] == "swayed"]
        self.assertEqual(int(rows["covariates_given"].sum()), given)

    def test_leaderboard_has_every_section(self):
        text = leaderboard(self.results)
        for heading in (
            "## All series (800 series)",
            "## Symmetric track (400 series)",
            "## Skewed track (400 series)",
            "RMSE vs naive (95% interval) | MAE vs naive",
            "### Symmetric against skewed steps",
            "### Uncertainty bands",
            "### By state of randomness",
            "### Constant against changing volatility",
            "### Meaningless covariates",
            "### History length against horizon length",
        ):
            self.assertIn(heading, text)
        self.assertLess(text.index("## All series"), text.index("## Symmetric"))
        self.assertLess(text.index("## Symmetric"), text.index("## Skewed"))

    def test_forecast_files_keep_quantiles_and_covariate_forecasts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = save_forecasts(
                self.forecasts["swayed"],
                Path(folder) / "swayed.parquet",
                model="swayed",
                dataset=self.dataset,
            )
            metadata, loaded = load_forecasts(path)
            point = save_forecasts(
                self.forecasts["drift"],
                Path(folder) / "drift.parquet",
                model="drift",
                dataset=self.dataset,
            )
            _, plain = load_forecasts(point)
        self.assertEqual(metadata["quantile_levels"], list(QUANTILE_LEVELS))
        self.assertEqual(list(loaded), list(self.forecasts["swayed"]))
        for key, forecast in self.forecasts["swayed"].items():
            self.assertEqual(loaded[key].dtype, np.float32)
            np.testing.assert_array_equal(loaded[key], forecast)
        key = next(iter(plain))
        self.assertEqual(plain[key].shape, (112,))
        np.testing.assert_array_equal(plain[key], self.forecasts["drift"][key])

    def test_single_forecasts_are_timed_before_the_batched_run(self):
        from fakebench_ts.models import timed_run

        sizes = []
        base = MODELS["naive"]()

        def forecast(contexts, horizon):
            sizes.append(len(contexts))
            return base(contexts, horizon)

        lengths = {series.context_length for series in self.dataset}
        forecasts, timing = timed_run(
            forecast, self.dataset, batch_size=8, latency_requests=12
        )
        self.assertEqual(len(forecasts), len(self.dataset))
        # One uncounted call per context length, then the timed ones.
        single = len(lengths) + timing["latency"]["requests"]
        self.assertEqual(set(sizes[:single]), {1})
        self.assertEqual(sizes[single], 8)
        self.assertGreater(timing["forecasts_per_second"], 0)

    def test_quantiles_at_other_levels_are_brought_to_the_scored_ones(self):
        levels = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        values = np.array([[5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0]])
        np.testing.assert_allclose(
            at_quantile_levels(values, levels), [[10, 20, 30, 40, 50, 60, 70, 80, 90]]
        )
        with self.assertRaises(ValueError):
            at_quantile_levels(values[:, 2:5], levels[2:5])


@unittest.skipUnless(
    importlib.util.find_spec("statsforecast")
    and importlib.util.find_spec("statsmodels"),
    "needs the classical extra (statsforecast, statsmodels)",
)
class Classical(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.walk = np.cumsum(rng.normal(size=300))
        self.trend = 0.5 * np.arange(300) + rng.normal(scale=0.1, size=300)

    def test_ordered_quantiles_and_a_trend_continued(self):
        future = 0.5 * np.arange(300, 320)
        for name in CLASSICAL:
            with self.subTest(model=name):
                forecast = MODELS[name]()
                quantiles = forecast([self.walk, self.trend], 20)
                self.assertEqual(quantiles.shape, (2, len(QUANTILE_LEVELS), 20))
                self.assertTrue(np.all(np.diff(quantiles, axis=1) >= 0))
                # A clean trend is continued, not held flat like the naive forecast.
                self.assertLess(np.abs(quantiles[1, 4] - future).mean(), 1.5)
                self.assertEqual(forecast.fallbacks, 0)

    def test_workers_give_the_same_forecasts(self):
        contexts = [self.walk, self.trend, self.walk[:100]]
        alone = MODELS["holtwinters"]()(contexts, 10)
        together = MODELS["holtwinters"](workers=2)(contexts, 10)
        np.testing.assert_allclose(alone, together)

    def test_a_cycle_is_found_and_a_failed_fit_is_forecast_naively(self):

        from fakebench_ts import classical

        steps = np.arange(240)
        self.assertEqual(classical.seasonal_period(np.sin(2 * np.pi * steps / 24)), 24)
        self.assertIsNone(classical.seasonal_period(np.arange(240.0)))

        def fails(history, horizon):
            raise ValueError("no fit")

        forecast = MODELS["autoarima"]()
        with mock.patch.dict(classical.METHODS, {"autoarima": fails}):
            quantiles = forecast([self.walk], 5)
        self.assertEqual(forecast.fallbacks, 1)
        np.testing.assert_allclose(quantiles[0], classical.walk_quantiles(self.walk, 5))


class CommandLine(unittest.TestCase):
    def test_generate_run_score(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            spec = folder / "spec.json"
            spec.write_text(
                json.dumps(
                    {
                        "name": "tiny",
                        "context_lengths": [96, 200],
                        "series_per_weight": 4,
                        "families": {"normal": 1, "student_t": 1, "skew_gamma": 1},
                        "dynamic_volatility": 0.5,
                        "covariate_rate": 1.3,
                        "quantile_paths": 200,
                    }
                )
            )
            data = folder / "tiny.parquet"
            model = folder / "my_model.py"
            model.write_text(
                "import numpy as np\n"
                "def build(damping=0.5):\n"
                "    def forecast(contexts, horizon, past_covariates=None):\n"
                "        return np.array(\n"
                "            [np.full(horizon, c[-1] * damping) for c in contexts])\n"
                "    forecast.uses_covariates = True\n"
                "    return forecast\n"
            )
            self.assertEqual(
                main(["generate", "--spec", str(spec), "--out", str(data)]), 0
            )
            self.assertEqual(
                main(
                    [
                        "run",
                        "--data",
                        str(data),
                        "--model",
                        "seasonal_naive",
                        "--option",
                        "period=12",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "run",
                        "--data",
                        str(data),
                        "--model",
                        f"{model}:build",
                        "--name",
                        "damped",
                        "--option",
                        "damping=0.9",
                        "--limit",
                        "20",
                    ]
                ),
                0,
            )
            self.assertTrue(
                (folder / "tiny" / "forecasts" / "damped.parquet").is_file()
            )
            self.assertEqual(main(["score", "--data", str(data)]), 0)
            out = folder / "tiny" / "results"
            results = json.loads((out / "results.json").read_text())
            self.assertEqual(results["benchmark"]["scored_series"], 20)
            self.assertEqual(
                set(results["models"]),
                {
                    "true_median",
                    "damped",
                    "seasonal_naive",
                    "naive",
                    "drift",
                    "mean",
                },
            )
            board = (out / "leaderboard.md").read_text()
            self.assertIn("| damped |", board)
            self.assertIn("### Meaningless covariates", board)
            # The models that were run are timed, one forecast at a time,
            # on series of every context length; the baselines are not.
            self.assertEqual(set(results["speed"]), {"damped", "seasonal_naive"})
            speed = results["speed"]["seasonal_naive"]
            self.assertEqual(set(speed["by_context_length"]), {"96", "200"})
            self.assertEqual(speed["requests"], 24)
            self.assertGreater(speed["median_ms"], 0)
            self.assertGreaterEqual(speed["p95_ms"], speed["median_ms"])
            self.assertGreater(speed["forecasts_per_second"], 0)
            self.assertIn("## Speed", board)
            self.assertIn("| History 96 | History 200 |", board)
            self.assertTrue((out / "per_series.parquet").is_file())
            self.assertTrue(list(out.glob("error_vs_optimal_*.png")))

    def test_a_missing_dataset_is_explained(self):
        with self.assertRaises(SystemExit) as raised:
            main(["score", "--data", "no/such/file.parquet"])
        self.assertIn("fakebench-ts generate", str(raised.exception))


if __name__ == "__main__":
    unittest.main()

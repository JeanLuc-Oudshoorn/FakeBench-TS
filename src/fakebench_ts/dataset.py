"""Generate, save and load the benchmark's series."""

import hashlib
import json
import math
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .distributions import FAMILIES, SYMMETRIC
from .processes import (
    Covariate,
    generate_covariates,
    sample_volatility,
    volatility_paths,
)

METADATA_KEY = b"fakebench_ts"
# The quantiles a probabilistic forecast is scored at.
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MEDIAN = QUANTILE_LEVELS.index(0.5)
# A walk adds up its draws; noise is the draws themselves around a fixed level.
WALK, NOISE = "walk", "noise"
NOISE_TRACK = "noise"
# Fields added after v1, with the values that give a dataset of the v1 kind.
# They are left out of a stored spec at these values, so v1 files stay valid.
LATER_FIELDS = {
    "processes": {WALK: 1.0},
    "noise_families": {},
    "dynamic_volatility": 0.0,
    "covariate_rate": 0.0,
    "quantile_paths": 0,
}


@dataclass(frozen=True)
class Spec:
    """Everything that determines a dataset. Changing any field changes the data."""

    name: str = "v1"
    seed: int = 20261120
    horizon: int = 112
    context_lengths: tuple = (128, 512, 2048)
    # Series per context length for a family of weight 1 and a process of share 1.
    series_per_weight: int = 50
    families: dict = field(
        default_factory=lambda: {
            "normal": 1,
            "student_t": 2,
            "student_t_heavy": 2,
            "laplace": 1,
            "logistic": 1,
            "uniform": 1,
            "rademacher": 1,
            "jump_mixture": 1,
            "skew_gamma": 2,
            "skew_two_point": 2,
        }
    )
    # The size of a step is 10 ** uniform(low, high).
    log10_scale: tuple = (-2.0, 3.0)
    # Half the series start (walk) or sit (noise) at zero; the others this
    # many step sizes (standard deviation) away from it.
    offset_probability: float = 0.5
    offset_sd: float = 100.0
    # Process -> share of `series_per_weight`.
    processes: dict = field(default_factory=lambda: dict(LATER_FIELDS["processes"]))
    # Family weights of the noise series, where they differ from `families`.
    noise_families: dict = field(default_factory=dict)
    # Share of each symmetric family's series whose step size changes over time.
    dynamic_volatility: float = 0.0
    # Mean of the Poisson number of meaningless covariates per series.
    covariate_rate: float = 0.0
    # Simulated futures per series behind the true quantiles (0: none stored).
    quantile_paths: int = 0

    def __post_init__(self):
        named = set(self.families) | set(self.noise_families)
        unknown = sorted(named - set(FAMILIES))
        if unknown:
            raise ValueError(f"Unknown families {unknown}; known: {sorted(FAMILIES)}")
        if set(self.processes) - {WALK, NOISE}:
            raise ValueError(f"Processes must be among {WALK!r} and {NOISE!r}")
        unfit = [
            name
            for name in (self.weights(NOISE) if NOISE in self.processes else ())
            if not FAMILIES[name].as_noise
        ]
        if unfit:
            raise ValueError(
                f"{unfit} cannot be noise series; give `noise_families` without them"
            )
        if self.horizon < 2 or min(self.context_lengths) < 3:
            raise ValueError("Need a horizon of at least 2 and contexts of at least 3")

    @classmethod
    def from_json(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("context_lengths", "log10_scale"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)

    def weights(self, process):
        """Family -> weight for the series of one process."""
        if process == NOISE and self.noise_families:
            return self.noise_families
        return self.families

    def to_dict(self):
        values = asdict(self)
        values["context_lengths"] = list(self.context_lengths)
        values["log10_scale"] = list(self.log10_scale)
        for key, default in LATER_FIELDS.items():
            if values[key] == default:
                del values[key]
        return values


SPECS = {
    "v1": Spec(),
    "v2": Spec(
        name="v2",
        seed=20261121,
        context_lengths=(32, 128, 512, 2048),
        series_per_weight=100,
        # Weights add up to 25: with four context lengths, 10,000 series.
        families={
            "normal": 1,
            "logistic": 1,
            "uniform": 1,
            "rademacher": 1,
            "laplace": 2,
            "jump_mixture": 2,
            "stretched_exponential": 3,
            "sign_lognormal": 3,
            "student_t": 3,
            "student_t_heavy": 2,
            "student_t_wild": 2,
            "skew_gamma": 2,
            "skew_two_point": 2,
        },
        processes={WALK: 0.7, NOISE: 0.3},
        # The same weights, with the two-point family's share given to the
        # other skewed family: as noise it would give constant contexts.
        noise_families={
            "normal": 1,
            "logistic": 1,
            "uniform": 1,
            "rademacher": 1,
            "laplace": 2,
            "jump_mixture": 2,
            "stretched_exponential": 3,
            "sign_lognormal": 3,
            "student_t": 3,
            "student_t_heavy": 2,
            "student_t_wild": 2,
            "skew_gamma": 4,
        },
        dynamic_volatility=0.3,
        covariate_rate=1.3,
        quantile_paths=4000,
    ),
}
DEFAULT_SPEC = "v2"
REFERENCE_FOLDER = Path(__file__).parent / "reference"
# Windows and Linux round a few logarithms differently, which moves some
# values by about 1e-13 of a step. Anything beyond this is different data.
REFERENCE_TOLERANCE = 1e-9
# Covariates and true quantiles are stored as 32-bit numbers.
REFERENCE_TOLERANCE_32 = 1e-5


@dataclass(frozen=True)
class Series:
    series_id: str
    track: str
    family: str
    context: np.ndarray
    future: np.ndarray
    # Median of (future value - last context value) for each forecast step:
    # the forecast that minimises expected absolute error is last + this.
    optimal_offset: np.ndarray
    scale: float
    # Where a walk starts, or the level noise sits at.
    start: float
    params: dict
    process: str = WALK
    covariates: tuple = ()
    # True quantiles of (future value - last context value), [level, step],
    # for someone who knows the generating process and its current state.
    quantile_offset: np.ndarray | None = None

    @property
    def context_length(self):
        return len(self.context)

    @property
    def horizon(self):
        return len(self.future)

    @property
    def optimal_forecast(self):
        return self.context[-1] + self.optimal_offset

    @property
    def quantile_forecast(self):
        """The true quantiles [level, step]; its median is the optimal forecast."""
        if self.quantile_offset is None:
            return None
        quantiles = self.context[-1] + self.quantile_offset.astype(float)
        quantiles[MEDIAN] = self.optimal_forecast
        return quantiles

    @property
    def state(self):
        """The state of randomness of the steps (a key of `STATES`)."""
        return FAMILIES[self.family].state(self.params)

    @property
    def volatility(self):
        return "dynamic" if self.params.get("volatility") else "constant"


@dataclass(frozen=True)
class Dataset:
    spec: dict
    series: list
    sha256: str

    def __len__(self):
        return len(self.series)

    def __iter__(self):
        return iter(self.series)

    @property
    def horizon(self):
        return self.spec["horizon"]


def _count(spec, family_name, process):
    exact = spec.weights(process)[family_name] * spec.series_per_weight
    return math.ceil(round(exact * spec.processes[process], 6))


def _dynamic_count(spec, family_name, process):
    if FAMILIES[family_name].track != SYMMETRIC:
        # With skewed steps the median of the coming steps would depend on
        # the unknown future volatility, so the optimum would not be exact.
        return 0
    return round(spec.dynamic_volatility * _count(spec, family_name, process))


def series_plan(spec):
    """Every series of a spec as (process, family, context length, replicate)."""
    for process in spec.processes:
        for family_name in spec.weights(process):
            for context_length in spec.context_lengths:
                for replicate in range(_count(spec, family_name, process)):
                    yield process, family_name, context_length, replicate


def _true_quantiles(rng, spec, family, params, process, volatility, state):
    """Quantiles [level, step] of the coming values at scale 1, by simulation.

    Walk: of the sum of the coming steps. Noise: of each coming draw. The
    simulation continues the volatility from its state at the forecast origin.
    """
    paths, horizon = spec.quantile_paths, spec.horizon
    symmetric = family.track == SYMMETRIC
    if process == NOISE and volatility is None:
        # Every step ahead has the same distribution.
        draws = family.draw(rng, params, 50 * paths)
        if symmetric:
            draws = np.concatenate([draws, -draws])
        return np.repeat(np.quantile(draws, QUANTILE_LEVELS)[:, None], horizon, axis=1)
    if not symmetric:
        paths *= 2  # symmetric families get their second half by mirroring
    moves = family.draw(rng, params, paths * horizon).reshape(paths, horizon)
    if volatility is not None:
        moves = (
            moves
            * volatility_paths(rng, volatility, horizon, state=np.repeat(state, paths))[
                0
            ]
        )
    if process == WALK:
        moves = np.cumsum(moves, axis=1)
    if symmetric:
        moves = np.concatenate([moves, -moves])
    return np.quantile(moves, QUANTILE_LEVELS, axis=0)


def generate_series(spec, family_name, context_length, replicate, process=WALK):
    """One series. Its values depend only on the seed and the arguments."""
    family = FAMILIES[family_name]
    key = (zlib.crc32(family_name.encode()), context_length, replicate)
    if process != WALK:
        key = (zlib.crc32(process.encode()), *key)

    def stream(*purpose):
        # Volatility, covariates and quantiles have streams of their own, so
        # switching one on does not change the target.
        seed = np.random.SeedSequence(spec.seed, spawn_key=(*key, *purpose))
        return np.random.Generator(np.random.PCG64(seed))

    rng = stream()
    params = family.sample_params(rng)
    scale = 10.0 ** rng.uniform(*spec.log10_scale)
    offset = rng.standard_normal() * spec.offset_sd
    start = scale * offset if rng.random() < spec.offset_probability else 0.0
    walk = process == WALK
    # A walk's first value is its start, so its context holds one draw fewer.
    past = context_length - 1 if walk else context_length
    draws = family.draw(rng, params, past + spec.horizon)
    volatility = state = None
    if replicate < _dynamic_count(spec, family_name, process):
        volatility_rng = stream(1)
        volatility = sample_volatility(volatility_rng)
        before, state = volatility_paths(volatility_rng, volatility, past)
        after, _ = volatility_paths(
            volatility_rng, volatility, spec.horizon, state=state
        )
        draws = draws * np.concatenate([before[0], after[0]])
        params = {**params, "volatility": volatility}
    steps = scale * draws
    if walk:
        values = start + np.concatenate([[0.0], np.cumsum(steps)])
        optimal_offset = scale * family.median_of_sum(params, spec.horizon)
    else:
        values = start + steps
        centre = start + scale * family.median_of_sum(params, 1)[0]
        optimal_offset = np.full(spec.horizon, centre - values[context_length - 1])
    context, future = values[:context_length], values[context_length:]
    if not np.any(np.diff(context)):
        raise ValueError(f"The context of a {family_name} {process} series is constant")
    covariates = ()
    if spec.covariate_rate:
        covariates = generate_covariates(
            stream(2), context, spec.horizon, spec.covariate_rate
        )
    quantile_offset = None
    if spec.quantile_paths:
        quantiles = scale * _true_quantiles(
            stream(3), spec, family, params, process, volatility, state
        )
        if not walk:
            quantiles += start - context[-1]
        quantile_offset = quantiles.astype(np.float32)
    name = f"{family_name}/c{context_length:04d}/{replicate:04d}"
    return Series(
        series_id=name if walk else f"{process}/{name}",
        track=family.track if walk else NOISE_TRACK,
        family=family_name,
        context=context,
        future=future,
        optimal_offset=optimal_offset,
        scale=scale,
        start=start,
        params=params,
        process=process,
        covariates=covariates,
        quantile_offset=quantile_offset,
    )


def checksum(series):
    digest = hashlib.sha256()
    for item in series:
        digest.update(item.series_id.encode())
        for values in (item.context, item.future, item.optimal_offset):
            digest.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
        for covariate in item.covariates:
            digest.update(f"{covariate.kind}:{int(covariate.known_future)}".encode())
            digest.update(np.ascontiguousarray(covariate.values, "<f4").tobytes())
        if item.quantile_offset is not None:
            digest.update(np.ascontiguousarray(item.quantile_offset, "<f4").tobytes())
    return digest.hexdigest()


def generate_dataset(spec=None, progress=None):
    """All series of a spec (default: the current built-in one)."""
    spec = SPECS[DEFAULT_SPEC] if spec is None else spec
    plan = list(series_plan(spec))
    series = []
    for process, family_name, context_length, replicate in plan:
        series.append(
            generate_series(spec, family_name, context_length, replicate, process)
        )
        if progress:
            progress(len(series), len(plan))
    return Dataset(spec.to_dict(), series, checksum(series))


def _fingerprint(series):
    """A few numbers per series that move if anything in the series does."""
    values = {
        "last_value": float(series.future[-1]),
        "last_optimal_offset": float(series.optimal_offset[-1]),
    }
    if series.covariates:
        values["covariate_sum"] = float(
            sum(np.mean(c.values, dtype=float) for c in series.covariates)
        )
    if series.quantile_offset is not None:
        values["last_quantile"] = float(series.quantile_offset[-1, -1])
    return values


def _tolerances(series):
    return {
        "last_value": REFERENCE_TOLERANCE * series.scale,
        "last_optimal_offset": REFERENCE_TOLERANCE * series.scale,
        "covariate_sum": REFERENCE_TOLERANCE_32
        * float(sum(np.mean(np.abs(c.values), dtype=float) for c in series.covariates)),
        "last_quantile": REFERENCE_TOLERANCE_32
        * (
            series.scale
            + (
                0.0
                if series.quantile_offset is None
                else abs(float(series.quantile_offset[-1, -1]))
            )
        ),
    }


def write_reference(dataset):
    """Record the data a built-in spec produces (maintainers, when adding a spec)."""
    REFERENCE_FOLDER.mkdir(exist_ok=True)
    path = REFERENCE_FOLDER / f"{dataset.spec['name']}.json"
    reference = {s.series_id: _fingerprint(s) for s in dataset}
    path.write_text(json.dumps(reference), encoding="utf-8")
    return path


def _read_reference(name):
    path = REFERENCE_FOLDER / f"{name}.json"
    if not path.is_file():
        return None
    reference = json.loads(path.read_text(encoding="utf-8"))
    if "series_id" in reference:  # v1 was recorded as columns
        keys = [key for key in reference if key != "series_id"]
        reference = {
            series_id: {key: reference[key][i] for key in keys}
            for i, series_id in enumerate(reference["series_id"])
        }
    return reference


def reference_differences(name, series):
    """The ids among `series` that differ from the reference data of spec `name`."""
    reference = _read_reference(name)
    different = []
    for item in series:
        found, expected = _fingerprint(item), reference.get(item.series_id)
        tolerance = _tolerances(item)
        if (
            expected is None
            or set(found) != set(expected)
            or any(abs(found[key] - expected[key]) > tolerance[key] for key in found)
        ):
            different.append(item.series_id)
    return different


def matches_reference(dataset):
    """Whether this is the data the built-in spec of that name is known to produce.

    NumPy does not promise the same random numbers in every version, so a
    built-in spec ships with a few values per series that it produced when it
    was defined. Returns None for a spec without a reference (any custom spec).
    """
    name = dataset.spec["name"]
    reference = _read_reference(name) if name in SPECS else None
    if reference is None or dataset.spec != SPECS[name].to_dict():
        return None
    if [s.series_id for s in dataset] != list(reference):
        return False
    return not reference_differences(name, dataset.series)


def save_dataset(dataset, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    floats, floats32 = pa.list_(pa.float64()), pa.list_(pa.float32())
    columns = {
        "series_id": [s.series_id for s in dataset],
        "track": [s.track for s in dataset],
        "family": [s.family for s in dataset],
        "process": [s.process for s in dataset],
        "context_length": pa.array([s.context_length for s in dataset], pa.int32()),
        "scale": [s.scale for s in dataset],
        "start": [s.start for s in dataset],
        "params": [json.dumps(s.params) for s in dataset],
        "context": pa.array([s.context for s in dataset], floats),
        "future": pa.array([s.future for s in dataset], floats),
        "optimal_offset": pa.array([s.optimal_offset for s in dataset], floats),
    }
    if any(s.covariates for s in dataset):
        # Each series' covariates end to end, and what each one is.
        columns["covariates"] = pa.array(
            [
                np.concatenate([c.values for c in s.covariates])
                if s.covariates
                else np.empty(0, np.float32)
                for s in dataset
            ],
            floats32,
        )
        columns["covariate_info"] = [
            json.dumps([[c.kind, c.known_future, len(c.values)] for c in s.covariates])
            for s in dataset
        ]
    if all(s.quantile_offset is not None for s in dataset):
        columns["quantile_offset"] = pa.array(
            [s.quantile_offset.ravel() for s in dataset], floats32
        )
    metadata = json.dumps({"spec": dataset.spec, "sha256": dataset.sha256})
    table = pa.table(columns).replace_schema_metadata({METADATA_KEY: metadata})
    pq.write_table(table, path)
    return path


def _float_lists(column):
    """A list<float> column as one NumPy array per row, without Python floats."""
    arrays = []
    for chunk in column.chunks:
        values = chunk.values.to_numpy(zero_copy_only=False)
        offsets = chunk.offsets.to_numpy()
        arrays.extend(
            values[offsets[i] : offsets[i + 1]].copy() for i in range(len(chunk))
        )
    return arrays


def _covariates(values, info):
    covariates, position = [], 0
    for kind, known_future, length in json.loads(info):
        covariates.append(
            Covariate(kind, known_future, values[position : position + length])
        )
        position += length
    return tuple(covariates)


def load_dataset(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"There is no dataset at {path}. Create the default one with "
            "`fakebench-ts generate`, or pass --data."
        )
    table = pq.read_table(path)
    stored = (table.schema.metadata or {}).get(METADATA_KEY)
    if stored is None:
        raise ValueError(f"{path} is not a FakeBench-TS dataset")
    metadata = json.loads(stored)
    rows, names = table.num_rows, set(table.column_names)
    plain = {
        name: table.column(name).to_pylist()
        for name in ("series_id", "track", "family", "scale", "start", "params")
    }
    lists = {
        name: _float_lists(table.column(name))
        for name in ("context", "future", "optimal_offset")
    }
    process = table.column("process").to_pylist() if "process" in names else None
    covariates = [()] * rows
    if "covariates" in names:
        covariates = [
            _covariates(values, info)
            for values, info in zip(
                _float_lists(table.column("covariates")),
                table.column("covariate_info").to_pylist(),
            )
        ]
    quantiles = [None] * rows
    if "quantile_offset" in names:
        levels = len(QUANTILE_LEVELS)
        quantiles = [
            values.reshape(levels, -1)
            for values in _float_lists(table.column("quantile_offset"))
        ]
    series = [
        Series(
            series_id=plain["series_id"][i],
            track=plain["track"][i],
            family=plain["family"][i],
            context=lists["context"][i],
            future=lists["future"][i],
            optimal_offset=lists["optimal_offset"][i],
            scale=plain["scale"][i],
            start=plain["start"][i],
            params=json.loads(plain["params"][i]),
            process=process[i] if process else WALK,
            covariates=covariates[i],
            quantile_offset=quantiles[i],
        )
        for i in range(rows)
    ]
    if checksum(series) != metadata["sha256"]:
        raise ValueError(f"{path} does not match its recorded checksum")
    return Dataset(metadata["spec"], series, metadata["sha256"])

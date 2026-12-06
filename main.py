#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone LAD experiments for uniform and discrete-Normal spatial laws.

This single file contains data generation, advice construction, the exact
offline benchmark, all nine online algorithms, AECR aggregation, and plotting.
It does not import any project-local module.

The default experiment uses T=N=100 and runs every temporal count distribution
under two spatial laws: the paper's uniform law and a rounded, truncated normal
law with mu=50.5 and sigma=(100-1)/6.  The implementation otherwise follows
the paper's Dataset, Advice, Algorithms, and Results subsections:

* synthetic Poisson, Lomax, and 10-times iterated-Poisson inputs;
* replacement-rate advice obtained by deleting and independently inserting
  time-location cells;
* exact offline schedules used both as the denominator and as predictions;
* four LA-B variants, four LA-RB variants, and Blind-Following;
* average empirical competitive ratio (AECR) over independent trials.

The online algorithms are simulated in continuous time.  The exact offline
benchmark uses the structural result from Section 5 of Bienkowski et al.
(2013): an optimum need only transmit at request-arrival times and to request
locations.  We solve the resulting sparse exact model by mixed-integer
optimization.  This is equivalent to optimizing over the schedule class used
by their O(n^5) recurrence, but is substantially more practical for the paper's
instances.  Requests with the same arrival time and location are aggregated by
summing their delay rates, which is lossless here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.offsetbox import (
    AnchoredOffsetbox,
    DrawingArea,
    HPacker,
    OffsetBox,
    TextArea,
    VPacker,
)
from matplotlib.text import Text
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import ndtr
from scipy.sparse import coo_matrix
plt.rcParams.update({
    "font.family": "Helvetica",
    "font.weight": "normal",
    "mathtext.fontset": "cm",
    "axes.linewidth": 1.6,
    "grid.linewidth": 1.6,
    "text.usetex": False,
})

EPS = 1e-10
DEFAULT_REPLACEMENT_RATES = [round(x, 10) for x in np.linspace(0.0, 1.0, 11)]
DEFAULT_REPLACEMENT_TICKS = [round(0.2 * i, 1) for i in range(6)]
DEFAULT_LAMBDAS = [0.4,0.6,0.8, 1.0]
DEFAULT_DISTRIBUTIONS = ("poisson", "lomax", "iterated_poisson")
DEFAULT_SPATIAL_DISTRIBUTIONS = ("uniform", "discrete_normal")
DEFAULT_TIME_STEPS = 100
DEFAULT_LOCATIONS = 100
UNIFORM_SPATIAL = "uniform"
NORMAL_SPATIAL = "discrete_normal"


@dataclass(frozen=True)
class RequestInstance:
    """A finite LAD instance, already aggregated by time-location pair."""

    name: str
    arrivals: np.ndarray
    locations: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        arrivals = np.asarray(self.arrivals, dtype=float)
        locations = np.asarray(self.locations, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        if not (arrivals.ndim == locations.ndim == weights.ndim == 1):
            raise ValueError("arrivals, locations, and weights must be one-dimensional")
        if not (len(arrivals) == len(locations) == len(weights)):
            raise ValueError("arrivals, locations, and weights must have equal lengths")
        if np.any(~np.isfinite(arrivals)) or np.any(~np.isfinite(locations)):
            raise ValueError("arrival times and locations must be finite")
        if np.any(~np.isfinite(weights)):
            raise ValueError("delay rates must be finite")
        if np.any(locations <= 0):
            raise ValueError("all request locations must be positive")
        if np.any(weights <= 0):
            raise ValueError("all delay rates must be positive")
        object.__setattr__(self, "arrivals", arrivals)
        object.__setattr__(self, "locations", locations)
        object.__setattr__(self, "weights", weights)

    @property
    def size(self) -> int:
        return int(self.arrivals.size)


@dataclass(frozen=True)
class GridData:
    """Dense time-location representation used for generation and perturbation."""

    name: str
    source: str
    times: np.ndarray
    locations: np.ndarray
    weights: np.ndarray
    counts: Optional[np.ndarray] = None

    def to_instance(self) -> RequestInstance:
        if self.weights.shape != (len(self.times), len(self.locations)):
            raise ValueError("grid weight matrix has the wrong shape")
        row, col = np.nonzero(self.weights > EPS)
        return make_instance(
            self.name,
            self.times[row],
            self.locations[col],
            self.weights[row, col],
        )


@dataclass(frozen=True, order=True)
class Service:
    time: float
    length: float


@dataclass(frozen=True)
class ScheduleEvaluation:
    total_cost: float
    service_cost: float
    delay_cost: float
    completion_times: np.ndarray


@dataclass(frozen=True)
class OfflineSolution:
    services: Tuple[Service, ...]
    evaluation: ScheduleEvaluation
    solve_seconds: float
    variables: int


@dataclass(frozen=True)
class OfflineLayout:
    """Index layout shared by every component of the exact MILP."""

    times: np.ndarray
    locations: np.ndarray
    arrival_index: np.ndarray
    location_index: np.ndarray
    pending_counts: np.ndarray
    pending_starts: np.ndarray
    terminal_pending: np.ndarray
    time_count: int
    location_count: int
    service_variables: int
    variable_count: int


@dataclass(frozen=True)
class ExperimentContext:
    """Identifiers shared by every algorithm in one experiment cell."""

    source: str
    dataset: str
    trial: int
    replacement_rate: float


def csv_floats(text: str) -> List[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def csv_strings(text: str) -> List[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def stable_seed(base: int, *parts: object) -> int:
    payload = "|".join(map(str, (base, *parts))).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def rng_for(base: int, *parts: object) -> np.random.Generator:
    return np.random.default_rng(stable_seed(base, *parts))


def synthetic_rng(
    args: argparse.Namespace,
    spatial_distribution: str,
    distribution: str,
    trial: int,
    *parts: object,
) -> np.random.Generator:
    """Return the legacy-compatible RNG stream for one synthetic operation."""

    if spatial_distribution == UNIFORM_SPATIAL:
        seed_parts = ("synthetic", distribution, trial, *parts)
    elif spatial_distribution == NORMAL_SPATIAL:
        seed_parts = (
            "normal_spatial",
            args.normal_mu,
            args.normal_sigma,
            distribution,
            trial,
            *parts,
        )
    else:
        raise ValueError(
            f"unsupported spatial distribution: {spatial_distribution}"
        )
    return rng_for(args.seed, *seed_parts)


def make_instance(
    name: str,
    arrivals: Sequence[float] | np.ndarray,
    locations: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
) -> RequestInstance:
    """Create an instance and losslessly merge duplicate time-location cells."""

    arrivals_array = np.asarray(arrivals, dtype=float)
    locations_array = np.asarray(locations, dtype=float)
    weights_array = np.asarray(weights, dtype=float)
    if arrivals_array.size == 0:
        empty = np.array([], dtype=float)
        return RequestInstance(name, empty, empty.copy(), empty.copy())

    if not (
        arrivals_array.shape == locations_array.shape == weights_array.shape
        and arrivals_array.ndim == 1
    ):
        raise ValueError("request arrays must be one-dimensional and equally sized")

    keep = weights_array > EPS
    arrivals_array = arrivals_array[keep]
    locations_array = locations_array[keep]
    weights_array = weights_array[keep]
    if arrivals_array.size == 0:
        empty = np.array([], dtype=float)
        return RequestInstance(name, empty, empty.copy(), empty.copy())

    order = np.lexsort((locations_array, arrivals_array))
    arrivals_array = arrivals_array[order]
    locations_array = locations_array[order]
    weights_array = weights_array[order]
    starts = np.r_[
        0,
        1
        + np.flatnonzero(
            (np.diff(arrivals_array) != 0) | (np.diff(locations_array) != 0)
        ),
    ]
    return RequestInstance(
        name,
        arrivals_array[starts],
        locations_array[starts],
        np.add.reduceat(weights_array, starts),
    )


def canonical_schedule(services: Iterable[Service]) -> Tuple[Service, ...]:
    """Merge simultaneous services, retaining only the longest one."""

    by_time: dict[float, float] = {}
    for service in services:
        if service.length <= 0 or not math.isfinite(service.length):
            raise ValueError("service lengths must be positive and finite")
        if not math.isfinite(service.time):
            raise ValueError("service times must be finite")
        by_time[float(service.time)] = max(
            float(service.length), by_time.get(float(service.time), 0.0)
        )
    return tuple(Service(t, by_time[t]) for t in sorted(by_time))


def evaluate_schedule(
    instance: RequestInstance,
    services: Sequence[Service],
    *,
    require_feasible: bool = True,
) -> ScheduleEvaluation:
    """Evaluate a service schedule on an LAD instance."""

    schedule = canonical_schedule(services)
    completion = np.full(instance.size, np.inf, dtype=float)
    for service in schedule:
        newly_served = (
            ~np.isfinite(completion)
            & (instance.arrivals <= service.time + EPS)
            & (instance.locations <= service.length + EPS)
        )
        completion[newly_served] = service.time

    if require_feasible and np.any(~np.isfinite(completion)):
        missing = int(np.count_nonzero(~np.isfinite(completion)))
        raise ValueError(f"schedule is infeasible for {missing} aggregated requests")

    service_cost = float(sum(service.length for service in schedule))
    if np.any(~np.isfinite(completion)):
        delay_cost = math.inf
    else:
        delay = np.maximum(completion - instance.arrivals, 0.0)
        delay_cost = float(instance.weights @ delay)
    return ScheduleEvaluation(
        service_cost + delay_cost,
        service_cost,
        delay_cost,
        completion,
    )


def build_offline_layout(
    instance: RequestInstance,
    max_variables: int,
) -> OfflineLayout:
    """Allocate deterministic variable indices for the exact model."""

    times = np.unique(instance.arrivals)
    locations = np.unique(instance.locations)
    time_count = len(times)
    location_count = len(locations)
    arrival_index = np.searchsorted(times, instance.arrivals)
    location_index = np.searchsorted(locations, instance.locations)
    service_variables = time_count * location_count
    pending_counts = time_count - arrival_index
    variable_count = service_variables + int(pending_counts.sum())
    if variable_count > max_variables:
        raise RuntimeError(
            "exact offline model requires "
            f"{variable_count:,} variables, above --offline-max-variables="
            f"{max_variables:,}; reduce the instance, raise the limit, or use "
            "--quick for a smoke run"
        )

    pending_starts = np.empty(instance.size, dtype=np.int64)
    terminal_pending = np.empty(instance.size, dtype=np.int64)
    cursor = service_variables
    for request, count_value in enumerate(pending_counts):
        count = int(count_value)
        pending_starts[request] = cursor
        terminal_pending[request] = cursor + count - 1
        cursor += count

    return OfflineLayout(
        times=times,
        locations=locations,
        arrival_index=arrival_index,
        location_index=location_index,
        pending_counts=pending_counts,
        pending_starts=pending_starts,
        terminal_pending=terminal_pending,
        time_count=time_count,
        location_count=location_count,
        service_variables=service_variables,
        variable_count=variable_count,
    )


def build_offline_objective(
    instance: RequestInstance,
    layout: OfflineLayout,
) -> np.ndarray:
    """Build service and accumulated-delay objective coefficients."""

    objective = np.zeros(layout.variable_count, dtype=float)
    increments = np.diff(np.r_[0.0, layout.locations])
    objective[: layout.service_variables] = np.tile(
        increments,
        layout.time_count,
    )
    time_deltas = np.diff(layout.times)
    for request in range(instance.size):
        arrival = int(layout.arrival_index[request])
        count = int(layout.pending_counts[request])
        start = int(layout.pending_starts[request])
        if count > 1:
            objective[start : start + count - 1] = (
                instance.weights[request] * time_deltas[arrival:]
            )
    return objective


def build_offline_bounds(
    layout: OfflineLayout,
) -> Tuple[np.ndarray, Bounds]:
    """Build variable integrality flags and box bounds."""

    integrality = np.zeros(layout.variable_count, dtype=np.int8)
    integrality[: layout.service_variables] = 1
    lower = np.zeros(layout.variable_count, dtype=float)
    upper = np.ones(layout.variable_count, dtype=float)
    upper[layout.terminal_pending] = 0.0
    return integrality, Bounds(lower, upper)


def build_offline_constraints(
    instance: RequestInstance,
    layout: OfflineLayout,
) -> LinearConstraint:
    """Build monotonic-service and pending-state constraints."""

    monotonic_rows = layout.time_count * max(0, layout.location_count - 1)
    constraint_count = monotonic_rows + int(layout.pending_counts.sum())
    nonzeros = (
        2 * monotonic_rows
        + 3 * int(layout.pending_counts.sum())
        - instance.size
    )
    row_index = np.empty(nonzeros, dtype=np.int64)
    col_index = np.empty(nonzeros, dtype=np.int64)
    coefficients = np.empty(nonzeros, dtype=float)
    constraint_lb = np.zeros(constraint_count, dtype=float)
    constraint_ub = np.full(constraint_count, np.inf, dtype=float)

    position = 0
    if layout.location_count > 1:
        rows = np.arange(monotonic_rows, dtype=np.int64)
        time_ids = np.repeat(
            np.arange(layout.time_count),
            layout.location_count - 1,
        )
        level_ids = np.tile(
            np.arange(layout.location_count - 1),
            layout.time_count,
        )
        row_index[position : position + 2 * monotonic_rows : 2] = rows
        row_index[position + 1 : position + 2 * monotonic_rows : 2] = rows
        col_index[position : position + 2 * monotonic_rows : 2] = (
            time_ids * layout.location_count + level_ids
        )
        col_index[position + 1 : position + 2 * monotonic_rows : 2] = (
            time_ids * layout.location_count + level_ids + 1
        )
        coefficients[position : position + 2 * monotonic_rows : 2] = 1.0
        coefficients[position + 1 : position + 2 * monotonic_rows : 2] = -1.0
        position += 2 * monotonic_rows

    constraint_row = monotonic_rows
    for request in range(instance.size):
        arrival = int(layout.arrival_index[request])
        level = int(layout.location_index[request])
        count = int(layout.pending_counts[request])
        pending_start = int(layout.pending_starts[request])

        row_index[position : position + 2] = constraint_row
        col_index[position : position + 2] = (
            pending_start,
            arrival * layout.location_count + level,
        )
        coefficients[position : position + 2] = 1.0
        constraint_lb[constraint_row] = 1.0
        position += 2
        constraint_row += 1

        if count <= 1:
            continue
        transition_count = count - 1
        rows = np.arange(
            constraint_row,
            constraint_row + transition_count,
            dtype=np.int64,
        )
        current_pending = pending_start + np.arange(
            1,
            count,
            dtype=np.int64,
        )
        service_columns = (
            np.arange(
                arrival + 1,
                layout.time_count,
                dtype=np.int64,
            )
            * layout.location_count
            + level
        )
        block = 3 * transition_count
        row_index[position : position + block : 3] = rows
        row_index[position + 1 : position + block : 3] = rows
        row_index[position + 2 : position + block : 3] = rows
        col_index[position : position + block : 3] = current_pending
        col_index[position + 1 : position + block : 3] = current_pending - 1
        col_index[position + 2 : position + block : 3] = service_columns
        coefficients[position : position + block : 3] = 1.0
        coefficients[position + 1 : position + block : 3] = -1.0
        coefficients[position + 2 : position + block : 3] = 1.0
        position += block
        constraint_row += transition_count

    if position != nonzeros or constraint_row != constraint_count:
        raise AssertionError("internal offline-model size mismatch")

    matrix = coo_matrix(
        (coefficients, (row_index, col_index)),
        shape=(constraint_count, layout.variable_count),
    ).tocsr()
    return LinearConstraint(matrix, constraint_lb, constraint_ub)


def offline_solver_options(
    mip_gap: float,
    time_limit: Optional[float],
) -> dict[str, float | bool]:
    options: dict[str, float | bool] = {
        "disp": False,
        "presolve": True,
        "mip_rel_gap": mip_gap,
    }
    if time_limit is not None:
        options["time_limit"] = time_limit
    return options


def extract_offline_schedule(
    solution: np.ndarray,
    layout: OfflineLayout,
) -> Tuple[Service, ...]:
    """Convert selected service variables to a canonical schedule."""

    service_state = solution[: layout.service_variables].reshape(
        layout.time_count,
        layout.location_count,
    )
    services = []
    for time_index, values in enumerate(service_state):
        selected = np.flatnonzero(values >= 0.5)
        if selected.size:
            services.append(
                Service(
                    float(layout.times[time_index]),
                    float(layout.locations[int(selected[-1])]),
                )
            )
    return canonical_schedule(services)


def offline_optimal(
    instance: RequestInstance,
    *,
    time_limit: Optional[float] = None,
    mip_gap: float = 1e-9,
    max_variables: int = 2_000_000,
) -> OfflineSolution:
    """Compute an exact optimal offline schedule with a sparse MILP.

    Bienkowski et al. (2013, Section 5) prove that an optimum can be chosen
    whose services occur at arrival times and end at request locations.  Let
    ``s[t, x]`` indicate whether the service at candidate arrival time ``t``
    reaches location level ``x``.  Monotonicity in ``x`` makes the incremental
    service objective telescope to the longest selected length.  A pending
    variable for every request cohort and later arrival time records whether
    that cohort has survived all services so far.  The resulting exact
    formulation has ``O(TL + mT)`` variables and nonzeros, rather than
    assignment variables for every request-service pair.
    """

    started = time.perf_counter()
    if instance.size == 0:
        evaluation = evaluate_schedule(instance, ())
        return OfflineSolution((), evaluation, 0.0, 0)

    layout = build_offline_layout(instance, max_variables)
    objective = build_offline_objective(instance, layout)
    integrality, bounds = build_offline_bounds(layout)
    constraints = build_offline_constraints(instance, layout)
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options=offline_solver_options(mip_gap, time_limit),
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"offline MILP failed: {result.message}")

    schedule = extract_offline_schedule(result.x, layout)
    evaluation = evaluate_schedule(instance, schedule)
    tolerance = 2e-6 * max(1.0, abs(float(result.fun)))
    if abs(evaluation.total_cost - float(result.fun)) > tolerance:
        raise RuntimeError(
            "offline schedule extraction disagrees with MILP objective: "
            f"{evaluation.total_cost} versus {result.fun}"
        )
    return OfflineSolution(
        schedule,
        evaluation,
        time.perf_counter() - started,
        layout.variable_count,
    )


def normal_spatial_probabilities(
    location_count: int,
    normal_mu: float,
    normal_sigma: float,
) -> np.ndarray:
    """Return rounded, truncated normal probabilities on locations 1,...,N.

    Location ``s`` receives the continuous normal mass in
    [s - 1/2, s + 1/2), conditional on the draw falling in
    [1/2, N + 1/2).  Thus q_s is the difference of two adjacent normal
    CDF values divided by the normal mass inside the finite spatial domain.
    """

    if location_count <= 0:
        raise ValueError("location_count must be positive")
    if not math.isfinite(normal_mu):
        raise ValueError("normal_mu must be finite")
    if not math.isfinite(normal_sigma) or normal_sigma <= 0.0:
        raise ValueError("normal_sigma must be finite and positive")

    edges = np.arange(location_count + 1, dtype=float) + 0.5
    cdf_at_edges = ndtr((edges - normal_mu) / normal_sigma)
    probabilities = np.diff(cdf_at_edges)
    normalizer = float(cdf_at_edges[-1] - cdf_at_edges[0])
    if not math.isfinite(normalizer) or normalizer <= 0.0:
        raise FloatingPointError(
            "truncated-normal normalization produced zero mass"
        )
    probabilities /= normalizer
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0.0)
        or not math.isclose(
            float(probabilities.sum()),
            1.0,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise FloatingPointError(
            "truncated-normal spatial probabilities are invalid"
        )
    return probabilities


def spatial_probabilities(
    spatial_distribution: str,
    location_count: int,
    normal_mu: float,
    normal_sigma: float,
) -> np.ndarray:
    """Return the requested spatial PMF on locations 1,...,N."""

    if spatial_distribution == UNIFORM_SPATIAL:
        return np.full(location_count, 1.0 / location_count, dtype=float)
    if spatial_distribution == NORMAL_SPATIAL:
        return normal_spatial_probabilities(
            location_count,
            normal_mu,
            normal_sigma,
        )
    raise ValueError(
        f"unsupported spatial distribution: {spatial_distribution}"
    )


def draw_counts(
    distribution: str,
    shape: Tuple[int, int],
    random: np.random.Generator,
    spatial_distribution: str,
    args: argparse.Namespace,
) -> np.ndarray:
    """Draw independent counts with location-dependent mean q_s.

    The vector q is either uniform or a rounded, truncated normal PMF.
    In both cases sum_s q_s=1, so the expected total number of requests at
    every time is one.
    """

    if shape[1] != args.locations:
        raise ValueError("shape and location_count disagree")
    probabilities = spatial_probabilities(
        spatial_distribution,
        args.locations,
        args.normal_mu,
        args.normal_sigma,
    )
    cell_means = np.broadcast_to(probabilities[np.newaxis, :], shape)
    if distribution == "poisson":
        return random.poisson(cell_means).astype(np.int64)
    if distribution == "iterated_poisson":
        values: np.ndarray = cell_means.copy()
        for _ in range(args.iterated_poisson_steps):
            values = random.poisson(values)
        return values.astype(np.int64)
    if distribution == "lomax":
        # A Lomax variate is continuous while a request count is integral.
        # NumPy's Pareto draw has mean 1/(shape-1), so this scaling gives
        # E[value(t,s)] = q_s.  Unbiased rounding preserves that mean.
        scales = (args.lomax_shape - 1.0) * cell_means
        values = random.pareto(args.lomax_shape, size=shape) * scales
        floors = np.floor(values).astype(np.int64)
        fractions = values - floors
        return floors + (random.random(shape) < fractions)
    raise ValueError(f"unsupported distribution: {distribution}")


def sum_uniform_delay_rates(
    counts: np.ndarray, random: np.random.Generator
) -> np.ndarray:
    """Sample the sum of ``count`` independent Unif[0,1] delay rates per cell."""

    weights = np.zeros(counts.shape, dtype=float)
    for flat_index in np.flatnonzero(counts):
        count = int(counts.flat[flat_index])
        total = 0.0
        remaining = count
        while remaining:
            block = min(remaining, 1_000_000)
            total += float(random.random(block).sum())
            remaining -= block
        weights.flat[flat_index] = max(total, np.finfo(float).eps)
    return weights


def generate_synthetic(
    spatial_distribution: str,
    distribution: str,
    trial: int,
    args: argparse.Namespace,
) -> GridData:
    random = synthetic_rng(
        args,
        spatial_distribution,
        distribution,
        trial,
        "instance",
    )
    shape = (args.time_steps, args.locations)
    counts = draw_counts(
        distribution,
        shape,
        random,
        spatial_distribution,
        args,
    )
    weights = sum_uniform_delay_rates(counts, random)
    return GridData(
        distribution,
        spatial_distribution,
        np.arange(args.time_steps, dtype=float),
        np.arange(1, args.locations + 1, dtype=float),
        weights,
        counts,
    )


def perturb_synthetic(
    original: GridData,
    replacement_rate: float,
    spatial_distribution: str,
    distribution: str,
    trial: int,
    args: argparse.Namespace,
) -> GridData:
    if replacement_rate <= EPS:
        return original
    random = synthetic_rng(
        args,
        spatial_distribution,
        distribution,
        trial,
        replacement_rate,
        "noise",
    )
    shape = original.weights.shape
    dropped = random.random(shape) < replacement_rate
    inserted = random.random(shape) < replacement_rate
    insertion_counts = draw_counts(
        distribution,
        shape,
        random,
        spatial_distribution,
        args,
    )
    insertion_weights = sum_uniform_delay_rates(insertion_counts, random)
    original_counts = np.asarray(original.counts, dtype=np.int64)
    counts = np.where(dropped, 0, original_counts) + np.where(
        inserted, insertion_counts, 0
    )
    weights = np.where(dropped, 0.0, original.weights) + np.where(
        inserted, insertion_weights, 0.0
    )
    return GridData(
        original.name,
        original.source,
        original.times,
        original.locations,
        weights,
        counts,
    )


def coverage_times(
    instance: RequestInstance, services: Sequence[Service]
) -> np.ndarray:
    coverage = np.full(instance.size, np.inf, dtype=float)
    for service in canonical_schedule(services):
        covered = (
            ~np.isfinite(coverage)
            & (instance.arrivals <= service.time + EPS)
            & (instance.locations <= service.length + EPS)
        )
        coverage[covered] = service.time
    return coverage


def repair_advice(
    original: RequestInstance, predicted_services: Sequence[Service]
) -> Tuple[Tuple[Service, ...], np.ndarray]:
    """Make prediction advice feasible using the paper's final-arrival repair."""

    services = list(canonical_schedule(predicted_services))
    if original.size == 0:
        return tuple(services), np.array([], dtype=float)
    coverage = coverage_times(original, services)
    uncovered = ~np.isfinite(coverage)
    if np.any(uncovered):
        services.append(
            Service(
                float(original.arrivals.max()),
                float(original.locations[uncovered].max()),
            )
        )
    schedule = canonical_schedule(services)
    coverage = coverage_times(original, schedule)
    if np.any(~np.isfinite(coverage)):
        raise AssertionError("advice repair did not produce feasible advice")
    return schedule, coverage


def geometric_levels(
    locations: np.ndarray, base: float, offset: float
) -> np.ndarray:
    exponents = np.ceil(np.log(locations) / math.log(base) - offset - 1e-12)
    rounded = np.power(base, exponents + offset)
    rounded = np.maximum(rounded, locations * (1.0 - 1e-12))
    return np.unique(rounded)


def balance_grid(
    locations: np.ndarray,
    randomized: bool,
    random_offset: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return service levels and their tightness thresholds."""

    if randomized:
        levels = geometric_levels(locations, math.e, random_offset)
        return levels, levels / math.e
    levels = geometric_levels(locations, 2.0, 0.0)
    return levels, levels / 4.0


def prefix_potential_and_rate(
    instance: RequestInstance,
    pending: np.ndarray,
    advice_coverage: np.ndarray,
    buckets: np.ndarray,
    level_count: int,
    lam: float,
    now: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute urgency and its right derivative for every grid prefix."""

    indices = np.flatnonzero(pending)
    if indices.size == 0:
        zeros = np.zeros(level_count, dtype=float)
        return zeros, zeros.copy()

    arrivals = instance.arrivals[indices]
    coverage = advice_coverage[indices]
    weights = instance.weights[indices]
    # At now == coverage, urgency is continuous but the right derivative has
    # already switched from lambda*w to w/lambda.
    before_coverage = now < coverage
    pre_duration = np.maximum(np.minimum(now, coverage) - arrivals, 0.0)
    post_duration = np.maximum(now - coverage, 0.0)
    urgency = (
        lam * weights * pre_duration
        + weights * post_duration / lam
    )
    rates = np.where(before_coverage, lam * weights, weights / lam)
    potential_by_bucket = np.bincount(
        buckets[indices],
        weights=urgency,
        minlength=level_count,
    )
    rate_by_bucket = np.bincount(
        buckets[indices],
        weights=rates,
        minlength=level_count,
    )
    return np.cumsum(potential_by_bucket), np.cumsum(rate_by_bucket)


def serve_tight_prefixes(
    instance: RequestInstance,
    advice_coverage: np.ndarray,
    buckets: np.ndarray,
    levels: np.ndarray,
    thresholds: np.ndarray,
    lam: float,
    current_time: float,
    pending: np.ndarray,
    completion: np.ndarray,
    services: List[Service],
) -> None:
    """Serve every prefix made tight by the current event."""

    while True:
        potential, _ = prefix_potential_and_rate(
            instance,
            pending,
            advice_coverage,
            buckets,
            len(levels),
            lam,
            current_time,
        )
        tolerance = 1e-9 * np.maximum(1.0, thresholds)
        tight = np.flatnonzero(potential >= thresholds - tolerance)
        if tight.size == 0:
            return
        length = float(levels[int(tight[-1])])
        served = pending & (instance.locations <= length + EPS)
        if not np.any(served):
            raise RuntimeError("tight prefix contained no pending request")
        completion[served] = current_time
        pending[served] = False
        services.append(Service(current_time, length))


def next_balance_event_time(
    instance: RequestInstance,
    advice_coverage: np.ndarray,
    buckets: np.ndarray,
    levels: np.ndarray,
    thresholds: np.ndarray,
    lam: float,
    current_time: float,
    pending: np.ndarray,
    exogenous: np.ndarray,
    exogenous_index: int,
) -> float:
    """Return the next tightness or exogenous event time."""

    potential, rates = prefix_potential_and_rate(
        instance,
        pending,
        advice_coverage,
        buckets,
        len(levels),
        lam,
        current_time,
    )
    trigger_times = np.full(len(levels), np.inf, dtype=float)
    growing = rates > EPS
    trigger_times[growing] = current_time + np.maximum(
        thresholds[growing] - potential[growing],
        0.0,
    ) / rates[growing]
    next_trigger = float(trigger_times.min())
    next_exogenous = (
        float(exogenous[exogenous_index])
        if exogenous_index < len(exogenous)
        else math.inf
    )
    next_time = min(next_trigger, next_exogenous)
    if not math.isfinite(next_time):
        raise RuntimeError("pending requests have no future trigger event")
    if next_time <= current_time + EPS:
        return current_time + 1e-9
    return next_time


def simulate_balance_family(
    instance: RequestInstance,
    *,
    lam: float,
    advice_coverage: np.ndarray,
    randomized_grid: bool,
    random_offset: float = 0.0,
) -> Tuple[Tuple[Service, ...], ScheduleEvaluation]:
    """Continuous-time event simulation of LA-B, RB, or LA-RB."""

    if instance.size == 0:
        evaluation = evaluate_schedule(instance, ())
        return (), evaluation
    if not (0 < lam <= 1):
        raise ValueError("lambda must lie in (0,1]")
    if advice_coverage.shape != (instance.size,):
        raise ValueError("advice coverage vector has the wrong size")
    if lam < 1.0 - EPS and np.any(~np.isfinite(advice_coverage)):
        raise ValueError("learning-augmented algorithms require feasible advice")

    levels, thresholds = balance_grid(
        instance.locations,
        randomized_grid,
        random_offset,
    )
    buckets = np.searchsorted(levels, instance.locations * (1.0 - 1e-12))
    pending = np.zeros(instance.size, dtype=bool)
    completion = np.full(instance.size, np.inf, dtype=float)
    exogenous = np.unique(
        np.r_[
            instance.arrivals,
            advice_coverage[np.isfinite(advice_coverage)],
        ]
    )
    exogenous_index = 0
    current_time = float(exogenous[0])
    services: List[Service] = []
    loop_limit = 20 * (instance.size + len(exogenous) + len(levels) + 1)
    loop_count = 0

    while np.any(~np.isfinite(completion)):
        loop_count += 1
        if loop_count > loop_limit:
            raise RuntimeError("online event simulation exceeded its safety limit")

        newly_arrived = (
            ~np.isfinite(completion)
            & ~pending
            & (instance.arrivals <= current_time + EPS)
        )
        pending[newly_arrived] = True
        while (
            exogenous_index < len(exogenous)
            and exogenous[exogenous_index] <= current_time + EPS
        ):
            exogenous_index += 1

        serve_tight_prefixes(
            instance,
            advice_coverage,
            buckets,
            levels,
            thresholds,
            lam,
            current_time,
            pending,
            completion,
            services,
        )

        if np.all(np.isfinite(completion)):
            break

        current_time = next_balance_event_time(
            instance,
            advice_coverage,
            buckets,
            levels,
            thresholds,
            lam,
            current_time,
            pending,
            exogenous,
            exogenous_index,
        )

    schedule = canonical_schedule(services)
    evaluation = evaluate_schedule(instance, schedule)
    if not np.allclose(
        evaluation.completion_times, completion, rtol=1e-8, atol=1e-8
    ):
        raise AssertionError("online completion-time accounting mismatch")
    return schedule, evaluation


def result_row(
    *,
    context: ExperimentContext,
    algorithm: str,
    lam: Optional[float],
    evaluation: ScheduleEvaluation,
    optimum: OfflineSolution,
    advice_cost: float,
) -> dict:
    if optimum.evaluation.total_cost <= EPS:
        ratio = 1.0 if evaluation.total_cost <= EPS else math.inf
    else:
        ratio = evaluation.total_cost / optimum.evaluation.total_cost
    return {
        "source": context.source,
        "dataset": context.dataset,
        "trial": context.trial,
        "replacement_rate": context.replacement_rate,
        "algorithm": algorithm,
        "lambda": np.nan if lam is None else lam,
        "cost": evaluation.total_cost,
        "service_cost": evaluation.service_cost,
        "delay_cost": evaluation.delay_cost,
        "opt_cost": optimum.evaluation.total_cost,
        "advice_cost": advice_cost,
        "competitive_ratio": ratio,
        "offline_seconds": optimum.solve_seconds,
        "offline_variables": optimum.variables,
    }


def solve_offline(
    instance: RequestInstance, args: argparse.Namespace
) -> OfflineSolution:
    return offline_optimal(
        instance,
        time_limit=args.milp_time_limit,
        mip_gap=args.milp_gap,
        max_variables=args.offline_max_variables,
    )


def evaluate_balance_variant(
    original: RequestInstance,
    advice_coverage: np.ndarray,
    *,
    lam: float,
    randomized: bool,
    context: ExperimentContext,
    args: argparse.Namespace,
) -> Tuple[str, ScheduleEvaluation]:
    """Run one LA-B or LA-RB variant and return its display name and cost."""

    family = "LA-RB" if randomized else "LA-B"
    offset = 0.0
    if randomized:
        # Hold the random grid fixed across replacement rates.  This common
        # random-number design isolates advice noise and keeps lambda=1
        # invariant to the replacement rate.
        offset = float(
            rng_for(
                args.seed,
                context.source,
                context.dataset,
                context.trial,
                "la-rb",
                lam,
            ).random()
        )
    _, evaluation = simulate_balance_family(
        original,
        lam=lam,
        advice_coverage=advice_coverage,
        randomized_grid=randomized,
        random_offset=offset,
    )
    return f"{family}(lambda={lam:g})", evaluation


def evaluate_algorithms(
    original: RequestInstance,
    optimum: OfflineSolution,
    predicted: OfflineSolution,
    *,
    context: ExperimentContext,
    args: argparse.Namespace,
) -> List[dict]:
    advice, alpha = repair_advice(original, predicted.services)
    blind = evaluate_schedule(original, advice)
    rows = [
        result_row(
            context=context,
            algorithm="Blind-Following",
            lam=None,
            evaluation=blind,
            optimum=optimum,
            advice_cost=blind.total_cost,
        )
    ]

    for lam in args.lambdas:
        for randomized in (False, True):
            algorithm, evaluation = evaluate_balance_variant(
                original,
                alpha,
                lam=lam,
                randomized=randomized,
                context=context,
                args=args,
            )
            rows.append(
                result_row(
                    context=context,
                    algorithm=algorithm,
                    lam=lam,
                    evaluation=evaluation,
                    optimum=optimum,
                    advice_cost=blind.total_cost,
                )
            )
    expected = 1 + 2 * len(args.lambdas)
    if len(rows) != expected:
        raise AssertionError(
            f"expected {expected} algorithms, generated {len(rows)}"
        )
    return rows


def write_checkpoint(rows: Sequence[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "raw_results.csv"
    temporary = output / "raw_results.csv.tmp"
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(destination)


def prediction_for_rate(
    original_grid: GridData,
    optimum: OfflineSolution,
    replacement_rate: float,
    spatial_distribution: str,
    dataset: str,
    trial: int,
    args: argparse.Namespace,
) -> OfflineSolution:
    """Return exact advice for one replacement rate."""

    if replacement_rate <= EPS:
        return optimum
    noisy_grid = perturb_synthetic(
        original_grid,
        replacement_rate,
        spatial_distribution,
        dataset,
        trial,
        args,
    )
    return solve_offline(noisy_grid.to_instance(), args)


def run_synthetic_trial(
    args: argparse.Namespace,
    rows: List[dict],
    output: Path,
    *,
    spatial_distribution: str,
    dataset: str,
    trial: int,
) -> None:
    """Run all replacement rates for one generated instance."""

    original_grid = generate_synthetic(
        spatial_distribution,
        dataset,
        trial,
        args,
    )
    original = original_grid.to_instance()
    optimum = solve_offline(original, args)
    print(
        f"  trial {trial + 1} "
        f"(chunk {trial - args.trial_start + 1}/{args.synthetic_trials}): "
        f"groups={original.size}, "
        f"opt={optimum.evaluation.total_cost:.6g}, "
        f"offline={optimum.solve_seconds:.2f}s",
        flush=True,
    )
    for replacement_rate in args.replacement_rates:
        predicted = prediction_for_rate(
            original_grid,
            optimum,
            replacement_rate,
            spatial_distribution,
            dataset,
            trial,
            args,
        )
        context = ExperimentContext(
            source=spatial_distribution,
            dataset=dataset,
            trial=trial,
            replacement_rate=replacement_rate,
        )
        rows.extend(
            evaluate_algorithms(
                original,
                optimum,
                predicted,
                context=context,
                args=args,
            )
        )
        write_checkpoint(rows, output)


def run_synthetic(
    args: argparse.Namespace, rows: List[dict], output: Path
) -> None:
    trial_stop = args.trial_start + args.synthetic_trials
    for spatial_distribution in args.spatial_distributions:
        for dataset in args.distributions:
            print(
                f"\n[{spatial_distribution}:{dataset}] "
                f"trials={args.synthetic_trials}",
                flush=True,
            )
            for trial in range(args.trial_start, trial_stop):
                run_synthetic_trial(
                    args,
                    rows,
                    output,
                    spatial_distribution=spatial_distribution,
                    dataset=dataset,
                    trial=trial,
                )


def summarize(raw: pd.DataFrame, error: str) -> pd.DataFrame:
    keys = [
        "source",
        "dataset",
        "replacement_rate",
        "algorithm",
        "lambda",
    ]
    summary = (
        raw.groupby(keys, dropna=False)["competitive_ratio"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary = summary.rename(columns={"mean": "aecr"})
    if error == "se":
        summary["err"] = summary["std"] / np.sqrt(summary["count"])
    else:
        summary["err"] = summary["std"]
    summary["err"] = summary["err"].fillna(0.0)
    return summary


def algorithm_lambda(algorithm: str) -> float:
    marker = "lambda="
    if marker not in algorithm:
        return math.inf
    return float(algorithm.split(marker, 1)[1].rstrip(")"))


def ordered_algorithms(data: pd.DataFrame) -> List[str]:
    present = set(map(str, data["algorithm"].dropna().unique()))
    ordered: List[str] = []
    if "Blind-Following" in present:
        ordered.append("Blind-Following")
    ordered.extend(
        sorted(
            (value for value in present if value.startswith("LA-B(")),
            key=algorithm_lambda,
        )
    )
    ordered.extend(
        sorted(
            (value for value in present if value.startswith("LA-RB(")),
            key=algorithm_lambda,
        )
    )
    ordered.extend(sorted(present.difference(ordered)))
    return ordered


FIXED_LAMBDA_COLORS = {
    0.2: "tab:green",
    0.4: "tab:red",
    0.6: "tab:brown",
    0.8: "tab:purple",
    1.0: "tab:blue",
}
FALLBACK_COLORS = [
    "tab:brown",
    "tab:pink",
    "tab:olive",
    "tab:cyan",
    "tab:gray",
]

ACCESSIBLE_LINE_COLORS = {
    "tab:orange": "#643205",
    "tab:red": "#7d1617",
    "tab:brown": "#59362f",
    "tab:purple": "#4d3562",
    "tab:blue": "#114265",
}
LAMBDA_DASH_SCALES = {0.4: 0.65, 0.6: 0.90, 0.8: 1.20, 1.0: 1.60}


def band_color(algorithm: str, lam: Optional[float]) -> str:
    """Keep the original color palette for the uncertainty fills."""
    if algorithm == "Blind-Following":
        return "tab:orange"
    if lam is None:
        return "tab:gray"
    normalized = round(float(lam), 12)
    if normalized in FIXED_LAMBDA_COLORS:
        return FIXED_LAMBDA_COLORS[normalized]
    # Color encodes lambda only; line style distinguishes LA-B from LA-RB.
    key = f"lambda|{normalized}".encode("utf-8")
    index = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]


def curve_color(algorithm: str, lam: Optional[float]) -> str:
    """Use a darker shade of the original hue for readable foreground lines."""
    color = band_color(algorithm, lam)
    return ACCESSIBLE_LINE_COLORS.get(color, color)


def algorithm_line_style(
    algorithm: str,
) -> Union[str, Tuple[int, Tuple[float, ...]]]:
    """Retain each line family and encode lambda in its dash spacing."""
    spacing = LAMBDA_DASH_SCALES.get(round(algorithm_lambda(algorithm), 12), 1.0)
    if algorithm.startswith("LA-B("):
        return (0, tuple(spacing * value for value in (6.0, 2.0, 1.0, 2.0)))
    if algorithm.startswith("LA-RB("):
        return (0, (1.0, 3.0 * spacing))
    if algorithm == "Blind-Following":
        return "--"
    return "-"


def plot_algorithm_curve(
    axis: Axes,
    data: pd.DataFrame,
    algorithm: str,
) -> None:
    """Plot one algorithm and its uncertainty band on a panel."""

    subset = data[data["algorithm"] == algorithm].sort_values(
        "replacement_rate"
    )
    if subset.empty:
        return
    lam = (
        float(subset["lambda"].dropna().iloc[0])
        if subset["lambda"].notna().any()
        else None
    )
    x = subset["replacement_rate"].to_numpy(float)
    y = subset["aecr"].to_numpy(float)
    error = subset["err"].to_numpy(float)
    line, = axis.plot(
        x,
        y,
        linestyle=algorithm_line_style(algorithm),
        color=curve_color(algorithm, lam),
        linewidth=1.9,
        label=algorithm,
    )
    axis.fill_between(
        x,
        np.maximum(0.0, y - error),
        y + error,
        color=band_color(algorithm, lam),
        alpha=0.08,
        linewidth=0,
    )


def format_panel(
    axis: Axes,
    title: str,
    y_limits: Tuple[float, float],
) -> None:
    """Apply shared typography and axes formatting."""

    axis.set_title(title, fontsize=31, fontweight="normal")
    axis.set_xticks(DEFAULT_REPLACEMENT_TICKS)
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(y_limits[0]-0.1,y_limits[1]+0.1)
    axis.set_yticks(np.arange(y_limits[0], y_limits[1] + EPS, 0.5))
    axis.tick_params(axis="both", which="major", labelsize=28, width=1.8, length=6)
    axis.tick_params(axis="both", which="minor", labelsize=28, width=1.6, length=4)
    axis.grid(True, alpha=0.25)


def plot_panel(
    axis: Axes,
    data: pd.DataFrame,
    title: str,
    algorithms: Sequence[str],
    y_limits: Tuple[float, float],
) -> None:
    for algorithm in algorithms:
        plot_algorithm_curve(axis, data, algorithm)
    format_panel(axis, title, y_limits)


DATASET_TITLES = {
    "poisson": "Poisson",
    "lomax": "Lomax",
    "iterated_poisson": "Iterated Poisson",
}
SPATIAL_TITLES = {
    "uniform": "Uniform",
    "discrete_normal": "Normal",
}


def save_figure(figure: plt.Figure, output: Path, stem: str) -> None:
    """Preserve the original style and check label size at manuscript width."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    visible = [text for text in figure.findobj(match=Text)
               if text.get_visible() and text.get_text().strip()]
    padding = float(matplotlib.rcParams["savefig.pad_inches"])
    export_width_inches = figure.get_tightbbox(renderer).width + 2 * padding
    minimum_at_paper_width = min(text.get_fontsize() for text in visible) * 7.0 / export_width_inches
    if minimum_at_paper_width < 9.0:
        raise ValueError(f"Main figure labels would be only {minimum_at_paper_width:.2f} pt at manuscript width")
    figure.savefig(output / f"{stem}.png", dpi=500, bbox_inches="tight")
    outlined_text = []
    for text in figure.findobj(match=Text):
        if not text.get_usetex() and not text.get_path_effects():
            outlined_text.append(text)
            text.set_path_effects([path_effects.Normal()])
    try:
        figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    finally:
        for text in outlined_text:
            text.set_path_effects([])
    with matplotlib.rc_context({"svg.fonttype": "path"}):
        figure.savefig(output / f"{stem}.svg", bbox_inches="tight")


def ordered_values(
    data: pd.DataFrame,
    column: str,
    preferred: Sequence[str],
) -> List[str]:
    """Put present values in preferred order, followed by unknown values."""

    present = set(map(str, data[column].dropna().unique()))
    ordered = [value for value in preferred if value in present]
    ordered.extend(sorted(present.difference(ordered)))
    return ordered


def legend_line_sample(algorithm: str) -> DrawingArea:
    """Create the native Matplotlib line sample for one legend entry."""

    sample = DrawingArea(36, 18, 0, 0)
    lam = None if algorithm == "Blind-Following" else algorithm_lambda(algorithm)
    sample.add_artist(
        Line2D(
            [0, 36],
            [9, 9],
            color=curve_color(algorithm, lam),
            linestyle=algorithm_line_style(algorithm),
            linewidth=1.9,
        )
    )
    return sample


def legend_label(algorithm: str) -> OffsetBox:
    """Keep lambda expressions in the same sans-serif family as the labels."""

    text_properties = {"fontsize": 28, "fontweight": "normal"}
    if algorithm == "Blind-Following":
        return TextArea(algorithm, textprops=text_properties)
    if algorithm.startswith("LA-B("):
        family = "LA-B"
    elif algorithm.startswith("LA-RB("):
        family = "LA-RB"
    else:
        return TextArea(algorithm, textprops=text_properties)

    lam = algorithm_lambda(algorithm)
    return HPacker(
        children=[
            TextArea(f"{family} (", textprops=text_properties),
            TextArea(
                rf"$\lambda={lam:.1f}$",
                textprops={"fontsize": 28},
            ),
            TextArea(")", textprops=text_properties),
        ],
        align="baseline",
        pad=0,
        sep=0,
    )


def legend_entry(algorithm: str) -> HPacker:
    return HPacker(
        children=[legend_line_sample(algorithm), legend_label(algorithm)],
        align="center",
        pad=0,
        sep=8,
    )


def add_shared_legend(
    figure: plt.Figure,
    algorithms: Sequence[str],
) -> None:
    columns = min(5, max(1, math.ceil(len(algorithms) / 2)))
    rows = math.ceil(len(algorithms) / columns)
    column_boxes = [
        VPacker(
            children=[
                legend_entry(algorithms[row * columns + column])
                for row in range(rows)
                if row * columns + column < len(algorithms)
            ],
            align="left",
            pad=0,
            sep=5,
        )
        for column in range(columns)
    ]
    legend_content = HPacker(
        children=column_boxes,
        align="top",
        pad=0,
        sep=24,
    )
    legend = AnchoredOffsetbox(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        bbox_transform=figure.transFigure,
        child=legend_content,
        frameon=True,
        pad=0.5,
        borderpad=0,
    )
    legend.patch.set_linewidth(1.6)
    legend.patch.set_edgecolor("0.8")
    legend.patch.set_facecolor("white")
    legend.patch.set_alpha(0.8)
    legend.patch.set_boxstyle("round,pad=0.3,rounding_size=0.2")
    figure.add_artist(legend)


def add_shared_xlabel(figure: plt.Figure) -> None:
    """Center the label and variable with matching sans-serif typography."""

    label = TextArea(
        "Replacement rate",
        textprops={"fontsize": 32, "fontweight": "normal"},
    )
    variable = TextArea(
        r"$p$",
        textprops={"fontsize": 32},
    )
    packed_label = HPacker(
        children=[label, variable],
        align="baseline",
        pad=0,
        sep=4,
    )
    anchored_label = AnchoredOffsetbox(
        loc="lower center",
        child=packed_label,
        bbox_to_anchor=(0.5, 0.0),
        bbox_transform=figure.transFigure,
        frameon=False,
        pad=0,
        borderpad=0,
    )
    figure.add_artist(anchored_label)


def make_plots(summary: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    data = summary[
        summary["source"].isin(DEFAULT_SPATIAL_DISTRIBUTIONS)
    ]
    if data.empty:
        return
    spatial_distributions = ordered_values(
        data,
        "source",
        DEFAULT_SPATIAL_DISTRIBUTIONS,
    )
    datasets = ordered_values(data, "dataset", DEFAULT_DISTRIBUTIONS)
    figure, axes = plt.subplots(
        len(spatial_distributions),
        len(datasets),
        figsize=(7.3 * len(datasets), 5.6 * len(spatial_distributions)),
        sharex=True,
        # Keep the original programs' independent vertical scaling.  This
        # prevents a high-variance panel from compressing the other curves.
        sharey=False,
        squeeze=False,
    )
    algorithms = ordered_algorithms(data)
    for row, spatial_distribution in enumerate(spatial_distributions):
        for column, dataset in enumerate(datasets):
            axis = axes[row][column]
            title = (
                f"{DATASET_TITLES.get(dataset, dataset)}-"
                f"{SPATIAL_TITLES.get(spatial_distribution, spatial_distribution)}"
            )
            plot_panel(
                axis,
                data[
                    (data["source"] == spatial_distribution)
                    & (data["dataset"] == dataset)
                ],
                title,
                algorithms,
                (1.0, 3.5) if dataset == "iterated_poisson" else (1.0, 2),
            )

    add_shared_legend(figure, algorithms)
    add_shared_xlabel(figure)
    figure.supylabel(
        "AECR (Mean of 100 trials " + r"$\mathrm{\pm}$" + " 1 s.d.)",
        fontsize=29,
        fontweight="normal",
        # usetex=True,
        x=0.045,
    )
    figure.tight_layout(rect=[0.04, 0.04, 0.98, 0.92])
    save_figure(figure, output, "aecr")
    plt.close(figure)


def apply_quick_profile(args: argparse.Namespace) -> None:
    args.time_steps = 16
    args.locations = 12
    args.normal_mu = (args.locations + 1.0) / 2.0
    args.normal_sigma = (args.locations - 1.0) / 6.0
    args.synthetic_trials = 1
    args.replacement_rates = [0.0, 0.5, 1.0]
    args.offline_max_variables = max(args.offline_max_variables, 250_000)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--time-steps", type=int, default=DEFAULT_TIME_STEPS)
    parser.add_argument("--locations", type=int, default=DEFAULT_LOCATIONS)
    parser.add_argument("--synthetic-trials", type=int, default=100)
    parser.add_argument(
        "--trial-start",
        type=int,
        default=0,
        help="first zero-based trial id; useful for parallel reproducible chunks",
    )
    parser.add_argument(
        "--distributions",
        type=csv_strings,
        default=list(DEFAULT_DISTRIBUTIONS),
        help="comma-separated synthetic distributions",
    )
    parser.add_argument(
        "--spatial-distributions",
        type=csv_strings,
        default=list(DEFAULT_SPATIAL_DISTRIBUTIONS),
        help="comma-separated spatial distributions",
    )
    parser.add_argument(
        "--replacement-rates",
        type=csv_floats,
        default=list(DEFAULT_REPLACEMENT_RATES),
    )
    parser.add_argument(
        "--lambdas",
        type=csv_floats,
        default=list(DEFAULT_LAMBDAS),
    )
    parser.add_argument("--iterated-poisson-steps", type=int, default=10)
    parser.add_argument("--lomax-shape", type=float, default=2.0)
    parser.add_argument(
        "--normal-mu",
        type=float,
        default=None,
        help="normal center; defaults to (locations + 1) / 2",
    )
    parser.add_argument(
        "--normal-sigma",
        type=float,
        default=None,
        help="normal standard deviation; defaults to (locations - 1) / 6",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        default="results",
    )
    parser.add_argument("--error", choices=("sd", "se"), default="sd")
    parser.add_argument("--milp-time-limit", type=float, default=None)
    parser.add_argument("--milp-gap", type=float, default=1e-9)
    parser.add_argument("--offline-max-variables", type=int, default=2_000_000)
    parser.add_argument("--plot-only", action="store_true",default=False)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="small end-to-end smoke profile; paper settings are the defaults",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if args.quick:
        apply_quick_profile(args)
    else:
        if args.normal_mu is None:
            args.normal_mu = (args.locations + 1.0) / 2.0
        if args.normal_sigma is None:
            args.normal_sigma = (args.locations - 1.0) / 6.0
    return args


def write_spatial_pmfs(args: argparse.Namespace, output: Path) -> None:
    """Save both spatial laws used by the current run."""

    spatial_rows = []
    for spatial_distribution in args.spatial_distributions:
        probabilities = spatial_probabilities(
            spatial_distribution,
            args.locations,
            args.normal_mu,
            args.normal_sigma,
        )
        spatial_rows.extend(
            {
                "spatial_distribution": spatial_distribution,
                "location": location,
                "probability": probability,
                "normal_mu": args.normal_mu,
                "normal_sigma": args.normal_sigma,
            }
            for location, probability in zip(
                np.arange(1, args.locations + 1),
                probabilities,
            )
        )
    pd.DataFrame(spatial_rows).to_csv(
        output / "spatial_pmfs.csv",
        index=False,
    )


def load_or_run_results(
    args: argparse.Namespace,
    output: Path,
) -> Tuple[pd.DataFrame, Path]:
    """Load existing results for plotting or execute all experiments."""

    raw_path = output / "raw_results.csv"
    if args.plot_only:
        if not raw_path.exists():
            raise FileNotFoundError(f"raw result file not found: {raw_path}")
        return pd.read_csv(raw_path), raw_path

    rows: List[dict] = []
    run_synthetic(args, rows, output)
    write_checkpoint(rows, output)
    return pd.DataFrame(rows), raw_path


def write_config(args: argparse.Namespace, output: Path) -> None:
    config = {
        key: value
        for key, value in vars(args).items()
        if isinstance(value, (str, int, float, bool, list, type(None)))
    }
    with (output / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_summary(
    raw: pd.DataFrame,
    error: str,
    output: Path,
) -> Path:
    summary = summarize(raw, error)
    summary_path = output / "summary_results.csv"
    summary.to_csv(summary_path, index=False)
    make_plots(summary, output)
    return summary_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    write_spatial_pmfs(args, output)
    raw, raw_path = load_or_run_results(args, output)
    summary_path = write_summary(raw, args.error, output)
    if not args.plot_only:
        write_config(args, output)

    print(f"\nDone in {time.perf_counter() - started:.2f}s", flush=True)
    print(f"Raw results:     {raw_path}", flush=True)
    print(f"Summary results: {summary_path}", flush=True)
    print(f"Figures:         {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

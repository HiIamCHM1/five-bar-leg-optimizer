"""Lockable link optimization with three goals and dual verdicts."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from inspect import signature

import numpy as np
from scipy.optimize import differential_evolution

from .evaluator import check_fabrication_tolerance, evaluate_paths, verify_paths
from .types import GOALS, EvalConfig, MechanismParams, MultiPathReport, OptimizationResult, TaskPath


@dataclass(slots=True)
class _Tracker:
    count: int = 0
    best_params: MechanismParams | None = None
    best_report: MultiPathReport | None = None

    def observe(self, params: MechanismParams, report: MultiPathReport) -> None:
        self.count += 1
        if self.best_report is None or report.objective < self.best_report.objective:
            self.best_params = params
            self.best_report = report


def optimize_design(
    paths: Sequence[TaskPath],
    config: EvalConfig,
    initial: MechanismParams,
    *,
    lock_a: bool = False,
    lock_b: bool = False,
    goal: str = "balanced",
    seeds: Sequence[int] = (0,),
    max_iterations: int = 30,
    population_size: int = 8,
    check_tolerance: bool = True,
    tolerance_delta_mm: float | None = None,
) -> OptimizationResult:
    """Optimize only unlocked links. Two locks bypass differential evolution."""
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {GOALS}")
    if not tuple(paths):
        raise ValueError("at least one active path is required")
    if lock_a and not config.a_bounds[0] <= initial.a <= config.a_bounds[1]:
        raise ValueError("locked a lies outside a_bounds")
    if lock_b and not config.b_bounds[0] <= initial.b <= config.b_bounds[1]:
        raise ValueError("locked b lies outside b_bounds")
    if max_iterations < 0 or population_size < 1:
        raise ValueError("invalid differential-evolution budget")
    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values:
        raise ValueError("at least one seed is required")
    tracker = _Tracker()
    start = time.perf_counter()

    def score(a: float, b: float) -> float:
        params = initial.with_links(float(a), float(b))
        report = evaluate_paths(params, paths, config, goal)
        tracker.observe(params, report)
        return report.objective

    if lock_a and lock_b:
        score(initial.a, initial.b)
    else:
        variable_names = tuple(name for name, locked in (("a", lock_a), ("b", lock_b)) if not locked)
        bounds = [getattr(config, f"{name}_bounds") for name in variable_names]

        def objective(vector: np.ndarray) -> float:
            values = dict(zip(variable_names, np.asarray(vector, dtype=float).reshape(-1)))
            return score(values.get("a", initial.a), values.get("b", initial.b))

        seed_parameter = "seed" if "seed" in signature(differential_evolution).parameters else "rng"
        for seed in seed_values:
            differential_evolution(
                objective,
                bounds,
                maxiter=int(max_iterations),
                popsize=int(population_size),
                polish=False,
                tol=1e-7,
                **{seed_parameter: seed},
            )
    if tracker.best_params is None or tracker.best_report is None:
        raise RuntimeError("optimization evaluated no candidate")
    params = tracker.best_params
    report = tracker.best_report
    verified = verify_paths(params, paths, config, goal)
    runtime = time.perf_counter() - start
    found = bool(report.feasible)
    dense = bool(verified.feasible)
    tolerance = (
        check_fabrication_tolerance(params, paths, config, delta_mm=tolerance_delta_mm)
        if check_tolerance
        else None
    )
    return OptimizationResult(
        goal,
        found and dense,
        found,
        dense,
        params,
        report.objective,
        report,
        verified,
        tracker.count,
        runtime,
        bool(lock_a),
        bool(lock_b),
        tolerance,
    )


def optimize_three_goals(
    paths: Sequence[TaskPath],
    config: EvalConfig,
    initial: MechanismParams,
    **kwargs: object,
) -> dict[str, OptimizationResult]:
    """Run the three goals independently against the same active path set."""
    return {goal: optimize_design(paths, config, initial, goal=goal, **kwargs) for goal in GOALS}

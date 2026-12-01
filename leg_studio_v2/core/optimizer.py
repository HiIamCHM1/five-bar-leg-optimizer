"""Lockable link optimization with three goals and dual verdicts."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from inspect import signature

import numpy as np
from scipy.optimize import differential_evolution

from .evaluator import check_fabrication_tolerance, evaluate_paths, verify_paths
from .types import GOALS, EvalConfig, MechanismParams, MultiPathReport, OptimizationResult, TaskPath


GOAL_LABELS = {
    "minimize_size": "Minimize Size",
    "balanced": "Balanced",
    "maximize_robustness": "Maximize Robustness",
}
# Optimization-only inward offset. Display and verification always use the
# unmodified hard wall, so a reported 0.00 mm clearance is never rounded into
# a false feasible verdict.
WALL_SAFETY_EPSILON_MM = 1e-3


@dataclass(slots=True)
class _Tracker:
    count: int = 0
    best_params: MechanismParams | None = None
    best_report: MultiPathReport | None = None

    def observe(self, params: MechanismParams, report: MultiPathReport) -> None:
        self.count += 1
        if self.best_report is None:
            better = True
        elif report.feasible != self.best_report.feasible:
            # Never let an infeasible objective displace an observed feasible
            # candidate, independently of goal-specific objective scaling.
            better = report.feasible
        else:
            better = report.objective < self.best_report.objective
        if better:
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
    max_iterations: int = 100,
    population_size: int = 15,
    tolerance: float = 1e-6,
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
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values:
        raise ValueError("at least one seed is required")
    tracker = _Tracker()
    start = time.perf_counter()

    def score(a: float, b: float) -> float:
        params = initial.with_links(float(a), float(b))
        report = evaluate_paths(
            params,
            paths,
            config,
            goal,
            wall_safety_epsilon_mm=WALL_SAFETY_EPSILON_MM,
        )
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
                tol=float(tolerance),
                **{seed_parameter: seed},
            )
    if tracker.best_params is None or tracker.best_report is None:
        raise RuntimeError("optimization evaluated no candidate")
    params = tracker.best_params
    # The inward epsilon is private to scoring. Public coarse/dense reports and
    # both verdicts always use the exact hard wall shown by the UI.
    report = evaluate_paths(params, paths, config, goal)
    verified = verify_paths(params, paths, config, goal)
    runtime = time.perf_counter() - start
    found = bool(report.strictly_feasible)
    dense = bool(verified.strictly_feasible)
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
    *,
    progress_callback: Callable[[str], None] | None = None,
    **kwargs: object,
) -> dict[str, OptimizationResult]:
    """Run three independent searches and report each user-visible stage."""
    active = tuple(paths)
    if not active:
        raise ValueError("at least one active path is required")
    started = time.perf_counter()
    results: dict[str, OptimizationResult] = {}
    for index, goal in enumerate(GOALS, start=1):
        if progress_callback is not None:
            progress_callback(f"Optimizing {index}/3: {GOAL_LABELS[goal]}...")
        results[goal] = optimize_design(active, config, initial, goal=goal, **kwargs)
    if progress_callback is not None:
        elapsed = time.perf_counter() - started
        progress_callback(f"Done: 3 goals finished in {elapsed:.2f} s")
    return results

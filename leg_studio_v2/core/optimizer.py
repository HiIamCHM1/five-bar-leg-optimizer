"""Lockable link optimization with three goals and dual verdicts."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from inspect import signature
from threading import Event

import numpy as np
from scipy.optimize import differential_evolution

from .evaluator import check_fabrication_tolerance, evaluate_paths, verify_paths
from .types import (
    GOALS,
    PHYSICAL_MIN_LINK_MM,
    EvalConfig,
    MechanismParams,
    MultiPathReport,
    OptimizationResult,
    TaskPath,
    compute_adaptive_link_bounds,
)


GOAL_LABELS = {
    "minimize_size": "Minimize Size",
    "balanced": "Balanced",
    "maximize_robustness": "Maximize Robustness",
}
# Optimization-only inward offset. Display and verification always use the
# unmodified hard wall, so a reported 0.00 mm clearance is never rounded into
# a false feasible verdict.
WALL_SAFETY_EPSILON_MM = 1e-3


class OptimizationCancelled(RuntimeError):
    """Raised when the caller's cooperative cancellation event is set."""


class OptimizationTimeout(RuntimeError):
    """Raised when the shared wall-clock optimization deadline expires."""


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
    cancel_event: Event | None = None,
    time_limit_s: float | None = None,
    _deadline_s: float | None = None,
) -> OptimizationResult:
    """Optimize only unlocked links. Two locks bypass differential evolution."""
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {GOALS}")
    if not tuple(paths):
        raise ValueError("at least one active path is required")
    if config.a_bounds_adaptive or config.b_bounds_adaptive:
        adaptive_a, adaptive_b = compute_adaptive_link_bounds(
            config.packaging_box.width_mm,
            config.packaging_box.height_mm,
            initial.motor_a,
            initial.motor_b,
            paths=paths,
        )
        config = replace(
            config,
            a_bounds=adaptive_a if config.a_bounds_adaptive else config.a_bounds,
            b_bounds=adaptive_b if config.b_bounds_adaptive else config.b_bounds,
        )
    if lock_a and not config.a_bounds[0] <= initial.a <= config.a_bounds[1]:
        raise ValueError("locked a lies outside a_bounds")
    if lock_b and not config.b_bounds[0] <= initial.b <= config.b_bounds[1]:
        raise ValueError("locked b lies outside b_bounds")
    if max_iterations < 0 or population_size < 1:
        raise ValueError("invalid differential-evolution budget")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    if time_limit_s is not None and (not np.isfinite(time_limit_s) or time_limit_s < 0.0):
        raise ValueError("time_limit_s must be finite and non-negative")
    if _deadline_s is not None and not np.isfinite(_deadline_s):
        raise ValueError("_deadline_s must be finite")
    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values:
        raise ValueError("at least one seed is required")
    tracker = _Tracker()
    start = time.perf_counter()
    deadline = _deadline_s
    if deadline is None and time_limit_s is not None:
        deadline = start + float(time_limit_s)

    def check_control() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise OptimizationCancelled(f"Optimization cancelled during {GOAL_LABELS[goal]}.")
        if deadline is not None and time.perf_counter() >= deadline:
            raise OptimizationTimeout(f"Optimization time limit exceeded during {GOAL_LABELS[goal]}.")

    check_control()

    def score(a: float, b: float) -> float:
        check_control()
        params = initial.with_links(float(a), float(b))
        report = evaluate_paths(
            params,
            paths,
            config,
            goal,
            wall_safety_epsilon_mm=WALL_SAFETY_EPSILON_MM,
        )
        check_control()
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
    check_control()
    if tracker.best_params is None or tracker.best_report is None:
        raise RuntimeError("optimization evaluated no candidate")
    params = tracker.best_params
    # The inward epsilon is private to scoring. Public coarse/dense reports and
    # both verdicts always use the exact hard wall shown by the UI.
    report = evaluate_paths(params, paths, config, goal)
    check_control()
    verified = verify_paths(params, paths, config, goal)
    check_control()
    runtime = time.perf_counter() - start
    found = bool(report.strictly_feasible)
    dense = bool(verified.strictly_feasible)
    tolerance = (
        check_fabrication_tolerance(params, paths, config, delta_mm=tolerance_delta_mm)
        if check_tolerance
        else None
    )
    check_control()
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
    cancel_event: Event | None = None,
    time_limit_s: float | None = None,
    **kwargs: object,
) -> dict[str, OptimizationResult]:
    """Run three independent searches and report each user-visible stage."""
    active = tuple(paths)
    if not active:
        raise ValueError("at least one active path is required")
    if time_limit_s is not None and (not np.isfinite(time_limit_s) or time_limit_s < 0.0):
        raise ValueError("time_limit_s must be finite and non-negative")
    started = time.perf_counter()
    deadline = None if time_limit_s is None else started + float(time_limit_s)
    results: dict[str, OptimizationResult] = {}
    for index, goal in enumerate(GOALS, start=1):
        if progress_callback is not None:
            progress_callback(f"Optimizing {index}/3: {GOAL_LABELS[goal]}...")
        results[goal] = optimize_design(
            active,
            config,
            initial,
            goal=goal,
            cancel_event=cancel_event,
            _deadline_s=deadline,
            **kwargs,
        )
    if progress_callback is not None:
        elapsed = time.perf_counter() - started
        progress_callback(f"Done: 3 goals finished in {elapsed:.2f} s")
    return results

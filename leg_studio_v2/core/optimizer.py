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
# Legacy optimization-only inward offset kept for backward compatibility.
WALL_SAFETY_EPSILON_MM = 1e-3
DEFAULT_COARSE_MARGIN_BUFFER = 0.005
DEFAULT_COARSE_WALL_BUFFER_MM = 0.25
DENSE_RECOVERY_MAX_EVALS = 40
DENSE_POLISH_MAX_EVALS = 12
DENSE_POLISH_MARGIN_CUSHION = 0.001
DENSE_RECOVERY_MIN_STEP_MM = 0.25
DENSE_RECOVERY_SCALES = (0.0025, 0.0075, 0.015, 0.03)


def _effective_coarse_wall_buffer_mm(
    config: EvalConfig,
    initial: MechanismParams,
    paths: Sequence[TaskPath],
    requested_buffer_mm: float,
) -> float:
    """Compute a box-scaled inward wall buffer for coarse DE without colliding with fixed points."""
    buffer_mm = float(requested_buffer_mm)
    if buffer_mm <= 0.0:
        return 0.0
    box = config.packaging_box
    scaled = max(buffer_mm, 0.001 * min(box.width_mm, box.height_mm))
    x_low, x_high, _y_low, y_high = box.clearance_bounds
    interior_cap = 0.25 * min(x_high - x_low, y_high - box.y_min)
    fixed_points = [np.asarray((initial.motor_a, initial.motor_b), dtype=float)]
    for path in paths:
        if len(path.points):
            fixed_points.append(np.asarray(path.points, dtype=float))
    all_fixed = np.vstack(fixed_points)
    fixed_clearance = np.minimum.reduce(
        (
            all_fixed[:, 0] - x_low,
            x_high - all_fixed[:, 0],
            y_high - all_fixed[:, 1],
        )
    )
    min_fixed_clearance = float(np.min(fixed_clearance))
    if min_fixed_clearance <= 0.0:
        return 0.0
    return float(min(scaled, interior_cap, 0.5 * min_fixed_clearance))


def _coarse_search_config(config: EvalConfig, coarse_margin_buffer: float) -> EvalConfig:
    """Return a coarse-search-only config with buffered singularity margin thresholds."""
    buffer = float(coarse_margin_buffer)
    if buffer <= 0.0:
        return config
    return replace(
        config,
        mu1_min=min(1.0, config.mu1_min + buffer),
        mu2_min=min(1.0, config.mu2_min + buffer),
    )


def _recovery_directions(
    lock_a: bool,
    lock_b: bool,
    reasons: set[str],
) -> tuple[tuple[int, int], ...]:
    """Order local recovery directions according to the dominant failure reason."""
    wall_dominated = "box_wall" in reasons and "reach" not in reasons
    expand_dominated = bool(reasons & {"margin", "reach", "knee_above_foot", "mode", "degenerate"})
    if lock_a:
        return ((0, -1), (0, 1)) if wall_dominated else ((0, 1), (0, -1))
    if lock_b:
        return ((-1, 0), (1, 0)) if wall_dominated else ((1, 0), (-1, 0))
    if wall_dominated:
        return (
            (-1, 0),
            (0, -1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 0),
            (0, 1),
            (1, 1),
        )
    if expand_dominated:
        return (
            (1, 0),
            (0, 1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, 0),
            (0, -1),
            (-1, -1),
        )
    return (
        (1, 0),
        (0, 1),
        (-1, 0),
        (0, -1),
        (1, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
    )


def _dense_feasibility_recovery(
    params: MechanismParams,
    report: MultiPathReport,
    verified: MultiPathReport,
    paths: Sequence[TaskPath],
    config: EvalConfig,
    goal: str,
    *,
    lock_a: bool,
    lock_b: bool,
    check_control: Callable[[], None],
    max_evals: int = DENSE_RECOVERY_MAX_EVALS,
) -> tuple[tuple[MechanismParams, MultiPathReport, MultiPathReport] | None, int]:
    """Recover a true dense-feasible design near a narrowly-failing coarse winner."""
    if lock_a and lock_b or max_evals <= 0:
        return None, 0

    a_min, a_max = config.a_bounds
    b_min, b_max = config.b_bounds
    seen: set[tuple[float, float]] = {(round(params.a, 9), round(params.b, 9))}
    evals = 0

    def try_candidate(
        a_val: float,
        b_val: float,
    ) -> tuple[MechanismParams, MultiPathReport, MultiPathReport] | None:
        nonlocal evals
        a_c = params.a if lock_a else float(np.clip(a_val, a_min, a_max))
        b_c = params.b if lock_b else float(np.clip(b_val, b_min, b_max))
        key = (round(a_c, 9), round(b_c, 9))
        if key in seen or evals >= max_evals:
            return None
        seen.add(key)
        check_control()
        candidate = params.with_links(a_c, b_c)
        cand_verified = verify_paths(candidate, paths, config, goal)
        evals += 1
        check_control()
        if cand_verified.strictly_feasible:
            cand_report = evaluate_paths(candidate, paths, config, goal)
            check_control()
            if cand_report.strictly_feasible:
                return candidate, cand_report, cand_verified
        return None

    reasons = set(verified.rejection_reasons) | set(report.rejection_reasons)
    directions = _recovery_directions(lock_a, lock_b, reasons)
    best: tuple[MechanismParams, MultiPathReport, MultiPathReport] | None = None

    for scale in DENSE_RECOVERY_SCALES:
        da = 0.0 if lock_a else max(DENSE_RECOVERY_MIN_STEP_MM, scale * params.a)
        db = 0.0 if lock_b else max(DENSE_RECOVERY_MIN_STEP_MM, scale * params.b)
        for sa, sb in directions:
            if evals >= max_evals:
                break
            res = try_candidate(params.a + sa * da, params.b + sb * db)
            if res is not None and (best is None or res[2].objective < best[2].objective):
                best = res
        if best is not None or evals >= max_evals:
            break

    if best is None or evals >= max_evals:
        return best, evals

    mu1_cushion = config.mu1_min + DENSE_POLISH_MARGIN_CUSHION
    mu2_cushion = config.mu2_min + DENSE_POLISH_MARGIN_CUSHION
    preserve_cushion = (
        goal == "minimize_size"
        and best[2].obs_mu1_min >= mu1_cushion
        and best[2].obs_mu2_min >= mu2_cushion
    )
    if lock_a:
        refine_dirs: tuple[tuple[int, int], ...] = ((0, -1), (0, 1))
    elif lock_b:
        refine_dirs = ((-1, 0), (1, 0))
    elif goal == "minimize_size":
        refine_dirs = ((-1, -1), (-1, 0), (0, -1), (-1, 1), (1, -1))
    else:
        refine_dirs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1))

    step_frac = 0.005
    while evals < max_evals and step_frac >= 0.0005:
        cur_a, cur_b = best[0].a, best[0].b
        da = 0.0 if lock_a else max(0.1, step_frac * cur_a)
        db = 0.0 if lock_b else max(0.1, step_frac * cur_b)
        improved = False
        for sa, sb in refine_dirs:
            if evals >= max_evals:
                break
            res = try_candidate(cur_a + sa * da, cur_b + sb * db)
            if res is None:
                continue
            if preserve_cushion and (
                res[2].obs_mu1_min < mu1_cushion or res[2].obs_mu2_min < mu2_cushion
            ):
                continue
            if res[2].objective < best[2].objective:
                best = res
                improved = True
        if not improved:
            step_frac *= 0.5

    return best, evals


def _dense_minimize_size_polish(
    params: MechanismParams,
    report: MultiPathReport,
    verified: MultiPathReport,
    paths: Sequence[TaskPath],
    config: EvalConfig,
    *,
    lock_a: bool,
    lock_b: bool,
    check_control: Callable[[], None],
    max_evals: int = DENSE_POLISH_MAX_EVALS,
) -> tuple[tuple[MechanismParams, MultiPathReport, MultiPathReport], int]:
    """Tighten a buffered minimize_size winner while preserving dense feasibility + cushion."""
    best = (params, report, verified)
    if lock_a and lock_b or max_evals <= 0:
        return best, 0

    mu1_target = config.mu1_min + DENSE_POLISH_MARGIN_CUSHION
    mu2_target = config.mu2_min + DENSE_POLISH_MARGIN_CUSHION
    if verified.obs_mu1_min <= mu1_target or verified.obs_mu2_min <= mu2_target:
        return best, 0

    a_min, a_max = config.a_bounds
    b_min, b_max = config.b_bounds
    seen: set[tuple[float, float]] = {(round(params.a, 9), round(params.b, 9))}
    evals = 0

    if lock_a:
        directions: tuple[tuple[int, int], ...] = ((0, -1),)
    elif lock_b:
        directions = ((-1, 0),)
    else:
        directions = ((-1, -1), (-1, 0), (0, -1))

    step_frac = 0.008
    while evals < max_evals and step_frac >= 0.0005:
        cur_a, cur_b = best[0].a, best[0].b
        da = 0.0 if lock_a else max(0.1, step_frac * cur_a)
        db = 0.0 if lock_b else max(0.1, step_frac * cur_b)
        step_best: tuple[MechanismParams, MultiPathReport, MultiPathReport] | None = None
        for sa, sb in directions:
            if evals >= max_evals:
                break
            a_c = cur_a if lock_a else float(np.clip(cur_a + sa * da, a_min, a_max))
            b_c = cur_b if lock_b else float(np.clip(cur_b + sb * db, b_min, b_max))
            key = (round(a_c, 9), round(b_c, 9))
            if key in seen:
                continue
            seen.add(key)
            check_control()
            candidate = params.with_links(a_c, b_c)
            cand_verified = verify_paths(candidate, paths, config, "minimize_size")
            evals += 1
            check_control()
            if (
                cand_verified.strictly_feasible
                and cand_verified.obs_mu1_min >= mu1_target
                and cand_verified.obs_mu2_min >= mu2_target
                and cand_verified.objective < best[2].objective
            ):
                cand_report = evaluate_paths(candidate, paths, config, "minimize_size")
                check_control()
                if cand_report.strictly_feasible and (
                    step_best is None or cand_verified.objective < step_best[2].objective
                ):
                    step_best = (candidate, cand_report, cand_verified)
        if step_best is not None:
            best = step_best
        else:
            step_frac *= 0.5

    return best, evals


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
    coarse_margin_buffer: float = DEFAULT_COARSE_MARGIN_BUFFER,
    coarse_wall_buffer_mm: float = DEFAULT_COARSE_WALL_BUFFER_MM,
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
    if not np.isfinite(coarse_margin_buffer) or coarse_margin_buffer < 0.0:
        raise ValueError("coarse_margin_buffer must be finite and non-negative")
    if not np.isfinite(coarse_wall_buffer_mm) or coarse_wall_buffer_mm < 0.0:
        raise ValueError("coarse_wall_buffer_mm must be finite and non-negative")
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

    search_config = _coarse_search_config(config, coarse_margin_buffer)
    search_wall_buffer_mm = _effective_coarse_wall_buffer_mm(
        config, initial, paths, coarse_wall_buffer_mm
    )

    def score(a: float, b: float) -> float:
        check_control()
        params = initial.with_links(float(a), float(b))
        report = evaluate_paths(
            params,
            paths,
            search_config,
            goal,
            wall_safety_epsilon_mm=search_wall_buffer_mm,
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
    # Coarse buffers are private to DE scoring. Public coarse/dense reports and
    # both verdicts always use the exact unmodified user thresholds and walls.
    report = evaluate_paths(params, paths, config, goal)
    check_control()
    verified = verify_paths(params, paths, config, goal)
    check_control()

    dense_polish_evals = 0
    if not (lock_a and lock_b):
        if not (report.strictly_feasible and verified.strictly_feasible):
            recovered, dense_polish_evals = _dense_feasibility_recovery(
                params,
                report,
                verified,
                paths,
                config,
                goal,
                lock_a=bool(lock_a),
                lock_b=bool(lock_b),
                check_control=check_control,
            )
            if recovered is not None:
                params, report, verified = recovered
        elif goal == "minimize_size":
            polished, dense_polish_evals = _dense_minimize_size_polish(
                params,
                report,
                verified,
                paths,
                config,
                lock_a=bool(lock_a),
                lock_b=bool(lock_b),
                check_control=check_control,
            )
            params, report, verified = polished

    runtime = time.perf_counter() - start
    found = bool(report.strictly_feasible)
    dense = bool(verified.strictly_feasible)
    tolerance_report = (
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
        tracker.count + dense_polish_evals,
        runtime,
        bool(lock_a),
        bool(lock_b),
        tolerance_report,
        dense_polish_evals,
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

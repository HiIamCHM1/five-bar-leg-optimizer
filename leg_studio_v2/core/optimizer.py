"""Lockable link optimization with three goals and dual verdicts."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from inspect import signature
from threading import Event

import numpy as np
from scipy.optimize import differential_evolution

from .evaluator import check_fabrication_tolerance, evaluate_paths, resample_path, verify_paths
from .kinematics import TOL, chain_knees, margins_batch, wrap_to_pi
from .packaging import measure_packaging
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
DENSE_RECOVERY_MAX_EVALS = 45
DENSE_POLISH_MAX_EVALS = 45
DENSE_POLISH_MARGIN_CUSHION = 0.001
DENSE_RECOVERY_MIN_STEP_MM = 0.25
DENSE_RECOVERY_STEPS_MM = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
DENSE_POLISH_STEPS_MM = (2.0, 1.0, 0.5, 0.25, 0.10)
DENSE_ANCHOR_POLISH_STEPS_MM = (8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.10)


def _precompute_dense_reach_context(
    paths: Sequence[TaskPath],
    config: EvalConfig,
    initial: MechanismParams,
) -> tuple[float, np.ndarray]:
    """Precompute dense worst-case Euclidean reach and extreme points once before DE."""
    dense_spacing = float(config.sample_spacing_mm) / float(config.verify_density_factor)
    motor_a = initial.base_left
    motor_b = initial.base_right
    r_max_dense = 0.0
    extremes: list[np.ndarray] = []

    for path in paths:
        samples = resample_path(path, dense_spacing)
        if len(samples) == 0:
            continue
        dist_a = np.hypot(samples[:, 0] - motor_a[0], samples[:, 1] - motor_a[1])
        dist_b = np.hypot(samples[:, 0] - motor_b[0], samples[:, 1] - motor_b[1])
        idx_a = int(np.argmax(dist_a))
        idx_b = int(np.argmax(dist_b))
        r_max_dense = max(r_max_dense, float(dist_a[idx_a]), float(dist_b[idx_b]))
        extremes.append(samples[idx_a])
        if idx_b != idx_a:
            extremes.append(samples[idx_b])

    if not extremes:
        return 0.0, np.zeros((0, 2), dtype=float)

    unique_extremes: list[np.ndarray] = []
    for pt in extremes:
        if not any(np.allclose(pt, existing, rtol=0.0, atol=1e-9) for existing in unique_extremes):
            unique_extremes.append(pt)
    return r_max_dense, np.asarray(unique_extremes, dtype=float)


def _analytical_reach_cap(a: float, b: float, mu1_req: float) -> float:
    """Maximum physically reachable radius with knee singularity margin >= mu1_req."""
    cos_term = math.sqrt(max(0.0, 1.0 - mu1_req * mu1_req))
    return math.sqrt(max(0.0, a * a + b * b + 2.0 * a * b * cos_term))


def _dense_extreme_penalty(
    params: MechanismParams,
    extreme_points: np.ndarray,
    search_config: EvalConfig,
    wall_safety_epsilon_mm: float,
) -> float:
    """Evaluate dense extreme-reach points directly so coarse DE never cuts corners."""
    count = len(extreme_points)
    if count == 0:
        return 0.0
    sigma_left, sigma_right = int(search_config.mode[0]), int(search_config.mode[1])
    left, status_left, dist_left = chain_knees(
        extreme_points, params.base_left, params.a, params.b, sigma_left
    )
    right, status_right, dist_right = chain_knees(
        extreme_points, params.base_right, params.a, params.b, sigma_right
    )
    left_exists = (status_left == 0) | ((status_left == 2) & (sigma_left == 1))
    right_exists = (status_right == 0) | ((status_right == 2) & (sigma_right == 1))
    mode_exists = left_exists & right_exists
    mode_missing = ((status_left == 2) & (sigma_left == -1)) | (
        (status_right == 2) & (sigma_right == -1)
    )
    ik_degenerate = (status_left == 3) | (status_right == 3)

    reach_left = np.maximum(0.0, dist_left - (params.a + params.b) - TOL) + np.maximum(
        0.0, abs(params.a - params.b) - dist_left - TOL
    )
    reach_right = np.maximum(0.0, dist_right - (params.a + params.b) - TOL) + np.maximum(
        0.0, abs(params.a - params.b) - dist_right - TOL
    )
    reach_viol = float(np.sum(reach_left) + np.sum(reach_right))
    mode_viol = float(np.count_nonzero(mode_missing))
    degen_viol = float(np.count_nonzero(ik_degenerate))

    motor_a = np.broadcast_to(params.base_left, (count, 2))
    motor_b = np.broadcast_to(params.base_right, (count, 2))
    joints = np.stack((motor_a, motor_b, left, right, extreme_points), axis=1)
    packaging = measure_packaging(
        joints.reshape(-1, 2),
        search_config.packaging_box,
        safety_epsilon_mm=wall_safety_epsilon_mm,
    )
    box_wall_viol = float(packaging.total_overshoot_mm)

    margin_viol = degen_viol * (search_config.mu1_min + search_config.mu2_min)
    knee_viol = 0.0
    valid_idx = np.flatnonzero(mode_exists & ~ik_degenerate)
    if valid_idx.size:
        angles = wrap_to_pi(
            np.column_stack(
                (
                    np.arctan2(
                        left[valid_idx, 1] - params.base_left[1],
                        left[valid_idx, 0] - params.base_left[0],
                    ),
                    np.arctan2(
                        right[valid_idx, 1] - params.base_right[1],
                        right[valid_idx, 0] - params.base_right[0],
                    ),
                )
            )
        )
        mu1, mu2 = margins_batch(angles, params, extreme_points[valid_idx])
        margin_viol += float(
            np.sum(np.maximum(0.0, search_config.mu1_min - mu1))
            + np.sum(np.maximum(0.0, search_config.mu2_min - mu2))
        )
        clearance = np.minimum(
            left[valid_idx, 1] - extreme_points[valid_idx, 1],
            right[valid_idx, 1] - extreme_points[valid_idx, 1],
        )
        knee_viol = float(np.sum(np.maximum(0.0, 1e-6 - clearance)))

    weights = search_config.violation_weights
    return (
        float(weights["reach"]) * reach_viol
        + float(weights["mode"]) * mode_viol
        + float(weights["degenerate"]) * degen_viol
        + float(weights["box_wall"]) * box_wall_viol
        + float(weights["margin"]) * margin_viol
        + float(weights["knee_above_foot"]) * knee_viol
    )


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
    """Recover a strictly dense-feasible design near an infeasible Stage-1 candidate."""
    if lock_a and lock_b or max_evals <= 0:
        return None, 0

    a_min, a_max = config.a_bounds
    b_min, b_max = config.b_bounds
    seen: set[tuple[float, float]] = {(round(params.a, 9), round(params.b, 9))}
    evals = 0
    best_infeasible: tuple[float, MechanismParams, MultiPathReport] = (
        verified.objective,
        params,
        verified,
    )

    def eval_candidate(
        a_val: float,
        b_val: float,
    ) -> tuple[MechanismParams, MultiPathReport | None, MultiPathReport] | None:
        nonlocal evals, best_infeasible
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
        if cand_verified.objective < best_infeasible[0]:
            best_infeasible = (cand_verified.objective, candidate, cand_verified)
        return candidate, None, cand_verified

    reasons = set(verified.rejection_reasons) | set(report.rejection_reasons)
    directions = _recovery_directions(lock_a, lock_b, reasons)
    best: tuple[MechanismParams, MultiPathReport, MultiPathReport] | None = None

    # Phase 1: Deterministic outward/neighborhood expansion on dense evaluator.
    steps: list[float] = list(DENSE_RECOVERY_STEPS_MM)
    max_link = max(params.a, params.b)
    if max_link > 300.0:
        scaled_step = round(0.03 * max_link, 2)
        if scaled_step > steps[-1]:
            steps.append(scaled_step)

    for step_mm in steps:
        da = 0.0 if lock_a else step_mm
        db = 0.0 if lock_b else step_mm
        for sa, sb in directions:
            if evals >= max_evals:
                break
            res = eval_candidate(params.a + sa * da, params.b + sb * db)
            if res is not None and res[1] is not None:
                cand_tuple = (res[0], res[1], res[2])
                if best is None or cand_tuple[2].objective < best[2].objective:
                    best = cand_tuple
        if best is not None or evals >= max_evals:
            break

    # Phase 2: Bounded local search directly minimizing dense violation score.
    if best is None and evals < max_evals:
        if lock_a:
            search_dirs: tuple[tuple[int, int], ...] = ((0, 1), (0, -1))
        elif lock_b:
            search_dirs = ((1, 0), (-1, 0))
        else:
            search_dirs = (
                (1, 0),
                (0, 1),
                (1, 1),
                (-1, 1),
                (1, -1),
                (-1, 0),
                (0, -1),
                (-1, -1),
            )
        step = max(2.0, 0.01 * max(best_infeasible[1].a, best_infeasible[1].b))
        while best is None and evals < max_evals and step >= 0.1:
            cur_obj, cur_params, _ = best_infeasible
            improved = False
            for sa, sb in search_dirs:
                if evals >= max_evals:
                    break
                da = 0.0 if lock_a else sa * step
                db = 0.0 if lock_b else sb * step
                res = eval_candidate(cur_params.a + da, cur_params.b + db)
                if res is None:
                    continue
                if res[1] is not None:
                    best = (res[0], res[1], res[2])
                    break
                if res[2].objective < cur_obj:
                    improved = True
            if best is not None:
                break
            if not improved:
                step *= 0.5

    if best is None or evals >= max_evals or goal == "minimize_size":
        return best, evals

    # Light objective refinement for non-minimize_size goals within remaining budget.
    if lock_a:
        refine_dirs: tuple[tuple[int, int], ...] = ((0, -1), (0, 1))
    elif lock_b:
        refine_dirs = ((-1, 0), (1, 0))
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
            res = eval_candidate(cur_a + sa * da, cur_b + sb * db)
            if res is None or res[1] is None:
                continue
            if res[2].objective < best[2].objective:
                best = (res[0], res[1], res[2])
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
    steps_mm: Sequence[float] = DENSE_POLISH_STEPS_MM,
) -> tuple[tuple[MechanismParams, MultiPathReport, MultiPathReport], int]:
    """Strictly dense-feasible coordinate/diagonal shrink search for minimize_size."""
    best = (params, report, verified)
    if lock_a and lock_b or max_evals <= 0:
        return best, 0
    if not (report.strictly_feasible and verified.strictly_feasible):
        return best, 0

    a_min, a_max = config.a_bounds
    b_min, b_max = config.b_bounds
    seen: set[tuple[float, float]] = {(round(params.a, 9), round(params.b, 9))}
    evals = 0

    for step in steps_mm:
        s = float(step)
        if s <= 0.0:
            continue
        if lock_a:
            moves: tuple[tuple[float, float], ...] = ((0.0, -s),)
        elif lock_b:
            moves = ((-s, 0.0),)
        else:
            moves = (
                (-0.5 * s, -0.5 * s),
                (-s, 0.0),
                (0.0, -s),
                (-s, 0.5 * s),
                (0.5 * s, -s),
            )

        while evals < max_evals:
            cur_a, cur_b = best[0].a, best[0].b
            cur_sum = cur_a + cur_b
            step_best: tuple[MechanismParams, MultiPathReport, MultiPathReport] | None = None
            for da, db in moves:
                if evals >= max_evals:
                    break
                a_c = cur_a if lock_a else float(np.clip(round(cur_a + da, 3), a_min, a_max))
                b_c = cur_b if lock_b else float(np.clip(round(cur_b + db, 3), b_min, b_max))
                if a_c + b_c >= cur_sum - 1e-9:
                    continue
                key = (round(a_c, 9), round(b_c, 9))
                if key in seen:
                    continue
                seen.add(key)
                check_control()
                candidate = params.with_links(a_c, b_c)
                cand_verified = verify_paths(candidate, paths, config, "minimize_size")
                evals += 1
                check_control()
                if not cand_verified.strictly_feasible:
                    continue
                cand_report = evaluate_paths(candidate, paths, config, "minimize_size")
                check_control()
                if cand_report.strictly_feasible and (
                    step_best is None
                    or candidate.total_length < step_best[0].total_length - 1e-9
                ):
                    step_best = (candidate, cand_report, cand_verified)
            if step_best is not None:
                best = step_best
            else:
                break
        if evals >= max_evals:
            break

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
    best_feasible: bool = False
    best_objective: float = float("inf")

    def observe(
        self,
        params: MechanismParams,
        report: MultiPathReport,
        *,
        effective_feasible: bool | None = None,
        effective_objective: float | None = None,
    ) -> None:
        self.count += 1
        cand_feasible = bool(report.feasible) if effective_feasible is None else bool(effective_feasible)
        cand_objective = (
            float(report.objective) if effective_objective is None else float(effective_objective)
        )
        if self.best_report is None:
            better = True
        elif cand_feasible != self.best_feasible:
            # Never let an infeasible objective displace an observed feasible
            # candidate, independently of goal-specific objective scaling.
            better = cand_feasible
        else:
            better = cand_objective < self.best_objective
        if better:
            self.best_params = params
            self.best_report = report
            self.best_feasible = cand_feasible
            self.best_objective = cand_objective


def _resolve_config_bounds(
    paths: Sequence[TaskPath],
    config: EvalConfig,
    initial: MechanismParams,
) -> EvalConfig:
    if not (config.a_bounds_adaptive or config.b_bounds_adaptive):
        return config
    adaptive_a, adaptive_b = compute_adaptive_link_bounds(
        config.packaging_box.width_mm,
        config.packaging_box.height_mm,
        initial.motor_a,
        initial.motor_b,
        paths=paths,
    )
    return replace(
        config,
        a_bounds=adaptive_a if config.a_bounds_adaptive else config.a_bounds,
        b_bounds=adaptive_b if config.b_bounds_adaptive else config.b_bounds,
    )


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
    active_paths = tuple(paths)
    if not active_paths:
        raise ValueError("at least one active path is required")
    config = _resolve_config_bounds(active_paths, config, initial)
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
        config, initial, active_paths, coarse_wall_buffer_mm
    )
    r_max_dense, dense_extremes = _precompute_dense_reach_context(active_paths, config, initial)
    reach_weight = max(float(config.violation_weights.get("reach", 1000.0)), 1000.0)

    def score(a: float, b: float) -> float:
        check_control()
        params = initial.with_links(float(a), float(b))
        report = evaluate_paths(
            params,
            active_paths,
            search_config,
            goal,
            wall_safety_epsilon_mm=search_wall_buffer_mm,
        )
        check_control()

        shortfall = 0.0
        if r_max_dense > 0.0:
            r_cap = _analytical_reach_cap(params.a, params.b, search_config.mu1_min)
            if r_cap < r_max_dense:
                shortfall = r_max_dense - r_cap
            if params.a + params.b <= r_max_dense:
                shortfall = max(shortfall, (r_max_dense - (params.a + params.b)) + 1e-6)

        extreme_penalty = (
            _dense_extreme_penalty(params, dense_extremes, search_config, search_wall_buffer_mm)
            if report.feasible and shortfall == 0.0
            else 0.0
        )
        precheck_penalty = reach_weight * shortfall + extreme_penalty

        if precheck_penalty > 0.0:
            eff_feasible = False
            if report.feasible:
                eff_objective = (
                    config.l_max + 1000.0 + precheck_penalty + 0.01 * params.total_length
                )
            else:
                eff_objective = report.objective + precheck_penalty
        else:
            eff_feasible = report.feasible
            eff_objective = report.objective

        tracker.observe(
            params,
            report,
            effective_feasible=eff_feasible,
            effective_objective=eff_objective,
        )
        return eff_objective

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
    report = evaluate_paths(params, active_paths, config, goal)
    check_control()
    verified = verify_paths(params, active_paths, config, goal)
    check_control()

    dense_polish_evals = 0
    if not (lock_a and lock_b):
        if not (report.strictly_feasible and verified.strictly_feasible):
            recovered, rec_evals = _dense_feasibility_recovery(
                params,
                report,
                verified,
                active_paths,
                config,
                goal,
                lock_a=bool(lock_a),
                lock_b=bool(lock_b),
                check_control=check_control,
                max_evals=DENSE_RECOVERY_MAX_EVALS,
            )
            dense_polish_evals += rec_evals
            if recovered is not None:
                params, report, verified = recovered
        if goal == "minimize_size" and report.strictly_feasible and verified.strictly_feasible:
            remaining_polish = max(0, DENSE_POLISH_MAX_EVALS - dense_polish_evals)
            if remaining_polish > 0:
                polished, pol_evals = _dense_minimize_size_polish(
                    params,
                    report,
                    verified,
                    active_paths,
                    config,
                    lock_a=bool(lock_a),
                    lock_b=bool(lock_b),
                    check_control=check_control,
                    max_evals=remaining_polish,
                )
                dense_polish_evals += pol_evals
                params, report, verified = polished

    runtime = time.perf_counter() - start
    found = bool(report.strictly_feasible)
    dense = bool(verified.strictly_feasible)
    tolerance_report = (
        check_fabrication_tolerance(params, active_paths, config, delta_mm=tolerance_delta_mm)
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

    lock_a = bool(kwargs.get("lock_a", False))
    lock_b = bool(kwargs.get("lock_b", False))
    check_tolerance = bool(kwargs.get("check_tolerance", True))
    tolerance_delta_mm = kwargs.get("tolerance_delta_mm", None)
    resolved_config = _resolve_config_bounds(active, config, initial)

    def check_control_for(goal_name: str) -> Callable[[], None]:
        def _check() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise OptimizationCancelled(
                    f"Optimization cancelled during {GOAL_LABELS[goal_name]}."
                )
            if deadline is not None and time.perf_counter() >= deadline:
                raise OptimizationTimeout(
                    f"Optimization time limit exceeded during {GOAL_LABELS[goal_name]}."
                )

        return _check

    # Cross-goal feasible anchor: guarantee minimize_size (and any other goal)
    # is strictly dense-feasible whenever any goal found a dense-feasible design.
    feasible_pool = [
        res for res in results.values() if res.verified_feasible and res.found_feasible
    ]
    if feasible_pool and not (lock_a and lock_b):
        min_res = results["minimize_size"]
        shortest_anchor = min(feasible_pool, key=lambda res: res.params.total_length)
        needs_min_rescue = (
            not (min_res.verified_feasible and min_res.found_feasible)
            or shortest_anchor.params.total_length < min_res.params.total_length - 1e-6
        )
        if needs_min_rescue:
            t_anchor = time.perf_counter()
            cc_min = check_control_for("minimize_size")
            cc_min()
            anchor_params = shortest_anchor.params
            anchor_report = evaluate_paths(anchor_params, active, resolved_config, "minimize_size")
            cc_min()
            anchor_verified = verify_paths(anchor_params, active, resolved_config, "minimize_size")
            cc_min()
            polished, pol_evals = _dense_minimize_size_polish(
                anchor_params,
                anchor_report,
                anchor_verified,
                active,
                resolved_config,
                lock_a=lock_a,
                lock_b=lock_b,
                check_control=cc_min,
                max_evals=DENSE_POLISH_MAX_EVALS,
                steps_mm=DENSE_ANCHOR_POLISH_STEPS_MM,
            )
            p_params, p_report, p_verified = polished
            p_tol = (
                check_fabrication_tolerance(
                    p_params,
                    active,
                    resolved_config,
                    delta_mm=tolerance_delta_mm,  # type: ignore[arg-type]
                )
                if check_tolerance
                else None
            )
            cc_min()
            p_found = bool(p_report.strictly_feasible)
            p_dense = bool(p_verified.strictly_feasible)
            results["minimize_size"] = OptimizationResult(
                "minimize_size",
                p_found and p_dense,
                p_found,
                p_dense,
                p_params,
                p_report.objective,
                p_report,
                p_verified,
                min_res.n_evaluations + pol_evals,
                min_res.runtime_s + (time.perf_counter() - t_anchor),
                lock_a,
                lock_b,
                p_tol,
                min_res.n_dense_evaluations + pol_evals,
            )

        # Also rescue balanced / maximize_robustness if either remained dense-infeasible.
        updated_pool = [
            res for res in results.values() if res.verified_feasible and res.found_feasible
        ]
        for goal_name in ("balanced", "maximize_robustness"):
            cur_res = results[goal_name]
            if cur_res.verified_feasible and cur_res.found_feasible:
                continue
            t_anchor = time.perf_counter()
            cc_goal = check_control_for(goal_name)
            cc_goal()
            best_anchor: tuple[MechanismParams, MultiPathReport, MultiPathReport] | None = None
            extra_evals = 0
            for cand in updated_pool:
                c_ver = verify_paths(cand.params, active, resolved_config, goal_name)
                extra_evals += 1
                cc_goal()
                if not c_ver.strictly_feasible:
                    continue
                c_rep = evaluate_paths(cand.params, active, resolved_config, goal_name)
                cc_goal()
                if c_rep.strictly_feasible and (
                    best_anchor is None or c_ver.objective < best_anchor[2].objective
                ):
                    best_anchor = (cand.params, c_rep, c_ver)
            if best_anchor is not None:
                a_params, a_report, a_verified = best_anchor
                a_tol = (
                    check_fabrication_tolerance(
                        a_params,
                        active,
                        resolved_config,
                        delta_mm=tolerance_delta_mm,  # type: ignore[arg-type]
                    )
                    if check_tolerance
                    else None
                )
                cc_goal()
                results[goal_name] = OptimizationResult(
                    goal_name,
                    True,
                    True,
                    True,
                    a_params,
                    a_report.objective,
                    a_report,
                    a_verified,
                    cur_res.n_evaluations + extra_evals,
                    cur_res.runtime_s + (time.perf_counter() - t_anchor),
                    lock_a,
                    lock_b,
                    a_tol,
                    cur_res.n_dense_evaluations + extra_evals,
                )

    if progress_callback is not None:
        elapsed = time.perf_counter() - started
        progress_callback(f"Done: 3 goals finished in {elapsed:.2f} s")
    return results

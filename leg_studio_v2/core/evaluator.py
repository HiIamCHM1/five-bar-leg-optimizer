"""Hard-constraint evaluation on one or many strictly closed paths."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .kinematics import angle_diff, chain_knees, forward_roots, margins_batch, wrap_to_pi
from .packaging import measure_packaging
from .types import (
    GOALS,
    VIOLATION_KEYS,
    EvalConfig,
    FabricationCornerResult,
    FabricationToleranceReport,
    MechanismParams,
    MultiPathReport,
    PathEvalReport,
    TaskPath,
)


def resample_path(path: TaskPath, spacing_mm: float) -> np.ndarray:
    """Sample a closed polyline at nearly uniform arc length without repeating its first point."""
    if not np.isfinite(spacing_mm) or spacing_mm <= 0.0:
        raise ValueError("spacing_mm must be finite and positive")
    points = np.asarray(path.points, dtype=float)
    segments = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(segments, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    if total <= 1e-9:
        return np.zeros((0, 2), dtype=float)
    count = max(3, int(np.ceil(total / spacing_mm)))
    positions = np.arange(count, dtype=float) * (total / count)
    indices = np.minimum(np.searchsorted(cumulative, positions, side="right") - 1, len(segments) - 1)
    indices = np.maximum(indices, 0)
    fractions = (positions - cumulative[indices]) / lengths[indices]
    return points[indices] + fractions[:, None] * segments[indices]


def _penalty(length: float, violations: dict[str, float], config: EvalConfig) -> float:
    weighted = sum(float(config.violation_weights[key]) * violations[key] for key in VIOLATION_KEYS)
    return config.l_max + 1000.0 + weighted + 0.01 * length


def evaluate_at_spacing(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    spacing_mm: float,
) -> PathEvalReport:
    samples = resample_path(path, spacing_mm)
    count = len(samples)
    violations = {key: 0.0 for key in VIOLATION_KEYS}
    violations["bounds"] = (
        max(0.0, config.a_bounds[0] - params.a)
        + max(0.0, params.a - config.a_bounds[1])
        + max(0.0, config.b_bounds[0] - params.b)
        + max(0.0, params.b - config.b_bounds[1])
    )
    if count == 0:
        violations["degenerate"] = 1.0
        return _empty_report(params, path, config, violations)

    left, status_left, distance_left = chain_knees(samples, params.base_left, params.a, params.b, -1)
    right, status_right, distance_right = chain_knees(samples, params.base_right, params.a, params.b, 1)
    # A -1 branch vanishes at tangency; +1 is the tangent convention.
    left_exists = status_left == 0
    right_exists = (status_right == 0) | (status_right == 2)
    mode_exists = left_exists & right_exists
    violations["mode"] = float(np.count_nonzero(status_left == 2))
    reach_left = np.maximum(0.0, distance_left - (params.a + params.b)) + np.maximum(
        0.0, abs(params.a - params.b) - distance_left
    )
    reach_right = np.maximum(0.0, distance_right - (params.a + params.b)) + np.maximum(
        0.0, abs(params.a - params.b) - distance_right
    )
    violations["reach"] = float(np.sum(reach_left + reach_right))
    degenerate = (status_left == 3) | (status_right == 3)
    violations["degenerate"] = float(np.count_nonzero(degenerate))

    # Motors, both knees, and the target foot are checked at every sample.
    # Since the clearance rectangle is convex, joint containment also keeps
    # every straight link segment inside the same three-side clearance zone.
    motor_a = np.broadcast_to(params.base_left, (count, 2))
    motor_b = np.broadcast_to(params.base_right, (count, 2))
    joints = np.stack((motor_a, motor_b, left, right, samples), axis=1)
    packaging = measure_packaging(joints.reshape(-1, 2), config.packaging_box)
    violations["box_wall"] = packaging.total_overshoot_mm

    q_wrapped = np.full((count, 2), np.nan)
    q_wrapped[:, 0] = np.arctan2(left[:, 1] - params.base_left[1], left[:, 0] - params.base_left[0])
    q_wrapped[:, 1] = np.arctan2(right[:, 1] - params.base_right[1], right[:, 0] - params.base_right[0])
    q_wrapped = wrap_to_pi(q_wrapped)

    valid = np.zeros(count, dtype=bool)
    feet = np.full((count, 2), np.nan)
    mu1 = np.full(count, np.nan)
    mu2 = np.full(count, np.nan)
    residual = np.full(count, np.nan)
    candidates = np.flatnonzero(mode_exists & ~degenerate)
    if candidates.size:
        roots, signs, fk_degenerate = forward_roots(q_wrapped[candidates], params)
        cross = (
            (right[candidates, 0] - left[candidates, 0]) * (samples[candidates, 1] - left[candidates, 1])
            - (right[candidates, 1] - left[candidates, 1]) * (samples[candidates, 0] - left[candidates, 0])
        )
        branch = np.where(cross >= 0.0, 1, -1)
        root_index = np.where(branch == 1, 1, 0)
        selected = roots[np.arange(len(candidates)), root_index]
        has_root = signs[np.arange(len(candidates)), root_index] == branch
        good = has_root & ~fk_degenerate
        selected_indices = candidates[good]
        valid[selected_indices] = True
        feet[selected_indices] = selected[good]
        q_valid = q_wrapped[selected_indices]
        mu1[selected_indices], mu2[selected_indices] = margins_batch(q_valid, params, feet[selected_indices])
        left_residual = np.abs(np.linalg.norm(feet[selected_indices] - left[selected_indices], axis=1) - params.b)
        right_residual = np.abs(np.linalg.norm(feet[selected_indices] - right[selected_indices], axis=1) - params.b)
        loop = np.maximum(left_residual, right_residual)
        fk = np.linalg.norm(feet[selected_indices] - samples[selected_indices], axis=1)
        residual[selected_indices] = np.maximum(loop, fk)
        violations["residual"] = float(
            np.sum(
                np.maximum(0.0, fk - config.fk_residual_tol_mm)
                + np.maximum(0.0, loop - config.loop_residual_tol_mm)
            )
        )
        violations["degenerate"] += float(np.count_nonzero(fk_degenerate))

    if np.any(valid):
        violations["margin"] = float(
            np.sum(np.maximum(0.0, config.mu1_min - mu1[valid]))
            + np.sum(np.maximum(0.0, config.mu2_min - mu2[valid]))
        )
        clearance = np.minimum(
            left[valid, 1] - samples[valid, 1],
            right[valid, 1] - samples[valid, 1],
        )
        violations["knee_above_foot"] = float(np.sum(np.maximum(0.0, 1e-6 - clearance)))
        min_clearance = float(np.min(clearance))
    else:
        min_clearance = float("nan")

    steps = np.full(max(0, count - 1), np.nan)
    pairs = valid[:-1] & valid[1:]
    if np.any(pairs):
        indices = np.flatnonzero(pairs)
        steps[indices] = np.max(np.abs(angle_diff(q_wrapped[indices + 1], q_wrapped[indices])), axis=1)
    finite_steps = steps[np.isfinite(steps)]
    continuity = float(np.sum(np.maximum(0.0, finite_steps - config.max_step_rad)))
    observed_steps = list(finite_steps)
    if count > 1 and valid[0] and valid[-1]:
        boundary = float(np.max(np.abs(angle_diff(q_wrapped[0], q_wrapped[-1]))))
        observed_steps.append(boundary)
        continuity += max(0.0, boundary - config.max_step_rad)
    violations["continuity"] = continuity
    max_step = float(np.rad2deg(max(observed_steps))) if observed_steps else float("nan")

    q = np.full((count, 2), np.nan)
    tracked = np.flatnonzero(valid)
    if tracked.size:
        sequence = q_wrapped[tracked]
        if len(sequence) > 1:
            offsets = np.vstack((np.zeros(2), np.cumsum(angle_diff(sequence[1:], sequence[:-1]), axis=0)))
            sequence = sequence[0] + offsets
        q[tracked] = sequence

    reasons = tuple(sorted(key for key, value in violations.items() if value > 0.0))
    feasible = not reasons
    penalty = 0.0 if feasible else _penalty(params.total_length, violations, config)
    return PathEvalReport(
        path_name=path.name,
        feasible=feasible,
        length=params.total_length,
        objective=params.total_length if feasible else penalty,
        penalty=penalty,
        rejection_reasons=reasons,
        violations=violations,
        valid=valid,
        q=q,
        q_wrapped=q_wrapped,
        p=feet,
        p_target=samples,
        knee_left=left,
        knee_right=right,
        mu1=mu1,
        mu2=mu2,
        max_step_deg=max_step,
        min_knee_clearance_mm=min_clearance,
        box_wall_violation_count=packaging.violation_count,
        max_box_wall_overshoot_mm=packaging.max_overshoot_mm,
        min_box_clearance_mm=packaging.min_clearance_mm,
    )


def _empty_report(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    violations: dict[str, float],
) -> PathEvalReport:
    penalty = _penalty(params.total_length, violations, config)
    return PathEvalReport(
        path.name,
        False,
        params.total_length,
        penalty,
        penalty,
        ("degenerate",),
        violations,
        np.zeros(0, dtype=bool),
        np.zeros((0, 2)),
        np.zeros((0, 2)),
        np.zeros((0, 2)),
        np.zeros((0, 2)),
        np.zeros((0, 2)),
        np.zeros((0, 2)),
        np.zeros(0),
        np.zeros(0),
        float("nan"),
        float("nan"),
    )


def evaluate_design(params: MechanismParams, path: TaskPath, config: EvalConfig) -> PathEvalReport:
    return evaluate_at_spacing(params, path, config, config.sample_spacing_mm)


def verify_design(params: MechanismParams, path: TaskPath, config: EvalConfig) -> PathEvalReport:
    return evaluate_at_spacing(params, path, config, config.sample_spacing_mm / config.verify_density_factor)


def evaluate_paths(
    params: MechanismParams,
    paths: Sequence[TaskPath],
    config: EvalConfig,
    goal: str = "balanced",
    *,
    dense: bool = False,
) -> MultiPathReport:
    """Require every path to pass before a candidate can be feasible."""
    active = tuple(paths)
    if not active:
        raise ValueError("at least one active path is required")
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {GOALS}")
    spacing = config.sample_spacing_mm / (config.verify_density_factor if dense else 1.0)
    reports = tuple(evaluate_at_spacing(params, path, config, spacing) for path in active)
    violations = {key: float(sum(report.violations[key] for report in reports)) for key in VIOLATION_KEYS}
    feasible = all(report.feasible for report in reports)
    penalty = 0.0 if feasible else _penalty(params.total_length, violations, config)
    if not feasible:
        objective = penalty
    elif goal == "minimize_size":
        objective = params.total_length
    else:
        margins = min(report.obs_mu1_min for report in reports) + min(report.obs_mu2_min for report in reports)
        clearance = min(report.min_knee_clearance_mm for report in reports)
        if goal == "balanced":
            objective = params.total_length - 50.0 * margins - 0.1 * min(clearance, 50.0)
        else:
            objective = 0.25 * params.total_length - 200.0 * margins - min(clearance, 50.0)
    reasons = tuple(sorted(key for key, value in violations.items() if value > 0.0))
    return MultiPathReport(params, goal, reports, feasible, float(objective), float(penalty), reasons, violations)


def verify_paths(params: MechanismParams, paths: Sequence[TaskPath], config: EvalConfig, goal: str = "balanced") -> MultiPathReport:
    return evaluate_paths(params, paths, config, goal, dense=True)


def check_fabrication_tolerance(
    params: MechanismParams,
    paths: Sequence[TaskPath],
    config: EvalConfig,
    *,
    delta_mm: float | None = None,
    dense: bool = False,
) -> FabricationToleranceReport:
    """Evaluate the four coupled symmetrical link-length tolerance corners.

    A failed corner contributes zero to the worst-margin metric, matching V1.
    Passing corners contribute their smallest observed singularity margin.
    """
    delta = config.fabrication_tolerance_mm if delta_mm is None else float(delta_mm)
    if not np.isfinite(delta) or delta < 0.0:
        raise ValueError("delta_mm must be finite and non-negative")
    active = tuple(paths)
    if not active:
        raise ValueError("at least one active path is required")
    offsets = ((delta, delta), (delta, -delta), (-delta, delta), (-delta, -delta))
    corners: list[FabricationCornerResult] = []
    for a_offset, b_offset in offsets:
        try:
            candidate = params.with_links(params.a + a_offset, params.b + b_offset)
            report = evaluate_paths(candidate, active, config, dense=dense)
            feasible = report.feasible
            margin = report.worst_margin if feasible else 0.0
            reasons = report.rejection_reasons
        except ValueError:
            feasible = False
            margin = 0.0
            reasons = ("bounds",)
        corners.append(
            FabricationCornerResult(
                params.a + a_offset,
                params.b + b_offset,
                feasible,
                float(margin) if np.isfinite(margin) else 0.0,
                tuple(reasons),
            )
        )
    return FabricationToleranceReport(float(delta), tuple(corners))

"""Hard-constraint evaluation on one or many strictly closed paths."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .kinematics import TOL, angle_diff, chain_knees, forward_roots, margins_batch, wrap_to_pi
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


def _dedup(points: np.ndarray) -> np.ndarray:
    """Drop consecutive vertices closer than TOL, always keeping the first."""
    if len(points) <= 1:
        return points
    deltas = points[1:] - points[:-1]
    if np.all(np.hypot(deltas[:, 0], deltas[:, 1]) >= TOL):
        return points
    keep = [0]
    for index in range(1, len(points)):
        gap = points[index] - points[keep[-1]]
        if np.hypot(gap[0], gap[1]) >= TOL:
            keep.append(index)
    return points[keep]


def _sample_at(
    points: np.ndarray,
    segments: np.ndarray,
    cumulative: np.ndarray,
    positions: np.ndarray,
) -> np.ndarray:
    lengths = np.hypot(segments[:, 0], segments[:, 1])
    indices = np.searchsorted(cumulative, positions, side="right") - 1
    indices = np.clip(indices, 0, len(segments) - 1)
    segment_lengths = lengths[indices]
    safe = np.where(segment_lengths > 0.0, segment_lengths, 1.0)
    fractions = np.where(
        segment_lengths > 0.0,
        (positions - cumulative[indices]) / safe,
        0.0,
    )
    return points[indices] + fractions[:, None] * segments[indices]


def resample_path(path: TaskPath, spacing_mm: float) -> np.ndarray:
    """Match V1 closed-path arc-length resampling without repeating point zero."""
    spacing = float(spacing_mm)
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing_mm must be finite and positive")
    points = _dedup(np.asarray(path.points, dtype=float))
    if len(points) < 2:
        return np.zeros((0, 2), dtype=float)

    segments = np.roll(points, -1, axis=0) - points
    lengths = np.hypot(segments[:, 0], segments[:, 1])
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    if total < TOL:
        return np.zeros((0, 2), dtype=float)

    count = int(np.ceil(total / spacing))
    positions = spacing * np.arange(count, dtype=float)
    positions = positions[positions < total - TOL]
    if len(positions) < 2:
        positions = np.array([0.0, 0.5 * total], dtype=float)
    return _sample_at(points, segments, cumulative, positions)


def _penalty(length: float, violations: dict[str, float], config: EvalConfig) -> float:
    weighted = sum(float(config.violation_weights[key]) * violations[key] for key in VIOLATION_KEYS)
    return config.l_max + 1000.0 + weighted + 0.01 * length


def evaluate_at_spacing(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    spacing_mm: float,
    *,
    wall_safety_epsilon_mm: float = 0.0,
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

    sigma_left, sigma_right = int(config.mode[0]), int(config.mode[1])
    left, status_left, distance_left = chain_knees(
        samples, params.base_left, params.a, params.b, sigma_left
    )
    right, status_right, distance_right = chain_knees(
        samples, params.base_right, params.a, params.b, sigma_right
    )
    left_exists = (status_left == 0) | ((status_left == 2) & (sigma_left == 1))
    right_exists = (status_right == 0) | ((status_right == 2) & (sigma_right == 1))
    mode_exists = left_exists & right_exists
    mode_missing = ((status_left == 2) & (sigma_left == -1)) | (
        (status_right == 2) & (sigma_right == -1)
    )
    violations["mode"] = float(np.count_nonzero(mode_missing))

    # V1's inclusive reach tolerance: only excess beyond TOL is charged.
    reach_left = np.maximum(0.0, distance_left - (params.a + params.b) - TOL) + np.maximum(
        0.0, abs(params.a - params.b) - distance_left - TOL
    )
    reach_right = np.maximum(0.0, distance_right - (params.a + params.b) - TOL) + np.maximum(
        0.0, abs(params.a - params.b) - distance_right - TOL
    )
    violations["reach"] = float(np.sum(reach_left) + np.sum(reach_right))
    ik_degenerate = (status_left == 3) | (status_right == 3)

    # Motors, both knees, and the target foot are checked at every sample.
    # Since the clearance rectangle is convex, joint containment also keeps
    # every straight link segment inside the same three-side clearance zone.
    motor_a = np.broadcast_to(params.base_left, (count, 2))
    motor_b = np.broadcast_to(params.base_right, (count, 2))
    joints = np.stack((motor_a, motor_b, left, right, samples), axis=1)
    packaging = measure_packaging(
        joints.reshape(-1, 2),
        config.packaging_box,
        safety_epsilon_mm=wall_safety_epsilon_mm,
    )
    violations["box_wall"] = packaging.total_overshoot_mm

    angles = wrap_to_pi(
        np.column_stack(
            (
                np.arctan2(left[:, 1] - params.base_left[1], left[:, 0] - params.base_left[0]),
                np.arctan2(right[:, 1] - params.base_right[1], right[:, 0] - params.base_right[0]),
            )
        )
    )
    q_wrapped = np.full((count, 2), np.nan)
    q_wrapped[mode_exists] = angles[mode_exists]

    valid = np.zeros(count, dtype=bool)
    feet = np.full((count, 2), np.nan)
    mu1 = np.full(count, np.nan)
    mu2 = np.full(count, np.nan)
    fk_degenerate = np.zeros(count, dtype=bool)
    fk_residual = np.full(count, np.nan)
    loop_residual = np.full(count, np.nan)

    candidates = np.flatnonzero(mode_exists)
    if candidates.size:
        q_candidates = q_wrapped[candidates]
        roots, signs, degenerate = forward_roots(q_candidates, params)
        knee_left = params.base_left + params.a * np.column_stack(
            (np.cos(q_candidates[:, 0]), np.sin(q_candidates[:, 0]))
        )
        knee_right = params.base_right + params.a * np.column_stack(
            (np.cos(q_candidates[:, 1]), np.sin(q_candidates[:, 1]))
        )
        cross = (
            (knee_right[:, 0] - knee_left[:, 0]) * (samples[candidates, 1] - knee_left[:, 1])
            - (knee_right[:, 1] - knee_left[:, 1]) * (samples[candidates, 0] - knee_left[:, 0])
        )
        branch = np.where(cross > 0.0, 1, np.where(cross < 0.0, -1, 1)).astype(np.int8)
        root_index = np.where(branch == 1, 1, 0)
        rows = np.arange(len(candidates))
        selected = roots[rows, root_index]
        has_root = signs[rows, root_index] == branch
        good = has_root & ~degenerate
        selected_indices = candidates[good]
        valid[selected_indices] = True
        feet[selected_indices] = selected[good]
        fk_degenerate[selected_indices] = degenerate[good]

        if len(selected_indices):
            q_valid = q_wrapped[selected_indices]
            mu1[selected_indices], mu2[selected_indices] = margins_batch(
                q_valid, params, feet[selected_indices]
            )
            left_valid = params.base_left + params.a * np.column_stack(
                (np.cos(q_valid[:, 0]), np.sin(q_valid[:, 0]))
            )
            right_valid = params.base_right + params.a * np.column_stack(
                (np.cos(q_valid[:, 1]), np.sin(q_valid[:, 1]))
            )
            left_residual = np.abs(
                np.linalg.norm(feet[selected_indices] - left_valid, axis=1) - params.b
            )
            right_residual = np.abs(
                np.linalg.norm(feet[selected_indices] - right_valid, axis=1) - params.b
            )
            loop_residual[selected_indices] = np.maximum(left_residual, right_residual)
            fk_residual[selected_indices] = np.linalg.norm(
                feet[selected_indices] - samples[selected_indices], axis=1
            )

    degenerate_samples = ik_degenerate | fk_degenerate
    violations["degenerate"] = float(np.count_nonzero(degenerate_samples))

    if np.any(valid):
        violations["margin"] = float(
            np.sum(np.maximum(0.0, config.mu1_min - mu1[valid]))
            + np.sum(np.maximum(0.0, config.mu2_min - mu2[valid]))
        )
    # A degenerate sample has zero margins and fails both thresholds fully.
    violations["margin"] += float(np.count_nonzero(degenerate_samples)) * (
        config.mu1_min + config.mu2_min
    )

    if config.joint_limits_rad is not None and np.any(valid):
        low, high = config.joint_limits_rad
        valid_angles = q_wrapped[valid]
        violations["limits"] = float(
            np.sum(
                np.maximum(0.0, low - valid_angles)
                + np.maximum(0.0, valid_angles - high)
            )
        )

    violations["residual"] = float(
        np.sum(
            np.maximum(0.0, fk_residual[valid] - config.fk_residual_tol_mm)
            + np.maximum(0.0, loop_residual[valid] - config.loop_residual_tol_mm)
        )
    )

    if np.any(valid):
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
    if len(finite_steps):
        max_step = float(np.rad2deg(np.max(finite_steps)))
        continuity = float(np.sum(np.maximum(0.0, finite_steps - config.max_step_rad)))
    else:
        max_step = float("nan")
        continuity = 0.0

    boundary_step_deg: float | None = None
    if count >= 2 and valid[0] and valid[-1]:
        boundary = float(np.max(np.abs(angle_diff(q_wrapped[0], q_wrapped[-1]))))
        boundary_step_deg = float(np.rad2deg(boundary))
        if np.isfinite(max_step):
            continuity += max(0.0, boundary - config.max_step_rad)
    violations["continuity"] = continuity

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
        boundary_step_deg=boundary_step_deg,
    )


def _empty_report(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    violations: dict[str, float],
) -> PathEvalReport:
    penalty = _penalty(params.total_length, violations, config)
    return PathEvalReport(
        path_name=path.name,
        feasible=False,
        length=params.total_length,
        objective=penalty,
        penalty=penalty,
        rejection_reasons=tuple(sorted(key for key, value in violations.items() if value > 0.0)),
        violations=violations,
        valid=np.zeros(0, dtype=bool),
        q=np.zeros((0, 2)),
        q_wrapped=np.zeros((0, 2)),
        p=np.zeros((0, 2)),
        p_target=np.zeros((0, 2)),
        knee_left=np.zeros((0, 2)),
        knee_right=np.zeros((0, 2)),
        mu1=np.zeros(0),
        mu2=np.zeros(0),
        max_step_deg=float("nan"),
        min_knee_clearance_mm=float("nan"),
    )


def evaluate_design(params: MechanismParams, path: TaskPath, config: EvalConfig) -> PathEvalReport:
    return evaluate_at_spacing(params, path, config, config.sample_spacing_mm)


def verify_design(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    density_factor: float | None = None,
) -> PathEvalReport:
    factor = config.verify_density_factor if density_factor is None else float(density_factor)
    if not np.isfinite(factor) or factor < 1.0:
        raise ValueError("density_factor must be finite and >= 1")
    return evaluate_at_spacing(params, path, config, config.sample_spacing_mm / factor)


def evaluate_paths(
    params: MechanismParams,
    paths: Sequence[TaskPath],
    config: EvalConfig,
    goal: str = "balanced",
    *,
    dense: bool = False,
    wall_safety_epsilon_mm: float = 0.0,
) -> MultiPathReport:
    """Require every path to pass before a candidate can be feasible."""
    active = tuple(paths)
    if not active:
        raise ValueError("at least one active path is required")
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {GOALS}")
    spacing = config.sample_spacing_mm / (config.verify_density_factor if dense else 1.0)
    reports = tuple(
        evaluate_at_spacing(
            params,
            path,
            config,
            spacing,
            wall_safety_epsilon_mm=wall_safety_epsilon_mm,
        )
        for path in active
    )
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

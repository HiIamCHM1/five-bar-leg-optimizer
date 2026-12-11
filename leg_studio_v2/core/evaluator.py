"""Hard-constraint evaluation on one or many strictly closed paths."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass, field
from pathlib import Path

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


VIOLATION_UNITS: dict[str, str] = {
    "reach": "mm",
    "margin": "",
    "box_wall": "mm",
    "knee_above_foot": "mm",
    "continuity": "deg",
    "limits": "deg",
    "residual": "mm",
    "degenerate": "frames",
    "bounds": "mm",
    "mode": "frames",
}

VIOLATION_DESCRIPTIONS: dict[str, str] = {
    "reach": "radial overshoot beyond a + b or inside |a - b| (mm)",
    "margin": "shortfall below mu1_min or mu2_min (dimensionless)",
    "box_wall": "overshoot outside packaging wall margin (mm)",
    "knee_above_foot": "knee dipping below foot elevation (mm)",
    "continuity": "branch/angle jump exceeding step limit (deg)",
    "limits": "joint angle outside allowed range (deg)",
    "residual": "FK/loop closure residual exceeding tolerance (mm)",
    "degenerate": "collinear/degenerate IK or FK geometry (frames)",
    "bounds": "link lengths a or b outside allowed bounds (mm)",
    "mode": "missing outward knee working mode (-1, +1) (frames)",
}


@dataclass(frozen=True, slots=True)
class ViolationDetail:
    """Per-violation-term worst offending frame and foot coordinates."""

    key: str
    unit: str
    max_magnitude: float
    total_magnitude: float
    failed_count: int
    total_frames: int
    worst_frame: int
    foot_xy: tuple[float, float]

    def format_max(self) -> str:
        if self.unit == "frames":
            return f"{int(round(self.max_magnitude))} frame"
        if self.unit:
            return f"{self.max_magnitude:.3f} {self.unit}"
        return f"{self.max_magnitude:.4f}"


FAILED_FRAME_CSV_COLUMNS: tuple[str, ...] = (
    "frame_index",
    "path_progress",
    "target_x_mm",
    "target_y_mm",
    "violation_types",
    "reach_overshoot_mm",
    "box_wall_overshoot_mm",
    "mu1",
    "mu2",
    "margin_shortfall",
    "knee_above_foot_mm",
    "angle_step_deg",
)


@dataclass(frozen=True, slots=True)
class FailedFrameRecord:
    """Per-frame quantitative violation metrics for one failing sample."""

    frame_index: int
    path_progress: float
    target_x_mm: float
    target_y_mm: float
    violation_types: tuple[str, ...]
    reach_overshoot_mm: float
    box_wall_overshoot_mm: float
    mu1: float | None
    mu2: float | None
    margin_shortfall: float
    knee_above_foot_mm: float | None
    angle_step_deg: float | None
    term_magnitudes: dict[str, float] = field(default_factory=dict)

    @property
    def violation_types_str(self) -> str:
        return ";".join(self.violation_types)


def _compute_per_frame_arrays(
    params: MechanismParams,
    report: PathEvalReport,
    config: EvalConfig,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute per-frame violation magnitudes for every key in VIOLATION_KEYS plus raw angle steps."""
    count = int(report.n_samples)
    samples = np.asarray(report.p_target, dtype=float)
    valid = np.asarray(report.valid, dtype=bool)
    left = np.asarray(report.knee_left, dtype=float)
    right = np.asarray(report.knee_right, dtype=float)
    mu1 = np.asarray(report.mu1, dtype=float)
    mu2 = np.asarray(report.mu2, dtype=float)
    q_wrapped = np.asarray(report.q_wrapped, dtype=float)
    feet = np.asarray(report.p, dtype=float)

    per_key: dict[str, np.ndarray] = {key: np.zeros(count, dtype=float) for key in VIOLATION_KEYS}
    angle_step_deg = np.full(count, np.nan, dtype=float)
    if count == 0:
        return per_key, angle_step_deg

    # reach
    d_left = np.hypot(samples[:, 0] - params.base_left[0], samples[:, 1] - params.base_left[1])
    d_right = np.hypot(samples[:, 0] - params.base_right[0], samples[:, 1] - params.base_right[1])
    r_left = np.maximum(0.0, d_left - (params.a + params.b) - TOL) + np.maximum(
        0.0, abs(params.a - params.b) - d_left - TOL
    )
    r_right = np.maximum(0.0, d_right - (params.a + params.b) - TOL) + np.maximum(
        0.0, abs(params.a - params.b) - d_right - TOL
    )
    per_key["reach"] = r_left + r_right

    # margin
    if np.any(valid):
        per_key["margin"][valid] = np.maximum(0.0, config.mu1_min - mu1[valid]) + np.maximum(
            0.0, config.mu2_min - mu2[valid]
        )
    if np.any(~valid) and float(report.violations.get("degenerate", 0.0)) > 0.0:
        per_key["margin"][~valid] = config.mu1_min + config.mu2_min

    # box_wall
    x_low, x_high, _y_low, y_high = config.packaging_box.clearance_bounds
    motor_a = np.broadcast_to(params.base_left, (count, 2))
    motor_b = np.broadcast_to(params.base_right, (count, 2))
    joints = np.stack((motor_a, motor_b, left, right, samples), axis=1)
    finite = np.all(np.isfinite(joints), axis=-1)
    over_left = np.where(finite, np.maximum(0.0, x_low - joints[..., 0]), 0.0)
    over_right = np.where(finite, np.maximum(0.0, joints[..., 0] - x_high), 0.0)
    over_top = np.where(finite, np.maximum(0.0, joints[..., 1] - y_high), 0.0)
    per_joint = np.maximum(np.maximum(over_left, over_right), over_top)
    per_key["box_wall"] = np.max(per_joint, axis=1)

    # knee_above_foot
    if np.any(valid):
        clearance = np.minimum(
            left[valid, 1] - samples[valid, 1],
            right[valid, 1] - samples[valid, 1],
        )
        per_key["knee_above_foot"][valid] = np.maximum(0.0, 1e-6 - clearance)

    # continuity & raw angle_step_deg
    pairs = valid[:-1] & valid[1:]
    if np.any(pairs):
        idx = np.flatnonzero(pairs)
        step_deg = np.rad2deg(np.max(np.abs(angle_diff(q_wrapped[idx + 1], q_wrapped[idx])), axis=1))
        angle_step_deg[idx + 1] = step_deg
        per_key["continuity"][idx + 1] = np.maximum(0.0, step_deg - config.max_step_deg)
    if count >= 2 and valid[0] and valid[-1]:
        boundary_deg = float(np.rad2deg(np.max(np.abs(angle_diff(q_wrapped[0], q_wrapped[-1])))))
        angle_step_deg[0] = boundary_deg
        per_key["continuity"][0] = max(
            per_key["continuity"][0], max(0.0, boundary_deg - config.max_step_deg)
        )

    # limits
    if config.joint_limits_rad is not None and np.any(valid):
        low, high = config.joint_limits_rad
        va = q_wrapped[valid]
        excess_rad = np.sum(np.maximum(0.0, low - va) + np.maximum(0.0, va - high), axis=1)
        per_key["limits"][valid] = np.rad2deg(excess_rad)

    # residual
    if np.any(valid):
        q_v = q_wrapped[valid]
        left_v = params.base_left + params.a * np.column_stack((np.cos(q_v[:, 0]), np.sin(q_v[:, 0])))
        right_v = params.base_right + params.a * np.column_stack((np.cos(q_v[:, 1]), np.sin(q_v[:, 1])))
        l_res = np.abs(np.linalg.norm(feet[valid] - left_v, axis=1) - params.b)
        r_res = np.abs(np.linalg.norm(feet[valid] - right_v, axis=1) - params.b)
        loop_res = np.maximum(l_res, r_res)
        fk_res = np.linalg.norm(feet[valid] - samples[valid], axis=1)
        per_key["residual"][valid] = np.maximum(0.0, fk_res - config.fk_residual_tol_mm) + np.maximum(
            0.0, loop_res - config.loop_residual_tol_mm
        )

    # degenerate & mode (only populate if the report recorded a nonzero aggregate violation)
    if float(report.violations.get("degenerate", 0.0)) > 0.0:
        per_key["degenerate"] = (~valid).astype(float)
    if float(report.violations.get("mode", 0.0)) > 0.0:
        per_key["mode"] = (~valid).astype(float)

    # bounds
    bounds_total = float(report.violations.get("bounds", 0.0))
    if bounds_total > 0.0:
        per_key["bounds"] = np.full(count, bounds_total, dtype=float)

    return per_key, angle_step_deg


def extract_violation_details(
    params: MechanismParams,
    report: PathEvalReport,
    config: EvalConfig,
) -> list[ViolationDetail]:
    """Extract exact worst offending frame and (x, y) foot point per nonzero violation term.

    Runs only on demand for UI diagnostics and tests; adds zero overhead to optimization.
    """
    samples = np.asarray(report.p_target, dtype=float)
    count = int(report.n_samples)
    if count == 0:
        details: list[ViolationDetail] = []
        for key in VIOLATION_KEYS:
            total = float(report.violations.get(key, 0.0))
            if total > 0.0:
                details.append(
                    ViolationDetail(
                        key=key,
                        unit=VIOLATION_UNITS.get(key, ""),
                        max_magnitude=total,
                        total_magnitude=total,
                        failed_count=1,
                        total_frames=0,
                        worst_frame=0,
                        foot_xy=(0.0, 0.0),
                    )
                )
        return details

    per_key, _ = _compute_per_frame_arrays(params, report, config)

    def _make_detail(key: str, per_frame: np.ndarray, total_override: float | None = None) -> ViolationDetail | None:
        arr = np.where(np.isfinite(per_frame) & (per_frame > 0.0), per_frame, 0.0)
        failed_mask = arr > 0.0
        failed_count = int(np.count_nonzero(failed_mask))
        total_mag = float(report.violations.get(key, 0.0)) if total_override is None else float(total_override)
        if failed_count == 0 and total_mag <= 0.0:
            return None
        if failed_count > 0:
            worst_idx = int(np.argmax(arr))
            max_mag = float(arr[worst_idx])
        else:
            worst_idx = 0
            max_mag = total_mag
        xy = samples[worst_idx]
        return ViolationDetail(
            key=key,
            unit=VIOLATION_UNITS.get(key, ""),
            max_magnitude=max_mag,
            total_magnitude=total_mag,
            failed_count=failed_count if failed_count > 0 else count,
            total_frames=count,
            worst_frame=worst_idx,
            foot_xy=(float(xy[0]), float(xy[1])),
        )

    results: list[ViolationDetail] = []
    for key in VIOLATION_KEYS:
        total = float(report.violations.get(key, 0.0))
        if total <= 0.0:
            continue
        detail = _make_detail(key, per_key[key])
        if detail is not None:
            results.append(detail)

    return results


def extract_failed_frames(
    params: MechanismParams,
    report: PathEvalReport,
    config: EvalConfig,
    violation_type: str | None = None,
) -> list[FailedFrameRecord]:
    """Extract ordered per-frame quantitative records for failing samples only.

    When ``violation_type`` is ``None``, ``""``, or ``"all"``, every frame that fails
    at least one active violation term is returned. Otherwise only frames failing the
    requested violation type are returned.
    """
    count = int(report.n_samples)
    if count == 0 or not report.has_violations:
        return []

    filter_key = None if violation_type in (None, "", "all") else str(violation_type)
    if filter_key is not None and filter_key not in VIOLATION_KEYS:
        raise ValueError(f"Unknown violation_type: {filter_key!r}")

    per_key, angle_step_deg = _compute_per_frame_arrays(params, report, config)
    active_keys = tuple(
        key for key in VIOLATION_KEYS if float(report.violations.get(key, 0.0)) > 0.0
    )
    if not active_keys:
        return []
    if filter_key is not None and filter_key not in active_keys:
        return []

    samples = np.asarray(report.p_target, dtype=float)
    valid = np.asarray(report.valid, dtype=bool)
    mu1 = np.asarray(report.mu1, dtype=float)
    mu2 = np.asarray(report.mu2, dtype=float)

    records: list[FailedFrameRecord] = []
    denom = float(max(1, count - 1))
    for i in range(count):
        failing_types: list[str] = []
        term_mags: dict[str, float] = {}
        for key in active_keys:
            val = float(per_key[key][i])
            if np.isfinite(val) and val > 0.0:
                failing_types.append(key)
                term_mags[key] = val
        if not failing_types:
            continue
        if filter_key is not None and filter_key not in failing_types:
            continue

        is_valid = bool(valid[i])
        mu1_val = float(mu1[i]) if (is_valid and np.isfinite(mu1[i])) else None
        mu2_val = float(mu2[i]) if (is_valid and np.isfinite(mu2[i])) else None
        kaf_val = float(per_key["knee_above_foot"][i]) if is_valid else None
        step_val = float(angle_step_deg[i]) if np.isfinite(angle_step_deg[i]) else None

        records.append(
            FailedFrameRecord(
                frame_index=i,
                path_progress=float(i) / denom if count > 1 else 0.0,
                target_x_mm=float(samples[i, 0]),
                target_y_mm=float(samples[i, 1]),
                violation_types=tuple(failing_types),
                reach_overshoot_mm=float(per_key["reach"][i]),
                box_wall_overshoot_mm=float(per_key["box_wall"][i]),
                mu1=mu1_val,
                mu2=mu2_val,
                margin_shortfall=float(per_key["margin"][i]),
                knee_above_foot_mm=kaf_val,
                angle_step_deg=step_val,
                term_magnitudes=term_mags,
            )
        )
    return records


def _format_optional_float(value: float | None, precision: int) -> str:
    if value is None or not np.isfinite(value):
        return ""
    return f"{float(value):.{precision}f}"


def export_failed_frames_csv(
    output_path: str | Path,
    records: Sequence[FailedFrameRecord],
) -> int:
    """Write failing-frame quantitative diagnostics to a UTF-8 CSV file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FAILED_FRAME_CSV_COLUMNS)
        for rec in records:
            writer.writerow(
                (
                    str(rec.frame_index),
                    f"{rec.path_progress:.6f}",
                    f"{rec.target_x_mm:.4f}",
                    f"{rec.target_y_mm:.4f}",
                    rec.violation_types_str,
                    f"{rec.reach_overshoot_mm:.4f}",
                    f"{rec.box_wall_overshoot_mm:.4f}",
                    _format_optional_float(rec.mu1, 6),
                    _format_optional_float(rec.mu2, 6),
                    f"{rec.margin_shortfall:.6f}",
                    _format_optional_float(rec.knee_above_foot_mm, 4),
                    _format_optional_float(rec.angle_step_deg, 4),
                )
            )
    return len(records)

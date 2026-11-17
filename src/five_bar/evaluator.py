"""Candidate evaluation: resampling, branch tracking, margins, and penalty.

The penalty formula is defined in spec.md section 7. No Qt imports are allowed
in this module.

The evaluation runs over the whole resampled path with array operations: the
batch helpers in five_bar.kinematics score every sample at once, so no
KinematicsResult is built per sample. See spec.md section 11.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .kinematics import (
    TOL,
    angle_diff,
    chain_knees,
    fk_roots_batch,
    margins_batch,
    wrap_to_pi,
)
from .types import (
    VIOLATION_KEYS,
    EvalConfig,
    MechanismParams,
    PathEvalReport,
    TaskPath,
)

__all__ = [
    "resample_path",
    "evaluate_design",
    "verify_design",
    "penalty_from_violations",
    "residual_violation",
]

# Per-sample status codes returned by chain_knees.
_STATUS_OK = 0
_STATUS_UNREACHABLE = 1
_STATUS_TANGENT = 2
_STATUS_DEGENERATE = 3


# --------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------


def _dedup(points: np.ndarray) -> np.ndarray:
    """Drop consecutive vertices closer than TOL, always keeping the first.

    Parameters
    ----------
    points : (M, 2) float64
        Input vertices in mm.

    Returns
    -------
    (K, 2) float64
        Vertices with the near-duplicates removed, K >= 1.
    """
    if points.shape[0] <= 1:
        return points
    deltas = points[1:] - points[:-1]
    if np.all(np.hypot(deltas[:, 0], deltas[:, 1]) >= TOL):
        return points
    keep = [0]
    for index in range(1, points.shape[0]):
        gap = points[index] - points[keep[-1]]
        if np.hypot(gap[0], gap[1]) >= TOL:
            keep.append(index)
    return points[keep]


def _sample_at(
    points: np.ndarray,
    segment_vectors: np.ndarray,
    cumulative: np.ndarray,
    positions: np.ndarray,
) -> np.ndarray:
    """Interpolate the polyline at the given arc-length positions.

    Parameters
    ----------
    points : (M, 2) float64
        Vertices in mm.
    segment_vectors : (S, 2) float64
        Segment start-to-end vectors.
    cumulative : (S + 1,) float64
        Arc length at the start of every segment, plus the total length.
    positions : (N,) float64
        Arc-length positions in mm.

    Returns
    -------
    (N, 2) float64
        Points at those positions in mm.
    """
    lengths = np.hypot(segment_vectors[:, 0], segment_vectors[:, 1])
    index = np.searchsorted(cumulative, positions, side="right") - 1
    index = np.clip(index, 0, segment_vectors.shape[0] - 1)
    segment_length = lengths[index]
    safe = np.where(segment_length > 0.0, segment_length, 1.0)
    t = np.where(segment_length > 0.0, (positions - cumulative[index]) / safe, 0.0)
    return points[index] + t[:, None] * segment_vectors[index]


def resample_path(path: TaskPath, spacing_mm: float) -> tuple[np.ndarray, float]:
    """Resample a task path at uniform arc-length intervals.

    Consecutive input vertices closer than 1e-9 mm are dropped first. For a
    closed path the arc length includes the segment from the last point back
    to the first, and the first point is not duplicated at the end. For an
    open path the exact endpoint is appended when the last grid position
    falls short of it. See spec.md section 6.1.

    Parameters
    ----------
    path : TaskPath
        Source path.
    spacing_mm : float
        Target arc-length spacing in mm, spacing_mm > 0.

    Returns
    -------
    samples : (N, 2) float64
        Resampled foot positions in mm, N >= 2 for a non-degenerate path.
    total_length : float
        Total arc length in mm. Zero for a degenerate path.
    """
    spacing = float(spacing_mm)
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(f"spacing_mm must be finite and positive, got {spacing_mm!r}")

    points = _dedup(np.asarray(path.points, dtype=np.float64))
    if points.shape[0] < 2:
        return np.zeros((0, 2), dtype=np.float64), 0.0

    if path.closed:
        segment_vectors = np.roll(points, -1, axis=0) - points
    else:
        segment_vectors = points[1:] - points[:-1]
    segment_lengths = np.hypot(segment_vectors[:, 0], segment_vectors[:, 1])
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total = float(cumulative[-1])

    if total < TOL:
        return np.zeros((0, 2), dtype=np.float64), 0.0

    if path.closed:
        # Arc positions 0, h, 2h, ... strictly below the total length, so the
        # first vertex is never repeated at the end.
        count = int(np.ceil(total / spacing))
        positions = spacing * np.arange(count, dtype=np.float64)
        positions = positions[positions < total - TOL]
        if positions.size < 2:
            # A loop shorter than one spacing still yields two samples.
            positions = np.array([0.0, 0.5 * total], dtype=np.float64)
    else:
        # Arc positions 0, h, 2h, ... up to floor(L/h)*h, then the exact
        # endpoint when the last grid position falls short of it.
        count = int(np.floor(total / spacing))
        positions = spacing * np.arange(count + 1, dtype=np.float64)
        positions = positions[positions <= total + TOL]
        if positions.size == 0:
            positions = np.array([0.0], dtype=np.float64)
        positions[-1] = min(float(positions[-1]), total)
        if positions[-1] < total - TOL:
            positions = np.append(positions, total)

    return _sample_at(points, segment_vectors, cumulative, positions), total


# --------------------------------------------------------------------------
# Penalty
# --------------------------------------------------------------------------


def penalty_from_violations(
    length: float,
    violations: Mapping[str, float],
    config: EvalConfig,
) -> float:
    """Infeasibility penalty P(x) from spec.md section 7.

    P(x) = (L_max + 1000.0) + sum_k w_k * violation_k + 0.01 * length

    Parameters
    ----------
    length : float
        Total moving-link length 2a + 2b in mm.
    violations : Mapping[str, float]
        Partitioned violation terms, each >= 0. Keys must match
        EvalConfig.violation_weights exactly.
    config : EvalConfig
        Supplies l_max and violation_weights.

    Returns
    -------
    float
        A value greater than config.l_max, so no infeasible candidate can
        beat a feasible design.

    Raises
    ------
    ValueError
        For an unknown key, a negative violation term, or a non-finite value.
    """
    if not isinstance(violations, Mapping):
        raise ValueError(f"violations must be a mapping, got {type(violations).__name__}")
    keys = set(violations)
    expected = set(VIOLATION_KEYS)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise ValueError(
            f"violations keys must be exactly {VIOLATION_KEYS}; "
            f"missing={missing} unexpected={extra}"
        )
    weighted = 0.0
    for name in VIOLATION_KEYS:
        value = float(violations[name])
        if not np.isfinite(value):
            raise ValueError(f"violations[{name!r}] must be finite, got {violations[name]!r}")
        if value < 0.0:
            raise ValueError(
                f"violations[{name!r}] must be non-negative, got {violations[name]!r}"
            )
        weighted += float(config.violation_weights[name]) * value
    return (config.l_max + 1000.0) + weighted + 0.01 * float(length)


def residual_violation(
    fk_residuals: np.ndarray,
    loop_residuals: np.ndarray,
    fk_tol_mm: float,
    loop_tol_mm: float,
) -> float:
    """Excess of the FK and loop residuals above their tolerances.

    A residual at the tolerance passes; only the excess is charged. See
    spec.md section 6.5 and the residual row of section 7.1.

    Parameters
    ----------
    fk_residuals : (N,) float64
        Per-sample |P_FK - P_target| in mm.
    loop_residuals : (N,) float64
        Per-sample loop-closure residual in mm.
    fk_tol_mm, loop_tol_mm : float
        Inclusive tolerances in mm.

    Returns
    -------
    float
        Sum over samples of both excesses, in mm.
    """
    fk = np.asarray(fk_residuals, dtype=np.float64)
    loop = np.asarray(loop_residuals, dtype=np.float64)
    excess = np.maximum(0.0, fk - float(fk_tol_mm)) + np.maximum(
        0.0, loop - float(loop_tol_mm)
    )
    return float(np.sum(excess))


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def _empty_report(
    params: MechanismParams,
    config: EvalConfig,
    violations: dict[str, float],
) -> PathEvalReport:
    """Build the report of a path that produced no sample at all."""
    length = params.total_length
    reasons = tuple(sorted(name for name, value in violations.items() if value > 0.0))
    penalty = penalty_from_violations(length, violations, config)
    return PathEvalReport(
        feasible=False,
        length=length,
        objective=penalty,
        penalty=penalty,
        rejection_reasons=reasons,
        violations=dict(violations),
        valid=np.zeros(0, dtype=bool),
        sigma_fk=np.zeros(0, dtype=np.int8),
        q=np.zeros((0, 2), dtype=np.float64),
        q_wrapped=np.zeros((0, 2), dtype=np.float64),
        p=np.zeros((0, 2), dtype=np.float64),
        p_target=np.zeros((0, 2), dtype=np.float64),
        mu1=np.zeros(0, dtype=np.float64),
        mu2=np.zeros(0, dtype=np.float64),
        det_A=np.zeros(0, dtype=np.float64),
        det_B=np.zeros(0, dtype=np.float64),
        max_fk_residual=float("nan"),
        max_loop_residual=float("nan"),
        max_step_deg=float("nan"),
        boundary_step_deg=None,
        mode_mismatch_samples=0,
    )


def _evaluate(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    spacing_mm: float,
) -> PathEvalReport:
    """Score one design along the path resampled at spacing_mm."""
    samples, _total = resample_path(path, spacing_mm)
    n = int(samples.shape[0])

    a = float(params.a)
    b = float(params.b)
    d = float(params.d)
    sigma_left, sigma_right = int(config.mode[0]), int(config.mode[1])

    bounds = config.bounds_array
    x = params.as_array()
    violations: dict[str, float] = {key: 0.0 for key in VIOLATION_KEYS}
    violations["bounds"] = float(
        np.sum(np.maximum(0.0, bounds[:, 0] - x) + np.maximum(0.0, x - bounds[:, 1]))
    )

    if n == 0:
        # A zero-length path is degenerate: infeasible, no exception.
        violations["degenerate"] = 1.0
        return _empty_report(params, config, violations)

    # --- inverse kinematics of the requested mode, sample by sample --------
    knees_left, status_left, dist_left = chain_knees(
        samples, params.base_left, a, b, sigma_left
    )
    knees_right, status_right, dist_right = chain_knees(
        samples, params.base_right, a, b, sigma_right
    )

    # A chain offers the requested sign when it is an ordinary pair of
    # circles, or when it is tangent and the sign is the conventional +1.
    branch_left = (status_left == _STATUS_OK) | (
        (status_left == _STATUS_TANGENT) & (sigma_left == +1)
    )
    branch_right = (status_right == _STATUS_OK) | (
        (status_right == _STATUS_TANGENT) & (sigma_right == +1)
    )
    mode_exists = branch_left & branch_right

    # A tangent chain asking for the -1 sign has no configuration.
    mode_missing = ((status_left == _STATUS_TANGENT) & (sigma_left == -1)) | (
        (status_right == _STATUS_TANGENT) & (sigma_right == -1)
    )
    violations["mode"] = float(np.count_nonzero(mode_missing))

    # Reach: the excess beyond the annulus that a chain can reach.
    reach_left = np.maximum(0.0, dist_left - (a + b) - TOL) + np.maximum(
        0.0, abs(a - b) - dist_left - TOL
    )
    reach_right = np.maximum(0.0, dist_right - (a + b) - TOL) + np.maximum(
        0.0, abs(a - b) - dist_right - TOL
    )
    violations["reach"] = float(np.sum(reach_left) + np.sum(reach_right))

    ik_degenerate = (status_left == _STATUS_DEGENERATE) | (
        status_right == _STATUS_DEGENERATE
    )

    # --- tracked joint angles --------------------------------------------
    q_wrapped = np.full((n, 2), np.nan, dtype=np.float64)
    angles = wrap_to_pi(
        np.column_stack(
            (
                np.arctan2(knees_left[:, 1], knees_left[:, 0]),
                np.arctan2(knees_right[:, 1], knees_right[:, 0] - d),
            )
        )
    )
    q_wrapped[mode_exists] = angles[mode_exists]

    # --- forward kinematics reconstruction -------------------------------
    valid = np.zeros(n, dtype=bool)
    sigma_fk = np.zeros(n, dtype=np.int8)
    p_track = np.full((n, 2), np.nan, dtype=np.float64)
    mu1 = np.full(n, np.nan, dtype=np.float64)
    mu2 = np.full(n, np.nan, dtype=np.float64)
    det_a = np.full(n, np.nan, dtype=np.float64)
    det_b = np.full(n, np.nan, dtype=np.float64)

    fk_degenerate = np.zeros(n, dtype=bool)
    fk_residual = np.full(n, np.nan, dtype=np.float64)
    loop_residual = np.full(n, np.nan, dtype=np.float64)

    candidate_index = np.flatnonzero(mode_exists)
    if candidate_index.size:
        q_candidate = q_wrapped[candidate_index]
        target = samples[candidate_index]
        roots, signs, _fk_valid, degenerate = fk_roots_batch(q_candidate, params)

        knee_e = np.column_stack(
            (a * np.cos(q_candidate[:, 0]), a * np.sin(q_candidate[:, 0]))
        )
        knee_f = np.column_stack(
            (d + a * np.cos(q_candidate[:, 1]), a * np.sin(q_candidate[:, 1]))
        )
        # The branch label of the tracked geometry, +1 at exact collinearity.
        cross = (knee_f[:, 0] - knee_e[:, 0]) * (target[:, 1] - knee_e[:, 1]) - (
            knee_f[:, 1] - knee_e[:, 1]
        ) * (target[:, 0] - knee_e[:, 0])
        sigma_star = np.where(cross > 0.0, 1, np.where(cross < 0.0, -1, 1)).astype(
            np.int8
        )

        foot = np.where(sigma_star[:, None] == +1, roots[:, 1, :], roots[:, 0, :])
        has_root = np.where(sigma_star == +1, signs[:, 1] == +1, signs[:, 0] == -1)
        sample_valid = has_root & ~degenerate

        index = candidate_index[sample_valid]
        valid[index] = True
        sigma_fk[index] = sigma_star[sample_valid]
        p_track[index] = foot[sample_valid]
        fk_degenerate[index] = degenerate[sample_valid]

        if index.size:
            q_valid = q_wrapped[index]
            p_valid = p_track[index]
            mu1_valid, mu2_valid, det_a_valid, det_b_valid = margins_batch(
                q_valid, params, p_valid
            )
            mu1[index] = mu1_valid
            mu2[index] = mu2_valid
            det_a[index] = det_a_valid
            det_b[index] = det_b_valid

            knee_e_valid = np.column_stack(
                (a * np.cos(q_valid[:, 0]), a * np.sin(q_valid[:, 0]))
            )
            knee_f_valid = np.column_stack(
                (d + a * np.cos(q_valid[:, 1]), a * np.sin(q_valid[:, 1]))
            )
            fk_residual[index] = np.linalg.norm(p_valid - samples[index], axis=1)
            loop_residual[index] = np.maximum(
                np.abs(np.linalg.norm(p_valid - knee_e_valid, axis=1) - b),
                np.abs(np.linalg.norm(p_valid - knee_f_valid, axis=1) - b),
            )

    degenerate_samples = ik_degenerate | fk_degenerate
    violations["degenerate"] = float(np.count_nonzero(degenerate_samples))

    # --- margin ------------------------------------------------------------
    margin_violation = 0.0
    if np.any(valid):
        margin_violation += float(
            np.sum(np.maximum(0.0, config.mu1_min - mu1[valid]))
            + np.sum(np.maximum(0.0, config.mu2_min - mu2[valid]))
        )
    # A degenerate sample is invalid with mu1 = mu2 = 0, which fails the
    # margin thresholds by their full amount.
    margin_violation += float(np.count_nonzero(degenerate_samples)) * (
        config.mu1_min + config.mu2_min
    )
    violations["margin"] = margin_violation

    # --- joint limits ------------------------------------------------------
    limits_violation = 0.0
    if config.joint_limits_rad is not None and np.any(valid):
        low, high = config.joint_limits_rad
        angles_valid = q_wrapped[valid]
        limits_violation = float(
            np.sum(
                np.maximum(0.0, low - angles_valid)
                + np.maximum(0.0, angles_valid - high)
            )
        )
    violations["limits"] = limits_violation

    # --- residuals ---------------------------------------------------------
    violations["residual"] = residual_violation(
        fk_residual[valid],
        loop_residual[valid],
        config.fk_residual_tol_mm,
        config.loop_residual_tol_mm,
    )

    # --- continuity --------------------------------------------------------
    step_rad = np.full(max(n - 1, 0), np.nan, dtype=np.float64)
    pair = valid[:-1] & valid[1:]
    if np.any(pair):
        index = np.flatnonzero(pair)
        difference = angle_diff(q_wrapped[index + 1], q_wrapped[index])
        step_rad[index] = np.max(np.abs(difference), axis=1)
    finite_steps = step_rad[np.isfinite(step_rad)]
    if finite_steps.size:
        max_step = float(np.max(finite_steps))
        max_step_deg = float(np.rad2deg(max_step))
        continuity_violation = float(
            np.sum(np.maximum(0.0, finite_steps - config.max_step_rad))
        )
    else:
        max_step = float("nan")
        max_step_deg = float("nan")
        continuity_violation = 0.0

    boundary_step_deg: float | None = None
    if path.closed and n >= 2 and bool(valid[0]) and bool(valid[-1]):
        boundary_difference = angle_diff(q_wrapped[0], q_wrapped[-1])
        boundary_step = float(np.max(np.abs(boundary_difference)))
        boundary_step_deg = float(np.rad2deg(boundary_step))
        if np.isfinite(max_step):
            continuity_violation += max(0.0, boundary_step - config.max_step_rad)
    violations["continuity"] = continuity_violation

    # --- unwrapped tracking angles ----------------------------------------
    q = np.full((n, 2), np.nan, dtype=np.float64)
    tracked = np.flatnonzero(valid)
    if tracked.size:
        sequence = q_wrapped[tracked]
        if sequence.shape[0] > 1:
            offsets = np.concatenate(
                (
                    np.zeros((1, 2), dtype=np.float64),
                    np.cumsum(angle_diff(sequence[1:], sequence[:-1]), axis=0),
                )
            )
            sequence = sequence[0] + offsets
        q[tracked] = sequence

    # --- mode bookkeeping --------------------------------------------------
    mode_mismatch = 0
    if np.any(valid):
        index = np.flatnonzero(valid)
        target = samples[index]
        knee_e = np.column_stack(
            (a * np.cos(q_wrapped[index, 0]), a * np.sin(q_wrapped[index, 0]))
        )
        knee_f = np.column_stack(
            (
                d + a * np.cos(q_wrapped[index, 1]),
                a * np.sin(q_wrapped[index, 1]),
            )
        )
        sign_left = np.sign(
            target[:, 0] * knee_e[:, 1] - target[:, 1] * knee_e[:, 0]
        )
        sign_right = np.sign(
            (target[:, 0] - d) * knee_f[:, 1] - target[:, 1] * (knee_f[:, 0] - d)
        )
        sign_left = np.where(sign_left == 0.0, 1.0, sign_left)
        sign_right = np.where(sign_right == 0.0, 1.0, sign_right)
        mismatch = (sign_left != sigma_left) | (sign_right != sigma_right)
        mode_mismatch = int(np.count_nonzero(mismatch))

    # --- verdict -----------------------------------------------------------
    reasons = tuple(sorted(name for name, value in violations.items() if value > 0.0))
    length = params.total_length
    feasible = not reasons
    if feasible:
        penalty = 0.0
        objective = length
    else:
        penalty = penalty_from_violations(length, violations, config)
        objective = penalty

    if np.any(valid):
        max_fk_residual = float(np.max(fk_residual[valid]))
        max_loop_residual = float(np.max(loop_residual[valid]))
    else:
        max_fk_residual = float("nan")
        max_loop_residual = float("nan")

    return PathEvalReport(
        feasible=feasible,
        length=length,
        objective=objective,
        penalty=penalty,
        rejection_reasons=reasons,
        violations=dict(violations),
        valid=valid,
        sigma_fk=sigma_fk,
        q=q,
        q_wrapped=q_wrapped,
        p=p_track,
        p_target=samples,
        mu1=mu1,
        mu2=mu2,
        det_A=det_a,
        det_B=det_b,
        max_fk_residual=max_fk_residual,
        max_loop_residual=max_loop_residual,
        max_step_deg=max_step_deg,
        boundary_step_deg=boundary_step_deg,
        mode_mismatch_samples=mode_mismatch,
    )


def evaluate_design(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
) -> PathEvalReport:
    """Evaluate one candidate design against the task path.

    Resamples the path, tracks the requested working mode, checks joint
    limits on the wrapped angles, computes singularity margins, runs the FK
    reconstruction check, and returns either the length objective or the
    partitioned penalty.

    Parameters
    ----------
    params : MechanismParams
        Candidate link dimensions.
    path : TaskPath
        Target foot path.
    config : EvalConfig
        Bounds, mode, thresholds, and weights.

    Returns
    -------
    PathEvalReport
        q and q_wrapped are (N, 2) float64 in radians. p and p_target are
        (N, 2) float64 in mm. mu1, mu2, det_A, det_B are (N,) float64. valid
        is (N,) bool and sigma_fk is (N,) int8. Float arrays hold np.nan at
        invalid samples. objective equals length when feasible and penalty
        otherwise. A degenerate path returns an infeasible report with reason
        degenerate and no exception.
    """
    return _evaluate(params, path, config, config.sample_spacing_mm)


def verify_design(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    density_factor: float | None = None,
) -> PathEvalReport:
    """Re-evaluate a design at denser arc-length sampling.

    Parameters
    ----------
    params : MechanismParams
        Candidate link dimensions.
    path : TaskPath
        Target foot path.
    config : EvalConfig
        Evaluation settings.
    density_factor : float or None
        Sampling multiplier. Defaults to config.verify_density_factor (5x).
        The effective spacing is sample_spacing_mm / density_factor.

    Returns
    -------
    PathEvalReport
        Same array contract as evaluate_design, with a larger N.
    """
    factor = (
        config.verify_density_factor if density_factor is None else float(density_factor)
    )
    if not np.isfinite(factor) or factor < 1.0:
        raise ValueError(f"density_factor must be finite and >= 1, got {factor!r}")
    return _evaluate(params, path, config, config.sample_spacing_mm / factor)

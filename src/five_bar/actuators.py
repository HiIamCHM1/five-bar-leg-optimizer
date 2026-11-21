"""Headless quasi-static actuator requirement evaluation.

This module answers one question about a leg design: on the *exact* samples
of a walking cycle, does the output-side speed and torque of each joint stay
inside the datasheet of its actuator?

The equations live in ``leg_suite_spec.md``:

* section 6.1 reconstructs the pose of every sample and rejects a bad one;
* section 6.2 defines the foot-hinge matrices ``A_P`` and ``B_P``;
* section 6.3 defines the toe-tip matrices ``A_T`` and ``B_T``;
* section 6.4 gates the singular samples;
* section 6.5 differentiates the pose exactly;
* section 7.2 checks the instantaneous speed and the torque at that speed;
* section 7.3 checks the RMS and the static continuous torque;
* section 7.4 orders the verdicts and section 7.5 fixes the finding codes.

Two honest limits are part of the contract and travel with every report:
the foot loads are *assumed* static or quasi-static loads rather than
dynamic walking forces, and the link-inertia torques are excluded.  The
torque-speed envelope is a conservative two-quadrant rule, so the same
positive torque allowance covers motoring and braking and regenerative
braking is not modelled.

Nothing here imports Qt, so the whole module runs on a machine with no
display.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .extended import ExtendedLinkParams, extended_ik
from .leg_types import (
    ActuatorCaseReport,
    ActuatorEvalConfig,
    ActuatorEvalReport,
    ActuatorFinding,
    ActuatorSpec,
    ActuatorSpecs,
    AssumedLoadCase,
    CycleKinematics,
    JointName,
    WalkingCycle,
)

__all__ = ["LEFT_BRANCH_CONVENTION", "evaluate_actuator_requirements"]

#: The branch convention of this module. The left chain is inverted on the
#: *toe tip* T, so its sign follows ``(T - A) x (E - A)`` and not the
#: foot-based convention of the original five-bar.
LEFT_BRANCH_CONVENTION = "extended_target_T"

#: The private geometry tolerance on the effective shin length, in mm. It is
#: a length, so it is deliberately not the dimensionless singularity
#: tolerance of the configuration.
_GEOMETRY_TOLERANCE_MM = 1e-9

#: The private tolerance on the mount spacing comparison, in mm.
_MOUNT_TOLERANCE_MM = 1e-9

#: The two joints, in the column order of every per-joint array.
_JOINTS: tuple[JointName, JointName] = ("Left", "Right")


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------


def _branch_sign(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The branch sign of a chain, from the cross product of two vectors.

    A collinear pair carries the ``+1`` convention, the same one the forward
    kinematics uses for a tangent chain.

    Parameters
    ----------
    first : (N, 2) float64
        The vector from the base pivot to the target.
    second : (N, 2) float64
        The vector from the base pivot to the knee.

    Returns
    -------
    (N,) int8
        The sign of ``first x second``, ``+1`` when the pair is collinear.
    """
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    return np.where(cross > 0.0, 1, np.where(cross < 0.0, -1, 1)).astype(np.int8)


def _toe_tip_matrices(
    params: ExtendedLinkParams,
    q: np.ndarray,
    knees_e: np.ndarray,
    knees_f: np.ndarray,
    feet: np.ndarray,
    tips: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the toe-tip matrices of spec section 6.3.

    At a zero toe the two matrices reduce exactly to the foot-hinge pair
    ``A_P`` and ``B_P``, because ``kappa`` vanishes, ``b_eff`` collapses onto
    ``b_l``, and ``w`` collapses onto ``u_l``.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design.
    q : (N, 2) float64
        The actuated angles in radians.
    knees_e : (N, 2) float64
        The left knees in mm.
    knees_f : (N, 2) float64
        The right knees in mm.
    feet : (N, 2) float64
        The shared feet in mm.
    tips : (N, 2) float64
        The toe tips in mm.

    Returns
    -------
    tuple of (N, 2, 2) float64
        The matrices ``A_T`` and ``B_T``.
    """
    count = int(q.shape[0])
    delta = params.delta_rad

    to_e = tips - knees_e
    to_p = feet - knees_e
    to_f = feet - knees_f

    psi_l = np.arctan2(to_e[:, 1], to_e[:, 0])
    phi_l = np.arctan2(to_p[:, 1], to_p[:, 0])
    phi_r = np.arctan2(to_f[:, 1], to_f[:, 0])

    w = to_e / params.b_eff
    u_r = to_f / params.b_r

    n_w = np.column_stack((-w[:, 1], w[:, 0]))
    n_toe = np.column_stack((-np.sin(phi_l + delta), np.cos(phi_l + delta)))
    kappa = params.toe_length_mm * np.einsum("ij,ij->i", u_r, n_toe) / params.b_eff

    a_matrix = np.empty((count, 2, 2), dtype=np.float64)
    a_matrix[:, 0, :] = w
    a_matrix[:, 1, :] = u_r - kappa[:, None] * n_w

    b_matrix = np.zeros((count, 2, 2), dtype=np.float64)
    b_matrix[:, 0, 0] = params.a_l * np.sin(psi_l - q[:, 0])
    b_matrix[:, 1, 0] = -kappa * params.a_l * np.cos(psi_l - q[:, 0])
    b_matrix[:, 1, 1] = params.a_r * np.sin(phi_r - q[:, 1])
    return a_matrix, b_matrix


def _determinants(matrices: np.ndarray) -> np.ndarray:
    """The determinant of every (N, 2, 2) stack.

    Parameters
    ----------
    matrices : (N, 2, 2) float64
        The matrix stack.

    Returns
    -------
    (N,) float64
        The determinants.
    """
    return matrices[:, 0, 0] * matrices[:, 1, 1] - matrices[:, 0, 1] * matrices[:, 1, 0]


def _available_torque(spec: ActuatorSpec, omega: np.ndarray) -> np.ndarray:
    """The torque available at a speed, or the tightest known upper bound.

    A complete datasheet gives the full envelope
    ``min(peak, stall * max(0, 1 - omega/no_load))``.  An incomplete one
    still gives a *necessary* upper bound, which can prove a failure but
    never a sufficiency.

    Parameters
    ----------
    spec : ActuatorSpec
        The output-side datasheet of one joint.
    omega : (N,) float64
        The absolute output shaft speeds in rad/s.

    Returns
    -------
    (N,) float64
        The available torque in N*m, NaN where no bound is known.
    """
    stall = spec.stall_torque_nm
    peak = spec.peak_torque_nm
    no_load = spec.no_load_speed_rad_s

    bounds: list[np.ndarray] = []
    if stall is not None:
        bounds.append(np.full(omega.shape, float(stall)))
    if peak is not None:
        bounds.append(np.full(omega.shape, float(peak)))
    if stall is not None and no_load is not None:
        bounds.append(stall * np.maximum(0.0, 1.0 - omega / no_load))
    if not bounds:
        return np.full(omega.shape, np.nan)

    available = np.minimum.reduce(bounds)
    return np.where(np.isfinite(omega), available, np.nan)


def _phase_label(cycle: WalkingCycle, index: int) -> str:
    """The human phase name of one sample, with a hyphen instead of an underscore.

    Parameters
    ----------
    cycle : WalkingCycle
        The evaluated cycle.
    index : int
        The sample index.

    Returns
    -------
    str
        The phase name, for example ``mid-stance``.
    """
    return str(cycle.phase_name[index]).replace("_", "-")


def _number(value: float) -> str:
    """A compact decimal rendering of a number, for the finding messages.

    Parameters
    ----------
    value : float
        The number.

    Returns
    -------
    str
        The rendered number.
    """
    return f"{float(value):.6g}"


@dataclass(frozen=True, slots=True)
class _PoseReconstruction:
    """The reconstructed pose of every cycle sample, and the gates on it.

    Attributes
    ----------
    knees_e, knees_f : (N, 2) float64
        The knees in mm.
    feet, tips : (N, 2) float64
        The shared foot and the toe tip in mm.
    angles : (N, 2) float64
        The actuated angles in radians.
    a_matrix, b_matrix : (N, 2, 2) float64
        The toe-tip matrices of spec section 6.3.
    mu_a, mu_b : (N,) float64
        The dimensionless singularity margins of spec section 6.4.
    residual : (N,) float64
        The worst loop residual of every sample, in mm.
    valid : (N,) bool
        True where the sample passed every gate.
    finite, branch_ok, residual_ok : (N,) bool
        The individual gates, kept apart so a failure can be named.
    status_left, status_right : (N,) int8
        The chain status of the inverse kinematics.
    left_sign, right_sign : (N,) int8
        The reconstructed branch signs.
    """

    knees_e: np.ndarray
    knees_f: np.ndarray
    feet: np.ndarray
    tips: np.ndarray
    angles: np.ndarray
    a_matrix: np.ndarray
    b_matrix: np.ndarray
    mu_a: np.ndarray
    mu_b: np.ndarray
    residual: np.ndarray
    valid: np.ndarray
    finite: np.ndarray
    branch_ok: np.ndarray
    residual_ok: np.ndarray
    status_left: np.ndarray
    status_right: np.ndarray
    left_sign: np.ndarray
    right_sign: np.ndarray


def _reconstruct_poses(
    params: ExtendedLinkParams,
    cycle: WalkingCycle,
    settings: ActuatorEvalConfig,
    mode: tuple[int, int],
) -> _PoseReconstruction:
    """Reconstruct the pose of every sample and gate it.

    The gates are the ones of spec section 6.1: a finite pose, the
    requested branch, and the loop residuals. The singularity gate of
    section 6.4 is applied on top of them.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design.
    cycle : WalkingCycle
        The cycle, with the exact analytical samples.
    settings : ActuatorEvalConfig
        The evaluation configuration.
    mode : tuple[int, int]
        The working mode.

    Returns
    -------
    _PoseReconstruction
        The poses and the gates.
    """
    tolerance = float(settings.loop_residual_tolerance_mm)
    ik = extended_ik(params, cycle.p_mm, mode)
    knees_e = np.asarray(ik["E"], dtype=np.float64)
    knees_f = np.asarray(ik["F"], dtype=np.float64)
    feet = np.asarray(ik["P"], dtype=np.float64)
    tips = np.asarray(ik["T"], dtype=np.float64)
    angles = np.asarray(ik["q"], dtype=np.float64)
    status_left = np.asarray(ik["status_left"], dtype=np.int8)
    status_right = np.asarray(ik["status_right"], dtype=np.int8)

    finite = (
        np.all(np.isfinite(angles), axis=1)
        & np.all(np.isfinite(knees_e), axis=1)
        & np.all(np.isfinite(knees_f), axis=1)
        & np.all(np.isfinite(feet), axis=1)
        & np.all(np.isfinite(tips), axis=1)
    )

    # The left chain is inverted on the toe tip, so its branch sign follows
    # (T - A) x (E - A). The right chain still works on the foot.
    left_sign = _branch_sign(tips - params.base_left, knees_e - params.base_left)
    right_sign = _branch_sign(feet - params.base_right, knees_f - params.base_right)
    branch_ok = (left_sign == int(mode[0])) & (right_sign == int(mode[1]))

    with np.errstate(invalid="ignore"):
        residual_foot_left = np.abs(np.linalg.norm(feet - knees_e, axis=1) - params.b_l)
        residual_foot_right = np.abs(np.linalg.norm(feet - knees_f, axis=1) - params.b_r)
        residual_toe = np.abs(np.linalg.norm(tips - feet, axis=1) - params.toe_length_mm)
        residual_shin = np.abs(np.linalg.norm(tips - knees_e, axis=1) - params.b_eff)
        residual_target = np.linalg.norm(tips - cycle.p_mm, axis=1)
    residual = np.maximum.reduce(
        [
            residual_foot_left,
            residual_foot_right,
            residual_toe,
            residual_shin,
            residual_target,
        ]
    )
    residual_ok = residual <= tolerance

    with np.errstate(invalid="ignore", divide="ignore"):
        a_matrix, b_matrix = _toe_tip_matrices(
            params, angles, knees_e, knees_f, feet, tips
        )
        scale = np.array([1.0 / params.a_l, 1.0 / params.a_r], dtype=np.float64)
        # mu_A and mu_B are the dimensionless singularity margins of spec
        # section 6.4, so both are magnitudes. They are what the report
        # carries in det_a and det_b_normalized.
        mu_a = np.abs(_determinants(a_matrix))
        mu_b = np.abs(_determinants(b_matrix * scale))
    singular = (mu_a <= settings.singularity_tolerance) | (
        mu_b <= settings.singularity_tolerance
    )
    singular = singular | ~np.isfinite(mu_a) | ~np.isfinite(mu_b)

    return _PoseReconstruction(
        knees_e=knees_e,
        knees_f=knees_f,
        feet=feet,
        tips=tips,
        angles=angles,
        a_matrix=a_matrix,
        b_matrix=b_matrix,
        mu_a=mu_a,
        mu_b=mu_b,
        residual=residual,
        valid=finite & branch_ok & residual_ok & ~singular,
        finite=finite,
        branch_ok=branch_ok,
        residual_ok=residual_ok,
        status_left=status_left,
        status_right=status_right,
        left_sign=left_sign,
        right_sign=right_sign,
    )


# --------------------------------------------------------------------------
# Report builders
# --------------------------------------------------------------------------


def _blank_kinematics(count: int) -> CycleKinematics:
    """The kinematics of a cycle that could not be evaluated at all.

    Parameters
    ----------
    count : int
        The number of samples.

    Returns
    -------
    CycleKinematics
        Every array filled with NaN and every sample marked invalid.
    """
    return CycleKinematics(
        valid=np.zeros(count, dtype=bool),
        q_rad=np.full((count, 2), np.nan),
        q_dot_rad_s=np.full((count, 2), np.nan),
        jacobian_m_rad=np.full((count, 2, 2), np.nan),
        a_matrix=np.full((count, 2, 2), np.nan),
        b_matrix=np.full((count, 2, 2), np.nan),
        knee_e_mm=np.full((count, 2), np.nan),
        knee_f_mm=np.full((count, 2), np.nan),
        foot_p_mm=np.full((count, 2), np.nan),
        toe_t_mm=np.full((count, 2), np.nan),
        det_a=np.full(count, np.nan),
        det_b_normalized=np.full(count, np.nan),
    )


def _blank_case_report(case: AssumedLoadCase, count: int) -> ActuatorCaseReport:
    """The case report of a cycle that could not be evaluated.

    Parameters
    ----------
    case : AssumedLoadCase
        The load case.
    count : int
        The number of samples.

    Returns
    -------
    ActuatorCaseReport
        Every observation filled with NaN.
    """
    return ActuatorCaseReport(
        load_case=case,
        verdict="fail",
        torque_nm=np.full((count, 2), np.nan),
        available_torque_nm=np.full((count, 2), np.nan),
        rms_torque_nm=np.full(2, np.nan),
        static_torque_nm=np.full(2, np.nan) if case.is_static else None,
        max_speed_rad_s=np.full(2, np.nan),
        torque_speed_utilization=np.full(2, np.nan),
        speed_utilization=np.full(2, np.nan),
        continuous_utilization=np.full(2, np.nan),
        findings=(),
    )


def _infeasible_report(
    params: ExtendedLinkParams,
    cycle: WalkingCycle,
    actuator_specs: ActuatorSpecs,
    settings: ActuatorEvalConfig,
    cases: Sequence[AssumedLoadCase],
    findings: Sequence[ActuatorFinding],
) -> ActuatorEvalReport:
    """Build a report of a cycle that no sample of which could be verified.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design.
    cycle : WalkingCycle
        The evaluated cycle.
    actuator_specs : ActuatorSpecs
        The output-side datasheets.
    settings : ActuatorEvalConfig
        The evaluation configuration.
    cases : Sequence[AssumedLoadCase]
        The requested load cases.
    findings : Sequence[ActuatorFinding]
        The kinematic findings.

    Returns
    -------
    ActuatorEvalReport
        The report, with the verdict ``fail`` and no verified observation.
    """
    count = cycle.n_samples
    return ActuatorEvalReport(
        params=params,
        cycle=cycle,
        actuator_specs=actuator_specs,
        working_mode=settings.working_mode,
        left_branch_convention=LEFT_BRANCH_CONVENTION,
        status="kinematically_infeasible",
        verdict="fail",
        kinematics=_blank_kinematics(count),
        case_reports=tuple(_blank_case_report(case, count) for case in cases),
        findings=tuple(findings),
    )


# --------------------------------------------------------------------------
# The evaluation
# --------------------------------------------------------------------------


def evaluate_actuator_requirements(
    params: ExtendedLinkParams,
    cycle: WalkingCycle,
    load_cases: Sequence[AssumedLoadCase],
    actuator_specs: ActuatorSpecs,
    config: ActuatorEvalConfig | None = None,
) -> ActuatorEvalReport:
    """Evaluate output-side speed and torque limits on exact cycle samples.

    The cycle is never resampled and the derivatives are never replaced by
    finite differences: every pose comes from ``extended_ik`` and every
    velocity comes from the analytical ``v_mm_s`` of the cycle.

    A single unreachable, ambiguous, residual-exceeding, degenerate, or
    singular sample makes the whole report ``kinematically_infeasible`` and
    ``fail``.  Nothing is skipped, and no observation is presented as
    verified data when the geometry could not be reconstructed.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design under test.
    cycle : WalkingCycle
        The cycle, with the exact analytical samples.
    load_cases : Sequence[AssumedLoadCase]
        The assumed load cases. At least one is required.
    actuator_specs : ActuatorSpecs
        The output-side datasheet of each joint.
    config : ActuatorEvalConfig or None
        The evaluation configuration. None resolves to
        ``ActuatorEvalConfig()``.

    Returns
    -------
    ActuatorEvalReport
        The verdict of the design against every load case.

    Raises
    ------
    ValueError
        When no load case is supplied.
    """
    settings = ActuatorEvalConfig() if config is None else config
    cases = tuple(load_cases)
    if not cases:
        raise ValueError("at least one assumed load case is required")

    mode = settings.working_mode
    count = cycle.n_samples
    tolerance = float(settings.loop_residual_tolerance_mm)

    # --- the design has to be invertible at all ----------------------------
    if params.b_eff <= _GEOMETRY_TOLERANCE_MM:
        return _infeasible_report(
            params,
            cycle,
            actuator_specs,
            settings,
            cases,
            [
                ActuatorFinding(
                    code="degenerate_toe",
                    verdict="fail",
                    load_case=cases[0].name,
                    joint="Both",
                    message=(
                        "Both joints · design geometry · degenerate rigid toe: the "
                        f"effective shin length b_eff = {_number(params.b_eff)} mm is "
                        "not a usable length, so the toe tip cannot be inverted"
                    ),
                    observed=float(params.b_eff),
                    limit=_GEOMETRY_TOLERANCE_MM,
                    unit="mm",
                )
            ],
        )

    mount = cycle.mount
    if mount is not None and abs(params.d - mount.distance) > _MOUNT_TOLERANCE_MM:
        return _infeasible_report(
            params,
            cycle,
            actuator_specs,
            settings,
            cases,
            [
                ActuatorFinding(
                    code="mount_spacing",
                    verdict="fail",
                    load_case=cases[0].name,
                    joint="Both",
                    message=(
                        "Both joints · design geometry · mount spacing mismatch: the "
                        f"design spacing d = {_number(params.d)} mm does not match the "
                        f"mount spacing {_number(mount.distance)} mm"
                    ),
                    observed=float(params.d),
                    limit=float(mount.distance),
                    unit="mm",
                )
            ],
        )

    # --- pose reconstruction ------------------------------------------------
    pose = _reconstruct_poses(params, cycle, settings, mode)
    valid = pose.valid

    # --- the exact differential arrays --------------------------------------
    q_dot = np.full((count, 2), np.nan)
    jacobian = np.full((count, 2, 2), np.nan)
    tracked = np.flatnonzero(valid)
    if tracked.size:
        a_valid = pose.a_matrix[tracked]
        b_valid = pose.b_matrix[tracked]
        # The right-hand side keeps its trailing axis, so NumPy reads it as a
        # stack of column vectors and solves every sample on its own.
        rhs = a_valid @ cycle.v_mm_s[tracked][:, :, None]
        q_dot[tracked] = np.linalg.solve(b_valid, rhs)[:, :, 0]
        # The 1e-3 factor turns the millimetre-per-radian map into the
        # metre-per-radian map the torque contract needs.
        jacobian[tracked] = 1e-3 * np.linalg.solve(a_valid, b_valid)

    kinematics = CycleKinematics(
        valid=valid,
        q_rad=pose.angles,
        q_dot_rad_s=q_dot,
        jacobian_m_rad=jacobian,
        a_matrix=pose.a_matrix,
        b_matrix=pose.b_matrix,
        knee_e_mm=pose.knees_e,
        knee_f_mm=pose.knees_f,
        foot_p_mm=pose.feet,
        toe_t_mm=pose.tips,
        det_a=pose.mu_a,
        det_b_normalized=pose.mu_b,
    )

    # --- the kinematic findings ---------------------------------------------
    kinematic_findings: list[ActuatorFinding] = []
    for index in np.flatnonzero(~valid):
        index = int(index)
        phase = _phase_label(cycle, index)
        moment = float(cycle.t_s[index])
        context = f"Both joints · {phase} · {moment:.2f} s · "
        if not pose.finite[index]:
            if int(pose.status_left[index]) == 1 or int(pose.status_right[index]) == 1:
                code = "unreachable"
                message = (
                    context
                    + f"the target is unreachable in mode {mode}, so the pose does "
                    "not exist"
                )
            elif int(pose.status_left[index]) == 3 or int(pose.status_right[index]) == 3:
                code = "degenerate"
                message = (
                    context
                    + "the chain degenerates at this target, so the pose does not exist"
                )
            else:
                code = "branch_unavailable"
                message = (
                    context
                    + f"the requested branch {mode} does not exist at this target"
                )
        elif not pose.branch_ok[index]:
            code = "branch_mismatch"
            message = (
                context
                + f"the reconstructed branch (left {int(pose.left_sign[index])}, right "
                f"{int(pose.right_sign[index])}) does not match the working mode {mode}"
            )
        elif not pose.residual_ok[index]:
            code = "loop_residual"
            message = (
                context
                + f"the loop residual {_number(pose.residual[index])} mm exceeds the "
                f"tolerance {_number(tolerance)} mm"
            )
        else:
            code = "singular"
            message = (
                context
                + f"the pose is singular (mu_A = {_number(pose.mu_a[index])}, "
                f"mu_B = {_number(pose.mu_b[index])}, tolerance "
                f"{_number(settings.singularity_tolerance)}), so the differential "
                "kinematics do not exist"
            )
        kinematic_findings.append(
            ActuatorFinding(
                code=code,
                verdict="fail",
                load_case=cases[0].name,
                joint="Both",
                message=message,
                sample_index=index,
                time_s=moment,
                phase_name=str(cycle.phase_name[index]),
            )
        )

    if kinematic_findings:
        return _infeasible_report(
            params,
            cycle,
            actuator_specs,
            settings,
            cases,
            kinematic_findings,
        )

    # --- the load cases ------------------------------------------------------
    omega = np.abs(q_dot)
    case_reports: list[ActuatorCaseReport] = []
    case_findings: list[ActuatorFinding] = []

    for case in cases:
        stance = np.asarray(case.stance_grf_n, dtype=np.float64)
        swing = np.asarray(case.swing_grf_n, dtype=np.float64)
        grf = np.where(cycle.is_stance[:, None], stance[None, :], swing[None, :])

        torque = np.full((count, 2), np.nan)
        torque[tracked] = -np.einsum("kji,kj->ki", jacobian[tracked], grf[tracked])
        required = np.abs(torque)

        available = np.column_stack(
            [
                _available_torque(actuator_specs.left, omega[:, 0]),
                _available_torque(actuator_specs.right, omega[:, 1]),
            ]
        )

        rms = np.sqrt(np.mean(np.square(torque), axis=0))
        static: np.ndarray | None = None
        static_index: np.ndarray | None = None
        if case.is_static:
            stance_index = np.flatnonzero(cycle.is_stance)
            static = np.full(2, np.nan)
            static_index = np.full(2, -1, dtype=int)
            if stance_index.size:
                stance_required = required[stance_index]
                static = np.max(stance_required, axis=0)
                static_index = stance_index[np.argmax(stance_required, axis=0)]

        max_speed = np.full(2, np.nan)
        for column in range(2):
            finite_speed = omega[:, column][np.isfinite(omega[:, column])]
            if finite_speed.size:
                max_speed[column] = float(np.max(finite_speed))

        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(
                np.isfinite(available) & (available > 0.0), required / available, np.nan
            )
        torque_speed_utilization = np.full(2, np.nan)
        for column in range(2):
            finite_ratio = ratio[:, column][np.isfinite(ratio[:, column])]
            if finite_ratio.size:
                torque_speed_utilization[column] = float(np.max(finite_ratio))

        speed_utilization = np.full(2, np.nan)
        for column, joint in enumerate(_JOINTS):
            limit = actuator_specs.for_joint(joint).max_operating_speed_rad_s
            if limit is None:
                continue
            column_speed = omega[:, column] / limit
            finite_speed = column_speed[np.isfinite(column_speed)]
            if finite_speed.size:
                speed_utilization[column] = float(np.max(finite_speed))

        continuous_utilization = np.full(2, np.nan)
        for column, joint in enumerate(_JOINTS):
            limit = actuator_specs.for_joint(joint).continuous_torque_nm
            if limit is None:
                continue
            if static is None:
                continuous_utilization[column] = rms[column] / limit
            else:
                continuous_utilization[column] = (
                    max(rms[column], static[column]) / limit
                )

        findings = _case_findings(
            case,
            cycle,
            actuator_specs,
            settings,
            omega,
            required,
            available,
            rms,
            static,
            static_index,
        )

        case_reports.append(
            ActuatorCaseReport(
                load_case=case,
                verdict="pass",
                torque_nm=torque,
                available_torque_nm=available,
                rms_torque_nm=rms,
                static_torque_nm=static,
                max_speed_rad_s=max_speed,
                torque_speed_utilization=torque_speed_utilization,
                speed_utilization=speed_utilization,
                continuous_utilization=continuous_utilization,
                findings=findings,
            )
        )
        case_findings.extend(findings)

    # --- the verdict ---------------------------------------------------------
    # The order of spec section 7.4 is strict. A known limit failure stays a
    # failure, and only a cycle without one is downgraded to "not_verified"
    # because of a missing datasheet field. Missing data never converts a
    # known failure into "not_verified".
    failed = any(f.verdict == "fail" for f in case_findings)
    incomplete = (
        () if failed else _incomplete_findings(actuator_specs, cases[0].name)
    )
    if failed:
        verdict = "fail"
        case_verdict = "fail"
    elif incomplete:
        verdict = "not_verified"
        case_verdict = "not_verified"
    else:
        verdict = "pass"
        case_verdict = "pass"

    if incomplete:
        case_findings = list(case_findings) + list(incomplete)
    case_reports = [
        replace(
            report,
            verdict=case_verdict,
            findings=report.findings + tuple(incomplete),
        )
        for report in case_reports
    ]

    return ActuatorEvalReport(
        params=params,
        cycle=cycle,
        actuator_specs=actuator_specs,
        working_mode=mode,
        left_branch_convention=LEFT_BRANCH_CONVENTION,
        status="completed",
        verdict=verdict,
        kinematics=kinematics,
        case_reports=tuple(case_reports),
        findings=tuple(case_findings),
    )


def _incomplete_findings(
    actuator_specs: ActuatorSpecs,
    load_case: str,
) -> tuple[ActuatorFinding, ...]:
    """The findings of the missing datasheet fields.

    A both-joint finding is only allowed when both sides miss the very same
    fields; otherwise every joint gets its own finding.

    Parameters
    ----------
    actuator_specs : ActuatorSpecs
        The output-side datasheets.
    load_case : str
        The name of the first load case, used as the finding context.

    Returns
    -------
    tuple of ActuatorFinding
        The findings, empty when both datasheets are complete.
    """
    left = actuator_specs.left.missing_fields
    right = actuator_specs.right.missing_fields
    if not left and not right:
        return ()
    if left and right and left == right:
        return (
            ActuatorFinding(
                code="spec_incomplete",
                verdict="not_verified",
                load_case=load_case,
                joint="Both",
                message=(
                    "Both joints · spec incomplete · not verified (missing "
                    + ", ".join(left)
                    + ")"
                ),
            ),
        )
    findings = []
    for joint, missing in (("Left", left), ("Right", right)):
        if not missing:
            continue
        findings.append(
            ActuatorFinding(
                code="spec_incomplete",
                verdict="not_verified",
                load_case=load_case,
                joint=joint,
                message=(
                    f"{joint} joint · spec incomplete · not verified (missing "
                    + ", ".join(missing)
                    + ")"
                ),
            )
        )
    return tuple(findings)


def _case_findings(
    case: AssumedLoadCase,
    cycle: WalkingCycle,
    actuator_specs: ActuatorSpecs,
    settings: ActuatorEvalConfig,
    omega: np.ndarray,
    required: np.ndarray,
    available: np.ndarray,
    rms: np.ndarray,
    static: np.ndarray | None,
    static_index: np.ndarray | None,
) -> tuple[ActuatorFinding, ...]:
    """The limit findings of one load case.

    Every numeric finding carries ``observed > limit`` as its violation
    polarity.

    Parameters
    ----------
    case : AssumedLoadCase
        The load case.
    cycle : WalkingCycle
        The evaluated cycle.
    actuator_specs : ActuatorSpecs
        The output-side datasheets.
    settings : ActuatorEvalConfig
        The evaluation configuration.
    omega : (N, 2) float64
        The absolute output shaft speeds in rad/s.
    required : (N, 2) float64
        The required torque magnitudes in N*m.
    available : (N, 2) float64
        The available torque in N*m.
    rms : (2,) float64
        The full-cycle RMS torque in N*m.
    static : (2,) float64 or None
        The static holding torque in N*m, None for a non-static case.
    static_index : (2,) int or None
        The stance sample that holds the static torque.

    Returns
    -------
    tuple of ActuatorFinding
        The findings, in a stable order.
    """
    findings: list[ActuatorFinding] = []
    for column, joint in enumerate(_JOINTS):
        spec = actuator_specs.for_joint(joint)

        speed_limit = spec.max_operating_speed_rad_s
        if speed_limit is not None:
            over = np.flatnonzero(
                omega[:, column] > speed_limit + settings.speed_tolerance_rad_s
            )
            for index in over:
                index = int(index)
                findings.append(
                    ActuatorFinding(
                        code="speed_limit",
                        verdict="fail",
                        load_case=case.name,
                        joint=joint,
                        message=(
                            f"{joint} joint · {_phase_label(cycle, index)} · "
                            f"{float(cycle.t_s[index]):.2f} s · speed limit exceeded "
                            f"({_number(omega[index, column])} rad/s > "
                            f"{_number(speed_limit)} rad/s)"
                        ),
                        sample_index=index,
                        time_s=float(cycle.t_s[index]),
                        phase_name=str(cycle.phase_name[index]),
                        observed=float(omega[index, column]),
                        limit=float(speed_limit),
                        unit="rad/s",
                    )
                )

        over = np.flatnonzero(
            required[:, column] > available[:, column] + settings.torque_tolerance_nm
        )
        for index in over:
            index = int(index)
            findings.append(
                ActuatorFinding(
                    code="torque_at_speed",
                    verdict="fail",
                    load_case=case.name,
                    joint=joint,
                    message=(
                        f"{joint} joint · {_phase_label(cycle, index)} · "
                        f"{float(cycle.t_s[index]):.2f} s · insufficient torque at "
                        f"required speed (req {_number(required[index, column])} N·m @ "
                        f"{_number(omega[index, column])} rad/s > avail "
                        f"{_number(available[index, column])} N·m)"
                    ),
                    sample_index=index,
                    time_s=float(cycle.t_s[index]),
                    phase_name=str(cycle.phase_name[index]),
                    observed=float(required[index, column]),
                    limit=float(available[index, column]),
                    unit="N·m",
                )
            )

        continuous = spec.continuous_torque_nm
        if continuous is None:
            continue

        if rms[column] > continuous + settings.torque_tolerance_nm:
            findings.append(
                ActuatorFinding(
                    code="rms_continuous",
                    verdict="fail",
                    load_case=case.name,
                    joint=joint,
                    message=(
                        f"{joint} joint · full-cycle · RMS continuous torque exceeded "
                        f"({_number(rms[column])} N·m > {_number(continuous)} N·m)"
                    ),
                    observed=float(rms[column]),
                    limit=float(continuous),
                    unit="N·m",
                )
            )

        if static is None or static_index is None:
            continue
        index = int(static_index[column])
        if static[column] > continuous + settings.torque_tolerance_nm:
            findings.append(
                ActuatorFinding(
                    code="static_continuous",
                    verdict="fail",
                    load_case=case.name,
                    joint=joint,
                    message=(
                        f"{joint} joint · {_phase_label(cycle, index)} · "
                        f"{float(cycle.t_s[index]):.2f} s · static continuous torque "
                        f"exceeded ({_number(static[column])} N·m > "
                        f"{_number(continuous)} N·m)"
                    ),
                    sample_index=index,
                    time_s=float(cycle.t_s[index]),
                    phase_name=str(cycle.phase_name[index]),
                    observed=float(static[column]),
                    limit=float(continuous),
                    unit="N·m",
                )
            )

    return tuple(findings)

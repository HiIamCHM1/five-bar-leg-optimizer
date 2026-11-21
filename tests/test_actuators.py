"""Task 08 headless gates: the quasi-static actuator requirement evaluation.

Every gate of ``tasks/task_08_actuator_eval.md`` lives here. The module
under test imports no Qt, so the whole file runs headless.

The numerical gates use ``rtol=0`` and the stated absolute tolerance.
Expressions such as ``pi`` and ``sqrt`` are evaluated in the test rather
than replaced by rounded decimal constants, and the decimal values of the
task file are only used as readable approximations.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import five_bar
import five_bar.actuators as actuators_module
from five_bar.actuators import evaluate_actuator_requirements
from five_bar.extended import ExtendedLinkParams, extended_fk
from five_bar.leg_types import (
    ACTUATOR_ASSUMPTIONS,
    ActuatorEvalConfig,
    ActuatorSpec,
    ActuatorSpecs,
    AssumedLoadCase,
    GaitConfig,
    WalkingCycle,
)
from five_bar.packaging import MotorMount, local_to_world
from five_bar.types import MODE_O, TaskPath

#: The directory that holds the package, so a subprocess can import it.
SRC_DIR = Path(five_bar.__file__).resolve().parent.parent

#: The number of samples of every synthetic cycle.
COUNT = 20

#: The square root of eleven, the constant of the symmetric fixture.
SQRT11 = math.sqrt(11.0)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def _cycle(
    target: tuple[float, float],
    velocity: tuple[float, float],
    *,
    stance_count: int = COUNT,
    mount: MotorMount | None = None,
    override_index: int | None = None,
    override_target: tuple[float, float] | None = None,
) -> WalkingCycle:
    """Build a synthetic cycle of repeated exact poses.

    The cycle carries the Task 07 base gait configuration, a closed task
    path with the same twenty positions, zero acceleration, and a resolved
    stride centre of 60 mm.

    Parameters
    ----------
    target : tuple[float, float]
        The repeated active target, in mm.
    velocity : tuple[float, float]
        The repeated target velocity, in mm/s.
    stance_count : int
        The number of leading stance samples. The rest are swing samples.
    mount : MotorMount or None
        The chassis motor placement, when the cycle is mounted.
    override_index : int or None
        The sample whose target is replaced.
    override_target : tuple[float, float] or None
        The replacement target, in mm.

    Returns
    -------
    WalkingCycle
        The synthetic cycle.
    """
    positions = np.tile(np.asarray(target, dtype=np.float64), (COUNT, 1))
    if override_index is not None:
        positions[override_index] = np.asarray(override_target, dtype=np.float64)
    speeds = np.tile(np.asarray(velocity, dtype=np.float64), (COUNT, 1))

    phases = np.full(COUNT, "swing", dtype="<U12")
    phases[:stance_count] = "mid_stance"

    config = GaitConfig(
        ride_height_mm=100.0,
        stance_travel_mm=80.0,
        swing_clearance_mm=30.0,
        cycle_period_s=2.0,
        duty_factor=0.5,
        n_samples=COUNT,
        stride_center_x_mm=60.0,
        swing_profile="velocity_matched",
    )
    points = positions if mount is None else local_to_world(positions, mount)
    task_path = TaskPath(points=points, name="synthetic_cycle", closed=True)

    return WalkingCycle(
        config=config,
        task_path=task_path,
        t_s=0.1 * np.arange(COUNT, dtype=np.float64),
        p_mm=positions,
        v_mm_s=speeds,
        a_mm_s2=np.zeros((COUNT, 2), dtype=np.float64),
        is_stance=np.arange(COUNT) < stance_count,
        phase_name=phases,
        stride_center_x_mm=60.0,
        mount=mount,
    )


#: The symmetric design of the exact zero-toe fixture.
SYMMETRIC = ExtendedLinkParams.from_symmetric(d=100, a=90, b=60)

#: The repeated target of the symmetric fixture.
SYMMETRIC_TARGET = (50.0, -90.0 - 10.0 * SQRT11)

#: The repeated target velocity of the symmetric fixture.
SYMMETRIC_VELOCITY = (60.0, 30.0)

#: The expected foot-hinge matrices of the symmetric fixture.
EXPECTED_A = np.array(
    [
        [5.0 / 6.0, -SQRT11 / 6.0],
        [-5.0 / 6.0, -SQRT11 / 6.0],
    ]
)
EXPECTED_B = np.array([[75.0, 0.0], [0.0, -75.0]])

#: The expected joint speeds of the symmetric fixture, in rad/s.
EXPECTED_QDOT = np.array([(10.0 - SQRT11) / 15.0, (10.0 + SQRT11) / 15.0])

#: The expected Jacobian of the symmetric fixture, in m/rad.
EXPECTED_JACOBIAN = np.array(
    [
        [0.045, 0.045],
        [-225.0e-3 / SQRT11, 225.0e-3 / SQRT11],
    ]
)

#: The expected signed holding torque of the symmetric fixture, in N*m.
EXPECTED_TAU = np.array([22.5 / SQRT11, -22.5 / SQRT11])

#: The available torque of each joint at its own speed, in N*m.
EXPECTED_LEFT_AVAILABLE = (4.0 / 3.0) * (5.0 + SQRT11)
EXPECTED_RIGHT_AVAILABLE = (4.0 / 3.0) * (5.0 - SQRT11)

#: The baseline datasheet of the task file.
BASELINE = ActuatorSpec(
    stall_torque_nm=20.0,
    peak_torque_nm=15.0,
    continuous_torque_nm=100.0,
    no_load_speed_rad_s=1.0,
    max_operating_speed_rad_s=0.9,
)

#: The generous datasheet of the task file.
GENEROUS = ActuatorSpec(
    stall_torque_nm=100.0,
    peak_torque_nm=100.0,
    continuous_torque_nm=100.0,
    no_load_speed_rad_s=100.0,
    max_operating_speed_rad_s=100.0,
)

#: The default load case of the task file.
LOAD = AssumedLoadCase(
    "upright", stance_grf_n=(0.0, 100.0), swing_grf_n=(0.0, 0.0), is_static=True
)

#: The asymmetric design of the exact rigid-toe fixture.
ASYMMETRIC = ExtendedLinkParams(
    d=100,
    a_l=90,
    b_l=60,
    a_r=80,
    b_r=50,
    toe_length_mm=30,
    toe_angle_deg=20,
)

#: The actuated angles of the asymmetric fixture.
ASYMMETRIC_Q = np.array([[-math.pi / 2.0, -math.pi / 2.0]])

#: The expected toe-tip matrices of the asymmetric fixture.
EXPECTED_A_TOE = np.array(
    [
        [0.9865155062283997, -0.16366782203880118],
        [-0.8206862536709962, -0.3744293122272614],
    ]
)
EXPECTED_B_TOE = np.array(
    [
        [88.78639556055595, 0.0],
        [2.351185328521595, -67.74484280792115],
    ]
)

#: The expected joint speeds of the asymmetric fixture, in rad/s.
EXPECTED_QDOT_TOE = np.array([0.4813122147836906, 0.3907384979131898])

#: The expected Jacobian of the asymmetric fixture, in m/rad.
EXPECTED_JACOBIAN_TOE = np.array(
    [
        [0.0652360513381396, 0.022012398810542563],
        [-0.14926586696178798, 0.1326807706327005],
    ]
)

#: The expected signed holding torque of the asymmetric fixture, in N*m.
EXPECTED_TAU_TOE = np.array([11.288908843561643, -10.834585638721466])

#: The repeated target velocity of the asymmetric fixture, in mm/s.
ASYMMETRIC_VELOCITY = (40.0, -20.0)

#: The load case of the asymmetric fixture.
LOAD_TOE = AssumedLoadCase(
    "upright", stance_grf_n=(10.0, 80.0), swing_grf_n=(0.0, 0.0), is_static=True
)


def _symmetric_report(
    spec: ActuatorSpec = BASELINE,
    *,
    cycle: WalkingCycle | None = None,
    loads: tuple[AssumedLoadCase, ...] = (LOAD,),
    config: ActuatorEvalConfig | None = None,
):
    """Evaluate the symmetric design against the given datasheet.

    Parameters
    ----------
    spec : ActuatorSpec
        The datasheet of both joints.
    cycle : WalkingCycle or None
        The cycle. None builds the repeated symmetric fixture.
    loads : tuple[AssumedLoadCase, ...]
        The load cases.
    config : ActuatorEvalConfig or None
        The evaluation configuration.

    Returns
    -------
    ActuatorEvalReport
        The report.
    """
    used = _cycle(SYMMETRIC_TARGET, SYMMETRIC_VELOCITY) if cycle is None else cycle
    return evaluate_actuator_requirements(
        SYMMETRIC,
        used,
        loads,
        ActuatorSpecs.symmetric(spec),
        config,
    )


def _toe_report(
    spec: ActuatorSpec = GENEROUS,
    *,
    cycle: WalkingCycle | None = None,
    loads: tuple[AssumedLoadCase, ...] = (LOAD_TOE,),
):
    """Evaluate the asymmetric rigid-toe design.

    Parameters
    ----------
    spec : ActuatorSpec
        The datasheet of both joints.
    cycle : WalkingCycle or None
        The cycle. None builds the repeated asymmetric fixture.
    loads : tuple[AssumedLoadCase, ...]
        The load cases.

    Returns
    -------
    ActuatorEvalReport
        The report.
    """
    if cycle is None:
        target = extended_fk(ASYMMETRIC, ASYMMETRIC_Q, branch=-1)["T"][0]
        cycle = _cycle(tuple(target), ASYMMETRIC_VELOCITY)
    return evaluate_actuator_requirements(
        ASYMMETRIC,
        cycle,
        loads,
        ActuatorSpecs.symmetric(spec),
        None,
    )


def _loop_residual(kinematics) -> np.ndarray:
    """The worst loop residual of every sample, in mm.

    Parameters
    ----------
    kinematics : CycleKinematics
        The evaluated kinematics.

    Returns
    -------
    (N,) float64
        The residuals.
    """
    knees_e = kinematics.knee_e_mm
    knees_f = kinematics.knee_f_mm
    feet = kinematics.foot_p_mm
    tips = kinematics.toe_t_mm
    return np.maximum.reduce(
        [
            np.abs(np.linalg.norm(feet - knees_e, axis=1) - SYMMETRIC.b_l),
            np.abs(np.linalg.norm(feet - knees_f, axis=1) - SYMMETRIC.b_r),
            np.abs(np.linalg.norm(tips - feet, axis=1) - SYMMETRIC.toe_length_mm),
            np.abs(np.linalg.norm(tips - knees_e, axis=1) - SYMMETRIC.b_eff),
        ]
    )


# --------------------------------------------------------------------------
# Symmetric kinematics and verdicts
# --------------------------------------------------------------------------


def test_zero_toe_pose_and_matrices() -> None:
    report = _symmetric_report()
    kinematics = report.kinematics

    assert report.status == "completed"
    assert np.all(kinematics.valid)
    np.testing.assert_allclose(
        kinematics.q_rad,
        np.tile([-math.pi / 2.0, -math.pi / 2.0], (COUNT, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        kinematics.knee_e_mm, np.tile([0.0, -90.0], (COUNT, 1)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        kinematics.knee_f_mm, np.tile([100.0, -90.0], (COUNT, 1)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        kinematics.foot_p_mm,
        np.tile([50.0, -90.0 - 10.0 * SQRT11], (COUNT, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        kinematics.toe_t_mm,
        np.tile([50.0, -90.0 - 10.0 * SQRT11], (COUNT, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        kinematics.a_matrix,
        np.tile(EXPECTED_A, (COUNT, 1, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        kinematics.b_matrix,
        np.tile(EXPECTED_B, (COUNT, 1, 1)),
        rtol=0,
        atol=1e-12,
    )
    assert float(np.max(_loop_residual(kinematics))) <= 1e-6


def test_zero_toe_qdot_jacobian_and_torque() -> None:
    report = _symmetric_report()
    kinematics = report.kinematics
    case = report.case_reports[0]

    np.testing.assert_allclose(
        kinematics.q_dot_rad_s,
        np.tile(EXPECTED_QDOT, (COUNT, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        kinematics.jacobian_m_rad,
        np.tile(EXPECTED_JACOBIAN, (COUNT, 1, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        case.torque_nm, np.tile(EXPECTED_TAU, (COUNT, 1)), rtol=0, atol=1e-12
    )


def test_full_spec_flags_only_right_torque_at_speed() -> None:
    report = _symmetric_report()
    case = report.case_reports[0]

    assert report.status == "completed"
    assert report.verdict == "fail"

    np.testing.assert_allclose(
        case.available_torque_nm[:, 0],
        EXPECTED_LEFT_AVAILABLE,
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        case.available_torque_nm[:, 1],
        EXPECTED_RIGHT_AVAILABLE,
        rtol=0,
        atol=1e-12,
    )

    findings = list(report.findings) + list(case.findings)
    torque = [f for f in findings if f.code == "torque_at_speed"]
    assert torque
    assert all(f.joint == "Right" for f in torque)
    assert all(f.observed == pytest.approx(6.78400525299968, abs=1e-12) for f in torque)
    assert all(f.limit == pytest.approx(2.2445002795261335, abs=1e-12) for f in torque)
    assert not [f for f in findings if f.joint == "Left"]
    assert not [f for f in findings if f.code == "speed_limit"]
    assert not [f for f in findings if f.code == "rms_continuous"]
    assert not [f for f in findings if f.code == "static_continuous"]

    # The right joint is still inside the speed limit.
    assert EXPECTED_QDOT[1] < 0.9


def test_speed_limit_080_flags_right_joint() -> None:
    spec = ActuatorSpec(
        stall_torque_nm=20.0,
        peak_torque_nm=15.0,
        continuous_torque_nm=100.0,
        no_load_speed_rad_s=1.0,
        max_operating_speed_rad_s=0.8,
    )
    report = _symmetric_report(spec)
    case = report.case_reports[0]

    findings = list(report.findings) + list(case.findings)
    speed = [f for f in findings if f.code == "speed_limit"]
    assert speed
    assert all(f.joint == "Right" for f in speed)
    assert all(f.observed == pytest.approx(0.8877749860236933, abs=1e-12) for f in speed)
    assert all(f.limit == pytest.approx(0.8, abs=1e-12) for f in speed)
    assert not [f for f in findings if f.joint == "Left"]


def test_continuous_five_flags_rms_and_static() -> None:
    spec = ActuatorSpec(
        stall_torque_nm=20.0,
        peak_torque_nm=15.0,
        continuous_torque_nm=5.0,
        no_load_speed_rad_s=1.0,
        max_operating_speed_rad_s=0.9,
    )
    report = _symmetric_report(spec)
    case = report.case_reports[0]

    findings = list(report.findings) + list(case.findings)
    rms = [f for f in findings if f.code == "rms_continuous"]
    static = [f for f in findings if f.code == "static_continuous"]
    assert {f.joint for f in rms} == {"Left", "Right"}
    assert {f.joint for f in static} == {"Left", "Right"}
    assert all(
        f.observed == pytest.approx(6.78400525299968, abs=1e-12) for f in rms + static
    )
    assert all(f.limit == pytest.approx(5.0, abs=1e-12) for f in rms + static)

    np.testing.assert_allclose(
        case.rms_torque_nm, 6.78400525299968, rtol=0, atol=1e-12
    )
    assert case.static_torque_nm is not None
    np.testing.assert_allclose(
        case.static_torque_nm, 6.78400525299968, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        case.continuous_utilization,
        6.78400525299968 / 5.0,
        rtol=0,
        atol=1e-12,
    )


def test_stall_only_is_not_verified() -> None:
    report = _symmetric_report(ActuatorSpec(stall_torque_nm=20.0))
    case = report.case_reports[0]

    assert report.status == "completed"
    assert report.verdict == "not_verified"
    findings = list(report.findings) + list(case.findings)
    assert [f for f in findings if f.code == "spec_incomplete"]
    assert not [
        f
        for f in findings
        if f.code in {"speed_limit", "torque_at_speed", "rms_continuous", "static_continuous"}
    ]


def test_stall_five_is_known_failure() -> None:
    report = _symmetric_report(ActuatorSpec(stall_torque_nm=5.0))
    case = report.case_reports[0]

    assert report.status == "completed"
    assert report.verdict == "fail"
    findings = list(report.findings) + list(case.findings)
    torque = [f for f in findings if f.code == "torque_at_speed"]
    assert {f.joint for f in torque} == {"Left", "Right"}
    assert all(f.observed == pytest.approx(6.78400525299968, abs=1e-12) for f in torque)
    assert all(f.limit == pytest.approx(5.0, abs=1e-12) for f in torque)


def test_generous_full_spec_passes() -> None:
    report = _symmetric_report(GENEROUS)
    case = report.case_reports[0]

    assert report.status == "completed"
    assert report.verdict == "pass"
    assert np.all(report.kinematics.valid)
    findings = list(report.findings) + list(case.findings)
    assert not [
        f
        for f in findings
        if f.code
        in {
            "speed_limit",
            "torque_at_speed",
            "rms_continuous",
            "static_continuous",
            "spec_incomplete",
        }
    ]
    for text in ACTUATOR_ASSUMPTIONS:
        assert text in report.assumptions
    assert report.working_mode == MODE_O
    assert report.left_branch_convention == "extended_target_T"


def test_swing_speed_is_checked_with_zero_torque() -> None:
    spec = ActuatorSpec(
        stall_torque_nm=20.0,
        peak_torque_nm=15.0,
        continuous_torque_nm=100.0,
        no_load_speed_rad_s=1.0,
        max_operating_speed_rad_s=0.8,
    )
    cycle = _cycle(SYMMETRIC_TARGET, SYMMETRIC_VELOCITY, stance_count=0)
    load = AssumedLoadCase(
        "upright", stance_grf_n=(0.0, 100.0), swing_grf_n=(0.0, 0.0), is_static=False
    )
    report = _symmetric_report(spec, cycle=cycle, loads=(load,))
    case = report.case_reports[0]

    assert np.all(case.torque_nm == 0.0)
    np.testing.assert_allclose(case.rms_torque_nm, 0.0, rtol=0, atol=1e-12)
    assert case.static_torque_nm is None

    findings = list(report.findings) + list(case.findings)
    speed = [f for f in findings if f.code == "speed_limit"]
    assert speed
    assert all(f.joint == "Right" for f in speed)
    assert not [f for f in findings if f.code == "torque_at_speed"]


def test_rms_includes_swing_zeros_once() -> None:
    cycle = _cycle(SYMMETRIC_TARGET, SYMMETRIC_VELOCITY, stance_count=10)
    report = _symmetric_report(GENEROUS, cycle=cycle)
    case = report.case_reports[0]

    expected_rms = 6.78400525299968 / math.sqrt(2.0)
    np.testing.assert_allclose(case.rms_torque_nm, expected_rms, rtol=0, atol=1e-12)
    assert case.static_torque_nm is not None
    np.testing.assert_allclose(
        case.static_torque_nm, 6.78400525299968, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        case.torque_nm[:10], np.tile(EXPECTED_TAU, (10, 1)), rtol=0, atol=1e-12
    )
    assert np.all(case.torque_nm[10:] == 0.0)


# --------------------------------------------------------------------------
# Asymmetric toe kinematics
# --------------------------------------------------------------------------


def test_asymmetric_lower_branch_pose_fixture() -> None:
    forward = extended_fk(ASYMMETRIC, ASYMMETRIC_Q, branch=-1)
    foot = forward["P"][0]
    tip = forward["T"][0]

    np.testing.assert_allclose(
        foot, [57.659473245049305, -106.59473245049296], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        tip, [87.58843039402134, -104.53135561263814], rtol=0, atol=1e-12
    )
    assert ASYMMETRIC.b_eff == pytest.approx(88.78566007430068, abs=1e-12)
    assert ASYMMETRIC.alpha_ext == pytest.approx(0.11582480672702504, abs=1e-12)

    report = _toe_report()
    kinematics = report.kinematics
    assert report.status == "completed"
    assert np.all(kinematics.valid)
    np.testing.assert_allclose(
        kinematics.q_rad,
        np.tile([-math.pi / 2.0, -math.pi / 2.0], (COUNT, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        kinematics.knee_e_mm, np.tile([0.0, -90.0], (COUNT, 1)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        kinematics.knee_f_mm, np.tile([100.0, -80.0], (COUNT, 1)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        kinematics.foot_p_mm, np.tile(foot, (COUNT, 1)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        kinematics.toe_t_mm, np.tile(tip, (COUNT, 1)), rtol=0, atol=1e-12
    )


def test_toe_tip_matrices_include_off_diagonal_term() -> None:
    report = _toe_report()
    kinematics = report.kinematics

    np.testing.assert_allclose(
        kinematics.a_matrix,
        np.tile(EXPECTED_A_TOE, (COUNT, 1, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        kinematics.b_matrix,
        np.tile(EXPECTED_B_TOE, (COUNT, 1, 1)),
        rtol=0,
        atol=1e-12,
    )
    # The off-diagonal term of the toe-tip matrix is the whole point of the
    # rigid toe: a foot-hinge matrix would leave it at zero.
    assert kinematics.b_matrix[0, 1, 0] == pytest.approx(2.351185328521595, abs=1e-12)


def test_toe_tip_qdot_jacobian_and_torque() -> None:
    report = _toe_report()
    kinematics = report.kinematics
    case = report.case_reports[0]

    np.testing.assert_allclose(
        kinematics.q_dot_rad_s,
        np.tile(EXPECTED_QDOT_TOE, (COUNT, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        kinematics.jacobian_m_rad,
        np.tile(EXPECTED_JACOBIAN_TOE, (COUNT, 1, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        case.torque_nm, np.tile(EXPECTED_TAU_TOE, (COUNT, 1)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        kinematics.a_matrix[0] @ np.asarray(ASYMMETRIC_VELOCITY),
        kinematics.b_matrix[0] @ EXPECTED_QDOT_TOE,
        rtol=0,
        atol=1e-12,
    )


def test_toe_determinant_identities() -> None:
    report = _toe_report()
    kinematics = report.kinematics
    foot = kinematics.foot_p_mm[0]
    tip = kinematics.toe_t_mm[0]
    knees_e = kinematics.knee_e_mm[0]
    knees_f = kinematics.knee_f_mm[0]

    u_left = (foot - knees_e) / ASYMMETRIC.b_l
    u_right = (foot - knees_f) / ASYMMETRIC.b_r
    a_foot = np.array([u_left, u_right])

    assert float(np.linalg.det(kinematics.a_matrix[0])) == pytest.approx(
        (ASYMMETRIC.b_l / ASYMMETRIC.b_eff) * float(np.linalg.det(a_foot)),
        abs=1e-12,
    )

    normalised = kinematics.b_matrix[0] @ np.diag(
        [1.0 / ASYMMETRIC.a_l, 1.0 / ASYMMETRIC.a_r]
    )
    psi_l = math.atan2(tip[1] - knees_e[1], tip[0] - knees_e[0])
    phi_r = math.atan2(u_right[1], u_right[0])
    assert float(np.linalg.det(normalised)) == pytest.approx(
        math.sin(psi_l - ASYMMETRIC_Q[0, 0]) * math.sin(phi_r - ASYMMETRIC_Q[0, 1]),
        abs=1e-12,
    )

    assert abs(float(kinematics.det_a[0])) > 1e-9
    assert abs(float(kinematics.det_b_normalized[0])) > 1e-9


def test_toe_jacobian_matches_finite_difference() -> None:
    report = _toe_report()
    kinematics = report.kinematics
    step = 1e-6

    for column in range(2):
        forward = ASYMMETRIC_Q.copy()
        backward = ASYMMETRIC_Q.copy()
        forward[0, column] += step
        backward[0, column] -= step
        tip_forward = extended_fk(ASYMMETRIC, forward, branch=-1)["T"][0]
        tip_backward = extended_fk(ASYMMETRIC, backward, branch=-1)["T"][0]
        numeric = (tip_forward - tip_backward) / (2.0 * step)
        np.testing.assert_allclose(
            numeric,
            1000.0 * kinematics.jacobian_m_rad[0][:, column],
            rtol=0,
            atol=1e-5,
        )

    forward = ASYMMETRIC_Q + step * EXPECTED_QDOT_TOE
    backward = ASYMMETRIC_Q - step * EXPECTED_QDOT_TOE
    tip_forward = extended_fk(ASYMMETRIC, forward, branch=-1)["T"][0]
    tip_backward = extended_fk(ASYMMETRIC, backward, branch=-1)["T"][0]
    np.testing.assert_allclose(
        (tip_forward - tip_backward) / (2.0 * step),
        np.asarray(ASYMMETRIC_VELOCITY),
        rtol=0,
        atol=1e-5,
    )


# --------------------------------------------------------------------------
# Failure, ownership, and headless gates
# --------------------------------------------------------------------------


def test_degenerate_toe_fails_before_inversion() -> None:
    params = ExtendedLinkParams(
        d=100,
        a_l=90,
        b_l=60,
        a_r=90,
        b_r=60,
        toe_length_mm=60,
        toe_angle_deg=180,
    )
    assert params.b_eff < 1e-12

    report = evaluate_actuator_requirements(
        params,
        _cycle(SYMMETRIC_TARGET, SYMMETRIC_VELOCITY),
        (LOAD,),
        ActuatorSpecs.symmetric(BASELINE),
        None,
    )
    kinematics = report.kinematics
    case = report.case_reports[0]

    assert report.status == "kinematically_infeasible"
    assert report.verdict == "fail"
    assert [f for f in report.findings if f.code == "degenerate_toe"]

    assert not np.any(kinematics.valid)
    assert np.all(np.isnan(kinematics.q_dot_rad_s))
    assert np.all(np.isnan(kinematics.jacobian_m_rad))
    assert np.all(np.isnan(case.torque_nm))
    assert np.all(np.isnan(case.rms_torque_nm))
    assert case.static_torque_nm is not None
    assert np.all(np.isnan(case.static_torque_nm))
    assert np.all(np.isnan(case.max_speed_rad_s))


def test_unreachable_sample_invalidates_whole_cycle() -> None:
    cycle = _cycle(
        SYMMETRIC_TARGET,
        SYMMETRIC_VELOCITY,
        override_index=7,
        override_target=(1000.0, 1000.0),
    )
    report = _symmetric_report(cycle=cycle)
    kinematics = report.kinematics
    case = report.case_reports[0]

    assert report.status == "kinematically_infeasible"
    assert report.verdict == "fail"
    unreachable = [f for f in report.findings if f.code == "unreachable"]
    assert unreachable
    assert any(f.sample_index == 7 for f in unreachable)
    assert any(f.time_s == pytest.approx(0.7, abs=1e-12) for f in unreachable)

    assert not kinematics.valid[7]
    assert np.all(np.isnan(kinematics.q_dot_rad_s[7]))
    assert np.all(np.isnan(kinematics.jacobian_m_rad[7]))
    assert np.all(np.isnan(case.torque_nm[7]))
    assert np.all(np.isnan(case.rms_torque_nm))
    assert np.all(np.isnan(case.static_torque_nm))
    assert np.all(np.isnan(case.max_speed_rad_s))
    assert np.all(np.isnan(case.continuous_utilization))


def test_singular_sample_is_not_pseudo_inverted() -> None:
    cycle = _cycle((150.0, 0.0), (0.0, 0.0))
    report = _symmetric_report(cycle=cycle, config=ActuatorEvalConfig(mode=(1, 1)))
    kinematics = report.kinematics
    case = report.case_reports[0]

    assert report.status == "kinematically_infeasible"
    assert report.verdict == "fail"
    assert [f for f in report.findings if f.code == "singular"]

    assert np.all(np.isnan(kinematics.q_dot_rad_s))
    assert np.all(np.isnan(kinematics.jacobian_m_rad))
    assert np.all(np.isnan(case.torque_nm))
    assert np.all(np.isnan(case.max_speed_rad_s))


def test_loop_residual_failure_is_not_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    real_ik = actuators_module.extended_ik

    def perturbed_ik(params, targets, mode):
        result = real_ik(params, targets, mode)
        moved = dict(result)
        feet = np.array(result["P"], dtype=np.float64, copy=True)
        feet[3, 0] += 2e-6
        moved["P"] = feet
        return moved

    monkeypatch.setattr(actuators_module, "extended_ik", perturbed_ik)
    report = _symmetric_report()

    assert report.status == "kinematically_infeasible"
    assert report.verdict == "fail"
    residual = [f for f in report.findings if f.code == "loop_residual"]
    assert residual
    assert any(f.sample_index == 3 for f in residual)


def test_mount_spacing_mismatch_is_kinematic_failure() -> None:
    mount = MotorMount((0.0, 0.0), (120.0, 0.0))
    cycle = _cycle(SYMMETRIC_TARGET, SYMMETRIC_VELOCITY, mount=mount)
    report = _symmetric_report(cycle=cycle)
    kinematics = report.kinematics

    assert report.status == "kinematically_infeasible"
    assert report.verdict == "fail"
    assert [f for f in report.findings if f.code == "mount_spacing"]
    assert np.all(np.isnan(kinematics.q_dot_rad_s))


def test_empty_loads_and_invalid_specs_are_rejected() -> None:
    cycle = _cycle(SYMMETRIC_TARGET, SYMMETRIC_VELOCITY)

    with pytest.raises(ValueError):
        evaluate_actuator_requirements(
            SYMMETRIC, cycle, (), ActuatorSpecs.symmetric(BASELINE), None
        )

    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ActuatorSpec(stall_torque_nm=bad)
        with pytest.raises(ValueError):
            ActuatorSpec(peak_torque_nm=bad)
        with pytest.raises(ValueError):
            ActuatorSpec(continuous_torque_nm=bad)
        with pytest.raises(ValueError):
            ActuatorSpec(no_load_speed_rad_s=bad)
        with pytest.raises(ValueError):
            ActuatorSpec(max_operating_speed_rad_s=bad)

    with pytest.raises(ValueError):
        ActuatorSpec(no_load_speed_rad_s=1.0, max_operating_speed_rad_s=1.5)


def test_report_arrays_are_read_only() -> None:
    report = _symmetric_report()
    kinematics = report.kinematics
    case = report.case_reports[0]

    for name in (
        "valid",
        "q_rad",
        "q_dot_rad_s",
        "jacobian_m_rad",
        "a_matrix",
        "b_matrix",
        "knee_e_mm",
        "knee_f_mm",
        "foot_p_mm",
        "toe_t_mm",
        "det_a",
        "det_b_normalized",
    ):
        assert not getattr(kinematics, name).flags.writeable
    assert not report.q_dot_rpm.flags.writeable

    for name in (
        "torque_nm",
        "available_torque_nm",
        "rms_torque_nm",
        "max_speed_rad_s",
        "torque_speed_utilization",
        "speed_utilization",
        "continuous_utilization",
    ):
        assert not getattr(case, name).flags.writeable
    assert case.static_torque_nm is not None
    assert not case.static_torque_nm.flags.writeable

    with pytest.raises(ValueError):
        case.torque_nm[0, 0] = 1.0
    with pytest.raises(ValueError):
        kinematics.jacobian_m_rad[0, 0, 0] = 1.0

    assert isinstance(report.case_reports, tuple)
    assert isinstance(report.findings, tuple)
    assert isinstance(report.assumptions, tuple)
    assert isinstance(case.findings, tuple)


def test_findings_keep_structured_and_human_context() -> None:
    report = _symmetric_report()
    torque = [f for f in report.findings if f.code == "torque_at_speed"]
    assert torque

    finding = torque[0]
    assert finding.joint == "Right"
    assert isinstance(finding.sample_index, int)
    assert finding.time_s == pytest.approx(report.cycle.t_s[finding.sample_index])
    assert finding.phase_name == "mid_stance"
    assert finding.observed > finding.limit
    assert finding.unit == "N·m"
    assert "Right joint" in finding.message
    assert "mid-stance" in finding.message
    assert "insufficient torque" in finding.message


def test_actuator_import_is_headless() -> None:
    environment = dict(os.environ)
    parts = [str(SRC_DIR)]
    existing = environment.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    environment["PYTHONPATH"] = os.pathsep.join(parts)
    for name in (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "QT_QPA_PLATFORM",
        "QT_API",
        "XDG_SESSION_TYPE",
    ):
        environment.pop(name, None)

    script = (
        "import sys\n"
        "BLOCKED = ('PySide6', 'PyQt5', 'PyQt6', 'qtpy')\n"
        "class _Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ImportError('a Qt import is blocked in this test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import five_bar.gait\n"
        "import five_bar.actuators\n"
        "bad = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name.split('.')[0] in BLOCKED or name.startswith('Qt')\n"
        ")\n"
        "print(bad)\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(SRC_DIR.parent),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.strip() == "[]"

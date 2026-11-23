"""Frozen contracts for the headless Robotic Leg Engineering Suite.

Equations and verdict rules live in ``leg_suite_spec.md``. Arrays are copied
and marked read-only at the contract boundary. Array-holding dataclasses use
identity equality because NumPy arrays have no scalar equality result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

from .extended import ExtendedDualReport, ExtendedLinkParams
from .packaging import MotorMount, PackagingBox
from .types import MODE_O, WORKING_MODES, EvalConfig, TaskPath

Verdict = Literal["pass", "not_verified", "fail"]
WorkingMode = tuple[int, int]
SwingProfile = Literal["velocity_matched", "cycloid"]
PhaseName = Literal["early_stance", "mid_stance", "late_stance", "swing"]
JointName = Literal["Left", "Right"]
RankingKey = Literal["total_length", "actuator_margin", "clearance"]

STANDARD_GRAVITY_M_S2 = 9.80665
ACTUATOR_ASSUMPTIONS = (
    "Loads are assumed static/quasi-static foot loads, not dynamic walking force predictions.",
    "Swing and stance link-inertia torques are excluded.",
    "The torque-speed envelope is a conservative two-quadrant rule: |tau| <= tau_avail(|q_dot|) in both motoring and braking quadrants; regenerative braking is not modeled.",
)

__all__ = [
    "ACTUATOR_ASSUMPTIONS",
    "STANDARD_GRAVITY_M_S2",
    "ActuatorCaseReport",
    "ActuatorEvalConfig",
    "ActuatorEvalReport",
    "ActuatorFinding",
    "ActuatorSpec",
    "ActuatorSpecs",
    "AssumedLoadCase",
    "BoxSpec",
    "CandidateComparison",
    "CandidateDesign",
    "CapsuleSpec",
    "CircleSpec",
    "ClearanceConfig",
    "ClearanceFinding",
    "ClearanceReport",
    "ComparisonCell",
    "ComparisonMatrixReport",
    "ComparisonScenarios",
    "CycleKinematics",
    "EvaluationScenario",
    "GaitConfig",
    "HingeClearance",
    "JointCircleGeometry",
    "JointName",
    "LinkGeometry",
    "MetricDelta",
    "MotorCanGeometry",
    "PairClearance",
    "PhaseName",
    "PhysicalLegGeometry",
    "RankingKey",
    "SwingProfile",
    "TradeOffReason",
    "Verdict",
    "WalkingCycle",
    "WorkingMode",
    "ZSpan",
]


def _positive(value: float, name: str, *, allow_zero: bool = False) -> float:
    result = float(value)
    lower_ok = result >= 0.0 if allow_zero else result > 0.0
    if not math.isfinite(result) or not lower_ok:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}, got {value!r}")
    return result


def _point(value: Sequence[float], name: str) -> tuple[float, float]:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != 2 or not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name} must hold two finite values")
    return float(array[0]), float(array[1])


def _array(
    value: np.ndarray | Sequence,
    name: str,
    *,
    dtype: np.dtype | type = np.float64,
    shape: tuple[int, ...] | None = None,
    finite: bool = False,
) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True)
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if finite and not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _optional_array(
    value: np.ndarray | None,
    name: str,
    *,
    shape: tuple[int, ...],
) -> np.ndarray | None:
    return None if value is None else _array(value, name, shape=shape)


def _mode(value: tuple[int, int] | None) -> tuple[int, int] | None:
    if value is None:
        return None
    result = (int(value[0]), int(value[1]))
    if result not in WORKING_MODES:
        raise ValueError(f"mode must be one of {WORKING_MODES}, got {value!r}")
    return result


@dataclass(frozen=True, slots=True)
class GaitConfig:
    ride_height_mm: float
    stance_travel_mm: float
    swing_clearance_mm: float
    cycle_period_s: float
    duty_factor: float
    stride_center_x_mm: float | None = None
    n_samples: int = 200
    swing_profile: SwingProfile = "velocity_matched"

    def __post_init__(self) -> None:
        for name in ("ride_height_mm", "stance_travel_mm", "swing_clearance_mm", "cycle_period_s"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        beta = float(self.duty_factor)
        if not math.isfinite(beta) or not 0.05 < beta < 0.95:
            raise ValueError("duty_factor must lie strictly between 0.05 and 0.95")
        if self.swing_profile not in ("velocity_matched", "cycloid"):
            raise ValueError("swing_profile must be 'velocity_matched' or 'cycloid'")
        if self.swing_profile == "velocity_matched" and not 0.25 <= beta <= 0.90:
            if beta < 0.25:
                raise ValueError(
                    "velocity_matched requires duty_factor >= 0.25; "
                    "use 'cycloid' for duty_factor in [0.05, 0.25)"
                )
            raise ValueError("velocity_matched requires duty_factor <= 0.90")
        object.__setattr__(self, "duty_factor", beta)
        if self.stride_center_x_mm is not None:
            center = float(self.stride_center_x_mm)
            if not math.isfinite(center):
                raise ValueError("stride_center_x_mm must be finite or None")
            object.__setattr__(self, "stride_center_x_mm", center)
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, (int, np.integer)):
            raise TypeError("n_samples must be an integer, not bool")
        if int(self.n_samples) < 20:
            raise ValueError("n_samples must be at least 20")
        object.__setattr__(self, "n_samples", int(self.n_samples))


@dataclass(frozen=True, slots=True, eq=False)
class WalkingCycle:
    config: GaitConfig
    task_path: TaskPath
    t_s: np.ndarray
    p_mm: np.ndarray
    v_mm_s: np.ndarray
    a_mm_s2: np.ndarray
    is_stance: np.ndarray
    phase_name: np.ndarray
    stride_center_x_mm: float
    mount: MotorMount | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        n = self.config.n_samples
        path = TaskPath(
            points=np.array(self.task_path.points, dtype=np.float64, copy=True),
            name=self.task_path.name,
            closed=bool(self.task_path.closed),
        )
        path.points.setflags(write=False)
        if path.n_points != n:
            raise ValueError(f"task_path must contain {n} points")
        object.__setattr__(self, "task_path", path)
        object.__setattr__(self, "t_s", _array(self.t_s, "t_s", shape=(n,), finite=True))
        for name in ("p_mm", "v_mm_s", "a_mm_s2"):
            object.__setattr__(self, name, _array(getattr(self, name), name, shape=(n, 2), finite=True))
        object.__setattr__(self, "is_stance", _array(self.is_stance, "is_stance", dtype=bool, shape=(n,)))
        phases = _array(self.phase_name, "phase_name", dtype="<U32", shape=(n,))
        allowed = {
            "early_stance",
            "mid_stance",
            "late_stance",
            "swing",
            "swing_lift",
            "swing_descent",
            "stair_lift",
            "stair_clear_and_land",
        }
        if any(str(value) not in allowed for value in phases):
            raise ValueError("phase_name contains an unknown phase")
        object.__setattr__(self, "phase_name", phases)
        center = float(self.stride_center_x_mm)
        if not math.isfinite(center):
            raise ValueError("resolved stride_center_x_mm must be finite")
        object.__setattr__(self, "stride_center_x_mm", center)
        if path.closed:
            expected_t = np.arange(n, dtype=np.float64) * self.dt_s
            grid_error = "t_s must be the uniform endpoint=False cycle grid"
        else:
            expected_t = np.linspace(0.0, self.config.cycle_period_s, n)
            grid_error = "t_s must be the uniform endpoint=True open-path grid"
        if not bool(np.allclose(self.t_s, expected_t, rtol=0.0, atol=1e-12)):
            raise ValueError(grid_error)
        object.__setattr__(self, "warnings", tuple(str(value) for value in self.warnings))

    @property
    def n_samples(self) -> int:
        return self.config.n_samples

    @property
    def dt_s(self) -> float:
        if not self.task_path.closed:
            return self.config.cycle_period_s / (self.config.n_samples - 1)
        return self.config.cycle_period_s / self.config.n_samples

    @property
    def stance_duration_s(self) -> float:
        if not self.task_path.closed:
            return 0.0
        return self.config.duty_factor * self.config.cycle_period_s

    @property
    def swing_duration_s(self) -> float:
        if not self.task_path.closed:
            return self.config.cycle_period_s
        return (1.0 - self.config.duty_factor) * self.config.cycle_period_s


@dataclass(frozen=True, slots=True, eq=False)
class CycleKinematics:
    valid: np.ndarray
    q_rad: np.ndarray
    q_dot_rad_s: np.ndarray
    jacobian_m_rad: np.ndarray
    a_matrix: np.ndarray
    b_matrix: np.ndarray
    knee_e_mm: np.ndarray
    knee_f_mm: np.ndarray
    foot_p_mm: np.ndarray
    toe_t_mm: np.ndarray
    det_a: np.ndarray
    det_b_normalized: np.ndarray

    def __post_init__(self) -> None:
        angles = np.asarray(self.q_rad)
        if angles.ndim != 2 or angles.shape[1] != 2:
            raise ValueError("q_rad must have shape (N, 2)")
        n = angles.shape[0]
        object.__setattr__(self, "valid", _array(self.valid, "valid", dtype=bool, shape=(n,)))
        for name in ("q_rad", "q_dot_rad_s", "knee_e_mm", "knee_f_mm", "foot_p_mm", "toe_t_mm"):
            object.__setattr__(self, name, _array(getattr(self, name), name, shape=(n, 2)))
        for name in ("jacobian_m_rad", "a_matrix", "b_matrix"):
            object.__setattr__(self, name, _array(getattr(self, name), name, shape=(n, 2, 2)))
        for name in ("det_a", "det_b_normalized"):
            object.__setattr__(self, name, _array(getattr(self, name), name, shape=(n,)))

    @property
    def q_dot_rpm(self) -> np.ndarray:
        result = self.q_dot_rad_s * (60.0 / (2.0 * np.pi))
        result.setflags(write=False)
        return result


@dataclass(frozen=True, slots=True)
class ActuatorSpec:
    stall_torque_nm: float | None = None
    peak_torque_nm: float | None = None
    continuous_torque_nm: float | None = None
    no_load_speed_rad_s: float | None = None
    max_operating_speed_rad_s: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "stall_torque_nm",
            "peak_torque_nm",
            "continuous_torque_nm",
            "no_load_speed_rad_s",
            "max_operating_speed_rad_s",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _positive(value, name))
        if self.no_load_speed_rad_s is not None and self.max_operating_speed_rad_s is not None:
            if self.max_operating_speed_rad_s > self.no_load_speed_rad_s:
                raise ValueError("max_operating_speed_rad_s cannot exceed no_load_speed_rad_s")

    @property
    def is_complete(self) -> bool:
        return all(
            getattr(self, name) is not None
            for name in (
                "stall_torque_nm",
                "peak_torque_nm",
                "continuous_torque_nm",
                "no_load_speed_rad_s",
                "max_operating_speed_rad_s",
            )
        )

    @property
    def missing_fields(self) -> tuple[str, ...]:
        return tuple(
            name
            for name in (
                "stall_torque_nm",
                "peak_torque_nm",
                "continuous_torque_nm",
                "no_load_speed_rad_s",
                "max_operating_speed_rad_s",
            )
            if getattr(self, name) is None
        )


@dataclass(frozen=True, slots=True)
class ActuatorSpecs:
    left: ActuatorSpec
    right: ActuatorSpec

    @classmethod
    def symmetric(cls, spec: ActuatorSpec) -> "ActuatorSpecs":
        return cls(left=spec, right=spec)

    def for_joint(self, joint: JointName) -> ActuatorSpec:
        return self.left if joint == "Left" else self.right


@dataclass(frozen=True, slots=True)
class AssumedLoadCase:
    name: str
    stance_grf_n: tuple[float, float]
    swing_grf_n: tuple[float, float] = (0.0, 0.0)
    is_static: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("load-case name cannot be empty")
        object.__setattr__(self, "stance_grf_n", _point(self.stance_grf_n, "stance_grf_n"))
        object.__setattr__(self, "swing_grf_n", _point(self.swing_grf_n, "swing_grf_n"))
        object.__setattr__(self, "is_static", bool(self.is_static))

    @classmethod
    def standing_4_leg(
        cls, body_mass_kg: float, *, gravity_m_s2: float = STANDARD_GRAVITY_M_S2
    ) -> "AssumedLoadCase":
        mass = _positive(body_mass_kg, "body_mass_kg")
        gravity = _positive(gravity_m_s2, "gravity_m_s2")
        return cls("standing_4_leg", (0.0, mass * gravity / 4.0), is_static=True)

    @classmethod
    def trot_2_leg(
        cls,
        body_mass_kg: float,
        *,
        shear_x_n: float = 0.0,
        added_vertical_n: float = 0.0,
        gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    ) -> "AssumedLoadCase":
        mass = _positive(body_mass_kg, "body_mass_kg")
        gravity = _positive(gravity_m_s2, "gravity_m_s2")
        shear = float(shear_x_n)
        added = float(added_vertical_n)
        if not math.isfinite(shear) or not math.isfinite(added):
            raise ValueError("shear_x_n and added_vertical_n must be finite")
        return cls(
            "trot_2_leg",
            (shear, mass * gravity / 2.0 + added),
            is_static=False,
        )


@dataclass(frozen=True, slots=True)
class ActuatorEvalConfig:
    mode: tuple[int, int] | None = None
    singularity_tolerance: float = 1e-9
    speed_tolerance_rad_s: float = 1e-9
    torque_tolerance_nm: float = 1e-9
    loop_residual_tolerance_mm: float = 1e-6

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", _mode(self.mode))
        for name in (
            "singularity_tolerance",
            "speed_tolerance_rad_s",
            "torque_tolerance_nm",
            "loop_residual_tolerance_mm",
        ):
            object.__setattr__(self, name, _positive(getattr(self, name), name))

    @property
    def working_mode(self) -> tuple[int, int]:
        return MODE_O if self.mode is None else self.mode


@dataclass(frozen=True, slots=True)
class ActuatorFinding:
    code: str
    verdict: Verdict
    load_case: str
    joint: JointName | Literal["Both"]
    message: str
    sample_index: int | None = None
    time_s: float | None = None
    phase_name: str | None = None
    observed: float | None = None
    limit: float | None = None
    unit: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ActuatorCaseReport:
    load_case: AssumedLoadCase
    verdict: Verdict
    torque_nm: np.ndarray
    available_torque_nm: np.ndarray
    rms_torque_nm: np.ndarray
    static_torque_nm: np.ndarray | None
    max_speed_rad_s: np.ndarray
    torque_speed_utilization: np.ndarray
    speed_utilization: np.ndarray
    continuous_utilization: np.ndarray
    findings: tuple[ActuatorFinding, ...] = ()

    def __post_init__(self) -> None:
        torque = np.asarray(self.torque_nm)
        if torque.ndim != 2 or torque.shape[1] != 2:
            raise ValueError("torque_nm must have shape (N, 2)")
        n = torque.shape[0]
        object.__setattr__(self, "torque_nm", _array(torque, "torque_nm", shape=(n, 2)))
        object.__setattr__(
            self, "available_torque_nm", _array(self.available_torque_nm, "available_torque_nm", shape=(n, 2))
        )
        for name in (
            "rms_torque_nm",
            "max_speed_rad_s",
            "torque_speed_utilization",
            "speed_utilization",
            "continuous_utilization",
        ):
            object.__setattr__(self, name, _array(getattr(self, name), name, shape=(2,)))
        object.__setattr__(self, "static_torque_nm", _optional_array(self.static_torque_nm, "static_torque_nm", shape=(2,)))
        object.__setattr__(self, "findings", tuple(self.findings))


@dataclass(frozen=True, slots=True, eq=False)
class ActuatorEvalReport:
    params: ExtendedLinkParams
    cycle: WalkingCycle
    actuator_specs: ActuatorSpecs
    working_mode: WorkingMode
    left_branch_convention: str
    status: Literal["completed", "kinematically_infeasible"]
    verdict: Verdict
    kinematics: CycleKinematics
    case_reports: tuple[ActuatorCaseReport, ...]
    findings: tuple[ActuatorFinding, ...] = ()
    assumptions: tuple[str, ...] = ACTUATOR_ASSUMPTIONS

    def __post_init__(self) -> None:
        mode = _mode(self.working_mode)
        if mode is None:
            raise ValueError("working_mode is required")
        object.__setattr__(self, "working_mode", mode)
        if not self.left_branch_convention.strip():
            raise ValueError("left_branch_convention cannot be empty")
        object.__setattr__(self, "case_reports", tuple(self.case_reports))
        object.__setattr__(self, "findings", tuple(self.findings))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))

    @property
    def q_dot_rpm(self) -> np.ndarray:
        return self.kinematics.q_dot_rpm


@dataclass(frozen=True, slots=True)
class ZSpan:
    z_min_mm: float
    z_max_mm: float

    def __post_init__(self) -> None:
        low = float(self.z_min_mm)
        high = float(self.z_max_mm)
        if not math.isfinite(low) or not math.isfinite(high) or not low < high:
            raise ValueError("ZSpan requires finite z_min_mm < z_max_mm")
        object.__setattr__(self, "z_min_mm", low)
        object.__setattr__(self, "z_max_mm", high)

    def gap_to(self, other: "ZSpan") -> float:
        return max(self.z_min_mm - other.z_max_mm, other.z_min_mm - self.z_max_mm, 0.0)


@dataclass(frozen=True, slots=True)
class CapsuleSpec:
    radius_mm: float
    z_span: ZSpan

    def __post_init__(self) -> None:
        object.__setattr__(self, "radius_mm", _positive(self.radius_mm, "radius_mm"))

    @classmethod
    def from_width(cls, width_mm: float, z_span: ZSpan) -> "CapsuleSpec":
        return cls(_positive(width_mm, "width_mm") / 2.0, z_span)


@dataclass(frozen=True, slots=True)
class CircleSpec:
    radius_mm: float
    z_span: ZSpan

    def __post_init__(self) -> None:
        object.__setattr__(self, "radius_mm", _positive(self.radius_mm, "radius_mm"))


@dataclass(frozen=True, slots=True)
class BoxSpec:
    center_xy_mm: tuple[float, float]
    size_xy_mm: tuple[float, float]
    z_span: ZSpan

    def __post_init__(self) -> None:
        object.__setattr__(self, "center_xy_mm", _point(self.center_xy_mm, "center_xy_mm"))
        size = _point(self.size_xy_mm, "size_xy_mm")
        if size[0] <= 0.0 or size[1] <= 0.0:
            raise ValueError("box sizes must be positive")
        object.__setattr__(self, "size_xy_mm", size)


@dataclass(frozen=True, slots=True)
class LinkGeometry:
    prox_l: CapsuleSpec
    dist_l: CapsuleSpec
    prox_r: CapsuleSpec
    dist_r: CapsuleSpec
    toe: CapsuleSpec

    @classmethod
    def single_plane(cls) -> "LinkGeometry":
        span = ZSpan(0.0, 4.0)
        return cls(
            CapsuleSpec(5.0, span),
            CapsuleSpec(4.0, span),
            CapsuleSpec(5.0, span),
            CapsuleSpec(4.0, span),
            CapsuleSpec(3.0, span),
        )

    @classmethod
    def staggered_scissor(cls) -> "LinkGeometry":
        left = ZSpan(0.0, 4.0)
        right = ZSpan(8.0, 12.0)
        return cls(
            CapsuleSpec(5.0, left),
            CapsuleSpec(4.0, left),
            CapsuleSpec(5.0, right),
            CapsuleSpec(4.0, right),
            CapsuleSpec(3.0, left),
        )


@dataclass(frozen=True, slots=True)
class MotorCanGeometry:
    motor_a: CircleSpec
    motor_b: CircleSpec


@dataclass(frozen=True, slots=True)
class JointCircleGeometry:
    a: CircleSpec
    b: CircleSpec
    e: CircleSpec
    f: CircleSpec
    p: CircleSpec

    @classmethod
    def uniform(cls, radius_mm: float, z_span: ZSpan) -> "JointCircleGeometry":
        spec = CircleSpec(radius_mm, z_span)
        return cls(spec, spec, spec, spec, spec)


@dataclass(frozen=True, slots=True)
class PhysicalLegGeometry:
    links: LinkGeometry
    motor_cans: MotorCanGeometry | None = None
    bracket: BoxSpec | None = None
    bolt_heads: JointCircleGeometry | None = None
    spacers: JointCircleGeometry | None = None
    foot_pad: CircleSpec | None = None

    @classmethod
    def single_plane(
        cls, d_mm: float = 120.0, motor_radius_mm: float = 20.0
    ) -> "PhysicalLegGeometry":
        spacing = _positive(d_mm, "d_mm")
        motor_radius = _positive(motor_radius_mm, "motor_radius_mm")
        return cls(
            links=LinkGeometry.single_plane(),
            motor_cans=MotorCanGeometry(
                CircleSpec(motor_radius, ZSpan(-50.0, -8.0)),
                CircleSpec(motor_radius, ZSpan(-50.0, -8.0)),
            ),
            bracket=BoxSpec((spacing / 2.0, 0.0), (spacing + 40.0, 20.0), ZSpan(-8.0, -2.0)),
            bolt_heads=JointCircleGeometry.uniform(4.0, ZSpan(-2.0, 6.0)),
            spacers=JointCircleGeometry.uniform(6.0, ZSpan(-4.0, 0.0)),
            foot_pad=CircleSpec(8.0, ZSpan(-2.0, 4.0)),
        )

    @classmethod
    def staggered_scissor(
        cls, d_mm: float = 120.0, motor_radius_mm: float = 20.0
    ) -> "PhysicalLegGeometry":
        spacing = _positive(d_mm, "d_mm")
        motor_radius = _positive(motor_radius_mm, "motor_radius_mm")
        return cls(
            links=LinkGeometry.staggered_scissor(),
            motor_cans=MotorCanGeometry(
                CircleSpec(motor_radius, ZSpan(-50.0, -8.0)),
                CircleSpec(motor_radius, ZSpan(-50.0, -8.0)),
            ),
            bracket=BoxSpec((spacing / 2.0, 0.0), (spacing + 40.0, 20.0), ZSpan(-8.0, -2.0)),
            bolt_heads=JointCircleGeometry.uniform(4.0, ZSpan(-2.0, 14.0)),
            spacers=JointCircleGeometry.uniform(6.0, ZSpan(4.0, 8.0)),
            foot_pad=CircleSpec(8.0, ZSpan(-2.0, 4.0)),
        )


@dataclass(frozen=True, slots=True)
class ClearanceConfig:
    mode: tuple[int, int] | None = None
    min_clearance_mm: float = 0.5
    axial_clearance_mm: float = 0.5
    min_hinge_angle_rad: float = math.radians(5.0)
    geometry_tolerance_mm: float = 1e-9
    loop_residual_tolerance_mm: float = 1e-6

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", _mode(self.mode))
        for name in ("min_clearance_mm", "axial_clearance_mm"):
            object.__setattr__(self, name, _positive(getattr(self, name), name, allow_zero=True))
        angle = float(self.min_hinge_angle_rad)
        if not math.isfinite(angle) or not 0.0 <= angle <= math.pi:
            raise ValueError("min_hinge_angle_rad must lie in [0, pi]")
        object.__setattr__(self, "min_hinge_angle_rad", angle)
        for name in ("geometry_tolerance_mm", "loop_residual_tolerance_mm"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))

    @property
    def working_mode(self) -> tuple[int, int]:
        return MODE_O if self.mode is None else self.mode


@dataclass(frozen=True, slots=True)
class ClearanceFinding:
    code: str
    message: str
    pair: tuple[str, str] | None = None
    sample_index: int | None = None
    time_s: float | None = None
    phase_name: str | None = None
    clearance_mm: float | None = None
    axial_gap_mm: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class PairClearance:
    pair: tuple[str, str]
    checked: bool
    passed: bool | None
    min_clearance_mm: float
    axial_gap_mm: float
    worst_sample_index: int | None = None
    witness_points_mm: tuple[np.ndarray, np.ndarray] | None = None
    skip_reason: str | None = None

    def __post_init__(self) -> None:
        if self.checked and self.passed is None:
            raise ValueError("a checked pair requires a pass/fail value")
        if not self.checked and self.passed is not None:
            raise ValueError("a skipped pair cannot have a pass/fail value")
        if self.witness_points_mm is not None:
            first, second = self.witness_points_mm
            self_witness = (
                _array(first, "first witness", shape=(2,), finite=True),
                _array(second, "second witness", shape=(2,), finite=True),
            )
            object.__setattr__(self, "witness_points_mm", self_witness)


@dataclass(frozen=True, slots=True)
class HingeClearance:
    hinge: str
    passed: bool
    min_angle_rad: float
    worst_sample_index: int | None = None
    worst_time_s: float | None = None
    worst_phase: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ClearanceReport:
    params: ExtendedLinkParams
    cycle: WalkingCycle
    working_mode: WorkingMode
    left_branch_convention: str
    status: Literal["completed", "kinematically_infeasible"]
    min_clearance_mm: float
    closest_pair: tuple[str, str] | None
    worst_time_s: float | None
    worst_sample_index: int | None
    worst_phase: str | None
    witness_points_mm: tuple[np.ndarray, np.ndarray] | None
    pair_summaries: tuple[PairClearance, ...] = ()
    hinge_summaries: tuple[HingeClearance, ...] = ()
    findings: tuple[ClearanceFinding, ...] = ()

    def __post_init__(self) -> None:
        mode = _mode(self.working_mode)
        if mode is None:
            raise ValueError("working_mode is required")
        object.__setattr__(self, "working_mode", mode)
        if not self.left_branch_convention.strip():
            raise ValueError("left_branch_convention cannot be empty")
        if self.witness_points_mm is not None:
            first, second = self.witness_points_mm
            object.__setattr__(
                self,
                "witness_points_mm",
                (
                    _array(first, "first witness", shape=(2,), finite=True),
                    _array(second, "second witness", shape=(2,), finite=True),
                ),
            )
        object.__setattr__(self, "pair_summaries", tuple(self.pair_summaries))
        object.__setattr__(self, "hinge_summaries", tuple(self.hinge_summaries))
        object.__setattr__(self, "findings", tuple(self.findings))

    @property
    def passed(self) -> bool:
        return (
            self.status == "completed"
            and all(summary.passed is not False for summary in self.pair_summaries)
            and all(summary.passed for summary in self.hinge_summaries)
        )


@dataclass(frozen=True, slots=True)
class CandidateDesign:
    name: str
    params: ExtendedLinkParams
    eval_config: EvalConfig = field(default_factory=EvalConfig)
    mount: MotorMount | None = None
    box: PackagingBox | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("candidate name cannot be empty")
        if (self.mount is None) != (self.box is None):
            raise ValueError("mount and box must be supplied together")
        if self.mount is not None and not math.isclose(
            self.params.d, self.mount.distance, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError("params.d must match mount.distance")


@dataclass(frozen=True, slots=True)
class EvaluationScenario:
    name: str
    gait_config: GaitConfig
    load_cases: tuple[AssumedLoadCase, ...]
    actuator_specs: ActuatorSpecs
    geometry: PhysicalLegGeometry
    actuator_config: ActuatorEvalConfig = field(default_factory=ActuatorEvalConfig)
    clearance_config: ClearanceConfig = field(default_factory=ClearanceConfig)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("scenario name cannot be empty")
        cases = tuple(self.load_cases)
        if not cases:
            raise ValueError("a scenario needs at least one assumed load case")
        object.__setattr__(self, "load_cases", cases)


@dataclass(frozen=True, slots=True)
class ComparisonScenarios:
    scenarios: tuple[EvaluationScenario, ...]
    ranking_key: RankingKey = "total_length"

    def __post_init__(self) -> None:
        scenarios = tuple(self.scenarios)
        if not scenarios:
            raise ValueError("at least one scenario is required")
        if self.ranking_key not in ("total_length", "actuator_margin", "clearance"):
            raise ValueError("unknown ranking_key")
        names = [scenario.name for scenario in scenarios]
        if len(set(names)) != len(names):
            raise ValueError("scenario names must be unique")
        object.__setattr__(self, "scenarios", scenarios)


@dataclass(frozen=True, slots=True)
class ComparisonCell:
    candidate_name: str
    scenario_name: str
    verdict: Verdict
    cycle: WalkingCycle
    kinematics: ExtendedDualReport | None
    actuator: ActuatorEvalReport
    clearance: ClearanceReport
    total_length_mm: float
    worst_actuator_utilization: float
    min_clearance_mm: float
    findings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MetricDelta:
    metric: Literal["total_length_mm", "actuator_utilization", "clearance_mm"]
    before: float
    after: float
    unit: str
    direction: Literal["increase", "decrease"]
    scenario_name: str | None = None


@dataclass(frozen=True, slots=True)
class TradeOffReason:
    candidate_name: str
    reference_name: str
    length_delta_mm: float
    metric_deltas: tuple[MetricDelta, ...]
    scenario_names: tuple[str, ...]
    message: str


@dataclass(frozen=True, slots=True)
class CandidateComparison:
    design: CandidateDesign
    tier: Verdict
    rank: int | None
    cells: tuple[ComparisonCell, ...]
    worst_actuator_utilization: float
    minimum_clearance_mm: float


@dataclass(frozen=True, slots=True)
class ComparisonMatrixReport:
    candidates: tuple[CandidateComparison, ...]
    scenario_names: tuple[str, ...]
    ranking_key: RankingKey
    ranked_design_names: tuple[str, ...]
    tradeoffs: tuple[TradeOffReason, ...] = ()

    @property
    def cells(self) -> tuple[ComparisonCell, ...]:
        return tuple(cell for candidate in self.candidates for cell in candidate.cells)

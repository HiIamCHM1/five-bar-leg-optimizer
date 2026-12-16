"""Frozen data contracts for the headless five-bar design engine."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .packaging import BoundingBox

import numpy as np

MODE_OUTWARD = (-1, 1)
GOALS = ("minimize_size", "balanced", "maximize_robustness")
PHYSICAL_MIN_LINK_MM = 10.0
MIN_ADAPTIVE_LINK_MM = 5.0
VIOLATION_KEYS = (
    "bounds",
    "box_wall",
    "continuity",
    "degenerate",
    "knee_above_foot",
    "limits",
    "margin",
    "mode",
    "reach",
    "residual",
)
DEFAULT_VIOLATION_WEIGHTS = {key: 1000.0 for key in VIOLATION_KEYS}
DEFAULT_VIOLATION_WEIGHTS["continuity"] = 500.0
DEFAULT_VIOLATION_WEIGHTS["limits"] = 100.0
DEFAULT_VIOLATION_WEIGHTS["mode"] = 10.0


def _point(value: Any, name: str) -> tuple[float, float]:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain two finite coordinates")
    return float(array[0]), float(array[1])


@dataclass(frozen=True, slots=True)
class MechanismParams:
    """Symmetrical link dimensions and fixed motor pivots in millimetres."""

    d: float
    a: float
    b: float
    motor_a: tuple[float, float] = (0.0, 0.0)
    motor_b: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("d", "a", "b"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a finite positive length")
            object.__setattr__(self, name, value)
        first = _point(self.motor_a, "motor_a")
        second = _point((self.d, 0.0) if self.motor_b is None else self.motor_b, "motor_b")
        spacing = float(np.hypot(second[0] - first[0], second[1] - first[1]))
        if not np.isclose(spacing, self.d, rtol=0.0, atol=1e-7):
            raise ValueError("d must equal the distance between motor_a and motor_b")
        object.__setattr__(self, "motor_a", first)
        object.__setattr__(self, "motor_b", second)

    @property
    def base_left(self) -> np.ndarray:
        return np.asarray(self.motor_a, dtype=float)

    @property
    def base_right(self) -> np.ndarray:
        return np.asarray(self.motor_b, dtype=float)

    @property
    def total_length(self) -> float:
        return 2.0 * (self.a + self.b)

    def as_array(self) -> np.ndarray:
        return np.array([self.d, self.a, self.b], dtype=float)

    def with_links(self, a: float, b: float) -> "MechanismParams":
        return MechanismParams(self.d, a, b, self.motor_a, self.motor_b)


@dataclass(frozen=True, slots=True, eq=False)
class TaskPath:
    """A strictly closed target foot path in millimetres."""

    points: np.ndarray
    name: str = "Path"
    closed: bool = True

    def __post_init__(self) -> None:
        if not self.closed:
            raise ValueError("V2.0 accepts strictly closed paths only")
        points = np.asarray(self.points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape (N, 2)")
        if len(points) > 1 and np.allclose(points[0], points[-1], rtol=0.0, atol=1e-9):
            points = points[:-1]
        if len(points) < 3:
            raise ValueError("a closed path needs at least three points")
        if not np.all(np.isfinite(points)):
            raise ValueError("path points must be finite")
        # Consecutive duplicates are accepted here and removed by the V1-
        # compatible arc-length resampler, which also handles collapsed loops.
        object.__setattr__(self, "points", np.array(points, dtype=float, copy=True))
        self.points.setflags(write=False)

    @property
    def n_points(self) -> int:
        return len(self.points)


def compute_adaptive_link_bounds(
    box_width_mm: float,
    box_height_mm: float,
    motor_a: tuple[float, float] | np.ndarray | None = None,
    motor_b: tuple[float, float] | np.ndarray | None = None,
    paths: Sequence[TaskPath] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute box- and path-aware (a_bounds, b_bounds) without arbitrary 60/80/180 mm limits."""
    width = float(box_width_mm)
    height = float(box_height_mm)
    if not (math.isfinite(width) and math.isfinite(height) and width > 0.0 and height > 0.0):
        raise ValueError("box_width_mm and box_height_mm must be finite and positive")

    box_diag = math.hypot(width, height)
    max_reach_needed = 0.0
    motors: list[np.ndarray] = []
    if motor_a is not None:
        motors.append(np.asarray(_point(motor_a, "motor_a"), dtype=float))
    if motor_b is not None:
        motors.append(np.asarray(_point(motor_b, "motor_b"), dtype=float))
    if paths and motors:
        for path in paths:
            pts = np.asarray(path.points, dtype=float)
            if pts.size == 0:
                continue
            for motor in motors:
                dists = np.hypot(pts[:, 0] - motor[0], pts[:, 1] - motor[1])
                finite = dists[np.isfinite(dists)]
                if finite.size:
                    max_reach_needed = max(max_reach_needed, float(np.max(finite)))

    lower = max(
        MIN_ADAPTIVE_LINK_MM,
        min(PHYSICAL_MIN_LINK_MM, round(0.05 * min(width, height), 3)),
    )
    upper = max(180.0, round(max(box_diag, 1.25 * max_reach_needed), 1))
    bounds = (float(lower), float(upper))
    return bounds, bounds


def _default_eval_packaging_box() -> "BoundingBox":
    # A roomy headless default keeps general analyses independent of the UI's
    # smaller editable startup box; the UI always supplies its snapped box.
    from .packaging import BoundingBox

    return BoundingBox(width_mm=300.0, height_mm=300.0)


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Sampling and hard-constraint settings shared by every path."""

    mode: tuple[int, int] = MODE_OUTWARD
    a_bounds: tuple[float, float] | None = None
    b_bounds: tuple[float, float] | None = None
    sample_spacing_mm: float = 4.0
    mu1_min: float = 0.05
    mu2_min: float = 0.05
    fk_residual_tol_mm: float = 1e-6
    loop_residual_tol_mm: float = 1e-6
    joint_limits_rad: tuple[float, float] | None = None
    max_step_deg: float = 60.0
    verify_density_factor: float = 5.0
    fabrication_tolerance_mm: float = 0.5
    packaging_box: BoundingBox = field(default_factory=_default_eval_packaging_box)
    violation_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_VIOLATION_WEIGHTS)
    )
    a_bounds_adaptive: bool = field(default=False, init=False, repr=False, compare=False)
    b_bounds_adaptive: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if tuple(self.mode) != MODE_OUTWARD:
            raise ValueError("V2.0 requires outward knee working mode (-1, +1)")
        from .packaging import BoundingBox

        if not isinstance(self.packaging_box, BoundingBox):
            raise ValueError("packaging_box must be a BoundingBox")

        adaptive_a, adaptive_b = compute_adaptive_link_bounds(
            self.packaging_box.width_mm,
            self.packaging_box.height_mm,
        )
        if self.a_bounds is None:
            object.__setattr__(self, "a_bounds", adaptive_a)
            object.__setattr__(self, "a_bounds_adaptive", True)
        else:
            object.__setattr__(self, "a_bounds", (float(self.a_bounds[0]), float(self.a_bounds[1])))
            object.__setattr__(self, "a_bounds_adaptive", False)
        if self.b_bounds is None:
            object.__setattr__(self, "b_bounds", adaptive_b)
            object.__setattr__(self, "b_bounds_adaptive", True)
        else:
            object.__setattr__(self, "b_bounds", (float(self.b_bounds[0]), float(self.b_bounds[1])))
            object.__setattr__(self, "b_bounds_adaptive", False)

        for name in ("a_bounds", "b_bounds"):
            low, high = getattr(self, name)
            if not (np.isfinite(low) and np.isfinite(high) and 0.0 < low < high):
                raise ValueError(f"{name} must satisfy 0 < low < high")
        for name in ("sample_spacing_mm", "fk_residual_tol_mm", "loop_residual_tol_mm"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("mu1_min", "mu2_min"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.joint_limits_rad is not None:
            low, high = self.joint_limits_rad
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                raise ValueError("joint_limits_rad must satisfy finite low < high")
        if not 0.0 < self.max_step_deg <= 180.0:
            raise ValueError("max_step_deg must lie in (0, 180]")
        if not np.isfinite(self.verify_density_factor) or self.verify_density_factor < 1.0:
            raise ValueError("verify_density_factor must be at least 1")
        if not np.isfinite(self.fabrication_tolerance_mm) or self.fabrication_tolerance_mm < 0.0:
            raise ValueError("fabrication_tolerance_mm must be finite and non-negative")
        if set(self.violation_weights) != set(VIOLATION_KEYS):
            raise ValueError("violation_weights must match VIOLATION_KEYS")
        if any(not np.isfinite(v) or v < 0.0 for v in self.violation_weights.values()):
            raise ValueError("violation weights must be finite and non-negative")

    @property
    def max_step_rad(self) -> float:
        return float(np.deg2rad(self.max_step_deg))

    @property
    def l_max(self) -> float:
        return 2.0 * (self.a_bounds[1] + self.b_bounds[1])


@dataclass(frozen=True, slots=True, eq=False)
class PathEvalReport:
    """Sampled diagnostics for one candidate on one closed path."""

    path_name: str
    feasible: bool
    length: float
    objective: float
    penalty: float
    rejection_reasons: tuple[str, ...]
    violations: dict[str, float]
    valid: np.ndarray
    q: np.ndarray
    q_wrapped: np.ndarray
    p: np.ndarray
    p_target: np.ndarray
    knee_left: np.ndarray
    knee_right: np.ndarray
    mu1: np.ndarray
    mu2: np.ndarray
    max_step_deg: float
    min_knee_clearance_mm: float
    box_wall_violation_count: int = 0
    max_box_wall_overshoot_mm: float = 0.0
    min_box_clearance_mm: float = float("nan")
    boundary_step_deg: float | None = None

    @property
    def has_violations(self) -> bool:
        return any(float(self.violations.get(key, 0.0)) > 0.0 for key in VIOLATION_KEYS)

    @property
    def strictly_feasible(self) -> bool:
        """Feasibility derived from the same hard terms shown in Violations."""
        return bool(self.feasible) and not self.has_violations

    @property
    def n_samples(self) -> int:
        return len(self.valid)

    @property
    def n_valid(self) -> int:
        return int(np.count_nonzero(self.valid))

    @property
    def obs_mu1_min(self) -> float:
        return _finite_min(self.mu1)

    @property
    def obs_mu2_min(self) -> float:
        return _finite_min(self.mu2)


@dataclass(frozen=True, slots=True, eq=False)
class MultiPathReport:
    """Aggregate verdict for one physical linkage on all active paths."""

    params: MechanismParams
    goal: str
    reports: tuple[PathEvalReport, ...]
    feasible: bool
    objective: float
    penalty: float
    rejection_reasons: tuple[str, ...]
    violations: dict[str, float]

    @property
    def has_violations(self) -> bool:
        return any(float(self.violations.get(key, 0.0)) > 0.0 for key in VIOLATION_KEYS) or any(
            report.has_violations for report in self.reports
        )

    @property
    def strictly_feasible(self) -> bool:
        """One verdict shared by Summary, the canvas badge, and Violations."""
        return bool(self.feasible) and not self.has_violations

    @property
    def length(self) -> float:
        return self.params.total_length

    @property
    def obs_mu1_min(self) -> float:
        return _finite_min(np.array([r.obs_mu1_min for r in self.reports]))

    @property
    def obs_mu2_min(self) -> float:
        return _finite_min(np.array([r.obs_mu2_min for r in self.reports]))

    @property
    def min_knee_clearance_mm(self) -> float:
        return _finite_min(np.array([r.min_knee_clearance_mm for r in self.reports]))

    @property
    def worst_margin(self) -> float:
        """V1-compatible minimum observed singularity margin across all paths."""
        return _finite_min(np.array([self.obs_mu1_min, self.obs_mu2_min]))

    @property
    def box_wall_violation_count(self) -> int:
        return sum(report.box_wall_violation_count for report in self.reports)

    @property
    def max_box_wall_overshoot_mm(self) -> float:
        return max((report.max_box_wall_overshoot_mm for report in self.reports), default=0.0)

    @property
    def min_box_clearance_mm(self) -> float:
        return _finite_min(np.array([report.min_box_clearance_mm for report in self.reports]))


@dataclass(frozen=True, slots=True)
class FabricationCornerResult:
    """One symmetrical (a, b) tolerance-corner verdict."""

    a_mm: float
    b_mm: float
    feasible: bool
    worst_margin: float
    rejection_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FabricationToleranceReport:
    """Four-corner fabrication robustness using the V1 margin convention."""

    delta_mm: float
    corners: tuple[FabricationCornerResult, ...]

    @property
    def corners_passed(self) -> int:
        return sum(corner.feasible for corner in self.corners)

    @property
    def pass_rate_pct(self) -> float:
        return 100.0 * self.corners_passed / len(self.corners) if self.corners else 0.0

    @property
    def verdict(self) -> str:
        if self.corners_passed == 4:
            return "Feasible"
        if self.corners_passed:
            return "Partial"
        return "Infeasible"

    @property
    def worst_corner_margin(self) -> float:
        return min((corner.worst_margin for corner in self.corners), default=0.0)


@dataclass(frozen=True, slots=True, eq=False)
class OptimizationResult:
    """One goal's coarse verdict and independent 5x dense verdict."""

    goal: str
    success: bool
    found_feasible: bool
    verified_feasible: bool
    params: MechanismParams
    objective: float
    report: MultiPathReport
    verified_report: MultiPathReport
    n_evaluations: int
    runtime_s: float
    lock_a: bool
    lock_b: bool
    tolerance: FabricationToleranceReport | None = None
    n_dense_evaluations: int = 0

    @property
    def x(self) -> np.ndarray:
        return self.params.as_array()


def _finite_min(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.min(finite)) if finite.size else float("nan")

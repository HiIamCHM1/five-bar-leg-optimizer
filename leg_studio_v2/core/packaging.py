"""Ground-aligned packaging with fixed world-space motor coordinates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np

from .types import TaskPath


@dataclass(frozen=True, slots=True)
class MotorMount:
    motor_a: tuple[float, float] = (80.0, 180.0)
    motor_b: tuple[float, float] = (200.0, 180.0)

    def __post_init__(self) -> None:
        for name in ("motor_a", "motor_b"):
            point = np.asarray(getattr(self, name), dtype=float).reshape(-1)
            if point.size != 2 or not np.all(np.isfinite(point)):
                raise ValueError(f"{name} must contain two finite coordinates")
            object.__setattr__(self, name, (float(point[0]), float(point[1])))

    @property
    def distance(self) -> float:
        return float(np.hypot(self.motor_b[0] - self.motor_a[0], self.motor_b[1] - self.motor_a[1]))


@dataclass(frozen=True, slots=True)
class BoundingBox:
    width_mm: float = 240.0
    height_mm: float = 240.0
    wall_margin_mm: float = 10.0
    x_center_mm: float = 120.0
    y_min_mm: float = 0.0

    def __post_init__(self) -> None:
        for name in ("width_mm", "height_mm"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        for name in ("wall_margin_mm", "x_center_mm", "y_min_mm"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        # Both ground and the left wall are fixed world-space datums.  Keep the
        # legacy serialized fields, but never let motor coordinates re-center
        # or translate the packaging boundary.
        object.__setattr__(self, "x_center_mm", self.width_mm / 2.0)
        object.__setattr__(self, "y_min_mm", 0.0)
        if self.wall_margin_mm < 0.0 or 2.0 * self.wall_margin_mm >= self.width_mm:
            raise ValueError("wall margin must be non-negative and less than half the width")
        if self.wall_margin_mm >= self.height_mm:
            raise ValueError("wall margin must be smaller than the box height")

    @property
    def bottom_margin_mm(self) -> float:
        return 0.0

    @property
    def x_min(self) -> float:
        return self.x_center_mm - self.width_mm / 2.0

    @property
    def x_max(self) -> float:
        return self.x_center_mm + self.width_mm / 2.0

    @property
    def y_min(self) -> float:
        return self.y_min_mm

    @property
    def y_max(self) -> float:
        return self.y_min_mm + self.height_mm

    @property
    def clearance_bounds(self) -> tuple[float, float, float, float]:
        return (
            self.x_min + self.wall_margin_mm,
            self.x_max - self.wall_margin_mm,
            self.y_min,
            self.y_max - self.wall_margin_mm,
        )


@dataclass(frozen=True, slots=True)
class PackagingMetrics:
    """Signed clearance diagnostics for every finite joint sample."""

    violation_count: int
    max_overshoot_mm: float
    total_overshoot_mm: float
    min_clearance_mm: float


def measure_packaging(
    points: np.ndarray,
    box: BoundingBox,
    *,
    safety_epsilon_mm: float = 0.0,
) -> PackagingMetrics:
    """Measure hard three-side wall violations in millimetres.

    ``safety_epsilon_mm`` is used only by optimization scoring to keep a
    candidate slightly inside the displayed red dashed boundary. All public
    reports default to the exact box clearance bounds.
    """
    values = np.asarray(points, dtype=np.float64)
    epsilon = float(safety_epsilon_mm)
    if not np.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("safety_epsilon_mm must be finite and non-negative")
    if values.shape[-1] != 2:
        raise ValueError("joint points must have a final coordinate dimension of 2")
    finite = np.all(np.isfinite(values), axis=-1)
    if not np.any(finite):
        return PackagingMetrics(0, 0.0, 0.0, float("nan"))
    selected = values[finite]
    x_low, x_high, y_low, y_high = box.clearance_bounds
    x_low += epsilon
    x_high -= epsilon
    # Ground contact at y = 0 is intentional; the numerical inset applies to
    # the pink left/right/top bands, not to the zero bottom margin.
    y_high -= epsilon
    overshoot = np.maximum.reduce(
        (
            x_low - selected[:, 0],
            selected[:, 0] - x_high,
            y_low - selected[:, 1],
            selected[:, 1] - y_high,
            np.zeros(len(selected), dtype=float),
        )
    )
    clearance = np.minimum.reduce(
        (
            selected[:, 0] - x_low,
            x_high - selected[:, 0],
            selected[:, 1] - y_low,
            y_high - selected[:, 1],
        )
    )
    return PackagingMetrics(
        int(np.count_nonzero(overshoot > 0.0)),
        float(np.max(overshoot)),
        float(np.sum(overshoot)),
        float(np.min(clearance)),
    )


@dataclass(frozen=True, slots=True)
class BoxWarning:
    code: str
    motor: str
    message: str


@dataclass(frozen=True, slots=True)
class GroundSnapResult:
    box: BoundingBox
    mount: MotorMount
    warnings: tuple[BoxWarning, ...]

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)


def snap_path_to_ground(path: TaskPath) -> TaskPath:
    """Return a same-name path translated vertically so its lowest y is zero."""
    points = np.array(path.points, dtype=float, copy=True)
    points[:, 1] -= float(np.min(points[:, 1]))
    return TaskPath(points, path.name, path.closed)


def ground_y(paths: Iterable[TaskPath]) -> float:
    """Return the legacy path minimum; new ground alignment always uses zero."""
    active = tuple(paths)
    if not active:
        raise ValueError("at least one active path is required")
    return float(min(np.min(path.points[:, 1]) for path in active))


def snap_box_to_ground(box: BoundingBox, paths: Iterable[TaskPath], mount: MotorMount) -> GroundSnapResult:
    """Keep the box on fixed ground and leave both motor coordinates untouched."""
    snapped = replace(box, x_center_mm=box.width_mm / 2.0, y_min_mm=0.0)
    x_low, x_high, y_low, y_high = snapped.clearance_bounds
    warnings: list[BoxWarning] = []
    for label, point in (("A", mount.motor_a), ("B", mount.motor_b)):
        if point[1] > y_high:
            warnings.append(
                BoxWarning(
                    "motor_above_top_clearance",
                    label,
                    f"box_wall: Motor {label} is above the top-wall clearance. Increase box height or lower the motor.",
                )
            )
        if point[1] < y_low:
            warnings.append(
                BoxWarning(
                    "motor_below_ground_clearance",
                    label,
                    f"box_wall: Motor {label} is below ground. Raise it to y >= 0 mm.",
                )
            )
        if not x_low <= point[0] <= x_high:
            warnings.append(
                BoxWarning(
                    "motor_outside_horizontal_clearance",
                    label,
                    f"box_wall: Motor {label} is outside the left/right wall clearance. Adjust its x coordinate or box width.",
                )
            )
    return GroundSnapResult(snapped, mount, tuple(warnings))

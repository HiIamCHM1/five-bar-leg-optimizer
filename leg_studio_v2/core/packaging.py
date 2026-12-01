"""Ground-aligned packaging with fixed world-space motor coordinates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np

from .types import TaskPath


@dataclass(frozen=True, slots=True)
class MotorMount:
    motor_a: tuple[float, float] = (60.0, 180.0)
    motor_b: tuple[float, float] = (180.0, 180.0)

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


def measure_packaging(points: np.ndarray, box: BoundingBox) -> PackagingMetrics:
    """Measure left/top/right and zero-bottom-margin violations in millimetres.

    The rectangular clearance region is convex, so containing every joint also
    contains the straight link segments between those joints. Non-finite joint
    coordinates are left to the kinematic reach/mode diagnostics.
    """
    values = np.asarray(points, dtype=float)
    if values.shape[-1] != 2:
        raise ValueError("joint points must have a final coordinate dimension of 2")
    finite = np.all(np.isfinite(values), axis=-1)
    if not np.any(finite):
        return PackagingMetrics(0, 0.0, 0.0, float("nan"))
    selected = values[finite]
    x_low, x_high, y_low, y_high = box.clearance_bounds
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


def ground_y(paths: Iterable[TaskPath]) -> float:
    active = tuple(paths)
    if not active:
        raise ValueError("at least one active path is required")
    return float(min(np.min(path.points[:, 1]) for path in active))


def snap_box_to_ground(box: BoundingBox, paths: Iterable[TaskPath], mount: MotorMount) -> GroundSnapResult:
    """Move only the box bottom to the lowest target point across all paths."""
    active = tuple(paths)
    snapped = replace(box, y_min_mm=ground_y(active))
    x_low, x_high, _y_low, y_high = snapped.clearance_bounds
    warnings: list[BoxWarning] = []
    for label, point in (("A", mount.motor_a), ("B", mount.motor_b)):
        if point[1] > y_high:
            warnings.append(
                BoxWarning(
                    "motor_above_top_clearance",
                    label,
                    f"Motor {label} is above the top-wall clearance. Increase box height or lower the motor.",
                )
            )
        if not x_low <= point[0] <= x_high:
            warnings.append(
                BoxWarning(
                    "motor_outside_horizontal_clearance",
                    label,
                    f"Motor {label} is outside the left/right wall clearance. Adjust its x coordinate or box width.",
                )
            )
    return GroundSnapResult(snapped, mount, tuple(warnings))

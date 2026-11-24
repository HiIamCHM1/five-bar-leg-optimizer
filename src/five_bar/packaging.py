"""Packaging box, chassis motor placement, envelope checks, and path smoothing.

This is the headless half of Task 05. Nothing here imports Qt, so the box
geometry, the motor placement, the envelope verdict, and the path smoother can
all be exercised on a machine with no display.

Conventions follow ``spec.md`` and ``task5.md``:

* millimetres everywhere;
* the box origin `(0, 0)` sits at the bottom-left corner, `+X` points
  right and `+Y` points up;
* the safe inner envelope of a box with wall clearance `c` is
  ``[c, W - c] x [c, H - c]``;
* the chassis frame of the core evaluator has `A = (0, 0)` and
  `B = (d, 0)`, so every transform here is a rigid rotation followed by a
  translation.

The module never touches ``types.py``, ``kinematics.py``,
``evaluator.py``, or ``optimizer.py``. It reuses them through their
public interfaces only.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import differential_evolution

from .evaluator import evaluate_design, verify_design
from .optimizer import _seed_keyword
from .types import (
    VIOLATION_KEYS,
    EvalConfig,
    MechanismParams,
    PathEvalReport,
    TaskPath,
)

__all__ = [
    "GRID_DIVISIONS",
    "REFERENCE_BASE_SPACING_MM",
    "MIN_MOUNT_SPACING_MM",
    "FREEHAND_MIN_SPACING_MM",
    "SMOOTHING_MAX_LEVEL",
    "ENVELOPE_TOL_MM",
    "ENVELOPE_PENALTY_WEIGHT",
    "PackagingBox",
    "MotorMount",
    "PackagedReport",
    "PackagedOptimizationResult",
    "clamp_point",
    "clamp_points",
    "normalize_stroke_spacing",
    "smooth_path_points",
    "translate_path_clamped",
    "world_to_local",
    "local_to_world",
    "place_path_world",
    "evaluate_packaged_design",
    "spacing_is_pinned",
    "optimize_packaged_design",
]


#: The number of columns and rows of the major grid drawn over the box.
GRID_DIVISIONS = 5

#: The chassis spacing the built-in example paths are authored for.
REFERENCE_BASE_SPACING_MM = 120.0

#: The smallest motor spacing that still describes a mount.
MIN_MOUNT_SPACING_MM = 1e-3

#: The smallest distance between two freehand stroke points, in mm.
FREEHAND_MIN_SPACING_MM = 1.5

#: The arc-length spacing a freehand stroke is resampled at, in mm.
#:
#: The stroke is recorded as the mouse moves, so its vertex density
#: depends on how fast the user dragged. The stroke is resampled at this
#: spacing when the drag ends, so the same shape always ends up with the
#: same vertices, no matter how many mouse events it was drawn with.
FREEHAND_STROKE_SPACING_MM = 3.0

#: The distance below which a mouse move counts as micro-jitter, in mm.
#:
#: A hand never holds still, so the pointer jitters while it is dragged.
#: Moves that stay this close to the last recorded point are ignored.
FREEHAND_JITTER_TOL_MM = 1.0

#: The largest smoothing level the path smoother accepts.
SMOOTHING_MAX_LEVEL = 10

#: The geometric tolerance of the envelope check, in mm.
ENVELOPE_TOL_MM = 1e-9

#: The weight of the envelope violation inside the infeasibility penalty.
ENVELOPE_PENALTY_WEIGHT = 1000.0


# --------------------------------------------------------------------------
# The packaging box
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackagingBox:
    """A rectangular packaging box with a wall clearance margin.

    The box spans ``[0, width_mm] x [0, height_mm]`` in millimetres, with
    the origin at the bottom-left corner. The wall clearance `c` carves a
    forbidden margin of width `c` off every side, so the safe inner envelope
    is ``[c, W - c] x [c, H - c]``.

    Attributes
    ----------
    width_mm : float
        Outer width of the box in mm, > 0.
    height_mm : float
        Outer height of the box in mm, > 0.
    wall_clearance_mm : float
        The forbidden margin along every wall, in mm, >= 0.
    """

    width_mm: float = 250.0
    height_mm: float = 250.0
    wall_clearance_mm: float = 5.0

    def __post_init__(self) -> None:
        """Validate the three dimensions.

        Raises
        ------
        ValueError
            When a dimension is not finite, when a length is not positive,
            or when the clearance is negative.
        """
        for name in ("width_mm", "height_mm"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"{name} must be a finite positive length in mm, got {value!r}"
                )
            object.__setattr__(self, name, value)
        clearance = float(self.wall_clearance_mm)
        if not math.isfinite(clearance) or clearance < 0.0:
            raise ValueError(
                "wall_clearance_mm must be finite and non-negative, got "
                f"{clearance!r}"
            )
        object.__setattr__(self, "wall_clearance_mm", clearance)

    @property
    def is_valid(self) -> bool:
        """True when the safe inner envelope has a positive area."""
        clearance = self.wall_clearance_mm
        return (
            2.0 * clearance < self.width_mm
            and 2.0 * clearance < self.height_mm
        )

    @property
    def x_min(self) -> float:
        """Left edge of the safe inner envelope, in mm."""
        return self.wall_clearance_mm

    @property
    def x_max(self) -> float:
        """Right edge of the safe inner envelope, in mm."""
        return self.width_mm - self.wall_clearance_mm

    @property
    def y_min(self) -> float:
        """Bottom edge of the safe inner envelope, in mm."""
        return self.wall_clearance_mm

    @property
    def y_max(self) -> float:
        """Top edge of the safe inner envelope, in mm."""
        return self.height_mm - self.wall_clearance_mm

    @property
    def safe_bounds(self) -> tuple[float, float, float, float]:
        """The safe envelope as ``(x_min, x_max, y_min, y_max)`` in mm."""
        return (self.x_min, self.x_max, self.y_min, self.y_max)

    @property
    def cell_width_mm(self) -> float:
        """Width of one major grid cell, in mm."""
        return self.width_mm / GRID_DIVISIONS

    @property
    def cell_height_mm(self) -> float:
        """Height of one major grid cell, in mm."""
        return self.height_mm / GRID_DIVISIONS

    @property
    def grid_label(self) -> str:
        """The on-canvas label that states the cell size."""
        return (
            f"5x5 Grid | 1 cell = {self.cell_width_mm:.1f} x "
            f"{self.cell_height_mm:.1f} mm"
        )

    def grid_x_positions(self) -> np.ndarray:
        """The six vertical grid lines, in mm.

        Returns
        -------
        (6,) float64
            The x positions of the grid lines, from 0 to width_mm.
        """
        return np.linspace(0.0, self.width_mm, GRID_DIVISIONS + 1)

    def grid_y_positions(self) -> np.ndarray:
        """The six horizontal grid lines, in mm.

        Returns
        -------
        (6,) float64
            The y positions of the grid lines, from 0 to height_mm.
        """
        return np.linspace(0.0, self.height_mm, GRID_DIVISIONS + 1)

    def clamp_point(self, point: Sequence[float]) -> np.ndarray:
        """Clamp one point into the safe inner envelope.

        Parameters
        ----------
        point : Sequence[float]
            The point in box coordinates, in mm.

        Returns
        -------
        (2,) float64
            The clamped point, in mm.
        """
        values = np.asarray(point, dtype=np.float64).reshape(-1)
        if values.size != 2:
            raise ValueError(f"a point must hold two coordinates, got {values.size}")
        x = min(max(float(values[0]), self.x_min), self.x_max)
        y = min(max(float(values[1]), self.y_min), self.y_max)
        return np.array([x, y], dtype=np.float64)

    def clamp_points(self, points: np.ndarray) -> np.ndarray:
        """Clamp many points into the safe inner envelope.

        Parameters
        ----------
        points : (N, 2) float64
            The points in box coordinates, in mm.

        Returns
        -------
        (N, 2) float64
            The clamped points, in mm.
        """
        array = np.asarray(points, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 2:
            raise ValueError(f"points must have shape (N, 2), got {array.shape}")
        clamped = array.copy()
        if clamped.shape[0]:
            clamped[:, 0] = np.clip(clamped[:, 0], self.x_min, self.x_max)
            clamped[:, 1] = np.clip(clamped[:, 1], self.y_min, self.y_max)
        return clamped

    def overshoot(self, points: np.ndarray) -> float:
        """The total distance by which points leave the safe envelope.

        The overshoot of one point is the sum of the four excesses:
        ``max(0, c - x) + max(0, x - (W - c)) + max(0, c - y) + max(0, y - (H - c))``.

        Parameters
        ----------
        points : (N, 2) float64
            The points in box coordinates, in mm.

        Returns
        -------
        float
            The summed overshoot, in mm. Zero when every point is inside.
        """
        array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if array.size == 0:
            return 0.0
        x = array[:, 0]
        y = array[:, 1]
        total = np.maximum(0.0, self.x_min - x) + np.maximum(0.0, x - self.x_max)
        total = total + np.maximum(0.0, self.y_min - y) + np.maximum(0.0, y - self.y_max)
        return float(np.sum(total))

    def contains(self, point: Sequence[float], tolerance: float = ENVELOPE_TOL_MM) -> bool:
        """True when a point lies inside the safe inner envelope.

        Parameters
        ----------
        point : Sequence[float]
            The point in box coordinates, in mm.
        tolerance : float
            The slack applied to every edge, in mm.

        Returns
        -------
        bool
            True when the point is inside the envelope.
        """
        values = np.asarray(point, dtype=np.float64).reshape(-1)
        if values.size != 2:
            raise ValueError(f"a point must hold two coordinates, got {values.size}")
        return bool(
            self.x_min - tolerance <= float(values[0]) <= self.x_max + tolerance
            and self.y_min - tolerance <= float(values[1]) <= self.y_max + tolerance
        )


# --------------------------------------------------------------------------
# The chassis motor placement
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MotorMount:
    """Where the two chassis motors sit inside the packaging box.

    The motors define the chassis frame of the mechanism: the origin is the
    pivot A, the +X axis points from A towards B, and the spacing is the
    distance between the two pivots.

    Attributes
    ----------
    motor_a : tuple[float, float]
        The pivot A in box coordinates, in mm.
    motor_b : tuple[float, float]
        The pivot B in box coordinates, in mm.
    """

    motor_a: tuple[float, float] = (65.0, 210.0)
    motor_b: tuple[float, float] = (185.0, 210.0)

    def __post_init__(self) -> None:
        """Validate the two motor positions.

        Raises
        ------
        ValueError
            When a position does not hold exactly two finite numbers.
        """
        for name in ("motor_a", "motor_b"):
            raw = getattr(self, name)
            values = np.asarray(raw, dtype=np.float64).reshape(-1)
            if values.size != 2 or not bool(np.all(np.isfinite(values))):
                raise ValueError(
                    f"{name} must hold two finite coordinates, got {raw!r}"
                )
            object.__setattr__(self, name, (float(values[0]), float(values[1])))

    @property
    def a(self) -> np.ndarray:
        """(2,) float64 position of pivot A in box coordinates."""
        return np.array(self.motor_a, dtype=np.float64)

    @property
    def b(self) -> np.ndarray:
        """(2,) float64 position of pivot B in box coordinates."""
        return np.array(self.motor_b, dtype=np.float64)

    @property
    def delta(self) -> np.ndarray:
        """(2,) float64 vector from A to B, in mm."""
        return self.b - self.a

    @property
    def distance(self) -> float:
        """The chassis spacing ``||B - A||`` in mm."""
        return float(np.hypot(self.delta[0], self.delta[1]))

    @property
    def axis(self) -> np.ndarray:
        """(2,) float64 unit vector from A to B.

        A degenerate mount reports the +X axis, so the transform stays
        defined even when the two pivots coincide.
        """
        spacing = self.distance
        if spacing < MIN_MOUNT_SPACING_MM:
            return np.array([1.0, 0.0], dtype=np.float64)
        return self.delta / spacing

    @property
    def angle_rad(self) -> float:
        """The angle of the chassis +X axis, in radians."""
        return float(math.atan2(self.axis[1], self.axis[0]))

    @property
    def is_valid(self) -> bool:
        """True when the two pivots are far enough apart to define a frame."""
        return self.distance >= MIN_MOUNT_SPACING_MM

    def with_motor_a(self, point: Sequence[float]) -> "MotorMount":
        """A copy of this mount with pivot A moved.

        Parameters
        ----------
        point : Sequence[float]
            The new position of A, in box coordinates.

        Returns
        -------
        MotorMount
            The moved mount.
        """
        values = np.asarray(point, dtype=np.float64).reshape(-1)
        return MotorMount((float(values[0]), float(values[1])), self.motor_b)

    def with_motor_b(self, point: Sequence[float]) -> "MotorMount":
        """A copy of this mount with pivot B moved.

        Parameters
        ----------
        point : Sequence[float]
            The new position of B, in box coordinates.

        Returns
        -------
        MotorMount
            The moved mount.
        """
        values = np.asarray(point, dtype=np.float64).reshape(-1)
        return MotorMount(self.motor_a, (float(values[0]), float(values[1])))

    def clamped(self, box: PackagingBox) -> "MotorMount":
        """A copy of this mount with both pivots inside the safe envelope.

        Parameters
        ----------
        box : PackagingBox
            The box the pivots have to sit in.

        Returns
        -------
        MotorMount
            The clamped mount.
        """
        first = box.clamp_point(self.a)
        second = box.clamp_point(self.b)
        return MotorMount(
            (float(first[0]), float(first[1])),
            (float(second[0]), float(second[1])),
        )

    def slid(self, distance: float) -> "MotorMount":
        """A copy of this mount with pivot B slid along the A-B axis.

        Parameters
        ----------
        distance : float
            The new chassis spacing, in mm.

        Returns
        -------
        MotorMount
            The mount with B at ``A + distance * axis``.
        """
        target = self.a + float(distance) * self.axis
        return MotorMount(self.motor_a, (float(target[0]), float(target[1])))


# --------------------------------------------------------------------------
# Box <-> chassis frame transforms
# --------------------------------------------------------------------------


def _rotation(angle: float) -> np.ndarray:
    """The rotation matrix of an angle, in radians."""
    cos = math.cos(angle)
    sin = math.sin(angle)
    return np.array([[cos, -sin], [sin, cos]], dtype=np.float64)


def _as_points(points: np.ndarray) -> tuple[np.ndarray, bool]:
    """Coerce an input into an (N, 2) float64 array.

    Returns
    -------
    tuple[np.ndarray, bool]
        The array and whether the input was a single point.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim == 1:
        if array.size != 2:
            raise ValueError(f"a point must hold two coordinates, got {array.size}")
        return array.reshape(1, 2), True
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {array.shape}")
    return array, False


def world_to_local(points: np.ndarray, mount: MotorMount) -> np.ndarray:
    """Map box coordinates into the chassis frame of the core evaluator.

    The chassis frame has ``A = (0, 0)`` and ``B = (d, 0)``, so the
    mapping is a rotation by minus the mount angle followed by the shift that
    takes A to the origin.

    Parameters
    ----------
    points : (N, 2) float64 or (2,) float64
        The points in box coordinates, in mm.
    mount : MotorMount
        The chassis motor placement.

    Returns
    -------
    (N, 2) float64 or (2,) float64
        The points in chassis coordinates, in mm.
    """
    array, single = _as_points(points)
    rotation = _rotation(-mount.angle_rad)
    local = (array - mount.a) @ rotation.T
    return local[0] if single else local


def local_to_world(points: np.ndarray, mount: MotorMount) -> np.ndarray:
    """Map chassis coordinates back into box coordinates.

    This is the exact inverse of :func:`world_to_local`.

    Parameters
    ----------
    points : (N, 2) float64 or (2,) float64
        The points in chassis coordinates, in mm.
    mount : MotorMount
        The chassis motor placement.

    Returns
    -------
    (N, 2) float64 or (2,) float64
        The points in box coordinates, in mm.
    """
    array, single = _as_points(points)
    rotation = _rotation(mount.angle_rad)
    world = array @ rotation.T + mount.a
    return world[0] if single else world


def place_path_world(
    points: np.ndarray,
    mount: MotorMount,
    *,
    x_center_mm: float | None = None,
) -> np.ndarray:
    """Place a chassis-authored path in world coordinates by translation only.

    The path's horizontal centre (the chassis midpoint by default) is anchored
    at the world midpoint of the motors, and its local ``y = 0`` hip reference
    is anchored at their mean world height. Unlike :func:`local_to_world`, this
    helper deliberately does not rotate the path: horizontal stance segments
    and orthogonal stair geometry therefore stay horizontal and vertical in
    world space. The evaluator still applies :func:`world_to_local` afterwards
    when it needs the same geometry in the tilted chassis frame.

    For a horizontal mount with the default centre this is exactly the usual
    ``points + mount.a`` placement, so horizontal-mount behaviour is unchanged.
    """
    array, single = _as_points(points)
    center = mount.distance / 2.0 if x_center_mm is None else float(x_center_mm)
    midpoint = 0.5 * (mount.a + mount.b)
    shift = midpoint - np.array([center, 0.0], dtype=np.float64)
    placed = array + shift
    return placed[0] if single else placed


def clamp_point(point: Sequence[float], box: PackagingBox) -> np.ndarray:
    """Clamp one point into the safe inner envelope of a box.

    Parameters
    ----------
    point : Sequence[float]
        The point in box coordinates, in mm.
    box : PackagingBox
        The box the point has to sit in.

    Returns
    -------
    (2,) float64
        The clamped point, in mm.
    """
    return box.clamp_point(point)


def clamp_points(points: np.ndarray, box: PackagingBox) -> np.ndarray:
    """Clamp many points into the safe inner envelope of a box.

    Parameters
    ----------
    points : (N, 2) float64
        The points in box coordinates, in mm.
    box : PackagingBox
        The box the points have to sit in.

    Returns
    -------
    (N, 2) float64
        The clamped points, in mm.
    """
    return box.clamp_points(points)


# --------------------------------------------------------------------------
# Path smoothing
# --------------------------------------------------------------------------


def _smooth_pass(points: np.ndarray, closed: bool) -> np.ndarray:
    """One pass of symmetric three-point corner cutting.

    Parameters
    ----------
    points : (N, 2) float64
        The polyline vertices, in mm.
    closed : bool
        True when the polyline is a cycle and the ends wrap around.

    Returns
    -------
    (N, 2) float64
        The smoothed vertices, in mm. An open polyline keeps its exact first
        and last points.
    """
    count = int(points.shape[0])
    if count < 3:
        return points.copy()
    if closed:
        previous = np.roll(points, 1, axis=0)
        following = np.roll(points, -1, axis=0)
    else:
        previous = np.empty_like(points)
        previous[1:] = points[:-1]
        previous[0] = points[0]
        following = np.empty_like(points)
        following[:-1] = points[1:]
        following[-1] = points[-1]
    smoothed = 0.25 * previous + 0.5 * points + 0.25 * following
    if not closed:
        # The two ends of an open path are pinned exactly.
        smoothed[0] = points[0]
        smoothed[-1] = points[-1]
    return smoothed


def smooth_path_points(
    points: np.ndarray,
    level: int,
    closed: bool = False,
    box: PackagingBox | None = None,
) -> np.ndarray:
    """Smooth a polyline without touching the raw points.

    Level 0 returns the input unchanged, bit for bit. Level `n` applies `n`
    passes of symmetric three-point corner cutting: a closed polyline wraps
    around its ends, an open polyline keeps its exact first and last points.
    When a box is given the result is clamped into its safe inner envelope.

    Parameters
    ----------
    points : (N, 2) float64
        The raw vertices, in mm.
    level : int
        The smoothing level, from 0 to 10.
    closed : bool
        True when the polyline is a cycle.
    box : PackagingBox or None
        The box the smoothed path has to stay inside.

    Returns
    -------
    (N, 2) float64
        The smoothed vertices, in mm.

    Raises
    ------
    ValueError
        When the points do not have shape (N, 2) or the level is outside
        0..10.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {array.shape}")
    steps = int(level)
    if steps < 0 or steps > SMOOTHING_MAX_LEVEL:
        raise ValueError(
            f"level must lie in 0..{SMOOTHING_MAX_LEVEL}, got {level!r}"
        )

    result = array.copy()
    for _ in range(steps):
        result = _smooth_pass(result, bool(closed))
    if box is not None:
        result = box.clamp_points(result)
    return result


# --------------------------------------------------------------------------
# Freehand stroke normalization
# --------------------------------------------------------------------------


def normalize_stroke_spacing(
    points: np.ndarray,
    spacing_mm: float = 3.0,
    closed: bool = False,
) -> np.ndarray:
    """Resample a polyline at a uniform arc-length spacing.

    A freehand stroke is recorded as the mouse moves, so its vertex
    density depends on how fast the user dragged: the same 120 mm shape
    drawn with five mouse events carries five vertices, and the same
    shape drawn with 120 events carries 120 of them. This function removes
    that dependency. The polyline is resampled on a uniform
    ``spacing_mm`` grid, so the same shape always ends up with the same
    vertices, and the smoothing levels 0 to 10 behave the same way for
    every drawing speed.

    The rule is the one of :func:`five_bar.evaluator.resample_path`: the
    first and the last vertex of an open polyline are kept, and the first
    vertex of a cycle is never repeated at its end.

    Parameters
    ----------
    points : (N, 2) float64
        The raw vertices of the stroke, in mm.
    spacing_mm : float
        The target arc-length spacing, in mm. Must be finite and positive.
    closed : bool
        True when the polyline is a cycle.

    Returns
    -------
    (M, 2) float64
        The resampled vertices, in mm. A polyline that is too short to be
        resampled is returned unchanged.

    Raises
    ------
    ValueError
        When the points do not have shape (N, 2) or the spacing is not a
        finite positive length.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {array.shape}")
    spacing = float(spacing_mm)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(
            f"spacing_mm must be finite and positive, got {spacing_mm!r}"
        )
    if array.shape[0] < 2:
        return array.copy()

    vertices = array
    if closed:
        vertices = np.vstack([array, array[:1]])
    segment_vectors = vertices[1:] - vertices[:-1]
    segment_lengths = np.hypot(segment_vectors[:, 0], segment_vectors[:, 1])
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total = float(cumulative[-1])
    if total < 1e-9:
        # Every vertex sits on the same spot, so there is nothing to resample.
        return array.copy()

    if closed:
        # Arc positions 0, h, 2h, ... strictly below the total length, so
        # the first vertex is never repeated at the end.
        count = int(math.ceil(total / spacing))
        positions = spacing * np.arange(count, dtype=np.float64)
        positions = positions[positions < total - 1e-9]
        if positions.size < 2:
            # A loop shorter than one spacing still yields two samples.
            positions = np.array([0.0, 0.5 * total], dtype=np.float64)
    else:
        # Arc positions 0, h, 2h, ... up to floor(L/h)*h, then the exact
        # endpoint when the last grid position falls short of it.
        count = int(math.floor(total / spacing))
        positions = spacing * np.arange(count + 1, dtype=np.float64)
        positions = positions[positions <= total + 1e-9]
        if positions.size == 0:
            positions = np.array([0.0], dtype=np.float64)
        positions[-1] = min(float(positions[-1]), total)
        if positions[-1] < total - 1e-9:
            positions = np.append(positions, total)

    index = np.searchsorted(cumulative, positions, side="right") - 1
    index = np.clip(index, 0, max(segment_lengths.size - 1, 0))
    span = segment_lengths[index]
    fraction = np.zeros_like(positions)
    movable = span > 0.0
    fraction[movable] = (
        positions[movable] - cumulative[index[movable]]
    ) / span[movable]
    fraction = np.clip(fraction, 0.0, 1.0)
    return vertices[index] + fraction[:, None] * segment_vectors[index]


# --------------------------------------------------------------------------
# Rigid path translation
# --------------------------------------------------------------------------


def _clamp_translation(value: float, lower: float, upper: float) -> float:
    """Clamp one translation into the range a rigid move allows.

    Parameters
    ----------
    value : float
        The wanted translation, in mm.
    lower, upper : float
        The lowest and the highest translation that keeps the path inside
        the safe envelope, in mm.

    Returns
    -------
    float
        The clamped translation, in mm. A path that is wider than the
        envelope has no valid translation at all, so the middle of the
        range is returned as the best compromise.
    """
    if lower > upper:
        # The path is wider than the safe envelope, so no translation keeps
        # it inside. The middle of the range centres it as well as it can.
        return 0.5 * (lower + upper)
    return min(max(float(value), float(lower)), float(upper))


def translate_path_clamped(
    points: np.ndarray,
    delta: np.ndarray,
    box: PackagingBox | None = None,
) -> np.ndarray:
    """Translate a path rigidly, without leaving the safe envelope.

    Every vertex is moved by the same vector, so the shape of the curve
    never changes: nothing is squashed against the wall and no segment is
    stretched. The translation itself is clamped, so the curve travels
    right up to the clearance wall of the box and no further.

    Parameters
    ----------
    points : (N, 2) float64
        The vertices of the path, in box coordinates, in mm.
    delta : (2,) float64
        The wanted translation, in mm.
    box : PackagingBox or None
        The box the path has to stay inside. Without a box the
        translation is applied as it is.

    Returns
    -------
    (N, 2) float64
        The translated vertices, in mm.

    Raises
    ------
    ValueError
        When the points do not have shape (N, 2) or the delta does not
        hold two numbers.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {array.shape}")
    shift = np.asarray(delta, dtype=np.float64).reshape(-1)
    if shift.size != 2:
        raise ValueError(f"delta must hold two components, got {shift.size}")
    shift = np.array([float(shift[0]), float(shift[1])], dtype=np.float64)
    if box is None or array.shape[0] == 0:
        return array + shift

    x = array[:, 0]
    y = array[:, 1]
    dx = _clamp_translation(
        float(shift[0]),
        box.x_min - float(np.min(x)),
        box.x_max - float(np.max(x)),
    )
    dy = _clamp_translation(
        float(shift[1]),
        box.y_min - float(np.min(y)),
        box.y_max - float(np.max(y)),
    )
    return array + np.array([dx, dy], dtype=np.float64)


# --------------------------------------------------------------------------
# Envelope evaluation
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackagedReport:
    """The verdict of one design inside a packaging box.

    The report carries the core evaluation of the design plus the envelope
    check, which is the part the core evaluator cannot know about: whether
    the tracked joints and the target path stay inside the safe inner
    envelope of the box.

    Attributes
    ----------
    feasible : bool
        True when no violation term is positive.
    length : float
        ``L(x) = 2a + 2b`` in mm.
    objective : float
        The length when the design is feasible, the penalty otherwise.
    penalty : float
        The infeasibility penalty, zero when the design is feasible.
    envelope_violation : float
        The summed overshoot of every joint, bar end, and target point that
        leaves the safe envelope, in mm.
    rejection_reasons : tuple[str, ...]
        The sorted, unique rejection codes. The core vocabulary of
        ``spec.md`` section 7.2 plus ``"envelope"``.
    violations : Mapping[str, float]
        The eight core violation terms plus ``"envelope"``.
    report : PathEvalReport or None
        The core evaluation of the design in chassis coordinates.
    box : PackagingBox
        The box the design was checked against.
    mount : MotorMount
        The chassis motor placement the design was checked against.
    spacing : float
        The chassis spacing used, in mm.
    knees_e, knees_f, feet : (N, 2) float64
        The tracked knees and the reconstructed foot in box coordinates.
    valid : (N,) bool
        The validity mask of the core report.
    """

    feasible: bool
    length: float
    objective: float
    penalty: float
    envelope_violation: float
    rejection_reasons: tuple[str, ...]
    violations: Mapping[str, float]
    report: PathEvalReport | None
    box: PackagingBox
    mount: MotorMount
    spacing: float
    knees_e: np.ndarray
    knees_f: np.ndarray
    feet: np.ndarray
    valid: np.ndarray

    @property
    def out_of_box(self) -> bool:
        """True when the mechanism leaves the safe envelope during motion."""
        return self.envelope_violation > 0.0

    @property
    def n_valid(self) -> int:
        """The number of valid samples of the core report."""
        return int(np.count_nonzero(np.asarray(self.valid, dtype=bool)))

    def violating_points(self) -> np.ndarray:
        """The tracked points that leave the safe envelope.

        Returns
        -------
        (M, 2) float64
            The offending points in box coordinates, in mm. Empty when the
            design stays inside the box.
        """
        box = self.box
        chunks = [self.mount.a.reshape(1, 2)]
        second = self.mount.a + float(self.spacing) * self.mount.axis
        chunks.append(second.reshape(1, 2))
        valid = np.asarray(self.valid, dtype=bool).reshape(-1)
        if valid.size and bool(np.any(valid)):
            chunks.append(np.asarray(self.knees_e, dtype=np.float64)[valid])
            chunks.append(np.asarray(self.knees_f, dtype=np.float64)[valid])
            chunks.append(np.asarray(self.feet, dtype=np.float64)[valid])
        points = np.concatenate(chunks, axis=0)
        x = points[:, 0]
        y = points[:, 1]
        outside = (
            (x < box.x_min)
            | (x > box.x_max)
            | (y < box.y_min)
            | (y > box.y_max)
        )
        return points[outside]


def spacing_is_pinned(*, packaging: bool, allow_slide_b: bool) -> bool:
    """Whether the chassis spacing is pinned by the motor placement.

    In packaging mode the chassis spacing is the distance between the two
    motors, and the user placed those by hand. As long as the optimizer may
    not slide pivot B along the A-B axis, that distance is a constant of the
    run, so the configured d_bounds must not reject it: the d input is
    greyed out, and a design the user cannot change must not be refused.

    Parameters
    ----------
    packaging : bool
        True when the packaging mode is active.
    allow_slide_b : bool
        True when the optimizer may slide pivot B along the A-B axis. The
        spacing is then a variable of the search, and the d_bounds
        constrain it.

    Returns
    -------
    bool
        True when the spacing is a constant that the bounds must ignore.
    """
    return bool(packaging) and not bool(allow_slide_b)


def _config_for_spacing(config: EvalConfig, spacing: float) -> EvalConfig:
    """The config whose ``d_bounds`` contain the chassis spacing.

    In packaging mode the chassis spacing comes from the motor placement
    inside the box, so the configured bounds must not reject it. The bounds
    are widened to contain the spacing and never narrowed, which keeps the
    core ``bounds`` violation term quiet for the design under test.

    Parameters
    ----------
    config : EvalConfig
        The configuration of the run.
    spacing : float
        The chassis spacing in mm.

    Returns
    -------
    EvalConfig
        The widened configuration.
    """
    low = float(config.d_bounds[0])
    high = float(config.d_bounds[1])
    new_low = min(low, float(spacing))
    new_high = max(high, float(spacing))
    if not (0.0 < new_low < new_high):
        new_low = max(0.5 * new_low, 1e-6)
        new_high = new_low * 2.0
    return replace(config, d_bounds=(new_low, new_high))


def _mechanism_points(
    params: MechanismParams,
    report: PathEvalReport,
    mount: MotorMount,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The tracked knees and foot of a report, in box coordinates.

    Parameters
    ----------
    params : MechanismParams
        The link dimensions of the evaluated design.
    report : PathEvalReport
        The core report, in chassis coordinates.
    mount : MotorMount
        The chassis motor placement.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        The knees E, the knees F, and the reconstructed foot, each (N, 2)
        float64 in box coordinates.
    """
    angles = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
    foot = np.asarray(report.p, dtype=np.float64).reshape(-1, 2)
    length = float(params.a)
    spacing = float(params.d)
    knee_e = np.column_stack(
        (length * np.cos(angles[:, 0]), length * np.sin(angles[:, 0]))
    )
    knee_f = np.column_stack(
        (spacing + length * np.cos(angles[:, 1]), length * np.sin(angles[:, 1]))
    )
    return (
        local_to_world(knee_e, mount),
        local_to_world(knee_f, mount),
        local_to_world(foot, mount),
    )


def evaluate_packaged_design(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    box: PackagingBox,
    mount: MotorMount,
    *,
    density_factor: float | None = None,
    allow_slide_b: bool = False,
) -> PackagedReport:
    """Evaluate one design against a task path inside a packaging box.

    The target path is given in box coordinates. It is transformed into the
    chassis frame of the core evaluator, evaluated there, and the tracked
    knees and the reconstructed foot are transformed back. Every joint, every
    bar end, and every target point is then checked against the safe inner
    envelope of the box.

    Parameters
    ----------
    params : MechanismParams
        The link dimensions of the candidate design.
    path : TaskPath
        The target foot path, in box coordinates, in mm.
    config : EvalConfig
        Bounds, mode, thresholds, and weights.
    box : PackagingBox
        The packaging box the design has to fit into.
    mount : MotorMount
        The chassis motor placement inside the box.
    density_factor : float or None
        Sampling multiplier. None evaluates at the configured spacing, a
        value of 5 verifies at five times denser sampling.
    allow_slide_b : bool
        True when the optimizer may slide pivot B along the A-B axis. The
        spacing is then a variable of the search, so the d_bounds constrain
        it. With locked motors the spacing comes from the motor placement,
        and the d_bounds must not reject it.

    Returns
    -------
    PackagedReport
        The verdict of the design. ``feasible`` is False as soon as any
        violation term is positive, and ``"envelope"`` joins the rejection
        reasons as soon as a tracked point leaves the safe envelope.
    """
    spacing = float(params.d)
    mount = mount.clamped(box)

    # The bounds of the moving links always apply. The bounds of the chassis
    # spacing only apply when the spacing is a variable of the search: a
    # pinned spacing is the distance of two motors the user placed by hand,
    # and the greyed out d input must not reject it.
    pinned = spacing_is_pinned(packaging=True, allow_slide_b=allow_slide_b)
    core_config = _config_for_spacing(config, spacing) if pinned else config

    if density_factor is None:
        core = evaluate_design(params, _local_path(path, mount), core_config)
    else:
        factor = float(density_factor)
        if not math.isfinite(factor) or factor < 1.0:
            raise ValueError(f"density_factor must be finite and >= 1, got {factor!r}")
        core = verify_design(
            params,
            _local_path(path, mount),
            core_config,
            factor,
        )

    knees_e, knees_f, feet = _mechanism_points(params, core, mount)
    valid = np.asarray(core.valid, dtype=bool).reshape(-1)

    chunks = [mount.a.reshape(1, 2)]
    chunks.append((mount.a + spacing * mount.axis).reshape(1, 2))
    if valid.size and bool(np.any(valid)):
        chunks.append(knees_e[valid])
        chunks.append(knees_f[valid])
        chunks.append(feet[valid])
    tracked = np.concatenate(chunks, axis=0)

    envelope = box.overshoot(tracked) + box.overshoot(
        np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    )
    if not box.is_valid or not mount.is_valid:
        # A degenerate box or a degenerate mount has no safe envelope at
        # all, so the verdict is an envelope failure by construction.
        envelope = max(envelope, float(box.width_mm + box.height_mm))

    violations: dict[str, float] = {
        name: float(value) for name, value in dict(core.violations).items()
    }
    for name in VIOLATION_KEYS:
        violations.setdefault(name, 0.0)
    violations["envelope"] = float(envelope)

    reasons = set(core.rejection_reasons)
    if envelope > 0.0:
        reasons.add("envelope")
    ordered = tuple(sorted(reasons))

    length = float(params.total_length)
    if not ordered:
        penalty = 0.0
        objective = length
    else:
        weighted = 0.0
        for name in VIOLATION_KEYS:
            weighted += float(config.violation_weights[name]) * violations[name]
        penalty = (
            (float(config.l_max) + 1000.0)
            + weighted
            + ENVELOPE_PENALTY_WEIGHT * envelope
            + 0.01 * length
        )
        objective = penalty

    return PackagedReport(
        feasible=not ordered,
        length=length,
        objective=float(objective),
        penalty=float(penalty),
        envelope_violation=float(envelope),
        rejection_reasons=ordered,
        violations=violations,
        report=core,
        box=box,
        mount=mount,
        spacing=spacing,
        knees_e=knees_e,
        knees_f=knees_f,
        feet=feet,
        valid=valid,
    )


def _local_path(path: TaskPath, mount: MotorMount) -> TaskPath:
    """The task path expressed in the chassis frame.

    Parameters
    ----------
    path : TaskPath
        The path in box coordinates.
    mount : MotorMount
        The chassis motor placement.

    Returns
    -------
    TaskPath
        The same path in chassis coordinates.
    """
    points = world_to_local(np.asarray(path.points, dtype=np.float64), mount)
    return TaskPath(points=points, name=path.name, closed=bool(path.closed))


# --------------------------------------------------------------------------
# Constrained optimization
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackagedOptimizationResult:
    """The outcome of a packaging-aware search.

    The fields mirror :class:``five_bar.types.OptimizationResult``, with the
    packaging specifics added: the mount that carries the selected design
    and the packaged reports of both sampling densities.

    Attributes
    ----------
    success : bool
        True only when the design passed at the optimization density and
        also at the dense verification.
    found_feasible : bool
        True when the selected design passed at the optimization density.
    verified_feasible : bool
        True when it also passed at the dense verification.
    x : (3,) float64
        The selected design [d, a, b], in mm.
    objective : float
        The length of a feasible design, the penalty otherwise.
    report : PackagedReport
        The verdict at the optimization density.
    verified_report : PackagedReport
        The verdict at the dense verification.
    mount : MotorMount
        The chassis motor placement the selected design belongs to. When the
        optimizer was allowed to slide B, this mount carries the slid pivot.
    n_evaluations : int
        The number of scored candidates.
    runtime_s : float
        The wall clock duration of the search, in seconds.
    seeds : (S,) int64
        The random seeds of the run.
    seed_best_x : (S, 3) float64
        The best design per seed.
    seed_best_objective : (S,) float64
        The objective of the best design of each seed.
    seed_feasible : (S,) bool
        True for a seed that found a feasible design.
    baseline_x : (3,) float64 or None
        The declared baseline design, when one was supplied.
    baseline_objective : float or None
        The objective of the baseline.
    improvement : float or None
        ``baseline_objective - objective``. Positive means shorter links.
    """

    success: bool
    found_feasible: bool
    verified_feasible: bool
    x: np.ndarray
    objective: float
    report: PackagedReport
    verified_report: PackagedReport
    mount: MotorMount
    n_evaluations: int
    runtime_s: float
    seeds: np.ndarray
    seed_best_x: np.ndarray
    seed_best_objective: np.ndarray
    seed_feasible: np.ndarray
    baseline_x: np.ndarray | None = None
    baseline_objective: float | None = None
    improvement: float | None = None


def slide_bounds(
    mount: MotorMount,
    box: PackagingBox,
    d_bounds: Sequence[float] | None = None,
) -> tuple[float, float]:
    """The range of chassis spacings that keep both pivots inside the box.

    Parameters
    ----------
    mount : MotorMount
        The chassis motor placement. Pivot A and the axis towards B are
        held fixed; only the spacing along that axis may change.
    box : PackagingBox
        The packaging box both pivots have to stay inside.
    d_bounds : sequence of float or None
        Optional configured lower and upper chassis spacing. The geometric
        slide range is intersected with these bounds.

    Returns
    -------
    tuple[float, float]
        The lower and the upper spacing, in mm. The bounds are equal when no
        positive spacing satisfies the constraint.
    """
    axis = mount.axis
    origin = mount.a
    low = MIN_MOUNT_SPACING_MM
    high = math.inf
    for index, (lower, upper) in enumerate(
        ((box.x_min, box.x_max), (box.y_min, box.y_max))
    ):
        component = float(axis[index])
        start = float(origin[index])
        if abs(component) < 1e-12:
            if not (lower <= start <= upper):
                return (low, low)
            continue
        if component > 0.0:
            low = max(low, (lower - start) / component)
            high = min(high, (upper - start) / component)
        else:
            low = max(low, (upper - start) / component)
            high = min(high, (lower - start) / component)
    if high < low:
        high = low
    if d_bounds is not None:
        configured = tuple(float(value) for value in d_bounds)
        if len(configured) != 2:
            raise ValueError("d_bounds must contain a lower and an upper spacing")
        low = max(low, configured[0])
        high = min(high, configured[1])
        if high < low:
            high = low
    return (float(low), float(high))


class _Tracker:
    """Collects the best candidates of a packaging search.

    The tracker keeps the best few candidates, not only the best one. The
    search pushes the link lengths against the boundary of the feasible set,
    so the single best candidate is often razor-thin. Keeping a few of them
    lets the run verify them one by one and pick the first that survives.

    Attributes
    ----------
    n_evaluations : int
        The number of scored candidates.
    best : list[tuple[np.ndarray, float, PackagedReport]]
        The best candidates seen, ordered by objective.
    seed_best : tuple[np.ndarray, float, PackagedReport] or None
        The best feasible candidate of the current seed.
    """

    __slots__ = ("n_evaluations", "best", "seed_best", "keep")

    def __init__(self, keep: int = 8) -> None:
        self.n_evaluations = 0
        self.best: list[tuple[np.ndarray, float, PackagedReport]] = []
        self.seed_best: tuple[np.ndarray, float, PackagedReport] | None = None
        self.keep = int(keep)

    def begin_seed(self) -> None:
        """Forget the per-seed best before a new seed starts."""
        self.seed_best = None

    def observe(
        self,
        candidate: np.ndarray,
        report: PackagedReport,
    ) -> None:
        """Record one scored candidate."""
        self.n_evaluations += 1
        objective = float(report.objective)
        vector = np.asarray(candidate, dtype=np.float64)
        self.best.append((vector, objective, report))
        self.best.sort(key=lambda item: item[1])
        del self.best[self.keep:]
        if report.feasible and (
            self.seed_best is None or objective < self.seed_best[1]
        ):
            self.seed_best = (vector, objective, report)


def optimize_packaged_design(
    path: TaskPath,
    config: EvalConfig,
    box: PackagingBox,
    mount: MotorMount,
    *,
    allow_slide_b: bool = False,
    seeds: Sequence[int] = (0,),
    max_iterations: int = 100,
    population_size: int = 15,
    tolerance: float = 1e-6,
    baseline: MechanismParams | None = None,
) -> PackagedOptimizationResult:
    """Search link dimensions that keep the whole motion inside the box.

    With ``allow_slide_b=False` the motors stay where the user put them,
    the chassis spacing ``d = ||B - A||`` is fixed, and the search covers
    the two dimensions ``[a, b]``. With ``allow_slide_b=True` pivot A
    and the axis towards B are held fixed while the spacing slides along that
    axis, and the search covers the three dimensions ``[d, a, b]``; the
    upper spacing is clamped so that both pivots stay inside the safe inner
    envelope.

    The candidates are scored at the verification density, because the
    ordinary sampling can miss the critical samples of a path altogether and
    a design that only holds there is not a valid packaging answer. The
    winner is reported at both densities, and the envelope is checked again
    on every dense frame.

    Parameters
    ----------
    path : TaskPath
        The target foot path, in box coordinates.
    config : EvalConfig
        Bounds, mode, thresholds, and weights. With locked motors the
        ``d_bounds`` do not constrain the search: in packaging mode the
        chassis spacing comes from the motor placement inside the box. When
        the optimizer may slide pivot B, the spacing is a variable of the
        search, and the ``d_bounds`` constrain it.
    box : PackagingBox
        The packaging box the design has to fit into.
    mount : MotorMount
        The chassis motor placement.
    allow_slide_b : bool
        True to let the optimizer slide pivot B along the A-B axis.
    seeds : Sequence[int]
        Random seeds, one differential-evolution run each.
    max_iterations : int
        Maximum generations per seed.
    population_size : int
        Population size per seed, multiplied by the number of design
        variables by SciPy.
    tolerance : float
        Convergence tolerance passed to the optimizer.
    baseline : MechanismParams or None
        An optional declared baseline, evaluated against the same box.

    Returns
    -------
    PackagedOptimizationResult
        The selected design and both verdicts. ``success`` is True only
        when the design is feasible at both densities.

    Raises
    ------
    ValueError
        For an empty seed list, a negative iteration budget, or a population
        smaller than one.
    """
    seed_values = [int(value) for value in seeds]
    if not seed_values:
        raise ValueError("at least one seed is required")
    if int(max_iterations) < 0:
        raise ValueError(f"max_iterations must be non-negative, got {max_iterations!r}")
    if int(population_size) < 1:
        raise ValueError(f"population_size must be at least 1, got {population_size!r}")
    if not np.isfinite(tolerance) or float(tolerance) < 0.0:
        raise ValueError(f"tolerance must be finite and non-negative, got {tolerance!r}")

    mount = mount.clamped(box)
    tracker = _Tracker()
    seed_keyword = _seed_keyword()

    if allow_slide_b:
        # The geometric slide range and the configured spacing bounds are
        # intersected, so every candidate satisfies both.
        low, high = slide_bounds(mount, box, config.d_bounds)
        bounds = [
            (low, high),
            (float(config.a_bounds[0]), float(config.a_bounds[1])),
            (float(config.b_bounds[0]), float(config.b_bounds[1])),
        ]

        def design(candidate: np.ndarray) -> tuple[np.ndarray, MechanismParams, MotorMount]:
            """The design vector, the link dimensions, and the mount of a candidate."""
            spacing = float(candidate[0])
            params = MechanismParams(
                d=spacing,
                a=float(candidate[1]),
                b=float(candidate[2]),
            )
            vector = np.array([spacing, params.a, params.b], dtype=np.float64)
            return vector, params, mount.slid(spacing)

    else:
        spacing = mount.distance
        if not mount.is_valid:
            raise ValueError(
                "the motor placement is degenerate: the two pivots must be at "
                f"least {MIN_MOUNT_SPACING_MM} mm apart"
            )
        bounds = [
            (float(config.a_bounds[0]), float(config.a_bounds[1])),
            (float(config.b_bounds[0]), float(config.b_bounds[1])),
        ]

        def design(candidate: np.ndarray) -> tuple[np.ndarray, MechanismParams, MotorMount]:
            """The design vector, the link dimensions, and the mount of a candidate."""
            params = MechanismParams(
                d=spacing,
                a=float(candidate[0]),
                b=float(candidate[1]),
            )
            vector = np.array([spacing, params.a, params.b], dtype=np.float64)
            return vector, params, mount

    def objective(candidate: np.ndarray) -> float:
        """Scalar objective handed to the differential evolution search.

        The candidates are scored at the verification density. The ordinary
        sampling can miss the critical samples of a path altogether, and a
        design that only holds at that sampling is not a valid packaging
        answer: its motion leaves the box between two samples.
        """
        vector, params, candidate_mount = design(candidate)
        report = evaluate_packaged_design(
            params,
            path,
            config,
            box,
            candidate_mount,
            density_factor=float(config.verify_density_factor),
            allow_slide_b=allow_slide_b,
        )
        tracker.observe(vector, report)
        return float(report.objective)

    baseline_x: np.ndarray | None = None
    baseline_objective: float | None = None
    if baseline is not None:
        baseline_report = evaluate_packaged_design(
            baseline, path, config, box, mount, allow_slide_b=allow_slide_b
        )
        baseline_x = baseline.as_array()
        baseline_objective = float(baseline_report.objective)

    seed_best_x = np.full((len(seed_values), 3), np.nan, dtype=np.float64)
    seed_best_objective = np.full(len(seed_values), np.nan, dtype=np.float64)
    seed_feasible = np.zeros(len(seed_values), dtype=bool)

    start = time.perf_counter()
    for index, seed in enumerate(seed_values):
        tracker.begin_seed()
        differential_evolution(
            objective,
            bounds=bounds,
            maxiter=int(max_iterations),
            popsize=int(population_size),
            tol=float(tolerance),
            polish=False,
            **{seed_keyword: seed},
        )
        best = tracker.seed_best
        if best is not None:
            seed_best_x[index] = best[0]
            seed_best_objective[index] = best[1]
            seed_feasible[index] = True
    runtime = time.perf_counter() - start

    if not tracker.best:
        raise RuntimeError("the search scored no candidate at all")

    # The winner is the best candidate that survives the dense
    # verification. The candidates are scored at that density already, but
    # the check is repeated here, so the reported design is one the
    # verification pass has confirmed.
    selected: tuple[np.ndarray, float] | None = None
    fallback: tuple[np.ndarray, float] | None = None
    for vector, objective_value, _report in tracker.best:
        if fallback is None:
            fallback = (vector, objective_value)
        candidate_mount = (
            mount.slid(float(vector[0])) if allow_slide_b else mount
        )
        params = MechanismParams(
            d=float(vector[0]) if allow_slide_b else mount.distance,
            a=float(vector[1]),
            b=float(vector[2]),
        )
        dense = evaluate_packaged_design(
            params,
            path,
            config,
            box,
            candidate_mount,
            density_factor=float(config.verify_density_factor),
            allow_slide_b=allow_slide_b,
        )
        if dense.feasible:
            selected = (vector, objective_value)
            break

    if selected is None:
        assert fallback is not None
        selected = fallback
    vector, objective_value = selected

    final_mount = mount.slid(float(vector[0])) if allow_slide_b else mount
    params = MechanismParams(
        d=float(vector[0]) if allow_slide_b else mount.distance,
        a=float(vector[1]),
        b=float(vector[2]),
    )

    # The winner is reported at both densities.
    report = evaluate_packaged_design(
        params, path, config, box, final_mount, allow_slide_b=allow_slide_b
    )
    verified_report = evaluate_packaged_design(
        params,
        path,
        config,
        box,
        final_mount,
        density_factor=float(config.verify_density_factor),
        allow_slide_b=allow_slide_b,
    )

    found_feasible = bool(report.feasible)
    verified_feasible = bool(verified_report.feasible)
    improvement = None
    if baseline_objective is not None:
        improvement = float(baseline_objective - objective_value)

    return PackagedOptimizationResult(
        success=found_feasible and verified_feasible,
        found_feasible=found_feasible,
        verified_feasible=verified_feasible,
        x=np.array(vector, dtype=np.float64),
        objective=float(objective_value),
        report=report,
        verified_report=verified_report,
        mount=final_mount,
        n_evaluations=tracker.n_evaluations,
        runtime_s=float(runtime),
        seeds=np.asarray(seed_values, dtype=np.int64),
        seed_best_x=seed_best_x,
        seed_best_objective=seed_best_objective,
        seed_feasible=seed_feasible,
        baseline_x=baseline_x,
        baseline_objective=baseline_objective,
        improvement=improvement,
    )

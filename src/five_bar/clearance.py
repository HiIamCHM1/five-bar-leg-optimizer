"""Headless sampled 2.5D physical-clearance evaluation.

This module answers one question about a leg design: on the *exact* samples
of a walking cycle, does every part of the leg stay clear of every other
part, and does every hinge keep a workable folding angle?

The rules live in ``leg_suite_spec.md`` section 8:

* section 8.1 fixes the geometry contracts;
* section 8.2 gives the Z activation rule;
* sections 8.3 and 8.4 give the body and the hardware pair policies;
* section 8.5 gives the folding angles;
* section 8.6 gives the signed-distance metric and the witnesses;
* section 8.7 gives the verdict.

The module owns one canonical part registry. A caller supplies dimensions and
Z spans, never arbitrary placements, so an unsupported part name can never
reach the pair loop.

Three honest limits are part of the contract and travel with every report:

* the metric is a sampled 2.5D XY screen, not a continuous-time collision
  proof, and it is not a full 3D Euclidean distance;
* a negative metric is an overlap metric of the primitive, not a general
  minimum translation distance;
* a negative metric at a positive axial gap is an axial-margin or projection
  failure, never a claim of a proven 3D interpenetration.

Nothing here imports Qt, so the whole module runs on a machine with no
display.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .extended import ExtendedLinkParams, extended_ik
from .leg_types import (
    ClearanceConfig,
    ClearanceFinding,
    ClearanceReport,
    HingeClearance,
    PairClearance,
    PhysicalLegGeometry,
    WalkingCycle,
    ZSpan,
)

__all__ = ["LEFT_BRANCH_CONVENTION", "check_physical_clearance"]

#: The branch convention of this module. The left chain is inverted on the
#: *toe tip* T, so its sign follows ``(T - A) x (E - A)`` and not the
#: foot-based convention of the original five-bar.
LEFT_BRANCH_CONVENTION = "extended_target_T"

#: The private tolerance on the mount spacing comparison, in mm.
_MOUNT_TOLERANCE_MM = 1e-9

#: The dimensionless singularity tolerance of spec section 6.4.
_SINGULARITY_TOLERANCE = 1e-9

#: The tolerance that calls two close solutions equal, in mm. It is far
#: below any physical meaning: it only keeps the ordering of equal
#: solutions stable against the last bits of a floating-point sum.
_TIE_TOLERANCE_MM = 1e-9

#: The number of samples used to bracket the minimum of a signed distance
#: along a capsule segment. The bracket is refined afterwards.
_SEGMENT_SAMPLES = 65

#: The joints whose centres the hardware registry knows.
_JOINT_NAMES: tuple[str, ...] = ("A", "B", "E", "F", "P")


# --------------------------------------------------------------------------
# Primitive geometry
# --------------------------------------------------------------------------


class _ClosestPoints(NamedTuple):
    """The closest solution of a two-segment query.

    Attributes
    ----------
    distance : float
        The distance between the two segments, in mm.
    s, t : float
        The parameters of the closest solution on the first and the second
        segment.
    point_a, point_b : (2,) float64
        The two closest points, in the order of the two segments.
    """

    distance: float
    s: float
    t: float
    point_a: np.ndarray
    point_b: np.ndarray


class _PointSegment(NamedTuple):
    """The closest solution of a point-to-segment query.

    Attributes
    ----------
    distance : float
        The distance from the point to the segment, in mm.
    t : float
        The parameter of the closest point on the segment.
    point : (2,) float64
        The closest point on the segment.
    """

    distance: float
    t: float
    point: np.ndarray


def _as_point(value) -> np.ndarray:
    """Coerce a value into a (2,) float64 point.

    Parameters
    ----------
    value : array-like
        The point.

    Returns
    -------
    (2,) float64
        The point.
    """
    return np.asarray(value, dtype=np.float64).reshape(2)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a value into a closed interval.

    Parameters
    ----------
    value : float
        The value.
    low : float
        The lower bound.
    high : float
        The upper bound.

    Returns
    -------
    float
        The clamped value.
    """
    return low if value < low else (high if value > high else value)


def _point_segment_distance(point, start, end) -> _PointSegment:
    """The distance from a point to a segment.

    Parameters
    ----------
    point : array-like
        The point, in mm.
    start, end : array-like
        The ends of the segment, in mm.

    Returns
    -------
    _PointSegment
        The distance, the segment parameter, and the closest point.
    """
    target = _as_point(point)
    first = _as_point(start)
    second = _as_point(end)
    direction = second - first
    squared = float(direction @ direction)
    if squared <= 0.0:
        parameter = 0.0
    else:
        parameter = _clamp(float((target - first) @ direction) / squared)
    closest = first + parameter * direction
    return _PointSegment(float(np.linalg.norm(target - closest)), parameter, closest)


def _segment_segment_distance(start_a, end_a, start_b, end_b) -> _ClosestPoints:
    """The distance between two segments.

    Every boundary solution and the interior solution are collected, and
    the smallest distance wins. Two solutions of the same distance are
    ordered by their segment parameters ``(s, t)``, so the answer does not
    depend on the order of the candidates.

    Parameters
    ----------
    start_a, end_a : array-like
        The ends of the first segment, in mm.
    start_b, end_b : array-like
        The ends of the second segment, in mm.

    Returns
    -------
    _ClosestPoints
        The distance, the two parameters, and the two closest points.
    """
    a0 = _as_point(start_a)
    a1 = _as_point(end_a)
    b0 = _as_point(start_b)
    b1 = _as_point(end_b)

    d1 = a1 - a0
    d2 = b1 - b0
    aa = float(d1 @ d1)
    ee = float(d2 @ d2)

    candidates: list[tuple[float, float]] = []
    if aa > 0.0 and ee > 0.0:
        offset = a0 - b0
        f = float(d2 @ offset)
        c = float(d1 @ offset)
        bdot = float(d1 @ d2)
        denominator = aa * ee - bdot * bdot
        if denominator > 0.0:
            # The two segments are not parallel: the closest points are
            # interior, on the common perpendicular.
            s = (bdot * f - c * ee) / denominator
            t = (bdot * s + f) / ee
            candidates.append((s, t))
        # The four boundary solutions: one end of one segment against the
        # other segment. They also carry the parallel case, where the
        # distance is reached on a whole interval.
        candidates.append((0.0, f / ee))
        candidates.append((1.0, float(d2 @ (a1 - b0)) / ee))
        candidates.append((-c / aa, 0.0))
        candidates.append((float(d1 @ (b1 - a0)) / aa, 1.0))
    elif aa > 0.0:
        candidates.append((float(d1 @ (b0 - a0)) / aa, 0.0))
    elif ee > 0.0:
        candidates.append((0.0, float(d2 @ (a0 - b0)) / ee))
    else:
        candidates.append((0.0, 0.0))

    best: tuple[float, float, float, np.ndarray, np.ndarray] | None = None
    for raw_s, raw_t in candidates:
        s = _clamp(raw_s)
        t = _clamp(raw_t)
        point_a = a0 + s * d1
        point_b = b0 + t * d2
        distance = float(np.linalg.norm(point_a - point_b))
        if best is None:
            best = (distance, s, t, point_a, point_b)
            continue
        tolerance = _TIE_TOLERANCE_MM * max(1.0, abs(distance), abs(best[0]))
        if distance < best[0] - tolerance:
            best = (distance, s, t, point_a, point_b)
        elif abs(distance - best[0]) <= tolerance and (s, t) < (best[1], best[2]):
            best = (distance, s, t, point_a, point_b)
    assert best is not None
    return _ClosestPoints(*best)


def _signed_distance_point_box(point, box_center, box_size) -> tuple[float, np.ndarray]:
    """The signed distance from a point to an axis-aligned box.

    Outside the box the distance is the usual Euclidean distance to the
    box. Inside the box it is the negative distance to the nearest edge.
    The closest boundary point is returned as well, because it is the core
    point of the box in every witness.

    Parameters
    ----------
    point : array-like
        The point, in mm.
    box_center : array-like
        The centre of the box, in mm.
    box_size : array-like
        The full X and Y sizes of the box, in mm.

    Returns
    -------
    tuple[float, (2,) float64]
        The signed distance in mm, and the closest point of the box
        boundary.
    """
    target = _as_point(point)
    center = _as_point(box_center)
    half = _as_point(box_size) / 2.0

    dx = float(target[0] - center[0])
    dy = float(target[1] - center[1])
    outside_x = abs(dx) - float(half[0])
    outside_y = abs(dy) - float(half[1])
    sign_x = 1.0 if dx >= 0.0 else -1.0
    sign_y = 1.0 if dy >= 0.0 else -1.0

    if outside_x > 0.0 and outside_y > 0.0:
        closest = np.array(
            [center[0] + sign_x * half[0], center[1] + sign_y * half[1]],
            dtype=np.float64,
        )
        return float(math.hypot(outside_x, outside_y)), closest
    if outside_x > 0.0:
        closest = np.array(
            [center[0] + sign_x * half[0], target[1]], dtype=np.float64
        )
        return float(outside_x), closest
    if outside_y > 0.0:
        closest = np.array(
            [target[0], center[1] + sign_y * half[1]], dtype=np.float64
        )
        return float(outside_y), closest

    inside_x = float(half[0]) - abs(dx)
    inside_y = float(half[1]) - abs(dy)
    if inside_x <= inside_y:
        closest = np.array(
            [center[0] + sign_x * half[0], target[1]], dtype=np.float64
        )
        return -inside_x, closest
    closest = np.array(
        [target[0], center[1] + sign_y * half[1]], dtype=np.float64
    )
    return -inside_y, closest


# --------------------------------------------------------------------------
# The primitive metrics of spec section 8.6
# --------------------------------------------------------------------------


def _capsule_capsule_metric(
    segment_a: tuple[np.ndarray, np.ndarray],
    radius_a: float,
    segment_b: tuple[np.ndarray, np.ndarray],
    radius_b: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """The capsule-capsule metric and its two core points.

    Parameters
    ----------
    segment_a, segment_b : tuple of (2,) float64
        The centerlines of the two capsules, in mm.
    radius_a, radius_b : float
        The capsule radii, in mm.

    Returns
    -------
    tuple[float, (2,) float64, (2,) float64]
        The metric in mm, and the two core points.
    """
    closest = _segment_segment_distance(
        segment_a[0], segment_a[1], segment_b[0], segment_b[1]
    )
    return closest.distance - radius_a - radius_b, closest.point_a, closest.point_b


def _circle_circle_metric(
    center_a: np.ndarray,
    radius_a: float,
    center_b: np.ndarray,
    radius_b: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """The circle-circle metric and its two core points.

    Parameters
    ----------
    center_a, center_b : (2,) float64
        The circle centres, in mm.
    radius_a, radius_b : float
        The circle radii, in mm.

    Returns
    -------
    tuple[float, (2,) float64, (2,) float64]
        The metric in mm, and the two core points.
    """
    first = _as_point(center_a)
    second = _as_point(center_b)
    distance = float(np.linalg.norm(second - first))
    return distance - radius_a - radius_b, first, second


def _capsule_circle_metric(
    segment: tuple[np.ndarray, np.ndarray],
    radius_capsule: float,
    center: np.ndarray,
    radius_circle: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """The capsule-circle metric and its two core points.

    Parameters
    ----------
    segment : tuple of (2,) float64
        The centerline of the capsule, in mm.
    radius_capsule : float
        The capsule radius, in mm.
    center : (2,) float64
        The circle centre, in mm.
    radius_circle : float
        The circle radius, in mm.

    Returns
    -------
    tuple[float, (2,) float64, (2,) float64]
        The metric in mm, the core point on the capsule centerline, and the
        circle centre.
    """
    closest = _point_segment_distance(center, segment[0], segment[1])
    metric = closest.distance - radius_capsule - radius_circle
    return metric, closest.point, _as_point(center)


def _circle_box_metric(
    center: np.ndarray,
    radius: float,
    box_center: np.ndarray,
    box_size: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """The circle-box metric and its two core points.

    Parameters
    ----------
    center : (2,) float64
        The circle centre, in mm.
    radius : float
        The circle radius, in mm.
    box_center : (2,) float64
        The centre of the box, in mm.
    box_size : (2,) float64
        The full X and Y sizes of the box, in mm.

    Returns
    -------
    tuple[float, (2,) float64, (2,) float64]
        The metric in mm, the circle centre, and the closest point of the
        box boundary.
    """
    signed, boundary = _signed_distance_point_box(center, box_center, box_size)
    return signed - radius, _as_point(center), boundary


def _capsule_box_metric(
    segment: tuple[np.ndarray, np.ndarray],
    radius_capsule: float,
    box_center: np.ndarray,
    box_size: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """The capsule-box metric and its two core points.

    The metric is the smallest signed distance from the box to a point of
    the capsule centerline, less the capsule radius.

    Parameters
    ----------
    segment : tuple of (2,) float64
        The centerline of the capsule, in mm.
    radius_capsule : float
        The capsule radius, in mm.
    box_center : (2,) float64
        The centre of the box, in mm.
    box_size : (2,) float64
        The full X and Y sizes of the box, in mm.

    Returns
    -------
    tuple[float, (2,) float64, (2,) float64]
        The metric in mm, the core point on the capsule centerline, and the
        closest point of the box boundary.
    """
    start = _as_point(segment[0])
    end = _as_point(segment[1])

    best_value = math.inf
    best_parameter = 0.0
    for index in range(_SEGMENT_SAMPLES):
        parameter = index / float(_SEGMENT_SAMPLES - 1)
        value = _signed_distance_point_box(
            start + parameter * (end - start), box_center, box_size
        )[0]
        if value < best_value:
            best_value = value
            best_parameter = parameter

    # The bracket around the best sample is refined, because the signed
    # distance is not a smooth function of the parameter.
    low = max(0.0, best_parameter - 1.0 / float(_SEGMENT_SAMPLES - 1))
    high = min(1.0, best_parameter + 1.0 / float(_SEGMENT_SAMPLES - 1))
    if high > low:
        golden = 0.5 * (math.sqrt(5.0) - 1.0)
        left = high - golden * (high - low)
        right = low + golden * (high - low)
        f_left = _signed_distance_point_box(
            start + left * (end - start), box_center, box_size
        )[0]
        f_right = _signed_distance_point_box(
            start + right * (end - start), box_center, box_size
        )[0]
        for _ in range(80):
            if f_left <= f_right:
                high = right
                right = left
                f_right = f_left
                left = high - golden * (high - low)
                f_left = _signed_distance_point_box(
                    start + left * (end - start), box_center, box_size
                )[0]
            else:
                low = left
                left = right
                f_left = f_right
                right = low + golden * (high - low)
                f_right = _signed_distance_point_box(
                    start + right * (end - start), box_center, box_size
                )[0]
        parameter = 0.5 * (low + high)
        value = _signed_distance_point_box(
            start + parameter * (end - start), box_center, box_size
        )[0]
        if value < best_value:
            best_value = value
            best_parameter = parameter

    core = start + best_parameter * (end - start)
    _signed, boundary = _signed_distance_point_box(core, box_center, box_size)
    return best_value - radius_capsule, core, boundary


def _witnesses(
    core_a: np.ndarray,
    core_b: np.ndarray,
    radius_a: float,
    radius_b: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The two boundary points that face toward each other.

    The normal is the direction from the first core point to the second.
    When the two core points coincide, the deterministic normal ``(1, 0)``
    is used instead.

    Parameters
    ----------
    core_a, core_b : (2,) float64
        The two core points, in mm.
    radius_a, radius_b : float
        The two radii, in mm. A box carries a zero radius.

    Returns
    -------
    tuple[(2,) float64, (2,) float64]
        The witness of the first part and the witness of the second part.
    """
    first = _as_point(core_a)
    second = _as_point(core_b)
    delta = second - first
    length = float(np.linalg.norm(delta))
    if length > 0.0:
        normal = delta / length
    else:
        normal = np.array([1.0, 0.0], dtype=np.float64)
    return first + radius_a * normal, second - radius_b * normal


# --------------------------------------------------------------------------
# The canonical part registry
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Part:
    """One part of the canonical registry.

    Attributes
    ----------
    name : str
        The canonical part ID.
    kind : str
        "capsule", "circle", or "box".
    span : ZSpan
        The Z span of the part.
    radius_mm : float
        The radius of a capsule or a circle. A box carries a zero radius.
    start, end : str
        The names of the two pose points of a capsule centerline.
    anchor : str
        The name of the pose point of a circle centre.
    box_center, box_size : tuple of float
        The centre and the full size of a box, in mm.
    """

    name: str
    kind: str
    span: ZSpan
    radius_mm: float
    start: str = ""
    end: str = ""
    anchor: str = ""
    box_center: tuple[float, float] = (0.0, 0.0)
    box_size: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class _Shape:
    """One part resolved at one sample.

    Attributes
    ----------
    kind : str
        "capsule", "circle", or "box".
    radius_mm : float
        The radius of the shape.
    start, end : (2,) float64 or None
        The centerline of a capsule.
    center : (2,) float64 or None
        The centre of a circle.
    box_center, box_size : (2,) float64 or None
        The centre and the full size of a box.
    """

    kind: str
    radius_mm: float
    start: np.ndarray | None = None
    end: np.ndarray | None = None
    center: np.ndarray | None = None
    box_center: np.ndarray | None = None
    box_size: np.ndarray | None = None


#: The links that are pinned at every joint. The toe is pinned at P only
#: when the leg carries one.
_PINNED_LINKS: dict[str, tuple[str, ...]] = {
    "A": ("prox_L",),
    "B": ("prox_R",),
    "E": ("prox_L", "dist_L"),
    "F": ("prox_R", "dist_R"),
    "P": ("dist_L", "dist_R", "toe"),
}


def _build_parts(
    params: ExtendedLinkParams, geometry: PhysicalLegGeometry
) -> tuple[_Part, ...]:
    """Build the canonical part registry of one design.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design, which decides whether the leg carries a toe.
    geometry : PhysicalLegGeometry
        The dimensions and the Z spans of the parts.

    Returns
    -------
    tuple of _Part
        The parts of the registry.
    """
    links = geometry.links
    parts: list[_Part] = [
        _Part("prox_L", "capsule", links.prox_l.z_span, links.prox_l.radius_mm, start="A", end="E"),
        _Part("dist_L", "capsule", links.dist_l.z_span, links.dist_l.radius_mm, start="E", end="P"),
        _Part("prox_R", "capsule", links.prox_r.z_span, links.prox_r.radius_mm, start="B", end="F"),
        _Part("dist_R", "capsule", links.dist_r.z_span, links.dist_r.radius_mm, start="F", end="P"),
    ]

    has_toe = float(params.toe_length_mm) > 0.0
    if has_toe:
        parts.append(
            _Part("toe", "capsule", links.toe.z_span, links.toe.radius_mm, start="P", end="T")
        )

    if geometry.foot_pad is not None:
        parts.append(
            _Part(
                "foot_pad",
                "circle",
                geometry.foot_pad.z_span,
                geometry.foot_pad.radius_mm,
                anchor="T" if has_toe else "P",
            )
        )

    if geometry.bracket is not None:
        bracket = geometry.bracket
        parts.append(
            _Part(
                "chassis_bracket",
                "box",
                bracket.z_span,
                0.0,
                box_center=bracket.center_xy_mm,
                box_size=bracket.size_xy_mm,
            )
        )

    if geometry.motor_cans is not None:
        parts.append(
            _Part(
                "motor_A",
                "circle",
                geometry.motor_cans.motor_a.z_span,
                geometry.motor_cans.motor_a.radius_mm,
                anchor="A",
            )
        )
        parts.append(
            _Part(
                "motor_B",
                "circle",
                geometry.motor_cans.motor_b.z_span,
                geometry.motor_cans.motor_b.radius_mm,
                anchor="B",
            )
        )

    if geometry.bolt_heads is not None:
        bolts = geometry.bolt_heads
        for joint, spec in (
            ("A", bolts.a),
            ("B", bolts.b),
            ("E", bolts.e),
            ("F", bolts.f),
            ("P", bolts.p),
        ):
            parts.append(
                _Part(f"bolt_{joint}", "circle", spec.z_span, spec.radius_mm, anchor=joint)
            )

    if geometry.spacers is not None:
        spacers = geometry.spacers
        for joint, spec in (
            ("A", spacers.a),
            ("B", spacers.b),
            ("E", spacers.e),
            ("F", spacers.f),
            ("P", spacers.p),
        ):
            parts.append(
                _Part(f"spacer_{joint}", "circle", spec.z_span, spec.radius_mm, anchor=joint)
            )

    return tuple(parts)


def _excluded_pairs(
    params: ExtendedLinkParams, geometry: PhysicalLegGeometry
) -> frozenset[tuple[str, str]]:
    """The pair exclusions of spec sections 8.3 and 8.4.

    A pin exclusion never reaches beyond the interface it belongs to: a
    bolt at a knee is excluded from the links pinned at that knee only, and
    stays checked against every other part.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design, which decides whether the leg carries a toe.
    geometry : PhysicalLegGeometry
        The geometry, which decides which hardware groups exist.

    Returns
    -------
    frozenset of tuple[str, str]
        The excluded pairs, each stored with the two names in lexical order.
    """
    excluded: set[tuple[str, str]] = set()

    def exclude(first: str, second: str) -> None:
        """Record one excluded pair, with the two names in lexical order."""
        if first == second:
            return
        excluded.add((first, second) if first < second else (second, first))

    # The pinned links of the mechanism.
    exclude("prox_L", "dist_L")
    exclude("dist_L", "dist_R")
    exclude("prox_R", "dist_R")

    # The toe is welded to the left shin and shares the P interface with
    # the right shin.
    if float(params.toe_length_mm) > 0.0:
        exclude("dist_L", "toe")
        exclude("dist_R", "toe")

    # The permanent hardware assemblies.
    for member in (
        "prox_L",
        "prox_R",
        "motor_A",
        "motor_B",
        "spacer_A",
        "spacer_B",
        "bolt_A",
        "bolt_B",
    ):
        exclude("chassis_bracket", member)
    for member in ("spacer_A", "bolt_A", "prox_L"):
        exclude("motor_A", member)
    for member in ("spacer_B", "bolt_B", "prox_R"):
        exclude("motor_B", member)

    # The hardware at a joint, against the other hardware at that joint and
    # against the links pinned there.
    for joint in _JOINT_NAMES:
        pinned = _PINNED_LINKS[joint]
        if float(params.toe_length_mm) <= 0.0 and joint == "P":
            pinned = tuple(link for link in pinned if link != "toe")
        for link in pinned:
            exclude(f"spacer_{joint}", link)
            exclude(f"bolt_{joint}", link)
        exclude(f"spacer_{joint}", f"bolt_{joint}")

    # The foot pad is welded to the toe. Without a toe it sits at P, on the
    # interface of the two shins.
    exclude("foot_pad", "toe")
    if float(params.toe_length_mm) <= 0.0:
        exclude("foot_pad", "dist_L")
        exclude("foot_pad", "dist_R")
        # With no toe, the pad is bolted directly to the coaxial P pin stack.
        exclude("foot_pad", "spacer_P")
        exclude("foot_pad", "bolt_P")

    return frozenset(excluded)


def _resolve(part: _Part, points: dict[str, np.ndarray]) -> _Shape:
    """Resolve one part at one sample.

    Parameters
    ----------
    part : _Part
        The part of the registry.
    points : dict[str, (2,) float64]
        The pose points of the sample, in mm.

    Returns
    -------
    _Shape
        The resolved shape.
    """
    if part.kind == "capsule":
        return _Shape(
            "capsule",
            part.radius_mm,
            start=points[part.start],
            end=points[part.end],
        )
    if part.kind == "circle":
        return _Shape("circle", part.radius_mm, center=points[part.anchor])
    return _Shape(
        "box",
        0.0,
        box_center=np.asarray(part.box_center, dtype=np.float64),
        box_size=np.asarray(part.box_size, dtype=np.float64),
    )


def _measure(shape_a: _Shape, shape_b: _Shape) -> tuple[float, np.ndarray, np.ndarray]:
    """The metric of one primitive pair and its two core points.

    Parameters
    ----------
    shape_a, shape_b : _Shape
        The two shapes, in the order of the stored pair.

    Returns
    -------
    tuple[float, (2,) float64, (2,) float64]
        The metric in mm, the core point of the first shape, and the core
        point of the second shape.
    """
    kind_a = shape_a.kind
    kind_b = shape_b.kind
    if kind_a == "capsule" and kind_b == "capsule":
        return _capsule_capsule_metric(
            (shape_a.start, shape_a.end),
            shape_a.radius_mm,
            (shape_b.start, shape_b.end),
            shape_b.radius_mm,
        )
    if kind_a == "circle" and kind_b == "circle":
        return _circle_circle_metric(
            shape_a.center, shape_a.radius_mm, shape_b.center, shape_b.radius_mm
        )
    if kind_a == "capsule" and kind_b == "circle":
        return _capsule_circle_metric(
            (shape_a.start, shape_a.end),
            shape_a.radius_mm,
            shape_b.center,
            shape_b.radius_mm,
        )
    if kind_a == "circle" and kind_b == "capsule":
        metric, core_capsule, core_circle = _capsule_circle_metric(
            (shape_b.start, shape_b.end),
            shape_b.radius_mm,
            shape_a.center,
            shape_a.radius_mm,
        )
        return metric, core_circle, core_capsule
    if kind_a == "circle" and kind_b == "box":
        return _circle_box_metric(
            shape_a.center, shape_a.radius_mm, shape_b.box_center, shape_b.box_size
        )
    if kind_a == "box" and kind_b == "circle":
        metric, core_circle, core_box = _circle_box_metric(
            shape_b.center, shape_b.radius_mm, shape_a.box_center, shape_a.box_size
        )
        return metric, core_box, core_circle
    if kind_a == "capsule" and kind_b == "box":
        return _capsule_box_metric(
            (shape_a.start, shape_a.end),
            shape_a.radius_mm,
            shape_b.box_center,
            shape_b.box_size,
        )
    if kind_a == "box" and kind_b == "capsule":
        metric, core_capsule, core_box = _capsule_box_metric(
            (shape_b.start, shape_b.end),
            shape_b.radius_mm,
            shape_a.box_center,
            shape_a.box_size,
        )
        return metric, core_box, core_capsule
    raise ValueError(f"unsupported shape pair {kind_a}/{kind_b}")


# --------------------------------------------------------------------------
# The pose reconstruction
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


@dataclass(frozen=True, slots=True)
class _Reconstruction:
    """The reconstructed pose of every cycle sample, and the gates on it.

    Attributes
    ----------
    points : list[dict[str, (2,) float64]]
        The pose points of every sample, in mm.
    angles : (N, 2) float64
        The actuated angles in radians.
    valid : (N,) bool
        True where the sample passed every gate.
    finite, branch_ok, residual_ok, singular : (N,) bool
        The individual gates, kept apart so a failure can be named.
    residual : (N,) float64
        The worst loop residual of every sample, in mm.
    mu_a, mu_b : (N,) float64
        The dimensionless singularity margins of spec section 6.4.
    left_sign, right_sign : (N,) int8
        The reconstructed branch signs.
    status_left, status_right : (N,) int8
        The chain status of the inverse kinematics.
    """

    points: list[dict[str, np.ndarray]]
    angles: np.ndarray
    valid: np.ndarray
    finite: np.ndarray
    branch_ok: np.ndarray
    residual_ok: np.ndarray
    singular: np.ndarray
    residual: np.ndarray
    mu_a: np.ndarray
    mu_b: np.ndarray
    left_sign: np.ndarray
    right_sign: np.ndarray
    status_left: np.ndarray
    status_right: np.ndarray


def _reconstruct(
    params: ExtendedLinkParams,
    cycle: WalkingCycle,
    settings: ClearanceConfig,
    mode: tuple[int, int],
) -> _Reconstruction:
    """Reconstruct the pose of every sample and gate it.

    The gates are those of spec sections 6.1 and 6.4: a finite pose, the
    requested branch, the loop and toe residuals, and the determinant
    margins.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design.
    cycle : WalkingCycle
        The cycle, with the exact analytical samples.
    settings : ClearanceConfig
        The evaluation configuration.
    mode : tuple[int, int]
        The working mode.

    Returns
    -------
    _Reconstruction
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

    base_left = params.base_left.reshape(1, 2)
    base_right = params.base_right.reshape(1, 2)

    finite = (
        np.all(np.isfinite(angles), axis=1)
        & np.all(np.isfinite(knees_e), axis=1)
        & np.all(np.isfinite(knees_f), axis=1)
        & np.all(np.isfinite(feet), axis=1)
        & np.all(np.isfinite(tips), axis=1)
    )

    # The left chain is inverted on the toe tip, so its branch sign follows
    # (T - A) x (E - A). The right chain still works on the foot.
    left_sign = _branch_sign(tips - base_left, knees_e - base_left)
    right_sign = _branch_sign(feet - base_right, knees_f - base_right)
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

    # The determinant margins of spec section 6.4. They are dimensionless,
    # and they are the margins of the toe-tip matrices.
    with np.errstate(invalid="ignore", divide="ignore"):
        u_l = (feet - knees_e) / params.b_l
        u_r = (feet - knees_f) / params.b_r
        det_a_p = u_l[:, 0] * u_r[:, 1] - u_l[:, 1] * u_r[:, 0]
        mu_a = np.abs(det_a_p) * (params.b_l / params.b_eff)
        psi_l = np.arctan2(tips[:, 1] - knees_e[:, 1], tips[:, 0] - knees_e[:, 0])
        phi_r = np.arctan2(feet[:, 1] - knees_f[:, 1], feet[:, 0] - knees_f[:, 0])
        mu_b = np.abs(np.sin(psi_l - angles[:, 0]) * np.sin(phi_r - angles[:, 1]))
    singular = (mu_a <= _SINGULARITY_TOLERANCE) | (mu_b <= _SINGULARITY_TOLERANCE)
    singular = singular | ~np.isfinite(mu_a) | ~np.isfinite(mu_b)

    points: list[dict[str, np.ndarray]] = []
    for index in range(int(cycle.n_samples)):
        points.append(
            {
                "A": params.base_left.astype(np.float64),
                "B": params.base_right.astype(np.float64),
                "E": knees_e[index],
                "F": knees_f[index],
                "P": feet[index],
                "T": tips[index],
            }
        )

    return _Reconstruction(
        points=points,
        angles=angles,
        valid=finite & branch_ok & residual_ok & ~singular,
        finite=finite,
        branch_ok=branch_ok,
        residual_ok=residual_ok,
        singular=singular,
        residual=residual,
        mu_a=mu_a,
        mu_b=mu_b,
        left_sign=left_sign,
        right_sign=right_sign,
        status_left=status_left,
        status_right=status_right,
    )


# --------------------------------------------------------------------------
# The folding angles
# --------------------------------------------------------------------------


def _hinge_rays(has_toe: bool) -> tuple[tuple[str, str, str, str, str], ...]:
    """The rays of every folding-angle check.

    Each entry is the hinge name and the two rays, each ray being a pair of
    pose point names.

    Parameters
    ----------
    has_toe : bool
        True when the leg carries a toe, which adds the ``P_toe_R`` check.

    Returns
    -------
    tuple of tuple[str, str, str, str, str]
        The hinge checks, in report order.
    """
    checks: list[tuple[str, str, str, str, str]] = [
        ("A", "A", "B", "A", "E"),
        ("B", "B", "A", "B", "F"),
        ("E", "E", "A", "E", "P"),
        ("F", "F", "B", "F", "P"),
        ("P", "P", "E", "P", "F"),
    ]
    if has_toe:
        checks.append(("P_toe_R", "P", "T", "P", "F"))
    return tuple(checks)


def _included_angle(first: np.ndarray, second: np.ndarray) -> float:
    """The smaller included angle between two rays.

    Parameters
    ----------
    first, second : (2,) float64
        The two rays.

    Returns
    -------
    float
        The angle in radians, in ``[0, pi]``, or NaN when a ray is empty.
    """
    if float(np.linalg.norm(first)) <= 0.0 or float(np.linalg.norm(second)) <= 0.0:
        return float("nan")
    cross = float(first[0] * second[1] - first[1] * second[0])
    dot = float(first @ second)
    return math.atan2(abs(cross), dot)


# --------------------------------------------------------------------------
# Report builders
# --------------------------------------------------------------------------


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


def _infeasible_report(
    params: ExtendedLinkParams,
    cycle: WalkingCycle,
    settings: ClearanceConfig,
    findings: tuple[ClearanceFinding, ...],
) -> ClearanceReport:
    """Build the report of a cycle that could not be verified.

    The body observations are NaN and the pair identity is unknown: a
    report that cannot be verified never presents a finite clearance.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design.
    cycle : WalkingCycle
        The evaluated cycle.
    settings : ClearanceConfig
        The evaluation configuration.
    findings : tuple of ClearanceFinding
        The kinematic findings.

    Returns
    -------
    ClearanceReport
        The report, with the status ``kinematically_infeasible``.
    """
    return ClearanceReport(
        params=params,
        cycle=cycle,
        working_mode=settings.working_mode,
        left_branch_convention=LEFT_BRANCH_CONVENTION,
        status="kinematically_infeasible",
        min_clearance_mm=float("nan"),
        closest_pair=None,
        worst_time_s=None,
        worst_sample_index=None,
        worst_phase=None,
        witness_points_mm=None,
        pair_summaries=(),
        hinge_summaries=(),
        findings=tuple(findings),
    )


# --------------------------------------------------------------------------
# The evaluation
# --------------------------------------------------------------------------


def check_physical_clearance(
    params: ExtendedLinkParams,
    cycle: WalkingCycle,
    geometry: PhysicalLegGeometry,
    config: ClearanceConfig | None = None,
) -> ClearanceReport:
    """Check the active non-pinned shape pairs and the hinge folding angles.

    The cycle is never resampled: every pose comes from ``extended_ik`` on
    the exact samples of the cycle.

    A single unreachable, ambiguous, residual-exceeding, degenerate, or
    singular sample makes the whole report ``kinematically_infeasible``.
    Nothing is skipped, and no clearance is presented as verified data
    when the geometry could not be reconstructed.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design under test.
    cycle : WalkingCycle
        The cycle, with the exact analytical samples.
    geometry : PhysicalLegGeometry
        The dimensions and the Z spans of the parts.
    config : ClearanceConfig or None
        The evaluation configuration. None resolves to
        ``ClearanceConfig()``.

    Returns
    -------
    ClearanceReport
        The verdict of the design against the geometry.
    """
    settings = ClearanceConfig() if config is None else config
    mode = settings.working_mode
    count = cycle.n_samples

    # --- the design has to be invertible at all ----------------------------
    if params.b_eff <= settings.geometry_tolerance_mm:
        return _infeasible_report(
            params,
            cycle,
            settings,
            (
                ClearanceFinding(
                    code="degenerate_toe",
                    message=(
                        "Both joints · design geometry · degenerate rigid toe: the "
                        f"effective shin length b_eff = {_number(params.b_eff)} mm is "
                        "not a usable length, so the toe tip cannot be inverted"
                    ),
                    clearance_mm=float("nan"),
                ),
            ),
        )

    mount = cycle.mount
    if mount is not None and abs(params.d - mount.distance) > _MOUNT_TOLERANCE_MM:
        return _infeasible_report(
            params,
            cycle,
            settings,
            (
                ClearanceFinding(
                    code="mount_spacing",
                    message=(
                        "Both joints · design geometry · mount spacing mismatch: the "
                        f"design spacing d = {_number(params.d)} mm does not match the "
                        f"mount spacing {_number(mount.distance)} mm"
                    ),
                    clearance_mm=float("nan"),
                ),
            ),
        )

    # --- the pose reconstruction --------------------------------------------
    pose = _reconstruct(params, cycle, settings, mode)
    invalid = np.flatnonzero(~pose.valid)
    if invalid.size:
        findings = []
        for raw in invalid:
            index = int(raw)
            moment = float(cycle.t_s[index])
            context = f"Both joints · {_phase_label(cycle, index)} · {moment:.2f} s · "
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
                    f"tolerance {_number(settings.loop_residual_tolerance_mm)} mm"
                )
            else:
                code = "singular"
                message = (
                    context
                    + f"the pose is singular (mu_A = {_number(pose.mu_a[index])}, "
                    f"mu_B = {_number(pose.mu_b[index])}, tolerance "
                    f"{_number(_SINGULARITY_TOLERANCE)}), so the differential "
                    "kinematics do not exist"
                )
            findings.append(
                ClearanceFinding(
                    code=code,
                    message=message,
                    sample_index=index,
                    time_s=moment,
                    phase_name=str(cycle.phase_name[index]),
                    clearance_mm=float("nan"),
                )
            )
        return _infeasible_report(params, cycle, settings, tuple(findings))

    # --- the canonical registry and its pairs ------------------------------
    parts = _build_parts(params, geometry)
    excluded = _excluded_pairs(params, geometry)
    pairs: list[tuple[str, str]] = []
    for first in range(len(parts)):
        for second in range(first + 1, len(parts)):
            name_a = parts[first].name
            name_b = parts[second].name
            key = (name_a, name_b) if name_a < name_b else (name_b, name_a)
            if key in excluded:
                continue
            pairs.append(key)
    pairs.sort()

    by_name = {part.name: part for part in parts}

    # --- the pair loop ------------------------------------------------------
    summaries: list[PairClearance] = []
    for name_a, name_b in pairs:
        part_a = by_name[name_a]
        part_b = by_name[name_b]
        gap = part_a.span.gap_to(part_b.span)
        if gap > settings.axial_clearance_mm:
            summaries.append(
                PairClearance(
                    pair=(name_a, name_b),
                    checked=False,
                    passed=None,
                    min_clearance_mm=float("nan"),
                    axial_gap_mm=float(gap),
                    worst_sample_index=None,
                    witness_points_mm=None,
                    skip_reason=(
                        f"the axial gap {gap:.6g} mm is greater than the axial "
                        f"clearance {settings.axial_clearance_mm:.6g} mm, so the pair "
                        "is not active"
                    ),
                )
            )
            continue

        best_metric = math.inf
        best_index = 0
        best_witness: tuple[np.ndarray, np.ndarray] | None = None
        for index in range(count):
            shape_a = _resolve(part_a, pose.points[index])
            shape_b = _resolve(part_b, pose.points[index])
            metric, core_a, core_b = _measure(shape_a, shape_b)
            if metric < best_metric:
                best_metric = metric
                best_index = index
                best_witness = _witnesses(
                    core_a, core_b, shape_a.radius_mm, shape_b.radius_mm
                )

        threshold = settings.min_clearance_mm - settings.geometry_tolerance_mm
        summaries.append(
            PairClearance(
                pair=(name_a, name_b),
                checked=True,
                passed=bool(best_metric >= threshold),
                min_clearance_mm=float(best_metric),
                axial_gap_mm=float(gap),
                worst_sample_index=int(best_index),
                witness_points_mm=best_witness,
                skip_reason=None,
            )
        )

    # --- the folding angles -------------------------------------------------
    hinge_summaries: list[HingeClearance] = []
    for name, first_start, first_end, second_start, second_end in _hinge_rays(
        float(params.toe_length_mm) > 0.0
    ):
        angles = []
        for index in range(count):
            sample = pose.points[index]
            first = sample[first_end] - sample[first_start]
            second = sample[second_end] - sample[second_start]
            angles.append(_included_angle(first, second))
        defined = [value for value in angles if math.isfinite(value)]
        if defined:
            minimum = min(defined)
            worst = angles.index(minimum)
        else:
            minimum = float("nan")
            worst = 0
        hinge_summaries.append(
            HingeClearance(
                hinge=name,
                passed=bool(
                    defined and minimum >= settings.min_hinge_angle_rad
                ),
                min_angle_rad=float(minimum),
                worst_sample_index=int(worst),
                worst_time_s=float(cycle.t_s[worst]),
                worst_phase=str(cycle.phase_name[worst]),
            )
        )

    # --- the aggregate ------------------------------------------------------
    findings: list[ClearanceFinding] = []

    checked = [summary for summary in summaries if summary.checked]
    for summary in checked:
        if summary.passed:
            continue
        index = int(summary.worst_sample_index or 0)
        clearance = float(summary.min_clearance_mm)
        gap = float(summary.axial_gap_mm)
        label = f"{summary.pair[0]}-{summary.pair[1]}"
        context = (
            f"{label} · {_phase_label(cycle, index)} · {float(cycle.t_s[index]):.2f} s · "
        )
        if clearance < 0.0 and gap <= 0.0:
            code = "body_collision"
            message = (
                context
                + f"body collision: the two parts overlap in the XY projection by "
                f"{abs(clearance):.6g} mm at zero axial gap"
            )
        elif clearance < 0.0:
            code = "axial_margin_failure"
            message = (
                context
                + f"axial-margin failure: the XY projection of the two parts overlaps "
                f"by {abs(clearance):.6g} mm while the axial gap is {gap:.6g} mm, so "
                "the 3D overlap is not proven"
            )
        else:
            code = "clearance_below_minimum"
            message = (
                context
                + f"clearance below the minimum ({clearance:.6g} mm < "
                f"{settings.min_clearance_mm:.6g} mm)"
            )
        findings.append(
            ClearanceFinding(
                code=code,
                message=message,
                pair=summary.pair,
                sample_index=index,
                time_s=float(cycle.t_s[index]),
                phase_name=str(cycle.phase_name[index]),
                clearance_mm=clearance,
                axial_gap_mm=gap,
            )
        )

    for summary in hinge_summaries:
        if summary.passed:
            continue
        index = int(summary.worst_sample_index or 0)
        angle = float(summary.min_angle_rad)
        findings.append(
            ClearanceFinding(
                code="hinge_angle",
                message=(
                    f"{summary.hinge} · {_phase_label(cycle, index)} · "
                    f"{float(cycle.t_s[index]):.2f} s · folding angle below the minimum "
                    f"({angle:.6g} rad < {settings.min_hinge_angle_rad:.6g} rad)"
                ),
                sample_index=index,
                time_s=float(cycle.t_s[index]),
                phase_name=str(cycle.phase_name[index]),
                clearance_mm=angle,
                axial_gap_mm=None,
            )
        )

    if checked:
        best = min(float(summary.min_clearance_mm) for summary in checked)
        tolerance = _TIE_TOLERANCE_MM * max(1.0, abs(best))
        tied = [
            summary
            for summary in checked
            if float(summary.min_clearance_mm) <= best + tolerance
        ]
        tied.sort(
            key=lambda summary: (
                int(summary.worst_sample_index or 0),
                summary.pair,
            )
        )
        chosen = tied[0]
        min_clearance = float(best)
        closest_pair = chosen.pair
        worst_index = int(chosen.worst_sample_index or 0)
        witnesses = chosen.witness_points_mm
    else:
        # No body pair is Z-active: the minimum is the identity element of
        # the minimum operation, and the pair identity stays unknown.
        min_clearance = math.inf
        closest_pair = None
        worst_index = None
        witnesses = None
        findings.append(
            ClearanceFinding(
                code="no_active_pairs",
                message=(
                    "Both chains · full-cycle · no active body pair: every pair is "
                    "skipped by the Z activation rule, so no body clearance was "
                    "measured"
                ),
                clearance_mm=float("nan"),
                axial_gap_mm=None,
            )
        )

    return ClearanceReport(
        params=params,
        cycle=cycle,
        working_mode=mode,
        left_branch_convention=LEFT_BRANCH_CONVENTION,
        status="completed",
        min_clearance_mm=min_clearance,
        closest_pair=closest_pair,
        worst_time_s=float(cycle.t_s[worst_index]) if worst_index is not None else None,
        worst_sample_index=worst_index,
        worst_phase=str(cycle.phase_name[worst_index]) if worst_index is not None else None,
        witness_points_mm=witnesses,
        pair_summaries=tuple(summaries),
        hinge_summaries=tuple(hinge_summaries),
        findings=tuple(findings),
    )

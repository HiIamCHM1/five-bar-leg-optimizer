"""Shared real-dimension 3D assembly meshes for rendering and STL export."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leg_studio_v2.core.io_project import MotorSelection
from leg_studio_v2.core.kinematics import forward_roots, knee_points
from leg_studio_v2.core.types import MechanismParams

from .stl_export import LinkMesh, rounded_dogbone_mesh, write_stl


@dataclass(frozen=True, slots=True, eq=False)
class AssemblyPose:
    motor_a: np.ndarray
    motor_b: np.ndarray
    knee_left: np.ndarray
    knee_right: np.ndarray
    foot: np.ndarray


def _validate_positive_dimensions(instance, *, non_negative: tuple[str, ...] = ()) -> None:
    for name in instance.__slots__:
        value = float(getattr(instance, name))
        if name in non_negative:
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        else:
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        object.__setattr__(instance, name, value)


@dataclass(frozen=True, slots=True)
class AssemblyDimensions:
    link_width_mm: float = 20.0
    link_thickness_mm: float = 4.0
    spacer_gap_mm: float = 5.0
    plate_thickness_mm: float = 3.0
    bore_diameter_mm: float = 5.0
    motor_diameter_mm: float = 42.0
    motor_length_mm: float = 60.0
    bearing_outer_diameter_mm: float = 11.0
    joint_clearance_mm: float = 0.5
    bearing_width_mm: float = 3.0
    nut_thickness_mm: float = 4.0
    pocket_a_length_mm: float = 0.0
    pocket_a_width_mm: float = 0.0
    pocket_b_length_mm: float = 0.0
    pocket_b_width_mm: float = 0.0

    def __post_init__(self) -> None:
        _validate_positive_dimensions(
            self,
            non_negative=(
                "pocket_a_length_mm",
                "pocket_a_width_mm",
                "pocket_b_length_mm",
                "pocket_b_width_mm",
            ),
        )
        if self.bore_diameter_mm >= self.link_width_mm:
            raise ValueError("the bore must be smaller than the link width")

    def z_stack(self) -> "ZStackModel":
        return ZStackModel(
            link_thickness_mm=self.link_thickness_mm,
            spacer_gap_mm=self.spacer_gap_mm,
            joint_clearance_mm=self.joint_clearance_mm,
            plate_thickness_mm=self.plate_thickness_mm,
            bearing_width_mm=self.bearing_width_mm,
            nut_thickness_mm=self.nut_thickness_mm,
        )


@dataclass(frozen=True, slots=True)
class LinkLayer:
    layer: int
    parts: tuple[str, ...]
    z_min: float
    z_max: float


@dataclass(frozen=True, slots=True)
class JointStack:
    name: str
    pin_z_min: float
    pin_z_max: float
    bearing_ranges: tuple[tuple[float, float], ...]
    spacer_ranges: tuple[tuple[float, float], ...] = ()
    washer_range: tuple[float, float] | None = None

    @property
    def pin_length_mm(self) -> float:
        return self.pin_z_max - self.pin_z_min

    @property
    def spacer_length_mm(self) -> float:
        return sum(z1 - z0 for z0, z1 in self.spacer_ranges)

    @property
    def washer_length_mm(self) -> float:
        return 0.0 if self.washer_range is None else self.washer_range[1] - self.washer_range[0]

    @property
    def spacer_z_min(self) -> float:
        ranges = self.spacer_ranges + ((self.washer_range,) if self.washer_range else ())
        return min(z0 for z0, _z1 in ranges)

    @property
    def spacer_z_max(self) -> float:
        ranges = self.spacer_ranges + ((self.washer_range,) if self.washer_range else ())
        return max(z1 for _z0, z1 in ranges)


@dataclass(frozen=True, slots=True)
class ZStackModel:
    """Single physical +Z stack shared by meshes, fasteners, BOM, and exports."""

    link_thickness_mm: float = 4.0
    spacer_gap_mm: float = 5.0
    joint_clearance_mm: float = 0.5
    plate_thickness_mm: float = 3.0
    bearing_width_mm: float = 3.0
    nut_thickness_mm: float = 4.0

    def __post_init__(self) -> None:
        _validate_positive_dimensions(self)

    @property
    def z_prox(self) -> float:
        return 0.0

    @property
    def z_dist_left(self) -> float:
        return self.z_prox + self.link_thickness_mm + self.spacer_gap_mm

    @property
    def z_dist_right(self) -> float:
        return self.z_dist_left + self.link_thickness_mm + self.joint_clearance_mm

    @property
    def z_front(self) -> float:
        return self.z_dist_right + self.link_thickness_mm + self.spacer_gap_mm

    @property
    def right_knee_extra_spacer_mm(self) -> float:
        return self.link_thickness_mm + self.joint_clearance_mm

    @property
    def bearing_height_mm(self) -> float:
        return min(self.link_thickness_mm, self.plate_thickness_mm, self.bearing_width_mm)

    @property
    def link_layers(self) -> tuple[LinkLayer, ...]:
        t = self.link_thickness_mm
        return (
            LinkLayer(1, ("a_L", "a_R"), self.z_prox, self.z_prox + t),
            LinkLayer(2, ("b_L",), self.z_dist_left, self.z_dist_left + t),
            LinkLayer(3, ("b_R",), self.z_dist_right, self.z_dist_right + t),
        )

    @property
    def joints(self) -> tuple[JointStack, ...]:
        """Return motor A/B, left/right knee, and foot hardware in scene order."""
        t = self.link_thickness_mm
        b = self.bearing_height_mm
        prox_bearing = (self.z_prox, self.z_prox + b)
        left_bearing = (self.z_dist_left, self.z_dist_left + b)
        right_bearing = (self.z_dist_right, self.z_dist_right + b)
        front_bearing = (self.z_front, self.z_front + b)
        motor_pin_top = self.z_front + self.plate_thickness_mm + self.nut_thickness_mm
        return (
            JointStack(
                "motor_a", -self.plate_thickness_mm, motor_pin_top,
                (prox_bearing, front_bearing), ((self.z_prox + t, self.z_front),),
            ),
            JointStack(
                "motor_b", -self.plate_thickness_mm, motor_pin_top,
                (prox_bearing, front_bearing), ((self.z_prox + t, self.z_front),),
            ),
            JointStack(
                "knee_left", self.z_prox, self.z_dist_left + t + self.nut_thickness_mm,
                (prox_bearing, left_bearing), ((self.z_prox + t, self.z_dist_left),),
            ),
            JointStack(
                "knee_right", self.z_prox, self.z_dist_right + t + self.nut_thickness_mm,
                (prox_bearing, right_bearing),
                (
                    (self.z_prox + t, self.z_dist_left),
                    (self.z_dist_left, self.z_dist_right),
                ),
            ),
            JointStack(
                "foot", self.z_dist_left, self.z_dist_right + t + self.nut_thickness_mm,
                (left_bearing, right_bearing), (),
                (self.z_dist_left + t, self.z_dist_right),
            ),
        )

    def joint(self, name: str) -> JointStack:
        return next(joint for joint in self.joints if joint.name == name)


@dataclass(frozen=True, slots=True, eq=False)
class AssemblyGeometry:
    components: dict[str, np.ndarray]
    points: dict[str, np.ndarray]
    stack: ZStackModel
    dimensions: AssemblyDimensions

    @property
    def z_prox(self) -> float:
        return self.stack.z_prox

    @property
    def z_dist_left(self) -> float:
        return self.stack.z_dist_left

    @property
    def z_dist_right(self) -> float:
        return self.stack.z_dist_right

    @property
    def z_dist(self) -> float:
        """Compatibility alias for overlays: the highest distal layer."""
        return self.stack.z_dist_right

    @property
    def triangles(self) -> np.ndarray:
        return np.concatenate(tuple(self.components.values()), axis=0)

    def pose(self) -> AssemblyPose:
        return AssemblyPose(
            self.points["motor_a"],
            self.points["motor_b"],
            self.points["knee_left"],
            self.points["knee_right"],
            self.points["foot"],
        )


def motor_dimensions_mm(motor: MotorSelection | None) -> tuple[float, float]:
    """Return diameter and axial length, including user-defined size strings."""
    if motor is None or motor.motor_id is None:
        return 42.0, 60.0
    numbers = [float(value) for value in re.findall(r"\d+(?:\.\d+)?", motor.size_mm or "")]
    diameter = motor.diameter_mm if motor.diameter_mm and motor.diameter_mm > 0.0 else None
    if diameter is None:
        diameter = numbers[0] if numbers else 42.0
    length = numbers[-1] if numbers else 60.0
    return float(diameter), float(length)


def dimensions_from_context(manufacturing, structural_report=None, motor=None) -> AssemblyDimensions:
    thickness = (
        structural_report.thickness_mm
        if structural_report is not None
        else (manufacturing.thickness_mm if manufacturing is not None else None) or 4.0
    )
    report_width = getattr(structural_report, "link_width_mm", None)
    report_bore = getattr(structural_report, "bore_diameter_mm", None)
    width = (
        float(report_width)
        if report_width is not None
        else (manufacturing.link_width_mm if manufacturing is not None else 20.0)
    )
    bore = (
        float(report_bore)
        if report_bore is not None
        else (manufacturing.bore_diameter_mm if manufacturing is not None else 5.0)
    )
    stack = ZStackModel(link_thickness_mm=thickness)
    bearing = max(bore + 3.0, min(width - 1.0, bore + 6.0))
    if structural_report is not None:
        stack = structural_report.bom.stack
        for item in structural_report.bom.items:
            if item.category == "bearings":
                bearing = float(item.specifications.get("outer_diameter_mm", bearing))
    pocket_a = getattr(structural_report, "pocket_a", None)
    pocket_b = getattr(structural_report, "pocket_b", None)
    diameter, length = motor_dimensions_mm(motor)
    return AssemblyDimensions(
        link_width_mm=width,
        link_thickness_mm=thickness,
        spacer_gap_mm=stack.spacer_gap_mm,
        plate_thickness_mm=stack.plate_thickness_mm,
        bore_diameter_mm=bore,
        motor_diameter_mm=diameter,
        motor_length_mm=length,
        bearing_outer_diameter_mm=bearing,
        joint_clearance_mm=stack.joint_clearance_mm,
        bearing_width_mm=stack.bearing_width_mm,
        nut_thickness_mm=stack.nut_thickness_mm,
        pocket_a_length_mm=float(pocket_a.length_mm) if pocket_a is not None else 0.0,
        pocket_a_width_mm=float(pocket_a.width_mm) if pocket_a is not None else 0.0,
        pocket_b_length_mm=float(pocket_b.length_mm) if pocket_b is not None else 0.0,
        pocket_b_width_mm=float(pocket_b.width_mm) if pocket_b is not None else 0.0,
    )


def pose_from_report(params: MechanismParams, report, index: int) -> AssemblyPose:
    if report is None or report.n_samples == 0:
        return _fallback_pose(params)
    index = int(np.clip(index, 0, report.n_samples - 1))
    q = np.asarray(report.q_wrapped[index], dtype=float)
    knees = knee_points(q.reshape(1, 2), params) if np.all(np.isfinite(q)) else (None, None)
    left = _finite_point(report.knee_left[index], None)
    right = _finite_point(report.knee_right[index], None)
    if left is None and knees[0] is not None:
        left = knees[0][0]
    if right is None and knees[1] is not None:
        right = knees[1][0]
    foot = _finite_point(report.p_target[index], None)
    if foot is None:
        foot = _finite_point(report.p[index], None)
    return _sanitize_pose(params, AssemblyPose(params.base_left, params.base_right, _nan2(left), _nan2(right), _nan2(foot)))


def pose_from_profile(params: MechanismParams, profile, index: int) -> AssemblyPose:
    index = int(np.clip(index, 0, len(profile.q_rad) - 1))
    q = np.asarray(profile.q_rad[index], dtype=float)
    left, right = knee_points(q.reshape(1, 2), params)
    foot = None
    if hasattr(profile, "foot_mm"):
        foot = _finite_point(profile.foot_mm[index], None)
    if foot is None:
        roots, signs, _degenerate = forward_roots(q.reshape(1, 2), params)
        candidates = [roots[0, root] for root in (0, 1) if signs[0, root] != 0]
        finite = [_finite_point(point, None) for point in candidates]
        finite = [point for point in finite if point is not None]
        if finite:
            foot = min(finite, key=lambda point: point[1])
    return _sanitize_pose(params, AssemblyPose(params.base_left, params.base_right, left[0], right[0], _nan2(foot)))


def capsule_xy_clearance_mm(
    first_start,
    first_end,
    second_start,
    second_end,
    first_width_mm: float,
    second_width_mm: float | None = None,
) -> float:
    """Exact outer-capsule XY clearance; negative values mean solid overlap."""
    a = np.asarray(first_start, dtype=float)
    b = np.asarray(first_end, dtype=float)
    c = np.asarray(second_start, dtype=float)
    d = np.asarray(second_end, dtype=float)
    if any(point.shape != (2,) or not np.all(np.isfinite(point)) for point in (a, b, c, d)):
        raise ValueError("capsule endpoints must be finite XY points")

    def point_segment_distance(point, start, end) -> float:
        direction = end - start
        denominator = float(np.dot(direction, direction))
        fraction = (
            float(np.dot(point - start, direction)) / denominator
            if denominator > 1e-15 else 0.0
        )
        closest = start + float(np.clip(fraction, 0.0, 1.0)) * direction
        return float(np.linalg.norm(point - closest))

    first_direction = b - a
    second_direction = d - c
    denominator = float(
        first_direction[0] * second_direction[1]
        - first_direction[1] * second_direction[0]
    )
    distance = min(
        point_segment_distance(a, c, d),
        point_segment_distance(b, c, d),
        point_segment_distance(c, a, b),
        point_segment_distance(d, a, b),
    )
    if abs(denominator) > 1e-12:
        relative = c - a
        first_fraction = float(
            (relative[0] * second_direction[1] - relative[1] * second_direction[0])
            / denominator
        )
        second_fraction = float(
            (relative[0] * first_direction[1] - relative[1] * first_direction[0])
            / denominator
        )
        if 0.0 <= first_fraction <= 1.0 and 0.0 <= second_fraction <= 1.0:
            distance = 0.0
    second_width = first_width_mm if second_width_mm is None else second_width_mm
    return distance - 0.5 * (float(first_width_mm) + float(second_width))


def same_layer_xy_clearances(
    params: MechanismParams,
    report,
    index: int,
    link_width_mm: float = 20.0,
) -> dict[str, float]:
    """Return every same-layer outer-capsule clearance at one valid report sample."""
    index = int(index)
    if not bool(report.valid[index]):
        raise ValueError("same-layer clearance requires a valid report sample")
    endpoints = {
        "a_L": (params.base_left, report.knee_left[index]),
        "a_R": (params.base_right, report.knee_right[index]),
        "b_L": (report.knee_left[index], report.p_target[index]),
        "b_R": (report.knee_right[index], report.p_target[index]),
    }
    clearances = {}
    for layer in ZStackModel().link_layers:
        for first_index, first in enumerate(layer.parts):
            for second in layer.parts[first_index + 1:]:
                clearances[f"{first}/{second}"] = capsule_xy_clearance_mm(
                    *endpoints[first], *endpoints[second], link_width_mm,
                )
    return clearances


def build_assembly_geometry(
    params: MechanismParams,
    pose: AssemblyPose | None = None,
    dimensions: AssemblyDimensions | None = None,
    segments_per_half: int = 16,
) -> AssemblyGeometry:
    """Build separate watertight parts; invalid poses still produce finite hardware."""
    from leg_studio_v2.cad_export import (
        CAD_SCOPE_FULL_ASSEMBLY,
        build_assembly_parts,
        part_spec_to_triangles,
    )

    dimensions = dimensions or AssemblyDimensions()
    pose = _sanitize_pose(params, pose or _fallback_pose(params))
    stack = dimensions.z_stack()
    a = np.asarray(pose.motor_a, dtype=float)
    b = np.asarray(pose.motor_b, dtype=float)
    e = np.asarray(pose.knee_left, dtype=float)
    f = np.asarray(pose.knee_right, dtype=float)
    p = np.asarray(pose.foot, dtype=float)

    parts = build_assembly_parts(
        params,
        pose,
        dimensions,
        scope=CAD_SCOPE_FULL_ASSEMBLY,
        include_fasteners=True,
    )
    grouped: dict[str, list[np.ndarray]] = {
        "hip_back_plate": [],
        "hip_front_plate": [],
        "motor_a": [],
        "motor_b": [],
        "a_L": [],
        "a_R": [],
        "b_L": [],
        "b_R": [],
        "joint_pins": [],
        "joint_bearings": [],
        "joint_spacers": [],
        "joint_washers": [],
    }
    for part in parts:
        grouped[part.viewer_group].append(
            part_spec_to_triangles(part, segments_per_half=segments_per_half)
        )
    components: dict[str, np.ndarray] = {
        group: (arrays[0] if len(arrays) == 1 else np.concatenate(tuple(arrays), axis=0))
        for group, arrays in grouped.items()
        if arrays
    }
    return AssemblyGeometry(
        components,
        {"motor_a": a, "motor_b": b, "knee_left": e, "knee_right": f, "foot": p},
        stack,
        dimensions,
    )


def export_assembly_preview(geometry: AssemblyGeometry, directory: str | Path, *, binary: bool = True) -> Path:
    triangles = np.asarray(geometry.triangles, dtype=float)
    if triangles.size == 0 or not np.all(np.isfinite(triangles)):
        raise ValueError("assembly preview requires finite, nonempty geometry")
    mesh = LinkMesh(triangles, 0.0, 0.0, 0.0, 1.0)
    return write_stl(mesh, Path(directory) / "assembly_preview.stl", binary=binary)


def _fallback_pose(params: MechanismParams) -> AssemblyPose:
    left = params.base_left + np.array([params.a, 0.0])
    right = params.base_right + np.array([params.a, 0.0])
    foot = (left + right) / 2.0 + np.array([0.0, -params.b])
    return AssemblyPose(params.base_left, params.base_right, left, right, foot)


def _sanitize_pose(params: MechanismParams, pose: AssemblyPose) -> AssemblyPose:
    fallback = _fallback_pose(params)
    values = []
    for value, default in zip(
        (pose.motor_a, pose.motor_b, pose.knee_left, pose.knee_right, pose.foot),
        (params.base_left, params.base_right, fallback.knee_left, fallback.knee_right, fallback.foot),
    ):
        point = _finite_point(value, None)
        values.append(default.copy() if point is None else point)
    return AssemblyPose(*values)


def _finite_point(value, default):
    if value is None:
        return default
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != 2 or not np.all(np.isfinite(array)):
        return default
    return np.array(array, dtype=float)


def _nan2(value) -> np.ndarray:
    return np.full(2, np.nan) if value is None else np.asarray(value, dtype=float)


def _dogbone(start, end, length, z, dimensions, segments) -> np.ndarray:
    mesh = rounded_dogbone_mesh(
        length,
        dimensions.link_width_mm,
        dimensions.link_thickness_mm,
        dimensions.bore_diameter_mm,
        segments_per_half=segments,
    )
    direction = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    angle = math.atan2(direction[1], direction[0]) if np.linalg.norm(direction) > 1e-12 else 0.0
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    translation = np.array([start[0], start[1], z])
    return mesh.triangles @ rotation.T + translation


def _triangle(a, b, c, desired) -> list[np.ndarray]:
    normal = np.cross(b - a, c - a)
    if np.linalg.norm(normal) < 1e-12:
        return []
    if float(np.dot(normal, desired)) < 0.0:
        b, c = c, b
    return [np.stack((a, b, c))]


def _quad(points, desired) -> list[np.ndarray]:
    a, b, c, d = points
    return _triangle(a, b, c, desired) + _triangle(a, c, d, desired)


def _box(x0, x1, y0, y1, z0, z1) -> np.ndarray:
    vertices = np.array(
        [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
         [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dtype=float
    )
    faces = (
        ((0, 3, 2, 1), (0, 0, -1)), ((4, 5, 6, 7), (0, 0, 1)),
        ((0, 1, 5, 4), (0, -1, 0)), ((3, 7, 6, 2), (0, 1, 0)),
        ((0, 4, 7, 3), (-1, 0, 0)), ((1, 2, 6, 5), (1, 0, 0)),
    )
    triangles = []
    for indices, normal in faces:
        triangles.extend(_quad(vertices[list(indices)], np.asarray(normal, dtype=float)))
    return np.asarray(triangles)


def _cylinder(center, radius, z0, z1, segments: int = 24) -> np.ndarray:
    center = np.asarray(center, dtype=float)
    angles = np.linspace(0.0, 2.0 * math.pi, segments + 1)
    bottom = np.column_stack((center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles), np.full(segments + 1, z0)))
    top = np.column_stack((center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles), np.full(segments + 1, z1)))
    bottom_center = np.array([center[0], center[1], z0])
    top_center = np.array([center[0], center[1], z1])
    triangles = []
    for index in range(segments):
        radial = np.array([math.cos((angles[index] + angles[index + 1]) / 2.0), math.sin((angles[index] + angles[index + 1]) / 2.0), 0.0])
        triangles.extend(_quad((bottom[index], bottom[index + 1], top[index + 1], top[index]), radial))
        triangles.extend(_triangle(top_center, top[index], top[index + 1], np.array([0.0, 0.0, 1.0])))
        triangles.extend(_triangle(bottom_center, bottom[index + 1], bottom[index], np.array([0.0, 0.0, -1.0])))
    return np.asarray(triangles)

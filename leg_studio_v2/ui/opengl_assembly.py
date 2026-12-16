"""Depth-tested, Qt-embedded OpenGL rendering for the five-bar assembly.

The scene builder in this module is deliberately independent of a live OpenGL
context.  ``OpenGLAssemblyBackend`` accepts item classes and a view-like object,
which makes geometry, draw ordering, and camera behavior testable with fakes.
The default factory imports pyqtgraph lazily and refuses known headless Qt
platforms, so importing this module never requires OpenGL to be available.
"""

from __future__ import annotations

import copy
import logging
import math
import os
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QMatrix4x4, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from leg_studio_v2.engineering.assembly import AssemblyGeometry, AssemblyPose
from .theme import COLORS, assembly_part_color, set_status


CAMERA_PRESETS = {
    "Isometric 3D": (22.0, -55.0),
    "Front (X-Y)": (0.0, -90.0),
    "Side Z-Stack (Y-Z)": (5.0, 0.0),
}
STATIC_COMPONENTS = frozenset(
    {"hip_back_plate", "hip_front_plate", "motor_a", "motor_b"}
)
_HEADLESS_PLATFORMS = frozenset({"offscreen", "minimal", "minimalegl"})
LOGGER = logging.getLogger(__name__)


def configure_opengl_surface_format() -> QSurfaceFormat:
    """Request explicit depth/stencil storage for every new assembly context.

    Qt otherwise leaves the depth request unspecified (``-1``), and some
    QOpenGLWidget drivers honor that as zero. Call before ``QApplication``;
    repeating it for the widget is harmless and covers tests/embedded use.
    """
    surface_format = QSurfaceFormat()
    surface_format.setDepthBufferSize(24)
    surface_format.setStencilBufferSize(8)
    surface_format.setSamples(4)
    surface_format.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
    QSurfaceFormat.setDefaultFormat(surface_format)
    return surface_format


class GLBackendUnavailable(RuntimeError):
    """A recoverable inability to create the native OpenGL backend."""


def _rgba(value: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    color = QColor(value)
    red, green, blue, _old_alpha = color.getRgbF()
    return (red, green, blue, float(alpha))


def _xyz(value: Any) -> tuple[float, float, float]:
    if all(hasattr(value, name) for name in ("x", "y", "z")):
        return (float(value.x()), float(value.y()), float(value.z()))
    return tuple(float(component) for component in value[:3])  # type: ignore[return-value]


def _center_like(value: Any, center: tuple[float, float, float]) -> Any:
    """Construct the Vector/QVector3D flavor already used by a GL view."""
    try:
        return type(value)(*center)
    except TypeError:
        return type(value)(center)


def _triangles(geometry: AssemblyGeometry) -> np.ndarray:
    arrays = [
        np.asarray(triangles, dtype=np.float32).reshape(-1, 3, 3)
        for triangles in geometry.components.values()
        if np.asarray(triangles).size
    ]
    if not arrays:
        return np.zeros((0, 3, 3), dtype=np.float32)
    return np.concatenate(arrays, axis=0)


def assembly_bounds(
    geometry: AssemblyGeometry, path_points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite bounds including the target path, in millimetres."""
    vertices = _triangles(geometry).reshape(-1, 3)
    path = np.asarray(path_points, dtype=float).reshape(-1, 2)
    if len(path):
        path_vertices = np.column_stack(
            (path, np.full(len(path), float(geometry.z_dist)))
        )
        vertices = np.vstack((vertices, path_vertices))
    finite = vertices[np.all(np.isfinite(vertices), axis=1)]
    if not len(finite):
        return np.array([-50.0, -50.0, -10.0]), np.array([50.0, 50.0, 10.0])
    low = finite.min(axis=0)
    high = finite.max(axis=0)
    # A degenerate planar scene still needs a nonzero fitting extent.
    extent = high - low
    flat = extent < 1e-6
    low[flat] -= 1.0
    high[flat] += 1.0
    return low, high


def geometry_at_pose(reference: AssemblyGeometry, pose: AssemblyPose | None) -> AssemblyGeometry:
    """Apply rigid XY motion to a previously built scene without rebuilding meshes.

    Engineering dogbones are generated in a local frame and then Z-rotated and
    translated.  Joint cylinders only translate because their axes remain Z.
    Static plates/motors intentionally share the reference arrays.
    """
    if pose is None:
        return reference
    old_points = reference.points
    new_points = {
        "motor_a": np.asarray(pose.motor_a, dtype=float).copy(),
        "motor_b": np.asarray(pose.motor_b, dtype=float).copy(),
        "knee_left": np.asarray(pose.knee_left, dtype=float).copy(),
        "knee_right": np.asarray(pose.knee_right, dtype=float).copy(),
        "foot": np.asarray(pose.foot, dtype=float).copy(),
    }

    def angle(start: np.ndarray, end: np.ndarray) -> float:
        direction = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        return math.atan2(direction[1], direction[0]) if np.linalg.norm(direction) > 1e-12 else 0.0

    def rotate_link(
        triangles: np.ndarray,
        old_start: np.ndarray,
        old_end: np.ndarray,
        new_start: np.ndarray,
        new_end: np.ndarray,
    ) -> np.ndarray:
        delta = angle(new_start, new_end) - angle(old_start, old_end)
        cosine, sine = math.cos(delta), math.sin(delta)
        rotation = np.array(((cosine, -sine), (sine, cosine)))
        result = np.array(triangles, dtype=float, copy=True)
        original_xy = np.asarray(triangles, dtype=float)[..., :2]
        result[..., :2] = (original_xy - old_start[:2]) @ rotation.T + new_start[:2]
        return result

    dynamic: dict[str, np.ndarray] = {
        "a_L": rotate_link(
            reference.components["a_L"], old_points["motor_a"], old_points["knee_left"],
            new_points["motor_a"], new_points["knee_left"],
        ),
        "a_R": rotate_link(
            reference.components["a_R"], old_points["motor_b"], old_points["knee_right"],
            new_points["motor_b"], new_points["knee_right"],
        ),
        "b_L": rotate_link(
            reference.components["b_L"], old_points["knee_left"], old_points["foot"],
            new_points["knee_left"], new_points["foot"],
        ),
        "b_R": rotate_link(
            reference.components["b_R"], old_points["knee_right"], old_points["foot"],
            new_points["knee_right"], new_points["foot"],
        ),
    }
    joint_order = ("motor_a", "motor_b", "knee_left", "knee_right", "foot")
    cylinders_per_joint = {
        "joint_pins": [1] * len(joint_order),
        "joint_bearings": [len(joint.bearing_ranges) for joint in reference.stack.joints],
        "joint_spacers": [len(joint.spacer_ranges) for joint in reference.stack.joints],
        "joint_washers": [int(joint.washer_range is not None) for joint in reference.stack.joints],
    }
    triangles_per_cylinder = 64
    for name, counts in cylinders_per_joint.items():
        source = reference.components[name]
        expected_shape = (sum(counts) * triangles_per_cylinder, 3, 3)
        if source.shape != expected_shape:
            raise ValueError(f"Unexpected {name} topology for rigid pose update: {source.shape}")
        result = np.array(source, dtype=float, copy=True)
        offset = 0
        for joint_name, count in zip(joint_order, counts):
            triangle_count = count * triangles_per_cylinder
            section = result[offset:offset + triangle_count]
            delta = new_points[joint_name] - old_points[joint_name]
            section[..., :2] += delta
            offset += triangle_count
        dynamic[name] = result

    components = {
        name: dynamic.get(name, triangles)
        for name, triangles in reference.components.items()
    }
    return AssemblyGeometry(
        components, new_points, reference.stack, reference.dimensions
    )

def fitted_camera(
    geometry: AssemblyGeometry,
    path_points: np.ndarray,
    *,
    aspect: float,
    fov: float,
    elevation: float = 22.0,
    azimuth: float = -55.0,
) -> dict[str, Any]:
    """Fit projected vertices with a 5% screen margin at the current orbit.

    A bounding sphere is needlessly conservative for this long, planar linkage,
    especially in a wide viewport. Perspective limits below use the actual
    camera basis, so reset maximizes the assembly without cropping any vertex.
    """
    low, high = assembly_bounds(geometry, path_points)
    center = (low + high) * 0.5
    vertices = _triangles(geometry).reshape(-1, 3)
    path = np.asarray(path_points, dtype=float).reshape(-1, 2)
    if len(path):
        vertices = np.vstack(
            (vertices, np.column_stack((path, np.full(len(path), float(geometry.z_dist)))))
        )
    finite = vertices[np.all(np.isfinite(vertices), axis=1)]
    if not len(finite):
        finite = np.vstack((low, high))

    elev = math.radians(float(elevation))
    azim = math.radians(float(azimuth))
    radial = np.array(
        [math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)]
    )
    forward = -radial
    reference_up = np.array([0.0, 1.0, 0.0]) if abs(radial[2]) > 0.999 else np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, reference_up)
    right /= max(1e-12, float(np.linalg.norm(right)))
    up = np.cross(right, forward)
    relative = finite - center
    toward_camera = relative @ radial
    horizontal = np.abs(relative @ right)
    vertical = np.abs(relative @ up)

    horizontal_fov = math.radians(float(np.clip(fov, 5.0, 175.0)))
    safe_aspect = max(0.05, float(aspect))
    vertical_fov = 2.0 * math.atan(math.tan(horizontal_fov * 0.5) / safe_aspect)
    tan_h = max(1e-6, math.tan(horizontal_fov * 0.5))
    tan_v = max(1e-6, math.tan(vertical_fov * 0.5))
    # A 0.90 NDC extent leaves 5% on each limiting side. The radial term
    # converts the projected requirement into a camera distance in millimetres.
    required_h = horizontal / (0.90 * tan_h) + toward_camera
    required_v = vertical / (0.90 * tan_v) + toward_camera
    radius = max(1.0, float(np.linalg.norm(high - low)) * 0.5)
    distance = max(float(np.max(required_h)), float(np.max(required_v)), radius * 0.25)
    return {
        "center": tuple(float(value) for value in center),
        "distance": float(distance),
        "fov": float(fov),
    }


def dashed_path_points(
    points: np.ndarray, z: float, *, dash_mm: float = 5.0, gap_mm: float = 3.0
) -> np.ndarray:
    """Convert a closed XY polyline into GL ``mode='lines'`` dash vertices."""
    path = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(path) < 2:
        return np.zeros((0, 3), dtype=np.float32)
    closed = np.vstack((path, path[0]))
    dashes: list[np.ndarray] = []
    pattern = max(0.1, dash_mm) + max(0.1, gap_mm)
    carry = 0.0
    for start, end in zip(closed[:-1], closed[1:]):
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length <= 1e-9:
            continue
        direction = vector / length
        position = 0.0
        while position < length - 1e-9:
            phase = carry % pattern
            in_dash = phase < dash_mm
            phase_remaining = (dash_mm - phase) if in_dash else (pattern - phase)
            step = min(phase_remaining, length - position)
            if in_dash and step > 1e-9:
                a = start + direction * position
                b = start + direction * (position + step)
                dashes.extend(
                    (
                        np.array([a[0], a[1], z], dtype=np.float32),
                        np.array([b[0], b[1], z], dtype=np.float32),
                    )
                )
            position += step
            carry += step
    if not dashes:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(dashes, dtype=np.float32).reshape(-1, 3)


def mesh_quality(triangles: np.ndarray) -> dict[str, float | int]:
    """Return display-mesh closure, winding, and degeneracy diagnostics."""
    vertices = np.ascontiguousarray(triangles, dtype=float).reshape(-1, 3, 3)
    if not len(vertices):
        return {
            "triangles": 0,
            "degenerate_triangles": 0,
            "duplicate_triangles": 0,
            "boundary_edges": 0,
            "nonmanifold_edges": 0,
            "same_direction_edges": 0,
            "signed_volume_mm3": 0.0,
        }
    doubled_areas = np.linalg.norm(
        np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]),
        axis=1,
    )
    quantized = np.round(vertices.reshape(-1, 3), decimals=7)
    _points, inverse = np.unique(quantized, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    directed_edges = np.concatenate(
        (faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]), axis=0
    )
    edges = np.sort(directed_edges, axis=1)
    unique_edges, edge_inverse, counts = np.unique(
        edges, axis=0, return_inverse=True, return_counts=True
    )
    forward = directed_edges[:, 0] == unique_edges[edge_inverse, 0]
    forward_count = np.bincount(
        edge_inverse, weights=forward.astype(float), minlength=len(unique_edges)
    )
    unique_faces = np.unique(np.sort(faces, axis=1), axis=0)
    signed_volume = float(
        np.einsum("ij,ij->i", vertices[:, 0], np.cross(vertices[:, 1], vertices[:, 2])).sum()
        / 6.0
    )
    return {
        "triangles": int(len(vertices)),
        "degenerate_triangles": int(np.count_nonzero(doubled_areas <= 1e-12)),
        "duplicate_triangles": int(len(faces) - len(unique_faces)),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "same_direction_edges": int(
            np.count_nonzero((counts == 2) & (forward_count != 1.0))
        ),
        "signed_volume_mm3": signed_volume,
    }


def _cylinder_spec(triangles: np.ndarray) -> tuple[float, float, float, float, float]:
    flat = np.asarray(triangles, dtype=float).reshape(-1, 3)
    center = flat.mean(axis=0)
    z0, z1 = float(flat[:, 2].min()), float(flat[:, 2].max())
    radius = float(np.max(np.linalg.norm(flat[:, :2] - center[:2], axis=1)))
    return float(center[0]), float(center[1]), z0, z1, radius


def _display_cylinder_spec(specification, segments: int) -> np.ndarray:
    """Re-tessellate one Z-cylinder specification for display only."""
    center_x, center_y, z0, z1, radius = specification
    center = np.array([center_x, center_y])
    angles = np.arange(segments, dtype=float) * (2.0 * math.pi / segments)
    ring = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
    bottom = np.column_stack((center + ring, np.full(segments, z0)))
    top = np.column_stack((center + ring, np.full(segments, z1)))
    bottom_center = np.array([center_x, center_y, z0])
    top_center = np.array([center_x, center_y, z1])
    result = []
    for index in range(segments):
        following = (index + 1) % segments
        # CCW outward: radial side quads and closed center-fan caps.
        result.extend(
            (
                np.stack((bottom[index], bottom[following], top[following])),
                np.stack((bottom[index], top[following], top[index])),
                np.stack((top_center, top[index], top[following])),
                np.stack((bottom_center, bottom[following], bottom[index])),
            )
        )
    return np.asarray(result, dtype=float)


def _display_cylinder(triangles: np.ndarray, segments: int) -> np.ndarray:
    return _display_cylinder_spec(_cylinder_spec(triangles), segments)


def _display_triangles(name: str, triangles: np.ndarray) -> np.ndarray:
    """Select finer closed cylinders without altering engineering/STL arrays."""
    source = np.ascontiguousarray(triangles, dtype=np.float32).reshape(-1, 3, 3)
    if name in {"motor_a", "motor_b"}:
        return np.ascontiguousarray(_display_cylinder(source, 48), dtype=np.float32)
    if name not in {"joint_pins", "joint_bearings", "joint_spacers", "joint_washers"}:
        return source
    if len(source) % 64:  # Engineering cylinders currently use 16 segments.
        raise ValueError(f"Unexpected {name} display topology: {source.shape}")
    count = len(source) // 64
    specifications = []
    for index in range(count):
        section = source[index * 64:(index + 1) * 64]
        specification = _cylinder_spec(section)
        center_x, center_y, z0, z1, radius = specification
        handled = False
        for kept_index, kept in enumerate(specifications):
            kept_x, kept_y, kept_z0, kept_z1, kept_radius = kept
            coaxial = (
                math.isclose(center_x, kept_x, abs_tol=1e-6)
                and math.isclose(center_y, kept_y, abs_tol=1e-6)
                and math.isclose(radius, kept_radius, abs_tol=1e-6)
            )
            if not coaxial:
                continue
            if kept_z0 <= z0 + 1e-6 and kept_z1 >= z1 - 1e-6:
                handled = True
                break
            if z0 <= kept_z1 + 1e-6 and kept_z0 <= z1 + 1e-6:
                # Nested/overlapping degenerate hardware and end-to-end spacer
                # stacks share internal caps. Show only the outer union; the
                # engineering/STL arrays retain every separate closed part.
                specifications[kept_index] = (
                    kept_x, kept_y, min(kept_z0, z0), max(kept_z1, z1), kept_radius,
                )
                handled = True
                break
        if not handled:
            specifications.append(specification)
    return np.ascontiguousarray(
        np.concatenate(
            tuple(_display_cylinder_spec(specification, 24) for specification in specifications),
            axis=0,
        ),
        dtype=np.float32,
    )


def _grid_coordinates(low: float, high: float) -> np.ndarray:
    span = max(1.0, high - low)
    raw = span / 9.0
    magnitude = 10.0 ** math.floor(math.log10(raw))
    normalized = raw / magnitude
    multiplier = 1.0 if normalized <= 1.0 else 2.0 if normalized <= 2.0 else 5.0
    spacing = multiplier * magnitude
    start = math.floor(low / spacing) * spacing
    stop = math.ceil(high / spacing) * spacing
    return np.arange(start, stop + spacing * 0.5, spacing, dtype=float)


def depth_draw_plan(items: list[Any], camera_position: Any = None) -> list[Any]:
    """Opaque first; translucent items last and approximately back-to-front."""
    opaque = [item for item in items if not getattr(item, "_assembly_translucent", False)]
    translucent = [item for item in items if getattr(item, "_assembly_translucent", False)]
    opaque.sort(key=lambda item: item.depthValue())
    if camera_position is not None:
        camera = np.asarray(_xyz(camera_position), dtype=float)

        def translucent_key(item: Any) -> tuple[float, float]:
            center = getattr(item, "_assembly_sort_center", None)
            if center is None:
                distance = 0.0
            else:
                distance = -float(np.sum((np.asarray(center, dtype=float) - camera) ** 2))
            return (distance, float(item.depthValue()))

        translucent.sort(key=translucent_key)
    else:
        translucent.sort(key=lambda item: item.depthValue())
    return opaque + translucent


class DepthOrderedViewMixin:
    """GLViewMixin policy with explicit depth-write phases.

    pyqtgraph's ``translucent`` preset enables depth testing and blending but
    leaves depth writes enabled.  This mixin supplies the missing state changes
    and records a lightweight trace useful to native verification scripts.
    """

    def _paint_failed(self, error: Exception) -> None:
        if not getattr(self, "context_error", None):
            self.context_error = f"OpenGL paint failed: {type(error).__name__}: {error}"
        try:
            self.contextFailed.emit(self.context_error)
        except Exception:
            # No Qt callback boundary may observe a second Python exception.
            pass

    def _draw_ordered_roots(self, items: list[Any], useItemNames: bool, gl: Any) -> None:
        if getattr(self, "context_error", None) or getattr(self, "_assembly_suspended", False):
            return
        self.depth_write_trace = [True]
        depth_write = True
        trace_first_frame = bool(getattr(self, "_assembly_trace_next_frame", False))
        startup_states = {}
        try:
            try:
                camera = self.cameraPosition()
            except Exception:
                camera = None
            ordered = depth_draw_plan(items, camera)
            self.last_draw_order = [getattr(item, "_assembly_name", repr(item)) for item in ordered]
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glDepthMask(gl.GL_TRUE)
            for item in ordered:
                if not item.visible():
                    continue
                # Change state at the actual opaque -> translucent boundary.
                # Pre-scanning the list would disable writes for every opaque
                # mesh and reduce the scene to fixed painter-order compositing.
                item_depth_write = not getattr(item, "_assembly_translucent", False)
                if item_depth_write != depth_write:
                    depth_write = item_depth_write
                    self.depth_write_trace.append(depth_write)
                # QPainter-backed items can restore arbitrary GL state. Enforce
                # the mask immediately before and after every visible item.
                gl.glDepthMask(gl.GL_TRUE if depth_write else gl.GL_FALSE)
                if useItemNames:
                    gl.glLoadName(item._id)
                    self._itemNames[item._id] = item
                default_vao = getattr(self, "default_vao", None)
                if default_vao is not None and default_vao.isCreated():
                    default_vao.bind()
                item.paint()
                gl.glEnable(gl.GL_DEPTH_TEST)
                gl.glDepthMask(gl.GL_TRUE if depth_write else gl.GL_FALSE)
                if trace_first_frame and hasattr(gl, "glIsEnabled"):
                    name = getattr(item, "_assembly_name", repr(item))
                    startup_states[name] = {
                        "preset": getattr(item, "_assembly_gl_options", None),
                        "screen_space_overlay": bool(
                            getattr(item, "_assembly_screen_space_overlay", False)
                        ),
                        "depth_test": bool(gl.glIsEnabled(gl.GL_DEPTH_TEST)),
                        "depth_write": bool(gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK)),
                    }
            if startup_states:
                self.startup_draw_states = startup_states
                self._assembly_trace_next_frame = False
                LOGGER.info("OpenGL assembly first-frame draw states: %s", startup_states)
                LOGGER.info("OpenGL assembly observed depth clear: %s", self.last_depth_clear)
        except Exception as exc:
            # Unlike pyqtgraph's per-item logger, fail the whole native view so
            # stale GL resources cannot be painted again during teardown.
            self._paint_failed(exc)
        finally:
            try:
                gl.glDepthMask(gl.GL_TRUE)
            except Exception as exc:
                self._paint_failed(exc)
            self.depth_write_trace.append(True)

    def drawItemTree(self, item=None, useItemNames=False):  # noqa: N802 (Qt API)
        if item is not None:
            return super().drawItemTree(item, useItemNames=useItemNames)
        from OpenGL import GL

        roots = [child for child in self.items if child.parentItem() is None]
        self._draw_ordered_roots(roots, useItemNames, GL)

    def projectionMatrix(self, region, viewport):  # noqa: N802 (pyqtgraph API)
        """Use millimetre-scaled clip planes instead of a 1,000,000:1 range."""
        x0, y0, width, height = viewport
        distance = max(1e-6, float(self.opts["distance"]))
        diameter = max(1.0, float(getattr(self, "_assembly_scene_diameter", 100.0)))
        radius = diameter * 0.5
        outside_scene = distance - radius
        if outside_scene > 0.0:
            near = min(1.0, max(0.02, outside_scene * 0.5))
        else:
            near = max(1e-4, distance * 0.05)
        near = min(near, distance * 0.5)
        far = distance + max(radius * 2.0, diameter * 10.0)
        self.clip_planes = (float(near), float(far))
        logged = (round(near, 5), round(far, 3))
        if getattr(self, "_logged_clip_planes", None) != logged:
            self._logged_clip_planes = logged
            LOGGER.info(
                "OpenGL assembly clip planes: near=%.5f mm far=%.3f mm distance=%.3f mm",
                near,
                far,
                distance,
            )

        radius_at_near = near * math.tan(0.5 * math.radians(float(self.opts["fov"])))
        top_at_near = radius_at_near * height / max(1, width)
        left = radius_at_near * ((region[0] - x0) * (2.0 / width) - 1)
        right = radius_at_near * ((region[0] + region[2] - x0) * (2.0 / width) - 1)
        bottom = top_at_near * ((region[1] - y0) * (2.0 / height) - 1)
        top = top_at_near * ((region[1] + region[2] - y0) * (2.0 / height) - 1)
        matrix = QMatrix4x4()
        matrix.frustum(left, right, bottom, top, near, far)
        return matrix

    def initializeGL(self) -> None:  # noqa: N802 (Qt API)
        from OpenGL import GL

        mesh_shader = getattr(self, "_assembly_mesh_shader", None)
        if mesh_shader is not None:
            mesh_shader.prog = None
        self.context_error = None
        try:
            super().initializeGL()
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDepthFunc(GL.GL_LEQUAL)
            context = QOpenGLContext.currentContext()
            if context is None:
                raise RuntimeError("Qt did not make the assembly OpenGL context current")
            surface_format = context.format()
            depth_bits = int(GL.glGetIntegerv(GL.GL_DEPTH_BITS))
            stencil_bits = int(GL.glGetIntegerv(GL.GL_STENCIL_BITS))
            self.gl_diagnostics = {
                "gl_version": GL.glGetString(GL.GL_VERSION).decode("ascii", "replace"),
                "renderer": GL.glGetString(GL.GL_RENDERER).decode("ascii", "replace"),
                "context_version": tuple(surface_format.version()),
                "profile": str(surface_format.profile()),
                "depthBufferSize": surface_format.depthBufferSize(),
                "GL_DEPTH_BITS": depth_bits,
                "stencilBufferSize": surface_format.stencilBufferSize(),
                "GL_STENCIL_BITS": stencil_bits,
                "samples": surface_format.samples(),
                "GL_SAMPLES": int(GL.glGetIntegerv(GL.GL_SAMPLES)),
                "depth_test_enabled": bool(GL.glIsEnabled(GL.GL_DEPTH_TEST)),
                "depth_write_enabled": bool(GL.glGetBooleanv(GL.GL_DEPTH_WRITEMASK)),
                "depth_clear_each_frame": False,
                "observed_depth_clears": 0,
                "depth_clear_mask": None,
            }
            LOGGER.info("OpenGL assembly context: %s", self.gl_diagnostics)
            if surface_format.depthBufferSize() < 16 or depth_bits < 16:
                raise RuntimeError(
                    f"A usable depth buffer was not created: format="
                    f"{surface_format.depthBufferSize()}, actual={depth_bits} bits"
                )
            self._assembly_trace_next_frame = True
            self.depth_clear_count = 0
        except Exception as exc:  # Qt reports context failures at this boundary.
            self.context_error = str(exc)
            self.contextFailed.emit(str(exc))
            return
        self.context_ready = True
        self.contextReady.emit()

    def paint(self, *, region, viewport, useItemNames=False):  # noqa: N802 (pyqtgraph API)
        """Pyqtgraph-compatible paint with an observed per-call depth clear."""
        from OpenGL import GL

        self.setProjection(region, viewport)
        self.setModelview()
        GL.glClearColor(*self.opts["bgcolor"])
        GL.glDepthMask(GL.GL_TRUE)  # A disabled depth mask would block the clear.
        clear_mask = GL.GL_DEPTH_BUFFER_BIT | GL.GL_COLOR_BUFFER_BIT
        GL.glClear(clear_mask)
        self.depth_clear_count = getattr(self, "depth_clear_count", 0) + 1
        self.last_depth_clear = {
            "count": self.depth_clear_count,
            "mask": int(clear_mask),
            "depth_write_during_clear": bool(GL.glGetBooleanv(GL.GL_DEPTH_WRITEMASK)),
        }
        if hasattr(self, "gl_diagnostics"):
            self.gl_diagnostics.update(
                depth_clear_each_frame=True,
                observed_depth_clears=self.depth_clear_count,
                depth_clear_mask=int(clear_mask),
                depth_write_during_clear=self.last_depth_clear["depth_write_during_clear"],
            )
        self.drawItemTree(useItemNames=useItemNames)

    def paintGL(self) -> None:  # noqa: N802 (Qt API)
        if (
            getattr(self, "context_error", None)
            or getattr(self, "_assembly_suspended", False)
        ):
            return
        try:
            super().paintGL()
        except Exception as exc:
            self._paint_failed(exc)


@dataclass(frozen=True)
class GLItemTypes:
    mesh_data: type
    mesh: type
    line: type
    scatter: type
    text: type
    mesh_shader: Any = "shaded"


class OpenGLAssemblyBackend:
    """Persistent assembly scene using face-indexed meshes and stable GL items."""

    uses_depth_buffer = True

    def __init__(self, view: Any, item_types: GLItemTypes) -> None:
        self.view = view
        self.widget = view
        self.types = item_types
        self.mesh_items: dict[str, Any] = {}
        self.mesh_data: dict[str, Any] = {}
        self.mesh_build_count = 0
        self.mesh_update_count = 0
        self.static_mesh_update_count = 0
        self._topology: dict[str, tuple[int, ...]] = {}
        self._items: list[Any] = []
        self._geometry: AssemblyGeometry | None = None
        self._path_points = np.zeros((0, 2), dtype=float)
        self.ground_item = None
        self.grid_item = None
        self.path_item = None
        self.foot_item = None
        self.axis_items: dict[str, Any] = {}
        self.axis_labels: dict[str, Any] = {}

    @property
    def update_count(self) -> int:
        return self.mesh_update_count

    def _add_item(
        self,
        item: Any,
        name: str,
        *,
        translucent: bool,
        center: Any = None,
        depth: float = 0.0,
    ) -> Any:
        item._assembly_name = name
        item._assembly_translucent = bool(translucent)
        item._assembly_depth_write = not translucent
        item._assembly_sort_center = center
        item._assembly_gl_options = "translucent" if translucent else "opaque"
        item.setGLOptions(item._assembly_gl_options)
        item.setDepthValue(depth)
        self.view.addItem(item)
        self._items.append(item)
        return item

    def _remove_item(self, item: Any) -> None:
        if item in self._items:
            self._items.remove(item)
        try:
            self.view.removeItem(item)
        except ValueError:
            pass

    def _new_mesh(
        self,
        name: str,
        triangles: np.ndarray,
        *,
        translucent: bool,
        depth: float = 0.0,
    ) -> tuple[Any, Any]:
        vertices = _display_triangles(name, triangles)
        mesh_data = self.types.mesh_data(vertexes=vertices)
        item = self.types.mesh(
            meshdata=mesh_data,
            smooth=False,
            shader=self.types.mesh_shader,
            computeNormals=True,
            drawEdges=False,
            drawFaces=True,
        )
        center = vertices.reshape(-1, 3).mean(axis=0) if vertices.size else None
        self._add_item(item, name, translucent=translucent, center=center, depth=depth)
        # Separate exact coplanar contacts by depth-buffer units, not millimetres.
        # This leaves physical geometry/export untouched and only breaks depth ties.
        polygon_offsets = {
            "hip_back_plate": (0.0, 2.0),
            "motor_a": (0.0, 1.0),
            "motor_b": (0.0, 1.0),
            "a_R": (0.0, -1.0),
            "b_R": (0.0, -1.0),
            "joint_spacers": (0.0, 1.0),
            "joint_washers": (0.0, 1.0),
            "joint_bearings": (0.0, -2.0),
            "joint_pins": (0.0, -3.0),
        }
        offset = polygon_offsets.get(name, (0.0, 0.0))
        item._assembly_polygon_offset = offset
        item._assembly_polygon_offset_enabled = name in polygon_offsets
        if hasattr(item, "updateGLOptions"):
            from OpenGL import GL

            item.updateGLOptions(
                {
                    GL.GL_POLYGON_OFFSET_FILL: name in polygon_offsets,
                    "glPolygonOffset": offset,
                }
            )
        self.mesh_build_count += 1
        return mesh_data, item

    def build_scene(self, geometry: AssemblyGeometry, path_points: np.ndarray) -> None:
        """Build items once for a genuinely new mechanism/path scene."""
        self.clear_scene()
        self._geometry = geometry
        self._path_points = np.asarray(path_points, dtype=float).reshape(-1, 2)
        for name, triangles in geometry.components.items():
            translucent = name.startswith("hip_")
            mesh_data, item = self._new_mesh(name, triangles, translucent=translucent)
            self.mesh_data[name] = mesh_data
            self.mesh_items[name] = item
            self._topology[name] = tuple(mesh_data.vertexes(indexed="faces").shape)
        self._build_environment(geometry)
        self.retheme()
        self._log_scene_diagnostics(geometry)

    def _log_scene_diagnostics(self, geometry: AssemblyGeometry) -> None:
        LOGGER.info(
            "Assembly Z-stack: proximal z=%.3f..%.3f mm; left distal z=%.3f..%.3f mm; "
            "right distal z=%.3f..%.3f mm; spacer gap=%.3f mm; clearance=%.3f mm",
            geometry.z_prox,
            geometry.z_prox + geometry.dimensions.link_thickness_mm,
            geometry.z_dist_left,
            geometry.z_dist_left + geometry.dimensions.link_thickness_mm,
            geometry.z_dist_right,
            geometry.z_dist_right + geometry.dimensions.link_thickness_mm,
            geometry.dimensions.spacer_gap_mm,
            geometry.dimensions.joint_clearance_mm,
        )
        for name, item in self.mesh_items.items():
            vertices = self.mesh_data[name].vertexes(indexed="faces")
            color = getattr(item, "color", item.opts.get("color", (0.0, 0.0, 0.0, 0.0)))
            alpha = float(color[3])
            quality = mesh_quality(vertices)
            normal_status = "per-face from winding (smooth=False)"
            if hasattr(self.mesh_data[name], "faceNormals"):
                computed = self.mesh_data[name].faceNormals()
                expected = np.cross(
                    vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
                )
                normal_status = (
                    f"per-face count={len(computed)} finite={bool(np.all(np.isfinite(computed)))} "
                    f"matchesWinding={bool(np.array_equal(computed, expected))}"
                )
            LOGGER.info(
                "Assembly mesh %s: glOptions=%s alpha=%.3f depthWrite=%s z=%.3f..%.3f mm "
                "polygonOffset=%s normals=%s quality=%s",
                name,
                item._assembly_gl_options,
                alpha,
                item._assembly_depth_write,
                float(vertices[..., 2].min()),
                float(vertices[..., 2].max()),
                (
                    item._assembly_polygon_offset
                    if item._assembly_polygon_offset_enabled
                    else None
                ),
                normal_status,
                quality,
            )

    def _build_environment(self, geometry: AssemblyGeometry) -> None:
        low, high = assembly_bounds(geometry, self._path_points)
        self.view._assembly_scene_diameter = float(np.linalg.norm(high - low))
        pad = max(12.0, float(geometry.dimensions.link_width_mm))
        x0, x1 = float(low[0] - pad), float(high[0] + pad)
        y0, y1 = float(low[1] - pad), float(high[1] + pad)
        # The physical meshes are unchanged. Only the helper plane/grid and
        # path overlay receive small visual offsets to avoid coplanar fragments.
        plane_z = float(low[2] - 0.50)
        ground = np.array(
            [
                [[x0, y0, plane_z], [x1, y0, plane_z], [x1, y1, plane_z]],
                [[x0, y0, plane_z], [x1, y1, plane_z], [x0, y1, plane_z]],
            ],
            dtype=np.float32,
        )
        _ground_data, self.ground_item = self._new_mesh(
            "path_plane", ground, translucent=True, depth=-20.0
        )

        grid_lines: list[tuple[float, float, float]] = []
        grid_z = plane_z + 0.02
        for x in _grid_coordinates(x0, x1):
            grid_lines.extend(((x, y0, grid_z), (x, y1, grid_z)))
        for y in _grid_coordinates(y0, y1):
            grid_lines.extend(((x0, y, grid_z), (x1, y, grid_z)))
        self.grid_item = self.types.line(mode="lines", width=0.7, antialias=True)
        self.grid_item.setData(pos=np.asarray(grid_lines, dtype=np.float32).reshape(-1, 3))
        self._add_item(
            self.grid_item,
            "millimetre_grid",
            translucent=True,
            center=((x0 + x1) * 0.5, (y0 + y1) * 0.5, grid_z),
            depth=-15.0,
        )

        path_z = self._path_overlay_z(geometry)
        dashes = dashed_path_points(self._path_points, path_z)
        self.path_item = self.types.line(mode="lines", width=2.0, antialias=True)
        self.path_item.setData(pos=dashes)
        self._add_item(self.path_item, "target_foot_path", translucent=False, depth=5.0)

        self.foot_item = self.types.scatter(size=9.0, pxMode=True)
        self.foot_item.setData(pos=self._foot_position(geometry))
        self._add_item(self.foot_item, "foot_marker", translucent=False, depth=10.0)

        origin = np.array([x0, y0, float(low[2])], dtype=float)
        length = max(20.0, 0.16 * float(np.max(high - low)))
        for axis, vector in zip(
            ("X", "Y", "Z"), np.eye(3, dtype=float)
        ):
            endpoint = origin + vector * length
            item = self.types.line(mode="lines", width=2.0, antialias=True)
            item.setData(pos=np.asarray((origin, endpoint), dtype=np.float32))
            self.axis_items[axis] = self._add_item(
                item, f"axis_{axis.lower()}", translucent=False, depth=15.0
            )
            label = self.types.text(text=f"{axis} (mm)")
            # Exempt 2D QPainter annotation, not a depth-tested 3D surface.
            label._assembly_screen_space_overlay = True
            label.setData(pos=endpoint)
            self.axis_labels[axis] = self._add_item(
                label,
                f"axis_{axis.lower()}_label",
                translucent=True,
                center=endpoint,
                depth=20.0,
            )

    @staticmethod
    def _path_overlay_z(geometry: AssemblyGeometry) -> float:
        return float(geometry.z_dist + geometry.dimensions.link_thickness_mm + 0.12)

    @staticmethod
    def _foot_position(geometry: AssemblyGeometry) -> np.ndarray:
        foot = np.asarray(geometry.points["foot"], dtype=float)
        return np.asarray(
            [[foot[0], foot[1], OpenGLAssemblyBackend._path_overlay_z(geometry)]],
            dtype=np.float32,
        )

    def clear_scene(self) -> None:
        for item in tuple(self._items):
            self._remove_item(item)
        self.mesh_items.clear()
        self.mesh_data.clear()
        self._topology.clear()
        self._geometry = None
        self._path_points = np.zeros((0, 2), dtype=float)
        self.ground_item = self.grid_item = self.path_item = self.foot_item = None
        self.axis_items.clear()
        self.axis_labels.clear()
        self.view.update()

    def update_scene(self, geometry: AssemblyGeometry) -> None:
        """Upload changed vertex arrays only; never touch the camera."""
        if self._geometry is None:
            self.build_scene(geometry, self._path_points)
            return
        for removed in set(self.mesh_items) - set(geometry.components):
            self._remove_item(self.mesh_items.pop(removed))
            self.mesh_data.pop(removed, None)
            self._topology.pop(removed, None)
        for name, triangles in geometry.components.items():
            vertices = _display_triangles(name, triangles)
            topology = tuple(vertices.shape)
            if name not in self.mesh_items or self._topology.get(name) != topology:
                if name in self.mesh_items:
                    self._remove_item(self.mesh_items[name])
                mesh_data, item = self._new_mesh(
                    name, triangles, translucent=name.startswith("hip_")
                )
                self.mesh_data[name] = mesh_data
                self.mesh_items[name] = item
                self._topology[name] = topology
                item.setColor(_rgba(assembly_part_color(name), 0.36 if name.startswith("hip_") else 1.0))
                continue
            mesh_data = self.mesh_data[name]
            # Compare float32 values: MeshData stores float32 even when the
            # engineering model supplies float64 coordinates.
            if np.array_equal(mesh_data.vertexes(indexed="faces"), vertices):
                continue
            mesh_data.setVertexes(vertices, indexed="faces")
            item = self.mesh_items[name]
            item.meshDataChanged()
            item._assembly_sort_center = vertices.reshape(-1, 3).mean(axis=0)
            self.mesh_update_count += 1
            if name in STATIC_COMPONENTS:
                self.static_mesh_update_count += 1
        if self.foot_item is not None:
            self.foot_item.setData(pos=self._foot_position(geometry))
        self._geometry = geometry
        self.view.update()

    def retheme(self) -> None:
        for name, item in self.mesh_items.items():
            item.setColor(
                _rgba(assembly_part_color(name), 0.36 if name.startswith("hip_") else 1.0)
            )
        if self.ground_item is not None:
            self.ground_item.setColor(_rgba(COLORS.LIGHT, 0.09))
        if self.grid_item is not None:
            self.grid_item.setData(color=_rgba(COLORS.GRID, 0.30))
        if self.path_item is not None:
            self.path_item.setData(color=_rgba(COLORS.ERROR, 1.0), mode="lines")
        if self.foot_item is not None:
            self.foot_item.setData(color=_rgba(COLORS.ERROR, 1.0))
        for axis, token in (("X", "ERROR"), ("Y", "SUCCESS"), ("Z", "BLUE")):
            if axis in self.axis_items:
                self.axis_items[axis].setData(color=_rgba(getattr(COLORS, token), 1.0))
            if axis in self.axis_labels:
                self.axis_labels[axis].setData(color=QColor(COLORS.TEXT))
        self.view.setBackgroundColor(QColor(COLORS.BASE))
        self.view.update()

    def camera_params(self) -> dict[str, Any]:
        options = self.view.opts
        center = _xyz(options["center"])
        return {
            "center": center,
            "center_x": center[0],
            "center_y": center[1],
            "center_z": center[2],
            "distance": float(options["distance"]),
            "fov": float(options["fov"]),
            "elevation": float(options["elevation"]),
            "azimuth": float(options["azimuth"]),
        }

    def set_camera_state(self, params: dict[str, Any]) -> None:
        options = self.view.opts
        center = _center_like(options["center"], tuple(params.get("center", (0.0, 0.0, 0.0))))
        self.view.setCameraPosition(
            pos=center,
            distance=float(params.get("distance", options["distance"])),
            elevation=float(params.get("elevation", options["elevation"])),
            azimuth=float(params.get("azimuth", options["azimuth"])),
        )
        options["fov"] = float(params.get("fov", options["fov"]))
        self.view.update()

    def set_camera_orbit(self, elevation: float, azimuth: float) -> None:
        self.view.setCameraPosition(elevation=float(elevation), azimuth=float(azimuth))

    def reset_view(self, geometry: AssemblyGeometry, path_points: np.ndarray) -> None:
        current = self.camera_params()
        fitted = fitted_camera(
            geometry,
            path_points,
            aspect=self.view.width() / max(1, self.view.height()),
            fov=current["fov"],
            elevation=current["elevation"],
            azimuth=current["azimuth"],
        )
        self.set_camera_state({**current, **fitted})


def create_default_backend() -> OpenGLAssemblyBackend:
    """Create the real backend lazily, or raise a recoverable availability error."""
    platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if platform in _HEADLESS_PLATFORMS:
        raise GLBackendUnavailable(
            f"OpenGL is disabled on Qt's {platform!r} platform; use a native Qt session."
        )
    try:
        import pyqtgraph.opengl as gl
        from pyqtgraph.opengl import shaders
        from PySide6.QtGui import QOpenGLContext
    except Exception as exc:  # ImportError and platform binding failures.
        raise GLBackendUnavailable(f"pyqtgraph OpenGL could not be imported: {exc}") from exc

    class DepthOrderedGLViewWidget(DepthOrderedViewMixin, gl.GLViewWidget):
        contextFailed = Signal(str)
        contextReady = Signal()

    def context_local_item(base):
        """Isolate pyqtgraph's class-global raw GL program per backend/context."""
        class ContextLocalItem(base):
            _assembly_programs = {}

            def getShaderProgram(self):
                context = QOpenGLContext.currentContext()
                if context in self._assembly_programs:
                    return self._assembly_programs[context]
                previous = base._shaderProgram
                base._shaderProgram = None
                try:
                    program = base.getShaderProgram()
                finally:
                    base._shaderProgram = previous
                self._assembly_programs[context] = program
                return program

        return ContextLocalItem

    # ShaderProgram.names['shaded'] otherwise reuses raw GL handles across
    # unrelated QOpenGLContexts. Copy both the program and its shader objects,
    # then use a camera-relative directional light with readable ambient fill.
    mesh_shader = copy.copy(shaders.getShaderProgram("shaded"))
    mesh_shader.shaders = [copy.copy(shader) for shader in mesh_shader.shaders]
    for shader in mesh_shader.shaders:
        shader.compiled = None
    mesh_shader.shaders[1].code = """
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            vec3 normal = normalize(v_normal);
            vec3 light_direction = normalize(vec3(0.35, -0.45, 1.0));
            float diffuse = max(dot(normal, light_direction), 0.0);
            vec3 rgb = v_color.rgb * (0.35 + 0.65 * diffuse);
            gl_FragColor = vec4(rgb, v_color.a);
        }
    """
    mesh_shader.prog = None
    mesh_shader.uniformData = mesh_shader.uniformData.copy()
    mesh_shader.blockData = mesh_shader.blockData.copy()
    surface_format = configure_opengl_surface_format()
    view = DepthOrderedGLViewWidget(rotationMethod="euler")
    view.setFormat(surface_format)
    view._assembly_mesh_shader = mesh_shader
    view.context_ready = False
    view.setMinimumSize(0, 0)
    view.last_draw_order = []
    view.depth_write_trace = []
    types = GLItemTypes(
        mesh_data=gl.MeshData,
        mesh=gl.GLMeshItem,
        line=context_local_item(gl.GLLinePlotItem),
        scatter=context_local_item(gl.GLScatterPlotItem),
        text=gl.GLTextItem,
        mesh_shader=mesh_shader,
    )
    return OpenGLAssemblyBackend(view, types)


class AssemblyView(QWidget):
    """Public assembly viewport with an injectable, context-free backend seam."""

    def __init__(self, backend_factory: Callable[[], OpenGLAssemblyBackend] | None = None) -> None:
        super().__init__()
        self.current_geometry: AssemblyGeometry | None = None
        self._reference_geometry: AssemblyGeometry | None = None
        self.path_points = np.zeros((0, 2), dtype=float)
        self.uses_depth_buffer = False
        self.backend_error = ""
        self._suspended = False
        self._backend: OpenGLAssemblyBackend | None = None
        self._backend_factory = backend_factory or create_default_backend
        self._camera_state: dict[str, Any] = {
            "center": (0.0, 0.0, 0.0),
            "distance": 10.0,
            "fov": 60.0,
            "elevation": 22.0,
            "azimuth": -55.0,
        }

        self.caption = QLabel(
            "Real-dimension 5-bar assembly  |  Grid: millimetres | X red | Y green | Z blue\n"
            "Left drag: orbit · Middle drag: pan · Wheel: zoom"
        )
        self.caption.setWordWrap(True)
        set_status(self.caption, "muted")
        self.scene_stack = QStackedWidget()
        self.fallback_panel = QWidget()
        fallback_layout = QVBoxLayout(self.fallback_panel)
        self.fallback_label = QLabel()
        self.fallback_label.setWordWrap(True)
        self.fallback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        set_status(self.fallback_label, "warning")
        self.retry_button = QPushButton("Retry OpenGL")
        self.retry_button.clicked.connect(self.retry_backend)
        retry_row = QHBoxLayout()
        retry_row.addStretch(1)
        retry_row.addWidget(self.retry_button)
        retry_row.addStretch(1)
        fallback_layout.addStretch(1)
        fallback_layout.addWidget(self.fallback_label)
        fallback_layout.addLayout(retry_row)
        fallback_layout.addStretch(1)
        self.scene_stack.addWidget(self.fallback_panel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.caption)
        layout.addWidget(self.scene_stack, 1)
        self._context_watchdog_timer = QTimer(self)
        self._context_watchdog_timer.setSingleShot(True)
        self._context_watchdog_timer.setInterval(2000)
        self._context_watchdog_timer.timeout.connect(self._context_watchdog)
        self._create_backend()

    @property
    def gl_widget(self) -> Any | None:
        """Native GLViewWidget for capture scripts; None while fallback is shown."""
        return self._backend.view if self._backend is not None and self.uses_depth_buffer else None

    @property
    def mesh_items(self) -> dict[str, Any]:
        return self._backend.mesh_items if self._backend is not None else {}

    @property
    def mesh_data(self) -> dict[str, Any]:
        return self._backend.mesh_data if self._backend is not None else {}

    @property
    def mesh_build_count(self) -> int:
        return self._backend.mesh_build_count if self._backend is not None else 0

    @property
    def mesh_update_count(self) -> int:
        return self._backend.mesh_update_count if self._backend is not None else 0

    @property
    def update_count(self) -> int:
        return self.mesh_update_count

    def _create_backend(self) -> None:
        self._context_watchdog_timer.stop()
        try:
            backend = self._backend_factory()
            if not isinstance(getattr(backend, "widget", None), QWidget):
                raise GLBackendUnavailable("The backend did not provide a Qt widget.")
        except Exception as exc:
            self._show_fallback(str(exc))
            return
        self._backend = backend
        self.uses_depth_buffer = bool(getattr(backend, "uses_depth_buffer", False))
        self.backend_error = ""
        backend.view._assembly_suspended = False
        backend.view.setUpdatesEnabled(True)
        self.scene_stack.addWidget(backend.widget)
        self.scene_stack.setCurrentWidget(backend.widget)
        native_view = getattr(backend, "view", None)
        failed_signal = getattr(native_view, "contextFailed", None)
        if failed_signal is not None:
            failed_signal.connect(self._context_failed)
        backend.set_camera_state(self._camera_state)
        if self.current_geometry is not None:
            backend.build_scene(self.current_geometry, self.path_points)
            backend.set_camera_state(self._camera_state)
        backend.retheme()
        if self.isVisible():
            self._arm_context_watchdog()

    def _arm_context_watchdog(self) -> None:
        native_view = getattr(self._backend, "view", None)
        if self._suspended or not self.uses_depth_buffer or getattr(native_view, "contextFailed", None) is None:
            self._context_watchdog_timer.stop()
            return
        if getattr(native_view, "context_ready", False):
            self._context_watchdog_timer.stop()
            return
        # Some Qt/platform failures return from show without ever calling
        # initializeGL, so the exception signal alone cannot catch them.
        self._context_watchdog_timer.start()

    def _context_watchdog(self) -> None:
        if self._backend is None or not self.uses_depth_buffer or not self.isVisible():
            return
        if not getattr(self._backend.view, "context_ready", False):
            self._show_fallback(
                "OpenGL context did not initialize after the viewport was shown. "
                "Check the native graphics driver, then retry."
            )

    def _suspend_native(self) -> None:
        self._suspended = True
        self.uses_depth_buffer = False
        self._context_watchdog_timer.stop()
        if self._backend is not None:
            native_view = self._backend.view
            native_view._assembly_suspended = True
            native_view.hide()
            native_view.setUpdatesEnabled(False)

    def _resume_native(self) -> None:
        self._suspended = False
        if self._backend is None or self.backend_error:
            self.uses_depth_buffer = False
            return
        native_view = self._backend.view
        if getattr(native_view, "context_error", None):
            self.uses_depth_buffer = False
            return
        native_view._assembly_suspended = False
        native_view.setUpdatesEnabled(True)
        self.uses_depth_buffer = bool(getattr(self._backend, "uses_depth_buffer", False))
        self.scene_stack.setCurrentWidget(self._backend.widget)
        native_view.show()
        if self.current_geometry is None:
            if self._backend._geometry is not None:
                self._backend.clear_scene()
        elif self._backend._geometry is not self.current_geometry:
            path_changed = not np.array_equal(self._backend._path_points, self.path_points)
            if self._backend._geometry is None or path_changed:
                # A genuinely new path updates its dashes, plane, grid, and
                # bounds once on resume. Ordinary hidden poses only upload
                # changed vertices and never rebuild the scene or camera.
                self._backend.build_scene(self.current_geometry, self.path_points)
            else:
                self._backend.update_scene(self.current_geometry)
        self._backend.retheme()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._resume_native()
        self._arm_context_watchdog()

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._suspend_native()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._suspend_native()
        super().closeEvent(event)

    def _context_failed(self, message: str) -> None:
        if self._suspended:
            return
        # Switching widgets from inside initializeGL/paintGL is unsafe; defer it.
        QTimer.singleShot(0, partial(self._show_fallback, message))

    def _show_fallback(self, message: str) -> None:
        if self._suspended:
            return
        self._context_watchdog_timer.stop()
        if self._backend is not None:
            try:
                self._camera_state = self._backend.camera_params()
            except Exception:
                pass
        self.uses_depth_buffer = False
        self.backend_error = message or "Unknown OpenGL initialization error"
        if self._backend is not None:
            self._backend.view._assembly_suspended = True
            self._backend.view.setUpdatesEnabled(False)
        self.fallback_label.setText(
            "3D OpenGL is unavailable. Simulation controls and telemetry remain active.\n\n"
            f"Reason: {self.backend_error}\n\n"
            "Use Retry OpenGL after restoring a native graphics session."
        )
        self.scene_stack.setCurrentWidget(self.fallback_panel)

    def retry_backend(self) -> None:
        if self._suspended:
            return
        old = self._backend
        self._backend = None
        if old is not None:
            self.scene_stack.removeWidget(old.widget)
            old.widget.deleteLater()
        self._create_backend()

    def clear(self) -> None:
        if self._backend is not None and self.uses_depth_buffer:
            self._camera_state = self._backend.camera_params()
            self._backend.clear_scene()
        self.current_geometry = None
        self._reference_geometry = None
        self.path_points = np.zeros((0, 2), dtype=float)

    def set_geometry(self, geometry: AssemblyGeometry, path_points: np.ndarray) -> None:
        """Build a new persistent scene; only the first scene is auto-fitted."""
        first_scene = self.current_geometry is None
        if self._backend is not None and self.uses_depth_buffer:
            # Capture any user orbit/pan/zoom before replacing a scene explicitly.
            self._camera_state = self._backend.camera_params()
        self.current_geometry = geometry
        self._reference_geometry = geometry
        self.path_points = np.asarray(path_points, dtype=float).reshape(-1, 2)
        if self._backend is not None and self.uses_depth_buffer:
            self._backend.build_scene(geometry, self.path_points)
            if first_scene:
                self._backend.reset_view(geometry, self.path_points)
            else:
                self._backend.set_camera_state(self._camera_state)
            self._camera_state = self._backend.camera_params()

    def update_pose(self, pose: AssemblyPose | None) -> AssemblyGeometry | None:
        """Fast rigid update relative to the last explicit set_geometry scene."""
        if self._reference_geometry is None:
            return None
        geometry = geometry_at_pose(self._reference_geometry, pose)
        self.update_geometry(geometry)
        return geometry

    def update_geometry(self, geometry: AssemblyGeometry) -> None:
        """Animate vertex data without any camera setter, scene clear, or limits reset."""
        if self.current_geometry is None:
            self.set_geometry(geometry, self.path_points)
            return
        self.current_geometry = geometry
        if self._backend is not None and self.uses_depth_buffer:
            self._backend.update_scene(geometry)

    def set_camera(self, preset: str) -> None:
        elevation, azimuth = CAMERA_PRESETS[preset]
        self.set_camera_orbit(elevation, azimuth)

    def set_camera_orbit(self, elevation: float, azimuth: float) -> None:
        """Set exact Euler angles without altering center, distance, or FOV."""
        self._camera_state.update(elevation=float(elevation), azimuth=float(azimuth))
        if self._backend is not None and self.uses_depth_buffer:
            self._backend.set_camera_orbit(elevation, azimuth)
            self._camera_state = self._backend.camera_params()

    def camera_params(self) -> dict[str, Any]:
        if self._backend is not None and self.uses_depth_buffer:
            self._camera_state = self._backend.camera_params()
        result = dict(self._camera_state)
        center = tuple(result.get("center", (0.0, 0.0, 0.0)))
        result.update(center_x=center[0], center_y=center[1], center_z=center[2])
        return result

    def reset_view(self, *, reset_orbit: bool = False) -> None:
        if reset_orbit:
            elevation, azimuth = CAMERA_PRESETS["Isometric 3D"]
            self._camera_state.update(elevation=float(elevation), azimuth=float(azimuth))
            if self._backend is not None and self.uses_depth_buffer:
                self._backend.set_camera_orbit(elevation, azimuth)
        if self.current_geometry is None:
            return
        if self._backend is not None and self.uses_depth_buffer:
            self._backend.reset_view(self.current_geometry, self.path_points)
            self._camera_state = self._backend.camera_params()
        else:
            current = self.camera_params()
            self._camera_state.update(
                fitted_camera(
                    self.current_geometry,
                    self.path_points,
                    aspect=self.width() / max(1, self.height()),
                    fov=current["fov"],
                    elevation=current["elevation"],
                    azimuth=current["azimuth"],
                )
            )

    def reset_camera(self) -> None:
        """Reset both orbit angles (to Isometric 3D) and zoom/pan fit."""
        self.reset_view(reset_orbit=True)

    def retheme(self) -> None:
        set_status(self.caption, "muted")
        set_status(self.fallback_label, "warning")
        if self._backend is not None and self.uses_depth_buffer:
            self._backend.retheme()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "_backend"):
            # apply_theme changes COLORS before Qt propagates this event.
            self.retheme()

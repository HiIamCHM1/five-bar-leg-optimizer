"""Unified CAD assembly geometry specification and STL / STEP (AP214) exporters.

This module provides a single shared millimeter-accurate specification
(`build_assembly_parts`) consumed by the 3D OpenGL assembly viewer, the
NumPy-only STL exporter (merged or per-part ZIP/folder), and the CadQuery
OpenCASCADE multi-part STEP exporter for SolidWorks.
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from leg_studio_v2.core.types import MechanismParams
from leg_studio_v2.engineering.stl_export import (
    LinkMesh,
    export_link_stls,
    rounded_dogbone_mesh,
    validate_mesh,
    write_stl,
)

if TYPE_CHECKING:
    from leg_studio_v2.engineering.assembly import AssemblyDimensions, AssemblyPose

CAD_SCOPE_LINKS_ONLY = "links_only"
CAD_SCOPE_FULL_ASSEMBLY = "full_assembly"
VALID_CAD_SCOPES = (CAD_SCOPE_LINKS_ONLY, CAD_SCOPE_FULL_ASSEMBLY)

CAD_FORMAT_STEP = "step"
CAD_FORMAT_STL_ZIP = "stl_zip"
CAD_FORMAT_STL_MERGED = "stl_merged"
CAD_FORMAT_STL_DIR = "stl_dir"
VALID_CAD_FORMATS = (
    CAD_FORMAT_STEP,
    CAD_FORMAT_STL_ZIP,
    CAD_FORMAT_STL_MERGED,
    CAD_FORMAT_STL_DIR,
)

# RGB (0..1) colors matching the dark-theme 3D OpenGL assembly viewer.
PART_COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "hip_back_plate": (0x64 / 255.0, 0x74 / 255.0, 0x8B / 255.0),
    "hip_front_plate": (0x94 / 255.0, 0xA3 / 255.0, 0xB8 / 255.0),
    "motor_a": (0x33 / 255.0, 0x41 / 255.0, 0x55 / 255.0),
    "motor_b": (0x47 / 255.0, 0x55 / 255.0, 0x69 / 255.0),
    "a_L": (0x60 / 255.0, 0xA5 / 255.0, 0xFA / 255.0),
    "a_R": (0xFB / 255.0, 0xBF / 255.0, 0x24 / 255.0),
    "b_L": (0x7D / 255.0, 0xD3 / 255.0, 0xFC / 255.0),
    "b_R": (0xFC / 255.0, 0xD3 / 255.0, 0x4D / 255.0),
    "joint_pins": (0x33 / 255.0, 0x41 / 255.0, 0x55 / 255.0),
    "joint_bearings": (0xA7 / 255.0, 0xF3 / 255.0, 0xD0 / 255.0),
    "joint_spacers": (0xD1 / 255.0, 0xD5 / 255.0, 0xDB / 255.0),
    "joint_washers": (0xD1 / 255.0, 0xD5 / 255.0, 0xDB / 255.0),
}


class CadQueryUnavailableError(RuntimeError):
    """Raised when STEP export is requested but CadQuery is not installed."""


@dataclass(frozen=True, slots=True)
class AssemblyPartSpec:
    """Millimeter-accurate specification for one physical component in the assembly."""

    name: str
    viewer_group: str
    category: str
    kind: str
    color_rgb: tuple[float, float, float]
    alpha: float = 1.0
    is_fastener: bool = False
    center_xy: tuple[float, float] = (0.0, 0.0)
    end_xy: tuple[float, float] | None = None
    z_min: float = 0.0
    z_max: float = 0.0
    length_mm: float = 0.0
    width_mm: float = 0.0
    bore_diameter_mm: float = 0.0
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    hole_centers_xy: tuple[tuple[float, float], ...] = ()
    outer_diameter_mm: float = 0.0
    inner_diameter_mm: float = 0.0
    segments: int = 16
    pocket_length_mm: float = 0.0
    pocket_width_mm: float = 0.0


@dataclass(frozen=True, slots=True)
class CADExportResult:
    """Summary returned by STL and STEP export functions."""

    path: Path
    format: str
    scope: str
    part_names: tuple[str, ...]
    include_fasteners: bool
    output_files: tuple[Path, ...] = ()

    @property
    def component_count(self) -> int:
        return len(self.part_names)


def is_cadquery_available() -> bool:
    """Return True if CadQuery can be imported without error."""
    try:
        import cadquery  # noqa: F401
    except Exception:
        return False
    return True


def _validate_scope(scope: str) -> str:
    if scope not in VALID_CAD_SCOPES:
        raise ValueError(f"Unsupported CAD scope {scope!r}; expected one of {VALID_CAD_SCOPES}")
    return scope


def _validate_format(fmt: str) -> str:
    if fmt not in VALID_CAD_FORMATS:
        raise ValueError(f"Unsupported CAD format {fmt!r}; expected one of {VALID_CAD_FORMATS}")
    return fmt


def build_assembly_parts(
    params: MechanismParams,
    pose: AssemblyPose | None = None,
    dimensions: AssemblyDimensions | None = None,
    *,
    scope: str = CAD_SCOPE_FULL_ASSEMBLY,
    include_fasteners: bool = True,
) -> list[AssemblyPartSpec]:
    """Build the canonical millimeter-accurate part list shared by viewer, STL, and STEP."""
    from leg_studio_v2.engineering.assembly import (
        AssemblyDimensions,
        _fallback_pose,
        _sanitize_pose,
    )

    _validate_scope(scope)
    dims = dimensions or AssemblyDimensions()
    t = dims.link_thickness_mm

    if scope == CAD_SCOPE_LINKS_ONLY:
        # Two unique printable links laid out flat on Z=0 with clean spacing.
        spacing_y = dims.link_width_mm + 10.0
        return [
            AssemblyPartSpec(
                name="link_a",
                viewer_group="a_L",
                category="link",
                kind="dogbone",
                color_rgb=PART_COLORS_RGB["a_L"],
                center_xy=(0.0, 0.0),
                end_xy=(float(params.a), 0.0),
                z_min=0.0,
                z_max=t,
                length_mm=float(params.a),
                width_mm=dims.link_width_mm,
                bore_diameter_mm=dims.bore_diameter_mm,
                pocket_length_mm=dims.pocket_a_length_mm,
                pocket_width_mm=dims.pocket_a_width_mm,
            ),
            AssemblyPartSpec(
                name="link_b",
                viewer_group="b_L",
                category="link",
                kind="dogbone",
                color_rgb=PART_COLORS_RGB["b_L"],
                center_xy=(0.0, spacing_y),
                end_xy=(float(params.b), spacing_y),
                z_min=0.0,
                z_max=t,
                length_mm=float(params.b),
                width_mm=dims.link_width_mm,
                bore_diameter_mm=dims.bore_diameter_mm,
                pocket_length_mm=dims.pocket_b_length_mm,
                pocket_width_mm=dims.pocket_b_width_mm,
            ),
        ]

    resolved_pose = _sanitize_pose(params, pose or _fallback_pose(params))
    stack = dims.z_stack()
    plate = dims.plate_thickness_mm
    a = np.asarray(resolved_pose.motor_a, dtype=float)
    b = np.asarray(resolved_pose.motor_b, dtype=float)
    e = np.asarray(resolved_pose.knee_left, dtype=float)
    f = np.asarray(resolved_pose.knee_right, dtype=float)
    p = np.asarray(resolved_pose.foot, dtype=float)

    pad = max(dims.motor_diameter_mm * 0.58, dims.link_width_mm)
    x0, x1 = float(min(a[0], b[0]) - pad), float(max(a[0], b[0]) + pad)
    y0, y1 = float(min(a[1], b[1]) - pad * 0.55), float(max(a[1], b[1]) + pad * 0.55)
    mount_holes = ((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))

    parts: list[AssemblyPartSpec] = [
        AssemblyPartSpec(
            name="motor_plate_back",
            viewer_group="hip_back_plate",
            category="plate",
            kind="plate_box",
            color_rgb=PART_COLORS_RGB["hip_back_plate"],
            alpha=0.50,
            x_min=x0,
            x_max=x1,
            y_min=y0,
            y_max=y1,
            z_min=-plate,
            z_max=0.0,
            bore_diameter_mm=dims.bore_diameter_mm,
            hole_centers_xy=mount_holes,
        ),
        AssemblyPartSpec(
            name="motor_plate_front",
            viewer_group="hip_front_plate",
            category="plate",
            kind="plate_box",
            color_rgb=PART_COLORS_RGB["hip_front_plate"],
            alpha=0.50,
            x_min=x0,
            x_max=x1,
            y_min=y0,
            y_max=y1,
            z_min=stack.z_front,
            z_max=stack.z_front + plate,
            bore_diameter_mm=dims.bore_diameter_mm,
            hole_centers_xy=mount_holes,
        ),
        AssemblyPartSpec(
            name="motor_a",
            viewer_group="motor_a",
            category="motor",
            kind="cylinder",
            color_rgb=PART_COLORS_RGB["motor_a"],
            center_xy=(float(a[0]), float(a[1])),
            z_min=-plate - dims.motor_length_mm,
            z_max=-plate,
            outer_diameter_mm=dims.motor_diameter_mm,
            segments=24,
        ),
        AssemblyPartSpec(
            name="motor_b",
            viewer_group="motor_b",
            category="motor",
            kind="cylinder",
            color_rgb=PART_COLORS_RGB["motor_b"],
            center_xy=(float(b[0]), float(b[1])),
            z_min=-plate - dims.motor_length_mm,
            z_max=-plate,
            outer_diameter_mm=dims.motor_diameter_mm,
            segments=24,
        ),
        AssemblyPartSpec(
            name="link_a_left",
            viewer_group="a_L",
            category="link",
            kind="dogbone",
            color_rgb=PART_COLORS_RGB["a_L"],
            center_xy=(float(a[0]), float(a[1])),
            end_xy=(float(e[0]), float(e[1])),
            z_min=stack.z_prox,
            z_max=stack.z_prox + t,
            length_mm=float(params.a),
            width_mm=dims.link_width_mm,
            bore_diameter_mm=dims.bore_diameter_mm,
            pocket_length_mm=dims.pocket_a_length_mm,
            pocket_width_mm=dims.pocket_a_width_mm,
        ),
        AssemblyPartSpec(
            name="link_a_right",
            viewer_group="a_R",
            category="link",
            kind="dogbone",
            color_rgb=PART_COLORS_RGB["a_R"],
            center_xy=(float(b[0]), float(b[1])),
            end_xy=(float(f[0]), float(f[1])),
            z_min=stack.z_prox,
            z_max=stack.z_prox + t,
            length_mm=float(params.a),
            width_mm=dims.link_width_mm,
            bore_diameter_mm=dims.bore_diameter_mm,
            pocket_length_mm=dims.pocket_a_length_mm,
            pocket_width_mm=dims.pocket_a_width_mm,
        ),
        AssemblyPartSpec(
            name="link_b_left",
            viewer_group="b_L",
            category="link",
            kind="dogbone",
            color_rgb=PART_COLORS_RGB["b_L"],
            center_xy=(float(e[0]), float(e[1])),
            end_xy=(float(p[0]), float(p[1])),
            z_min=stack.z_dist_left,
            z_max=stack.z_dist_left + t,
            length_mm=float(params.b),
            width_mm=dims.link_width_mm,
            bore_diameter_mm=dims.bore_diameter_mm,
            pocket_length_mm=dims.pocket_b_length_mm,
            pocket_width_mm=dims.pocket_b_width_mm,
        ),
        AssemblyPartSpec(
            name="link_b_right",
            viewer_group="b_R",
            category="link",
            kind="dogbone",
            color_rgb=PART_COLORS_RGB["b_R"],
            center_xy=(float(f[0]), float(f[1])),
            end_xy=(float(p[0]), float(p[1])),
            z_min=stack.z_dist_right,
            z_max=stack.z_dist_right + t,
            length_mm=float(params.b),
            width_mm=dims.link_width_mm,
            bore_diameter_mm=dims.bore_diameter_mm,
            pocket_length_mm=dims.pocket_b_length_mm,
            pocket_width_mm=dims.pocket_b_width_mm,
        ),
    ]

    if not include_fasteners:
        return parts

    joint_points = (a, b, e, f, p)
    pin_od = dims.bore_diameter_mm
    bearing_od = dims.bearing_outer_diameter_mm
    spacer_od = dims.bearing_outer_diameter_mm * 0.60
    # Ensure hollow spacers/washers in STEP always have a positive wall thickness.
    spacer_id = dims.bore_diameter_mm if spacer_od > dims.bore_diameter_mm + 0.1 else 0.0

    for point, joint in zip(joint_points, stack.joints):
        pt = (float(point[0]), float(point[1]))
        parts.append(
            AssemblyPartSpec(
                name=f"pin_{joint.name}",
                viewer_group="joint_pins",
                category="pin",
                kind="cylinder",
                color_rgb=PART_COLORS_RGB["joint_pins"],
                is_fastener=True,
                center_xy=pt,
                z_min=joint.pin_z_min,
                z_max=joint.pin_z_max,
                outer_diameter_mm=pin_od,
                segments=16,
            )
        )
        for idx, (z0, z1) in enumerate(joint.bearing_ranges, start=1):
            parts.append(
                AssemblyPartSpec(
                    name=f"bearing_{joint.name}_{idx}",
                    viewer_group="joint_bearings",
                    category="bearing",
                    kind="hollow_cylinder",
                    color_rgb=PART_COLORS_RGB["joint_bearings"],
                    is_fastener=True,
                    center_xy=pt,
                    z_min=z0,
                    z_max=z1,
                    outer_diameter_mm=bearing_od,
                    inner_diameter_mm=dims.bore_diameter_mm,
                    segments=16,
                )
            )
        multi_spacer = len(joint.spacer_ranges) > 1
        for idx, (z0, z1) in enumerate(joint.spacer_ranges, start=1):
            spacer_name = (
                f"spacer_{joint.name}_{idx}" if multi_spacer else f"spacer_{joint.name}"
            )
            parts.append(
                AssemblyPartSpec(
                    name=spacer_name,
                    viewer_group="joint_spacers",
                    category="spacer",
                    kind="hollow_cylinder",
                    color_rgb=PART_COLORS_RGB["joint_spacers"],
                    is_fastener=True,
                    center_xy=pt,
                    z_min=z0,
                    z_max=z1,
                    outer_diameter_mm=spacer_od,
                    inner_diameter_mm=spacer_id,
                    segments=16,
                )
            )
        if joint.washer_range is not None:
            parts.append(
                AssemblyPartSpec(
                    name=f"washer_{joint.name}",
                    viewer_group="joint_washers",
                    category="washer",
                    kind="hollow_cylinder",
                    color_rgb=PART_COLORS_RGB["joint_washers"],
                    is_fastener=True,
                    center_xy=pt,
                    z_min=joint.washer_range[0],
                    z_max=joint.washer_range[1],
                    outer_diameter_mm=spacer_od,
                    inner_diameter_mm=spacer_id,
                    segments=16,
                )
            )

    return parts


def part_spec_to_triangles(
    part: AssemblyPartSpec,
    *,
    segments_per_half: int = 16,
) -> np.ndarray:
    """Convert one AssemblyPartSpec into an (N, 3, 3) NumPy triangle array."""
    from leg_studio_v2.engineering.assembly import _box, _cylinder

    if part.kind == "plate_box":
        return _box(part.x_min, part.x_max, part.y_min, part.y_max, part.z_min, part.z_max)
    if part.kind in ("cylinder", "hollow_cylinder"):
        return _cylinder(
            part.center_xy,
            part.outer_diameter_mm / 2.0,
            part.z_min,
            part.z_max,
            segments=part.segments,
        )
    if part.kind == "dogbone":
        mesh = rounded_dogbone_mesh(
            part.length_mm,
            part.width_mm,
            part.z_max - part.z_min,
            part.bore_diameter_mm,
            segments_per_half=segments_per_half,
            pocket_length_mm=part.pocket_length_mm,
            pocket_width_mm=part.pocket_width_mm,
        )
        start = np.asarray(part.center_xy, dtype=float)
        end = (
            np.asarray(part.end_xy, dtype=float)
            if part.end_xy is not None
            else start + np.array([part.length_mm, 0.0])
        )
        direction = end - start
        angle = math.atan2(direction[1], direction[0]) if np.linalg.norm(direction) > 1e-12 else 0.0
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        translation = np.array([start[0], start[1], part.z_min])
        return mesh.triangles @ rotation.T + translation
    raise ValueError(f"Unsupported part kind: {part.kind!r}")


def _part_to_link_mesh(part: AssemblyPartSpec, *, segments_per_half: int = 32) -> LinkMesh:
    triangles = part_spec_to_triangles(part, segments_per_half=segments_per_half)
    return LinkMesh(
        triangles=np.asarray(triangles, dtype=np.float64),
        center_length_mm=part.length_mm,
        width_mm=part.width_mm,
        thickness_mm=max(0.0, part.z_max - part.z_min),
        bore_diameter_mm=part.bore_diameter_mm or 1.0,
    )


def export_stl_merged(
    params: MechanismParams,
    destination: str | Path,
    *,
    pose: AssemblyPose | None = None,
    dimensions: AssemblyDimensions | None = None,
    scope: str = CAD_SCOPE_FULL_ASSEMBLY,
    include_fasteners: bool = True,
    binary: bool = True,
    segments_per_half: int = 32,
) -> CADExportResult:
    """Export all selected parts combined into a single valid STL file."""
    parts = build_assembly_parts(
        params,
        pose,
        dimensions,
        scope=scope,
        include_fasteners=include_fasteners,
    )
    arrays = [
        part_spec_to_triangles(part, segments_per_half=segments_per_half)
        for part in parts
    ]
    combined = np.concatenate(tuple(arrays), axis=0)
    if combined.size == 0 or not np.all(np.isfinite(combined)):
        raise ValueError("merged STL export requires finite, non-empty geometry")
    mesh = LinkMesh(combined, 0.0, 0.0, 0.0, 1.0)
    target = Path(destination)
    if target.suffix.lower() != ".stl":
        target = target.with_suffix(".stl")
    written = write_stl(mesh, target, binary=binary)
    return CADExportResult(
        path=written,
        format=CAD_FORMAT_STL_MERGED,
        scope=scope,
        part_names=tuple(part.name for part in parts),
        include_fasteners=include_fasteners if scope == CAD_SCOPE_FULL_ASSEMBLY else False,
        output_files=(written,),
    )


def export_stl_separate(
    params: MechanismParams,
    destination: str | Path,
    *,
    pose: AssemblyPose | None = None,
    dimensions: AssemblyDimensions | None = None,
    scope: str = CAD_SCOPE_FULL_ASSEMBLY,
    include_fasteners: bool = True,
    binary: bool = True,
    segments_per_half: int = 32,
) -> CADExportResult:
    """Export each selected component as its own numbered .stl file (into a .zip or folder)."""
    parts = build_assembly_parts(
        params,
        pose,
        dimensions,
        scope=scope,
        include_fasteners=include_fasteners,
    )
    target = Path(destination)
    is_zip = target.suffix.lower() == ".zip"

    if is_zip:
        target.parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        entry_names: list[str] = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for index, part in enumerate(parts, start=1):
                    filename = f"{index:02d}_{part.name}.stl"
                    mesh = _part_to_link_mesh(part, segments_per_half=segments_per_half)
                    stl_file = write_stl(mesh, tmp_path / filename, binary=binary)
                    archive.write(stl_file, arcname=filename)
                    entry_names.append(filename)
        return CADExportResult(
            path=target,
            format=CAD_FORMAT_STL_ZIP,
            scope=scope,
            part_names=tuple(part.name for part in parts),
            include_fasteners=include_fasteners if scope == CAD_SCOPE_FULL_ASSEMBLY else False,
            output_files=tuple(Path(name) for name in entry_names),
        )

    target.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []
    for index, part in enumerate(parts, start=1):
        filename = f"{index:02d}_{part.name}.stl"
        mesh = _part_to_link_mesh(part, segments_per_half=segments_per_half)
        written_files.append(write_stl(mesh, target / filename, binary=binary))
    return CADExportResult(
        path=target,
        format=CAD_FORMAT_STL_DIR,
        scope=scope,
        part_names=tuple(part.name for part in parts),
        include_fasteners=include_fasteners if scope == CAD_SCOPE_FULL_ASSEMBLY else False,
        output_files=tuple(written_files),
    )


def _import_cadquery():
    try:
        import cadquery as cq
    except Exception as exc:
        raise CadQueryUnavailableError(
            "STEP export requires CadQuery (OpenCASCADE).\n"
            "Install it with:\n\n    pip install cadquery"
        ) from exc
    return cq


def _part_spec_to_cq(cq, part: AssemblyPartSpec):
    """Build an analytical OpenCASCADE B-Rep solid and its 3D assembly Location (in mm)."""
    if part.kind == "plate_box":
        dx = part.x_max - part.x_min
        dy = part.y_max - part.y_min
        dz = part.z_max - part.z_min
        cx = 0.5 * (part.x_min + part.x_max)
        cy = 0.5 * (part.y_min + part.y_max)
        solid = cq.Workplane("XY").rect(dx, dy).extrude(dz)
        if part.hole_centers_xy and part.bore_diameter_mm > 0.0:
            rel_holes = [(hx - cx, hy - cy) for hx, hy in part.hole_centers_xy]
            solid = (
                solid.faces(">Z")
                .workplane(centerOption="CenterOfBoundBox")
                .pushPoints(rel_holes)
                .hole(part.bore_diameter_mm)
            )
        loc = cq.Location(cq.Vector(cx, cy, part.z_min))
        return solid, loc

    if part.kind == "dogbone":
        start = part.center_xy
        end = part.end_xy if part.end_xy is not None else (start[0] + part.length_mm, start[1])
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        angle_deg = math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 1e-12 else 0.0
        length = part.length_mm
        width = part.width_mm
        thickness = part.z_max - part.z_min
        solid = (
            cq.Workplane("XY")
            .moveTo(0.5 * length, 0.0)
            .slot2D(length + width, width, 0.0)
            .extrude(thickness)
            .faces(">Z")
            .workplane(centerOption="ProjectedOrigin")
            .pushPoints([(0.0, 0.0), (length, 0.0)])
            .hole(part.bore_diameter_mm)
        )
        if (
            part.pocket_length_mm > 0.0
            and part.pocket_width_mm > 0.0
            and part.pocket_length_mm >= part.pocket_width_mm
        ):
            solid = (
                solid.faces(">Z")
                .workplane(centerOption="ProjectedOrigin")
                .moveTo(0.5 * length, 0.0)
                .slot2D(part.pocket_length_mm, part.pocket_width_mm, 0.0)
                .cutThruAll()
            )
        loc = cq.Location(
            cq.Vector(start[0], start[1], part.z_min),
            cq.Vector(0.0, 0.0, 1.0),
            angle_deg,
        )
        return solid, loc

    if part.kind == "cylinder":
        height = part.z_max - part.z_min
        solid = cq.Workplane("XY").circle(part.outer_diameter_mm / 2.0).extrude(height)
        loc = cq.Location(cq.Vector(part.center_xy[0], part.center_xy[1], part.z_min))
        return solid, loc

    if part.kind == "hollow_cylinder":
        height = part.z_max - part.z_min
        outer_r = part.outer_diameter_mm / 2.0
        inner_r = part.inner_diameter_mm / 2.0
        wp = cq.Workplane("XY").circle(outer_r)
        if 0.0 < inner_r < outer_r:
            wp = wp.circle(inner_r)
        solid = wp.extrude(height)
        loc = cq.Location(cq.Vector(part.center_xy[0], part.center_xy[1], part.z_min))
        return solid, loc

    raise ValueError(f"Unsupported part kind for STEP export: {part.kind!r}")


def export_step_assembly(
    params: MechanismParams,
    destination: str | Path,
    *,
    pose: AssemblyPose | None = None,
    dimensions: AssemblyDimensions | None = None,
    scope: str = CAD_SCOPE_FULL_ASSEMBLY,
    include_fasteners: bool = True,
) -> CADExportResult:
    """Export a SolidWorks-ready multi-part STEP (AP214) assembly in millimetres."""
    cq = _import_cadquery()
    parts = build_assembly_parts(
        params,
        pose,
        dimensions,
        scope=scope,
        include_fasteners=include_fasteners,
    )
    assembly_name = (
        "five_bar_leg_assembly"
        if scope == CAD_SCOPE_FULL_ASSEMBLY
        else "five_bar_leg_links"
    )
    assembly = cq.Assembly(name=assembly_name)
    for part in parts:
        solid, loc = _part_spec_to_cq(cq, part)
        r, g, b = part.color_rgb
        assembly.add(
            solid,
            name=part.name,
            loc=loc,
            color=cq.Color(r, g, b, part.alpha),
        )

    target = Path(destination)
    if target.suffix.lower() not in (".step", ".stp"):
        target = target.with_suffix(".step")
    target.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(assembly, "export"):
        assembly.export(str(target), exportType="STEP")
    else:
        assembly.save(str(target), exportType="STEP")

    return CADExportResult(
        path=target,
        format=CAD_FORMAT_STEP,
        scope=scope,
        part_names=tuple(part.name for part in parts),
        include_fasteners=include_fasteners if scope == CAD_SCOPE_FULL_ASSEMBLY else False,
        output_files=(target,),
    )


def export_cad(
    params: MechanismParams,
    destination: str | Path,
    *,
    fmt: str = CAD_FORMAT_STEP,
    scope: str = CAD_SCOPE_FULL_ASSEMBLY,
    pose: AssemblyPose | None = None,
    dimensions: AssemblyDimensions | None = None,
    include_fasteners: bool = True,
    binary: bool = True,
    segments_per_half: int = 32,
) -> CADExportResult:
    """Unified entry point for STEP, per-part STL (ZIP/folder), and merged STL exports."""
    _validate_format(fmt)
    _validate_scope(scope)
    if fmt == CAD_FORMAT_STEP:
        return export_step_assembly(
            params,
            destination,
            pose=pose,
            dimensions=dimensions,
            scope=scope,
            include_fasteners=include_fasteners,
        )
    if fmt == CAD_FORMAT_STL_MERGED:
        return export_stl_merged(
            params,
            destination,
            pose=pose,
            dimensions=dimensions,
            scope=scope,
            include_fasteners=include_fasteners,
            binary=binary,
            segments_per_half=segments_per_half,
        )
    return export_stl_separate(
        params,
        destination,
        pose=pose,
        dimensions=dimensions,
        scope=scope,
        include_fasteners=include_fasteners,
        binary=binary,
        segments_per_half=segments_per_half,
    )


__all__ = [
    "AssemblyPartSpec",
    "CADExportResult",
    "CAD_FORMAT_STEP",
    "CAD_FORMAT_STL_DIR",
    "CAD_FORMAT_STL_MERGED",
    "CAD_FORMAT_STL_ZIP",
    "CAD_SCOPE_FULL_ASSEMBLY",
    "CAD_SCOPE_LINKS_ONLY",
    "CadQueryUnavailableError",
    "PART_COLORS_RGB",
    "build_assembly_parts",
    "export_cad",
    "export_link_stls",
    "export_step_assembly",
    "export_stl_merged",
    "export_stl_separate",
    "is_cadquery_available",
    "part_spec_to_triangles",
    "rounded_dogbone_mesh",
    "validate_mesh",
    "write_stl",
]

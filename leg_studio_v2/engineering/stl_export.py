"""NumPy-only watertight dog-bone link meshes with real bore walls."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True, eq=False)
class LinkMesh:
    triangles: np.ndarray
    center_length_mm: float
    width_mm: float
    thickness_mm: float
    bore_diameter_mm: float

    @property
    def bounds_mm(self) -> tuple[np.ndarray, np.ndarray]:
        vertices = self.triangles.reshape(-1, 3)
        return np.min(vertices, axis=0), np.max(vertices, axis=0)


def rounded_dogbone_mesh(
    center_length_mm: float,
    width_mm: float = 20.0,
    thickness_mm: float = 5.0,
    bore_diameter_mm: float = 5.0,
    segments_per_half: int = 32,
    *,
    pocket_length_mm: float = 0.0,
    pocket_width_mm: float = 0.0,
) -> LinkMesh:
    """Build a capsule link from annular end caps and non-overlapping center patches (with optional obround pocket)."""
    length = float(center_length_mm)
    width = float(width_mm)
    thickness = float(thickness_mm)
    bore = float(bore_diameter_mm)
    if min(length, width, thickness, bore) <= 0.0 or bore >= width:
        raise ValueError("dimensions must be positive and the bore must be smaller than the width")
    segments = int(segments_per_half)
    if segments < 8:
        raise ValueError("use at least eight segments per half-circle")
    radius = width / 2.0
    hole = bore / 2.0
    midpoint = length / 2.0
    p_len = float(pocket_length_mm)
    p_wid = float(pocket_width_mm)
    has_pocket = (
        p_len > 0.0
        and p_wid > 0.0
        and p_wid < width - 1e-3
        and p_len >= p_wid
        and (midpoint - 0.5 * p_len) > hole + 1e-3
    )
    triangles: list[np.ndarray] = []

    def triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray, desired: np.ndarray) -> None:
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-12:
            return
        if float(np.dot(normal, desired)) < 0.0:
            b, c = c, b
        triangles.append(np.stack((a, b, c)))

    def quad(points: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], desired: np.ndarray) -> None:
        triangle(points[0], points[1], points[2], desired)
        triangle(points[0], points[2], points[3], desired)

    def top_quad(points: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
        elevated = tuple(np.array([point[0], point[1], thickness]) for point in points)
        lowered = tuple(np.array([point[0], point[1], 0.0]) for point in points)
        quad(elevated, np.array([0.0, 0.0, 1.0]))
        quad(lowered, np.array([0.0, 0.0, -1.0]))

    def wall(p0: np.ndarray, p1: np.ndarray, outward: np.ndarray) -> None:
        a = np.array([p0[0], p0[1], 0.0])
        b = np.array([p1[0], p1[1], 0.0])
        c = np.array([p1[0], p1[1], thickness])
        d = np.array([p0[0], p0[1], thickness])
        desired = np.array([outward[0], outward[1], 0.0])
        triangle(a, b, c, desired)
        triangle(a, c, d, desired)

    def annular_half(center_x: float, start: float, end: float) -> None:
        angles = np.linspace(start, end, segments + 1)
        for first, second in zip(angles[:-1], angles[1:]):
            outer0 = np.array([center_x + radius * math.cos(first), radius * math.sin(first)])
            outer1 = np.array([center_x + radius * math.cos(second), radius * math.sin(second)])
            inner0 = np.array([center_x + hole * math.cos(first), hole * math.sin(first)])
            inner1 = np.array([center_x + hole * math.cos(second), hole * math.sin(second)])
            top_quad((outer0, outer1, inner1, inner0))
            outer_mid = np.array([center_x, 0.0])
            wall(outer0, outer1, (outer0 + outer1) / 2.0 - outer_mid)
            wall(inner0, inner1, np.array([center_x, 0.0]) - (inner0 + inner1) / 2.0)

    def rectangle(x0: float, x1: float, y0: float, y1: float, outer_side: int) -> None:
        p0 = np.array([x0, y0])
        p1 = np.array([x1, y0])
        p2 = np.array([x1, y1])
        p3 = np.array([x0, y1])
        top_quad((p0, p1, p2, p3))
        if outer_side > 0:
            wall(p3, p2, np.array([0.0, 1.0]))
        else:
            wall(p0, p1, np.array([0.0, -1.0]))

    def left_center_patch() -> None:
        angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, segments + 1)
        for first, second in zip(angles[:-1], angles[1:]):
            h0 = np.array([hole * math.cos(first), hole * math.sin(first)])
            h1 = np.array([hole * math.cos(second), hole * math.sin(second)])
            v0 = np.array([midpoint, h0[1]])
            v1 = np.array([midpoint, h1[1]])
            top_quad((h0, h1, v1, v0))
            wall(h0, h1, -(h0 + h1) / 2.0)

    def right_center_patch() -> None:
        angles = np.linspace(math.pi / 2.0, 3.0 * math.pi / 2.0, segments + 1)
        for first, second in zip(angles[:-1], angles[1:]):
            h0 = np.array([length + hole * math.cos(first), hole * math.sin(first)])
            h1 = np.array([length + hole * math.cos(second), hole * math.sin(second)])
            v0 = np.array([midpoint, h0[1]])
            v1 = np.array([midpoint, h1[1]])
            top_quad((v0, h0, h1, v1))
            wall(h0, h1, np.array([length, 0.0]) - (h0 + h1) / 2.0)

    annular_half(0.0, math.pi / 2.0, 3.0 * math.pi / 2.0)
    annular_half(length, -math.pi / 2.0, math.pi / 2.0)
    if not has_pocket:
        for x0, x1 in ((0.0, midpoint), (midpoint, length)):
            rectangle(x0, x1, hole, radius, 1)
            rectangle(x0, x1, -radius, -hole, -1)
        left_center_patch()
        right_center_patch()
    else:
        r_p = 0.5 * p_wid
        s_p = max(0.0, 0.5 * (p_len - p_wid))
        x_pl = midpoint - s_p
        x_pr = midpoint + s_p
        angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, segments + 1)

        # Left bridge: bore semicircle (0,0) -> pocket left semicircle (x_pl, 0)
        for t0, t1 in zip(angles[:-1], angles[1:]):
            h0 = np.array([hole * math.cos(t0), hole * math.sin(t0)])
            h1 = np.array([hole * math.cos(t1), hole * math.sin(t1)])
            phi0 = math.pi - t0
            phi1 = math.pi - t1
            p0 = np.array([x_pl + r_p * math.cos(phi0), r_p * math.sin(phi0)])
            p1 = np.array([x_pl + r_p * math.cos(phi1), r_p * math.sin(phi1)])
            top_quad((h0, p0, p1, h1))
            wall(h0, h1, -(h0 + h1) / 2.0)
            wall(p0, p1, np.array([x_pl, 0.0]) - (p0 + p1) / 2.0)

        # Left outer strips
        top_quad((np.array([0.0, hole]), np.array([x_pl, r_p]), np.array([x_pl, radius]), np.array([0.0, radius])))
        wall(np.array([0.0, radius]), np.array([x_pl, radius]), np.array([0.0, 1.0]))
        top_quad((np.array([0.0, -radius]), np.array([x_pl, -radius]), np.array([x_pl, -r_p]), np.array([0.0, -hole])))
        wall(np.array([0.0, -radius]), np.array([x_pl, -radius]), np.array([0.0, -1.0]))

        # Middle top & bottom ribs alongside the straight pocket walls
        if x_pr > x_pl + 1e-9:
            top_quad((np.array([x_pl, r_p]), np.array([x_pr, r_p]), np.array([x_pr, radius]), np.array([x_pl, radius])))
            wall(np.array([x_pl, radius]), np.array([x_pr, radius]), np.array([0.0, 1.0]))
            wall(np.array([x_pl, r_p]), np.array([x_pr, r_p]), np.array([0.0, -1.0]))

            top_quad((np.array([x_pl, -radius]), np.array([x_pr, -radius]), np.array([x_pr, -r_p]), np.array([x_pl, -r_p])))
            wall(np.array([x_pl, -radius]), np.array([x_pr, -radius]), np.array([0.0, -1.0]))
            wall(np.array([x_pl, -r_p]), np.array([x_pr, -r_p]), np.array([0.0, 1.0]))

        # Right bridge: pocket right semicircle (x_pr, 0) -> right bore semicircle (length, 0)
        for t0, t1 in zip(angles[:-1], angles[1:]):
            p0 = np.array([x_pr + r_p * math.cos(t0), r_p * math.sin(t0)])
            p1 = np.array([x_pr + r_p * math.cos(t1), r_p * math.sin(t1)])
            phi0 = math.pi - t0
            phi1 = math.pi - t1
            h0 = np.array([length + hole * math.cos(phi0), hole * math.sin(phi0)])
            h1 = np.array([length + hole * math.cos(phi1), hole * math.sin(phi1)])
            top_quad((p0, h0, h1, p1))
            wall(p0, p1, np.array([x_pr, 0.0]) - (p0 + p1) / 2.0)
            wall(h0, h1, np.array([length, 0.0]) - (h0 + h1) / 2.0)

        # Right outer strips
        top_quad((np.array([x_pr, r_p]), np.array([length, hole]), np.array([length, radius]), np.array([x_pr, radius])))
        wall(np.array([x_pr, radius]), np.array([length, radius]), np.array([0.0, 1.0]))
        top_quad((np.array([x_pr, -radius]), np.array([length, -radius]), np.array([length, -hole]), np.array([x_pr, -r_p])))
        wall(np.array([x_pr, -radius]), np.array([length, -radius]), np.array([0.0, -1.0]))

    array = np.asarray(triangles, dtype=np.float64)
    return LinkMesh(array, length, width, thickness, bore)


def validate_mesh(mesh: LinkMesh) -> dict[str, float | int | bool]:
    """Check finite unit normals, positive volume, and two faces on every welded edge."""
    triangles = np.asarray(mesh.triangles, dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
        raise ValueError("mesh contains no triangles")
    if not np.all(np.isfinite(triangles)):
        raise ValueError("mesh contains non-finite vertices")
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("mesh contains a degenerate triangle")
    volume = float(np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6.0)
    vertices = np.round(triangles.reshape(-1, 3), decimals=7)
    edges: dict[tuple[tuple[float, ...], tuple[float, ...]], int] = {}
    for face in vertices.reshape(-1, 3, 3):
        for start, end in ((0, 1), (1, 2), (2, 0)):
            first = tuple(face[start])
            second = tuple(face[end])
            key = (first, second) if first < second else (second, first)
            edges[key] = edges.get(key, 0) + 1
    nonmanifold = sum(count != 2 for count in edges.values())
    return {
        "triangle_count": len(triangles),
        "watertight": nonmanifold == 0,
        "nonmanifold_edges": nonmanifold,
        "positive_outward_volume": volume > 0.0,
        "signed_volume_mm3": volume,
    }


def write_stl(mesh: LinkMesh, destination: str | Path, *, binary: bool = True) -> Path:
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    normals = np.cross(mesh.triangles[:, 1] - mesh.triangles[:, 0], mesh.triangles[:, 2] - mesh.triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    if binary:
        with target.open("wb") as handle:
            handle.write(b"Five-Bar Leg Studio V2 dog-bone".ljust(80, b" "))
            handle.write(struct.pack("<I", len(mesh.triangles)))
            for normal, triangle in zip(normals, mesh.triangles):
                handle.write(struct.pack("<12fH", *normal, *triangle.reshape(-1), 0))
    else:
        with target.open("w", encoding="ascii", newline="\n") as handle:
            handle.write("solid dogbone\n")
            for normal, triangle in zip(normals, mesh.triangles):
                handle.write(f"  facet normal {normal[0]:.9e} {normal[1]:.9e} {normal[2]:.9e}\n    outer loop\n")
                for vertex in triangle:
                    handle.write(f"      vertex {vertex[0]:.9e} {vertex[1]:.9e} {vertex[2]:.9e}\n")
                handle.write("    endloop\n  endfacet\n")
            handle.write("endsolid dogbone\n")
    return target


def export_link_stls(
    a_mm: float,
    b_mm: float,
    directory: str | Path,
    *,
    width_mm: float = 20.0,
    thickness_mm: float = 5.0,
    bore_diameter_mm: float = 5.0,
    binary: bool = True,
    pocket_a_mm: tuple[float, float] | None = None,
    pocket_b_mm: tuple[float, float] | None = None,
) -> dict[str, Path]:
    target = Path(directory)
    pa_l, pa_w = pocket_a_mm if pocket_a_mm is not None else (0.0, 0.0)
    pb_l, pb_w = pocket_b_mm if pocket_b_mm is not None else (0.0, 0.0)
    meshes = {
        "link_a": rounded_dogbone_mesh(
            a_mm, width_mm, thickness_mm, bore_diameter_mm,
            pocket_length_mm=pa_l, pocket_width_mm=pa_w,
        ),
        "link_b": rounded_dogbone_mesh(
            b_mm, width_mm, thickness_mm, bore_diameter_mm,
            pocket_length_mm=pb_l, pocket_width_mm=pb_w,
        ),
    }
    paths: dict[str, Path] = {}
    for name, mesh in meshes.items():
        report = validate_mesh(mesh)
        if not report["watertight"] or not report["positive_outward_volume"]:
            raise ValueError(f"{name} failed mesh validation: {report}")
        paths[name] = write_stl(mesh, target / f"{name}.stl", binary=binary)
    return paths

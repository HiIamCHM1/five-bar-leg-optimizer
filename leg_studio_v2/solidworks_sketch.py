"""Pure-Python AutoCAD R12 DXF sketch exporter with polyline simplification."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from leg_studio_v2.core.types import TaskPath

SKETCH_SCOPE_SELECTED = "selected"
SKETCH_SCOPE_CHECKED = "checked"
VALID_SKETCH_SCOPES = (SKETCH_SCOPE_SELECTED, SKETCH_SCOPE_CHECKED)

SKETCH_DETAIL_SIMPLIFIED = "simplified"
SKETCH_DETAIL_COARSE = "coarse"
SKETCH_DETAIL_EXACT = "exact"

MOTOR_PIN_RADIUS_MM = 2.5
DEFAULT_RESAMPLE_SPACING_MM = 0.8
DEFAULT_SIMPLIFY_TOLERANCE_MM = 0.25
COARSE_SIMPLIFY_TOLERANCE_MM = 0.75

# AutoCAD Color Index (ACI) constants
ACI_RED = 1
ACI_GREEN = 3
ACI_CYAN = 4
ACI_WHITE = 7


def _fmt_dxf_float(value: float) -> str:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"DXF coordinate must be finite, got {value!r}")
    if val == 0.0:
        val = 0.0
    text = f"{val:.6f}"
    return "0.000000" if text == "-0.000000" else text


def sanitize_dxf_layer_suffix(name: str) -> str:
    """Sanitize a path name for use in an AutoCAD R12 DXF layer identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(name).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_").upper()
    return cleaned[:32]


def _validate_xy_array(points_xy: Any, *, label: str = "path") -> np.ndarray:
    raw = points_xy.points if isinstance(points_xy, TaskPath) else points_xy
    if raw is None:
        raise ValueError(f"{label} points cannot be None or empty")
    try:
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a sequence of (x, y) coordinates") from exc
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{label} must have shape (N, 2)")
    if len(array) < 2:
        raise ValueError(f"{label} must contain at least 2 points")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} coordinates must be finite (no NaN or Inf)")
    return np.array(array, dtype=float, copy=True)


def _dedup_consecutive(points: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    if len(points) < 2:
        return points
    keep = [points[0]]
    for pt in points[1:]:
        if math.hypot(float(pt[0] - keep[-1][0]), float(pt[1] - keep[-1][1])) > tol:
            keep.append(pt)
    return np.asarray(keep, dtype=float)


def _point_segment_distance(points: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Euclidean distance from each point in ``points`` (M, 2) to segment ``p0 -> p1``."""
    seg = p1 - p0
    len_sq = float(np.dot(seg, seg))
    if len_sq <= 1e-24:
        return np.hypot(points[:, 0] - p0[0], points[:, 1] - p0[1])
    t = np.clip(np.dot(points - p0, seg) / len_sq, 0.0, 1.0)
    proj = p0 + t[:, None] * seg
    return np.hypot(points[:, 0] - proj[:, 0], points[:, 1] - proj[:, 1])


def _rdp_open(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker simplification for an open 2D polyline."""
    if len(points) <= 2:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        if end - start <= 1:
            continue
        dists = _point_segment_distance(points[start + 1 : end], points[start], points[end])
        rel_idx = int(np.argmax(dists))
        if float(dists[rel_idx]) > tolerance:
            split = start + 1 + rel_idx
            keep[split] = True
            stack.append((start, split))
            stack.append((split, end))
    return points[keep]


def simplify_polyline_xy(
    points_xy: TaskPath | np.ndarray | Sequence[Sequence[float]],
    tolerance_mm: float = DEFAULT_SIMPLIFY_TOLERANCE_MM,
    *,
    closed: bool = True,
) -> np.ndarray:
    """Simplify a 2D polyline using curvature-preserving Ramer-Douglas-Peucker."""
    tol = float(tolerance_mm)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("tolerance_mm must be finite and non-negative")

    points = _validate_xy_array(points_xy, label="path")
    if closed and len(points) > 1 and np.allclose(points[0], points[-1], rtol=0.0, atol=1e-9):
        points = points[:-1]
    points = _dedup_consecutive(points)
    if len(points) < 2:
        raise ValueError("path must contain at least 2 distinct points")

    if not closed:
        return _rdp_open(points, tol)

    if len(points) <= 3:
        return points

    # Pick seam-independent anchor vertices so closed-loop simplification does not
    # depend on where index 0 happens to lie along a straight stance segment.
    centroid = np.mean(points, axis=0)
    idx_a = int(np.argmax(np.hypot(points[:, 0] - centroid[0], points[:, 1] - centroid[1])))
    idx_b = int(
        np.argmax(np.hypot(points[:, 0] - points[idx_a, 0], points[:, 1] - points[idx_a, 1]))
    )
    if idx_b == idx_a:
        idx_b = (idx_a + len(points) // 2) % len(points)

    ordered = np.roll(points, -idx_a, axis=0)
    k = (idx_b - idx_a) % len(points)

    chain1 = _rdp_open(ordered[: k + 1], tol)
    chain2 = _rdp_open(np.vstack((ordered[k:], ordered[0:1])), tol)
    merged = np.vstack((chain1[:-1], chain2[:-1]))

    anchor2_idx = len(chain1) - 1
    if len(merged) > 3 and 0 < anchor2_idx < len(merged):
        prev_pt = merged[anchor2_idx - 1]
        next_pt = merged[(anchor2_idx + 1) % len(merged)]
        dist2 = float(_point_segment_distance(merged[anchor2_idx : anchor2_idx + 1], prev_pt, next_pt)[0])
        if dist2 <= tol:
            merged = np.delete(merged, anchor2_idx, axis=0)

    if len(merged) > 3:
        prev_pt = merged[-1]
        next_pt = merged[1]
        dist0 = float(_point_segment_distance(merged[0:1], prev_pt, next_pt)[0])
        if dist0 <= tol:
            merged = np.delete(merged, 0, axis=0)

    return merged


def resample_polyline_xy(
    points_xy: TaskPath | np.ndarray | Sequence[Sequence[float]],
    spacing_mm: float = DEFAULT_RESAMPLE_SPACING_MM,
    *,
    closed: bool = True,
) -> np.ndarray:
    """Uniformly resample a 2D polyline along arc length at <= spacing_mm."""
    spacing = float(spacing_mm)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing_mm must be finite and positive")

    points = _validate_xy_array(points_xy, label="path")
    if closed and len(points) > 1 and np.allclose(points[0], points[-1], rtol=0.0, atol=1e-9):
        points = points[:-1]
    points = _dedup_consecutive(points)
    if len(points) < 2:
        raise ValueError("path must contain at least 2 distinct points")

    if closed:
        segments = np.roll(points, -1, axis=0) - points
    else:
        segments = points[1:] - points[:-1]

    lengths = np.hypot(segments[:, 0], segments[:, 1])
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    if not math.isfinite(total) or total <= 1e-12:
        raise ValueError("path has zero arc length")

    if closed:
        count = max(3, int(math.ceil(total / spacing)))
        positions = np.linspace(0.0, total, count, endpoint=False)
    else:
        count = max(2, int(math.ceil(total / spacing)) + 1)
        positions = np.linspace(0.0, total, count, endpoint=True)

    indices = np.searchsorted(cumulative[1:], positions, side="right")
    indices = np.clip(indices, 0, len(segments) - 1)
    seg_lengths = lengths[indices]
    fractions = np.where(seg_lengths > 1e-12, (positions - cumulative[indices]) / seg_lengths, 0.0)
    return points[indices] + fractions[:, None] * segments[indices]


def _normalize_paths(paths: Any) -> list[tuple[str, np.ndarray]]:
    if paths is None:
        raise ValueError("paths cannot be empty")
    if isinstance(paths, TaskPath):
        return [(paths.name or "Path", _validate_xy_array(paths.points, label="path"))]
    if isinstance(paths, Mapping):
        if not paths:
            raise ValueError("paths mapping cannot be empty")
        return [
            (str(name), _validate_xy_array(pts, label=f"path {name!r}"))
            for name, pts in paths.items()
        ]

    if isinstance(paths, np.ndarray):
        if paths.ndim == 2:
            return [("Path", _validate_xy_array(paths, label="path"))]
        if paths.ndim == 3:
            if len(paths) == 0:
                raise ValueError("paths cannot be empty")
            return [
                (f"Path {idx + 1}", _validate_xy_array(arr, label=f"path[{idx}]"))
                for idx, arr in enumerate(paths)
            ]
        raise ValueError("paths array must have shape (N, 2) or (M, N, 2)")

    if not isinstance(paths, Iterable) or isinstance(paths, (str, bytes)):
        raise ValueError("paths must be a TaskPath, coordinate array, or sequence of paths")

    items = list(paths)
    if not items:
        raise ValueError("paths cannot be empty")

    # Detect a single path passed as a sequence of (x, y) pairs: [(x0, y0), (x1, y1), ...]
    first = items[0]
    if (
        not isinstance(first, TaskPath)
        and isinstance(first, (Sequence, np.ndarray))
        and not isinstance(first, (str, bytes))
    ):
        try:
            first_arr = np.asarray(first, dtype=float)
            if first_arr.ndim == 1 and first_arr.size == 2:
                return [("Path", _validate_xy_array(items, label="path"))]
        except (TypeError, ValueError):
            pass

    normalized: list[tuple[str, np.ndarray]] = []
    for idx, entry in enumerate(items):
        if isinstance(entry, TaskPath):
            normalized.append(
                (entry.name or f"Path {idx + 1}", _validate_xy_array(entry.points, label=f"path[{idx}]"))
            )
        elif (
            isinstance(entry, tuple)
            and len(entry) == 2
            and isinstance(entry[0], str)
        ):
            normalized.append((entry[0], _validate_xy_array(entry[1], label=f"path {entry[0]!r}")))
        else:
            normalized.append((f"Path {idx + 1}", _validate_xy_array(entry, label=f"path[{idx}]")))
    return normalized


def _validate_point_2d(point: Sequence[float] | np.ndarray, name: str) -> tuple[float, float]:
    try:
        arr = np.asarray(point, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two finite coordinates") from exc
    if arr.size != 2 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain two finite coordinates")
    return float(arr[0]), float(arr[1])


def _validate_optional_positive(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return val


def _assign_path_layers(named_paths: list[tuple[str, np.ndarray]]) -> list[tuple[str, str, np.ndarray]]:
    if len(named_paths) == 1:
        name, pts = named_paths[0]
        return [("TARGET_PATH", name, pts)]

    used: set[str] = set()
    assigned: list[tuple[str, str, np.ndarray]] = []
    for idx, (name, pts) in enumerate(named_paths, start=1):
        suffix = sanitize_dxf_layer_suffix(name) or f"PATH_{idx}"
        base = f"TARGET_PATH_{suffix}"
        layer = base
        counter = 2
        while layer in used:
            layer = f"{base}_{counter}"
            counter += 1
        used.add(layer)
        assigned.append((layer, name, pts))
    return assigned


def _dxf_polyline(lines: list[str], layer: str, points: np.ndarray, *, closed: bool) -> None:
    lines.extend(
        (
            "0",
            "POLYLINE",
            "8",
            layer,
            "66",
            "1",
            "10",
            "0.000000",
            "20",
            "0.000000",
            "30",
            "0.000000",
            "70",
            "1" if closed else "0",
        )
    )
    for x, y in points:
        lines.extend(
            (
                "0",
                "VERTEX",
                "8",
                layer,
                "10",
                _fmt_dxf_float(x),
                "20",
                _fmt_dxf_float(y),
                "30",
                "0.000000",
            )
        )
    lines.extend(("0", "SEQEND", "8", layer))


def _dxf_line(lines: list[str], layer: str, p0: tuple[float, float], p1: tuple[float, float]) -> None:
    lines.extend(
        (
            "0",
            "LINE",
            "8",
            layer,
            "10",
            _fmt_dxf_float(p0[0]),
            "20",
            _fmt_dxf_float(p0[1]),
            "30",
            "0.000000",
            "11",
            _fmt_dxf_float(p1[0]),
            "21",
            _fmt_dxf_float(p1[1]),
            "31",
            "0.000000",
        )
    )


def _dxf_circle(lines: list[str], layer: str, center: tuple[float, float], radius: float) -> None:
    lines.extend(
        (
            "0",
            "CIRCLE",
            "8",
            layer,
            "10",
            _fmt_dxf_float(center[0]),
            "20",
            _fmt_dxf_float(center[1]),
            "30",
            "0.000000",
            "40",
            _fmt_dxf_float(radius),
        )
    )


def export_path_dxf(
    filepath: str | Path,
    paths: TaskPath | Sequence[TaskPath] | Mapping[str, Any] | np.ndarray | Sequence[Any],
    *,
    motor_a: Sequence[float] | np.ndarray | None = None,
    motor_b: Sequence[float] | np.ndarray | None = None,
    box_width: float | None = None,
    box_height: float | None = None,
    box_margin: float | None = None,
    include_references: bool = True,
    closed: bool = True,
    resample_spacing_mm: float | None = None,
    simplify_tolerance_mm: float | None = None,
) -> Path:
    """Export one or more 2D paths as an AutoCAD R12 (AC1009) ASCII DXF in millimetres."""
    named_paths = _normalize_paths(paths)
    spacing = _validate_optional_positive(resample_spacing_mm, "resample_spacing_mm")

    simplify_tol: float | None = None
    if simplify_tolerance_mm is not None:
        simplify_tol = float(simplify_tolerance_mm)
        if not math.isfinite(simplify_tol) or simplify_tol < 0.0:
            raise ValueError("simplify_tolerance_mm must be finite and non-negative")

    prepared_paths: list[tuple[str, np.ndarray]] = []
    for name, pts in named_paths:
        clean = np.array(pts, dtype=float, copy=True)
        if spacing is not None:
            clean = resample_polyline_xy(clean, spacing, closed=closed)
        if simplify_tol is not None:
            clean = simplify_polyline_xy(clean, simplify_tol, closed=closed)
        else:
            if closed and len(clean) > 2 and np.allclose(clean[0], clean[-1], rtol=0.0, atol=1e-9):
                clean = clean[:-1]
            if len(clean) < 2:
                raise ValueError(f"path {name!r} must contain at least 2 distinct points")
        prepared_paths.append((name, clean))

    ma = _validate_point_2d(motor_a, "motor_a") if motor_a is not None else None
    mb = _validate_point_2d(motor_b, "motor_b") if motor_b is not None else None
    w = _validate_optional_positive(box_width, "box_width")
    h = _validate_optional_positive(box_height, "box_height")

    margin: float | None = None
    if box_margin is not None:
        margin = float(box_margin)
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError("box_margin must be finite and non-negative")
        if w is not None and 2.0 * margin >= w:
            raise ValueError("box_margin must be less than half of box_width")
        if h is not None and margin >= h:
            raise ValueError("box_margin must be smaller than box_height")

    layered_paths = _assign_path_layers(prepared_paths)
    layers: list[tuple[str, int]] = [(layer, ACI_CYAN) for layer, _name, _pts in layered_paths]

    extent_xs: list[float] = []
    extent_ys: list[float] = []
    for _layer, _name, pts in layered_paths:
        extent_xs.extend(float(v) for v in pts[:, 0])
        extent_ys.extend(float(v) for v in pts[:, 1])

    path_min_x = min(extent_xs)
    path_max_x = max(extent_xs)

    entity_lines: list[str] = []
    for layer, _name, pts in layered_paths:
        _dxf_polyline(entity_lines, layer, pts, closed=closed)

    if include_references:
        layers.append(("GROUND_Y0", ACI_GREEN))
        ground_x0 = 0.0 if w is not None else path_min_x - 20.0
        ground_x1 = w if w is not None else path_max_x + 20.0
        _dxf_line(entity_lines, "GROUND_Y0", (ground_x0, 0.0), (ground_x1, 0.0))
        extent_xs.extend((ground_x0, ground_x1))
        extent_ys.append(0.0)

        if ma is not None or mb is not None:
            layers.append(("MOTORS_AB", ACI_WHITE))
            if ma is not None:
                _dxf_circle(entity_lines, "MOTORS_AB", ma, MOTOR_PIN_RADIUS_MM)
                extent_xs.extend((ma[0] - MOTOR_PIN_RADIUS_MM, ma[0] + MOTOR_PIN_RADIUS_MM))
                extent_ys.extend((ma[1] - MOTOR_PIN_RADIUS_MM, ma[1] + MOTOR_PIN_RADIUS_MM))
            if mb is not None:
                _dxf_circle(entity_lines, "MOTORS_AB", mb, MOTOR_PIN_RADIUS_MM)
                extent_xs.extend((mb[0] - MOTOR_PIN_RADIUS_MM, mb[0] + MOTOR_PIN_RADIUS_MM))
                extent_ys.extend((mb[1] - MOTOR_PIN_RADIUS_MM, mb[1] + MOTOR_PIN_RADIUS_MM))
            if ma is not None and mb is not None:
                _dxf_line(entity_lines, "MOTORS_AB", ma, mb)

        if w is not None and h is not None:
            layers.append(("PACKAGING_BOX", ACI_RED))
            outer_rect = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=float)
            _dxf_polyline(entity_lines, "PACKAGING_BOX", outer_rect, closed=True)
            extent_xs.extend((0.0, w))
            extent_ys.extend((0.0, h))
            if margin is not None and margin > 0.0:
                inner_rect = np.array(
                    [
                        [margin, 0.0],
                        [w - margin, 0.0],
                        [w - margin, h - margin],
                        [margin, h - margin],
                    ],
                    dtype=float,
                )
                _dxf_polyline(entity_lines, "PACKAGING_BOX", inner_rect, closed=True)

    ext_min_x = min(extent_xs)
    ext_max_x = max(extent_xs)
    ext_min_y = min(extent_ys)
    ext_max_y = max(extent_ys)

    lines: list[str] = [
        "0",
        "SECTION",
        "2",
        "HEADER",
        "9",
        "$ACADVER",
        "1",
        "AC1009",
        "9",
        "$MEASUREMENT",
        "70",
        "1",
        "9",
        "$INSUNITS",
        "70",
        "4",
        "9",
        "$EXTMIN",
        "10",
        _fmt_dxf_float(ext_min_x),
        "20",
        _fmt_dxf_float(ext_min_y),
        "30",
        "0.000000",
        "9",
        "$EXTMAX",
        "10",
        _fmt_dxf_float(ext_max_x),
        "20",
        _fmt_dxf_float(ext_max_y),
        "30",
        "0.000000",
        "0",
        "ENDSEC",
        "0",
        "SECTION",
        "2",
        "TABLES",
        "0",
        "TABLE",
        "2",
        "LTYPE",
        "70",
        "1",
        "0",
        "LTYPE",
        "2",
        "CONTINUOUS",
        "70",
        "0",
        "3",
        "Solid line",
        "72",
        "65",
        "73",
        "0",
        "40",
        "0.000000",
        "0",
        "ENDTAB",
        "0",
        "TABLE",
        "2",
        "LAYER",
        "70",
        str(len(layers)),
    ]

    for layer_name, aci_color in layers:
        lines.extend(
            (
                "0",
                "LAYER",
                "2",
                layer_name,
                "70",
                "0",
                "62",
                str(aci_color),
                "6",
                "CONTINUOUS",
            )
        )

    lines.extend(
        (
            "0",
            "ENDTAB",
            "0",
            "ENDSEC",
            "0",
            "SECTION",
            "2",
            "ENTITIES",
        )
    )
    lines.extend(entity_lines)
    lines.extend(("0", "ENDSEC", "0", "EOF"))

    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    return target

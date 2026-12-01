"""Closed-path presets, Chaikin smoothing, and CSV interchange."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np

from .packaging import snap_path_to_ground
from .types import TaskPath


def chaikin_smooth(points: np.ndarray | Iterable[Iterable[float]], iterations: int = 2) -> np.ndarray:
    """Smooth a closed polygon without adding an open-path mode."""
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 3:
        raise ValueError("Chaikin smoothing needs at least three (x, y) points")
    if not np.all(np.isfinite(array)):
        raise ValueError("path points must be finite")
    if len(array) > 1 and np.allclose(array[0], array[-1], atol=1e-9, rtol=0.0):
        array = array[:-1]
    count = int(iterations)
    if count < 0 or count > 10:
        raise ValueError("iterations must lie in [0, 10]")
    result = np.array(array, dtype=float, copy=True)
    for _ in range(count):
        following = np.roll(result, -1, axis=0)
        result = np.column_stack(
            (0.75 * result + 0.25 * following, 0.25 * result + 0.75 * following)
        ).reshape(-1, 2)
    return result


def _cubic_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, count: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, count, endpoint=False)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def flat_walk() -> TaskPath:
    """Cheetah-style closed Bezier gait with a flat stance and raised swing."""
    stance = np.column_stack((np.linspace(65.0, 155.0, 25, endpoint=False), np.full(25, 45.0)))
    swing = _cubic_bezier(
        np.array([155.0, 45.0]),
        np.array([145.0, 92.0]),
        np.array([75.0, 92.0]),
        np.array([65.0, 45.0]),
        45,
    )
    return snap_path_to_ground(TaskPath(np.vstack((stance, swing)), "Flat Walk"))


def stair_up() -> TaskPath:
    """Closed step-climbing gait, smoothed while retaining its vertical lift."""
    polygon = np.array(
        [
            [65.0, 42.0],
            [100.0, 42.0],
            [100.0, 64.0],
            [142.0, 64.0],
            [142.0, 88.0],
            [88.0, 88.0],
            [65.0, 66.0],
        ],
        dtype=float,
    )
    return snap_path_to_ground(TaskPath(chaikin_smooth(polygon, 2), "Stair Up"))


def get_preset(name: str) -> TaskPath:
    key = name.strip().lower().replace(" ", "_")
    if key == "flat_walk":
        return flat_walk()
    if key == "stair_up":
        return stair_up()
    raise ValueError(f"unknown path preset: {name}")


def export_path_csv(path: TaskPath, destination: str | Path) -> Path:
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("x_mm", "y_mm"))
        writer.writerows(path.points.tolist())
    return target


def import_path_csv(source: str | Path, name: str | None = None) -> TaskPath:
    target = Path(source)
    with target.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError("path CSV is empty")
    if rows[0] and not _numeric(rows[0][0]):
        rows = rows[1:]
    points: list[tuple[float, float]] = []
    for index, row in enumerate(rows, start=2):
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) != 2:
            raise ValueError(f"path CSV row {index} must contain x and y")
        point = (float(row[0]), float(row[1]))
        if not np.all(np.isfinite(point)):
            raise ValueError(f"path CSV row {index} contains NaN or Infinity")
        points.append(point)
    return snap_path_to_ground(TaskPath(np.asarray(points, dtype=float), name or target.stem))


def _numeric(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True

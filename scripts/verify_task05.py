"""Terminal verification of Task 05.

Four scenarios, checked against the real numbers:

(a) tilted custom motors A = (55, 215) and B = (185, 200) inside a
    250 x 250 mm box with a 5 mm wall clearance;
(b) a hand-drawn jagged curve smoothed at level 4;
(c) an oversized leg whose left knee E hits the left wall;
(d) the packaging-aware search finding a compact design whose whole 5x-dense
    motion stays strictly inside the safe envelope.

Run it with::

    python scripts/verify_task05.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from five_bar.packaging import (  # noqa: E402
    MotorMount,
    PackagingBox,
    evaluate_packaged_design,
    local_to_world,
    optimize_packaged_design,
    smooth_path_points,
)
from five_bar.types import EvalConfig, MechanismParams, TaskPath  # noqa: E402

BOX = PackagingBox(250.0, 250.0, 5.0)
CONFIG = EvalConfig()


def rule(title: str) -> None:
    """Print a section header.

    Parameters
    ----------
    title : str
        The title of the section.
    """
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def bounds(report) -> tuple[float, float, float, float]:
    """The bounding box of the tracked joints of a report.

    Parameters
    ----------
    report : PackagedReport
        The report to measure.

    Returns
    -------
    tuple[float, float, float, float]
        The minimum and maximum x and y of every tracked point.
    """
    valid = report.valid
    tracked = np.vstack(
        [
            report.knees_e[valid],
            report.knees_f[valid],
            report.feet[valid],
            report.mount.a.reshape(1, 2),
            (report.mount.a + report.spacing * report.mount.axis).reshape(1, 2),
        ]
    )
    return (
        float(tracked[:, 0].min()),
        float(tracked[:, 0].max()),
        float(tracked[:, 1].min()),
        float(tracked[:, 1].max()),
    )


def turning(points: np.ndarray) -> float:
    """The largest turning angle of a polyline, in degrees.

    Parameters
    ----------
    points : (N, 2) float64
        The vertices of the polyline.

    Returns
    -------
    float
        The largest angle between two consecutive segments, in degrees.
    """
    incoming = points[1:-1] - points[:-2]
    outgoing = points[2:] - points[1:-1]
    lengths = np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
    dots = np.sum(incoming * outgoing, axis=1)
    cosine = np.where(lengths > 0.0, dots / lengths, 1.0)
    return float(np.max(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))


def scenario_a() -> None:
    """Tilted custom motors inside a 250 x 250 mm box."""
    rule("(a) tilted custom motors A = (55, 215), B = (185, 200)")
    mount = MotorMount((55.0, 215.0), (185.0, 200.0))
    print(f"box                 : {BOX.width_mm} x {BOX.height_mm} mm, "
          f"wall clearance {BOX.wall_clearance_mm} mm")
    print(f"safe envelope       : [{BOX.x_min:.1f}, {BOX.x_max:.1f}] x "
          f"[{BOX.y_min:.1f}, {BOX.y_max:.1f}] mm")
    print(f"chassis spacing d   : {mount.distance:.4f} mm")
    print(f"chassis tilt        : {np.degrees(mount.angle_rad):.4f} deg")
    print(f"pivot A inside box  : {BOX.contains(mount.a)}")
    print(f"pivot B inside box  : {BOX.contains(mount.b)}")

    local = np.array(
        [[54.0, -124.0], [66.0, -124.0], [66.0, -112.0], [54.0, -112.0]]
    )
    world = local_to_world(local, mount)
    path = TaskPath(points=world, name="tilted square", closed=True)
    print(f"target path in box  : {np.round(world, 3).tolist()}")

    params = MechanismParams(120.0, 90.0, 60.0)
    report = evaluate_packaged_design(params, path, CONFIG, BOX, mount)
    x_min, x_max, y_min, y_max = bounds(report)
    print(f"design [d, a, b]    : {params.as_array().tolist()}")
    print(f"feasible            : {report.feasible}")
    print(f"envelope overshoot  : {report.envelope_violation:.6f} mm")
    print(f"rejection reasons   : {report.rejection_reasons}")
    print(f"tracked joint box   : x [{x_min:.3f}, {x_max:.3f}], "
          f"y [{y_min:.3f}, {y_max:.3f}] mm")
    assert report.feasible, "the tilted motors must hold the compact design"
    assert report.envelope_violation == 0.0
    print("OK  the tilted mount holds the design strictly inside the box")


def scenario_b() -> None:
    """A hand-drawn jagged curve smoothed at level 4."""
    rule("(b) hand-drawn jagged curve smoothed at level 4")
    raw = np.array(
        [
            [40.0, 60.0],
            [70.0, 55.0],
            [95.0, 95.0],
            [120.0, 62.0],
            [150.0, 110.0],
            [180.0, 70.0],
            [210.0, 120.0],
        ]
    )
    smoothed = smooth_path_points(raw, level=4, closed=False, box=BOX)

    print(f"raw vertices        : {raw.shape[0]}")
    print(f"raw max turn angle  : {turning(raw):.4f} deg")
    print(f"level 4 max turn    : {turning(smoothed):.4f} deg")
    print(f"level 4 vertices    : {np.round(smoothed, 3).tolist()}")
    print(f"start point kept    : {np.allclose(smoothed[0], raw[0])}")
    print(f"end point kept      : {np.allclose(smoothed[-1], raw[-1])}")
    print(f"inside safe envelope: "
          f"{bool(np.all(smoothed[:, 0] >= BOX.x_min) and np.all(smoothed[:, 0] <= BOX.x_max) and np.all(smoothed[:, 1] >= BOX.y_min) and np.all(smoothed[:, 1] <= BOX.y_max))}")

    restored = smooth_path_points(raw, level=0)
    identical = restored.tobytes() == raw.tobytes()
    print(f"level 0 is identity : {identical}")
    assert turning(smoothed) < turning(raw)
    assert np.allclose(smoothed[0], raw[0]) and np.allclose(smoothed[-1], raw[-1])
    assert identical
    print("OK  level 4 rounds the corners, level 0 restores the raw path")


def scenario_c() -> None:
    """An oversized leg whose left knee E hits the left wall."""
    rule("(c) oversized leg rejected for knee E hitting the left wall")
    mount = MotorMount((65.0, 210.0), (185.0, 210.0))
    path = TaskPath(
        points=np.array(
            [[85.0, 80.0], [95.0, 80.0], [95.0, 90.0], [85.0, 90.0]]
        ),
        name="low square",
        closed=True,
    )
    print(f"target path in box  : {path.points.tolist()}")
    print(f"pivot A / B in box  : {BOX.contains(mount.a)} / {BOX.contains(mount.b)}")

    for a, b in ((120.0, 80.0), (150.0, 110.0)):
        params = MechanismParams(120.0, a, b)
        report = evaluate_packaged_design(params, path, CONFIG, BOX, mount)
        valid = report.valid
        knee_e = float(np.min(report.knees_e[valid][:, 0]))
        print(
            f"a = {a:6.1f}, b = {b:6.1f} -> feasible {report.feasible!s:5} "
            f"| envelope {report.envelope_violation:9.3f} mm "
            f"| min knee E x {knee_e:8.3f} mm "
            f"| reasons {report.rejection_reasons}"
        )

    oversized = evaluate_packaged_design(
        MechanismParams(120.0, 150.0, 110.0), path, CONFIG, BOX, mount
    )
    valid = oversized.valid
    knee_e = float(np.min(oversized.knees_e[valid][:, 0]))
    print(f"left wall at x      : {BOX.x_min:.1f} mm")
    print(f"knee E reaches      : {knee_e:.3f} mm")
    print(f"rejection reasons   : {oversized.rejection_reasons}")
    print(f"violations          : "
          f"{ {k: round(v, 3) for k, v in oversized.violations.items() if v > 0} }")
    assert not oversized.feasible
    assert "envelope" in oversized.rejection_reasons
    assert oversized.violations["envelope"] > 0.0
    assert knee_e < BOX.x_min
    print("OK  the oversized leg is rejected with an envelope violation")


def scenario_d() -> None:
    """The packaging-aware search inside the box."""
    rule("(d) optimize_packaged_design finds a compact design inside the box")
    mount = MotorMount((65.0, 210.0), (185.0, 210.0))
    local = np.array(
        [[54.0, -124.0], [66.0, -124.0], [66.0, -112.0], [54.0, -112.0]]
    )
    world = local_to_world(local, mount)
    path = TaskPath(points=world, name="square", closed=True)

    result = optimize_packaged_design(
        path,
        CONFIG,
        BOX,
        mount,
        allow_slide_b=False,
        seeds=(0, 1),
        max_iterations=40,
        population_size=15,
        baseline=MechanismParams(120.0, 200.0, 120.0),
    )
    print(f"baseline objective  : {result.baseline_objective:.3f} mm")
    print(f"selected [d, a, b]  : {np.round(result.x, 4).tolist()}")
    print(f"objective 2a+2b     : {result.objective:.4f} mm")
    print(f"improvement         : {result.improvement:.4f} mm")
    print(f"success             : {result.success}")
    print(f"found / verified    : {result.found_feasible} / {result.verified_feasible}")
    print(f"evaluations         : {result.n_evaluations} in {result.runtime_s:.2f} s")
    print(f"pivot A / B kept    : {result.mount.motor_a} / {result.mount.motor_b}")

    coarse = result.report
    dense = result.verified_report
    print(f"coarse samples      : {coarse.report.n_samples}")
    print(f"dense samples (5x)  : {dense.report.n_samples}")
    print(f"coarse envelope     : {coarse.envelope_violation:.6f} mm")
    print(f"dense envelope      : {dense.envelope_violation:.6f} mm")

    x_min, x_max, y_min, y_max = bounds(dense)
    print(f"dense motion box    : x [{x_min:.4f}, {x_max:.4f}], "
          f"y [{y_min:.4f}, {y_max:.4f}] mm")
    strict = (
        x_min > BOX.x_min
        and x_max < BOX.x_max
        and y_min > BOX.y_min
        and y_max < BOX.y_max
    )
    print(f"strictly inside     : {strict}")

    assert result.success
    assert result.found_feasible and result.verified_feasible
    assert result.objective < result.baseline_objective
    assert dense.envelope_violation == 0.0
    assert dense.report.n_samples > coarse.report.n_samples
    assert strict
    print("OK  the compact design keeps the whole 5x-dense motion strictly inside")


def main() -> int:
    """Run the four verification scenarios.

    Returns
    -------
    int
        Zero when every scenario passed.
    """
    scenario_a()
    scenario_b()
    scenario_c()
    scenario_d()
    print()
    print("=" * 78)
    print("Task 05 verification: all four scenarios passed")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

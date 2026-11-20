"""Task 05 headless gates: the packaging box, the envelope, and the smoother.

Every gate of ``task5.md`` that does not need a display lives here. The
module has no Qt imports, so the whole file runs headless.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import five_bar
from five_bar.io import sample_paths
from five_bar.packaging import (
    GRID_DIVISIONS,
    MotorMount,
    PackagingBox,
    evaluate_packaged_design,
    local_to_world,
    normalize_stroke_spacing,
    optimize_packaged_design,
    slide_bounds,
    smooth_path_points,
    translate_path_clamped,
    world_to_local,
)
from five_bar.types import EvalConfig, MechanismParams, TaskPath

#: The directory that holds the package, so a subprocess can import it.
SRC_DIR = Path(five_bar.__file__).resolve().parent.parent

#: The default packaging box of the application.
BOX = PackagingBox(250.0, 250.0, 5.0)

#: The default chassis motor placement inside that box.
MOUNT = MotorMount((65.0, 210.0), (185.0, 210.0))

#: The default evaluation configuration.
CONFIG = EvalConfig()

#: A small target square that sits under the chassis, in box coordinates.
LOW_SQUARE = np.array(
    [[85.0, 80.0], [95.0, 80.0], [95.0, 90.0], [85.0, 90.0]], dtype=np.float64
)


def _packaged_square(mount: MotorMount = MOUNT) -> np.ndarray:
    """The built-in square example, placed in the box.

    Parameters
    ----------
    mount : MotorMount
        The chassis motor placement the example is placed against.

    Returns
    -------
    (4, 2) float64
        The example vertices in box coordinates, in mm.
    """
    square = sample_paths()[0]
    return local_to_world(np.asarray(square.points, dtype=np.float64), mount)


def _max_turning_angle(points: np.ndarray) -> float:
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
    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if array.shape[0] < 3:
        return 0.0
    incoming = array[1:-1] - array[:-2]
    outgoing = array[2:] - array[1:-1]
    lengths = np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
    dots = np.sum(incoming * outgoing, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.where(lengths > 0.0, dots / lengths, 1.0)
    return float(np.max(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))


# --------------------------------------------------------------------------
# The module stays headless
# --------------------------------------------------------------------------


def test_packaging_module_does_not_import_qt() -> None:
    environment = dict(os.environ)
    parts = [str(SRC_DIR)]
    existing = environment.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    environment["PYTHONPATH"] = os.pathsep.join(parts)
    environment["QT_QPA_PLATFORM"] = "offscreen"
    script = (
        "import sys\n"
        "import five_bar.packaging\n"
        "bad = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name.startswith('PySide6') or name.startswith('Qt')\n"
        ")\n"
        "print(bad)\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(SRC_DIR.parent),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.strip() == "[]"


# --------------------------------------------------------------------------
# Gate 1: the clamp respects the box and the clearance
# --------------------------------------------------------------------------


def test_clamp_point_respects_box_and_clearance() -> None:
    box = PackagingBox(250.0, 250.0, 5.0)

    # Outside the box altogether.
    assert np.allclose(box.clamp_point((-40.0, 300.0)), [5.0, 245.0])
    assert np.allclose(box.clamp_point((1000.0, -1000.0)), [245.0, 5.0])
    # Inside the box but inside the forbidden wall margin.
    assert np.allclose(box.clamp_point((2.0, 3.0)), [5.0, 5.0])
    assert np.allclose(box.clamp_point((248.0, 249.0)), [245.0, 245.0])
    # Inside the safe envelope, so the clamp changes nothing.
    assert np.allclose(box.clamp_point((125.0, 125.0)), [125.0, 125.0])

    # The safe envelope is the rectangle the clamp maps onto.
    assert box.safe_bounds == (5.0, 245.0, 5.0, 245.0)
    assert box.contains((5.0, 5.0))
    assert box.contains((245.0, 245.0))
    assert not box.contains((4.999, 125.0))

    # Many points at once behave the same way.
    points = np.array([[0.0, 0.0], [250.0, 250.0], [125.0, 125.0]])
    clamped = box.clamp_points(points)
    assert np.all(clamped[:, 0] >= 5.0)
    assert np.all(clamped[:, 0] <= 245.0)
    assert np.all(clamped[:, 1] >= 5.0)
    assert np.all(clamped[:, 1] <= 245.0)


def test_box_rejects_a_degenerate_clearance() -> None:
    degenerate = PackagingBox(250.0, 250.0, 125.0)

    assert not degenerate.is_valid
    assert PackagingBox(250.0, 250.0, 5.0).is_valid
    with pytest.raises(ValueError):
        PackagingBox(0.0, 250.0, 5.0)
    with pytest.raises(ValueError):
        PackagingBox(250.0, 250.0, -1.0)


def test_grid_describes_five_by_five_cells() -> None:
    box = PackagingBox(250.0, 300.0, 5.0)

    assert box.grid_x_positions().shape == (GRID_DIVISIONS + 1,)
    assert box.grid_y_positions().shape == (GRID_DIVISIONS + 1,)
    assert box.cell_width_mm == pytest.approx(50.0)
    assert box.cell_height_mm == pytest.approx(60.0)
    assert box.grid_label == "5x5 Grid | 1 cell = 50.0 x 60.0 mm"
    assert "1 cell = 50.0 x 60.0 mm" in box.grid_label


# --------------------------------------------------------------------------
# Gate 2: the box <-> chassis transform
# --------------------------------------------------------------------------


def test_world_local_transform_round_trips_tilted_motors() -> None:
    mount = MotorMount((40.0, 200.0), (180.0, 175.0))

    local_a = world_to_local(mount.a, mount)
    local_b = world_to_local(mount.b, mount)

    assert np.allclose(local_a, [0.0, 0.0], atol=1e-12)
    assert local_b[0] == pytest.approx(mount.distance, abs=1e-12)
    assert local_b[1] == pytest.approx(0.0, abs=1e-12)

    points = np.array(
        [[12.5, -33.25], [200.0, 123.5], [0.0, 0.0], [250.0, 250.0], [91.7, -4.3]]
    )
    recovered = local_to_world(world_to_local(points, mount), mount)

    assert np.allclose(recovered, points, atol=1e-12)


# --------------------------------------------------------------------------
# Gate 3: a design that stays inside the box
# --------------------------------------------------------------------------


def test_in_box_design_passes_envelope() -> None:
    points = _packaged_square()
    path = TaskPath(points=points, name="square", closed=True)

    report = evaluate_packaged_design(
        MechanismParams(120.0, 90.0, 60.0), path, CONFIG, BOX, MOUNT
    )

    assert report.feasible is True
    assert report.envelope_violation == 0.0
    assert report.rejection_reasons == ()
    assert report.violations["envelope"] == 0.0
    assert report.out_of_box is False
    # Every tracked joint sits inside the safe envelope.
    valid = report.valid
    assert valid.any()
    for points_in_box in (report.knees_e, report.knees_f, report.feet):
        tracked = points_in_box[valid]
        assert np.all(tracked[:, 0] >= BOX.x_min)
        assert np.all(tracked[:, 0] <= BOX.x_max)
        assert np.all(tracked[:, 1] >= BOX.y_min)
        assert np.all(tracked[:, 1] <= BOX.y_max)
    assert report.violating_points().shape[0] == 0


# --------------------------------------------------------------------------
# Gate 4: a knee that swings out of the box
# --------------------------------------------------------------------------


def test_knee_swinging_outside_box_is_rejected() -> None:
    path = TaskPath(points=LOW_SQUARE, name="low square", closed=True)

    # The foot path and the two pivots are inside the box.
    assert np.all(LOW_SQUARE[:, 0] >= BOX.x_min)
    assert np.all(LOW_SQUARE[:, 0] <= BOX.x_max)
    assert BOX.contains(MOUNT.a)
    assert BOX.contains(MOUNT.b)

    # A modest design keeps the knees inside.
    compact = evaluate_packaged_design(
        MechanismParams(120.0, 120.0, 80.0), path, CONFIG, BOX, MOUNT
    )
    assert compact.feasible is True
    assert compact.envelope_violation == 0.0

    # A large one swings the left knee through the left wall.
    oversized = evaluate_packaged_design(
        MechanismParams(120.0, 150.0, 110.0), path, CONFIG, BOX, MOUNT
    )
    assert oversized.feasible is False
    assert "envelope" in oversized.rejection_reasons
    assert oversized.violations["envelope"] > 0.0
    assert oversized.out_of_box is True

    valid = oversized.valid
    assert valid.any()
    assert float(np.min(oversized.knees_e[valid][:, 0])) < BOX.x_min
    assert oversized.violating_points().shape[0] > 0


# --------------------------------------------------------------------------
# Gate 5: the wall clearance rejects a knee that rubs the wall
# --------------------------------------------------------------------------


def test_wall_clearance_rejects_bar_rubbing_wall() -> None:
    # The path is given relative to pivot A, so the chassis frame of the
    # evaluation does not depend on where pivot A is placed.
    local_path = LOW_SQUARE - np.array([MOUNT.motor_a[0], MOUNT.motor_a[1]])
    params = MechanismParams(120.0, 118.0, 84.0)

    # A probe without any wall margin measures where the left knee goes.
    probe = evaluate_packaged_design(
        params,
        TaskPath(points=local_path, name="probe", closed=True),
        CONFIG,
        PackagingBox(250.0, 250.0, 0.0),
        MotorMount((0.0, 0.0), (120.0, 0.0)),
    )
    valid = probe.valid
    assert valid.any()
    lowest_knee = float(np.min(probe.knees_e[valid][:, 0]))

    # Place pivot A so that the knee exactly touches x = 3 mm.
    offset_x = 3.0 - lowest_knee
    mount = MotorMount(
        (offset_x, 210.0), (offset_x + 120.0, 210.0)
    )
    points = local_path + np.array([offset_x, 210.0])
    path = TaskPath(points=points, name="wall", closed=True)

    # Without a clearance the knee at 3 mm is still inside the box.
    without = evaluate_packaged_design(
        params, path, CONFIG, PackagingBox(250.0, 250.0, 0.0), mount
    )
    assert without.feasible is True
    assert without.envelope_violation == 0.0
    tracked = without.knees_e[without.valid]
    assert float(np.min(tracked[:, 0])) == pytest.approx(3.0, abs=1e-9)

    # With a 5 mm clearance the same knee is behind the wall.
    with_clearance = evaluate_packaged_design(params, path, CONFIG, BOX, mount)
    assert with_clearance.feasible is False
    assert "envelope" in with_clearance.rejection_reasons
    assert with_clearance.violations["envelope"] > 0.0
    assert with_clearance.out_of_box is True


# --------------------------------------------------------------------------
# Gate 6: shrinking the box flags the design at once
# --------------------------------------------------------------------------


def test_shrinking_box_flags_existing_path_or_motor() -> None:
    path = TaskPath(points=_packaged_square(), name="square", closed=True)
    params = MechanismParams(120.0, 90.0, 60.0)

    assert evaluate_packaged_design(params, path, CONFIG, BOX, MOUNT).feasible

    # The box now ends before pivot B, so the pivot is behind the wall.
    smaller = PackagingBox(150.0, 250.0, 5.0)
    assert smaller.x_max == 145.0
    assert MOUNT.motor_b[0] > smaller.x_max

    report = evaluate_packaged_design(params, path, CONFIG, smaller, MOUNT)

    assert report.feasible is False
    assert "envelope" in report.rejection_reasons
    assert report.violations["envelope"] > 0.0
    assert report.out_of_box is True


def test_envelope_penalty_dominates_every_feasible_length() -> None:
    path = TaskPath(points=LOW_SQUARE, name="low square", closed=True)
    params = MechanismParams(120.0, 150.0, 110.0)

    inside = evaluate_packaged_design(
        MechanismParams(120.0, 120.0, 80.0), path, CONFIG, BOX, MOUNT
    )
    outside = evaluate_packaged_design(params, path, CONFIG, BOX, MOUNT)

    assert inside.feasible is True
    assert outside.feasible is False
    # No out-of-box candidate can ever beat an in-box design.
    assert outside.penalty > CONFIG.l_max
    assert outside.objective > inside.objective


# --------------------------------------------------------------------------
# Gate 7: the locked motors
# --------------------------------------------------------------------------


def test_locked_motors_optimizes_ab_with_fixed_d() -> None:
    path = TaskPath(points=_packaged_square(), name="square", closed=True)

    result = optimize_packaged_design(
        path,
        CONFIG,
        BOX,
        MOUNT,
        allow_slide_b=False,
        seeds=(0,),
        max_iterations=30,
        population_size=12,
        baseline=MechanismParams(120.0, 200.0, 120.0),
    )

    # The two pivots stay exactly where the user put them.
    assert result.x[0] == pytest.approx(MOUNT.distance, abs=1e-12)
    assert result.mount.motor_a == MOUNT.motor_a
    assert result.mount.motor_b == MOUNT.motor_b
    assert result.mount.distance == pytest.approx(MOUNT.distance, abs=1e-12)

    # A shorter design than the oversized baseline was found.
    assert result.success is True
    assert result.found_feasible is True
    assert result.verified_feasible is True
    assert result.objective < float(CONFIG.l_max)
    assert result.baseline_objective is not None
    assert result.improvement is not None
    assert result.improvement > 0.0

    # The whole motion, at both densities, stays inside the safe envelope.
    for report in (result.report, result.verified_report):
        assert report.feasible is True
        assert report.envelope_violation == 0.0
        valid = report.valid
        assert valid.any()
        for tracked in (report.knees_e, report.knees_f, report.feet):
            inside = tracked[valid]
            assert np.all(inside[:, 0] >= BOX.x_min)
            assert np.all(inside[:, 0] <= BOX.x_max)
            assert np.all(inside[:, 1] >= BOX.y_min)
            assert np.all(inside[:, 1] <= BOX.y_max)

    # The dense verification really is denser than the coarse pass.
    assert result.verified_report.report.n_samples > result.report.report.n_samples


# --------------------------------------------------------------------------
# Gate 8: the sliding pivot B
# --------------------------------------------------------------------------


def test_sliding_motor_b_optimizes_d_along_ab_axis_inside_box() -> None:
    path = TaskPath(points=_packaged_square(), name="square", closed=True)

    result = optimize_packaged_design(
        path,
        CONFIG,
        BOX,
        MOUNT,
        allow_slide_b=True,
        seeds=(0,),
        max_iterations=30,
        population_size=12,
    )

    assert result.mount.motor_a == MOUNT.motor_a
    assert result.mount.distance == pytest.approx(float(result.x[0]), abs=1e-12)

    # The slid pivot lies strictly on the ray from A along the A-B axis.
    axis = MOUNT.axis
    offset = np.asarray(result.mount.motor_b) - np.asarray(MOUNT.motor_a)
    along = float(np.dot(offset, axis))
    across = float(offset[0] * axis[1] - offset[1] * axis[0])
    assert along > 0.0
    assert across == pytest.approx(0.0, abs=1e-9)

    # And it stays inside the safe envelope of the box.
    assert BOX.contains(result.mount.motor_b)
    assert result.verified_report.envelope_violation == 0.0
    assert result.report.envelope_violation == 0.0

    # The slide never leaves the safe envelope, whatever the spacing is.
    low, high = slide_bounds(MOUNT, BOX)
    assert low > 0.0
    assert high <= BOX.width_mm
    for spacing in (low, 0.5 * (low + high), high):
        candidate = MOUNT.slid(spacing)
        assert BOX.contains(candidate.motor_b)


# --------------------------------------------------------------------------
# Gate 9: a box that is too tight
# --------------------------------------------------------------------------


def test_infeasible_tight_box_reports_failure_no_false_output() -> None:
    tight = PackagingBox(60.0, 60.0, 5.0)
    mount = MotorMount((5.0, 55.0), (55.0, 55.0))
    points = np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 20.0], [10.0, 20.0]])
    path = TaskPath(points=points, name="tight", closed=True)

    # The link lengths are restricted to the ones that reach the path, so
    # the only reason a design can fail here is the box itself.
    bounded = EvalConfig(a_bounds=(40.0, 60.0), b_bounds=(40.0, 60.0))
    result = optimize_packaged_design(
        path,
        bounded,
        tight,
        mount,
        allow_slide_b=False,
        seeds=(0,),
        max_iterations=25,
        population_size=10,
    )

    assert result.success is False
    assert result.found_feasible is False
    assert "envelope" in result.report.rejection_reasons
    assert result.report.violations["envelope"] > 0.0
    assert result.report.feasible is False
    assert result.verified_report.feasible is False
    assert "envelope" in result.verified_report.rejection_reasons

    # The left knee of every reachable design leaves the box.
    reachable = evaluate_packaged_design(
        MechanismParams(50.0, 40.0, 40.0), path, bounded, tight, mount
    )
    valid = reachable.valid
    assert valid.any()
    assert float(np.min(reachable.knees_e[valid][:, 0])) < tight.x_min


# --------------------------------------------------------------------------
# Gate 10: level zero is the identity
# --------------------------------------------------------------------------


def test_smoothing_level_zero_is_identity() -> None:
    raw = np.array(
        [[0.0, 0.0], [10.0, 4.0], [20.0, -3.0], [30.0, 8.0]], dtype=np.float64
    )

    for closed in (False, True):
        smoothed = smooth_path_points(raw, level=0, closed=closed)
        assert smoothed.shape == raw.shape
        assert np.array_equal(smoothed, raw)
        # Bit for bit, not only close.
        assert smoothed.tobytes() == raw.tobytes()

    with pytest.raises(ValueError):
        smooth_path_points(raw, level=11)
    with pytest.raises(ValueError):
        smooth_path_points(raw, level=-1)


# --------------------------------------------------------------------------
# Gate 11: the smoothing is non-destructive and rounds the corners
# --------------------------------------------------------------------------


def test_smoothing_is_nondestructive_and_reduces_sharp_corners() -> None:
    jagged = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [20.0, 10.0],
            [20.0, 0.0],
            [30.0, 0.0],
            [30.0, 10.0],
            [40.0, 10.0],
        ],
        dtype=np.float64,
    )
    raw = jagged.copy()

    sharp = _max_turning_angle(smooth_path_points(jagged, level=0, closed=False))
    smooth = _max_turning_angle(smooth_path_points(jagged, level=5, closed=False))

    assert smooth < sharp

    # The raw points are never touched, and level zero restores them.
    assert np.array_equal(jagged, raw)
    assert np.array_equal(smooth_path_points(jagged, level=0), raw)

    # An open path keeps its exact first and last points.
    opened = smooth_path_points(jagged, level=7, closed=False)
    assert np.array_equal(opened[0], jagged[0])
    assert np.array_equal(opened[-1], jagged[-1])

    # A closed path wraps around its ends instead of pinning them.
    closed = smooth_path_points(jagged, level=3, closed=True)
    assert not np.array_equal(closed[0], jagged[0])
    assert closed.shape == jagged.shape

    # The smoother can clamp the result into the safe envelope of a box.
    clamped = smooth_path_points(
        np.array([[-10.0, -10.0], [300.0, 300.0]]), level=0, box=BOX
    )
    assert np.all(clamped[:, 0] >= BOX.x_min)
    assert np.all(clamped[:, 0] <= BOX.x_max)


# --------------------------------------------------------------------------
# Gate 12: the freehand stroke does not depend on the mouse speed
# --------------------------------------------------------------------------


def _fast_stroke() -> np.ndarray:
    """A 120 mm stroke drawn with five mouse events.

    Returns
    -------
    (5, 2) float64
        The raw vertices of the stroke, in mm.
    """
    return np.array(
        [[0.0, 0.0], [30.0, 0.0], [60.0, 0.0], [90.0, 0.0], [120.0, 0.0]],
        dtype=np.float64,
    )


def _slow_stroke() -> np.ndarray:
    """The same 120 mm stroke drawn with a hundred mouse events.

    Returns
    -------
    (100, 2) float64
        The raw vertices of the stroke, in mm.
    """
    return np.column_stack(
        [np.linspace(0.0, 120.0, 100), np.zeros(100, dtype=np.float64)]
    )


def test_normalize_stroke_spacing_ignores_the_mouse_speed() -> None:
    """The fast and the slow stroke end up with the same vertices."""
    fast = normalize_stroke_spacing(_fast_stroke())
    slow = normalize_stroke_spacing(_slow_stroke())

    # The same vertex density, whatever the mouse speed was.
    assert fast.shape == slow.shape
    assert fast.shape[0] == 41

    # The very same vertices.
    assert np.allclose(fast, slow)

    # And they sit exactly 3 mm apart.
    steps = np.hypot(*np.diff(fast, axis=0).T)
    assert np.allclose(steps, 3.0)


def test_normalize_stroke_spacing_keeps_the_endpoints_of_the_stroke() -> None:
    """The stroke starts where the user started and ends where it ended."""
    raw = np.array(
        [[10.0, 20.0], [40.0, 20.0], [70.0, 55.0]], dtype=np.float64
    )

    normalized = normalize_stroke_spacing(raw)

    assert normalized.shape[0] > raw.shape[0]
    assert normalized[0] == pytest.approx(raw[0])
    assert normalized[-1] == pytest.approx(raw[-1])
    # The stroke keeps its length.
    length = float(np.sum(np.hypot(*np.diff(raw, axis=0).T)))
    resampled = float(np.sum(np.hypot(*np.diff(normalized, axis=0).T)))
    assert resampled == pytest.approx(length)


def test_normalize_stroke_spacing_gives_the_same_smoothing_for_every_speed() -> None:
    """The smoothing levels 0 to 10 behave the same for every mouse speed."""
    fast = normalize_stroke_spacing(_fast_stroke())
    slow = normalize_stroke_spacing(_slow_stroke())

    for level in range(0, 11):
        assert np.array_equal(
            smooth_path_points(fast, level=level),
            smooth_path_points(slow, level=level),
        )


def test_normalize_stroke_spacing_survives_a_degenerate_stroke() -> None:
    """A stroke that never moved is left alone."""
    raw = np.array([[10.0, 20.0], [10.0, 20.0], [10.0, 20.0]], dtype=np.float64)

    normalized = normalize_stroke_spacing(raw)

    assert normalized.shape == raw.shape
    assert np.allclose(normalized, raw)

    # A single point is a stroke of no length.
    single = np.array([[10.0, 20.0]], dtype=np.float64)
    assert normalize_stroke_spacing(single).shape == single.shape

    with pytest.raises(ValueError):
        normalize_stroke_spacing(raw, spacing_mm=0.0)
    with pytest.raises(ValueError):
        normalize_stroke_spacing(np.zeros((3, 3), dtype=np.float64))


def test_normalize_stroke_spacing_closes_a_cycle_without_a_repeated_point() -> None:
    """A cycle never repeats its first vertex at the end."""
    raw = np.array(
        [[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]], dtype=np.float64
    )

    normalized = normalize_stroke_spacing(raw, spacing_mm=10.0, closed=True)

    assert normalized.shape[0] == 16
    assert not np.allclose(normalized[0], normalized[-1])


# --------------------------------------------------------------------------
# Gate 13: a dragged curve is moved rigidly
# --------------------------------------------------------------------------


def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    """The distances between every pair of points.

    Parameters
    ----------
    points : (N, 2) float64
        The vertices of the curve.

    Returns
    -------
    (N, N) float64
        The distance matrix of the vertices, in mm.
    """
    differences = points[:, None, :] - points[None, :, :]
    return np.hypot(differences[:, :, 0], differences[:, :, 1])


def test_translate_path_clamped_moves_the_curve_rigidly() -> None:
    """Dragging hard against the wall never deforms the curve."""
    points = np.array(
        [[100.0, 100.0], [120.0, 110.0], [110.0, 130.0], [95.0, 125.0]],
        dtype=np.float64,
    )

    moved = translate_path_clamped(points, np.array([1000.0, 1000.0]), box=BOX)

    # Every pairwise distance survives the drag.
    assert np.allclose(
        _pairwise_distances(moved), _pairwise_distances(points), atol=1e-12
    )
    # And the curve really moved.
    assert not np.allclose(moved, points)

    # The curve stops at the clearance wall of the box.
    assert np.all(moved[:, 0] >= BOX.x_min - 1e-12)
    assert np.all(moved[:, 0] <= BOX.x_max + 1e-12)
    assert np.all(moved[:, 1] >= BOX.y_min - 1e-12)
    assert np.all(moved[:, 1] <= BOX.y_max + 1e-12)
    # It really touches the wall it was dragged against.
    assert float(np.max(moved[:, 0])) == pytest.approx(BOX.x_max)
    assert float(np.max(moved[:, 1])) == pytest.approx(BOX.y_max)


def test_translate_path_clamped_keeps_the_curve_inside_the_box() -> None:
    """A curve that is dragged into a corner stops at the wall."""
    points = np.array([[60.0, 60.0], [80.0, 70.0]], dtype=np.float64)

    for delta in (
        np.array([-500.0, -500.0]),
        np.array([500.0, -500.0]),
        np.array([-500.0, 500.0]),
        np.array([500.0, 500.0]),
        np.array([10.0, 10.0]),
    ):
        moved = translate_path_clamped(points, delta, box=BOX)
        assert np.all(moved[:, 0] >= BOX.x_min - 1e-12)
        assert np.all(moved[:, 0] <= BOX.x_max + 1e-12)
        assert np.all(moved[:, 1] >= BOX.y_min - 1e-12)
        assert np.all(moved[:, 1] <= BOX.y_max + 1e-12)
        assert np.allclose(
            _pairwise_distances(moved), _pairwise_distances(points), atol=1e-12
        )


def test_translate_path_clamped_without_a_box_translates_freely() -> None:
    """Without a box the curve follows the mouse exactly."""
    points = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)

    moved = translate_path_clamped(points, np.array([5.0, -7.0]))

    assert np.allclose(moved, points + np.array([5.0, -7.0]))
    assert np.allclose(
        _pairwise_distances(moved), _pairwise_distances(points), atol=1e-12
    )


def test_translate_path_clamped_handles_a_curve_wider_than_the_box() -> None:
    """A curve that does not fit the box is centred as well as it can be."""
    wide = np.array([[-50.0, 100.0], [300.0, 120.0]], dtype=np.float64)

    moved = translate_path_clamped(wide, np.array([0.0, 0.0]), box=BOX)

    # The curve is still a rigid translation of the original one.
    assert np.allclose(
        _pairwise_distances(moved), _pairwise_distances(wide), atol=1e-12
    )
    # The best compromise centres the two of them.
    assert float(np.mean(moved[:, 0])) == pytest.approx(0.5 * BOX.width_mm)


def test_translate_path_clamped_rejects_a_malformed_input() -> None:
    """The shape of the input is checked."""
    with pytest.raises(ValueError):
        translate_path_clamped(np.zeros((3, 3), dtype=np.float64), np.zeros(2))
    with pytest.raises(ValueError):
        translate_path_clamped(np.zeros((3, 2), dtype=np.float64), np.zeros(3))

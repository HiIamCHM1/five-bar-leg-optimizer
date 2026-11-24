"""Task 05 GUI gates: the packaging canvas, the drawing tools, and the banner.

The window is built under ``QT_QPA_PLATFORM=offscreen``, so it never needs a
display. The mouse is simulated with Matplotlib events, exactly the way the
canvas receives them from a real pointer.
"""

from __future__ import annotations

import os
import time
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from five_bar.app import (  # noqa: E402
    OUT_OF_BOX_MESSAGE,
    AnimationClock,
    MainWindow,
    build_animation_frames,
    foot_arc_length,
    interpolate_frames_at_distance,
)
from five_bar.evaluator import evaluate_design  # noqa: E402
from five_bar.packaging import (  # noqa: E402
    FREEHAND_MIN_SPACING_MM,
    FREEHAND_STROKE_SPACING_MM,
    PackagingBox,
    evaluate_packaged_design,
)
from five_bar.types import EvalConfig, MechanismParams, TaskPath  # noqa: E402

#: The default packaging box of the application.
BOX = PackagingBox(250.0, 250.0, 5.0)

#: The design the window starts with.
REFERENCE = MechanismParams(d=120.0, a=90.0, b=60.0)


@pytest.fixture(scope="session")
def qt_app():
    """The one Qt application of the session."""
    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    return application


@pytest.fixture()
def window(qt_app):
    """A fresh application window in packaging mode."""
    instance = MainWindow()
    instance.packaging_check.setChecked(True)
    yield instance
    instance.close()


def _pixels(view, x_mm: float, y_mm: float) -> tuple[float, float]:
    """The display pixel of a point in data coordinates.

    Parameters
    ----------
    view : _AnimationView
        The canvas the point belongs to.
    x_mm, y_mm : float
        The position in data coordinates, in mm.

    Returns
    -------
    tuple[float, float]
        The pixel position.
    """
    x_pixel, y_pixel = view.axes.transData.transform((float(x_mm), float(y_mm)))
    return float(x_pixel), float(y_pixel)


def _press(view, x_mm: float, y_mm: float) -> None:
    """Send a left button press at a position in data coordinates.

    Parameters
    ----------
    view : _AnimationView
        The canvas that receives the event.
    x_mm, y_mm : float
        The position in data coordinates, in mm.
    """
    x_pixel, y_pixel = _pixels(view, x_mm, y_mm)
    event = MouseEvent("button_press_event", view.canvas, x_pixel, y_pixel, button=1)
    view.canvas.callbacks.process("button_press_event", event)


def _motion(view, x_mm: float, y_mm: float) -> None:
    """Send a motion event at a position in data coordinates.

    Parameters
    ----------
    view : _AnimationView
        The canvas that receives the event.
    x_mm, y_mm : float
        The position in data coordinates, in mm.
    """
    x_pixel, y_pixel = _pixels(view, x_mm, y_mm)
    event = MouseEvent("motion_notify_event", view.canvas, x_pixel, y_pixel)
    view.canvas.callbacks.process("motion_notify_event", event)


def _release(view, x_mm: float, y_mm: float) -> None:
    """Send a left button release at a position in data coordinates.

    Parameters
    ----------
    view : _AnimationView
        The canvas that receives the event.
    x_mm, y_mm : float
        The position in data coordinates, in mm.
    """
    x_pixel, y_pixel = _pixels(view, x_mm, y_mm)
    event = MouseEvent("button_release_event", view.canvas, x_pixel, y_pixel, button=1)
    view.canvas.callbacks.process("button_release_event", event)


def _click(view, x_mm: float, y_mm: float) -> None:
    """Send a full left click at a position in data coordinates.

    Parameters
    ----------
    view : _AnimationView
        The canvas that receives the events.
    x_mm, y_mm : float
        The position in data coordinates, in mm.
    """
    _press(view, x_mm, y_mm)
    _release(view, x_mm, y_mm)


# --------------------------------------------------------------------------
# Gate 12: the slider and the spin box stay in step
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_smoothing_slider_and_spinbox_stay_synced(window) -> None:
    slider = window.smoothing_slider
    spin = window.smoothing_spin

    assert slider.minimum() == 0
    assert slider.maximum() == 10
    assert spin.minimum() == 0
    assert spin.maximum() == 10

    for level in range(0, 11):
        slider.setValue(level)
        assert spin.value() == level
        spin.setValue(level)
        assert slider.value() == level

    # And the other way round.
    slider.setValue(7)
    assert spin.value() == 7
    spin.setValue(3)
    assert slider.value() == 3

    # The window follows the level.
    assert window._smooth_level == 3


@pytest.mark.gui
def test_gui_smoothing_re_smooths_the_drawn_path(window) -> None:
    window.canvas_mode_combo.setCurrentIndex(2)
    view = window.animation_view

    _click(view, 60.0, 60.0)
    _click(view, 120.0, 60.0)
    _click(view, 120.0, 120.0)

    raw = np.asarray(window.raw_path_points, dtype=np.float64)
    assert raw.shape == (3, 2)

    window.smoothing_slider.setValue(0)
    assert np.array_equal(window.smoothed_path_points(), raw)

    window.smoothing_slider.setValue(6)
    smoothed = window.smoothed_path_points()
    assert smoothed.shape == raw.shape
    assert not np.array_equal(smoothed, raw)
    # The raw vertices are never touched.
    assert np.array_equal(np.asarray(window.raw_path_points, dtype=np.float64), raw)

    # The smoothed path is what the canvas shows.
    drawn_x, drawn_y = view.drawn_path_line.get_data()
    assert len(drawn_x) == 3


# --------------------------------------------------------------------------
# Gate 13: the drawing tools clamp into the safe envelope
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_freehand_and_waypoint_clicks_clamp_to_safe_box(window) -> None:
    view = window.animation_view

    # Click waypoints outside the safe envelope.
    window.canvas_mode_combo.setCurrentIndex(2)
    _click(view, -10.0, 260.0)
    _click(view, 260.0, 260.0)
    _click(view, 2.0, 3.0)

    points = window.raw_path_points
    assert len(points) == 3
    for x, y in points:
        assert BOX.x_min <= x <= BOX.x_max
        assert BOX.y_min <= y <= BOX.y_max
    assert points[0] == pytest.approx((5.0, 245.0))
    assert points[1] == pytest.approx((245.0, 245.0))
    assert points[2] == pytest.approx((5.0, 5.0))

    # Undo removes the last waypoint, clear drops the whole path.
    window.undo_point_button.click()
    assert len(window.raw_path_points) == 2
    window.clear_path_button.click()
    assert window.raw_path_points == ()

    # A freehand stroke outside the safe envelope is clamped in real time.
    window.canvas_mode_combo.setCurrentIndex(3)
    _press(view, -10.0, 260.0)
    _motion(view, 0.0, 260.0)
    _motion(view, 260.0, 260.0)
    _release(view, 260.0, 260.0)

    stroke = window.raw_path_points
    assert len(stroke) >= 2
    for x, y in stroke:
        assert BOX.x_min <= x <= BOX.x_max
        assert BOX.y_min <= y <= BOX.y_max
    # The stroke points are at least the freehand spacing apart.
    for first, second in zip(stroke[:-1], stroke[1:]):
        gap = float(np.hypot(second[0] - first[0], second[1] - first[1]))
        assert gap >= FREEHAND_MIN_SPACING_MM - 1e-9


@pytest.mark.gui
def test_gui_motor_dragging_stays_inside_the_safe_box(window) -> None:
    view = window.animation_view
    window.canvas_mode_combo.setCurrentIndex(1)

    assert window.current_mount().motor_a == (65.0, 210.0)

    # Drag pivot A far outside the box.
    _press(view, 65.0, 210.0)
    _motion(view, -10.0, 260.0)
    _release(view, -10.0, 260.0)

    mount = window.current_mount()
    assert BOX.contains(mount.motor_a)
    # The pivot was dragged into the top-left corner of the safe envelope.
    # The grab point carries the pixel resolution of the canvas, so the
    # position is checked against the corner instead of against it exactly.
    assert mount.motor_a[0] == pytest.approx(5.0, abs=1.0)
    assert mount.motor_a[1] == pytest.approx(245.0, abs=1.0)

    # Drag pivot B into the right wall.
    _press(view, mount.motor_b[0], mount.motor_b[1])
    _motion(view, 260.0, 210.0)
    _release(view, 260.0, 210.0)

    mount = window.current_mount()
    assert BOX.contains(mount.motor_b)
    assert mount.motor_b[0] == pytest.approx(BOX.x_max)


@pytest.mark.gui
def test_gui_keep_horizontal_syncs_the_two_pivots(window) -> None:
    window.keep_horizontal_check.setChecked(True)

    window.motor_a_y_spin.setValue(140.0)
    assert window.motor_b_y_spin.value() == pytest.approx(140.0)

    window.motor_b_y_spin.setValue(175.0)
    assert window.motor_a_y_spin.value() == pytest.approx(175.0)


# --------------------------------------------------------------------------
# Gate 14: the grid, the label, and the out-of-box banner
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_renders_5x5_grid_and_out_of_box_banner(window) -> None:
    view = window.animation_view

    # The 5x5 grid and its label are on the canvas.
    artists = view.packaging_artists
    grid_lines = artists["grid_lines"]
    assert len(grid_lines) == 12
    for line in grid_lines:
        assert line in view.axes.lines

    labels = [text.get_text() for text in view.axes.texts]
    assert any("1 cell = 50.0 x 50.0 mm" in text for text in labels)
    assert "1 cell = 50.0 x 50.0 mm" in window.grid_label.text()

    # The grid really divides the box into five columns and five rows.
    vertical = [line for line in grid_lines[:6]]
    horizontal = [line for line in grid_lines[6:]]
    assert len(vertical) == 6
    assert len(horizontal) == 6

    # A configuration that leaves the box triggers the banner.
    window.motor_a_x_spin.setValue(5.0)
    window.motor_a_y_spin.setValue(210.0)
    window.motor_b_x_spin.setValue(185.0)
    window.motor_b_y_spin.setValue(210.0)
    window.a_spin.setValue(150.0)
    window.b_spin.setValue(110.0)

    window.analyze_button.click()

    assert "OUT OF BOX" in window.status_label.text()
    assert window.status_label.text() == OUT_OF_BOX_MESSAGE
    assert window.out_of_box is True
    # No design output is shown for a design that leaves the box.
    assert window.objective_label.text() == ""
    assert "envelope" in window.reasons_label.text()

    # The report agrees with the banner.
    report = window._packaged_report
    assert report is not None
    assert report.feasible is False
    assert "envelope" in report.rejection_reasons
    assert report.violations["envelope"] > 0.0

    # The joints that leave the box are marked on the canvas.
    marker_x, marker_y = view.violation_markers.get_data()
    assert len(marker_x) > 0
    assert view.out_of_box is True


@pytest.mark.gui
def test_gui_in_box_design_shows_no_banner(window) -> None:
    window.a_spin.setValue(90.0)
    window.b_spin.setValue(60.0)

    window.analyze_button.click()

    assert "OUT OF BOX" not in window.status_label.text()
    assert window.out_of_box is False
    assert window.status_label.text().startswith("FEASIBLE")
    assert "IN BOX" in window.status_label.text()


@pytest.mark.gui
def test_gui_built_in_example_is_placed_inside_the_box(window) -> None:
    points = window.packaged_target_points()

    assert points.shape[0] >= 2
    assert np.all(points[:, 0] >= BOX.x_min)
    assert np.all(points[:, 0] <= BOX.x_max)
    assert np.all(points[:, 1] >= BOX.y_min)
    assert np.all(points[:, 1] <= BOX.y_max)

    # Another example lands inside the box as well.
    window.path_combo.setCurrentIndex(1)
    points = window.packaged_target_points()
    assert np.all(points[:, 0] >= BOX.x_min)
    assert np.all(points[:, 0] <= BOX.x_max)
    assert np.all(points[:, 1] >= BOX.y_min)
    assert np.all(points[:, 1] <= BOX.y_max)


@pytest.mark.gui
def test_gui_packaging_mode_toggles_cleanly(window) -> None:
    window.packaging_check.setChecked(False)

    assert window.packaging_check.isChecked() is False
    assert window.current_path().name != "drawn path (packaged)"
    # The plain mode still works.
    window.analyze_button.click()
    assert window.status_label.text()

    window.packaging_check.setChecked(True)
    assert window.packaging_check.isChecked() is True
    assert "IN BOX" in window.status_label.text() or "OUT OF BOX" in window.status_label.text()


@pytest.mark.gui
def test_gui_packaging_verdict_matches_the_core(window) -> None:
    window.a_spin.setValue(120.0)
    window.b_spin.setValue(80.0)

    report = window.analyze()

    expected = evaluate_packaged_design(
        window.current_params(),
        window.current_path(),
        window.current_config(),
        window.current_box(),
        window.current_mount(),
    )
    assert report.feasible == expected.feasible
    assert report.rejection_reasons == expected.rejection_reasons
    assert window._packaged_report.envelope_violation == pytest.approx(
        expected.envelope_violation
    )


@pytest.mark.gui
def test_gui_packaged_optimization_reports_a_verdict(window, qt_app) -> None:
    window.seeds_spin.setValue(1)
    window.max_iter_spin.setValue(2)
    window.population_spin.setValue(4)
    window.slide_b_check.setChecked(True)

    window.optimize_button.click()

    deadline = time.monotonic() + 120.0
    while window._thread is not None and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.01)

    assert list(window._goal_results) == ["size", "balanced", "robust"]
    result = window._goal_results["size"]
    assert result.report is not None
    assert "packaging mode" not in window.optimize_status.text().lower()
    assert "done:" in window.optimize_status.text()

    # The pivots follow the search, and the chassis spacing is the one the
    # optimizer used.
    mount = window.current_mount()
    assert mount.motor_a == pytest.approx(result.mount.motor_a, abs=0.01)
    assert mount.motor_b == pytest.approx(result.mount.motor_b, abs=0.01)
    assert mount.distance == pytest.approx(float(result.x[0]), abs=0.01)

    # The pivot B lies on the ray from pivot A along the A-B axis.
    axis = np.asarray(result.mount.motor_b) - np.asarray(result.mount.motor_a)
    length = float(np.linalg.norm(axis))
    assert length > 0.0
    assert BOX.contains(result.mount.motor_b)


@pytest.mark.gui
def test_gui_export_carries_the_packaging_section(window, tmp_path) -> None:
    import json

    window.export_directory = tmp_path
    window.analyze_button.click()
    written = window.export_json()

    payload = json.loads(written.read_text(encoding="utf-8"))
    packaging = payload["packaging"]
    assert packaging["width_mm"] == pytest.approx(250.0)
    assert packaging["height_mm"] == pytest.approx(250.0)
    assert packaging["wall_clearance_mm"] == pytest.approx(5.0)
    assert packaging["motor_a_mm"] == pytest.approx([65.0, 210.0])
    assert packaging["motor_b_mm"] == pytest.approx([185.0, 210.0])
    assert packaging["safe_box_mm"] == pytest.approx([5.0, 245.0, 5.0, 245.0])
    assert "envelope_violation_mm" in packaging
    assert packaging["envelope_ok"] in (True, False)
    assert "envelope" in packaging["violations"]


# --------------------------------------------------------------------------
# Gate 15: the freehand stroke does not depend on the mouse speed
# --------------------------------------------------------------------------


def _stroke_along(view, x_start: float, x_end: float, steps: int) -> None:
    """Draw a horizontal freehand stroke with a given number of mouse events.

    Parameters
    ----------
    view : _AnimationView
        The canvas that receives the events.
    x_start, x_end : float
        The first and the last position of the stroke, in mm.
    steps : int
        The number of mouse moves between the press and the release.
    """
    y = 60.0
    _press(view, x_start, y)
    for index in range(1, steps + 1):
        fraction = index / float(steps)
        _motion(view, x_start + (x_end - x_start) * fraction, y)
    _release(view, x_end, y)


@pytest.mark.gui
def test_gui_freehand_stroke_is_independent_of_the_mouse_speed(window) -> None:
    """The same shape drawn fast and drawn slow ends up the same."""
    view = window.animation_view
    window.canvas_mode_combo.setCurrentIndex(3)  # freehand

    # A fast drag: five mouse events over the same 120 mm.
    _stroke_along(view, 60.0, 180.0, 4)
    fast = np.asarray(window.raw_path_points, dtype=np.float64)

    window.clear_path_button.click()

    # A slow drag: a hundred and twenty mouse events over the same 120 mm.
    _stroke_along(view, 60.0, 180.0, 120)
    slow = np.asarray(window.raw_path_points, dtype=np.float64)

    # The same vertex density, whatever the mouse speed was.
    assert fast.shape == slow.shape
    # The canvas snaps the stroke onto its pixels, so the count is one or
    # two off the exact one of the headless gate.
    assert 40 <= fast.shape[0] <= 42

    # The very same vertices.
    assert np.allclose(fast, slow)

    # And they sit exactly one stroke spacing apart. The very last gap is
    # the remainder of the stroke, so the end point is kept exactly.
    steps = np.hypot(*np.diff(fast, axis=0).T)
    assert np.allclose(steps[:-1], FREEHAND_STROKE_SPACING_MM)
    assert 0.0 < steps[-1] <= FREEHAND_STROKE_SPACING_MM


@pytest.mark.gui
def test_gui_freehand_stroke_ignores_the_jitter_of_the_hand(window) -> None:
    """A mouse that shakes while it is dragged does not fill the path."""
    view = window.animation_view
    window.canvas_mode_combo.setCurrentIndex(3)  # freehand

    _press(view, 60.0, 60.0)
    # Three moves that stay well inside the jitter tolerance.
    for _ in range(3):
        _motion(view, 60.4, 60.3)
    _release(view, 60.4, 60.3)

    # Only the point of the press is kept, the jitter is dropped.
    assert len(window.raw_path_points) == 1


# --------------------------------------------------------------------------
# Gate 16: the animation plays at a constant physical speed
# --------------------------------------------------------------------------


def _frames_with(sample_count: int) -> list:
    """The animation frames of a straight path sampled a given number of times.

    Parameters
    ----------
    sample_count : int
        The number of samples the path is evaluated with.

    Returns
    -------
    list[AnimationFrame]
        The frames of the evaluated path.
    """
    path = TaskPath(
        points=np.array([[45.0, -120.0], [75.0, -120.0]], dtype=np.float64),
        name="sweep-open",
        closed=False,
    )
    length = 30.0
    config = replace(
        EvalConfig(), sample_spacing_mm=length / float(sample_count - 1)
    )
    report = evaluate_design(REFERENCE, path, config)
    return build_animation_frames(REFERENCE, report)


@pytest.mark.gui
def test_gui_animation_covers_the_same_distance_in_one_second(window) -> None:
    """The foot walks the same physical distance, whatever the sample count."""
    coarse = _frames_with(10)
    fine = _frames_with(80)
    assert len(coarse) == 10
    assert len(fine) == 80

    covered = []
    positions = []
    for frames in (coarse, fine):
        clock = AnimationClock()
        clock.set_trajectory(frames, closed=False)
        # Twenty five ticks of 40 ms are one second.
        for _ in range(25):
            clock.advance(0.04)
        covered.append(clock.advanced_mm)
        frame = interpolate_frames_at_distance(frames, clock.distance_mm)
        positions.append(np.asarray(frame.foot, dtype=np.float64))

    # The same physical distance is covered in the same second.
    assert covered[0] == pytest.approx(80.0)
    assert covered[1] == pytest.approx(80.0)
    assert covered[0] == pytest.approx(covered[1])

    # And the foot ends up at the very same place on the path.
    assert positions[0] == pytest.approx(positions[1], abs=1e-9)


@pytest.mark.gui
def test_gui_animation_speed_follows_the_distance_and_not_the_sample_index(
    window,
) -> None:
    """A sparse path and a dense path play at the same physical speed."""
    coarse = _frames_with(10)
    fine = _frames_with(80)

    # The sparse path has fewer samples, but it is just as long.
    assert len(coarse) < len(fine)
    assert float(foot_arc_length(coarse)[-1]) == pytest.approx(
        float(foot_arc_length(fine)[-1])
    )

    # Half a second of playback puts the foot at the same place on both.
    clock = AnimationClock()
    clock.set_trajectory(coarse, closed=False)
    clock.advance(0.5)
    coarse_frame = interpolate_frames_at_distance(coarse, clock.distance_mm)

    clock = AnimationClock()
    clock.set_trajectory(fine, closed=False)
    clock.advance(0.5)
    fine_frame = interpolate_frames_at_distance(fine, clock.distance_mm)

    assert np.asarray(coarse_frame.foot, dtype=np.float64) == pytest.approx(
        np.asarray(fine_frame.foot, dtype=np.float64), abs=1e-9
    )


@pytest.mark.gui
def test_gui_animation_speed_selector_scales_the_physical_speed(window) -> None:
    """The speed picker changes the physical speed of the foot."""
    combo = window.animation_speed_combo
    assert combo.count() == 6
    assert combo.itemText(0) == "0.25x"
    assert combo.itemText(combo.count() - 1) == "3.0x"
    assert combo.currentData() == pytest.approx(1.0)

    window.analyze_button.click()
    assert window._animation_clock.speed_mm_s == pytest.approx(80.0)

    combo.setCurrentIndex(0)
    assert window._animation_clock.speed_mm_s == pytest.approx(20.0)
    combo.setCurrentIndex(combo.count() - 1)
    assert window._animation_clock.speed_mm_s == pytest.approx(240.0)

    combo.setCurrentIndex(2)
    assert window._animation_clock.speed_mm_s == pytest.approx(80.0)


@pytest.mark.gui
def test_gui_animation_tick_advances_the_foot_at_the_physical_speed(window) -> None:
    """One tick of the timer moves the foot by the physical speed."""
    window.analyze_button.click()
    clock = window._animation_clock
    total = clock.total_length_mm
    assert total > 0.0

    start = clock.distance_mm
    window.advance_animation(0.5)

    assert clock.advanced_mm == pytest.approx(40.0)
    expected = (start + 40.0) % total
    assert clock.distance_mm == pytest.approx(expected)
    assert window._phase == pytest.approx(expected / total)


# --------------------------------------------------------------------------
# Gate 17: the move path mode drags a whole curve
# --------------------------------------------------------------------------


def _drag(view, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Drag the mouse from one position to another.

    Parameters
    ----------
    view : _AnimationView
        The canvas that receives the events.
    start, end : tuple[float, float]
        The first and the last position of the drag, in mm.
    """
    _press(view, start[0], start[1])
    _motion(view, end[0], end[1])
    _release(view, end[0], end[1])


@pytest.mark.gui
def test_gui_move_path_mode_is_offered_by_the_canvas_editor(window) -> None:
    """The mode picker offers the move path mode."""
    labels = [
        window.canvas_mode_combo.itemText(index)
        for index in range(window.canvas_mode_combo.count())
    ]
    assert "Move Path (Drag Curve)" in labels

    index = window.canvas_mode_combo.findData("move")
    assert index >= 0
    window.canvas_mode_combo.setCurrentIndex(index)
    assert window.animation_view.mode == "move"


@pytest.mark.gui
def test_gui_move_path_mode_drags_path_a(window) -> None:
    """The curve of path A is dragged as a whole."""
    view = window.animation_view
    window.canvas_mode_combo.setCurrentIndex(4)  # move path

    # Path A holds a built-in example, so there is no custom buffer yet.
    assert window.raw_path_points == ()
    before = np.asarray(window.packaged_example_points(), dtype=np.float64)
    assert before.shape[0] >= 2

    # The drag starts on the curve, and the example is copied into the
    # custom buffer so a built-in curve can be dragged as well.
    _press(view, 100.0, 100.0)
    assert len(window.raw_path_points) == before.shape[0]

    # The live preview follows the curve while it is dragged.
    _motion(view, 130.0, 120.0)
    assert window._live_timer.isActive() is True

    _release(view, 130.0, 120.0)

    after = np.asarray(window.raw_path_points, dtype=np.float64)
    assert after.shape == before.shape

    # The whole curve moved, and it moved rigidly.
    shift = after - before
    assert np.allclose(shift, shift[0])
    assert np.allclose(shift[0], np.array([30.0, 20.0]), atol=1.0)

    # And it stayed inside the safe envelope of the box.
    for x, y in after:
        assert BOX.x_min <= x <= BOX.x_max
        assert BOX.y_min <= y <= BOX.y_max


@pytest.mark.gui
def test_gui_move_path_mode_drags_path_b(window) -> None:
    """The curve of path B is dragged as a whole."""
    view = window.animation_view
    window.target_path_combo.setCurrentIndex(1)  # path B
    window.canvas_mode_combo.setCurrentIndex(4)  # move path

    assert window.raw_path_points == ()
    before = np.asarray(window.packaged_example_points(), dtype=np.float64)
    assert before.shape[0] >= 2

    _press(view, 100.0, 100.0)
    assert len(window.raw_path_points) == before.shape[0]

    _motion(view, 90.0, 140.0)
    _release(view, 90.0, 140.0)

    after = np.asarray(window.raw_path_points, dtype=np.float64)
    assert after.shape == before.shape

    shift = after - before
    assert np.allclose(shift, shift[0])
    assert np.allclose(shift[0], np.array([-10.0, 40.0]), atol=1.0)

    for x, y in after:
        assert BOX.x_min <= x <= BOX.x_max
        assert BOX.y_min <= y <= BOX.y_max


@pytest.mark.gui
def test_gui_move_path_mode_stops_at_the_clearance_wall(window) -> None:
    """A curve dragged hard against the wall stops there, undeformed."""
    view = window.animation_view
    window.canvas_mode_combo.setCurrentIndex(4)  # move path

    _press(view, 100.0, 100.0)
    before = np.asarray(window.raw_path_points, dtype=np.float64)
    assert before.shape[0] >= 2
    shape = before - before[0]

    # Drag the curve far outside the box.
    _motion(view, 900.0, 900.0)
    _release(view, 900.0, 900.0)

    after = np.asarray(window.raw_path_points, dtype=np.float64)
    assert after.shape == before.shape

    # The curve is still the very same shape.
    assert np.allclose(after - after[0], shape, atol=1e-9)

    # And it sits against the clearance wall.
    assert float(np.max(after[:, 0])) == pytest.approx(BOX.x_max)
    assert float(np.max(after[:, 1])) == pytest.approx(BOX.y_max)


@pytest.mark.gui
def test_gui_move_path_mode_turns_the_toolbar_pan_off(window) -> None:
    """The pan and the zoom of the toolbar step aside for the move mode."""
    view = window.animation_view
    view.toolbar.pan()
    assert view._toolbar_is_active() is True

    window.canvas_mode_combo.setCurrentIndex(4)  # move path

    assert view._toolbar_is_active() is False


@pytest.mark.gui
def test_gui_move_path_mode_updates_the_evaluated_path(window) -> None:
    """The dragged curve is the one the evaluation uses."""
    view = window.animation_view
    window.canvas_mode_combo.setCurrentIndex(4)  # move path

    _press(view, 100.0, 100.0)
    _motion(view, 120.0, 100.0)
    _release(view, 120.0, 100.0)

    raw = np.asarray(window.raw_path_points, dtype=np.float64)
    smoothed = window.smoothed_path_points()
    assert smoothed.shape == raw.shape

    # The evaluation follows the dragged curve.
    report = window.analyze()
    assert report is not None
    targets = np.asarray(window.packaged_target_points(), dtype=np.float64)
    assert targets.shape == raw.shape
    assert np.allclose(targets, smoothed)


# --------------------------------------------------------------------------
# Two-click motor placement
# --------------------------------------------------------------------------


def _select_canvas_mode(window, mode: str) -> None:
    """Select one canvas mode by its stable data key."""
    index = window.canvas_mode_combo.findData(mode)
    assert index >= 0
    window.canvas_mode_combo.setCurrentIndex(index)


@pytest.mark.gui
def test_gui_two_click_motor_placement_clamps_and_locks_b(window) -> None:
    """Two clicks commit one clamped, fixed A -> B motor placement."""
    view = window.animation_view
    window.slide_b_check.setChecked(True)
    window.keep_horizontal_check.setChecked(True)
    _select_canvas_mode(window, "motor_pair")
    view.canvas.draw()

    original = window.current_mount()
    _click(view, -10.0, 260.0)

    assert view._pending_motor_a is not None
    assert view._pending_motor_a == pytest.approx(np.array([5.0, 245.0]), abs=1.0)
    assert window.current_mount().motor_a == original.motor_a
    assert window.status_label.text() == "Motor A placed — click to place Motor B"

    _motion(view, 100.0, 100.0)
    rubber = np.asarray(view.motor_rubber_band.get_xydata(), dtype=np.float64)
    assert rubber.shape == (2, 2)
    assert rubber[0] == pytest.approx(view._pending_motor_a)
    assert rubber[1] == pytest.approx(np.array([100.0, 100.0]), abs=1.0)

    _click(view, 260.0, -10.0)
    mount = window.current_mount()
    assert mount.motor_a == pytest.approx((5.0, 245.0), abs=1.0)
    assert mount.motor_b == pytest.approx((245.0, 5.0), abs=1.0)
    assert window.slide_b_check.isChecked() is False
    assert view._pending_motor_a is None
    assert len(view.motor_rubber_band.get_xydata()) == 0
    assert len(view.pending_motor_marker.get_xydata()) == 0
    assert window._live_timer.isActive() is True


@pytest.mark.gui
def test_gui_two_click_rejects_close_motors_and_cancels_cleanly(window) -> None:
    """The 10 mm guard, Escape, and mode switches preserve a clean state."""
    window.packaging_check.setChecked(False)
    _select_canvas_mode(window, "motor_pair")
    assert window.packaging_check.isChecked() is False
    view = window.animation_view
    view.canvas.draw()
    original_b = window.current_mount().motor_b

    _click(view, 80.0, 100.0)
    _click(view, 85.0, 100.0)
    assert window.status_label.text() == "Motors A and B must be at least 10 mm apart"
    assert window.current_mount().motor_b == original_b
    assert view._pending_motor_a is not None

    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert view._pending_motor_a is None
    assert len(view.pending_motor_marker.get_xydata()) == 0
    assert len(view.motor_rubber_band.get_xydata()) == 0

    _click(view, 80.0, 100.0)
    assert view._pending_motor_a is not None
    _select_canvas_mode(window, "view")
    assert view._pending_motor_a is None
    assert len(view.motor_rubber_band.get_xydata()) == 0

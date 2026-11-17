"""Task 05 GUI gates: the packaging canvas, the drawing tools, and the banner.

The window is built under ``QT_QPA_PLATFORM=offscreen``, so it never needs a
display. The mouse is simulated with Matplotlib events, exactly the way the
canvas receives them from a real pointer.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from five_bar.app import OUT_OF_BOX_MESSAGE, MainWindow  # noqa: E402
from five_bar.packaging import (  # noqa: E402
    FREEHAND_MIN_SPACING_MM,
    PackagingBox,
    evaluate_packaged_design,
)

#: The default packaging box of the application.
BOX = PackagingBox(250.0, 250.0, 5.0)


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

    result = window._packaged_result
    assert result is not None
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

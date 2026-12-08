from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.optimizer import optimize_three_goals
from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.theme import COLORS


@pytest.fixture(scope="session")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp):
    widget = LegStudioWindow()
    widget.show()
    qapp.processEvents()
    yield widget
    widget.animation_timer.stop()
    widget.close()
    qapp.processEvents()


def event(x: float, y: float, *, button: int = 1, double: bool = False):
    return SimpleNamespace(xdata=x, ydata=y, button=button, dblclick=double, x=None, y=None, step=0)


def mount_coordinates(window: LegStudioWindow):
    mount = window.design_canvas.mount
    return mount.motor_a, mount.motor_b


def test_canvas_editor_modes_and_live_freehand_preview(window: LegStudioWindow) -> None:
    expected = (
        "View / Pan-Zoom",
        "Draw: Freehand Drag",
        "Draw: Click Waypoints",
        "Move Path (Drag Curve)",
        "Click 2 Points (Place A -> B)",
        "Move Motors (Drag A / B)",
    )
    assert tuple(window.canvas_mode_combo.itemText(i) for i in range(window.canvas_mode_combo.count())) == expected
    before = mount_coordinates(window)
    canvas = window.design_canvas
    window.canvas_mode_combo.setCurrentIndex(window.canvas_mode_combo.findData("freehand"))
    canvas._mouse_press(event(65, 30))
    canvas._mouse_move(event(80, 45))
    assert len(canvas.preview_line.get_xdata()) == 2
    canvas._mouse_move(event(100, 35))
    assert len(canvas.preview_line.get_xdata()) == 3
    # The stroke is visible before release; release closes, smooths, and grounds it.
    canvas._mouse_release(event(100, 35))
    assert len(window.paths) == 1
    assert np.min(window.paths[0].points[:, 1]) == pytest.approx(0.0)
    assert mount_coordinates(window) == before


def test_click_waypoints_has_immediate_closed_preview_and_undo(window: LegStudioWindow) -> None:
    canvas = window.design_canvas
    window.canvas_mode_combo.setCurrentIndex(window.canvas_mode_combo.findData("waypoints"))
    for point in ((60, 20), (90, 20), (80, 45)):
        canvas._mouse_press(event(*point))
        canvas._mouse_release(event(*point))
    assert len(canvas.preview_line.get_xdata()) == 4
    np.testing.assert_allclose(
        [canvas.preview_line.get_xdata()[0], canvas.preview_line.get_ydata()[0]],
        [canvas.preview_line.get_xdata()[-1], canvas.preview_line.get_ydata()[-1]],
    )
    window._undo_canvas_point()
    assert len(canvas.preview_line.get_xdata()) == 2
    canvas._mouse_press(event(75, 50))
    canvas._mouse_press(event(75, 50, double=True))
    assert len(window.paths) == 1
    assert np.min(window.paths[0].points[:, 1]) == pytest.approx(0.0)


def test_move_path_live_preview_and_ground_snap_preserve_motors(window: LegStudioWindow) -> None:
    window.paths.append(flat_walk())
    window._refresh_path_list()
    window.refresh_design()
    original = window.paths[0].points.copy()
    before = mount_coordinates(window)
    canvas = window.design_canvas
    window.canvas_mode_combo.setCurrentIndex(window.canvas_mode_combo.findData("move"))
    canvas._mouse_press(event(100, 10))
    canvas._mouse_move(event(130, 35))
    preview = window.paths[0].points
    np.testing.assert_allclose(preview[:, 0], original[:, 0] + 30.0)
    np.testing.assert_allclose(preview[:, 1], original[:, 1] + 25.0)
    assert len(canvas._path_artists[0].get_xdata()) == len(original) + 1
    assert mount_coordinates(window) == before
    canvas._mouse_release(event(130, 35))
    grounded = window.paths[0].points
    np.testing.assert_allclose(grounded[:, 0], original[:, 0] + 30.0)
    np.testing.assert_allclose(grounded[:, 1], original[:, 1])
    assert np.min(grounded[:, 1]) == pytest.approx(0.0)
    assert mount_coordinates(window) == before
    assert window.current_project().box.y_min == 0.0


def test_add_and_switch_paths_never_modify_motors(window: LegStudioWindow) -> None:
    before = mount_coordinates(window)
    window.add_preset_path()
    window.preset_combo.setCurrentText("Stair Up")
    window.add_preset_path()
    assert mount_coordinates(window) == before
    window.path_list.setCurrentRow(0)
    assert window.design_canvas.selected_path_index == 0
    window.path_list.setCurrentRow(1)
    assert window.design_canvas.selected_path_index == 1
    assert mount_coordinates(window) == before


def test_two_click_motor_preview_and_live_drag_sync_spinboxes(window: LegStudioWindow) -> None:
    canvas = window.design_canvas
    window.canvas_mode_combo.setCurrentIndex(window.canvas_mode_combo.findData("motor_pair"))
    canvas._mouse_press(event(50, 170))
    assert canvas._pending_motor_marker.get_xdata() == [50.0]
    canvas._mouse_move(event(170, 185))
    assert canvas._motor_rubber_band.get_xdata() == [50.0, 170.0]
    canvas._mouse_press(event(170, 185))
    assert (window.motor_a_x.value(), window.motor_a_y.value()) == (50.0, 170.0)
    assert (window.motor_b_x.value(), window.motor_b_y.value()) == (170.0, 185.0)

    window.canvas_mode_combo.setCurrentIndex(window.canvas_mode_combo.findData("motors"))
    canvas._mouse_press(event(50, 170))
    canvas._mouse_move(event(65, 165))
    assert window.motor_a_x.value() == pytest.approx(65.0)
    assert window.motor_a_y.value() == pytest.approx(165.0)
    assert window.motor_b_x.value() == pytest.approx(170.0)
    canvas._mouse_release(event(65, 165))


def _present_locked_results(window: LegStudioWindow) -> None:
    window.paths = [flat_walk()]
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window._refresh_path_list()
    window.refresh_design()
    project = window.current_project()
    window.results = optimize_three_goals(
        project.paths,
        project.eval_config,
        project.mechanism(),
        lock_a=True,
        lock_b=True,
        check_tolerance=False,
    )
    window._compute_engineering = lambda: None
    window.present_results()


def test_separate_full_height_diagnostic_tabs_and_goal_summary(window: LegStudioWindow) -> None:
    assert window.tabs.count() == 6
    titles = [window.tabs.tabText(index) for index in range(window.tabs.count())]
    assert "Margins" in titles and "Violations" in titles
    assert "Margins & Violations" not in titles
    assert len(window.margins_panel.figure.axes) == 2
    assert len(window.violations_panel.figure.axes) == 1
    assert window.margins_panel.toolbar is not None
    _present_locked_results(window)
    assert all(checkbox.text().count("\n") == 1 for checkbox in window.goal_checkboxes.values())
    assert "mm | μ=" in window.goal_checkboxes["balanced"].text()
    assert "Link lengths: d =" in window.summary_link_lengths_label.text()
    assert "Feasibility verdict:" in window.summary_feasibility_label.text()
    assert len(window.violations_panel.axis.patches) == 10
    assert all(patch.get_facecolor()[:3] == window.violations_panel.axis.patches[0].get_facecolor()[:3] for patch in window.violations_panel.axis.patches)
    assert window.violations_panel.axis.get_title() == "Violation terms"


def test_invalid_design_renders_red_crosses_without_modal(window: LegStudioWindow, monkeypatch) -> None:
    def forbidden_modal(*_args, **_kwargs):
        raise AssertionError("normal analysis must not open a modal dialog")

    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", forbidden_modal)
    window.paths.append(flat_walk())
    window._refresh_path_list()
    window.show_default_design.setChecked(True)
    window.refresh_design()
    markers = window.design_canvas.violation_markers
    assert len(markers.get_xdata()) > 0
    assert markers.get_marker() == "x"
    assert markers.get_color() == COLORS.ERROR
    assert "INFEASIBLE" in window.summary_feasibility_label.text()


def test_view_pan_uses_stable_pixel_delta_and_survives_refresh(window: LegStudioWindow, qapp) -> None:
    window.paths.append(flat_walk())
    window._refresh_path_list()
    window.refresh_design()
    canvas = window.design_canvas
    canvas.set_editor_mode("view")
    canvas.draw()
    qapp.processEvents()

    def display_event(x: float, y: float, button: int = 1):
        data_x, data_y = canvas.ax.transData.inverted().transform((x, y))
        return SimpleNamespace(
            xdata=float(data_x), ydata=float(data_y), button=button,
            dblclick=False, x=x, y=y, step=0,
        )

    origin_x, origin_y = 260.0, 240.0
    initial = (canvas.ax.get_xlim(), canvas.ax.get_ylim())
    width, height = float(canvas.ax.bbox.width), float(canvas.ax.bbox.height)
    canvas._mouse_press(display_event(origin_x, origin_y))
    for x, y in ((280.0, 255.0), (310.0, 275.0), (340.0, 290.0)):
        canvas._mouse_move(display_event(x, y))
        (x_min, x_max), (y_min, y_max) = initial
        expected_x = x_min - (x - origin_x) * (x_max - x_min) / width
        expected_y = y_min - (y - origin_y) * (y_max - y_min) / height
        actual_x = canvas.ax.get_xlim()
        actual_y = canvas.ax.get_ylim()
        np.testing.assert_allclose(actual_x, (expected_x, expected_x + x_max - x_min), atol=1e-9)
        np.testing.assert_allclose(actual_y, (expected_y, expected_y + y_max - y_min), atol=1e-9)

    canvas._mouse_release(display_event(340.0, 290.0))
    final = (canvas.ax.get_xlim(), canvas.ax.get_ylim())
    window.refresh_design()
    np.testing.assert_allclose(canvas.ax.get_xlim(), final[0], atol=1e-9)
    np.testing.assert_allclose(canvas.ax.get_ylim(), final[1], atol=1e-9)


def test_input_edit_invalidates_stale_optimized_results(window: LegStudioWindow) -> None:
    _present_locked_results(window)
    assert window.results
    window.preset_combo.setCurrentText("Stair Up")
    window.add_preset_path()
    assert not window.results
    assert not window.design_canvas._overlay_artists
    assert all("not run yet" in checkbox.text() for checkbox in window.goal_checkboxes.values())

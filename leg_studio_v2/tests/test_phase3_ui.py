from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.io_project import load_project, project_to_dict
from leg_studio_v2.core.optimizer import optimize_three_goals
from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.core.types import TaskPath
from leg_studio_v2.ui.app import LegStudioWindow


@pytest.fixture(scope="session")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qapp):
    widget = LegStudioWindow()
    widget.show()
    qapp.processEvents()
    yield widget
    widget.animation_timer.stop()
    widget.close()
    qapp.processEvents()


def add_flat_path(window: LegStudioWindow, *, roomy_box: bool = False) -> None:
    window.paths.append(flat_walk())
    if roomy_box:
        window.box_width.setValue(300.0)
        window.box_height.setValue(300.0)
    window._refresh_path_list()
    window.refresh_design()


def direct_results(window: LegStudioWindow):
    if not window.paths:
        add_flat_path(window, roomy_box=True)
    project = window.current_project()
    return optimize_three_goals(
        project.paths,
        project.eval_config,
        project.mechanism(),
        lock_a=True,
        lock_b=True,
    )


def test_offscreen_launch_has_three_levels_and_five_workspace_tabs(window: LegStudioWindow) -> None:
    assert window.levels.count() == 3
    assert window.tabs.count() == 5
    assert window.paths == []
    assert window.design_canvas.frame_count == 0
    assert not window.show_default_design.isChecked()
    assert "Basic" in window.levels.itemText(0)
    assert "Hardware" in window.levels.itemText(1)
    assert "Manufacturability" in window.levels.itemText(2)
    window.design_canvas.draw()
    window.diagnostics_panel.canvas.draw()
    window.measurements_panel.canvas.draw()


def test_progressive_inputs_propagate_to_project(window: LegStudioWindow) -> None:
    add_flat_path(window)
    window.preset_combo.setCurrentText("Stair Up")
    window.add_preset_path()
    window.box_width.setValue(280.0)
    window.box_height.setValue(265.0)
    window.wall_margin.setValue(12.0)
    window.motor_a_x.setValue(55.0)
    window.motor_a_y.setValue(195.0)
    window.motor_b_x.setValue(175.0)
    window.motor_b_y.setValue(195.0)
    window.a_spin.setValue(95.0)
    window.b_spin.setValue(85.0)
    window.lock_a.setChecked(True)
    window.motor_combo.setCurrentText("User-Defined Motor")
    window.custom_motor_name.setText("Test Motor")
    window.custom_motor_kv.setValue(155.0)
    window.custom_motor_size.setText("50 x 50 x 45 mm")
    window.load_mode.setCurrentIndex(1)
    window.load_min.setValue(15.0)
    window.load_max.setValue(35.0)
    window.auto_thickness.setChecked(False)
    window.thickness.setValue(5.5)
    window.material_combo.setCurrentText("PETG")
    project = window.current_project()
    assert len(project.paths) == 2
    assert project.mount.motor_a == (55.0, 195.0)
    assert project.mount.motor_b == (175.0, 195.0)
    assert project.a_mm == 95.0 and project.b_mm == 85.0 and project.lock_a
    assert project.motor.custom and project.motor.kv == 155.0
    assert project.motor.size_mm == "50 x 50 x 45 mm"
    assert window.kv_label.text() == "kV: 155.0"
    assert "50 x 50 x 45" in window.size_label.text()
    assert project.load.mode == "range" and project.load.design_load_n == 35.0
    assert project.manufacturing.thickness_mm == 5.5
    assert project.manufacturing.material == "PETG"


def test_static_dimensions_and_clean_animation_mode(window: LegStudioWindow) -> None:
    window.results = direct_results(window)
    window.present_results()
    assert window.mode_button.text() == "Switch to Animation View"
    assert all(label.get_visible() for label in window.design_canvas.bar_labels.values())
    first = window.design_canvas.current_frame
    window.set_view_mode("animation")
    assert all(not label.get_visible() for label in window.design_canvas.bar_labels.values())
    assert window.animation_timer.isActive()
    assert window.animation_timer.interval() == 50
    window._advance_animation()
    assert window.design_canvas.current_frame == (first + 1) % window.design_canvas.frame_count
    assert window.design_canvas._summary.get_visible()
    window.set_view_mode("view")
    assert not window.animation_timer.isActive()
    assert all(label.get_visible() for label in window.design_canvas.bar_labels.values())
    assert window.goal_checkboxes["balanced"].isChecked()
    window.goal_checkboxes["minimize_size"].setChecked(True)
    assert set(window.design_canvas._overlay_artists) == {"balanced", "minimize_size"}


def test_ground_snap_in_ui_keeps_motors_fixed(window: LegStudioWindow) -> None:
    add_flat_path(window)
    window.preset_combo.setCurrentText("Stair Up")
    window.add_preset_path()
    window.paths[1] = TaskPath(window.paths[1].points + np.array([0.0, 30.0]), "Raised Stair")
    mount_before = window.current_project().mount
    project = window.current_project()
    assert project.box.y_min == 0.0
    assert project.box.bottom_margin_mm == 0.0
    assert project.mount == mount_before
    window.box_height.setValue(100.0)
    window.refresh_design()
    assert "Increase box height" in window.warning_banner.text()


def test_canvas_drawing_creates_another_closed_path(window: LegStudioWindow) -> None:
    add_flat_path(window)
    points = np.array([[70.0, 50.0], [90.0, 50.0], [100.0, 70.0], [80.0, 80.0], [65.0, 65.0]])
    window.design_canvas._drawn_points = points
    window._drawing_finished()
    assert len(window.paths) == 2
    assert window.paths[-1].closed
    expected = points.copy()
    expected[:, 1] -= np.min(expected[:, 1])
    np.testing.assert_allclose(window.paths[-1].points, expected)


def test_export_triggers_write_real_files_and_project_reloads(window: LegStudioWindow, tmp_path: Path) -> None:
    window.results = direct_results(window)
    window.present_results()
    motor_outputs = window.export_motor_profiles(tmp_path / "motor")
    assert all(path.exists() for path in motor_outputs["csv"] + motor_outputs["json"])
    stl_outputs = window.export_printable_links(tmp_path / "stl")
    assert stl_outputs["link_a"].stat().st_size > 84
    assert stl_outputs["link_b"].stat().st_size > 84
    project_path = window.export_project(tmp_path / "project.json")
    before = project_to_dict(window.current_project())
    window.load_project_file(project_path)
    restored = load_project(project_path)
    assert project_to_dict(restored) == before
    assert len(window.current_project().paths) == len(before["paths"])
    assert window.current_project().optimization_results == before["optimization_results"]

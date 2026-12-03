from __future__ import annotations

import os
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.optimizer import optimize_design
from leg_studio_v2.core.packaging import BoundingBox
from leg_studio_v2.core.paths import flat_walk, stair_up
from leg_studio_v2.core.types import GOALS, TaskPath
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.theme import plot_font_size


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


def run_optimization_and_wait(window: LegStudioWindow, qapp: QApplication) -> None:
    window.run_optimization()
    deadline = time.monotonic() + 30.0
    while window.optimization_running:
        qapp.processEvents()
        if time.monotonic() > deadline:
            pytest.fail("optimization worker did not finish")
        time.sleep(0.001)
    qapp.processEvents()


def add_path(window: LegStudioWindow, path: TaskPath) -> None:
    window.paths.append(path)
    window._refresh_path_list()
    window.refresh_design()


def shifted_path(index: int) -> TaskPath:
    points = flat_walk().points.copy()
    points[:, 0] += 4.0 * index
    return TaskPath(points, f"Stored Path {index + 1}")


def install_locked_results(window: LegStudioWindow, monkeypatch) -> dict[str, list[str]]:
    calls: dict[str, list[str]] = {"paths": []}

    def fake_optimize(paths, config, initial, **kwargs):
        calls["paths"].append([path.name for path in paths])
        return {
            goal: optimize_design(
                paths,
                config,
                initial,
                goal=goal,
                lock_a=True,
                lock_b=True,
                check_tolerance=False,
            )
            for goal in GOALS
        }

    monkeypatch.setattr("leg_studio_v2.ui.app.optimize_three_goals", fake_optimize)
    monkeypatch.setattr(window, "_compute_engineering", lambda: None)
    return calls


def test_box_is_origin_locked_and_motor_wall_violations_are_visible(window: LegStudioWindow) -> None:
    add_path(window, flat_walk())
    initial_box = window.current_project().box
    assert (initial_box.x_min, initial_box.x_max, initial_box.y_min, initial_box.y_max) == (0.0, 240.0, 0.0, 240.0)
    assert initial_box.clearance_bounds == (10.0, 230.0, 0.0, 230.0)

    window.motor_b_x.setValue(225.0)  # Larger d, but still inside the clearance region.
    project = window.current_project()
    assert project.mount.distance == pytest.approx(145.0)
    assert (project.box.x_min, project.box.x_max) == (0.0, 240.0)
    x_limits = window.design_canvas.ax.get_xlim()
    assert x_limits[0] <= -12.0 and x_limits[1] >= 252.0
    assert window.design_canvas.ax.get_ylim() == pytest.approx((-12.0, 252.0))
    assert window.design_canvas._box_artist.get_x() == 0.0
    assert window.design_canvas._box_artist.get_width() == 240.0

    window.motor_b_x.setValue(250.0)
    assert "box_wall" in window.warning_banner.text()
    assert "box_wall" in window.design_canvas._status.get_text()
    markers = window.design_canvas.violation_markers
    assert [250.0] in np.asarray(markers.get_xdata()).reshape(-1, 1).tolist()
    assert window.current_project().box.x_min == 0.0
    assert window.current_project().box.x_max == 240.0

    window.motor_a_x.setValue(5.0)
    assert np.count_nonzero(np.asarray(window.design_canvas.violation_markers.get_xdata()) == 5.0) == 1
    assert BoundingBox(width_mm=400.0, x_center_mm=999.0, y_min_mm=50.0).x_min == 0.0


def test_goal_checkboxes_are_the_single_source_of_canvas_truth(
    window: LegStudioWindow, qapp: QApplication, monkeypatch
) -> None:
    add_path(window, flat_walk())
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    install_locked_results(window, monkeypatch)
    run_optimization_and_wait(window, qapp)

    assert window.goal_selector.currentText() == "balanced"
    assert window.goal_checkboxes["balanced"].isChecked()
    assert sum(box.isChecked() for box in window.goal_checkboxes.values()) == 1
    assert window.design_canvas.linkage_visible
    assert not window.design_canvas._overlay_artists
    assert window.active_display_report.goal == "balanced"

    window.goal_checkboxes["balanced"].setChecked(False)
    assert not window.design_canvas.linkage_visible
    assert not window.design_canvas._overlay_artists
    assert all(len(artist.get_xdata()) == 0 for artist in window.design_canvas._bar_artists)

    window.goal_checkboxes["minimize_size"].setChecked(True)
    window.goal_checkboxes["maximize_robustness"].setChecked(True)
    assert window.goal_selector.currentText() == "minimize_size"
    assert set(window.design_canvas._overlay_artists) == {"minimize_size", "maximize_robustness"}
    assert not window.design_canvas.linkage_visible
    assert window.active_display_report.goal == "minimize_size"
    assert window.active_display_report.reports[0] is window.design_canvas.reports[0]

    window.goal_selector.setCurrentText("balanced")
    assert window.goal_checkboxes["balanced"].isChecked()
    assert set(window.design_canvas._overlay_artists) == set(GOALS)


def test_three_path_cap_checked_optimization_and_unchecked_walk_preview(
    window: LegStudioWindow, qapp: QApplication, monkeypatch
) -> None:
    for index in range(4):
        add_path(window, shifted_path(index))
    assert window.checked_path_indices() == (0, 1, 2)
    assert window.path_list.item(3).checkState() == Qt.Unchecked

    window.path_list.item(3).setCheckState(Qt.Checked)
    assert window.path_list.item(3).checkState() == Qt.Unchecked
    assert window.path_selection_hint.text() == "Up to 3 paths can be selected for simultaneous optimization."

    calls = install_locked_results(window, monkeypatch)
    run_optimization_and_wait(window, qapp)
    assert calls["paths"] == [["Stored Path 1", "Stored Path 2", "Stored Path 3"]]
    assert window.walk_path_selector.count() == 4

    window.walk_path_selector.setCurrentIndex(3)
    assert len(calls["paths"]) == 1  # Preview never invokes optimization again.
    assert window.walk_path_index == 3
    assert window.design_canvas.active_path_index == 3
    assert window.design_canvas.reports[0].path_name == "Stored Path 4"
    assert window.design_canvas._path_artists[3].get_linewidth() == pytest.approx(2.8)
    assert window.design_canvas._path_artists[3].get_linestyle() == "-"
    assert all(artist.get_linestyle() == "--" for artist in window.design_canvas._path_artists[:3])
    assert window.pose_slider.maximum() == window.design_canvas.reports[0].n_samples - 1


def test_animation_play_pause_and_fractional_speed_steps(window: LegStudioWindow, qapp: QApplication, monkeypatch) -> None:
    add_path(window, flat_walk())
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    install_locked_results(window, monkeypatch)
    run_optimization_and_wait(window, qapp)

    assert [window.speed_combo.itemText(i) for i in range(window.speed_combo.count())] == [
        "0.25x", "0.5x", "1.0x", "1.5x", "2.0x"
    ]
    assert window.speed_combo.currentText() == "1.0x"
    assert window.animation_timer.interval() == 50
    window.set_view_mode("animation")
    assert window.play_pause_button.isChecked()
    assert window.play_pause_button.text() == "Pause"
    assert window.animation_timer.isActive()
    assert all(not label.get_visible() for label in window.design_canvas.bar_labels.values())

    window.design_pose_changed(0)
    window.speed_combo.setCurrentText("0.25x")
    for _ in range(3):
        window._advance_animation()
        assert window.design_canvas.current_frame == 0
    window._advance_animation()
    assert window.design_canvas.current_frame == 1
    window.speed_combo.setCurrentText("2.0x")
    window._advance_animation()
    assert window.design_canvas.current_frame == 3

    window.play_pause_button.setChecked(False)
    assert not window.animation_timer.isActive()
    assert window.play_pause_button.text() == "Play"
    window.set_view_mode("view")
    assert all(label.get_visible() for label in window.design_canvas.bar_labels.values())


def test_inside_legend_and_summary_use_otherwise_dead_canvas_space(window: LegStudioWindow) -> None:
    add_path(window, stair_up())
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window.show_default_design.setChecked(True)
    canvas = window.design_canvas
    legend = canvas.ax.get_legend()
    assert all(text.get_fontsize() < plot_font_size("legend") for text in legend.get_texts())
    assert legend.handlelength == pytest.approx(1.8)
    assert legend.markerscale == pytest.approx(1.0)
    assert legend.labelspacing == pytest.approx(0.35)
    assert legend.get_frame().get_alpha() == pytest.approx(0.88)
    assert canvas.ax.get_position().width * canvas.ax.get_position().height >= 0.75
    canvas.draw()
    renderer = canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer)
    summary_box = canvas._summary.get_window_extent(renderer)
    for bounds in (legend_box, summary_box):
        assert bounds.x0 >= canvas.ax.bbox.x0 - 1.0
        assert bounds.x1 <= canvas.ax.bbox.x1 + 1.0
        assert bounds.y0 >= canvas.ax.bbox.y0 - 1.0
        assert bounds.y1 <= canvas.ax.bbox.y1 + 1.0
    assert not legend_box.overlaps(summary_box)

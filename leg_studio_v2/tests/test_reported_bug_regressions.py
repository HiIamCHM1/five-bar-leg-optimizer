from __future__ import annotations

from dataclasses import replace
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.evaluator import verify_paths
from leg_studio_v2.core.optimizer import optimize_design, optimize_three_goals
from leg_studio_v2.core.packaging import BoundingBox, MotorMount, measure_packaging
from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.core.types import EvalConfig, MechanismParams, TaskPath
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.canvas import MAX_ZOOM_SPAN_MM, MIN_ZOOM_SPAN_MM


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


def wait_for_optimization(window: LegStudioWindow, qapp: QApplication) -> None:
    deadline = time.monotonic() + 30.0
    while window.optimization_running:
        qapp.processEvents()
        if time.monotonic() > deadline:
            pytest.fail("optimization worker did not finish")
        time.sleep(0.001)
    qapp.processEvents()


def add_flat(window: LegStudioWindow, *, roomy: bool = True) -> None:
    window.paths.append(flat_walk())
    if roomy:
        window.box_width.setValue(300.0)
        window.box_height.setValue(300.0)
    window._refresh_path_list()
    window.refresh_design()


def reference(a: float = 70.0, b: float = 160.0) -> MechanismParams:
    mount = MotorMount()
    return MechanismParams(mount.distance, a, b, mount.motor_a, mount.motor_b)


def test_background_progress_sequence_and_completion_state(window, qapp, monkeypatch) -> None:
    add_flat(window)
    window.lock_a.setChecked(True)
    window.lock_b.setChecked(True)
    monkeypatch.setattr(window, "_compute_engineering", lambda: None)
    messages: list[str] = []
    original = window._set_optimization_status

    def record(message: str) -> None:
        messages.append(message)
        original(message)

    monkeypatch.setattr(window, "_set_optimization_status", record)
    window.run_optimization()
    assert window.optimization_running
    assert not window.run_button.isEnabled()
    assert window.run_button.text() == "Optimizing..."
    wait_for_optimization(window, qapp)

    for stage in (
        "Optimizing 1/3: Minimize Size...",
        "Optimizing 2/3: Balanced...",
        "Optimizing 3/3: Maximize Robustness...",
    ):
        assert stage in messages
    assert any(message.startswith("Done: 3 goals finished in ") for message in messages)
    assert window.run_button.isEnabled()
    assert window.run_button.text() == "Run 3-Goal Optimize"
    assert window.optimization_status_label.text().startswith("Done: 3 goals finished in ")
    assert window.statusBar().currentMessage() == window.optimization_status_label.text()
    window.levels.setCurrentIndex(2)
    qapp.processEvents()
    assert window.optimization_status_label.isVisible()


def test_hard_box_wall_has_zero_summary_contradiction_and_exact_params(window, qapp, monkeypatch) -> None:
    add_flat(window, roomy=False)
    window.box_height.setValue(100.0)
    window.a_spin.setValue(70.1234)
    window.b_spin.setValue(160.4321)
    window.lock_a.setChecked(True)
    window.lock_b.setChecked(True)
    monkeypatch.setattr(window, "_compute_engineering", lambda: None)
    window.run_optimization()
    wait_for_optimization(window, qapp)

    result = window.results["balanced"]
    violation_report = window.violations_panel._selected_report()
    assert violation_report.violations["box_wall"] > 0.0
    assert violation_report.box_wall_violation_count > 0
    assert not result.verified_report.strictly_feasible
    assert "Feasibility verdict: INFEASIBLE" in window.summary_feasibility_label.text()
    assert "Feasibility = INFEASIBLE" in window.design_canvas._summary.get_text()
    assert window.active_display_params is result.params
    assert window.current_project().mechanism().a == result.params.a
    assert window.current_project().mechanism().b == result.params.b

    feasible = optimize_design(
        [flat_walk()],
        EvalConfig(packaging_box=BoundingBox(width_mm=300.0, height_mm=300.0)),
        reference(),
        lock_a=True,
        lock_b=True,
        check_tolerance=False,
    )
    assert feasible.success
    verified = verify_paths(
        feasible.params,
        [flat_walk()],
        EvalConfig(packaging_box=BoundingBox(width_mm=300.0, height_mm=300.0)),
    )
    path_report = verified.reports[0]
    box = BoundingBox(width_mm=300.0, height_mm=300.0)
    points = np.concatenate(
        (
            path_report.knee_left,
            path_report.knee_right,
            path_report.p_target,
            np.asarray((feasible.params.motor_a, feasible.params.motor_b)),
        )
    )
    assert measure_packaging(points, box).violation_count == 0
    x_low, x_high, y_low, y_high = box.clearance_bounds
    assert np.all(points[:, 0] >= x_low) and np.all(points[:, 0] <= x_high)
    assert np.all(points[:, 1] >= y_low) and np.all(points[:, 1] <= y_high)


def test_dense_only_wall_violation_overrides_coarse_feasible(window, monkeypatch) -> None:
    path = TaskPath(
        np.array([[110.0, 1.4], [110.0, -1.0], [110.0, 0.0], [100.0, 0.0]]),
        "Dense Wall Case",
    )
    config = EvalConfig(packaging_box=BoundingBox(width_mm=300.0, height_mm=300.0))
    exact_a = 70.12345678901234
    exact_b = 160.12345678901234
    result = optimize_design(
        [path], config, reference(exact_a, exact_b), lock_a=True, lock_b=True, check_tolerance=False
    )
    assert result.found_feasible
    assert result.report.violations["box_wall"] == 0.0
    assert not result.verified_feasible and not result.success
    assert result.verified_report.violations["box_wall"] > 0.0

    window.paths = [path]
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window._refresh_path_list()
    window.results = {"balanced": result}
    window.optimized_path_indices = {0}
    monkeypatch.setattr(window, "_compute_engineering", lambda: None)
    window.present_results()
    assert window.violations_panel._selected_report().violations["box_wall"] > 0.0
    assert "Feasibility verdict: INFEASIBLE" in window.summary_feasibility_label.text()
    assert "box_wall" in window.summary_feasibility_label.text()
    assert window.active_display_params.a.hex() == exact_a.hex()
    assert window.active_display_params.b.hex() == exact_b.hex()
    assert window.a_spin.value() != exact_a
    assert window.current_project().mechanism().a.hex() == exact_a.hex()
    assert window.current_project().mechanism().b.hex() == exact_b.hex()


def test_only_checked_paths_are_optimized_and_preview_auto_switches(window, qapp, monkeypatch) -> None:
    for index in range(3):
        points = flat_walk().points.copy()
        points[:, 0] += 3.0 * index
        window.paths.append(TaskPath(points, f"Path {index + 1}"))
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window._refresh_path_list()
    window.path_list.item(2).setCheckState(Qt.Unchecked)
    window.walk_path_selector.setCurrentIndex(2)
    window.lock_a.setChecked(True)
    window.lock_b.setChecked(True)
    monkeypatch.setattr(window, "_compute_engineering", lambda: None)
    received: list[tuple[str, ...]] = []

    def capture(paths, config, initial, **kwargs):
        received.append(tuple(path.name for path in paths))
        return optimize_three_goals(paths, config, initial, **kwargs)

    monkeypatch.setattr("leg_studio_v2.ui.app.optimize_three_goals", capture)
    window.run_optimization()
    wait_for_optimization(window, qapp)

    assert received == [("Path 1", "Path 2")]
    assert all(
        tuple(item.path_name for item in result.verified_report.reports) == ("Path 1", "Path 2")
        for result in window.results.values()
    )
    assert window.walk_path_index == 0
    assert window.walk_path_selector.currentText() == "Path 1"
    assert window.active_display_report.reports[0].path_name == "Path 1"
    window.walk_path_selector.setCurrentIndex(2)
    assert window.walk_path_index == 2
    assert window.active_display_report.reports[0].path_name == "Path 3"


def test_infeasible_single_and_multi_goal_rendering_parity(window, qapp, monkeypatch) -> None:
    add_flat(window)
    window.eval_config = replace(window.eval_config, mu1_min=0.9, mu2_min=0.9)
    window.lock_a.setChecked(True)
    window.lock_b.setChecked(True)
    monkeypatch.setattr(window, "_compute_engineering", lambda: None)
    window.run_optimization()
    wait_for_optimization(window, qapp)

    result = window.results["balanced"]
    assert result.verified_report.reports[0].valid[0]
    assert "margin" in result.verified_report.rejection_reasons
    assert window.design_canvas.linkage_visible
    single = [np.asarray(artist.get_xydata()).copy() for artist in window.design_canvas._bar_artists]
    assert all(points.shape == (2, 2) for points in single)
    status = window.design_canvas._status.get_text()
    assert "INFEASIBLE on Flat Walk" in status
    assert "margin below threshold" in status
    assert "showing best candidate" in status

    window.goal_checkboxes["minimize_size"].setChecked(True)
    overlays = window.design_canvas._overlay_artists
    assert set(overlays) == {"balanced", "minimize_size"}
    for artists in overlays.values():
        assert all(len(artist.get_xdata()) == 2 for artist in artists)
    for original, overlay in zip(single, overlays["balanced"]):
        np.testing.assert_allclose(np.asarray(overlay.get_xydata()), original)
    assert "margin below threshold" in window.design_canvas._status.get_text()


def test_all_three_goal_overlays_advance_on_play_and_pose_slider(window, monkeypatch) -> None:
    add_flat(window)
    window.lock_a.setChecked(True)
    window.lock_b.setChecked(True)
    monkeypatch.setattr(window, "_compute_engineering", lambda: None)
    project = window.current_project()
    window.results = optimize_three_goals(
        (window.paths[0],),
        project.eval_config,
        project.mechanism(),
        lock_a=True,
        lock_b=True,
        check_tolerance=False,
    )
    window.optimized_path_indices = {0}
    window.present_results()
    window.goal_checkboxes["minimize_size"].setChecked(True)
    window.goal_checkboxes["maximize_robustness"].setChecked(True)
    canvas = window.design_canvas
    assert set(canvas._overlay_artists) == {"minimize_size", "balanced", "maximize_robustness"}
    before = {
        goal: [np.asarray(artist.get_xydata()).copy() for artist in artists]
        for goal, artists in canvas._overlay_artists.items()
    }

    window.play_pause_button.click()
    assert canvas.mode == "animation"
    assert window.animation_timer.isActive()
    assert window.play_pause_button.text() == "Pause"
    window.speed_combo.setCurrentText("2.0x")
    window._advance_animation()
    assert canvas.current_frame == 2
    for goal, artists in canvas._overlay_artists.items():
        assert all(len(artist.get_xdata()) == 2 for artist in artists)
        assert any(
            not np.allclose(np.asarray(artist.get_xydata()), old)
            for artist, old in zip(artists, before[goal])
        )

    at_two = [np.asarray(artist.get_xydata()).copy() for artist in canvas._overlay_artists["balanced"]]
    window.pose_slider.setValue(5)
    assert canvas.current_frame == 5
    assert any(
        not np.allclose(np.asarray(artist.get_xydata()), old)
        for artist, old in zip(canvas._overlay_artists["balanced"], at_two)
    )
    window.play_pause_button.setChecked(False)
    assert not window.animation_timer.isActive()


def test_canvas_zoom_is_clamped_in_both_directions(window) -> None:
    canvas = window.design_canvas

    def scroll(step: int) -> None:
        x_min, x_max = canvas.ax.get_xlim()
        y_min, y_max = canvas.ax.get_ylim()
        canvas._mouse_scroll(
            SimpleNamespace(
                xdata=(x_min + x_max) / 2.0,
                ydata=(y_min + y_max) / 2.0,
                step=step,
            )
        )

    for _ in range(100):
        scroll(-1)
    assert canvas.ax.get_xlim()[1] - canvas.ax.get_xlim()[0] == pytest.approx(MAX_ZOOM_SPAN_MM)
    assert canvas.ax.get_ylim()[1] - canvas.ax.get_ylim()[0] == pytest.approx(MAX_ZOOM_SPAN_MM)
    for axis in (canvas.ax.xaxis, canvas.ax.yaxis):
        assert len(axis.get_major_locator().tick_values(*axis.get_view_interval())) < 1000

    for _ in range(200):
        scroll(1)
    assert canvas.ax.get_xlim()[1] - canvas.ax.get_xlim()[0] == pytest.approx(MIN_ZOOM_SPAN_MM)
    assert canvas.ax.get_ylim()[1] - canvas.ax.get_ylim()[0] == pytest.approx(MIN_ZOOM_SPAN_MM)

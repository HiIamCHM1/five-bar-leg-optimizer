"""Regression tests for ViolationsPanel pose-plot stability, stepper, and CSV export."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.patches import Circle
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.evaluator import (
    FAILED_FRAME_CSV_COLUMNS,
    evaluate_paths,
    export_failed_frames_csv,
    extract_failed_frames,
    verify_paths,
)
from leg_studio_v2.core.packaging import BoundingBox
from leg_studio_v2.core.types import (
    VIOLATION_KEYS,
    EvalConfig,
    MechanismParams,
    OptimizationResult,
    TaskPath,
)
from leg_studio_v2.ui.panels import ViolationsPanel


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_ellipse_path(name: str, cx: float, cy: float, rx: float, ry: float, n: int = 36) -> TaskPath:
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pts = np.column_stack((cx + rx * np.cos(theta), cy + ry * np.sin(theta)))
    return TaskPath(pts, name=name)


def _build_result(
    goal: str,
    params: MechanismParams,
    paths: list[TaskPath],
    config: EvalConfig,
) -> OptimizationResult:
    coarse = evaluate_paths(params, paths, config, goal=goal)
    dense = verify_paths(params, paths, config, goal=goal)
    return OptimizationResult(
        goal=goal,
        success=dense.strictly_feasible,
        found_feasible=coarse.strictly_feasible,
        verified_feasible=dense.strictly_feasible,
        params=params,
        objective=coarse.objective,
        report=coarse,
        verified_report=dense,
        n_evaluations=4,
        runtime_s=0.01,
        lock_a=False,
        lock_b=False,
    )


def _make_mixed_fixture() -> tuple[dict[str, OptimizationResult], EvalConfig]:
    """Create two goals (reach failure & box_wall failure) across two paths."""
    box = BoundingBox(width_mm=200.0, height_mm=200.0, wall_margin_mm=5.0)
    config = EvalConfig(packaging_box=box, sample_spacing_mm=10.0, verify_density_factor=2.0, mu1_min=0.15, mu2_min=0.15)
    motor_a = (70.0, 175.0)
    motor_b = (130.0, 175.0)
    d = 60.0

    path_walk = _make_ellipse_path("Walk", 100.0, 35.0, 55.0, 20.0)
    path_step = _make_ellipse_path("Step", 115.0, 45.0, 65.0, 28.0)
    paths = [path_walk, path_step]

    # Short links -> guaranteed reach failures on far points.
    params_reach = MechanismParams(d, 50.0, 100.0, motor_a, motor_b)
    # Long links -> knees protrude outside the 200x200 packaging box -> guaranteed box_wall failures.
    params_box = MechanismParams(d, 115.0, 145.0, motor_a, motor_b)

    results = {
        "minimize_size": _build_result("minimize_size", params_reach, paths, config),
        "balanced": _build_result("balanced", params_box, paths, config),
    }
    assert results["minimize_size"].verified_report.violations["reach"] > 0.0
    assert results["balanced"].verified_report.violations["box_wall"] > 0.0
    return results, config


def test_violations_pose_plot_never_shrinks_across_repeated_switches(qapp: QApplication) -> None:
    """Switching goals/paths 12+ times must keep ax_pose geometry constant and ylim bounded."""
    results, config = _make_mixed_fixture()
    panel = ViolationsPanel()
    panel.resize(1100, 680)
    panel.set_results(results, "minimize_size", config)
    qapp.processEvents()

    assert not panel.figure.get_tight_layout()
    assert not panel.snapshot_figure.get_tight_layout()

    # Force an initial synchronous draw so Matplotlib computes final axes positions.
    panel.snapshot_canvas.draw()
    panel.canvas.draw()

    baseline_pos = panel.ax_pose.get_position()
    baseline_w = float(baseline_pos.width)
    baseline_h = float(baseline_pos.height)
    assert baseline_w > 0.4
    assert baseline_h > 0.4

    # Verify x-axis labels on violation bar chart are right-aligned & rotated cleanly.
    x_labels = panel.axis.get_xticklabels()
    assert [lbl.get_text() for lbl in x_labels] == list(VIOLATION_KEYS)
    for lbl in x_labels:
        assert lbl.get_horizontalalignment() == "right"
        assert 30.0 <= lbl.get_rotation() <= 38.0

    max_allowed_yspan = 3.0 * config.packaging_box.height_mm
    goal_order = ("minimize_size", "balanced")
    path_order = ("Walk", "Step")

    for step in range(14):
        goal = goal_order[step % len(goal_order)]
        path_name = path_order[(step // 2) % len(path_order)]
        panel.goal_combo.setCurrentText(goal)
        panel.path_combo.setCurrentText(path_name)
        qapp.processEvents()
        panel.snapshot_canvas.draw()

        pos = panel.ax_pose.get_position()
        assert math.isclose(float(pos.width), baseline_w, abs_tol=1e-3)
        assert math.isclose(float(pos.height), baseline_h, abs_tol=1e-3)

        y0, y1 = panel.ax_pose.get_ylim()
        assert np.isfinite(y0) and np.isfinite(y1)
        assert (y1 - y0) <= max_allowed_yspan

    # Verify reach failure draws at least one dashed reach-limit Circle patch.
    panel.goal_combo.setCurrentText("minimize_size")
    panel.path_combo.setCurrentText("Walk")
    qapp.processEvents()
    reach_row = next(i for i, d in enumerate(panel.violation_details) if d.key == "reach")
    panel._on_detail_row_clicked(reach_row, 0)
    qapp.processEvents()
    circles = [p for p in panel.ax_pose.patches if isinstance(p, Circle)]
    assert len(circles) >= 1


def test_failed_frame_extraction_stepper_and_csv_export(qapp: QApplication, tmp_path: Path) -> None:
    """Confirm only failed frames are returned, stepper cycles accurately, and CSV export matches."""
    results, config = _make_mixed_fixture()

    # 1. Core extraction on reach-failing path
    res_reach = results["minimize_size"]
    report_reach = res_reach.verified_report.reports[0]
    all_failed = extract_failed_frames(res_reach.params, report_reach, config, violation_type="all")
    reach_only = extract_failed_frames(res_reach.params, report_reach, config, violation_type="reach")

    assert len(all_failed) > 0
    assert len(all_failed) <= report_reach.n_samples
    assert [r.frame_index for r in all_failed] == sorted(r.frame_index for r in all_failed)
    assert all(len(r.violation_types) > 0 for r in all_failed)
    assert len(reach_only) > 0
    assert all("reach" in r.violation_types and r.reach_overshoot_mm > 0.0 for r in reach_only)
    # Unreachable frames must report None for mu1, mu2, and knee_above_foot_mm.
    assert any(r.mu1 is None and r.mu2 is None and r.knee_above_foot_mm is None for r in reach_only)

    # 2. Core extraction on box_wall-failing path
    res_box = results["balanced"]
    report_box = res_box.verified_report.reports[0]
    box_only = extract_failed_frames(res_box.params, report_box, config, violation_type="box_wall")
    assert len(box_only) > 0
    assert all("box_wall" in r.violation_types and r.box_wall_overshoot_mm > 0.0 for r in box_only)

    # 3. Panel stepper & jump signal on currently inspected frame
    panel = ViolationsPanel()
    panel.set_results(results, "balanced", config)
    qapp.processEvents()

    box_row = next(i for i, d in enumerate(panel.violation_details) if d.key == "box_wall")
    panel._on_detail_row_clicked(box_row, 0)
    qapp.processEvents()

    assert len(panel.failed_frames) == len(box_only)
    assert panel.prev_failed_button.isEnabled()
    assert panel.next_failed_button.isEnabled()
    assert panel.export_csv_button.isEnabled()

    start_frame = panel.current_failed_frame()
    assert start_frame is not None
    assert start_frame.frame_index == panel.violation_details[box_row].worst_frame
    assert f"Frame #{start_frame.frame_index}" in panel.stepper_status_label.text()

    if len(panel.failed_frames) > 1:
        panel.next_failed_button.click()
        qapp.processEvents()
        next_frame = panel.current_failed_frame()
        assert next_frame is not None
        assert next_frame.frame_index != start_frame.frame_index

        jumped: list[tuple[str, str, int]] = []
        panel.jump_to_frame_requested.connect(lambda g, p, f: jumped.append((g, p, f)))
        panel.jump_button.click()
        assert jumped == [("balanced", "Walk", next_frame.frame_index)]

        panel.prev_failed_button.click()
        qapp.processEvents()
        assert panel.current_failed_frame().frame_index == start_frame.frame_index

    # 4. CSV export on both box_wall (valid IK) and reach (unreachable IK)
    box_csv = tmp_path / "box_wall_failed.csv"
    written_box = panel.export_failed_frames_to_csv(str(box_csv))
    assert written_box == len(box_only)
    with box_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == FAILED_FRAME_CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == len(box_only)
    assert int(rows[0]["frame_index"]) == box_only[0].frame_index
    assert "box_wall" in rows[0]["violation_types"]
    assert float(rows[0]["box_wall_overshoot_mm"]) > 0.0

    reach_csv = tmp_path / "reach_failed.csv"
    written_reach = export_failed_frames_csv(reach_csv, reach_only)
    assert written_reach == len(reach_only)
    with reach_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == FAILED_FRAME_CSV_COLUMNS
        reach_rows = list(reader)
    assert len(reach_rows) == len(reach_only)
    # Unreachable rows have empty strings for unavailable fields and finite numbers for reach overshoot.
    assert any(r["mu1"] == "" and r["mu2"] == "" and float(r["reach_overshoot_mm"]) > 0.0 for r in reach_rows)

    # 5. Feasible path disables stepper & CSV export and displays passing status
    roomy_box = BoundingBox(width_mm=300.0, height_mm=300.0, wall_margin_mm=5.0)
    feasible_cfg = EvalConfig(packaging_box=roomy_box, sample_spacing_mm=12.0, verify_density_factor=2.0, mu1_min=0.05, mu2_min=0.05)
    feasible_params = MechanismParams(60.0, 90.0, 125.0, (120.0, 220.0), (180.0, 220.0))
    feasible_path = _make_ellipse_path("Easy", 150.0, 60.0, 30.0, 15.0)
    feasible_res = _build_result("balanced", feasible_params, [feasible_path], feasible_cfg)
    assert feasible_res.verified_report.strictly_feasible

    panel.set_results({"balanced": feasible_res}, "balanced", feasible_cfg)
    qapp.processEvents()
    assert panel.failed_frames == []
    assert not panel.prev_failed_button.isEnabled()
    assert not panel.next_failed_button.isEnabled()
    assert not panel.export_csv_button.isEnabled()
    assert "0 failed frames" in panel.stepper_status_label.text()

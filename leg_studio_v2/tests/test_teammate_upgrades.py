"""Regression tests for the 5-area engineering & UX upgrade pack."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from leg_studio_v2.cad_export import (
    CAD_FORMAT_STL_MERGED,
    CAD_SCOPE_LINKS_ONLY,
    build_assembly_parts,
    export_cad,
)
from leg_studio_v2.core.evaluator import (
    check_fabrication_tolerance,
    evaluate_paths,
    extract_violation_details,
    verify_paths,
)
from leg_studio_v2.core.io_project import LoadSpec, ManufacturingSpec
from leg_studio_v2.core.packaging import BoundingBox, MotorMount
from leg_studio_v2.core.paths import flat_walk, snap_path_to_ground
from leg_studio_v2.core.types import EvalConfig, MechanismParams, OptimizationResult, TaskPath
from leg_studio_v2.engineering.assembly import build_assembly_geometry, dimensions_from_context
from leg_studio_v2.engineering.libraries import load_hardware_library, load_material_library
from leg_studio_v2.engineering.motor_control import generate_multi_speed
from leg_studio_v2.engineering.structural import (
    analyze_structure,
    select_metric_fastener,
)
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.opengl_assembly import CAMERA_PRESETS
from leg_studio_v2.ui.simulator import MotorAngleDial


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    return app if app is not None else QApplication([])


@pytest.fixture()
def window(qapp: QApplication):
    win = LegStudioWindow()
    yield win
    win.animation_timer.stop()
    win.export_panel.simulation_timer.stop()
    if win._level3_refresh_timer.isActive():
        win._level3_refresh_timer.stop()
    win.close()


def _wait_debounce(window: LegStudioWindow, qapp: QApplication, timeout_s: float = 1.0) -> None:
    deadline = time.monotonic() + timeout_s
    while window._level3_refresh_timer.isActive() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()


def _seed_feasible_window(window: LegStudioWindow, qapp: QApplication) -> LegStudioWindow:
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window.add_preset_path()
    project = window.current_project()
    params = MechanismParams(
        project.mount.distance,
        70.0,
        160.0,
        project.mount.motor_a,
        project.mount.motor_b,
    )
    coarse = evaluate_paths(params, project.paths, project.eval_config, goal="balanced")
    dense = verify_paths(params, project.paths, project.eval_config, goal="balanced")
    assert dense.strictly_feasible
    tol = check_fabrication_tolerance(params, project.paths, project.eval_config)
    result = OptimizationResult(
        goal="balanced",
        success=True,
        found_feasible=coarse.feasible,
        verified_feasible=dense.strictly_feasible,
        params=params,
        objective=coarse.objective,
        report=coarse,
        verified_report=dense,
        n_evaluations=10,
        runtime_s=0.05,
        lock_a=False,
        lock_b=False,
        tolerance=tol,
    )
    window.results = {"balanced": result}
    window.optimized_path_indices = {0}
    window.present_results()
    qapp.processEvents()
    return window


# ---------------------------------------------------------------------------
# 1. Violations tab diagnostics, exact worst frame/point, 2D snapshot & jump
# ---------------------------------------------------------------------------


def test_violations_diagnostics_exact_worst_frame_and_jump(
    window: LegStudioWindow, qapp: QApplication
) -> None:
    """Infeasible design with reach + margin violations reports exact worst frame & jumps cleanly."""
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window.add_preset_path()
    project = window.current_project()

    # Deliberately short links so far-end foot points exceed reach (a + b = 190 mm) and drop margin.
    infeasible_params = MechanismParams(
        project.mount.distance,
        55.0,
        135.0,
        project.mount.motor_a,
        project.mount.motor_b,
    )
    cfg = EvalConfig(packaging_box=project.box, mu1_min=0.25, mu2_min=0.25)
    coarse = evaluate_paths(infeasible_params, project.paths, cfg, goal="balanced")
    dense = verify_paths(infeasible_params, project.paths, cfg, goal="balanced")
    assert not dense.strictly_feasible
    path_report = dense.reports[0]
    assert path_report.violations["reach"] > 0.0
    assert path_report.violations["margin"] > 0.0

    details = extract_violation_details(infeasible_params, path_report, cfg)
    by_key = {d.key: d for d in details}
    assert "reach" in by_key
    assert "margin" in by_key

    # Independently verify the exact worst reach frame & coordinates.
    samples = path_report.p_target
    d_left = np.hypot(samples[:, 0] - infeasible_params.base_left[0], samples[:, 1] - infeasible_params.base_left[1])
    d_right = np.hypot(samples[:, 0] - infeasible_params.base_right[0], samples[:, 1] - infeasible_params.base_right[1])
    reach_err = (
        np.maximum(0.0, d_left - (infeasible_params.a + infeasible_params.b))
        + np.maximum(0.0, d_right - (infeasible_params.a + infeasible_params.b))
    )
    expected_reach_frame = int(np.argmax(reach_err))
    assert by_key["reach"].worst_frame == expected_reach_frame
    assert by_key["reach"].foot_xy == pytest.approx(
        (float(samples[expected_reach_frame, 0]), float(samples[expected_reach_frame, 1])),
        abs=1e-6,
    )
    assert by_key["reach"].unit == "mm"

    # Independently verify the exact worst margin frame.
    valid = path_report.valid
    margin_err = np.zeros(path_report.n_samples)
    margin_err[valid] = np.maximum(0.0, cfg.mu1_min - path_report.mu1[valid]) + np.maximum(
        0.0, cfg.mu2_min - path_report.mu2[valid]
    )
    expected_margin_frame = int(np.argmax(margin_err))
    assert by_key["margin"].worst_frame == expected_margin_frame

    # Wire into ViolationsPanel and verify table, legend, snapshot, and jump-to-frame.
    result = OptimizationResult(
        goal="balanced",
        success=False,
        found_feasible=False,
        verified_feasible=False,
        params=infeasible_params,
        objective=coarse.objective,
        report=coarse,
        verified_report=dense,
        n_evaluations=5,
        runtime_s=0.01,
        lock_a=False,
        lock_b=False,
    )
    window.eval_config = cfg
    window.results = {"balanced": result}
    window.optimized_path_indices = {0}
    window.present_results()
    qapp.processEvents()

    vp = window.violations_panel
    assert "reach" in vp.violation_legend_label.text()
    assert vp.details_table.rowCount() >= 2
    assert vp.jump_button.isEnabled()
    assert len(vp.figure.axes) == 1
    assert len(vp.snapshot_figure.axes) == 1

    # Switch to Violations tab, select the reach row to filter the stepper to its worst frame,
    # then click "Show Worst Frame in Design & Motion" to jump the main canvas.
    window.tabs.setCurrentWidget(vp)
    qapp.processEvents()
    reach_row = next(i for i, d in enumerate(vp.violation_details) if d.key == "reach")
    vp._on_detail_row_clicked(reach_row, 0)
    qapp.processEvents()
    assert vp.current_failed_frame() is not None
    assert vp.current_failed_frame().frame_index == expected_reach_frame

    vp.jump_button.click()
    qapp.processEvents()

    assert window.tabs.currentIndex() == 0
    assert window.pose_slider.value() == expected_reach_frame


# ---------------------------------------------------------------------------
# 2. Coupled Link Width + Thickness & Live Load/Material Recompute
# ---------------------------------------------------------------------------


def test_load_and_material_recompute_changes_thickness_and_honors_manual(
    window: LegStudioWindow, qapp: QApplication
) -> None:
    """Changing load 10 N -> 150 N changes auto thickness; PLA -> Alu reduces thickness; manual w & t honored."""
    _seed_feasible_window(window, qapp)

    assert window.auto_thickness.isChecked()
    assert not window.link_width.isEnabled()
    assert not window.thickness.isEnabled()

    window.load_single.setValue(10.0)
    _wait_debounce(window, qapp)
    rep_10 = window.structural_report
    assert rep_10 is not None

    window.load_single.setValue(150.0)
    _wait_debounce(window, qapp)
    rep_150 = window.structural_report
    assert rep_150 is not None

    assert rep_150.thickness_mm > rep_10.thickness_mm
    assert rep_150.thickness_mm > 2.0
    assert math.isclose(window.thickness.value(), rep_150.thickness_mm, abs_tol=1e-6)
    assert math.isclose(window.link_width.value(), rep_150.link_width_mm, abs_tol=1e-6)

    # Switching PLA -> Aluminum 6061-T6 reduces recommended thickness.
    window.material_combo.setCurrentText("Aluminum 6061-T6")
    _wait_debounce(window, qapp)
    rep_alu = window.structural_report
    assert rep_alu is not None
    assert rep_alu.thickness_mm < rep_150.thickness_mm
    assert "276 MPa" in window.material_readout.text()
    assert "2.70 g/cm³" in window.material_readout.text()

    # Turning Auto-size OFF strictly honors manual Link width w and Link thickness t.
    window.auto_thickness.setChecked(False)
    assert window.link_width.isEnabled()
    assert window.thickness.isEnabled()
    window.link_width.setValue(26.5)
    window.thickness.setValue(5.5)
    _wait_debounce(window, qapp)

    rep_manual = window.structural_report
    assert rep_manual is not None
    assert not rep_manual.auto_sized
    assert math.isclose(rep_manual.link_width_mm, 26.5, abs_tol=1e-6)
    assert math.isclose(rep_manual.thickness_mm, 5.5, abs_tol=1e-6)
    geom = window.export_panel.assembly_view.current_geometry
    assert geom is not None
    assert math.isclose(geom.dimensions.link_width_mm, 26.5, abs_tol=1e-6)
    assert math.isclose(geom.dimensions.link_thickness_mm, 5.5, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 3. Scale-Adaptive Metric Fastener & Bearing Sizing (M2–M8) + BOM + CAD
# ---------------------------------------------------------------------------


def test_scale_adaptive_metric_fastener_bom_and_cad_propagation(tmp_path: Path) -> None:
    """Compact leg picks M2/M3, medium picks M4/M5, heavy leg picks M6/M8; BOM & CAD holes match."""
    materials = load_material_library()["materials"]
    pla = materials["PLA"]
    hw = load_hardware_library()

    # Compact low-load leg: a=25 mm, b=50 mm, load=10 N
    compact_mount = MotorMount((30.0, 56.0), (65.0, 56.0))
    compact_params = MechanismParams(
        compact_mount.distance, 25.0, 50.0, compact_mount.motor_a, compact_mount.motor_b
    )
    compact_pts = np.array([[36.0, 0.0], [59.0, 0.0], [54.0, 12.0], [41.0, 12.0]])
    compact_path = TaskPath(compact_pts, "CompactWalk")
    compact_cfg = EvalConfig(packaging_box=BoundingBox(120.0, 120.0, 5.0))
    rep_compact = analyze_structure(
        compact_params,
        [compact_path],
        compact_cfg,
        "PLA",
        pla,
        LoadSpec(value_n=10.0),
        ManufacturingSpec(auto_thickness=True, auto_width=True, fastener_size="Auto"),
        hw,
    )
    assert rep_compact.fastener_size in ("M2", "M3")
    assert rep_compact.bore_diameter_mm in (2.0, 3.0)
    compact_bearing = next(i for i in rep_compact.bom.items if i.category == "bearings")
    assert compact_bearing.specifications["designation"] in ("682", "683")

    # Medium leg: a=100 mm, b=160 mm, load=50 N
    med_mount = MotorMount((80.0, 200.0), (200.0, 200.0))
    med_params = MechanismParams(
        med_mount.distance, 100.0, 160.0, med_mount.motor_a, med_mount.motor_b
    )
    med_cfg = EvalConfig(packaging_box=BoundingBox(320.0, 320.0, 10.0))
    rep_med = analyze_structure(
        med_params,
        [snap_path_to_ground(flat_walk())],
        med_cfg,
        "PLA",
        pla,
        LoadSpec(value_n=50.0),
        ManufacturingSpec(auto_thickness=True, auto_width=True, fastener_size="Auto"),
        hw,
    )
    assert rep_med.fastener_size in ("M4", "M5")

    # Heavy/large leg: a=250 mm, b=350 mm, load=300 N
    heavy_mount = MotorMount((200.0, 480.0), (440.0, 480.0))
    heavy_params = MechanismParams(
        heavy_mount.distance, 250.0, 350.0, heavy_mount.motor_a, heavy_mount.motor_b
    )
    heavy_pts = np.array([[220.0, 0.0], [420.0, 0.0], [380.0, 60.0], [260.0, 60.0]])
    heavy_path = TaskPath(heavy_pts, "HeavyWalk")
    heavy_cfg = EvalConfig(packaging_box=BoundingBox(650.0, 650.0, 10.0))
    rep_heavy = analyze_structure(
        heavy_params,
        [heavy_path],
        heavy_cfg,
        "PLA",
        pla,
        LoadSpec(value_n=300.0),
        ManufacturingSpec(auto_thickness=True, auto_width=True, fastener_size="Auto"),
        hw,
    )
    assert rep_heavy.fastener_size in ("M6", "M8")
    heavy_bearing = next(i for i in rep_heavy.bom.items if i.category == "bearings")
    assert heavy_bearing.specifications["designation"] in ("686", "688")

    # Verify CAD parts & STL export receive the exact auto-sized hole diameters and link widths.
    compact_dims = dimensions_from_context(
        ManufacturingSpec(auto_thickness=True, auto_width=True, fastener_size="Auto"),
        rep_compact,
    )
    assert math.isclose(compact_dims.bore_diameter_mm, rep_compact.bore_diameter_mm, abs_tol=1e-9)
    assert math.isclose(compact_dims.link_width_mm, rep_compact.link_width_mm, abs_tol=1e-9)
    parts = build_assembly_parts(compact_params, dimensions=compact_dims, scope=CAD_SCOPE_LINKS_ONLY)
    for part in parts:
        assert math.isclose(part.bore_diameter_mm, rep_compact.bore_diameter_mm, abs_tol=1e-9)
        assert math.isclose(part.width_mm, rep_compact.link_width_mm, abs_tol=1e-9)

    stl_out = export_cad(
        compact_params,
        tmp_path / "compact_links.stl",
        fmt=CAD_FORMAT_STL_MERGED,
        scope=CAD_SCOPE_LINKS_ONLY,
        dimensions=compact_dims,
    )
    assert stl_out.path.exists() and stl_out.path.stat().st_size > 0

    # Direct helper check: M8 selected under very high load on wide link.
    spec_m8 = select_metric_fastener(5000.0, 2.0, 40.0, requested_size="Auto", hardware=hw)
    assert spec_m8["size"] == "M8"


# ---------------------------------------------------------------------------
# 4. 3D Fit / Reset Camera + Level 3 Material & Tolerance Transparency
# ---------------------------------------------------------------------------


def test_fit_reset_camera_resets_orbit_and_level3_transparency(
    window: LegStudioWindow, qapp: QApplication
) -> None:
    """Fit / Reset Camera resets orbit to Isometric 3D; Level 3 tooltips & readouts are populated."""
    _seed_feasible_window(window, qapp)

    sim = window.export_panel.simulator
    assert sim.reset_view_button.text() == "Fit / Reset Camera"
    assert "Isometric 3D" in sim.reset_view_button.toolTip()
    for name in ("Isometric 3D", "Front (X-Y)", "Side Z-Stack (Y-Z)"):
        assert sim.camera_buttons[name].toolTip()

    # Orbit away from Isometric 3D, then click Fit / Reset Camera.
    view = sim.assembly_view
    view.set_camera_orbit(42.0, 15.0)
    assert (view.camera_params()["elevation"], view.camera_params()["azimuth"]) == (42.0, 15.0)

    sim.reset_view_button.click()
    qapp.processEvents()
    iso_elev, iso_azim = CAMERA_PRESETS["Isometric 3D"]
    after = view.camera_params()
    assert after["elevation"] == pytest.approx(iso_elev)
    assert after["azimuth"] == pytest.approx(iso_azim)

    # Level 3 material readout & fabrication tolerance tooltip.
    assert "Yield:" in window.material_readout.text()
    assert "Est. link mass:" in window.material_readout.text()
    assert "4 worst-case" in window.fabrication_tolerance.toolTip()


# ---------------------------------------------------------------------------
# 5. Live Motor Rotary Angle Dials
# ---------------------------------------------------------------------------


def test_live_motor_angle_dials_render_and_sync_with_pose_slider(
    window: LegStudioWindow, qapp: QApplication
) -> None:
    """MotorAngleDial renders cleanly in offscreen Qt and stays synced with pose slider."""
    dial = MotorAngleDial("Motor A", "q1", "#60a5fa")
    dial.resize(130, 84)
    dial.set_sweep(-160.0, -60.0)
    for angle, direction in ((-148.5, "CCW"), (-110.0, "HOLD"), (-75.2, "CW")):
        dial.set_state(angle, direction)
        pixmap = dial.grab()
        assert not pixmap.isNull()
        assert math.isclose(dial.current_angle_deg or 0.0, angle, abs_tol=1e-9)
        assert dial.direction == direction

    _seed_feasible_window(window, qapp)
    sim = window.export_panel.simulator
    tp = sim.telemetry_panel
    assert tp.motor_a_dial.sweep_min_deg is not None
    assert tp.motor_b_dial.sweep_max_deg is not None
    assert tp.motor_a_dial.current_angle_deg is not None

    initial_q1 = tp.motor_a_dial.current_angle_deg
    mid_frame = max(1, sim.pose_slider.maximum() // 2)
    sim.pose_slider.setValue(mid_frame)
    qapp.processEvents()
    updated_q1 = tp.motor_a_dial.current_angle_deg
    assert updated_q1 is not None
    assert not math.isclose(initial_q1, updated_q1, abs_tol=1e-3)
    assert not tp.motor_a_dial.grab().isNull()
    assert not tp.motor_b_dial.grab().isNull()

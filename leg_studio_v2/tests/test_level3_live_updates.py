"""Unit and headless GUI regression tests for Level 3 live updates & manual thickness."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.evaluator import check_fabrication_tolerance, evaluate_paths, verify_paths
from leg_studio_v2.core.io_project import LoadSpec, ManufacturingSpec, load_project
from leg_studio_v2.core.paths import flat_walk, snap_path_to_ground
from leg_studio_v2.core.types import EvalConfig, MechanismParams, OptimizationResult
from leg_studio_v2.engineering.libraries import load_hardware_library, load_material_library
from leg_studio_v2.engineering.motor_control import generate_multi_speed
from leg_studio_v2.engineering.structural import analyze_structure
from leg_studio_v2.ui.app import EngineeringComputation, LegStudioWindow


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


def _wait_for_level3_debounce(window: LegStudioWindow, qapp: QApplication, timeout_s: float = 1.0) -> None:
    """Process Qt events until the debounced Level 3 refresh timer has fired."""
    deadline = time.monotonic() + timeout_s
    while window._level3_refresh_timer.isActive() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()


def _make_optimized_window(window: LegStudioWindow, qapp: QApplication) -> LegStudioWindow:
    """Populate a feasible optimized design with a populated _optimization_engineering cache."""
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
    tolerance = check_fabrication_tolerance(params, project.paths, project.eval_config)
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
        tolerance=tolerance,
    )
    # Seed _optimization_engineering exactly like OptimizeWorker._postprocess_optimization does
    # so tests verify stale worker caches cannot mask Level 3 updates.
    structural = analyze_structure(
        params,
        project.paths,
        project.eval_config,
        project.manufacturing.material,
        window.material_library["materials"][project.manufacturing.material],
        project.load,
        project.manufacturing,
        window.hardware_library,
    )
    profiles = generate_multi_speed(
        params,
        project.paths[0],
        project.eval_config,
        speed_scales=(0.25, 0.5, 1.0, 1.5, 2.0),
        foot_load_n=project.load.design_load_n,
        motor=None,
    )
    window.results = {"balanced": result}
    window.optimized_path_indices = {0}
    window._optimization_engineering = EngineeringComputation(
        "balanced", params, project.paths[0], structural, profiles
    )
    window.present_results()
    qapp.processEvents()
    return window


def test_load_scaling_manual_thickness_fixed_unit() -> None:
    """Lowering single load 5x with fixed manual thickness scales tension/torque/SF by 5x and preserves capacity."""
    params = MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0))
    path = snap_path_to_ground(flat_walk())
    config = EvalConfig()
    materials = load_material_library()["materials"]
    hardware = load_hardware_library()
    manufacturing = ManufacturingSpec(material="PLA", auto_thickness=False, thickness_mm=4.0)

    rep_40 = analyze_structure(
        params,
        (path,),
        config,
        "PLA",
        materials["PLA"],
        LoadSpec(mode="single", value_n=40.0),
        manufacturing,
        hardware,
    )
    rep_8 = analyze_structure(
        params,
        (path,),
        config,
        "PLA",
        materials["PLA"],
        LoadSpec(mode="single", value_n=8.0),
        manufacturing,
        hardware,
    )

    peak_tension_40 = max(rep_40.peak_tension_n.values())
    peak_tension_8 = max(rep_8.peak_tension_n.values())
    assert peak_tension_40 > 0.0
    assert math.isclose(peak_tension_40 / peak_tension_8, 5.0, rel_tol=1e-6)
    assert math.isclose(
        rep_8.overall_safety_factor / rep_40.overall_safety_factor, 5.0, rel_tol=1e-6
    )
    assert math.isclose(rep_40.stance_load_capacity_n, rep_8.stance_load_capacity_n, rel_tol=1e-6)
    assert math.isclose(rep_40.landing_load_capacity_n, rep_8.landing_load_capacity_n, rel_tol=1e-6)

    profiles_40 = generate_multi_speed(params, path, config, speed_scales=(1.0,), foot_load_n=40.0)
    profiles_8 = generate_multi_speed(params, path, config, speed_scales=(1.0,), foot_load_n=8.0)
    for req_40, req_8 in zip(profiles_40[0].requirements, profiles_8[0].requirements):
        assert math.isclose(req_40.peak_torque_nm / req_8.peak_torque_nm, 5.0, rel_tol=1e-6)
        assert math.isclose(req_40.rms_torque_nm / req_8.rms_torque_nm, 5.0, rel_tol=1e-6)
        assert math.isclose(req_40.peak_speed_rpm, req_8.peak_speed_rpm, rel_tol=1e-9)


def test_manual_thickness_respected_in_solver_bom_3d_and_panel(
    window: LegStudioWindow, qapp: QApplication
) -> None:
    """Changing manual thickness from 1.0 mm to 20.0 mm reduces bearing stress 20x and updates BOM, 3D, and text."""
    _make_optimized_window(window, qapp)

    window.auto_thickness.setChecked(False)
    window.thickness.setValue(1.0)
    _wait_for_level3_debounce(window, qapp)

    rep_1 = window.structural_report
    assert rep_1 is not None
    assert rep_1.auto_sized is False
    assert math.isclose(rep_1.thickness_mm, 1.0, abs_tol=1e-9)
    pin_lengths_1 = {
        item.specifications["joint"]: item.specifications["length_mm"]
        for item in rep_1.bom.items
        if item.category == "screws"
    }
    geom_1 = window.export_panel.assembly_view.current_geometry
    assert geom_1 is not None
    assert math.isclose(geom_1.dimensions.link_thickness_mm, 1.0, abs_tol=1e-9)

    window.thickness.setValue(20.0)
    _wait_for_level3_debounce(window, qapp)

    rep_20 = window.structural_report
    assert rep_20 is not None
    assert rep_20.auto_sized is False
    assert math.isclose(rep_20.thickness_mm, 20.0, abs_tol=1e-9)
    assert math.isclose(rep_1.hole_bearing_mpa / rep_20.hole_bearing_mpa, 20.0, rel_tol=1e-6)

    pin_lengths_20 = {
        item.specifications["joint"]: item.specifications["length_mm"]
        for item in rep_20.bom.items
        if item.category == "screws"
    }
    for joint in pin_lengths_1:
        assert pin_lengths_20[joint] > pin_lengths_1[joint]
    assert rep_20.bom.stack.z_dist_left > rep_1.bom.stack.z_dist_left
    assert rep_20.bom.stack.z_dist_right > rep_1.bom.stack.z_dist_right

    geom_20 = window.export_panel.assembly_view.current_geometry
    assert geom_20 is not None
    assert math.isclose(geom_20.dimensions.link_thickness_mm, 20.0, abs_tol=1e-9)

    thickness_label = window.export_panel.capacity_labels["Link thickness"].text()
    assert thickness_label.startswith("20.0 mm (Manual;")
    assert "recommended:" in thickness_label


def test_auto_size_vs_manual_toggle_syncs_and_switches_cleanly(
    window: LegStudioWindow, qapp: QApplication
) -> None:
    """Toggling Auto-size link thickness disables/enables the spinbox and switches cleanly."""
    _make_optimized_window(window, qapp)

    assert window.auto_thickness.isChecked()
    assert not window.thickness.isEnabled()
    assert window.structural_report is not None
    auto_t = window.structural_report.thickness_mm
    assert math.isclose(window.thickness.value(), auto_t, abs_tol=1e-6)
    assert "(Auto-sized)" in window.export_panel.capacity_labels["Link thickness"].text()
    comp_text = window.export_panel.capacity_labels["Peak compression"].text()
    assert float(comp_text.split()[0]) > 0.0
    buckling_text = window.export_panel.capacity_labels["Euler buckling SF"].text()
    assert buckling_text != "N/A (no compression)"
    assert float(buckling_text.replace("> ", "")) > 0.0
    bend_text = window.export_panel.capacity_labels["Proximal bending stress"].text()
    assert bend_text.endswith("MPa") and float(bend_text.split()[0]) > 0.0
    overall_text = window.export_panel.capacity_labels["Overall safety factor"].text()
    assert "(" in overall_text and overall_text.endswith(")")

    window.auto_thickness.setChecked(False)
    assert window.thickness.isEnabled()
    window.thickness.setValue(12.5)
    _wait_for_level3_debounce(window, qapp)

    assert window.structural_report is not None
    assert window.structural_report.auto_sized is False
    assert math.isclose(window.structural_report.thickness_mm, 12.5, abs_tol=1e-9)
    assert "12.5 mm (Manual;" in window.export_panel.capacity_labels["Link thickness"].text()

    window.auto_thickness.setChecked(True)
    assert not window.thickness.isEnabled()
    _wait_for_level3_debounce(window, qapp)

    assert window.structural_report is not None
    assert window.structural_report.auto_sized is True
    assert math.isclose(window.structural_report.thickness_mm, auto_t, abs_tol=1e-9)
    assert math.isclose(window.thickness.value(), auto_t, abs_tol=1e-6)
    assert "(Auto-sized)" in window.export_panel.capacity_labels["Link thickness"].text()


def test_load_mode_widget_states_and_live_gui_refresh(
    window: LegStudioWindow, qapp: QApplication, tmp_path: Path
) -> None:
    """Load mode toggles spinbox states; live load edits update capacity text, telemetry, JSON, and comparison."""
    _make_optimized_window(window, qapp)

    # Initial Single Value (N) mode
    assert window.load_mode.currentIndex() == 0
    assert window.load_single.isEnabled()
    assert not window.load_min.isEnabled()
    assert not window.load_max.isEnabled()

    # Switch to Range mode -> Single load disabled, Min/Max enabled
    window.load_mode.setCurrentIndex(1)
    assert not window.load_single.isEnabled()
    assert window.load_min.isEnabled()
    assert window.load_max.isEnabled()

    # Min > Max clamps Max to keep Range consistent; governing load is Range max
    window.load_min.setValue(85.0)
    assert window.load_max.value() >= 85.0
    window.load_max.setValue(100.0)
    _wait_for_level3_debounce(window, qapp)
    applied_range_text = window.export_panel.capacity_labels["Applied design load"].text()
    assert "100.00 N" in applied_range_text
    assert "Range 85.00–100.00 N" in applied_range_text

    # Switch back to Single Value (N) with fixed manual thickness = 4.0 mm
    window.load_mode.setCurrentIndex(0)
    assert window.load_single.isEnabled()
    assert not window.load_min.isEnabled()
    assert not window.load_max.isEnabled()

    window.auto_thickness.setChecked(False)
    window.thickness.setValue(4.0)
    window.load_single.setValue(40.0)
    _wait_for_level3_debounce(window, qapp)

    rep_40 = window.structural_report
    assert rep_40 is not None
    cap_load_40 = window.export_panel.capacity_labels["Applied design load"].text()
    telemetry_40 = window.export_panel.telemetry_panel.peak_summary_label.text()
    prof_40 = window.export_panel.simulator.current_profile
    assert prof_40 is not None
    assert "40.00 N" in cap_load_40

    # Lower Single load 5x to 8.0 N WITHOUT clicking Run 3-Goal Optimize
    window.load_single.setValue(8.0)
    _wait_for_level3_debounce(window, qapp)

    rep_8 = window.structural_report
    assert rep_8 is not None
    cap_load_8 = window.export_panel.capacity_labels["Applied design load"].text()
    telemetry_8 = window.export_panel.telemetry_panel.peak_summary_label.text()
    prof_8 = window.export_panel.simulator.current_profile
    assert prof_8 is not None
    assert "8.00 N" in cap_load_8
    assert telemetry_8 != telemetry_40

    # Verify 5x scaling live in the GUI
    assert math.isclose(
        max(rep_40.peak_tension_n.values()) / max(rep_8.peak_tension_n.values()),
        5.0,
        rel_tol=1e-6,
    )
    assert math.isclose(
        rep_8.overall_safety_factor / rep_40.overall_safety_factor, 5.0, rel_tol=1e-6
    )
    assert math.isclose(rep_40.stance_load_capacity_n, rep_8.stance_load_capacity_n, rel_tol=1e-6)
    assert math.isclose(rep_40.landing_load_capacity_n, rep_8.landing_load_capacity_n, rel_tol=1e-6)
    for req_40, req_8 in zip(prof_40.requirements, prof_8.requirements):
        assert math.isclose(req_40.peak_torque_nm / req_8.peak_torque_nm, 5.0, rel_tol=1e-6)
        assert math.isclose(req_40.rms_torque_nm / req_8.rms_torque_nm, 5.0, rel_tol=1e-6)
        assert math.isclose(req_40.peak_speed_rpm, req_8.peak_speed_rpm, rel_tol=1e-9)

    # Change fabrication tolerance live without invalidating optimization results
    window.fabrication_tolerance.setValue(1.5)
    _wait_for_level3_debounce(window, qapp)
    assert "balanced" in window.results
    assert window.results["balanced"].tolerance is not None
    assert math.isclose(window.results["balanced"].tolerance.delta_mm, 1.5, abs_tol=1e-9)

    # Immediately change load & thickness (while debounce timer is still pending) and verify
    # Save Project (.json) and Design Comparison -> Add Current Design flush and capture live values.
    window.load_single.setValue(25.0)
    window.thickness.setValue(7.5)
    saved_path = tmp_path / "live_level3.json"
    window.export_project(saved_path)
    loaded = load_project(saved_path)
    assert loaded.load.mode == "single"
    assert math.isclose(loaded.load.value_n, 25.0, abs_tol=1e-9)
    assert loaded.manufacturing.auto_thickness is False
    assert math.isclose(loaded.manufacturing.thickness_mm or 0.0, 7.5, abs_tol=1e-9)
    assert loaded.comparison_snapshot is not None
    assert math.isclose(
        loaded.comparison_snapshot["structural"]["thickness_mm"], 7.5, abs_tol=1e-6
    )

    window.load_single.setValue(50.0)
    window.thickness.setValue(9.0)
    captured = window.comparison_tab.add_current_design()
    assert captured is not None
    assert math.isclose(
        captured.snapshot["motor_performance"]["applied_load_n"], 50.0, abs_tol=1e-6
    )
    assert math.isclose(captured.snapshot["structural"]["thickness_mm"], 9.0, abs_tol=1e-6)


def test_auto_thickness_high_load_scaling_and_pin_shear_warning_recovery(
    window: LegStudioWindow, qapp: QApplication
) -> None:
    """High PLA loads scale past the old 140 N wall, surface pin-shear errors on Load Capacity, and recover."""
    _make_optimized_window(window, qapp)

    expected = {}
    for load_n in (100.0, 500.0, 1000.0):
        window.load_single.setValue(load_n)
        _wait_for_level3_debounce(window, qapp)
        assert window.structural_report is not None
        assert window.export_panel.structural_warning.isHidden()
        expected[load_n] = window.structural_report.thickness_mm

    assert expected[100.0] < expected[500.0] < expected[1000.0]
    assert math.isclose(expected[100.0], 7.0, abs_tol=0.5)
    assert math.isclose(expected[500.0], 35.0, abs_tol=1.0)
    assert math.isclose(expected[1000.0], 70.0, abs_tol=1.0)

    # Exceed 5 mm steel pin shear capacity -> visible warning on both Load Capacity panel and sidebar banner.
    window.load_single.setValue(2000.0)
    _wait_for_level3_debounce(window, qapp)
    assert window.structural_report is None
    assert not window.export_panel.structural_warning.isHidden()
    assert "pin shear" in window.export_panel.structural_warning.text().lower()
    assert "pin shear" in window.warning_banner.text().lower()

    # Manual thickness at 2000 N explains pin-shear limitation instead of misleading ">200.0 mm".
    window.auto_thickness.setChecked(False)
    window.thickness.setValue(10.0)
    _wait_for_level3_debounce(window, qapp)
    assert window.structural_report is not None
    assert window.export_panel.structural_warning.isHidden()
    thickness_label = window.export_panel.capacity_labels["Link thickness"].text().lower()
    assert "pin shear" in thickness_label
    assert ">200.0 mm" not in thickness_label

    # Recover back to auto-sizing at 100 N -> both warnings clear cleanly.
    window.auto_thickness.setChecked(True)
    window.load_single.setValue(100.0)
    _wait_for_level3_debounce(window, qapp)
    assert window.structural_report is not None
    assert window.export_panel.structural_warning.isHidden()
    assert window.warning_banner.text() == ""
    assert math.isclose(window.structural_report.thickness_mm, expected[100.0], abs_tol=1e-6)

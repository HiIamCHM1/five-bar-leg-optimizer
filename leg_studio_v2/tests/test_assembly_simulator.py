from __future__ import annotations

import json
import os
import struct
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.evaluator import verify_paths
from leg_studio_v2.core.io_project import SCHEMA, load_project, project_to_dict
from leg_studio_v2.core.paths import flat_walk, stair_up
from leg_studio_v2.core.types import EvalConfig, MechanismParams
from leg_studio_v2.engineering.assembly import (
    AssemblyDimensions,
    AssemblyPose,
    build_assembly_geometry,
    capsule_xy_clearance_mm,
    dimensions_from_context,
    same_layer_xy_clearances,
)
from leg_studio_v2.engineering.motor_control import generate_multi_speed
from leg_studio_v2.engineering.structural import analyze_structure
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.panels import ExportPanel, format_buckling_sf


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp):
    widget = LegStudioWindow()
    widget.show()
    qapp.processEvents()
    yield widget
    widget.animation_timer.stop()
    widget.export_panel.simulation_timer.stop()
    widget.close()
    qapp.processEvents()


def active_simulator(window: LegStudioWindow, *, sample_rate_hz: float = 20.0):
    window.paths = [flat_walk()]
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window._refresh_path_list()
    window.show_default_design.setChecked(True)
    window.refresh_design()
    project = window.current_project()
    params = window.active_display_params
    assert params is not None and window.active_display_report.strictly_feasible
    profiles = generate_multi_speed(
        params,
        project.paths[0],
        project.eval_config,
        sample_rate_hz=sample_rate_hz,
        speed_scales=(0.25, 0.5, 1.0, 1.5, 2.0),
        foot_load_n=project.load.design_load_n,
    )
    window.motor_profiles = profiles
    window.structural_report = analyze_structure(
        params,
        project.paths,
        project.eval_config,
        project.manufacturing.material,
        window.material_library["materials"][project.manufacturing.material],
        project.load,
        project.manufacturing,
        window.hardware_library,
    )
    window.export_panel.set_structural(window.structural_report)
    window._refresh_export_simulator()
    return window.export_panel.simulator


def test_buckling_sf_has_no_float_noise_without_compression(qapp) -> None:
    assert format_buckling_sf(0.0, 24214761111058.371) == "N/A (no compression)"
    assert format_buckling_sf(10.0, 24214761111058.371) == "> 1000"
    assert format_buckling_sf(10.0, 2.34567) == "2.346"
    panel = ExportPanel()
    window = LegStudioWindow()
    simulator = active_simulator(window)
    assert simulator.frame_count > 0
    report = window.structural_report
    zero = replace(
        report,
        peak_compression_n={"a": 0.0, "b": 0.0},
        safety_factors={**report.safety_factors, "buckling_a_sf": 24214761111058.371, "buckling_b_sf": 24214761111058.371},
    )
    panel.set_structural(zero)
    assert panel.capacity_labels["Euler buckling SF"].text() == "N/A (no compression)"
    window.animation_timer.stop()
    window.export_panel.simulation_timer.stop()
    window.close()
    panel.close()


def test_assembly_geometry_has_real_parts_and_distinct_z_layers() -> None:
    params = MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0))
    dimensions = AssemblyDimensions(link_width_mm=20.0, link_thickness_mm=4.0, spacer_gap_mm=5.0)
    nan = float("nan")
    invalid_pose = AssemblyPose(
        np.array([80.0, 180.0]), np.array([200.0, 180.0]),
        np.array([nan, nan]), np.array([nan, nan]), np.array([nan, nan]),
    )
    for pose in (None, invalid_pose):
        geometry = build_assembly_geometry(params, pose, dimensions)
        assert {
            "hip_back_plate", "hip_front_plate", "motor_a", "motor_b",
            "a_L", "a_R", "b_L", "b_R", "joint_pins", "joint_bearings",
            "joint_spacers", "joint_washers",
        } <= set(geometry.components)
        assert geometry.z_prox == pytest.approx(0.0)
        assert geometry.z_dist_left == pytest.approx(9.0)
        assert geometry.z_dist_right == pytest.approx(13.5)
        for name, triangles in geometry.components.items():
            assert triangles.ndim == 3 and triangles.shape[1:] == (3, 3), name
            assert len(triangles) > 0 and np.all(np.isfinite(triangles)), name
        assert np.min(geometry.components["a_L"][..., 2]) == pytest.approx(0.0)
        assert np.max(geometry.components["a_R"][..., 2]) == pytest.approx(4.0)
        assert np.min(geometry.components["b_L"][..., 2]) == pytest.approx(9.0)
        assert np.max(geometry.components["b_R"][..., 2]) == pytest.approx(17.5)


def test_distal_links_occupy_separate_layers_with_real_clearance() -> None:
    params = MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0))
    geometry = build_assembly_geometry(
        params,
        dimensions=AssemblyDimensions(link_thickness_mm=4.0, spacer_gap_mm=5.0),
    )

    left = geometry.components["b_L"][..., 2]
    right = geometry.components["b_R"][..., 2]
    assert np.min(left) == pytest.approx(9.0)
    assert np.max(left) == pytest.approx(13.0)
    assert np.min(right) == pytest.approx(13.5)
    assert np.max(right) == pytest.approx(17.5)
    assert np.min(right) - np.max(left) >= geometry.dimensions.joint_clearance_mm


def test_capsule_clearance_catches_noncrossing_solid_overlap() -> None:
    clearance = capsule_xy_clearance_mm(
        (0.0, 0.0), (70.0, 0.0), (20.0, 10.0), (90.0, 10.0), 20.0,
    )
    assert clearance == pytest.approx(-10.0)
    assert capsule_xy_clearance_mm(
        (0.0, 0.0), (70.0, 0.0), (20.0, 30.0), (90.0, 30.0), 20.0,
    ) == pytest.approx(10.0)


def test_preset_animations_have_no_same_layer_xy_collisions() -> None:
    params = MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0))
    paths = (flat_walk(), stair_up())
    reports = verify_paths(params, paths, EvalConfig()).reports
    assert tuple(report.path_name for report in reports) == ("Flat Walk", "Stair Up")
    for report in reports:
        assert report.strictly_feasible
        clearances = []
        for index in np.flatnonzero(report.valid):
            clearances.extend(
                same_layer_xy_clearances(params, report, index).values()
            )
        assert clearances
        assert min(clearances) > 0.0, f"{report.path_name} same-layer solid overlap"


def test_speed_profile_switch_updates_time_axis_peaks_and_telemetry(window: LegStudioWindow) -> None:
    simulator = active_simulator(window)
    combo = simulator.speed_profile_combo
    assert [combo.itemText(index) for index in range(combo.count())] == [
        "0.25x", "0.5x", "1.0x", "1.5x", "2.0x"
    ]
    combo.setCurrentText("0.5x")
    slow = simulator.current_profile
    assert slow is not None and slow.speed_scale == 0.5
    assert simulator.telemetry_panel.speed_axis.get_xlim()[1] == pytest.approx(2.0)
    combo.setCurrentText("2.0x")
    fast = simulator.current_profile
    assert fast is not None and fast.speed_scale == 2.0
    assert simulator.telemetry_panel.speed_axis.get_xlim()[1] == pytest.approx(0.5)
    assert fast.requirements[0].peak_speed_rpm / slow.requirements[0].peak_speed_rpm == pytest.approx(4.0, rel=0.08)
    assert "Speed: 2.0x" in simulator.telemetry_panel.time_label.text()
    assert "Peak" in simulator.telemetry_panel.peak_summary_label.text()


def test_pose_slider_timer_geometry_telemetry_cursor_and_camera_stay_synced(window: LegStudioWindow) -> None:
    simulator = active_simulator(window)
    simulator.speed_profile_combo.setCurrentText("1.0x")
    simulator.pose_slider.setValue(0)
    before = simulator.assembly_view.current_geometry.components["a_L"].copy()
    simulator.assembly_view.set_camera_orbit(31.0, -17.0)
    simulator.pose_slider.setValue(1)
    after = simulator.assembly_view.current_geometry.components["a_L"].copy()
    assert not np.allclose(before, after)
    profile = simulator.current_profile
    assert profile is not None
    expected_t = profile.time_s[1]
    np.testing.assert_allclose(simulator.telemetry_panel.speed_cursor.get_xdata(), [expected_t, expected_t])
    np.testing.assert_allclose(simulator.telemetry_panel.torque_cursor.get_xdata(), [expected_t, expected_t])
    assert f"q1 = {np.rad2deg(profile.q_rad[1, 0]):.1f} deg" in simulator.telemetry_panel.motor_a_label.text()
    assert f"q2 = {np.rad2deg(profile.q_rad[1, 1]):.1f} deg" in simulator.telemetry_panel.motor_b_label.text()
    assert "RPM" in simulator.telemetry_panel.motor_a_label.text()
    assert "N·m" in simulator.telemetry_panel.motor_b_label.text()
    camera = simulator.assembly_view.camera_params()
    assert camera["elevation"] == pytest.approx(31.0)
    assert camera["azimuth"] == pytest.approx(-17.0)
    old_frame = simulator.current_frame
    simulator._advance_frame()
    simulator._advance_frame()
    assert simulator.current_frame != old_frame
    assert simulator.simulation_timer.interval() == 33
    simulator.play_pause_button.setChecked(True)
    assert simulator.simulation_timer.isActive()
    for _ in range(5):
        simulator._advance_frame()
    unchanged = simulator.assembly_view.camera_params()
    for key in ("center", "distance", "fov", "elevation", "azimuth"):
        assert unchanged[key] == pytest.approx(camera[key])
    simulator.play_pause_button.setChecked(False)
    assert not simulator.simulation_timer.isActive()
    simulator.telemetry_panel.waveform_canvas.draw()
    for preset, expected in (("Isometric 3D", (22.0, -55.0)), ("Front (X-Y)", (0.0, -90.0)), ("Side Z-Stack (Y-Z)", (5.0, 0.0))):
        simulator.assembly_view.set_camera(preset)
        camera = simulator.assembly_view.camera_params()
        assert (camera["elevation"], camera["azimuth"]) == expected


def test_stl_export_writes_flat_links_and_current_pose_with_latest_stack(
    window: LegStudioWindow, tmp_path: Path,
) -> None:
    simulator = active_simulator(window)
    simulator.pose_slider.setValue(2)
    displayed = simulator.assembly_view.current_geometry
    pose = displayed.pose()
    stale_dimensions = AssemblyDimensions()
    simulator.assembly_view.current_geometry = build_assembly_geometry(
        simulator.params, pose, stale_dimensions,
    )
    project = window.current_project()
    expected_dimensions = dimensions_from_context(
        project.manufacturing, window.structural_report, project.motor,
    )
    assert stale_dimensions != expected_dimensions
    expected_geometry = build_assembly_geometry(
        simulator.params, pose, expected_dimensions,
    )
    outputs = window.export_printable_links(tmp_path)
    assert set(outputs) == {"link_a", "link_b", "assembly_preview"}
    record_type = np.dtype([
        ("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2"),
    ])
    for name in ("link_a", "link_b", "assembly_preview"):
        data = outputs[name].read_bytes()
        assert len(data) > 84
        count = struct.unpack("<I", data[80:84])[0]
        assert count > 0
        assert len(data) == 84 + 50 * count
        records = np.frombuffer(data[84:], dtype=record_type)
        if name == "assembly_preview":
            np.testing.assert_allclose(
                records["vertices"],
                expected_geometry.triangles.astype(np.float32),
            )
        else:
            assert np.min(records["vertices"][..., 2]) == pytest.approx(0.0)
            assert np.max(records["vertices"][..., 2]) == pytest.approx(
                window.structural_report.thickness_mm
            )
    assert outputs["assembly_preview"].name == "assembly_preview.stl"


def test_project_export_keeps_schema_and_round_trip(
    window: LegStudioWindow, tmp_path: Path,
) -> None:
    active_simulator(window)
    project_path = window.export_project(tmp_path / "project.json")
    payload = json.loads(project_path.read_text(encoding="utf-8"))
    assert payload["schema"] == SCHEMA == "five-bar-leg-studio/project/2.0"
    assert project_to_dict(load_project(project_path)) == project_to_dict(
        window.current_project()
    )

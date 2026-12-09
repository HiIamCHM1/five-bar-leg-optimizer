from __future__ import annotations

import csv
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from leg_studio_v2.core.evaluator import evaluate_design
from leg_studio_v2.core.io_project import LoadSpec, ManufacturingSpec
from leg_studio_v2.core.packaging import MotorMount
from leg_studio_v2.core.paths import flat_walk, stair_up
from leg_studio_v2.core.types import EvalConfig, MechanismParams, TaskPath
from leg_studio_v2.engineering.assembly import (
    build_assembly_geometry,
    dimensions_from_context,
)
from leg_studio_v2.engineering.libraries import (
    custom_motor,
    load_hardware_library,
    load_motor_catalog,
    load_material_library,
)
from leg_studio_v2.engineering.motor_control import (
    CSV_COLUMNS,
    export_motor_control,
    generate_motor_profile,
    generate_multi_speed,
)
from leg_studio_v2.engineering.stl_export import (
    export_link_stls,
    rounded_dogbone_mesh,
    validate_mesh,
    write_stl,
)
from leg_studio_v2.engineering.structural import (
    analyze_structure,
    governing_failure_mode,
    quasi_static_path,
    recommend_bom,
)


def reference() -> MechanismParams:
    mount = MotorMount()
    return MechanismParams(mount.distance, 70.0, 160.0, mount.motor_a, mount.motor_b)


def pla() -> dict[str, float]:
    return load_material_library()["materials"]["PLA"]


def test_editable_libraries_and_all_66_motors() -> None:
    materials = load_material_library()
    assert materials["default"] == "PLA"
    assert {"PLA", "PETG", "Aluminum 6061-T6"} <= set(materials["materials"])
    for key in ("tensile_yield_mpa", "compressive_strength_mpa", "shear_strength_mpa", "youngs_modulus_mpa", "density_kg_m3"):
        assert pla()[key] > 0.0
    motors = load_motor_catalog()
    assert len(motors) == 66
    assert any(motor.kv is not None for motor in motors)
    assert all(hasattr(motor, "diameter_mm") and motor.size_mm for motor in motors)
    custom = custom_motor("Mine", 180.0, "42 x 42 x 60 mm", peak_torque_nm=3.0)
    assert custom.custom and custom.kv == 180.0 and custom.peak_torque_nm == 3.0


def test_quasi_static_jacobian_forces_and_pla_auto_thickness() -> None:
    params = reference()
    path_report = evaluate_design(params, flat_walk(), EvalConfig())
    sample = quasi_static_path(params, path_report, 80.0)
    assert sample.torque_nm.shape == sample.axial_n.shape == (path_report.n_samples, 2)
    assert np.all(np.isfinite(sample.torque_nm))
    assert np.max(np.abs(sample.axial_n)) > 40.0

    report = analyze_structure(
        params,
        [flat_walk(), stair_up()],
        EvalConfig(),
        "PLA",
        pla(),
        LoadSpec(mode="range", minimum_n=10.0, maximum_n=20.0),
        ManufacturingSpec(),
    )
    assert report.design_stance_load_n == 20.0
    assert report.design_landing_load_n == 40.0
    assert report.auto_sized
    assert report.thickness_mm % 0.5 == 0.0
    assert report.overall_safety_factor >= 2.0
    assert report.stance_load_capacity_n > 40.0
    assert report.landing_load_capacity_n == pytest.approx(2.0 * report.stance_load_capacity_n)
    assert set(report.pin_shear_mpa) == {"hip", "knee", "foot"}
    assert report.hole_bearing_mpa > 0.0 and report.tear_out_mpa > 0.0
    assert all(value > 0.0 for value in report.buckling_critical_n.values())
    assert report.link_mass_g > 0.0
    assert len(report.assumptions) == 3


def test_manual_thickness_and_impossible_pin_load_are_explicit() -> None:
    manual = analyze_structure(
        reference(),
        [flat_walk()],
        EvalConfig(),
        "PLA",
        pla(),
        LoadSpec(value_n=40.0),
        ManufacturingSpec(auto_thickness=False, thickness_mm=4.0),
    )
    assert manual.thickness_mm == 4.0 and not manual.auto_sized
    assert manual.sizing_limit_reason is None

    # With steel fastener pins (M5, 250 MPa shear), 500 N PLA auto-sizes cleanly instead of hitting a ~140 N PLA-pin wall.
    sr_500 = analyze_structure(
        reference(),
        [flat_walk()],
        EvalConfig(),
        "PLA",
        pla(),
        LoadSpec(value_n=500.0),
        ManufacturingSpec(),
    )
    assert sr_500.thickness_mm == pytest.approx(35.0)
    assert sr_500.overall_safety_factor >= 2.0
    assert sr_500.sizing_limit_reason is None

    with pytest.raises(ValueError, match="pin/bore") as pin_err:
        analyze_structure(
            reference(),
            [flat_walk()],
            EvalConfig(),
            "PLA",
            pla(),
            LoadSpec(value_n=1500.0),
            ManufacturingSpec(),
        )
    assert "independent of link thickness" in str(pin_err.value)
    assert "No link thickness up to 200 mm" not in str(pin_err.value)

    manual_pin_limit = analyze_structure(
        reference(),
        [flat_walk()],
        EvalConfig(),
        "PLA",
        pla(),
        LoadSpec(value_n=1500.0),
        ManufacturingSpec(auto_thickness=False, thickness_mm=4.0),
    )
    assert manual_pin_limit.recommended_thickness_mm is None
    assert manual_pin_limit.sizing_limit_reason == "pin_shear"

    # Genuine >200 mm link thickness limit (large 10 mm bore satisfies pin shear, but bending exceeds 200 mm).
    with pytest.raises(ValueError, match="200 mm") as max_err:
        analyze_structure(
            reference(),
            [flat_walk()],
            EvalConfig(),
            "PLA",
            pla(),
            LoadSpec(value_n=3000.0),
            ManufacturingSpec(link_width_mm=20.0, bore_diameter_mm=10.0),
        )
    assert "Bending" in str(max_err.value)

    manual_max_limit = analyze_structure(
        reference(),
        [flat_walk()],
        EvalConfig(),
        "PLA",
        pla(),
        LoadSpec(value_n=3000.0),
        ManufacturingSpec(auto_thickness=False, thickness_mm=4.0, link_width_mm=20.0, bore_diameter_mm=10.0),
    )
    assert manual_max_limit.recommended_thickness_mm is None
    assert manual_max_limit.sizing_limit_reason == "max_thickness"


def test_structured_bom_selection_and_z_stack() -> None:
    bom = recommend_bom(4.0, 5.0, load_hardware_library())
    assert {item.category for item in bom.items} == {
        "screws", "nuts", "bearings", "spacers", "washers", "plates",
    }
    bearing = next(item for item in bom.items if item.category == "bearings")
    assert bearing.item_id == "bearing_685"
    assert bearing.quantity == 10
    assert all(item.quantity > 0 for item in bom.items)
    assert bom.stack.z_dist_left == pytest.approx(9.0)
    assert bom.stack.z_dist_right == pytest.approx(13.5)
    assert bom.stack.joint("foot").washer_length_mm == pytest.approx(0.5)
    assert bom.stack.joint("knee_right").spacer_length_mm == pytest.approx(9.5)
    assert bom.stack.right_knee_extra_spacer_mm == pytest.approx(4.5)
    assert "L2 left distal" in bom.z_stack and "L3 right distal" in bom.z_stack
    assert "685" in bom.z_stack and "0.5 mm" in bom.z_stack

    screw_items = [item for item in bom.items if item.category == "screws"]
    assert sum(item.quantity for item in screw_items) == 5
    for item in screw_items:
        joint_name = "motor_a" if item.specifications["joint"] == "motor_a/b" else item.specifications["joint"]
        joint = bom.stack.joint(joint_name)
        assert item.specifications["length_mm"] == pytest.approx(joint.pin_length_mm)
        assert item.specifications["includes_nut_mm"] == pytest.approx(bom.stack.nut_thickness_mm)
    assert sum(item.quantity for item in bom.items if item.category == "nuts") == 5
    assert sum(item.quantity for item in bom.items if item.category == "spacers") == 5
    assert sum(item.quantity for item in bom.items if item.category == "washers") == 1
    extra = next(item for item in bom.items if "extra_spacer_mm" in item.specifications)
    assert extra.quantity == 1
    assert extra.specifications["length_mm"] == pytest.approx(4.5)
    assert extra.specifications["extra_spacer_mm"] == pytest.approx(4.5)

    manufacturing = ManufacturingSpec(auto_thickness=False, thickness_mm=4.0)
    structural = type("Structural", (), {"thickness_mm": 4.0, "bom": bom})()
    dimensions = dimensions_from_context(manufacturing, structural)
    geometry = build_assembly_geometry(reference(), dimensions=dimensions)
    assert geometry.stack == bom.stack
    for index, joint in enumerate(bom.stack.joints):
        pin = geometry.components["joint_pins"][index * 64:(index + 1) * 64]
        assert np.min(pin[..., 2]) == pytest.approx(joint.pin_z_min)
        assert np.max(pin[..., 2]) == pytest.approx(joint.pin_z_max)
        assert np.ptp(pin[..., 2]) == pytest.approx(joint.pin_length_mm)
    spacer_ranges = [
        z_range
        for joint in bom.stack.joints
        for z_range in joint.spacer_ranges
    ]
    spacers = geometry.components["joint_spacers"].reshape(-1, 64, 3, 3)
    assert len(spacers) == len(spacer_ranges) == 5
    for spacer, (z0, z1) in zip(spacers, spacer_ranges):
        assert np.min(spacer[..., 2]) == pytest.approx(z0)
        assert np.max(spacer[..., 2]) == pytest.approx(z1)
    washer = geometry.components["joint_washers"]
    assert washer.shape == (64, 3, 3)
    assert np.min(washer[..., 2]) == pytest.approx(13.0)
    assert np.max(washer[..., 2]) == pytest.approx(13.5)


def test_multi_speed_profile_has_time_speed_direction_and_required_torque() -> None:
    profiles = generate_multi_speed(
        reference(), flat_walk(), EvalConfig(), speed_scales=(0.5, 1.0, 2.0), sample_rate_hz=60.0
    )
    assert [profile.speed_scale for profile in profiles] == [0.5, 1.0, 2.0]
    assert profiles[0].period_s == 2.0 and profiles[1].period_s == 1.0 and profiles[2].period_s == 0.5
    for profile in profiles:
        assert len(profile.time_s) == round(profile.period_s * 60.0)
        assert profile.time_s[0] == 0.0 and profile.time_s[-1] < profile.period_s
        assert profile.q_rad.shape == profile.dq_rad_s.shape == profile.torque_nm.shape
        assert {"CW", "CCW"} <= set(profile.direction.reshape(-1))
        assert np.all(np.isfinite(profile.rpm))
        for requirement in profile.requirements:
            assert requirement.peak_torque_nm > 0.0
            assert requirement.rms_torque_nm > 0.0
            assert requirement.peak_speed_rad_s > 0.0
            assert requirement.peak_speed_rpm > 0.0
            assert requirement.within_selected_limits is None
    ratio = profiles[2].requirements[0].peak_speed_rad_s / profiles[0].requirements[0].peak_speed_rad_s
    assert ratio == pytest.approx(4.0, rel=0.08)


def test_custom_cycle_periods() -> None:
    profiles = generate_multi_speed(
        reference(), flat_walk(), EvalConfig(), custom_periods_s=(2.5, 0.8), sample_rate_hz=20.0
    )
    assert [profile.period_s for profile in profiles] == [2.5, 0.8]
    assert [len(profile.time_s) for profile in profiles] == [50, 16]


def test_motor_control_csv_json_export(tmp_path: Path) -> None:
    profile = generate_motor_profile(reference(), flat_walk(), EvalConfig(), sample_rate_hz=25.0)
    outputs = export_motor_control([profile], tmp_path / "control")
    csv_path = outputs["csv"][0]
    json_path = outputs["json"][0]
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert len(rows) == 26
    assert rows[1][9] in {"CW", "CCW", "HOLD"}
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert not payload["motor_selected"]
    assert payload["columns"] == list(CSV_COLUMNS)
    assert len(payload["samples"]) == 25
    assert all(item["peak_torque_nm"] > 0.0 for item in payload["required"])
    assert outputs["summary"].exists()


def test_dogbone_mesh_is_watertight_outward_and_exactly_dimensioned() -> None:
    mesh = rounded_dogbone_mesh(90.0, 20.0, 4.0, 5.0, segments_per_half=24)
    report = validate_mesh(mesh)
    assert report["triangle_count"] > 0
    assert report["watertight"] and report["positive_outward_volume"]
    assert report["nonmanifold_edges"] == 0
    lower, upper = mesh.bounds_mm
    np.testing.assert_allclose(lower, [-10.0, -10.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(upper, [100.0, 10.0, 4.0], atol=1e-9)
    normals = np.cross(mesh.triangles[:, 1] - mesh.triangles[:, 0], mesh.triangles[:, 2] - mesh.triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    assert np.all(lengths > 0.0)
    unit = normals / lengths[:, None]
    assert np.all(np.isfinite(unit)) and np.allclose(np.linalg.norm(unit, axis=1), 1.0)


def test_binary_and_ascii_stl_exports(tmp_path: Path) -> None:
    paths = export_link_stls(90.0, 80.0, tmp_path, thickness_mm=4.0)
    assert set(paths) == {"link_a", "link_b"}
    binary = paths["link_a"].read_bytes()
    count = struct.unpack("<I", binary[80:84])[0]
    assert len(binary) == 84 + 50 * count
    assert count > 0
    mesh = rounded_dogbone_mesh(80.0)
    ascii_path = write_stl(mesh, tmp_path / "ascii.stl", binary=False)
    text = ascii_path.read_text(encoding="ascii")
    assert text.startswith("solid dogbone") and text.rstrip().endswith("endsolid dogbone")


def test_quasi_static_standing_puts_distal_links_in_compression_and_matches_free_body() -> None:
    params = reference()
    path_report = evaluate_design(params, flat_walk(), EvalConfig())
    sample = quasi_static_path(params, path_report, 80.0)
    assert np.all(sample.axial_n < 0.0)
    assert sample.proximal_axial_n is not None and sample.proximal_axial_n.shape == sample.axial_n.shape

    q = np.asarray(path_report.q_wrapped, dtype=float)
    feet = np.asarray(path_report.p_target, dtype=float)
    left = np.asarray(path_report.knee_left, dtype=float)
    right = np.asarray(path_report.knee_right, dtype=float)
    u_left = (left - feet) / params.b
    u_right = (right - feet) / params.b
    n_left = np.column_stack((-np.sin(q[:, 0]), np.cos(q[:, 0])))
    n_right = np.column_stack((-np.sin(q[:, 1]), np.cos(q[:, 1])))
    tau_fb_left = 1e-3 * params.a * sample.axial_n[:, 0] * np.sum(u_left * n_left, axis=1)
    tau_fb_right = 1e-3 * params.a * sample.axial_n[:, 1] * np.sum(u_right * n_right, axis=1)
    np.testing.assert_allclose(sample.torque_nm[:, 0], tau_fb_left, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(sample.torque_nm[:, 1], tau_fb_right, atol=1e-9, rtol=0.0)


def test_auto_thickness_scales_with_buckling_and_proximal_bending() -> None:
    materials = load_material_library()["materials"]
    pla_mat = materials["PLA"]
    alu_mat = materials["Aluminum 6061-T6"]
    hardware = load_hardware_library()
    cfg = EvalConfig()
    ref_params = reference()
    walk = flat_walk()

    sr_40 = analyze_structure(
        ref_params, [walk], cfg, "PLA", pla_mat, LoadSpec(value_n=40.0), ManufacturingSpec(), hardware
    )
    assert sr_40.peak_compression_n["b"] > 0.0
    assert sr_40.proximal_bending_mpa > 0.0
    assert "bending_a_sf" in sr_40.safety_factors
    assert sr_40.safety_factors["buckling_b_sf"] < 10.0
    assert sr_40.thickness_mm == pytest.approx(4.0)
    assert governing_failure_mode(sr_40.safety_factors) == "Buckling (Link b)"

    sr_100 = analyze_structure(
        ref_params, [walk], cfg, "PLA", pla_mat, LoadSpec(value_n=100.0), ManufacturingSpec(), hardware
    )
    assert sr_100.thickness_mm == pytest.approx(7.0)
    assert governing_failure_mode(sr_100.safety_factors) == "Bending (Link a)"

    sr_100_alu = analyze_structure(
        ref_params,
        [walk],
        cfg,
        "Aluminum 6061-T6",
        alu_mat,
        LoadSpec(value_n=100.0),
        ManufacturingSpec(material="Aluminum 6061-T6"),
        hardware,
    )
    assert sr_100_alu.thickness_mm < sr_100.thickness_mm

    big_params = MechanismParams(150.0, 140.0, 280.0, (125.0, 320.0), (275.0, 320.0))
    big_pts = walk.points.copy()
    big_pts[:, 0] += 90.0
    sr_big = analyze_structure(
        big_params,
        [TaskPath(big_pts, "Big")],
        cfg,
        "PLA",
        pla_mat,
        LoadSpec(value_n=100.0),
        ManufacturingSpec(),
        hardware,
    )
    assert sr_big.thickness_mm >= 10.0
    assert sr_big.thickness_mm > sr_100.thickness_mm

    # Weak-axis Euler buckling uses min(w * t^3, t * w^3) / 12 when thickness > link_width.
    thick = analyze_structure(
        ref_params,
        [walk],
        cfg,
        "PLA",
        pla_mat,
        LoadSpec(value_n=40.0),
        ManufacturingSpec(auto_thickness=False, thickness_mm=30.0, link_width_mm=20.0),
        hardware,
    )
    expected_inertia = (30.0 * 20.0**3) / 12.0
    expected_pcr_b = np.pi**2 * pla_mat["youngs_modulus_mpa"] * expected_inertia / ref_params.b**2
    assert thick.buckling_critical_n["b"] == pytest.approx(expected_pcr_b)

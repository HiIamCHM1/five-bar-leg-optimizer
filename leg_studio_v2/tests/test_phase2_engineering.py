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
from leg_studio_v2.core.types import EvalConfig, MechanismParams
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
from leg_studio_v2.engineering.structural import analyze_structure, quasi_static_path, recommend_bom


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
    with pytest.raises(ValueError, match="pin/bore"):
        analyze_structure(
            reference(),
            [flat_walk()],
            EvalConfig(),
            "PLA",
            pla(),
            LoadSpec(value_n=500.0),
            ManufacturingSpec(),
        )


def test_structured_bom_selection_and_z_stack() -> None:
    bom = recommend_bom(4.0, 5.0, load_hardware_library())
    assert {item.category for item in bom.items} == {"screws", "nuts", "bearings", "spacers", "plates"}
    bearing = next(item for item in bom.items if item.category == "bearings")
    assert bearing.item_id == "bearing_685"
    assert all(item.quantity > 0 for item in bom.items)
    assert "4.0 mm link" in bom.z_stack and "685" in bom.z_stack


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

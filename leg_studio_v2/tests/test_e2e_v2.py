from __future__ import annotations

import csv
import json
import struct
from pathlib import Path

import numpy as np

from leg_studio_v2.core.io_project import (
    LoadSpec,
    ProjectState,
    load_project,
    project_to_dict,
    result_to_dict,
    save_project,
)
from leg_studio_v2.core.optimizer import optimize_three_goals
from leg_studio_v2.core.packaging import BoundingBox, MotorMount, snap_box_to_ground
from leg_studio_v2.core.paths import flat_walk, stair_up
from leg_studio_v2.core.types import EvalConfig, MechanismParams, TaskPath
from leg_studio_v2.engineering.libraries import load_material_library
from leg_studio_v2.engineering.motor_control import export_motor_control, generate_multi_speed
from leg_studio_v2.engineering.stl_export import export_link_stls
from leg_studio_v2.engineering.structural import analyze_structure


def test_two_path_end_to_end_unlocked_and_lock_a(tmp_path: Path) -> None:
    flat = TaskPath(flat_walk().points + np.array([0.0, 20.0]), "Flat Walk")
    stair = TaskPath(stair_up().points + np.array([0.0, 30.0]), "Stair Up")
    paths = (flat, stair)
    assert min(np.min(path.points[:, 1]) for path in paths) > 0.0
    mount = MotorMount()
    original_motors = (mount.motor_a, mount.motor_b)
    snapped = snap_box_to_ground(BoundingBox(width_mm=400.0, height_mm=400.0, y_min_mm=0.0), paths, mount)
    assert snapped.box.y_min == min(np.min(path.points[:, 1]) for path in paths)
    assert (snapped.mount.motor_a, snapped.mount.motor_b) == original_motors

    config = EvalConfig(sample_spacing_mm=4.0, packaging_box=snapped.box)
    initial = MechanismParams(mount.distance, 90.0, 90.0, mount.motor_a, mount.motor_b)
    unlocked = optimize_three_goals(paths, config, initial, max_iterations=10, population_size=6)
    locked_a = optimize_three_goals(
        paths, config, initial, lock_a=True, max_iterations=10, population_size=6
    )
    assert set(unlocked) == set(locked_a)
    for result in unlocked.values():
        assert not result.lock_a and not result.lock_b
        assert result.found_feasible and result.verified_feasible
    for result in locked_a.values():
        assert result.lock_a and not result.lock_b
        assert result.params.a == 90.0
        assert result.found_feasible and result.verified_feasible

    selected = unlocked["balanced"]
    materials = load_material_library()["materials"]
    structural = analyze_structure(
        selected.params,
        paths,
        config,
        "PLA",
        materials["PLA"],
        LoadSpec(value_n=20.0),
        ProjectState(paths=paths).manufacturing,
    )
    assert structural.overall_safety_factor >= 2.0
    assert structural.thickness_mm % 0.5 == 0.0
    assert {item.category for item in structural.bom.items} == {
        "screws",
        "nuts",
        "bearings",
        "spacers",
        "plates",
    }

    profiles = generate_multi_speed(
        selected.params,
        flat,
        config,
        speed_scales=(0.5, 1.0, 2.0),
        sample_rate_hz=40.0,
        foot_load_n=20.0,
    )
    motor_outputs = export_motor_control(profiles, tmp_path / "motor_control")
    assert len(motor_outputs["csv"]) == len(motor_outputs["json"]) == 3
    with motor_outputs["csv"][0].open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][0] == "time_s"
    assert rows[0][9:11] == ["dir1", "dir2"]
    payload = json.loads(motor_outputs["json"][0].read_text(encoding="utf-8"))
    assert not payload["motor_selected"]
    assert len(payload["required"]) == 2

    stl_paths = export_link_stls(
        selected.params.a,
        selected.params.b,
        tmp_path / "stl",
        thickness_mm=structural.thickness_mm,
    )
    for path in stl_paths.values():
        binary = path.read_bytes()
        triangle_count = struct.unpack("<I", binary[80:84])[0]
        assert triangle_count > 0
        assert len(binary) == 84 + 50 * triangle_count

    serialized_results = {
        f"unlocked:{goal}": result_to_dict(result) for goal, result in unlocked.items()
    }
    serialized_results.update(
        {f"lock_a:{goal}": result_to_dict(result) for goal, result in locked_a.items()}
    )
    project = ProjectState(
        paths=paths,
        box=snapped.box,
        mount=mount,
        a_mm=selected.params.a,
        b_mm=selected.params.b,
        optimization_results=serialized_results,
    )
    project_path = save_project(project, tmp_path / "project.json")
    restored = load_project(project_path)
    assert project_to_dict(restored) == project_to_dict(project)
    assert restored.mount.motor_a == original_motors[0]
    assert restored.mount.motor_b == original_motors[1]
    assert len(restored.optimization_results) == 6
    assert restored.box.y_min == snapped.box.y_min

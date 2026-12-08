"""Regression tests for box- & path-aware adaptive link-length bounds."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.io_project import (
    LoadSpec,
    ManufacturingSpec,
    ProjectState,
    load_project,
    save_project,
)
from leg_studio_v2.core.optimizer import optimize_design
from leg_studio_v2.core.packaging import BoundingBox, MotorMount
from leg_studio_v2.core.types import (
    PHYSICAL_MIN_LINK_MM,
    EvalConfig,
    MechanismParams,
    TaskPath,
    compute_adaptive_link_bounds,
)
from leg_studio_v2.engineering.libraries import load_hardware_library, load_material_library
from leg_studio_v2.engineering.motor_control import generate_motor_profile
from leg_studio_v2.engineering.structural import analyze_structure
from leg_studio_v2.ui.app import LegStudioWindow


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def _large_box_path() -> TaskPath:
    """Ground-level walking loop inside a 1000 x 1000 mm box: x in [350, 650], y in [0, 120]."""
    points = np.array(
        [
            [350.0, 0.0],
            [425.0, 0.0],
            [500.0, 0.0],
            [575.0, 0.0],
            [650.0, 0.0],
            [620.0, 70.0],
            [550.0, 115.0],
            [500.0, 120.0],
            [450.0, 115.0],
            [380.0, 70.0],
        ],
        dtype=float,
    )
    return TaskPath(points, name="Large Box Walk")


def _compact_box_path() -> TaskPath:
    """Small ground-level walking loop inside a 150 x 150 mm box: x in [60, 90], y in [0, 20]."""
    points = np.array(
        [
            [60.0, 0.0],
            [70.0, 0.0],
            [80.0, 0.0],
            [90.0, 0.0],
            [86.0, 12.0],
            [75.0, 20.0],
            [64.0, 12.0],
        ],
        dtype=float,
    )
    return TaskPath(points, name="Compact Box Walk")


def test_large_box_1000mm_optimization_and_gui(qt_app) -> None:
    box = BoundingBox(width_mm=1000.0, height_mm=1000.0, wall_margin_mm=20.0)
    mount = MotorMount((350.0, 800.0), (650.0, 800.0))
    path = _large_box_path()

    a_bounds, b_bounds = compute_adaptive_link_bounds(
        box.width_mm, box.height_mm, mount.motor_a, mount.motor_b, paths=(path,)
    )
    assert a_bounds[0] <= PHYSICAL_MIN_LINK_MM
    assert b_bounds[0] <= PHYSICAL_MIN_LINK_MM
    assert a_bounds[1] > 180.0
    assert b_bounds[1] > 180.0
    assert a_bounds[1] >= 1414.2

    # Headless EvalConfig without explicit bounds uses adaptive bounds for the 1000 x 1000 mm box.
    config = EvalConfig(packaging_box=box, sample_spacing_mm=15.0)
    assert config.a_bounds[1] > 180.0
    assert config.b_bounds[1] > 180.0

    initial = MechanismParams(mount.distance, 350.0, 600.0, mount.motor_a, mount.motor_b)
    result = optimize_design(
        [path],
        config,
        initial,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=50,
        population_size=12,
        check_tolerance=False,
    )
    assert result.found_feasible is True
    assert result.verified_feasible is True
    assert result.success is True
    assert result.params.a > 180.0 or result.params.b > 180.0

    # Verify motor control and structural analysis handle large links cleanly without NaN.
    profile = generate_motor_profile(result.params, path, config, foot_load_n=40.0)
    assert np.all(np.isfinite(profile.torque_nm))
    assert np.all(np.isfinite(profile.rpm))
    materials = load_material_library()["materials"]
    hardware = load_hardware_library()
    structural = analyze_structure(
        result.params,
        [path],
        config,
        "Aluminum 6061-T6",
        materials["Aluminum 6061-T6"],
        LoadSpec(value_n=40.0),
        ManufacturingSpec(material="Aluminum 6061-T6", auto_thickness=True),
        hardware,
    )
    assert np.isfinite(structural.overall_safety_factor)
    assert structural.overall_safety_factor >= 2.0

    # GUI spinboxes and automatic box-resize bound refresh.
    window = LegStudioWindow()
    try:
        window.box_width.setValue(1000.0)
        window.box_height.setValue(1000.0)
        window.wall_margin.setValue(20.0)
        window.motor_a_x.setValue(350.0)
        window.motor_a_y.setValue(800.0)
        window.motor_b_x.setValue(650.0)
        window.motor_b_y.setValue(800.0)

        assert window.a_spin.maximum() >= 5000.0
        assert window.b_spin.maximum() >= 5000.0
        window.a_spin.setValue(400.0)
        window.b_spin.setValue(650.0)
        assert window.a_spin.value() == pytest.approx(400.0)
        assert window.b_spin.value() == pytest.approx(650.0)

        assert window.eval_config.a_bounds[1] >= 1414.2
        assert window.eval_config.b_bounds[1] >= 1414.2
    finally:
        window.close()


def test_compact_box_150mm_optimization_and_gui(qt_app) -> None:
    box = BoundingBox(width_mm=150.0, height_mm=150.0, wall_margin_mm=5.0)
    mount = MotorMount((55.0, 110.0), (95.0, 110.0))
    path = _compact_box_path()

    a_bounds, b_bounds = compute_adaptive_link_bounds(
        box.width_mm, box.height_mm, mount.motor_a, mount.motor_b, paths=(path,)
    )
    assert a_bounds[0] < 60.0
    assert b_bounds[0] < 80.0
    assert a_bounds[0] <= PHYSICAL_MIN_LINK_MM
    assert b_bounds[0] <= PHYSICAL_MIN_LINK_MM

    config = EvalConfig(packaging_box=box, sample_spacing_mm=0.8)
    assert config.a_bounds[0] < 60.0
    assert config.b_bounds[0] < 80.0

    initial = MechanismParams(mount.distance, 45.0, 70.0, mount.motor_a, mount.motor_b)
    result = optimize_design(
        [path],
        config,
        initial,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=50,
        population_size=12,
        check_tolerance=False,
    )
    assert result.found_feasible is True
    assert result.verified_feasible is True
    assert result.success is True
    assert result.params.a < 60.0 or result.params.b < 80.0

    # Also verify a compact design with BOTH a < 60 and b < 80 is coarse+dense feasible.
    compact_both = optimize_design(
        [path],
        config,
        initial,
        lock_b=True,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=30,
        population_size=10,
        check_tolerance=False,
    )
    assert compact_both.found_feasible is True
    assert compact_both.verified_feasible is True
    assert compact_both.params.a < 60.0
    assert compact_both.params.b < 80.0

    # Verify motor control and structural analysis handle compact links cleanly without NaN.
    profile = generate_motor_profile(result.params, path, config, foot_load_n=10.0)
    assert np.all(np.isfinite(profile.torque_nm))
    assert np.all(np.isfinite(profile.rpm))
    materials = load_material_library()["materials"]
    hardware = load_hardware_library()
    structural = analyze_structure(
        result.params,
        [path],
        config,
        "PLA",
        materials["PLA"],
        LoadSpec(value_n=10.0),
        ManufacturingSpec(material="PLA", auto_thickness=True),
        hardware,
    )
    assert np.isfinite(structural.overall_safety_factor)
    assert structural.overall_safety_factor >= 2.0

    # GUI spinboxes accept compact values without clamping up to 60 or 80.
    window = LegStudioWindow()
    try:
        window.box_width.setValue(150.0)
        window.box_height.setValue(150.0)
        window.wall_margin.setValue(5.0)
        window.motor_a_x.setValue(55.0)
        window.motor_a_y.setValue(110.0)
        window.motor_b_x.setValue(95.0)
        window.motor_b_y.setValue(110.0)

        assert window.a_spin.minimum() == pytest.approx(5.0)
        assert window.b_spin.minimum() == pytest.approx(5.0)
        window.a_spin.setValue(25.0)
        window.b_spin.setValue(45.0)
        assert window.a_spin.value() == pytest.approx(25.0)
        assert window.b_spin.value() == pytest.approx(45.0)

        assert window.eval_config.a_bounds[0] < 60.0
        assert window.eval_config.b_bounds[0] < 80.0
    finally:
        window.close()


def test_explicit_bounds_are_strictly_preserved() -> None:
    box = BoundingBox(width_mm=1000.0, height_mm=1000.0, wall_margin_mm=20.0)
    mount = MotorMount((350.0, 800.0), (650.0, 800.0))
    path = _large_box_path()

    # Explicitly cap a_bounds=(60, 180) and b_bounds=(50, 180) on a 1000 mm box:
    # the optimizer must honor those exact bounds and NOT silently expand them.
    explicit_config = EvalConfig(
        a_bounds=(60.0, 180.0),
        b_bounds=(50.0, 180.0),
        packaging_box=box,
        sample_spacing_mm=20.0,
    )
    assert explicit_config.a_bounds == (60.0, 180.0)
    assert explicit_config.b_bounds == (50.0, 180.0)

    initial = MechanismParams(mount.distance, 100.0, 120.0, mount.motor_a, mount.motor_b)
    result = optimize_design(
        [path],
        explicit_config,
        initial,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=10,
        population_size=6,
        check_tolerance=False,
    )
    assert 60.0 <= result.params.a <= 180.0
    assert 50.0 <= result.params.b <= 180.0
    assert result.found_feasible is False

    # Also verify explicit bounds on a compact mechanism are strictly respected.
    compact_box = BoundingBox(width_mm=150.0, height_mm=150.0, wall_margin_mm=5.0)
    compact_mount = MotorMount((55.0, 110.0), (95.0, 110.0))
    compact_path = _compact_box_path()
    compact_explicit = EvalConfig(
        a_bounds=(60.0, 180.0),
        b_bounds=(50.0, 180.0),
        packaging_box=compact_box,
        sample_spacing_mm=4.0,
    )
    compact_init = MechanismParams(
        compact_mount.distance, 70.0, 80.0, compact_mount.motor_a, compact_mount.motor_b
    )
    compact_result = optimize_design(
        [compact_path],
        compact_explicit,
        compact_init,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=10,
        population_size=6,
        check_tolerance=False,
    )
    assert 60.0 <= compact_result.params.a <= 180.0
    assert 50.0 <= compact_result.params.b <= 180.0


def test_json_roundtrip_preserves_compact_and_large_links(tmp_path: Path, qt_app) -> None:
    compact_box = BoundingBox(width_mm=150.0, height_mm=150.0, wall_margin_mm=5.0)
    compact_mount = MotorMount((55.0, 110.0), (95.0, 110.0))
    compact_project = ProjectState(
        paths=(_compact_box_path(),),
        box=compact_box,
        mount=compact_mount,
        a_mm=24.5,
        b_mm=46.25,
        lock_a=True,
        lock_b=False,
        eval_config=EvalConfig(
            a_bounds=(7.5, 212.1),
            b_bounds=(7.5, 212.1),
            packaging_box=compact_box,
        ),
    )
    compact_file = save_project(compact_project, tmp_path / "compact.json")
    loaded_compact = load_project(compact_file)
    assert loaded_compact.a_mm == pytest.approx(24.5)
    assert loaded_compact.b_mm == pytest.approx(46.25)
    assert loaded_compact.eval_config.a_bounds == pytest.approx((7.5, 212.1))
    assert loaded_compact.eval_config.b_bounds == pytest.approx((7.5, 212.1))

    large_box = BoundingBox(width_mm=1000.0, height_mm=1000.0, wall_margin_mm=20.0)
    large_mount = MotorMount((350.0, 800.0), (650.0, 800.0))
    large_project = ProjectState(
        paths=(_large_box_path(),),
        box=large_box,
        mount=large_mount,
        a_mm=412.75,
        b_mm=685.5,
        lock_a=False,
        lock_b=True,
        eval_config=EvalConfig(
            a_bounds=(10.0, 1414.2),
            b_bounds=(10.0, 1414.2),
            packaging_box=large_box,
        ),
    )
    large_file = save_project(large_project, tmp_path / "large.json")
    loaded_large = load_project(large_file)
    assert loaded_large.a_mm == pytest.approx(412.75)
    assert loaded_large.b_mm == pytest.approx(685.5)
    assert loaded_large.eval_config.a_bounds == pytest.approx((10.0, 1414.2))
    assert loaded_large.eval_config.b_bounds == pytest.approx((10.0, 1414.2))

    # Also verify GUI load_project_file preserves exact link lengths and bounds without clamping.
    window = LegStudioWindow()
    try:
        window.load_project_file(compact_file)
        assert window.a_spin.value() == pytest.approx(24.5)
        assert window.b_spin.value() == pytest.approx(46.25)
        assert window.eval_config.a_bounds == pytest.approx((7.5, 212.1))
        assert window.eval_config.b_bounds == pytest.approx((7.5, 212.1))

        window.load_project_file(large_file)
        assert window.a_spin.value() == pytest.approx(412.75)
        assert window.b_spin.value() == pytest.approx(685.5)
        assert window.eval_config.a_bounds == pytest.approx((10.0, 1414.2))
        assert window.eval_config.b_bounds == pytest.approx((10.0, 1414.2))
    finally:
        window.close()

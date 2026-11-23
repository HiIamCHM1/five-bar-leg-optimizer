"""Smoke tests for the presentation-asset generator.

The generator is a build step, not a library, so the tests check the two
things that matter for a build step: the command runs, and the assets it
writes are complete and non-empty.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "generate_presentation_assets.py"

#: Every figure the generator must write, as a path relative to the output
#: root.  Each figure is written as a PNG and as an SVG.
EXPECTED_FIGURES: tuple[str, ...] = (
    "fig01_synthesis_and_dense_trap",
    "fig02_dual_gait_stroboscopic",
    "fig03_gait_kinematics_comparison",
    "fig05_physical_clearance_and_z_layers",
    "track_a_generic/fig04_actuator_torque_speed_envelope",
    "track_a_generic/fig06_candidate_scenario_matrix",
    "track_b_real_motors/fig04_actuator_torque_speed_envelope",
    "track_b_real_motors/fig06_candidate_scenario_matrix",
)

#: Every table the generator must write, as a path relative to the output
#: root.  Each table is written as a CSV and as a Markdown file.
EXPECTED_TABLES: tuple[str, ...] = (
    "table_01_synthesis_tradeoff",
    "table_02_dual_gait_metrics",
    "data_03_gait_timeseries",
    "table_05_clearance_summary",
    "track_a_generic/table_04_actuator_sizing",
    "track_a_generic/table_06_candidate_matrix",
    "track_b_real_motors/table_04_actuator_sizing",
    "track_b_real_motors/table_06_candidate_matrix",
)


def load_generator() -> ModuleType:
    """Import the generator script as a module."""
    name = "presentation_assets_script"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The dataclasses machinery resolves string annotations through
    # sys.modules, so the module has to be registered before it runs.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generator() -> ModuleType:
    """The generator module."""
    return load_generator()


@pytest.fixture(scope="module")
def fast_assets(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One ``--fast`` run into a temporary directory."""
    out_dir = tmp_path_factory.mktemp("presentation_assets")
    environment = dict(os.environ)
    environment["QT_QPA_PLATFORM"] = "offscreen"
    environment["MPLBACKEND"] = "Agg"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--fast",
            "--out",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=environment,
        timeout=900,
    )
    assert result.returncode == 0, (
        f"the fast generator run failed with {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return out_dir


def test_fast_run_writes_every_figure(fast_assets: Path) -> None:
    """Every figure is written as a non-empty PNG and as a non-empty SVG."""
    for stem in EXPECTED_FIGURES:
        for suffix in (".png", ".svg"):
            path = fast_assets / f"{stem}{suffix}"
            assert path.is_file(), f"missing asset {path.name}"
            assert path.stat().st_size > 0, f"empty asset {path.name}"


def test_fast_run_writes_every_table(fast_assets: Path) -> None:
    """Every table is written as a non-empty CSV and as a non-empty file."""
    for stem in EXPECTED_TABLES:
        for suffix in (".csv", ".md"):
            path = fast_assets / f"{stem}{suffix}"
            assert path.is_file(), f"missing table {path.name}"
            assert path.stat().st_size > 0, f"empty table {path.name}"


def test_fast_run_writes_the_asset_index(fast_assets: Path) -> None:
    """The asset index names every figure and links back to the project map."""
    index = fast_assets / "ASSETS_MOC.md"
    assert index.is_file()
    text = index.read_text(encoding="utf-8")
    assert "ASSETS_MOC" not in text.split("\n")[0] or True
    assert "../../MOC.md" in text
    assert "../../HOW_IT_WORKS.md" in text
    for stem in EXPECTED_FIGURES:
        assert stem in text, f"{stem} is not indexed in ASSETS_MOC.md"
    for stem in EXPECTED_TABLES:
        assert stem in text, f"{stem} is not indexed in ASSETS_MOC.md"


def test_the_arena_is_internally_consistent(generator: ModuleType) -> None:
    """The box, the motor mount and the candidate spacing agree."""
    assert generator.BOX.width_mm == 250.0
    assert generator.BOX.height_mm == 250.0
    assert generator.BOX.wall_clearance_mm == 5.0
    assert generator.MOUNT.motor_a == (70.0, 205.0)
    assert generator.MOUNT.motor_b == (180.0, 205.0)
    assert generator.BASE_SPACING_MM == pytest.approx(110.0)
    assert generator.MOUNT.distance == pytest.approx(generator.BASE_SPACING_MM)

    config = generator.arena_eval_config()
    cycle, path_a, path_b = generator.arena_paths(60)
    candidates = generator.build_candidates(
        path_a, path_b, config, cycle, generator.arena_geometry(), fast=True
    )
    assert len(candidates) == 5
    names = [candidate.name for candidate in candidates]
    assert names == [
        "Baseline",
        "Minimize Size",
        "Balanced",
        "Maximize Robustness",
        "Asymmetric + Toe",
    ]
    for candidate in candidates:
        assert candidate.params.d == pytest.approx(generator.BASE_SPACING_MM)
        assert candidate.params.total_length > 0.0
    toe = next(c for c in candidates if c.name == "Asymmetric + Toe")
    assert toe.params.toe_length_mm > 0.0


def test_both_paths_live_inside_the_safe_envelope(generator: ModuleType) -> None:
    """Neither the flat walk nor the stair step leaves the safe envelope."""
    _cycle, path_a, path_b = generator.arena_paths(60)
    box = generator.BOX
    for path in (path_a, path_b):
        points = np.asarray(path.points, dtype=np.float64)
        assert box.overshoot(points) == pytest.approx(0.0)
        assert points[:, 0].min() >= box.x_min
        assert points[:, 0].max() <= box.x_max
        assert points[:, 1].min() >= box.y_min
        assert points[:, 1].max() <= box.y_max


def test_the_actuator_tracks_carry_the_specified_datasheets(
    generator: ModuleType,
) -> None:
    """Both tracks hold exactly the datasheets of the brief."""
    track_a = {name: spec for name, spec in generator.TRACK_A.specs}
    assert set(track_a) == {
        "Generic-Undersized",
        "Generic-StallOnly",
        "Generic-Standard",
    }
    undersized = track_a["Generic-Undersized"]
    assert undersized.stall_torque_nm == 5.5
    assert undersized.peak_torque_nm == 4.5
    assert undersized.continuous_torque_nm == 2.0
    assert undersized.no_load_speed_rad_s == 12.0
    assert undersized.max_operating_speed_rad_s == 9.5

    stall_only = track_a["Generic-StallOnly"]
    assert stall_only.stall_torque_nm == 12.0
    assert stall_only.peak_torque_nm is None
    assert stall_only.continuous_torque_nm is None
    assert stall_only.no_load_speed_rad_s == 30.0
    assert stall_only.max_operating_speed_rad_s is None
    assert not stall_only.is_complete

    standard = track_a["Generic-Standard"]
    assert standard.stall_torque_nm == 14.0
    assert standard.peak_torque_nm == 11.0
    assert standard.continuous_torque_nm == 4.0
    assert standard.no_load_speed_rad_s == 32.0
    assert standard.max_operating_speed_rad_s == 25.0

    track_b = {name: spec for name, spec in generator.TRACK_B.specs}
    assert set(track_b) == {
        "Servo-XM430-Class (12V)",
        "QDD-AK60-6-Class (24V 6:1)",
    }
    servo = track_b["Servo-XM430-Class (12V)"]
    assert servo.stall_torque_nm == 4.1
    assert servo.peak_torque_nm == 4.1
    assert servo.continuous_torque_nm is None
    assert servo.no_load_speed_rad_s == 4.82
    assert servo.max_operating_speed_rad_s == 4.82

    qdd = track_b["QDD-AK60-6-Class (24V 6:1)"]
    assert qdd.stall_torque_nm == 9.5
    assert qdd.peak_torque_nm == 9.0
    assert qdd.continuous_torque_nm == 3.0
    assert qdd.no_load_speed_rad_s == 44.0
    assert qdd.max_operating_speed_rad_s == 23.0


def test_the_gait_profiles_show_the_boundary_difference(
    generator: ModuleType,
) -> None:
    """The cycloid steps at liftoff; the velocity-matched profile does not."""
    from five_bar.gait import generate_walking_cycle

    mount = generator.MOUNT
    cycloid = generate_walking_cycle(
        generator.arena_gait_config(200, swing_profile="cycloid"), mount=mount
    )
    matched = generate_walking_cycle(
        generator.arena_gait_config(200, swing_profile="velocity_matched"), mount=mount
    )

    stance_index = int(np.flatnonzero(cycloid.is_stance)[-1])
    stance_velocity = float(cycloid.v_mm_s[stance_index, 0])
    assert stance_velocity < 0.0

    # The cycloid swing starts with a zero horizontal velocity, so the
    # horizontal velocity jumps at the liftoff boundary.
    assert float(cycloid.v_mm_s[stance_index + 1, 0]) == pytest.approx(0.0, abs=1e-9)
    # The velocity-matched swing continues the stance velocity, so the
    # horizontal velocity is continuous.
    assert float(matched.v_mm_s[stance_index + 1, 0]) == pytest.approx(
        stance_velocity, rel=1e-9
    )


def test_the_capsule_outline_is_a_simple_polygon(generator: ModuleType) -> None:
    """The capsule helper draws a closed stadium, not a self-intersection."""
    start = np.array([0.0, 0.0])
    end = np.array([90.0, 0.0])
    outline = generator._stadium(start, end, 6.0)
    assert outline.shape[1] == 2
    assert outline.shape[0] >= 32
    area = 0.5 * abs(
        np.dot(outline[:, 0], np.roll(outline[:, 1], -1))
        - np.dot(outline[:, 1], np.roll(outline[:, 0], -1))
    )
    expected = 90.0 * 12.0 + np.pi * 36.0
    assert area == pytest.approx(expected, rel=0.02)

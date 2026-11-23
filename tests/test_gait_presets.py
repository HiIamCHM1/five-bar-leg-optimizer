"""Reproducibility and honesty gates for the headless Gait Preset Library."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from five_bar.gait_presets import (
    export_preset_metadata_json,
    export_preset_optimizer_csv,
    export_preset_timed_csv,
    generate_preset_trajectory,
    get_gait_preset,
    list_gait_presets,
)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
PRESET_IDS = (
    "flat_walk_cheetah_bezier",
    "fast_diagonal_trot_cheetah",
    "speed_stress_test",
    "stair_ascent_ibc_step",
    "stair_ascent_normalized",
)
CLASSIFICATIONS = {
    "flat_walk_cheetah_bezier": "source_adapted",
    "fast_diagonal_trot_cheetah": "source_adapted",
    "speed_stress_test": "proposed_benchmark",
    "stair_ascent_ibc_step": "source_adapted",
    "stair_ascent_normalized": "proposed_benchmark",
}


def test_gait_presets_import_is_qt_free() -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(SRC_DIR), environment.get("PYTHONPATH", "")]
    )
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM", "QT_API"):
        environment.pop(name, None)
    script = (
        "import sys\n"
        "BLOCKED = ('PySide6', 'PyQt5', 'PyQt6', 'qtpy')\n"
        "class _Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ImportError('Qt import blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import five_bar.gait_presets\n"
        "bad = sorted(name for name in sys.modules "
        "if name.split('.')[0] in BLOCKED or name.startswith('Qt'))\n"
        "print(bad)\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(SRC_DIR.parent),
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.strip() == "[]"


def test_all_five_presets_are_finite_with_exact_identity_metadata() -> None:
    specs = list_gait_presets()
    assert tuple(spec.preset_id for spec in specs) == PRESET_IDS
    for spec in specs:
        assert spec.classification == CLASSIFICATIONS[spec.preset_id]
        assert get_gait_preset(spec.preset_id) is spec
        trajectory = generate_preset_trajectory(spec.preset_id, n_samples=100)
        assert trajectory.preset_id == spec.preset_id
        assert trajectory.classification == spec.classification
        assert trajectory.closed == spec.closed
        assert trajectory.source_url == spec.source_url
        for name in ("t_s", "p_mm", "v_mm_s", "a_mm_s2"):
            assert np.all(np.isfinite(getattr(trajectory, name)))
        assert trajectory.p_mm.shape == (100, 2)
        assert trajectory.v_mm_s.shape == (100, 2)
        assert trajectory.a_mm_s2.shape == (100, 2)
        assert trajectory.phase_name.shape == (100,)
        assert trajectory.warnings

    walk = get_gait_preset("flat_walk_cheetah_bezier")
    assert walk.source_title == (
        "MIT Cheetah-Software FootSwingTrajectory::computeSwingTrajectoryBezier"
    )
    assert walk.original_robot == "MIT Mini Cheetah"
    assert walk.original_hip_height_mm == 300.0
    assert walk.normalized["S_over_H"] == 0.40
    assert walk.normalized["lift_over_H"] == 0.20
    assert walk.timing == {"period_s": 0.80, "duty_factor": 0.75}
    assert walk.contact_schedule_metadata == {
        "gait_name": "lateral_sequence_walk",
        "leg_order": ("FL", "FR", "RL", "RR"),
        "phase_offsets": (0.0, 0.5, 0.75, 0.25),
        "has_flight_phase": False,
    }


@pytest.mark.parametrize(
    "preset_id",
    (
        "flat_walk_cheetah_bezier",
        "fast_diagonal_trot_cheetah",
        "stair_ascent_normalized",
    ),
)
def test_relative_scaling_is_exactly_three_x(preset_id: str) -> None:
    large = generate_preset_trajectory(preset_id, H_mm=300.0, n_samples=101)
    small = generate_preset_trajectory(preset_id, H_mm=100.0, n_samples=101)
    np.testing.assert_allclose(large.p_mm, 3.0 * small.p_mm, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(large.t_s, small.t_s, rtol=0.0, atol=0.0)
    assert large.period_s == small.period_s
    assert large.duty_factor == small.duty_factor


def test_absolute_ibc_terrain_is_invariant_under_hip_height_change() -> None:
    low = generate_preset_trajectory(
        "stair_ascent_ibc_step", H_mm=250.0, scale_mode="absolute"
    )
    high = generate_preset_trajectory(
        "stair_ascent_ibc_step", H_mm=350.0, scale_mode="absolute"
    )
    for trajectory in (low, high):
        assert trajectory.dimensions_mm["riser_mm"] == 178.0
        assert trajectory.dimensions_mm["tread_mm"] == 279.0
        assert trajectory.dy_at_nosing_mm == 25.0
        assert trajectory.min_euclidean_point_clearance_mm == pytest.approx(
            24.2535625, rel=1e-5
        )
    assert low.period_s == high.period_s == 0.60
    assert low.dimensions_mm == high.dimensions_mm


def test_original_dimensions_use_reference_height() -> None:
    trajectory = generate_preset_trajectory(
        "flat_walk_cheetah_bezier",
        H_mm=75.0,
        scale_mode="use_original_dimensions",
    )
    assert trajectory.H_mm == 300.0
    assert trajectory.dimensions_mm["S_mm"] == 120.0
    assert trajectory.dimensions_mm["lift_mm"] == 60.0
    assert trajectory.period_s == 0.80
    assert trajectory.duty_factor == 0.75


@pytest.mark.parametrize("preset_id", PRESET_IDS)
def test_closure_time_grid_and_exact_endpoints(preset_id: str) -> None:
    trajectory = generate_preset_trajectory(preset_id, n_samples=100)
    path = trajectory.to_task_path()
    cycle = trajectory.to_walking_cycle()
    assert path.closed == trajectory.closed
    assert cycle.task_path.closed == trajectory.closed
    np.testing.assert_array_equal(cycle.p_mm, trajectory.p_mm)
    np.testing.assert_array_equal(cycle.t_s, trajectory.t_s)
    np.testing.assert_array_equal(cycle.v_mm_s, trajectory.v_mm_s)
    np.testing.assert_array_equal(cycle.a_mm_s2, trajectory.a_mm_s2)
    if trajectory.closed:
        assert trajectory.t_s[0] == 0.0
        assert trajectory.t_s[-1] == pytest.approx(trajectory.period_s * 99.0 / 100.0)
        assert not np.allclose(trajectory.p_mm[0], trajectory.p_mm[-1])
        assert trajectory.dy_at_nosing_mm is None
        assert trajectory.min_euclidean_point_clearance_mm is None
    else:
        dimensions = trajectory.dimensions_mm
        assert trajectory.t_s[0] == 0.0
        assert trajectory.t_s[-1] == trajectory.period_s
        np.testing.assert_allclose(
            trajectory.p_mm[0],
            [-dimensions["takeoff_x_back_mm"], -trajectory.H_mm],
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            trajectory.p_mm[-1],
            [dimensions["land_x_fwd_mm"], dimensions["riser_mm"] - trajectory.H_mm],
            rtol=0.0,
            atol=0.0,
        )
        assert not np.any(trajectory.is_stance)
        assert not np.any(cycle.is_stance)


def test_speed_stress_has_walk_geometry_and_half_period() -> None:
    walk = generate_preset_trajectory("flat_walk_cheetah_bezier", H_mm=120.0)
    stress = generate_preset_trajectory("speed_stress_test", H_mm=120.0)
    assert stress.period_s == walk.period_s / 2.0
    assert stress.duty_factor == walk.duty_factor
    assert stress.dimensions_mm == walk.dimensions_mm
    np.testing.assert_allclose(stress.p_mm, walk.p_mm, rtol=0.0, atol=1e-12)


def test_csv_and_strict_json_exporters(tmp_path: Path) -> None:
    for preset_id in PRESET_IDS:
        trajectory = generate_preset_trajectory(preset_id, n_samples=100)
        optimizer = export_preset_optimizer_csv(
            trajectory, tmp_path / f"{preset_id}_optimizer.csv"
        )
        timed = export_preset_timed_csv(
            trajectory, tmp_path / f"{preset_id}_timed.csv"
        )
        metadata = export_preset_metadata_json(
            trajectory, tmp_path / f"{preset_id}_meta.json"
        )
        assert optimizer.read_text(encoding="utf-8").splitlines()[0] == "x,y"
        assert timed.read_text(encoding="utf-8").splitlines()[0] == (
            "time_s,x_mm,y_mm,phase"
        )
        with optimizer.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        assert len(rows) == trajectory.n_samples + 1
        with timed.open(encoding="utf-8", newline="") as stream:
            timed_rows = list(csv.reader(stream))
        assert len(timed_rows) == trajectory.n_samples + 1
        assert timed_rows[-1][0] == format(float(trajectory.t_s[-1]), ".17g")

        def reject_constant(value: str) -> None:
            raise AssertionError(f"non-RFC-8259 constant: {value}")

        payload = json.loads(
            metadata.read_text(encoding="utf-8"), parse_constant=reject_constant
        )
        for key in (
            "source_url",
            "classification",
            "scale_mode",
            "reference_H_mm",
            "units",
            "closed",
            "timing",
            "contact_schedule_metadata",
            "phase_definitions",
            "stair_point_clearance_mm",
            "assumptions_and_discontinuities",
        ):
            assert key in payload
        assert payload["preset_id"] == preset_id
        assert payload["closed"] == trajectory.closed

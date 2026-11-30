from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from leg_studio_v2.core.evaluator import evaluate_design, evaluate_paths
from leg_studio_v2.core.io_project import (
    LoadSpec,
    ManufacturingSpec,
    MotorSelection,
    ProjectState,
    load_project,
    project_to_dict,
    result_to_dict,
    save_project,
)
from leg_studio_v2.core.optimizer import optimize_design, optimize_three_goals
from leg_studio_v2.core.packaging import BoundingBox, MotorMount, ground_y, snap_box_to_ground
from leg_studio_v2.core.paths import chaikin_smooth, export_path_csv, flat_walk, import_path_csv, stair_up
from leg_studio_v2.core.types import EvalConfig, MechanismParams, TaskPath


def reference() -> MechanismParams:
    mount = MotorMount()
    return MechanismParams(mount.distance, 90.0, 90.0, mount.motor_a, mount.motor_b)


def custom_path() -> TaskPath:
    points = flat_walk().points.copy()
    points[:, 0] = 110.0 + 0.9 * (points[:, 0] - 110.0)
    points[:, 1] += 5.0
    return TaskPath(points, "Custom")


def test_paths_are_strictly_closed_and_smoothable() -> None:
    with pytest.raises(ValueError, match="closed"):
        TaskPath(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), closed=False)
    with pytest.raises(ValueError, match="three"):
        TaskPath(np.array([[0.0, 0.0], [1.0, 0.0]]))
    source = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    smoothed = chaikin_smooth(source, 2)
    path = TaskPath(smoothed)
    assert len(smoothed) == 16
    assert not np.allclose(smoothed[0], smoothed[-1])
    assert path.closed
    assert flat_walk().closed and stair_up().closed


def test_path_csv_round_trip(tmp_path: Path) -> None:
    target = export_path_csv(flat_walk(), tmp_path / "gait.csv")
    restored = import_path_csv(target)
    assert restored.closed
    np.testing.assert_allclose(restored.points, flat_walk().points)


@pytest.mark.parametrize("path_count", [1, 2, 3])
def test_multi_path_engine_uses_one_symmetrical_linkage(path_count: int) -> None:
    paths = [flat_walk(), stair_up(), custom_path()][:path_count]
    report = evaluate_paths(reference(), paths, EvalConfig())
    assert report.feasible
    assert len(report.reports) == path_count
    assert report.params.a == 90.0 and report.params.b == 90.0
    for path_report in report.reports:
        assert np.all(path_report.knee_left[:, 1] > path_report.p_target[:, 1])
        assert np.all(path_report.knee_right[:, 1] > path_report.p_target[:, 1])
        assert np.nanmin(path_report.mu1) >= 0.05
        assert np.nanmin(path_report.mu2) >= 0.05


def test_knee_above_foot_is_a_hard_violation() -> None:
    mount = MotorMount()
    params = MechanismParams(mount.distance, 110.0, 90.0, mount.motor_a, mount.motor_b)
    report = evaluate_design(params, flat_walk(), EvalConfig())
    assert not report.feasible
    assert "knee_above_foot" in report.rejection_reasons
    assert report.min_knee_clearance_mm < 0.0


def test_singularity_thresholds_are_enforced() -> None:
    strict = EvalConfig(mu1_min=0.9, mu2_min=0.9)
    report = evaluate_design(reference(), flat_walk(), strict)
    assert not report.feasible
    assert "margin" in report.rejection_reasons
    assert EvalConfig().mu1_min == EvalConfig().mu2_min == 0.05


def test_ground_snap_moves_only_box_across_all_paths() -> None:
    first = flat_walk()
    shifted = TaskPath(stair_up().points + np.array([0.0, 37.0]), "High Stair")
    mount = MotorMount((60.0, 230.0), (180.0, 230.0))
    original = BoundingBox(height_mm=300.0, y_min_mm=0.0)
    result = snap_box_to_ground(original, [first, shifted, custom_path()], mount)
    assert result.box.y_min == pytest.approx(ground_y([first, shifted, custom_path()]))
    assert result.box.y_max == pytest.approx(result.box.y_min + original.height_mm)
    assert result.box.bottom_margin_mm == 0.0
    assert result.mount.motor_a == mount.motor_a
    assert result.mount.motor_b == mount.motor_b
    assert not result.warnings


def test_top_wall_and_horizontal_guards_are_structured_and_nonblocking() -> None:
    mount = MotorMount((60.0, 230.0), (180.0, 230.0))
    result = snap_box_to_ground(BoundingBox(height_mm=150.0), [flat_walk()], mount)
    assert {warning.code for warning in result.warnings} == {"motor_above_top_clearance"}
    assert all("Increase box height" in warning.message for warning in result.warnings)
    outside = MotorMount((-100.0, 180.0), (20.0, 180.0))
    horizontal = snap_box_to_ground(BoundingBox(), [flat_walk()], outside)
    assert any(warning.code == "motor_outside_horizontal_clearance" for warning in horizontal.warnings)


def test_both_locked_skips_search_and_runs_dense_verification() -> None:
    result = optimize_design(
        [flat_walk(), stair_up()], EvalConfig(), reference(), lock_a=True, lock_b=True
    )
    assert result.n_evaluations == 1
    assert result.params.a == result.params.b == 90.0
    assert result.found_feasible and result.verified_feasible and result.success
    assert all(
        dense.n_samples >= 4 * coarse.n_samples
        for coarse, dense in zip(result.report.reports, result.verified_report.reports)
    )


@pytest.mark.parametrize(
    ("lock_a", "lock_b"),
    [(False, False), (True, False), (False, True)],
)
def test_independent_link_locks(lock_a: bool, lock_b: bool) -> None:
    result = optimize_design(
        [flat_walk()],
        EvalConfig(sample_spacing_mm=6.0),
        reference(),
        lock_a=lock_a,
        lock_b=lock_b,
        max_iterations=1,
        population_size=3,
    )
    assert result.n_evaluations > 1
    if lock_a:
        assert result.params.a == 90.0
    if lock_b:
        assert result.params.b == 90.0
    assert all(
        dense.n_samples >= 4 * coarse.n_samples
        for coarse, dense in zip(result.report.reports, result.verified_report.reports)
    )


def test_three_goals_keep_dual_verdict_contract() -> None:
    results = optimize_three_goals(
        [flat_walk()], EvalConfig(), reference(), lock_a=True, lock_b=True
    )
    assert set(results) == {"minimize_size", "balanced", "maximize_robustness"}
    assert all(result.found_feasible and result.verified_feasible for result in results.values())
    assert results["minimize_size"].objective == pytest.approx(360.0)
    assert results["maximize_robustness"].objective != results["minimize_size"].objective


def test_full_project_json_round_trip(tmp_path: Path) -> None:
    result = optimize_design([flat_walk()], EvalConfig(), reference(), lock_a=True, lock_b=True)
    project = ProjectState(
        paths=(flat_walk(), stair_up(), custom_path()),
        box=BoundingBox(width_mm=260.0, height_mm=250.0, wall_margin_mm=12.0),
        mount=MotorMount(),
        a_mm=90.0,
        b_mm=90.0,
        lock_a=True,
        motor=MotorSelection("Custom Motor", "custom", 120.0, 42.0, "42 x 42 x 60 mm", 5.0, custom=True),
        load=LoadSpec(mode="range", minimum_n=40.0, maximum_n=180.0),
        manufacturing=ManufacturingSpec(material="PETG", auto_thickness=False, thickness_mm=6.0),
        optimization_results={result.goal: result_to_dict(result)},
    )
    target = save_project(project, tmp_path / "project.json")
    restored = load_project(target)
    assert project_to_dict(restored) == project_to_dict(project)
    assert len(restored.paths) == 3
    assert restored.motor.kv == 120.0
    assert restored.load.design_load_n == 180.0
    raw = target.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    json.loads(raw)


def test_project_rejects_nonfinite_values(tmp_path: Path) -> None:
    project = ProjectState(paths=(flat_walk(),))
    payload = project_to_dict(project)
    payload["links"]["a_mm"] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        save_project(replace(project, optimization_results={"bad": {"value": float("inf")}}), tmp_path / "bad.json")
    target = tmp_path / "nonfinite.json"
    target.write_text(json.dumps(payload).replace("NaN", "NaN"), encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        load_project(target)


def test_core_is_qt_free() -> None:
    for source in Path("leg_studio_v2/core").glob("*.py"):
        assert "PySide6" not in source.read_text(encoding="utf-8")

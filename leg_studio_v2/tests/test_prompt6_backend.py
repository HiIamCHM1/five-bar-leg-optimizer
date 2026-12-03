from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

# These numerical parity checks are optional on the standalone v2-only branch.
# The application itself never imports v1; main runs this module when v1 exists.
pytest.importorskip("five_bar.evaluator", reason="optional V1 parity tests require a V1 checkout")

from five_bar.evaluator import resample_path as v1_resample_path
from five_bar.kinematics import (
    chain_knees as v1_chain_knees,
    fk_roots_batch,
    margins_batch as v1_margins_batch,
)
from five_bar.types import (
    DEFAULT_VIOLATION_WEIGHTS as V1_WEIGHTS,
    MechanismParams as V1MechanismParams,
    TaskPath as V1TaskPath,
)
from leg_studio_v2.core.evaluator import _penalty, evaluate_design, resample_path
from leg_studio_v2.core.io_project import ProjectState, project_from_dict, project_to_dict
from leg_studio_v2.core.kinematics import (
    TOL,
    chain_knees,
    determinants_batch,
    forward_roots,
    margins_batch,
)
from leg_studio_v2.core.optimizer import _Tracker, optimize_design
from leg_studio_v2.core.packaging import (
    BoundingBox,
    MotorMount,
    snap_box_to_ground,
    snap_path_to_ground,
)
from leg_studio_v2.core.paths import flat_walk, import_path_csv, stair_up
from leg_studio_v2.core.types import (
    VIOLATION_KEYS,
    EvalConfig,
    MechanismParams,
    TaskPath,
)


def test_forward_roots_and_margins_match_v1_within_1e_9() -> None:
    params1 = V1MechanismParams(d=120.0, a=90.0, b=60.0)
    params2 = MechanismParams(d=120.0, a=90.0, b=60.0)
    rng = np.random.default_rng(42)
    degenerate_q = np.array(
        [[
            np.arctan2(np.sqrt(90.0**2 - 60.0**2), 60.0),
            np.arctan2(np.sqrt(90.0**2 - 60.0**2), -60.0),
        ]]
    )
    q = np.vstack((rng.uniform(-np.pi, np.pi, (24, 2)), [[0.0, 0.0], [np.pi, 0.0]], degenerate_q))

    roots1, signs1, valid1, degenerate1 = fk_roots_batch(q, params1)
    roots2, signs2, degenerate2 = forward_roots(q, params2)
    np.testing.assert_allclose(roots2, roots1, rtol=0.0, atol=1e-9)
    np.testing.assert_array_equal(signs2, signs1)
    np.testing.assert_array_equal(degenerate2, degenerate1)
    np.testing.assert_array_equal(np.any(signs2 != 0, axis=1), valid1)

    feet = rng.uniform(-150.0, 200.0, (len(q), 2))
    expected = v1_margins_batch(q, params1, feet)
    actual = margins_batch(q, params2, feet)
    np.testing.assert_allclose(actual, expected[:2], rtol=0.0, atol=1e-9)
    all_four = determinants_batch(q, params2, feet)
    np.testing.assert_allclose(all_four, expected, rtol=0.0, atol=1e-9)


def test_chain_circle_classification_and_tangent_branch_match_v1_with_offset_base() -> None:
    base = np.array([10.0, -4.0])
    targets = np.array(
        [
            [15.0, -4.0],                 # external tangent
            [15.0 + 2.0 * TOL, -4.0],    # disjoint
            [11.0, -4.0],                 # internal tangent
            [12.0, -4.0],                 # ordinary
            [10.0, -4.0],                 # concentric disjoint for a != b
        ]
    )
    for sigma in (-1, 1):
        knees1, status1, distance1 = v1_chain_knees(targets - base, np.zeros(2), 3.0, 2.0, sigma)
        knees2, status2, distance2 = chain_knees(targets, base, 3.0, 2.0, sigma)
        np.testing.assert_array_equal(status2, status1)
        np.testing.assert_allclose(distance2, distance1, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(knees2, knees1 + base, rtol=0.0, atol=1e-12)
    plus, _, _ = chain_knees(targets[:1], base, 3.0, 2.0, 1)
    minus, _, _ = chain_knees(targets[:1], base, 3.0, 2.0, -1)
    assert np.all(np.isfinite(plus)) and np.all(np.isnan(minus))


def test_closed_resampling_matches_v1_dedup_grid_and_short_loop() -> None:
    points = np.array(
        [[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
    )
    path1 = V1TaskPath(points, "square", True)
    path2 = TaskPath(points, "square", True)
    expected, total = v1_resample_path(path1, 6.0)
    actual = resample_path(path2, 6.0)
    assert total == pytest.approx(40.0)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(actual[:, 0], [0.0, 6.0, 10.0, 10.0, 6.0, 0.0, 0.0])
    assert not np.allclose(actual[0], actual[-1])

    triangle = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    expected_short, _ = v1_resample_path(V1TaskPath(triangle, closed=True), 20.0)
    actual_short = resample_path(TaskPath(triangle), 20.0)
    assert len(actual_short) == 2
    np.testing.assert_allclose(actual_short, expected_short, rtol=0.0, atol=1e-12)


def test_fixed_ground_snap_presets_csv_and_legacy_project(tmp_path) -> None:
    assert BoundingBox(y_min_mm=37.0).y_min_mm == 0.0
    original = TaskPath(np.array([[2.0, 12.0], [8.0, 20.0], [3.0, 25.0]]), "Raised")
    shifted = snap_path_to_ground(original)
    assert shifted.name == original.name
    assert np.min(shifted.points[:, 1]) == pytest.approx(0.0)
    np.testing.assert_array_equal(shifted.points[:, 0], original.points[:, 0])
    assert np.min(original.points[:, 1]) == pytest.approx(12.0)  # no constructor auto-snap
    assert np.min(flat_walk().points[:, 1]) == pytest.approx(0.0)
    assert np.min(stair_up().points[:, 1]) == pytest.approx(0.0)

    source = tmp_path / "raised.csv"
    source.write_text("x_mm,y_mm\n2,12\n8,20\n3,25\n", encoding="utf-8")
    imported = import_path_csv(source)
    assert imported.name == "raised" and np.min(imported.points[:, 1]) == pytest.approx(0.0)

    mount = MotorMount((60.0, 230.0), (180.0, 230.0))
    snapped = snap_box_to_ground(BoundingBox(y_min_mm=99.0), [original], mount)
    assert snapped.box.y_min == snapped.box.y_min_mm == 0.0
    assert snapped.mount.motor_a == mount.motor_a and snapped.mount.motor_b == mount.motor_b

    payload = project_to_dict(ProjectState(paths=(flat_walk(),)))
    payload["box"]["y_min_mm"] = 71.0
    payload["eval_config"]["packaging_box"]["y_min_mm"] = 72.0
    restored = project_from_dict(payload)
    assert restored.box.y_min_mm == 0.0
    assert restored.eval_config.packaging_box.y_min_mm == 0.0


def test_penalty_keys_weights_formula_limits_and_degenerate_margin() -> None:
    assert VIOLATION_KEYS == (
        "bounds", "box_wall", "continuity", "degenerate", "knee_above_foot",
        "limits", "margin", "mode", "reach", "residual",
    )
    config = EvalConfig()
    for key in V1_WEIGHTS:
        assert config.violation_weights[key] == V1_WEIGHTS[key]
    violations = {key: float(index + 1) for index, key in enumerate(VIOLATION_KEYS)}
    expected = config.l_max + 1000.0 + sum(
        config.violation_weights[key] * violations[key] for key in VIOLATION_KEYS
    ) + 0.01 * 360.0
    assert _penalty(360.0, violations, config) == pytest.approx(expected)

    limited = evaluate_design(
        MechanismParams(120.0, 90.0, 90.0),
        flat_walk(),
        EvalConfig(joint_limits_rad=(-1e-12, 1e-12)),
    )
    assert limited.violations["limits"] > 0.0
    assert "limits" in limited.rejection_reasons

    through_motor = TaskPath(np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 50.0]]))
    degenerate = evaluate_design(MechanismParams(120.0, 90.0, 90.0), through_motor, EvalConfig())
    valid_margin = float(np.sum(np.maximum(0.0, config.mu1_min - degenerate.mu1[degenerate.valid])))
    valid_margin += float(np.sum(np.maximum(0.0, config.mu2_min - degenerate.mu2[degenerate.valid])))
    expected_margin = valid_margin + degenerate.violations["degenerate"] * (
        config.mu1_min + config.mu2_min
    )
    assert degenerate.violations["degenerate"] >= 1.0
    assert degenerate.violations["margin"] == pytest.approx(expected_margin)


def test_optimizer_v1_defaults_scipy_kwargs_and_feasible_ranking(monkeypatch) -> None:
    parameters = inspect.signature(optimize_design).parameters
    assert parameters["seeds"].default == (0,)
    assert parameters["max_iterations"].default == 100
    assert parameters["population_size"].default == 15
    assert parameters["tolerance"].default == 1e-6

    captured = {}
    def fake_differential_evolution(objective, bounds, **kwargs):
        captured.update(kwargs)
        objective(np.array([100.0, 100.0]))
        return SimpleNamespace()

    monkeypatch.setattr("leg_studio_v2.core.optimizer.differential_evolution", fake_differential_evolution)
    mount = MotorMount()
    initial = MechanismParams(mount.distance, 90.0, 90.0, mount.motor_a, mount.motor_b)
    optimize_design(
        [flat_walk()], EvalConfig(), initial,
        max_iterations=0, population_size=1, check_tolerance=False,
    )
    assert captured["maxiter"] == 0 and captured["popsize"] == 1
    assert captured["tol"] == 1e-6 and captured["polish"] is False
    assert captured.get("seed", captured.get("rng")) == 0
    assert {"strategy", "workers", "updating"}.isdisjoint(captured)

    tracker = _Tracker()
    tracker.observe(initial, SimpleNamespace(feasible=False, objective=-1e9))
    tracker.observe(initial, SimpleNamespace(feasible=True, objective=1e9))
    tracker.observe(initial, SimpleNamespace(feasible=False, objective=-2e9))
    assert tracker.best_report.feasible


def test_balanced_flat_walk_finds_zero_box_wall_and_reach_in_grounded_box() -> None:
    mount = MotorMount()
    initial = MechanismParams(mount.distance, 70.0, 160.0, mount.motor_a, mount.motor_b)
    config = EvalConfig(packaging_box=BoundingBox(width_mm=300.0, height_mm=300.0))
    result = optimize_design(
        [flat_walk()], config, initial,
        goal="balanced", lock_a=True, lock_b=True, max_iterations=20, population_size=10, check_tolerance=False,
    )
    assert result.found_feasible and result.verified_feasible and result.success
    for report in (result.report, result.verified_report):
        assert report.violations["box_wall"] == 0.0
        assert report.violations["reach"] == 0.0
        assert report.box_wall_violation_count == 0

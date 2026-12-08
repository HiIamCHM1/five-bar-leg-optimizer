"""Regression tests for strict dense feasibility in minimize_size and 3-goal optimization."""

from __future__ import annotations

import numpy as np
import pytest

from leg_studio_v2.core.optimizer import optimize_design, optimize_three_goals
from leg_studio_v2.core.packaging import BoundingBox
from leg_studio_v2.core.paths import flat_walk, stair_up
from leg_studio_v2.core.types import EvalConfig, MechanismParams, TaskPath


def test_moved_motors_flat_walk_minimize_size_strict_dense_feasible() -> None:
    """Moved-motors Flat Walk (240x240 box, 7 mm margin) must pass full 0.8 mm verification."""
    box = BoundingBox(width_mm=240.0, height_mm=240.0, wall_margin_mm=7.0)
    config = EvalConfig(packaging_box=box)
    initial = MechanismParams(
        d=102.0,
        a=70.0,
        b=110.0,
        motor_a=(68.0, 108.0),
        motor_b=(170.0, 108.0),
    )

    results = optimize_three_goals([flat_walk()], config, initial)
    min_res = results["minimize_size"]
    bal_res = results["balanced"]
    rob_res = results["maximize_robustness"]

    assert min_res.verified_feasible is True
    assert min_res.found_feasible is True
    assert min_res.success is True
    assert min_res.verified_report.strictly_feasible is True
    assert min_res.verified_report.violations["reach"] == 0.0
    assert min_res.verified_report.violations["margin"] == 0.0
    assert min_res.verified_report.violations["box_wall"] == 0.0

    dense_path = min_res.verified_report.reports[0]
    assert dense_path.n_samples > 0
    assert dense_path.n_valid == dense_path.n_samples

    assert bal_res.verified_feasible is True
    assert rob_res.verified_feasible is True
    assert min_res.params.total_length <= bal_res.params.total_length + 1e-6


@pytest.mark.parametrize(
    ("name", "paths"),
    [
        ("flat_walk", [flat_walk()]),
        ("flat_walk_and_stair_up", [flat_walk(), stair_up()]),
    ],
)
def test_cross_goal_invariant_standard_box(name: str, paths: list[TaskPath]) -> None:
    """Standard 300x300 box: minimize_size is strictly dense-feasible and L_min <= L_bal <= L_rob."""
    del name
    box = BoundingBox(width_mm=300.0, height_mm=300.0, wall_margin_mm=10.0)
    config = EvalConfig(
        a_bounds=(60.0, 180.0),
        b_bounds=(50.0, 180.0),
        packaging_box=box,
    )
    initial = MechanismParams(
        d=120.0,
        a=70.0,
        b=160.0,
        motor_a=(80.0, 180.0),
        motor_b=(200.0, 180.0),
    )

    results = optimize_three_goals(paths, config, initial, check_tolerance=False)
    min_res = results["minimize_size"]
    bal_res = results["balanced"]
    rob_res = results["maximize_robustness"]

    assert min_res.verified_feasible is True
    assert min_res.found_feasible is True
    assert min_res.success is True
    assert bal_res.verified_feasible is True
    assert rob_res.verified_feasible is True

    for report in min_res.verified_report.reports:
        assert report.n_valid == report.n_samples
    assert min_res.verified_report.violations["reach"] == 0.0
    assert min_res.verified_report.violations["margin"] == 0.0
    assert min_res.verified_report.violations["box_wall"] == 0.0

    tol_mm = 1e-3
    assert min_res.params.total_length <= bal_res.params.total_length + tol_mm
    assert bal_res.params.total_length <= rob_res.params.total_length + tol_mm


@pytest.mark.parametrize(("lock_a", "lock_b"), [(True, False), (False, True)])
def test_locked_link_preserved_during_dense_repair_and_shrink(
    lock_a: bool,
    lock_b: bool,
) -> None:
    """Locked link must remain exact through dense repair and shrink polish."""
    box = BoundingBox(width_mm=240.0, height_mm=240.0, wall_margin_mm=7.0)
    config = EvalConfig(packaging_box=box)
    initial = MechanismParams(
        d=102.0,
        a=42.0,
        b=114.0,
        motor_a=(68.0, 108.0),
        motor_b=(170.0, 108.0),
    )

    results = optimize_three_goals(
        [flat_walk()],
        config,
        initial,
        lock_a=lock_a,
        lock_b=lock_b,
        check_tolerance=False,
    )
    min_res = results["minimize_size"]

    assert min_res.verified_feasible is True
    assert min_res.found_feasible is True
    assert min_res.success is True
    if lock_a:
        assert min_res.params.a == initial.a
    if lock_b:
        assert min_res.params.b == initial.b


def test_impossible_control_reports_infeasible_with_reach_reason() -> None:
    """Analytically unreachable path must still return verified_feasible=False with 'reach'."""
    box = BoundingBox(width_mm=300.0, height_mm=300.0, wall_margin_mm=10.0)
    config = EvalConfig(
        a_bounds=(40.0, 55.0),
        b_bounds=(40.0, 55.0),
        packaging_box=box,
    )
    initial = MechanismParams(
        d=120.0,
        a=50.0,
        b=50.0,
        motor_a=(80.0, 180.0),
        motor_b=(200.0, 180.0),
    )
    impossible_path = TaskPath(
        np.array([[120.0, 0.0], [160.0, 0.0], [140.0, 20.0]], dtype=float),
        name="Impossible_Triangle",
    )

    result = optimize_design(
        [impossible_path],
        config,
        initial,
        goal="minimize_size",
        max_iterations=25,
        population_size=8,
        check_tolerance=False,
    )

    assert result.verified_feasible is False
    assert result.success is False
    assert "reach" in result.verified_report.rejection_reasons


def test_cross_goal_anchor_rescues_infeasible_minimize_size(monkeypatch) -> None:
    """If minimize_size fails Stage 1 while balanced succeeds, 3-goal rescues and shrinks it."""
    from leg_studio_v2.core import optimizer as opt_mod

    box = BoundingBox(width_mm=240.0, height_mm=240.0, wall_margin_mm=7.0)
    config = EvalConfig(packaging_box=box)
    initial = MechanismParams(
        d=102.0,
        a=70.0,
        b=110.0,
        motor_a=(68.0, 108.0),
        motor_b=(170.0, 108.0),
    )
    real_optimize_design = opt_mod.optimize_design

    def fake_optimize_design(paths, cfg, init, *, goal="balanced", **kwargs):
        if goal == "minimize_size":
            # Force an infeasible minimize_size Stage-1 return via tiny locked/impossible links.
            bad_init = init.with_links(20.0, 20.0)
            return real_optimize_design(
                paths,
                cfg,
                bad_init,
                goal="minimize_size",
                lock_a=True,
                lock_b=True,
                check_tolerance=False,
            )
        return real_optimize_design(paths, cfg, init, goal=goal, **kwargs)

    monkeypatch.setattr(opt_mod, "optimize_design", fake_optimize_design)
    results = optimize_three_goals([flat_walk()], config, initial, check_tolerance=False)
    min_res = results["minimize_size"]
    bal_res = results["balanced"]

    assert min_res.verified_feasible is True
    assert min_res.found_feasible is True
    assert min_res.success is True
    assert min_res.verified_report.strictly_feasible is True
    assert min_res.params.total_length <= bal_res.params.total_length + 1e-6

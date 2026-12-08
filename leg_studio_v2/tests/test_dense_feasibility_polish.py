"""Regression tests for coarse safety buffers and dense feasibility recovery/polish."""

from __future__ import annotations

import time

import numpy as np
import pytest

from leg_studio_v2.core.evaluator import verify_paths
from leg_studio_v2.core.optimizer import (
    DENSE_POLISH_MAX_EVALS,
    DENSE_RECOVERY_MAX_EVALS,
    optimize_design,
)
from leg_studio_v2.core.packaging import BoundingBox
from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.core.types import EvalConfig, MechanismParams, TaskPath


def _large_scale_ground_path() -> TaskPath:
    """Closed ground-level custom path inside a 1000 x 1000 mm box."""
    return TaskPath(
        np.array(
            [
                [350.0, 0.0],
                [650.0, 0.0],
                [620.0, 90.0],
                [500.0, 130.0],
                [380.0, 90.0],
            ],
            dtype=float,
        ),
        name="Large Ground Loop",
    )


def test_large_scale_minimize_size_passes_dense_without_margin_cliff() -> None:
    box = BoundingBox(width_mm=1000.0, height_mm=1000.0, wall_margin_mm=20.0)
    config = EvalConfig(packaging_box=box, sample_spacing_mm=10.0)
    initial = MechanismParams(
        d=500.0,
        a=320.0,
        b=550.0,
        motor_a=(250.0, 650.0),
        motor_b=(750.0, 650.0),
    )
    path = _large_scale_ground_path()

    result = optimize_design(
        [path],
        config,
        initial,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=40,
        population_size=12,
        check_tolerance=False,
    )

    assert result.verified_feasible is True
    assert result.found_feasible is True
    assert result.success is True
    assert result.verified_report.obs_mu1_min >= config.mu1_min
    assert result.verified_report.obs_mu2_min >= config.mu2_min
    assert result.n_dense_evaluations <= DENSE_RECOVERY_MAX_EVALS

    # Rounding to the GUI spinbox's 3-decimal precision must not flip feasibility.
    rounded = result.params.with_links(round(result.params.a, 3), round(result.params.b, 3))
    rounded_dense = verify_paths(rounded, [path], config, "minimize_size")
    assert rounded_dense.strictly_feasible is True


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_maximize_robustness_formal_case2_wall_cliff_fixed(seed: int) -> None:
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

    result = optimize_design(
        [flat_walk()],
        config,
        initial,
        goal="maximize_robustness",
        seeds=(seed,),
        max_iterations=60,
        population_size=12,
        check_tolerance=False,
    )

    assert result.verified_feasible is True
    assert result.found_feasible is True
    assert result.success is True
    assert result.verified_report.violations["box_wall"] == 0.0
    assert result.n_dense_evaluations <= DENSE_RECOVERY_MAX_EVALS


@pytest.mark.parametrize(("lock_a", "lock_b"), [(True, False), (False, True)])
def test_locked_link_preserved_during_dense_polish(lock_a: bool, lock_b: bool) -> None:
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

    result = optimize_design(
        [flat_walk()],
        config,
        initial,
        lock_a=lock_a,
        lock_b=lock_b,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=40,
        population_size=10,
        check_tolerance=False,
    )

    assert result.verified_feasible is True
    assert result.success is True
    if lock_a:
        assert result.params.a == initial.a
    if lock_b:
        assert result.params.b == initial.b
    assert result.n_dense_evaluations <= max(DENSE_RECOVERY_MAX_EVALS, DENSE_POLISH_MAX_EVALS)


def test_impossible_path_never_fabricates_feasibility() -> None:
    box = BoundingBox(width_mm=300.0, height_mm=300.0, wall_margin_mm=10.0)
    config = EvalConfig(
        a_bounds=(60.0, 65.0),
        b_bounds=(50.0, 55.0),
        packaging_box=box,
    )
    initial = MechanismParams(
        d=120.0,
        a=62.0,
        b=52.0,
        motor_a=(80.0, 180.0),
        motor_b=(200.0, 180.0),
    )
    impossible_triangle = TaskPath(
        np.array([[120.0, 0.0], [160.0, 0.0], [140.0, 20.0]], dtype=float),
        name="Impossible Ground Triangle",
    )

    result = optimize_design(
        [impossible_triangle],
        config,
        initial,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=25,
        population_size=8,
        check_tolerance=False,
    )

    assert result.verified_feasible is False
    assert result.success is False
    assert "reach" in result.verified_report.rejection_reasons
    assert result.n_dense_evaluations <= DENSE_RECOVERY_MAX_EVALS


def test_single_seed_runtime_budget_and_zero_buffer_ablation() -> None:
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

    t0 = time.perf_counter()
    buffered = optimize_design(
        [flat_walk()],
        config,
        initial,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=50,
        population_size=12,
        check_tolerance=False,
    )
    elapsed = time.perf_counter() - t0

    assert buffered.verified_feasible is True
    assert buffered.success is True
    assert elapsed < 5.0

    # Zero-buffer ablation mode must run cleanly and still enforce true dense verification.
    unbuffered = optimize_design(
        [flat_walk()],
        config,
        initial,
        goal="minimize_size",
        seeds=(0,),
        max_iterations=50,
        population_size=12,
        check_tolerance=False,
        coarse_margin_buffer=0.0,
        coarse_wall_buffer_mm=0.0,
    )
    assert unbuffered.verified_feasible == unbuffered.verified_report.strictly_feasible
    assert unbuffered.n_dense_evaluations <= DENSE_RECOVERY_MAX_EVALS

from __future__ import annotations

import threading
import time

import pytest

from leg_studio_v2.core import optimizer
from leg_studio_v2.core.packaging import BoundingBox, MotorMount
from leg_studio_v2.core.paths import flat_walk, stair_up
from leg_studio_v2.core.types import EvalConfig, MechanismParams


def reference() -> MechanismParams:
    mount = MotorMount()
    return MechanismParams(mount.distance, 70.0, 160.0, mount.motor_a, mount.motor_b)


def test_three_goal_optimization_honors_cancellation_during_evaluation(monkeypatch) -> None:
    cancel_event = threading.Event()
    original_evaluate_paths = optimizer.evaluate_paths
    evaluations = 0

    def cancel_during_third_evaluation(*args, **kwargs):
        nonlocal evaluations
        evaluations += 1
        if evaluations == 3:
            cancel_event.set()
        return original_evaluate_paths(*args, **kwargs)

    monkeypatch.setattr(optimizer, "evaluate_paths", cancel_during_third_evaluation)

    try:
        optimizer.optimize_three_goals(
            (stair_up(),),
            EvalConfig(),
            reference(),
            cancel_event=cancel_event,
        )
    except optimizer.OptimizationCancelled as error:
        assert "Minimize Size" in str(error)
    else:
        raise AssertionError("optimization ignored cancellation")
    assert evaluations <= 4


def test_three_goal_optimization_enforces_overall_time_limit() -> None:
    try:
        optimizer.optimize_three_goals(
            (stair_up(),),
            EvalConfig(),
            reference(),
            time_limit_s=0.0,
        )
    except optimizer.OptimizationTimeout as error:
        assert "time limit" in str(error)
        assert "Minimize Size" in str(error)
    else:
        raise AssertionError("optimization ignored its overall time limit")


@pytest.mark.parametrize("selection", ("flat", "stair", "both"))
def test_preset_three_goal_optimization_completes_within_time_budget(selection: str) -> None:
    flat = flat_walk()
    stair = stair_up()
    paths = {"flat": (flat,), "stair": (stair,), "both": (flat, stair)}[selection]
    started = time.perf_counter()

    results = optimizer.optimize_three_goals(
        paths,
        EvalConfig(packaging_box=BoundingBox()),
        reference(),
        time_limit_s=30.0,
    )

    assert time.perf_counter() - started < 30.0
    assert set(results) == set(optimizer.GOALS)
    assert all(result.n_evaluations > 0 for result in results.values())


def test_stair_up_default_settings_return_infeasible_with_reasons() -> None:
    results = optimizer.optimize_three_goals(
        (stair_up(),),
        EvalConfig(packaging_box=BoundingBox()),
        reference(),
        time_limit_s=30.0,
    )

    for result in results.values():
        assert not result.success
        assert not result.verified_feasible
        assert {"box_wall", "knee_above_foot", "reach"} <= set(
            result.verified_report.rejection_reasons
        )
        assert result.tolerance is not None
        assert result.tolerance.verdict == "Infeasible"

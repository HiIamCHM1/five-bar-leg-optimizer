"""Task 03 gates for the five-bar dimensional optimizer.

One test per gate listed in tasks/task_03_optimizer.md. Every test asserts a
concrete quantity, so a test that would still pass with a stubbed out
implementation cannot survive.

The expensive searches are shared through module-scoped fixtures, because
several gates ask about the same run.
"""

from __future__ import annotations

import copy
from dataclasses import fields

import numpy as np
import pytest

from five_bar import optimizer as optimizer_module
from five_bar.evaluator import evaluate_design
from five_bar.optimizer import optimize_design
from five_bar.types import (
    DEFAULT_VIOLATION_WEIGHTS,
    EvalConfig,
    MechanismParams,
    TaskPath,
)

# --------------------------------------------------------------------------
# Paths and designs
# --------------------------------------------------------------------------

#: The closed 12 mm square stepping path of the task file.
SQUARE = TaskPath(
    points=np.array(
        [
            [54.0, -124.0],
            [66.0, -124.0],
            [66.0, -112.0],
            [54.0, -112.0],
        ]
    ),
    name="square",
    closed=True,
)

#: A design that already satisfies the square path.
REFERENCE = MechanismParams(d=120.0, a=90.0, b=60.0)

#: A deliberately oversized but feasible design.
OVERSIZED = MechanismParams(d=200.0, a=150.0, b=100.0)

#: A short feasible design, used as the baseline of the negative-improvement
#: gate: the search has to lose to it.
SHORT = MechanismParams(d=120.0, a=90.0, b=51.0)

UNREACHABLE = TaskPath(
    points=np.array([[400.0, -100.0], [400.0, -130.0]]), name="unreachable"
)
DEGENERATE = TaskPath(
    points=np.array([[10.0, -20.0], [10.0, -20.0]]), name="degenerate"
)

# The tangent foot position of the left chain of REFERENCE and the ray that
# reaches it. The path ends exactly on the tangent, so the coarse grid misses
# the singular sample and the dense grid finds it.
_RAY = np.deg2rad(-60.0)
_U = np.array([np.cos(_RAY), np.sin(_RAY)])
_W = np.array([-np.sin(_RAY), np.cos(_RAY)])
TANGENT = REFERENCE.base_left + (REFERENCE.a + REFERENCE.b) * _U
TANGENT_PATH = TaskPath(
    points=np.array([TANGENT - 2.0 * _U, TANGENT, TANGENT - 2.0 * _U + 2.0 * _W]),
    name="tangent",
)

#: Configuration of the tangent fixture, taken from task 02.
TANGENT_CONFIG = EvalConfig(mode=(+1, +1), sample_spacing_mm=5.0)

# The optimisation grid has to resolve the corners of the 12 mm square. At
# the default 5 mm spacing the corner at arc 12 mm is never sampled, and the
# search exploits that blind spot: it returns a design that is unreachable at
# the corner and fails the 5x verification. A 1 mm grid samples every corner,
# so the coarse and the dense pass agree.
BENCHMARK_CONFIG = EvalConfig(sample_spacing_mm=1.0)


# --------------------------------------------------------------------------
# Shared runs
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def benchmark():
    """Three-seed run on the square path against the oversized baseline."""
    return optimize_design(
        SQUARE,
        BENCHMARK_CONFIG,
        seeds=(0, 1, 2),
        baseline=OVERSIZED,
    )


@pytest.fixture(scope="module")
def failure():
    """A run on a path no design inside the bounds can reach."""
    return optimize_design(
        UNREACHABLE, EvalConfig(), seeds=(0, 1), max_iterations=20, population_size=10
    )


@pytest.fixture(scope="module")
def tangent():
    """A run whose selection is feasible coarse and infeasible dense."""
    return optimize_design(
        TANGENT_PATH,
        TANGENT_CONFIG,
        seeds=(0,),
        max_iterations=60,
        population_size=15,
    )



# --------------------------------------------------------------------------
# Search behaviour
# --------------------------------------------------------------------------


def test_optimize_finds_a_feasible_design(benchmark) -> None:
    # The reference design already satisfies the path, so a feasible design
    # exists inside the search space.
    reference = evaluate_design(REFERENCE, SQUARE, EvalConfig())
    assert reference.feasible is True
    assert abs(reference.obs_mu1_min - 0.668509387) <= 1e-9
    assert abs(reference.obs_mu2_min - 0.684845509) <= 1e-9

    result = benchmark
    assert result.success is True
    assert result.found_feasible is True
    assert np.isfinite(result.objective)
    assert result.report.feasible is True
    assert result.verified_report.feasible is True
    # The search beats the declared feasible reference.
    assert result.objective < REFERENCE.total_length


def test_optimize_respects_bounds(benchmark) -> None:
    bounds = np.array(
        [
            BENCHMARK_CONFIG.d_bounds,
            BENCHMARK_CONFIG.a_bounds,
            BENCHMARK_CONFIG.b_bounds,
        ],
        dtype=np.float64,
    )

    assert np.all(benchmark.x >= bounds[:, 0] - 1e-9)
    assert np.all(benchmark.x <= bounds[:, 1] + 1e-9)

    rows = benchmark.seed_best_x[~np.isnan(benchmark.seed_best_x).any(axis=1)]
    assert rows.size > 0
    assert np.all(rows >= bounds[:, 0] - 1e-9)
    assert np.all(rows <= bounds[:, 1] + 1e-9)


def test_optimize_reports_every_seed(benchmark) -> None:
    assert benchmark.seeds.tolist() == [0, 1, 2]
    assert benchmark.seed_best_x.shape == (3, 3)
    assert benchmark.seed_best_objective.shape == (3,)
    assert benchmark.seed_feasible.shape == (3,)
    assert benchmark.seed_feasible.dtype == np.bool_


def test_optimize_is_reproducible_for_a_fixed_seed() -> None:
    first = optimize_design(
        SQUARE, BENCHMARK_CONFIG, seeds=(7,), max_iterations=20, population_size=10
    )
    second = optimize_design(
        SQUARE, BENCHMARK_CONFIG, seeds=(7,), max_iterations=20, population_size=10
    )

    assert np.allclose(first.x, second.x, rtol=0.0, atol=1e-9)
    assert abs(first.objective - second.objective) <= 1e-9


def test_optimize_records_evaluation_count_and_runtime(benchmark) -> None:
    assert benchmark.n_evaluations > 0
    assert benchmark.runtime_s > 0.0


def test_optimize_reports_failure_when_no_design_is_feasible(failure) -> None:
    assert failure.found_feasible is False
    assert failure.success is False
    assert np.all(np.isnan(failure.seed_best_x))


def test_optimize_retains_the_best_infeasible_design(failure) -> None:
    assert np.all(np.isfinite(failure.x))
    assert failure.report is not None
    assert failure.report.rejection_reasons
    assert failure.objective == failure.report.penalty
    assert failure.objective > EvalConfig().l_max
    # The diagnostic report of the retained design is always available.
    assert failure.verified_report is not None


def test_objective_never_beats_a_valid_design(monkeypatch) -> None:
    # Watch the designs the search actually scores, by wrapping the evaluator
    # the optimizer calls.
    seen: list = []
    real = optimizer_module.evaluate_design

    def spy(params, path, config):
        report = real(params, path, config)
        seen.append(report)
        return report

    monkeypatch.setattr(optimizer_module, "evaluate_design", spy)
    result = optimize_design(
        SQUARE, BENCHMARK_CONFIG, seeds=(0,), max_iterations=20, population_size=10
    )

    feasible = [report for report in seen if report.feasible]
    infeasible = [report for report in seen if not report.feasible]
    assert len(infeasible) >= 30
    assert feasible

    smallest_feasible = min(report.length for report in feasible)
    for report in infeasible:
        # An infeasible candidate is scored with its penalty, never with a
        # length that could beat a feasible design.
        assert report.objective == report.penalty
        assert report.penalty >= smallest_feasible
    assert result.objective == result.report.objective


def test_found_feasible_and_verified_feasible_are_distinct(tangent) -> None:
    assert tangent.found_feasible is True
    assert tangent.verified_feasible is False
    assert tangent.success is False
    assert tangent.report.feasible is True
    assert tangent.verified_report.feasible is False



# --------------------------------------------------------------------------
# Baseline comparison
# --------------------------------------------------------------------------


def test_baseline_is_evaluated_and_compared(benchmark) -> None:
    assert benchmark.baseline_x is not None
    assert np.allclose(benchmark.baseline_x, OVERSIZED.as_array(), rtol=0.0, atol=1e-12)
    assert abs(benchmark.baseline_objective - OVERSIZED.total_length) <= 1e-9
    assert (
        abs(benchmark.improvement - (benchmark.baseline_objective - benchmark.objective))
        <= 1e-9
    )


def test_baseline_is_evaluated_for_feasibility() -> None:
    feasible = optimize_design(
        SQUARE,
        BENCHMARK_CONFIG,
        seeds=(0,),
        max_iterations=10,
        population_size=10,
        baseline=REFERENCE,
    )
    assert feasible.baseline_objective == 300.0
    assert feasible.baseline_objective == REFERENCE.total_length

    # A baseline that does not satisfy the path is reported with its penalty,
    # so an improvement figure against it cannot look like a success.
    infeasible = optimize_design(
        UNREACHABLE,
        EvalConfig(),
        seeds=(0,),
        max_iterations=5,
        population_size=5,
        baseline=REFERENCE,
    )
    report = evaluate_design(REFERENCE, UNREACHABLE, EvalConfig())
    assert report.feasible is False
    assert infeasible.baseline_objective == report.penalty
    assert infeasible.baseline_objective > EvalConfig().l_max


def test_improvement_is_positive_for_a_poor_baseline(benchmark) -> None:
    assert benchmark.baseline_objective == OVERSIZED.total_length
    assert benchmark.improvement > 0.0


def test_improvement_can_be_negative_and_is_reported() -> None:
    # The baseline is a good design for this path, but the search gets a
    # budget too small to reach it. The negative improvement has to survive.
    result = optimize_design(
        SQUARE,
        BENCHMARK_CONFIG,
        seeds=(0,),
        max_iterations=2,
        population_size=5,
        baseline=SHORT,
    )

    assert result.found_feasible is True
    assert result.baseline_objective == SHORT.total_length
    assert result.improvement < 0.0
    assert result.improvement == pytest.approx(
        result.baseline_objective - result.objective, abs=1e-9
    )


def test_baseline_is_none_when_not_supplied() -> None:
    result = optimize_design(
        SQUARE, BENCHMARK_CONFIG, seeds=(0,), max_iterations=10, population_size=10
    )

    assert result.baseline_x is None
    assert result.baseline_objective is None
    assert result.improvement is None


# --------------------------------------------------------------------------
# Verification pass
# --------------------------------------------------------------------------


def test_selected_design_is_verified_at_denser_sampling(benchmark) -> None:
    verified = benchmark.verified_report

    assert verified is not None
    assert verified.n_samples >= 4 * len(benchmark.report.q)


def test_verified_report_is_for_the_selected_design(benchmark) -> None:
    coarse = benchmark.report
    dense = benchmark.verified_report

    assert dense.obs_mu1_min <= coarse.obs_mu1_min + 1e-12
    assert dense.obs_mu2_min <= coarse.obs_mu2_min + 1e-12


def test_verification_can_flag_the_selected_design(tangent) -> None:
    assert tangent.report.feasible is True
    assert tangent.verified_report.feasible is False
    assert tangent.found_feasible is True
    assert tangent.verified_feasible is False
    # The design is still reported, not hidden.
    assert tangent.x.shape == (3,)
    assert np.all(np.isfinite(tangent.x))


# --------------------------------------------------------------------------
# Robustness
# --------------------------------------------------------------------------


def test_optimize_handles_a_degenerate_path() -> None:
    result = optimize_design(
        DEGENERATE, EvalConfig(), seeds=(0,), max_iterations=5, population_size=5
    )

    assert result.found_feasible is False
    assert result.success is False
    assert result.report is not None
    assert "degenerate" in result.report.rejection_reasons
    assert result.verified_report is not None


def test_optimize_does_not_mutate_the_config() -> None:
    config = EvalConfig(sample_spacing_mm=2.0)
    before = copy.deepcopy(config)

    optimize_design(SQUARE, config, seeds=(0,), max_iterations=5, population_size=5)

    after = copy.deepcopy(config)
    for field in fields(EvalConfig):
        assert getattr(after, field.name) == getattr(before, field.name)
    assert after.violation_weights == before.violation_weights


def test_deepcopy_of_the_config_succeeds() -> None:
    config = EvalConfig()

    copied = copy.deepcopy(config)

    assert copied.violation_weights.keys() == config.violation_weights.keys()
    assert copied.violation_weights == config.violation_weights
    assert copied.violation_weights == DEFAULT_VIOLATION_WEIGHTS


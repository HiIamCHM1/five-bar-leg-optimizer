"""Dimensional optimization with SciPy differential evolution.

The optimizer minimizes L(x) = 2a + 2b over feasible designs and the
partitioned penalty over infeasible ones. No Qt imports are allowed in this
module.

The run reports two verdicts for the selected design, as required by
spec.md section 9.1:

* `found_feasible` -- the design passed at the optimization sampling density.
* `verified_feasible` -- the same design passed at `verify_density_factor`
  times denser sampling.

`success` is True only when both hold. When no seed finds a feasible
design, the lowest-penalty infeasible design is kept together with its full
`PathEvalReport`, so the application can still export rejection reasons,
violations, and sampled data. See spec.md section 9.2.

No global-optimality guarantee is claimed: differential evolution is a
stochastic search and the reported design is the best one this run found.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from inspect import signature

import numpy as np
from scipy.optimize import differential_evolution

from .evaluator import evaluate_design, verify_design
from .types import (
    EvalConfig,
    MechanismParams,
    OptimizationResult,
    PathEvalReport,
    TaskPath,
)

__all__ = ["optimize_design"]


def _seed_keyword() -> str:
    """Name of the SciPy keyword that carries the random seed.

    SciPy 1.15 introduced `seed` and kept `rng` as the legacy spelling.
    Inspecting the signature keeps the call correct on either release instead
    of guessing.

    Returns
    -------
    str
        The keyword name, `seed` or `rng`.
    """
    parameters = signature(differential_evolution).parameters
    return "seed" if "seed" in parameters else "rng"


class _Best:
    """The best candidate seen so far, with the report that produced it.

    The report is kept so the winning candidate never has to be evaluated a
    second time.
    """

    __slots__ = ("x", "objective", "report")

    def __init__(self, x: np.ndarray, objective: float, report: PathEvalReport) -> None:
        self.x = x
        self.objective = objective
        self.report = report


class _Tracker:
    """Collects the best candidates of a run.

    Two bests are tracked: the overall best by objective, which becomes the
    selected design, and the per-seed best feasible design, which becomes one
    row of `seed_best_x`. A feasible design always scores below any
    penalty, because the penalty exceeds `config.l_max` while a feasible
    length cannot, so the overall best is the best feasible design whenever
    one exists and the lowest-penalty infeasible design otherwise.
    """

    def __init__(self) -> None:
        self.n_evaluations = 0
        self.overall: _Best | None = None
        self.seed_best: _Best | None = None

    def begin_seed(self) -> None:
        """Forget the per-seed best before a new seed starts."""
        self.seed_best = None

    def observe(self, x: np.ndarray, report: PathEvalReport) -> None:
        """Record one scored candidate."""
        self.n_evaluations += 1
        objective = float(report.objective)
        vector = np.array(x, dtype=np.float64)
        if self.overall is None or objective < self.overall.objective:
            self.overall = _Best(vector, objective, report)
        if report.feasible and (
            self.seed_best is None or objective < self.seed_best.objective
        ):
            self.seed_best = _Best(vector, objective, report)


def _design_vector(x: np.ndarray) -> MechanismParams:
    """Build link dimensions from a raw design vector.

    Parameters
    ----------
    x : (3,) float64
        Design vector [d, a, b] in mm.

    Returns
    -------
    MechanismParams
        Validated link dimensions.
    """
    return MechanismParams(d=float(x[0]), a=float(x[1]), b=float(x[2]))


def optimize_design(
    path: TaskPath,
    config: EvalConfig,
    *,
    seeds: Sequence[int] = (0,),
    max_iterations: int = 100,
    population_size: int = 15,
    tolerance: float = 1e-6,
    baseline: MechanismParams | None = None,
) -> OptimizationResult:
    """Optimize link dimensions for a prescribed foot path.

    Runs SciPy `differential_evolution` once per seed over the bounds in
    `config`, selects the best feasible design across seeds, and verifies
    the selection at `config.verify_density_factor` times denser sampling.

    Parameters
    ----------
    path : TaskPath
        Target foot path. Its size and placement stay fixed during the run.
    config : EvalConfig
        Bounds, working mode, thresholds, and penalty weights. The config is
        read only; nothing in it is modified.
    seeds : Sequence[int]
        Random seeds, one differential-evolution run each.
    max_iterations : int
        Maximum generations per seed.
    population_size : int
        Population size per seed, multiplied by the number of design
        variables by SciPy.
    tolerance : float
        Convergence tolerance passed to the optimizer.
    baseline : MechanismParams or None
        Optional declared feasible baseline. When supplied, the result records
        `baseline_x`, `baseline_objective`, and
        `improvement = baseline_objective - objective`. A negative
        improvement means the optimizer did worse than the baseline and is
        reported as such.

    Returns
    -------
    OptimizationResult
        `x` is (3,) float64 [d, a, b] in mm. When no seed finds a feasible
        design, `x` holds the lowest-penalty infeasible design so the
        application can still export a diagnostic report, and
        `found_feasible` is False. `seeds` is (S,) int64,
        `seed_best_x` is (S, 3) float64, `seed_best_objective` is (S,)
        float64, and `seed_feasible` is (S,) bool. A seed that found no
        feasible design gets a NaN row in `seed_best_x` and a NaN entry in
        `seed_best_objective`. `success` is True only when both
        `found_feasible` and `verified_feasible` hold. No global-optimality
        guarantee is claimed.
    """
    seed_values = [int(value) for value in seeds]
    if not seed_values:
        raise ValueError("at least one seed is required")
    if int(max_iterations) < 0:
        raise ValueError(f"max_iterations must be non-negative, got {max_iterations!r}")
    if int(population_size) < 1:
        raise ValueError(f"population_size must be at least 1, got {population_size!r}")
    if not np.isfinite(tolerance) or float(tolerance) < 0.0:
        raise ValueError(f"tolerance must be finite and non-negative, got {tolerance!r}")

    bounds = [
        (float(config.d_bounds[0]), float(config.d_bounds[1])),
        (float(config.a_bounds[0]), float(config.a_bounds[1])),
        (float(config.b_bounds[0]), float(config.b_bounds[1])),
    ]
    seed_keyword = _seed_keyword()
    tracker = _Tracker()

    def objective(candidate: np.ndarray) -> float:
        """Scalar objective handed to the differential evolution search.

        A feasible candidate scores 2a + 2b, an infeasible one scores the
        partitioned penalty, which always exceeds every feasible length.
        """
        report = evaluate_design(_design_vector(candidate), path, config)
        tracker.observe(candidate, report)
        return float(report.objective)

    baseline_x: np.ndarray | None = None
    baseline_objective: float | None = None
    if baseline is not None:
        baseline_report = evaluate_design(baseline, path, config)
        baseline_x = baseline.as_array()
        # A baseline that does not satisfy the path is reported with its
        # penalty, so the comparison against it cannot look like a success.
        baseline_objective = float(baseline_report.objective)

    seed_best_x = np.full((len(seed_values), 3), np.nan, dtype=np.float64)
    seed_best_objective = np.full(len(seed_values), np.nan, dtype=np.float64)
    seed_feasible = np.zeros(len(seed_values), dtype=bool)

    start = time.perf_counter()
    for index, seed in enumerate(seed_values):
        tracker.begin_seed()
        differential_evolution(
            objective,
            bounds=bounds,
            maxiter=int(max_iterations),
            popsize=int(population_size),
            tol=float(tolerance),
            polish=False,
            **{seed_keyword: seed},
        )
        best = tracker.seed_best
        if best is not None:
            seed_best_x[index] = best.x
            seed_best_objective[index] = best.objective
            seed_feasible[index] = True
    runtime = time.perf_counter() - start

    selected = tracker.overall
    if selected is None:
        # Unreachable: every seed scored at least one candidate.
        raise RuntimeError("the search scored no candidate at all")

    # The winning candidate keeps the report the search already produced, so
    # the search never re-evaluates the design it selects.
    report = selected.report
    verified_report = verify_design(
        _design_vector(selected.x), path, config, config.verify_density_factor
    )

    found_feasible = bool(report.feasible)
    verified_feasible = bool(verified_report.feasible)
    objective_value = float(report.objective)
    improvement = None
    if baseline_objective is not None:
        improvement = float(baseline_objective - objective_value)

    return OptimizationResult(
        success=found_feasible and verified_feasible,
        found_feasible=found_feasible,
        verified_feasible=verified_feasible,
        x=np.array(selected.x, dtype=np.float64),
        objective=objective_value,
        report=report,
        verified_report=verified_report,
        n_evaluations=tracker.n_evaluations,
        runtime_s=float(runtime),
        seeds=np.asarray(seed_values, dtype=np.int64),
        seed_best_x=seed_best_x,
        seed_best_objective=seed_best_objective,
        seed_feasible=seed_feasible,
        baseline_x=baseline_x,
        baseline_objective=baseline_objective,
        improvement=improvement,
    )


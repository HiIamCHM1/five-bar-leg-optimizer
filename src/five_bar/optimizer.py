"""Dimensional optimization with SciPy differential evolution.

The optimizer minimizes L(x) = 2a + 2b over feasible designs and the
partitioned penalty over infeasible ones. No Qt imports are allowed in this
module.
"""

from __future__ import annotations

from collections.abc import Sequence

from .types import EvalConfig, MechanismParams, OptimizationResult, TaskPath

__all__ = ["optimize_design"]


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

    Runs SciPy ``differential_evolution`` once per seed over the bounds in
    ``config``, selects the best feasible design across seeds, and verifies
    the selection at ``config.verify_density_factor`` times denser sampling.

    Parameters
    ----------
    path : TaskPath
        Target foot path. Its size and placement stay fixed during the run.
    config : EvalConfig
        Bounds, working mode, thresholds, and penalty weights.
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
        ``baseline_objective`` and ``improvement = baseline - best``.

    Returns
    -------
    OptimizationResult
        ``x`` is (3,) float64 [d, a, b] in mm. When no seed finds a feasible
        design, ``x`` holds the lowest-penalty infeasible design so the
        application can still export a diagnostic report, and
        ``found_feasible`` is False. ``seeds`` is (S,) int64,
        ``seed_best_x`` is (S, 3) float64, ``seed_best_objective`` is
        (S,) float64, and ``seed_feasible`` is (S,) bool. ``success`` is
        True only when both ``found_feasible`` and ``verified_feasible``
        hold. No global-optimality guarantee is claimed.
    """
    raise NotImplementedError

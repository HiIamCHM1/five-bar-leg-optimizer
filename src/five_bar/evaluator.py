"""Candidate evaluation: resampling, branch tracking, margins, and penalty.

The penalty formula is defined in spec.md section 7. No Qt imports are allowed
in this module.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .types import EvalConfig, MechanismParams, PathEvalReport, TaskPath

__all__ = [
    "resample_path",
    "evaluate_design",
    "verify_design",
    "penalty_from_violations",
]


def resample_path(path: TaskPath, spacing_mm: float) -> tuple[np.ndarray, float]:
    """Resample a task path at uniform arc-length intervals.

    Consecutive input vertices closer than 1e-9 mm are dropped first. For a
    closed path the arc length includes the segment from the last point back
    to the first, and the first point is not duplicated at the end. For an
    open path the exact endpoint is appended when the last grid position
    falls short of it. See spec.md section 6.1.

    Parameters
    ----------
    path : TaskPath
        Source path.
    spacing_mm : float
        Target arc-length spacing in mm, spacing_mm > 0.

    Returns
    -------
    samples : (N, 2) float64
        Resampled foot positions in mm, N >= 2 for a non-degenerate path.
    total_length : float
        Total arc length in mm. Zero for a degenerate path.
    """
    raise NotImplementedError


def evaluate_design(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
) -> PathEvalReport:
    """Evaluate one candidate design against the task path.

    Resamples the path, tracks the requested working mode, checks joint
    limits on the wrapped angles, computes singularity margins, runs the FK
    reconstruction check, and returns either the length objective or the
    partitioned penalty.

    Parameters
    ----------
    params : MechanismParams
        Candidate link dimensions.
    path : TaskPath
        Target foot path.
    config : EvalConfig
        Bounds, mode, thresholds, and weights.

    Returns
    -------
    PathEvalReport
        ``q`` and ``q_wrapped`` are (N, 2) float64 in radians. ``p`` and
        ``p_target`` are (N, 2) float64 in mm. ``mu1``, ``mu2``, ``det_A``,
        ``det_B`` are (N,) float64. ``valid`` is (N,) bool and ``sigma_fk``
        is (N,) int8. Float arrays hold np.nan at invalid samples.
        ``objective`` equals ``length`` when feasible and ``penalty``
        otherwise. A degenerate path returns an infeasible report with reason
        ``degenerate`` and no exception.
    """
    raise NotImplementedError


def verify_design(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    density_factor: float | None = None,
) -> PathEvalReport:
    """Re-evaluate a design at denser arc-length sampling.

    Parameters
    ----------
    params : MechanismParams
        Candidate link dimensions.
    path : TaskPath
        Target foot path.
    config : EvalConfig
        Evaluation settings.
    density_factor : float or None
        Sampling multiplier. Defaults to ``config.verify_density_factor``
        (5x). The effective spacing is ``sample_spacing_mm / density_factor``.

    Returns
    -------
    PathEvalReport
        Same array contract as ``evaluate_design``, with a larger N.
    """
    raise NotImplementedError


def penalty_from_violations(
    length: float,
    violations: Mapping[str, float],
    config: EvalConfig,
) -> float:
    """Infeasibility penalty P(x) from spec.md section 7.

    P(x) = (L_max + 1000.0) + sum_k w_k * violation_k + 0.01 * length

    Parameters
    ----------
    length : float
        Total moving-link length 2a + 2b in mm.
    violations : Mapping[str, float]
        Partitioned violation terms, each >= 0. Keys must match
        ``EvalConfig.violation_weights`` exactly.
    config : EvalConfig
        Supplies ``l_max`` and ``violation_weights``.

    Returns
    -------
    float
        A value greater than ``config.l_max``, so no infeasible candidate can
        beat a feasible design.

    Raises
    ------
    ValueError
        For an unknown key, a negative violation term, or a non-finite value.
    """
    raise NotImplementedError

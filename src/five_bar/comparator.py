"""Headless post-optimization candidate and scenario comparison."""

from __future__ import annotations

from collections.abc import Sequence

from .leg_types import (
    CandidateDesign,
    ComparisonMatrixReport,
    ComparisonScenarios,
    EvaluationScenario,
)

__all__ = ["compare_candidate_designs"]


def compare_candidate_designs(
    designs: Sequence[CandidateDesign],
    scenarios: Sequence[EvaluationScenario] | ComparisonScenarios,
) -> ComparisonMatrixReport:
    """Evaluate every design/scenario cell, tier designs, and rank passes."""
    raise NotImplementedError("Task 10 implements compare_candidate_designs")

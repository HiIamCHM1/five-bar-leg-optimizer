"""Headless math core. This package never imports Qt."""

from .evaluator import check_fabrication_tolerance, evaluate_design, evaluate_paths, verify_design, verify_paths
from .optimizer import optimize_design, optimize_three_goals
from .packaging import BoundingBox, MotorMount, snap_box_to_ground, snap_path_to_ground
from .paths import chaikin_smooth, flat_walk, stair_up
from .types import (
    PHYSICAL_MIN_LINK_MM,
    EvalConfig,
    MechanismParams,
    OptimizationResult,
    TaskPath,
    compute_adaptive_link_bounds,
)

__all__ = [
    "BoundingBox",
    "EvalConfig",
    "MechanismParams",
    "MotorMount",
    "OptimizationResult",
    "PHYSICAL_MIN_LINK_MM",
    "TaskPath",
    "chaikin_smooth",
    "check_fabrication_tolerance",
    "compute_adaptive_link_bounds",
    "evaluate_design",
    "evaluate_paths",
    "flat_walk",
    "optimize_design",
    "optimize_three_goals",
    "snap_box_to_ground",
    "snap_path_to_ground",
    "stair_up",
    "verify_design",
    "verify_paths",
]

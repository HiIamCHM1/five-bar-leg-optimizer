"""Task-based dimensional optimization of a planar five-bar leg mechanism."""

from .actuators import LEFT_BRANCH_CONVENTION, evaluate_actuator_requirements
from .gait import generate_walking_cycle
from .leg_types import (
    ACTUATOR_ASSUMPTIONS,
    ActuatorCaseReport,
    ActuatorEvalConfig,
    ActuatorEvalReport,
    ActuatorFinding,
    ActuatorSpec,
    ActuatorSpecs,
    AssumedLoadCase,
    CycleKinematics,
    GaitConfig,
    WalkingCycle,
)
from .types import (
    DEFAULT_VIOLATION_WEIGHTS,
    MODE_LEFT_LEFT,
    MODE_O,
    MODE_RIGHT_RIGHT,
    MODE_X,
    VIOLATION_KEYS,
    WORKING_MODES,
    DegenerateGeometryError,
    EvalConfig,
    KinematicsResult,
    MechanismParams,
    OptimizationResult,
    PathEvalReport,
    TaskPath,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "MODE_O",
    "MODE_X",
    "MODE_LEFT_LEFT",
    "MODE_RIGHT_RIGHT",
    "WORKING_MODES",
    "VIOLATION_KEYS",
    "DEFAULT_VIOLATION_WEIGHTS",
    "DegenerateGeometryError",
    "MechanismParams",
    "TaskPath",
    "EvalConfig",
    "KinematicsResult",
    "PathEvalReport",
    "OptimizationResult",
    "GaitConfig",
    "WalkingCycle",
    "generate_walking_cycle",
    "ACTUATOR_ASSUMPTIONS",
    "ActuatorCaseReport",
    "ActuatorEvalConfig",
    "ActuatorEvalReport",
    "ActuatorFinding",
    "ActuatorSpec",
    "ActuatorSpecs",
    "AssumedLoadCase",
    "CycleKinematics",
    "LEFT_BRANCH_CONVENTION",
    "evaluate_actuator_requirements",
]

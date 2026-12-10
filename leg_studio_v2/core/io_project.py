"""Strict JSON project persistence for every progressive input level."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .packaging import BoundingBox, MotorMount
from .types import EvalConfig, MechanismParams, OptimizationResult, TaskPath

SCHEMA = "five-bar-leg-studio/project/2.0"


@dataclass(frozen=True, slots=True)
class MotorSelection:
    name: str = "No motor selected"
    motor_id: str | None = None
    kv: float | None = None
    diameter_mm: float | None = None
    size_mm: str = "N/A"
    peak_torque_nm: float | None = None
    continuous_torque_nm: float | None = None
    max_speed_rpm: float | None = None
    custom: bool = False


@dataclass(frozen=True, slots=True)
class LoadSpec:
    mode: str = "single"
    value_n: float = 40.0
    minimum_n: float = 20.0
    maximum_n: float = 60.0
    landing_multiplier: float = 2.0
    target_safety_factor: float = 2.0

    def __post_init__(self) -> None:
        if self.mode not in ("single", "range"):
            raise ValueError("load mode must be single or range")
        values = (self.value_n, self.minimum_n, self.maximum_n, self.landing_multiplier, self.target_safety_factor)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("load values must be finite")
        if self.value_n < 0.0 or self.minimum_n < 0.0 or self.maximum_n < 0.0:
            raise ValueError("loads must be non-negative")
        if self.maximum_n < self.minimum_n:
            raise ValueError("maximum load must be at least the minimum")
        if self.landing_multiplier < 1.0 or self.target_safety_factor <= 0.0:
            raise ValueError("invalid landing multiplier or safety factor")

    @property
    def design_load_n(self) -> float:
        return self.value_n if self.mode == "single" else self.maximum_n


FASTENER_SIZES = ("Auto", "M2", "M3", "M4", "M5", "M6", "M8")
FASTENER_DIAMETER_MM: dict[str, float] = {
    "M2": 2.0,
    "M3": 3.0,
    "M4": 4.0,
    "M5": 5.0,
    "M6": 6.0,
    "M8": 8.0,
}


@dataclass(frozen=True, slots=True)
class ManufacturingSpec:
    material: str = "PLA"
    auto_thickness: bool = True
    thickness_mm: float | None = None
    link_width_mm: float = 20.0
    bore_diameter_mm: float = 5.0
    auto_width: bool = False
    fastener_size: str | None = None
    pocket_cutout: bool = False

    def __post_init__(self) -> None:
        if not self.auto_thickness:
            if self.thickness_mm is None or not math.isfinite(self.thickness_mm) or self.thickness_mm <= 0.0:
                raise ValueError("a positive thickness is required when auto-sizing is off")
        if self.fastener_size is not None and self.fastener_size not in FASTENER_SIZES:
            raise ValueError(f"fastener_size must be one of {FASTENER_SIZES} or None")
        effective_bore = (
            FASTENER_DIAMETER_MM[self.fastener_size]
            if self.fastener_size in FASTENER_DIAMETER_MM
            else self.bore_diameter_mm
        )
        if self.link_width_mm <= 0.0 or effective_bore <= 0.0:
            raise ValueError("link width and bore diameter must be positive")
        if not self.auto_width and self.fastener_size != "Auto" and effective_bore >= self.link_width_mm:
            raise ValueError("bore diameter must be smaller than link width")


@dataclass(frozen=True, slots=True)
class ProjectState:
    paths: tuple[TaskPath, ...]
    box: BoundingBox = field(default_factory=BoundingBox)
    mount: MotorMount = field(default_factory=MotorMount)
    a_mm: float = 70.0
    b_mm: float = 160.0
    lock_a: bool = False
    lock_b: bool = False
    motor: MotorSelection = field(default_factory=MotorSelection)
    load: LoadSpec = field(default_factory=LoadSpec)
    manufacturing: ManufacturingSpec = field(default_factory=ManufacturingSpec)
    eval_config: EvalConfig = field(default_factory=EvalConfig)
    optimization_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    comparison_snapshot: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.paths:
            raise ValueError("a project needs at least one active path")
        if not all(path.closed for path in self.paths):
            raise ValueError("all project paths must be closed")
        if self.a_mm <= 0.0 or self.b_mm <= 0.0 or not np.all(np.isfinite([self.a_mm, self.b_mm])):
            raise ValueError("link lengths must be finite and positive")

    def mechanism(self) -> MechanismParams:
        return MechanismParams(self.mount.distance, self.a_mm, self.b_mm, self.mount.motor_a, self.mount.motor_b)


def result_to_dict(result: OptimizationResult) -> dict[str, Any]:
    """Store the design, both verdicts, and compact per-path diagnostics."""
    return {
        "goal": result.goal,
        "success": result.success,
        "found_feasible": result.found_feasible,
        "verified_feasible": result.verified_feasible,
        "objective": result.objective,
        "n_evaluations": result.n_evaluations,
        "runtime_s": result.runtime_s,
        "lock_a": result.lock_a,
        "lock_b": result.lock_b,
        "tolerance": _tolerance_to_dict(result.tolerance),
        "params": {
            "d_mm": result.params.d,
            "a_mm": result.params.a,
            "b_mm": result.params.b,
            "motor_a": list(result.params.motor_a),
            "motor_b": list(result.params.motor_b),
        },
        "paths": [
            {
                "name": report.path_name,
                "feasible": report.feasible,
                "rejection_reasons": list(report.rejection_reasons),
                "obs_mu1_min": _optional_number(report.obs_mu1_min),
                "obs_mu2_min": _optional_number(report.obs_mu2_min),
                "min_knee_clearance_mm": _optional_number(report.min_knee_clearance_mm),
                "n_samples": report.n_samples,
            }
            for report in result.verified_report.reports
        ],
    }


def project_to_dict(project: ProjectState) -> dict[str, Any]:
    payload = {
        "schema": SCHEMA,
        "paths": [
            {"name": path.name, "closed": True, "points": path.points.tolist()} for path in project.paths
        ],
        "box": asdict(project.box),
        "mount": asdict(project.mount),
        "links": {
            "a_mm": project.a_mm,
            "b_mm": project.b_mm,
            "lock_a": project.lock_a,
            "lock_b": project.lock_b,
        },
        "motor": asdict(project.motor),
        "load": asdict(project.load),
        "manufacturing": asdict(project.manufacturing),
        "eval_config": {
            "a_bounds": list(project.eval_config.a_bounds),
            "b_bounds": list(project.eval_config.b_bounds),
            "sample_spacing_mm": project.eval_config.sample_spacing_mm,
            "mu1_min": project.eval_config.mu1_min,
            "mu2_min": project.eval_config.mu2_min,
            "max_step_deg": project.eval_config.max_step_deg,
            "verify_density_factor": project.eval_config.verify_density_factor,
            "joint_limits_rad": (
                list(project.eval_config.joint_limits_rad)
                if project.eval_config.joint_limits_rad is not None
                else None
            ),
            "fabrication_tolerance_mm": project.eval_config.fabrication_tolerance_mm,
            "packaging_box": asdict(project.eval_config.packaging_box),
        },
        "optimization_results": project.optimization_results,
    }
    if project.comparison_snapshot is not None:
        payload["comparison_snapshot"] = project.comparison_snapshot
    _reject_nonfinite(payload)
    return payload


def project_from_dict(payload: dict[str, Any]) -> ProjectState:
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"expected project schema {SCHEMA}")
    _reject_nonfinite(payload)
    paths = tuple(
        TaskPath(np.asarray(item["points"], dtype=float), item["name"], item.get("closed", True))
        for item in payload["paths"]
    )
    box_data = dict(payload["box"])
    mount_data = dict(payload["mount"])
    for data in (box_data, mount_data):
        for key, value in tuple(data.items()):
            if isinstance(value, list):
                data[key] = tuple(value)
    links = payload["links"]
    config_data = dict(payload.get("eval_config", {}))
    for key in ("a_bounds", "b_bounds", "joint_limits_rad"):
        if key in config_data and config_data[key] is not None:
            config_data[key] = tuple(config_data[key])
    if "packaging_box" in config_data:
        config_data["packaging_box"] = BoundingBox(**config_data["packaging_box"])
    return ProjectState(
        paths=paths,
        box=BoundingBox(**box_data),
        mount=MotorMount(**mount_data),
        a_mm=float(links["a_mm"]),
        b_mm=float(links["b_mm"]),
        lock_a=bool(links["lock_a"]),
        lock_b=bool(links["lock_b"]),
        motor=MotorSelection(**payload["motor"]),
        load=LoadSpec(**payload["load"]),
        manufacturing=ManufacturingSpec(**payload["manufacturing"]),
        eval_config=EvalConfig(**config_data),
        optimization_results=dict(payload.get("optimization_results", {})),
        comparison_snapshot=(
            dict(payload["comparison_snapshot"])
            if isinstance(payload.get("comparison_snapshot"), dict)
            else None
        ),
    )


def save_project(project: ProjectState, destination: str | Path) -> Path:
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(project_to_dict(project), handle, indent=2, allow_nan=False)
        handle.write("\n")
    return target


def load_project(source: str | Path) -> ProjectState:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON number is forbidden: {value}")

    with Path(source).open("r", encoding="utf-8") as handle:
        payload = json.load(handle, parse_constant=reject_constant)
    return project_from_dict(payload)


def _reject_nonfinite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("project JSON cannot contain NaN or Infinity")
    if isinstance(value, dict):
        for child in value.values():
            _reject_nonfinite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _reject_nonfinite(child)


def _tolerance_to_dict(report: Any) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "delta_mm": report.delta_mm,
        "corners_passed": report.corners_passed,
        "pass_rate_pct": report.pass_rate_pct,
        "verdict": report.verdict,
        "worst_corner_margin": report.worst_corner_margin,
        "corners": [
            {
                "a_mm": corner.a_mm,
                "b_mm": corner.b_mm,
                "feasible": corner.feasible,
                "worst_margin": corner.worst_margin,
                "rejection_reasons": list(corner.rejection_reasons),
            }
            for corner in report.corners
        ],
    }


def _optional_number(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None

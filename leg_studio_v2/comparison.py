"""Data models, snapshot builders, legacy JSON loader, and CSV export for Design Comparison."""

from __future__ import annotations

import csv
import json
import math
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from leg_studio_v2.core.evaluator import (
    check_fabrication_tolerance,
    evaluate_at_spacing,
    evaluate_paths,
    verify_paths,
)
from leg_studio_v2.core.io_project import (
    SCHEMA,
    LoadSpec,
    ManufacturingSpec,
    MotorSelection,
    ProjectState,
    project_from_dict,
)
from leg_studio_v2.core.packaging import BoundingBox, MotorMount, snap_box_to_ground
from leg_studio_v2.core.paths import snap_path_to_ground
from leg_studio_v2.core.types import (
    MODE_OUTWARD,
    EvalConfig,
    FabricationToleranceReport,
    MechanismParams,
    MultiPathReport,
    TaskPath,
)
from leg_studio_v2.engineering.libraries import (
    DATA_DIR,
    load_hardware_library,
    load_material_library,
)
from leg_studio_v2.engineering.motor_control import MotorControlProfile, generate_motor_profile
from leg_studio_v2.engineering.structural import StructuralReport, analyze_structure

GOAL_DISPLAY_NAMES: dict[str, str] = {
    "minimize_size": "Minimize Size",
    "balanced": "Balanced",
    "maximize_robustness": "Maximize Robustness",
}

FAILURE_MODE_LABELS: dict[str, str] = {
    "tension_sf": "Tension Yield",
    "compression_yield_sf": "Compression Yield",
    "pin_shear_sf": "Pin Shear",
    "hole_bearing_sf": "Hole Bearing",
    "tear_out_sf": "Tear-Out",
    "buckling_a_sf": "Buckling (Link a)",
    "buckling_b_sf": "Buckling (Link b)",
}

ACTUATOR_TYPE_LABELS: dict[str, str] = {
    "integrated_geared_actuator": "Integrated Geared Actuator",
    "smart_servo": "Smart Servo",
    "motor_gearbox_assembly": "Motor + Gearbox",
    "bldc_out_runner": "BLDC Outrunner",
    "bldc_outrunner": "BLDC Outrunner",
    "stepper": "Stepper",
}


@dataclass(slots=True)
class CachedTrajectory:
    """Precomputed 2D pose samples along a design's active closed path."""

    foot: np.ndarray
    knee_left: np.ndarray
    knee_right: np.ndarray
    valid: np.ndarray
    path_closed: np.ndarray
    motor_a: np.ndarray
    motor_b: np.ndarray

    @property
    def n_frames(self) -> int:
        return int(len(self.foot))

    def frame_index(self, progress: float) -> int:
        if self.n_frames <= 1:
            return 0
        clamped = float(progress) % 1.0 if progress >= 1.0 else max(0.0, float(progress))
        return int(round(clamped * (self.n_frames - 1))) % self.n_frames


@dataclass(slots=True)
class ComparisonDesign:
    """One frozen design loaded into the Design Comparison tab."""

    design_id: str
    label: str
    source: str
    snapshot: dict[str, Any]
    trajectory: CachedTrajectory | None = None


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.upper() != "N/A" else None


@lru_cache(maxsize=1)
def _motor_catalog_metadata() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    """Return raw motor catalog rows indexed by motor_id, model, lowercase model, and lowercase part_number."""
    by_id: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    by_model_lower: dict[str, dict[str, Any]] = {}
    by_part_lower: dict[str, dict[str, Any]] = {}
    catalog_path = DATA_DIR / "motor_catalog.csv"
    if not catalog_path.exists():
        return by_id, by_model, by_model_lower, by_part_lower
    with catalog_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            motor_id = (row.get("motor_id") or "").strip()
            model = (row.get("model") or "").strip()
            part_number = (row.get("part_number") or "").strip()
            if motor_id:
                by_id[motor_id] = row
            if model:
                by_model[model] = row
                by_model_lower[model.lower()] = row
            if part_number:
                by_part_lower[part_number.lower()] = row
    return by_id, by_model, by_model_lower, by_part_lower


def _lookup_catalog_row(
    motor_id: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any] | None:
    by_id, by_model, by_model_lower, by_part_lower = _motor_catalog_metadata()
    if motor_id and motor_id in by_id:
        return by_id[motor_id]
    if model_name:
        cleaned = model_name.strip()
        if cleaned in by_model:
            return by_model[cleaned]
        lowered = cleaned.lower()
        if lowered in by_model_lower:
            return by_model_lower[lowered]
        if lowered in by_part_lower:
            return by_part_lower[lowered]
    return None


def _catalog_row_for_motor(motor: MotorSelection) -> dict[str, Any] | None:
    return _lookup_catalog_row(motor.motor_id, motor.name)


def _format_actuator_type(raw: str | None) -> str | None:
    if not raw:
        return None
    key = raw.strip().lower()
    return ACTUATOR_TYPE_LABELS.get(key, raw.replace("_", " ").title())


def _governing_failure_mode(structural: StructuralReport | None) -> str | None:
    if structural is None or not structural.safety_factors:
        return None
    finite_items = [
        (key, float(value))
        for key, value in structural.safety_factors.items()
        if math.isfinite(float(value))
    ]
    if not finite_items:
        return None
    worst_key, _ = min(finite_items, key=lambda item: item[1])
    return FAILURE_MODE_LABELS.get(worst_key, worst_key.replace("_sf", "").replace("_", " ").title())


def evaluate_motor_limit_status(
    *,
    motor_selected: bool,
    peak_torque_limit: float | None,
    max_rpm_limit: float | None,
    motor_a_peak_torque_nm: float | None,
    motor_b_peak_torque_nm: float | None,
    motor_a_peak_rpm: float | None,
    motor_b_peak_rpm: float | None,
) -> tuple[bool | None, str]:
    """Compute (within_motor_limits, limit_status_text) consistently."""
    if not motor_selected:
        return None, "No Motor Selected"
    torques = [v for v in (motor_a_peak_torque_nm, motor_b_peak_torque_nm) if v is not None]
    rpms = [v for v in (motor_a_peak_rpm, motor_b_peak_rpm) if v is not None]
    if not torques and not rpms:
        return None, "N/A"
    if peak_torque_limit is None and max_rpm_limit is None:
        return None, "Limits N/A"
    exceeds_torque = (
        peak_torque_limit is not None
        and bool(torques)
        and max(torques) > peak_torque_limit + 1e-9
    )
    exceeds_rpm = (
        max_rpm_limit is not None
        and bool(rpms)
        and max(rpms) > max_rpm_limit + 1e-9
    )
    if exceeds_torque and exceeds_rpm:
        return False, "EXCEEDS TORQUE & RPM"
    if exceeds_torque:
        return False, "EXCEEDS TORQUE"
    if exceeds_rpm:
        return False, "EXCEEDS RPM"
    return True, "PASS"


def compute_motor_headroom_metrics(
    *,
    rated_peak_torque_nm: float | None,
    max_rpm: float | None,
    motor_a_peak_torque_nm: float | None,
    motor_b_peak_torque_nm: float | None,
    motor_a_peak_rpm: float | None,
    motor_b_peak_rpm: float | None,
) -> dict[str, float | None]:
    """Compute worst-case motor torque/speed utilization and headroom metrics."""
    torques = [v for v in (motor_a_peak_torque_nm, motor_b_peak_torque_nm) if v is not None]
    rpms = [v for v in (motor_a_peak_rpm, motor_b_peak_rpm) if v is not None]
    req_peak_torque = max(torques) if torques else None
    req_peak_rpm = max(rpms) if rpms else None

    if req_peak_torque is not None and rated_peak_torque_nm is not None and rated_peak_torque_nm > 0.0:
        peak_torque_utilization_pct: float | None = 100.0 * req_peak_torque / rated_peak_torque_nm
    else:
        peak_torque_utilization_pct = None

    if req_peak_torque is not None and req_peak_torque > 0.0 and rated_peak_torque_nm is not None and rated_peak_torque_nm > 0.0:
        torque_headroom_x: float | None = rated_peak_torque_nm / req_peak_torque
    else:
        torque_headroom_x = None

    if req_peak_rpm is not None and max_rpm is not None and max_rpm > 0.0:
        peak_speed_utilization_pct: float | None = 100.0 * req_peak_rpm / max_rpm
    else:
        peak_speed_utilization_pct = None

    if req_peak_rpm is not None and max_rpm is not None:
        speed_headroom_rpm: float | None = max_rpm - req_peak_rpm
    else:
        speed_headroom_rpm = None

    return {
        "peak_torque_utilization_pct": peak_torque_utilization_pct,
        "torque_headroom_x": torque_headroom_x,
        "peak_speed_utilization_pct": peak_speed_utilization_pct,
        "speed_headroom_rpm": speed_headroom_rpm,
    }


def _build_motor_dict(motor: MotorSelection) -> dict[str, Any]:
    selected = bool(motor.motor_id is not None or motor.custom)
    if not selected:
        return {
            "selected": False,
            "motor_id": None,
            "brand": None,
            "manufacturer": None,
            "model": None,
            "name": None,
            "motor_type": None,
            "category": None,
            "type": None,
            "kv": None,
            "dimensions_mm": "N/A",
            "rated_peak_torque_nm": None,
            "rated_continuous_torque_nm": None,
            "peak_torque_nm_limit": None,
            "cont_torque_nm_limit": None,
            "max_rpm": None,
            "max_rpm_limit": None,
            "mass_g": None,
            "voltage_v": None,
            "gear_ratio": None,
            "price_usd": None,
        }
    row = _catalog_row_for_motor(motor)
    brand = _optional_str(row.get("manufacturer")) if row else ("Custom" if motor.custom else None)
    model = _optional_str(motor.name) or (_optional_str(row.get("model")) if row else None)
    category = (
        _format_actuator_type(_optional_str(row.get("actuator_type")))
        if row
        else ("Custom" if motor.custom else None)
    )
    kv = _finite_float(motor.kv)
    if kv is None and row is not None:
        kv = _finite_float(row.get("kv") or row.get("kv_rpm_per_v"))
    dims = _optional_str(motor.size_mm) or (_optional_str(row.get("size_mm")) if row else None) or "N/A"
    peak_limit = _finite_float(motor.peak_torque_nm)
    if peak_limit is None and row is not None:
        peak_limit = _finite_float(row.get("peak_torque_nm") or row.get("stall_torque_nm"))
    cont_limit = _finite_float(motor.continuous_torque_nm)
    if cont_limit is None and row is not None:
        cont_limit = _finite_float(row.get("continuous_torque_nm"))
    rpm_limit = _finite_float(motor.max_speed_rpm)
    if rpm_limit is None and row is not None:
        rpm_limit = _finite_float(row.get("max_speed_rpm") or row.get("no_load_speed_rpm"))
    mass_g = _finite_float(row.get("mass_g")) if row else None
    voltage_v = _finite_float(row.get("rated_voltage_v")) if row else None
    gear_ratio = _optional_str(row.get("gear_ratio")) if row else None
    price_usd = None
    if row is not None and (row.get("currency") or "").strip().upper() in ("", "USD"):
        price_usd = _finite_float(row.get("price"))
    return {
        "selected": True,
        "motor_id": _optional_str(motor.motor_id) or (_optional_str(row.get("motor_id")) if row else None),
        "brand": brand,
        "manufacturer": brand,
        "model": model,
        "name": model,
        "motor_type": category,
        "category": category,
        "type": category,
        "kv": kv,
        "dimensions_mm": dims,
        "rated_peak_torque_nm": peak_limit,
        "rated_continuous_torque_nm": cont_limit,
        "peak_torque_nm_limit": peak_limit,
        "cont_torque_nm_limit": cont_limit,
        "max_rpm": rpm_limit,
        "max_rpm_limit": rpm_limit,
        "mass_g": mass_g,
        "voltage_v": voltage_v,
        "gear_ratio": gear_ratio,
        "price_usd": price_usd,
    }


def default_design_label(
    goal_name: str,
    active_path_name: str,
    speed_scale: float,
    applied_load_n: float,
    motor_model: str | None = None,
) -> str:
    parts = [goal_name or "Design"]
    if motor_model:
        parts.append(motor_model)
    parts.append(active_path_name or "Path")
    parts.append(f"{speed_scale:g}x")
    parts.append(f"{applied_load_n:g}N")
    return " | ".join(parts)


def build_comparison_snapshot(
    *,
    params: MechanismParams,
    box: BoundingBox,
    active_path: TaskPath,
    goal_name: str,
    motor: MotorSelection,
    load: LoadSpec,
    manufacturing: ManufacturingSpec,
    speed_scale: float = 1.0,
    period_s: float | None = None,
    sample_rate_hz: float = 100.0,
    coarse_feasible: bool | None = None,
    dense_feasible: bool | None = None,
    verified_report: MultiPathReport | None = None,
    tolerance: FabricationToleranceReport | None = None,
    motor_profile: MotorControlProfile | None = None,
    structural_report: StructuralReport | None = None,
    design_label: str | None = None,
) -> dict[str, Any]:
    """Assemble a JSON-safe comparison_snapshot dictionary."""
    resolved_period = float(period_s) if period_s is not None else (1.0 / max(float(speed_scale), 1e-6))
    motor_dict = _build_motor_dict(motor)
    applied_load = float(load.design_load_n)

    if verified_report is not None:
        if dense_feasible is None:
            dense_feasible = bool(verified_report.strictly_feasible)
        mu1_min = _finite_float(verified_report.obs_mu1_min)
        mu2_min = _finite_float(verified_report.obs_mu2_min)
        min_box_clearance = _finite_float(verified_report.min_box_clearance_mm)
        rejection_reasons = list(verified_report.rejection_reasons)
    else:
        mu1_min = None
        mu2_min = None
        min_box_clearance = None
        rejection_reasons = []

    if tolerance is not None:
        tol_passed: int | None = int(tolerance.corners_passed)
        tol_total: int | None = int(len(tolerance.corners))
        tol_verdict: str | None = str(tolerance.verdict)
    else:
        tol_passed = None
        tol_total = None
        tol_verdict = None

    if motor_profile is not None and len(motor_profile.requirements) >= 2:
        req_a, req_b = motor_profile.requirements[0], motor_profile.requirements[1]
        a_peak_tau = _finite_float(req_a.peak_torque_nm)
        a_rms_tau = _finite_float(req_a.rms_torque_nm)
        a_peak_rpm = _finite_float(req_a.peak_speed_rpm)
        b_peak_tau = _finite_float(req_b.peak_torque_nm)
        b_rms_tau = _finite_float(req_b.rms_torque_nm)
        b_peak_rpm = _finite_float(req_b.peak_speed_rpm)
        resolved_period = float(motor_profile.period_s)
        sample_rate_hz = float(motor_profile.sample_rate_hz)
    else:
        a_peak_tau = a_rms_tau = a_peak_rpm = None
        b_peak_tau = b_rms_tau = b_peak_rpm = None

    within_limits, limit_status = evaluate_motor_limit_status(
        motor_selected=bool(motor_dict["selected"]),
        peak_torque_limit=motor_dict["rated_peak_torque_nm"],
        max_rpm_limit=motor_dict["max_rpm"],
        motor_a_peak_torque_nm=a_peak_tau,
        motor_b_peak_torque_nm=b_peak_tau,
        motor_a_peak_rpm=a_peak_rpm,
        motor_b_peak_rpm=b_peak_rpm,
    )
    headroom = compute_motor_headroom_metrics(
        rated_peak_torque_nm=motor_dict["rated_peak_torque_nm"],
        max_rpm=motor_dict["max_rpm"],
        motor_a_peak_torque_nm=a_peak_tau,
        motor_b_peak_torque_nm=b_peak_tau,
        motor_a_peak_rpm=a_peak_rpm,
        motor_b_peak_rpm=b_peak_rpm,
    )

    if structural_report is not None:
        structural_dict = {
            "material_name": str(structural_report.material_name),
            "thickness_mm": _finite_float(structural_report.thickness_mm),
            "stance_load_capacity_n": _finite_float(structural_report.stance_load_capacity_n),
            "landing_load_capacity_n": _finite_float(structural_report.landing_load_capacity_n),
            "overall_safety_factor": _finite_float(structural_report.overall_safety_factor),
            "governing_failure_mode": _governing_failure_mode(structural_report),
        }
    else:
        structural_dict = {
            "material_name": str(manufacturing.material) if manufacturing.material else None,
            "thickness_mm": _finite_float(manufacturing.thickness_mm) if not manufacturing.auto_thickness else None,
            "stance_load_capacity_n": None,
            "landing_load_capacity_n": None,
            "overall_safety_factor": None,
            "governing_failure_mode": None,
        }

    label = design_label or default_design_label(
        goal_name,
        active_path.name,
        float(speed_scale),
        applied_load,
        motor_dict["model"],
    )

    return {
        "design_label": label,
        "geometry": {
            "d_mm": float(params.d),
            "a_mm": float(params.a),
            "b_mm": float(params.b),
            "L_mm": float(params.total_length),
            "motor_a": [float(params.motor_a[0]), float(params.motor_a[1])],
            "motor_b": [float(params.motor_b[0]), float(params.motor_b[1])],
            "box_width_mm": float(box.width_mm),
            "box_height_mm": float(box.height_mm),
            "box_margin_mm": float(box.wall_margin_mm),
            "working_mode": list(MODE_OUTWARD),
            "goal_name": str(goal_name),
            "active_path_name": str(active_path.name),
            "active_path_points": [[float(x), float(y)] for x, y in active_path.points],
        },
        "kinematics": {
            "coarse_feasible": None if coarse_feasible is None else bool(coarse_feasible),
            "dense_feasible": None if dense_feasible is None else bool(dense_feasible),
            "mu1_min": mu1_min,
            "mu2_min": mu2_min,
            "min_box_clearance_mm": min_box_clearance,
            "tolerance_0p5_passed": tol_passed,
            "tolerance_0p5_total": tol_total,
            "tolerance_0p5_verdict": tol_verdict,
            "rejection_reasons": rejection_reasons,
        },
        "motor": motor_dict,
        "motor_performance": {
            "speed_scale": float(speed_scale),
            "period_s": float(resolved_period),
            "sample_rate_hz": float(sample_rate_hz),
            "applied_load_n": applied_load,
            "motor_a_peak_torque_nm": a_peak_tau,
            "motor_a_rms_torque_nm": a_rms_tau,
            "motor_a_peak_rpm": a_peak_rpm,
            "motor_b_peak_torque_nm": b_peak_tau,
            "motor_b_rms_torque_nm": b_rms_tau,
            "motor_b_peak_rpm": b_peak_rpm,
            "peak_torque_utilization_pct": headroom["peak_torque_utilization_pct"],
            "torque_headroom_x": headroom["torque_headroom_x"],
            "peak_speed_utilization_pct": headroom["peak_speed_utilization_pct"],
            "speed_headroom_rpm": headroom["speed_headroom_rpm"],
            "within_motor_limits": within_limits,
            "limit_status_text": limit_status,
        },
        "structural": structural_dict,
    }


def compute_trajectory(snapshot: Mapping[str, Any]) -> CachedTrajectory | None:
    """Precompute 2D pose samples for lag-free synchronized playback."""
    geom = snapshot.get("geometry")
    if not isinstance(geom, Mapping):
        return None
    raw_points = geom.get("active_path_points")
    if not raw_points or len(raw_points) < 3:
        return None
    try:
        points = np.asarray(raw_points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
            return None
        path = TaskPath(points, str(geom.get("active_path_name") or "Path"), True)
        motor_a = tuple(float(v) for v in geom["motor_a"])
        motor_b = tuple(float(v) for v in geom["motor_b"])
        d_mm = float(np.hypot(motor_b[0] - motor_a[0], motor_b[1] - motor_a[1]))
        params = MechanismParams(d_mm, float(geom["a_mm"]), float(geom["b_mm"]), motor_a, motor_b)
        box = BoundingBox(
            width_mm=float(geom.get("box_width_mm", 240.0)),
            height_mm=float(geom.get("box_height_mm", 240.0)),
            wall_margin_mm=float(geom.get("box_margin_mm", 5.0)),
        )
        config = EvalConfig(packaging_box=box)
        report = evaluate_at_spacing(params, path, config, spacing_mm=2.5)
        closed = np.vstack((path.points, path.points[0]))
        return CachedTrajectory(
            foot=np.asarray(report.p_target, dtype=float),
            knee_left=np.asarray(report.knee_left, dtype=float),
            knee_right=np.asarray(report.knee_right, dtype=float),
            valid=np.asarray(report.valid, dtype=bool),
            path_closed=closed,
            motor_a=np.asarray(motor_a, dtype=float),
            motor_b=np.asarray(motor_b, dtype=float),
        )
    except Exception:
        return None


def _select_profile_for_speed(
    profiles: Sequence[MotorControlProfile],
    speed_scale: float,
) -> MotorControlProfile | None:
    if not profiles:
        return None
    for profile in profiles:
        if math.isclose(profile.speed_scale, speed_scale, rel_tol=0.0, abs_tol=1e-6):
            return profile
    return min(profiles, key=lambda profile: abs(profile.speed_scale - speed_scale))


def build_snapshot_from_window(
    window: Any,
    *,
    compute_missing: bool = False,
) -> dict[str, Any] | None:
    """Build a comparison_snapshot from a live LegStudioWindow."""
    if not getattr(window, "paths", None):
        return None
    if hasattr(window, "flush_pending_level3_refresh"):
        window.flush_pending_level3_refresh()
    mount = MotorMount(
        (window.motor_a_x.value(), window.motor_a_y.value()),
        (window.motor_b_x.value(), window.motor_b_y.value()),
    )
    box = BoundingBox(
        window.box_width.value(),
        window.box_height.value(),
        window.wall_margin_mm_value(),
    )
    snapped_box = snap_box_to_ground(box, window.paths, mount).box
    load_min = window.load_min.value()
    load_max = max(load_min, window.load_max.value())
    load = LoadSpec(
        "single" if window.load_mode.currentIndex() == 0 else "range",
        window.load_single.value(),
        load_min,
        load_max,
    )
    manufacturing = ManufacturingSpec(
        window.material_combo.currentText(),
        window.auto_thickness.isChecked(),
        None if window.auto_thickness.isChecked() else window.thickness.value(),
    )
    motor = window.selected_motor()
    walk_index = int(np.clip(getattr(window, "walk_path_index", 0), 0, len(window.paths) - 1))
    active_path = window.paths[walk_index]
    speed_scale = float(window.speed_combo.currentData() or 1.0)

    goal_key = window.goal_selector.currentText() if hasattr(window, "goal_selector") else ""
    optimized = window.results.get(goal_key) if getattr(window, "results", None) else None
    use_optimized = bool(
        optimized is not None
        and window._checked_goals()
        and not window.show_default_design.isChecked()
    )
    if use_optimized:
        params = optimized.params
        goal_name = GOAL_DISPLAY_NAMES.get(goal_key, goal_key.replace("_", " ").title())
        coarse_feasible = bool(optimized.found_feasible)
        dense_feasible = bool(optimized.verified_feasible and optimized.verified_report.strictly_feasible)
        verified_report = optimized.verified_report
        tolerance = optimized.tolerance
    else:
        params = MechanismParams(mount.distance, window.a_spin.value(), window.b_spin.value(), mount.motor_a, mount.motor_b)
        goal_name = "Default / Manual"
        verified_report = getattr(window, "default_report", None)
        if verified_report is None:
            verified_report = getattr(window, "active_display_report", None)
        coarse_feasible = bool(verified_report.strictly_feasible) if verified_report is not None else None
        dense_feasible = bool(verified_report.strictly_feasible) if verified_report is not None else None
        tolerance = getattr(window, "default_tolerance", None)

    eval_config = EvalConfig(
        a_bounds=window.eval_config.a_bounds,
        b_bounds=window.eval_config.b_bounds,
        sample_spacing_mm=window.eval_config.sample_spacing_mm,
        mu1_min=window.eval_config.mu1_min,
        mu2_min=window.eval_config.mu2_min,
        max_step_deg=window.eval_config.max_step_deg,
        verify_density_factor=window.eval_config.verify_density_factor,
        joint_limits_rad=window.eval_config.joint_limits_rad,
        fabrication_tolerance_mm=window.fabrication_tolerance.value(),
        packaging_box=snapped_box,
    )

    if verified_report is None and compute_missing:
        verified_report = verify_paths(params, (active_path,), eval_config)
        dense_feasible = bool(verified_report.strictly_feasible)
        coarse_feasible = dense_feasible
    if (
        tolerance is not None
        and not math.isclose(
            float(tolerance.delta_mm),
            float(eval_config.fabrication_tolerance_mm),
            abs_tol=1e-9,
        )
    ):
        tolerance = None
    if tolerance is None and compute_missing and verified_report is not None:
        tolerance = check_fabrication_tolerance(params, (active_path,), eval_config)

    motor_profile = _select_profile_for_speed(getattr(window, "motor_profiles", ()), speed_scale)
    if motor_profile is not None and not math.isclose(motor_profile.speed_scale, speed_scale, abs_tol=1e-6):
        motor_profile = None
    if motor_profile is None and compute_missing:
        try:
            motor_profile = generate_motor_profile(
                params,
                active_path,
                eval_config,
                period_s=1.0 / max(speed_scale, 1e-6),
                sample_rate_hz=100.0,
                speed_scale=speed_scale,
                foot_load_n=load.design_load_n,
                motor=motor if (motor.motor_id or motor.custom) else None,
            )
        except ValueError:
            motor_profile = None

    structural_report = getattr(window, "structural_report", None)
    if structural_report is None and compute_missing:
        try:
            structural_report = analyze_structure(
                params,
                (active_path,),
                eval_config,
                manufacturing.material,
                window.material_library["materials"][manufacturing.material],
                load,
                manufacturing,
                window.hardware_library,
            )
        except (ValueError, KeyError):
            structural_report = None

    return build_comparison_snapshot(
        params=params,
        box=snapped_box,
        active_path=active_path,
        goal_name=goal_name,
        motor=motor,
        load=load,
        manufacturing=manufacturing,
        speed_scale=speed_scale,
        coarse_feasible=coarse_feasible,
        dense_feasible=dense_feasible,
        verified_report=verified_report,
        tolerance=tolerance,
        motor_profile=motor_profile,
        structural_report=structural_report,
    )


def capture_current_design_for_comparison(window: Any) -> ComparisonDesign:
    """Capture a frozen snapshot of the current workspace design for Tab 6."""
    snapshot = build_snapshot_from_window(window, compute_missing=True)
    if snapshot is None:
        raise ValueError("Cannot capture design: no target path is loaded in the workspace.")
    return ComparisonDesign(
        design_id=uuid.uuid4().hex[:10],
        label=str(snapshot["design_label"]),
        source="Current",
        snapshot=snapshot,
        trajectory=compute_trajectory(snapshot),
    )


def _normalize_snapshot(raw: Mapping[str, Any], fallback_label: str) -> dict[str, Any]:
    """Ensure every expected comparison_snapshot sub-dict and key exists."""
    geom = dict(raw.get("geometry") or {})
    kin = dict(raw.get("kinematics") or {})
    mot = dict(raw.get("motor") or {})
    perf = dict(raw.get("motor_performance") or {})
    struct = dict(raw.get("structural") or {})

    a_mm = _finite_float(geom.get("a_mm"))
    b_mm = _finite_float(geom.get("b_mm"))
    d_mm = _finite_float(geom.get("d_mm"))
    l_mm = _finite_float(geom.get("L_mm"))
    if l_mm is None and a_mm is not None and b_mm is not None:
        l_mm = 2.0 * (a_mm + b_mm)

    motor_id = _optional_str(mot.get("motor_id"))
    brand = _optional_str(mot.get("brand") or mot.get("manufacturer"))
    model = _optional_str(mot.get("model") or mot.get("name"))
    category = _optional_str(mot.get("motor_type") or mot.get("category") or mot.get("type"))
    selected = bool(mot.get("selected", bool(model or motor_id)))

    # Graceful catalog backfill for older V2 JSONs that only saved motor name/model
    row = _lookup_catalog_row(motor_id, model) if selected else None
    if row is not None:
        if motor_id is None:
            motor_id = _optional_str(row.get("motor_id"))
        if brand is None:
            brand = _optional_str(row.get("manufacturer"))
        if model is None:
            model = _optional_str(row.get("model"))
        if category is None:
            category = _format_actuator_type(_optional_str(row.get("actuator_type")))

    kv = _finite_float(mot.get("kv"))
    if kv is None and row is not None:
        kv = _finite_float(row.get("kv") or row.get("kv_rpm_per_v"))

    dims = _optional_str(mot.get("dimensions_mm"))
    if dims is None and row is not None:
        dims = _optional_str(row.get("size_mm"))
    dims = dims or "N/A"

    peak_limit = _finite_float(mot.get("rated_peak_torque_nm"))
    if peak_limit is None:
        peak_limit = _finite_float(mot.get("peak_torque_nm_limit"))
    if peak_limit is None and row is not None:
        peak_limit = _finite_float(row.get("peak_torque_nm") or row.get("stall_torque_nm"))

    cont_limit = _finite_float(mot.get("rated_continuous_torque_nm"))
    if cont_limit is None:
        cont_limit = _finite_float(mot.get("cont_torque_nm_limit"))
    if cont_limit is None and row is not None:
        cont_limit = _finite_float(row.get("continuous_torque_nm"))

    rpm_limit = _finite_float(mot.get("max_rpm"))
    if rpm_limit is None:
        rpm_limit = _finite_float(mot.get("max_rpm_limit"))
    if rpm_limit is None and row is not None:
        rpm_limit = _finite_float(row.get("max_speed_rpm") or row.get("no_load_speed_rpm"))

    mass_g = _finite_float(mot.get("mass_g"))
    if mass_g is None and row is not None:
        mass_g = _finite_float(row.get("mass_g"))

    voltage_v = _finite_float(mot.get("voltage_v"))
    if voltage_v is None and row is not None:
        voltage_v = _finite_float(row.get("rated_voltage_v"))

    gear_ratio = _optional_str(mot.get("gear_ratio"))
    if gear_ratio is None and row is not None:
        gear_ratio = _optional_str(row.get("gear_ratio"))

    price_usd = _finite_float(mot.get("price_usd"))
    if price_usd is None and row is not None and (row.get("currency") or "").strip().upper() in ("", "USD"):
        price_usd = _finite_float(row.get("price"))

    a_peak_tau = _finite_float(perf.get("motor_a_peak_torque_nm"))
    b_peak_tau = _finite_float(perf.get("motor_b_peak_torque_nm"))
    a_peak_rpm = _finite_float(perf.get("motor_a_peak_rpm"))
    b_peak_rpm = _finite_float(perf.get("motor_b_peak_rpm"))

    within_limits = perf.get("within_motor_limits")
    limit_text = _optional_str(perf.get("limit_status_text"))
    if limit_text is None or (limit_text == "Limits N/A" and (peak_limit is not None or rpm_limit is not None)):
        within_limits, limit_text = evaluate_motor_limit_status(
            motor_selected=selected,
            peak_torque_limit=peak_limit,
            max_rpm_limit=rpm_limit,
            motor_a_peak_torque_nm=a_peak_tau,
            motor_b_peak_torque_nm=b_peak_tau,
            motor_a_peak_rpm=a_peak_rpm,
            motor_b_peak_rpm=b_peak_rpm,
        )

    headroom = compute_motor_headroom_metrics(
        rated_peak_torque_nm=peak_limit,
        max_rpm=rpm_limit,
        motor_a_peak_torque_nm=a_peak_tau,
        motor_b_peak_torque_nm=b_peak_tau,
        motor_a_peak_rpm=a_peak_rpm,
        motor_b_peak_rpm=b_peak_rpm,
    )
    peak_torque_util = _finite_float(perf.get("peak_torque_utilization_pct"))
    if peak_torque_util is None:
        peak_torque_util = headroom["peak_torque_utilization_pct"]
    torque_headroom = _finite_float(perf.get("torque_headroom_x"))
    if torque_headroom is None:
        torque_headroom = headroom["torque_headroom_x"]
    peak_speed_util = _finite_float(perf.get("peak_speed_utilization_pct"))
    if peak_speed_util is None:
        peak_speed_util = headroom["peak_speed_utilization_pct"]
    speed_headroom = _finite_float(perf.get("speed_headroom_rpm"))
    if speed_headroom is None:
        speed_headroom = headroom["speed_headroom_rpm"]

    label = _optional_str(raw.get("design_label")) or fallback_label
    return {
        "design_label": label,
        "geometry": {
            "d_mm": d_mm,
            "a_mm": a_mm,
            "b_mm": b_mm,
            "L_mm": l_mm,
            "motor_a": list(geom.get("motor_a") or [0.0, 0.0]),
            "motor_b": list(geom.get("motor_b") or [d_mm or 60.0, 0.0]),
            "box_width_mm": _finite_float(geom.get("box_width_mm")) or 240.0,
            "box_height_mm": _finite_float(geom.get("box_height_mm")) or 240.0,
            "box_margin_mm": _finite_float(geom.get("box_margin_mm")) or 5.0,
            "working_mode": list(geom.get("working_mode") or list(MODE_OUTWARD)),
            "goal_name": _optional_str(geom.get("goal_name")) or "N/A",
            "active_path_name": _optional_str(geom.get("active_path_name")) or "N/A",
            "active_path_points": list(geom.get("active_path_points") or []),
        },
        "kinematics": {
            "coarse_feasible": kin.get("coarse_feasible"),
            "dense_feasible": kin.get("dense_feasible"),
            "mu1_min": _finite_float(kin.get("mu1_min")),
            "mu2_min": _finite_float(kin.get("mu2_min")),
            "min_box_clearance_mm": _finite_float(kin.get("min_box_clearance_mm")),
            "tolerance_0p5_passed": kin.get("tolerance_0p5_passed"),
            "tolerance_0p5_total": kin.get("tolerance_0p5_total"),
            "tolerance_0p5_verdict": _optional_str(kin.get("tolerance_0p5_verdict")),
            "rejection_reasons": list(kin.get("rejection_reasons") or []),
        },
        "motor": {
            "selected": selected,
            "motor_id": motor_id,
            "brand": brand,
            "manufacturer": brand,
            "model": model,
            "name": model,
            "motor_type": category,
            "category": category,
            "type": category,
            "kv": kv,
            "dimensions_mm": dims,
            "rated_peak_torque_nm": peak_limit,
            "rated_continuous_torque_nm": cont_limit,
            "peak_torque_nm_limit": peak_limit,
            "cont_torque_nm_limit": cont_limit,
            "max_rpm": rpm_limit,
            "max_rpm_limit": rpm_limit,
            "mass_g": mass_g,
            "voltage_v": voltage_v,
            "gear_ratio": gear_ratio,
            "price_usd": price_usd,
        },
        "motor_performance": {
            "speed_scale": _finite_float(perf.get("speed_scale")),
            "period_s": _finite_float(perf.get("period_s")),
            "sample_rate_hz": _finite_float(perf.get("sample_rate_hz")),
            "applied_load_n": _finite_float(perf.get("applied_load_n")),
            "motor_a_peak_torque_nm": a_peak_tau,
            "motor_a_rms_torque_nm": _finite_float(perf.get("motor_a_rms_torque_nm")),
            "motor_a_peak_rpm": a_peak_rpm,
            "motor_b_peak_torque_nm": b_peak_tau,
            "motor_b_rms_torque_nm": _finite_float(perf.get("motor_b_rms_torque_nm")),
            "motor_b_peak_rpm": b_peak_rpm,
            "peak_torque_utilization_pct": peak_torque_util,
            "torque_headroom_x": torque_headroom,
            "peak_speed_utilization_pct": peak_speed_util,
            "speed_headroom_rpm": speed_headroom,
            "within_motor_limits": within_limits,
            "limit_status_text": limit_text,
        },
        "structural": {
            "material_name": _optional_str(struct.get("material_name")),
            "thickness_mm": _finite_float(struct.get("thickness_mm")),
            "stance_load_capacity_n": _finite_float(struct.get("stance_load_capacity_n")),
            "landing_load_capacity_n": _finite_float(struct.get("landing_load_capacity_n")),
            "overall_safety_factor": _finite_float(struct.get("overall_safety_factor")),
            "governing_failure_mode": _optional_str(struct.get("governing_failure_mode")),
        },
    }


def _reconstruct_snapshot_from_project(project: ProjectState, fallback_label: str) -> dict[str, Any]:
    """Reconstruct a full comparison_snapshot from a legacy V2 ProjectState."""
    paths = tuple(snap_path_to_ground(path) for path in project.paths)
    active_path = paths[0]
    snapped_box = snap_box_to_ground(project.box, paths, project.mount).box
    eval_config = EvalConfig(
        a_bounds=project.eval_config.a_bounds,
        b_bounds=project.eval_config.b_bounds,
        sample_spacing_mm=project.eval_config.sample_spacing_mm,
        mu1_min=project.eval_config.mu1_min,
        mu2_min=project.eval_config.mu2_min,
        max_step_deg=project.eval_config.max_step_deg,
        verify_density_factor=project.eval_config.verify_density_factor,
        joint_limits_rad=project.eval_config.joint_limits_rad,
        fabrication_tolerance_mm=project.eval_config.fabrication_tolerance_mm,
        packaging_box=snapped_box,
    )

    # Pick goal metadata if optimization_results exist.
    goal_name = "Default / Manual"
    params = project.mechanism()
    coarse_feasible: bool | None = None
    if project.optimization_results:
        preferred = next(
            (key for key in ("balanced", "minimize_size", "maximize_robustness") if key in project.optimization_results),
            next(iter(project.optimization_results)),
        )
        entry = project.optimization_results[preferred]
        goal_name = GOAL_DISPLAY_NAMES.get(preferred, str(preferred).replace("_", " ").title())
        if isinstance(entry, Mapping):
            if "found_feasible" in entry:
                coarse_feasible = bool(entry["found_feasible"])
            entry_params = entry.get("params")
            if isinstance(entry_params, Mapping):
                try:
                    ma = tuple(float(v) for v in entry_params.get("motor_a", project.mount.motor_a))
                    mb = tuple(float(v) for v in entry_params.get("motor_b", project.mount.motor_b))
                    d_val = float(np.hypot(mb[0] - ma[0], mb[1] - ma[1]))
                    params = MechanismParams(
                        d_val,
                        float(entry_params["a_mm"]),
                        float(entry_params["b_mm"]),
                        ma,
                        mb,
                    )
                except Exception:
                    params = project.mechanism()

    verified_report: MultiPathReport | None = None
    tolerance: FabricationToleranceReport | None = None
    try:
        if coarse_feasible is None:
            coarse_report = evaluate_paths(params, (active_path,), eval_config)
            coarse_feasible = bool(coarse_report.strictly_feasible)
        verified_report = verify_paths(params, (active_path,), eval_config)
        tolerance = check_fabrication_tolerance(params, (active_path,), eval_config)
    except Exception:
        verified_report = None
        tolerance = None

    motor_profile: MotorControlProfile | None = None
    if verified_report is not None and verified_report.strictly_feasible:
        try:
            motor_profile = generate_motor_profile(
                params,
                active_path,
                eval_config,
                period_s=1.0,
                sample_rate_hz=100.0,
                speed_scale=1.0,
                foot_load_n=project.load.design_load_n,
                motor=project.motor if (project.motor.motor_id or project.motor.custom) else None,
            )
        except Exception:
            motor_profile = None

    structural_report: StructuralReport | None = None
    if verified_report is not None and verified_report.strictly_feasible:
        try:
            materials = load_material_library()["materials"]
            material_props = materials.get(project.manufacturing.material)
            if material_props is not None:
                structural_report = analyze_structure(
                    params,
                    (active_path,),
                    eval_config,
                    project.manufacturing.material,
                    material_props,
                    project.load,
                    project.manufacturing,
                    load_hardware_library(),
                )
        except Exception:
            structural_report = None

    return build_comparison_snapshot(
        params=params,
        box=snapped_box,
        active_path=active_path,
        goal_name=goal_name,
        motor=project.motor,
        load=project.load,
        manufacturing=project.manufacturing,
        speed_scale=1.0,
        period_s=1.0,
        sample_rate_hz=100.0,
        coarse_feasible=coarse_feasible,
        dense_feasible=bool(verified_report.strictly_feasible) if verified_report is not None else None,
        verified_report=verified_report,
        tolerance=tolerance,
        motor_profile=motor_profile,
        structural_report=structural_report,
        design_label=fallback_label,
    )


def load_design_for_comparison(json_path: str | Path) -> ComparisonDesign:
    """Load a V2 project JSON (with or without comparison_snapshot) for Tab 6."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Design JSON file not found: {path}")

    def _reject_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON in '{path.name}': non-finite number '{value}' is not allowed.")

    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON file '{path.name}': {exc.msg} (line {exc.lineno}).") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Invalid design file '{path.name}': expected a JSON object at top level.")

    fallback_label = path.stem.replace("_", " ")
    raw_snapshot = payload.get("comparison_snapshot")
    if isinstance(raw_snapshot, Mapping) and isinstance(raw_snapshot.get("geometry"), Mapping):
        geom = raw_snapshot["geometry"]
        if not geom.get("active_path_points") or geom.get("a_mm") is None or geom.get("b_mm") is None:
            raise ValueError(
                f"Invalid comparison_snapshot in '{path.name}': missing required geometry fields."
            )
        snapshot = _normalize_snapshot(raw_snapshot, fallback_label)
    else:
        if payload.get("schema") != SCHEMA:
            raise ValueError(
                f"Unsupported JSON file '{path.name}': expected schema '{SCHEMA}' "
                f"or a valid 'comparison_snapshot' object."
            )
        try:
            project = project_from_dict(payload)
        except Exception as exc:
            raise ValueError(f"Invalid V2 project file '{path.name}': {exc}") from exc
        snapshot = _reconstruct_snapshot_from_project(project, fallback_label)

    return ComparisonDesign(
        design_id=uuid.uuid4().hex[:10],
        label=str(snapshot["design_label"]),
        source=path.name,
        snapshot=snapshot,
        trajectory=compute_trajectory(snapshot),
    )


# ---------------------------------------------------------------------------
# Side-by-side comparison table rows & CSV export
# ---------------------------------------------------------------------------

def _fmt_num(value: Any, decimals: int = 2, suffix: str = "") -> str:
    num = _finite_float(value)
    if num is None:
        return "N/A"
    return f"{num:.{decimals}f}{suffix}"


def _fmt_pair(first: Any, second: Any, decimals: int = 2, sep: str = " / ") -> str:
    v1 = _finite_float(first)
    v2 = _finite_float(second)
    if v1 is None and v2 is None:
        return "N/A"
    s1 = f"{v1:.{decimals}f}" if v1 is not None else "N/A"
    s2 = f"{v2:.{decimals}f}" if v2 is not None else "N/A"
    return f"{s1}{sep}{s2}"


def _fmt_links(design: ComparisonDesign) -> str:
    g = design.snapshot["geometry"]
    d, a, b = _finite_float(g.get("d_mm")), _finite_float(g.get("a_mm")), _finite_float(g.get("b_mm"))
    if d is None and a is None and b is None:
        return "N/A"
    return (
        f"{d:.1f} / {a:.1f} / {b:.1f} mm"
        if (d is not None and a is not None and b is not None)
        else "N/A"
    )


def _fmt_verdict(design: ComparisonDesign) -> str:
    val = design.snapshot["kinematics"].get("dense_feasible")
    if val is True:
        return "FEASIBLE"
    if val is False:
        return "INFEASIBLE"
    return "N/A"


def _fmt_tolerance(design: ComparisonDesign) -> str:
    k = design.snapshot["kinematics"]
    passed = k.get("tolerance_0p5_passed")
    total = k.get("tolerance_0p5_total")
    verdict = _optional_str(k.get("tolerance_0p5_verdict"))
    if passed is None or total is None:
        return verdict or "N/A"
    if verdict:
        return f"{passed}/{total} ({verdict})"
    return f"{passed}/{total}"


def _fmt_motor_brand_model(design: ComparisonDesign) -> str:
    m = design.snapshot["motor"]
    if not m.get("selected"):
        return "No Motor Selected"
    brand = _optional_str(m.get("brand") or m.get("manufacturer"))
    model = _optional_str(m.get("model") or m.get("name"))
    if brand and model:
        return f"{brand} — {model}"
    return model or brand or "N/A"


def _fmt_motor_type_kv_gear(design: ComparisonDesign) -> str:
    m = design.snapshot["motor"]
    if not m.get("selected"):
        return "N/A"
    parts: list[str] = []
    cat = _optional_str(m.get("motor_type") or m.get("category") or m.get("type"))
    if cat:
        parts.append(cat)
    kv = _finite_float(m.get("kv"))
    if kv is not None:
        parts.append(f"{kv:g} kV")
    gear = _optional_str(m.get("gear_ratio"))
    if gear:
        parts.append(gear)
    return " | ".join(parts) if parts else "N/A"


def _fmt_motor_mass_pair(design: ComparisonDesign) -> str:
    m = design.snapshot["motor"]
    if not m.get("selected"):
        return "N/A"
    mass = _finite_float(m.get("mass_g"))
    if mass is None:
        return "N/A"
    pair = 2.0 * mass
    if math.isclose(mass, round(mass), abs_tol=1e-6):
        return f"{mass:.0f} / {pair:.0f}"
    return f"{mass:.1f} / {pair:.1f}"


def _fmt_motor_size(design: ComparisonDesign) -> str:
    m = design.snapshot["motor"]
    if not m.get("selected"):
        return "N/A"
    return _optional_str(m.get("dimensions_mm")) or "N/A"


def _fmt_motor_limit_verdict(design: ComparisonDesign) -> str:
    m = design.snapshot["motor"]
    if not m.get("selected"):
        return "NO MOTOR"
    raw = _optional_str(design.snapshot["motor_performance"].get("limit_status_text"))
    if raw is None:
        return "N/A"
    upper = raw.upper()
    if upper == "NO MOTOR SELECTED":
        return "NO MOTOR"
    if upper == "EXCEEDS TORQUE & RPM":
        return "EXCEEDS BOTH"
    return raw


def _fmt_speed_period(design: ComparisonDesign) -> str:
    p = design.snapshot["motor_performance"]
    scale = _finite_float(p.get("speed_scale"))
    period = _finite_float(p.get("period_s"))
    if scale is None and period is None:
        return "N/A"
    s_txt = f"{scale:g}x" if scale is not None else "N/A"
    p_txt = f"{period:.2f} s" if period is not None else "N/A"
    return f"{s_txt} ({p_txt})"


def _motor_peak_or_cont_torque(design: ComparisonDesign) -> float | None:
    m = design.snapshot["motor"]
    val = _finite_float(m.get("rated_peak_torque_nm"))
    if val is None:
        val = _finite_float(m.get("peak_torque_nm_limit"))
    if val is None:
        val = _finite_float(m.get("rated_continuous_torque_nm") or m.get("cont_torque_nm_limit"))
    return val


def _motor_max_rpm(design: ComparisonDesign) -> float | None:
    m = design.snapshot["motor"]
    val = _finite_float(m.get("max_rpm"))
    if val is None:
        val = _finite_float(m.get("max_rpm_limit"))
    return val


def _is_gt(value: float | None, threshold: float) -> bool:
    return value is not None and value > threshold + 1e-9


def _is_lt(value: float | None, threshold: float) -> bool:
    return value is not None and value < threshold - 1e-9


@dataclass(frozen=True, slots=True)
class ComparisonRowSpec:
    """Metadata for one metric row in the side-by-side comparison table."""

    section: str
    metric: str
    formatter: Callable[[ComparisonDesign], str]
    direction: str | None = None  # "lower" | "higher" | "qualitative" | "verdict" | None
    numeric_extractor: Callable[[ComparisonDesign], float | None] | None = None
    over_limit_checker: Callable[[ComparisonDesign], bool] | None = None


COMPARISON_ROW_SPECS: tuple[ComparisonRowSpec, ...] = (
    # Design & Geometry
    ComparisonRowSpec("Design & Geometry", "Source", lambda d: d.source or "N/A", direction="qualitative"),
    ComparisonRowSpec(
        "Design & Geometry",
        "Goal",
        lambda d: _optional_str(d.snapshot["geometry"].get("goal_name")) or "N/A",
        direction="qualitative",
    ),
    ComparisonRowSpec(
        "Design & Geometry",
        "Active Path",
        lambda d: _optional_str(d.snapshot["geometry"].get("active_path_name")) or "N/A",
        direction="qualitative",
    ),
    ComparisonRowSpec("Design & Geometry", "Link Lengths (d / a / b)", _fmt_links, direction="qualitative"),
    ComparisonRowSpec(
        "Design & Geometry",
        "Total Moving Length L (mm)",
        lambda d: _fmt_num(d.snapshot["geometry"].get("L_mm"), 1),
        direction="lower",
        numeric_extractor=lambda d: _finite_float(d.snapshot["geometry"].get("L_mm")),
    ),
    # Kinematic Feasibility
    ComparisonRowSpec("Kinematic Feasibility", "Dense Verdict", _fmt_verdict, direction="verdict"),
    ComparisonRowSpec(
        "Kinematic Feasibility",
        "Min μ1",
        lambda d: _fmt_num(d.snapshot["kinematics"].get("mu1_min"), 3),
        direction="higher",
        numeric_extractor=lambda d: _finite_float(d.snapshot["kinematics"].get("mu1_min")),
    ),
    ComparisonRowSpec(
        "Kinematic Feasibility",
        "Min μ2",
        lambda d: _fmt_num(d.snapshot["kinematics"].get("mu2_min"), 3),
        direction="higher",
        numeric_extractor=lambda d: _finite_float(d.snapshot["kinematics"].get("mu2_min")),
    ),
    ComparisonRowSpec(
        "Kinematic Feasibility",
        "Min Wall Clearance (mm)",
        lambda d: _fmt_num(d.snapshot["kinematics"].get("min_box_clearance_mm"), 2),
        direction="higher",
        numeric_extractor=lambda d: _finite_float(d.snapshot["kinematics"].get("min_box_clearance_mm")),
        over_limit_checker=lambda d: _is_lt(_finite_float(d.snapshot["kinematics"].get("min_box_clearance_mm")), 0.0),
    ),
    ComparisonRowSpec(
        "Kinematic Feasibility",
        "±0.5 mm Tolerance (x/4)",
        _fmt_tolerance,
        direction="higher",
        numeric_extractor=lambda d: _finite_float(d.snapshot["kinematics"].get("tolerance_0p5_passed")),
    ),
    # Motor Capability & Headroom
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Motor Brand & Model",
        _fmt_motor_brand_model,
        direction="qualitative",
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Motor Type / kV / Gear Ratio",
        _fmt_motor_type_kv_gear,
        direction="qualitative",
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Motor Rated Peak / Cont. Torque (N·m)",
        lambda d: _fmt_pair(
            d.snapshot["motor"].get("rated_peak_torque_nm")
            if d.snapshot["motor"].get("rated_peak_torque_nm") is not None
            else d.snapshot["motor"].get("peak_torque_nm_limit"),
            d.snapshot["motor"].get("rated_continuous_torque_nm")
            if d.snapshot["motor"].get("rated_continuous_torque_nm") is not None
            else d.snapshot["motor"].get("cont_torque_nm_limit"),
            2,
        ),
        direction="higher",
        numeric_extractor=_motor_peak_or_cont_torque,
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Motor Max Rated Speed (RPM)",
        lambda d: _fmt_num(_motor_max_rpm(d), 1),
        direction="higher",
        numeric_extractor=_motor_max_rpm,
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Motor Mass — Single / Pair (g)",
        _fmt_motor_mass_pair,
        direction="lower",
        numeric_extractor=lambda d: _finite_float(d.snapshot["motor"].get("mass_g")),
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Motor Physical Size (mm)",
        _fmt_motor_size,
        direction="qualitative",
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Peak Torque Utilization (%)",
        lambda d: _fmt_num(d.snapshot["motor_performance"].get("peak_torque_utilization_pct"), 1, "%"),
        direction="lower",
        numeric_extractor=lambda d: _finite_float(d.snapshot["motor_performance"].get("peak_torque_utilization_pct")),
        over_limit_checker=lambda d: _is_gt(
            _finite_float(d.snapshot["motor_performance"].get("peak_torque_utilization_pct")),
            100.0,
        ),
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Torque Headroom (×)",
        lambda d: _fmt_num(d.snapshot["motor_performance"].get("torque_headroom_x"), 2, "×"),
        direction="higher",
        numeric_extractor=lambda d: _finite_float(d.snapshot["motor_performance"].get("torque_headroom_x")),
        over_limit_checker=lambda d: _is_lt(
            _finite_float(d.snapshot["motor_performance"].get("torque_headroom_x")),
            1.0,
        ),
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Peak Speed Utilization (%)",
        lambda d: _fmt_num(d.snapshot["motor_performance"].get("peak_speed_utilization_pct"), 1, "%"),
        direction="lower",
        numeric_extractor=lambda d: _finite_float(d.snapshot["motor_performance"].get("peak_speed_utilization_pct")),
        over_limit_checker=lambda d: _is_gt(
            _finite_float(d.snapshot["motor_performance"].get("peak_speed_utilization_pct")),
            100.0,
        ),
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Speed Headroom (RPM)",
        lambda d: _fmt_num(d.snapshot["motor_performance"].get("speed_headroom_rpm"), 1),
        direction="higher",
        numeric_extractor=lambda d: _finite_float(d.snapshot["motor_performance"].get("speed_headroom_rpm")),
        over_limit_checker=lambda d: _is_lt(
            _finite_float(d.snapshot["motor_performance"].get("speed_headroom_rpm")),
            0.0,
        ),
    ),
    ComparisonRowSpec(
        "Motor Capability & Headroom",
        "Motor Limit Verdict",
        _fmt_motor_limit_verdict,
        direction="verdict",
    ),
    # Motor Operating Point
    ComparisonRowSpec(
        "Motor Operating Point",
        "Speed Scale & Cycle Period (s)",
        _fmt_speed_period,
        direction="qualitative",
    ),
    ComparisonRowSpec(
        "Motor Operating Point",
        "Applied Load (N)",
        lambda d: _fmt_num(d.snapshot["motor_performance"].get("applied_load_n"), 1),
        direction="qualitative",
    ),
    ComparisonRowSpec(
        "Motor Operating Point",
        "Motor A Peak / RMS Torque (N·m)",
        lambda d: _fmt_pair(
            d.snapshot["motor_performance"].get("motor_a_peak_torque_nm"),
            d.snapshot["motor_performance"].get("motor_a_rms_torque_nm"),
            2,
        ),
        direction="lower",
        numeric_extractor=lambda d: _finite_float(d.snapshot["motor_performance"].get("motor_a_peak_torque_nm")),
    ),
    ComparisonRowSpec(
        "Motor Operating Point",
        "Motor B Peak / RMS Torque (N·m)",
        lambda d: _fmt_pair(
            d.snapshot["motor_performance"].get("motor_b_peak_torque_nm"),
            d.snapshot["motor_performance"].get("motor_b_rms_torque_nm"),
            2,
        ),
        direction="lower",
        numeric_extractor=lambda d: _finite_float(d.snapshot["motor_performance"].get("motor_b_peak_torque_nm")),
    ),
    ComparisonRowSpec(
        "Motor Operating Point",
        "Motor A Peak Speed (RPM)",
        lambda d: _fmt_num(d.snapshot["motor_performance"].get("motor_a_peak_rpm"), 1),
        direction="lower",
        numeric_extractor=lambda d: _finite_float(d.snapshot["motor_performance"].get("motor_a_peak_rpm")),
    ),
    ComparisonRowSpec(
        "Motor Operating Point",
        "Motor B Peak Speed (RPM)",
        lambda d: _fmt_num(d.snapshot["motor_performance"].get("motor_b_peak_rpm"), 1),
        direction="lower",
        numeric_extractor=lambda d: _finite_float(d.snapshot["motor_performance"].get("motor_b_peak_rpm")),
    ),
    # Structural & Manufacturability
    ComparisonRowSpec(
        "Structural & Manufacturability",
        "Material",
        lambda d: _optional_str(d.snapshot["structural"].get("material_name")) or "N/A",
        direction="qualitative",
    ),
    ComparisonRowSpec(
        "Structural & Manufacturability",
        "Link Thickness (mm)",
        lambda d: _fmt_num(d.snapshot["structural"].get("thickness_mm"), 1),
        direction="lower",
        numeric_extractor=lambda d: _finite_float(d.snapshot["structural"].get("thickness_mm")),
    ),
    ComparisonRowSpec(
        "Structural & Manufacturability",
        "Stance / Landing Load Capacity (N)",
        lambda d: _fmt_pair(
            d.snapshot["structural"].get("stance_load_capacity_n"),
            d.snapshot["structural"].get("landing_load_capacity_n"),
            1,
        ),
        direction="higher",
        numeric_extractor=lambda d: _finite_float(d.snapshot["structural"].get("stance_load_capacity_n")),
    ),
    ComparisonRowSpec(
        "Structural & Manufacturability",
        "Overall Safety Factor",
        lambda d: _fmt_num(d.snapshot["structural"].get("overall_safety_factor"), 2),
        direction="higher",
        numeric_extractor=lambda d: _finite_float(d.snapshot["structural"].get("overall_safety_factor")),
        over_limit_checker=lambda d: _is_lt(
            _finite_float(d.snapshot["structural"].get("overall_safety_factor")),
            1.0,
        ),
    ),
    ComparisonRowSpec(
        "Structural & Manufacturability",
        "Governing Failure Mode",
        lambda d: _optional_str(d.snapshot["structural"].get("governing_failure_mode")) or "N/A",
        direction="qualitative",
    ),
)

RowSpec = tuple[str, str, Callable[[ComparisonDesign], str]]
COMPARISON_ROWS: tuple[RowSpec, ...] = tuple(
    (spec.section, spec.metric, spec.formatter) for spec in COMPARISON_ROW_SPECS
)


def export_comparison_csv(designs: Sequence[ComparisonDesign], destination: str | Path) -> Path:
    """Export the side-by-side comparison table to CSV."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Category", "Metric", *[design.label for design in designs]])
        for spec in COMPARISON_ROW_SPECS:
            writer.writerow([spec.section, spec.metric, *[spec.formatter(design) for design in designs]])
    return target

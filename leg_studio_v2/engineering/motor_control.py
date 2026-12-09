"""Periodic multi-speed joint trajectories and strict CSV/JSON exports."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from leg_studio_v2.core.evaluator import evaluate_at_spacing
from leg_studio_v2.core.io_project import MotorSelection
from leg_studio_v2.core.kinematics import angle_diff, differential_matrices
from leg_studio_v2.core.types import EvalConfig, MechanismParams, TaskPath

CSV_COLUMNS = (
    "time_s",
    "q1_deg",
    "q2_deg",
    "q1_rad",
    "q2_rad",
    "dq1_rad_s",
    "dq2_rad_s",
    "rpm1",
    "rpm2",
    "dir1",
    "dir2",
    "tau1_Nm",
    "tau2_Nm",
)


@dataclass(frozen=True, slots=True)
class MotorRequirement:
    motor: str
    peak_torque_nm: float
    rms_torque_nm: float
    peak_speed_rad_s: float
    peak_speed_rpm: float
    within_selected_limits: bool | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MotorControlProfile:
    path_name: str
    speed_scale: float
    period_s: float
    sample_rate_hz: float
    time_s: np.ndarray
    q_rad: np.ndarray
    dq_rad_s: np.ndarray
    rpm: np.ndarray
    direction: np.ndarray
    torque_nm: np.ndarray
    requirements: tuple[MotorRequirement, MotorRequirement]
    foot_mm: np.ndarray


def generate_motor_profile(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    *,
    period_s: float = 1.0,
    sample_rate_hz: float = 100.0,
    speed_scale: float = 1.0,
    foot_load_n: float = 100.0,
    motor: MotorSelection | None = None,
) -> MotorControlProfile:
    """Interpolate a dense closed trajectory onto a periodic fixed-rate time grid."""
    if period_s <= 0.0 or sample_rate_hz <= 0.0 or speed_scale <= 0.0:
        raise ValueError("period, sample rate, and speed scale must be positive")
    dense = evaluate_at_spacing(params, path, config, config.sample_spacing_mm / config.verify_density_factor)
    if not dense.feasible:
        raise ValueError(f"cannot export an infeasible path: {dense.rejection_reasons}")
    targets = np.asarray(dense.p_target, dtype=float)
    q = np.asarray(dense.q, dtype=float)
    wrapped = np.asarray(dense.q_wrapped, dtype=float)
    closing = np.roll(targets, -1, axis=0) - targets
    lengths = np.linalg.norm(closing, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    q_end = q[-1] + angle_diff(wrapped[0], wrapped[-1])
    q_extended = np.vstack((q, q_end))
    points_extended = np.vstack((targets, targets[0]))

    count = max(4, int(round(period_s * sample_rate_hz)))
    time_s = np.arange(count, dtype=float) * (period_s / count)
    arc = time_s / period_s * total
    angles = np.column_stack([np.interp(arc, cumulative, q_extended[:, column]) for column in range(2)])
    feet = np.column_stack([np.interp(arc, cumulative, points_extended[:, column]) for column in range(2)])
    dt = period_s / count
    velocity = (np.roll(angles, -1, axis=0) - np.roll(angles, 1, axis=0)) / (2.0 * dt)
    rpm = velocity * 60.0 / (2.0 * np.pi)
    direction = np.where(velocity > 1e-9, "CCW", np.where(velocity < -1e-9, "CW", "HOLD"))

    matrix_a, matrix_b = differential_matrices(angles, params, feet)
    jacobian = 1e-3 * np.linalg.solve(matrix_a, matrix_b)
    ground_reaction = np.tile(np.array([0.0, float(foot_load_n)]), (count, 1))
    torque = -np.einsum("nji,nj->ni", jacobian, ground_reaction)
    requirements = tuple(
        _requirement(index, torque, velocity, motor) for index in range(2)
    )
    return MotorControlProfile(
        path.name,
        float(speed_scale),
        float(period_s),
        float(sample_rate_hz),
        time_s,
        angles,
        velocity,
        rpm,
        direction,
        torque,
        requirements,
        feet,
    )


def generate_multi_speed(
    params: MechanismParams,
    path: TaskPath,
    config: EvalConfig,
    *,
    speed_scales: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
    base_period_s: float = 1.0,
    custom_periods_s: Sequence[float] | None = None,
    sample_rate_hz: float = 100.0,
    foot_load_n: float = 100.0,
    motor: MotorSelection | None = None,
) -> list[MotorControlProfile]:
    """Evaluate speed multipliers or explicit custom cycle periods."""
    if custom_periods_s is not None:
        cases = [(base_period_s / float(period), float(period)) for period in custom_periods_s]
    else:
        cases = [(float(scale), base_period_s / float(scale)) for scale in speed_scales]
    if not cases:
        raise ValueError("at least one walking speed is required")
    return [
        generate_motor_profile(
            params,
            path,
            config,
            period_s=period,
            sample_rate_hz=sample_rate_hz,
            speed_scale=scale,
            foot_load_n=foot_load_n,
            motor=motor,
        )
        for scale, period in cases
    ]


def export_motor_control(
    profiles: Sequence[MotorControlProfile],
    directory: str | Path,
    motor: MotorSelection | None = None,
) -> dict[str, list[Path] | Path]:
    """Write one CSV and JSON profile per speed plus a comparison summary."""
    if not profiles:
        raise ValueError("at least one motor profile is required")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    csv_paths: list[Path] = []
    json_paths: list[Path] = []
    summary: list[dict[str, object]] = []
    for profile in profiles:
        label = f"{profile.speed_scale:g}x"
        csv_path = target / f"motor_control_{label}.csv"
        json_path = target / f"motor_control_{label}.json"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_COLUMNS)
            for index in range(len(profile.time_s)):
                writer.writerow(
                    (
                        profile.time_s[index],
                        math.degrees(profile.q_rad[index, 0]),
                        math.degrees(profile.q_rad[index, 1]),
                        profile.q_rad[index, 0],
                        profile.q_rad[index, 1],
                        profile.dq_rad_s[index, 0],
                        profile.dq_rad_s[index, 1],
                        profile.rpm[index, 0],
                        profile.rpm[index, 1],
                        profile.direction[index, 0],
                        profile.direction[index, 1],
                        profile.torque_nm[index, 0],
                        profile.torque_nm[index, 1],
                    )
                )
        records = [
            {name: _csv_value(profile, name, index) for name in CSV_COLUMNS}
            for index in range(len(profile.time_s))
        ]
        payload = {
            "schema": "five-bar-leg-studio/motor-control/2.0",
            "path_name": profile.path_name,
            "speed_scale": profile.speed_scale,
            "period_s": profile.period_s,
            "sample_rate_hz": profile.sample_rate_hz,
            "motor_selected": motor is not None and motor.motor_id is not None,
            "motor": None if motor is None else motor.name,
            "required": [_requirement_dict(item) for item in profile.requirements],
            "columns": list(CSV_COLUMNS),
            "samples": records,
        }
        with json_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        csv_paths.append(csv_path)
        json_paths.append(json_path)
        summary.append(
            {
                "speed_scale": profile.speed_scale,
                "period_s": profile.period_s,
                "required": [_requirement_dict(item) for item in profile.requirements],
            }
        )
    summary_path = target / "multi_speed_summary.json"
    with summary_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump({"profiles": summary}, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return {"csv": csv_paths, "json": json_paths, "summary": summary_path}


def _requirement(
    index: int,
    torque: np.ndarray,
    velocity: np.ndarray,
    motor: MotorSelection | None,
) -> MotorRequirement:
    peak_torque = float(np.max(np.abs(torque[:, index])))
    rms = float(np.sqrt(np.mean(torque[:, index] ** 2)))
    peak_speed = float(np.max(np.abs(velocity[:, index])))
    peak_rpm = peak_speed * 60.0 / (2.0 * np.pi)
    within: bool | None = None
    if motor is not None and motor.peak_torque_nm is not None and motor.max_speed_rpm is not None:
        within = peak_torque <= motor.peak_torque_nm and peak_rpm <= motor.max_speed_rpm
    return MotorRequirement(f"Motor {'A' if index == 0 else 'B'}", peak_torque, rms, peak_speed, peak_rpm, within)


def _requirement_dict(requirement: MotorRequirement) -> dict[str, object]:
    return {
        "motor": requirement.motor,
        "peak_torque_nm": requirement.peak_torque_nm,
        "rms_torque_nm": requirement.rms_torque_nm,
        "peak_speed_rad_s": requirement.peak_speed_rad_s,
        "peak_speed_rpm": requirement.peak_speed_rpm,
        "within_selected_limits": requirement.within_selected_limits,
    }


def _csv_value(profile: MotorControlProfile, name: str, index: int) -> float | str:
    if name == "time_s":
        return float(profile.time_s[index])
    if name.startswith("q") and name.endswith("_deg"):
        column = 0 if name == "q1_deg" else 1
        return float(math.degrees(profile.q_rad[index, column]))
    if name.startswith("q") and name.endswith("_rad"):
        column = 0 if name == "q1_rad" else 1
        return float(profile.q_rad[index, column])
    if name.startswith("dq"):
        column = 0 if name == "dq1_rad_s" else 1
        return float(profile.dq_rad_s[index, column])
    if name.startswith("rpm"):
        column = 0 if name == "rpm1" else 1
        return float(profile.rpm[index, column])
    if name.startswith("dir"):
        column = 0 if name == "dir1" else 1
        return str(profile.direction[index, column])
    column = 0 if name == "tau1_Nm" else 1
    return float(profile.torque_nm[index, column])

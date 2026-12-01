"""Generate reproducible presentation evidence from the shipping five_bar build.

Run from the repository root:
    python results/code/generate_presentation_results.py

The script writes only below results/. It also runs the complete test suite in a
subprocess with QT_QPA_PLATFORM=offscreen and saves the unedited combined output.
"""

from __future__ import annotations

import os
import sys

# Prevent __pycache__ artifacts before importing the shipping package.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"

import ast
import csv
import json
import math
import re
import subprocess
import time
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from five_bar.evaluator import evaluate_design, verify_design
from five_bar.extended import (
    EXTENDED_VIOLATION_KEYS,
    ExtendedLinkParams,
    ExtendedOptimizationResult,
    ToleranceReport,
    check_tolerance_robustness,
    evaluate_extended_design,
    optimize_extended_design,
)
from five_bar.gait_presets import generate_preset_trajectory
from five_bar.io import export_csv, export_json, sample_progress
from five_bar.kinematics import TOL, angle_diff
from five_bar.optimizer import optimize_design
from five_bar.packaging import MotorMount, PackagingBox, local_to_world
from five_bar.types import VIOLATION_KEYS, EvalConfig, MechanismParams, TaskPath

RESULTS = REPO / "results"
FIGURES = RESULTS / "figures"
CODE = RESULTS / "code"
for folder in (RESULTS, FIGURES, CODE):
    folder.mkdir(parents=True, exist_ok=True)

DPI = 300
TASK1_MAX_ITERATIONS = 100
TASK1_POPULATION = 15
TASK1_TOLERANCE = 1e-6
TASK2_SEEDS = (0, 1)
TASK2_MAX_ITERATIONS = 30
TASK2_POPULATION = 12
TASK2_TOLERANCE = 1e-6
SEED_SENSITIVITY = (0, 1, 2, 3, 4)


def json_safe(value: Any) -> Any:
    """Convert NumPy/dataclass-like values to strict JSON values."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def fmt(value: Any, digits: int = 6) -> str:
    """Format measured values without replacing missing values by zero."""
    if value is None:
        return "N/A"
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "N/A"
    return f"{number:.{digits}f}"


def bool_text(value: Any) -> str:
    if value is None:
        return "N/A"
    return "True" if bool(value) else "False"


def params_from_core(x: Iterable[float]) -> MechanismParams:
    values = np.asarray(list(x), dtype=np.float64).reshape(3)
    return MechanismParams(d=float(values[0]), a=float(values[1]), b=float(values[2]))


def extended_from_core(params: MechanismParams) -> ExtendedLinkParams:
    return ExtendedLinkParams.from_symmetric(params.d, params.a, params.b)


def core_report_summary(report: Any, config: EvalConfig) -> dict[str, Any]:
    locations = core_violation_locations(report, config)
    return {
        "feasible": bool(report.feasible),
        "length_mm": float(report.length),
        "objective": float(report.objective),
        "penalty": float(report.penalty),
        "rejection_reasons": list(report.rejection_reasons),
        "violations": {key: float(report.violations[key]) for key in VIOLATION_KEYS},
        "violation_details": locations,
        "positive_violation_type_count": int(
            sum(float(report.violations[key]) > 0.0 for key in VIOLATION_KEYS)
        ),
        "obs_mu1_min": float(report.obs_mu1_min),
        "obs_mu2_min": float(report.obs_mu2_min),
        "n_samples": int(report.n_samples),
        "n_valid": int(report.n_valid),
        "mode_mismatch_samples": int(report.mode_mismatch_samples),
        "max_fk_residual_mm": float(report.max_fk_residual),
        "max_loop_residual_mm": float(report.max_loop_residual),
        "max_step_deg": float(report.max_step_deg),
        "boundary_step_deg": (
            None if report.boundary_step_deg is None else float(report.boundary_step_deg)
        ),
    }


def extended_report_summary(dual: Any) -> dict[str, Any]:
    primary = dual.report_a
    return {
        "feasible": bool(dual.feasible),
        "length_mm": float(dual.length),
        "objective": float(dual.objective),
        "penalty": float(dual.penalty),
        "rejection_reasons": list(dual.rejection_reasons),
        "violations": {
            key: float(dual.violations.get(key, 0.0)) for key in EXTENDED_VIOLATION_KEYS
        },
        "positive_violation_type_count": int(
            sum(float(dual.violations.get(key, 0.0)) > 0.0 for key in EXTENDED_VIOLATION_KEYS)
        ),
        "obs_mu1_min": float(dual.obs_mu1_min),
        "obs_mu2_min": float(dual.obs_mu2_min),
        "worst_margin": float(dual.worst_margin),
        "n_samples": int(primary.n_samples),
        "n_valid": int(primary.n_valid),
        "max_fk_residual_mm": float(primary.max_fk_residual),
        "max_loop_residual_mm": float(primary.max_loop_residual),
        "max_step_deg": float(primary.max_step_deg),
        "boundary_step_deg": (
            None if primary.boundary_step_deg is None else float(primary.boundary_step_deg)
        ),
        "envelope_violation_mm": float(primary.envelope_violation),
        "ground_violation_mm": float(primary.ground_violation),
        "ground_guard_enabled": bool(primary.ground_guard_enabled),
        "ground_clearance_mm": float(primary.ground_clearance_mm),
    }


def core_pose(params: MechanismParams, report: Any, index: int) -> dict[str, Any]:
    q = np.asarray(report.q, dtype=np.float64)[index]
    p = np.asarray(report.p, dtype=np.float64)[index]
    target = np.asarray(report.p_target, dtype=np.float64)[index]
    e = params.base_left + params.a * np.array([math.cos(q[0]), math.sin(q[0])])
    f = params.base_right + params.a * np.array([math.cos(q[1]), math.sin(q[1])])
    u1 = (p - e) / params.b
    u2 = (p - f) / params.b
    phi1 = math.atan2(u1[1], u1[0])
    phi2 = math.atan2(u2[1], u2[0])
    sin_left = abs(math.sin(phi1 - q[0]))
    sin_right = abs(math.sin(phi2 - q[1]))
    det_a = float(u1[0] * u2[1] - u1[1] * u2[0])
    progress = sample_progress(report)
    return {
        "index": int(index),
        "progress": float(progress[index]),
        "target_mm": target.tolist(),
        "foot_mm": p.tolist(),
        "q_deg": np.degrees(q).tolist(),
        "knee_e_mm": e.tolist(),
        "knee_f_mm": f.tolist(),
        "mu1": float(report.mu1[index]),
        "mu2": float(report.mu2[index]),
        "left_chain_sine": float(sin_left),
        "right_chain_sine": float(sin_right),
        "mu1_limiting_chain": "left A-E-P" if sin_left <= sin_right else "right B-F-P",
        "mu1_collinearity_deviation_deg": float(
            math.degrees(math.asin(min(1.0, max(0.0, min(sin_left, sin_right)))))
        ),
        "distal_line_angle_deviation_deg": float(
            math.degrees(math.asin(min(1.0, max(0.0, abs(det_a)))))
        ),
        "det_A": det_a,
    }


def min_locations(params: MechanismParams, report: Any) -> dict[str, Any]:
    valid = np.asarray(report.valid, dtype=bool)
    output: dict[str, Any] = {}
    for name in ("mu1", "mu2"):
        values = np.asarray(getattr(report, name), dtype=np.float64)
        indices = np.flatnonzero(valid & np.isfinite(values))
        if indices.size:
            index = int(indices[np.argmin(values[indices])])
            output[name] = core_pose(params, report, index)
        else:
            output[name] = None
    first = output["mu1"]
    second = output["mu2"]
    output["same_sample"] = (
        None if first is None or second is None else first["index"] == second["index"]
    )
    return output


def _locations(indices: Iterable[int], report: Any) -> list[dict[str, Any]]:
    progress = sample_progress(report)
    targets = np.asarray(report.p_target, dtype=np.float64)
    return [
        {
            "index": int(index),
            "progress": float(progress[index]),
            "target_mm": targets[index].tolist(),
        }
        for index in indices
    ]


def core_violation_locations(report: Any, config: EvalConfig) -> dict[str, Any]:
    """Recover measured per-type counts and locations from report arrays."""
    valid = np.asarray(report.valid, dtype=bool)
    mu1 = np.asarray(report.mu1, dtype=np.float64)
    mu2 = np.asarray(report.mu2, dtype=np.float64)
    q = np.asarray(report.q_wrapped, dtype=np.float64)
    p = np.asarray(report.p, dtype=np.float64)
    target = np.asarray(report.p_target, dtype=np.float64)
    # Mechanism dimensions are not stored in PathEvalReport. Reach and loop
    # locations are therefore derived only where dimensions are unnecessary;
    # the caller separately retains full design geometry for pose inspection.
    result: dict[str, Any] = {}
    for key in VIOLATION_KEYS:
        result[key] = {
            "aggregate_value": float(report.violations[key]),
            "sample_or_entry_count": 0,
            "locations": [],
            "location_basis": "N/A",
        }

    margin = valid & ((mu1 < config.mu1_min) | (mu2 < config.mu2_min) | ~np.isfinite(mu1) | ~np.isfinite(mu2))
    margin_indices = np.flatnonzero(margin)
    result["margin"].update(
        sample_or_entry_count=int(margin_indices.size),
        locations=_locations(margin_indices, report),
        location_basis="valid samples below either margin threshold or with undefined margin",
    )

    invalid = np.flatnonzero(~valid)
    for key in ("mode", "degenerate"):
        result[key].update(
            sample_or_entry_count=int(round(float(report.violations[key]))),
            locations=_locations(invalid, report) if float(report.violations[key]) > 0.0 else [],
            location_basis="invalid samples; aggregate type comes from report.violations",
        )

    reach_value = float(report.violations["reach"])
    result["reach"].update(
        sample_or_entry_count=None,
        locations=_locations(invalid, report) if reach_value > 0.0 else [],
        location_basis="invalid samples are candidate reach locations; per-chain reach count is not stored",
    )

    if config.joint_limits_rad is not None:
        low, high = config.joint_limits_rad
        outside = valid & np.any((q < low) | (q > high), axis=1)
        indices = np.flatnonzero(outside)
        result["limits"].update(
            sample_or_entry_count=int(np.count_nonzero((q[valid] < low) | (q[valid] > high))),
            locations=_locations(indices, report),
            location_basis="valid samples with q1 or q2 outside wrapped joint limits",
        )

    fk = np.linalg.norm(p - target, axis=1)
    residual_indices = np.flatnonzero(valid & (fk > config.fk_residual_tol_mm))
    result["residual"].update(
        sample_or_entry_count=int(residual_indices.size),
        locations=_locations(residual_indices, report),
        location_basis="valid samples whose FK residual exceeds tolerance; loop-residual count not stored",
    )

    steps = np.full(max(report.n_samples - 1, 0), np.nan)
    pair = valid[:-1] & valid[1:]
    if np.any(pair):
        indices = np.flatnonzero(pair)
        difference = angle_diff(q[indices + 1], q[indices])
        steps[indices] = np.max(np.abs(difference), axis=1)
    continuity_indices = np.flatnonzero(np.isfinite(steps) & (steps > config.max_step_rad))
    result["continuity"].update(
        sample_or_entry_count=int(continuity_indices.size),
        locations=_locations(continuity_indices, report),
        location_basis="left sample of each adjacent pair exceeding max_step; closed boundary counted separately in report",
    )
    return result


def tolerance_summary(tolerance: ToleranceReport) -> dict[str, Any]:
    return {
        "tol_mm": float(tolerance.tol_mm),
        "tol_pass_count": int(tolerance.tol_pass_count),
        "tol_total_count": int(tolerance.tol_total_count),
        "tol_pass_ratio": float(tolerance.tol_pass_ratio),
        "tol_worst_margin": float(tolerance.tol_worst_margin),
        "is_robust": bool(tolerance.is_robust),
        "corners": [list(corner) for corner in tolerance.corners],
        "failing_corners": [list(corner) for corner in tolerance.failing_corners],
        "corner_model": (
            "4 coupled symmetric corners" if tolerance.tol_total_count == 4
            else "16 independent asymmetric corners" if tolerance.tol_total_count == 16
            else "Observed nonstandard corner count"
        ),
    }


def export_extended_result(
    result: ExtendedOptimizationResult,
    path: Path,
    box: PackagingBox,
    mount: MotorMount,
) -> dict[str, Any]:
    """Use shipping export_json, then attach the actual extended search metadata."""
    common = result.verified_report
    export_json(
        common.report_a,
        path,
        box=box,
        mount=mount,
        extended_report=common,
        tolerance_report=result.tolerance,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["report_objective"] = payload.get("objective")
    payload["objective"] = float(result.objective)
    payload["length_mm"] = float(common.length)
    payload["feasible"] = bool(common.feasible)
    payload["found_feasible"] = bool(result.found_feasible)
    payload["verified_feasible"] = bool(result.verified_feasible)
    payload["success"] = bool(result.success)
    payload["runtime_s"] = float(result.runtime_s)
    payload["n_evaluations"] = int(result.n_evaluations)
    payload["seeds"] = [int(value) for value in result.seeds]
    payload["optimization"] = {
        "objective_mode": result.objective_mode,
        "objective": float(result.objective),
        "success": bool(result.success),
        "found_feasible": bool(result.found_feasible),
        "verified_feasible": bool(result.verified_feasible),
        "runtime_s": float(result.runtime_s),
        "n_evaluations": int(result.n_evaluations),
        "seed_best_x": result.seed_best_x.tolist(),
        "seed_best_objective": result.seed_best_objective.tolist(),
        "seed_feasible": result.seed_feasible.tolist(),
        "search_density_report": extended_report_summary(result.report),
        "common_density_report": extended_report_summary(common),
    }
    write_json(path, payload)
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    expected = [float(value) for value in result.x]
    actual = [
        float(reloaded["extended"]["design"]["d_mm"]),
        float(reloaded["extended"]["design"]["a_l_mm"]),
        float(reloaded["extended"]["design"]["b_l_mm"]),
        float(reloaded["extended"]["design"]["a_r_mm"]),
        float(reloaded["extended"]["design"]["b_r_mm"]),
    ]
    if actual != expected:
        raise RuntimeError(f"reloaded extended design mismatch for {path}: {actual} != {expected}")
    return reloaded


def draw_core_pose(axes: Any, params: MechanismParams, report: Any, index: int, path: TaskPath) -> None:
    points = np.asarray(path.points, dtype=np.float64)
    if path.closed:
        points = np.vstack([points, points[:1]])
    axes.plot(points[:, 0], points[:, 1], color="0.55", linewidth=1.5, label="Closed 12 mm square path")
    q = np.asarray(report.q, dtype=np.float64)[index]
    foot = np.asarray(report.p, dtype=np.float64)[index]
    target = np.asarray(report.p_target, dtype=np.float64)[index]
    e = params.base_left + params.a * np.array([math.cos(q[0]), math.sin(q[0])])
    f = params.base_right + params.a * np.array([math.cos(q[1]), math.sin(q[1])])
    a = params.base_left
    b = params.base_right
    axes.plot([a[0], b[0]], [a[1], b[1]], color="0.25", linewidth=3, label="Ground d")
    axes.plot([a[0], e[0], foot[0]], [a[1], e[1], foot[1]], color="tab:blue", linewidth=2, label="Left chain")
    axes.plot([b[0], f[0], foot[0]], [b[1], f[1], foot[1]], color="tab:orange", linewidth=2, label="Right chain")
    axes.scatter([a[0], b[0]], [a[1], b[1]], marker="s", s=45, color="0.25", label="Motors")
    axes.scatter([e[0], f[0]], [e[1], f[1]], s=30, color=["tab:blue", "tab:orange"])
    axes.scatter([foot[0]], [foot[1]], marker="D", s=45, color="black", label="Tracked foot")
    axes.scatter([target[0]], [target[1]], marker="x", s=55, color="tab:red", label="Target at marked sample")
    axes.set_aspect("equal", adjustable="datalim")
    axes.set_xlabel("x [mm]")
    axes.set_ylabel("y [mm]")
    axes.grid(True, alpha=0.25)


def save_task1_mechanism(
    params: MechanismParams,
    report: Any,
    path: TaskPath,
    locations: dict[str, Any],
) -> None:
    keys = [key for key in ("mu1", "mu2") if locations[key] is not None]
    if not keys:
        raise RuntimeError("Task 1 has no valid minimum-margin pose to draw")
    figure = Figure(figsize=(7.0 * len(keys), 6.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    for panel, key in enumerate(keys, start=1):
        axes = figure.add_subplot(1, len(keys), panel)
        location = locations[key]
        draw_core_pose(axes, params, report, int(location["index"]), path)
        axes.set_title(
            f"Optimized design at min {key}: sample {location['index']}, "
            f"progress {location['progress']:.6f}\n"
            f"d={params.d:.4f}, a={params.a:.4f}, b={params.b:.4f} mm; {key}={location[key]:.8f}"
        )
        axes.legend(loc="best", fontsize=8)
    figure.suptitle("Task 1 — optimized five-bar linkage and closed target path")
    figure.savefig(FIGURES / "task1_mechanism.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    figure.clear()


def save_task1_margins(report: Any, config: EvalConfig, locations: dict[str, Any]) -> None:
    progress = sample_progress(report)
    figure = Figure(figsize=(10, 7), constrained_layout=True)
    FigureCanvasAgg(figure)
    for panel, (name, threshold) in enumerate((("mu1", config.mu1_min), ("mu2", config.mu2_min)), start=1):
        axes = figure.add_subplot(2, 1, panel)
        values = np.asarray(getattr(report, name), dtype=np.float64)
        axes.plot(progress, values, color="tab:blue", linewidth=1.5, label=name)
        axes.axhline(threshold, color="tab:red", linestyle="--", linewidth=1.2, label=f"{name} threshold = {threshold:.3f}")
        location = locations[name]
        if location is not None:
            index = int(location["index"])
            axes.scatter([progress[index]], [values[index]], color="black", zorder=5, label=f"min {name}")
            axes.axvline(progress[index], color="black", linestyle=":", linewidth=1.0)
            axes.annotate(
                f"i={index}, progress={progress[index]:.6f}\nmin={values[index]:.9f}",
                xy=(progress[index], values[index]),
                xytext=(12, 25),
                textcoords="offset points",
                arrowprops={"arrowstyle": "->", "color": "black"},
                fontsize=9,
            )
        axes.set_ylabel(name)
        axes.set_ylim(-0.05, 1.05)
        axes.grid(True, alpha=0.3)
        axes.legend(loc="best")
    figure.axes[-1].set_xlabel("Normalized cumulative path progress")
    figure.suptitle("Task 1 — singularity margins at common 1.0 mm reporting spacing")
    figure.savefig(FIGURES / "task1_margins.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    figure.clear()


def extended_world_pose(result_params: ExtendedLinkParams, primary: Any, mount: MotorMount, index: int) -> dict[str, np.ndarray]:
    q = np.asarray(primary.q, dtype=np.float64)[index]
    e = result_params.base_left + result_params.a_l * np.array([math.cos(q[0]), math.sin(q[0])])
    f = result_params.base_right + result_params.a_r * np.array([math.cos(q[1]), math.sin(q[1])])
    local = np.vstack(
        [
            result_params.base_left,
            result_params.base_right,
            e,
            f,
            np.asarray(primary.p, dtype=np.float64)[index],
            np.asarray(primary.toe, dtype=np.float64)[index],
        ]
    )
    world = local_to_world(local, mount)
    return {"A": world[0], "B": world[1], "E": world[2], "F": world[3], "P": world[4], "T": world[5]}


def save_task2_packaging(
    rows: list[dict[str, Any]],
    path: TaskPath,
    box: PackagingBox,
    mount: MotorMount,
) -> None:
    figure = Figure(figsize=(14, 12), constrained_layout=True)
    FigureCanvasAgg(figure)
    valid_sets = [np.asarray(row["common"].report_a.valid, dtype=bool) for row in rows]
    common_valid = np.logical_and.reduce(valid_sets)
    indices = np.flatnonzero(common_valid)
    pose_index = int(indices[0]) if indices.size else None
    points = np.asarray(path.points, dtype=np.float64)
    if path.closed:
        points = np.vstack([points, points[:1]])
    for panel, row in enumerate(rows, start=1):
        axes = figure.add_subplot(2, 2, panel)
        axes.add_patch(Rectangle((0, 0), box.width_mm, box.height_mm, fill=False, edgecolor="black", linewidth=2))
        axes.add_patch(
            Rectangle(
                (box.x_min, box.y_min),
                box.x_max - box.x_min,
                box.y_max - box.y_min,
                fill=False,
                edgecolor="tab:red",
                linestyle="--",
                linewidth=1.4,
            )
        )
        axes.plot(points[:, 0], points[:, 1], color="0.55", linewidth=1.3, label="Walking path")
        axes.scatter([mount.a[0], mount.b[0]], [mount.a[1], mount.b[1]], marker="s", s=50, color="black", label="Fixed motors")
        if pose_index is not None:
            primary = row["common"].report_a
            pose = extended_world_pose(row["params"], primary, mount, pose_index)
            axes.plot([pose["A"][0], pose["B"][0]], [pose["A"][1], pose["B"][1]], color="0.25", linewidth=3)
            axes.plot([pose["A"][0], pose["E"][0], pose["P"][0]], [pose["A"][1], pose["E"][1], pose["P"][1]], color="tab:blue", linewidth=2, label="Left chain")
            axes.plot([pose["B"][0], pose["F"][0], pose["P"][0]], [pose["B"][1], pose["F"][1], pose["P"][1]], color="tab:orange", linewidth=2, label="Right chain")
            axes.scatter([pose["P"][0]], [pose["P"][1]], marker="D", s=35, color="black")
        else:
            axes.text(0.5, 0.5, "No common valid sample", transform=axes.transAxes, ha="center")
        axes.set_xlim(-10, box.width_mm + 10)
        axes.set_ylim(-10, box.height_mm + 10)
        axes.set_aspect("equal", adjustable="box")
        axes.set_xlabel("Box x [mm]")
        axes.set_ylabel("Box y [mm]")
        axes.grid(True, alpha=0.2)
        axes.set_title(f"{row['label']}\nL={row['params'].total_length:.6f} mm; nominal feasible={row['common'].feasible}")
        axes.legend(loc="lower right", fontsize=8)
    figure.suptitle(
        "Task 2 — packaging comparison at common 1.0 mm reporting spacing\n"
        + (f"All poses use common valid sample index {pose_index}" if pose_index is not None else "No common pose available")
    )
    figure.savefig(FIGURES / "task2_packaging_comparison.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    figure.clear()


def run_pytest() -> dict[str, Any]:
    output_path = RESULTS / "pytest_output.txt"
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"
    command = [sys.executable, "-m", "pytest", "tests/", "-v"]
    start = time.perf_counter()
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        completed = subprocess.run(
            command,
            cwd=REPO,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    elapsed = time.perf_counter() - start
    text = output_path.read_text(encoding="utf-8", errors="replace")
    collected_match = re.search(r"collected\s+(\d+)\s+items?", text)
    collected = int(collected_match.group(1)) if collected_match else None
    counts = {}
    for name in ("passed", "failed", "skipped", "xfailed", "xpassed", "error"):
        match = re.search(rf"(\d+)\s+{name}\b", text)
        counts[name] = int(match.group(1)) if match else None
    # A passing final summary normally prints only passed and duration. Zero
    # failed/skipped is then a direct consequence of the observed return code
    # and full pass count, not a placeholder.
    if completed.returncode == 0 and collected is not None and counts["passed"] == collected:
        for name in ("failed", "skipped", "error"):
            if counts[name] is None:
                counts[name] = 0
    outcome_counts = {name: 0 for name in ("PASSED", "FAILED", "SKIPPED", "XFAIL", "XPASS", "ERROR")}
    node_lines_seen = 0
    for line in text.splitlines():
        match = re.search(r"\b(PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)\b", line)
        if match and line.startswith("tests/"):
            node_lines_seen += 1
            outcome_counts[match.group(1)] += 1
    outcome_evidence: Any = (
        outcome_counts
        if node_lines_seen
        else "Not recorded: the effective quiet pytest configuration emitted no per-test node outcome lines"
    )
    return {
        "command_display": "QT_QPA_PLATFORM=offscreen python -m pytest tests/ -v",
        "actual_executable": sys.executable,
        "returncode": int(completed.returncode),
        "wall_time_s": float(elapsed),
        "raw_output": "results/pytest_output.txt",
        "collected_tests": collected,
        "test_file_count": len(list((REPO / "tests").rglob("test_*.py"))),
        "summary_counts": counts,
        "verbose_node_outcome_counts": outcome_evidence,
        "raw_output_tail": text.splitlines()[-12:],
    }


def function_names(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def audit_repository(pytest_data: dict[str, Any]) -> dict[str, Any]:
    kinematics_names = function_names(REPO / "tests" / "test_kinematics.py")
    circle_names = [name for name in kinematics_names if name.startswith("test_circle_intersections_")]
    evaluator_names = function_names(REPO / "tests" / "test_evaluator.py")
    penalty_names = [
        name for name in (
            "test_penalty_exceeds_l_max",
            "test_penalty_dominates_every_feasible_length",
        ) if name in evaluator_names
    ]
    ci_candidates = [
        ".github/workflows",
        ".gitlab-ci.yml",
        "azure-pipelines.yml",
        "Jenkinsfile",
        ".circleci/config.yml",
        ".travis.yml",
        "bitbucket-pipelines.yml",
    ]
    existing_ci = [candidate for candidate in ci_candidates if (REPO / candidate).exists()]
    return {
        "test_files": sorted(path.name for path in (REPO / "tests").rglob("test_*.py")),
        "circle_solver_test_names": circle_names,
        "circle_solver_test_count": len(circle_names),
        "penalty_ordering_test_names": penalty_names,
        "ci_candidates_checked": ci_candidates,
        "existing_ci_configs": existing_ci,
        "ci_gates_every_change_supported": bool(existing_ci),
        "claim_426_tests_matches": (
            None if pytest_data["collected_tests"] is None else pytest_data["collected_tests"] == 426
        ),
        "claim_20_files_matches": pytest_data["test_file_count"] == 20,
    }


def markdown_violations(summary: dict[str, Any], extended: bool = False) -> str:
    keys = EXTENDED_VIOLATION_KEYS if extended else VIOLATION_KEYS
    parts = [f"{key}={fmt(summary['violations'][key], 9)}" for key in keys]
    return "; ".join(parts)


def task_header(number: str, title: str, goal: str, setup: list[str], gui_steps: list[str], code_steps: list[str]) -> list[str]:
    lines = [f"## {number} — {title}", "", "### 1. Goal", "", goal, "", "### 2. Setup", ""]
    lines.extend(f"- {item}" for item in setup)
    lines.extend(["", "### 3. Execution Steps", "", "**Desktop GUI route first**", ""])
    lines.extend(f"{index}. {item}" for index, item in enumerate(gui_steps, start=1))
    lines.extend(["", "**Headless code route / fallback used for the saved evidence**", ""])
    lines.extend(f"{index}. {item}" for index, item in enumerate(code_steps, start=1))
    lines.append("")
    return lines


def build_report(metrics: dict[str, Any]) -> str:
    config = metrics["config"]
    task1 = metrics["task1"]
    task2 = metrics["task2"]
    task3a = metrics["task3a"]
    task3b = metrics["task3b"]
    task3c = metrics["task3c"]
    test = metrics["task4"]
    audit = metrics["repository_audit"]
    lines: list[str] = [
        "# Task-Based Kinematic Analysis and Dimensional Optimization of a Planar Five-Bar Mechanism",
        "",
        "## Reproducible Presentation Results",
        "",
        f"Generated by `results/code/generate_presentation_results.py` at `{metrics['generated_at']}`. "
        "Every numerical result below was read from the shipping code execution recorded in "
        "`results/observed_metrics.json`, the exported JSON/CSV files, or `results/pytest_output.txt`. "
        "Missing values are reported as `N/A`; no failed or unrecorded value is replaced by zero.",
        "",
        f"Core reporting controls: search spacing **{fmt(config['sample_spacing_mm'], 3)} mm**, "
        f"verification multiplier **{fmt(config['verify_density_factor'], 3)}×**, dense spacing "
        f"**{fmt(config['dense_spacing_mm'], 3)} mm**, thresholds **mu1 ≥ {fmt(config['mu1_min'], 3)}** and "
        f"**mu2 ≥ {fmt(config['mu2_min'], 3)}**, working mode **{config['mode']}**, no joint limits.",
        "",
        "> **GUI routing audit:** `MainWindow.build_optimize_worker` passes `extended=True`, and "
        "`MainWindow.optimize()` calls it with `all_three_goals=True`.",
        "> The desktop **Optimize** button therefore routes through `extended.optimize_extended_design` "
        "for size, balanced, and robust goals.",
        "> Task 1 instead calls `optimizer.optimize_design` directly to exercise the requested symmetric "
        "`[d, a, b]` core pipeline.",
        "",
    ]

    # Task 1
    lines += task_header(
        "Task 1",
        "Basic End-to-End Test: Starting Design vs. Optimized Design",
        "Run the actual symmetric core optimizer on the built-in closed 12 mm square cycle and compare the baseline and selected design under identical dense reporting conditions.",
        [
            f"Path: `io.sample_paths()[0]`, name `{task1['path_name']}`, four authored vertices, closed square with 12 mm edges.",
            f"Baseline `(d,a,b) = ({fmt(task1['baseline']['design']['d'], 6)}, {fmt(task1['baseline']['design']['a'], 6)}, {fmt(task1['baseline']['design']['b'], 6)}) mm`.",
            f"Bounds: d={config['d_bounds']} mm, a={config['a_bounds']} mm, b={config['b_bounds']} mm; thresholds and all other `EvalConfig` values are defaults.",
            f"Core search: seed={task1['search_settings']['seeds']}, max_iterations={task1['search_settings']['max_iterations']}, population_size={task1['search_settings']['population_size']}, tolerance={task1['search_settings']['tolerance']}, `polish=False` in shipping optimizer.",
            f"Both comparison rows are re-evaluated at {fmt(config['dense_spacing_mm'], 3)} mm on the same path and thresholds. The optimizer's exported `report` remains its {fmt(config['sample_spacing_mm'], 3)} mm search report.",
        ],
        [
            "Open the desktop application and select the built-in `square-12mm` path with `Closed path` enabled.",
            "Keep the default baseline and design/bounds/threshold controls. Note that clicking **Optimize** starts the extended three-goal engine in this build; it is not a substitute for the requested direct core run.",
            "Use the GUI plots for visual inspection if desired. Use the headless route below for the actual symmetric core result and common-density baseline comparison.",
        ],
        [
            "Construct `EvalConfig()` and `MechanismParams(d=120,a=90,b=60)`; pass the baseline to `optimizer.optimize_design` so its exported improvement has a defined reference.",
            "Evaluate the baseline with `verify_design(..., density_factor=5)` and read the optimized design's `verified_report`, giving both a 1.0 mm spacing.",
            "Export with `io.export_json` and `io.export_csv`, reload the JSON using `json.load`, and compare the reloaded design vector and `(d,a,b)` values exactly with the in-memory result.",
            "Extract min-margin sample indices and poses from the common dense optimized report; draw both figures at 300 DPI.",
        ],
    )
    lines += ["### 4. Evidence Saved", ""]
    lines += [
        "| Design | d [mm] | a [mm] | b [mm] | L = 2a + 2b [mm] | min mu1 | min mu2 | Nominal feasible at 1.0 mm | success | found_feasible | verified_feasible |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|",
    ]
    for row in task1["comparison_rows"]:
        lines.append(
            f"| {row['label']} | {fmt(row['d'], 6)} | {fmt(row['a'], 6)} | {fmt(row['b'], 6)} | "
            f"{fmt(row['L'], 6)} | {fmt(row['min_mu1'], 9)} | {fmt(row['min_mu2'], 9)} | "
            f"{bool_text(row['common_feasible'])} | {row['success']} | {row['found_feasible']} | {row['verified_feasible']} |"
        )
    lines += [
        "",
        f"Common dense sample counts: baseline **{task1['baseline']['common']['n_samples']} samples / {task1['baseline']['common']['n_valid']} valid**; "
        f"optimized **{task1['optimized']['common']['n_samples']} samples / {task1['optimized']['common']['n_valid']} valid**.",
        "",
        "All violation values below are the actual `report.violations` entries. Values are partitioned penalty terms, not a common physical unit: "
        "`mode` and `degenerate` are counts; `bounds` and `reach` are summed mm overshoot; `margin` is summed dimensionless shortfall; "
        "`continuity` and `limits` are summed radian excess; `residual` is summed mm excess.",
        "",
        "| Design | Violation values by type | Positive types | Rejection reasons | mode_mismatch_samples |",
        "|---|---|---:|---|---:|",
    ]
    for key in ("baseline", "optimized"):
        summary = task1[key]["common"]
        lines.append(
            f"| {key.capitalize()} | {markdown_violations(summary)} | {summary['positive_violation_type_count']} | "
            f"{', '.join(summary['rejection_reasons']) if summary['rejection_reasons'] else 'None'} | {summary['mode_mismatch_samples']} |"
        )
    lines += [
        "",
        f"Search diagnostics: objective **{fmt(task1['optimized']['result']['objective'], 9)}**, runtime **{fmt(task1['optimized']['result']['runtime_s'], 6)} s**, "
        f"evaluations **{task1['optimized']['result']['n_evaluations']}**, search report feasible **{bool_text(task1['optimized']['result']['report']['feasible'])}**, "
        f"dense report feasible **{bool_text(task1['optimized']['result']['verified_report']['feasible'])}**.",
        "",
        f"JSON round-trip: design match **{bool_text(task1['json_reload']['design_match'])}**. Top-level `baseline` present: "
        f"**{bool_text(task1['json_reload']['baseline_present'])}**; `improvement` present: **{bool_text(task1['json_reload']['improvement_present'])}**. "
        f"Baseline objective = **{fmt(task1['json_reload']['baseline_objective'], 9)}**, selected search objective = "
        f"**{fmt(task1['optimized']['result']['objective'], 9)}**, improvement = **{fmt(task1['json_reload']['improvement'], 9)}**.",
        "",
        "The `baseline.objective` is evaluated at the core search density. `improvement = baseline_objective - selected_objective`; "
        "for two feasible designs this is baseline moving length minus selected moving length. If the selected design were infeasible, "
        "the subtraction would instead include its penalty and would not be a pure length reduction.",
        "",
        "Saved artifacts: `results/task1_core_result.json`, `results/task1_core_motion.csv` (dense common report), "
        "`results/figures/task1_mechanism.png`, and `results/figures/task1_margins.png`.",
        "",
        "**Minimum-margin locations and measured pose geometry**",
        "",
    ]
    for name in ("mu1", "mu2"):
        location = task1["min_locations"][name]
        if location is None:
            lines.append(f"- `{name}`: N/A (no finite valid samples).")
        else:
            lines.append(
                f"- `{name}` minimum at sample **{location['index']}**, progress **{fmt(location['progress'], 9)}**, "
                f"target **({fmt(location['target_mm'][0], 6)}, {fmt(location['target_mm'][1], 6)}) mm**, value **{fmt(location[name], 9)}**. "
                f"Knees E={tuple(fmt(v, 4) for v in location['knee_e_mm'])}, F={tuple(fmt(v, 4) for v in location['knee_f_mm'])} mm; "
                f"q={tuple(fmt(v, 6) for v in location['q_deg'])} deg."
            )
    lines += [
        "",
        "### 5. Interpretation",
        "",
    ]
    mu1loc = task1["min_locations"]["mu1"]
    mu2loc = task1["min_locations"]["mu2"]
    if mu1loc is not None:
        lines.append(
            f"- The `mu1` minimum is limited by the **{mu1loc['mu1_limiting_chain']}** chain. Its measured sine-based collinearity deviation is "
            f"**{fmt(mu1loc['mu1_collinearity_deviation_deg'], 9)}°**; a small value means that proximal and distal links are close to collinear "
            "(near a folded or fully extended type-1 configuration)."
        )
    if mu2loc is not None:
        distal_angle = float(mu2loc["distal_line_angle_deviation_deg"])
        if float(mu2loc["mu2"]) <= float(config["mu2_min"]):
            geometry_text = (
                "The measured margin is at or below the configured type-2 threshold at this sample, "
                "consistent with distal-link collinearity reducing the determinant-based margin."
            )
        else:
            geometry_text = (
                "The distal-link lines are not close to collinearity at this sample. This is only "
                "the path's relative mu2 minimum; its absolute value remains high and is not evidence "
                "of an approaching type-2 singularity."
            )
        lines.append(
            f"- At the `mu2` minimum, the measured acute deviation between the two distal-link lines is "
            f"**{fmt(distal_angle, 9)}°**, and min mu2 is **{fmt(mu2loc['mu2'], 9)}**. {geometry_text}"
        )
    same = task1["min_locations"]["same_sample"]
    lines.append(
        f"- The minima occur at the same sample: **{bool_text(same) if same is not None else 'N/A'}**. "
        "The figure marks both explicitly, so no shared location is assumed."
    )
    lines += [
        "- These are sampled observations, not a proof of global optimality or continuous-path clearance. No constraint-boundary claim is made; the tables only compare measured margins with the stated thresholds.",
        "",
    ]

    # Task 2
    lines += task_header(
        "Task 2",
        "Representative Walking Task: Compare All Three Goals",
        "Run size, balanced, and robust extended searches from one fixed packaged walking-task setup and compare all four designs at one reporting density.",
        [
            "Preset: `flat_walk_cheetah_bezier`, `H_mm=120`, `scale_mode='relative'`, 100 analytical samples, `x_center_mm=60`; horizontal-mount placement adds motor A=(65,210) to the local points.",
            f"Resolved dimensions: {task2['trajectory']['dimensions_mm']}; period={fmt(task2['trajectory']['timing']['period_s'], 6)} s, duty factor={fmt(task2['trajectory']['timing']['duty_factor'], 6)}.",
            "Packaging box 250 × 250 mm, wall clearance 5.0 mm, fixed motors A=(65,210), B=(185,210), d=120 mm, `allow_slide_b=False`.",
            f"Starting extended design is symmetric d=120, a_L=a_R=90, b_L=b_R=60 mm; toe length=0, ground guard={task2['settings']['ground_guard_enabled']}, secondary path=None.",
            f"Every goal uses seeds={task2['settings']['seeds']}, max_iterations={task2['settings']['max_iterations']}, population_size={task2['settings']['population_size']}, tolerance={task2['settings']['tolerance']}, symmetric=True, baseline unchanged, and `check_tolerance=True` at ±0.5 mm.",
            "Main comparison uses each design's dense `verified_report` at 1.0 mm; the separate search verdicts retain the optimizer's original coarse/dense fields.",
        ],
        [
            "Enable **Packaging mode**; enter 250 × 250 mm, clearance 5.0 mm, and the fixed motor coordinates above. Leave **Slide motor B** off.",
            "In **Gait Preset Library**, choose `flat_walk_cheetah_bezier`, Relative to H, H=120 mm, and **Load as Path A**.",
            "Keep the same baseline, bounds, thresholds, two seeds, 30 generations, and population 12 for every comparison. Click **Optimize**; this GUI action runs all three extended goals sequentially and runs the tolerance check on each winner.",
            "The GUI does not rebuild one common-density four-row audit table, so the headless code performs that explicit re-evaluation and export.",
        ],
        [
            "Generate one preset trajectory and place it with `local_to_world` for the horizontal mount; reuse the identical `TaskPath`, box, mount, config, baseline, seeds, and budgets for all three calls.",
            "Call `optimize_extended_design` separately with `objective_mode='size'`, `'balanced'`, and `'robust'`.",
            "Export each winner using `io.export_json` on its dense primary report plus extended/tolerance payloads, then attach the actual search metadata under `optimization` and overwrite the placeholder runtime/evaluation fields with measured values.",
            "Re-read every exported design and compare the starting design and three winners at 1.0 mm; draw all four poses at the first commonly valid sample.",
        ],
    )
    lines += [
        "### 4. Evidence Saved",
        "",
        "**Main 4-Row Comparison Table — common 1.0 mm nominal verification**",
        "",
        "| Design | L [mm] | Delta L vs baseline [mm] | min mu1 | min mu2 | Nominal verification status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in task2["comparison_rows"]:
        lines.append(
            f"| {row['label']} | {fmt(row['L'], 6)} | {fmt(row['delta_L'], 6)} | {fmt(row['min_mu1'], 9)} | "
            f"{fmt(row['min_mu2'], 9)} | {'PASS' if row['nominal_feasible'] else 'FAIL'} |"
        )
    lines += [
        "",
        "**Separate Details Table — search metadata and common-density violations**",
        "",
        "| Design | Nonzero common violations (all values are in JSON) | Objective value | Runtime [s] | Evaluations | success | found_feasible | verified_feasible |",
        "|---|---|---:|---:|---:|:---:|:---:|:---:|",
    ]
    for row in task2["comparison_rows"]:
        details = row["details"]
        lines.append(
            f"| {row['label']} | {details['violations_text']} | {details['objective']} | {details['runtime_s']} | "
            f"{details['n_evaluations']} | {details['success']} | {details['found_feasible']} | {details['verified_feasible']} |"
        )
    lines += [
        "",
        f"Common sample count for every optimized row: {task2['common_sample_counts']}. Duplicate goal design vectors: "
        f"{task2['duplicate_goal_designs'] if task2['duplicate_goal_designs'] else 'None observed'}.",
        "",
        "Goal JSON files: `results/task2_size.json`, `results/task2_balanced.json`, `results/task2_robust.json`. "
        "Figure: `results/figures/task2_packaging_comparison.png`.",
        "",
        "The objective values are goal-specific and must not be compared as if they shared units: size uses L; balanced uses L + 150(1 − worst margin); "
        "robust uses 500(1 − worst margin) + 0.05L for feasible candidates. The table's L and margins are instead re-measured under one common dense report.",
        "",
        "### 5. Interpretation",
        "",
        f"- Observed moving-length ordering (smallest to largest): **{task2['length_order']}**. This is an ordering for this run, not proof that any goal reached a bound or a global optimum.",
        f"- Balanced and robust returned the same design vector: **{bool_text(task2['balanced_robust_same_design'])}**. Any other identical-goal pairs are listed above; no artificial distinction is introduced when vectors coincide.",
        "- The extended engine scores candidates at verification density, then reports both ordinary and dense verdicts. The main table deliberately uses only the latter for all four rows, so coarse-versus-dense sampling cannot masquerade as a goal effect.",
        "- The walking preset supplies kinematic foot geometry only. These results do not establish dynamic walking stability, actuator adequacy, contact forces, or physical collision clearance beyond the implemented envelope and enabled guards.",
        "",
    ]

    # Task 3A
    lines += task_header(
        "Task 3A",
        "Sampling Sensitivity",
        "Recheck the identical Task 1 optimized dimensions at 5.0 mm and 1.0 mm without mixing this nominal sampling evidence with fabrication or seed evidence.",
        [
            f"Identical `(d,a,b)=({fmt(task1['optimized']['design']['d'], 9)}, {fmt(task1['optimized']['design']['a'], 9)}, {fmt(task1['optimized']['design']['b'], 9)})` mm and identical square path/config.",
            f"Confirmed defaults from `EvalConfig`: sample_spacing_mm={config['sample_spacing_mm']}, verify_density_factor={config['verify_density_factor']}, so dense spacing={config['dense_spacing_mm']} mm.",
        ],
        [
            "Run the GUI analysis/optimization and inspect its found/verified status. The GUI does not expose a complete coarse-versus-dense per-violation location table.",
            "Use the code fallback to retain both reports for exactly the same dimensions and extract violation types and sample locations.",
        ],
        [
            "Read `core_result.report` (5.0 mm) and `core_result.verified_report` (1.0 mm) from Task 1 rather than re-optimizing.",
            "Compare feasible flags, all violation mappings, sample counts, and margin/invalid-sample locations.",
        ],
    )
    lines += [
        "### 4. Evidence Saved",
        "",
        "| Spacing [mm] | Samples | Valid | Feasible | min mu1 | min mu2 | Positive violation types |",
        "|---:|---:|---:|:---:|---:|---:|---|",
    ]
    for row in task3a["rows"]:
        lines.append(
            f"| {fmt(row['spacing_mm'], 3)} | {row['n_samples']} | {row['n_valid']} | {bool_text(row['feasible'])} | "
            f"{fmt(row['min_mu1'], 9)} | {fmt(row['min_mu2'], 9)} | {', '.join(row['rejection_reasons']) if row['rejection_reasons'] else 'None'} |"
        )
    lines += [
        "",
        f"Verdicts differ: **{bool_text(task3a['verdicts_differ'])}**. {task3a['observation_text']}",
        "",
        f"Dense violation/location extraction: `{task3a['dense_location_text']}`",
        "",
        "The extended GUI optimizer is different: `optimize_extended_design.score` calls `evaluate_extended_design(..., density_factor=config.verify_density_factor)` for every candidate. "
        "It does not perform the core optimizer's coarse search followed only by a dense check of the winner.",
        "",
        "### 5. Interpretation",
        "",
        "- Agreement would only show that no additional sampled violation appeared in this run; disagreement would identify a concrete sampling-sensitive rejection. Neither outcome proves continuous-path feasibility.",
        "- This subsection concerns sampling density only. It is not a fabrication-tolerance or stochastic-repeatability result.",
        "",
    ]

    # Task 3B
    lines += task_header(
        "Task 3B",
        "Fabrication Tolerance",
        "Perturb link lengths by ±0.5 mm at the actual tolerance-box corners and report this evidence separately from nominal verification.",
        [
            "Task 1 optimized symmetric design, evaluated on the square path without packaging, plus all three symmetric Task 2 winners in their packaged walking setup.",
            "Tolerance half-width `tol_mm=0.5`. Symmetric designs couple left/right perturbations, producing 4 corners; asymmetric designs would produce 16 independent corners.",
            "The shipping tolerance routine evaluates corners at the ordinary configured spacing (5.0 mm); it has no dense-spacing argument.",
        ],
        [
            "After a design is selected, click **Check fabrication tolerance** in the GUI. The GUI Optimize route also requests this check automatically for each goal winner.",
            "Read the displayed pass ratio only as corner evidence; use the code route below for exact counts, failing offsets, and worst-margin extraction.",
        ],
        [
            "Call `check_tolerance_robustness(..., tol_mm=0.5)` on the Task 1 extended symmetric representation; read each Task 2 result's measured `result.tolerance` object.",
            "Extract attributes `tol_mm`, `tol_pass_count`, `tol_total_count`, `tol_pass_ratio`, `tol_worst_margin`, `corners`, and `failing_corners`. Confirm their existence with `dataclasses.fields(ToleranceReport)`.",
            "In exported Task 2 JSON, read the corresponding renamed keys `extended.tolerance.tol_mm`, `pass_count`, `total_count`, `pass_ratio`, and `worst_margin`.",
        ],
    )
    lines += [
        "### 4. Evidence Saved",
        "",
        f"Observed `ToleranceReport` attributes: `{task3b['actual_tolerance_attributes']}`. "
        f"`tol_pass_ratio` present: **{bool_text(task3b['has_tol_pass_ratio'])}**; `tol_worst_margin` present: **{bool_text(task3b['has_tol_worst_margin'])}**.",
        "",
        "| Design | ±t [mm] | Corners passed / total | Corner model | tol_pass_ratio | Worst reported margin | Failing corners |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for row in task3b["rows"]:
        lines.append(
            f"| {row['label']} | {fmt(row['tol_mm'], 3)} | {row['tol_pass_count']} / {row['tol_total_count']} | {row['corner_model']} | "
            f"{fmt(row['tol_pass_ratio'], 6)} | {fmt(row['tol_worst_margin'], 9)} | {row['failing_corners'] if row['failing_corners'] else 'None'} |"
        )
    lines += [
        "",
        "`tol_worst_margin` is the minimum over tested corners of each feasible corner's `report.worst_margin`, where that report margin is "
        "`min(obs_mu1_min, obs_mu2_min)`. An infeasible corner is assigned margin 0 by the shipping implementation. It is not a minimum over every possible manufacturing variation.",
        "",
        "Task 1's full object summary is in `results/observed_metrics.json` under `task3b.task1`; Task 2's values are also in each "
        "`results/task2_*.json` under `extended.tolerance`.",
        "",
        "### 5. Interpretation",
        "",
        "- Passing all tested corners supports only survival of those discrete perturbations at the configured ordinary sampling. It does not prove that every manufacturing variation inside or outside the box passes.",
        "- A nominal pass and a tolerance pass answer different questions. Neither should be substituted for the sampling-density evidence in Task 3A or the seed spread in Task 3C.",
        "",
    ]

    # Task 3C
    lines += task_header(
        "Task 3C",
        "Seed Sensitivity",
        "Measure run-to-run stochastic sensitivity with five independent single-seed core searches rather than reporting only a multi-seed winner.",
        [
            "Uses the **Task 1** square path, default config, baseline, and core optimizer settings exactly: max_iterations=100, population_size=15, tolerance=1e-6.",
            "Five separate calls with `seeds=(0,)`, `(1,)`, `(2,)`, `(3,)`, and `(4,)`; each returns its own design, verdicts, runtime, and evaluation count.",
        ],
        [
            "The GUI seed-count field runs multiple seeds inside one search and selects an overall winner; it does not provide the requested independent-run CSV.",
            "Use the headless loop below so every seed remains a separate observation.",
        ],
        [
            "For each seed, call `optimize_design(path, config, seeds=(seed,), max_iterations=100, population_size=15, tolerance=1e-6, baseline=baseline)`.",
            "Compute L from that run's selected dimensions, retain found/verified verdicts, and write one row per seed to `results/task3_seed_sensitivity.csv`.",
            "Compute min–max L only across rows whose `verified_feasible` is true; if none qualify, report N/A.",
        ],
    )
    lines += [
        "### 4. Evidence Saved",
        "",
        "| seed | L [mm] | found_feasible | verified_feasible | runtime_s | n_evaluations |",
        "|---:|---:|:---:|:---:|---:|---:|",
    ]
    for row in task3c["rows"]:
        lines.append(
            f"| {row['seed']} | {fmt(row['L_mm'], 9)} | {bool_text(row['found_feasible'])} | {bool_text(row['verified_feasible'])} | "
            f"{fmt(row['runtime_s'], 6)} | {row['n_evaluations']} |"
        )
    lines += [
        "",
        f"Verified-feasible seeds: **{task3c['verified_count']} / {len(task3c['rows'])}**. "
        f"L range among verified-feasible runs: **{task3c['verified_L_range_text']}**.",
        "",
        "Raw per-seed CSV: `results/task3_seed_sensitivity.csv`. Runtimes are wall-clock observations and can vary on rerun even when deterministic designs and evaluation counts repeat.",
        "",
        "### 5. Interpretation",
        "",
        "- The table measures sensitivity of this fixed-budget stochastic search to initialization. Five runs are a small sample and do not establish a probability of success or global optimality.",
        "- Restricting the L range to verified-feasible runs avoids allowing an infeasible low-penalty candidate to look like the shortest successful design.",
        "",
    ]

    # Task 4
    lines += task_header(
        "Task 4",
        "Verify the Software-Testing Claim",
        "Run the actual suite headlessly, preserve raw output, and audit the test-count, named-test, and CI claims against the repository.",
        [
            "Command executed by the generation script in a subprocess with `QT_QPA_PLATFORM=offscreen`: `python -m pytest tests/ -v`.",
            "Standard CI locations audited in the repository, including `.github/workflows/`, GitLab, Azure, Jenkins, CircleCI, Travis, and Bitbucket filenames.",
        ],
        [
            "There is no desktop GUI action that runs or verifies the full software test suite. Use the terminal command below.",
        ],
        [
            "Run `QT_QPA_PLATFORM=offscreen python -m pytest tests/ -v` from the repository root (the script sets the same environment variable in the subprocess).",
            "Save combined stdout/stderr without editing to `results/pytest_output.txt`; parse collection and final-summary counts and count actual `tests/test_*.py` files.",
            "Read test modules with `ast` to confirm function names; inspect actual CI paths before making any gating statement.",
        ],
    )
    counts = test["summary_counts"]
    lines += [
        "### 4. Evidence Saved",
        "",
        f"- Pytest return code: **{test['returncode']}**; collected tests: **{test['collected_tests'] if test['collected_tests'] is not None else 'N/A'}**; "
        f"actual test files: **{test['test_file_count']}**; measured subprocess wall time: **{fmt(test['wall_time_s'], 6)} s**.",
        f"- Summary counts: passed=**{counts['passed'] if counts['passed'] is not None else 'N/A'}**, "
        f"failed=**{counts['failed'] if counts['failed'] is not None else 'N/A'}**, "
        f"skipped=**{counts['skipped'] if counts['skipped'] is not None else 'N/A'}**, "
        f"xfailed=**{counts['xfailed'] if counts['xfailed'] is not None else 'N/A'}**, "
        f"xpassed=**{counts['xpassed'] if counts['xpassed'] is not None else 'N/A'}**, "
        f"errors=**{counts['error'] if counts['error'] is not None else 'N/A'}**.",
        f"- Verbose node-line counts (independent parse): `{test['verbose_node_outcome_counts']}`.",
        f"- Claim `426 tests across 20 files`: observed **{test['collected_tests']} tests across {test['test_file_count']} files**; "
        f"426 match=**{bool_text(audit['claim_426_tests_matches'])}**, 20-file match=**{bool_text(audit['claim_20_files_matches'])}**.",
        f"- Six-case circle solver functions actually present in `tests/test_kinematics.py`: `{audit['circle_solver_test_names']}` "
        f"(count **{audit['circle_solver_test_count']}**).",
        f"- Penalty-ordering functions actually present in `tests/test_evaluator.py`: `{audit['penalty_ordering_test_names']}`.",
        f"- CI candidates checked: `{audit['ci_candidates_checked']}`. Existing CI configurations found: "
        f"**{audit['existing_ci_configs'] if audit['existing_ci_configs'] else 'None'}**.",
        "- Raw full log: `results/pytest_output.txt`. Test names and file audit: `results/observed_metrics.json` under `repository_audit`.",
        "",
        "### 5. Interpretation",
        "",
        "- The observed local suite result supports only this environment and run. It does not establish that tests gate every repository change.",
        "- No CI configuration was found at the audited standard locations, so the statement **“tests gate every change” is not supported by this repository snapshot**. "
        "A local pytest invocation is not a CI gate.",
        "",
    ]

    # Reproduction and traceability
    lines += [
        "## Ordered Run Checklist",
        "",
        "1. Open a terminal at the repository root and use the same Python environment as this run; install the project and test dependency if needed (`python -m pip install -e .[dev]`).",
        "2. Ensure the shipping source and tests are unchanged. The results script inserts `src/` into `sys.path`; no source edit is required.",
        "3. Run `python results/code/generate_presentation_results.py`. The script executes Tasks 1–3, writes all figures/exports, then invokes the full headless test suite and builds this report.",
        "4. To repeat only Task 4, run `QT_QPA_PLATFORM=offscreen python -m pytest tests/ -v` and preserve its output. On PowerShell, use `$env:QT_QPA_PLATFORM='offscreen'; python -m pytest tests/ -v`.",
        "5. Reload `results/task1_core_result.json` with `json.load` and compare `design_vector` with the console/metrics record. The script already performs this check and fails loudly on mismatch.",
        "6. Check `results/observed_metrics.json` for the exact common-density values, minimum-margin locations, tolerance objects, test summary, and repository audit.",
        "7. Open the three PNGs at full resolution and verify that marked sample indices and titles agree with the tables.",
        "8. Confirm `results/pytest_output.txt` ends with the same test summary quoted in Task 4; do not infer CI from the local run.",
        "9. Confirm no new files were created directly in the repository root or under `src/`, `tests/`, or `scripts/`. The script records its before/after audit below.",
        "",
        "## Results Worksheet",
        "",
        "| Reported value or claim | Exact source / key / command |",
        "|---|---|",
        "| Task 1 selected `(d,a,b)`, search verdicts, objective, runtime, evaluations | `results/task1_core_result.json`: `design`, `design_vector`, `success`, `found_feasible`, `verified_feasible`, `objective`, `runtime_s`, `n_evaluations` |",
        "| Task 1 baseline comparison reference and improvement definition | `results/task1_core_result.json`: `baseline.design`, `baseline.objective`, `improvement`; shipping formula is baseline objective minus selected search objective |",
        "| Task 1 common-dense baseline/optimized L, margins, violations, sample counts | `results/observed_metrics.json`: `task1.baseline.common`, `task1.optimized.common`; computed by dense `verify_design`/optimized `verified_report` |",
        "| Task 1 min-margin sample index, progress, target, q, knees, geometric explanation | `results/observed_metrics.json`: `task1.min_locations`; visual cross-check in `results/figures/task1_margins.png` and `task1_mechanism.png` |",
        "| Task 1 dense per-sample motion and margins | `results/task1_core_motion.csv`: `progress,q1_deg,q2_deg,foot_x_mm,foot_y_mm,mu1,mu2` |",
        "| Task 2 main four-row L, ΔL, min margins, nominal status | `results/observed_metrics.json`: `task2.comparison_rows`; optimized values also under `optimization.common_density_report` in each `results/task2_*.json` |",
        "| Task 2 goal objectives, runtimes, evaluations, search verdicts | `results/task2_size.json`, `task2_balanced.json`, `task2_robust.json`: top-level fields and `optimization`; starting design search verdicts are N/A |",
        "| Task 2 packaging geometry and poses | `results/figures/task2_packaging_comparison.png`; exact box/mount in each Task 2 JSON `packaging`; preset dimensions in `observed_metrics.json:task2.trajectory` |",
        "| Task 3A coarse/dense verdicts and any violation location | `results/observed_metrics.json`: `task3a`; original coarse report also in `task1_core_result.json` |",
        "| Task 3B Task 1 tolerance counts/margin | `results/observed_metrics.json`: `task3b.task1`; direct attributes of `ToleranceReport` |",
        "| Task 3B Task 2 tolerance counts/margin | Each `results/task2_*.json`: `extended.tolerance.tol_mm`, `pass_count`, `total_count`, `pass_ratio`, `worst_margin` |",
        "| Task 3C each seed's L, verdicts, runtime, evaluations | `results/task3_seed_sensitivity.csv`; range and verified count in `observed_metrics.json:task3c` |",
        "| Pytest count, pass/fail/skip status | `results/pytest_output.txt` raw collection, per-test lines, final summary; parsed values in `observed_metrics.json:task4` |",
        "| Six circle tests and penalty-ordering names | Actual AST audit of `tests/test_kinematics.py` and `tests/test_evaluator.py`; names copied to `observed_metrics.json:repository_audit` |",
        "| CI claim correction | Actual standard-path audit in `observed_metrics.json:repository_audit.ci_candidates_checked` and `.existing_ci_configs` |",
        "",
        "## Handoff Checklist",
        "",
        "- [x] Inputs identified: built-in `io.sample_paths()[0]`; `flat_walk_cheetah_bezier` generated with H=120 mm and relative scale; no external path file required.",
        "- [x] Fixed controls recorded: default `EvalConfig`, bounds/thresholds, 5.0/1.0 mm spacing, Task 1 and Task 2 optimizer budgets, fixed motors and packaging box.",
        "- [x] Seeds recorded: Task 1 seed 0; Task 2 seeds (0,1); Task 3C independent seeds 0–4.",
        "- [x] Core JSON/CSV exported: `results/task1_core_result.json`, `results/task1_core_motion.csv`; JSON reload equality checked.",
        "- [x] Goal JSON exported and reloaded: `results/task2_size.json`, `results/task2_balanced.json`, `results/task2_robust.json`.",
        "- [x] Seed CSV exported: `results/task3_seed_sensitivity.csv`.",
        "- [x] High-DPI figures saved: `results/figures/task1_mechanism.png`, `task1_margins.png`, `task2_packaging_comparison.png`.",
        "- [x] Raw test output saved: `results/pytest_output.txt`; test and CI audit recorded.",
        "- [x] Central measured-data record saved: `results/observed_metrics.json`.",
        "",
        "### Folder-validation audit",
        "",
        f"- New direct files in repository root during script execution: `{metrics['file_layout_audit']['new_root_files']}`.",
        f"- New files under `src/`: `{metrics['file_layout_audit']['new_src_files']}`.",
        f"- New files under `tests/`: `{metrics['file_layout_audit']['new_tests_files']}`.",
        f"- New files under `scripts/`: `{metrics['file_layout_audit']['new_scripts_files']}`.",
        f"- Required artifact existence/nonempty audit: `{metrics['artifact_audit']}`.",
        "",
        "## Suggested 3-Minute Results Sequence",
        "",
        f"**0:00–0:25 — Core end-to-end result.** Show the Task 1 table. Baseline L is {fmt(task1['baseline']['common']['length_mm'], 3)} mm and optimized L is {fmt(task1['optimized']['common']['length_mm'], 3)} mm on the same 1.0 mm report. "
        f"State the observed verdicts: success={task1['optimized']['result']['success']}, found_feasible={task1['optimized']['result']['found_feasible']}, verified_feasible={task1['optimized']['result']['verified_feasible']}.",
        "",
        f"**0:25–0:55 — Where the margin is limiting.** Show `task1_margins.png`, then `task1_mechanism.png`. "
        f"Point to min mu1={fmt(task1['optimized']['common']['obs_mu1_min'], 6)} and min mu2={fmt(task1['optimized']['common']['obs_mu2_min'], 6)} and their marked samples. Explain the measured near-collinearity rather than claiming an unmeasured boundary.",
        "",
        f"**0:55–1:35 — Walking-task goal comparison.** Show `task2_packaging_comparison.png` and the main four-row table. "
        f"The observed length order is {task2['length_order']}. Keep goal-specific objective values in the separate details table and emphasize that all nominal margins were compared at 1.0 mm.",
        "",
        f"**1:35–2:05 — Three different robustness questions.** For sampling, state: {task3a['observation_text']} "
        f"For fabrication, report the actual corner counts from the Task 3B table. For seeds, report {task3c['verified_count']} of {len(task3c['rows'])} verified-feasible runs and L range {task3c['verified_L_range_text']}. Do not merge these into one robustness score.",
        "",
        f"**2:05–2:30 — Test evidence.** Report {test['collected_tests']} collected tests in {test['test_file_count']} files, with passed={counts['passed']}, failed={counts['failed']}, skipped={counts['skipped']}. "
        "Name the circle and penalty tests only as listed in Task 4, then state that no CI gate was found in the audited repository configuration.",
        "",
        "**2:30–3:00 — Limits and handoff.** Close with the actual scope: differential evolution gives no global-optimality guarantee; sampled verification is not continuous-path proof; "
        "tested tolerance corners are not all manufacturing variations; five seeds are not a success probability; and the walking task is kinematic rather than a dynamic locomotion validation. "
        "Point the group to the ordered checklist and worksheet for reproduction.",
        "",
    ]
    return "\n".join(lines)


def snapshot_forbidden(repo: Path) -> dict[str, set[str]]:
    return {
        "root": {path.name for path in repo.iterdir() if path.is_file()},
        "src": {str(path.relative_to(repo)) for path in (repo / "src").rglob("*") if path.is_file()},
        "tests": {str(path.relative_to(repo)) for path in (repo / "tests").rglob("*") if path.is_file()},
        "scripts": {str(path.relative_to(repo)) for path in (repo / "scripts").rglob("*") if path.is_file()},
    }


def main() -> None:
    started = datetime.now().astimezone().isoformat()
    before = snapshot_forbidden(REPO)
    print("[1/7] Preparing common configuration and Task 1", flush=True)
    config = EvalConfig()
    dense_spacing = config.sample_spacing_mm / config.verify_density_factor
    square = next(path for path in __import__("five_bar.io", fromlist=["sample_paths"]).sample_paths() if path.name == "square-12mm")
    baseline = MechanismParams(d=120.0, a=90.0, b=60.0)

    core_result = optimize_design(
        square,
        config,
        seeds=(0,),
        max_iterations=TASK1_MAX_ITERATIONS,
        population_size=TASK1_POPULATION,
        tolerance=TASK1_TOLERANCE,
        baseline=baseline,
    )
    optimized = params_from_core(core_result.x)
    baseline_common = verify_design(baseline, square, config, config.verify_density_factor)
    optimized_common = core_result.verified_report
    assert optimized_common is not None

    core_json = RESULTS / "task1_core_result.json"
    core_csv = RESULTS / "task1_core_motion.csv"
    export_json(core_result, core_json)
    export_csv(optimized_common, core_csv)
    with core_json.open("r", encoding="utf-8") as handle:
        reloaded_core = json.load(handle)
    design_match = (
        reloaded_core.get("design_vector") == [float(value) for value in core_result.x]
        and reloaded_core.get("design", {}).get("d_mm") == float(optimized.d)
        and reloaded_core.get("design", {}).get("a_mm") == float(optimized.a)
        and reloaded_core.get("design", {}).get("b_mm") == float(optimized.b)
    )
    if not design_match:
        raise RuntimeError("Task 1 reloaded design does not match the in-memory result")
    locations = min_locations(optimized, optimized_common)
    save_task1_mechanism(optimized, optimized_common, square, locations)
    save_task1_margins(optimized_common, config, locations)

    baseline_search = evaluate_design(baseline, square, config)
    task1 = {
        "path_name": square.name,
        "search_settings": {
            "seeds": [0],
            "max_iterations": TASK1_MAX_ITERATIONS,
            "population_size": TASK1_POPULATION,
            "tolerance": TASK1_TOLERANCE,
        },
        "baseline": {
            "design": {"d": baseline.d, "a": baseline.a, "b": baseline.b},
            "search": core_report_summary(baseline_search, config),
            "common": core_report_summary(baseline_common, config),
        },
        "optimized": {
            "design": {"d": optimized.d, "a": optimized.a, "b": optimized.b},
            "common": core_report_summary(optimized_common, config),
            "result": {
                "success": bool(core_result.success),
                "found_feasible": bool(core_result.found_feasible),
                "verified_feasible": bool(core_result.verified_feasible),
                "x": core_result.x.tolist(),
                "objective": float(core_result.objective),
                "runtime_s": float(core_result.runtime_s),
                "n_evaluations": int(core_result.n_evaluations),
                "report": core_report_summary(core_result.report, config),
                "verified_report": core_report_summary(optimized_common, config),
            },
        },
        "json_reload": {
            "design_match": design_match,
            "baseline_present": "baseline" in reloaded_core,
            "improvement_present": "improvement" in reloaded_core,
            "baseline_objective": (
                None if reloaded_core.get("baseline") is None else reloaded_core["baseline"].get("objective")
            ),
            "improvement": reloaded_core.get("improvement"),
            "baseline_key_value": reloaded_core.get("baseline"),
        },
        "min_locations": locations,
    }
    task1["comparison_rows"] = []
    for label, params, common, verdicts in (
        ("Starting design", baseline, baseline_common, {"success": "N/A", "found_feasible": "N/A", "verified_feasible": "N/A"}),
        ("Optimized design", optimized, optimized_common, {"success": core_result.success, "found_feasible": core_result.found_feasible, "verified_feasible": core_result.verified_feasible}),
    ):
        task1["comparison_rows"].append(
            {
                "label": label,
                "d": params.d,
                "a": params.a,
                "b": params.b,
                "L": params.total_length,
                "min_mu1": common.obs_mu1_min,
                "min_mu2": common.obs_mu2_min,
                "common_feasible": common.feasible,
                **verdicts,
            }
        )

    print("[2/7] Running Task 2 size, balanced, and robust searches", flush=True)
    box = PackagingBox(width_mm=250.0, height_mm=250.0, wall_clearance_mm=5.0)
    mount = MotorMount(motor_a=(65.0, 210.0), motor_b=(185.0, 210.0))
    trajectory = generate_preset_trajectory(
        "flat_walk_cheetah_bezier",
        H_mm=120.0,
        scale_mode="relative",
        n_samples=100,
        x_center_mm=60.0,
    )
    local_walk = trajectory.to_task_path()
    walk = TaskPath(
        points=local_to_world(local_walk.points, mount),
        name=local_walk.name,
        closed=local_walk.closed,
    )
    start_extended = ExtendedLinkParams(
        d=mount.distance,
        a_l=90.0,
        b_l=60.0,
        a_r=90.0,
        b_r=60.0,
        toe_length_mm=0.0,
        toe_angle_deg=0.0,
    )
    goal_results: dict[str, ExtendedOptimizationResult] = {}
    goal_payloads: dict[str, dict[str, Any]] = {}
    for goal in ("size", "balanced", "robust"):
        print(f"  - Task 2 goal: {goal}", flush=True)
        result = optimize_extended_design(
            walk,
            config,
            box=box,
            mount=mount,
            objective_mode=goal,
            symmetric=True,
            ground_guard_enabled=False,
            ground_clearance_mm=0.0,
            seeds=TASK2_SEEDS,
            max_iterations=TASK2_MAX_ITERATIONS,
            population_size=TASK2_POPULATION,
            tolerance=TASK2_TOLERANCE,
            baseline=start_extended,
            check_tolerance=True,
            tol_mm=0.5,
            allow_slide_b=False,
        )
        goal_results[goal] = result
        goal_payloads[goal] = export_extended_result(result, RESULTS / f"task2_{goal}.json", box, mount)

    starting_common = evaluate_extended_design(
        start_extended,
        walk,
        config,
        box=box,
        mount=mount,
        ground_guard_enabled=False,
        ground_clearance_mm=0.0,
        density_factor=config.verify_density_factor,
        allow_slide_b=False,
    )
    comparison_objects: list[dict[str, Any]] = [
        {"label": "Starting design", "params": start_extended, "common": starting_common, "result": None}
    ]
    labels = {"size": "Minimize Size", "balanced": "Balanced", "robust": "Maximize Robustness"}
    comparison_objects.extend(
        {"label": labels[goal], "params": result.params, "common": result.verified_report, "result": result}
        for goal, result in goal_results.items()
    )
    save_task2_packaging(comparison_objects, walk, box, mount)

    task2_rows: list[dict[str, Any]] = []
    baseline_length = float(starting_common.length)
    for item in comparison_objects:
        common = item["common"]
        result = item["result"]
        if result is None:
            nonzero_starting = {
                key: float(value) for key, value in common.violations.items() if float(value) > 0.0
            }
            details = {
                "violations_text": str(nonzero_starting) if nonzero_starting else "None",
                "objective": "N/A (no search)",
                "runtime_s": "N/A",
                "n_evaluations": "N/A",
                "success": "N/A",
                "found_feasible": "N/A",
                "verified_feasible": "N/A",
            }
        else:
            nonzero = {
                key: float(value)
                for key, value in common.violations.items()
                if float(value) > 0.0
            }
            details = {
                "violations_text": str(nonzero) if nonzero else "None",
                "objective": fmt(result.objective, 9),
                "runtime_s": fmt(result.runtime_s, 6),
                "n_evaluations": str(result.n_evaluations),
                "success": bool_text(result.success),
                "found_feasible": bool_text(result.found_feasible),
                "verified_feasible": bool_text(result.verified_feasible),
            }
        task2_rows.append(
            {
                "label": item["label"],
                "design_x": item["params"].as_array().tolist(),
                "L": float(common.length),
                "delta_L": float(common.length - baseline_length),
                "min_mu1": float(common.obs_mu1_min),
                "min_mu2": float(common.obs_mu2_min),
                "nominal_feasible": bool(common.feasible),
                "details": details,
                "common_report": extended_report_summary(common),
            }
        )
    duplicates = []
    goals = list(goal_results)
    for first_index, first in enumerate(goals):
        for second in goals[first_index + 1:]:
            if np.array_equal(goal_results[first].x, goal_results[second].x):
                duplicates.append([first, second])
    length_order = " < ".join(
        row["label"] for row in sorted(task2_rows, key=lambda row: row["L"])
    )
    task2 = {
        "settings": {
            "seeds": list(TASK2_SEEDS),
            "max_iterations": TASK2_MAX_ITERATIONS,
            "population_size": TASK2_POPULATION,
            "tolerance": TASK2_TOLERANCE,
            "ground_guard_enabled": False,
            "ground_clearance_mm": 0.0,
            "allow_slide_b": False,
            "symmetric": True,
            "check_tolerance": True,
            "tol_mm": 0.5,
        },
        "trajectory": trajectory.metadata(),
        "box": {
            "width_mm": box.width_mm,
            "height_mm": box.height_mm,
            "wall_clearance_mm": box.wall_clearance_mm,
            "safe_bounds": box.safe_bounds,
        },
        "mount": {"motor_a": mount.motor_a, "motor_b": mount.motor_b, "distance": mount.distance},
        "starting_design": start_extended.as_array().tolist(),
        "comparison_rows": task2_rows,
        "common_sample_counts": {
            row["label"]: row["common_report"]["n_samples"] for row in task2_rows
        },
        "duplicate_goal_designs": duplicates,
        "balanced_robust_same_design": bool(np.array_equal(goal_results["balanced"].x, goal_results["robust"].x)),
        "length_order": length_order,
        "goal_json_reload_verified": {goal: True for goal in goal_payloads},
    }

    print("[3/7] Evaluating sampling and fabrication robustness", flush=True)
    task3a_rows = []
    for spacing, report in ((config.sample_spacing_mm, core_result.report), (dense_spacing, optimized_common)):
        summary = core_report_summary(report, config)
        task3a_rows.append({"spacing_mm": spacing, "min_mu1": report.obs_mu1_min, "min_mu2": report.obs_mu2_min, **summary})
    verdicts_differ = bool(core_result.report.feasible) != bool(optimized_common.feasible)
    if verdicts_differ:
        observation_text = "The coarse and dense verdicts differ; the exact dense violation types and locations are recorded below."
    else:
        observation_text = "no missed violation observed in this run."
    dense_details = optimized_common and core_violation_locations(optimized_common, config)
    dense_location_text = json.dumps(json_safe(dense_details), ensure_ascii=False)
    task3a = {
        "rows": task3a_rows,
        "verdicts_differ": verdicts_differ,
        "observation_text": observation_text,
        "dense_location_text": dense_location_text,
        "dense_violation_details": dense_details,
        "extended_engine_note": "Candidates are scored at verification density; not a coarse search followed only by dense winner verification.",
    }

    task1_tolerance = check_tolerance_robustness(
        extended_from_core(optimized),
        square,
        config,
        ground_guard_enabled=False,
        ground_clearance_mm=0.0,
        tol_mm=0.5,
        allow_slide_b=False,
    )
    tolerance_rows = [{"label": "Task 1 optimized", **tolerance_summary(task1_tolerance)}]
    for goal in ("size", "balanced", "robust"):
        tolerance = goal_results[goal].tolerance
        if tolerance is None:
            tolerance_rows.append(
                {
                    "label": labels[goal],
                    "tol_mm": 0.5,
                    "tol_pass_count": None,
                    "tol_total_count": None,
                    "tol_pass_ratio": None,
                    "tol_worst_margin": None,
                    "corner_model": "Not run",
                    "failing_corners": "Not recorded",
                }
            )
        else:
            tolerance_rows.append({"label": labels[goal], **tolerance_summary(tolerance)})
    attribute_names = [field.name for field in fields(ToleranceReport)]
    task3b = {
        "rows": tolerance_rows,
        "task1": tolerance_summary(task1_tolerance),
        "actual_tolerance_attributes": attribute_names,
        "has_tol_pass_ratio": hasattr(task1_tolerance, "tol_pass_ratio"),
        "has_tol_worst_margin": hasattr(task1_tolerance, "tol_worst_margin"),
        "task2_json_key_paths": {
            goal: "extended.tolerance.{tol_mm,pass_count,total_count,pass_ratio,worst_margin}"
            for goal in goal_results
        },
    }

    print("[4/7] Running five independent Task 1 seed searches", flush=True)
    seed_rows: list[dict[str, Any]] = []
    for seed in SEED_SENSITIVITY:
        print(f"  - Task 3C seed: {seed}", flush=True)
        result = optimize_design(
            square,
            config,
            seeds=(seed,),
            max_iterations=TASK1_MAX_ITERATIONS,
            population_size=TASK1_POPULATION,
            tolerance=TASK1_TOLERANCE,
            baseline=baseline,
        )
        params = params_from_core(result.x)
        seed_rows.append(
            {
                "seed": int(seed),
                "L_mm": float(params.total_length),
                "found_feasible": bool(result.found_feasible),
                "verified_feasible": bool(result.verified_feasible),
                "runtime_s": float(result.runtime_s),
                "n_evaluations": int(result.n_evaluations),
                "d_mm": params.d,
                "a_mm": params.a,
                "b_mm": params.b,
            }
        )
    with (RESULTS / "task3_seed_sensitivity.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["seed", "L_mm", "found_feasible", "verified_feasible", "runtime_s", "n_evaluations"],
        )
        writer.writeheader()
        for row in seed_rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    verified_lengths = [row["L_mm"] for row in seed_rows if row["verified_feasible"]]
    if verified_lengths:
        range_text = f"{fmt(min(verified_lengths), 9)}–{fmt(max(verified_lengths), 9)} mm"
        range_values = {"min_mm": min(verified_lengths), "max_mm": max(verified_lengths)}
    else:
        range_text = "N/A (no verified-feasible runs)"
        range_values = {"min_mm": None, "max_mm": None}
    task3c = {
        "setup": "Task 1 core square-path setup; independent single-seed runs",
        "rows": seed_rows,
        "verified_count": len(verified_lengths),
        "verified_L_range": range_values,
        "verified_L_range_text": range_text,
    }

    print("[5/7] Running complete headless pytest suite", flush=True)
    pytest_data = run_pytest()
    repository_audit = audit_repository(pytest_data)

    print("[6/7] Writing measured-data record and presentation report", flush=True)
    metrics: dict[str, Any] = {
        "generated_at": started,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "script": "results/code/generate_presentation_results.py",
        "config": {
            "mode": list(config.mode),
            "d_bounds": list(config.d_bounds),
            "a_bounds": list(config.a_bounds),
            "b_bounds": list(config.b_bounds),
            "sample_spacing_mm": config.sample_spacing_mm,
            "verify_density_factor": config.verify_density_factor,
            "dense_spacing_mm": dense_spacing,
            "mu1_min": config.mu1_min,
            "mu2_min": config.mu2_min,
            "joint_limits_rad": config.joint_limits_rad,
            "max_step_deg": config.max_step_deg,
            "fk_residual_tol_mm": config.fk_residual_tol_mm,
            "loop_residual_tol_mm": config.loop_residual_tol_mm,
            "violation_weights": config.violation_weights,
        },
        "task1": task1,
        "task2": task2,
        "task3a": task3a,
        "task3b": task3b,
        "task3c": task3c,
        "task4": pytest_data,
        "repository_audit": repository_audit,
    }

    required = [
        RESULTS / "PRESENTATION_RESULTS.md",
        RESULTS / "pytest_output.txt",
        RESULTS / "task1_core_result.json",
        RESULTS / "task1_core_motion.csv",
        RESULTS / "task2_size.json",
        RESULTS / "task2_balanced.json",
        RESULTS / "task2_robust.json",
        RESULTS / "task3_seed_sensitivity.csv",
        FIGURES / "task1_mechanism.png",
        FIGURES / "task1_margins.png",
        FIGURES / "task2_packaging_comparison.png",
    ]
    # Write a placeholder only as part of the atomic final sequence; the real
    # report replaces it before the artifact audit is evaluated.
    report_path = RESULTS / "PRESENTATION_RESULTS.md"
    if not report_path.exists():
        report_path.write_text("Report generation in progress\n", encoding="utf-8")
    metrics["artifact_audit"] = {
        str(path.relative_to(REPO)): bool(path.is_file() and path.stat().st_size > 0)
        for path in required
    }
    after = snapshot_forbidden(REPO)
    metrics["file_layout_audit"] = {
        "new_root_files": sorted(after["root"] - before["root"]),
        "new_src_files": sorted(after["src"] - before["src"]),
        "new_tests_files": sorted(after["tests"] - before["tests"]),
        "new_scripts_files": sorted(after["scripts"] - before["scripts"]),
    }
    report = build_report(metrics)
    report_path.write_text(report, encoding="utf-8")
    # Refresh the artifact audit after the real report exists, then regenerate
    # the report once so its displayed audit matches the final files.
    metrics["artifact_audit"] = {
        str(path.relative_to(REPO)): bool(path.is_file() and path.stat().st_size > 0)
        for path in required
    }
    report_path.write_text(build_report(metrics), encoding="utf-8")
    write_json(RESULTS / "observed_metrics.json", metrics)

    print("[7/7] Validating required artifacts and folder boundaries", flush=True)
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing or empty required artifacts: {missing}")
    forbidden_new = {
        key: value for key, value in metrics["file_layout_audit"].items() if value
    }
    if forbidden_new:
        raise RuntimeError(f"New files appeared in forbidden locations: {forbidden_new}")
    print(f"Task 1 optimized design: {core_result.x.tolist()}", flush=True)
    print(f"Task 2 length order: {length_order}", flush=True)
    print(f"Task 3C verified count: {len(verified_lengths)}/{len(seed_rows)}", flush=True)
    print(f"Pytest return code: {pytest_data['returncode']}; collected: {pytest_data['collected_tests']}", flush=True)
    print(f"Report: {report_path}", flush=True)
    print("Generation completed successfully; pytest outcome is reported separately above.", flush=True)


if __name__ == "__main__":
    main()

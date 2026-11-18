"""Path import and result export for the five-bar application.

Two contracts matter here and both are enforced by the code rather than by
convention:

* **Standard JSON only.** NaN and Infinity are not JSON values. Every
  non-finite number is converted to ``null`` before the payload is written,
  and the file is serialized with ``allow_nan=False``, so a file written here
  always parses with the standard library ``json`` module. This matters for
  the failure case, where a report carries NaN observations.
* **Degrees at the boundary.** The core works in radians; the conversion to
  degrees happens once, here, when the numbers leave the application. No
  exported key carries radians.

The module has no Qt imports, so it can be used headless.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .packaging import MotorMount, PackagedReport, PackagingBox
from .types import OptimizationResult, PathEvalReport, TaskPath

__all__ = [
    "CSV_HEADER",
    "load_path",
    "load_path_points",
    "sample_paths",
    "export_json",
    "export_csv",
    "read_motion_csv",
    "sample_progress",
    "result_to_dict",
]

#: The column order of the motion CSV export.
CSV_HEADER = "progress,q1_deg,q2_deg,foot_x_mm,foot_y_mm,mu1,mu2"


# --------------------------------------------------------------------------
# Path import
# --------------------------------------------------------------------------


def _looks_numeric(text: str) -> bool:
    """Report whether a CSV cell can be read as a float.

    ``nan`` and ``inf`` parse as floats, so a cell holding one of them counts
    as numeric here and is rejected later by the finiteness check.

    Parameters
    ----------
    text : str
        The stripped cell content.

    Returns
    -------
    bool
        True when ``float(text)`` would succeed.
    """
    try:
        float(text)
    except ValueError:
        return False
    return True


def load_path_points(
    rows: Iterable[Sequence[float]],
    name: str = "",
    closed: bool = False,
) -> TaskPath:
    """Build a task path from an in-memory sequence of (x, y) pairs.

    Parameters
    ----------
    rows : Iterable[Sequence[float]]
        The foot positions in mm. Every row must hold exactly two finite
        numbers.
    name : str
        Label carried by the returned path.
    closed : bool
        True for a cyclic path.

    Returns
    -------
    TaskPath
        The validated path.

    Raises
    ------
    ValueError
        When a row does not hold exactly two numbers, when a number is not
        finite, or when fewer than two points are supplied.
    """
    points: list[tuple[float, float]] = []
    for index, row in enumerate(rows):
        try:
            values = [float(value) for value in row]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"row {index} must hold two numbers, got {row!r}"
            ) from exc
        if len(values) != 2:
            raise ValueError(
                f"row {index} must hold exactly two numbers, got {len(values)}"
            )
        if not (math.isfinite(values[0]) and math.isfinite(values[1])):
            raise ValueError(f"row {index} must hold finite numbers, got {row!r}")
        points.append((values[0], values[1]))

    if len(points) < 2:
        raise ValueError(
            f"a task path needs at least two points, got {len(points)}"
        )

    return TaskPath(
        points=np.asarray(points, dtype=np.float64),
        name=name,
        closed=bool(closed),
    )


def load_path(path: str | Path) -> TaskPath:
    """Read a CSV of x,y foot positions in mm from disk.

    The file holds one point per line, two comma separated numbers per row.
    A first row of text is detected as a header and skipped. A row that does
    not hold exactly two finite numbers is rejected with a ``ValueError`` that
    names the offending line.

    Parameters
    ----------
    path : str or Path
        The CSV file to read.

    Returns
    -------
    TaskPath
        The imported path, open. The file name becomes the path label.

    Raises
    ------
    ValueError
        When the file cannot be read, when a row is malformed or not finite,
        or when fewer than two points are present.
    """
    file_path = Path(path)
    with file_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        records: list[tuple[int, list[str]]] = []
        for raw_row in reader:
            line_number = reader.line_num
            cells = [cell.strip() for cell in raw_row]
            if not cells or all(cell == "" for cell in cells):
                continue
            records.append((line_number, cells))

    if not records:
        raise ValueError(f"{file_path}: the file holds no data rows")

    # A header is a first row whose cells are all text. Anything that reads as
    # a number is data, even when it is malformed.
    _first_line, first_cells = records[0]
    if all(not _looks_numeric(cell) for cell in first_cells):
        records = records[1:]
        if not records:
            raise ValueError(f"{file_path}: the file holds no data rows")

    rows: list[tuple[float, float]] = []
    for line_number, cells in records:
        if len(cells) != 2:
            raise ValueError(
                f"{file_path}: line {line_number} must hold exactly two numbers, "
                f"got {len(cells)}"
            )
        values: list[float] = []
        for cell in cells:
            if not _looks_numeric(cell):
                raise ValueError(
                    f"{file_path}: line {line_number} holds a non-numeric "
                    f"value {cell!r}"
                )
            number = float(cell)
            if not math.isfinite(number):
                raise ValueError(
                    f"{file_path}: line {line_number} holds a non-finite "
                    f"value {cell!r}"
                )
            values.append(number)
        rows.append((values[0], values[1]))

    return load_path_points(rows, name=file_path.stem, closed=False)


def sample_paths() -> list[TaskPath]:
    """The built-in stepping-path examples.

    Returns
    -------
    list[TaskPath]
        The examples, each with a descriptive name and a closed flag. The
        list holds at least one closed cycle and one open sweep.
    """
    square = TaskPath(
        points=np.array(
            [
                [54.0, -124.0],
                [66.0, -124.0],
                [66.0, -112.0],
                [54.0, -112.0],
            ]
        ),
        name="square-12mm",
        closed=True,
    )
    step = TaskPath(
        points=np.array(
            [
                [48.0, -118.0],
                [48.0, -124.0],
                [66.0, -124.0],
                [66.0, -118.0],
            ]
        ),
        name="step-lift",
        closed=False,
    )
    sweep = TaskPath(
        points=np.array(
            [
                [45.0, -120.0],
                [75.0, -120.0],
            ]
        ),
        name="sweep-open",
        closed=False,
    )
    triangle = TaskPath(
        points=np.array(
            [
                [54.0, -112.0],
                [66.0, -112.0],
                [60.0, -124.0],
            ]
        ),
        name="triangle-closed",
        closed=True,
    )
    return [square, step, sweep, triangle]


# --------------------------------------------------------------------------
# Shared per-sample helpers
# --------------------------------------------------------------------------


def sample_progress(report: PathEvalReport) -> np.ndarray:
    """Normalized cumulative arc length along the resampled path.

    The progress runs from 0 on the first sample to 1 on the last one, and
    never decreases.

    Parameters
    ----------
    report : PathEvalReport
        The evaluated report. Its ``p_target`` holds the resampled targets.

    Returns
    -------
    (N,) float64
        The progress per sample. An empty array for an empty report.
    """
    targets = np.asarray(report.p_target, dtype=np.float64)
    count = int(targets.shape[0])
    if count == 0:
        return np.zeros(0, dtype=np.float64)
    if count == 1:
        return np.array([0.0], dtype=np.float64)

    steps = np.hypot(np.diff(targets[:, 0]), np.diff(targets[:, 1]))
    cumulative = np.concatenate(([0.0], np.cumsum(steps)))
    total = float(cumulative[-1])
    if total <= 0.0:
        progress = np.zeros(count, dtype=np.float64)
    else:
        progress = cumulative / total
    progress[-1] = 1.0
    return progress


def _is_report_like(candidate: Any) -> bool:
    """True when an object carries the fields of an evaluation report.

    The advanced engine of Task 06 produces its own report type, so the
    exporter asks for the fields it needs instead of for one exact class.

    Parameters
    ----------
    candidate : Any
        The object to inspect.

    Returns
    -------
    bool
        True when the object looks like an evaluation report.
    """
    return (
        candidate is not None
        and hasattr(candidate, "n_samples")
        and hasattr(candidate, "valid")
        and hasattr(candidate, "q")
        and hasattr(candidate, "p_target")
    )


def _as_report(result: Any) -> PathEvalReport:
    """Return the evaluation report carried by a result.

    Parameters
    ----------
    result : OptimizationResult or PathEvalReport
        The object to read.

    Returns
    -------
    PathEvalReport
        The evaluation report.
    """
    report = getattr(result, "report", None)
    if _is_report_like(report):
        return report
    if _is_report_like(result):
        return result
    raise TypeError(
        f"expected an OptimizationResult or a PathEvalReport, got "
        f"{type(result).__name__}"
    )


def _as_optimization(result: Any) -> OptimizationResult | None:
    """Return the optimization result when one was supplied.

    Parameters
    ----------
    result : OptimizationResult or PathEvalReport
        The object to read.

    Returns
    -------
    OptimizationResult or None
        The optimization result, or None when a bare report was supplied.
    """
    if isinstance(result, OptimizationResult):
        return result
    return None


def _json_safe(value: Any) -> Any:
    """Convert a value into something strict JSON accepts.

    Non-finite floats become ``null``, NumPy scalars become Python scalars,
    and containers are converted element by element.

    Parameters
    ----------
    value : Any
        The value to convert.

    Returns
    -------
    Any
        A value that ``json.dump(..., allow_nan=False)`` accepts.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, str):
        return value
    return str(value)


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def _packaging_payload(
    box: PackagingBox | None,
    mount: MotorMount | None,
    packaged_report: PackagedReport | None,
) -> dict[str, Any] | None:
    """The packaging section of the JSON payload.

    Parameters
    ----------
    box : PackagingBox or None
        The packaging box. None leaves the section out.
    mount : MotorMount or None
        The chassis motor placement inside the box.
    packaged_report : PackagedReport or None
        The envelope verdict, when one was produced.

    Returns
    -------
    dict[str, Any] or None
        The section, or None when no box was supplied.
    """
    if box is None:
        return None
    payload: dict[str, Any] = {
        "width_mm": float(box.width_mm),
        "height_mm": float(box.height_mm),
        "wall_clearance_mm": float(box.wall_clearance_mm),
        "safe_box_mm": [
            float(box.x_min),
            float(box.x_max),
            float(box.y_min),
            float(box.y_max),
        ],
        "cell_mm": [float(box.cell_width_mm), float(box.cell_height_mm)],
        "grid_label": box.grid_label,
        "box_is_valid": bool(box.is_valid),
    }
    if mount is not None:
        payload["motor_a_mm"] = [float(mount.motor_a[0]), float(mount.motor_a[1])]
        payload["motor_b_mm"] = [float(mount.motor_b[0]), float(mount.motor_b[1])]
        payload["base_spacing_mm"] = float(mount.distance)
    if packaged_report is not None:
        payload["envelope_violation_mm"] = float(packaged_report.envelope_violation)
        payload["envelope_ok"] = not packaged_report.out_of_box
        payload["feasible"] = bool(packaged_report.feasible)
        payload["rejection_reasons"] = list(packaged_report.rejection_reasons)
        payload["violations"] = {
            str(key): float(value) for key, value in packaged_report.violations.items()
        }
    return payload


def _extended_payload(
    extended_report: Any = None,
    tolerance_report: Any = None,
) -> dict[str, Any] | None:
    """The advanced-leg section of the JSON payload.

    Parameters
    ----------
    extended_report : ExtendedDualReport or None
        The verdict of the advanced engine, when it was used.
    tolerance_report : ToleranceReport or None
        The fabrication-tolerance check, when one was run.

    Returns
    -------
    dict[str, Any] or None
        The section, or None when the advanced engine was not used.
    """
    if extended_report is None:
        return None
    report_a = extended_report.report_a
    params = report_a.params
    payload: dict[str, Any] = {
        "design": {
            "d_mm": float(params.d),
            "a_l_mm": float(params.a_l),
            "b_l_mm": float(params.b_l),
            "a_r_mm": float(params.a_r),
            "b_r_mm": float(params.b_r),
            "toe_length_mm": float(params.toe_length_mm),
            "toe_angle_deg": float(params.toe_angle_deg),
            "b_eff_mm": float(params.b_eff),
        },
        "total_length_mm": float(extended_report.length),
        "dual_path": extended_report.report_b is not None,
        "paths": [
            {
                "name": str(report.path_name),
                "feasible": bool(report.feasible),
                "rejection_reasons": list(report.rejection_reasons),
                "obs_mu1_min": float(report.obs_mu1_min),
                "obs_mu2_min": float(report.obs_mu2_min),
            }
            for report in extended_report.reports
        ],
        "ground_guard": {
            "enabled": bool(report_a.ground_guard_enabled),
            "clearance_mm": float(report_a.ground_clearance_mm),
            "violation_mm": float(extended_report.violations.get("ground", 0.0)),
        },
        "envelope_violation_mm": float(
            extended_report.violations.get("envelope", 0.0)
        ),
    }
    if tolerance_report is not None:
        payload["tolerance"] = {
            "tol_mm": float(tolerance_report.tol_mm),
            "pass_count": int(tolerance_report.tol_pass_count),
            "total_count": int(tolerance_report.tol_total_count),
            "pass_ratio": float(tolerance_report.tol_pass_ratio),
            "worst_margin": float(tolerance_report.tol_worst_margin),
        }
    return payload


def result_to_dict(
    result: Any,
    box: PackagingBox | None = None,
    mount: MotorMount | None = None,
    packaged_report: PackagedReport | None = None,
    extended_report: Any = None,
    tolerance_report: Any = None,
) -> dict[str, Any]:
    """Build the JSON payload of an optimization result.

    The payload holds the design vector, the objective, both verdicts, the
    feasibility flag, the sorted rejection reasons, the violation terms, the
    runtime, the evaluation count, the reconstruction residuals, the observed
    margins, the per-seed summary, and the per-sample motion data. Angles are
    in degrees. Non-finite numbers become ``null``. When a packaging box is
    supplied the payload carries a ``"packaging"`` section with the box
    dimensions, the wall clearance, the motor placement, and the envelope
    verdict.

    Parameters
    ----------
    result : OptimizationResult or PathEvalReport
        The result to describe. A bare report carries no design vector, so
        the design fields are ``null``.
    box : PackagingBox or None
        The packaging box, when the design was checked against one.
    mount : MotorMount or None
        The chassis motor placement inside the box.
    packaged_report : PackagedReport or None
        The envelope verdict of the design.

    Returns
    -------
    dict[str, Any]
        The payload, ready for ``json.dump``.
    """
    optimization = _as_optimization(result)
    report = _as_report(result)
    progress = sample_progress(report)

    q = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(report.p, dtype=np.float64).reshape(-1, 2)
    targets = np.asarray(report.p_target, dtype=np.float64).reshape(-1, 2)
    mu1 = np.asarray(report.mu1, dtype=np.float64).reshape(-1)
    mu2 = np.asarray(report.mu2, dtype=np.float64).reshape(-1)
    valid = np.asarray(report.valid, dtype=bool).reshape(-1)
    sigma_fk = np.asarray(report.sigma_fk, dtype=np.int8).reshape(-1)
    count = report.n_samples

    q1_deg = np.degrees(q[:, 0]) if count else np.zeros(0, dtype=np.float64)
    q2_deg = np.degrees(q[:, 1]) if count else np.zeros(0, dtype=np.float64)

    samples: list[dict[str, Any]] = []
    for index in range(count):
        samples.append(
            {
                "index": index,
                "progress": float(progress[index]),
                "q1_deg": float(q1_deg[index]),
                "q2_deg": float(q2_deg[index]),
                "foot_x_mm": float(p[index, 0]),
                "foot_y_mm": float(p[index, 1]),
                "target_x_mm": float(targets[index, 0]),
                "target_y_mm": float(targets[index, 1]),
                "mu1": float(mu1[index]),
                "mu2": float(mu2[index]),
                "valid": bool(valid[index]),
                "sigma_fk": int(sigma_fk[index]),
            }
        )

    payload: dict[str, Any] = {
        "schema": "five-bar/optimization-result/1",
        "design": None,
        "design_vector": None,
        "length_mm": float(report.length),
        "objective": float(report.objective),
        "penalty": float(report.penalty),
        "feasible": bool(report.feasible),
        "found_feasible": bool(report.feasible),
        "verified_feasible": bool(report.feasible),
        "success": bool(report.feasible),
        "rejection_reasons": list(report.rejection_reasons),
        "violations": {str(k): float(v) for k, v in report.violations.items()},
        "runtime_s": 0.0,
        "n_evaluations": 0,
        "max_fk_residual": float(report.max_fk_residual),
        "max_loop_residual": float(report.max_loop_residual),
        "obs_mu1_min": float(report.obs_mu1_min),
        "obs_mu2_min": float(report.obs_mu2_min),
        "max_step_deg": float(report.max_step_deg),
        "boundary_step_deg": (
            None if report.boundary_step_deg is None else float(report.boundary_step_deg)
        ),
        "n_samples": int(count),
        "n_valid": int(report.n_valid),
        "angle_unit": "degrees",
        "seeds": [],
        "seed_summary": [],
        "baseline": None,
        "improvement": None,
        "q1_deg": [float(value) for value in q1_deg],
        "q2_deg": [float(value) for value in q2_deg],
        "samples": samples,
    }

    packaging = _packaging_payload(box, mount, packaged_report)
    if packaging is not None:
        payload["packaging"] = packaging

    extended = _extended_payload(extended_report, tolerance_report)
    if extended is not None:
        payload["extended"] = extended
        payload["design"] = extended["design"]

    if optimization is not None:
        x = np.asarray(optimization.x, dtype=np.float64).reshape(-1)
        payload["design"] = {
            "d_mm": float(x[0]) if x.size > 0 else None,
            "a_mm": float(x[1]) if x.size > 1 else None,
            "b_mm": float(x[2]) if x.size > 2 else None,
        }
        payload["design_vector"] = [float(value) for value in x]
        payload["found_feasible"] = bool(optimization.found_feasible)
        payload["verified_feasible"] = bool(optimization.verified_feasible)
        payload["success"] = bool(optimization.success)
        payload["runtime_s"] = float(optimization.runtime_s)
        payload["n_evaluations"] = int(optimization.n_evaluations)

        seeds = [int(value) for value in np.asarray(optimization.seeds).reshape(-1)]
        best_x = np.asarray(optimization.seed_best_x, dtype=np.float64).reshape(-1, 3)
        best_objective = np.asarray(
            optimization.seed_best_objective, dtype=np.float64
        ).reshape(-1)
        seed_feasible = np.asarray(optimization.seed_feasible, dtype=bool).reshape(-1)
        payload["seeds"] = seeds
        summary: list[dict[str, Any]] = []
        for index, seed in enumerate(seeds):
            summary.append(
                {
                    "seed": seed,
                    "best_design": [float(value) for value in best_x[index]],
                    "objective": float(best_objective[index]),
                    "feasible": bool(seed_feasible[index]),
                }
            )
        payload["seed_summary"] = summary

        if optimization.baseline_x is not None:
            baseline_x = np.asarray(optimization.baseline_x, dtype=np.float64).reshape(-1)
            payload["baseline"] = {
                "design": [float(value) for value in baseline_x],
                "objective": (
                    None
                    if optimization.baseline_objective is None
                    else float(optimization.baseline_objective)
                ),
            }
        if optimization.improvement is not None:
            payload["improvement"] = float(optimization.improvement)

    return _json_safe(payload)


def export_json(
    result: Any,
    path: str | Path,
    box: PackagingBox | None = None,
    mount: MotorMount | None = None,
    packaged_report: PackagedReport | None = None,
    extended_report: Any = None,
    tolerance_report: Any = None,
) -> Path:
    """Write an optimization result as standard JSON.

    Angles go out in degrees, and every non-finite number becomes ``null``.
    When a packaging box is supplied the file carries the box dimensions,
    the wall clearance, the motor placement, and the envelope verdict.

    Parameters
    ----------
    result : OptimizationResult or PathEvalReport
        The result to write.
    path : str or Path
        The target file. Missing parent directories are created.
    box : PackagingBox or None
        The packaging box, when the design was checked against one.
    mount : MotorMount or None
        The chassis motor placement inside the box.
    packaged_report : PackagedReport or None
        The envelope verdict of the design.

    Returns
    -------
    Path
        The file that was written.
    """
    payload = result_to_dict(
        result,
        box=box,
        mount=mount,
        packaged_report=packaged_report,
        extended_report=extended_report,
        tolerance_report=tolerance_report,
    )
    file_path = Path(path)
    if file_path.parent != Path(""):
        file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return file_path


def _csv_number(value: Any) -> str:
    """Format a number for the CSV export.

    Parameters
    ----------
    value : Any
        The number to format.

    Returns
    -------
    str
        The text form. The representation round-trips exactly.
    """
    number = float(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0.0 else "-inf"
    return repr(number)


def export_csv(result: Any, path: str | Path) -> Path:
    """Write the per-sample motion data as CSV.

    The file holds one row per sample with the columns ``progress``,
    ``q1_deg``, ``q2_deg``, ``foot_x_mm``, ``foot_y_mm``, ``mu1``, and
    ``mu2``. Angles are in degrees and the progress runs from 0 to 1.

    Parameters
    ----------
    result : OptimizationResult or PathEvalReport
        The result whose report holds the samples.
    path : str or Path
        The target file. Missing parent directories are created.

    Returns
    -------
    Path
        The file that was written.
    """
    report = _as_report(result)
    progress = sample_progress(report)

    q = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(report.p, dtype=np.float64).reshape(-1, 2)
    mu1 = np.asarray(report.mu1, dtype=np.float64).reshape(-1)
    mu2 = np.asarray(report.mu2, dtype=np.float64).reshape(-1)

    # The rigid toe extension adds two columns, so the toe tip of every
    # sample travels with the motion.
    raw_toe = getattr(report, "toe", None)
    toe = (
        np.asarray(raw_toe, dtype=np.float64).reshape(-1, 2)
        if raw_toe is not None
        else None
    )
    header = CSV_HEADER + (",toe_x_mm,toe_y_mm" if toe is not None else "")

    file_path = Path(path)
    if file_path.parent != Path(""):
        file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(header + "\n")
        for index in range(report.n_samples):
            cells = [
                _csv_number(progress[index]),
                _csv_number(np.degrees(q[index, 0])),
                _csv_number(np.degrees(q[index, 1])),
                _csv_number(p[index, 0]),
                _csv_number(p[index, 1]),
                _csv_number(mu1[index]),
                _csv_number(mu2[index]),
            ]
            if toe is not None:
                cells.append(_csv_number(toe[index, 0]))
                cells.append(_csv_number(toe[index, 1]))
            handle.write(",".join(cells) + "\n")
    return file_path


def read_motion_csv(path: str | Path) -> dict[str, list[float]]:
    """Read a motion CSV written by :func:`export_csv`.

    Parameters
    ----------
    path : str or Path
        The CSV file to read.

    Returns
    -------
    dict[str, list[float]]
        One list of floats per column, keyed by the column name.

    Raises
    ------
    ValueError
        When a row does not hold the same number of cells as the header.
    """
    file_path = Path(path)
    with file_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))

    if not rows:
        raise ValueError(f"{file_path}: the file is empty")

    header = [cell.strip() for cell in rows[0]]
    columns: dict[str, list[float]] = {name: [] for name in header}
    for index, raw in enumerate(rows[1:], start=2):
        cells = [cell.strip() for cell in raw]
        if not cells or all(cell == "" for cell in cells):
            continue
        if len(cells) != len(header):
            raise ValueError(
                f"{file_path}: line {index} holds {len(cells)} cells, "
                f"the header holds {len(header)}"
            )
        for name, cell in zip(header, cells):
            columns[name].append(float(cell))
    return columns

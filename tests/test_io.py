"""Task 04 import and export gates for the five-bar application.

One test per gate listed in tasks/task_04_ui_app.md. Every assertion names a
concrete quantity, so a stubbed exporter cannot pass.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from five_bar.evaluator import evaluate_design
from five_bar.io import (
    CSV_HEADER,
    export_csv,
    export_json,
    load_path,
    load_path_points,
    read_motion_csv,
    sample_paths,
)
from five_bar.types import EvalConfig, MechanismParams, OptimizationResult, TaskPath

# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

#: The closed 12 mm square stepping path of the task file.
SQUARE = TaskPath(
    points=np.array(
        [
            [54.0, -124.0],
            [66.0, -124.0],
            [66.0, -112.0],
            [54.0, -112.0],
        ]
    ),
    name="square",
    closed=True,
)

#: A design that already satisfies the square path.
REFERENCE = MechanismParams(d=120.0, a=90.0, b=60.0)

#: A design that cannot reach the square path at all.
INFEASIBLE = MechanismParams(d=60.0, a=40.0, b=20.0)

CONFIG = EvalConfig()


@pytest.fixture(scope="module")
def reference_report():
    """The evaluation of the reference design on the square path."""
    return evaluate_design(REFERENCE, SQUARE, CONFIG)


@pytest.fixture(scope="module")
def feasible_result(reference_report):
    """A finished optimization result of a feasible design."""
    return OptimizationResult(
        success=True,
        found_feasible=True,
        verified_feasible=True,
        x=REFERENCE.as_array(),
        objective=float(reference_report.objective),
        report=reference_report,
        verified_report=reference_report,
        n_evaluations=128,
        runtime_s=1.25,
        seeds=np.array([0, 1], dtype=np.int64),
        seed_best_x=np.array(
            [[120.0, 90.0, 60.0], [np.nan, np.nan, np.nan]], dtype=np.float64
        ),
        seed_best_objective=np.array([300.0, np.nan], dtype=np.float64),
        seed_feasible=np.array([True, False], dtype=bool),
        baseline_x=np.array([200.0, 150.0, 100.0], dtype=np.float64),
        baseline_objective=500.0,
        improvement=200.0,
    )


@pytest.fixture(scope="module")
def infeasible_result():
    """A finished optimization result that found no feasible design."""
    report = evaluate_design(INFEASIBLE, SQUARE, CONFIG)
    return OptimizationResult(
        success=False,
        found_feasible=False,
        verified_feasible=False,
        x=INFEASIBLE.as_array(),
        objective=float(report.objective),
        report=report,
        verified_report=report,
        n_evaluations=64,
        runtime_s=0.5,
        seeds=np.array([0], dtype=np.int64),
        seed_best_x=np.full((1, 3), np.nan, dtype=np.float64),
        seed_best_objective=np.array([np.nan], dtype=np.float64),
        seed_feasible=np.array([False], dtype=bool),
    )


def _all_keys(payload):
    """Every key of a JSON payload, recursively.

    Parameters
    ----------
    payload : object
        The decoded JSON.

    Returns
    -------
    set[str]
        The key names.
    """
    found: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            found.add(key)
            found |= _all_keys(value)
    elif isinstance(payload, list):
        for item in payload:
            found |= _all_keys(item)
    return found


# --------------------------------------------------------------------------
# Path import
# --------------------------------------------------------------------------


def test_load_path_reads_a_two_column_csv(tmp_path: Path) -> None:
    source = tmp_path / "path.csv"
    source.write_text(
        "0.0,0.0\n10.0,0.0\n20.0,5.0\n30.0,5.0\n40.0,0.0\n", encoding="utf-8"
    )

    path = load_path(source)

    assert path.points.shape == (5, 2)
    assert np.allclose(
        path.points,
        np.array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [20.0, 5.0],
                [30.0, 5.0],
                [40.0, 0.0],
            ]
        ),
        rtol=0.0,
        atol=1e-12,
    )


def test_load_path_skips_a_header_row(tmp_path: Path) -> None:
    source = tmp_path / "path.csv"
    source.write_text("x,y\n0.0,0.0\n10.0,0.0\n20.0,5.0\n", encoding="utf-8")

    path = load_path(source)

    assert path.points.shape == (3, 2)
    assert np.allclose(path.points[0], np.array([0.0, 0.0]), rtol=0.0, atol=1e-12)
    assert np.allclose(path.points[-1], np.array([20.0, 5.0]), rtol=0.0, atol=1e-12)


def test_load_path_rejects_a_malformed_row(tmp_path: Path) -> None:
    source = tmp_path / "path.csv"
    source.write_text("0.0,0.0\n10.0,0.0\n20.0\n30.0,0.0\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        load_path(source)

    assert "line 3" in str(excinfo.value)


def test_load_path_rejects_non_finite_values(tmp_path: Path) -> None:
    source = tmp_path / "path.csv"
    source.write_text("0.0,0.0\n10.0,0.0\nnan,0.0\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        load_path(source)

    assert "line 3" in str(excinfo.value)


def test_load_path_requires_two_points(tmp_path: Path) -> None:
    source = tmp_path / "path.csv"
    source.write_text("0.0,0.0\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_path(source)

    # The in-memory loader holds the same contract.
    path = load_path_points([(0.0, 0.0), (10.0, 0.0)], name="inline", closed=True)
    assert path.name == "inline"
    assert path.closed is True
    assert path.points.shape == (2, 2)

    with pytest.raises(ValueError):
        load_path_points([(0.0, 0.0)], name="one")
    with pytest.raises(ValueError):
        load_path_points([(0.0, 0.0), (float("nan"), 0.0)], name="nan")


def test_sample_paths_provide_open_and_closed_examples() -> None:
    paths = sample_paths()

    assert len(paths) >= 2
    assert all(isinstance(path, TaskPath) for path in paths)
    assert any(path.closed for path in paths)
    assert any(not path.closed for path in paths)
    assert all(path.n_points >= 2 for path in paths)
    assert len({path.name for path in paths}) == len(paths)


# --------------------------------------------------------------------------
# JSON export
# --------------------------------------------------------------------------


def test_export_json_uses_degrees(tmp_path: Path, feasible_result, reference_report) -> None:
    target = tmp_path / "result.json"

    written = export_json(feasible_result, target)
    payload = json.loads(written.read_text(encoding="utf-8"))

    expected = np.degrees(np.asarray(reference_report.q, dtype=np.float64))
    assert len(payload["q1_deg"]) == expected.shape[0]
    for got, want in zip(payload["q1_deg"], expected[:, 0]):
        assert abs(got - want) <= 1e-9
    for got, want in zip(payload["q2_deg"], expected[:, 1]):
        assert abs(got - want) <= 1e-9

    keys = _all_keys(payload)
    assert "q1_deg" in keys
    assert "q2_deg" in keys
    # No key carries the joint angles in radians.
    for forbidden in ("q", "q1", "q2", "q_rad", "q1_rad", "q2_rad", "angles_rad"):
        assert forbidden not in keys


def test_export_json_records_both_verdicts(tmp_path: Path, feasible_result) -> None:
    target = tmp_path / "result.json"

    payload = json.loads(export_json(feasible_result, target).read_text(encoding="utf-8"))

    assert payload["found_feasible"] is True
    assert payload["verified_feasible"] is True
    assert payload["success"] is True
    assert payload["feasible"] is True


def test_export_json_records_runtime_and_residuals(
    tmp_path: Path, feasible_result, reference_report
) -> None:
    target = tmp_path / "result.json"

    payload = json.loads(export_json(feasible_result, target).read_text(encoding="utf-8"))

    assert payload["runtime_s"] == feasible_result.runtime_s
    assert payload["n_evaluations"] == feasible_result.n_evaluations
    assert abs(payload["max_fk_residual"] - reference_report.max_fk_residual) <= 1e-15
    assert (
        abs(payload["max_loop_residual"] - reference_report.max_loop_residual) <= 1e-15
    )
    assert payload["obs_mu1_min"] == pytest.approx(reference_report.obs_mu1_min)
    assert payload["obs_mu2_min"] == pytest.approx(reference_report.obs_mu2_min)


def test_export_json_records_the_per_seed_summary(
    tmp_path: Path, feasible_result
) -> None:
    target = tmp_path / "result.json"

    payload = json.loads(export_json(feasible_result, target).read_text(encoding="utf-8"))

    assert payload["seeds"] == [0, 1]
    summary = payload["seed_summary"]
    assert len(summary) == 2
    assert summary[0]["seed"] == 0
    assert summary[0]["feasible"] is True
    assert summary[0]["best_design"] == [120.0, 90.0, 60.0]
    assert summary[0]["objective"] == pytest.approx(300.0)
    assert summary[1]["seed"] == 1
    assert summary[1]["feasible"] is False
    # A seed without a feasible design has no finite design to report.
    assert summary[1]["best_design"] == [None, None, None]


def test_export_json_records_the_failure_diagnostics(
    tmp_path: Path, infeasible_result
) -> None:
    target = tmp_path / "failure.json"

    payload = json.loads(export_json(infeasible_result, target).read_text(encoding="utf-8"))

    assert payload["found_feasible"] is False
    assert payload["verified_feasible"] is False
    assert payload["success"] is False
    assert payload["rejection_reasons"]
    assert set(payload["rejection_reasons"]) <= {
        "bounds",
        "continuity",
        "degenerate",
        "limits",
        "margin",
        "mode",
        "reach",
        "residual",
    }
    assert payload["violations"]
    assert all(value >= 0.0 for value in payload["violations"].values())
    assert len(payload["design_vector"]) == 3
    assert all(math.isfinite(value) for value in payload["design_vector"])


def test_export_json_writes_null_for_non_finite_values(
    tmp_path: Path, infeasible_result
) -> None:
    target = tmp_path / "failure.json"

    written = export_json(infeasible_result, target)
    text = written.read_text(encoding="utf-8")

    # The report of an unreachable design carries NaN observations.
    assert math.isnan(infeasible_result.report.obs_mu1_min)
    assert math.isnan(infeasible_result.report.max_fk_residual)

    payload = json.loads(text)
    assert payload["obs_mu1_min"] is None
    assert payload["obs_mu2_min"] is None
    assert payload["max_fk_residual"] is None
    assert payload["max_loop_residual"] is None
    assert "NaN" not in text
    assert "Infinity" not in text


# --------------------------------------------------------------------------
# CSV export
# --------------------------------------------------------------------------


def test_export_csv_has_the_expected_header(tmp_path: Path, feasible_result) -> None:
    target = tmp_path / "motion.csv"

    written = export_csv(feasible_result, target)
    lines = written.read_text(encoding="utf-8").splitlines()

    assert lines[0] == "progress,q1_deg,q2_deg,foot_x_mm,foot_y_mm,mu1,mu2"
    assert CSV_HEADER == "progress,q1_deg,q2_deg,foot_x_mm,foot_y_mm,mu1,mu2"


def test_export_csv_row_count_matches_the_report(
    tmp_path: Path, feasible_result, reference_report
) -> None:
    target = tmp_path / "motion.csv"

    written = export_csv(feasible_result, target)
    lines = written.read_text(encoding="utf-8").splitlines()

    assert reference_report.n_samples == 10
    assert len(lines) - 1 == reference_report.n_samples


def test_export_csv_progress_runs_from_zero_to_one(
    tmp_path: Path, feasible_result
) -> None:
    target = tmp_path / "motion.csv"

    written = export_csv(feasible_result, target)
    columns = read_motion_csv(written)
    progress = columns["progress"]

    assert abs(progress[0] - 0.0) <= 1e-12
    assert abs(progress[-1] - 1.0) <= 1e-12
    steps = np.diff(np.asarray(progress, dtype=np.float64))
    assert np.all(steps >= -1e-12)
    assert np.all(steps > 0.0)


def test_export_csv_angles_match_the_report(
    tmp_path: Path, feasible_result, reference_report
) -> None:
    target = tmp_path / "motion.csv"

    written = export_csv(feasible_result, target)
    columns = read_motion_csv(written)

    expected = float(np.degrees(reference_report.q[0, 0]))
    assert abs(expected - (-87.041005508)) <= 1e-9
    assert abs(columns["q1_deg"][0] - expected) <= 1e-9
    assert abs(columns["q2_deg"][0] - float(np.degrees(reference_report.q[0, 1]))) <= 1e-9


def test_export_round_trips_through_the_reader(
    tmp_path: Path, feasible_result, reference_report
) -> None:
    target = tmp_path / "motion.csv"

    written = export_csv(feasible_result, target)
    columns = read_motion_csv(written)

    angles = np.asarray(reference_report.q, dtype=np.float64)
    assert len(columns["q1_deg"]) == angles.shape[0]
    for index, (got1, got2) in enumerate(zip(columns["q1_deg"], columns["q2_deg"])):
        assert abs(got1 - float(np.degrees(angles[index, 0]))) <= 1e-9
        assert abs(got2 - float(np.degrees(angles[index, 1]))) <= 1e-9


def test_exports_return_the_written_path(tmp_path: Path, feasible_result) -> None:
    json_target = tmp_path / "result.json"
    csv_target = tmp_path / "motion.csv"

    written_json = export_json(feasible_result, json_target)
    written_csv = export_csv(feasible_result, csv_target)

    assert isinstance(written_json, Path)
    assert isinstance(written_csv, Path)
    assert written_json.exists()
    assert written_csv.exists()
    assert written_json.stat().st_size > 0
    assert written_csv.stat().st_size > 0
    assert written_json == json_target
    assert written_csv == csv_target

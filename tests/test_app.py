"""Task 04 GUI and end-to-end gates for the five-bar application.

The GUI gates run under ``QT_QPA_PLATFORM=offscreen``, so the window is built
without a display and never shown.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import five_bar  # noqa: E402
from five_bar import app as app_module  # noqa: E402
from five_bar import evaluator, kinematics, optimizer  # noqa: E402
from five_bar.app import MainWindow, build_animation_frames  # noqa: E402
from five_bar.evaluator import evaluate_design  # noqa: E402
from five_bar.io import (  # noqa: E402
    export_csv,
    export_json,
    read_motion_csv,
    sample_paths,
)
from five_bar.optimizer import optimize_design  # noqa: E402
from five_bar.types import EvalConfig, MechanismParams, TaskPath  # noqa: E402

#: The directory that holds the package, so a subprocess can import it.
SRC_DIR = Path(five_bar.__file__).resolve().parent.parent

#: A design that already satisfies the square path.
REFERENCE = MechanismParams(d=120.0, a=90.0, b=60.0)

#: A deliberately oversized but feasible design, used as the baseline.
OVERSIZED = MechanismParams(d=200.0, a=150.0, b=100.0)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def qt_app():
    """The one Qt application of the session."""
    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    return application


@pytest.fixture()
def window(qt_app):
    """A fresh application window."""
    instance = MainWindow()
    yield instance
    instance.close()


def _core_import_check(environment: dict[str, str]) -> subprocess.CompletedProcess:
    """Import the core modules in a fresh interpreter.

    Parameters
    ----------
    environment : dict[str, str]
        The environment of the child process.

    Returns
    -------
    subprocess.CompletedProcess
        The finished child process.
    """
    script = (
        "import sys\n"
        "import five_bar.types, five_bar.kinematics\n"
        "import five_bar.evaluator, five_bar.optimizer\n"
        "bad = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name.startswith('PySide6') or name.startswith('Qt')\n"
        ")\n"
        "print(bad)\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(SRC_DIR.parent),
    )


def _child_environment() -> dict[str, str]:
    """The environment of a child process that can import the package.

    Returns
    -------
    dict[str, str]
        The environment.
    """
    environment = dict(os.environ)
    existing = environment.get("PYTHONPATH", "")
    parts = [str(SRC_DIR)]
    if existing:
        parts.append(existing)
    environment["PYTHONPATH"] = os.pathsep.join(parts)
    return environment


# --------------------------------------------------------------------------
# Headless core stays headless
# --------------------------------------------------------------------------


def test_core_modules_do_not_import_qt() -> None:
    completed = _core_import_check(_child_environment())

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.strip() == "[]"


def test_core_modules_pass_without_a_display() -> None:
    environment = _child_environment()
    environment["QT_QPA_PLATFORM"] = "offscreen"

    completed = _core_import_check(environment)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.strip() == "[]"


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_imports_and_builds_offscreen(qt_app, monkeypatch) -> None:
    instance = MainWindow()
    try:
        assert instance.windowTitle()
        assert instance.analyze_button is not None
        assert instance.optimize_button is not None
        assert instance.export_json_button is not None
        assert instance.export_csv_button is not None

        # The search runs in a worker thread, so the window never freezes.
        seen_threads: list[int] = []
        real_optimize = app_module.optimize_design

        def spy(path, config, **kwargs):
            seen_threads.append(threading.get_ident())
            return real_optimize(path, config, **kwargs)

        monkeypatch.setattr(app_module, "optimize_design", spy)
        instance.seeds_spin.setValue(1)
        instance.max_iter_spin.setValue(1)
        instance.population_spin.setValue(3)
        instance.optimize_button.click()

        deadline = time.monotonic() + 60.0
        while instance._thread is not None and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.01)

        assert seen_threads, "the search never ran"
        assert seen_threads[0] != threading.get_ident(), (
            "the search must not run on the GUI thread"
        )
        assert instance._result is not None
    finally:
        instance.close()


@pytest.mark.gui
def test_gui_analyze_button_reports_a_verdict(window) -> None:
    # A design that cannot reach the path at all.
    window.d_spin.setValue(60.0)
    window.a_spin.setValue(40.0)
    window.b_spin.setValue(20.0)

    window.analyze_button.click()
    text = window.status_label.text()

    assert "INFEASIBLE" in text
    report = evaluate_design(
        MechanismParams(d=60.0, a=40.0, b=20.0),
        window.current_path(),
        window.current_config(),
    )
    assert report.rejection_reasons
    for reason in report.rejection_reasons:
        assert reason in text


@pytest.mark.gui
def test_gui_analyze_button_accepts_a_feasible_design(window) -> None:
    window.d_spin.setValue(120.0)
    window.a_spin.setValue(90.0)
    window.b_spin.setValue(60.0)

    window.analyze_button.click()
    text = window.status_label.text()

    assert "FEASIBLE" in text
    assert "INFEASIBLE" not in text
    assert "300.000" in text
    assert "rejection reasons: none" in text


@pytest.mark.gui
def test_gui_displays_angles_in_degrees(window) -> None:
    window.d_spin.setValue(120.0)
    window.a_spin.setValue(90.0)
    window.b_spin.setValue(60.0)

    window.analyze_button.click()
    text = window.angle_label.text()
    numbers = [float(value) for value in re.findall(r"-?\d+\.\d+", text)]

    report = window._analysis
    assert report is not None
    expected_deg = math.degrees(float(report.q[0, 0]))
    expected_rad = float(report.q[0, 0])
    assert any(abs(value - expected_deg) <= 1e-3 for value in numbers)
    # The radian value must not appear anywhere in the label.
    assert all(abs(value - expected_rad) > 1e-3 for value in numbers)


@pytest.mark.gui
def test_gui_exposes_the_bounds_inputs(window, monkeypatch) -> None:
    for box in (
        window.d_min_spin,
        window.d_max_spin,
        window.a_min_spin,
        window.a_max_spin,
        window.b_min_spin,
        window.b_max_spin,
    ):
        assert not box.isReadOnly()

    seen: list[EvalConfig] = []
    real_evaluate = app_module.evaluate_design

    def spy(params, path, config):
        seen.append(config)
        return real_evaluate(params, path, config)

    monkeypatch.setattr(app_module, "evaluate_design", spy)

    window.d_max_spin.setValue(300.0)
    assert window.current_config().d_bounds == (60.0, 300.0)

    window.analyze_button.click()
    assert seen
    assert seen[-1].d_bounds == (60.0, 300.0)


@pytest.mark.gui
def test_gui_exposes_the_closed_open_toggle(window, monkeypatch) -> None:
    seen: list[TaskPath] = []
    real_evaluate = app_module.evaluate_design

    def spy(params, path, config):
        seen.append(path)
        return real_evaluate(params, path, config)

    monkeypatch.setattr(app_module, "evaluate_design", spy)

    window.closed_check.setChecked(True)
    assert window.current_path().closed is True
    window.closed_check.setChecked(False)
    assert window.current_path().closed is False

    window.closed_check.setChecked(True)
    window.analyze_button.click()

    assert seen
    assert seen[-1].closed is True
    assert seen[-1].n_points == window.current_path().n_points


@pytest.mark.gui
def test_gui_export_writes_a_file(window, tmp_path) -> None:
    window.export_directory = tmp_path
    window.analyze_button.click()

    window.export_json_button.click()
    written = Path(window.export_path_edit.text())

    assert written.exists()
    assert written.stat().st_size > 0
    payload = json.loads(written.read_text(encoding="utf-8"))
    for key in (
        "design_vector",
        "found_feasible",
        "verified_feasible",
        "success",
        "rejection_reasons",
        "violations",
        "runtime_s",
        "max_fk_residual",
        "max_loop_residual",
        "seeds",
        "seed_summary",
        "samples",
    ):
        assert key in payload


@pytest.mark.gui
def test_gui_runs_the_core_not_its_own_math(window, monkeypatch) -> None:
    # The GUI calls the core functions, it does not reimplement them.
    assert app_module.evaluate_design is evaluator.evaluate_design
    assert app_module.optimize_design is optimizer.optimize_design
    assert app_module.forward_kinematics is kinematics.forward_kinematics

    calls: list[tuple] = []
    real_evaluate = app_module.evaluate_design

    def spy(params, path, config):
        calls.append((params, path, config))
        return real_evaluate(params, path, config)

    monkeypatch.setattr(app_module, "evaluate_design", spy)

    window.analyze_button.click()

    assert calls
    params, path, config = calls[-1]
    assert isinstance(params, MechanismParams)
    assert isinstance(path, TaskPath)
    assert isinstance(config, EvalConfig)


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------


def test_end_to_end_import_optimize_export(tmp_path) -> None:
    path = sample_paths()[0]
    config = EvalConfig(sample_spacing_mm=1.0)

    result = optimize_design(
        path, config, seeds=(0,), max_iterations=10, population_size=8
    )
    assert result.found_feasible is True
    assert result.verified_feasible is True

    json_target = tmp_path / "optimized.json"
    csv_target = tmp_path / "optimized.csv"
    payload = json.loads(
        export_json(result, json_target).read_text(encoding="utf-8")
    )
    columns = read_motion_csv(export_csv(result, csv_target))

    assert payload["found_feasible"] is True
    assert payload["verified_feasible"] is True
    assert payload["design_vector"] == pytest.approx(list(result.x))
    assert result.report is not None
    assert len(columns["progress"]) == result.report.n_samples


def test_end_to_end_reports_an_infeasible_task(tmp_path) -> None:
    unreachable = TaskPath(
        points=np.array([[400.0, -100.0], [400.0, -130.0]]), name="unreachable"
    )

    result = optimize_design(
        unreachable, EvalConfig(), seeds=(0,), max_iterations=5, population_size=5
    )
    assert result.found_feasible is False

    payload = json.loads(
        export_json(result, tmp_path / "failure.json").read_text(encoding="utf-8")
    )

    assert payload["found_feasible"] is False
    assert payload["verified_feasible"] is False
    assert payload["rejection_reasons"]
    assert payload["violations"]
    assert len(payload["design_vector"]) == 3
    assert all(math.isfinite(value) for value in payload["design_vector"])
    assert payload["design_vector"] == pytest.approx(list(result.x))


def test_end_to_end_exercises_the_animation() -> None:
    closed = sample_paths()[0]
    open_path = TaskPath(
        points=np.asarray(closed.points, dtype=np.float64), name="open-square", closed=False
    )

    for path in (closed, open_path):
        report = evaluate_design(REFERENCE, path, EvalConfig())
        frames = build_animation_frames(REFERENCE, report)

        assert len(frames) == report.n_samples
        for index, frame in enumerate(frames):
            assert frame.index == index
            assert frame.sigma_fk == int(report.sigma_fk[index])
            if not report.valid[index]:
                continue
            root = kinematics.forward_kinematics(
                report.q[index], REFERENCE, branch=int(report.sigma_fk[index])
            )
            assert root.p is not None
            # The animation follows the tracked branch, not the mirror root.
            assert np.allclose(frame.foot, root.p, rtol=0.0, atol=1e-9)
            assert np.allclose(frame.q, report.q[index], rtol=0.0, atol=1e-12)


@pytest.mark.gui
def test_end_to_end_compares_two_designs(tmp_path, window) -> None:
    path = sample_paths()[0]
    config = EvalConfig(sample_spacing_mm=1.0)

    result = optimize_design(
        path,
        config,
        seeds=(0,),
        max_iterations=10,
        population_size=8,
        baseline=OVERSIZED,
    )
    assert result.found_feasible is True

    payload = json.loads(
        export_json(result, tmp_path / "comparison.json").read_text(encoding="utf-8")
    )
    assert payload["baseline"] is not None
    assert payload["baseline"]["design"] == pytest.approx(list(OVERSIZED.as_array()))
    assert payload["design_vector"] == pytest.approx(list(result.x))

    # The comparison view of the window renders the two designs.
    window.d_spin.setValue(float(result.x[0]))
    window.a_spin.setValue(float(result.x[1]))
    window.b_spin.setValue(float(result.x[2]))
    window.baseline_d_spin.setValue(OVERSIZED.d)
    window.baseline_a_spin.setValue(OVERSIZED.a)
    window.baseline_b_spin.setValue(OVERSIZED.b)
    window.analyze_button.click()

    assert window.compare() is True
    assert window.comparison_page.layout().count() >= 1

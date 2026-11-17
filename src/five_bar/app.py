"""PySide6 desktop application for the five-bar dimensional optimizer.

The window is a thin shell around the headless core. Every number it shows
comes from :mod:`five_bar.evaluator`, :mod:`five_bar.optimizer`,
:mod:`five_bar.diagnostics`, or :mod:`five_bar.io`; the GUI never recomputes
kinematics itself. Angles are shown in degrees, and the conversion happens
here, at the GUI boundary.

The long optimization runs in a worker thread so the window stays responsive
while the search is going.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_API", "PySide6")

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .diagnostics import (
    plot_comparison,
    plot_margins,
    plot_mechanism,
    plot_penalties,
)
from .evaluator import evaluate_design
from .io import export_csv, export_json, load_path, sample_paths
from .kinematics import angle_diff, forward_kinematics
from .optimizer import optimize_design
from .types import (
    EvalConfig,
    MechanismParams,
    OptimizationResult,
    PathEvalReport,
    TaskPath,
    WORKING_MODES,
)

__all__ = [
    "AnimationFrame",
    "OptimizeWorker",
    "MainWindow",
    "build_animation_frames",
    "interpolate_frames",
    "run",
    "main",
]

#: Human readable names of the four working modes, keyed by their sign pair.
MODE_NAMES: dict[tuple[int, int], str] = {
    (-1, 1): "O outward (-1, +1)",
    (1, -1): "X inward (+1, -1)",
    (-1, -1): "<< left-left (-1, -1)",
    (1, 1): ">> right-right (+1, +1)",
}


# --------------------------------------------------------------------------
# Animation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AnimationFrame:
    """One pose of the mechanism along the evaluated path.

    Attributes
    ----------
    index : int
        Index of the sample in the report.
    progress : float
        Normalized arc length of the sample, from 0 to 1.
    q : (2,) float64
        The actuated angles in radians.
    q_deg : (2,) float64
        The same angles in degrees.
    knee_e, knee_f : (2,) float64
        The knee positions in mm.
    foot : (2,) float64
        The tracked foot position in mm.
    sigma_fk : int
        The tracked forward-kinematics branch label.
    valid : bool
        Whether the sample carried a tracked configuration.
    """

    index: int
    progress: float
    q: np.ndarray
    q_deg: np.ndarray
    knee_e: np.ndarray
    knee_f: np.ndarray
    foot: np.ndarray
    sigma_fk: int
    valid: bool


def build_animation_frames(
    params: MechanismParams,
    report: PathEvalReport,
) -> list[AnimationFrame]:
    """Build one animation frame per sample of an evaluated report.

    The frames follow the tracked forward-kinematics branch, so the drawn foot
    is the root the evaluator tracked rather than the mirror root.

    Parameters
    ----------
    params : MechanismParams
        Link dimensions of the evaluated design.
    report : PathEvalReport
        The evaluated report.

    Returns
    -------
    list[AnimationFrame]
        One frame per sample, in path order.
    """
    q = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(report.p, dtype=np.float64).reshape(-1, 2)
    sigma = np.asarray(report.sigma_fk, dtype=np.int8).reshape(-1)
    valid = np.asarray(report.valid, dtype=bool).reshape(-1)

    count = report.n_samples
    frames: list[AnimationFrame] = []
    for index in range(count):
        angles = q[index]
        knee_e = params.base_left + params.a * np.array(
            [np.cos(angles[0]), np.sin(angles[0])]
        )
        knee_f = params.base_right + params.a * np.array(
            [np.cos(angles[1]), np.sin(angles[1])]
        )
        foot = p[index]
        branch = int(sigma[index])
        if bool(valid[index]) and branch != 0:
            result = forward_kinematics(angles, params, branch=branch)
            if result.p is not None:
                foot = np.asarray(result.p, dtype=np.float64).reshape(2)
        frames.append(
            AnimationFrame(
                index=index,
                progress=float(index / max(count - 1, 1)),
                q=angles,
                q_deg=np.degrees(angles),
                knee_e=knee_e,
                knee_f=knee_f,
                foot=foot,
                sigma_fk=branch,
                valid=bool(valid[index]),
            )
        )
    return frames


def interpolate_frames(frames: list[AnimationFrame], phase: float) -> AnimationFrame:
    """Blend two neighbouring frames so the motion stays smooth.

    The joint angles are blended through their wrapped difference, so the
    motion never takes the short way round a branch cut.

    Parameters
    ----------
    frames : list[AnimationFrame]
        The frames to walk through.
    phase : float
        A position in ``[0, 1)`` along the whole sequence.

    Returns
    -------
    AnimationFrame
        The blended frame.

    Raises
    ------
    ValueError
        When the frame list is empty.
    """
    if not frames:
        raise ValueError("there are no frames to interpolate")

    count = len(frames)
    scaled = float(phase) * count
    lower = int(math.floor(scaled))
    fraction = scaled - lower
    first = frames[lower % count]
    second = frames[(lower + 1) % count]
    if not first.valid or not second.valid:
        return first

    difference = angle_diff(second.q, first.q)
    angles = first.q + fraction * difference
    return AnimationFrame(
        index=first.index,
        progress=first.progress + fraction * (second.progress - first.progress),
        q=angles,
        q_deg=np.degrees(angles),
        knee_e=first.knee_e + fraction * (second.knee_e - first.knee_e),
        knee_f=first.knee_f + fraction * (second.knee_f - first.knee_f),
        foot=first.foot + fraction * (second.foot - first.foot),
        sigma_fk=first.sigma_fk,
        valid=True,
    )


# --------------------------------------------------------------------------
# Worker thread
# --------------------------------------------------------------------------


class OptimizeWorker(QObject):
    """Runs ``optimize_design`` off the GUI thread.

    The worker owns no widgets. It reports the finished result through the
    ``finished`` signal and any failure through the ``failed`` signal.
    """

    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        path: TaskPath,
        config: EvalConfig,
        seeds: tuple[int, ...],
        max_iterations: int,
        population_size: int,
        baseline: MechanismParams | None = None,
    ) -> None:
        super().__init__()
        self._path = path
        self._config = config
        self._seeds = tuple(int(seed) for seed in seeds)
        self._max_iterations = int(max_iterations)
        self._population_size = int(population_size)
        self._baseline = baseline

    @Slot()
    def run(self) -> None:
        """Execute the search and publish its outcome."""
        try:
            result = optimize_design(
                self._path,
                self._config,
                seeds=self._seeds,
                max_iterations=self._max_iterations,
                population_size=self._population_size,
                baseline=self._baseline,
            )
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(result)


# --------------------------------------------------------------------------
# Window
# --------------------------------------------------------------------------


def _spin(
    minimum: float,
    maximum: float,
    value: float,
    decimals: int = 3,
    step: float = 1.0,
) -> QDoubleSpinBox:
    """Build a double spin box.

    Parameters
    ----------
    minimum, maximum : float
        The allowed range.
    value : float
        The initial value.
    decimals : int
        The number of decimals shown.
    step : float
        The single step.

    Returns
    -------
    QDoubleSpinBox
        The new spin box.
    """
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    return box


class MainWindow(QMainWindow):
    """The application window.

    The widgets carry stable attribute names so the whole surface of the
    application can be driven from a test without reaching into the layout.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Five-bar dimensional optimizer")
        self.resize(1200, 860)

        self._path: TaskPath = sample_paths()[0]
        self._analysis: PathEvalReport | None = None
        self._analysis_params: MechanismParams | None = None
        self._result: OptimizationResult | None = None
        self._baseline_report: PathEvalReport | None = None
        self._thread: QThread | None = None
        self._worker: OptimizeWorker | None = None
        self._frames: list[AnimationFrame] = []
        self._phase = 0.0

        #: Directory the export buttons write into.
        self.export_directory: Path = Path.cwd()

        self._build_task_panel()
        self._build_design_panel()
        self._build_bounds_panel()
        self._build_optimization_panel()
        self._build_export_panel()
        self._build_plot_area()
        self._build_status_area()
        self._assemble()
        self._sync_path_controls()

    # -- construction -------------------------------------------------------

    def _build_task_panel(self) -> None:
        """Build the task panel: example picker, import, open/closed toggle."""
        group = QGroupBox("Task path")
        layout = QFormLayout(group)

        self.path_combo = QComboBox()
        for path in sample_paths():
            self.path_combo.addItem(path.name, path)
        self.path_combo.currentIndexChanged.connect(self._on_example_changed)

        self.import_button = QPushButton("Import CSV...")
        self.import_button.clicked.connect(self._on_import_clicked)

        self.closed_check = QCheckBox("Closed path")
        self.closed_check.toggled.connect(self._on_closed_toggled)

        layout.addRow("built-in example", self.path_combo)
        layout.addRow("CSV file", self.import_button)
        layout.addRow("path type", self.closed_check)
        self.task_group = group

    def _build_design_panel(self) -> None:
        """Build the design panel: links, mode, limits, thresholds, spacing."""
        group = QGroupBox("Design")
        layout = QFormLayout(group)

        self.d_spin = _spin(1.0, 2000.0, 120.0)
        self.a_spin = _spin(1.0, 2000.0, 90.0)
        self.b_spin = _spin(1.0, 2000.0, 60.0)

        self.mode_combo = QComboBox()
        for mode in WORKING_MODES:
            self.mode_combo.addItem(MODE_NAMES[mode], mode)

        self.joint_limits_check = QCheckBox("Apply joint limits")
        self.joint_low_spin = _spin(-180.0, 180.0, -180.0, decimals=1, step=5.0)
        self.joint_high_spin = _spin(-180.0, 180.0, 180.0, decimals=1, step=5.0)
        self.joint_limits_check.toggled.connect(self._on_joint_limits_toggled)
        self.joint_low_spin.setEnabled(False)
        self.joint_high_spin.setEnabled(False)

        self.mu1_spin = _spin(0.0, 1.0, 0.05, decimals=4, step=0.01)
        self.mu2_spin = _spin(0.0, 1.0, 0.05, decimals=4, step=0.01)
        self.spacing_spin = _spin(0.1, 100.0, 5.0, decimals=3, step=1.0)

        layout.addRow("d [mm]", self.d_spin)
        layout.addRow("a [mm]", self.a_spin)
        layout.addRow("b [mm]", self.b_spin)
        layout.addRow("working mode", self.mode_combo)
        layout.addRow("joint limits", self.joint_limits_check)
        layout.addRow("limit low [deg]", self.joint_low_spin)
        layout.addRow("limit high [deg]", self.joint_high_spin)
        layout.addRow("mu1 threshold", self.mu1_spin)
        layout.addRow("mu2 threshold", self.mu2_spin)
        layout.addRow("sample spacing [mm]", self.spacing_spin)
        self.design_group = group

    def _build_bounds_panel(self) -> None:
        """Build the bounds panel: the editable search bounds of d, a, and b."""
        group = QGroupBox("Bounds")
        layout = QFormLayout(group)

        self.d_min_spin = _spin(1.0, 2000.0, 60.0)
        self.d_max_spin = _spin(1.0, 2000.0, 260.0)
        self.a_min_spin = _spin(1.0, 2000.0, 40.0)
        self.a_max_spin = _spin(1.0, 2000.0, 200.0)
        self.b_min_spin = _spin(1.0, 2000.0, 20.0)
        self.b_max_spin = _spin(1.0, 2000.0, 120.0)

        layout.addRow("d lower [mm]", self.d_min_spin)
        layout.addRow("d upper [mm]", self.d_max_spin)
        layout.addRow("a lower [mm]", self.a_min_spin)
        layout.addRow("a upper [mm]", self.a_max_spin)
        layout.addRow("b lower [mm]", self.b_min_spin)
        layout.addRow("b upper [mm]", self.b_max_spin)
        self.bounds_group = group

    def _build_optimization_panel(self) -> None:
        """Build the optimization panel: the budget, the buttons, the baseline."""
        group = QGroupBox("Optimization")
        layout = QFormLayout(group)

        self.seeds_spin = QSpinBox()
        self.seeds_spin.setRange(1, 64)
        self.seeds_spin.setValue(2)
        self.max_iter_spin = QSpinBox()
        self.max_iter_spin.setRange(1, 5000)
        self.max_iter_spin.setValue(30)
        self.population_spin = QSpinBox()
        self.population_spin.setRange(1, 200)
        self.population_spin.setValue(12)

        self.baseline_d_spin = _spin(1.0, 2000.0, 120.0)
        self.baseline_a_spin = _spin(1.0, 2000.0, 90.0)
        self.baseline_b_spin = _spin(1.0, 2000.0, 60.0)

        self.analyze_button = QPushButton("Analyze current design")
        self.analyze_button.clicked.connect(self._on_analyze_clicked)
        self.optimize_button = QPushButton("Optimize")
        self.optimize_button.clicked.connect(self._on_optimize_clicked)
        self.compare_button = QPushButton("Compare with baseline")
        self.compare_button.clicked.connect(self._on_compare_clicked)

        self.optimize_status = QLabel("idle")

        layout.addRow("seeds", self.seeds_spin)
        layout.addRow("generations", self.max_iter_spin)
        layout.addRow("population", self.population_spin)
        layout.addRow("baseline d [mm]", self.baseline_d_spin)
        layout.addRow("baseline a [mm]", self.baseline_a_spin)
        layout.addRow("baseline b [mm]", self.baseline_b_spin)
        layout.addRow(self.analyze_button)
        layout.addRow(self.optimize_button)
        layout.addRow(self.compare_button)
        layout.addRow("status", self.optimize_status)
        self.optimization_group = group

    def _build_export_panel(self) -> None:
        """Build the export panel: the export buttons and the last written path."""
        group = QGroupBox("Export")
        layout = QFormLayout(group)

        self.export_json_button = QPushButton("Export JSON")
        self.export_json_button.clicked.connect(self._on_export_json_clicked)
        self.export_csv_button = QPushButton("Export CSV")
        self.export_csv_button.clicked.connect(self._on_export_csv_clicked)
        self.export_path_edit = QLineEdit()
        self.export_path_edit.setReadOnly(True)

        layout.addRow(self.export_json_button)
        layout.addRow(self.export_csv_button)
        layout.addRow("last written", self.export_path_edit)
        self.export_group = group

    def _build_plot_area(self) -> None:
        """Build the tabbed plot area and the animation canvas."""
        self.plot_tabs = QTabWidget()
        self.mechanism_page = self._make_page()
        self.margins_page = self._make_page()
        self.violations_page = self._make_page()
        self.comparison_page = self._make_page()
        self.animation_page = self._make_page()

        self.plot_tabs.addTab(self.mechanism_page, "Mechanism")
        self.plot_tabs.addTab(self.margins_page, "Margins")
        self.plot_tabs.addTab(self.violations_page, "Violations")
        self.plot_tabs.addTab(self.comparison_page, "Comparison")
        self.plot_tabs.addTab(self.animation_page, "Animation")

        self.animation_view = _AnimationView(self.animation_page)
        self.animation_button = QPushButton("Play / pause")
        self.animation_button.clicked.connect(self._on_animation_clicked)
        self.animation_page.layout().addWidget(self.animation_button)

        self.animation_timer = QTimer(self)
        self.animation_timer.setInterval(40)
        self.animation_timer.timeout.connect(self._on_animation_tick)

    def _make_page(self) -> QWidget:
        """Build an empty tab page that can host a figure.

        Returns
        -------
        QWidget
            The page, with a vertical layout.
        """
        page = QWidget()
        page.setLayout(QVBoxLayout())
        return page

    def _build_status_area(self) -> None:
        """Build the status labels."""
        self.status_label = QLabel("no analysis yet")
        self.objective_label = QLabel("")
        self.reasons_label = QLabel("")
        self.margin_label = QLabel("")
        self.angle_label = QLabel("")
        self.residual_label = QLabel("")

    def _assemble(self) -> None:
        """Put the panels, the status labels, and the plot area together."""
        central = QWidget()
        outer = QHBoxLayout(central)

        left = QVBoxLayout()
        left.addWidget(self.task_group)
        left.addWidget(self.design_group)
        left.addWidget(self.bounds_group)
        left.addWidget(self.optimization_group)
        left.addWidget(self.export_group)

        status = QVBoxLayout()
        status.addWidget(self.status_label)
        status.addWidget(self.objective_label)
        status.addWidget(self.reasons_label)
        status.addWidget(self.margin_label)
        status.addWidget(self.residual_label)
        status.addWidget(self.angle_label)
        left.addLayout(status)
        left.addStretch(1)

        outer.addLayout(left, 0)
        outer.addWidget(self.plot_tabs, 1)
        self.setCentralWidget(central)

    # -- state --------------------------------------------------------------

    def _sync_path_controls(self) -> None:
        """Match the path controls to the path the window currently holds."""
        index = self.path_combo.findData(self._path)
        self.path_combo.blockSignals(True)
        if index >= 0:
            self.path_combo.setCurrentIndex(index)
        else:
            self.path_combo.addItem(self._path.name, self._path)
            self.path_combo.setCurrentIndex(self.path_combo.count() - 1)
        self.path_combo.blockSignals(False)
        self.closed_check.blockSignals(True)
        self.closed_check.setChecked(bool(self._path.closed))
        self.closed_check.blockSignals(False)

    def current_params(self) -> MechanismParams:
        """The link dimensions the window holds.

        Returns
        -------
        MechanismParams
            The design read from the three link inputs.
        """
        return MechanismParams(
            d=float(self.d_spin.value()),
            a=float(self.a_spin.value()),
            b=float(self.b_spin.value()),
        )

    def current_baseline_params(self) -> MechanismParams:
        """The baseline link dimensions the window holds.

        Returns
        -------
        MechanismParams
            The baseline design read from the baseline inputs.
        """
        return MechanismParams(
            d=float(self.baseline_d_spin.value()),
            a=float(self.baseline_a_spin.value()),
            b=float(self.baseline_b_spin.value()),
        )

    def current_path(self) -> TaskPath:
        """The task path with the current open or closed choice.

        Returns
        -------
        TaskPath
            The selected path, reopened or closed as the toggle says.
        """
        closed = bool(self.closed_check.isChecked())
        if bool(self._path.closed) == closed:
            return self._path
        return TaskPath(
            points=np.asarray(self._path.points, dtype=np.float64),
            name=self._path.name,
            closed=closed,
        )

    def current_config(self) -> EvalConfig:
        """The evaluation configuration the window holds.

        Returns
        -------
        EvalConfig
            The configuration built from the design and bounds panels.
        """
        joint_limits = None
        if self.joint_limits_check.isChecked():
            low = float(self.joint_low_spin.value())
            high = float(self.joint_high_spin.value())
            if not high > low:
                raise ValueError(
                    "the joint limit high value must be above the low value"
                )
            joint_limits = (math.radians(low), math.radians(high))
        return EvalConfig(
            mode=self.mode_combo.currentData(),
            d_bounds=(float(self.d_min_spin.value()), float(self.d_max_spin.value())),
            a_bounds=(float(self.a_min_spin.value()), float(self.a_max_spin.value())),
            b_bounds=(float(self.b_min_spin.value()), float(self.b_max_spin.value())),
            sample_spacing_mm=float(self.spacing_spin.value()),
            mu1_min=float(self.mu1_spin.value()),
            mu2_min=float(self.mu2_spin.value()),
            joint_limits_rad=joint_limits,
        )

    # -- actions ------------------------------------------------------------

    def analyze(self) -> PathEvalReport:
        """Evaluate the current design and show the verdict.

        Returns
        -------
        PathEvalReport
            The report produced by the core evaluator.
        """
        params = self.current_params()
        path = self.current_path()
        config = self.current_config()
        report = evaluate_design(params, path, config)
        self._analysis = report
        self._analysis_params = params
        self._show_report(report, params)
        self._refresh_plots(report, params, config)
        return report

    def optimize(self) -> None:
        """Start the search in the background thread."""
        if self._thread is not None:
            return
        path = self.current_path()
        config = self.current_config()
        baseline = self.current_baseline_params()

        worker = OptimizeWorker(
            path,
            config,
            seeds=tuple(range(self.seeds_spin.value())),
            max_iterations=self.max_iter_spin.value(),
            population_size=self.population_spin.value(),
            baseline=baseline,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_optimize_finished)
        worker.failed.connect(self._on_optimize_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)

        self._thread = thread
        self._worker = worker
        self.optimize_button.setEnabled(False)
        self.optimize_status.setText("optimizing ...")
        thread.start()

    def export_json(self) -> Path:
        """Write the current result as JSON.

        Returns
        -------
        Path
            The file that was written.
        """
        result = self._export_result()
        target = self.export_directory / f"{self._path.name}-design.json"
        written = export_json(result, target)
        self.export_path_edit.setText(str(written))
        return written

    def export_csv(self) -> Path:
        """Write the current result as CSV.

        Returns
        -------
        Path
            The file that was written.
        """
        result = self._export_result()
        target = self.export_directory / f"{self._path.name}-motion.csv"
        written = export_csv(result, target)
        self.export_path_edit.setText(str(written))
        return written

    def load_csv(self, path: str | Path, closed: bool = False) -> TaskPath:
        """Import a CSV task path into the window.

        Parameters
        ----------
        path : str or Path
            The CSV file.
        closed : bool
            True to treat the imported path as cyclic.

        Returns
        -------
        TaskPath
            The imported path.
        """
        task_path = load_path(path)
        if closed:
            task_path = TaskPath(
                points=np.asarray(task_path.points, dtype=np.float64),
                name=task_path.name,
                closed=True,
            )
        self._path = task_path
        self._sync_path_controls()
        return task_path

    # -- helpers ------------------------------------------------------------

    def closeEvent(self, event: Any) -> None:
        """Stop the animation and the background search before closing.

        Parameters
        ----------
        event : Any
            The close event.
        """
        self.animation_timer.stop()
        thread = self._thread
        if thread is not None:
            thread.quit()
            if not thread.wait(10000):
                # The search is still running. Detach the thread so it is not
                # destroyed together with the window.
                thread.setParent(None)
        super().closeEvent(event)

    def _export_result(self) -> OptimizationResult:
        """The result the export buttons write.

        Returns
        -------
        OptimizationResult
            The finished optimization result, or a result carrying the
            current analysis when no search has run yet.
        """
        if self._result is not None:
            return self._result
        if self._analysis is None:
            self.analyze()
        report = self._analysis
        params = self._analysis_params
        assert report is not None and params is not None
        return OptimizationResult(
            success=bool(report.feasible),
            found_feasible=bool(report.feasible),
            verified_feasible=bool(report.feasible),
            x=params.as_array(),
            objective=float(report.objective),
            report=report,
            verified_report=report,
            n_evaluations=1,
            runtime_s=0.0,
            seeds=np.zeros(0, dtype=np.int64),
            seed_best_x=np.zeros((0, 3), dtype=np.float64),
            seed_best_objective=np.zeros(0, dtype=np.float64),
            seed_feasible=np.zeros(0, dtype=bool),
        )

    def _show_report(self, report: PathEvalReport, params: MechanismParams) -> None:
        """Fill the status labels from a report.

        Parameters
        ----------
        report : PathEvalReport
            The report to show.
        params : MechanismParams
            The design the report belongs to.
        """
        reasons = (
            ", ".join(report.rejection_reasons) if report.rejection_reasons else "none"
        )
        verdict = "FEASIBLE" if report.feasible else "INFEASIBLE"
        self.status_label.setText(
            f"{verdict} | objective {report.objective:.3f} mm | "
            f"rejection reasons: {reasons}"
        )
        self.objective_label.setText(
            f"objective: {report.objective:.3f} mm   (moving links 2a+2b = "
            f"{report.length:.3f} mm)"
        )
        self.reasons_label.setText(f"rejection reasons: {reasons}")
        self.margin_label.setText(
            f"observed margins: mu1 = {report.obs_mu1_min:.6f}, "
            f"mu2 = {report.obs_mu2_min:.6f}"
        )
        self.residual_label.setText(
            f"residuals [mm]: fk = {report.max_fk_residual:.3e}, "
            f"loop = {report.max_loop_residual:.3e}"
        )
        self.angle_label.setText(self._angle_text(report, params))

    def _angle_text(self, report: PathEvalReport, params: MechanismParams) -> str:
        """The joint angles of a report, in degrees.

        Parameters
        ----------
        report : PathEvalReport
            The report to read.
        params : MechanismParams
            The design the report belongs to.

        Returns
        -------
        str
            The text shown in the angle label.
        """
        valid = np.asarray(report.valid, dtype=bool).reshape(-1)
        where = np.flatnonzero(valid)
        if where.size == 0:
            return "joint angles [deg]: no valid sample"
        angles = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)[int(where[0])]
        return (
            f"joint angles [deg]: q1 = {math.degrees(float(angles[0])):.3f}, "
            f"q2 = {math.degrees(float(angles[1])):.3f}"
        )

    def _refresh_plots(
        self,
        report: PathEvalReport,
        params: MechanismParams,
        config: EvalConfig,
    ) -> None:
        """Redraw the diagnostic figures.

        Parameters
        ----------
        report : PathEvalReport
            The report to draw.
        params : MechanismParams
            The design the report belongs to.
        config : EvalConfig
            The configuration the report was produced with.
        """
        valid = np.asarray(report.valid, dtype=bool).reshape(-1)
        where = np.flatnonzero(valid)
        index = int(where[0]) if where.size else 0
        angles = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
        foot = np.asarray(report.p, dtype=np.float64).reshape(-1, 2)
        if angles.size:
            mechanism = plot_mechanism(
                params, angles[index], foot[index], self.current_path()
            )
        else:
            mechanism = plot_mechanism(params, np.zeros(2), 1, self.current_path())
        self._show_figure(self.mechanism_page, mechanism)
        self._show_figure(self.margins_page, plot_margins(report, config))
        self._show_figure(self.violations_page, plot_penalties(report))
        self._frames = build_animation_frames(params, report)

    def _show_figure(self, page: QWidget, figure: Figure) -> None:
        """Put a figure into a tab page.

        Parameters
        ----------
        page : QWidget
            The page that hosts the figure.
        figure : Figure
            The figure to show.
        """
        layout = page.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        canvas = FigureCanvasQTAgg(figure)
        canvas.setParent(page)
        layout.addWidget(canvas)
        canvas.draw()

    # -- slots --------------------------------------------------------------

    def _on_example_changed(self, index: int) -> None:
        """Handle a change of the built-in example.

        Parameters
        ----------
        index : int
            The new index of the example picker.
        """
        path = self.path_combo.itemData(index)
        if isinstance(path, TaskPath):
            self._path = path
            self._sync_path_controls()

    def _on_closed_toggled(self, checked: bool) -> None:
        """Handle the open or closed toggle.

        Parameters
        ----------
        checked : bool
            The new state of the toggle.
        """
        self._path = self.current_path()

    def _on_joint_limits_toggled(self, checked: bool) -> None:
        """Enable or disable the joint limit inputs.

        Parameters
        ----------
        checked : bool
            The new state of the toggle.
        """
        self.joint_low_spin.setEnabled(bool(checked))
        self.joint_high_spin.setEnabled(bool(checked))

    def _on_import_clicked(self) -> None:
        """Ask for a CSV file and import it."""
        name, _filter = QFileDialog.getOpenFileName(
            self, "Import task path", str(Path.cwd()), "CSV files (*.csv);;All files (*)"
        )
        if not name:
            return
        try:
            self.load_csv(name, closed=self.closed_check.isChecked())
        except ValueError as exc:
            self.status_label.setText(f"import failed: {exc}")

    def _on_analyze_clicked(self) -> None:
        """Run the analysis and show its verdict."""
        try:
            self.analyze()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(f"analysis failed: {type(exc).__name__}: {exc}")

    def _on_optimize_clicked(self) -> None:
        """Start the background search."""
        try:
            self.optimize()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.optimize_status.setText(f"optimization failed: {exc}")

    def _on_optimize_finished(self, result: OptimizationResult) -> None:
        """Take the result of the background search.

        Parameters
        ----------
        result : OptimizationResult
            The finished result.
        """
        self._result = result
        params = MechanismParams(
            d=float(result.x[0]), a=float(result.x[1]), b=float(result.x[2])
        )
        self.d_spin.setValue(params.d)
        self.a_spin.setValue(params.a)
        self.b_spin.setValue(params.b)
        self._analysis = result.report
        self._analysis_params = params
        if result.report is not None:
            self._show_report(result.report, params)
            try:
                config = self.current_config()
            except ValueError:
                config = EvalConfig()
            self._refresh_plots(result.report, params, config)
        self.optimize_status.setText(
            f"done: objective {result.objective:.3f} mm, "
            f"found feasible = {result.found_feasible}, "
            f"verified = {result.verified_feasible}, "
            f"{result.n_evaluations} evaluations in {result.runtime_s:.2f} s"
        )

    def _on_optimize_failed(self, message: str) -> None:
        """Report a failed background search.

        Parameters
        ----------
        message : str
            The failure text.
        """
        self.optimize_status.setText(f"optimization failed: {message}")

    def _on_thread_finished(self) -> None:
        """Release the worker thread."""
        self.optimize_button.setEnabled(True)
        self._thread = None
        self._worker = None

    def _on_export_json_clicked(self) -> None:
        """Write the JSON export and report the path."""
        try:
            self.export_json()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(f"export failed: {type(exc).__name__}: {exc}")

    def _on_export_csv_clicked(self) -> None:
        """Write the CSV export and report the path."""
        try:
            self.export_csv()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(f"export failed: {type(exc).__name__}: {exc}")

    def compare(self) -> bool:
        """Render the comparison view: the baseline against the current design.

        Returns
        -------
        bool
            True when the comparison was rendered, False when it failed.
        """
        try:
            baseline = self.current_baseline_params()
            path = self.current_path()
            config = self.current_config()
            self._baseline_report = evaluate_design(baseline, path, config)
            optimized = self._analysis_params or self.current_params()
            optimized_report = self._analysis or evaluate_design(
                optimized, path, config
            )
            figure = plot_comparison(
                baseline, self._baseline_report, optimized, optimized_report
            )
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(f"comparison failed: {type(exc).__name__}: {exc}")
            return False
        self._show_figure(self.comparison_page, figure)
        self.plot_tabs.setCurrentWidget(self.comparison_page)
        return True

    def _on_compare_clicked(self) -> None:
        """Render the comparison view."""
        self.compare()

    def _on_animation_clicked(self) -> None:
        """Start or stop the animation."""
        if self.animation_timer.isActive():
            self.animation_timer.stop()
            return
        if not self._frames:
            try:
                self.analyze()
            except Exception as exc:  # noqa: BLE001
                self.status_label.setText(f"animation failed: {exc}")
                return
        self._phase = 0.0
        self.animation_timer.start()
        self.plot_tabs.setCurrentWidget(self.animation_page)

    def _on_animation_tick(self) -> None:
        """Advance the animation by one step."""
        if not self._frames or self._analysis_params is None:
            return
        self._phase = (self._phase + 0.01) % 1.0
        frame = interpolate_frames(self._frames, self._phase)
        self.animation_view.update(self._analysis_params, frame)


class _AnimationView:
    """A matplotlib canvas that redraws one linkage pose per tick."""

    def __init__(self, page: QWidget) -> None:
        figure = Figure(figsize=(6.0, 6.0))
        self.canvas = FigureCanvasQTAgg(figure)
        self.canvas.setParent(page)
        page.layout().addWidget(self.canvas)
        self.axes = figure.add_subplot(111)
        self.axes.set_aspect("equal", adjustable="datalim")
        self.axes.set_xlabel("x [mm]")
        self.axes.set_ylabel("y [mm]")
        self.axes.set_title("Animated motion")
        (self.base_line,) = self.axes.plot([], [], color="0.25", linewidth=3.0)
        (self.link_line,) = self.axes.plot([], [], color="tab:blue", linewidth=2.0)
        (self.distal_line,) = self.axes.plot(
            [], [], color="tab:blue", linewidth=2.0, linestyle="--"
        )
        (self.points,) = self.axes.plot(
            [], [], "o", color="tab:blue", markersize=5, linestyle="none"
        )
        self.canvas.draw()

    def update(self, params: MechanismParams, frame: AnimationFrame) -> None:
        """Draw one pose.

        Parameters
        ----------
        params : MechanismParams
            Link dimensions.
        frame : AnimationFrame
            The pose to draw.
        """
        base_left = params.base_left
        base_right = params.base_right
        self.base_line.set_data([base_left[0], base_right[0]], [base_left[1], base_right[1]])
        self.link_line.set_data(
            [base_left[0], frame.knee_e[0], base_right[0], frame.knee_f[0]],
            [base_left[1], frame.knee_e[1], base_right[1], frame.knee_f[1]],
        )
        self.distal_line.set_data(
            [frame.knee_e[0], frame.foot[0], frame.knee_f[0]],
            [frame.knee_e[1], frame.foot[1], frame.knee_f[1]],
        )
        self.points.set_data(
            [base_left[0], frame.knee_e[0], frame.knee_f[0], frame.foot[0]],
            [base_left[1], frame.knee_e[1], frame.knee_f[1], frame.foot[1]],
        )
        self.canvas.draw_idle()


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def run(path: str | Path | None = None, closed: bool = False) -> int:
    """Start the Qt application and show the window.

    Parameters
    ----------
    path : str or Path or None
        An optional CSV task path to load at startup.
    closed : bool
        True to treat the loaded path as cyclic.

    Returns
    -------
    int
        The exit code of the Qt event loop.
    """
    application = QApplication.instance()
    owns = application is None
    if owns:
        application = QApplication(sys.argv)
    window = MainWindow()
    if path is not None:
        window.load_csv(path, closed=closed)
    window.show()
    if not owns:
        return 0
    return int(application.exec())


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Parameters
    ----------
    argv : list[str] or None
        The arguments to parse. ``sys.argv[1:]`` when None.

    Returns
    -------
    int
        The process exit code.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="five-bar",
        description="Dimensional optimization of a planar five-bar leg mechanism.",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="CSV file with the x,y foot positions in mm to load at startup",
    )
    parser.add_argument(
        "--closed",
        action="store_true",
        help="treat the imported path as a closed cycle",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version and exit",
    )
    arguments = parser.parse_args(argv)

    if arguments.version:
        from . import __version__

        print(f"five-bar {__version__}")
        return 0

    return run(path=arguments.path, closed=arguments.closed)


if __name__ == "__main__":  # pragma: no cover - exercised through the console script
    raise SystemExit(main())

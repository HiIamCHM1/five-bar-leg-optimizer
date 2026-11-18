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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_API", "PySide6")

import numpy as np
from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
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
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .diagnostics import (
    CHASSIS_COLOR,
    FOOT_COLOR,
    LEFT_COLOR,
    RIGHT_COLOR,
    draw_packaging_overlay,
    plot_comparison,
    plot_margins,
    plot_mechanism,
    plot_penalties,
)
from .evaluator import evaluate_design
from .io import export_csv, export_json, load_path, sample_paths
from .kinematics import angle_diff, forward_kinematics
from .optimizer import optimize_design
from .packaging import (
    FREEHAND_MIN_SPACING_MM,
    REFERENCE_BASE_SPACING_MM,
    MotorMount,
    PackagedOptimizationResult,
    PackagedReport,
    PackagingBox,
    evaluate_packaged_design,
    local_to_world,
    optimize_packaged_design,
    slide_bounds,
    smooth_path_points,
    world_to_local,
)
from .types import (
    EvalConfig,
    MechanismParams,
    OptimizationResult,
    PathEvalReport,
    TaskPath,
    WORKING_MODES,
)

__all__ = [
    "AnimationEnvelope",
    "AnimationFrame",
    "OptimizeWorker",
    "MainWindow",
    "OUT_OF_BOX_MESSAGE",
    "animation_envelope",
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

#: The banner the window shows when the linkage leaves the packaging
#: envelope. The design output is dropped, because no design that leaves the
#: box is a valid answer.
OUT_OF_BOX_MESSAGE = (
    "OUT OF BOX — Linkage exceeds packaging envelope (no valid design output)"
)

#: The pick radius of a chassis motor on the canvas, in mm.
MOTOR_PICK_RADIUS_MM = 6.0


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
# Animation envelope
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AnimationEnvelope:
    """The bounding box of everything the animation draws, in mm.

    The envelope spans the base pivots, every knee and tracked foot of every
    valid frame, and the target path points. It is the box the animation axes
    are fitted to, so the mechanism never leaves the visible area.

    Attributes
    ----------
    x_min, x_max : float
        The horizontal bounds in mm.
    y_min, y_max : float
        The vertical bounds in mm.
    """

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def limits(self, margin: float = 0.15) -> tuple[float, float, float, float]:
        """The axis limits that show the whole envelope with a margin.

        Parameters
        ----------
        margin : float
            The fraction of the span added on every side.

        Returns
        -------
        tuple[float, float, float, float]
            The x minimum, x maximum, y minimum, and y maximum.
        """
        span_x = self.x_max - self.x_min
        span_y = self.y_max - self.y_min
        # A flat envelope still needs a visible window, so the pad never
        # collapses to nothing.
        pad_x = span_x * margin if span_x > 0.0 else max(abs(self.x_min), 1.0) * margin
        pad_y = span_y * margin if span_y > 0.0 else max(abs(self.y_min), 1.0) * margin
        return (
            self.x_min - pad_x,
            self.x_max + pad_x,
            self.y_min - pad_y,
            self.y_max + pad_y,
        )


def animation_envelope(
    frames: list[AnimationFrame],
    params: MechanismParams,
    target_points: np.ndarray | None = None,
) -> AnimationEnvelope:
    """The bounding box of the mechanism over every valid frame.

    The box holds the two base pivots, both knees and the tracked foot of
    every valid frame, and the target path points. Invalid frames are skipped
    because their foot position is undefined.

    Parameters
    ----------
    frames : list[AnimationFrame]
        The frames of the trajectory.
    params : MechanismParams
        The link dimensions of the trajectory.
    target_points : (N, 2) float64 or None
        The target path points in mm.

    Returns
    -------
    AnimationEnvelope
        The bounding box of the whole trajectory.
    """
    chunks = [
        np.asarray(params.base_left, dtype=np.float64),
        np.asarray(params.base_right, dtype=np.float64),
    ]
    for frame in frames:
        if not frame.valid:
            continue
        chunks.append(np.asarray(frame.knee_e, dtype=np.float64))
        chunks.append(np.asarray(frame.knee_f, dtype=np.float64))
        chunks.append(np.asarray(frame.foot, dtype=np.float64))
    if target_points is not None:
        targets = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
        if targets.size:
            chunks.append(targets)

    points = np.concatenate(
        [np.asarray(chunk, dtype=np.float64).reshape(-1, 2) for chunk in chunks],
        axis=0,
    )
    finite = points[np.all(np.isfinite(points), axis=1)]
    if finite.size == 0:
        return AnimationEnvelope(0.0, 0.0, 0.0, 0.0)
    return AnimationEnvelope(
        x_min=float(np.min(finite[:, 0])),
        x_max=float(np.max(finite[:, 0])),
        y_min=float(np.min(finite[:, 1])),
        y_max=float(np.max(finite[:, 1])),
    )


# --------------------------------------------------------------------------
# Worker thread
# --------------------------------------------------------------------------


class OptimizeWorker(QObject):
    """Runs the search off the GUI thread.

    The worker owns no widgets. It reports the finished result through the
    ``finished`` signal and any failure through the ``failed`` signal.

    When a packaging box and a motor mount are supplied the worker runs the
    packaging-aware search, which keeps every tracked joint inside the safe
    envelope of the box. Otherwise it runs the plain dimensional search.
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
        box: PackagingBox | None = None,
        mount: MotorMount | None = None,
        allow_slide_b: bool = False,
    ) -> None:
        super().__init__()
        self._path = path
        self._config = config
        self._seeds = tuple(int(seed) for seed in seeds)
        self._max_iterations = int(max_iterations)
        self._population_size = int(population_size)
        self._baseline = baseline
        self._box = box
        self._mount = mount
        self._allow_slide_b = bool(allow_slide_b)

    @Slot()
    def run(self) -> None:
        """Execute the search and publish its outcome."""
        try:
            if self._box is not None and self._mount is not None:
                result = optimize_packaged_design(
                    self._path,
                    self._config,
                    self._box,
                    self._mount,
                    allow_slide_b=self._allow_slide_b,
                    seeds=self._seeds,
                    max_iterations=self._max_iterations,
                    population_size=self._population_size,
                    baseline=self._baseline,
                )
            else:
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
        self.resize(2000, 500)

        self._path: TaskPath = sample_paths()[0]
        self._analysis: PathEvalReport | None = None
        self._analysis_params: MechanismParams | None = None
        self._result: OptimizationResult | None = None
        self._baseline_report: PathEvalReport | None = None
        self._thread: QThread | None = None
        self._worker: OptimizeWorker | None = None
        self._frames: list[AnimationFrame] = []
        self._phase = 0.0

        #: The raw vertices of the drawn target path, in box coordinates.
        self._raw_path_points: list[tuple[float, float]] = []
        #: The smoothing level applied to the drawn path, from 0 to 10.
        self._smooth_level: int = 0
        #: The verdict of the last packaged evaluation.
        self._packaged_report: PackagedReport | None = None
        #: The result of the last packaging-aware search.
        self._packaged_result: PackagedOptimizationResult | None = None
        #: True while the mechanism leaves the safe envelope of the box.
        self._out_of_box: bool = False

        #: Directory the export buttons write into.
        self.export_directory: Path = Path.cwd()

        self._build_task_panel()
        self._build_packaging_panel()
        self._build_canvas_panel()
        self._build_design_panel()
        self._build_bounds_panel()
        self._build_optimization_panel()
        self._build_export_panel()
        self._build_plot_area()
        self._build_status_area()
        self._assemble()
        self._sync_path_controls()
        self._apply_packaging_state()
        self._load_startup_animation()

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

    def _build_packaging_panel(self) -> None:
        """Build the packaging panel: the box, the clearance, and the motors."""
        group = QGroupBox("Packaging box")
        layout = QFormLayout(group)

        self.packaging_check = QCheckBox("Packaging mode")
        self.packaging_check.toggled.connect(self._on_packaging_toggled)

        self.box_width_spin = _spin(10.0, 5000.0, 250.0, decimals=2, step=10.0)
        self.box_height_spin = _spin(10.0, 5000.0, 250.0, decimals=2, step=10.0)
        self.clearance_spin = _spin(0.0, 1000.0, 5.0, decimals=2, step=1.0)

        self.motor_a_x_spin = _spin(0.0, 5000.0, 65.0, decimals=2, step=1.0)
        self.motor_a_y_spin = _spin(0.0, 5000.0, 210.0, decimals=2, step=1.0)
        self.motor_b_x_spin = _spin(0.0, 5000.0, 185.0, decimals=2, step=1.0)
        self.motor_b_y_spin = _spin(0.0, 5000.0, 210.0, decimals=2, step=1.0)

        self.keep_horizontal_check = QCheckBox("Keep A-B horizontal")
        self.keep_horizontal_check.toggled.connect(self._on_keep_horizontal_toggled)
        self.slide_b_check = QCheckBox("Allow optimizer to slide B along A-B axis")
        self.slide_b_check.toggled.connect(self._on_slide_b_toggled)

        self.grid_label = QLabel(self.current_box().grid_label)

        for spin in (
            self.box_width_spin,
            self.box_height_spin,
            self.clearance_spin,
            self.motor_a_x_spin,
            self.motor_a_y_spin,
            self.motor_b_x_spin,
            self.motor_b_y_spin,
        ):
            spin.valueChanged.connect(self._on_packaging_field_changed)

        layout.addRow(self.packaging_check)
        layout.addRow("box width [mm]", self.box_width_spin)
        layout.addRow("box height [mm]", self.box_height_spin)
        layout.addRow("wall clearance [mm]", self.clearance_spin)
        layout.addRow("motor A x [mm]", self.motor_a_x_spin)
        layout.addRow("motor A y [mm]", self.motor_a_y_spin)
        layout.addRow("motor B x [mm]", self.motor_b_x_spin)
        layout.addRow("motor B y [mm]", self.motor_b_y_spin)
        layout.addRow(self.keep_horizontal_check)
        layout.addRow(self.slide_b_check)
        layout.addRow("grid", self.grid_label)
        self.packaging_group = group

    def _build_canvas_panel(self) -> None:
        """Build the canvas editor panel: the mode, the tools, and the smoothing."""
        group = QGroupBox("Canvas editor")
        layout = QFormLayout(group)

        self.canvas_mode_combo = QComboBox()
        for label, mode in (
            ("View / Pan-Zoom", "view"),
            ("Place Motors (Drag A / B)", "motors"),
            ("Draw: Click Waypoints", "waypoints"),
            ("Draw: Freehand Drag", "freehand"),
        ):
            self.canvas_mode_combo.addItem(label, mode)
        self.canvas_mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.undo_point_button = QPushButton("Undo Point")
        self.undo_point_button.clicked.connect(self._on_undo_point_clicked)
        self.clear_path_button = QPushButton("Clear Path")
        self.clear_path_button.clicked.connect(self._on_clear_path_clicked)

        self.smoothing_slider = QSlider(Qt.Horizontal)
        self.smoothing_slider.setRange(0, 10)
        self.smoothing_slider.setValue(0)
        self.smoothing_slider.setToolTip("Smoothing level of the drawn path")
        self.smoothing_slider.valueChanged.connect(self._on_smoothing_slider_changed)

        self.smoothing_spin = QSpinBox()
        self.smoothing_spin.setRange(0, 10)
        self.smoothing_spin.setValue(0)
        self.smoothing_spin.setToolTip("Smoothing level of the drawn path")
        self.smoothing_spin.valueChanged.connect(self._on_smoothing_spin_changed)

        self.path_info_label = QLabel("no drawn path")

        layout.addRow("mode", self.canvas_mode_combo)
        layout.addRow(self.undo_point_button)
        layout.addRow(self.clear_path_button)
        layout.addRow("smoothing", self.smoothing_slider)
        layout.addRow("smoothing level", self.smoothing_spin)
        layout.addRow("drawn path", self.path_info_label)
        self.canvas_group = group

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
        self.animation_view.on_motor_dragged = self._on_motor_dragged
        self.animation_view.on_point_added = self._on_point_added
        self.animation_view.on_stroke_finished = self._on_stroke_finished
        self.animation_button = QPushButton("Play / pause")
        self.animation_button.clicked.connect(self._on_animation_clicked)
        self.animation_fit_button = QPushButton("Fit / Reset View")
        self.animation_fit_button.clicked.connect(self._on_animation_fit_clicked)
        self.animation_slider = QSlider(Qt.Horizontal)
        self.animation_slider.setRange(0, 1000)
        self.animation_slider.setToolTip("Scrub through the motion")
        self.animation_slider.valueChanged.connect(self._on_animation_slider_changed)

        controls = QHBoxLayout()
        controls.addWidget(self.animation_button)
        controls.addWidget(self.animation_slider, 1)
        controls.addWidget(self.animation_fit_button)
        self.animation_page.layout().addLayout(controls)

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
        self.packaging_label = QLabel("")

    def _assemble(self) -> None:
        """Put the panels, the status labels, and the plot area together."""
        central = QWidget()
        outer = QHBoxLayout(central)

        left = QVBoxLayout()
        left.addWidget(self.task_group)
        left.addWidget(self.packaging_group)
        left.addWidget(self.canvas_group)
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
        status.addWidget(self.packaging_label)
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

    def current_box(self) -> PackagingBox:
        """The packaging box the window holds.

        Returns
        -------
        PackagingBox
            The box read from the three packaging inputs.
        """
        return PackagingBox(
            width_mm=float(self.box_width_spin.value()),
            height_mm=float(self.box_height_spin.value()),
            wall_clearance_mm=float(self.clearance_spin.value()),
        )

    def current_mount(self) -> MotorMount:
        """The chassis motor placement the window holds.

        Returns
        -------
        MotorMount
            The pivot A and pivot B read from the four motor inputs.
        """
        return MotorMount(
            motor_a=(
                float(self.motor_a_x_spin.value()),
                float(self.motor_a_y_spin.value()),
            ),
            motor_b=(
                float(self.motor_b_x_spin.value()),
                float(self.motor_b_y_spin.value()),
            ),
        )

    def current_params(self) -> MechanismParams:
        """The link dimensions the window holds.

        In packaging mode the chassis spacing comes from the motor placement
        inside the box, because the pivots have to sit where the user put
        them. The spacing input is therefore read only in that mode.

        Returns
        -------
        MechanismParams
            The design read from the three link inputs.
        """
        spacing = float(self.d_spin.value())
        if self.packaging_check.isChecked():
            spacing = self.current_mount().distance
        return MechanismParams(
            d=spacing,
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

        In packaging mode the path lives in box coordinates: a drawn path
        when the user drew one, and the built-in example placed inside the
        box otherwise.

        Returns
        -------
        TaskPath
            The selected path, reopened or closed as the toggle says.
        """
        closed = bool(self.closed_check.isChecked())
        if self.packaging_check.isChecked():
            points = self.packaged_target_points()
            name = "drawn path" if self._raw_path_points else f"{self._path.name} (packaged)"
            return TaskPath(points=points, name=name, closed=closed)
        if bool(self._path.closed) == closed:
            return self._path
        return TaskPath(
            points=np.asarray(self._path.points, dtype=np.float64),
            name=self._path.name,
            closed=closed,
        )

    @property
    def raw_path_points(self) -> tuple[tuple[float, float], ...]:
        """The raw vertices of the drawn path, in box coordinates.

        Returns
        -------
        tuple[tuple[float, float], ...]
            One (x, y) pair per vertex, in mm.
        """
        return tuple(self._raw_path_points)

    @property
    def out_of_box(self) -> bool:
        """True while the mechanism leaves the safe envelope of the box."""
        return bool(self._out_of_box)

    def packaged_target_points(self) -> np.ndarray:
        """The target path in box coordinates.

        A drawn path wins over the built-in example, and the drawn path is
        smoothed with the current level before it is used.

        Returns
        -------
        (N, 2) float64
            The target foot positions in box coordinates, in mm.
        """
        if self._raw_path_points:
            return self.smoothed_path_points()
        return self.packaged_example_points()

    def smoothed_path_points(self) -> np.ndarray:
        """The drawn path after the current smoothing level was applied.

        The raw vertices are never touched: the smoother always starts from
        them again, so moving the slider back to zero restores the original
        path exactly.

        Returns
        -------
        (N, 2) float64
            The smoothed vertices in box coordinates, in mm.
        """
        raw = np.asarray(self._raw_path_points, dtype=np.float64).reshape(-1, 2)
        if raw.shape[0] == 0:
            return raw
        return smooth_path_points(
            raw,
            self._smooth_level,
            closed=bool(self.closed_check.isChecked()),
            box=self.current_box(),
        )

    def packaged_example_points(self) -> np.ndarray:
        """The built-in example, placed inside the packaging box.

        The examples are authored for a chassis of
        :data:``REFERENCE_BASE_SPACING_MM`` mm, so they are re-centred on
        the chassis before they are placed at pivot A.

        Returns
        -------
        (N, 2) float64
            The example vertices in box coordinates, in mm.
        """
        mount = self.current_mount()
        local = np.asarray(self._path.points, dtype=np.float64).reshape(-1, 2).copy()
        shift = 0.5 * (mount.distance - REFERENCE_BASE_SPACING_MM)
        local[:, 0] += shift
        return local_to_world(local, mount)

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

        In packaging mode the design is evaluated inside the box and the
        envelope verdict decides whether an output may be shown at all.

        Returns
        -------
        PathEvalReport
            The report produced by the core evaluator. In packaging mode it
            is the report of the chassis-frame evaluation, which the
            packaged report wraps.
        """
        params = self.current_params()
        path = self.current_path()
        config = self.current_config()
        if self.packaging_check.isChecked():
            box = self.current_box()
            mount = self.current_mount()
            packaged = evaluate_packaged_design(params, path, config, box, mount)
            report = packaged.report
            if report is None:
                raise ValueError("the packaged evaluation produced no report")
            self._packaged_report = packaged
            self._out_of_box = packaged.out_of_box
            self._analysis = report
            self._analysis_params = params
            self._show_packaged_report(packaged)
            self._refresh_plots(report, params, config)
            return report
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

        box: PackagingBox | None = None
        mount: MotorMount | None = None
        if self.packaging_check.isChecked():
            box = self.current_box()
            mount = self.current_mount()

        worker = OptimizeWorker(
            path,
            config,
            seeds=tuple(range(self.seeds_spin.value())),
            max_iterations=self.max_iter_spin.value(),
            population_size=self.population_spin.value(),
            baseline=baseline,
            box=box,
            mount=mount,
            allow_slide_b=bool(self.slide_b_check.isChecked()),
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
        box: PackagingBox | None = None
        mount: MotorMount | None = None
        if self.packaging_check.isChecked():
            box = self.current_box()
            mount = self.current_mount()
        written = export_json(
            result,
            target,
            box=box,
            mount=mount,
            packaged_report=self._packaged_report,
        )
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

    def _show_packaged_report(self, packaged: PackagedReport) -> None:
        """Fill the status labels from a packaged report.

        A design that leaves the safe envelope has no valid output, so the
        banner names the failure and the summary numbers are cleared.

        Parameters
        ----------
        packaged : PackagedReport
            The report to show.
        """
        reasons = (
            ", ".join(packaged.rejection_reasons)
            if packaged.rejection_reasons
            else "none"
        )
        self.reasons_label.setText(f"rejection reasons: {reasons}")
        if packaged.out_of_box:
            self.status_label.setText(OUT_OF_BOX_MESSAGE)
            self.objective_label.setText("")
        else:
            verdict = "FEASIBLE" if packaged.feasible else "INFEASIBLE"
            self.status_label.setText(
                f"{verdict} (IN BOX) | objective {packaged.objective:.3f} mm | "
                f"rejection reasons: {reasons}"
            )
            self.objective_label.setText(
                f"objective: {packaged.objective:.3f} mm   (moving links 2a+2b = "
                f"{packaged.length:.3f} mm)"
            )
        box = packaged.box
        text = (
            f"box: {box.width_mm:.1f} x {box.height_mm:.1f} mm, clearance "
            f"{box.wall_clearance_mm:.1f} mm | safe [{box.x_min:.1f}, {box.x_max:.1f}] x "
            f"[{box.y_min:.1f}, {box.y_max:.1f}] | envelope overshoot "
            f"{packaged.envelope_violation:.3f} mm"
        )
        if self.slide_b_check.isChecked():
            low, high = slide_bounds(packaged.mount, box)
            text += f" | slide range d [{low:.1f}, {high:.1f}] mm"
        self.packaging_label.setText(text)
        self.animation_view.set_violations(
            packaged.violating_points(), packaged.out_of_box
        )

    def _update_packaging_verdict(self) -> None:
        """Re-evaluate the packaged design and refresh the verdict.

        The evaluation is cheap, so it runs after every change of the box,
        the motors, or the drawn path. That keeps the banner honest while
        the user drags a motor across the canvas.
        """
        try:
            params = self.current_params()
            path = self.current_path()
            config = self.current_config()
            box = self.current_box()
            mount = self.current_mount()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(
                f"packaging failed: {type(exc).__name__}: {exc}"
            )
            return
        packaged = evaluate_packaged_design(params, path, config, box, mount)
        self._packaged_report = packaged
        self._out_of_box = packaged.out_of_box
        self._show_packaged_report(packaged)

    def _apply_packaging_state(self) -> None:
        """Push the box, the motors, and the drawn path into the canvas."""
        active = bool(self.packaging_check.isChecked())
        box = self.current_box()
        mount = self.current_mount()
        self.grid_label.setText(box.grid_label)
        self.animation_view.mode = str(self.canvas_mode_combo.currentData())
        rebuilt = self.animation_view.set_packaging(
            box if active else None, mount if active else None
        )
        self.d_spin.setEnabled(not active)
        self.d_spin.setToolTip(
            "the chassis spacing follows the motor placement in packaging mode"
            if active
            else ""
        )
        if active:
            self.d_spin.blockSignals(True)
            self.d_spin.setValue(mount.distance)
            self.d_spin.blockSignals(False)
        self._refresh_drawn_path()
        if rebuilt:
            # The box changed, so the view is fitted to it again. A pan or a
            # zoom survives a change of the motors.
            self.animation_view.fit_view()

    def _after_packaging_change(self) -> None:
        """React to a change of the box, the motors, or the drawn path."""
        self._apply_packaging_state()
        if self.packaging_check.isChecked():
            self._update_packaging_verdict()

    def _refresh_drawn_path(self) -> None:
        """Draw the raw vertices and the smoothed path of the drawn path."""
        raw = np.asarray(self._raw_path_points, dtype=np.float64).reshape(-1, 2)
        if raw.shape[0]:
            self.path_info_label.setText(
                f"{raw.shape[0]} raw points | smoothing level {self._smooth_level}"
            )
        else:
            self.path_info_label.setText("no drawn path")
        self.animation_view.set_drawn_path(raw, self.smoothed_path_points())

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
                params, angles[index], foot[index], self._chassis_path()
            )
        else:
            mechanism = plot_mechanism(params, np.zeros(2), 1, self._chassis_path())
        self._show_figure(self.mechanism_page, mechanism)
        self._show_figure(self.margins_page, plot_margins(report, config))
        self._show_figure(self.violations_page, plot_penalties(report))
        self._load_animation(params, report)

    def _load_animation(
        self,
        params: MechanismParams,
        report: PathEvalReport,
    ) -> None:
        """Load an evaluated trajectory into the animation.

        The frames are built from the report and the animation axes are fitted
        to the envelope of the whole motion, so the mechanism is never drawn
        outside the visible area.

        Parameters
        ----------
        params : MechanismParams
            The design the report belongs to.
        report : PathEvalReport
            The evaluated report.
        """
        self._frames = build_animation_frames(params, report)
        self.animation_view.set_trajectory(
            self._frames,
            params,
            self._drawing_frame(
                np.asarray(report.p_target, dtype=np.float64).reshape(-1, 2)
            ),
            closed=bool(self.current_path().closed),
        )
        self.animation_slider.setEnabled(bool(self._frames))
        if self._frames:
            # The first pose is drawn straight away, so the canvas shows the
            # mechanism without waiting for the animation to start.
            self.animation_view.update(params, self._frames[0], trace=False)

    def _load_startup_animation(self) -> None:
        """Fit the animation axes to the design and the path at startup.

        There is no evaluated motion yet, so the box holds the base pivots and
        the target path of the current task.
        """
        path = self.current_path()
        self.animation_view.set_trajectory(
            [],
            self.current_params(),
            self._target_in_drawing_frame(),
            closed=bool(path.closed),
        )
        self.animation_slider.setEnabled(False)

    def _chassis_path(self) -> TaskPath:
        """The current target path in the chassis frame of the core evaluator.

        The core evaluator works in the chassis frame, where the pivot A sits
        at the origin and the pivot B at (d, 0). In packaging mode the target
        lives in box coordinates, so it has to be transformed back.

        Returns
        -------
        TaskPath
            The target path in chassis coordinates.
        """
        path = self.current_path()
        if not self.packaging_check.isChecked():
            return path
        points = world_to_local(
            np.asarray(path.points, dtype=np.float64), self.current_mount()
        )
        return TaskPath(points=points, name=path.name, closed=path.closed)

    def _target_in_drawing_frame(self) -> np.ndarray:
        """The current target path in the frame the canvas draws in.

        The plain view draws the chassis frame, so the task path is already
        in the right frame there. The packaging view draws the box, so the
        target has to be placed inside the box.

        Returns
        -------
        (N, 2) float64
            The target foot positions, in mm.
        """
        if self.packaging_check.isChecked():
            return self.packaged_target_points()
        return np.asarray(self._path.points, dtype=np.float64).reshape(-1, 2)

    def _drawing_frame(self, points: np.ndarray) -> np.ndarray:
        """Map chassis coordinates into the frame the canvas draws in.

        The plain view draws the chassis frame itself. The packaging view
        draws the box, so the mechanism has to be placed inside the box.

        Parameters
        ----------
        points : (N, 2) float64
            The points in chassis coordinates, in mm.

        Returns
        -------
        (N, 2) float64
            The points in the frame the canvas draws in, in mm.
        """
        array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if not self.packaging_check.isChecked():
            return array
        return local_to_world(array, self.current_mount())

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
        toolbar = NavigationToolbar2QT(canvas, page)
        toolbar.setParent(page)
        layout.addWidget(toolbar)
        layout.addWidget(canvas)
        canvas.draw()
        # The home view of the toolbar is the view the figure was drawn with.
        toolbar.push_current()

    # -- slots --------------------------------------------------------------

    def _on_packaging_toggled(self, checked: bool) -> None:
        """Handle the switch between the plain and the packaging view.

        Parameters
        ----------
        checked : bool
            True when the packaging mode is on.
        """
        self._apply_packaging_state()
        if self._analysis is not None and self._analysis_params is not None:
            self._load_animation(self._analysis_params, self._analysis)
        else:
            self._load_startup_animation()
        if checked:
            self._update_packaging_verdict()
        else:
            self.status_label.setText("packaging mode off")
            self.objective_label.setText("")
            self.packaging_label.setText("")
            self.animation_view.set_violations(np.zeros((0, 2), dtype=np.float64), False)

    def _on_packaging_field_changed(self, value: float) -> None:
        """React to a change of a box, clearance, or motor input.

        The motor inputs are clamped into the safe envelope of the box, so
        a pivot can never be placed behind a wall.

        Parameters
        ----------
        value : float
            The new value of the input that changed.
        """
        sender = self.sender()
        box = self.current_box()
        if sender in (self.motor_a_x_spin, self.motor_a_y_spin):
            point = box.clamp_point(
                (self.motor_a_x_spin.value(), self.motor_a_y_spin.value())
            )
            self.motor_a_x_spin.setValue(float(point[0]))
            self.motor_a_y_spin.setValue(float(point[1]))
        elif sender in (self.motor_b_x_spin, self.motor_b_y_spin):
            point = box.clamp_point(
                (self.motor_b_x_spin.value(), self.motor_b_y_spin.value())
            )
            self.motor_b_x_spin.setValue(float(point[0]))
            self.motor_b_y_spin.setValue(float(point[1]))
        if self.keep_horizontal_check.isChecked():
            if sender is self.motor_a_y_spin:
                self.motor_b_y_spin.setValue(self.motor_a_y_spin.value())
            elif sender is self.motor_b_y_spin:
                self.motor_a_y_spin.setValue(self.motor_b_y_spin.value())
        self._after_packaging_change()

    def _on_keep_horizontal_toggled(self, checked: bool) -> None:
        """Handle the horizontal chassis toggle.

        Parameters
        ----------
        checked : bool
            True when the two pivots have to share their height.
        """
        if checked:
            self.motor_b_y_spin.setValue(self.motor_a_y_spin.value())
        self._after_packaging_change()

    def _on_slide_b_toggled(self, checked: bool) -> None:
        """Handle the slider of pivot B toggle.

        Parameters
        ----------
        checked : bool
            True when the optimizer may slide pivot B along the A-B axis.
        """
        self._after_packaging_change()

    def _on_mode_changed(self, index: int) -> None:
        """Handle a change of the canvas interaction mode.

        Parameters
        ----------
        index : int
            The new index of the mode picker.
        """
        self.animation_view.mode = str(self.canvas_mode_combo.currentData())

    def _on_smoothing_slider_changed(self, value: int) -> None:
        """Take the smoothing level from the slider.

        Parameters
        ----------
        value : int
            The new level, from 0 to 10.
        """
        level = int(value)
        self._smooth_level = level
        self.smoothing_spin.blockSignals(True)
        self.smoothing_spin.setValue(level)
        self.smoothing_spin.blockSignals(False)
        self._refresh_drawn_path()
        self._after_packaging_change()

    def _on_smoothing_spin_changed(self, value: int) -> None:
        """Take the smoothing level from the spin box.

        Parameters
        ----------
        value : int
            The new level, from 0 to 10.
        """
        level = int(value)
        self._smooth_level = level
        self.smoothing_slider.blockSignals(True)
        self.smoothing_slider.setValue(level)
        self.smoothing_slider.blockSignals(False)
        self._refresh_drawn_path()
        self._after_packaging_change()

    def _on_undo_point_clicked(self) -> None:
        """Remove the last vertex of the drawn path."""
        if self._raw_path_points:
            self._raw_path_points.pop()
        self._refresh_drawn_path()
        self._after_packaging_change()

    def _on_clear_path_clicked(self) -> None:
        """Drop the whole drawn path."""
        self._raw_path_points.clear()
        self._refresh_drawn_path()
        self._after_packaging_change()

    def _on_motor_dragged(self, which: str, point: np.ndarray) -> None:
        """Move a chassis motor to the dragged position.

        Parameters
        ----------
        which : str
            The name of the pivot, "A" or "B".
        point : (2,) float64
            The new position in box coordinates, in mm.
        """
        box = self.current_box()
        clamped = box.clamp_point(point)
        if which == "A":
            self.motor_a_x_spin.setValue(float(clamped[0]))
            self.motor_a_y_spin.setValue(float(clamped[1]))
            if self.keep_horizontal_check.isChecked():
                self.motor_b_y_spin.setValue(float(clamped[1]))
        else:
            self.motor_b_x_spin.setValue(float(clamped[0]))
            self.motor_b_y_spin.setValue(float(clamped[1]))
            if self.keep_horizontal_check.isChecked():
                self.motor_a_y_spin.setValue(float(clamped[1]))

    def _on_point_added(self, point: np.ndarray) -> None:
        """Append a vertex to the drawn path.

        Parameters
        ----------
        point : (2,) float64
            The vertex in box coordinates, in mm.
        """
        values = np.asarray(point, dtype=np.float64).reshape(2)
        self._raw_path_points.append((float(values[0]), float(values[1])))
        self._refresh_drawn_path()

    def _on_stroke_finished(self) -> None:
        """React to the end of a freehand stroke."""
        self._refresh_drawn_path()
        self._after_packaging_change()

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
            self._after_packaging_change()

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

    def _on_optimize_finished(self, result: Any) -> None:
        """Take the result of the background search.

        Parameters
        ----------
        result : OptimizationResult or PackagedOptimizationResult
            The finished result.
        """
        if isinstance(result, PackagedOptimizationResult):
            self._on_packaged_optimize_finished(result)
            return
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

    def _on_packaged_optimize_finished(self, result: PackagedOptimizationResult) -> None:
        """Take the result of a packaging-aware search.

        The motor placement follows the search, because the optimizer may
        have slid pivot B along the A-B axis.

        Parameters
        ----------
        result : PackagedOptimizationResult
            The finished result.
        """
        self._packaged_result = result
        params = MechanismParams(
            d=float(result.x[0]), a=float(result.x[1]), b=float(result.x[2])
        )
        self.a_spin.setValue(params.a)
        self.b_spin.setValue(params.b)
        self.motor_a_x_spin.setValue(float(result.mount.motor_a[0]))
        self.motor_a_y_spin.setValue(float(result.mount.motor_a[1]))
        self.motor_b_x_spin.setValue(float(result.mount.motor_b[0]))
        self.motor_b_y_spin.setValue(float(result.mount.motor_b[1]))
        self._packaged_report = result.report
        self._out_of_box = result.report.out_of_box
        if result.report.report is not None:
            self._analysis = result.report.report
            self._analysis_params = params
            self._show_packaged_report(result.report)
            try:
                config = self.current_config()
            except ValueError:
                config = EvalConfig()
            self._refresh_plots(result.report.report, params, config)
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
            path = self._chassis_path()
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
        # The compared design becomes the motion the animation plays.
        self._analysis_params = optimized
        self._frames = build_animation_frames(optimized, optimized_report)
        self.animation_view.set_trajectory(
            self._frames,
            optimized,
            np.asarray(optimized_report.p_target, dtype=np.float64).reshape(-1, 2),
            closed=bool(path.closed),
        )
        self.animation_slider.setEnabled(bool(self._frames))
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

    def _on_animation_fit_clicked(self) -> None:
        """Fit the animation axes to the whole trajectory again."""
        self.animation_view.fit_view()

    def _on_animation_slider_changed(self, value: int) -> None:
        """Scrub to the frame the slider points at.

        Parameters
        ----------
        value : int
            The slider position, from 0 to its maximum.
        """
        if not self._frames or self._analysis_params is None:
            return
        self.animation_timer.stop()
        maximum = max(int(self.animation_slider.maximum()), 1)
        self._phase = float(value) / float(maximum)
        frame = interpolate_frames(self._frames, self._phase)
        self.animation_view.update(self._analysis_params, frame)

    def _sync_slider_to_phase(self) -> None:
        """Move the slider to the frame the animation is showing."""
        maximum = max(int(self.animation_slider.maximum()), 1)
        self.animation_slider.blockSignals(True)
        self.animation_slider.setValue(int(round(self._phase * maximum)))
        self.animation_slider.blockSignals(False)

    def _on_animation_tick(self) -> None:
        """Advance the animation by one step."""
        if not self._frames or self._analysis_params is None:
            return
        self._phase = (self._phase + 0.01) % 1.0
        frame = interpolate_frames(self._frames, self._phase)
        self.animation_view.update(self._analysis_params, frame)
        self._sync_slider_to_phase()


class _AnimationView:
    """A matplotlib canvas that redraws one linkage pose per tick.

    The view owns a navigation toolbar, so the user can pan, box zoom, reset
    the home view, and save the figure. On top of that the canvas zooms about
    the cursor on a mouse wheel notch and pans on a left drag, as long as the
    toolbar is not in a pan or zoom mode of its own.

    The axes limits follow the trajectory: they are fitted to the envelope of
    the loaded motion when a new trajectory arrives, and they are left alone
    while the animation plays, so a manual pan or zoom survives the ticks.
    """

    #: The fraction of the envelope kept empty around the mechanism.
    VIEW_MARGIN = 0.15

    #: The zoom factor of one mouse wheel notch.
    WHEEL_FACTOR = 0.8

    #: The number of foot positions kept for the trail behind the foot.
    TRACE_LENGTH = 24

    def __init__(self, page: QWidget) -> None:
        """Build the canvas, the toolbar, and the artists.

        Parameters
        ----------
        page : QWidget
            The tab page that hosts the view.
        """
        self.figure = Figure(figsize=(6.0, 6.0))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setParent(page)
        self.toolbar = NavigationToolbar2QT(self.canvas, page)
        self.toolbar.setParent(page)

        layout = page.layout()
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        self.axes = self.figure.add_subplot(111)
        self.axes.set_aspect("equal", adjustable="box")
        self.axes.set_xlabel("x [mm]")
        self.axes.set_ylabel("y [mm]")
        self.axes.set_title("Animated motion")
        # The five bars of the mechanism, each one its own artist, so that
        # no line ever joins the left knee to the right pivot.
        (self.chassis_line,) = self.axes.plot(
            [],
            [],
            color=CHASSIS_COLOR,
            linewidth=3.0,
            label="ground chassis",
            zorder=1,
        )
        (self.left_proximal_line,) = self.axes.plot(
            [], [], color=LEFT_COLOR, linewidth=2.0, label="left chain", zorder=2
        )
        (self.left_distal_line,) = self.axes.plot(
            [], [], color=LEFT_COLOR, linewidth=2.0, linestyle="--", zorder=2
        )
        (self.right_proximal_line,) = self.axes.plot(
            [], [], color=RIGHT_COLOR, linewidth=2.0, label="right chain", zorder=2
        )
        (self.right_distal_line,) = self.axes.plot(
            [], [], color=RIGHT_COLOR, linewidth=2.0, linestyle="--", zorder=2
        )
        # The joints: the two driven motors, the two passive knees, the foot.
        (self.motor_markers,) = self.axes.plot(
            [],
            [],
            "s",
            color=CHASSIS_COLOR,
            markersize=7,
            linestyle="none",
            label="actuated motors A, B",
            zorder=4,
        )
        (self.left_knee_marker,) = self.axes.plot(
            [], [], "o", color=LEFT_COLOR, markersize=6, linestyle="none", zorder=4
        )
        (self.right_knee_marker,) = self.axes.plot(
            [], [], "o", color=RIGHT_COLOR, markersize=6, linestyle="none", zorder=4
        )
        (self.foot_marker,) = self.axes.plot(
            [],
            [],
            "D",
            color=FOOT_COLOR,
            markersize=8,
            linestyle="none",
            label="foot P",
            zorder=5,
        )
        # The path the foot has to follow, and the trail it leaves behind it.
        (self.target_line,) = self.axes.plot(
            [], [], color="0.75", linewidth=1.2, label="target path", zorder=0
        )
        (self.trace_line,) = self.axes.plot(
            [], [], color=FOOT_COLOR, linewidth=1.5, alpha=0.35, zorder=3
        )

        # The path the user draws on the canvas, and the joints that leave
        # the safe envelope of the box.
        (self.drawn_path_line,) = self.axes.plot(
            [], [], color="tab:purple", linewidth=1.8, zorder=3
        )
        (self.drawn_waypoints,) = self.axes.plot(
            [], [], "o", color="tab:purple", markersize=4, linestyle="none", zorder=3
        )
        (self.violation_markers,) = self.axes.plot(
            [],
            [],
            "x",
            color="red",
            markersize=10,
            markeredgewidth=2.0,
            linestyle="none",
            zorder=6,
        )

        self.axes.legend(loc="best")

        #: The bounding box of the loaded trajectory, in mm.
        self.envelope: AnimationEnvelope | None = None
        #: The recent foot positions, drawn as a short trail.
        self._trace: list[tuple[float, float]] = []
        self._pan_origin: tuple[float, float] | None = None
        self._pan_limits: tuple[tuple[float, float], tuple[float, float]] | None = None

        #: The packaging box the canvas shows, and the motor placement in it.
        self.box: PackagingBox | None = None
        self.mount: MotorMount | None = None
        #: The artists of the packaging overlay, keyed by their role.
        self.packaging_artists: dict[str, Any] = {}
        #: The interaction mode: "view", "motors", "waypoints", or "freehand".
        self.mode: str = "view"
        #: True while the mechanism leaves the safe envelope of the box.
        self.out_of_box: bool = False
        #: The pivot a motor drag is holding, "A" or "B".
        self._drag_target: str | None = None
        #: The offset between the cursor and the pivot a drag holds.
        self._drag_offset: np.ndarray = np.zeros(2, dtype=np.float64)
        #: True while a freehand stroke is being recorded.
        self._stroke_active: bool = False
        #: The last recorded point of the freehand stroke.
        self._stroke_last: np.ndarray = np.zeros(2, dtype=np.float64)

        #: Called with the pivot name and its new position while dragging.
        self.on_motor_dragged: Any = None
        #: Called with every new vertex of the drawn path.
        self.on_point_added: Any = None
        #: Called when a freehand stroke ends.
        self.on_stroke_finished: Any = None

        self.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        self.canvas.draw()

    # -- trajectory ---------------------------------------------------------

    def set_trajectory(
        self,
        frames: list[AnimationFrame],
        params: MechanismParams,
        target_points: np.ndarray | None = None,
        closed: bool = False,
    ) -> AnimationEnvelope:
        """Load a trajectory into the view and fit the axes to it.

        Parameters
        ----------
        frames : list[AnimationFrame]
            The frames of the trajectory.
        params : MechanismParams
            The link dimensions of the trajectory.
        target_points : (N, 2) float64 or None
            The target path points in mm.
        closed : bool
            True when the target path is a cycle that has to be closed.

        Returns
        -------
        AnimationEnvelope
            The bounding box the axes were fitted to.
        """
        self.envelope = self._trajectory_envelope(frames, params, target_points)
        # A new trajectory starts with a clean trail.
        self._trace.clear()
        self.trace_line.set_data([], [])
        targets = np.zeros((0, 2), dtype=np.float64)
        if target_points is not None:
            targets = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
        if targets.size:
            if closed:
                targets = np.vstack([targets, targets[0]])
            self.target_line.set_data(targets[:, 0], targets[:, 1])
        else:
            self.target_line.set_data([], [])
        self.fit_view()
        return self.envelope

    def _trajectory_envelope(
        self,
        frames: list[AnimationFrame],
        params: MechanismParams,
        target_points: np.ndarray | None,
    ) -> AnimationEnvelope:
        """The bounding box of the trajectory in the frame the canvas draws in.

        Parameters
        ----------
        frames : list[AnimationFrame]
            The frames of the trajectory, in chassis coordinates.
        params : MechanismParams
            The link dimensions of the trajectory.
        target_points : (N, 2) float64 or None
            The target path points, in the frame the canvas draws in.

        Returns
        -------
        AnimationEnvelope
            The bounding box of the whole trajectory.
        """
        if self.mount is None:
            return animation_envelope(frames, params, target_points)
        moved = [
            replace(
                frame,
                knee_e=local_to_world(frame.knee_e, self.mount),
                knee_f=local_to_world(frame.knee_f, self.mount),
                foot=local_to_world(frame.foot, self.mount),
            )
            for frame in frames
        ]
        return animation_envelope(moved, params, target_points)

    def fit_view(self) -> None:
        """Show the whole envelope with a margin around it."""
        if self.box is not None:
            margin_x = 0.05 * self.box.width_mm
            margin_y = 0.05 * self.box.height_mm
            self.axes.set_xlim(-margin_x, self.box.width_mm + margin_x)
            self.axes.set_ylim(-margin_y, self.box.height_mm + margin_y)
            self.axes.set_autoscale_on(False)
            self.canvas.draw_idle()
            self._push_home_view()
            return
        if self.envelope is None:
            return
        x_min, x_max, y_min, y_max = self.envelope.limits(self.VIEW_MARGIN)
        self.axes.set_xlim(x_min, x_max)
        self.axes.set_ylim(y_min, y_max)
        self.axes.set_autoscale_on(False)
        self.canvas.draw_idle()
        self._push_home_view()

    def _push_home_view(self) -> None:
        """Make the fitted view the home view of the navigation toolbar.

        The navigation history is dropped first, so the home button always
        returns to the view of the trajectory that is on screen.
        """
        push = getattr(self.toolbar, "push_current", None)
        if push is None:
            return
        try:
            self.toolbar.update()
            push()
        except Exception:  # noqa: BLE001 - the home view is a convenience
            pass

    # -- drawing ------------------------------------------------------------

    def update(
        self,
        params: MechanismParams,
        frame: AnimationFrame,
        trace: bool = True,
    ) -> None:
        """Draw one pose.

        The axis limits are deliberately left alone: the user may have panned
        or zoomed, and a tick of the animation must not undo that.

        Parameters
        ----------
        params : MechanismParams
            Link dimensions.
        frame : AnimationFrame
            The pose to draw.
        trace : bool
            True to leave a trail behind the foot. The first pose of a
            trajectory is drawn without one, because it is not a step of the
            motion.
        """
        base_left = params.base_left
        base_right = params.base_right
        knee_e = frame.knee_e
        knee_f = frame.knee_f
        foot = frame.foot
        if self.mount is not None:
            # The canvas draws the box, so the mechanism is placed in it.
            placed = local_to_world(
                np.vstack([base_left, base_right, knee_e, knee_f, foot]), self.mount
            )
            base_left, base_right, knee_e, knee_f, foot = placed
        chassis_color = "tab:red" if self.out_of_box else CHASSIS_COLOR
        left_color = "tab:red" if self.out_of_box else LEFT_COLOR
        right_color = "tab:red" if self.out_of_box else RIGHT_COLOR
        # The ground chassis runs from the pivot A to the pivot B.
        self.chassis_line.set_data(
            [base_left[0], base_right[0]], [base_left[1], base_right[1]]
        )
        self.chassis_line.set_color(chassis_color)
        # The left chain runs from the pivot A over the knee E to the foot.
        self.left_proximal_line.set_data(
            [base_left[0], knee_e[0]], [base_left[1], knee_e[1]]
        )
        self.left_proximal_line.set_color(left_color)
        self.left_distal_line.set_data(
            [knee_e[0], foot[0]], [knee_e[1], foot[1]]
        )
        self.left_distal_line.set_color(left_color)
        # The right chain runs from the pivot B over the knee F to the foot.
        self.right_proximal_line.set_data(
            [base_right[0], knee_f[0]], [base_right[1], knee_f[1]]
        )
        self.right_proximal_line.set_color(right_color)
        self.right_distal_line.set_data(
            [knee_f[0], foot[0]], [knee_f[1], foot[1]]
        )
        self.right_distal_line.set_color(right_color)
        self.motor_markers.set_data(
            [base_left[0], base_right[0]], [base_left[1], base_right[1]]
        )
        self.motor_markers.set_color(chassis_color)
        self.left_knee_marker.set_data([knee_e[0]], [knee_e[1]])
        self.left_knee_marker.set_color(left_color)
        self.right_knee_marker.set_data([knee_f[0]], [knee_f[1]])
        self.right_knee_marker.set_color(right_color)
        self.foot_marker.set_data([foot[0]], [foot[1]])
        self.foot_marker.set_color("tab:red" if self.out_of_box else FOOT_COLOR)
        if trace:
            self._extend_trace(frame)
        self.canvas.draw_idle()

    def _extend_trace(self, frame: AnimationFrame) -> None:
        """Extend the short trail that follows the foot.

        Parameters
        ----------
        frame : AnimationFrame
            The pose that was drawn.
        """
        if not frame.valid:
            return
        self._trace.append((float(frame.foot[0]), float(frame.foot[1])))
        if len(self._trace) > self.TRACE_LENGTH:
            del self._trace[: len(self._trace) - self.TRACE_LENGTH]
        points = np.asarray(self._trace, dtype=np.float64)
        self.trace_line.set_data(points[:, 0], points[:, 1])

    # -- packaging ----------------------------------------------------------

    def set_packaging(
        self,
        box: PackagingBox | None,
        mount: MotorMount | None,
    ) -> bool:
        """Show the packaging box, its wall margin, and the 5x5 grid.

        Parameters
        ----------
        box : PackagingBox or None
            The box to draw, or None to hide the overlay.
        mount : MotorMount or None
            The chassis motor placement inside the box.

        Returns
        -------
        bool
            True when the overlay was drawn again, False when the box did
            not change and the overlay was left alone.
        """
        self.mount = mount
        if box == self.box:
            # The box did not change, so the overlay stays as it is.
            self.canvas.draw_idle()
            return False
        self._clear_packaging()
        self.box = box
        if box is None:
            self.canvas.draw_idle()
            return True
        self.packaging_artists = draw_packaging_overlay(self.axes, box)
        self.canvas.draw_idle()
        return True

    def _clear_packaging(self) -> None:
        """Remove the packaging overlay from the axes."""
        artists = self.packaging_artists
        for key in ("outer_line", "inner_line", "cell_label"):
            artist = artists.get(key)
            if artist is not None:
                artist.remove()
        for artist in artists.get("clearance_patches", []):
            artist.remove()
        for artist in artists.get("grid_lines", []):
            artist.remove()
        self.packaging_artists = {}

    def set_drawn_path(
        self,
        raw_points: np.ndarray,
        smoothed_points: np.ndarray,
    ) -> None:
        """Draw the path the user drew on the canvas.

        Parameters
        ----------
        raw_points : (N, 2) float64
            The raw vertices of the drawn path, in box coordinates.
        smoothed_points : (N, 2) float64
            The smoothed vertices of the drawn path, in box coordinates.
        """
        raw = np.asarray(raw_points, dtype=np.float64).reshape(-1, 2)
        smooth = np.asarray(smoothed_points, dtype=np.float64).reshape(-1, 2)
        if smooth.size:
            self.drawn_path_line.set_data(smooth[:, 0], smooth[:, 1])
        else:
            self.drawn_path_line.set_data([], [])
        if raw.size:
            self.drawn_waypoints.set_data(raw[:, 0], raw[:, 1])
        else:
            self.drawn_waypoints.set_data([], [])
        self.canvas.draw_idle()

    def set_violations(self, points: np.ndarray, out_of_box: bool) -> None:
        """Mark the joints that leave the safe envelope of the box.

        Parameters
        ----------
        points : (M, 2) float64
            The offending points, in box coordinates.
        out_of_box : bool
            True when the mechanism leaves the safe envelope.
        """
        self.out_of_box = bool(out_of_box)
        array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if array.size:
            self.violation_markers.set_data(array[:, 0], array[:, 1])
        else:
            self.violation_markers.set_data([], [])
        self.canvas.draw_idle()

    # -- interaction --------------------------------------------------------

    def _data_point(self, event: Any) -> np.ndarray:
        """The position of a mouse event, in data coordinates.

        Parameters
        ----------
        event : Any
            The matplotlib mouse event.

        Returns
        -------
        (2,) float64
            The position, in mm.
        """
        inverse = self.axes.transData.inverted()
        x_data, y_data = inverse.transform((float(event.x), float(event.y)))
        return np.array([x_data, y_data], dtype=np.float64)

    def _clamped_point(self, event: Any) -> np.ndarray:
        """The position of a mouse event, clamped into the safe envelope.

        Parameters
        ----------
        event : Any
            The matplotlib mouse event.

        Returns
        -------
        (2,) float64
            The position, in mm, inside the safe envelope of the box.
        """
        point = self._data_point(event)
        if self.box is None:
            return point
        return self.box.clamp_point(point)

    def _pick_motor(self, point: np.ndarray) -> str | None:
        """The pivot under a point, if any.

        Parameters
        ----------
        point : (2,) float64
            The position, in box coordinates.

        Returns
        -------
        str or None
            "A" or "B" when a pivot is close enough, None otherwise.
        """
        if self.mount is None:
            return None
        if float(np.hypot(*(point - self.mount.a))) <= MOTOR_PICK_RADIUS_MM:
            return "A"
        if float(np.hypot(*(point - self.mount.b))) <= MOTOR_PICK_RADIUS_MM:
            return "B"
        return None

    def _notify_motor(self, which: str, point: np.ndarray) -> None:
        """Tell the window that a chassis motor moved.

        Parameters
        ----------
        which : str
            The name of the pivot, "A" or "B".
        point : (2,) float64
            The new position, in box coordinates.
        """
        if self.on_motor_dragged is not None:
            self.on_motor_dragged(which, point)

    def _notify_point(self, point: np.ndarray) -> None:
        """Tell the window that a vertex of the drawn path was added.

        Parameters
        ----------
        point : (2,) float64
            The vertex, in box coordinates.
        """
        if self.on_point_added is not None:
            self.on_point_added(point)

    def _notify_stroke_finished(self) -> None:
        """Tell the window that a freehand stroke ended."""
        if self.on_stroke_finished is not None:
            self.on_stroke_finished()

    def _toolbar_is_active(self) -> bool:
        """True when the navigation toolbar runs a pan or zoom mode.

        Returns
        -------
        bool
            True when the toolbar handles the mouse on its own.
        """
        return bool(getattr(self.toolbar, "mode", None))

    @staticmethod
    def _is_left_button(button: Any) -> bool:
        """True when a matplotlib mouse button is the left one.

        Parameters
        ----------
        button : Any
            The button of the event. Matplotlib hands out an int or a
            MouseButton, but a backend may hand out a name.

        Returns
        -------
        bool
            True for the left mouse button.
        """
        try:
            return int(button) == int(MouseButton.LEFT)
        except (TypeError, ValueError):
            return str(button).strip().lower() == "left"

    def on_scroll(self, event: Any) -> None:
        """Zoom about the cursor when the wheel turns over the axes.

        Parameters
        ----------
        event : Any
            The matplotlib scroll event.
        """
        if event.inaxes is not self.axes:
            return
        step = int(getattr(event, "step", 0) or 0)
        if step == 0:
            button = str(getattr(event, "button", ""))
            step = 1 if button == "up" else -1 if button == "down" else 0
        if step == 0:
            return
        factor = self.WHEEL_FACTOR if step > 0 else 1.0 / self.WHEEL_FACTOR
        self._zoom_at(event.x, event.y, factor)

    def _zoom_at(self, x_pixels: float, y_pixels: float, factor: float) -> None:
        """Scale the view about one point given in display pixels.

        Parameters
        ----------
        x_pixels, y_pixels : float
            The point to keep fixed, in display pixels.
        factor : float
            The factor the span is multiplied with.
        """
        inverse = self.axes.transData.inverted()
        x_data, y_data = inverse.transform((float(x_pixels), float(y_pixels)))
        x_min, x_max = self.axes.get_xlim()
        y_min, y_max = self.axes.get_ylim()
        if x_max <= x_min or y_max <= y_min:
            return
        # Every point keeps its place relative to the cursor, so the point
        # under the cursor stays under the cursor.
        self.axes.set_xlim(
            x_data + (x_min - x_data) * factor,
            x_data + (x_max - x_data) * factor,
        )
        self.axes.set_ylim(
            y_data + (y_min - y_data) * factor,
            y_data + (y_max - y_data) * factor,
        )
        self.axes.set_autoscale_on(False)
        self.canvas.draw_idle()

    def on_press(self, event: Any) -> None:
        """Start the interaction the current mode asks for.

        In the view mode a left drag pans the canvas. In the motor mode a
        left press on a pivot drags it. In the two drawing modes a left
        press appends a vertex, and a left drag records a freehand stroke.

        Parameters
        ----------
        event : Any
            The matplotlib button press event.
        """
        if self._toolbar_is_active():
            return
        button = getattr(event, "button", None)
        if button is None or not self._is_left_button(button):
            return
        if event.inaxes is not self.axes:
            return
        if event.x is None or event.y is None:
            return

        point = self._clamped_point(event)
        if self.mode == "motors":
            which = self._pick_motor(point)
            if which is not None:
                self._drag_target = which
                origin = self.mount.a if which == "A" else self.mount.b
                self._drag_offset = point - origin
                self._notify_motor(which, point - self._drag_offset)
                self.canvas.draw_idle()
                return
        elif self.mode == "waypoints":
            self._notify_point(point)
            return
        elif self.mode == "freehand":
            self._stroke_active = True
            self._stroke_last = point
            self._notify_point(point)
            return

        self._pan_origin = (float(event.x), float(event.y))
        self._pan_limits = (self.axes.get_xlim(), self.axes.get_ylim())

    def on_motion(self, event: Any) -> None:
        """Carry the current interaction out.

        Parameters
        ----------
        event : Any
            The matplotlib motion event.
        """
        if event.x is None or event.y is None:
            return
        if self._drag_target is not None:
            point = self._clamped_point(event)
            self._notify_motor(self._drag_target, point - self._drag_offset)
            return
        if self._stroke_active:
            point = self._clamped_point(event)
            gap = float(np.hypot(*(point - self._stroke_last)))
            if gap >= FREEHAND_MIN_SPACING_MM:
                self._stroke_last = point
                self._notify_point(point)
            return
        if self._pan_origin is None or self._pan_limits is None:
            return
        inverse = self.axes.transData.inverted()
        x_start, y_start = inverse.transform(self._pan_origin)
        x_now, y_now = inverse.transform((float(event.x), float(event.y)))
        (x_min, x_max), (y_min, y_max) = self._pan_limits
        shift_x = x_start - x_now
        shift_y = y_start - y_now
        self.axes.set_xlim(x_min + shift_x, x_max + shift_x)
        self.axes.set_ylim(y_min + shift_y, y_max + shift_y)
        self.axes.set_autoscale_on(False)
        self.canvas.draw_idle()

    def on_release(self, event: Any) -> None:
        """End the current interaction.

        Parameters
        ----------
        event : Any
            The matplotlib button release event.
        """
        if self._drag_target is not None:
            self._drag_target = None
        if self._stroke_active:
            self._stroke_active = False
            self._notify_stroke_finished()
        self._pan_origin = None
        self._pan_limits = None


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

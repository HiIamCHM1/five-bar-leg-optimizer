"""Desktop adapter for the headless robotic-leg engineering suite.

The Lab owns presentation and workflow state. Gait generation, actuator
checks, clearance checks, and candidate ranking remain in the Qt-free
modules. Only candidate comparison uses a worker thread, and no worker is
created while the widget is constructed.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Rectangle
from PySide6.QtCore import QObject, QThread, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import actuators as actuators_module
from . import clearance as clearance_module
from .catalog import MotorCatalogEntry, catalog_motor_radius_mm, entry_to_actuator_spec
from . import comparator as comparator_module
from . import gait as gait_module
from . import gait_presets as gait_preset_module
from .diagnostics import draw_clearance_witnesses
from .extended import ExtendedLinkParams, extended_ik
from .leg_types import (
    ACTUATOR_ASSUMPTIONS,
    ActuatorEvalConfig,
    ActuatorSpec,
    ActuatorSpecs,
    AssumedLoadCase,
    CandidateDesign,
    ClearanceConfig,
    ComparisonMatrixReport,
    ComparisonScenarios,
    EvaluationScenario,
    GaitConfig,
    PhysicalLegGeometry,
    WalkingCycle,
    WorkingMode,
)
from .packaging import (
    MotorMount,
    PackagingBox,
    local_to_world,
    place_path_world,
    world_to_local,
)
from .types import (
    MODE_LEFT_LEFT,
    MODE_O,
    MODE_RIGHT_RIGHT,
    MODE_X,
    EvalConfig,
    TaskPath,
)

__all__ = [
    "ComparisonWorker",
    "DesignDialog",
    "LegLabWidget",
    "MODE_CHOICES",
    "check_physical_clearance",
    "compare_candidate_designs",
    "evaluate_actuator_requirements",
    "generate_walking_cycle",
]

MODE_CHOICES: tuple[tuple[str, WorkingMode], ...] = (
    ("O outward (-1, +1)", MODE_O),
    ("X inward (+1, -1)", MODE_X),
    ("<< left-left (-1, -1)", MODE_LEFT_LEFT),
    (">> right-right (+1, +1)", MODE_RIGHT_RIGHT),
)

OPTIMIZER_CANDIDATE_NAME = "Optimizer (Auto-Synced)"
MATRIX_COLUMNS: tuple[str, ...] = (
    "Rank",
    "Design",
    "Dimensions [mm]",
    "Verdict",
    "Length [mm]",
    "Worst Motor Load",
    "Min Gap [mm]",
)


def generate_walking_cycle(gait_config: GaitConfig, mount: MotorMount | None = None):
    """Forward to the headless analytical gait generator."""
    return gait_module.generate_walking_cycle(gait_config, mount=mount)


def _is_tilted_mount(mount: MotorMount | None) -> bool:
    """Whether world and chassis axes differ beyond numerical noise."""
    return mount is not None and abs(mount.angle_rad) > 1e-9


def _world_horizontal_cycle(
    cycle: WalkingCycle, mount: MotorMount
) -> WalkingCycle:
    """Adapt an unmounted analytical cycle to a tilted world/chassis pair.

    The source samples describe world-horizontal ground. Their world placement
    is a pure translation below the motor midpoint; positions, velocities, and
    accelerations are then rotated into the chassis frame for the headless
    solvers. ``task_path`` retains the world samples for both plotting cards.
    """
    world_points = place_path_world(
        cycle.p_mm, mount, x_center_mm=cycle.stride_center_x_mm
    )
    chassis_points = world_to_local(world_points, mount)
    angle = -mount.angle_rad
    rotation = np.array(
        [
            [math.cos(angle), -math.sin(angle)],
            [math.sin(angle), math.cos(angle)],
        ],
        dtype=np.float64,
    )
    return replace(
        cycle,
        task_path=TaskPath(
            points=world_points,
            name=cycle.task_path.name,
            closed=cycle.task_path.closed,
        ),
        p_mm=chassis_points,
        v_mm_s=np.asarray(cycle.v_mm_s, dtype=np.float64) @ rotation.T,
        a_mm_s2=np.asarray(cycle.a_mm_s2, dtype=np.float64) @ rotation.T,
        mount=mount,
    )


def evaluate_actuator_requirements(
    params,
    cycle,
    load_cases,
    actuator_specs,
    config: ActuatorEvalConfig | None = None,
):
    """Forward to the headless actuator evaluator."""
    return actuators_module.evaluate_actuator_requirements(
        params, cycle, load_cases, actuator_specs, config
    )


def check_physical_clearance(
    params,
    cycle,
    geometry: PhysicalLegGeometry,
    config: ClearanceConfig | None = None,
):
    """Forward to the headless physical-clearance evaluator."""
    return clearance_module.check_physical_clearance(params, cycle, geometry, config)


def compare_candidate_designs(designs, scenarios):
    """Forward to the headless candidate comparator."""
    return comparator_module.compare_candidate_designs(designs, scenarios)


def _spin(
    minimum: float,
    maximum: float,
    value: float,
    decimals: int = 2,
    step: float = 1.0,
) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    box.setMinimumWidth(110)
    return box


def _wrapped_label(text: str = "", *, bold: bool = False) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    if bold:
        font = label.font()
        font.setBold(True)
        label.setFont(font)
    return label


def _scroll_panel(widget: QWidget, minimum_width: int = 0) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(widget)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setMinimumHeight(0)
    scroll.setMinimumWidth(minimum_width)
    scroll.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
    return scroll


def _format_mm(value: float | None) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if math.isnan(number):
        return "n/a"
    if math.isinf(number):
        return "no active pair"
    return f"{number:.2f}"


def _format_fraction(value: float | None) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number * 100.0:.1f}%"


def _source_tag(design: CandidateDesign) -> str:
    text = design.source.strip().lower()
    if design.name == OPTIMIZER_CANDIDATE_NAME or "optimizer" in text:
        return "Auto-synced"
    if "preset" in text or design.name == "Baseline":
        return "Preset"
    return "Custom"


def _dimensions_text(design: CandidateDesign) -> str:
    params = design.params
    return (
        f"d {params.d:.1f} · a_L {params.a_l:.1f} · b_L {params.b_l:.1f} · "
        f"a_R {params.a_r:.1f} · b_R {params.b_r:.1f} · toe {params.toe_length_mm:.1f}"
    )


def _figure_and_toolbar(parent: QWidget, height: int = 400):
    figure = Figure(figsize=(8.0, 4.8), layout="constrained")
    canvas = FigureCanvasQTAgg(figure)
    canvas.setParent(parent)
    canvas.setMinimumHeight(height)
    canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    toolbar = NavigationToolbar2QT(canvas, parent)
    toolbar.setParent(parent)
    return figure, canvas, toolbar


def _capsule_points(start, end, radius: float) -> np.ndarray:
    """Return the data-coordinate outline for a link centreline capsule."""
    first = np.asarray(start, dtype=np.float64).reshape(2)
    second = np.asarray(end, dtype=np.float64).reshape(2)
    delta = second - first
    angle = math.atan2(float(delta[1]), float(delta[0]))
    angles_end = np.linspace(angle - math.pi / 2.0, angle + math.pi / 2.0, 17)
    angles_start = np.linspace(angle + math.pi / 2.0, angle + 3.0 * math.pi / 2.0, 17)
    return np.vstack(
        (
            second + radius * np.column_stack((np.cos(angles_end), np.sin(angles_end))),
            first + radius * np.column_stack((np.cos(angles_start), np.sin(angles_start))),
        )
    )


def _capsule(start, end, radius: float, **kwargs) -> Polygon:
    """Return a data-coordinate capsule patch for a link centreline."""
    return Polygon(_capsule_points(start, end, radius), closed=True, **kwargs)


def _resample_closed_path(points, count: int) -> np.ndarray:
    """Resample a closed polyline at equal arc-length fractions."""
    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if array.shape[0] < 2 or not np.all(np.isfinite(array)):
        raise ValueError("the Optimizer path needs at least two finite points")
    if np.allclose(array[0], array[-1]):
        array = array[:-1]
    if array.shape[0] < 2:
        raise ValueError("the Optimizer path needs two distinct points")
    closed = np.vstack((array, array[0]))
    lengths = np.hypot(*np.diff(closed, axis=0).T)
    keep = np.concatenate(([True], lengths > 1e-12))
    closed = closed[keep]
    if closed.shape[0] < 3 or not np.allclose(closed[0], closed[-1]):
        closed = np.vstack((closed, closed[0]))
    lengths = np.hypot(*np.diff(closed, axis=0).T)
    total = float(np.sum(lengths))
    if total <= 1e-12:
        raise ValueError("the Optimizer path has zero length")
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    targets = np.arange(int(count), dtype=np.float64) * total / int(count)
    return np.column_stack(
        [np.interp(targets, cumulative, closed[:, axis]) for axis in (0, 1)]
    )


class DesignDialog(QDialog):
    """Modal editor for one custom or inspected candidate."""

    def __init__(
        self, design: CandidateDesign | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._design = design
        self.setWindowTitle("Edit Leg Design" if design is not None else "Add Custom Design")
        self.setMinimumWidth(360)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        params = design.params if design is not None else ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
        self.name_edit = QLineEdit(design.name if design is not None else "Custom Design")
        self.d_spin = _spin(1.0, 2000.0, params.d)
        self.a_l_spin = _spin(1.0, 2000.0, params.a_l)
        self.b_l_spin = _spin(1.0, 2000.0, params.b_l)
        self.a_r_spin = _spin(1.0, 2000.0, params.a_r)
        self.b_r_spin = _spin(1.0, 2000.0, params.b_r)
        self.toe_spin = _spin(0.0, 500.0, params.toe_length_mm)
        self.toe_angle_spin = _spin(-180.0, 180.0, params.toe_angle_deg, 1)
        self.mode_combo = QComboBox()
        for label, mode in MODE_CHOICES:
            self.mode_combo.addItem(label, mode)
        mode = design.eval_config.mode if design is not None else MODE_O
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(mode)))
        for label, widget in (
            ("Name", self.name_edit),
            ("d [mm]", self.d_spin),
            ("a_L [mm]", self.a_l_spin),
            ("b_L [mm]", self.b_l_spin),
            ("a_R [mm]", self.a_r_spin),
            ("b_R [mm]", self.b_r_spin),
            ("Toe [mm]", self.toe_spin),
            ("Toe angle [deg]", self.toe_angle_spin),
            ("Working mode", self.mode_combo),
        ):
            form.addRow(label, widget)
        if design is not None and design.mount is not None:
            self.d_spin.setEnabled(False)
            form.addRow(_wrapped_label("Mounted designs keep d equal to the Optimizer motor spacing."))
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def candidate(self) -> CandidateDesign:
        """Build the edited candidate."""
        if not self.name_edit.text().strip():
            raise ValueError("the design name cannot be empty")
        config = (
            replace(self._design.eval_config, mode=self.mode_combo.currentData())
            if self._design is not None
            else EvalConfig(mode=self.mode_combo.currentData())
        )
        return CandidateDesign(
            name=self.name_edit.text().strip(),
            params=ExtendedLinkParams(
                d=float(self.d_spin.value()),
                a_l=float(self.a_l_spin.value()),
                b_l=float(self.b_l_spin.value()),
                a_r=float(self.a_r_spin.value()),
                b_r=float(self.b_r_spin.value()),
                toe_length_mm=float(self.toe_spin.value()),
                toe_angle_deg=float(self.toe_angle_spin.value()),
            ),
            eval_config=config,
            mount=self._design.mount if self._design is not None else None,
            box=self._design.box if self._design is not None else None,
            source="custom",
        )


class ComparisonWorker(QObject):
    """Run candidate comparison without owning or touching widgets."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, designs, scenarios) -> None:
        super().__init__()
        self._designs = tuple(designs)
        self._scenarios = scenarios

    @Slot()
    def run(self) -> None:
        try:
            report = compare_candidate_designs(self._designs, self._scenarios)
        except Exception as exc:  # noqa: BLE001 - report worker failures in the GUI
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(report)


class LegLabWidget(QWidget):
    """Candidate browser, path bridge, and four-card engineering workspace."""

    current_candidate_requested = Signal()
    comparison_finished = Signal(object)
    comparison_failed = Signal(str)
    gait_to_optimizer_requested = Signal(object)
    optimizer_path_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.candidates: list[CandidateDesign] = []
        self.current_candidate: CandidateDesign | None = None
        self.matrix_report: ComparisonMatrixReport | None = None
        self.optimizer_attached = False
        self.witness_artists: list = []
        self._cycle: WalkingCycle | None = None
        self._preset_trajectory = None
        self._actuator_report = None
        self._clearance_report = None
        self._candidate_verdicts: dict[str, str] = {}
        self._optimizer_path: TaskPath | None = None
        self._poses: dict[str, np.ndarray] | None = None
        self._animation_index = 0.0
        self._gait_axis_limits: tuple[float, float, float, float] | None = None
        self._gait_axes = None
        self._gait_pose_artists: dict[str, object] = {}
        self._clearance_axis_limits: tuple[float, float, float, float] | None = None
        self._clearance_left_axes = None
        self._clearance_left_pose_artists: dict[str, object] = {}
        self.torque_left_marker = None
        self.torque_right_marker = None
        self._thread: QThread | None = None
        self._worker: ComparisonWorker | None = None
        self._build_controls()
        self._build_results()
        self._assemble()
        self._refresh_design_list()
        self._show_empty_state()

    # -- construction -------------------------------------------------------

    def _build_controls(self) -> None:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 12, 8)
        layout.setSpacing(8)

        designs = QGroupBox("1. Leg Designs")
        designs_layout = QVBoxLayout(designs)
        self.design_table = QTableWidget(0, 2)
        self.design_table.setHorizontalHeaderLabels(["Design", ""])
        self.design_table.horizontalHeader().setVisible(False)
        self.design_table.verticalHeader().setVisible(False)
        self.design_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.design_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.design_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.design_table.setMinimumHeight(170)
        self.design_table.setMaximumHeight(280)
        self.design_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.design_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.design_table.cellClicked.connect(self._on_design_row_clicked)
        designs_layout.addWidget(self.design_table)
        self.empty_label = _wrapped_label(
            "No leg designs loaded. Add a custom design, load JSON, or press Reset."
        )
        designs_layout.addWidget(self.empty_label)

        button_grid = QGridLayout()
        self.add_candidate_button = QPushButton("+ Add Custom Design")
        self.add_candidate_button.clicked.connect(self.open_add_dialog)
        self.load_json_button = QPushButton("Load JSON")
        self.load_json_button.clicked.connect(self.load_candidates_dialog)
        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self.reset_designs)
        self.clear_all_button = QPushButton("Clear All")
        self.clear_all_button.clicked.connect(self.clear_all)
        button_grid.addWidget(self.add_candidate_button, 0, 0, 1, 2)
        button_grid.addWidget(self.load_json_button, 1, 0)
        button_grid.addWidget(self.reset_button, 1, 1)
        button_grid.addWidget(self.clear_all_button, 2, 0, 1, 2)
        designs_layout.addLayout(button_grid)
        self.import_current_button = QPushButton("Sync Optimizer Now")
        self.import_current_button.clicked.connect(self._on_import_current)
        self.import_current_button.setVisible(False)
        designs_layout.addWidget(self.import_current_button)
        layout.addWidget(designs)

        scenario = QGroupBox("2. Shared Test Scenario")
        scenario_layout = QVBoxLayout(scenario)
        path_form = QFormLayout()
        path_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.path_source_combo = QComboBox()
        self.path_source_combo.addItem("Standard Walking Gait", "standard")
        self.path_source_combo.addItem("Optimizer's Custom Path", "custom")
        self.path_source_combo.addItem("Gait Preset Library", "preset")
        self.path_source_combo.currentIndexChanged.connect(self._on_path_source_changed)
        path_form.addRow("Path Source", self.path_source_combo)
        scenario_layout.addLayout(path_form)
        self.send_gait_button = QPushButton("Send Gait to Optimizer")
        self.send_gait_button.clicked.connect(self.send_gait_to_optimizer)
        scenario_layout.addWidget(self.send_gait_button)
        self.path_note_label = _wrapped_label(
            "Walking Gait keeps stance and swing loads separate. Send Gait to Optimizer copies the chassis-frame cycle to Path A."
        )
        scenario_layout.addWidget(self.path_note_label)

        gait_form = QFormLayout()
        gait_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.ride_spin = _spin(20.0, 400.0, 120.0)
        self.travel_spin = _spin(1.0, 200.0, 20.0)
        self.swing_spin = _spin(0.1, 200.0, 10.0)
        self.period_spin = _spin(0.2, 10.0, 2.0)
        self.duty_spin = _spin(0.25, 0.90, 0.6)
        self.samples_spin = _spin(20, 1000, 40, 0)
        self.stride_spin = _spin(0.0, 2000.0, 50.0)
        for label, widget in (
            ("Ride height [mm]", self.ride_spin),
            ("Step length [mm]", self.travel_spin),
            ("Foot lift [mm]", self.swing_spin),
            ("Step period [s]", self.period_spin),
            ("Duty factor", self.duty_spin),
            ("Samples", self.samples_spin),
            ("Fixed stride centre [mm]", self.stride_spin),
        ):
            gait_form.addRow(label, widget)
        scenario_layout.addLayout(gait_form)

        self.preset_controls = QWidget()
        preset_form = QFormLayout(self.preset_controls)
        preset_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.preset_combo = QComboBox()
        for spec in gait_preset_module.list_gait_presets():
            self.preset_combo.addItem(spec.preset_id, spec.preset_id)
        self.preset_scale_combo = QComboBox()
        for label, mode in (
            ("Relative to H", "relative"),
            ("Absolute (mm)", "absolute"),
            ("Original Robot", "use_original_dimensions"),
        ):
            self.preset_scale_combo.addItem(label, mode)
        self.preset_keep_h_check = QCheckBox("Keep current H")
        self.preset_keep_h_check.setChecked(False)
        self.preset_h_spin = _spin(1.0, 2000.0, 120.0)
        self.preset_period_spin = _spin(0.05, 30.0, 0.80, decimals=3)
        self.preset_riser_spin = _spin(1.0, 2000.0, 178.0)
        self.preset_tread_spin = _spin(1.0, 2000.0, 279.0)
        self.preset_metadata_label = _wrapped_label("")
        self.preset_hip_warning_label = _wrapped_label("")
        self.preset_hip_warning_label.setStyleSheet(
            "background: #b91c1c; color: white; font-weight: bold; padding: 6px;"
        )
        self.preset_safe_h_button = QPushButton("Set Safe H Below Motors")
        self.preset_safe_h_button.clicked.connect(self._on_set_safe_h_clicked)
        hip_warning_row = QHBoxLayout()
        hip_warning_row.addWidget(self.preset_hip_warning_label, 1)
        hip_warning_row.addWidget(self.preset_safe_h_button)
        self.preset_hip_warning_label.setVisible(False)
        self.preset_safe_h_button.setVisible(False)
        for label, widget in (
            ("Preset", self.preset_combo),
            ("Scale mode", self.preset_scale_combo),
            ("H [mm]", self.preset_h_spin),
            ("Period / Swing [s]", self.preset_period_spin),
            ("Riser [mm]", self.preset_riser_spin),
            ("Tread [mm]", self.preset_tread_spin),
        ):
            preset_form.addRow(label, widget)
        preset_form.addRow(self.preset_keep_h_check)
        preset_form.addRow(self.preset_metadata_label)
        preset_form.addRow(hip_warning_row)
        scenario_layout.addWidget(self.preset_controls)
        self.preset_controls.setVisible(False)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        self.preset_scale_combo.currentIndexChanged.connect(self._on_preset_scale_selected)
        self.preset_h_spin.valueChanged.connect(self._on_preset_h_changed)
        self._sync_preset_controls(reset_dimensions=True, reset_timing=True)

        self.auto_center_check = QCheckBox("Auto-center stride under motors (x = d / 2)")
        self.auto_center_check.setChecked(True)
        self.auto_center_check.toggled.connect(self._on_auto_center_toggled)
        scenario_layout.addWidget(self.auto_center_check)
        self.stride_spin.setEnabled(False)

        motor_group = QGroupBox("Foot Load && Motor Limits")
        motor_form = QFormLayout(motor_group)
        motor_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.load_spin = _spin(0.0, 5000.0, 30.0)
        self.stall_spin = _spin(0.0, 5000.0, 10.0, decimals=6)
        self.peak_spin = _spin(0.0, 5000.0, 12.0, decimals=6)
        self.continuous_spin = _spin(0.0, 5000.0, 5.0, decimals=6)
        self.no_load_spin = _spin(0.0, 500.0, 30.0, decimals=6)
        self.max_speed_spin = _spin(0.0, 500.0, 25.0, decimals=6)
        for widget in (
            self.stall_spin,
            self.peak_spin,
            self.continuous_spin,
            self.no_load_spin,
            self.max_speed_spin,
        ):
            widget.setSpecialValueText("not specified")
        self.loaded_motor_name_label = _wrapped_label("Motor source: manual inputs")
        self.catalog_motor_label = self.loaded_motor_name_label
        motor_form.addRow(self.loaded_motor_name_label)
        for label, widget in (
            ("Stance load [N]", self.load_spin),
            ("Stall [N m]", self.stall_spin),
            ("Peak [N m]", self.peak_spin),
            ("Continuous [N m]", self.continuous_spin),
            ("No-load [rad/s]", self.no_load_spin),
            ("Max speed [rad/s]", self.max_speed_spin),
        ):
            motor_form.addRow(label, widget)
        scenario_layout.addWidget(motor_group)

        clearance_group = QGroupBox("Physical Clearance Rules")
        clearance_form = QFormLayout(clearance_group)
        clearance_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.min_clearance_spin = _spin(0.0, 50.0, 0.5)
        self.min_hinge_spin = _spin(0.0, 180.0, 5.0, 1)
        self.motor_radius_spin = _spin(2.0, 150.0, 20.0, decimals=2, step=0.5)
        self.motor_radius_source_label = _wrapped_label("default 20.0 mm")
        self.motor_radius_source_label.setStyleSheet("color: #64748b;")
        clearance_form.addRow("Min gap [mm]", self.min_clearance_spin)
        clearance_form.addRow("Min hinge [deg]", self.min_hinge_spin)
        clearance_form.addRow("Motor radius [mm]", self.motor_radius_spin)
        clearance_form.addRow(self.motor_radius_source_label)
        self.motor_radius_spin.valueChanged.connect(self._on_motor_radius_changed)
        scenario_layout.addWidget(clearance_group)
        layout.addWidget(scenario)

        actions = QGroupBox("Active Design")
        actions_layout = QGridLayout(actions)
        self.gait_button = QPushButton("Refresh Gait")
        self.gait_button.clicked.connect(self.run_gait)
        self.actuator_button = QPushButton("Actuator Report")
        self.actuator_button.clicked.connect(self.run_actuator)
        self.clearance_button = QPushButton("Clearance Report")
        self.clearance_button.clicked.connect(self.run_clearance)
        self.refresh_button = QPushButton("Refresh Active Design")
        self.refresh_button.clicked.connect(self.refresh_active_design)
        actions_layout.addWidget(self.refresh_button, 0, 0, 1, 2)
        actions_layout.addWidget(self.gait_button, 1, 0)
        actions_layout.addWidget(self.actuator_button, 1, 1)
        actions_layout.addWidget(self.clearance_button, 2, 0, 1, 2)
        layout.addWidget(actions)
        self.status_label = _wrapped_label("Ready.")
        layout.addWidget(self.status_label)
        layout.addStretch(1)

        # Legacy edit state remains available to callers, but the visible
        # workflow uses the modal editor and candidate cards.
        self.name_edit = QLineEdit("Baseline")
        self.d_spin = _spin(1.0, 2000.0, 100.0)
        self.a_l_spin = _spin(1.0, 2000.0, 90.0)
        self.b_l_spin = _spin(1.0, 2000.0, 60.0)
        self.a_r_spin = _spin(1.0, 2000.0, 90.0)
        self.b_r_spin = _spin(1.0, 2000.0, 60.0)
        self.toe_spin = _spin(0.0, 500.0, 0.0)
        self.toe_angle_spin = _spin(-180.0, 180.0, 0.0, 1)
        self.mode_combo = QComboBox()
        for label, mode in MODE_CHOICES:
            self.mode_combo.addItem(label, mode)
        self.candidate_combo = QComboBox()

        for widget in (
            self.ride_spin,
            self.travel_spin,
            self.swing_spin,
            self.period_spin,
            self.duty_spin,
            self.samples_spin,
            self.stride_spin,
            self.load_spin,
            self.stall_spin,
            self.peak_spin,
            self.continuous_spin,
            self.no_load_spin,
            self.max_speed_spin,
            self.min_clearance_spin,
            self.min_hinge_spin,
            self.preset_period_spin,
            self.preset_riser_spin,
            self.preset_tread_spin,
        ):
            widget.valueChanged.connect(self._on_scenario_changed)
        self.controls_panel = panel
        self.controls_scroll = _scroll_panel(panel, 340)

    def _build_results(self) -> None:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 12, 8)
        layout.setSpacing(12)

        inspector = QGroupBox("Active Design Inspector")
        inspector_layout = QVBoxLayout(inspector)
        heading = QHBoxLayout()
        self.inspector_name_label = _wrapped_label("No design selected", bold=True)
        self.inspector_source_label = _wrapped_label("")
        self.inspector_verdict_label = _wrapped_label("NOT VERIFIED", bold=True)
        self.edit_design_button = QPushButton("Edit Dimensions")
        self.edit_design_button.clicked.connect(self.edit_current_candidate)
        self.edit_design_button.setEnabled(False)
        heading.addWidget(self.inspector_name_label, 1)
        heading.addWidget(self.inspector_source_label)
        heading.addWidget(self.inspector_verdict_label)
        heading.addWidget(self.edit_design_button)
        inspector_layout.addLayout(heading)
        self.dimensions_label = _wrapped_label("")
        inspector_layout.addWidget(self.dimensions_label)
        kpis = QHBoxLayout()
        self.length_kpi = self._kpi_card("Total Moving Link Length", "n/a")
        self.motor_kpi = self._kpi_card("Worst Motor Load", "n/a")
        self.gap_kpi = self._kpi_card("Tightest Physical Gap", "n/a")
        for card in (self.length_kpi, self.motor_kpi, self.gap_kpi):
            kpis.addWidget(card, 1)
        inspector_layout.addLayout(kpis)
        layout.addWidget(inspector)

        gait_card = QGroupBox("1. Live 5-Bar Leg && Gait Cycle Animation")
        gait_layout = QVBoxLayout(gait_card)
        self.gait_figure, self.gait_canvas, self.gait_toolbar = _figure_and_toolbar(gait_card)
        self.animation_canvas = self.gait_canvas
        gait_layout.addWidget(self.gait_toolbar)
        gait_layout.addWidget(self.gait_canvas)
        playback = QHBoxLayout()
        self.animation_button = QPushButton("Play")
        self.animation_button.clicked.connect(self.toggle_animation)
        self.animation_speed_combo = QComboBox()
        for label, factor in (("0.5x", 0.5), ("1.0x", 1.0), ("2.0x", 2.0)):
            self.animation_speed_combo.addItem(label, factor)
        self.animation_speed_combo.setCurrentIndex(1)
        self.animation_slider = QSlider(Qt.Orientation.Horizontal)
        self.animation_slider.setRange(0, 0)
        self.animation_slider.valueChanged.connect(self._on_animation_slider)
        self.phase_label = QLabel("STANCE")
        self.phase_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.phase_label.setMinimumWidth(80)
        playback.addWidget(self.animation_button)
        playback.addWidget(QLabel("Speed"))
        playback.addWidget(self.animation_speed_combo)
        playback.addWidget(self.animation_slider, 1)
        playback.addWidget(self.phase_label)
        gait_layout.addLayout(playback)
        self.telemetry_label = _wrapped_label("Time: n/a")
        gait_layout.addWidget(self.telemetry_label)
        layout.addWidget(gait_card)
        self.animation_timer = QTimer(self)
        self.animation_timer.setInterval(50)
        self.animation_timer.timeout.connect(self._on_animation_tick)

        clearance_card = QGroupBox("2. Physical Self-Collision && Clearance Map")
        clearance_layout = QHBoxLayout(clearance_card)
        clearance_plot = QVBoxLayout()
        self.clearance_figure, self.clearance_canvas, self.clearance_toolbar = _figure_and_toolbar(clearance_card)
        clearance_plot.addWidget(self.clearance_toolbar)
        self.clearance_explainer_label = _wrapped_label(
            "2.5D Z-layered check: stacked links on different Z-planes can cross "
            "safely; close-up shows the worst frame across the full cycle."
        )
        self.clearance_explainer_label.setStyleSheet("color: #64748b;")
        clearance_plot.addWidget(self.clearance_explainer_label)
        clearance_plot.addWidget(self.clearance_canvas)
        clearance_layout.addLayout(clearance_plot, 1)
        clearance_side = QVBoxLayout()
        self.clearance_sync_check = QCheckBox("Sync with animation")
        self.clearance_sync_check.setChecked(False)
        self.clearance_sync_check.toggled.connect(self._on_clearance_sync_toggled)
        clearance_side.addWidget(self.clearance_sync_check)
        self.clearance_summary_label = _wrapped_label("No clearance report yet.")
        self.clearance_finding_label = _wrapped_label("")
        clearance_side.addWidget(self.clearance_summary_label)
        clearance_side.addWidget(self.clearance_finding_label)
        clearance_side.addStretch(1)
        clearance_layout.addLayout(clearance_side)
        layout.addWidget(clearance_card)

        torque_card = QGroupBox("3. Actuator Torque–Speed Check")
        torque_layout = QHBoxLayout(torque_card)
        torque_plot = QVBoxLayout()
        self.torque_figure, self.torque_canvas, self.torque_toolbar = _figure_and_toolbar(torque_card)
        torque_plot.addWidget(self.torque_toolbar)
        torque_plot.addWidget(self.torque_canvas)
        torque_layout.addLayout(torque_plot, 1)
        torque_side = QVBoxLayout()
        self.zoom_loops_check = QCheckBox("Zoom to operating loops")
        self.zoom_loops_check.setChecked(False)
        self.zoom_loops_check.toggled.connect(self._on_zoom_loops_toggled)
        torque_side.addWidget(self.zoom_loops_check)
        self.peak_speed_bar = self._utilization_bar()
        self.torque_speed_bar = self._utilization_bar()
        self.continuous_bar = self._utilization_bar()
        for label, bar in (
            ("Peak Speed", self.peak_speed_bar),
            ("Torque-at-Speed", self.torque_speed_bar),
            ("Continuous RMS", self.continuous_bar),
        ):
            torque_side.addWidget(QLabel(label))
            torque_side.addWidget(bar)
        self.torque_summary_label = _wrapped_label("No actuator report yet.")
        self.findings_label = _wrapped_label("No findings.")
        self.assumptions_label = _wrapped_label("\n".join(ACTUATOR_ASSUMPTIONS))
        torque_side.addWidget(self.torque_summary_label)
        torque_side.addWidget(self.findings_label)
        torque_side.addWidget(_wrapped_label("Quasi-static assumptions", bold=True))
        torque_side.addWidget(self.assumptions_label)
        torque_side.addStretch(1)
        torque_layout.addLayout(torque_side)
        layout.addWidget(torque_card)

        matrix_card = QGroupBox("4. Candidate Comparison Matrix")
        matrix_layout = QVBoxLayout(matrix_card)
        matrix_controls = QHBoxLayout()
        self.ranking_combo = QComboBox()
        self.ranking_combo.addItem("Total Length", "total_length")
        self.ranking_combo.addItem("Actuator Margin", "actuator_margin")
        self.ranking_combo.addItem("Physical Clearance", "clearance")
        self.compare_button = QPushButton("Refresh / Compare")
        self.compare_button.clicked.connect(self.run_comparison)
        matrix_controls.addWidget(QLabel("Rank by"))
        matrix_controls.addWidget(self.ranking_combo)
        matrix_controls.addStretch(1)
        matrix_controls.addWidget(self.compare_button)
        matrix_layout.addLayout(matrix_controls)
        self.matrix_table = QTableWidget(0, len(MATRIX_COLUMNS))
        self.matrix_table.setHorizontalHeaderLabels(list(MATRIX_COLUMNS))
        self.matrix_table.verticalHeader().setVisible(False)
        self.matrix_table.setWordWrap(True)
        self.matrix_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.matrix_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.matrix_table.setMinimumHeight(300)
        self.matrix_table.setSortingEnabled(True)
        header = self.matrix_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.matrix_table.cellClicked.connect(self._on_matrix_row_clicked)
        matrix_layout.addWidget(self.matrix_table)
        self.verdict_label = _wrapped_label("No comparison yet.", bold=True)
        self.tradeoff_label = _wrapped_label("")
        matrix_layout.addWidget(self.verdict_label)
        matrix_layout.addWidget(self.tradeoff_label)
        layout.addWidget(matrix_card)
        layout.addStretch(1)
        self.results_panel = panel
        self.results_scroll = _scroll_panel(panel, 680)

    @staticmethod
    def _kpi_card(title: str, value: str) -> QGroupBox:
        card = QGroupBox(title)
        layout = QVBoxLayout(card)
        label = _wrapped_label(value, bold=True)
        label.setObjectName("kpiValue")
        layout.addWidget(label)
        card.setProperty("valueLabel", label)
        return card

    @staticmethod
    def _utilization_bar() -> QProgressBar:
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setFormat("n/a")
        bar.setMinimumWidth(210)
        return bar

    def _assemble(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.controls_scroll)
        splitter.addWidget(self.results_scroll)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 1100])
        self.lab_splitter = splitter
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)

    # -- candidate management ----------------------------------------------

    @property
    def selected_candidate(self) -> CandidateDesign | None:
        return self.current_candidate

    def import_candidate(self, design: CandidateDesign) -> CandidateDesign:
        """Upsert a candidate by name and inspect it immediately."""
        for index, existing in enumerate(self.candidates):
            if existing.name == design.name:
                self.candidates[index] = design
                break
        else:
            self.candidates.append(design)
        self.current_candidate = design
        self._candidate_verdicts[design.name] = "not_verified"
        self._cycle = None
        self._actuator_report = None
        self._clearance_report = None
        self._sync_mode_from_candidate()
        self._refresh_design_list()
        self._refresh_candidate_combo(design.name)
        self._update_inspector()
        self.status_label.setText(
            f"Imported {design.name!r}: {design.params.total_length:.1f} mm of moving links."
        )
        try:
            self.refresh_active_design()
        except Exception as exc:  # noqa: BLE001 - keep a bad candidate inspectable
            self.status_label.setText(f"Evaluation failed: {type(exc).__name__}: {exc}")
        return design

    def add_candidate_from_inputs(self) -> CandidateDesign | None:
        """Compatibility helper using the legacy edit state."""
        try:
            design = CandidateDesign(
                name=self.name_edit.text().strip() or "Candidate",
                params=ExtendedLinkParams(
                    d=float(self.d_spin.value()),
                    a_l=float(self.a_l_spin.value()),
                    b_l=float(self.b_l_spin.value()),
                    a_r=float(self.a_r_spin.value()),
                    b_r=float(self.b_r_spin.value()),
                    toe_length_mm=float(self.toe_spin.value()),
                    toe_angle_deg=float(self.toe_angle_spin.value()),
                ),
                eval_config=self.current_eval_config(),
                source="custom",
            )
        except ValueError as exc:
            self.status_label.setText(f"The candidate was refused: {exc}")
            return None
        return self.import_candidate(design)

    def open_add_dialog(self) -> CandidateDesign | None:
        dialog = DesignDialog(parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        try:
            return self.import_candidate(dialog.candidate())
        except ValueError as exc:
            self.status_label.setText(f"The candidate was refused: {exc}")
            return None

    def edit_current_candidate(self) -> CandidateDesign | None:
        if self.current_candidate is None:
            self.status_label.setText("Select a design before editing.")
            return None
        dialog = DesignDialog(self.current_candidate, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        try:
            edited = dialog.candidate()
        except ValueError as exc:
            self.status_label.setText(f"The edit was refused: {exc}")
            return None
        previous = self.current_candidate.name
        if edited.name != previous:
            self.candidates = [c for c in self.candidates if c.name != previous]
            self._candidate_verdicts.pop(previous, None)
        return self.import_candidate(edited)

    def _on_import_current(self) -> None:
        if self.optimizer_attached:
            self.current_candidate_requested.emit()
        else:
            self.add_candidate_from_inputs()

    def _refresh_design_list(self) -> None:
        selected = self.current_candidate.name if self.current_candidate is not None else None
        self.design_table.blockSignals(True)
        self.design_table.setRowCount(len(self.candidates))
        for row, design in enumerate(self.candidates):
            verdict = self._candidate_verdicts.get(design.name, "not_verified")
            badge = {"pass": "PASS", "fail": "FAIL"}.get(verdict, "NOT VERIFIED")
            text = (
                f"{design.name}    [{_source_tag(design)}]    [{badge}]\n"
                f"{_dimensions_text(design)}\n"
                f"Total moving links: {design.params.total_length:.1f} mm"
            )
            item = QTableWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, design.name)
            self.design_table.setItem(row, 0, item)
            remove = QPushButton("×")
            remove.setToolTip(f"Remove {design.name}")
            remove.setMaximumWidth(34)
            remove.clicked.connect(lambda _checked=False, name=design.name: self.remove_candidate(name))
            self.design_table.setCellWidget(row, 1, remove)
            self.design_table.setRowHeight(row, 76)
            if design.name == selected:
                self.design_table.selectRow(row)
        self.design_table.blockSignals(False)
        self.empty_label.setVisible(not self.candidates)

    def _refresh_candidate_combo(self, selected: str | None = None) -> None:
        self.candidate_combo.blockSignals(True)
        self.candidate_combo.clear()
        for design in self.candidates:
            self.candidate_combo.addItem(design.name)
        if selected is not None:
            index = self.candidate_combo.findText(selected)
            if index >= 0:
                self.candidate_combo.setCurrentIndex(index)
        self.candidate_combo.blockSignals(False)

    def _on_candidate_selected(self, index: int) -> None:
        if 0 <= index < len(self.candidates):
            self._select_candidate(self.candidates[index].name)

    def _on_design_row_clicked(self, row: int, column: int) -> None:
        if 0 <= row < len(self.candidates):
            self._select_candidate(self.candidates[row].name)

    def _select_candidate(self, name: str) -> None:
        design = next((candidate for candidate in self.candidates if candidate.name == name), None)
        if design is None:
            return
        self.current_candidate = design
        self._cycle = None
        self._actuator_report = None
        self._clearance_report = None
        self._sync_mode_from_candidate()
        self._refresh_design_list()
        self._update_inspector()
        try:
            self.refresh_active_design()
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Evaluation failed: {type(exc).__name__}: {exc}")

    def _sync_mode_from_candidate(self) -> None:
        if self.current_candidate is None:
            return
        index = self.mode_combo.findData(self.current_candidate.eval_config.mode)
        if index >= 0:
            self.mode_combo.setCurrentIndex(index)

    def remove_candidate(self, name: str) -> CandidateDesign | None:
        index = next((i for i, design in enumerate(self.candidates) if design.name == name), None)
        if index is None:
            return None
        removed = self.candidates.pop(index)
        self._candidate_verdicts.pop(name, None)
        if self.current_candidate is not None and self.current_candidate.name == name:
            self.current_candidate = self.candidates[min(index, len(self.candidates) - 1)] if self.candidates else None
            self._cycle = None
            self._actuator_report = None
            self._clearance_report = None
        self._refresh_design_list()
        if self.current_candidate is None:
            self._show_empty_state()
        else:
            self._select_candidate(self.current_candidate.name)
        return removed

    def clear_all(self) -> None:
        """Empty the browser without hiding or disabling future actions."""
        self.stop_comparison()
        self.animation_timer.stop()
        self.animation_button.setText("Play")
        self.candidates.clear()
        self._candidate_verdicts.clear()
        self.current_candidate = None
        self.matrix_report = None
        self.matrix_table.setRowCount(0)
        self._cycle = None
        self._preset_trajectory = None
        self._actuator_report = None
        self._clearance_report = None
        self._poses = None
        self._gait_axis_limits = None
        self._gait_axes = None
        self._gait_pose_artists = {}
        self._clearance_axis_limits = None
        self._clearance_left_axes = None
        self._clearance_left_pose_artists = {}
        self.torque_left_marker = None
        self.torque_right_marker = None
        self._optimizer_path = None
        self._refresh_design_list()
        self._refresh_candidate_combo()
        self._show_empty_state()
        self.status_label.setText("All designs cleared. Add a design or press Reset.")

    def reset_designs(self) -> None:
        """Restore the preset and request the current Optimizer design."""
        self.motor_radius_spin.blockSignals(True)
        self.motor_radius_spin.setValue(20.0)
        self.motor_radius_spin.blockSignals(False)
        self.motor_radius_source_label.setText("default 20.0 mm")
        self.clear_all()
        baseline = CandidateDesign(
            "Baseline",
            ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0),
            source="preset",
        )
        self.import_candidate(baseline)
        if self.optimizer_attached:
            self.current_candidate_requested.emit()

    def _show_empty_state(self) -> None:
        self.inspector_name_label.setText("No design selected")
        self.inspector_source_label.setText("")
        self.inspector_verdict_label.setText("NOT VERIFIED")
        self.dimensions_label.setText("Add a custom design, load JSON, or press Reset to begin.")
        self.edit_design_button.setEnabled(False)
        for card in (self.length_kpi, self.motor_kpi, self.gap_kpi):
            card.findChild(QLabel, "kpiValue").setText("n/a")
        self._gait_axes = None
        self._gait_pose_artists = {}
        self._clearance_left_axes = None
        self._clearance_left_pose_artists = {}
        for figure, canvas, message in (
            (self.gait_figure, self.gait_canvas, "No active gait cycle"),
            (self.clearance_figure, self.clearance_canvas, "No active clearance report"),
            (self.torque_figure, self.torque_canvas, "No active actuator report"),
        ):
            figure.clear()
            axes = figure.add_subplot(111)
            axes.text(0.5, 0.5, message, ha="center", va="center")
            axes.set_axis_off()
            canvas.draw_idle()
        self.telemetry_label.setText("Time: n/a")
        self.phase_label.setText("CUSTOM" if self.path_source_combo.currentData() == "custom" else "STANCE")

    # -- saved JSON ---------------------------------------------------------

    def load_candidates_dialog(self) -> list[CandidateDesign]:
        name, _filter = QFileDialog.getOpenFileName(
            self, "Load candidates", str(Path.cwd()), "JSON files (*.json);;All files (*)"
        )
        return self.load_candidates_json(Path(name)) if name else []

    def load_candidates_json(self, path: str | Path) -> list[CandidateDesign]:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.status_label.setText(f"The file could not be read: {exc}")
            return []
        entries = payload.get("candidates", []) if isinstance(payload, dict) else payload
        imported: list[CandidateDesign] = []
        for entry in entries:
            try:
                design = self._design_from_dict(entry)
            except (KeyError, TypeError, ValueError) as exc:
                self.status_label.setText(f"A candidate was refused: {exc}")
                continue
            imported.append(self.import_candidate(design))
        return imported

    @staticmethod
    def _design_from_dict(entry: dict) -> CandidateDesign:
        raw = entry.get("params", entry)
        params = ExtendedLinkParams(
            d=float(raw["d"]),
            a_l=float(raw.get("a_l", raw.get("a", 0.0))),
            b_l=float(raw.get("b_l", raw.get("b", 0.0))),
            a_r=float(raw.get("a_r", raw.get("a", 0.0))),
            b_r=float(raw.get("b_r", raw.get("b", 0.0))),
            toe_length_mm=float(raw.get("toe_length_mm", 0.0)),
            toe_angle_deg=float(raw.get("toe_angle_deg", 0.0)),
        )
        config_entry = dict(entry.get("eval_config", {}))
        mode = config_entry.pop("mode", MODE_O)
        config = EvalConfig(mode=(int(mode[0]), int(mode[1])), **config_entry)
        mount = None
        box = None
        raw_mount = entry.get("mount")
        if raw_mount is not None:
            mount = MotorMount(
                motor_a=tuple(float(value) for value in raw_mount["motor_a"]),
                motor_b=tuple(float(value) for value in raw_mount["motor_b"]),
            )
        raw_box = entry.get("box")
        if raw_box is not None:
            box = PackagingBox(
                width_mm=float(raw_box.get("width_mm", 250.0)),
                height_mm=float(raw_box.get("height_mm", 250.0)),
                wall_clearance_mm=float(raw_box.get("wall_clearance_mm", 5.0)),
            )
        return CandidateDesign(
            name=str(entry.get("name", "Candidate")),
            params=params,
            eval_config=config,
            mount=mount,
            box=box,
            source=str(entry.get("source", "custom")),
        )

    # -- scenario contracts -------------------------------------------------

    def current_mode(self) -> WorkingMode:
        data = self.mode_combo.currentData()
        return (int(data[0]), int(data[1]))

    def current_eval_config(self) -> EvalConfig:
        return EvalConfig(mode=self.current_mode())

    def current_gait_config(self) -> GaitConfig:
        design = self.current_design()
        centre = design.params.d / 2.0 if self.auto_center_check.isChecked() else float(self.stride_spin.value())
        return GaitConfig(
            ride_height_mm=float(self.ride_spin.value()),
            stance_travel_mm=float(self.travel_spin.value()),
            swing_clearance_mm=float(self.swing_spin.value()),
            cycle_period_s=float(self.period_spin.value()),
            duty_factor=float(self.duty_spin.value()),
            stride_center_x_mm=centre,
            n_samples=int(self.samples_spin.value()),
        )

    def current_load_cases(self) -> tuple[AssumedLoadCase, ...]:
        mount = self.current_design().mount
        world_force = np.array(
            [0.0, float(self.load_spin.value())], dtype=np.float64
        )
        if _is_tilted_mount(mount):
            assert mount is not None
            angle = -mount.angle_rad
            rotation = np.array(
                [
                    [math.cos(angle), -math.sin(angle)],
                    [math.sin(angle), math.cos(angle)],
                ],
                dtype=np.float64,
            )
            chassis_force = rotation @ world_force
        else:
            chassis_force = world_force
        return (
            AssumedLoadCase(
                "lab_load", tuple(chassis_force), is_static=True
            ),
        )

    @staticmethod
    def _optional_spin_value(widget: QDoubleSpinBox) -> float | None:
        value = float(widget.value())
        return value if value > 0.0 else None

    def current_actuator_specs(self) -> ActuatorSpecs:
        spec = ActuatorSpec(
            stall_torque_nm=self._optional_spin_value(self.stall_spin),
            peak_torque_nm=self._optional_spin_value(self.peak_spin),
            continuous_torque_nm=self._optional_spin_value(self.continuous_spin),
            no_load_speed_rad_s=self._optional_spin_value(self.no_load_spin),
            max_operating_speed_rad_s=self._optional_spin_value(self.max_speed_spin),
        )
        return ActuatorSpecs.symmetric(spec)

    def apply_catalog_motor(self, entry: MotorCatalogEntry):
        """Apply one catalog row without inventing any missing motor rating."""
        try:
            spec = entry_to_actuator_spec(entry)
        except ValueError as exc:
            self.status_label.setText(f"Catalog motor could not be applied: {exc}")
            return None
        assignments = (
            (self.stall_spin, spec.stall_torque_nm),
            (self.peak_spin, spec.peak_torque_nm),
            (self.continuous_spin, spec.continuous_torque_nm),
            (self.no_load_spin, spec.no_load_speed_rad_s),
            (self.max_speed_spin, spec.max_operating_speed_rad_s),
        )
        for widget, value in assignments:
            widget.blockSignals(True)
            widget.setValue(0.0 if value is None else float(value))
            widget.blockSignals(False)
        radius_mm, radius_source = catalog_motor_radius_mm(entry)
        self.motor_radius_spin.blockSignals(True)
        self.motor_radius_spin.setValue(radius_mm)
        self.motor_radius_spin.blockSignals(False)
        self.motor_radius_source_label.setText(radius_source)
        self.loaded_motor_name_label.setText(
            f"Loaded motor: {entry.manufacturer} {entry.model} ({entry.motor_id})"
        )
        self._clearance_axis_limits = None
        self.stop_comparison()
        self._on_scenario_changed()
        self.refresh_active_design()
        report = self._actuator_report
        self.status_label.setText(
            f"Loaded {entry.manufacturer} {entry.model}: {entry.spec_completeness}; "
            f"motor radius {radius_mm:.2f} mm; actuator verdict {report.verdict}."
        )
        return report

    def current_geometry(self) -> PhysicalLegGeometry:
        return PhysicalLegGeometry.single_plane(
            self.current_design().params.d,
            motor_radius_mm=float(self.motor_radius_spin.value()),
        )

    def current_actuator_config(self) -> ActuatorEvalConfig:
        return ActuatorEvalConfig(mode=self.current_mode())

    def current_clearance_config(self) -> ClearanceConfig:
        return ClearanceConfig(
            mode=self.current_mode(),
            min_clearance_mm=float(self.min_clearance_spin.value()),
            min_hinge_angle_rad=math.radians(float(self.min_hinge_spin.value())),
        )

    def current_scenario(self) -> EvaluationScenario:
        return EvaluationScenario(
            name="lab",
            gait_config=self.current_gait_config(),
            load_cases=self.current_load_cases(),
            actuator_specs=self.current_actuator_specs(),
            geometry=self.current_geometry(),
            actuator_config=self.current_actuator_config(),
            clearance_config=self.current_clearance_config(),
        )

    def current_scenarios(self) -> ComparisonScenarios:
        return ComparisonScenarios(
            (self.current_scenario(),), ranking_key=str(self.ranking_combo.currentData())
        )

    def current_design(self) -> CandidateDesign:
        if self.current_candidate is not None:
            return self.current_candidate
        return CandidateDesign(
            name=self.name_edit.text().strip() or "Baseline",
            params=ExtendedLinkParams(
                d=float(self.d_spin.value()),
                a_l=float(self.a_l_spin.value()),
                b_l=float(self.b_l_spin.value()),
                a_r=float(self.a_r_spin.value()),
                b_r=float(self.b_r_spin.value()),
                toe_length_mm=float(self.toe_spin.value()),
                toe_angle_deg=float(self.toe_angle_spin.value()),
            ),
            eval_config=self.current_eval_config(),
            source="preset",
        )

    def _on_auto_center_toggled(self, checked: bool) -> None:
        self.stride_spin.setEnabled(not checked)
        self._on_scenario_changed()

    def _on_preset_selected(self, _index: int = 0) -> None:
        spec = gait_preset_module.get_gait_preset(str(self.preset_combo.currentData()))
        self.preset_scale_combo.blockSignals(True)
        self.preset_scale_combo.setCurrentIndex(
            max(0, self.preset_scale_combo.findData(spec.default_scale_mode))
        )
        self.preset_scale_combo.blockSignals(False)
        if not self.preset_keep_h_check.isChecked():
            self.preset_h_spin.blockSignals(True)
            self.preset_h_spin.setValue(float(spec.default_H_mm))
            self.preset_h_spin.blockSignals(False)
        self._sync_preset_controls(reset_dimensions=True, reset_timing=True)
        self._on_scenario_changed()

    def _on_preset_scale_selected(self, _index: int = 0) -> None:
        self._sync_preset_controls(reset_dimensions=True, reset_timing=False)
        self._on_scenario_changed()

    def _on_preset_h_changed(self, _value: float = 0.0) -> None:
        # Timing and Stance load are independent inputs and are never touched.
        if self.preset_scale_combo.currentData() == "relative":
            self._sync_preset_controls(reset_dimensions=True, reset_timing=False)
        self._on_scenario_changed()

    def _sync_preset_controls(
        self, reset_dimensions: bool = False, reset_timing: bool = False
    ) -> None:
        spec = gait_preset_module.get_gait_preset(str(self.preset_combo.currentData()))
        stair = not spec.closed
        for spin in (self.preset_riser_spin, self.preset_tread_spin):
            spin.setVisible(stair)
            spin.setEnabled(stair)
        if reset_timing:
            value = spec.timing[
                "period_s" if spec.closed else "swing_duration_s"
            ]
            self.preset_period_spin.blockSignals(True)
            self.preset_period_spin.setValue(float(value))
            self.preset_period_spin.blockSignals(False)
        if stair and reset_dimensions:
            mode = str(self.preset_scale_combo.currentData())
            reference = (
                spec.reference_H_mm
                if mode == "use_original_dimensions"
                else float(self.preset_h_spin.value())
            )
            if mode == "relative":
                riser = spec.normalized["riser_over_H"] * reference
                tread = spec.normalized["tread_over_H"] * reference
            else:
                dimensions = spec.absolute or {
                    "riser_mm": spec.normalized["riser_over_H"] * spec.reference_H_mm,
                    "tread_mm": spec.normalized["tread_over_H"] * spec.reference_H_mm,
                }
                riser = dimensions["riser_mm"]
                tread = dimensions["tread_mm"]
            for spin, value in (
                (self.preset_riser_spin, riser),
                (self.preset_tread_spin, tread),
            ):
                spin.blockSignals(True)
                spin.setValue(float(value))
                spin.blockSignals(False)
        self._update_preset_metadata()

    def _update_preset_metadata(self, trajectory=None) -> None:
        spec = gait_preset_module.get_gait_preset(str(self.preset_combo.currentData()))
        lines = [f"{spec.classification} · {spec.source_title}"]
        if not spec.closed:
            clearance = None if trajectory is None else trajectory.stair_point_clearance_mm
            if clearance is None:
                lines.append("Point clearance only — not full-leg terrain collision")
            else:
                lines.append(
                    "Point clearance only — not full-leg terrain collision: "
                    f"dy {clearance['dy_at_nosing_mm']:.3f} mm; "
                    f"minimum {clearance['min_euclidean_point_clearance_mm']:.3f} mm"
                )
        lines.extend(spec.warnings)
        self.preset_metadata_label.setText("\n".join(lines))

    def current_preset_trajectory(self):
        """Resolve one fixed preset in the Lab's chassis frame."""
        design = self.current_design()
        center = (
            design.params.d / 2.0
            if self.auto_center_check.isChecked()
            else float(self.stride_spin.value())
        )
        spec = gait_preset_module.get_gait_preset(str(self.preset_combo.currentData()))
        mode = str(self.preset_scale_combo.currentData())
        overrides: dict[str, float] = {}
        if not spec.closed and mode == "absolute":
            overrides = {
                "riser_mm": float(self.preset_riser_spin.value()),
                "tread_mm": float(self.preset_tread_spin.value()),
            }
        return gait_preset_module.generate_preset_trajectory(
            spec.preset_id,
            H_mm=float(self.preset_h_spin.value()),
            scale_mode=mode,
            period_s=float(self.preset_period_spin.value()),
            n_samples=int(self.samples_spin.value()),
            x_center_mm=center,
            **overrides,
        )

    def _update_preset_hip_warning(self) -> None:
        """Show the physical guard for the currently resolved preset path."""
        trajectory = self.current_preset_trajectory()
        max_y = float(np.max(trajectory.p_mm[:, 1]))
        unsafe = max_y >= 0.0
        self.preset_hip_warning_label.setVisible(unsafe)
        self.preset_safe_h_button.setVisible(unsafe)
        if unsafe:
            self.preset_hip_warning_label.setText(
                "Warning: Path rises above hip motors "
                f"(max y = {max_y:+.1f} mm). Increase H so the foot stays below the hips."
            )
        else:
            self.preset_hip_warning_label.setText("")

    def _on_set_safe_h_clicked(self) -> None:
        """Put the highest path point 60 mm below the hip motor line."""
        trajectory = self.current_preset_trajectory()
        max_above_takeoff = (
            float(np.max(trajectory.p_mm[:, 1])) + float(trajectory.H_mm)
        )
        self.preset_h_spin.setValue(float(math.ceil(max_above_takeoff + 60.0)))
        self._update_preset_hip_warning()

    def _preset_cycle(self) -> WalkingCycle:
        trajectory = self.current_preset_trajectory()
        self._preset_trajectory = trajectory
        self._update_preset_metadata(trajectory)
        self._update_preset_hip_warning()
        mount = self.current_design().mount
        if _is_tilted_mount(mount):
            assert mount is not None
            return _world_horizontal_cycle(
                trajectory.to_walking_cycle(mount=None), mount
            )
        return trajectory.to_walking_cycle(mount=mount)

    def _on_path_source_changed(self) -> None:
        source = self.path_source_combo.currentData()
        custom = source == "custom"
        preset = source == "preset"
        self.preset_controls.setVisible(preset)
        if custom:
            note = (
                "Custom paths apply Stance load [N] as a constant vertical payload "
                "across the full cycle. The path is resampled periodically over "
                "Step period [s]."
            )
        elif preset:
            note = (
                "Gait Preset Library uses fixed analytical samples. H changes only "
                "the resolved geometry; Period / Swing and Stance load stay independent."
            )
            self._sync_preset_controls(reset_dimensions=False, reset_timing=False)
        else:
            note = (
                "Walking Gait keeps stance and swing loads separate. Send Gait to "
                "Optimizer copies the chassis-frame cycle to Path A."
            )
        self.path_note_label.setText(note)
        self._on_scenario_changed()

    def _on_motor_radius_changed(self, *_args) -> None:
        """Apply a custom housing radius to math, drawing, and comparisons."""
        self.motor_radius_source_label.setText("custom")
        self._clearance_axis_limits = None
        self.stop_comparison()
        self._on_scenario_changed()
        try:
            self.refresh_active_design()
        except Exception as exc:  # noqa: BLE001 - keep the edited scenario inspectable
            self.status_label.setText(f"Evaluation failed: {type(exc).__name__}: {exc}")

    def _on_scenario_changed(self, *_args) -> None:
        self._cycle = None
        self._preset_trajectory = None
        self._actuator_report = None
        self._clearance_report = None
        if self.current_candidate is not None:
            self._candidate_verdicts[self.current_candidate.name] = "not_verified"
            self._refresh_design_list()
            self._update_inspector()
        self.status_label.setText("Scenario changed. Refresh the active design to update its reports.")
        if self.path_source_combo.currentData() == "preset":
            self._update_preset_hip_warning()

    # -- bidirectional path bridge -----------------------------------------

    def set_optimizer_path(self, path: TaskPath | None) -> None:
        """Receive Path A in chassis coordinates from the Optimizer."""
        self._optimizer_path = path

    def _custom_cycle(self) -> WalkingCycle:
        self.optimizer_path_requested.emit()
        if self._optimizer_path is None:
            raise ValueError("no Optimizer Path A is available")
        design = self.current_design()
        config = self.current_gait_config()
        points = _resample_closed_path(self._optimizer_path.points, config.n_samples)
        dt = config.cycle_period_s / config.n_samples
        velocities = (np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)) / (2.0 * dt)
        accelerations = (
            np.roll(points, -1, axis=0)
            - 2.0 * points
            + np.roll(points, 1, axis=0)
        ) / (dt * dt)
        task_points = points if design.mount is None else local_to_world(points, design.mount)
        return WalkingCycle(
            config=config,
            task_path=TaskPath(task_points, "Optimizer custom path", closed=True),
            t_s=np.arange(config.n_samples, dtype=np.float64) * dt,
            p_mm=points,
            v_mm_s=velocities,
            a_mm_s2=accelerations,
            is_stance=np.ones(config.n_samples, dtype=bool),
            phase_name=np.full(config.n_samples, "early_stance", dtype="<U12"),
            stride_center_x_mm=float(np.mean(points[:, 0])),
            mount=design.mount,
            warnings=("Custom path applies Stance load as a constant vertical payload for the full cycle.",),
        )

    def _standard_cycle(self) -> WalkingCycle:
        """Generate the standard gait with world-horizontal ground when tilted."""
        design = self.current_design()
        mount = design.mount
        cycle = generate_walking_cycle(
            self.current_gait_config(),
            mount=None if _is_tilted_mount(mount) else mount,
        )
        if _is_tilted_mount(mount):
            assert mount is not None
            cycle = _world_horizontal_cycle(cycle, mount)
        return cycle

    def send_gait_to_optimizer(self) -> TaskPath:
        """Emit a chassis-frame walking cycle for Optimizer Path A."""
        cycle = self._standard_cycle()
        path = TaskPath(
            points=np.asarray(cycle.p_mm, dtype=np.float64),
            name="Leg Lab walking gait",
            closed=True,
        )
        self.gait_to_optimizer_requested.emit(path)
        self.status_label.setText("Walking gait sent to Optimizer Path A.")
        return path

    # -- evaluation actions -------------------------------------------------

    def run_gait(self):
        design = self.current_design()
        source = self.path_source_combo.currentData()
        if source == "custom":
            cycle = self._custom_cycle()
            self._preset_trajectory = None
        elif source == "preset":
            cycle = self._preset_cycle()
        else:
            cycle = self._standard_cycle()
            self._preset_trajectory = None
        self._cycle = cycle
        self._poses = extended_ik(design.params, cycle.p_mm, design.eval_config.mode)
        card_mount = design.mount if _is_tilted_mount(design.mount) else None
        self._gait_axis_limits = self._fixed_gait_limits(
            design, self._poses, cycle.p_mm, mount=card_mount
        )
        self._animation_index = 0.0
        self.animation_slider.blockSignals(True)
        self.animation_slider.setRange(0, cycle.n_samples - 1)
        self.animation_slider.setValue(0)
        self.animation_slider.blockSignals(False)
        self._show_gait(cycle)
        self.status_label.setText(
            f"{design.name}: {cycle.n_samples} samples over {cycle.config.cycle_period_s:.2f} s."
        )
        return cycle

    def current_cycle(self):
        if self._cycle is None:
            self._cycle = self.run_gait()
        return self._cycle

    def run_actuator(self):
        design = self.current_design()
        cycle = self.current_cycle()
        report = evaluate_actuator_requirements(
            design.params,
            cycle,
            self.current_load_cases(),
            self.current_actuator_specs(),
            self.current_actuator_config(),
        )
        self._actuator_report = report
        self._show_torque(report)
        self._show_findings(self._actuator_findings(report))
        self._update_inspector()
        self._draw_animation_frame()
        self.status_label.setText(f"Actuator verdict for {design.name}: {report.verdict}.")
        return report

    def run_clearance(self):
        design = self.current_design()
        cycle = self.current_cycle()
        report = check_physical_clearance(
            design.params,
            cycle,
            self.current_geometry(),
            self.current_clearance_config(),
        )
        self._clearance_report = report
        self._show_clearance(report, cycle)
        self._update_active_verdict()
        self.status_label.setText(
            f"Clearance verdict for {design.name}: {'pass' if report.passed else 'fail'}."
        )
        return report

    def refresh_active_design(self) -> None:
        """Refresh the three report-driven cards for the selected design."""
        self.animation_timer.stop()
        self.animation_button.setText("Play")
        self.run_gait()
        self.run_actuator()
        self.run_clearance()
        self._update_active_verdict()
        self.status_label.setText(f"Active design refreshed: {self.current_design().name}.")

    # -- worker-backed comparison ------------------------------------------

    def run_comparison(self) -> None:
        if self._thread is not None:
            return
        if self.path_source_combo.currentData() in ("custom", "preset"):
            self.status_label.setText(
                "Custom and preset-path inspection is available above. The headless "
                "comparison matrix currently accepts standard gait scenarios only."
            )
            return
        designs = self.candidates or [self.current_design()]
        worker = ComparisonWorker(designs, self.current_scenarios())
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_comparison_finished)
        worker.failed.connect(self._on_comparison_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        self._worker = worker
        self.compare_button.setEnabled(False)
        self.status_label.setText("Comparing candidates ...")
        thread.start()

    def wait_for_comparison(self, timeout_ms: int = 20000) -> bool:
        deadline = time.monotonic() + timeout_ms / 1000.0
        application = QApplication.instance()
        while self._thread is not None and time.monotonic() < deadline:
            if application is not None:
                application.processEvents()
            time.sleep(0.005)
        if application is not None:
            application.processEvents()
        return self._thread is None

    def stop_comparison(self, timeout_ms: int = 10000) -> None:
        thread = self._thread
        if thread is None:
            return
        thread.quit()
        if not thread.wait(timeout_ms):
            thread.setParent(None)
        self._thread = None
        self._worker = None
        self.compare_button.setEnabled(True)

    def _on_comparison_finished(self, report: object) -> None:
        self.show_comparison(report)
        self.comparison_finished.emit(report)

    def _on_comparison_failed(self, message: str) -> None:
        self.status_label.setText(f"The comparison failed: {message}")
        self.verdict_label.setText("The comparison failed.")
        self.comparison_failed.emit(message)

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self.compare_button.setEnabled(True)

    def show_comparison(self, report: ComparisonMatrixReport) -> None:
        self.matrix_report = report
        self._fill_matrix(report)
        self.verdict_label.setText(self._verdict_text(report))
        self.tradeoff_label.setText(self._trade_off_text(report))
        for comparison in report.candidates:
            self._candidate_verdicts[comparison.design.name] = comparison.tier
        self._refresh_design_list()
        self._update_inspector()
        self.status_label.setText(
            f"Compared {len(report.candidates)} candidates over {len(report.scenario_names)} scenarios."
        )

    def _fill_matrix(self, report: ComparisonMatrixReport) -> None:
        table = self.matrix_table
        table.setSortingEnabled(False)
        table.setRowCount(len(report.candidates))
        for row, comparison in enumerate(report.candidates):
            values = (
                "" if comparison.rank is None else str(comparison.rank),
                comparison.design.name,
                _dimensions_text(comparison.design),
                str(comparison.tier),
                f"{comparison.design.params.total_length:.1f}",
                _format_fraction(comparison.worst_actuator_utilization),
                _format_mm(comparison.minimum_clearance_mm),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, comparison.design.name)
                table.setItem(row, column, item)
        table.setSortingEnabled(True)

    def _on_matrix_row_clicked(self, row: int, _column: int) -> None:
        item = self.matrix_table.item(row, 1)
        if item is not None:
            self._select_candidate(str(item.data(Qt.ItemDataRole.UserRole)))

    def _verdict_text(self, report: ComparisonMatrixReport) -> str:
        tiers = [comparison.tier for comparison in report.candidates]
        ranked = ", ".join(report.ranked_design_names) or "none"
        return (
            f"Ranking {report.ranking_key}: {tiers.count('pass')} pass, "
            f"{tiers.count('not_verified')} not_verified, {tiers.count('fail')} fail | ranked: {ranked}"
        )

    def _trade_off_text(self, report: ComparisonMatrixReport) -> str:
        lines = [f"Trade-off: {reason.message}" for reason in report.tradeoffs]
        for comparison in report.candidates:
            for cell in comparison.cells:
                lines.extend(
                    f"{comparison.design.name} / {cell.scenario_name}: {finding}"
                    for finding in cell.findings
                )
        return "\n".join(lines) if lines else "No trade-offs or findings."

    # -- inspector and summaries -------------------------------------------

    def _active_verdict(self) -> str:
        actuator = self._actuator_report
        clearance = self._clearance_report
        if actuator is None or clearance is None:
            return "not_verified"
        if actuator.verdict == "fail" or not clearance.passed:
            return "fail"
        if actuator.verdict == "not_verified":
            return "not_verified"
        return "pass"

    def _update_active_verdict(self) -> None:
        if self.current_candidate is not None:
            self._candidate_verdicts[self.current_candidate.name] = self._active_verdict()
            self._refresh_design_list()
        self._update_inspector()

    def _update_inspector(self) -> None:
        design = self.current_candidate
        if design is None:
            return
        self.inspector_name_label.setText(design.name)
        self.inspector_source_label.setText(_source_tag(design))
        verdict = self._candidate_verdicts.get(design.name, "not_verified")
        self.inspector_verdict_label.setText(
            {"pass": "PASS", "fail": "FAIL"}.get(verdict, "NOT VERIFIED")
        )
        self.dimensions_label.setText(
            _dimensions_text(design)
            + f" · Toe angle {design.params.toe_angle_deg:.1f} deg · Mode {design.eval_config.mode}"
        )
        self.edit_design_button.setEnabled(True)
        self.length_kpi.findChild(QLabel, "kpiValue").setText(f"{design.params.total_length:.1f} mm")
        worst = float("nan")
        if self._actuator_report is not None:
            worst = self._worst_utilization(self._actuator_report)
        self.motor_kpi.findChild(QLabel, "kpiValue").setText(_format_fraction(worst))
        gap = None if self._clearance_report is None else self._clearance_report.min_clearance_mm
        self.gap_kpi.findChild(QLabel, "kpiValue").setText(
            "n/a" if gap is None else f"{_format_mm(gap)} mm"
        )

    @staticmethod
    def _worst_utilization(report) -> float:
        values: list[float] = []
        for case in getattr(report, "case_reports", ()) or ():
            for name in ("speed_utilization", "torque_speed_utilization", "continuous_utilization"):
                array = np.asarray(getattr(case, name, ()), dtype=np.float64).reshape(-1)
                values.extend(float(value) for value in array if math.isfinite(float(value)))
        return max(values) if values else float("nan")

    # -- live animation -----------------------------------------------------

    def toggle_animation(self) -> None:
        if self.animation_timer.isActive():
            self.animation_timer.stop()
            self.animation_button.setText("Play")
            return
        if self._cycle is None:
            self.run_gait()
        self.animation_button.setText("Pause")
        self.animation_timer.start()

    def _on_animation_tick(self) -> None:
        self.advance_animation(self.animation_timer.interval() / 1000.0)

    def advance_animation(self, dt: float) -> int | None:
        """Advance playback by wall time and return the displayed sample."""
        if self._cycle is None:
            return None
        count = self._cycle.n_samples
        speed = float(self.animation_speed_combo.currentData())
        self._animation_index = (
            self._animation_index + max(float(dt), 0.0) * speed * count / self._cycle.config.cycle_period_s
        ) % count
        self._draw_animation_frame()
        return int(self._animation_index)

    def _on_animation_slider(self, value: int) -> None:
        if self._cycle is None:
            return
        self.animation_timer.stop()
        self.animation_button.setText("Play")
        self._animation_index = float(value)
        self._draw_animation_frame()

    @staticmethod
    def _fixed_gait_limits(
        design, poses, target_points, mount=None
    ) -> tuple[float, float, float, float]:
        """Bound every drawable point of the cycle, with a 10% margin."""
        chunks = [
            np.asarray(design.params.base_left, dtype=np.float64).reshape(1, 2),
            np.asarray(design.params.base_right, dtype=np.float64).reshape(1, 2),
            np.asarray(target_points, dtype=np.float64).reshape(-1, 2),
        ]
        angles = np.asarray(poses["q"], dtype=np.float64).reshape(-1, 2)
        valid = np.all(np.isfinite(angles), axis=1)
        for name in ("E", "F", "P", "T"):
            values = np.asarray(poses[name], dtype=np.float64).reshape(-1, 2)
            if np.any(valid):
                chunks.append(values[valid])
        points = np.concatenate(chunks, axis=0)
        if mount is not None:
            points = local_to_world(points, mount)
        points = points[np.all(np.isfinite(points), axis=1)]
        if points.shape[0] == 0:
            points = np.zeros((1, 2), dtype=np.float64)
        xmin, ymin = np.min(points, axis=0)
        xmax, ymax = np.max(points, axis=0)

        def padded(low: float, high: float) -> tuple[float, float]:
            span = float(high - low)
            margin = 0.1 * span if span > 0.0 else 0.1 * max(abs(float(low)), 1.0)
            return float(low - margin), float(high + margin)

        x_limits = padded(float(xmin), float(xmax))
        y_limits = padded(float(ymin), float(ymax))
        return x_limits[0], x_limits[1], y_limits[0], y_limits[1]

    @staticmethod
    def _fixed_clearance_limits(
        design, poses, target_points, geometry, mount
    ) -> tuple[float, float, float, float]:
        """Bound all hardware and path geometry across the valid cycle samples."""
        def world(values) -> np.ndarray:
            array = np.asarray(values, dtype=np.float64).reshape(-1, 2)
            return local_to_world(array, mount) if mount is not None else array

        chunks = [world(target_points)]
        angles = np.asarray(poses["q"], dtype=np.float64).reshape(-1, 2)
        valid = np.all(np.isfinite(angles), axis=1)
        for name in ("E", "F", "P", "T"):
            values = np.asarray(poses[name], dtype=np.float64).reshape(-1, 2)
            if np.any(valid):
                chunks.append(world(values[valid]))
        motors = world(np.vstack((design.params.base_left, design.params.base_right)))
        chunks.append(motors)
        if geometry.bracket is not None:
            cx, cy = geometry.bracket.center_xy_mm
            sx, sy = geometry.bracket.size_xy_mm
            chunks.append(world(np.array([
                [cx - sx / 2.0, cy - sy / 2.0],
                [cx + sx / 2.0, cy - sy / 2.0],
                [cx + sx / 2.0, cy + sy / 2.0],
                [cx - sx / 2.0, cy + sy / 2.0],
            ])))
        points = np.concatenate(chunks, axis=0)
        points = points[np.all(np.isfinite(points), axis=1)]
        if points.shape[0] == 0:
            points = np.zeros((1, 2), dtype=np.float64)
        xmin, ymin = np.min(points, axis=0)
        xmax, ymax = np.max(points, axis=0)

        link_specs = (
            geometry.links.prox_l,
            geometry.links.dist_l,
            geometry.links.prox_r,
            geometry.links.dist_r,
            geometry.links.toe,
        )
        radius = max(float(spec.radius_mm) for spec in link_specs)
        xmin -= radius
        xmax += radius
        ymin -= radius
        ymax += radius
        if geometry.motor_cans is not None:
            for point, spec in zip(
                motors,
                (geometry.motor_cans.motor_a, geometry.motor_cans.motor_b),
            ):
                motor_radius = float(spec.radius_mm)
                xmin = min(xmin, float(point[0]) - motor_radius)
                xmax = max(xmax, float(point[0]) + motor_radius)
                ymin = min(ymin, float(point[1]) - motor_radius)
                ymax = max(ymax, float(point[1]) + motor_radius)

        def padded(low: float, high: float) -> tuple[float, float]:
            span = float(high - low)
            margin = 0.1 * span if span > 0.0 else 0.1 * max(abs(float(low)), 1.0)
            return float(low - margin), float(high + margin)

        x_limits = padded(float(xmin), float(xmax))
        y_limits = padded(float(ymin), float(ymax))
        return x_limits[0], x_limits[1], y_limits[0], y_limits[1]

    def _show_gait(self, cycle) -> None:
        """Build the static gait scene once, then reuse its pose artists."""
        if self._poses is None:
            return
        design = self.current_design()
        card_mount = design.mount if _is_tilted_mount(design.mount) else None
        index = int(self._animation_index) % cycle.n_samples
        figure = self.gait_figure
        figure.clear()
        figure.set_layout_engine(None)
        figure.subplots_adjust(right=0.76)
        axes = figure.add_subplot(111)
        self._gait_axes = axes
        axes.set_aspect("equal", adjustable="box")
        if card_mount is None:
            axes.set_xlabel("Chassis x [mm]")
            axes.set_ylabel("Chassis y [mm]")
            axes.set_title(f"{design.name} · one chassis coordinate frame")
        else:
            axes.set_xlabel("World x [mm]")
            axes.set_ylabel("World y [mm]")
            axes.set_title(
                f"{design.name} · world frame · "
                f"mount tilt {math.degrees(card_mount.angle_rad):+.2f} deg"
            )
        if self._gait_axis_limits is None:
            self._gait_axis_limits = self._fixed_gait_limits(
                design, self._poses, cycle.p_mm, mount=card_mount
            )
        xmin, xmax, ymin, ymax = self._gait_axis_limits
        axes.set_xlim(xmin, xmax)
        axes.set_ylim(ymin, ymax)
        axes.set_autoscale_on(False)
        points = np.asarray(cycle.p_mm, dtype=np.float64).reshape(-1, 2)
        if card_mount is not None:
            # The adapted cycle stores exact world-horizontal display geometry.
            points = np.asarray(cycle.task_path.points, dtype=np.float64).reshape(-1, 2)
        custom = self.path_source_combo.currentData() == "custom"
        if custom:
            closed = np.vstack((points, points[0]))
            axes.plot(closed[:, 0], closed[:, 1], color="tab:blue", linewidth=2.0, label="Custom path")
        else:
            labelled = set()
            for sample in range(cycle.n_samples):
                if sample + 1 >= cycle.n_samples and not cycle.task_path.closed:
                    continue
                following = (sample + 1) % cycle.n_samples
                stance = bool(cycle.is_stance[sample])
                key = "stance" if stance else "swing"
                axes.plot(
                    points[[sample, following], 0],
                    points[[sample, following], 1],
                    color="tab:green" if stance else "tab:purple",
                    linewidth=2.2,
                    label=key.capitalize() if key not in labelled else "_nolegend_",
                )
                labelled.add(key)
            height = -float(cycle.config.ride_height_mm)
            stance_points = points[np.asarray(cycle.is_stance, dtype=bool)]
            if stance_points.size:
                if card_mount is not None:
                    height = float(stance_points[0, 1])
                low = float(np.min(stance_points[:, 0]))
                high = float(np.max(stance_points[:, 0]))
                axes.fill_between([low, high], [height - 3.0, height - 3.0], [height, height], color="tab:green", alpha=0.18, hatch="///", edgecolor="tab:green")
        if self._preset_trajectory is not None and not self._preset_trajectory.closed:
            stair = gait_preset_module.stair_outline_points(self._preset_trajectory)
            if card_mount is not None:
                stair = place_path_world(
                    stair,
                    card_mount,
                    x_center_mm=self._preset_trajectory.x_center_mm,
                )
            axes.plot(
                stair[:, 0], stair[:, 1], color="0.55", linewidth=1.2,
                linestyle="--", alpha=0.75,
                label="Stair terrain (point clearance only)", zorder=0,
            )
        a, b = self._pose_points(design, self._poses, index, card_mount)[:2]
        axes.plot([a[0], b[0]], [a[1], b[1]], color="0.2", linewidth=4.0, label="Chassis A-B")
        axes.plot([a[0], b[0]], [a[1], b[1]], "s", color="0.15", markersize=8, label="Motors A, B")
        self._gait_pose_artists = self._create_pose_artists(
            axes, design, self._poses, index, mount=card_mount, capsules=False, geometry=None
        )
        axes.grid(True, alpha=0.2)
        axes.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
        self._draw_animation_frame()

    @staticmethod
    def _pose_points(design, poses, index: int, mount) -> tuple[np.ndarray, ...]:
        points = np.vstack((
            np.asarray(design.params.base_left, dtype=np.float64),
            np.asarray(design.params.base_right, dtype=np.float64),
            np.asarray(poses["E"], dtype=np.float64)[index],
            np.asarray(poses["F"], dtype=np.float64)[index],
            np.asarray(poses["P"], dtype=np.float64)[index],
            np.asarray(poses["T"], dtype=np.float64)[index],
        ))
        if mount is not None:
            points = local_to_world(points, mount)
        return tuple(points)

    def _create_pose_artists(
        self, axes, design, poses, index: int, mount, capsules: bool, geometry
    ) -> dict[str, object]:
        """Create only the artists that change as the leg moves."""
        a, b, e, f, p, t = self._pose_points(design, poses, index, mount)
        artists: dict[str, object] = {}
        if capsules:
            geometry = self.current_geometry() if geometry is None else geometry
            for name, start, end, spec, color in (
                ("prox_L", a, e, geometry.links.prox_l, "tab:blue"),
                ("dist_L", e, p, geometry.links.dist_l, "tab:blue"),
                ("prox_R", b, f, geometry.links.prox_r, "tab:orange"),
                ("dist_R", f, p, geometry.links.dist_r, "tab:orange"),
            ):
                patch = _capsule(start, end, spec.radius_mm, facecolor=color, edgecolor=color, alpha=0.55)
                axes.add_patch(patch)
                artists[name] = patch
            if design.params.toe_length_mm > 0.0:
                patch = _capsule(p, t, geometry.links.toe.radius_mm, facecolor="tab:green", edgecolor="tab:green", alpha=0.65)
                axes.add_patch(patch)
                artists["toe"] = patch
        else:
            for name, start, end, color, width, style, label in (
                ("prox_L", a, e, "tab:blue", 2.6, "-", "Left proximal"),
                ("dist_L", e, p, "tab:blue", 2.2, "--", "Left distal"),
                ("prox_R", b, f, "tab:orange", 2.6, "-", "Right proximal"),
                ("dist_R", f, p, "tab:orange", 2.2, "--", "Right distal"),
            ):
                (artist,) = axes.plot(
                    [start[0], end[0]], [start[1], end[1]], color=color,
                    linewidth=width, linestyle=style, label=label,
                )
                artists[name] = artist
            if design.params.toe_length_mm > 0.0:
                (artist,) = axes.plot(
                    [p[0], t[0]], [p[1], t[1]], color="tab:green",
                    linewidth=3.0, label="Rigid toe",
                )
                artists["toe"] = artist
        (artists["foot"],) = axes.plot(
            [t[0]], [t[1]], "D", color="tab:red", markersize=7,
            label="Foot / toe tip",
        )
        return artists

    @staticmethod
    def _update_pose_artists(
        artists, design, poses, index: int, mount, capsules: bool, geometry
    ) -> None:
        """Move persistent link and foot artists without clearing their axes."""
        a, b, e, f, p, t = LegLabWidget._pose_points(design, poses, index, mount)
        if capsules:
            for name, start, end, spec in (
                ("prox_L", a, e, geometry.links.prox_l),
                ("dist_L", e, p, geometry.links.dist_l),
                ("prox_R", b, f, geometry.links.prox_r),
                ("dist_R", f, p, geometry.links.dist_r),
            ):
                artists[name].set_xy(_capsule_points(start, end, spec.radius_mm))
            if "toe" in artists:
                artists["toe"].set_xy(
                    _capsule_points(p, t, geometry.links.toe.radius_mm)
                )
        else:
            for name, start, end in (
                ("prox_L", a, e),
                ("dist_L", e, p),
                ("prox_R", b, f),
                ("dist_R", f, p),
            ):
                artists[name].set_data([start[0], end[0]], [start[1], end[1]])
            if "toe" in artists:
                artists["toe"].set_data([p[0], t[0]], [p[1], t[1]])
        artists["foot"].set_data([t[0]], [t[1]])

    def _draw_animation_frame(self) -> None:
        cycle = self._cycle
        if cycle is None or self._poses is None:
            return
        if self._gait_axes is None:
            self._show_gait(cycle)
            return
        design = self.current_design()
        card_mount = design.mount if _is_tilted_mount(design.mount) else None
        index = int(self._animation_index) % cycle.n_samples
        self._update_pose_artists(
            self._gait_pose_artists, design, self._poses, index,
            mount=card_mount, capsules=False, geometry=None,
        )
        self.gait_canvas.draw_idle()
        self.animation_slider.blockSignals(True)
        self.animation_slider.setValue(index)
        self.animation_slider.blockSignals(False)
        custom = self.path_source_combo.currentData() == "custom"
        phase = "CUSTOM" if custom else ("STANCE" if cycle.is_stance[index] else "SWING")
        self.phase_label.setText(phase)
        q = np.asarray(self._poses["q"], dtype=np.float64)[index]
        toe = np.asarray(self._poses["T"], dtype=np.float64)[index]
        torque_text = "n/a"
        report = self._actuator_report
        cases = getattr(report, "case_reports", ()) or () if report is not None else ()
        if cases:
            torque = np.asarray(cases[0].torque_nm, dtype=np.float64)[index]
            torque_text = f"{torque[0]:.3f}, {torque[1]:.3f} N m"
        self.telemetry_label.setText(
            f"Time: {cycle.t_s[index]:.3f} s   |   Foot (x, y): {toe[0]:.2f}, {toe[1]:.2f} mm   |   "
            f"Hip q1, q2: {math.degrees(q[0]):.2f}, {math.degrees(q[1]):.2f} deg   |   "
            f"Motor tau1, tau2: {torque_text}"
        )
        self._update_torque_markers(index)
        if self.clearance_sync_check.isChecked() and self._clearance_report is not None:
            self._update_clearance_frame(index)

    def _draw_pose(self, axes, design, poses, index: int, mount, capsules: bool) -> dict:
        """Compatibility helper for callers that need a one-shot pose drawing."""
        artists = self._create_pose_artists(
            axes, design, poses, index, mount, capsules,
            self.current_geometry() if capsules else None,
        )
        a, b = self._pose_points(design, poses, index, mount)[:2]
        if not capsules:
            axes.plot([a[0], b[0]], [a[1], b[1]], color="0.2", linewidth=4.0, label="Chassis A-B")
        axes.plot([a[0], b[0]], [a[1], b[1]], "s", color="0.15", markersize=8, label="Motors A, B")
        return {name: artist for name, artist in artists.items() if name != "foot"}

    # -- clearance card -----------------------------------------------------

    def _on_clearance_sync_toggled(self, _checked: bool) -> None:
        if self._clearance_report is not None and self._cycle is not None:
            self._show_clearance(self._clearance_report, self._cycle)

    def _show_clearance(self, report, cycle) -> None:
        """Build static hardware scenes and persistent left-pose artists."""
        figure = self.clearance_figure
        figure.clear()
        axes, zoom_axes = figure.subplots(
            1, 2, gridspec_kw={"width_ratios": [1.15, 1.0]}
        )
        self._clearance_left_axes = axes
        axes.set_aspect("equal", adjustable="box")
        axes.set_xlabel("x [mm]")
        axes.set_ylabel("y [mm]")
        design = self.current_design()
        worst_index = getattr(report, "worst_sample_index", None)
        worst_index = 0 if worst_index is None else int(worst_index)
        synchronized = self.clearance_sync_check.isChecked()
        index = int(self._animation_index) % cycle.n_samples if synchronized else worst_index
        axes.set_title(
            "Full Leg Hardware View · Live Pose"
            if synchronized
            else "Full Leg Hardware View · Worst-Case Pose"
        )
        if self._poses is None:
            self._poses = extended_ik(design.params, cycle.p_mm, design.eval_config.mode)
        mount = cycle.mount
        geometry = self.current_geometry()
        self._clearance_axis_limits = self._fixed_clearance_limits(
            design, self._poses, cycle.p_mm, geometry, mount
        )
        xmin, xmax, ymin, ymax = self._clearance_axis_limits
        axes.set_xlim(xmin, xmax)
        axes.set_ylim(ymin, ymax)
        axes.set_autoscale_on(False)
        points = np.asarray(cycle.p_mm, dtype=np.float64).reshape(-1, 2)
        if mount is not None:
            points = local_to_world(points, mount)
        closed = (
            np.vstack((points, points[0]))
            if cycle.task_path.closed
            else points
        )
        closest_pair = getattr(report, "closest_pair", None) or ()

        def draw_hardware(target, pose_index: int, highlight: bool = True) -> dict[str, object]:
            hardware_patches: dict[str, object] = {}
            if geometry.bracket is not None:
                cx, cy = geometry.bracket.center_xy_mm
                sx, sy = geometry.bracket.size_xy_mm
                corners = np.array([
                    [cx - sx / 2.0, cy - sy / 2.0],
                    [cx + sx / 2.0, cy - sy / 2.0],
                    [cx + sx / 2.0, cy + sy / 2.0],
                    [cx - sx / 2.0, cy + sy / 2.0],
                ])
                if mount is not None:
                    corners = local_to_world(corners, mount)
                bracket_patch = Polygon(corners, closed=True, facecolor="0.75", edgecolor="0.35", alpha=0.45, label="Chassis bracket")
                target.add_patch(bracket_patch)
                hardware_patches["chassis_bracket"] = bracket_patch
            motors = np.vstack((design.params.base_left, design.params.base_right))
            if mount is not None:
                motors = local_to_world(motors, mount)
            if geometry.motor_cans is not None:
                for point, spec, name, key in zip(motors, (geometry.motor_cans.motor_a, geometry.motor_cans.motor_b), ("Motor A", "Motor B"), ("motor_A", "motor_B")):
                    patch = Circle(point, spec.radius_mm, facecolor="0.35", edgecolor="0.1", alpha=0.45, label=name)
                    target.add_patch(patch)
                    hardware_patches[key] = patch
            target.plot(closed[:, 0], closed[:, 1], color="0.75", linewidth=1.0, label="Cycle")
            target.plot(motors[:, 0], motors[:, 1], "s", color="0.15", markersize=8, label="Motors A, B")
            pose_artists = self._create_pose_artists(
                target, design, self._poses, min(pose_index, cycle.n_samples - 1),
                mount=mount, capsules=True, geometry=geometry,
            )
            hardware_patches.update(pose_artists)
            if highlight:
                for part_name in closest_pair:
                    patch = hardware_patches.get(part_name)
                    if patch is not None:
                        patch.set_edgecolor("tab:red")
                        patch.set_linewidth(2.5)
            target.grid(True, alpha=0.2)
            return pose_artists

        self._clearance_left_pose_artists = draw_hardware(
            axes, index, highlight=not synchronized
        )
        self.witness_artists = (
            []
            if synchronized
            else draw_clearance_witnesses(
                axes, report, mount=mount, label="Closest-pair witness"
            )
        )
        minimum = float(getattr(report, "min_clearance_mm", float("nan")))
        witnesses = getattr(report, "witness_points_mm", None)
        if witnesses is None:
            zoom_axes.text(
                0.5,
                0.5,
                "No active hardware pair",
                ha="center",
                va="center",
                transform=zoom_axes.transAxes,
            )
            zoom_axes.set_axis_off()
        else:
            zoom_axes.set_aspect("equal", adjustable="box")
            zoom_axes.set_xlabel("x [mm]")
            zoom_axes.set_ylabel("y [mm]")
            zoom_axes.set_title("Worst-Case Witness Close-Up")
            draw_hardware(zoom_axes, worst_index)
            draw_clearance_witnesses(
                zoom_axes, report, mount=mount, label="Closest-pair witness"
            )
            witness_points = np.vstack(witnesses)
            if mount is not None:
                witness_points = local_to_world(witness_points, mount)
            w_a, w_b = witness_points
            middle = (w_a + w_b) / 2.0
            gap_mm = minimum if math.isfinite(minimum) else 0.0
            half_span = max(18.0, 1.8 * abs(gap_mm))
            zoom_axes.set_xlim(middle[0] - half_span, middle[0] + half_span)
            zoom_axes.set_ylim(middle[1] - half_span, middle[1] + half_span)
            pair_text = " / ".join(closest_pair) if closest_pair else "Closest hardware pair"
            gap_text = f"Gap {minimum:.2f} mm" if math.isfinite(minimum) else "Gap n/a"
            x_fraction = 0.5
            y_fraction = 0.5
            if half_span > 0.0:
                x_fraction = float((middle[0] - (middle[0] - half_span)) / (2.0 * half_span))
                y_fraction = float((middle[1] - (middle[1] - half_span)) / (2.0 * half_span))
            corners = ((0.04, 0.96), (0.96, 0.96), (0.04, 0.04), (0.96, 0.04))
            corner = max(
                corners,
                key=lambda point: (
                    (point[0] - x_fraction) ** 2 + (point[1] - y_fraction) ** 2
                ),
            )
            zoom_axes.annotate(
                f"{pair_text}\n{gap_text}",
                xy=middle,
                xytext=corner,
                textcoords="axes fraction",
                ha="left" if corner[0] < 0.5 else "right",
                va="top" if corner[1] > 0.5 else "bottom",
                color="#dc2626",
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "white",
                    "edgecolor": "#dc2626",
                    "alpha": 0.95,
                },
                arrowprops={"arrowstyle": "->", "color": "#dc2626", "linewidth": 0.8},
                zorder=10,
            )
        self.clearance_canvas.draw_idle()
        closest = getattr(report, "closest_pair", None)
        closest_text = " / ".join(closest) if closest else "No active hardware pair"
        hinges = getattr(report, "hinge_summaries", ()) or ()
        tightest = min(hinges, key=lambda hinge: hinge.min_angle_rad) if hinges else None
        phase = getattr(report, "worst_phase", None) or "n/a"
        timestamp = getattr(report, "worst_time_s", None)
        self.clearance_summary_label.setText(
            f"Closest Hardware Pair: {closest_text}\n"
            f"Minimum Physical Gap: {_format_mm(minimum)} mm\n"
            f"Required Min Gap: {self.min_clearance_spin.value():.2f} mm\n"
            f"Timestamp / Phase: {_format_optional(timestamp, 's')} / {phase}\n"
            f"Tightest Hinge Angle: {'n/a' if tightest is None else f'{math.degrees(tightest.min_angle_rad):.2f} deg ({tightest.hinge})'}"
        )
        passed = bool(report.passed)
        self.clearance_finding_label.setText(
            "PASS: Every active body pair and hinge satisfies the configured rules."
            if passed
            else "FAIL: At least one hardware pair or hinge violates the configured rules. Inspect the red witness and findings before using this design."
        )

    def _update_clearance_frame(self, index: int) -> None:
        """Move only the synchronized left pose, leaving axes and close-up fixed."""
        cycle = self._cycle
        if (
            cycle is None
            or self._poses is None
            or self._clearance_left_axes is None
            or not self._clearance_left_pose_artists
        ):
            return
        self._update_pose_artists(
            self._clearance_left_pose_artists,
            self.current_design(),
            self._poses,
            index,
            mount=cycle.mount,
            capsules=True,
            geometry=self.current_geometry(),
        )
        self.clearance_canvas.draw_idle()

    # -- actuator card ------------------------------------------------------

    def _on_zoom_loops_toggled(self, _checked: bool) -> None:
        if self._actuator_report is not None:
            self._show_torque(self._actuator_report)

    def _show_torque(self, report) -> None:
        figure = self.torque_figure
        figure.clear()
        axes = figure.add_subplot(111)
        axes.set_xlabel("Motor speed |q_dot| [rad/s]")
        axes.set_ylabel("Motor torque |tau| [N m]")
        spec = self.current_actuator_specs().left
        complete_envelope = all(
            value is not None
            for value in (
                spec.stall_torque_nm,
                spec.peak_torque_nm,
                spec.continuous_torque_nm,
                spec.no_load_speed_rad_s,
                spec.max_operating_speed_rad_s,
            )
        )
        axes.set_title(
            "Operating loops inside the motor envelope"
            if complete_envelope
            else "Operating loops · incomplete motor envelope"
        )
        if complete_envelope:
            max_speed = float(spec.max_operating_speed_rad_s)
            no_load = float(spec.no_load_speed_rad_s)
            stall = float(spec.stall_torque_nm)
            peak = float(spec.peak_torque_nm)
            speed_grid = np.linspace(0.0, max_speed, 200)
            ceiling = np.minimum(peak, stall * np.maximum(0.0, 1.0 - speed_grid / no_load))
            axes.fill_between(speed_grid, np.zeros_like(speed_grid), ceiling, color="tab:green", alpha=0.13, label="Safe envelope")
            axes.plot(speed_grid, ceiling, color="tab:green", linewidth=1.8, label="Peak / stall-to-no-load limit")
        else:
            axes.text(
                0.02,
                0.98,
                "Envelope not verified; missing: " + ", ".join(spec.missing_fields),
                transform=axes.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color="#a16207",
            )
        if spec.max_operating_speed_rad_s is not None:
            axes.axvline(float(spec.max_operating_speed_rad_s), color="tab:green", linestyle=":", linewidth=1.2)
        if spec.continuous_torque_nm is not None:
            axes.axhline(float(spec.continuous_torque_nm), color="tab:red", linestyle="--", linewidth=1.4, label="Continuous RMS limit")
        cases = getattr(report, "case_reports", ()) or ()
        operating_loops: list[np.ndarray] = []
        if cases:
            case = cases[0]
            speed = np.abs(np.asarray(report.kinematics.q_dot_rad_s, dtype=np.float64))
            torque = np.abs(np.asarray(case.torque_nm, dtype=np.float64))
            for joint, color in ((0, "tab:blue"), (1, "tab:orange")):
                loop = np.column_stack((speed[:, joint], torque[:, joint]))
                loop = loop[np.all(np.isfinite(loop), axis=1)]
                if loop.shape[0]:
                    operating_loops.append(loop)
                    loop = np.vstack((loop, loop[0]))
                    axes.plot(loop[:, 0], loop[:, 1], color=color, linewidth=1.6, label="Left motor" if joint == 0 else "Right motor")
        axes.set_xlim(left=0.0)
        axes.set_ylim(bottom=0.0)
        if self.zoom_loops_check.isChecked() and operating_loops:
            loop_points = np.vstack(operating_loops)
            x_min, x_max = np.min(loop_points[:, 0]), np.max(loop_points[:, 0])
            y_min, y_max = np.min(loop_points[:, 1]), np.max(loop_points[:, 1])
            x_padding = 0.25 * max(float(x_max - x_min), 1.0)
            y_padding = 0.25 * max(float(y_max - y_min), 1.0)
            axes.set_xlim(max(0.0, float(x_min) - x_padding), float(x_max) + x_padding)
            axes.set_ylim(max(0.0, float(y_min) - y_padding), float(y_max) + y_padding)
        (self.torque_left_marker,) = axes.plot(
            [], [], "o", color="tab:blue", markeredgecolor="white",
            markeredgewidth=1.2, markersize=9, linestyle="none",
            label="Left current sample", zorder=6,
        )
        (self.torque_right_marker,) = axes.plot(
            [], [], "o", color="tab:orange", markeredgecolor="white",
            markeredgewidth=1.2, markersize=9, linestyle="none",
            label="Right current sample", zorder=6,
        )
        axes.grid(True, alpha=0.22)
        axes.legend(loc="best", fontsize=8)
        self._update_torque_markers(int(self._animation_index))
        self.torque_canvas.draw_idle()
        self._update_utilization_bars(report)
        if cases:
            case = cases[0]
            torque_values = np.abs(np.asarray(case.torque_nm, dtype=np.float64))
            speed_values = np.abs(
                np.asarray(report.kinematics.q_dot_rad_s, dtype=np.float64)
            )
            peak_torque = (
                float(np.nanmax(torque_values))
                if np.any(np.isfinite(torque_values))
                else float("nan")
            )
            peak_speed = (
                float(np.nanmax(speed_values))
                if np.any(np.isfinite(speed_values))
                else float("nan")
            )
            self.torque_summary_label.setText(
                f"Peak |tau|: {peak_torque:.3f} N m\nPeak |q_dot|: {peak_speed:.3f} rad/s\nVerdict: {report.verdict}"
            )
        else:
            self.torque_summary_label.setText(f"Peak |tau|: n/a\nPeak |q_dot|: n/a\nVerdict: {report.verdict}")

    def _update_torque_markers(self, index: int) -> None:
        """Move the persistent operating-point artists to one cycle sample."""
        left = self.torque_left_marker
        right = self.torque_right_marker
        if left is None or right is None:
            return
        report = self._actuator_report
        cases = getattr(report, "case_reports", ()) or () if report is not None else ()
        if not cases:
            left.set_data([], [])
            right.set_data([], [])
            self.torque_canvas.draw_idle()
            return
        speed = np.abs(np.asarray(report.kinematics.q_dot_rad_s, dtype=np.float64))
        torque = np.abs(np.asarray(cases[0].torque_nm, dtype=np.float64))
        for joint, marker in ((0, left), (1, right)):
            if 0 <= index < speed.shape[0] and 0 <= index < torque.shape[0]:
                point = np.array([speed[index, joint], torque[index, joint]])
                if np.all(np.isfinite(point)):
                    marker.set_data([float(point[0])], [float(point[1])])
                    continue
            marker.set_data([], [])
        self.torque_canvas.draw_idle()

    def _update_utilization_bars(self, report) -> None:
        cases = getattr(report, "case_reports", ()) or ()
        for bar, name in (
            (self.peak_speed_bar, "speed_utilization"),
            (self.torque_speed_bar, "torque_speed_utilization"),
            (self.continuous_bar, "continuous_utilization"),
        ):
            values = []
            for case in cases:
                array = np.asarray(getattr(case, name, ()), dtype=np.float64).reshape(-1)
                values.extend(float(value) for value in array if math.isfinite(float(value)))
            if not values:
                bar.setValue(0)
                bar.setFormat("n/a")
                continue
            worst = max(values)
            bar.setValue(min(100, max(0, int(round(worst * 100.0)))))
            bar.setFormat(f"{worst * 100.0:.1f}%")

    def _actuator_findings(self, report) -> list[str]:
        lines = []
        for finding in report.findings:
            observed = getattr(finding, "observed", None)
            suffix = "" if observed is None else f" (observed {observed:.4g})"
            lines.append(f"actuator: {finding.message}{suffix}")
        return lines

    def _clearance_findings(self, report) -> list[str]:
        return [f"clearance: {finding.message}" for finding in report.findings]

    def _show_findings(self, findings: list[str]) -> None:
        self.findings_label.setText("\n".join(findings) if findings else "No findings.")


def _format_optional(value: float | None, unit: str) -> str:
    return "n/a" if value is None else f"{float(value):.3f} {unit}"

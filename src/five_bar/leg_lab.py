"""The Robotic Leg Lab: the PySide6 adapter of the headless leg suite.

The lab is a thin shell around the four public operations of the suite. It
never reproduces a kinematic, a torque, or a distance equation of its own:
the gait, the actuator report, the clearance report, and the candidate matrix
all come from :mod:`five_bar.gait`, :mod:`five_bar.actuators`,
:mod:`five_bar.clearance`, and :mod:`five_bar.comparator`.

The long comparison runs in a worker thread, exactly like the optimizer
search of the other workspace, so the window stays responsive while a matrix
is built.

This module may import Qt. The five headless modules of the suite never do.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import actuators as actuators_module
from . import clearance as clearance_module
from . import comparator as comparator_module
from . import gait as gait_module
from .diagnostics import draw_clearance_witnesses
from .extended import ExtendedLinkParams
from .leg_types import (
    ACTUATOR_ASSUMPTIONS,
    ActuatorEvalConfig,
    ActuatorSpec,
    ActuatorSpecs,
    AssumedLoadCase,
    CandidateDesign,
    CapsuleSpec,
    ClearanceConfig,
    ComparisonMatrixReport,
    ComparisonScenarios,
    EvaluationScenario,
    GaitConfig,
    LinkGeometry,
    PhysicalLegGeometry,
    WorkingMode,
    ZSpan,
)
from .packaging import MotorMount, PackagingBox, local_to_world
from .types import (
    MODE_LEFT_LEFT,
    MODE_O,
    MODE_RIGHT_RIGHT,
    MODE_X,
    EvalConfig,
)

__all__ = [
    "ComparisonWorker",
    "LegLabWidget",
    "MODE_CHOICES",
    "check_physical_clearance",
    "compare_candidate_designs",
    "evaluate_actuator_requirements",
    "generate_walking_cycle",
]

#: The working modes the lab offers, with their readable names.
MODE_CHOICES: tuple[tuple[str, WorkingMode], ...] = (
    ("O outward (-1, +1)", MODE_O),
    ("X inward (+1, -1)", MODE_X),
    ("<< left-left (-1, -1)", MODE_LEFT_LEFT),
    (">> right-right (+1, +1)", MODE_RIGHT_RIGHT),
)

#: The Z span of the link-only geometry of the lab.
LINK_SPAN = ZSpan(0.0, 4.0)

#: The link radii of the lab, in mm.
LINK_RADII: tuple[float, float, float] = (5.0, 3.0, 3.0)

#: The columns of the comparison matrix.
MATRIX_COLUMNS: tuple[str, ...] = (
    "Design",
    "Tier",
    "Rank",
    "Length [mm]",
    "Worst utilization",
    "Min clearance [mm]",
)


# --------------------------------------------------------------------------
# The four public operations
# --------------------------------------------------------------------------


def generate_walking_cycle(gait_config: GaitConfig, mount: MotorMount | None = None):
    """Generate a walking cycle with the headless gait generator.

    The call is forwarded at run time, so the lab always uses the very same
    implementation as the rest of the suite.

    Parameters
    ----------
    gait_config : GaitConfig
        The configuration of the cycle.
    mount : MotorMount or None
        The chassis motor placement.

    Returns
    -------
    WalkingCycle
        The generated cycle.
    """
    return gait_module.generate_walking_cycle(gait_config, mount=mount)


def evaluate_actuator_requirements(
    params,
    cycle,
    load_cases,
    actuator_specs,
    config: ActuatorEvalConfig | None = None,
):
    """Evaluate the actuator requirements with the headless evaluator.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design under test.
    cycle : WalkingCycle
        The cycle of the cell.
    load_cases : tuple[AssumedLoadCase, ...]
        The assumed load cases.
    actuator_specs : ActuatorSpecs
        The output-side datasheet of each joint.
    config : ActuatorEvalConfig or None
        The evaluation configuration.

    Returns
    -------
    ActuatorEvalReport
        The report.
    """
    return actuators_module.evaluate_actuator_requirements(
        params, cycle, load_cases, actuator_specs, config
    )


def check_physical_clearance(
    params,
    cycle,
    geometry: PhysicalLegGeometry,
    config: ClearanceConfig | None = None,
):
    """Check the physical clearance with the headless evaluator.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design under test.
    cycle : WalkingCycle
        The cycle of the cell.
    geometry : PhysicalLegGeometry
        The dimensions and the Z spans of the parts.
    config : ClearanceConfig or None
        The evaluation configuration.

    Returns
    -------
    ClearanceReport
        The report.
    """
    return clearance_module.check_physical_clearance(params, cycle, geometry, config)


def compare_candidate_designs(designs, scenarios):
    """Compare the candidates with the headless comparator.

    Parameters
    ----------
    designs : Sequence[CandidateDesign]
        The candidate designs.
    scenarios : ComparisonScenarios or Sequence[EvaluationScenario]
        The scenarios every design is evaluated against.

    Returns
    -------
    ComparisonMatrixReport
        The tiered, ranked, and traded-off matrix.
    """
    return comparator_module.compare_candidate_designs(designs, scenarios)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _spin(
    minimum: float,
    maximum: float,
    value: float,
    decimals: int = 2,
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
    box.setMinimumWidth(120)
    return box


def _wrapped_label(text: str = "", *, bold: bool = False) -> QLabel:
    """Build a label that wraps its text instead of stretching the layout.

    Parameters
    ----------
    text : str
        The text of the label.
    bold : bool
        True for a bold header.

    Returns
    -------
    QLabel
        The new label.
    """
    label = QLabel(text)
    label.setWordWrap(True)
    label.setAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
    )
    label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    if bold:
        font = label.font()
        font.setBold(True)
        label.setFont(font)
    return label


def _scroll_panel(widget: QWidget) -> QScrollArea:
    """Put a widget into a scroll area that never clips it sideways.

    Parameters
    ----------
    widget : QWidget
        The panel to wrap.

    Returns
    -------
    QScrollArea
        The scroll area of the panel.
    """
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(widget)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setMinimumHeight(0)
    scroll.setSizePolicy(
        QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding
    )
    return scroll


def _format_mm(value: float) -> str:
    """Format a length in mm, and keep an infinite clearance honest.

    Parameters
    ----------
    value : float
        The length in mm.

    Returns
    -------
    str
        The formatted length.
    """
    number = float(value)
    if math.isnan(number):
        return "n/a"
    if math.isinf(number):
        return "no active pair"
    return f"{number:.2f}"


def _format_fraction(value: float) -> str:
    """Format a utilization as a percentage, and keep a missing one honest.

    Parameters
    ----------
    value : float
        The utilization as a fraction.

    Returns
    -------
    str
        The formatted utilization.
    """
    number = float(value)
    if math.isnan(number):
        return "n/a"
    if math.isinf(number):
        return "n/a"
    return f"{number * 100.0:.1f}%"


# --------------------------------------------------------------------------
# The worker
# --------------------------------------------------------------------------


class ComparisonWorker(QObject):
    """Runs the candidate comparison off the GUI thread.

    The worker owns no widget. It reports the finished matrix through the
    ``finished`` signal and any failure through the ``failed`` signal.
    """

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, designs, scenarios) -> None:
        """Build the worker.

        Parameters
        ----------
        designs : Sequence[CandidateDesign]
            The candidate designs.
        scenarios : ComparisonScenarios or Sequence[EvaluationScenario]
            The scenarios every design is evaluated against.
        """
        super().__init__()
        self._designs = tuple(designs)
        self._scenarios = scenarios

    @Slot()
    def run(self) -> None:
        """Execute the comparison and publish its outcome."""
        try:
            report = compare_candidate_designs(self._designs, self._scenarios)
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(report)


# --------------------------------------------------------------------------
# The lab
# --------------------------------------------------------------------------


class LegLabWidget(QWidget):
    """The Robotic Leg Lab workspace.

    The widget owns the candidate list, the scenario inputs, and the four
    actions of the suite: the gait, the actuator report, the clearance
    report, and the candidate comparison. Every number it shows comes from
    the headless modules.
    """

    #: Emitted when the user asks for the candidate of the optimizer.
    current_candidate_requested = Signal()

    #: Emitted when a comparison finished.
    comparison_finished = Signal(object)

    #: Emitted when a comparison failed.
    comparison_failed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the lab.

        Parameters
        ----------
        parent : QWidget or None
            The owner of the widget.
        """
        super().__init__(parent)
        #: The imported candidates, in import order.
        self.candidates: list[CandidateDesign] = []
        #: The candidate the lab currently works on.
        self.current_candidate: CandidateDesign | None = None
        #: The matrix of the last comparison.
        self.matrix_report: ComparisonMatrixReport | None = None
        #: True when an optimizer workspace drives the candidate import.
        self.optimizer_attached = False
        #: The artists of the last witness overlay.
        self.witness_artists: list = []

        self._cycle = None
        self._thread: QThread | None = None
        self._worker: ComparisonWorker | None = None

        self._build_controls()
        self._build_results()
        self._assemble()

    # -- construction -------------------------------------------------------

    def _build_controls(self) -> None:
        """Build the control panel of the lab."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 10, 6)
        layout.setSpacing(6)

        # -- the candidate ----------------------------------------------------
        candidate_group = QGroupBox("Candidate")
        form = QFormLayout(candidate_group)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setContentsMargins(6, 6, 6, 6)
        self.name_edit = QLineEdit("Baseline")
        self.name_edit.setMinimumWidth(140)
        form.addRow("Name", self.name_edit)
        self.d_spin = _spin(40.0, 400.0, 100.0)
        self.a_l_spin = _spin(20.0, 250.0, 90.0)
        self.b_l_spin = _spin(10.0, 150.0, 60.0)
        self.a_r_spin = _spin(20.0, 250.0, 90.0)
        self.b_r_spin = _spin(10.0, 150.0, 60.0)
        self.toe_spin = _spin(0.0, 120.0, 0.0)
        self.toe_angle_spin = _spin(-180.0, 180.0, 0.0, 1)
        form.addRow("d [mm]", self.d_spin)
        form.addRow("a_L [mm]", self.a_l_spin)
        form.addRow("b_L [mm]", self.b_l_spin)
        form.addRow("a_R [mm]", self.a_r_spin)
        form.addRow("b_R [mm]", self.b_r_spin)
        form.addRow("Toe [mm]", self.toe_spin)
        form.addRow("Toe angle [deg]", self.toe_angle_spin)
        layout.addWidget(candidate_group)

        buttons = QHBoxLayout()
        self.add_candidate_button = QPushButton("Add")
        self.add_candidate_button.clicked.connect(self.add_candidate_from_inputs)
        self.import_current_button = QPushButton("Import current")
        self.import_current_button.clicked.connect(self._on_import_current)
        self.load_json_button = QPushButton("Load JSON ...")
        self.load_json_button.clicked.connect(self.load_candidates_dialog)
        buttons.addWidget(self.add_candidate_button)
        buttons.addWidget(self.import_current_button)
        buttons.addWidget(self.load_json_button)
        layout.addLayout(buttons)

        self.candidate_combo = QComboBox()
        self.candidate_combo.currentIndexChanged.connect(self._on_candidate_selected)
        layout.addWidget(_wrapped_label("Imported candidates"))
        layout.addWidget(self.candidate_combo)

        # -- the scenario -----------------------------------------------------
        scenario_group = QGroupBox("Scenario")
        scenario_form = QFormLayout(scenario_group)
        scenario_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        scenario_form.setContentsMargins(6, 6, 6, 6)
        self.mode_combo = QComboBox()
        for label, mode in MODE_CHOICES:
            self.mode_combo.addItem(label, mode)
        self.mode_combo.setCurrentIndex(0)
        scenario_form.addRow("Working mode", self.mode_combo)
        self.ride_spin = _spin(20.0, 400.0, 120.0)
        self.travel_spin = _spin(1.0, 200.0, 20.0)
        self.swing_spin = _spin(0.0, 200.0, 10.0)
        self.period_spin = _spin(0.2, 10.0, 2.0)
        self.duty_spin = _spin(0.06, 0.94, 0.6)
        self.stride_spin = _spin(0.0, 400.0, 50.0)
        self.samples_spin = _spin(20, 1000, 40)
        self.samples_spin.setDecimals(0)
        scenario_form.addRow("Ride height [mm]", self.ride_spin)
        scenario_form.addRow("Stance travel [mm]", self.travel_spin)
        scenario_form.addRow("Swing clearance [mm]", self.swing_spin)
        scenario_form.addRow("Cycle period [s]", self.period_spin)
        scenario_form.addRow("Duty factor", self.duty_spin)
        scenario_form.addRow("Stride centre [mm]", self.stride_spin)
        scenario_form.addRow("Samples", self.samples_spin)

        self.load_spin = _spin(0.0, 5000.0, 0.0)
        scenario_form.addRow("Stance load [N]", self.load_spin)
        self.stall_spin = _spin(0.01, 5000.0, 10.0)
        self.peak_spin = _spin(0.01, 5000.0, 12.0)
        self.continuous_spin = _spin(0.01, 5000.0, 5.0)
        self.no_load_spin = _spin(0.01, 500.0, 30.0)
        self.max_speed_spin = _spin(0.01, 500.0, 25.0)
        scenario_form.addRow("Stall [N m]", self.stall_spin)
        scenario_form.addRow("Peak [N m]", self.peak_spin)
        scenario_form.addRow("Continuous [N m]", self.continuous_spin)
        scenario_form.addRow("No-load speed [rad/s]", self.no_load_spin)
        scenario_form.addRow("Max speed [rad/s]", self.max_speed_spin)

        self.min_clearance_spin = _spin(0.0, 50.0, 0.0)
        self.min_hinge_spin = _spin(0.0, 180.0, 0.0, 1)
        scenario_form.addRow("Min clearance [mm]", self.min_clearance_spin)
        scenario_form.addRow("Min hinge angle [deg]", self.min_hinge_spin)
        layout.addWidget(scenario_group)

        # -- the actions ------------------------------------------------------
        action_group = QGroupBox("Actions")
        action_layout = QVBoxLayout(action_group)
        action_layout.setContentsMargins(6, 6, 6, 6)
        self.gait_button = QPushButton("1 · Gait cycle")
        self.gait_button.clicked.connect(self.run_gait)
        self.actuator_button = QPushButton("2 · Actuator report")
        self.actuator_button.clicked.connect(self.run_actuator)
        self.clearance_button = QPushButton("3 · Clearance report")
        self.clearance_button.clicked.connect(self.run_clearance)
        self.compare_button = QPushButton("4 · Compare candidates")
        self.compare_button.clicked.connect(self.run_comparison)
        for button in (
            self.gait_button,
            self.actuator_button,
            self.clearance_button,
            self.compare_button,
        ):
            action_layout.addWidget(button)
        self.ranking_combo = QComboBox()
        self.ranking_combo.addItem("Rank by total length", "total_length")
        self.ranking_combo.addItem("Rank by actuator margin", "actuator_margin")
        self.ranking_combo.addItem("Rank by body clearance", "clearance")
        action_layout.addWidget(self.ranking_combo)
        layout.addWidget(action_group)
        layout.addStretch(1)

        self.controls_panel = panel
        self.controls_scroll = _scroll_panel(panel)

    def _build_results(self) -> None:
        """Build the result panel of the lab."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 10, 6)
        layout.setSpacing(6)

        self.status_label = _wrapped_label("Ready.")
        self.verdict_label = _wrapped_label("No comparison yet.", bold=True)
        self.findings_label = _wrapped_label("")
        self.assumptions_label = _wrapped_label("\n".join(ACTUATOR_ASSUMPTIONS))
        layout.addWidget(self.status_label)
        layout.addWidget(self.verdict_label)
        layout.addWidget(self.findings_label)

        matrix_group = QGroupBox("Candidate matrix")
        matrix_layout = QVBoxLayout(matrix_group)
        matrix_layout.setContentsMargins(6, 6, 6, 6)
        self.matrix_table = QTableWidget(0, len(MATRIX_COLUMNS))
        self.matrix_table.setHorizontalHeaderLabels(list(MATRIX_COLUMNS))
        self.matrix_table.verticalHeader().setVisible(False)
        self.matrix_table.setWordWrap(True)
        self.matrix_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.matrix_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        header = self.matrix_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        matrix_layout.addWidget(self.matrix_table)
        layout.addWidget(matrix_group)

        assumptions_group = QGroupBox("Actuator assumptions")
        assumptions_layout = QVBoxLayout(assumptions_group)
        assumptions_layout.setContentsMargins(6, 6, 6, 6)
        assumptions_layout.addWidget(self.assumptions_label)
        layout.addWidget(assumptions_group)

        gait_group = QGroupBox("Gait cycle")
        gait_layout = QVBoxLayout(gait_group)
        gait_layout.setContentsMargins(6, 6, 6, 6)
        self.gait_figure = Figure(figsize=(5.0, 4.0))
        self.gait_canvas = FigureCanvasQTAgg(self.gait_figure)
        gait_layout.addWidget(self.gait_canvas)
        layout.addWidget(gait_group)

        clearance_group = QGroupBox("Clearance witnesses")
        clearance_layout = QVBoxLayout(clearance_group)
        clearance_layout.setContentsMargins(6, 6, 6, 6)
        self.clearance_figure = Figure(figsize=(5.0, 4.0))
        self.clearance_canvas = FigureCanvasQTAgg(self.clearance_figure)
        clearance_layout.addWidget(self.clearance_canvas)
        layout.addWidget(clearance_group)
        layout.addStretch(1)

        self.results_panel = panel
        self.results_scroll = _scroll_panel(panel)

    def _assemble(self) -> None:
        """Put the control panel and the result panel side by side."""
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.controls_scroll)
        splitter.addWidget(self.results_scroll)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 900])
        self.lab_splitter = splitter

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)

    # -- the candidate ------------------------------------------------------

    @property
    def selected_candidate(self) -> CandidateDesign | None:
        """The candidate the lab currently works on.

        Returns
        -------
        CandidateDesign or None
            The selected candidate, or None when none was imported.
        """
        return self.current_candidate

    def import_candidate(self, design: CandidateDesign) -> CandidateDesign:
        """Import a candidate into the lab.

        A candidate with a known name replaces the earlier one, so the import
        of the optimizer workspace can be repeated without piling up
        duplicates.

        Parameters
        ----------
        design : CandidateDesign
            The candidate to import.

        Returns
        -------
        CandidateDesign
            The imported candidate.
        """
        for index, existing in enumerate(self.candidates):
            if existing.name == design.name:
                self.candidates[index] = design
                break
        else:
            self.candidates.append(design)
        self.current_candidate = design
        self._refresh_candidate_combo(design.name)
        self.status_label.setText(
            f"Imported candidate {design.name!r}: "
            f"{design.params.total_length:.1f} mm of moving length."
        )
        return design

    def add_candidate_from_inputs(self) -> CandidateDesign | None:
        """Build a candidate from the inputs of the lab and import it.

        Returns
        -------
        CandidateDesign or None
            The imported candidate, or None when the inputs are refused.
        """
        name = self.name_edit.text().strip() or "Candidate"
        try:
            design = CandidateDesign(
                name=name,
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
            )
        except ValueError as exc:
            self.status_label.setText(f"The candidate was refused: {exc}")
            return None
        return self.import_candidate(design)

    def _refresh_candidate_combo(self, selected: str | None = None) -> None:
        """Rebuild the candidate list of the combo box.

        Parameters
        ----------
        selected : str or None
            The name of the candidate that stays selected.
        """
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
        """Follow the selection of the combo box.

        Parameters
        ----------
        index : int
            The index of the selected entry.
        """
        if 0 <= index < len(self.candidates):
            self.current_candidate = self.candidates[index]
            mode = self.current_candidate.eval_config.mode
            position = self.mode_combo.findData((int(mode[0]), int(mode[1])))
            if position >= 0:
                self.mode_combo.setCurrentIndex(position)

    def _on_import_current(self) -> None:
        """Ask for the candidate of the optimizer workspace."""
        if self.optimizer_attached:
            self.status_label.setText("Asking the optimizer workspace ...")
            self.current_candidate_requested.emit()
            return
        self.add_candidate_from_inputs()

    # -- saved JSON ---------------------------------------------------------

    def load_candidates_dialog(self) -> list[CandidateDesign]:
        """Ask for a JSON file and load its candidates.

        Returns
        -------
        list[CandidateDesign]
            The imported candidates.
        """
        name, _filter = QFileDialog.getOpenFileName(
            self, "Load candidates", str(Path.cwd()), "JSON files (*.json);;All files (*)"
        )
        if not name:
            return []
        return self.load_candidates_json(Path(name))

    def load_candidates_json(self, path: str | Path) -> list[CandidateDesign]:
        """Load the candidates of a saved JSON file.

        Parameters
        ----------
        path : str or Path
            The file to read.

        Returns
        -------
        list[CandidateDesign]
            The imported candidates.
        """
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
        """Build a candidate from its saved description.

        Parameters
        ----------
        entry : dict
            The saved description of one candidate.

        Returns
        -------
        CandidateDesign
            The candidate.
        """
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
            source=str(entry.get("source", "")),
        )

    # -- the scenario -------------------------------------------------------

    def current_mode(self) -> WorkingMode:
        """The working mode of the lab.

        Returns
        -------
        WorkingMode
            The selected working mode.
        """
        data = self.mode_combo.currentData()
        return (int(data[0]), int(data[1]))

    def current_eval_config(self) -> EvalConfig:
        """The evaluation configuration of the lab.

        Returns
        -------
        EvalConfig
            The configuration, built around the selected working mode.
        """
        return EvalConfig(mode=self.current_mode())

    def current_gait_config(self) -> GaitConfig:
        """The gait configuration of the lab.

        Returns
        -------
        GaitConfig
            The configuration of the cycle.
        """
        mount = self.current_candidate.mount if self.current_candidate else None
        centre = None if mount is not None else float(self.stride_spin.value())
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
        """The assumed load cases of the lab.

        Returns
        -------
        tuple[AssumedLoadCase, ...]
            The load cases of the scenario.
        """
        return (
            AssumedLoadCase(
                "lab_load", (0.0, float(self.load_spin.value())), is_static=True
            ),
        )

    def current_actuator_specs(self) -> ActuatorSpecs:
        """The actuator datasheet of the lab.

        Returns
        -------
        ActuatorSpecs
            The output-side datasheet of each joint.
        """
        spec = ActuatorSpec(
            stall_torque_nm=float(self.stall_spin.value()),
            peak_torque_nm=float(self.peak_spin.value()),
            continuous_torque_nm=float(self.continuous_spin.value()),
            no_load_speed_rad_s=float(self.no_load_spin.value()),
            max_operating_speed_rad_s=float(self.max_speed_spin.value()),
        )
        return ActuatorSpecs.symmetric(spec)

    def current_geometry(self) -> PhysicalLegGeometry:
        """The physical geometry of the lab.

        Returns
        -------
        PhysicalLegGeometry
            The link-only geometry of the scenario.
        """
        prox, dist, toe = LINK_RADII
        return PhysicalLegGeometry(
            links=LinkGeometry(
                prox_l=CapsuleSpec(prox, LINK_SPAN),
                dist_l=CapsuleSpec(dist, LINK_SPAN),
                prox_r=CapsuleSpec(prox, LINK_SPAN),
                dist_r=CapsuleSpec(dist, LINK_SPAN),
                toe=CapsuleSpec(toe, LINK_SPAN),
            )
        )

    def current_actuator_config(self) -> ActuatorEvalConfig:
        """The effective actuator configuration of the lab.

        Returns
        -------
        ActuatorEvalConfig
            The configuration, carrying the working mode of the lab.
        """
        return ActuatorEvalConfig(mode=self.current_mode())

    def current_clearance_config(self) -> ClearanceConfig:
        """The effective clearance configuration of the lab.

        Returns
        -------
        ClearanceConfig
            The configuration, carrying the working mode of the lab.
        """
        return ClearanceConfig(
            mode=self.current_mode(),
            min_clearance_mm=float(self.min_clearance_spin.value()),
            min_hinge_angle_rad=math.radians(float(self.min_hinge_spin.value())),
        )

    def current_scenario(self) -> EvaluationScenario:
        """The scenario of the lab.

        Returns
        -------
        EvaluationScenario
            The scenario every candidate is evaluated against.
        """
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
        """The scenario bundle of the lab.

        Returns
        -------
        ComparisonScenarios
            The scenario and the ranking key of the lab.
        """
        return ComparisonScenarios(
            (self.current_scenario(),),
            ranking_key=str(self.ranking_combo.currentData()),
        )

    def current_design(self) -> CandidateDesign:
        """The design the lab measures.

        The selected candidate is used when there is one. Otherwise the
        inputs of the lab are read, so the actions always have a design to
        measure.

        Returns
        -------
        CandidateDesign
            The design.
        """
        if self.current_candidate is not None:
            return self.current_candidate
        params = ExtendedLinkParams(
            d=float(self.d_spin.value()),
            a_l=float(self.a_l_spin.value()),
            b_l=float(self.b_l_spin.value()),
            a_r=float(self.a_r_spin.value()),
            b_r=float(self.b_r_spin.value()),
            toe_length_mm=float(self.toe_spin.value()),
            toe_angle_deg=float(self.toe_angle_spin.value()),
        )
        return CandidateDesign(
            name=self.name_edit.text().strip() or "Baseline",
            params=params,
            eval_config=self.current_eval_config(),
        )

    # -- the four actions ---------------------------------------------------

    def run_gait(self):
        """Generate the walking cycle of the current design.

        Returns
        -------
        WalkingCycle
            The generated cycle.
        """
        design = self.current_design()
        cycle = generate_walking_cycle(
            self.current_gait_config(), mount=design.mount
        )
        self._cycle = cycle
        self._show_gait(cycle)
        self.status_label.setText(
            f"Gait cycle of {design.name!r}: {cycle.n_samples} samples, "
            f"{cycle.stance_duration_s:.2f} s of stance, "
            f"{cycle.swing_duration_s:.2f} s of swing."
        )
        return cycle

    def current_cycle(self):
        """The cycle the lab measures.

        Returns
        -------
        WalkingCycle
            The cycle of the last gait action, generated on demand.
        """
        if self._cycle is None:
            self._cycle = self.run_gait()
        return self._cycle

    def run_actuator(self):
        """Evaluate the actuator requirements of the current design.

        Returns
        -------
        ActuatorEvalReport
            The report.
        """
        design = self.current_design()
        cycle = self.current_cycle()
        report = evaluate_actuator_requirements(
            design.params,
            cycle,
            self.current_load_cases(),
            self.current_actuator_specs(),
            self.current_actuator_config(),
        )
        self.status_label.setText(
            f"Actuator verdict of {design.name!r}: {report.verdict}."
        )
        self._show_findings(self._actuator_findings(report))
        return report

    def run_clearance(self):
        """Check the physical clearance of the current design.

        Returns
        -------
        ClearanceReport
            The report.
        """
        design = self.current_design()
        cycle = self.current_cycle()
        report = check_physical_clearance(
            design.params,
            cycle,
            self.current_geometry(),
            self.current_clearance_config(),
        )
        self.status_label.setText(
            f"Clearance verdict of {design.name!r}: "
            f"{'pass' if report.passed else 'fail'}."
        )
        self._show_findings(self._clearance_findings(report))
        self._show_clearance(report, cycle)
        return report

    def run_comparison(self) -> None:
        """Compare the candidates in the background thread."""
        if self._thread is not None:
            return
        designs = self.candidates or [self.current_design()]
        scenarios = self.current_scenarios()
        worker = ComparisonWorker(designs, scenarios)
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
        self.status_label.setText("Comparing the candidates ...")
        thread.start()

    def wait_for_comparison(self, timeout_ms: int = 20000) -> bool:
        """Run the event loop until the comparison finished.

        Parameters
        ----------
        timeout_ms : int
            The longest wait, in milliseconds.

        Returns
        -------
        bool
            True when the comparison finished in time.
        """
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
        """Stop a running comparison.

        Parameters
        ----------
        timeout_ms : int
            The longest wait for the worker thread, in milliseconds.
        """
        thread = self._thread
        if thread is None:
            return
        thread.quit()
        if not thread.wait(timeout_ms):
            # The comparison is still running. Detach the thread so it is
            # not destroyed together with the lab.
            thread.setParent(None)
        self._thread = None
        self._worker = None
        self.compare_button.setEnabled(True)

    # -- the results ---------------------------------------------------------

    def _on_comparison_finished(self, report: object) -> None:
        """Show a finished matrix.

        Parameters
        ----------
        report : ComparisonMatrixReport
            The matrix.
        """
        self.show_comparison(report)
        self.comparison_finished.emit(report)

    def _on_comparison_failed(self, message: str) -> None:
        """Show a failed comparison.

        Parameters
        ----------
        message : str
            The message of the failure.
        """
        self.status_label.setText(f"The comparison failed: {message}")
        self.verdict_label.setText("The comparison failed.")
        self.comparison_failed.emit(message)

    def _on_thread_finished(self) -> None:
        """Release the worker thread."""
        self._thread = None
        self._worker = None
        self.compare_button.setEnabled(True)

    def show_comparison(self, report: ComparisonMatrixReport) -> None:
        """Show a comparison matrix.

        The tiers, the ranks, and the trade-offs are visible right away. No
        export file is needed to see them.

        Parameters
        ----------
        report : ComparisonMatrixReport
            The matrix to show.
        """
        self.matrix_report = report
        self._fill_matrix(report)
        self.verdict_label.setText(self._verdict_text(report))
        self.findings_label.setText(self._trade_off_text(report))
        self.status_label.setText(
            f"Compared {len(report.candidates)} candidates over "
            f"{len(report.scenario_names)} scenarios."
        )

    def _fill_matrix(self, report: ComparisonMatrixReport) -> None:
        """Fill the matrix table.

        Parameters
        ----------
        report : ComparisonMatrixReport
            The matrix to show.
        """
        table = self.matrix_table
        table.setRowCount(len(report.candidates))
        for row, comparison in enumerate(report.candidates):
            values = (
                comparison.design.name,
                str(comparison.tier),
                "" if comparison.rank is None else str(comparison.rank),
                f"{comparison.design.params.total_length:.1f}",
                _format_fraction(comparison.worst_actuator_utilization),
                _format_mm(comparison.minimum_clearance_mm),
            )
            for column, value in enumerate(values):
                table.setItem(row, column, QTableWidgetItem(value))

    def _verdict_text(self, report: ComparisonMatrixReport) -> str:
        """The one-line verdict of a matrix.

        Parameters
        ----------
        report : ComparisonMatrixReport
            The matrix.

        Returns
        -------
        str
            The verdict text.
        """
        tiers = [comparison.tier for comparison in report.candidates]
        passing = tiers.count("pass")
        unverified = tiers.count("not_verified")
        failing = tiers.count("fail")
        ranked = ", ".join(report.ranked_design_names) or "none"
        return (
            f"Ranking {report.ranking_key}: {passing} pass, {unverified} not_verified, "
            f"{failing} fail | ranked: {ranked}"
        )

    def _trade_off_text(self, report: ComparisonMatrixReport) -> str:
        """The trade-offs and the findings of a matrix.

        Parameters
        ----------
        report : ComparisonMatrixReport
            The matrix.

        Returns
        -------
        str
            The text of the findings.
        """
        lines: list[str] = []
        for reason in report.tradeoffs:
            lines.append(f"Trade-off: {reason.message}")
        for comparison in report.candidates:
            for cell in comparison.cells:
                for finding in cell.findings:
                    lines.append(
                        f"{comparison.design.name} / {cell.scenario_name}: {finding}"
                    )
        if not lines:
            return "No findings."
        return "\n".join(lines)

    def _actuator_findings(self, report) -> list[str]:
        """The readable findings of an actuator report.

        Parameters
        ----------
        report : ActuatorEvalReport
            The report.

        Returns
        -------
        list[str]
            The messages of the findings.
        """
        return [f"actuator: {finding.message}" for finding in report.findings]

    def _clearance_findings(self, report) -> list[str]:
        """The readable findings of a clearance report.

        Parameters
        ----------
        report : ClearanceReport
            The report.

        Returns
        -------
        list[str]
            The messages of the findings.
        """
        return [f"clearance: {finding.message}" for finding in report.findings]

    def _show_findings(self, findings: list[str]) -> None:
        """Show a list of findings.

        Parameters
        ----------
        findings : list[str]
            The messages of the findings.
        """
        if findings:
            self.findings_label.setText("\n".join(findings))
        else:
            self.findings_label.setText("No findings.")

    def _show_gait(self, cycle) -> None:
        """Draw the cycle of the gait action.

        Parameters
        ----------
        cycle : WalkingCycle
            The cycle.
        """
        figure = self.gait_figure
        figure.clear()
        axes = figure.add_subplot(111)
        axes.set_aspect("equal", adjustable="datalim")
        axes.set_xlabel("x [mm]")
        axes.set_ylabel("y [mm]")
        axes.set_title("Walking cycle")
        points = np.asarray(cycle.p_mm, dtype=np.float64).reshape(-1, 2)
        axes.plot(points[:, 0], points[:, 1], color="tab:blue", linewidth=1.4)
        if cycle.mount is not None:
            placed = local_to_world(points, cycle.mount)
            axes.plot(
                placed[:, 0], placed[:, 1], color="tab:orange", linewidth=1.0,
                linestyle="--",
            )
        self.gait_canvas.draw_idle()

    def _show_clearance(self, report, cycle) -> None:
        """Draw the clearance witnesses of the clearance action.

        The witnesses of a report live in the chassis frame. When the cycle
        carries a mount they are moved into the box frame with the public
        transform of the packaging module, exactly like the mechanism
        itself.

        Parameters
        ----------
        report : ClearanceReport
            The clearance report.
        cycle : WalkingCycle
            The cycle the report was measured on.
        """
        figure = self.clearance_figure
        figure.clear()
        axes = figure.add_subplot(111)
        axes.set_aspect("equal", adjustable="datalim")
        axes.set_xlabel("x [mm]")
        axes.set_ylabel("y [mm]")
        axes.set_title("Clearance witnesses")
        points = np.asarray(cycle.p_mm, dtype=np.float64).reshape(-1, 2)
        axes.plot(points[:, 0], points[:, 1], color="0.75", linewidth=1.0)
        self.witness_artists = draw_clearance_witnesses(
            axes, report, mount=cycle.mount
        )
        self.clearance_canvas.draw_idle()

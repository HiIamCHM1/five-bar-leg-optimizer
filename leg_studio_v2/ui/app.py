"""Progressive three-level PySide6 desktop application."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from threading import Event
import time

import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QApplication,
    QAbstractButton,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTabWidget,
    QToolBar,
    QToolBox,
    QVBoxLayout,
    QWidget,
)

from leg_studio_v2.comparison import build_snapshot_from_window, capture_current_design_for_comparison
from leg_studio_v2.comparison_tab import DesignComparisonTab
from leg_studio_v2.core.evaluator import check_fabrication_tolerance, evaluate_paths, verify_paths
from leg_studio_v2.core.io_project import (
    FASTENER_DIAMETER_MM,
    FASTENER_SIZES,
    LoadSpec,
    ManufacturingSpec,
    MotorSelection,
    ProjectState,
    load_project,
    result_to_dict,
    save_project,
)
from leg_studio_v2.core.optimizer import (
    GOAL_LABELS,
    OptimizationCancelled,
    OptimizationTimeout,
    optimize_three_goals,
)
from leg_studio_v2.core.packaging import BoundingBox, MotorMount, snap_box_to_ground
from leg_studio_v2.core.paths import export_path_csv, get_preset, import_path_csv, snap_path_to_ground
from leg_studio_v2.core.types import (
    GOALS,
    EvalConfig,
    MultiPathReport,
    TaskPath,
    compute_adaptive_link_bounds,
)
from leg_studio_v2.engineering.libraries import load_hardware_library, load_material_library, load_motor_catalog
from leg_studio_v2.engineering.motor_control import export_motor_control, generate_multi_speed
from leg_studio_v2.cad_export import (
    CADExportResult,
    CAD_FORMAT_STEP,
    CAD_FORMAT_STL_MERGED,
    CAD_FORMAT_STL_ZIP,
    CAD_SCOPE_FULL_ASSEMBLY,
    CadQueryUnavailableError,
    export_cad,
)
from leg_studio_v2.engineering.assembly import (
    build_assembly_geometry,
    dimensions_from_context,
    export_assembly_preview,
)
from leg_studio_v2.engineering.stl_export import export_link_stls
from leg_studio_v2.engineering.structural import analyze_structure
from leg_studio_v2.solidworks_sketch import (
    DEFAULT_SIMPLIFY_TOLERANCE_MM,
    SKETCH_SCOPE_CHECKED,
    SKETCH_SCOPE_SELECTED,
    export_path_dxf,
    simplify_polyline_xy,
)

from .canvas import LegCanvas
from .panels import (
    CADExportDialog,
    ExportPanel,
    MarginsPanel,
    MeasurementsPanel,
    SolidWorksSketchExportDialog,
    ViolationsPanel,
)
from .theme import (
    apply_theme,
    configure_combo_box,
    configure_tab_widget,
    current_theme,
    ensure_theme,
    file_dialog_options,
    retheme_widget_tree,
    save_theme,
    set_status,
    StudioNavigationToolbar,
    theme_navigation_toolbar,
)


class ElidingToolBox(QToolBox):
    """QToolBox with font-metric-aware headers and lossless elision."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._full_titles: list[str] = []
        self._syncing_titles = False

    def addItem(self, page: QWidget, title: str) -> int:
        index = super().addItem(page, title)
        self._full_titles.insert(index, title)
        self.setItemToolTip(index, title)
        return index

    def fullItemText(self, index: int) -> str:
        """Return the untruncated title even when the visible header is elided."""
        return self._full_titles[index]

    def refresh_headers(self) -> None:
        if self._syncing_titles:
            return
        buttons = [
            button for button in self.findChildren(QAbstractButton)
            if button.parent() is self and button.metaObject().className() == "QToolBoxButton"
        ]
        if len(buttons) != len(self._full_titles):
            return
        self._syncing_titles = True
        try:
            for index, (title, button) in enumerate(zip(self._full_titles, buttons)):
                # QToolBox's private layout ignores QSS min-height on some
                # Qt/macOS versions. Mirror the font-derived minimum on the
                # button; this is not a fixed pixel height and scales with DPI.
                button.setMinimumHeight(button.fontMetrics().height() + 16)
                # QSS contributes 7 px per side; retain a small allowance for
                # Fusion's native focus/arrow chrome. Never truncate silently.
                available = max(0, button.width() - 24)
                visible = button.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, available)
                if self.itemText(index) != visible:
                    self.setItemText(index, visible)
                self.setItemToolTip(index, title)
                button.setToolTip(title)
        finally:
            self._syncing_titles = False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.refresh_headers()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_headers()


@dataclass(frozen=True, slots=True)
class EngineeringComputation:
    """Numerical outputs computed without accessing any Qt widget."""

    goal: str
    params: object
    path: TaskPath
    structural_report: object
    motor_profiles: list
    structural_error: str | None = None


@dataclass(frozen=True, slots=True)
class OptimizationRunResult:
    results: dict
    engineering: EngineeringComputation | None = None


def _active_result_goal(results: dict) -> str:
    feasible = [
        goal
        for goal in GOALS
        if goal in results and results[goal].verified_report.feasible
    ]
    if "balanced" in feasible:
        return "balanced"
    if feasible:
        return feasible[0]
    return "balanced" if "balanced" in results else next(iter(results))


def _postprocess_optimization(
    results: dict,
    check_control,
    *,
    project: ProjectState,
    engineering_paths: tuple[TaskPath, ...],
    preview_path: TaskPath,
    material_library: dict,
    hardware_library: dict,
) -> OptimizationRunResult:
    """Compute the initially displayed engineering outputs in the worker."""
    goal = _active_result_goal(results)
    result = results[goal]
    if not result.success:
        return OptimizationRunResult(results)
    check_control()
    structural_error: str | None = None
    try:
        structural = analyze_structure(
            result.params,
            engineering_paths,
            project.eval_config,
            project.manufacturing.material,
            material_library["materials"][project.manufacturing.material],
            project.load,
            project.manufacturing,
            hardware_library,
        )
    except ValueError as error:
        structural = None
        structural_error = str(error)
    check_control()
    motor = project.motor if project.motor.motor_id else None
    profiles = generate_multi_speed(
        result.params,
        preview_path,
        project.eval_config,
        speed_scales=(0.25, 0.5, 1.0, 1.5, 2.0),
        foot_load_n=project.load.design_load_n,
        motor=motor,
    )
    check_control()
    return OptimizationRunResult(
        results,
        EngineeringComputation(
            goal, result.params, preview_path, structural, profiles, structural_error
        ),
    )


OPTIMIZATION_TIME_LIMIT_S = 120.0


class OptimizeWorker(QObject):
    """Own no widgets; run the captured three-goal search off the GUI thread."""

    progress = Signal(str)
    finished = Signal(object)
    cancelled = Signal(str)
    timed_out = Signal(str)
    failed = Signal(str)

    def __init__(self, paths, config, initial, **kwargs) -> None:
        super().__init__()
        self.paths = tuple(paths)
        self.config = config
        self.initial = initial
        self.kwargs = dict(kwargs)
        self.cancel_event = self.kwargs.pop("cancel_event", Event())
        self.time_limit_s = self.kwargs.pop("time_limit_s", OPTIMIZATION_TIME_LIMIT_S)
        self.postprocess = self.kwargs.pop("postprocess", None)

    @Slot()
    def run(self) -> None:
        started = time.perf_counter()
        deadline = (
            None
            if self.time_limit_s is None
            else started + float(self.time_limit_s)
        )

        def check_control() -> None:
            if self.cancel_event.is_set():
                raise OptimizationCancelled("Optimization cancelled during post-processing.")
            if deadline is not None and time.perf_counter() >= deadline:
                raise OptimizationTimeout("Optimization time limit exceeded during post-processing.")

        try:
            results = optimize_three_goals(
                self.paths,
                self.config,
                self.initial,
                progress_callback=self.progress.emit,
                cancel_event=self.cancel_event,
                time_limit_s=self.time_limit_s,
                **self.kwargs,
            )
            check_control()
            if self.postprocess is not None:
                self.progress.emit("Computing engineering outputs...")
                payload = self.postprocess(results, check_control)
            else:
                payload = results
        except OptimizationCancelled as error:
            self.cancelled.emit(str(error))
        except OptimizationTimeout as error:
            self.timed_out.emit(str(error))
        except Exception as error:  # The GUI must survive worker failures.
            self.failed.emit(f"{type(error).__name__}: {error}")
        else:
            self.finished.emit(payload)


class LegStudioWindow(QMainWindow):
    """Main window with cumulative inputs and five analysis workspaces."""

    def __init__(self, *, demo_mode: bool = False) -> None:
        # This also covers direct construction in tests/embedders: the C++
        # QMainWindow is not created until super().__init__().
        ensure_theme()
        super().__init__()
        self.setWindowTitle("Five-Bar Leg Studio V2.0")
        self.resize(1440, 900)
        self.demo_mode = bool(demo_mode)
        self._active_demo_preset: DemoPreset | None = None
        self._active_demo_project: ProjectState | None = None
        self._optimization_thread: QThread | None = None
        self._optimization_worker: OptimizeWorker | None = None
        self._optimization_checked_paths: tuple[TaskPath, ...] = ()
        self._optimization_checked_indices: tuple[int, ...] = ()
        self._optimization_started = 0.0
        self._optimization_engineering: EngineeringComputation | None = None
        self.paths: list[TaskPath] = []
        self._listed_paths: list[TaskPath] = []
        self._optimization_path_indices: set[int] = set()
        self.optimized_path_indices: set[int] = set()
        self.walk_path_index = 0
        self._walk_report_cache: dict[tuple[str, int], MultiPathReport] = {}
        self.active_display_report = None
        self.active_display_params = None
        self._syncing_goals = False
        self.animation_speed = 1.0
        self._animation_phase = 0.0
        self.results = {}
        self.default_report = None
        self.default_tolerance = None
        self.loaded_optimization_results = {}
        self.eval_config = EvalConfig()
        self._custom_link_bounds = False
        self._loading_project = False
        self.structural_report = None
        self._last_structural_error: str | None = None
        self.motor_profiles = []
        self._pending_tolerance_refresh = False
        self._level3_refresh_timer = QTimer(self)
        self._level3_refresh_timer.setSingleShot(True)
        self._level3_refresh_timer.setInterval(60)
        self._level3_refresh_timer.timeout.connect(self._apply_level3_refresh)
        self.motors = load_motor_catalog()
        self.material_library = load_material_library()
        self.hardware_library = load_hardware_library()
        self.placing_motor: str | None = None
        self._build_sidebar()
        self._refresh_link_spinbox_limits()
        self._refresh_adaptive_bounds()
        self._build_workspace()
        self._build_theme_menu()
        if self.demo_mode:
            self._build_demo_ui()
        splitter = QSplitter()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.sidebar)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Size from the longest accordion title rather than Windows-specific
        # font metrics. The splitter may still widen it; it can never truncate
        # a Level heading at the default font.
        title_width = max(
            self.fontMetrics().horizontalAdvance(self.levels.fullItemText(index).replace("\n", " "))
            for index in range(self.levels.count())
        )
        # QToolBox reserves native arrow/padding space beyond its QSS padding.
        chrome = 6 * self.fontMetrics().height() + 2 * scroll.frameWidth()
        scroll.setMinimumWidth(title_width + chrome)
        for page_scroll in self.levels.findChildren(QScrollArea):
            page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            page_scroll.setWidgetResizable(True)
        splitter.addWidget(scroll)
        self.sidebar_scroll = scroll
        self.main_splitter = splitter
        self._sidebar_prev_visible = True
        self._sidebar_prev_sizes: list[int] | None = None
        self._on_comparison_tab = False
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self.tabs.currentChanged.connect(self._on_main_tab_changed)
        for combo in self.findChildren(QComboBox):
            configure_combo_box(combo)
        self.animation_timer = QTimer(self)
        self.animation_timer.setInterval(50)
        self.animation_timer.timeout.connect(self._advance_animation)
        self.design_canvas.paths_changed.connect(self._drawing_finished)
        self.design_canvas.motors_changed.connect(self._motor_canvas_finished)
        self.design_canvas.pose_changed.connect(self._pose_from_canvas)
        self.design_canvas.path_preview_changed.connect(self._path_preview_changed)
        self.design_canvas.path_move_finished.connect(self._path_move_finished)
        self.design_canvas.clear_path_requested.connect(self._clear_canvas_path)
        self.design_canvas.motor_dragged.connect(self._motor_dragged)
        self.design_canvas.motor_pair_placed.connect(self._motor_pair_placed)
        self.design_canvas.status_message.connect(self.statusBar().showMessage)
        self.refresh_design()

    def _build_theme_menu(self) -> None:
        self.view_menu = self.menuBar().addMenu("&View")
        self.theme_menu = self.view_menu.addMenu("&Theme")
        self.theme_action_group = QActionGroup(self)
        self.theme_action_group.setExclusive(True)
        self.theme_actions = {}
        for theme in ("light", "dark"):
            action = QAction(theme.title(), self, checkable=True)
            action.setData(theme)
            action.setChecked(current_theme() == theme)
            action.triggered.connect(lambda _checked=False, selected=theme: self.set_theme(selected))
            self.theme_action_group.addAction(action)
            self.theme_menu.addAction(action)
            self.theme_actions[theme] = action

    def set_theme(self, theme: str) -> None:
        """Apply, persist, and redraw a theme without touching project state."""
        previous = current_theme()
        if previous == theme:
            self.theme_actions[theme].setChecked(True)
            return
        app = QApplication.instance()
        if app is None:
            return
        apply_theme(app, theme)
        save_theme(theme)
        self.theme_actions[theme].setChecked(True)
        retheme_widget_tree(self, previous)
        self.export_panel.assembly_view.retheme()
        if hasattr(self, "comparison_tab"):
            self.comparison_tab.retheme()
        self.levels.refresh_headers()

    def _build_sidebar(self) -> None:
        self.sidebar = QWidget()
        layout = QVBoxLayout(self.sidebar)
        self.levels = ElidingToolBox()
        self.levels.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.levels)
        self._build_level1()
        self._build_level2()
        self._build_level3()
        self._build_summary_output()
        layout.addWidget(self.summary_output_group)
        self.optimization_status_label = QLabel("Optimization status: Ready")
        self.optimization_status_label.setWordWrap(True)
        self.optimization_status_label.setProperty("banner", True)
        self.optimization_status_label.setProperty("strong", True)
        set_status(self.optimization_status_label, "info")
        self.run_button = QPushButton("Run 3-Goal Optimize")
        self.cancel_button = QPushButton("Cancel Optimization")
        self.cancel_button.setEnabled(False)
        self.save_button = QPushButton("Save Project (.json)")
        self.load_button = QPushButton("Load Project (.json)")
        self.run_button.clicked.connect(self.run_optimization)
        self.cancel_button.clicked.connect(self.cancel_optimization)
        self.save_button.clicked.connect(self.save_project_dialog)
        self.load_button.clicked.connect(self.load_project_dialog)
        layout.addWidget(self.optimization_status_label)
        layout.addWidget(self.run_button)
        layout.addWidget(self.cancel_button)
        layout.addWidget(self.save_button)
        layout.addWidget(self.load_button)
        for editor_type in (QLineEdit, QDoubleSpinBox):
            for editor in self.sidebar.findChildren(editor_type):
                editor.setMinimumWidth(0)
        for form in self.sidebar.findChildren(QFormLayout):
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

    def _build_summary_output(self) -> None:
        self.summary_output_group = QGroupBox("Summary Output")
        layout = QVBoxLayout(self.summary_output_group)
        self.summary_link_lengths_label = QLabel("Link lengths: —")
        self.summary_feasibility_label = QLabel("Feasibility verdict: NOT ANALYZED")
        self.summary_margins_label = QLabel("Singularity margins: mu1 = —, mu2 = —")
        self.summary_angles_label = QLabel("Hip angles: q1 = —, q2 = —")
        self.summary_links_label = self.summary_link_lengths_label
        for label in (
            self.summary_link_lengths_label,
            self.summary_feasibility_label,
            self.summary_margins_label,
            self.summary_angles_label,
        ):
            label.setWordWrap(True)
            label.setProperty("strong", True)
            layout.addWidget(label)
        set_status(self.summary_feasibility_label, "muted")

    def _build_level1(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.path_list = QListWidget()
        self.path_selection_hint = QLabel("Check 1–3 paths for simultaneous optimization.")
        self.path_selection_hint.setWordWrap(True)
        self._refresh_path_list()
        self.path_list.currentRowChanged.connect(self._selected_path_changed)
        self.path_list.itemChanged.connect(self._path_check_changed)
        layout.addWidget(QLabel("Target paths — optimization selection (max 3)"))
        layout.addWidget(self.path_list)
        layout.addWidget(self.path_selection_hint)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(("Flat Walk", "Stair Up"))
        add_path = QPushButton("Add Preset Path")
        remove_path = QPushButton("Remove Selected Path")
        add_path.clicked.connect(self.add_preset_path)
        remove_path.clicked.connect(self.remove_selected_path)
        layout.addWidget(self.preset_combo)
        layout.addWidget(add_path)
        layout.addWidget(remove_path)
        self.canvas_group = QGroupBox("Canvas editor")
        canvas_layout = QVBoxLayout(self.canvas_group)
        self.canvas_mode_combo = QComboBox()
        for label, mode in (
            ("View / Pan-Zoom", "view"),
            ("Draw: Freehand Drag", "freehand"),
            ("Draw: Click Waypoints", "waypoints"),
            ("Move Path (Drag Curve)", "move"),
            ("Click 2 Points (Place A -> B)", "motor_pair"),
            ("Move Motors (Drag A / B)", "motors"),
        ):
            self.canvas_mode_combo.addItem(label, mode)
        self.canvas_mode_combo.currentIndexChanged.connect(self._canvas_editor_changed)
        canvas_layout.addWidget(self.canvas_mode_combo)
        undo_row = QHBoxLayout()
        self.undo_point_button = QPushButton("Undo Point")
        self.clear_path_button = QPushButton("Clear Path")
        self.undo_point_button.clicked.connect(self._undo_canvas_point)
        self.clear_path_button.clicked.connect(self._clear_canvas_path)
        undo_row.addWidget(self.undo_point_button)
        undo_row.addWidget(self.clear_path_button)
        canvas_layout.addLayout(undo_row)
        self.smoothing_slider = QSlider(Qt.Horizontal)
        self.smoothing_slider.setRange(0, 6)
        self.smoothing_slider.setValue(2)
        self.smoothing_slider.valueChanged.connect(self._smoothing_changed)
        canvas_layout.addWidget(QLabel("Chaikin smoothing"))
        canvas_layout.addWidget(self.smoothing_slider)
        self.path_info_label = QLabel("Freehand: release to close. Waypoints: double-click to finish.")
        self.path_info_label.setWordWrap(True)
        canvas_layout.addWidget(self.path_info_label)
        layout.addWidget(self.canvas_group)
        import_button = QPushButton("Import Path CSV")
        export_button = QPushButton("Export Selected Path CSV")
        self.export_solidworks_sketch_button = QPushButton(
            "Export SolidWorks Sketch (.dxf)"
        )
        self.export_solidworks_sketch_button.setToolTip(
            "Export the selected or checked target foot path as a lightweight AutoCAD R12 DXF 2D sketch (mm)."
        )
        import_button.clicked.connect(self.import_path_dialog)
        export_button.clicked.connect(self.export_path_dialog)
        self.export_solidworks_sketch_button.clicked.connect(self.export_solidworks_sketch_dialog)
        layout.addWidget(import_button)
        layout.addWidget(export_button)
        layout.addWidget(self.export_solidworks_sketch_button)

        box_group = QGroupBox("Boundary box, bottom margin = 0 mm (ground)")
        box_form = QFormLayout(box_group)
        self.box_width = _double(240.0, 20.0, 5000.0, " mm")
        self.box_height = _double(240.0, 20.0, 5000.0, " mm")
        self.wall_margin = _double(10.0, 0.0, 500.0, " mm")
        box_form.addRow("Width W", self.box_width)
        box_form.addRow("Height H", self.box_height)
        box_form.addRow("Left/top/right margin", self.wall_margin)
        layout.addWidget(box_group)
        self.warning_banner = QLabel()
        self.warning_banner.setWordWrap(True)
        set_status(self.warning_banner, "warning")
        layout.addWidget(self.warning_banner)

        motor_group = QGroupBox("Fixed motor coordinates")
        motor_form = QFormLayout(motor_group)
        self.motor_a_x = _double(80.0, -5000.0, 5000.0)
        self.motor_a_y = _double(180.0, -5000.0, 5000.0)
        self.motor_b_x = _double(200.0, -5000.0, 5000.0)
        self.motor_b_y = _double(180.0, -5000.0, 5000.0)
        motor_form.addRow("Motor A x", self.motor_a_x)
        motor_form.addRow("Motor A y", self.motor_a_y)
        motor_form.addRow("Motor B x", self.motor_b_x)
        motor_form.addRow("Motor B y", self.motor_b_y)
        motor_hint = QLabel("Use Canvas editor to place A → B or drag either motor.")
        motor_hint.setWordWrap(True)
        motor_form.addRow(motor_hint)
        layout.addWidget(motor_group)
        layout.addStretch(1)
        self.levels.addItem(page, "Level 1: Basic (required)")
        for widget in (self.box_width, self.box_height):
            widget.valueChanged.connect(self._box_resized)
        for widget in (
            self.wall_margin,
            self.motor_a_x,
            self.motor_a_y,
            self.motor_b_x,
            self.motor_b_y,
        ):
            widget.valueChanged.connect(self._project_inputs_changed)

    def _build_level2(self) -> None:
        page = QWidget()
        form = QFormLayout(page)
        self.a_spin = _double(70.0, 5.0, 5000.0, " mm")
        self.b_spin = _double(160.0, 5.0, 5000.0, " mm")
        self.lock_a = QCheckBox("Lock a")
        self.lock_b = QCheckBox("Lock b")
        form.addRow("Link a", self.a_spin)
        form.addRow("Link b", self.b_spin)
        form.addRow(self.lock_a, self.lock_b)
        self.motor_combo = QComboBox()
        self.motor_combo.addItem("No motor selected")
        self.motor_combo.addItems(motor.name for motor in self.motors)
        self.motor_combo.addItem("User-Defined Motor")
        self.motor_combo.currentTextChanged.connect(self._motor_selected)
        form.addRow("Motor", self.motor_combo)
        self.kv_label = QLabel("kV: N/A")
        self.size_label = QLabel("Physical size: N/A")
        form.addRow(self.kv_label)
        form.addRow(self.size_label)
        self.custom_motor_name = QLineEdit("User Motor")
        self.custom_motor_kv = _double(100.0, 0.0, 10000.0)
        self.custom_motor_size = QLineEdit("42 x 42 x 60 mm")
        self.custom_motor_name.textChanged.connect(self._motor_selected)
        self.custom_motor_kv.valueChanged.connect(self._motor_selected)
        self.custom_motor_size.textChanged.connect(self._motor_selected)
        form.addRow("Custom name", self.custom_motor_name)
        form.addRow("Custom kV", self.custom_motor_kv)
        form.addRow("Custom dimensions", self.custom_motor_size)
        self.a_spin.valueChanged.connect(self._project_inputs_changed)
        self.b_spin.valueChanged.connect(self._project_inputs_changed)
        self._motor_selected()
        self.levels.addItem(page, "Level 2: Hardware selection (defaults provided)")

    def _build_level3(self) -> None:
        page = QWidget()
        form = QFormLayout(page)
        self.load_mode = QComboBox()
        self.load_mode.addItems(("Single Value (N)", "Load Range [Min, Max] (N)"))
        self.load_single = _double(40.0, 0.0, 10000.0, " N")
        self.load_min = _double(20.0, 0.0, 10000.0, " N")
        self.load_max = _double(60.0, 0.0, 10000.0, " N")
        form.addRow("Required load input", self.load_mode)
        form.addRow("Single load", self.load_single)
        form.addRow("Range minimum", self.load_min)
        form.addRow("Range maximum", self.load_max)
        self.auto_thickness = QCheckBox(
            "Auto-size link cross-section (width, thickness && screw)"
        )
        self.auto_thickness.setChecked(True)
        self.auto_thickness.setToolTip(
            "Automatically size link width w, Z-thickness t, and metric fastener size for target safety factor."
        )
        self.link_width = _double(20.0, 5.0, 120.0, " mm")
        self.link_width.setSingleStep(0.5)
        self.link_width.setToolTip(
            "Length = along link (a, b) | Width w = in-plane bar width | Thickness t = out-of-plane Z height"
        )
        self.thickness = _double(4.0, 0.5, 200.0, " mm")
        self.thickness.setSingleStep(0.5)
        self.thickness.setToolTip(
            "Length = along link (a, b) | Width w = in-plane bar width | Thickness t = out-of-plane Z height"
        )
        self.section_caption = QLabel(
            "Length = along link (a, b) | Width w = in-plane bar width | Thickness t = out-of-plane Z height"
        )
        self.section_caption.setWordWrap(True)
        set_status(self.section_caption, "muted")
        self.fastener_combo = QComboBox()
        self.fastener_combo.addItems(FASTENER_SIZES)
        self.fastener_combo.setCurrentText("Auto")
        self.fastener_combo.setToolTip(
            "Standard metric joint pin/screw & matching miniature bearing (M2–M8). "
            "'Auto' chooses the smallest size passing pin shear and fitting the link boss."
        )
        form.addRow(self.auto_thickness)
        form.addRow("Link width w (in-plane, mm)", self.link_width)
        form.addRow("Link thickness / height t (Z-stack, mm)", self.thickness)
        form.addRow(self.section_caption)
        form.addRow("Joint fastener size", self.fastener_combo)
        self.pocket_cutout = QCheckBox("Lightweight pocket cutout (reduce print mass)")
        self.pocket_cutout.setChecked(False)
        self.pocket_cutout.setToolTip(
            "Remove unneeded central material with a closed-form obround slot while preserving outer "
            "rib walls, circular end bosses, and target safety factor."
        )
        form.addRow(self.pocket_cutout)
        self.material_combo = QComboBox()
        self.material_combo.addItems(self.material_library["materials"])
        self.material_combo.setCurrentText("PLA")
        form.addRow("Material", self.material_combo)
        self.material_readout = QLabel()
        self.material_readout.setWordWrap(True)
        set_status(self.material_readout, "muted")
        form.addRow(self.material_readout)
        self.fabrication_tolerance = _double(0.5, 0.0, 20.0, " mm")
        self.fabrication_tolerance.setToolTip(
            "Checks 4 worst-case (a±δ, b±δ) manufacturing corners to verify the leg stays feasible "
            "after 3D-printing or machining errors."
        )
        form.addRow("Fabrication tolerance ±", self.fabrication_tolerance)
        self._sync_level3_control_states()
        self._update_material_readout()
        self.load_mode.currentIndexChanged.connect(self._on_load_mode_changed)
        self.load_single.valueChanged.connect(self._schedule_level3_refresh)
        self.load_min.valueChanged.connect(self._on_load_min_changed)
        self.load_max.valueChanged.connect(self._on_load_max_changed)
        self.auto_thickness.toggled.connect(self._on_auto_thickness_toggled)
        self.link_width.valueChanged.connect(self._schedule_level3_refresh)
        self.thickness.valueChanged.connect(self._schedule_level3_refresh)
        self.fastener_combo.currentIndexChanged.connect(self._schedule_level3_refresh)
        self.pocket_cutout.toggled.connect(self._schedule_level3_refresh)
        self.material_combo.currentIndexChanged.connect(self._on_material_changed)
        self.fabrication_tolerance.valueChanged.connect(self._on_fabrication_tolerance_changed)
        self.levels.addItem(page, "Level 3: Manufacturability and load")

    def _build_workspace(self) -> None:
        self.tabs = QTabWidget()
        design_page = QWidget()
        design_layout = QVBoxLayout(design_page)
        controls = QHBoxLayout()
        self.mode_button = QPushButton("Switch to Animation View")
        self.mode_button.setCheckable(True)
        self.mode_button.toggled.connect(self._mode_toggled)
        self.show_default_design = QCheckBox("Show Default Design")
        self.show_default_design.setChecked(False)
        self.show_default_design.toggled.connect(self.refresh_design)
        self.show_legend = QCheckBox("Show Legend")
        self.show_legend.setChecked(True)
        self.show_legend.setToolTip("Show or hide the compact in-canvas legend")
        self.play_pause_button = QPushButton("Play")
        self.play_pause_button.setCheckable(True)
        self.play_pause_button.toggled.connect(self._playback_toggled)
        self.speed_combo = QComboBox()
        for label, speed in (("0.25x", 0.25), ("0.5x", 0.5), ("1.0x", 1.0), ("1.5x", 1.5), ("2.0x", 2.0)):
            self.speed_combo.addItem(label, speed)
        self.speed_combo.setCurrentText("1.0x")
        self.speed_combo.currentIndexChanged.connect(self._speed_changed)
        self.pose_slider = QSlider(Qt.Horizontal)
        self.pose_slider.valueChanged.connect(self.design_pose_changed)
        controls.addWidget(self.mode_button)
        controls.addWidget(self.show_default_design)
        controls.addWidget(self.show_legend)
        controls.addWidget(self.play_pause_button)
        controls.addWidget(QLabel("Speed"))
        controls.addWidget(self.speed_combo)
        controls.addWidget(QLabel("Pose"))
        controls.addWidget(self.pose_slider, 1)
        design_layout.addLayout(controls)
        self.design_canvas = LegCanvas()
        self.show_legend.toggled.connect(self.design_canvas.set_legend_visible)
        self.design_toolbar = StudioNavigationToolbar(self.design_canvas, design_page)
        self.design_canvas.set_toolbar(self.design_toolbar)
        theme_navigation_toolbar(self.design_toolbar)
        design_layout.addWidget(self.design_toolbar)
        body = QHBoxLayout()
        body.addWidget(self.design_canvas, 1)
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(self._build_goal_comparison_panel())
        self.walk_path_group = QGroupBox("Walk / Preview Path")
        walk_layout = QVBoxLayout(self.walk_path_group)
        self.walk_path_selector = QComboBox()
        self.walk_path_selector.currentIndexChanged.connect(self._walk_path_changed)
        walk_layout.addWidget(self.walk_path_selector)
        right_layout.addWidget(self.walk_path_group)
        right_layout.addStretch(1)
        body.addWidget(right_panel, 0)
        design_layout.addLayout(body, 1)
        self.tabs.addTab(design_page, "Design && Motion")
        self.margins_panel = MarginsPanel()
        self.violations_panel = ViolationsPanel()
        self.violations_panel.jump_to_frame_requested.connect(self._jump_to_violation_frame)
        self.diagnostics_panel = self.margins_panel  # Prompt 5 compatibility alias.
        self.tabs.addTab(self.margins_panel, "Margins")
        self.tabs.addTab(self.violations_panel, "Violations")
        self.measurements_panel = MeasurementsPanel()
        self.tabs.addTab(self.measurements_panel, "Measurements && Multi-Speed")
        self.export_panel = ExportPanel()
        self.export_panel.motor_export_requested.connect(self.export_motor_dialog)
        self.export_panel.stl_export_requested.connect(self.export_stl_dialog)
        self.export_panel.sketch_export_requested.connect(self.export_solidworks_sketch_dialog)
        self.export_panel.project_export_requested.connect(self.save_project_dialog)
        self.tabs.addTab(self.export_panel, "Load Capacity, Assembly BOM && Exports")
        self.comparison_tab = DesignComparisonTab(
            lambda: capture_current_design_for_comparison(self),
            toggle_sidebar_callback=self.set_main_sidebar_visible,
        )
        self.tabs.addTab(self.comparison_tab, "Design Comparison")
        configure_tab_widget(self.tabs)

    def _on_main_tab_changed(self, index: int) -> None:
        if not hasattr(self, "sidebar_scroll") or not hasattr(self, "comparison_tab"):
            return
        is_comp = self.tabs.widget(index) is self.comparison_tab
        if is_comp and not self._on_comparison_tab:
            self._sidebar_prev_visible = not self.sidebar_scroll.isHidden()
            sizes = self.main_splitter.sizes() if hasattr(self, "main_splitter") else []
            if sizes and any(s > 0 for s in sizes):
                self._sidebar_prev_sizes = list(sizes)
            self.sidebar_scroll.setVisible(False)
            self.comparison_tab.set_sidebar_toggle_state(False)
            self._on_comparison_tab = True
        elif not is_comp and self._on_comparison_tab:
            self.sidebar_scroll.setVisible(self._sidebar_prev_visible)
            if self._sidebar_prev_visible and self._sidebar_prev_sizes and hasattr(self, "main_splitter"):
                self.main_splitter.setSizes(self._sidebar_prev_sizes)
            self._on_comparison_tab = False

    def set_main_sidebar_visible(self, visible: bool) -> None:
        if not hasattr(self, "sidebar_scroll"):
            return
        self.sidebar_scroll.setVisible(bool(visible))
        if visible and self._sidebar_prev_sizes and hasattr(self, "main_splitter"):
            self.main_splitter.setSizes(self._sidebar_prev_sizes)
        if hasattr(self, "comparison_tab"):
            self.comparison_tab.set_sidebar_toggle_state(bool(visible))

    def _build_goal_comparison_panel(self) -> QGroupBox:
        group = QGroupBox("Compare Optimized Goals")
        longest_goal = max(GOAL_LABELS.values(), key=self.fontMetrics().horizontalAdvance)
        group.setMinimumWidth(
            self.fontMetrics().horizontalAdvance(longest_goal) + 3 * self.fontMetrics().height()
        )
        layout = QVBoxLayout(group)
        self.goal_checkboxes = {}
        for goal, label in GOAL_LABELS.items():
            checkbox = QCheckBox(f"{label}\n  not run yet")
            checkbox.setEnabled(False)
            checkbox.toggled.connect(self._goal_visibility_changed)
            self.goal_checkboxes[goal] = checkbox
            layout.addWidget(checkbox)
        layout.addWidget(QLabel("Active detail"))
        self.goal_selector = QComboBox()
        self.goal_selector.currentTextChanged.connect(self._goal_changed)
        layout.addWidget(self.goal_selector)
        layout.addStretch(1)
        self.goal_comparison_group = group
        return group

    def _refresh_path_list(self) -> None:
        """Rebuild checkable rows while preserving selection by path identity."""
        row = max(0, self.path_list.currentRow())
        checked: set[int] = set()
        used_old: set[int] = set()
        for new_index, path in enumerate(self.paths):
            old_index = next(
                (index for index, old in enumerate(self._listed_paths) if old is path and index not in used_old),
                None,
            )
            if old_index is None:
                if len(checked) < 3:
                    checked.add(new_index)
            else:
                used_old.add(old_index)
                if old_index in self._optimization_path_indices:
                    checked.add(new_index)
        self._optimization_path_indices = checked
        self.path_list.blockSignals(True)
        self.path_list.clear()
        for index, path in enumerate(self.paths):
            item = QListWidgetItem(path.name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            item.setCheckState(Qt.Checked if index in checked else Qt.Unchecked)
            self.path_list.addItem(item)
        if self.paths:
            self.path_list.setCurrentRow(min(row, len(self.paths) - 1))
        self.path_list.blockSignals(False)
        self._listed_paths = list(self.paths)
        if hasattr(self, "design_canvas"):
            self.design_canvas.set_selected_path(self.path_list.currentRow())
        if hasattr(self, "walk_path_selector"):
            self._refresh_walk_path_selector()

    def _path_check_changed(self, item: QListWidgetItem) -> None:
        row = self.path_list.row(item)
        if row < 0:
            return
        if item.checkState() == Qt.Checked and row not in self._optimization_path_indices:
            if len(self._optimization_path_indices) >= 3:
                self.path_list.blockSignals(True)
                item.setCheckState(Qt.Unchecked)
                self.path_list.blockSignals(False)
                message = "Up to 3 paths can be selected for simultaneous optimization."
                self.path_selection_hint.setText(message)
                set_status(self.path_selection_hint, "warning")
                self.statusBar().showMessage(message, 4000)
                return
            self._optimization_path_indices.add(row)
        elif item.checkState() == Qt.Unchecked:
            self._optimization_path_indices.discard(row)
        self.path_selection_hint.setText("Check 1–3 paths for simultaneous optimization.")
        set_status(self.path_selection_hint, None)
        self._invalidate_optimization_results()
        self.refresh_design()

    def checked_path_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._optimization_path_indices))

    def checked_paths(self) -> tuple[TaskPath, ...]:
        return tuple(self.paths[index] for index in self.checked_path_indices() if index < len(self.paths))

    def _refresh_walk_path_selector(self) -> None:
        previous_path = (
            self.paths[self.walk_path_index] if 0 <= self.walk_path_index < len(self.paths) else None
        )
        if previous_path is not None:
            new_index = next((i for i, path in enumerate(self.paths) if path is previous_path), self.walk_path_index)
        else:
            new_index = self.walk_path_index
        self.walk_path_index = int(np.clip(new_index, 0, max(0, len(self.paths) - 1)))
        self.walk_path_selector.blockSignals(True)
        self.walk_path_selector.clear()
        for path in self.paths:
            self.walk_path_selector.addItem(path.name)
        if self.paths:
            self.walk_path_selector.setCurrentIndex(self.walk_path_index)
        self.walk_path_selector.blockSignals(False)
        if hasattr(self, "design_canvas"):
            self.design_canvas.set_active_path(self.walk_path_index)

    def _walk_path_changed(self, index: int) -> None:
        if not 0 <= index < len(self.paths):
            return
        self.walk_path_index = index
        self.design_canvas.set_active_path(index)
        self.design_canvas.current_frame = 0
        self._animation_phase = 0.0
        self.refresh_design()
        if self.results and self._checked_goals():
            self._compute_engineering()

    def _selected_path_changed(self, row: int) -> None:
        self.design_canvas.set_selected_path(row)

    def add_preset_path(self) -> None:
        self._invalidate_optimization_results()
        self.paths.append(snap_path_to_ground(get_preset(self.preset_combo.currentText())))
        self._refresh_path_list()
        new_index = len(self.paths) - 1
        self.path_list.setCurrentRow(new_index)
        if self.walk_path_selector.currentIndex() == new_index:
            self._walk_path_changed(new_index)
        else:
            self.walk_path_selector.setCurrentIndex(new_index)

    def remove_selected_path(self) -> None:
        row = self.path_list.currentRow()
        if row >= 0:
            self._invalidate_optimization_results()
            del self.paths[row]
            self._refresh_path_list()
            self.refresh_design()

    def _canvas_editor_changed(self, *_args) -> None:
        if hasattr(self, "design_canvas"):
            self.placing_motor = None
            self.design_canvas.set_editor_mode(self.canvas_mode_combo.currentData())

    def design_draw_toggled(self, enabled: bool) -> None:
        self.canvas_mode_combo.setCurrentIndex(1 if enabled else 0)

    def _undo_canvas_point(self) -> None:
        self.design_canvas.undo_point()

    def _clear_canvas_path(self, index: int | None = None) -> None:
        if index is None or isinstance(index, bool):
            if self.design_canvas._stroke:
                self.design_canvas.clear_path()
                return
            index = self.path_list.currentRow()
        if 0 <= int(index) < len(self.paths):
            self._invalidate_optimization_results()
            del self.paths[int(index)]
            self._refresh_path_list()
            self.refresh_design()

    def _smoothing_changed(self, value: int) -> None:
        self.design_canvas.smoothing_iterations = value

    def _drawing_finished(self) -> None:
        points = self.design_canvas.consume_drawn_points()
        if points is not None:
            self._invalidate_optimization_results()
            self.paths.append(snap_path_to_ground(TaskPath(points, f"Custom Path {len(self.paths) + 1}")))
            self._refresh_path_list()
            self.path_list.setCurrentRow(len(self.paths) - 1)
            self.refresh_design()

    def _path_preview_changed(self, index: int, points: np.ndarray) -> None:
        if 0 <= index < len(self.paths):
            self._invalidate_optimization_results()
            self.paths[index] = TaskPath(points, self.paths[index].name)
            self.statusBar().showMessage("Moving path — motors unchanged; ground snap on release", 1500)

    def _path_move_finished(self, index: int, points: np.ndarray) -> None:
        if 0 <= index < len(self.paths):
            self.paths[index] = snap_path_to_ground(TaskPath(points, self.paths[index].name))
            self._refresh_path_list()
            self.refresh_design()
            self.statusBar().showMessage("Path grounded at y = 0 mm; motors unchanged", 3000)

    def _place_motor(self, which: str) -> None:
        self.placing_motor = which
        self.design_canvas.motor_placement = which
        self.canvas_mode_combo.setCurrentIndex(0)

    def _motor_dragged(self, which: str, point: np.ndarray) -> None:
        self._invalidate_optimization_results()
        widgets = (
            (self.motor_a_x, self.motor_a_y) if which == "A" else (self.motor_b_x, self.motor_b_y)
        )
        for widget, value in zip(widgets, point):
            widget.blockSignals(True)
            widget.setValue(float(value))
            widget.blockSignals(False)

    def _motor_pair_placed(self, first: np.ndarray, second: np.ndarray) -> None:
        self._invalidate_optimization_results()
        widgets = (self.motor_a_x, self.motor_a_y, self.motor_b_x, self.motor_b_y)
        for widget in widgets:
            widget.blockSignals(True)
        for widget, value in zip(widgets, (*first, *second)):
            widget.setValue(float(value))
        for widget in widgets:
            widget.blockSignals(False)
        self.refresh_design()
        self.statusBar().showMessage("Motors A and B placed", 3000)

    def _motor_canvas_finished(self) -> None:
        point = self.design_canvas.consume_motor_point()
        if point is not None and self.placing_motor is not None:
            x_widget = self.motor_a_x if self.placing_motor == "A" else self.motor_b_x
            y_widget = self.motor_a_y if self.placing_motor == "A" else self.motor_b_y
            x_widget.setValue(point[0])
            y_widget.setValue(point[1])
            self.placing_motor = None
        self.refresh_design()

    def _motor_selected(self) -> None:
        motor = self.selected_motor()
        self.kv_label.setText(f"kV: {motor.kv if motor.kv is not None else 'N/A'}")
        self.size_label.setText(f"Physical size: {motor.size_mm}")
        custom = self.motor_combo.currentText() == "User-Defined Motor"
        for widget in (self.custom_motor_name, self.custom_motor_kv, self.custom_motor_size):
            widget.setEnabled(custom)
        self._engineering_inputs_changed()

    def _sync_level3_control_states(self) -> None:
        """Enable only the active load inputs and manual cross-section spinboxes."""
        is_single = self.load_mode.currentIndex() == 0
        self.load_single.setEnabled(is_single)
        self.load_min.setEnabled(not is_single)
        self.load_max.setEnabled(not is_single)
        manual_section = not self.auto_thickness.isChecked()
        self.link_width.setEnabled(manual_section)
        self.thickness.setEnabled(manual_section)

    def _update_material_readout(self) -> None:
        """Show live material properties and estimated link mass under the Material dropdown."""
        if not hasattr(self, "material_readout"):
            return
        name = self.material_combo.currentText()
        mat = self.material_library["materials"].get(name)
        if not mat:
            self.material_readout.setText("")
            return
        yield_mpa = float(mat["tensile_yield_mpa"])
        e_gpa = float(mat["youngs_modulus_mpa"]) / 1000.0
        density_g_cm3 = float(mat["density_kg_m3"]) / 1000.0
        if self.structural_report is not None:
            mass_str = f"{self.structural_report.link_mass_g:.1f} g"
        else:
            mass_str = "—"
        self.material_readout.setText(
            f"Yield: {yield_mpa:.0f} MPa | E: {e_gpa:.2g} GPa | "
            f"Density: {density_g_cm3:.2f} g/cm³ | Est. link mass: {mass_str}"
        )

    def _on_material_changed(self, *_args) -> None:
        self._update_material_readout()
        self._schedule_level3_refresh()

    def _sync_auto_thickness_display(self) -> None:
        """Mirror the computed auto-sized cross-section into the disabled spinboxes without looping."""
        if self.structural_report is not None and self.auto_thickness.isChecked():
            self.thickness.blockSignals(True)
            self.thickness.setValue(float(self.structural_report.thickness_mm))
            self.thickness.blockSignals(False)
            self.link_width.blockSignals(True)
            self.link_width.setValue(float(self.structural_report.link_width_mm))
            self.link_width.blockSignals(False)
        self._update_material_readout()

    def _jump_to_violation_frame(self, goal: str, path_name: str, frame_index: int) -> None:
        """Switch to Design & Motion tab and move the pose slider to the worst offending frame."""
        if goal and self.goal_selector.findText(goal) >= 0:
            self.goal_selector.setCurrentText(goal)
        if path_name:
            idx = self.walk_path_selector.findText(path_name)
            if idx >= 0:
                self.walk_path_selector.setCurrentIndex(idx)
        self.tabs.setCurrentIndex(0)
        if self.pose_slider.maximum() >= 0:
            target = int(np.clip(frame_index, 0, self.pose_slider.maximum()))
            self.pose_slider.setValue(target)

    def _on_load_mode_changed(self, *_args) -> None:
        self._sync_level3_control_states()
        self._schedule_level3_refresh()

    def _on_load_min_changed(self, value: float) -> None:
        if not self._loading_project and value > self.load_max.value():
            self.load_max.blockSignals(True)
            self.load_max.setValue(float(value))
            self.load_max.blockSignals(False)
        self._schedule_level3_refresh()

    def _on_load_max_changed(self, value: float) -> None:
        if not self._loading_project and value < self.load_min.value():
            self.load_min.blockSignals(True)
            self.load_min.setValue(float(value))
            self.load_min.blockSignals(False)
        self._schedule_level3_refresh()

    def _on_auto_thickness_toggled(self, *_args) -> None:
        self._sync_level3_control_states()
        self._schedule_level3_refresh()

    def _on_fabrication_tolerance_changed(self, *_args) -> None:
        if self._loading_project:
            return
        self._pending_tolerance_refresh = True
        self._schedule_level3_refresh()

    def _schedule_level3_refresh(self, *_args) -> None:
        """Invalidate stale engineering caches immediately and debounce recomputation."""
        if self._loading_project or not hasattr(self, "export_panel"):
            return
        self._optimization_engineering = None
        self.structural_report = None
        self.motor_profiles = []
        self._level3_refresh_timer.start()

    def flush_pending_level3_refresh(self) -> None:
        """Run any queued debounced Level 3 refresh synchronously (for exports/snapshots)."""
        if hasattr(self, "_level3_refresh_timer") and self._level3_refresh_timer.isActive():
            self._level3_refresh_timer.stop()
            self._apply_level3_refresh()

    def _apply_level3_refresh(self) -> None:
        """Recompute live Level 3 structural, motor, BOM, 3D stack, and tolerance outputs."""
        if self._level3_refresh_timer.isActive():
            self._level3_refresh_timer.stop()
        tolerance_changed = self._pending_tolerance_refresh
        self._pending_tolerance_refresh = False
        self._optimization_engineering = None
        self.structural_report = None
        self.motor_profiles = []
        if not self.paths:
            self._refresh_export_simulator()
            return
        if tolerance_changed:
            project = self.current_project()
            engineering_paths = (
                tuple(
                    project.paths[index]
                    for index in sorted(self.optimized_path_indices)
                    if index < len(project.paths)
                )
                or project.paths
            )
            if self.results:
                updated_results = {}
                for goal, res in self.results.items():
                    tol = check_fabrication_tolerance(
                        res.params, engineering_paths, project.eval_config
                    )
                    updated_results[goal] = replace(res, tolerance=tol)
                self.results = updated_results
            self.refresh_design()
        self._compute_engineering()

    def _engineering_inputs_changed(self, *_args) -> None:
        """Refresh hardware-derived outputs without invalidating kinematic optimization."""
        if self._loading_project or not hasattr(self, "export_panel"):
            return
        self._optimization_engineering = None
        self.structural_report = None
        self.motor_profiles = []
        if (self.results and self._checked_goals()) or (
            self.show_default_design.isChecked()
            and self.active_display_params is not None
            and self.active_display_report is not None
            and self.active_display_report.strictly_feasible
        ):
            self._compute_engineering()
        else:
            self._refresh_export_simulator()

    def selected_motor(self) -> MotorSelection:
        text = self.motor_combo.currentText()
        if text == "User-Defined Motor":
            return MotorSelection(
                self.custom_motor_name.text(),
                "user_defined",
                self.custom_motor_kv.value(),
                None,
                self.custom_motor_size.text(),
                custom=True,
            )
        if text == "No motor selected":
            return MotorSelection()
        return next(motor for motor in self.motors if motor.name == text)

    def _link_spinbox_maximum(self) -> float:
        return max(5000.0, 2.5 * max(self.box_width.value(), self.box_height.value()))

    def _refresh_link_spinbox_limits(self, *, ensure_values: tuple[float, ...] = ()) -> None:
        if not hasattr(self, "a_spin") or not hasattr(self, "b_spin"):
            return
        upper = max((self._link_spinbox_maximum(), *ensure_values))
        for widget in (self.a_spin, self.b_spin):
            widget.blockSignals(True)
            widget.setRange(5.0, upper)
            widget.blockSignals(False)

    def _refresh_adaptive_bounds(self) -> None:
        if self._loading_project or self._custom_link_bounds:
            return
        if not hasattr(self, "box_width") or not hasattr(self, "motor_a_x"):
            return
        a_bounds, b_bounds = compute_adaptive_link_bounds(
            self.box_width.value(),
            self.box_height.value(),
            (self.motor_a_x.value(), self.motor_a_y.value()),
            (self.motor_b_x.value(), self.motor_b_y.value()),
            paths=self.paths or None,
        )
        self.eval_config = replace(self.eval_config, a_bounds=a_bounds, b_bounds=b_bounds)

    def _box_resized(self, *_args) -> None:
        if not self._loading_project:
            self._custom_link_bounds = False
        self._refresh_link_spinbox_limits()
        self._refresh_adaptive_bounds()
        self._project_inputs_changed()

    def _project_inputs_changed(self, *_args) -> None:
        if self._loading_project:
            return
        self._refresh_link_spinbox_limits()
        self._refresh_adaptive_bounds()
        self._invalidate_optimization_results()
        self.refresh_design()

    def _invalidate_optimization_results(self) -> None:
        if self.optimization_running:
            self.cancel_optimization()
        if hasattr(self, "_level3_refresh_timer") and self._level3_refresh_timer.isActive():
            self._level3_refresh_timer.stop()
        self._pending_tolerance_refresh = False
        self._walk_report_cache.clear()
        self._optimization_engineering = None
        self.active_display_report = None
        self.active_display_params = None
        if not self.results and not self.loaded_optimization_results and self.structural_report is None:
            return
        self.results = {}
        self.optimized_path_indices = set()
        self.loaded_optimization_results = {}
        self.structural_report = None
        self._set_structural_error(None)
        self.motor_profiles = []
        if hasattr(self, "export_panel"):
            self.export_panel.clear_structural()
        if hasattr(self, "goal_selector"):
            self.goal_selector.blockSignals(True)
            self.goal_selector.clear()
            self.goal_selector.blockSignals(False)
            self._update_goal_panel_stats()
            for checkbox in self.goal_checkboxes.values():
                checkbox.blockSignals(True)
                checkbox.setChecked(False)
                checkbox.blockSignals(False)
        if hasattr(self, "design_canvas"):
            self.design_canvas.set_goal_overlays({}, set())

    def current_project(self) -> ProjectState:
        mount = MotorMount(
            (self.motor_a_x.value(), self.motor_a_y.value()),
            (self.motor_b_x.value(), self.motor_b_y.value()),
        )
        box = BoundingBox(self.box_width.value(), self.box_height.value(), self.wall_margin_mm_value())
        snapped = snap_box_to_ground(box, self.paths, mount).box
        load_min = self.load_min.value()
        load_max = max(load_min, self.load_max.value())
        load = LoadSpec(
            "single" if self.load_mode.currentIndex() == 0 else "range",
            self.load_single.value(),
            load_min,
            load_max,
        )
        selected_fastener = self.fastener_combo.currentText()
        bore_mm = FASTENER_DIAMETER_MM.get(selected_fastener, 5.0)
        manufacturing = ManufacturingSpec(
            self.material_combo.currentText(),
            self.auto_thickness.isChecked(),
            None if self.auto_thickness.isChecked() else self.thickness.value(),
            link_width_mm=self.link_width.value(),
            bore_diameter_mm=bore_mm,
            auto_width=self.auto_thickness.isChecked(),
            fastener_size=selected_fastener,
            pocket_cutout=self.pocket_cutout.isChecked(),
        )
        results = (
            {goal: result_to_dict(result) for goal, result in self.results.items()}
            if self.results
            else dict(self.loaded_optimization_results)
        )
        optimized = self.results.get(self.goal_selector.currentText())
        use_exact_optimized = bool(
            optimized is not None
            and self._checked_goals()
            and not self.show_default_design.isChecked()
        )
        a_value = optimized.params.a if use_exact_optimized else self.a_spin.value()
        b_value = optimized.params.b if use_exact_optimized else self.b_spin.value()
        if not self._custom_link_bounds:
            a_bounds, b_bounds = compute_adaptive_link_bounds(
                snapped.width_mm,
                snapped.height_mm,
                mount.motor_a,
                mount.motor_b,
                paths=self.paths or None,
            )
        else:
            a_bounds = self.eval_config.a_bounds
            b_bounds = self.eval_config.b_bounds
        if self.lock_a.isChecked():
            a_bounds = (min(a_bounds[0], a_value), max(a_bounds[1], a_value))
        if self.lock_b.isChecked():
            b_bounds = (min(b_bounds[0], b_value), max(b_bounds[1], b_value))
        snapshot = build_snapshot_from_window(self, compute_missing=False)
        return ProjectState(
            tuple(self.paths),
            snapped,
            mount,
            a_value,
            b_value,
            self.lock_a.isChecked(),
            self.lock_b.isChecked(),
            self.selected_motor(),
            load,
            manufacturing,
            eval_config=replace(
                self.eval_config,
                a_bounds=a_bounds,
                b_bounds=b_bounds,
                fabrication_tolerance_mm=self.fabrication_tolerance.value(),
                packaging_box=snapped,
            ),
            optimization_results=results,
            comparison_snapshot=snapshot,
        )

    def wall_margin_mm_value(self) -> float:
        return min(self.wall_margin.value(), self.box_width.value() / 2.0 - 0.1, self.box_height.value() - 0.1)

    def refresh_design(self, *_args) -> None:
        if not hasattr(self, "design_canvas"):
            return
        try:
            self.active_display_report = None
            self.active_display_params = None
            self.default_report = None
            self.default_tolerance = None
            if not self.paths:
                mount = MotorMount(
                    (self.motor_a_x.value(), self.motor_a_y.value()),
                    (self.motor_b_x.value(), self.motor_b_y.value()),
                )
                box = BoundingBox(self.box_width.value(), self.box_height.value(), self.wall_margin_mm_value())
                snapped = snap_box_to_ground(box, (), mount)
                wall_status = "; ".join(warning.message for warning in snapped.warnings)
                ready = "Ready — draw or add a closed target path."
                self.design_canvas.set_design(
                    (), snapped.box, mount, None, None,
                    status_message="; ".join(part for part in (ready, wall_status) if part),
                )
                self.design_canvas.set_goal_overlays({}, set())
                self.warning_banner.setText(wall_status or "Add at least one closed path to evaluate a design.")
            else:
                project = self.current_project()
                snapped = snap_box_to_ground(project.box, project.paths, project.mount)
                wall_status = "; ".join(warning.message for warning in snapped.warnings)
                self.warning_banner.setText(wall_status)
                params = None
                report = None
                tolerance = None
                status = wall_status
                show_linkage = False
                verdict_feasible: bool | None = None
                checked_goals = self._checked_goals()
                active_goal = self.goal_selector.currentText()
                result = self.results.get(active_goal)
                if checked_goals and result is not None and not self.show_default_design.isChecked():
                    params = result.params
                    report = self._walk_report(active_goal)
                    tolerance = result.tolerance or check_fabrication_tolerance(
                        params, (self.paths[self.walk_path_index],), project.eval_config
                    )
                    show_linkage = len(checked_goals) == 1
                    verdict_feasible = self._combined_feasibility(report, result)
                    if not verdict_feasible:
                        failed_report = report if not report.strictly_feasible else result.verified_report
                        detail = _infeasible_banner(
                            failed_report,
                            project.eval_config,
                            candidate_label="best candidate",
                        )
                        status = "; ".join(part for part in (status, detail) if part)
                elif self.show_default_design.isChecked():
                    candidate = project.mechanism()
                    selected_path = self.paths[self.walk_path_index]
                    self.default_report = verify_paths(candidate, (selected_path,), project.eval_config)
                    params = candidate
                    report = self.default_report
                    verdict_feasible = self.default_report.strictly_feasible
                    show_linkage = True
                    if self.default_report.strictly_feasible:
                        self.default_tolerance = check_fabrication_tolerance(
                            candidate, (selected_path,), project.eval_config
                        )
                        tolerance = self.default_tolerance
                    else:
                        detail = _infeasible_banner(
                            self.default_report,
                            project.eval_config,
                            candidate_label="current candidate",
                            prefix="Default design cannot walk this path — ",
                        )
                        status = "; ".join(part for part in (status, detail) if part)
                self.active_display_params = params
                self.active_display_report = report
                self.warning_banner.setText(status)
                self.design_canvas.set_design(
                    project.paths,
                    snapped.box,
                    project.mount,
                    params,
                    report,
                    tolerance,
                    show_linkage=show_linkage,
                    status_message=status,
                    feasibility_verdict=verdict_feasible,
                )
                self.design_canvas.set_active_path(self.walk_path_index)
                self._update_overlays()
            self.pose_slider.blockSignals(True)
            self.pose_slider.setRange(0, max(0, self.design_canvas.frame_count - 1))
            self.pose_slider.setValue(self.design_canvas.current_frame)
            self.pose_slider.blockSignals(False)
            self._animation_phase = float(self.design_canvas.current_frame)
            self._update_summary_output()
            self._refresh_export_simulator()
        except ValueError as error:
            self.warning_banner.setText(str(error))
            self.statusBar().showMessage(str(error), 5000)

    def _refresh_export_simulator(self) -> None:
        """Publish the active Walk / Preview design without re-optimizing it."""
        if not hasattr(self, "export_panel"):
            return
        params = self.active_display_params
        report = self.active_display_report
        path = None
        path_report = None
        manufacturing = None
        profiles = []
        if params is not None and report is not None and self.paths:
            path = self.paths[self.walk_path_index]
            path_report = next(
                (item for item in report.reports if item.path_name == path.name),
                report.reports[0] if report.reports else None,
            )
            manufacturing = self.current_project().manufacturing
            if self.motor_profiles and all(item.path_name == path.name for item in self.motor_profiles):
                profiles = self.motor_profiles
        self.export_panel.simulator.set_data(
            params,
            path,
            path_report,
            profiles,
            manufacturing,
            self.structural_report,
            self.selected_motor(),
        )

    def _checked_goals(self) -> tuple[str, ...]:
        return tuple(goal for goal in GOALS if self.goal_checkboxes[goal].isChecked())

    def _walk_report(self, goal: str) -> MultiPathReport:
        """Evaluate a stored design on the preview path, never re-optimize it."""
        key = (goal, self.walk_path_index)
        if key not in self._walk_report_cache:
            result = self.results[goal]
            project = self.current_project()
            self._walk_report_cache[key] = verify_paths(
                result.params,
                (project.paths[self.walk_path_index],),
                project.eval_config,
                goal=goal,
            )
        return self._walk_report_cache[key]

    @staticmethod
    def _combined_feasibility(report: MultiPathReport, result) -> bool:
        """A red bar in any dense verification path forbids a green verdict."""
        return bool(report.strictly_feasible and result.verified_report.strictly_feasible)

    @property
    def optimization_running(self) -> bool:
        return self._optimization_thread is not None

    def run_optimization(self) -> None:
        if self.optimization_running:
            return
        selected_paths = tuple(path for path in self.checked_paths() if path is not None)
        if not selected_paths:
            error = "Select at least 1 path (up to 3) before running optimization."
            self.warning_banner.setText(error)
            self._set_optimization_status(f"Optimization not run: {error}")
            return

        project = self.current_project()
        self._optimization_checked_paths = selected_paths
        self._optimization_checked_indices = self.checked_path_indices()
        self._optimization_started = time.perf_counter()
        self._optimization_engineering = None
        worker = OptimizeWorker(
            selected_paths,
            project.eval_config,
            project.mechanism(),
            lock_a=project.lock_a,
            lock_b=project.lock_b,
            postprocess=partial(
                _postprocess_optimization,
                project=project,
                engineering_paths=selected_paths,
                preview_path=project.paths[self.walk_path_index],
                material_library=self.material_library,
                hardware_library=self.hardware_library,
            ),
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._set_optimization_status)
        worker.finished.connect(self._optimization_finished)
        worker.cancelled.connect(self._optimization_cancelled)
        worker.timed_out.connect(self._optimization_timed_out)
        worker.failed.connect(self._optimization_failed)
        worker.finished.connect(thread.quit)
        worker.cancelled.connect(thread.quit)
        worker.timed_out.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.cancelled.connect(worker.deleteLater)
        worker.timed_out.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(self._optimization_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._optimization_worker = worker
        self._optimization_thread = thread
        self.run_button.setEnabled(False)
        self.run_button.setText("Optimizing...")
        self.cancel_button.setEnabled(True)
        self._set_optimization_status("Starting optimization...")
        thread.start()

    def cancel_optimization(self) -> None:
        """Request cooperative cancellation without touching worker-owned Qt state."""
        if not self.optimization_running or self._optimization_worker is None:
            return
        if self._optimization_worker.cancel_event.is_set():
            return
        self._optimization_worker.cancel_event.set()
        self.cancel_button.setEnabled(False)
        self._set_optimization_status("Cancelling optimization...")

    @Slot(str)
    def _set_optimization_status(self, message: str) -> None:
        self.optimization_status_label.setText(message)
        self.statusBar().showMessage(message)

    def _reset_optimization_button(self) -> None:
        self.run_button.setEnabled(True)
        self.run_button.setText("Run 3-Goal Optimize")
        self.cancel_button.setEnabled(False)

    @Slot(object)
    def _optimization_finished(self, results: object) -> None:
        if isinstance(results, OptimizationRunResult):
            self._optimization_engineering = results.engineering
            result_map = results.results
        else:
            self._optimization_engineering = None
            result_map = results
        self.results = dict(result_map)
        self.optimized_path_indices = set(self._optimization_checked_indices)
        self._walk_report_cache.clear()
        self.loaded_optimization_results = {}
        checked = self._optimization_checked_paths
        current = self.paths[self.walk_path_index] if 0 <= self.walk_path_index < len(self.paths) else None
        if checked and not any(current is path for path in checked):
            first = next((index for index, path in enumerate(self.paths) if path is checked[0]), None)
            if first is not None:
                self.walk_path_selector.setCurrentIndex(first)
        elapsed = time.perf_counter() - self._optimization_started
        self._set_optimization_status(f"Done: 3 goals finished in {elapsed:.2f} s")
        self._reset_optimization_button()
        self.present_results()

    @Slot(str)
    def _optimization_cancelled(self, message: str) -> None:
        self._set_optimization_status(message)
        self.statusBar().showMessage("Cancellation complete; no new results were applied.", 5000)
        self._reset_optimization_button()

    @Slot(str)
    def _optimization_timed_out(self, message: str) -> None:
        self.warning_banner.setText(
            f"The overall {self._optimization_worker.time_limit_s:g} s time limit expired; no new results were applied."
            if self._optimization_worker is not None
            else "The optimization time limit expired; no new results were applied."
        )
        self._set_optimization_status(f"Optimization timed out: {message}")
        self._reset_optimization_button()

    @Slot(str)
    def _optimization_failed(self, error: str) -> None:
        self.warning_banner.setText(error)
        self._set_optimization_status(f"Optimization failed: {error}")
        self._reset_optimization_button()

    @Slot()
    def _optimization_thread_finished(self) -> None:
        self._optimization_worker = None
        self._optimization_thread = None
        self._reset_optimization_button()

    def present_results(self) -> None:
        if not self.results:
            return
        active_goal = _active_result_goal(self.results)
        self._syncing_goals = True
        self.show_default_design.blockSignals(True)
        self.show_default_design.setChecked(False)
        self.show_default_design.blockSignals(False)
        self.goal_selector.blockSignals(True)
        self.goal_selector.clear()
        self.goal_selector.addItems(self.results)
        self.goal_selector.setCurrentText(active_goal)
        self.goal_selector.blockSignals(False)
        for goal, checkbox in self.goal_checkboxes.items():
            checkbox.blockSignals(True)
            checkbox.setChecked(goal == active_goal)
            checkbox.blockSignals(False)
        self._syncing_goals = False
        config = self.current_project().eval_config
        self.margins_panel.set_results(self.results, active_goal, config)
        self.violations_panel.set_results(self.results, active_goal, config)
        self._update_goal_panel_stats()
        self._sync_link_controls()
        self.set_view_mode("view")
        self.refresh_design()
        self._compute_engineering()

    def _update_goal_panel_stats(self) -> None:
        for goal, checkbox in self.goal_checkboxes.items():
            result = self.results.get(goal)
            checkbox.setEnabled(result is not None)
            if result is None:
                checkbox.setText(f"{GOAL_LABELS[goal]}\n  not run yet")
                continue
            checkbox.setText(
                f"{GOAL_LABELS[goal]}\n  {result.params.total_length:.1f} mm | "
                f"μ={result.verified_report.worst_margin:.2f}"
            )

    def _goal_visibility_changed(self, *_args) -> None:
        if self._syncing_goals:
            return
        self._syncing_goals = True
        checked = self._checked_goals()
        active = self.goal_selector.currentText()
        if checked and (len(checked) == 1 or active not in checked):
            active = "balanced" if "balanced" in checked else checked[0]
            self.goal_selector.setCurrentText(active)
        self._syncing_goals = False
        if self.results and active:
            self.margins_panel.goal_combo.setCurrentText(active)
            self.violations_panel.goal_combo.setCurrentText(active)
            self._sync_link_controls()
        self.refresh_design()
        if checked:
            self._compute_engineering()
        else:
            self.structural_report = None
            self.motor_profiles = []
            self._set_structural_error(None)
            self.export_panel.clear_structural()
            self._update_material_readout()
            self._refresh_export_simulator()

    def _goal_changed(self, *_args) -> None:
        if self.results and not self._syncing_goals:
            goal = self.goal_selector.currentText()
            checkbox = self.goal_checkboxes.get(goal)
            if checkbox is not None and not checkbox.isChecked():
                self._syncing_goals = True
                checkbox.setChecked(True)
                self._syncing_goals = False
            self.margins_panel.goal_combo.setCurrentText(goal)
            self.violations_panel.goal_combo.setCurrentText(goal)
            self._sync_link_controls()
            self.refresh_design()
            self._compute_engineering()

    def _sync_link_controls(self) -> None:
        result = self.results.get(self.goal_selector.currentText())
        if result is None:
            return
        self._refresh_link_spinbox_limits(ensure_values=(result.params.a, result.params.b))
        for widget, value in ((self.a_spin, result.params.a), (self.b_spin, result.params.b)):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)

    def _set_structural_error(self, message: str | None) -> None:
        """Update or clear structural sizing errors without clobbering unrelated warnings."""
        if message:
            self._last_structural_error = message
            self.warning_banner.setText(message)
            self.statusBar().showMessage(message, 7000)
        else:
            if (
                self._last_structural_error
                and self.warning_banner.text() == self._last_structural_error
            ):
                self.warning_banner.setText("")
            self._last_structural_error = None

    def _compute_engineering(self) -> None:
        if not self.paths:
            self.structural_report = None
            self.motor_profiles = []
            self._set_structural_error(None)
            self.export_panel.clear_structural()
            self._update_material_readout()
            self._refresh_export_simulator()
            return
        result = self.results.get(self.goal_selector.currentText())
        use_optimized = bool(
            result is not None
            and self._checked_goals()
            and not self.show_default_design.isChecked()
        )
        if use_optimized:
            if not result.success:
                self.structural_report = None
                self.motor_profiles = []
                self._set_structural_error(None)
                self.export_panel.clear_structural()
                self._refresh_export_simulator()
                self.statusBar().showMessage("Engineering outputs are diagnostic-only until dense feasibility passes.", 5000)
                return
            project = self.current_project()
            selected_path = project.paths[self.walk_path_index]
            cached = self._optimization_engineering
            if (
                cached is not None
                and cached.goal == self.goal_selector.currentText()
                and cached.params == result.params
                and cached.path is selected_path
            ):
                self.structural_report = cached.structural_report
                self.motor_profiles = list(cached.motor_profiles)
                if self.structural_report is not None:
                    self._set_structural_error(None)
                    self._sync_auto_thickness_display()
                    self.export_panel.set_structural(self.structural_report)
                    self.measurements_panel.set_data(
                        result, self.structural_report, self.motor_profiles
                    )
                else:
                    self.export_panel.clear_structural(cached.structural_error)
                    self._set_structural_error(cached.structural_error)
                self._refresh_export_simulator()
                return
            params = result.params
            engineering_paths = (
                tuple(project.paths[index] for index in sorted(self.optimized_path_indices) if index < len(project.paths))
                or project.paths
            )
            measurement_result = result
        elif (
            self.show_default_design.isChecked()
            and self.active_display_params is not None
            and self.active_display_report is not None
            and self.active_display_report.strictly_feasible
        ):
            project = self.current_project()
            selected_path = project.paths[self.walk_path_index]
            params = self.active_display_params
            engineering_paths = (selected_path,)
            measurement_result = type(
                "_DefaultMeasurementResult",
                (),
                {
                    "params": params,
                    "verified_report": self.active_display_report,
                    "tolerance": self.default_tolerance,
                },
            )()
        else:
            self.structural_report = None
            self.motor_profiles = []
            self._set_structural_error(None)
            self.export_panel.clear_structural()
            self._update_material_readout()
            self._refresh_export_simulator()
            return
        try:
            self.structural_report = analyze_structure(
                params,
                engineering_paths,
                project.eval_config,
                project.manufacturing.material,
                self.material_library["materials"][project.manufacturing.material],
                project.load,
                project.manufacturing,
                self.hardware_library,
            )
            self._set_structural_error(None)
            self._sync_auto_thickness_display()
            self.export_panel.set_structural(self.structural_report)
        except ValueError as error:
            self.structural_report = None
            message = str(error)
            self.export_panel.clear_structural(message)
            self._set_structural_error(message)
            self._update_material_readout()
        motor = project.motor if project.motor.motor_id else None
        self.motor_profiles = generate_multi_speed(
            params,
            selected_path,
            project.eval_config,
            speed_scales=(0.25, 0.5, 1.0, 1.5, 2.0),
            foot_load_n=project.load.design_load_n,
            motor=motor,
        )
        if self.structural_report is not None:
            self.measurements_panel.set_data(
                measurement_result, self.structural_report, self.motor_profiles
            )
        self._refresh_export_simulator()

    def _mode_toggled(self, checked: bool) -> None:
        self.set_view_mode("animation" if checked else "view")

    def set_view_mode(self, mode: str) -> None:
        self.design_canvas.set_mode(mode)
        self.mode_button.blockSignals(True)
        self.mode_button.setChecked(mode == "animation")
        self.mode_button.setText("Switch to Static View" if mode == "animation" else "Switch to Animation View")
        self.mode_button.blockSignals(False)
        self.play_pause_button.blockSignals(True)
        self.play_pause_button.setChecked(mode == "animation")
        self.play_pause_button.setText("Pause" if mode == "animation" else "Play")
        self.play_pause_button.blockSignals(False)
        self._animation_phase = float(self.design_canvas.current_frame)
        if mode == "animation" and self.design_canvas.frame_count:
            self.animation_timer.start()
        else:
            self.animation_timer.stop()

    def _playback_toggled(self, playing: bool) -> None:
        self.play_pause_button.setText("Pause" if playing else "Play")
        if playing:
            if self.design_canvas.mode != "animation":
                self.set_view_mode("animation")
            self._animation_phase = float(self.design_canvas.current_frame)
            if self.design_canvas.frame_count:
                self.animation_timer.start()
        else:
            self.animation_timer.stop()

    def _speed_changed(self, *_args) -> None:
        self.animation_speed = float(self.speed_combo.currentData())

    def _advance_animation(self) -> None:
        frame_count = self.design_canvas.frame_count
        if frame_count and self.design_canvas.mode == "animation":
            next_phase = (self._animation_phase + self.animation_speed) % frame_count
            self.design_canvas.show_pose(int(next_phase))
            # show_pose emits a synchronized integer slider value; retain the
            # fractional phase so 0.25x/0.5x/1.5x remain exact over time.
            self._animation_phase = next_phase

    def design_pose_changed(self, value: int) -> None:
        self._animation_phase = float(value)
        self.design_canvas.set_pose(value)

    def _pose_from_canvas(self, value: int) -> None:
        self.pose_slider.blockSignals(True)
        self.pose_slider.setValue(value)
        self.pose_slider.blockSignals(False)
        self._update_summary_output()

    def _update_summary_output(self) -> None:
        params = self.active_display_params
        report = self.active_display_report
        if params is None or report is None:
            self.summary_link_lengths_label.setText("Link lengths: —")
            self.summary_feasibility_label.setText("Feasibility verdict: NOT ANALYZED")
            set_status(self.summary_feasibility_label, "muted")
            self.summary_margins_label.setText("Singularity margins: mu1 = —, mu2 = —")
            self.summary_angles_label.setText("Hip angles: q1 = —, q2 = —")
            return
        self.summary_link_lengths_label.setText(
            f"Link lengths: d = {params.d:.2f} mm | a = {params.a:.2f} mm | "
            f"b = {params.b:.2f} mm | L = {params.total_length:.2f} mm"
        )
        optimized_result = self.results.get(self.goal_selector.currentText())
        if optimized_result is not None and params is optimized_result.params:
            feasible = self._combined_feasibility(report, optimized_result)
            reasons_set = set(report.rejection_reasons) | set(optimized_result.verified_report.rejection_reasons)
        else:
            feasible = report.strictly_feasible
            reasons_set = set(report.rejection_reasons)
        # Derive from the raw bars as well as the stored flag: no nonzero hard
        # violation can ever be accompanied by a green FEASIBLE summary.
        if report.has_violations or (
            optimized_result is not None
            and params is optimized_result.params
            and optimized_result.verified_report.has_violations
        ):
            feasible = False
        verdict = "FEASIBLE" if feasible else "INFEASIBLE"
        reasons = "" if feasible else ": " + ", ".join(sorted(reasons_set))
        self.summary_feasibility_label.setText(f"Feasibility verdict: {verdict}{reasons}")
        set_status(self.summary_feasibility_label, "success" if feasible else "error")
        sample = self.design_canvas.pose_sample()
        if sample is None:
            self.summary_margins_label.setText("Singularity margins: mu1 = —, mu2 = —")
            self.summary_angles_label.setText("Hip angles: q1 = —, q2 = —")
            return
        path_report, index = sample
        mu1 = path_report.mu1[index]
        mu2 = path_report.mu2[index]
        q = np.rad2deg(path_report.q_wrapped[index])
        self.summary_margins_label.setText(f"Singularity margins: mu1 = {mu1:.4f}, mu2 = {mu2:.4f}")
        self.summary_angles_label.setText(f"Hip angles: q1 = {q[0]:.2f}°, q2 = {q[1]:.2f}°")

    def _update_overlays(self) -> None:
        visible = set(self._checked_goals())
        if self.show_default_design.isChecked() or len(visible) < 2 or not self.paths:
            self.design_canvas.set_goal_overlays({}, set())
            return
        display_results = {goal: self._walk_report(goal) for goal in visible}
        self.design_canvas.set_goal_overlays(display_results, visible)

    def _compute_structural_for_export(self):
        if self.structural_report is not None:
            return self.structural_report
        project = self.current_project()
        result = self.results.get(self.goal_selector.currentText())
        params = result.params if result is not None else project.mechanism()
        self.structural_report = analyze_structure(
            params,
            project.paths,
            project.eval_config,
            project.manufacturing.material,
            self.material_library["materials"][project.manufacturing.material],
            project.load,
            project.manufacturing,
            self.hardware_library,
        )
        self.export_panel.set_structural(self.structural_report)
        return self.structural_report

    def _warn_if_infeasible_export(self) -> None:
        result = self.results.get(self.goal_selector.currentText())
        if result is not None and not result.success:
            self.statusBar().showMessage(
                "Export note: this design has not passed both feasibility checks; review the red crosses and Violations tab.",
                7000,
            )

    def export_motor_profiles(self, directory: str | Path):
        self.flush_pending_level3_refresh()
        self._warn_if_infeasible_export()
        project = self.current_project()
        result = self.results.get(self.goal_selector.currentText())
        params = result.params if result is not None else project.mechanism()
        motor = project.motor if project.motor.motor_id else None
        profiles = generate_multi_speed(
            params,
            project.paths[self.walk_path_index],
            project.eval_config,
            foot_load_n=project.load.design_load_n,
            motor=motor,
        )
        return export_motor_control(profiles, directory, motor)

    def export_printable_links(self, directory: str | Path):
        self.flush_pending_level3_refresh()
        self._warn_if_infeasible_export()
        report = self._compute_structural_for_export()
        result = self.results.get(self.goal_selector.currentText())
        project = self.current_project()
        params = result.params if result is not None else project.mechanism()
        outputs = export_link_stls(
            params.a,
            params.b,
            directory,
            thickness_mm=report.thickness_mm,
            width_mm=report.link_width_mm,
            bore_diameter_mm=report.bore_diameter_mm,
            pocket_a_mm=(
                (report.pocket_a.length_mm, report.pocket_a.width_mm)
                if report.pocket_a is not None
                else None
            ),
            pocket_b_mm=(
                (report.pocket_b.length_mm, report.pocket_b.width_mm)
                if report.pocket_b is not None
                else None
            ),
        )
        simulator = self.export_panel.simulator
        geometry = self.export_panel.assembly_view.current_geometry
        dimensions = dimensions_from_context(project.manufacturing, report, project.motor)
        same_params = simulator.params == params
        if geometry is None or not same_params or geometry.dimensions != dimensions:
            pose = None
            if geometry is not None and same_params:
                pose = geometry.pose()
            geometry = build_assembly_geometry(params, pose, dimensions)
        outputs["assembly_preview"] = export_assembly_preview(geometry, directory)
        return outputs

    def _ensure_engineering_for_snapshot(self) -> None:
        """Populate structural and motor profiles lazily before JSON export if feasible."""
        if not self.paths:
            return
        project = self.current_project()
        result = self.results.get(self.goal_selector.currentText())
        use_opt = bool(
            result is not None
            and self._checked_goals()
            and not self.show_default_design.isChecked()
        )
        params = result.params if use_opt else project.mechanism()
        walk_idx = int(np.clip(self.walk_path_index, 0, len(project.paths) - 1))
        active_path = project.paths[walk_idx]
        if self.structural_report is None:
            try:
                self.structural_report = analyze_structure(
                    params,
                    (active_path,),
                    project.eval_config,
                    project.manufacturing.material,
                    self.material_library["materials"][project.manufacturing.material],
                    project.load,
                    project.manufacturing,
                    self.hardware_library,
                )
            except (ValueError, KeyError):
                pass
        speed_scale = float(self.speed_combo.currentData() or 1.0)
        has_speed = any(
            abs(p.speed_scale - speed_scale) < 1e-6 for p in self.motor_profiles
        )
        if not self.motor_profiles or not has_speed:
            try:
                motor = project.motor if (project.motor.motor_id or project.motor.custom) else None
                self.motor_profiles = generate_multi_speed(
                    params,
                    active_path,
                    project.eval_config,
                    speed_scales=(0.25, 0.5, 1.0, 1.5, 2.0),
                    foot_load_n=project.load.design_load_n,
                    motor=motor,
                )
            except ValueError:
                pass

    def export_project(self, destination: str | Path) -> Path:
        self.flush_pending_level3_refresh()
        self._warn_if_infeasible_export()
        self._ensure_engineering_for_snapshot()
        return save_project(self.current_project(), destination)

    def export_motor_dialog(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Export motor control", options=file_dialog_options(directory=True)
        )
        if directory:
            self.export_motor_profiles(directory)

    def export_cad_file(
        self,
        destination: str | Path,
        *,
        fmt: str = CAD_FORMAT_STEP,
        scope: str = CAD_SCOPE_FULL_ASSEMBLY,
        include_fasteners: bool = True,
    ) -> CADExportResult:
        self.flush_pending_level3_refresh()
        self._warn_if_infeasible_export()
        try:
            report = self._compute_structural_for_export()
        except ValueError:
            report = None
        result = self.results.get(self.goal_selector.currentText())
        project = self.current_project()
        params = result.params if result is not None else project.mechanism()
        simulator = self.export_panel.simulator
        geometry = self.export_panel.assembly_view.current_geometry
        dimensions = dimensions_from_context(project.manufacturing, report, project.motor)
        pose = geometry.pose() if (geometry is not None and simulator.params == params) else None
        return export_cad(
            params,
            destination,
            fmt=fmt,
            scope=scope,
            pose=pose,
            dimensions=dimensions,
            include_fasteners=include_fasteners,
        )

    def export_stl_dialog(self) -> None:
        dialog = CADExportDialog(self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        scope = dialog.selected_scope()
        fmt = dialog.selected_format()
        include_fasteners = dialog.include_fasteners()
        also_sketch = dialog.also_export_sketch()
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Export CAD",
            dialog.default_filename(),
            dialog.file_filter(),
            options=file_dialog_options(),
        )
        if not target:
            return
        try:
            export_result = self.export_cad_file(
                target,
                fmt=fmt,
                scope=scope,
                include_fasteners=include_fasteners,
            )
        except CadQueryUnavailableError as exc:
            QMessageBox.warning(
                self,
                "STEP Export Unavailable",
                f"{exc}",
            )
            return
        except Exception as exc:
            QMessageBox.critical(
                self,
                "CAD Export Failed",
                f"Could not export CAD file:\n{exc}",
            )
            return
        companion_paths: list[Path] = []
        if also_sketch and self.paths:
            stem = export_result.path.stem
            parent_dir = export_result.path.parent
            try:
                dxf_path = self.export_solidworks_sketch_file(
                    parent_dir / f"{stem}_path.dxf",
                    scope=SKETCH_SCOPE_SELECTED,
                    include_references=True,
                    simplify_tolerance_mm=DEFAULT_SIMPLIFY_TOLERANCE_MM,
                )
                companion_paths.append(dxf_path)
            except Exception as exc:
                QMessageBox.warning(
                    self,
                    "Companion Sketch Export Warning",
                    f"CAD export succeeded, but companion sketch export failed:\n{exc}",
                )
        format_labels = {
            CAD_FORMAT_STEP: "STEP Assembly (.step)",
            CAD_FORMAT_STL_ZIP: "STL Separate Parts (.zip)",
            CAD_FORMAT_STL_MERGED: "STL Single Merged Mesh (.stl)",
        }
        scope_label = (
            "Full 3D Assembly (Z-stacked)"
            if export_result.scope == CAD_SCOPE_FULL_ASSEMBLY
            else "Printable Links Only (Link A & Link B)"
        )
        summary_lines = [
            f"Saved: {export_result.path}",
            f"Format: {format_labels.get(export_result.format, export_result.format)}",
            f"Scope: {scope_label}",
            f"Exported components: {export_result.component_count}",
        ]
        if companion_paths:
            summary_lines.append(f"Companion DXF: {companion_paths[0]}")
            self.statusBar().showMessage(
                f"Saved CAD + DXF sketch ({companion_paths[0].name}) — "
                "in SolidWorks use Insert → DXF/DWG (mm) on the Front Plane.",
                8000,
            )
        QMessageBox.information(
            self,
            "CAD Export Complete",
            "\n".join(summary_lines),
        )

    export_cad_dialog = export_stl_dialog

    def save_project_dialog(self) -> None:
        target, _ = QFileDialog.getSaveFileName(
            self, "Save project", "project.json", "JSON (*.json)", options=file_dialog_options()
        )
        if target:
            self.export_project(target)

    def load_project_dialog(self) -> None:
        source, _ = QFileDialog.getOpenFileName(
            self, "Load project", "", "JSON (*.json)", options=file_dialog_options()
        )
        if source:
            self.load_project_file(source)

    def load_project_file(self, source: str | Path) -> None:
        project = load_project(source)
        self._invalidate_optimization_results()
        if self._level3_refresh_timer.isActive():
            self._level3_refresh_timer.stop()
        self._pending_tolerance_refresh = False
        self._loading_project = True
        try:
            self.walk_path_index = 0
            self.paths = [snap_path_to_ground(path) for path in project.paths]
            self._refresh_path_list()
            self.box_width.setValue(project.box.width_mm)
            self.box_height.setValue(project.box.height_mm)
            self.wall_margin.setValue(project.box.wall_margin_mm)
            self.motor_a_x.setValue(project.mount.motor_a[0])
            self.motor_a_y.setValue(project.mount.motor_a[1])
            self.motor_b_x.setValue(project.mount.motor_b[0])
            self.motor_b_y.setValue(project.mount.motor_b[1])
            self._refresh_link_spinbox_limits(ensure_values=(project.a_mm, project.b_mm))
            self.a_spin.setValue(project.a_mm)
            self.b_spin.setValue(project.b_mm)
            self.lock_a.setChecked(project.lock_a)
            self.lock_b.setChecked(project.lock_b)
            self.load_mode.setCurrentIndex(0 if project.load.mode == "single" else 1)
            self.load_single.setValue(project.load.value_n)
            self.load_min.setValue(project.load.minimum_n)
            self.load_max.setValue(project.load.maximum_n)
            self.auto_thickness.setChecked(project.manufacturing.auto_thickness)
            self.link_width.setValue(project.manufacturing.link_width_mm)
            self.thickness.setValue(project.manufacturing.thickness_mm or 4.0)
            fastener_text = project.manufacturing.fastener_size or "Auto"
            if self.fastener_combo.findText(fastener_text) >= 0:
                self.fastener_combo.setCurrentText(fastener_text)
            self.pocket_cutout.setChecked(bool(project.manufacturing.pocket_cutout))
            self._sync_level3_control_states()
            self.material_combo.setCurrentText(project.manufacturing.material)
            self._update_material_readout()
            if project.motor.custom:
                self.motor_combo.setCurrentText("User-Defined Motor")
                self.custom_motor_name.setText(project.motor.name)
                self.custom_motor_kv.setValue(project.motor.kv or 0.0)
                self.custom_motor_size.setText(project.motor.size_mm)
            elif project.motor.motor_id is None:
                self.motor_combo.setCurrentText("No motor selected")
            else:
                self.motor_combo.setCurrentText(project.motor.name)
            self.eval_config = project.eval_config
            self._custom_link_bounds = True
            self.fabrication_tolerance.setValue(project.eval_config.fabrication_tolerance_mm)
        finally:
            self._loading_project = False
        self._invalidate_optimization_results()
        self.results.clear()
        self.loaded_optimization_results = dict(project.optimization_results)
        self.structural_report = None
        self.refresh_design()

    def import_path_dialog(self) -> None:
        source, _ = QFileDialog.getOpenFileName(
            self, "Import closed path CSV", "", "CSV (*.csv)", options=file_dialog_options()
        )
        if source:
            self._invalidate_optimization_results()
            self.paths.append(snap_path_to_ground(import_path_csv(source)))
            self._refresh_path_list()
            self.refresh_design()

    def export_path_dialog(self) -> None:
        row = max(0, self.path_list.currentRow())
        target, _ = QFileDialog.getSaveFileName(
            self, "Export path CSV", "path.csv", "CSV (*.csv)", options=file_dialog_options()
        )
        if target:
            export_path_csv(self.paths[row], target)

    def _selected_target_path(self) -> TaskPath:
        if not self.paths:
            raise ValueError("No target path available")
        row = int(np.clip(self.path_list.currentRow(), 0, len(self.paths) - 1))
        return self.paths[row]

    def export_solidworks_sketch_file(
        self,
        destination: str | Path,
        *,
        scope: str = SKETCH_SCOPE_SELECTED,
        include_references: bool = True,
        simplify_tolerance_mm: float | None = DEFAULT_SIMPLIFY_TOLERANCE_MM,
    ) -> Path:
        project = self.current_project()
        target = Path(destination)
        if target.suffix.lower() != ".dxf":
            target = Path(f"{target}.dxf")

        selected_path = self._selected_target_path()
        if scope == SKETCH_SCOPE_CHECKED:
            checked = self.checked_paths()
            export_paths = checked if checked else (selected_path,)
        else:
            export_paths = (selected_path,)

        saved = export_path_dxf(
            target,
            export_paths,
            motor_a=project.mount.motor_a,
            motor_b=project.mount.motor_b,
            box_width=project.box.width_mm,
            box_height=project.box.height_mm,
            box_margin=project.box.wall_margin_mm,
            include_references=include_references,
            closed=True,
            simplify_tolerance_mm=simplify_tolerance_mm,
        )
        vertex_count = sum(
            len(simplify_polyline_xy(path, simplify_tolerance_mm, closed=True))
            if simplify_tolerance_mm is not None
            else len(path.points)
            for path in export_paths
        )
        self.statusBar().showMessage(
            f"Saved {saved} ({vertex_count} pts) — in SolidWorks use Insert → DXF/DWG (mm) on the Front Plane.",
            8000,
        )
        return saved

    def export_solidworks_sketch_dialog(self) -> None:
        if not self.paths:
            QMessageBox.warning(
                self,
                "Export SolidWorks Sketch",
                "Add or draw at least one target path before exporting.",
            )
            return
        selected = self._selected_target_path()
        dialog = SolidWorksSketchExportDialog(
            self,
            selected_path_name=selected.name,
            checked_count=len(self.checked_paths()),
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Export SolidWorks Sketch (.dxf)",
            dialog.default_filename(),
            dialog.file_filter(),
            options=file_dialog_options(),
        )
        if not target:
            return
        try:
            self.export_solidworks_sketch_file(
                target,
                scope=dialog.selected_scope(),
                include_references=dialog.include_references(),
                simplify_tolerance_mm=dialog.simplify_tolerance_mm(),
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Sketch Export Failed",
                f"Could not export SolidWorks sketch:\n{exc}",
            )

    def _build_demo_ui(self) -> None:
        """Create the Demo menu and top one-click Demo toolbar (only when --demo is passed)."""
        from leg_studio_v2.ui.demo import DEMO_PRESETS

        self.demo_menu = self.menuBar().addMenu("&Demo")
        self.demo_toolbar = QToolBar("Class Demo", self)
        self.demo_toolbar.setMovable(False)
        self.demo_toolbar.setFloatable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.demo_toolbar)

        self.demo_preset_buttons: dict[str, QPushButton] = {}
        for preset in DEMO_PRESETS:
            action = QAction(preset.menu_label, self)
            action.triggered.connect(lambda _checked=False, k=preset.key: self.load_demo_preset(k))
            self.demo_menu.addAction(action)

            button = QPushButton(preset.button_label)
            button.setCheckable(True)
            button.setToolTip(preset.status_hint)
            button.clicked.connect(lambda _checked=False, k=preset.key: self.load_demo_preset(k))
            self.demo_toolbar.addWidget(button)
            self.demo_preset_buttons[preset.key] = button

        self.demo_menu.addSeparator()
        self.demo_toolbar.addSeparator()

        self.demo_prerun_action = QAction("Load Pre-Run Results", self)
        self.demo_prerun_action.setEnabled(False)
        self.demo_prerun_action.triggered.connect(lambda _checked=False: self.load_current_demo_prerun())
        self.demo_menu.addAction(self.demo_prerun_action)

        self.demo_prerun_button = QPushButton("Load Pre-Run Results")
        self.demo_prerun_button.setEnabled(False)
        self.demo_prerun_button.setToolTip("Hydrate saved 3-goal optimization results instantly (no search wait).")
        self.demo_prerun_button.clicked.connect(lambda _checked=False: self.load_current_demo_prerun())
        self.demo_toolbar.addWidget(self.demo_prerun_button)

        self.demo_auto_prerun_action = QAction("Auto-Load Pre-Run Results (2nd-PC Mode)", self, checkable=True)
        self.demo_auto_prerun_action.setChecked(False)
        self.demo_menu.addAction(self.demo_auto_prerun_action)

        self.demo_auto_prerun_checkbox = QCheckBox("Auto Pre-Run (2nd PC)")
        self.demo_auto_prerun_checkbox.setChecked(False)
        self.demo_auto_prerun_checkbox.setToolTip(
            "When checked, clicking any demo preset immediately loads its pre-run 3-goal results."
        )
        self.demo_toolbar.addWidget(self.demo_auto_prerun_checkbox)

        self.demo_auto_prerun_checkbox.toggled.connect(self.demo_auto_prerun_action.setChecked)
        self.demo_auto_prerun_action.toggled.connect(self.demo_auto_prerun_checkbox.setChecked)

    def load_demo_preset(self, preset_key: str, *, auto_prerun: bool | None = None) -> None:
        """Load one of the pre-built class-demo scenarios without dialogs or manual typing."""
        from leg_studio_v2.ui.demo import DEMO_PRESET_MAP

        preset = DEMO_PRESET_MAP[preset_key]
        if self.optimization_running:
            self.cancel_optimization()
        if self.animation_timer.isActive():
            self.set_view_mode("view")

        project = load_project(preset.path)
        self.load_project_file(preset.path)
        self._active_demo_preset = preset
        self._active_demo_project = project

        if self.paths:
            walk_idx = min(preset.initial_walk_index, len(self.paths) - 1)
            self.walk_path_selector.setCurrentIndex(walk_idx)

        self.tabs.setCurrentIndex(preset.target_tab_index)
        if hasattr(self, "demo_preset_buttons"):
            for key, btn in self.demo_preset_buttons.items():
                btn.setChecked(key == preset_key)
        if hasattr(self, "demo_prerun_button"):
            self.demo_prerun_button.setEnabled(preset.has_prerun)
        if hasattr(self, "demo_prerun_action"):
            self.demo_prerun_action.setEnabled(preset.has_prerun)

        auto_flag = (
            self.demo_auto_prerun_checkbox.isChecked()
            if (auto_prerun is None and hasattr(self, "demo_auto_prerun_checkbox"))
            else bool(auto_prerun)
        )
        if preset.has_prerun and (preset.always_hydrate_prerun or auto_flag):
            self.load_current_demo_prerun(preferred_goal=preset.preferred_goal)
        else:
            if not self.show_default_design.isChecked():
                self.show_default_design.setChecked(True)
            else:
                self.refresh_design()

        self.statusBar().showMessage(preset.status_hint, 8000)

    def load_current_demo_prerun(self, *, preferred_goal: str | None = None) -> None:
        """Hydrate pre-run 3-goal results from the active demo preset instantaneously."""
        from leg_studio_v2.ui.demo import hydrate_prerun_results

        if self.optimization_running:
            self.cancel_optimization()
        project = self._active_demo_project or self.current_project()
        if not project.optimization_results:
            self.statusBar().showMessage("This preset has no pre-run optimization results.", 4000)
            return
        self.results = hydrate_prerun_results(project)
        self.optimized_path_indices = set(self.checked_path_indices())
        self._walk_report_cache.clear()
        self.loaded_optimization_results = {}
        self._optimization_engineering = None
        self._set_optimization_status("Loaded pre-run 3-goal results (instant backup)")
        self.present_results()
        if preferred_goal and preferred_goal in self.results:
            self.goal_selector.setCurrentText(preferred_goal)


def _infeasible_banner(
    report: MultiPathReport,
    config: EvalConfig,
    *,
    candidate_label: str,
    prefix: str = "",
) -> str:
    """Explain hard failures with per-frame counts without hiding the pose."""
    names = ", ".join(item.path_name for item in report.reports) or "selected path"
    total = sum(item.n_samples for item in report.reports)
    knee_frames = 0
    margin_frames = 0
    wall_frames = 0
    invalid_frames = 0
    x_low, x_high, y_low, y_high = config.packaging_box.clearance_bounds
    for item in report.reports:
        targets = np.asarray(item.p_target, dtype=np.float64)
        left = np.asarray(item.knee_left, dtype=np.float64)
        right = np.asarray(item.knee_right, dtype=np.float64)
        finite_knees = np.all(np.isfinite(left), axis=1) & np.all(np.isfinite(right), axis=1)
        below = finite_knees & (
            (left[:, 1] <= targets[:, 1] + 1e-6)
            | (right[:, 1] <= targets[:, 1] + 1e-6)
        )
        knee_frames += int(np.count_nonzero(below))
        bad_mu1 = np.isfinite(item.mu1) & (item.mu1 < config.mu1_min)
        bad_mu2 = np.isfinite(item.mu2) & (item.mu2 < config.mu2_min)
        margin_frames += int(np.count_nonzero(bad_mu1 | bad_mu2))
        invalid_frames += int(np.count_nonzero(~np.asarray(item.valid, dtype=bool)))
        if item.n_samples:
            motors_a = np.broadcast_to(report.params.base_left, targets.shape)
            motors_b = np.broadcast_to(report.params.base_right, targets.shape)
            joints = np.stack((motors_a, motors_b, left, right, targets), axis=1)
            finite = np.all(np.isfinite(joints), axis=2)
            outside = finite & (
                (joints[:, :, 0] < x_low)
                | (joints[:, :, 0] > x_high)
                | (joints[:, :, 1] < y_low)
                | (joints[:, :, 1] > y_high)
            )
            wall_frames += int(np.count_nonzero(np.any(outside, axis=1)))

    details: list[str] = []
    if report.violations.get("knee_above_foot", 0.0) > 0.0:
        details.append(f"knee below foot ({knee_frames}/{total} frames)")
    if report.violations.get("box_wall", 0.0) > 0.0:
        details.append(f"box wall ({wall_frames}/{total} frames)")
    if report.violations.get("margin", 0.0) > 0.0:
        details.append(f"margin below threshold ({margin_frames}/{total} frames)")
    if report.violations.get("reach", 0.0) > 0.0 or report.violations.get("mode", 0.0) > 0.0:
        details.append(f"IK assembly failed ({invalid_frames}/{total} frames)")
    counted = {"knee_above_foot", "box_wall", "margin", "reach", "mode"}
    details.extend(
        key.replace("_", " ")
        for key, value in report.violations.items()
        if value > 0.0 and key not in counted and key not in {"degenerate"}
    )
    if not details:
        details.extend(report.rejection_reasons)
    return (
        f"{prefix}INFEASIBLE on {names}: {', '.join(details)} — "
        f"showing {candidate_label}"
    )


def _double(value: float, minimum: float, maximum: float, suffix: str = "") -> QDoubleSpinBox:
    widget = QDoubleSpinBox()
    widget.setMinimumWidth(0)
    widget.setRange(minimum, maximum)
    widget.setDecimals(3)
    widget.setValue(value)
    widget.setSuffix(suffix)
    return widget

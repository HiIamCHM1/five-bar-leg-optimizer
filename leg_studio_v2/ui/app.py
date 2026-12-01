"""Progressive three-level PySide6 desktop application."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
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
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTabWidget,
    QToolBox,
    QVBoxLayout,
    QWidget,
)

from leg_studio_v2.core.evaluator import check_fabrication_tolerance, evaluate_paths
from leg_studio_v2.core.io_project import (
    LoadSpec,
    ManufacturingSpec,
    MotorSelection,
    ProjectState,
    load_project,
    result_to_dict,
    save_project,
)
from leg_studio_v2.core.optimizer import optimize_three_goals
from leg_studio_v2.core.packaging import BoundingBox, MotorMount, snap_box_to_ground
from leg_studio_v2.core.paths import export_path_csv, get_preset, import_path_csv
from leg_studio_v2.core.types import EvalConfig, TaskPath
from leg_studio_v2.engineering.libraries import load_hardware_library, load_material_library, load_motor_catalog
from leg_studio_v2.engineering.motor_control import export_motor_control, generate_multi_speed
from leg_studio_v2.engineering.stl_export import export_link_stls
from leg_studio_v2.engineering.structural import analyze_structure

from .canvas import LegCanvas
from .panels import DiagnosticsPanel, ExportPanel, MeasurementsPanel


class LegStudioWindow(QMainWindow):
    """Main window with cumulative inputs and four analysis tabs."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Five-Bar Leg Studio V2.0")
        self.resize(1440, 900)
        self.paths: list[TaskPath] = []
        self.results = {}
        self.default_report = None
        self.default_tolerance = None
        self.loaded_optimization_results = {}
        self.eval_config = EvalConfig()
        self.structural_report = None
        self.motor_profiles = []
        self.motors = load_motor_catalog()
        self.material_library = load_material_library()
        self.hardware_library = load_hardware_library()
        self.placing_motor: str | None = None
        self._build_sidebar()
        self._build_workspace()
        splitter = QSplitter()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.sidebar)
        scroll.setMinimumWidth(330)
        scroll.setMaximumWidth(410)
        splitter.addWidget(scroll)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self.animation_timer = QTimer(self)
        self.animation_timer.setInterval(50)
        self.animation_timer.timeout.connect(self._advance_animation)
        self.design_canvas.paths_changed.connect(self._drawing_finished)
        self.design_canvas.motors_changed.connect(self._motor_canvas_finished)
        self.design_canvas.pose_changed.connect(self._pose_from_canvas)
        self.refresh_design()

    def _build_sidebar(self) -> None:
        self.sidebar = QWidget()
        layout = QVBoxLayout(self.sidebar)
        self.levels = QToolBox()
        layout.addWidget(self.levels)
        self._build_level1()
        self._build_level2()
        self._build_level3()
        self.run_button = QPushButton("Run 3-Goal Optimize")
        self.save_button = QPushButton("Save Project (.json)")
        self.load_button = QPushButton("Load Project (.json)")
        self.run_button.clicked.connect(self.run_optimization)
        self.save_button.clicked.connect(self.save_project_dialog)
        self.load_button.clicked.connect(self.load_project_dialog)
        layout.addWidget(self.run_button)
        layout.addWidget(self.save_button)
        layout.addWidget(self.load_button)

    def _build_level1(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.path_list = QListWidget()
        self._refresh_path_list()
        layout.addWidget(self.path_list)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(("Flat Walk", "Stair Up"))
        add_path = QPushButton("Add Preset Path")
        remove_path = QPushButton("Remove Selected Path")
        add_path.clicked.connect(self.add_preset_path)
        remove_path.clicked.connect(self.remove_selected_path)
        layout.addWidget(self.preset_combo)
        layout.addWidget(add_path)
        layout.addWidget(remove_path)
        self.draw_button = QPushButton("Draw Closed Path")
        self.draw_button.setCheckable(True)
        self.draw_button.toggled.connect(self.design_draw_toggled)
        self.smoothing_slider = QSlider(Qt.Horizontal)
        self.smoothing_slider.setRange(0, 6)
        self.smoothing_slider.setValue(2)
        self.smoothing_slider.valueChanged.connect(self._smoothing_changed)
        layout.addWidget(self.draw_button)
        layout.addWidget(QLabel("Chaikin smoothing"))
        layout.addWidget(self.smoothing_slider)
        import_button = QPushButton("Import Path CSV")
        export_button = QPushButton("Export Selected Path CSV")
        import_button.clicked.connect(self.import_path_dialog)
        export_button.clicked.connect(self.export_path_dialog)
        layout.addWidget(import_button)
        layout.addWidget(export_button)

        box_group = QGroupBox("Boundary box, bottom margin = 0 mm (ground)")
        box_form = QFormLayout(box_group)
        self.box_width = _double(240.0, 40.0, 1000.0, " mm")
        self.box_height = _double(240.0, 40.0, 1000.0, " mm")
        self.wall_margin = _double(10.0, 0.0, 100.0, " mm")
        box_form.addRow("Width W", self.box_width)
        box_form.addRow("Height H", self.box_height)
        box_form.addRow("Left/top/right margin", self.wall_margin)
        layout.addWidget(box_group)
        self.warning_banner = QLabel()
        self.warning_banner.setWordWrap(True)
        self.warning_banner.setStyleSheet("color: #9f1239; font-weight: 600;")
        layout.addWidget(self.warning_banner)

        motor_group = QGroupBox("Fixed motor coordinates")
        motor_form = QFormLayout(motor_group)
        self.motor_a_x = _double(60.0, -1000.0, 1000.0)
        self.motor_a_y = _double(180.0, -1000.0, 1000.0)
        self.motor_b_x = _double(180.0, -1000.0, 1000.0)
        self.motor_b_y = _double(180.0, -1000.0, 1000.0)
        motor_form.addRow("Motor A x", self.motor_a_x)
        motor_form.addRow("Motor A y", self.motor_a_y)
        motor_form.addRow("Motor B x", self.motor_b_x)
        motor_form.addRow("Motor B y", self.motor_b_y)
        place_a = QPushButton("Click to Place Motor A")
        place_b = QPushButton("Click to Place Motor B")
        place_a.clicked.connect(lambda: self._place_motor("A"))
        place_b.clicked.connect(lambda: self._place_motor("B"))
        motor_form.addRow(place_a, place_b)
        layout.addWidget(motor_group)
        layout.addStretch(1)
        self.levels.addItem(page, "Level 1: Basic (required)")
        for widget in (
            self.box_width,
            self.box_height,
            self.wall_margin,
            self.motor_a_x,
            self.motor_a_y,
            self.motor_b_x,
            self.motor_b_y,
        ):
            widget.valueChanged.connect(self.refresh_design)

    def _build_level2(self) -> None:
        page = QWidget()
        form = QFormLayout(page)
        self.a_spin = _double(90.0, 20.0, 300.0, " mm")
        self.b_spin = _double(90.0, 20.0, 300.0, " mm")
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
        self.a_spin.valueChanged.connect(self.refresh_design)
        self.b_spin.valueChanged.connect(self.refresh_design)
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
        self.auto_thickness = QCheckBox("Auto-size link thickness")
        self.auto_thickness.setChecked(True)
        self.thickness = _double(4.0, 0.5, 200.0, " mm")
        self.thickness.setEnabled(False)
        self.auto_thickness.toggled.connect(self.thickness.setDisabled)
        form.addRow(self.auto_thickness)
        form.addRow("Link thickness", self.thickness)
        self.material_combo = QComboBox()
        self.material_combo.addItems(self.material_library["materials"])
        self.material_combo.setCurrentText("PLA")
        form.addRow("Material", self.material_combo)
        self.fabrication_tolerance = _double(0.5, 0.0, 20.0, " mm")
        self.fabrication_tolerance.valueChanged.connect(self.refresh_design)
        form.addRow("Fabrication tolerance ±", self.fabrication_tolerance)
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
        self.goal_selector = QComboBox()
        self.goal_selector.currentTextChanged.connect(self._goal_changed)
        self.pose_slider = QSlider(Qt.Horizontal)
        self.pose_slider.valueChanged.connect(self.design_pose_changed)
        controls.addWidget(self.mode_button)
        controls.addWidget(self.show_default_design)
        controls.addWidget(QLabel("Goal"))
        controls.addWidget(self.goal_selector)
        controls.addWidget(QLabel("Pose"))
        controls.addWidget(self.pose_slider, 1)
        design_layout.addLayout(controls)
        overlays = QHBoxLayout()
        overlays.addWidget(QLabel("3-goal path overlays"))
        self.goal_checkboxes = {}
        for goal in ("minimize_size", "balanced", "maximize_robustness"):
            checkbox = QCheckBox(goal.replace("_", " "))
            checkbox.toggled.connect(self._update_overlays)
            self.goal_checkboxes[goal] = checkbox
            overlays.addWidget(checkbox)
        overlays.addStretch(1)
        design_layout.addLayout(overlays)
        self.design_canvas = LegCanvas()
        design_layout.addWidget(self.design_canvas)
        self.tabs.addTab(design_page, "Design & Motion")
        self.diagnostics_panel = DiagnosticsPanel()
        self.tabs.addTab(self.diagnostics_panel, "Margins & Violations")
        self.measurements_panel = MeasurementsPanel()
        self.tabs.addTab(self.measurements_panel, "Measurements & Multi-Speed")
        self.export_panel = ExportPanel()
        self.export_panel.motor_export_requested.connect(self.export_motor_dialog)
        self.export_panel.stl_export_requested.connect(self.export_stl_dialog)
        self.export_panel.project_export_requested.connect(self.save_project_dialog)
        self.tabs.addTab(self.export_panel, "Load Capacity, Assembly BOM & Exports")

    def _refresh_path_list(self) -> None:
        self.path_list.clear()
        self.path_list.addItems(path.name for path in self.paths)

    def add_preset_path(self) -> None:
        self.paths.append(get_preset(self.preset_combo.currentText()))
        self._refresh_path_list()
        self.refresh_design()

    def remove_selected_path(self) -> None:
        if len(self.paths) <= 1:
            return
        row = self.path_list.currentRow()
        if row >= 0:
            del self.paths[row]
            self._refresh_path_list()
            self.refresh_design()

    def design_draw_toggled(self, enabled: bool) -> None:
        self.design_canvas.set_drawing(enabled)

    def _smoothing_changed(self, value: int) -> None:
        self.design_canvas.smoothing_iterations = value

    def _drawing_finished(self) -> None:
        points = self.design_canvas.consume_drawn_points()
        if points is not None:
            self.paths.append(TaskPath(points, f"Custom Path {len(self.paths) + 1}"))
            self._refresh_path_list()
            self.refresh_design()

    def _place_motor(self, which: str) -> None:
        self.placing_motor = which
        self.design_canvas.motor_placement = which
        self.draw_button.setChecked(False)

    def _motor_canvas_finished(self) -> None:
        point = self.design_canvas.consume_motor_point()
        if point is None or self.placing_motor is None:
            return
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

    def current_project(self) -> ProjectState:
        mount = MotorMount(
            (self.motor_a_x.value(), self.motor_a_y.value()),
            (self.motor_b_x.value(), self.motor_b_y.value()),
        )
        box = BoundingBox(self.box_width.value(), self.box_height.value(), self.wall_margin_mm_value(), x_center_mm=(mount.motor_a[0] + mount.motor_b[0]) / 2.0)
        snapped = snap_box_to_ground(box, self.paths, mount).box
        load = LoadSpec(
            "single" if self.load_mode.currentIndex() == 0 else "range",
            self.load_single.value(),
            self.load_min.value(),
            self.load_max.value(),
        )
        manufacturing = ManufacturingSpec(
            self.material_combo.currentText(),
            self.auto_thickness.isChecked(),
            None if self.auto_thickness.isChecked() else self.thickness.value(),
        )
        results = (
            {goal: result_to_dict(result) for goal, result in self.results.items()}
            if self.results
            else dict(self.loaded_optimization_results)
        )
        return ProjectState(
            tuple(self.paths),
            snapped,
            mount,
            self.a_spin.value(),
            self.b_spin.value(),
            self.lock_a.isChecked(),
            self.lock_b.isChecked(),
            self.selected_motor(),
            load,
            manufacturing,
            eval_config=replace(
                self.eval_config,
                fabrication_tolerance_mm=self.fabrication_tolerance.value(),
                packaging_box=snapped,
            ),
            optimization_results=results,
        )

    def wall_margin_mm_value(self) -> float:
        return min(self.wall_margin.value(), self.box_width.value() / 2.0 - 0.1, self.box_height.value() - 0.1)

    def refresh_design(self, *_args) -> None:
        if not hasattr(self, "design_canvas"):
            return
        try:
            if not self.paths:
                mount = MotorMount(
                    (self.motor_a_x.value(), self.motor_a_y.value()),
                    (self.motor_b_x.value(), self.motor_b_y.value()),
                )
                box = BoundingBox(
                    self.box_width.value(),
                    self.box_height.value(),
                    self.wall_margin_mm_value(),
                    x_center_mm=(mount.motor_a[0] + mount.motor_b[0]) / 2.0,
                )
                self.default_report = None
                self.default_tolerance = None
                self.design_canvas.set_design(
                    (), box, mount, None, None, status_message="Ready — draw or add a closed target path."
                )
                self.warning_banner.setText("Add at least one closed path to evaluate a design.")
            else:
                project = self.current_project()
                snapped = snap_box_to_ground(project.box, project.paths, project.mount)
                self.warning_banner.setText("\n".join(warning.message for warning in snapped.warnings))
                result = self.results.get(self.goal_selector.currentText())
                params = None
                report = None
                tolerance = None
                status = ""
                show_linkage = False
                self.default_report = None
                self.default_tolerance = None
                if result is not None:
                    params = result.params
                    report = result.verified_report
                    tolerance = result.tolerance or check_fabrication_tolerance(
                        params, project.paths, project.eval_config
                    )
                    show_linkage = True
                elif self.show_default_design.isChecked():
                    candidate = project.mechanism()
                    self.default_report = evaluate_paths(candidate, project.paths, project.eval_config)
                    if self.default_report.feasible:
                        self.default_tolerance = check_fabrication_tolerance(
                            candidate, project.paths, project.eval_config
                        )
                        params = candidate
                        report = self.default_report
                        tolerance = self.default_tolerance
                        show_linkage = True
                    else:
                        status = (
                            "Default design cannot walk this path — adjust links or click "
                            "Run 3-Goal Optimize."
                        )
                self.design_canvas.set_design(
                    project.paths,
                    snapped.box,
                    project.mount,
                    params,
                    report,
                    tolerance,
                    show_linkage=show_linkage,
                    status_message=status,
                )
            self.pose_slider.blockSignals(True)
            self.pose_slider.setRange(0, max(0, self.design_canvas.frame_count - 1))
            self.pose_slider.setValue(self.design_canvas.current_frame)
            self.pose_slider.blockSignals(False)
        except ValueError as error:
            self.warning_banner.setText(str(error))

    def run_optimization(self) -> None:
        try:
            project = self.current_project()
            self.results = optimize_three_goals(
                project.paths,
                project.eval_config,
                project.mechanism(),
                lock_a=project.lock_a,
                lock_b=project.lock_b,
            )
            self.loaded_optimization_results = {}
            self.present_results()
        except (ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "Optimization", str(error))

    def present_results(self) -> None:
        if not self.results:
            return
        self.show_default_design.blockSignals(True)
        self.show_default_design.setChecked(False)
        self.show_default_design.blockSignals(False)
        self.goal_selector.blockSignals(True)
        self.goal_selector.clear()
        self.goal_selector.addItems(self.results)
        self.goal_selector.setCurrentText("balanced" if "balanced" in self.results else next(iter(self.results)))
        self.goal_selector.blockSignals(False)
        self.diagnostics_panel.set_results(self.results, self.goal_selector.currentText())
        self._sync_link_controls()
        self.set_view_mode("view")
        self.refresh_design()
        self._compute_engineering()
        self._update_overlays()

    def _goal_changed(self, *_args) -> None:
        if self.results:
            self._sync_link_controls()
            self.refresh_design()
            self._compute_engineering()

    def _sync_link_controls(self) -> None:
        result = self.results.get(self.goal_selector.currentText())
        if result is None:
            return
        for widget, value in ((self.a_spin, result.params.a), (self.b_spin, result.params.b)):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)

    def _compute_engineering(self) -> None:
        result = self.results.get(self.goal_selector.currentText())
        if result is None:
            return
        project = self.current_project()
        try:
            self.structural_report = analyze_structure(
                result.params,
                project.paths,
                project.eval_config,
                project.manufacturing.material,
                self.material_library["materials"][project.manufacturing.material],
                project.load,
                project.manufacturing,
                self.hardware_library,
            )
            self.export_panel.set_structural(self.structural_report)
        except ValueError as error:
            self.structural_report = None
            self.warning_banner.setText(str(error))
        selected_path = project.paths[0]
        motor = project.motor if project.motor.motor_id else None
        self.motor_profiles = generate_multi_speed(
            result.params,
            selected_path,
            project.eval_config,
            foot_load_n=project.load.design_load_n,
            motor=motor,
        )
        if self.structural_report is not None:
            self.measurements_panel.set_data(result, self.structural_report, self.motor_profiles)

    def _mode_toggled(self, checked: bool) -> None:
        self.set_view_mode("animation" if checked else "view")

    def set_view_mode(self, mode: str) -> None:
        self.design_canvas.set_mode(mode)
        self.mode_button.blockSignals(True)
        self.mode_button.setChecked(mode == "animation")
        self.mode_button.setText("Switch to Static View" if mode == "animation" else "Switch to Animation View")
        self.mode_button.blockSignals(False)
        if mode == "animation":
            self.animation_timer.start()
        else:
            self.animation_timer.stop()

    def _advance_animation(self) -> None:
        if self.design_canvas.frame_count:
            self.design_canvas.show_pose((self.design_canvas.current_frame + 1) % self.design_canvas.frame_count)

    def design_pose_changed(self, value: int) -> None:
        self.design_canvas.set_pose(value)

    def _pose_from_canvas(self, value: int) -> None:
        self.pose_slider.blockSignals(True)
        self.pose_slider.setValue(value)
        self.pose_slider.blockSignals(False)

    def _update_overlays(self) -> None:
        visible = {goal for goal, checkbox in self.goal_checkboxes.items() if checkbox.isChecked()}
        self.design_canvas.set_goal_overlays(self.results, visible)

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

    def export_motor_profiles(self, directory: str | Path):
        project = self.current_project()
        result = self.results.get(self.goal_selector.currentText())
        params = result.params if result is not None else project.mechanism()
        motor = project.motor if project.motor.motor_id else None
        profiles = generate_multi_speed(
            params,
            project.paths[0],
            project.eval_config,
            foot_load_n=project.load.design_load_n,
            motor=motor,
        )
        return export_motor_control(profiles, directory, motor)

    def export_printable_links(self, directory: str | Path):
        report = self._compute_structural_for_export()
        result = self.results.get(self.goal_selector.currentText())
        params = result.params if result is not None else self.current_project().mechanism()
        return export_link_stls(
            params.a,
            params.b,
            directory,
            thickness_mm=report.thickness_mm,
            width_mm=self.current_project().manufacturing.link_width_mm,
            bore_diameter_mm=self.current_project().manufacturing.bore_diameter_mm,
        )

    def export_project(self, destination: str | Path) -> Path:
        return save_project(self.current_project(), destination)

    def export_motor_dialog(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Export motor control")
        if directory:
            self.export_motor_profiles(directory)

    def export_stl_dialog(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Export printable links")
        if directory:
            self.export_printable_links(directory)

    def save_project_dialog(self) -> None:
        target, _ = QFileDialog.getSaveFileName(self, "Save project", "project.json", "JSON (*.json)")
        if target:
            self.export_project(target)

    def load_project_dialog(self) -> None:
        source, _ = QFileDialog.getOpenFileName(self, "Load project", "", "JSON (*.json)")
        if source:
            self.load_project_file(source)

    def load_project_file(self, source: str | Path) -> None:
        project = load_project(source)
        self.paths = list(project.paths)
        self._refresh_path_list()
        self.box_width.setValue(project.box.width_mm)
        self.box_height.setValue(project.box.height_mm)
        self.wall_margin.setValue(project.box.wall_margin_mm)
        self.motor_a_x.setValue(project.mount.motor_a[0])
        self.motor_a_y.setValue(project.mount.motor_a[1])
        self.motor_b_x.setValue(project.mount.motor_b[0])
        self.motor_b_y.setValue(project.mount.motor_b[1])
        self.a_spin.setValue(project.a_mm)
        self.b_spin.setValue(project.b_mm)
        self.lock_a.setChecked(project.lock_a)
        self.lock_b.setChecked(project.lock_b)
        self.load_mode.setCurrentIndex(0 if project.load.mode == "single" else 1)
        self.load_single.setValue(project.load.value_n)
        self.load_min.setValue(project.load.minimum_n)
        self.load_max.setValue(project.load.maximum_n)
        self.auto_thickness.setChecked(project.manufacturing.auto_thickness)
        self.thickness.setValue(project.manufacturing.thickness_mm or 4.0)
        self.material_combo.setCurrentText(project.manufacturing.material)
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
        self.fabrication_tolerance.setValue(project.eval_config.fabrication_tolerance_mm)
        self.results.clear()
        self.loaded_optimization_results = dict(project.optimization_results)
        self.structural_report = None
        self.refresh_design()

    def import_path_dialog(self) -> None:
        source, _ = QFileDialog.getOpenFileName(self, "Import closed path CSV", "", "CSV (*.csv)")
        if source:
            self.paths.append(import_path_csv(source))
            self._refresh_path_list()
            self.refresh_design()

    def export_path_dialog(self) -> None:
        row = max(0, self.path_list.currentRow())
        target, _ = QFileDialog.getSaveFileName(self, "Export path CSV", "path.csv", "CSV (*.csv)")
        if target:
            export_path_csv(self.paths[row], target)


def _double(value: float, minimum: float, maximum: float, suffix: str = "") -> QDoubleSpinBox:
    widget = QDoubleSpinBox()
    widget.setRange(minimum, maximum)
    widget.setDecimals(3)
    widget.setValue(value)
    widget.setSuffix(suffix)
    return widget

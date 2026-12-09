"""Diagnostic, measurement, structural, and export workspace panels."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QRadioButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from leg_studio_v2.cad_export import (
    CAD_FORMAT_STEP,
    CAD_FORMAT_STL_MERGED,
    CAD_FORMAT_STL_ZIP,
    CAD_SCOPE_FULL_ASSEMBLY,
    CAD_SCOPE_LINKS_ONLY,
)
from leg_studio_v2.solidworks_sketch import (
    COARSE_SIMPLIFY_TOLERANCE_MM,
    DEFAULT_SIMPLIFY_TOLERANCE_MM,
    SKETCH_SCOPE_CHECKED,
    SKETCH_SCOPE_SELECTED,
    sanitize_dxf_layer_suffix,
)

from leg_studio_v2.core.types import VIOLATION_KEYS
from leg_studio_v2.engineering.motor_control import MotorControlProfile
from leg_studio_v2.engineering.structural import StructuralReport, governing_failure_mode
from leg_studio_v2.ui.simulator import AssemblySimulatorPanel
from .theme import (
    COLORS,
    apply_figure_theme,
    configure_tab_widget,
    create_canvas,
    set_status,
    StudioNavigationToolbar,
    theme_navigation_toolbar,
)


class _ResultPlotPanel(QWidget):
    """Shared compact Goal + Path selector for full-height diagnostic tabs."""

    def __init__(self) -> None:
        super().__init__()
        self.goal_combo = QComboBox()
        self.path_combo = QComboBox()
        self.results = {}
        self.mu1_min = 0.05
        self.mu2_min = 0.05
        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QLabel("Goal"))
        controls.addWidget(self.goal_combo)
        controls.addWidget(QLabel("Path"))
        controls.addWidget(self.path_combo)
        controls.addStretch(1)
        self.controls = controls
        self.goal_combo.currentTextChanged.connect(self.update_plot)
        self.path_combo.currentTextChanged.connect(self.update_plot)

    def set_results(self, results: dict, selected_goal: str, eval_config=None) -> None:
        self.results = results
        if eval_config is not None:
            self.mu1_min = eval_config.mu1_min
            self.mu2_min = eval_config.mu2_min
        self.goal_combo.blockSignals(True)
        self.goal_combo.clear()
        self.goal_combo.addItems(results)
        self.goal_combo.setCurrentText(selected_goal)
        self.goal_combo.blockSignals(False)
        self.update_plot()

    def _selected_report(self):
        result = self.results.get(self.goal_combo.currentText())
        if result is None:
            return None
        reports = result.verified_report.reports
        current_path = self.path_combo.currentText()
        self.path_combo.blockSignals(True)
        self.path_combo.clear()
        self.path_combo.addItems(report.path_name for report in reports)
        if current_path:
            self.path_combo.setCurrentText(current_path)
        if self.path_combo.currentIndex() < 0 and reports:
            self.path_combo.setCurrentIndex(0)
        self.path_combo.blockSignals(False)
        return reports[self.path_combo.currentIndex()]

    def update_plot(self) -> None:  # pragma: no cover - implemented by children
        raise NotImplementedError


class MarginsPanel(_ResultPlotPanel):
    """Two large stacked singularity-margin plots with a navigation toolbar."""

    def __init__(self) -> None:
        super().__init__()
        self.figure = Figure(figsize=(8, 7), tight_layout=True)
        self.canvas = create_canvas(self.figure)
        self.toolbar = StudioNavigationToolbar(self.canvas, self)
        theme_navigation_toolbar(self.toolbar)
        self.mu1_ax = self.figure.add_subplot(211)
        self.mu2_ax = self.figure.add_subplot(212)
        self.packaging_summary = QLabel("Box-wall violations: not evaluated")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addLayout(self.controls)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        self.update_plot()

    def update_plot(self) -> None:
        for axis in (self.mu1_ax, self.mu2_ax):
            axis.clear()
            axis.set_ylim(0.0, 1.05)
            axis.grid(True, alpha=0.25)
        report = self._selected_report()
        if report is None:
            self.packaging_summary.setText("Box-wall violations: not evaluated")
            apply_figure_theme(self.figure)
            self.canvas.draw_idle()
            return
        progress = np.linspace(0.0, 1.0, report.n_samples)
        self.mu1_ax.plot(progress, report.mu1, color=COLORS.BLUE, label="mu1")
        self.mu1_ax.axhline(self.mu1_min, color=COLORS.ERROR, ls="--", lw=1.2, label="mu1_min")
        self.mu1_ax.set_ylabel("mu1")
        self.mu1_ax.legend(loc="upper right")
        self.mu2_ax.plot(progress, report.mu2, color=COLORS.PURPLE, label="mu2")
        self.mu2_ax.axhline(self.mu2_min, color=COLORS.ERROR, ls="--", lw=1.2, label="mu2_min")
        self.mu2_ax.set_ylabel("mu2")
        self.mu2_ax.set_xlabel("Path progress")
        self.mu2_ax.legend(loc="upper right")
        apply_figure_theme(self.figure)
        self.packaging_summary.setText(
            f"Box-wall violations: {report.box_wall_violation_count} joint-samples | "
            f"Max overshoot: {report.max_box_wall_overshoot_mm:.2f} mm"
        )
        self.canvas.draw_idle()


class ViolationsPanel(_ResultPlotPanel):
    """One full-height red-bar chart covering every hard violation term."""

    def __init__(self) -> None:
        super().__init__()
        self.figure = Figure(figsize=(9, 6), tight_layout=True)
        self.canvas = create_canvas(self.figure)
        self.toolbar = StudioNavigationToolbar(self.canvas, self)
        theme_navigation_toolbar(self.toolbar)
        self.axis = self.figure.add_subplot(111)
        self.packaging_summary = QLabel("Box-wall violations: not evaluated")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addLayout(self.controls)
        layout.addWidget(self.packaging_summary)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        self.update_plot()

    def update_plot(self) -> None:
        self.axis.clear()
        report = self._selected_report()
        if report is None:
            self.packaging_summary.setText("Box-wall violations: not evaluated")
            apply_figure_theme(self.figure)
            self.canvas.draw_idle()
            return
        values = [float(report.violations.get(name, 0.0)) for name in VIOLATION_KEYS]
        self.axis.bar(VIOLATION_KEYS, values, color=COLORS.ERROR, edgecolor=COLORS.ERROR, linewidth=0.6)
        self.axis.set_title("Violation terms")
        self.axis.set_ylabel("Violation magnitude")
        self.axis.tick_params(axis="x", rotation=35)
        self.axis.grid(True, axis="y", alpha=0.25)
        self.packaging_summary.setText(
            f"Box-wall violations: {report.box_wall_violation_count} | "
            f"Max overshoot: {report.max_box_wall_overshoot_mm:.2f} mm"
        )
        apply_figure_theme(self.figure)
        self.canvas.draw_idle()


# Prompt 5 import compatibility; the application now places MarginsPanel and
# ViolationsPanel on separate tabs.
DiagnosticsPanel = MarginsPanel


class MeasurementsPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.metrics = QTableWidget(0, 2)
        self.metrics.setHorizontalHeaderLabels(("Measurement", "Value"))
        self.metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.speed_table = QTableWidget(0, 6)
        self.speed_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.speed_table.setHorizontalHeaderLabels(
            ("Speed", "Peak tau A", "RMS tau A", "Peak RPM A", "Peak tau B", "Peak RPM B")
        )
        self.speed_combo = QComboBox()
        self.figure = Figure(figsize=(6, 3), tight_layout=True)
        self.canvas = create_canvas(self.figure)
        tabs = QTabWidget()
        summary = QWidget()
        summary_layout = QVBoxLayout(summary)
        summary_layout.addWidget(self.metrics)
        summary_layout.addWidget(self.speed_table)
        tabs.addTab(summary, "Metrics and speed comparison")
        loop = QWidget()
        loop_layout = QVBoxLayout(loop)
        loop_layout.addWidget(self.speed_combo)
        loop_layout.addWidget(self.canvas)
        tabs.addTab(loop, "Torque-speed loop")
        configure_tab_widget(tabs)
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        self.profiles: list[MotorControlProfile] = []
        self.speed_combo.currentIndexChanged.connect(self.update_loop)

    def set_data(self, result, structural: StructuralReport, profiles: list[MotorControlProfile]) -> None:
        self.profiles = profiles
        report = result.verified_report
        q = np.concatenate([item.q for item in report.reports], axis=0)
        feet = np.concatenate([item.p_target for item in report.reports], axis=0)
        angles = np.rad2deg(q)
        peak_foot_speed = max(
            float(np.max(np.linalg.norm(np.roll(item.p_target, -1, axis=0) - item.p_target, axis=1)))
            * item.n_samples
            for item in report.reports
        )
        peak_force = max(
            max(structural.peak_tension_n.values()), max(structural.peak_compression_n.values())
        )
        values = (
            ("Total printed-link mass", f"{structural.link_mass_g:.2f} g"),
            ("Hip q1 sweep", f"{np.nanmin(angles[:, 0]):.2f} to {np.nanmax(angles[:, 0]):.2f} deg"),
            ("Hip q2 sweep", f"{np.nanmin(angles[:, 1]):.2f} to {np.nanmax(angles[:, 1]):.2f} deg"),
            ("Maximum reach", f"{max(np.max(np.linalg.norm(feet - result.params.base_left, axis=1)), np.max(np.linalg.norm(feet - result.params.base_right, axis=1))):.2f} mm"),
            ("Peak foot speed (1x)", f"{peak_foot_speed:.3f} mm/s"),
            ("Peak link force", f"{peak_force:.2f} N"),
            ("Minimum knee-foot clearance", f"{report.min_knee_clearance_mm:.3f} mm"),
            ("Overall structural safety factor", f"{structural.overall_safety_factor:.3f}"),
        )
        tolerance_values = ()
        if result.tolerance is not None:
            tolerance = result.tolerance
            tolerance_values = (
                (
                    f"Fabrication tolerance ±{tolerance.delta_mm:g} mm",
                    f"{tolerance.corners_passed}/4 ({tolerance.pass_rate_pct:g}% pass) — {tolerance.verdict}",
                ),
                ("Worst corner singularity margin", f"{tolerance.worst_corner_margin:.4f}"),
            )
        values = tolerance_values + values
        self.metrics.setRowCount(len(values))
        for row, (name, value) in enumerate(values):
            self.metrics.setItem(row, 0, QTableWidgetItem(name))
            self.metrics.setItem(row, 1, QTableWidgetItem(value))
        self.speed_table.setRowCount(len(profiles))
        for row, profile in enumerate(profiles):
            first, second = profile.requirements
            cells = (
                f"{profile.speed_scale:g}x",
                f"{first.peak_torque_nm:.3f} Nm",
                f"{first.rms_torque_nm:.3f} Nm",
                f"{first.peak_speed_rpm:.2f}",
                f"{second.peak_torque_nm:.3f} Nm",
                f"{second.peak_speed_rpm:.2f}",
            )
            for column, value in enumerate(cells):
                self.speed_table.setItem(row, column, QTableWidgetItem(value))
        self.speed_combo.blockSignals(True)
        self.speed_combo.clear()
        self.speed_combo.addItems(f"{profile.speed_scale:g}x" for profile in profiles)
        self.speed_combo.blockSignals(False)
        self.update_loop()

    def update_loop(self) -> None:
        self.figure.clear()
        if not self.profiles or self.speed_combo.currentIndex() < 0:
            apply_figure_theme(self.figure)
            self.canvas.draw_idle()
            return
        profile = self.profiles[self.speed_combo.currentIndex()]
        axis = self.figure.add_subplot(111)
        axis.plot(profile.dq_rad_s[:, 0], profile.torque_nm[:, 0], color=COLORS.BLUE, label="Motor A")
        axis.plot(profile.dq_rad_s[:, 1], profile.torque_nm[:, 1], color=COLORS.AMBER, label="Motor B")
        axis.set_xlabel("Angular velocity (rad/s)")
        axis.set_ylabel("Required torque (Nm)")
        axis.grid(True, alpha=0.35)
        axis.legend()
        apply_figure_theme(self.figure)
        self.canvas.draw_idle()


def format_buckling_sf(peak_compression_n: float, buckling_sf: float) -> str:
    """Avoid enormous finite reciprocals when the links carry no compression."""
    if float(peak_compression_n) <= 1e-6:
        return "N/A (no compression)"
    if float(buckling_sf) > 1e5:
        return "> 1000"
    return f"{float(buckling_sf):.3f}"


class CADExportDialog(QDialog):
    """Modal dialog for choosing CAD export scope and format (STEP or STL)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export CAD (STL / STEP)")
        self.setModal(True)
        self.setMinimumWidth(480)

        scope_group = QGroupBox("Export Scope")
        scope_layout = QVBoxLayout(scope_group)
        self.scope_links_radio = QRadioButton("Printable Links Only (Link A && Link B)")
        self.scope_full_radio = QRadioButton("Full 3D Assembly (current pose, Z-stacked)")
        self.scope_full_radio.setChecked(True)
        self.include_fasteners_checkbox = QCheckBox("Include bearings, spacers && fasteners")
        self.include_fasteners_checkbox.setChecked(True)
        self.include_fasteners_checkbox.setContentsMargins(20, 0, 0, 0)
        scope_layout.addWidget(self.scope_links_radio)
        scope_layout.addWidget(self.scope_full_radio)
        fastener_row = QHBoxLayout()
        fastener_row.setContentsMargins(22, 0, 0, 0)
        fastener_row.addWidget(self.include_fasteners_checkbox)
        scope_layout.addLayout(fastener_row)

        format_group = QGroupBox("File Format")
        format_layout = QVBoxLayout(format_group)
        self.format_step_radio = QRadioButton(
            "STEP Assembly (.step) — Recommended for SolidWorks (movable separate parts)"
        )
        self.format_stl_zip_radio = QRadioButton(
            "STL Separate Parts (.zip) — Individual .stl per part"
        )
        self.format_stl_merged_radio = QRadioButton(
            "STL Single Merged Mesh (.stl) — Combined mesh"
        )
        self.format_step_radio.setChecked(True)
        format_layout.addWidget(self.format_step_radio)
        format_layout.addWidget(self.format_stl_zip_radio)
        format_layout.addWidget(self.format_stl_merged_radio)

        self.also_export_sketch_checkbox = QCheckBox(
            "Also export SolidWorks path sketch (.dxf)"
        )
        self.also_export_sketch_checkbox.setChecked(False)

        self.hint_label = QLabel(
            "Use STEP (.step) for SolidWorks so each link imports as a separate "
            "solid part with true cylindrical holes for mating."
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(
            f"background-color: {COLORS.INFO_BACKGROUND}; color: {COLORS.INFO}; "
            f"border: 1px solid {COLORS.BORDER}; border-radius: 4px; padding: 8px;"
        )

        self.export_button = QPushButton("Export...")
        self.export_button.setDefault(True)
        self.cancel_button = QPushButton("Cancel")
        self.export_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.export_button)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(scope_group)
        layout.addWidget(format_group)
        layout.addWidget(self.also_export_sketch_checkbox)
        layout.addWidget(self.hint_label)
        layout.addLayout(buttons)

        self.scope_links_radio.toggled.connect(self._sync_controls)
        self.scope_full_radio.toggled.connect(self._sync_controls)
        self._sync_controls()

    def _sync_controls(self) -> None:
        self.include_fasteners_checkbox.setEnabled(self.scope_full_radio.isChecked())

    def selected_scope(self) -> str:
        if self.scope_links_radio.isChecked():
            return CAD_SCOPE_LINKS_ONLY
        return CAD_SCOPE_FULL_ASSEMBLY

    def selected_format(self) -> str:
        if self.format_step_radio.isChecked():
            return CAD_FORMAT_STEP
        if self.format_stl_zip_radio.isChecked():
            return CAD_FORMAT_STL_ZIP
        return CAD_FORMAT_STL_MERGED

    def include_fasteners(self) -> bool:
        return bool(
            self.scope_full_radio.isChecked()
            and self.include_fasteners_checkbox.isChecked()
        )

    def also_export_sketch(self) -> bool:
        return bool(self.also_export_sketch_checkbox.isChecked())

    def default_filename(self) -> str:
        stem = (
            "five_bar_leg_links"
            if self.selected_scope() == CAD_SCOPE_LINKS_ONLY
            else "five_bar_leg_assembly"
        )
        fmt = self.selected_format()
        if fmt == CAD_FORMAT_STEP:
            return f"{stem}.step"
        if fmt == CAD_FORMAT_STL_ZIP:
            return f"{stem}_stl_parts.zip"
        return f"{stem}.stl"

    def file_filter(self) -> str:
        fmt = self.selected_format()
        if fmt == CAD_FORMAT_STEP:
            return "STEP Assembly (*.step *.stp)"
        if fmt == CAD_FORMAT_STL_ZIP:
            return "STL Separate Parts Archive (*.zip)"
        return "STL Mesh (*.stl)"


class SolidWorksSketchExportDialog(QDialog):
    """Modal dialog for exporting target foot paths as a SolidWorks 2D DXF sketch."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        selected_path_name: str = "Path",
        checked_count: int = 1,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export SolidWorks Sketch (.dxf)")
        self.setModal(True)
        self.setMinimumWidth(500)
        self._selected_path_name = selected_path_name or "Path"
        self._checked_count = max(0, int(checked_count))

        scope_group = QGroupBox("Path Scope")
        scope_layout = QVBoxLayout(scope_group)
        self.scope_selected_radio = QRadioButton(
            f"Selected path only ({self._selected_path_name})"
        )
        self.scope_checked_radio = QRadioButton(
            f"All checked target paths ({self._checked_count})"
        )
        self.scope_selected_radio.setChecked(True)
        self.scope_checked_radio.setEnabled(self._checked_count > 0)
        scope_layout.addWidget(self.scope_selected_radio)
        scope_layout.addWidget(self.scope_checked_radio)

        detail_group = QGroupBox("Sketch Curve Detail")
        detail_layout = QVBoxLayout(detail_group)
        self.detail_simplified_radio = QRadioButton(
            "Simplified — SolidWorks-friendly (0.25 mm tol, fewer points)"
        )
        self.detail_coarse_radio = QRadioButton(
            "Coarse — Minimal points (0.75 mm tol)"
        )
        self.detail_exact_radio = QRadioButton(
            "Exact — Original path vertices (no simplification)"
        )
        self.detail_simplified_radio.setChecked(True)
        detail_layout.addWidget(self.detail_simplified_radio)
        detail_layout.addWidget(self.detail_coarse_radio)
        detail_layout.addWidget(self.detail_exact_radio)

        self.include_references_checkbox = QCheckBox(
            "Include reference geometry (Motors A/B, Ground y=0, Packaging Box)"
        )
        self.include_references_checkbox.setChecked(True)

        self.hint_label = QLabel(
            "Exports a lightweight AutoCAD R12 DXF in millimetres with separate layers. "
            "In SolidWorks: Insert → DXF/DWG (mm) on the Front Plane."
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(
            f"background-color: {COLORS.INFO_BACKGROUND}; color: {COLORS.INFO}; "
            f"border: 1px solid {COLORS.BORDER}; border-radius: 4px; padding: 8px;"
        )

        self.export_button = QPushButton("Export...")
        self.export_button.setDefault(True)
        self.cancel_button = QPushButton("Cancel")
        self.export_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.export_button)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(scope_group)
        layout.addWidget(detail_group)
        layout.addWidget(self.include_references_checkbox)
        layout.addWidget(self.hint_label)
        layout.addLayout(buttons)

    def selected_scope(self) -> str:
        if self.scope_checked_radio.isChecked() and self._checked_count > 0:
            return SKETCH_SCOPE_CHECKED
        return SKETCH_SCOPE_SELECTED

    def simplify_tolerance_mm(self) -> float | None:
        if self.detail_simplified_radio.isChecked():
            return DEFAULT_SIMPLIFY_TOLERANCE_MM
        if self.detail_coarse_radio.isChecked():
            return COARSE_SIMPLIFY_TOLERANCE_MM
        return None

    def include_references(self) -> bool:
        return bool(self.include_references_checkbox.isChecked())

    def default_filename(self) -> str:
        if self.selected_scope() == SKETCH_SCOPE_CHECKED:
            stem = "target_paths"
        else:
            suffix = sanitize_dxf_layer_suffix(self._selected_path_name).lower()
            stem = suffix or "target_path"
        return f"{stem}.dxf"

    def file_filter(self) -> str:
        return "SolidWorks 2D Sketch (*.dxf)"


class ExportPanel(QWidget):
    motor_export_requested = Signal()
    stl_export_requested = Signal()
    sketch_export_requested = Signal()
    project_export_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.capacity_form = QFormLayout()
        self.capacity_form.setContentsMargins(6, 4, 6, 4)
        self.capacity_form.setSpacing(3)
        self.capacity_labels = {}
        self.structural_warning = QLabel()
        self.structural_warning.setWordWrap(True)
        set_status(self.structural_warning, "warning")
        self.structural_warning.setVisible(False)
        capacity_widget = QGroupBox("Structural Load Capacity")
        capacity_layout = QVBoxLayout(capacity_widget)
        capacity_layout.setContentsMargins(0, 0, 0, 0)
        capacity_layout.setSpacing(4)
        capacity_layout.addWidget(self.structural_warning)
        capacity_layout.addLayout(self.capacity_form)
        capacity_layout.addStretch(1)

        self.bom_table = QTableWidget(0, 4)
        self.bom_table.setHorizontalHeaderLabels(("Category", "Item", "Description", "Quantity"))
        self.bom_table.verticalHeader().setVisible(False)
        self.bom_table.setAlternatingRowColors(True)
        self.z_stack = QLabel("Z-stack: not evaluated")
        self.z_stack.setWordWrap(True)
        bom_widget = QGroupBox("Assembly BOM")
        bom_layout = QVBoxLayout(bom_widget)
        bom_layout.setContentsMargins(6, 4, 6, 4)
        bom_layout.addWidget(self.bom_table, 1)
        bom_layout.addWidget(self.z_stack)
        self.top_splitter = QSplitter(Qt.Horizontal)
        self.top_splitter.addWidget(capacity_widget)
        self.top_splitter.addWidget(bom_widget)
        self.top_splitter.setStretchFactor(0, 1)
        self.top_splitter.setStretchFactor(1, 1)
        self.top_splitter.setSizes((500, 500))

        motor_button = QPushButton("Export Motor Control (CSV/JSON)")
        stl_button = QPushButton("Export CAD (STL / STEP)...")
        stl_button.setToolTip(
            "Export printable links or the full Z-stacked 3D assembly as STEP (.step) for SolidWorks or STL (.stl / .zip)."
        )
        sketch_button = QPushButton("Export Sketch (.dxf)...")
        sketch_button.setToolTip(
            "Export the selected or checked target foot path as a lightweight AutoCAD R12 DXF 2D sketch for SolidWorks."
        )
        project_button = QPushButton("Export Project (.json)")
        motor_button.clicked.connect(self.motor_export_requested)
        stl_button.clicked.connect(self.stl_export_requested)
        sketch_button.clicked.connect(self.sketch_export_requested)
        project_button.clicked.connect(self.project_export_requested)
        self.motor_export_button = motor_button
        self.stl_export_button = stl_button
        self.cad_export_button = stl_button
        self.sketch_export_button = sketch_button
        self.project_export_button = project_button
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(motor_button)
        buttons.addWidget(stl_button)
        buttons.addWidget(sketch_button)
        buttons.addWidget(project_button)

        self.simulator = AssemblySimulatorPanel()
        # Convenient public aliases for automation and tests.
        self.assembly_view = self.simulator.assembly_view
        self.telemetry_panel = self.simulator.telemetry_panel
        self.play_pause_button = self.simulator.play_pause_button
        self.speed_profile_combo = self.simulator.speed_profile_combo
        self.speed_combo = self.speed_profile_combo
        self.pose_slider = self.simulator.pose_slider
        self.simulation_timer = self.simulator.simulation_timer

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.top_splitter, 3)
        layout.addLayout(buttons, 0)
        layout.addWidget(self.simulator, 7)

    def clear_structural(self, message: str | None = None) -> None:
        for label in self.capacity_labels.values():
            label.setText("—")
        self.bom_table.setRowCount(0)
        self.z_stack.setText("Z-stack: not evaluated")
        if message:
            self.structural_warning.setText(message)
            self.structural_warning.setVisible(True)
        else:
            self.structural_warning.setText("")
            self.structural_warning.setVisible(False)

    def set_structural(self, report: StructuralReport) -> None:
        self.structural_warning.setText("")
        self.structural_warning.setVisible(False)
        peak_compression = max(report.peak_compression_n.values())
        buckling_sf = min(report.safety_factors["buckling_a_sf"], report.safety_factors["buckling_b_sf"])
        if (
            report.load_mode == "range"
            and report.load_min_n is not None
            and report.load_max_n is not None
        ):
            applied_load_text = (
                f"{report.design_stance_load_n:.2f} N "
                f"(Range {report.load_min_n:.2f}–{report.load_max_n:.2f} N; governing max)"
            )
        else:
            applied_load_text = f"{report.design_stance_load_n:.2f} N"
        if report.auto_sized:
            thickness_text = f"{report.thickness_mm:.1f} mm (Auto-sized)"
        elif report.recommended_thickness_mm is not None:
            thickness_text = (
                f"{report.thickness_mm:.1f} mm "
                f"(Manual; recommended: {report.recommended_thickness_mm:.1f} mm)"
            )
        elif report.sizing_limit_reason == "pin_shear":
            thickness_text = (
                f"{report.thickness_mm:.1f} mm (Manual; pin shear limits SF regardless of thickness)"
            )
        else:
            thickness_text = f"{report.thickness_mm:.1f} mm (Manual; recommended: >200.0 mm)"
        governing_mode = governing_failure_mode(report.safety_factors)
        overall_sf_text = (
            f"{report.overall_safety_factor:.3f} ({governing_mode})"
            if governing_mode is not None
            else f"{report.overall_safety_factor:.3f}"
        )
        values = (
            ("Applied design load", applied_load_text),
            ("Link thickness", thickness_text),
            ("Stance load capacity", f"{report.stance_load_capacity_n:.2f} N"),
            ("Landing load capacity", f"{report.landing_load_capacity_n:.2f} N"),
            ("Peak tension", f"{max(report.peak_tension_n.values()):.2f} N"),
            ("Peak compression", f"{peak_compression:.2f} N"),
            ("Peak pin shear", f"{max(report.pin_shear_mpa.values()):.3f} MPa"),
            ("Hole bearing stress", f"{report.hole_bearing_mpa:.3f} MPa"),
            ("Proximal bending stress", f"{report.proximal_bending_mpa:.3f} MPa"),
            ("Euler buckling SF", format_buckling_sf(peak_compression, buckling_sf)),
            ("Overall safety factor", overall_sf_text),
        )
        for name, value in values:
            if name not in self.capacity_labels:
                self.capacity_labels[name] = QLabel()
                self.capacity_form.addRow(name, self.capacity_labels[name])
            self.capacity_labels[name].setText(value)
        self.bom_table.setRowCount(len(report.bom.items))
        for row, item in enumerate(report.bom.items):
            for column, value in enumerate((item.category, item.item_id, item.description, str(item.quantity))):
                self.bom_table.setItem(row, column, QTableWidgetItem(value))
        self.bom_table.resizeColumnsToContents()
        self.z_stack.setText("Z-stack: " + report.bom.z_stack)

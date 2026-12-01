"""Diagnostic, measurement, structural, and export workspace panels."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from leg_studio_v2.core.types import VIOLATION_KEYS
from leg_studio_v2.engineering.motor_control import MotorControlProfile
from leg_studio_v2.engineering.structural import StructuralReport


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
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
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
            self.canvas.draw_idle()
            return
        progress = np.linspace(0.0, 1.0, report.n_samples)
        self.mu1_ax.plot(progress, report.mu1, color="#2563eb", label="mu1")
        self.mu1_ax.axhline(self.mu1_min, color="red", ls="--", lw=1.2, label="mu1_min")
        self.mu1_ax.set_ylabel("mu1")
        self.mu1_ax.legend(loc="upper right")
        self.mu2_ax.plot(progress, report.mu2, color="#7c3aed", label="mu2")
        self.mu2_ax.axhline(self.mu2_min, color="red", ls="--", lw=1.2, label="mu2_min")
        self.mu2_ax.set_ylabel("mu2")
        self.mu2_ax.set_xlabel("Path progress")
        self.mu2_ax.legend(loc="upper right")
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
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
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
            self.canvas.draw_idle()
            return
        values = [float(report.violations.get(name, 0.0)) for name in VIOLATION_KEYS]
        self.axis.bar(VIOLATION_KEYS, values, color="#dc2626", edgecolor="#991b1b", linewidth=0.6)
        self.axis.set_title("Violation terms")
        self.axis.set_ylabel("Violation magnitude")
        self.axis.tick_params(axis="x", rotation=35)
        self.axis.grid(True, axis="y", alpha=0.25)
        self.packaging_summary.setText(
            f"Box-wall violations: {report.box_wall_violation_count} | "
            f"Max overshoot: {report.max_box_wall_overshoot_mm:.2f} mm"
        )
        self.canvas.draw_idle()


# Prompt 5 import compatibility; the application now places MarginsPanel and
# ViolationsPanel on separate tabs.
DiagnosticsPanel = MarginsPanel


class MeasurementsPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.metrics = QTableWidget(0, 2)
        self.metrics.setHorizontalHeaderLabels(("Measurement", "Value"))
        self.speed_table = QTableWidget(0, 6)
        self.speed_table.setHorizontalHeaderLabels(
            ("Speed", "Peak tau A", "RMS tau A", "Peak RPM A", "Peak tau B", "Peak RPM B")
        )
        self.speed_combo = QComboBox()
        self.figure = Figure(figsize=(6, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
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
            self.canvas.draw_idle()
            return
        profile = self.profiles[self.speed_combo.currentIndex()]
        axis = self.figure.add_subplot(111)
        axis.plot(profile.dq_rad_s[:, 0], profile.torque_nm[:, 0], label="Motor A")
        axis.plot(profile.dq_rad_s[:, 1], profile.torque_nm[:, 1], label="Motor B")
        axis.set_xlabel("Angular velocity (rad/s)")
        axis.set_ylabel("Required torque (Nm)")
        axis.grid(True, alpha=0.25)
        axis.legend()
        self.canvas.draw_idle()


class ExportPanel(QWidget):
    motor_export_requested = Signal()
    stl_export_requested = Signal()
    project_export_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.capacity_form = QFormLayout()
        self.capacity_labels = {}
        capacity_widget = QWidget()
        capacity_widget.setLayout(self.capacity_form)
        self.bom_table = QTableWidget(0, 4)
        self.bom_table.setHorizontalHeaderLabels(("Category", "Item", "Description", "Quantity"))
        self.z_stack = QLabel()
        self.z_stack.setWordWrap(True)
        motor_button = QPushButton("Export Motor Control (CSV/JSON)")
        stl_button = QPushButton("Export Printable Links (.stl)")
        project_button = QPushButton("Export Project (.json)")
        motor_button.clicked.connect(self.motor_export_requested)
        stl_button.clicked.connect(self.stl_export_requested)
        project_button.clicked.connect(self.project_export_requested)
        buttons = QHBoxLayout()
        buttons.addWidget(motor_button)
        buttons.addWidget(stl_button)
        buttons.addWidget(project_button)
        layout = QVBoxLayout(self)
        layout.addWidget(capacity_widget)
        layout.addWidget(self.bom_table)
        layout.addWidget(self.z_stack)
        layout.addLayout(buttons)
        layout.addStretch(1)

    def set_structural(self, report: StructuralReport) -> None:
        values = (
            ("Recommended thickness", f"{report.thickness_mm:.1f} mm"),
            ("Stance load capacity", f"{report.stance_load_capacity_n:.2f} N"),
            ("Landing load capacity", f"{report.landing_load_capacity_n:.2f} N"),
            ("Peak tension", f"{max(report.peak_tension_n.values()):.2f} N"),
            ("Peak compression", f"{max(report.peak_compression_n.values()):.2f} N"),
            ("Peak pin shear", f"{max(report.pin_shear_mpa.values()):.3f} MPa"),
            ("Hole bearing stress", f"{report.hole_bearing_mpa:.3f} MPa"),
            ("Euler buckling SF", f"{min(report.safety_factors['buckling_a_sf'], report.safety_factors['buckling_b_sf']):.3f}"),
            ("Overall safety factor", f"{report.overall_safety_factor:.3f}"),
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
        self.z_stack.setText("Z-stack: " + report.bom.z_stack)

"""Diagnostic, measurement, structural, and export workspace panels."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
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

from leg_studio_v2.core.evaluator import (
    FailedFrameRecord,
    ViolationDetail,
    VIOLATION_UNITS,
    export_failed_frames_csv,
    extract_failed_frames,
    extract_violation_details,
)
from leg_studio_v2.core.kinematics import TOL
from leg_studio_v2.core.types import VIOLATION_KEYS, EvalConfig
from leg_studio_v2.engineering.motor_control import MotorControlProfile
from leg_studio_v2.engineering.structural import StructuralReport, governing_failure_mode
from leg_studio_v2.ui.simulator import AssemblySimulatorPanel
from .theme import (
    COLORS,
    apply_figure_theme,
    configure_tab_widget,
    create_canvas,
    file_dialog_options,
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
        self.eval_config: EvalConfig | None = None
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
            self.eval_config = eval_config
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
    """Violation bar chart, units legend, worst-frame table, 2D snapshot, stepper, and CSV export."""

    jump_to_frame_requested = Signal(str, str, int)

    _LEGEND_TEXT = (
        "Violation units & meaning — "
        "reach: radial overshoot beyond a+b or inside |a−b| (mm)  |  "
        "margin: shortfall below μ₁,min or μ₂,min (dimensionless)  |  "
        "box_wall: overshoot outside packaging wall margin (mm)  |  "
        "knee_above_foot: knee dipping below foot elevation (mm)  |  "
        "continuity: branch/angle jump exceeding step limit (deg)  |  "
        "limits: joint angle outside allowed range (deg)  |  "
        "residual / degenerate / bounds / mode: solver & geometry checks"
    )

    # Fixed subplot rectangles (no tight_layout) prevent cumulative axes shrinkage on redraws.
    _BAR_SUBPLOT_RECT = {"left": 0.13, "right": 0.97, "top": 0.90, "bottom": 0.28}
    _POSE_SUBPLOT_RECT = {"left": 0.15, "right": 0.96, "top": 0.90, "bottom": 0.14}

    def __init__(self) -> None:
        super().__init__()
        self.violation_details: list[ViolationDetail] = []
        self.failed_frames: list[FailedFrameRecord] = []
        self._active_detail_index: int = 0
        self._active_violation_filter: str | None = None
        self._failed_cursor: int = 0

        self.figure = Figure(figsize=(7.5, 4.5), layout="none")
        self.figure.subplots_adjust(**self._BAR_SUBPLOT_RECT)
        self.canvas = create_canvas(self.figure)
        self.toolbar = StudioNavigationToolbar(self.canvas, self)
        theme_navigation_toolbar(self.toolbar)
        self.axis = self.figure.add_subplot(111)

        self.snapshot_figure = Figure(figsize=(5.5, 4.5), layout="none")
        self.snapshot_figure.subplots_adjust(**self._POSE_SUBPLOT_RECT)
        self.snapshot_canvas = create_canvas(self.snapshot_figure)
        self.snapshot_axis = self.snapshot_figure.add_subplot(111)
        self.ax_pose = self.snapshot_axis

        self.packaging_summary = QLabel("Box-wall violations: not evaluated")
        self.violation_legend_label = QLabel(self._LEGEND_TEXT)
        self.violation_legend_label.setWordWrap(True)
        set_status(self.violation_legend_label, "info")

        self.jump_button = QPushButton("Show Worst Frame in Design && Motion")
        self.jump_button.setEnabled(False)
        self.jump_button.setToolTip(
            "Switch to Design & Motion tab and jump the pose slider to the currently inspected failed frame."
        )
        self.jump_button.clicked.connect(self._emit_jump_for_selected)
        self.controls.addWidget(self.jump_button)

        self.export_csv_button = QPushButton("Export Failed Frames (.csv)")
        self.export_csv_button.setEnabled(False)
        self.export_csv_button.setToolTip(
            "Export only the failing frames and their per-frame quantitative violation metrics to a UTF-8 CSV."
        )
        self.export_csv_button.clicked.connect(self._export_failed_frames_dialog)
        self.controls.addWidget(self.export_csv_button)

        # Compact failed-frame stepper controls above the 2D violation pose snapshot.
        self.prev_failed_button = QPushButton("Prev Failed")
        self.prev_failed_button.setEnabled(False)
        self.prev_failed_button.clicked.connect(self.step_prev_failed)
        self.next_failed_button = QPushButton("Next Failed")
        self.next_failed_button.setEnabled(False)
        self.next_failed_button.clicked.connect(self.step_next_failed)
        self.stepper_status_label = QLabel("0 failed frames — Feasible")
        self.stepper_status_label.setWordWrap(True)
        set_status(self.stepper_status_label, "muted")

        stepper_bar = QHBoxLayout()
        stepper_bar.setContentsMargins(0, 0, 0, 0)
        stepper_bar.setSpacing(6)
        stepper_bar.addWidget(self.prev_failed_button)
        stepper_bar.addWidget(self.next_failed_button)
        stepper_bar.addWidget(self.stepper_status_label, 1)

        self.details_table = QTableWidget(0, 5)
        self.details_table.setHorizontalHeaderLabels(
            (
                "Violation Type",
                "Max Magnitude",
                "Failed Frames",
                "Worst Frame #",
                "Foot Point (x, y) mm",
            )
        )
        self.details_table.verticalHeader().setVisible(False)
        self.details_table.setAlternatingRowColors(True)
        self.details_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.details_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.details_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.details_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.details_table.cellClicked.connect(self._on_detail_row_clicked)
        self.details_table.cellDoubleClicked.connect(self._on_detail_row_double_clicked)

        chart_box = QWidget()
        chart_layout = QVBoxLayout(chart_box)
        chart_layout.setContentsMargins(0, 0, 0, 0)
        chart_layout.addWidget(self.toolbar)
        chart_layout.addWidget(self.canvas, 1)

        pose_box = QWidget()
        pose_layout = QVBoxLayout(pose_box)
        pose_layout.setContentsMargins(0, 0, 0, 0)
        pose_layout.setSpacing(4)
        pose_layout.addLayout(stepper_bar)
        pose_layout.addWidget(self.snapshot_canvas, 1)

        self.charts_splitter = QSplitter(Qt.Horizontal)
        self.charts_splitter.addWidget(chart_box)
        self.charts_splitter.addWidget(pose_box)
        self.charts_splitter.setStretchFactor(0, 52)
        self.charts_splitter.setStretchFactor(1, 44)
        self.charts_splitter.setSizes((540, 460))

        self.main_splitter = QSplitter(Qt.Vertical)
        self.main_splitter.addWidget(self.charts_splitter)
        self.main_splitter.addWidget(self.details_table)
        self.main_splitter.setStretchFactor(0, 68)
        self.main_splitter.setStretchFactor(1, 32)
        self.main_splitter.setSizes((460, 190))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(self.controls)
        layout.addWidget(self.packaging_summary)
        layout.addWidget(self.violation_legend_label)
        layout.addWidget(self.main_splitter, 1)
        self.update_plot()

    def current_failed_frame(self) -> FailedFrameRecord | None:
        if not self.failed_frames:
            return None
        idx = int(np.clip(self._failed_cursor, 0, len(self.failed_frames) - 1))
        return self.failed_frames[idx]

    def _refresh_failed_frames(self, violation_type: str | None, jump_to_frame: int | None = None) -> None:
        result = self.results.get(self.goal_combo.currentText())
        report = self._selected_report()
        self._active_violation_filter = violation_type
        if result is None or report is None:
            self.failed_frames = []
            self._failed_cursor = 0
        else:
            config = self.eval_config or EvalConfig()
            self.failed_frames = extract_failed_frames(
                result.params, report, config, violation_type=violation_type
            )
            self._failed_cursor = 0
            if jump_to_frame is not None and self.failed_frames:
                for idx, rec in enumerate(self.failed_frames):
                    if rec.frame_index == jump_to_frame:
                        self._failed_cursor = idx
                        break
        has_failed = bool(self.failed_frames)
        self.prev_failed_button.setEnabled(has_failed)
        self.next_failed_button.setEnabled(has_failed)
        self.export_csv_button.setEnabled(has_failed)
        self.jump_button.setEnabled(has_failed or bool(self.violation_details))
        self._update_stepper_readout()

    @staticmethod
    def _format_record_summary(rec: FailedFrameRecord, focus_key: str | None = None) -> str:
        key = focus_key if (focus_key and focus_key in rec.term_magnitudes) else None
        if key is None:
            if rec.violation_types:
                key = rec.violation_types[0]
            else:
                return f"Frame #{rec.frame_index}"
        mag = rec.term_magnitudes.get(key, 0.0)
        unit = VIOLATION_UNITS.get(key, "")
        if unit == "frames":
            mag_str = f"{int(round(mag))} frame"
        elif unit:
            mag_str = f"+{mag:.3f} {unit}"
        else:
            mag_str = f"+{mag:.4f}"
        return f"Frame #{rec.frame_index} — {key} {mag_str}"

    def _update_stepper_readout(self) -> None:
        report = self._selected_report()
        if report is None:
            self.stepper_status_label.setText("No evaluated path")
            set_status(self.stepper_status_label, "muted")
            return
        if not self.failed_frames:
            self.stepper_status_label.setText("0 failed frames — Feasible")
            set_status(self.stepper_status_label, "success")
            return
        rec = self.current_failed_frame()
        assert rec is not None
        summary = self._format_record_summary(rec, self._active_violation_filter)
        self.stepper_status_label.setText(
            f"Failed {self._failed_cursor + 1} / {len(self.failed_frames)} ({summary})"
        )
        set_status(self.stepper_status_label, "error")

    def step_prev_failed(self) -> None:
        if not self.failed_frames:
            return
        self._failed_cursor = (self._failed_cursor - 1) % len(self.failed_frames)
        self._update_stepper_readout()
        self._draw_snapshot()

    def step_next_failed(self) -> None:
        if not self.failed_frames:
            return
        self._failed_cursor = (self._failed_cursor + 1) % len(self.failed_frames)
        self._update_stepper_readout()
        self._draw_snapshot()

    def _on_detail_row_clicked(self, row: int, _column: int) -> None:
        if 0 <= row < len(self.violation_details):
            self._active_detail_index = row
            detail = self.violation_details[row]
            self._refresh_failed_frames(detail.key, jump_to_frame=detail.worst_frame)
            self._draw_snapshot()

    def _on_detail_row_double_clicked(self, row: int, _column: int) -> None:
        if 0 <= row < len(self.violation_details):
            self._active_detail_index = row
            detail = self.violation_details[row]
            self._refresh_failed_frames(detail.key, jump_to_frame=detail.worst_frame)
            self._draw_snapshot()
            self._emit_jump_for_selected()

    def _emit_jump_for_selected(self) -> None:
        rec = self.current_failed_frame()
        if rec is not None:
            target_frame = int(rec.frame_index)
        elif self.violation_details:
            idx = int(np.clip(self._active_detail_index, 0, len(self.violation_details) - 1))
            target_frame = int(self.violation_details[idx].worst_frame)
        else:
            return
        goal = self.goal_combo.currentText()
        path_name = self.path_combo.currentText()
        self.jump_to_frame_requested.emit(goal, path_name, target_frame)

    def export_failed_frames_to_csv(self, output_path: str) -> int:
        """Write the currently active failed-frame list to a UTF-8 CSV file."""
        return export_failed_frames_csv(output_path, self.failed_frames)

    def _export_failed_frames_dialog(self) -> None:
        if not self.failed_frames:
            return
        goal = (self.goal_combo.currentText() or "goal").replace(" ", "_")
        path_name = (self.path_combo.currentText() or "path").replace(" ", "_")
        suffix = f"_{self._active_violation_filter}" if self._active_violation_filter else ""
        default_name = f"failed_frames_{goal}_{path_name}{suffix}.csv"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Failed Frames (.csv)",
            default_name,
            "CSV Files (*.csv);;All Files (*)",
            options=file_dialog_options(),
        )
        if not file_path:
            return
        try:
            written = self.export_failed_frames_to_csv(file_path)
        except OSError as exc:
            QMessageBox.critical(self, "CSV Export Failed", f"Could not write CSV file:\n{exc}")
            return
        QMessageBox.information(
            self,
            "CSV Export Complete",
            f"Exported {written} failed frame(s) to:\n{file_path}",
        )

    def _compute_pose_bounds(
        self,
        box,
        params,
        samples: np.ndarray,
        pose_points: list[np.ndarray],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Compute explicit, equal-aspect-safe (xlim, ylim) from box + path + mechanism envelope."""
        xs: list[float] = [float(box.x_min), float(box.x_max), float(params.base_left[0]), float(params.base_right[0])]
        ys: list[float] = [float(box.y_min), float(box.y_max), float(params.base_left[1]), float(params.base_right[1])]

        if samples.size:
            finite_s = samples[np.all(np.isfinite(samples), axis=1)]
            if finite_s.size:
                xs.extend((float(np.min(finite_s[:, 0])), float(np.max(finite_s[:, 0]))))
                ys.extend((float(np.min(finite_s[:, 1])), float(np.max(finite_s[:, 1]))))

        for pt in pose_points:
            arr = np.asarray(pt, dtype=float).reshape(-1)
            if arr.size == 2 and np.all(np.isfinite(arr)):
                xs.append(float(arr[0]))
                ys.append(float(arr[1]))

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        dx = max(x_max - x_min, float(box.width_mm), 10.0)
        dy = max(y_max - y_min, float(box.height_mm), 10.0)
        pad_x = 0.12 * dx
        pad_y = 0.12 * dy
        x_lo, x_hi = x_min - pad_x, x_max + pad_x
        y_lo, y_hi = y_min - pad_y, y_max + pad_y

        # Expand the shorter axis around its center to match the fixed subplot's pixel
        # aspect ratio so set_aspect("equal", adjustable="box") keeps axes geometry constant.
        fig_w, fig_h = self.snapshot_figure.get_size_inches()
        sub_w = self._POSE_SUBPLOT_RECT["right"] - self._POSE_SUBPLOT_RECT["left"]
        sub_h = self._POSE_SUBPLOT_RECT["top"] - self._POSE_SUBPLOT_RECT["bottom"]
        box_aspect = max(0.25, min(4.0, (fig_w * sub_w) / max(1e-6, fig_h * sub_h)))

        span_x = x_hi - x_lo
        span_y = y_hi - y_lo
        cx = 0.5 * (x_lo + x_hi)
        cy = 0.5 * (y_lo + y_hi)
        if span_x / max(span_y, 1e-6) < box_aspect:
            span_x = span_y * box_aspect
        else:
            span_y = span_x / box_aspect

        # Safety cap: keep ylim bounded relative to the packaging box + envelope.
        max_span_y = max(2.8 * float(box.height_mm), 1.5 * dy)
        if span_y > max_span_y:
            span_y = max_span_y
            span_x = span_y * box_aspect

        return (cx - 0.5 * span_x, cx + 0.5 * span_x), (cy - 0.5 * span_y, cy + 0.5 * span_y)

    def _draw_snapshot(self) -> None:
        ax = self.snapshot_axis
        ax.clear()
        self.snapshot_figure.subplots_adjust(**self._POSE_SUBPLOT_RECT)
        result = self.results.get(self.goal_combo.currentText())
        report = self._selected_report()
        if result is None or report is None or report.n_samples == 0:
            ax.set_title("2D Violation Pose Snapshot")
            ax.text(0.5, 0.5, "No evaluated path", ha="center", va="center", transform=ax.transAxes)
            ax.set_xlim(-150.0, 150.0)
            ax.set_ylim(-20.0, 260.0)
            ax.set_aspect("equal", adjustable="box")
            apply_figure_theme(self.snapshot_figure)
            self.snapshot_canvas.draw_idle()
            return

        params = result.params
        config = self.eval_config or EvalConfig()
        box = config.packaging_box
        samples = np.asarray(report.p_target, dtype=float)
        closed_pts = np.vstack((samples, samples[:1]))

        # Packaging box outer wall and inner clearance boundary
        bx = [box.x_min, box.x_max, box.x_max, box.x_min, box.x_min]
        by = [box.y_min, box.y_min, box.y_max, box.y_max, box.y_min]
        ax.plot(bx, by, color=COLORS.MUTED, lw=1.2, ls="-", label="Packaging box")
        cx0, cx1, cy0, cy1 = box.clearance_bounds
        ax.plot(
            [cx0, cx0, cx1, cx1],
            [cy0, cy1, cy1, cy0],
            color=COLORS.ERROR,
            lw=0.9,
            ls="--",
            alpha=0.75,
            label="Wall margin",
        )
        ax.plot(closed_pts[:, 0], closed_pts[:, 1], color=COLORS.BLUE, lw=1.5, label="Target path")

        rec = self.current_failed_frame()
        detail = (
            self.violation_details[int(np.clip(self._active_detail_index, 0, len(self.violation_details) - 1))]
            if self.violation_details
            else None
        )
        target_frame = rec.frame_index if rec is not None else (detail.worst_frame if detail is not None else 0)

        # Choose mechanism pose at target_frame or nearest valid frame if IK failed
        valid_indices = np.flatnonzero(report.valid)
        pose_frame: int | None = None
        pose_fallback = False
        if 0 <= target_frame < report.n_samples and bool(report.valid[target_frame]):
            pose_frame = target_frame
        elif valid_indices.size > 0:
            nearest = int(valid_indices[np.argmin(np.abs(valid_indices - target_frame))])
            pose_frame = nearest
            pose_fallback = True

        ma = params.base_left
        mb = params.base_right
        ax.scatter([ma[0], mb[0]], [ma[1], mb[1]], color=COLORS.TEXT, s=28, zorder=6)

        pose_points: list[np.ndarray] = []
        if pose_frame is not None:
            kl = report.knee_left[pose_frame]
            kr = report.knee_right[pose_frame]
            fp = report.p[pose_frame] if np.all(np.isfinite(report.p[pose_frame])) else samples[pose_frame]
            pose_points.extend((kl, kr, fp))
            ls_link = "--" if pose_fallback else "-"
            link_alpha = 0.45 if pose_fallback else 1.0
            ax.plot(
                [ma[0], kl[0], fp[0]],
                [ma[1], kl[1], fp[1]],
                color=COLORS.BLUE,
                lw=2.0,
                ls=ls_link,
                alpha=link_alpha,
                zorder=4,
            )
            ax.plot(
                [mb[0], kr[0], fp[0]],
                [mb[1], kr[1], fp[1]],
                color=COLORS.AMBER,
                lw=2.0,
                ls=ls_link,
                alpha=link_alpha,
                zorder=4,
            )
            ax.scatter([kl[0], kr[0]], [kl[1], kr[1]], color=COLORS.TEXT, s=20, alpha=link_alpha, zorder=5)

        if rec is not None:
            fx, fy = rec.target_x_mm, rec.target_y_mm
            is_reach_fail = ("reach" in rec.violation_types) or pose_fallback

            if is_reach_fail:
                # Plot unreachable target point as a red 'x' and draw limiting reach circle(s).
                ax.scatter(
                    [fx],
                    [fy],
                    marker="x",
                    s=115,
                    color=COLORS.ERROR,
                    linewidths=2.2,
                    zorder=8,
                )
                r_max = params.a + params.b
                r_min = abs(params.a - params.b)
                for motor in (ma, mb):
                    dist = float(np.hypot(fx - motor[0], fy - motor[1]))
                    if dist > r_max + TOL:
                        ax.add_patch(
                            Circle(
                                (float(motor[0]), float(motor[1])),
                                r_max,
                                fill=False,
                                edgecolor=COLORS.ERROR,
                                linestyle="--",
                                linewidth=1.1,
                                alpha=0.6,
                                clip_on=True,
                                zorder=3,
                            )
                        )
                    elif r_min > 0.0 and dist < r_min - TOL:
                        ax.add_patch(
                            Circle(
                                (float(motor[0]), float(motor[1])),
                                r_min,
                                fill=False,
                                edgecolor=COLORS.ERROR,
                                linestyle="--",
                                linewidth=1.1,
                                alpha=0.6,
                                clip_on=True,
                                zorder=3,
                            )
                        )
            else:
                # Valid IK pose: highlight violating joint(s) and foot point in red.
                violating_pts: list[tuple[float, float]] = []
                if "box_wall" in rec.violation_types and pose_frame is not None:
                    kl = report.knee_left[pose_frame]
                    kr = report.knee_right[pose_frame]
                    fp = report.p[pose_frame] if np.all(np.isfinite(report.p[pose_frame])) else samples[pose_frame]
                    for pt in (ma, mb, kl, kr, fp):
                        if np.all(np.isfinite(pt)) and (
                            pt[0] < cx0 - 1e-9 or pt[0] > cx1 + 1e-9 or pt[1] > cy1 + 1e-9
                        ):
                            violating_pts.append((float(pt[0]), float(pt[1])))
                if "knee_above_foot" in rec.violation_types and pose_frame is not None:
                    kl = report.knee_left[pose_frame]
                    kr = report.knee_right[pose_frame]
                    if np.all(np.isfinite(kl)) and kl[1] < fy + 1e-6:
                        violating_pts.append((float(kl[0]), float(kl[1])))
                    if np.all(np.isfinite(kr)) and kr[1] < fy + 1e-6:
                        violating_pts.append((float(kr[0]), float(kr[1])))
                if not violating_pts:
                    violating_pts.append((fx, fy))
                vx = [p[0] for p in violating_pts]
                vy = [p[1] for p in violating_pts]
                ax.scatter(
                    vx,
                    vy,
                    marker="o",
                    s=75,
                    color=COLORS.ERROR,
                    edgecolors="white",
                    linewidths=0.9,
                    zorder=8,
                )

            # Concise, clipped corner badge anchored in axes coordinates (never overflows).
            badge_key = (
                self._active_violation_filter
                if (self._active_violation_filter and self._active_violation_filter in rec.term_magnitudes)
                else (rec.violation_types[0] if rec.violation_types else "violation")
            )
            mag = rec.term_magnitudes.get(badge_key, 0.0)
            unit = VIOLATION_UNITS.get(badge_key, "")
            mag_str = (
                f"{int(round(mag))} fr"
                if unit == "frames"
                else (f"+{mag:.2f} {unit}" if unit else f"+{mag:.3f}")
            )
            badge_text = f"Frame #{rec.frame_index}\n{badge_key} {mag_str}"
            ax.text(
                0.02,
                0.97,
                badge_text,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8.0,
                fontweight="bold",
                color=COLORS.ERROR,
                clip_on=True,
                bbox={"boxstyle": "round,pad=0.25", "fc": COLORS.PANEL, "ec": COLORS.ERROR, "alpha": 0.90},
                zorder=9,
            )
            subtitle = " (nearest valid)" if pose_fallback else ""
            ax.set_title(f"Violation Pose: {badge_key}{subtitle}")
        else:
            ax.set_title("2D Pose Snapshot — Feasible (0 violations)")

        xlim, ylim = self._compute_pose_bounds(box, params, samples, pose_points)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.grid(True, alpha=0.25)
        apply_figure_theme(self.snapshot_figure)
        self.snapshot_canvas.draw_idle()

    def update_plot(self) -> None:
        self.axis.clear()
        self.figure.subplots_adjust(**self._BAR_SUBPLOT_RECT)
        report = self._selected_report()
        result = self.results.get(self.goal_combo.currentText())
        if report is None or result is None:
            self.violation_details = []
            self.failed_frames = []
            self._failed_cursor = 0
            self._active_violation_filter = None
            self.details_table.setRowCount(0)
            self.jump_button.setEnabled(False)
            self.export_csv_button.setEnabled(False)
            self.prev_failed_button.setEnabled(False)
            self.next_failed_button.setEnabled(False)
            self.packaging_summary.setText("Box-wall violations: not evaluated")
            self._update_stepper_readout()
            apply_figure_theme(self.figure)
            self.canvas.draw_idle()
            self._draw_snapshot()
            return
        x_pos = np.arange(len(VIOLATION_KEYS))
        values = [float(report.violations.get(name, 0.0)) for name in VIOLATION_KEYS]
        self.axis.bar(x_pos, values, color=COLORS.ERROR, edgecolor=COLORS.ERROR, linewidth=0.6)
        self.axis.set_title("Violation terms")
        self.axis.set_ylabel("Violation magnitude")
        self.axis.set_xticks(x_pos)
        self.axis.set_xticklabels(VIOLATION_KEYS, rotation=34, ha="right", rotation_mode="anchor")
        self.axis.grid(True, axis="y", alpha=0.25)
        self.packaging_summary.setText(
            f"Box-wall violations: {report.box_wall_violation_count} | "
            f"Max overshoot: {report.max_box_wall_overshoot_mm:.2f} mm"
        )
        apply_figure_theme(self.figure)
        self.canvas.draw_idle()

        config = self.eval_config or EvalConfig()
        self.violation_details = extract_violation_details(result.params, report, config)
        self._active_detail_index = 0
        self.details_table.setRowCount(len(self.violation_details))
        for row, detail in enumerate(self.violation_details):
            cells = (
                detail.key,
                detail.format_max(),
                f"{detail.failed_count} / {detail.total_frames}",
                str(detail.worst_frame),
                f"({detail.foot_xy[0]:.1f}, {detail.foot_xy[1]:.1f})",
            )
            for col, text in enumerate(cells):
                self.details_table.setItem(row, col, QTableWidgetItem(text))
        initial_frame = self.violation_details[0].worst_frame if self.violation_details else None
        self._refresh_failed_frames(None, jump_to_frame=initial_frame)
        if self.violation_details:
            self.details_table.selectRow(0)
        self._draw_snapshot()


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
        if report.pocket_cutout_enabled:
            if report.pocket_status == "applied":
                pocket_text = (
                    f"Mass saved: {report.pocket_mass_saved_g:.1f} g "
                    f"(-{report.pocket_mass_saved_pct:.0f}%)"
                )
            else:
                pocket_text = report.pocket_status or "Cutout skipped to preserve SF"
        else:
            pocket_text = "Off"
        values = (
            ("Applied design load", applied_load_text),
            ("Link width", f"{report.link_width_mm:.1f} mm"),
            ("Link thickness", thickness_text),
            ("Joint fastener", f"{report.fastener_size} (Ø{report.bore_diameter_mm:.1f} mm)"),
            ("Est. link mass", f"{report.link_mass_g:.1f} g"),
            ("Lightweight pocket", pocket_text),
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

"""Tab 6 — Design Comparison: side-by-side 2D kinematics & performance comparison (up to 4 designs)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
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

from leg_studio_v2.comparison import (
    COMPARISON_ROWS,
    ComparisonDesign,
    compute_trajectory,
    export_comparison_csv,
    load_design_for_comparison,
)
from leg_studio_v2.ui.theme import (
    COLORS,
    configure_canvas,
    current_theme,
    file_dialog_options,
    plot_font_size,
    set_status,
)

MAX_COMPARED_DESIGNS = 4
PLAYBACK_INTERVAL_MS = 50  # 20 FPS


@dataclass
class _SubplotArtists:
    """Persistent Matplotlib artists for one 2D comparison panel."""

    ax: object
    design: ComparisonDesign
    chassis: object
    bar_a_left: object
    bar_a_right: object
    bar_b_left: object
    bar_b_right: object
    joints: object
    foot: object
    dim_labels: dict[str, object]


class ComparisonCanvas2D(FigureCanvasQTAgg):
    """Adaptive 2D split-screen Matplotlib canvas (1x1, 1x2, or 2x2) with persistent artists."""

    def __init__(self, parent: QWidget | None = None) -> None:
        self.figure = Figure(figsize=(9.5, 5.8), constrained_layout=True)
        super().__init__(self.figure)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(380)
        self._designs: list[ComparisonDesign] = []
        self._panels: list[_SubplotArtists] = []
        self._layout_shape: tuple[int, int] = (1, 1)
        self._progress: float = 0.0
        self._show_dimensions: bool = True
        self._is_playing: bool = False
        configure_canvas(self)
        self.set_designs([])

    @property
    def layout_shape(self) -> tuple[int, int]:
        return self._layout_shape

    @property
    def active_panel_count(self) -> int:
        return len(self._panels)

    def set_designs(self, designs: list[ComparisonDesign]) -> None:
        self._designs = list(designs[:MAX_COMPARED_DESIGNS])
        self._rebuild_grid()

    def set_progress(self, progress: float) -> None:
        self._progress = max(0.0, min(1.0, float(progress)))
        self._update_poses()
        self.draw_idle()

    def set_show_dimensions(self, show: bool) -> None:
        self._show_dimensions = bool(show)
        self._update_poses()
        self.draw_idle()

    def set_playing(self, playing: bool) -> None:
        self._is_playing = bool(playing)
        self._update_poses()
        self.draw_idle()

    def retheme(self) -> None:
        self._rebuild_grid()

    def _rebuild_grid(self) -> None:
        self.figure.clear()
        self.figure.set_facecolor(COLORS.BASE)
        self._panels = []

        count = len(self._designs)
        if count == 0:
            self._layout_shape = (1, 1)
            ax = self.figure.add_subplot(1, 1, 1)
            self._style_axes(ax)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                "No designs selected for comparison.\n\n"
                "Click 'Add Current Design' or 'Import Design (.json)'\n"
                "and check up to 4 designs to compare side by side in 2D.",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=plot_font_size("title"),
                color=COLORS.MUTED,
            )
            self.draw_idle()
            return

        if count == 1:
            rows, cols = 1, 1
        elif count == 2:
            rows, cols = 1, 2
        else:
            rows, cols = 2, 2
        self._layout_shape = (rows, cols)

        for idx in range(rows * cols):
            ax = self.figure.add_subplot(rows, cols, idx + 1)
            if idx >= count:
                ax.set_facecolor(COLORS.BASE)
                ax.set_visible(False)
                continue
            panel = self._build_panel(ax, self._designs[idx], compact=(count >= 3))
            self._panels.append(panel)

        self._update_poses()
        self.draw_idle()

    def _style_axes(self, ax) -> None:
        ax.set_facecolor(COLORS.BASE)
        ax.tick_params(colors=COLORS.TEXT, labelsize=max(7.5, plot_font_size("small") - 0.5))
        ax.xaxis.label.set_color(COLORS.TEXT)
        ax.yaxis.label.set_color(COLORS.TEXT)
        for spine in ax.spines.values():
            spine.set_color(COLORS.BORDER)
        ax.grid(True, color=COLORS.GRID, alpha=0.22, linewidth=0.7)

    def _build_panel(self, ax, design: ComparisonDesign, *, compact: bool) -> _SubplotArtists:
        self._style_axes(ax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (mm)", fontsize=max(7.5, plot_font_size("small")))
        ax.set_ylabel("y (mm)", fontsize=max(7.5, plot_font_size("small")))

        snap = design.snapshot
        geom = snap["geometry"]
        kin = snap["kinematics"]
        mot = snap["motor"]
        perf = snap["motor_performance"]

        w = float(geom.get("box_width_mm") or 240.0)
        h = float(geom.get("box_height_mm") or 240.0)
        m = max(0.0, float(geom.get("box_margin_mm") or 0.0))

        # 3-side pink margin band (left, top, right)
        if m > 0.0:
            bands = (
                Rectangle((0.0, 0.0), m, h, facecolor=COLORS.ERROR, alpha=0.16, edgecolor="none"),
                Rectangle((w - m, 0.0), m, h, facecolor=COLORS.ERROR, alpha=0.16, edgecolor="none"),
                Rectangle((m, h - m), max(0.0, w - 2.0 * m), m, facecolor=COLORS.ERROR, alpha=0.16, edgecolor="none"),
            )
            for rect in bands:
                ax.add_patch(rect)
            inner = Rectangle(
                (m, 0.0),
                max(0.0, w - 2.0 * m),
                max(0.0, h - m),
                fill=False,
                ls="--",
                lw=0.9,
                edgecolor=COLORS.ERROR,
                alpha=0.75,
            )
            ax.add_patch(inner)

        # Packaging box outline
        ax.add_patch(Rectangle((0.0, 0.0), w, h, fill=False, lw=1.6, edgecolor=COLORS.LIGHT))

        # Ground line y = 0
        pad_x = max(12.0, 0.07 * w)
        pad_y = max(12.0, 0.07 * h)
        ax.plot([-pad_x * 0.6, w + pad_x * 0.6], [0.0, 0.0], color=COLORS.MUTED, lw=1.4, zorder=2)

        # Active target walking path
        if design.trajectory is None:
            design.trajectory = compute_trajectory(snap)
        traj = design.trajectory
        if traj is not None and len(traj.path_closed) >= 2:
            ax.plot(
                traj.path_closed[:, 0],
                traj.path_closed[:, 1],
                color=COLORS.TEAL,
                lw=1.8,
                alpha=0.9,
                zorder=3,
            )

        # Motors A & B
        ma = np.asarray(geom.get("motor_a") or [0.0, 0.0], dtype=float)
        mb = np.asarray(geom.get("motor_b") or [60.0, 0.0], dtype=float)
        ax.plot(
            [ma[0], mb[0]],
            [ma[1], mb[1]],
            linestyle="none",
            marker="s",
            ms=6.5 if compact else 7.5,
            color=COLORS.LIGHT,
            zorder=7,
        )

        # Persistent dynamic linkage artists
        lw = 2.4 if compact else 2.8
        chassis = ax.plot([ma[0], mb[0]], [ma[1], mb[1]], color=COLORS.LIGHT, lw=lw, ls="-", zorder=4)[0]
        bar_a_left = ax.plot([], [], color=COLORS.BLUE, lw=lw, ls="-", zorder=5)[0]
        bar_a_right = ax.plot([], [], color=COLORS.AMBER, lw=lw, ls="-", zorder=5)[0]
        bar_b_left = ax.plot([], [], color=COLORS.BLUE, lw=lw, ls="--", zorder=5)[0]
        bar_b_right = ax.plot([], [], color=COLORS.AMBER, lw=lw, ls="--", zorder=5)[0]
        joints = ax.plot([], [], "o", ms=4.5 if compact else 5.5, color=COLORS.LIGHT, zorder=6)[0]
        foot = ax.plot([], [], "D", ms=6.0 if compact else 7.0, color=COLORS.ERROR, zorder=8)[0]

        dim_font = max(7.0, plot_font_size("small") - (1.0 if compact else 0.5))
        dim_labels = {
            name: ax.text(
                0.0,
                0.0,
                "",
                fontsize=dim_font,
                color=COLORS.TEXT,
                ha="center",
                va="center",
                zorder=9,
                bbox={"facecolor": COLORS.PANEL, "alpha": 0.85, "edgecolor": "none", "pad": 1.2},
            )
            for name in ("d", "a_left", "a_right", "b_left", "b_right")
        }
        for txt in dim_labels.values():
            txt.set_visible(False)

        # Panel title with status badges
        dense_ok = kin.get("dense_feasible")
        kin_badge = "FEASIBLE" if dense_ok is True else ("INFEASIBLE" if dense_ok is False else "N/A")
        limit_text = str(perf.get("limit_status_text") or "N/A")
        if limit_text == "No Motor Selected":
            mot_badge = "NO MOTOR"
        elif limit_text.startswith("EXCEEDS"):
            mot_badge = "OVER LIMIT"
        else:
            mot_badge = limit_text
        short_name = design.label if len(design.label) <= 44 else (design.label[:41] + "...")
        title_text = f"{short_name}\n[{kin_badge} | {mot_badge}]"
        title_color = (
            COLORS.ERROR
            if (dense_ok is False or mot_badge == "OVER LIMIT")
            else (COLORS.SUCCESS if dense_ok is True else COLORS.TEXT)
        )
        ax.set_title(
            title_text,
            fontsize=max(8.0, plot_font_size("small") + (0.0 if compact else 0.8)),
            color=title_color,
            pad=5,
            fontweight="semibold",
        )

        # Compact corner telemetry badge
        l_mm = geom.get("L_mm")
        mu1 = kin.get("mu1_min")
        mu2 = kin.get("mu2_min")
        model = mot.get("model") if mot.get("selected") else "No Motor"
        peak_rpm = _max_optional(perf.get("motor_a_peak_rpm"), perf.get("motor_b_peak_rpm"))
        peak_tau = _max_optional(perf.get("motor_a_peak_torque_nm"), perf.get("motor_b_peak_torque_nm"))
        l_str = f"{l_mm:.0f} mm" if l_mm is not None else "N/A"
        mu_str = (
            f"{mu1:.2f}/{mu2:.2f}"
            if (mu1 is not None and mu2 is not None)
            else "N/A"
        )
        rpm_str = f"{peak_rpm:.0f} rpm" if peak_rpm is not None else "N/A"
        tau_str = f"{peak_tau:.2f} N·m" if peak_tau is not None else "N/A"
        badge_lines = [
            f"L={l_str} | μ1/μ2={mu_str}",
            f"{model}",
            f"Peak: {tau_str} | {rpm_str}",
        ]
        ax.text(
            0.98,
            0.02,
            "\n".join(badge_lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=max(7.0, plot_font_size("small") - (1.4 if compact else 0.8)),
            color=COLORS.TEXT,
            zorder=12,
            bbox={
                "facecolor": COLORS.PANEL,
                "alpha": 0.86,
                "edgecolor": COLORS.BORDER,
                "boxstyle": "round,pad=0.25",
            },
        )

        ax.set_xlim(-pad_x, w + pad_x)
        ax.set_ylim(-pad_y, h + pad_y)
        return _SubplotArtists(
            ax=ax,
            design=design,
            chassis=chassis,
            bar_a_left=bar_a_left,
            bar_a_right=bar_a_right,
            bar_b_left=bar_b_left,
            bar_b_right=bar_b_right,
            joints=joints,
            foot=foot,
            dim_labels=dim_labels,
        )

    def _update_poses(self) -> None:
        show_dims = self._show_dimensions and not self._is_playing
        for panel in self._panels:
            traj = panel.design.trajectory
            geom = panel.design.snapshot["geometry"]
            if traj is None or traj.n_frames == 0:
                self._hide_linkage(panel)
                continue
            idx = traj.frame_index(self._progress)
            if not traj.valid[idx]:
                # Fallback to nearest valid frame if current sample is invalid
                valid_indices = np.flatnonzero(traj.valid)
                if len(valid_indices) == 0:
                    self._hide_linkage(panel)
                    continue
                idx = int(valid_indices[np.argmin(np.abs(valid_indices - idx))])
            ma = traj.motor_a
            mb = traj.motor_b
            kl = traj.knee_left[idx]
            kr = traj.knee_right[idx]
            ft = traj.foot[idx]

            panel.bar_a_left.set_data([ma[0], kl[0]], [ma[1], kl[1]])
            panel.bar_a_right.set_data([mb[0], kr[0]], [mb[1], kr[1]])
            panel.bar_b_left.set_data([kl[0], ft[0]], [kl[1], ft[1]])
            panel.bar_b_right.set_data([kr[0], ft[0]], [kr[1], ft[1]])
            panel.joints.set_data([kl[0], kr[0]], [kl[1], kr[1]])
            panel.foot.set_data([ft[0]], [ft[1]])

            if show_dims:
                d_val = geom.get("d_mm")
                a_val = geom.get("a_mm")
                b_val = geom.get("b_mm")
                positions = {
                    "d": (0.5 * (ma + mb), f"d={d_val:.0f}" if d_val is not None else ""),
                    "a_left": (0.5 * (ma + kl), f"a={a_val:.0f}" if a_val is not None else ""),
                    "a_right": (0.5 * (mb + kr), f"a={a_val:.0f}" if a_val is not None else ""),
                    "b_left": (0.5 * (kl + ft), f"b={b_val:.0f}" if b_val is not None else ""),
                    "b_right": (0.5 * (kr + ft), f"b={b_val:.0f}" if b_val is not None else ""),
                }
                for key, (pos, label) in positions.items():
                    artist = panel.dim_labels[key]
                    artist.set_position((float(pos[0]), float(pos[1])))
                    artist.set_text(label)
                    artist.set_visible(bool(label))
            else:
                for artist in panel.dim_labels.values():
                    artist.set_visible(False)

    @staticmethod
    def _hide_linkage(panel: _SubplotArtists) -> None:
        for line in (
            panel.bar_a_left,
            panel.bar_a_right,
            panel.bar_b_left,
            panel.bar_b_right,
            panel.joints,
            panel.foot,
        ):
            line.set_data([], [])
        for artist in panel.dim_labels.values():
            artist.set_visible(False)


def _max_optional(a: float | None, b: float | None) -> float | None:
    vals = [float(v) for v in (a, b) if v is not None]
    return max(vals) if vals else None


class DesignComparisonTab(QWidget):
    """Tab 6: compare up to 4 five-bar leg designs side by side in 2D."""

    def __init__(
        self,
        capture_current_callback: Callable[[], ComparisonDesign],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._capture_current = capture_current_callback
        self._designs: list[ComparisonDesign] = []
        self._updating_list = False
        self._progress: float = 0.0

        self._timer = QTimer(self)
        self._timer.setInterval(PLAYBACK_INTERVAL_MS)
        self._timer.timeout.connect(self._advance_playback)

        self._build_ui()
        self._refresh_comparison_views()

    # ------------------------------------------------------------------
    # Public accessors / programmatic helpers (also used by tests)
    # ------------------------------------------------------------------

    @property
    def loaded_designs(self) -> tuple[ComparisonDesign, ...]:
        return tuple(self._designs)

    def checked_designs(self) -> list[ComparisonDesign]:
        checked: list[ComparisonDesign] = []
        for idx in range(self.design_list.count()):
            item = self.design_list.item(idx)
            if item.checkState() == Qt.CheckState.Checked and idx < len(self._designs):
                checked.append(self._designs[idx])
        return checked

    def add_design(self, design: ComparisonDesign, *, auto_check: bool = True) -> int:
        """Append a ComparisonDesign to the selector list and optionally check it if < 4 checked."""
        self._designs.append(design)
        item = QListWidgetItem(design.label)
        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsUserCheckable
        )
        should_check = auto_check and len(self.checked_designs()) < MAX_COMPARED_DESIGNS
        self._updating_list = True
        try:
            item.setCheckState(Qt.CheckState.Checked if should_check else Qt.CheckState.Unchecked)
            self.design_list.addItem(item)
            self.design_list.setCurrentItem(item)
        finally:
            self._updating_list = False
        if auto_check and not should_check:
            self._set_hint(f"Added '{design.label}' (unchecked — maximum {MAX_COMPARED_DESIGNS} designs can be compared simultaneously).", "warning")
        else:
            self._set_hint(f"Loaded '{design.label}'.", "info")
        self._refresh_comparison_views()
        return self.design_list.count() - 1

    def add_current_design(self) -> ComparisonDesign | None:
        try:
            design = self._capture_current()
        except Exception as exc:
            self._set_hint(str(exc), "error")
            QMessageBox.warning(self, "Add Current Design", str(exc))
            return None
        self.add_design(design, auto_check=True)
        return design

    def import_design_files(self, paths: list[str | Path]) -> list[ComparisonDesign]:
        loaded: list[ComparisonDesign] = []
        errors: list[str] = []
        for raw_path in paths:
            try:
                design = load_design_for_comparison(raw_path)
                self.add_design(design, auto_check=True)
                loaded.append(design)
            except Exception as exc:
                errors.append(f"{Path(raw_path).name}: {exc}")
        if errors:
            message = "Could not load one or more files:\n\n" + "\n".join(errors)
            self._set_hint(errors[0], "error")
            QMessageBox.warning(self, "Import Design (.json)", message)
        return loaded

    def export_csv_to_path(self, destination: str | Path) -> Path:
        checked = self.checked_designs()
        if not checked:
            raise ValueError("Select at least one design before exporting CSV.")
        return export_comparison_csv(checked, destination)

    def retheme(self) -> None:
        self.canvas.retheme()
        self._populate_table(self.checked_designs())

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        outer.addWidget(splitter)

        # Left selector panel
        left_panel = QWidget(splitter)
        left_panel.setMinimumWidth(250)
        left_panel.setMaximumWidth(360)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 4, 0)

        selector_group = QGroupBox("Loaded Designs — comparison selection (max 4)")
        sel_layout = QVBoxLayout(selector_group)

        self.design_list = QListWidget()
        self.design_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.design_list.setAlternatingRowColors(True)
        self.design_list.itemChanged.connect(self._on_item_changed)
        sel_layout.addWidget(self.design_list, 1)

        self.limit_hint_label = QLabel("Check up to 4 designs to compare side by side.")
        self.limit_hint_label.setWordWrap(True)
        set_status(self.limit_hint_label, "muted")
        sel_layout.addWidget(self.limit_hint_label)

        self.add_current_button = QPushButton("Add Current Design")
        self.add_current_button.clicked.connect(self.add_current_design)
        self.import_button = QPushButton("Import Design (.json)")
        self.import_button.clicked.connect(self._import_dialog)
        self.rename_button = QPushButton("Rename Selected")
        self.rename_button.clicked.connect(self._rename_selected)

        row_remove = QHBoxLayout()
        self.remove_button = QPushButton("Remove Selected")
        self.remove_button.clicked.connect(self._remove_selected)
        self.clear_button = QPushButton("Clear All")
        self.clear_button.clicked.connect(self._clear_all)
        row_remove.addWidget(self.remove_button)
        row_remove.addWidget(self.clear_button)

        sel_layout.addWidget(self.add_current_button)
        sel_layout.addWidget(self.import_button)
        sel_layout.addWidget(self.rename_button)
        sel_layout.addLayout(row_remove)

        left_layout.addWidget(selector_group, 1)

        # Right scrollable content area
        self.scroll_area = QScrollArea(splitter)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(6, 4, 6, 8)
        right_layout.setSpacing(8)

        # Synchronized 2D Playback Toolbar
        toolbar_row = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self._on_play_toggled)

        self.speed_combo = QComboBox()
        for label, value in (("0.25x", 0.25), ("0.5x", 0.5), ("1.0x", 1.0), ("1.5x", 1.5), ("2.0x", 2.0)):
            self.speed_combo.addItem(label, value)
        self.speed_combo.setCurrentText("1.0x")

        self.progress_slider = QSlider(Qt.Orientation.Horizontal)
        self.progress_slider.setRange(0, 100)
        self.progress_slider.setValue(0)
        self.progress_slider.valueChanged.connect(self._on_slider_changed)

        self.progress_label = QLabel("0%")
        self.progress_label.setMinimumWidth(36)

        self.show_dimensions_checkbox = QCheckBox("Show Dimensions")
        self.show_dimensions_checkbox.setChecked(True)
        self.show_dimensions_checkbox.toggled.connect(self.canvas_set_show_dimensions)

        toolbar_row.addWidget(self.play_button)
        toolbar_row.addWidget(QLabel("Speed"))
        toolbar_row.addWidget(self.speed_combo)
        toolbar_row.addWidget(QLabel("Cycle Progress"))
        toolbar_row.addWidget(self.progress_slider, 1)
        toolbar_row.addWidget(self.progress_label)
        toolbar_row.addWidget(self.show_dimensions_checkbox)
        right_layout.addLayout(toolbar_row)

        # Adaptive 2D Split-Screen Viewport
        self.canvas = ComparisonCanvas2D()
        self.canvas.setMinimumHeight(420)
        right_layout.addWidget(self.canvas, 1)

        # Table header + Export CSV button
        table_header = QHBoxLayout()
        table_title = QLabel("Side-by-Side Performance Comparison")
        table_title.setProperty("strong", True)
        self.export_csv_button = QPushButton("Export Comparison (.csv)")
        self.export_csv_button.clicked.connect(self._export_csv_dialog)
        table_header.addWidget(table_title)
        table_header.addStretch(1)
        table_header.addWidget(self.export_csv_button)
        right_layout.addLayout(table_header)

        # Side-by-side Performance Comparison Table
        self.comparison_table = QTableWidget()
        self.comparison_table.setMinimumHeight(380)
        self.comparison_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.comparison_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.comparison_table.setAlternatingRowColors(True)
        self.comparison_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.comparison_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        right_layout.addWidget(self.comparison_table, 1)

        self.scroll_area.setWidget(right_container)

        splitter.addWidget(left_panel)
        splitter.addWidget(self.scroll_area)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 920])

    # ------------------------------------------------------------------
    # Slots & Interactions
    # ------------------------------------------------------------------

    def _set_hint(self, text: str, status: str = "muted") -> None:
        self.limit_hint_label.setText(text)
        set_status(self.limit_hint_label, status)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        if self._updating_list:
            return
        if item.checkState() == Qt.CheckState.Checked:
            checked_count = sum(
                1
                for i in range(self.design_list.count())
                if self.design_list.item(i).checkState() == Qt.CheckState.Checked
            )
            if checked_count > MAX_COMPARED_DESIGNS:
                self._updating_list = True
                try:
                    item.setCheckState(Qt.CheckState.Unchecked)
                finally:
                    self._updating_list = False
                self._set_hint(
                    f"Maximum {MAX_COMPARED_DESIGNS} designs can be compared simultaneously.",
                    "warning",
                )
                return
        checked_now = len(self.checked_designs())
        self._set_hint(
            f"Comparing {checked_now} of {MAX_COMPARED_DESIGNS} maximum designs.",
            "info" if checked_now else "muted",
        )
        self._refresh_comparison_views()

    def _import_dialog(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Import Design JSON Files",
            "",
            "JSON (*.json)",
            options=file_dialog_options(),
        )
        if files:
            self.import_design_files(files)

    def _rename_selected(self) -> None:
        row = self.design_list.currentRow()
        if row < 0 or row >= len(self._designs):
            self._set_hint("Select a design in the list to rename.", "warning")
            return
        design = self._designs[row]
        new_name, ok = QInputDialog.getText(
            self, "Rename Design", "Comparison label:", text=design.label
        )
        if not ok:
            return
        cleaned = new_name.strip()
        if not cleaned:
            return
        design.label = cleaned
        self._updating_list = True
        try:
            self.design_list.item(row).setText(cleaned)
        finally:
            self._updating_list = False
        self._refresh_comparison_views()

    def _remove_selected(self) -> None:
        row = self.design_list.currentRow()
        if row < 0 or row >= len(self._designs):
            return
        self._updating_list = True
        try:
            self.design_list.takeItem(row)
            del self._designs[row]
        finally:
            self._updating_list = False
        self._refresh_comparison_views()

    def _clear_all(self) -> None:
        if self.play_button.isChecked():
            self.play_button.setChecked(False)
        self._updating_list = True
        try:
            self.design_list.clear()
            self._designs.clear()
        finally:
            self._updating_list = False
        self._set_hint("Cleared all loaded designs.", "muted")
        self._refresh_comparison_views()

    def _on_play_toggled(self, playing: bool) -> None:
        if playing and not self.checked_designs():
            self.play_button.blockSignals(True)
            self.play_button.setChecked(False)
            self.play_button.blockSignals(False)
            return
        self.play_button.setText("Pause" if playing else "Play")
        self.canvas.set_playing(playing)
        if playing:
            self._timer.start()
        else:
            self._timer.stop()

    def _advance_playback(self) -> None:
        if not self.checked_designs():
            self.play_button.setChecked(False)
            return
        speed = float(self.speed_combo.currentData() or 1.0)
        # Base 1.0x cycle = 2.0 seconds at 20 FPS -> 0.025 per tick
        delta = (PLAYBACK_INTERVAL_MS / 2000.0) * speed
        self._progress = (self._progress + delta) % 1.0
        slider_val = int(round(self._progress * 100.0)) % 101
        self.progress_slider.blockSignals(True)
        self.progress_slider.setValue(slider_val)
        self.progress_slider.blockSignals(False)
        self.progress_label.setText(f"{slider_val}%")
        self.canvas.set_progress(self._progress)

    def _on_slider_changed(self, value: int) -> None:
        self._progress = max(0.0, min(1.0, value / 100.0))
        self.progress_label.setText(f"{value}%")
        self.canvas.set_progress(self._progress)

    def canvas_set_show_dimensions(self, checked: bool) -> None:
        self.canvas.set_show_dimensions(checked)

    def _export_csv_dialog(self) -> None:
        if not self.checked_designs():
            QMessageBox.information(
                self, "Export Comparison (.csv)", "Check at least one design to export."
            )
            return
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Export Comparison Table",
            "design_comparison.csv",
            "CSV (*.csv)",
            options=file_dialog_options(),
        )
        if target:
            try:
                self.export_csv_to_path(target)
                self._set_hint(f"Exported comparison CSV to {Path(target).name}.", "success")
            except Exception as exc:
                QMessageBox.warning(self, "Export Comparison (.csv)", str(exc))

    def _refresh_comparison_views(self) -> None:
        checked = self.checked_designs()
        if not checked and self.play_button.isChecked():
            self.play_button.setChecked(False)
        self.export_csv_button.setEnabled(bool(checked))
        self.canvas.set_designs(checked)
        self._populate_table(checked)

    def _populate_table(self, designs: list[ComparisonDesign]) -> None:
        table = self.comparison_table
        table.clear()
        table.setColumnCount(len(designs))
        table.setHorizontalHeaderLabels([d.label for d in designs])

        # Build rows with section headers interspersed for clean visual grouping
        rows: list[tuple[str, str | None, object | None]] = []
        last_section: str | None = None
        for section, metric, extractor in COMPARISON_ROWS:
            if section != last_section:
                rows.append(("section", section, None))
                last_section = section
            rows.append(("metric", metric, extractor))

        table.setRowCount(len(rows))
        v_labels: list[str] = []
        dark = current_theme() == "dark"
        green_bg = QColor(74, 222, 128, 45) if dark else QColor(21, 128, 61, 28)
        red_bg = QColor(251, 113, 133, 52) if dark else QColor(185, 28, 28, 28)
        amber_bg = QColor(251, 191, 36, 42) if dark else QColor(180, 83, 9, 28)
        section_bg = QColor(COLORS.PANEL)
        section_font = QFont()
        section_font.setBold(True)

        for row_idx, (kind, title, extractor) in enumerate(rows):
            if kind == "section":
                v_labels.append(f"▸ {title}")
                for col_idx in range(len(designs)):
                    cell = QTableWidgetItem("")
                    cell.setBackground(QBrush(section_bg))
                    cell.setFont(section_font)
                    table.setItem(row_idx, col_idx, cell)
                continue

            v_labels.append(str(title))
            for col_idx, design in enumerate(designs):
                text = extractor(design) if callable(extractor) else "N/A"
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                upper = text.upper()
                if upper in ("FEASIBLE", "PASS"):
                    cell.setBackground(QBrush(green_bg))
                    cell.setForeground(QBrush(QColor(COLORS.SUCCESS)))
                    bold = QFont()
                    bold.setBold(True)
                    cell.setFont(bold)
                elif upper == "INFEASIBLE" or upper.startswith("EXCEEDS"):
                    cell.setBackground(QBrush(red_bg if upper == "INFEASIBLE" or "TORQUE" in upper else amber_bg))
                    cell.setForeground(QBrush(QColor(COLORS.ERROR)))
                    bold = QFont()
                    bold.setBold(True)
                    cell.setFont(bold)
                elif text in ("N/A", "No Motor Selected"):
                    cell.setForeground(QBrush(QColor(COLORS.MUTED)))
                table.setItem(row_idx, col_idx, cell)

        table.setVerticalHeaderLabels(v_labels)

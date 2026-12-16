"""V1-grade interactive canvas with persistent preview and diagnostic artists."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
from PySide6.QtCore import Signal

from leg_studio_v2.core.packaging import BoundingBox, MotorMount
from leg_studio_v2.core.paths import chaikin_smooth, snap_path_to_ground
from leg_studio_v2.core.types import (
    FabricationToleranceReport,
    MechanismParams,
    MultiPathReport,
    PathEvalReport,
    TaskPath,
)
from .theme import (
    COLORS,
    GOAL_COLOR_TOKENS,
    configure_canvas,
    goal_color,
    path_color,
    plot_font_size,
    style_legend,
)


def _tick_step_for_span(span_mm: float) -> float:
    if span_mm <= 180.0:
        return 25.0
    if span_mm <= 450.0:
        return 50.0
    if span_mm <= 900.0:
        return 100.0
    if span_mm <= 1800.0:
        return 200.0
    return 500.0
EDITOR_MODES = ("view", "freehand", "waypoints", "move", "motor_pair", "motors")
MIN_ZOOM_SPAN_MM = 5.0
MAX_ZOOM_SPAN_MM = 5000.0


class LegCanvas(FigureCanvasQTAgg):
    pose_changed = Signal(int)
    paths_changed = Signal()
    motors_changed = Signal()
    path_preview_changed = Signal(int, object)
    path_move_finished = Signal(int, object)
    clear_path_requested = Signal(int)
    motor_dragged = Signal(str, object)
    motor_pair_placed = Signal(object, object)
    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        self.figure = Figure(figsize=(8, 6), constrained_layout=True)
        super().__init__(self.figure)
        self.ax = self.figure.add_subplot(111)
        # Expanding data limits, rather than shrinking the axes to a square,
        # keeps equal-aspect engineering geometry large in a wide Qt widget.
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.set_xlabel("x (mm)")
        self.ax.set_ylabel("y (mm)")
        # Fifty-millimetre ticks stay separated with both Segoe UI and the
        # larger macOS system font at the compact canvas width.
        self.ax.xaxis.set_major_locator(MultipleLocator(50.0))
        self.ax.yaxis.set_major_locator(MultipleLocator(50.0))
        self.ax.grid(True, alpha=0.25)

        self.paths: tuple[TaskPath, ...] = ()
        self.reports: tuple[PathEvalReport, ...] = ()
        self.params: MechanismParams | None = None
        self.box: BoundingBox | None = None
        self.mount: MotorMount | None = None
        self.tolerance: FabricationToleranceReport | None = None
        self.mode = "view"  # Static dimensioned view versus animation view.
        self.editor_mode = "view"
        self.current_frame = 0
        self.selected_path_index = 0  # Path edited by the left-sidebar tools.
        self.active_path_index = 0  # Path evaluated and walked in the viewport.
        self.draw_enabled = False
        self.smoothing_iterations = 2
        self.motor_placement: str | None = None  # Compatibility with Prompt 5.
        self.toolbar = None

        self._stroke: list[tuple[float, float]] = []
        self._stroke_active = False
        self._drawn_points: np.ndarray | None = None
        self._pending_motor_point: tuple[float, float] | None = None
        self._pending_motor_a: np.ndarray | None = None
        self._drag_target: str | None = None
        self._drag_offset = np.zeros(2)
        self._move_active = False
        self._move_origin = np.zeros(2)
        self._move_snapshot = np.zeros((0, 2))
        self._pan_origin: np.ndarray | None = None
        self._pan_limits: tuple[tuple[float, float], tuple[float, float]] | None = None

        self._path_artists = []
        self._overlay_artists: dict[str, list] = {}
        self._overlay_results = {}
        self._visible_goals: set[str] = set()
        self._linkage_visible = False
        self._pose_assembled = False
        self._legend_visible = True
        self._toolbar_home_action = None

        self._ground_artist = self.ax.plot([], [], color=COLORS.MUTED, lw=1.6, label="Ground (y = 0 mm)")[0]
        self._chassis_artist = self.ax.plot([], [], lw=3.0, ls="-", color=COLORS.LIGHT)[0]
        bar_styles = (
            (COLORS.BLUE, "-"),
            (COLORS.AMBER, "-"),
            (COLORS.BLUE, "--"),
            (COLORS.AMBER, "--"),
        )
        self._bar_artists = [
            self.ax.plot([], [], lw=3.0, color=color, ls=linestyle)[0]
            for color, linestyle in bar_styles
        ]
        self._joint_artist = self.ax.plot([], [], "o", ms=5, color=COLORS.LIGHT)[0]
        self._foot_artist = self.ax.plot([], [], "D", ms=7, color=COLORS.ERROR, label="Foot/Toe")[0]
        self._motor_artist = self.ax.plot(
            [], [], linestyle="none", marker="s", ms=8, color=COLORS.LIGHT, label="Motors A/B"
        )[0]
        self._preview_line = self.ax.plot([], [], color=COLORS.PURPLE, lw=1.8, zorder=7)[0]
        self._preview_points = self.ax.plot(
            [], [], "o", ms=4, color=COLORS.PURPLE, linestyle="none", zorder=8
        )[0]
        self._pending_motor_marker = self.ax.plot(
            [], [], "o", ms=10, mfc="none", mec=COLORS.BLUE, mew=2.0, linestyle="none", zorder=9
        )[0]
        self._motor_rubber_band = self.ax.plot([], [], "--", color=COLORS.BLUE, lw=1.5, zorder=9)[0]
        self._violation_markers = self.ax.plot(
            [], [], "x", color=COLORS.ERROR, ms=9, mew=2.0, linestyle="none", zorder=10
        )[0]
        self._bar_labels = {
            name: self.ax.text(
                0.0,
                0.0,
                "",
                fontsize=plot_font_size("small"),
                color=COLORS.TEXT,
                bbox={"facecolor": COLORS.PANEL, "alpha": 0.90, "edgecolor": "none", "pad": 1.5},
            )
            for name in ("d", "a_left", "a_right", "b_left", "b_right")
        }
        for artist in self._bar_labels.values():
            artist.set_in_layout(False)
        # Keep the engineering summary as a text artist, but anchor it inside
        # the axes so it cannot reserve a second, mostly empty figure column.
        self._summary = self.ax.text(
            0.985,
            0.02,
            "",
            transform=self.ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=max(8.0, plot_font_size("legend") - 3.5),
            color=COLORS.TEXT,
            zorder=20,
            bbox={"facecolor": COLORS.PANEL, "alpha": 0.88, "edgecolor": COLORS.BORDER},
        )
        self._status = self.ax.text(
            0.02,
            0.98,
            "",
            transform=self.ax.transAxes,
            va="top",
            color=COLORS.ERROR,
            bbox={"facecolor": COLORS.PANEL, "alpha": 0.96, "edgecolor": "none"},
        )
        self._summary.set_in_layout(False)
        self._status.set_in_layout(False)
        self._margin_artists = [
            Rectangle((0, 0), 1, 1, facecolor=COLORS.ERROR, alpha=0.16, edgecolor="none")
            for _ in range(3)
        ]
        self._box_artist = Rectangle((0, 0), 1, 1, fill=False, lw=1.8, edgecolor=COLORS.LIGHT)
        self._clearance_artist = Rectangle(
            (0, 0), 1, 1, fill=False, ls="--", lw=1.0, edgecolor=COLORS.ERROR
        )
        for artist in (*self._margin_artists, self._box_artist, self._clearance_artist):
            self.ax.add_patch(artist)
            artist.set_visible(False)
        self._chassis_artist.set_visible(False)
        self._motor_artist.set_visible(False)
        self._ground_artist.set_visible(False)
        self._clear_main_linkage()
        self.ax.set_xlim(-12.0, 252.0)
        self.ax.set_ylim(-12.0, 252.0)
        self._anchored_limits = (self.ax.get_xlim(), self.ax.get_ylim())
        configure_canvas(self)

        self.mpl_connect("button_press_event", self._mouse_press)
        self.mpl_connect("motion_notify_event", self._mouse_move)
        self.mpl_connect("button_release_event", self._mouse_release)
        self.mpl_connect("scroll_event", self._mouse_scroll)
        self.mpl_connect("key_press_event", self._key_press)

    @property
    def bar_labels(self):
        return self._bar_labels

    @property
    def linkage_visible(self) -> bool:
        return self._linkage_visible

    @property
    def violation_markers(self):
        return self._violation_markers

    @property
    def preview_line(self):
        return self._preview_line

    def set_toolbar(self, toolbar) -> None:
        self.toolbar = toolbar
        # NavigationToolbar2QT constructs its own Home action and connects the
        # built-in handler first. Appending this adapter keeps that normal stack
        # behavior, then replaces the restored startup view with the current fit.
        # No method monkeypatching (or app-owned toolbar subclass) is required.
        home_action = next((action for action in toolbar.actions() if action.text() == "Home"), None)
        if home_action is not None and home_action is not self._toolbar_home_action:
            home_action.triggered.connect(self._toolbar_home_requested)
            self._toolbar_home_action = home_action

    def _toolbar_home_requested(self, _checked: bool = False) -> None:
        self.reset_view()

    def _manually_positioned(self) -> bool:
        current_limits = (self.ax.get_xlim(), self.ax.get_ylim())
        return not all(
            np.allclose(current, anchored, rtol=0.0, atol=1e-9)
            for current, anchored in zip(current_limits, self._anchored_limits)
        )

    def _fit_view(self) -> None:
        """Fit the packaging box with 5% minimum margins at equal scale."""
        box = self.box
        if box is None:
            x_min, x_max, y_min, y_max = 0.0, 240.0, 0.0, 240.0
        else:
            x_min, x_max, y_min, y_max = box.x_min, box.x_max, box.y_min, box.y_max
        base = np.array(
            [
                x_min - 0.05 * (x_max - x_min),
                x_max + 0.05 * (x_max - x_min),
                y_min - 0.05 * (y_max - y_min),
                y_max + 0.05 * (y_max - y_min),
            ],
            dtype=float,
        )
        center_x = (x_min + x_max) / 2.0
        center_y = (y_min + y_max) / 2.0
        base_width = base[1] - base[0]
        base_height = base[3] - base[2]
        tick_step = _tick_step_for_span(max(base_width, base_height))
        self.ax.xaxis.set_major_locator(MultipleLocator(tick_step))
        self.ax.yaxis.set_major_locator(MultipleLocator(tick_step))

        # Tick labels participate in constrained layout. Start each pass from
        # the sane, unmagnified box so a previous manual zoom cannot create huge
        # tick labels and feed back into a collapsed axes rectangle. One bounded
        # correction compensates for Matplotlib's datalim adjustment heuristic.
        scale = 1.0
        for _ in range(2):
            self.ax.set_aspect("auto")
            self.ax.set_xlim(base[0], base[1])
            self.ax.set_ylim(base[2], base[3])
            self.ax.set_autoscale_on(False)
            self.draw()
            axes_width = float(self.ax.bbox.width)
            axes_height = float(self.ax.bbox.height)
            if axes_width <= 0.0 or axes_height <= 0.0:
                self.ax.set_aspect("equal", adjustable="datalim")
                return
            axes_ratio = axes_width / axes_height
            fit_width = base_width * scale
            fit_height = base_height * scale
            if fit_width / fit_height < axes_ratio:
                fit_width = fit_height * axes_ratio
            else:
                fit_height = fit_width / axes_ratio
            self.ax.set_aspect("equal", adjustable="datalim")
            self.ax.set_xlim(center_x - fit_width / 2.0, center_x + fit_width / 2.0)
            self.ax.set_ylim(center_y - fit_height / 2.0, center_y + fit_height / 2.0)
            self.draw()

            actual_x = self.ax.get_xlim()
            actual_y = self.ax.get_ylim()
            tolerance = 1e-8 * max(fit_width, fit_height)
            corrections = []
            if actual_x[0] > base[0] + tolerance or actual_x[1] < base[1] - tolerance:
                corrections.append(fit_width / max(actual_x[1] - actual_x[0], 1e-12))
            if actual_y[0] > base[2] + tolerance or actual_y[1] < base[3] - tolerance:
                corrections.append(fit_height / max(actual_y[1] - actual_y[0], 1e-12))
            if not corrections:
                break
            scale = min(1.15, scale * max(corrections))

        self._anchored_limits = (self.ax.get_xlim(), self.ax.get_ylim())

    def reset_view(self) -> None:
        """Restore the automatic packaging fit after pan, zoom, or resize."""
        self._fit_view()
        self.draw_idle()

    def set_legend_visible(self, visible: bool) -> None:
        """Show or hide the in-axes legend without changing the axes layout."""
        self._legend_visible = bool(visible)
        legend = self.ax.get_legend()
        if legend is None and self._legend_visible:
            self._sync_legend()
            legend = self.ax.get_legend()
        if legend is not None:
            legend.set_visible(self._legend_visible)
        self.draw_idle()

    def set_design(
        self,
        paths: Sequence[TaskPath],
        box: BoundingBox,
        mount: MotorMount,
        params: MechanismParams | None,
        report: MultiPathReport | None,
        tolerance: FabricationToleranceReport | None = None,
        *,
        show_linkage: bool = True,
        status_message: str = "",
        feasibility_verdict: bool | None = None,
    ) -> None:
        self.paths = tuple(paths)
        self.selected_path_index = int(np.clip(self.selected_path_index, 0, max(0, len(self.paths) - 1)))
        self.active_path_index = int(np.clip(self.active_path_index, 0, max(0, len(self.paths) - 1)))
        self.box = box
        self.mount = mount
        self.params = params
        resolved = report.verified_report if hasattr(report, "verified_report") else report
        self.reports = tuple(resolved.reports) if resolved is not None else ()
        self._linkage_visible = bool(params is not None and resolved is not None and show_linkage)
        # Red crosses and the IK-assembling physical pose are both diagnostic;
        # hard-constraint failure never hides an otherwise valid linkage.
        self.tolerance = tolerance
        if status_message:
            self._status.set_text(status_message)
        elif resolved is not None and not resolved.strictly_feasible:
            self._status.set_text("INFEASIBLE: " + ", ".join(resolved.rejection_reasons))
        else:
            self._status.set_text("")

        for artist in self._path_artists:
            artist.remove()
        self._path_artists = []
        for index, path in enumerate(self.paths):
            points = np.vstack((path.points, path.points[0]))
            active = index == self.active_path_index
            artist = self.ax.plot(
                points[:, 0],
                points[:, 1],
                lw=2.8 if active else 1.0,
                ls="-" if active else "--",
                alpha=1.0 if active else 0.28,
                color=path_color(index),
                label=path.name if len(path.name) <= 24 else path.name[:21] + "...",
                zorder=5 if active else 2,
            )[0]
            self._path_artists.append(artist)

        box_visible = box is not None
        mount_visible = mount is not None
        self._box_artist.set_bounds(0.0, 0.0, box.width_mm, box.height_mm)
        self._clearance_artist.set_bounds(
            box.wall_margin_mm,
            0.0,
            box.width_mm - 2.0 * box.wall_margin_mm,
            box.height_mm - box.wall_margin_mm,
        )
        margin = box.wall_margin_mm
        self._margin_artists[0].set_bounds(0.0, 0.0, margin, box.height_mm)
        self._margin_artists[1].set_bounds(
            margin, box.height_mm - margin, box.width_mm - 2.0 * margin, margin
        )
        self._margin_artists[2].set_bounds(box.width_mm - margin, 0.0, margin, box.height_mm)
        for artist in (*self._margin_artists, self._box_artist, self._clearance_artist):
            artist.set_visible(box_visible)
        self._motor_artist.set_visible(mount_visible)
        self._chassis_artist.set_visible(mount_visible)
        self._ground_artist.set_visible(box_visible)
        self._ground_artist.set_data([0.0, box.width_mm], [0.0, 0.0])
        self._update_motor_artists()
        if not mount_visible:
            self._motor_artist.set_data([], [])
            self._chassis_artist.set_data([], [])

        # Re-anchor only while the viewport is at its previous automatic view.
        # Scroll, drag-pan, and navigation-toolbar changes are left untouched.
        if not self._manually_positioned():
            self._fit_view()
        self.current_frame = min(self.current_frame, max(0, self.frame_count - 1))
        self._clear_main_linkage()
        self._update_label_visibility()
        self._update_violation_markers()
        if self._linkage_visible:
            self.show_pose(self.current_frame)
        else:
            self._update_overlay_poses()
        self._update_summary(resolved, feasibility_verdict)
        self._sync_legend()
        self.draw_idle()

    def _update_summary(
        self,
        report: MultiPathReport | None,
        feasibility_verdict: bool | None = None,
    ) -> None:
        if self.params is None or report is None:
            self._summary.set_text("")
            return
        feasible = report.strictly_feasible if feasibility_verdict is None else feasibility_verdict
        lines = [
            "Robustness & Objective",
            f"Feasibility = {'FEASIBLE' if feasible else 'INFEASIBLE'}",
            f"Moving length L = {self.params.total_length:.1f} mm",
            f"Worst margin = {report.worst_margin:.4f}",
        ]
        if self.tolerance is not None:
            lines.append(
                f"±{self.tolerance.delta_mm:g} mm tol: {self.tolerance.corners_passed}/4 "
                f"({self.tolerance.pass_rate_pct:g}% pass) — {self.tolerance.verdict}"
            )
        self._summary.set_text("\n".join(lines))

    def _sync_legend(self) -> None:
        params = self.params
        d = f"{params.d:.1f}" if params is not None else "—"
        a = f"{params.a:.1f}" if params is not None else "—"
        b = f"{params.b:.1f}" if params is not None else "—"
        self._chassis_artist.set_label(f"Ground chassis d = {d} mm")
        self._bar_artists[0].set_label(f"Left proximal a = {a} mm")
        self._bar_artists[2].set_label(f"Left distal b = {b} mm")
        self._bar_artists[1].set_label(f"Right proximal a = {a} mm")
        self._bar_artists[3].set_label(f"Right distal b = {b} mm")
        if self._visible_goals:
            handles = [self._ground_artist, self._motor_artist]
            for goal in GOAL_COLOR_TOKENS:
                artists = self._overlay_artists.get(goal)
                if goal in self._visible_goals and artists:
                    artists[0].set_label(goal.replace("_", " ").title())
                    handles.append(artists[0])
        else:
            handles = [self._ground_artist, self._motor_artist]
            if self._linkage_visible:
                handles[1:1] = [
                    self._chassis_artist,
                    self._bar_artists[0],
                    self._bar_artists[2],
                    self._bar_artists[1],
                    self._bar_artists[3],
                    self._foot_artist,
                ]
        handles.extend(self._path_artists)
        legend = self.ax.legend(
            handles=handles,
            loc=self._least_crowded_legend_corner(),
            fontsize=max(8.0, plot_font_size("legend") - 3.5),
            handlelength=1.8,
            markerscale=1.0,
            labelspacing=0.35,
            framealpha=0.88,
            borderaxespad=0.35,
        )
        style_legend(legend)
        legend.get_frame().set_alpha(0.88)
        legend.set_in_layout(False)
        legend.set_visible(self._legend_visible)

    def _least_crowded_legend_corner(self) -> str:
        """Choose an inside corner using sampled scene geometry occupancy."""
        corners = ("upper left", "upper right", "lower left", "lower right")
        available = [
            corner
            for corner in corners
            if not (corner == "upper left" and self._status.get_text())
            and not (corner == "lower right" and self._summary.get_text())
        ]
        artists = [
            self._ground_artist,
            self._chassis_artist,
            *self._bar_artists,
            self._joint_artist,
            self._foot_artist,
            self._motor_artist,
            *self._path_artists,
        ]
        for overlay in self._overlay_artists.values():
            artists.extend(overlay)
        samples = []
        for artist in artists:
            if not artist.get_visible():
                continue
            x, y = artist.get_data()
            points = np.column_stack((np.asarray(x, dtype=float), np.asarray(y, dtype=float)))
            if not len(points) or not np.all(np.isfinite(points)):
                continue
            if len(points) == 1:
                samples.append(points)
            else:
                samples.extend(np.linspace(start, end, 8) for start, end in zip(points[:-1], points[1:]))
        if self._box_artist.get_visible():
            x0 = self._box_artist.get_x()
            y0 = self._box_artist.get_y()
            x1 = x0 + self._box_artist.get_width()
            y1 = y0 + self._box_artist.get_height()
            box_points = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
            samples.extend(np.linspace(start, end, 12) for start, end in zip(box_points[:-1], box_points[1:]))
        if not samples:
            return "lower left"
        display_points = self.ax.transData.transform(np.vstack(samples))
        axes_points = self.ax.transAxes.inverted().transform(display_points)

        def occupancy(corner: str) -> int:
            in_x = axes_points[:, 0] >= 0.52 if "right" in corner else axes_points[:, 0] <= 0.48
            in_y = axes_points[:, 1] >= 0.48 if "upper" in corner else axes_points[:, 1] <= 0.52
            return int(np.count_nonzero(in_x & in_y))

        return min(available, key=occupancy)

    def resizeEvent(self, event) -> None:
        if not hasattr(self, "_anchored_limits"):
            super().resizeEvent(event)
            return
        manually_positioned = self._manually_positioned()
        super().resizeEvent(event)
        if not manually_positioned:
            self._fit_view()
        # A manual view deliberately retains Matplotlib's resize adjustment;
        # most importantly, it is never replaced by the automatic box fit.

    @property
    def frame_count(self) -> int:
        return sum(report.n_samples for report in self.reports)

    def pose_sample(self, frame: int | None = None) -> tuple[PathEvalReport, int] | None:
        if not self.reports or not self.frame_count:
            return None
        offset = self.current_frame if frame is None else int(np.clip(frame, 0, self.frame_count - 1))
        for report in self.reports:
            if offset < report.n_samples:
                return report, offset
            offset -= report.n_samples
        return None

    def set_mode(self, mode: str) -> None:
        if mode not in ("view", "animation"):
            raise ValueError("mode must be view or animation")
        self.mode = mode
        self._update_label_visibility()
        self.draw_idle()

    def set_pose(self, frame: int) -> None:
        self.show_pose(frame)

    def show_pose(self, frame: int) -> None:
        if self.frame_count == 0:
            self._pose_assembled = False
            self._clear_main_linkage()
            self._update_overlay_poses()
            return
        # The active path report owns the shared pose clock. Multi-goal mode
        # deliberately has no main linkage, but its overlays must still tick.
        self.current_frame = int(np.clip(frame, 0, self.frame_count - 1))
        if self._linkage_visible and self.params is not None and self.reports:
            pose = _pose_at_frame(self.reports, self.params, self.current_frame)
            if pose is None:
                self._pose_assembled = False
                self._clear_main_linkage()
            else:
                self._pose_assembled = True
                left, right, foot, segments = pose
                _set_segments(self._bar_artists, segments)
                self._joint_artist.set_data([left[0], right[0]], [left[1], right[1]])
                self._foot_artist.set_data([foot[0]], [foot[1]])
                first = np.asarray(self.params.base_left)
                second = np.asarray(self.params.base_right)
                self._place_label("d", first, second, f"d = {self.params.d:.1f} mm", 10.0)
                self._place_label("a_left", first, left, f"a = {self.params.a:.1f} mm", 9.0)
                self._place_label("a_right", second, right, f"a = {self.params.a:.1f} mm", -9.0)
                self._place_label("b_left", left, foot, f"b = {self.params.b:.1f} mm", -9.0)
                self._place_label("b_right", right, foot, f"b = {self.params.b:.1f} mm", 9.0)
        else:
            self._pose_assembled = False
            self._clear_main_linkage()
        self._update_label_visibility()
        self._update_overlay_poses()
        self.pose_changed.emit(self.current_frame)
        self.draw_idle()

    def _clear_main_linkage(self) -> None:
        for artist in (*self._bar_artists, self._joint_artist, self._foot_artist):
            artist.set_data([], [])

    def _place_label(self, name: str, start: np.ndarray, end: np.ndarray, text: str, offset: float) -> None:
        delta = end - start
        length = max(float(np.linalg.norm(delta)), 1e-9)
        normal = np.array([-delta[1], delta[0]]) / length
        position = (start + end) / 2.0 + offset * normal
        artist = self._bar_labels[name]
        artist.set_position(position)
        artist.set_text(text)

    def _update_label_visibility(self) -> None:
        visible = self.mode == "view" and self._linkage_visible and self._pose_assembled
        for artist in self._bar_labels.values():
            artist.set_visible(visible)

    def set_goal_overlays(self, results: dict[str, MultiPathReport], visible_goals: set[str]) -> None:
        for artists in self._overlay_artists.values():
            for artist in artists:
                artist.remove()
        self._overlay_artists.clear()
        self._overlay_results = results
        self._visible_goals = set(visible_goals)
        for goal in self._visible_goals:
            result = results.get(goal)
            if result is None:
                continue
            color = goal_color(goal)
            self._overlay_artists[goal] = [
                self.ax.plot([], [], lw=1.8, color=color, ls="-" if index < 2 else "--", alpha=0.85)[0]
                for index in range(4)
            ]
        self._update_overlay_poses()
        self._sync_legend()
        self.draw_idle()

    def _update_overlay_poses(self) -> None:
        for goal, artists in self._overlay_artists.items():
            result = self._overlay_results.get(goal)
            if result is None:
                continue
            report = result.verified_report if hasattr(result, "verified_report") else result
            pose = _pose_at_frame(report.reports, result.params, self.current_frame)
            if pose is None:
                _set_segments(artists, ())
            else:
                _set_segments(artists, pose[3])

    def _update_violation_markers(self) -> None:
        if self.box is None:
            self._violation_markers.set_data([], [])
            return
        points = _collect_violation_points(self.reports, self.box, self.mount)
        if points.size:
            self._violation_markers.set_data(points[:, 0], points[:, 1])
        else:
            self._violation_markers.set_data([], [])

    # -- Canvas editor -----------------------------------------------------

    def set_editor_mode(self, mode: str) -> None:
        if mode not in EDITOR_MODES:
            raise ValueError(f"unknown canvas editor mode: {mode}")
        self.editor_mode = mode
        self.draw_enabled = mode == "freehand"
        self._stroke_active = False
        self._move_active = False
        self._drag_target = None
        self._stroke.clear()
        self._clear_previews()
        if mode != "motor_pair":
            self.cancel_motor_pair()
        if self.toolbar is not None and mode != "view":
            for action in self.toolbar.actions():
                if action.text() in ("Pan", "Zoom") and action.isChecked():
                    action.setChecked(False)
            self.toolbar.mode = ""
        self.status_message.emit("Click two points to finish a waypoint loop." if mode == "waypoints" else "")
        self.draw_idle()

    def set_selected_path(self, index: int) -> None:
        self.selected_path_index = int(np.clip(index, 0, max(0, len(self.paths) - 1)))

    def set_active_path(self, index: int) -> None:
        """Emphasize the walk/preview path without changing the edit target."""
        self.active_path_index = int(np.clip(index, 0, max(0, len(self.paths) - 1)))
        for path_index, artist in enumerate(self._path_artists):
            active = path_index == self.active_path_index
            artist.set_linewidth(2.8 if active else 1.0)
            artist.set_linestyle("-" if active else "--")
            artist.set_alpha(1.0 if active else 0.28)
            artist.set_zorder(5 if active else 2)
        self.draw_idle()

    def set_drawing(self, enabled: bool) -> None:
        # Backward-compatible entry point for the Prompt 5 draw button.
        self.set_editor_mode("freehand" if enabled else "view")

    def _event_point(self, event) -> np.ndarray | None:
        if event.xdata is None or event.ydata is None:
            return None
        return np.array([float(event.xdata), float(event.ydata)], dtype=float)

    def _event_display_point(self, event) -> np.ndarray | None:
        """Return stable screen pixels for feedback-free drag navigation."""
        x, y = getattr(event, "x", None), getattr(event, "y", None)
        if x is not None and y is not None:
            return np.array([float(x), float(y)], dtype=float)
        point = self._event_point(event)
        if point is None:
            return None
        return np.asarray(self.ax.transData.transform(point), dtype=float)

    @staticmethod
    def _left(event) -> bool:
        try:
            return int(event.button) == 1
        except (TypeError, ValueError):
            return str(event.button).lower() == "left"

    def _mouse_press(self, event) -> None:
        if event.xdata is None or event.ydata is None:
            return
        if int(getattr(event, "button", 0)) in (2, 3):
            self._begin_pan(event)
            return
        if not self._left(event):
            return
        point = self._event_point(event)
        if self.motor_placement is not None:
            self.motor_placement = None
            self._pending_motor_point = (float(point[0]), float(point[1]))
            self.motors_changed.emit()
            return
        if self.editor_mode == "motor_pair":
            self._place_motor_pair_point(point)
            return
        if self.editor_mode == "motors":
            self._drag_target = self._pick_motor(event)
            if self._drag_target is not None and self.mount is not None:
                origin = self.mount.motor_a if self._drag_target == "A" else self.mount.motor_b
                self._drag_offset = point - np.asarray(origin)
                self._drag_motor(point)
            return
        if self.editor_mode == "freehand":
            self._stroke_active = True
            self._stroke = [(float(point[0]), float(point[1]))]
            self._update_stroke_preview()
            return
        if self.editor_mode == "waypoints":
            if bool(getattr(event, "dblclick", False)) and len(self._stroke) >= 3:
                self._finish_waypoints()
                return
            self._stroke.append((float(point[0]), float(point[1])))
            self._update_stroke_preview()
            return
        if self.editor_mode == "move" and self.paths:
            self._move_active = True
            self._move_origin = point
            self._move_snapshot = np.array(self.paths[self.selected_path_index].points, copy=True)
            return
        self._begin_pan(event)

    def _mouse_move(self, event) -> None:
        if self._pan_origin is not None and self._pan_limits is not None:
            display = self._event_display_point(event)
            if display is None:
                return
            (x_min, x_max), (y_min, y_max) = self._pan_limits
            delta = display - self._pan_origin
            # Data coordinates change whenever the limits move. Using them as
            # the drag origin creates feedback and the familiar elastic/sticky
            # pan. Screen pixels remain fixed for the duration of the drag.
            dx = delta[0] * (x_max - x_min) / max(float(self.ax.bbox.width), 1.0)
            dy = delta[1] * (y_max - y_min) / max(float(self.ax.bbox.height), 1.0)
            self.ax.set_xlim(x_min - dx, x_max - dx)
            self.ax.set_ylim(y_min - dy, y_max - dy)
            self.ax.set_autoscale_on(False)
            self.draw_idle()
            return
        point = self._event_point(event)
        if point is None:
            return
        if self.editor_mode == "motor_pair" and self._pending_motor_a is not None:
            first = self._pending_motor_a
            self._motor_rubber_band.set_data([first[0], point[0]], [first[1], point[1]])
            self.draw_idle()
            return
        if self._drag_target is not None:
            self._drag_motor(point)
            return
        if self._move_active:
            moved = self._move_snapshot + (point - self._move_origin)
            self._preview_moved_path(moved)
            return
        if self._stroke_active:
            candidate = (float(point[0]), float(point[1]))
            if np.linalg.norm(point - np.asarray(self._stroke[-1])) >= 1.0:
                self._stroke.append(candidate)
                self._update_stroke_preview()
            return

    def _mouse_release(self, event) -> None:
        if self._stroke_active:
            self._stroke_active = False
            if len(self._stroke) >= 3:
                points = chaikin_smooth(np.asarray(self._stroke), self.smoothing_iterations)
                self._drawn_points = snap_path_to_ground(TaskPath(points, "Drawn Path")).points
                self.paths_changed.emit()
            self._stroke.clear()
            self._clear_previews()
            self.draw_idle()
        if self._move_active:
            self._move_active = False
            moved = snap_path_to_ground(
                TaskPath(self._move_snapshot, self.paths[self.selected_path_index].name)
            ).points
            # The last preview is authoritative: preserve its horizontal drag,
            # then only translate vertically onto y=0.
            if self.paths:
                current = self.paths[self.selected_path_index].points
                moved = snap_path_to_ground(TaskPath(current, self.paths[self.selected_path_index].name)).points
            self._preview_moved_path(moved)
            self.path_move_finished.emit(self.selected_path_index, np.array(moved, copy=True))
            self._move_snapshot = np.zeros((0, 2))
        if self._drag_target is not None:
            self._drag_target = None
            self.motors_changed.emit()
        self._pan_origin = None
        self._pan_limits = None

    def _mouse_scroll(self, event) -> None:
        if event.xdata is None or event.ydata is None:
            return
        step = float(getattr(event, "step", 0.0) or 0.0)
        if step == 0.0:
            return
        factor = 0.85 if step > 0 else 1.0 / 0.85
        x, y = float(event.xdata), float(event.ydata)
        x_min, x_max = self.ax.get_xlim()
        y_min, y_max = self.ax.get_ylim()
        x_span = x_max - x_min
        y_span = y_max - y_min
        max_zoom = (
            max(MAX_ZOOM_SPAN_MM, 5.0 * max(self.box.width_mm, self.box.height_mm))
            if self.box is not None
            else MAX_ZOOM_SPAN_MM
        )
        new_x_span = float(np.clip(x_span * factor, MIN_ZOOM_SPAN_MM, max_zoom))
        new_y_span = float(np.clip(y_span * factor, MIN_ZOOM_SPAN_MM, max_zoom))
        # Keep the cursor at the same relative viewport position, including
        # when an axis reaches its zoom limit before the other axis.
        new_x_min = x - new_x_span * (x - x_min) / x_span
        new_y_min = y - new_y_span * (y - y_min) / y_span
        self.ax.set_xlim(new_x_min, new_x_min + new_x_span)
        self.ax.set_ylim(new_y_min, new_y_min + new_y_span)
        self.ax.set_autoscale_on(False)
        self.draw_idle()

    def _begin_pan(self, event) -> None:
        self._pan_origin = self._event_display_point(event)
        self._pan_limits = (self.ax.get_xlim(), self.ax.get_ylim())
        self.ax.set_autoscale_on(False)

    def _update_stroke_preview(self) -> None:
        if not self._stroke:
            self._preview_line.set_data([], [])
            self._preview_points.set_data([], [])
            self.draw_idle()
            return
        points = np.asarray(self._stroke)
        if self.editor_mode == "waypoints" and len(points) >= 3:
            points = np.vstack((points, points[0]))
        self._preview_line.set_data(points[:, 0], points[:, 1])
        raw = np.asarray(self._stroke)
        self._preview_points.set_data(raw[:, 0], raw[:, 1])
        self.draw_idle()

    def _finish_waypoints(self) -> None:
        points = chaikin_smooth(np.asarray(self._stroke), self.smoothing_iterations)
        self._drawn_points = snap_path_to_ground(TaskPath(points, "Drawn Path")).points
        self._stroke.clear()
        self._clear_previews()
        self.paths_changed.emit()
        self.draw_idle()

    def _preview_moved_path(self, points: np.ndarray) -> None:
        index = self.selected_path_index
        path = self.paths[index]
        moved = TaskPath(points, path.name)
        mutable = list(self.paths)
        mutable[index] = moved
        self.paths = tuple(mutable)
        closed = np.vstack((points, points[0]))
        self._path_artists[index].set_data(closed[:, 0], closed[:, 1])
        self.path_preview_changed.emit(index, np.array(points, copy=True))
        self.draw_idle()

    def _pick_motor(self, event) -> str | None:
        if self.mount is None:
            return None
        candidates = {"A": np.asarray(self.mount.motor_a), "B": np.asarray(self.mount.motor_b)}
        if getattr(event, "x", None) is not None and getattr(event, "y", None) is not None:
            distances = {
                name: float(np.hypot(*(np.asarray(self.ax.transData.transform(point)) - np.array([event.x, event.y]))))
                for name, point in candidates.items()
            }
            name = min(distances, key=distances.get)
            return name if distances[name] <= 14.0 else None
        point = self._event_point(event)
        distances = {name: float(np.linalg.norm(point - origin)) for name, origin in candidates.items()}
        name = min(distances, key=distances.get)
        return name if distances[name] <= 12.0 else None

    def _drag_motor(self, point: np.ndarray) -> None:
        if self.mount is None or self._drag_target is None:
            return
        moved = point - self._drag_offset
        first, second = self.mount.motor_a, self.mount.motor_b
        if self._drag_target == "A":
            first = (float(moved[0]), float(moved[1]))
        else:
            second = (float(moved[0]), float(moved[1]))
        self.mount = MotorMount(first, second)
        self._update_motor_artists()
        self._update_violation_markers()
        if self.box is not None:
            x_low, x_high, y_low, y_high = self.box.clearance_bounds
            if not (x_low <= moved[0] <= x_high and y_low <= moved[1] <= y_high):
                self._status.set_text(f"box_wall: Motor {self._drag_target} is outside the fixed clearance region")
        self.motor_dragged.emit(self._drag_target, moved)
        self.draw_idle()

    def _update_motor_artists(self) -> None:
        if self.mount is None:
            return
        self._motor_artist.set_data(
            [self.mount.motor_a[0], self.mount.motor_b[0]], [self.mount.motor_a[1], self.mount.motor_b[1]]
        )
        self._chassis_artist.set_data(
            [self.mount.motor_a[0], self.mount.motor_b[0]], [self.mount.motor_a[1], self.mount.motor_b[1]]
        )

    def _place_motor_pair_point(self, point: np.ndarray) -> None:
        if self._pending_motor_a is None:
            self._pending_motor_a = np.array(point, copy=True)
            self._pending_motor_marker.set_data([point[0]], [point[1]])
            self.status_message.emit("Motor A placed — click to place Motor B")
            self.draw_idle()
            return
        first = self._pending_motor_a.copy()
        if np.linalg.norm(point - first) < 10.0:
            self.status_message.emit("Motors A and B must be at least 10 mm apart")
            self.draw_idle()
            return
        self.cancel_motor_pair()
        self.motor_pair_placed.emit(first, np.array(point, copy=True))

    def cancel_motor_pair(self) -> bool:
        pending = self._pending_motor_a is not None
        self._pending_motor_a = None
        self._pending_motor_marker.set_data([], [])
        self._motor_rubber_band.set_data([], [])
        return pending

    def undo_point(self) -> None:
        if self._stroke:
            self._stroke.pop()
            self._update_stroke_preview()

    def clear_path(self) -> None:
        if self._stroke:
            self._stroke.clear()
            self._clear_previews()
            self.draw_idle()
        elif self.paths:
            self.clear_path_requested.emit(self.selected_path_index)

    def _clear_previews(self) -> None:
        self._preview_line.set_data([], [])
        self._preview_points.set_data([], [])

    def _key_press(self, event) -> None:
        if str(getattr(event, "key", "")).lower() in ("escape", "esc"):
            self._stroke.clear()
            self._stroke_active = False
            self._move_active = False
            self._clear_previews()
            self.cancel_motor_pair()
            self.draw_idle()

    def consume_drawn_points(self) -> np.ndarray | None:
        points = self._drawn_points
        self._drawn_points = None
        return points

    def consume_motor_point(self) -> tuple[float, float] | None:
        point = self._pending_motor_point
        self._pending_motor_point = None
        return point


def _pose_at_frame(
    reports: Sequence[PathEvalReport], params: MechanismParams, frame: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[np.ndarray, np.ndarray], ...]] | None:
    if not reports or not sum(report.n_samples for report in reports):
        return None
    frame_count = sum(report.n_samples for report in reports)
    offset = int(np.clip(frame, 0, frame_count - 1))
    selected = reports[0]
    for candidate in reports:
        if offset < candidate.n_samples:
            selected = candidate
            break
        offset -= candidate.n_samples
    index = min(offset, selected.n_samples - 1)
    left = selected.knee_left[index]
    right = selected.knee_right[index]
    foot = selected.p_target[index]
    # Margin, knee-height, wall, continuity, and even FK diagnostic failures
    # still have a useful closed-form pose. Only non-assembling IK is skipped.
    if not np.all(np.isfinite(np.concatenate((left, right, foot)))):
        return None
    first = np.asarray(params.base_left)
    second = np.asarray(params.base_right)
    segments = ((first, left), (second, right), (left, foot), (right, foot))
    return left, right, foot, segments


def _set_segments(artists: Sequence, segments: Sequence) -> None:
    for artist, segment in zip(artists, segments):
        start, end = segment
        artist.set_data([start[0], end[0]], [start[1], end[1]])
    if not segments:
        for artist in artists:
            artist.set_data([], [])


def _collect_violation_points(
    reports: Sequence[PathEvalReport], box: BoundingBox, mount: MotorMount | None
) -> np.ndarray:
    """Locate invalid targets and offending joints for non-blocking red crosses."""
    offending: list[np.ndarray] = []
    x_low, x_high, y_low, y_high = box.clearance_bounds
    if mount is not None:
        for point in (np.asarray(mount.motor_a), np.asarray(mount.motor_b)):
            if not (x_low <= point[0] <= x_high and y_low <= point[1] <= y_high):
                offending.append(point.reshape(1, 2))
    for report in reports:
        targets = np.asarray(report.p_target)
        if not len(targets):
            continue
        invalid = ~np.asarray(report.valid, dtype=bool)
        if np.any(invalid):
            offending.append(targets[invalid])
        left = np.asarray(report.knee_left)
        right = np.asarray(report.knee_right)
        for knees in (left, right):
            finite = np.all(np.isfinite(knees), axis=1)
            low = finite & (knees[:, 1] <= targets[:, 1] + 1e-6)
            if np.any(low):
                offending.append(knees[low])
        for values, threshold in ((report.mu1, 0.05), (report.mu2, 0.05)):
            bad = np.isfinite(values) & (values < threshold)
            if np.any(bad):
                offending.append(targets[bad])
        for array in (targets, left, right):
            finite = np.all(np.isfinite(array), axis=1)
            outside = finite & (
                (array[:, 0] < x_low)
                | (array[:, 0] > x_high)
                | (array[:, 1] < y_low)
                | (array[:, 1] > y_high)
            )
            if np.any(outside):
                offending.append(array[outside])
    if not offending:
        return np.zeros((0, 2))
    return np.vstack(offending)

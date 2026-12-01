"""Persistent Matplotlib artists for static dimensions and clean animation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
from PySide6.QtCore import Signal

from leg_studio_v2.core.packaging import BoundingBox, MotorMount
from leg_studio_v2.core.paths import chaikin_smooth
from leg_studio_v2.core.types import (
    FabricationToleranceReport,
    MechanismParams,
    MultiPathReport,
    PathEvalReport,
    TaskPath,
)


GOAL_COLORS = {
    "minimize_size": "#2563eb",
    "balanced": "#7c3aed",
    "maximize_robustness": "#059669",
}


class LegCanvas(FigureCanvasQTAgg):
    pose_changed = Signal(int)
    paths_changed = Signal()
    motors_changed = Signal()

    def __init__(self, parent=None) -> None:
        self.figure = Figure(figsize=(7, 6), tight_layout=True)
        super().__init__(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_xlabel("x (mm)")
        self.ax.set_ylabel("y (mm)")
        self.ax.xaxis.set_major_locator(MultipleLocator(20.0))
        self.ax.yaxis.set_major_locator(MultipleLocator(20.0))
        self.ax.grid(True, alpha=0.25)
        self.paths: tuple[TaskPath, ...] = ()
        self.reports: tuple[PathEvalReport, ...] = ()
        self.params: MechanismParams | None = None
        self.box: BoundingBox | None = None
        self.mount: MotorMount | None = None
        self.tolerance: FabricationToleranceReport | None = None
        self.mode = "view"
        self.current_frame = 0
        self.draw_enabled = False
        self.smoothing_iterations = 2
        self.motor_placement: str | None = None
        self._stroke: list[tuple[float, float]] = []
        self._path_artists = []
        self._overlay_artists: dict[str, list] = {}
        self._overlay_results = {}
        self._visible_goals: set[str] = set()
        self._linkage_visible = False

        self._chassis_artist = self.ax.plot([], [], lw=3.0, ls="-", color="#4a4a4a")[0]
        bar_styles = (
            ("#2563eb", "-"),
            ("#f59e0b", "-"),
            ("#2563eb", "--"),
            ("#f59e0b", "--"),
        )
        self._bar_artists = [
            self.ax.plot([], [], lw=3.0, color=color, ls=linestyle)[0]
            for color, linestyle in bar_styles
        ]
        self._joint_artist = self.ax.plot([], [], "o", ms=5, color="#202832")[0]
        self._motor_artist = self.ax.plot(
            [], [], linestyle="none", marker="s", ms=8, color="#4a4a4a"
        )[0]
        self._bar_labels = {
            name: self.ax.text(
                0.0,
                0.0,
                "",
                fontsize=9,
                color="#17202a",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5},
            )
            for name in ("d", "a_left", "a_right", "b_left", "b_right")
        }
        self._summary = self.ax.text(
            0.98,
            0.02,
            "",
            transform=self.ax.transAxes,
            ha="right",
            va="bottom",
            bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "#aab2bd"},
        )
        self._status = self.ax.text(
            0.02,
            0.98,
            "",
            transform=self.ax.transAxes,
            va="top",
            color="#9f1239",
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
        )
        self._margin_artists = [Rectangle((0, 0), 1, 1, facecolor="#ef4444", alpha=0.20, edgecolor="none") for _ in range(3)]
        self._box_artist = Rectangle((0, 0), 1, 1, fill=False, lw=1.8, edgecolor="#000000")
        self._clearance_artist = Rectangle((0, 0), 1, 1, fill=False, ls="--", lw=1.0, edgecolor="#c23b3b")
        for artist in (*self._margin_artists, self._box_artist, self._clearance_artist):
            self.ax.add_patch(artist)
            artist.set_visible(False)
        self._chassis_artist.set_visible(False)
        self._motor_artist.set_visible(False)
        self._clear_main_linkage()
        self.ax.set_xlim(-15.0, 255.0)
        self.ax.set_ylim(-15.0, 255.0)
        self.mpl_connect("button_press_event", self._mouse_press)
        self.mpl_connect("motion_notify_event", self._mouse_move)
        self.mpl_connect("button_release_event", self._mouse_release)

    @property
    def bar_labels(self):
        return self._bar_labels

    @property
    def linkage_visible(self) -> bool:
        return self._linkage_visible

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
    ) -> None:
        self.paths = tuple(paths)
        self.box = box
        self.mount = mount
        self.params = params
        resolved = report.verified_report if hasattr(report, "verified_report") else report
        self._linkage_visible = bool(params is not None and resolved is not None and show_linkage)
        self.reports = tuple(resolved.reports) if self._linkage_visible and resolved is not None else ()
        self.tolerance = tolerance
        self._status.set_text(status_message)

        for artist in self._path_artists:
            artist.remove()
        self._path_artists = []
        colors = ("#111827", "#0f766e", "#7c3aed", "#b45309")
        for index, path in enumerate(self.paths):
            points = np.vstack((path.points, path.points[0]))
            artist = self.ax.plot(
                points[:, 0], points[:, 1], lw=1.4, color=colors[index % len(colors)], label=path.name
            )[0]
            self._path_artists.append(artist)

        scene_visible = bool(self.paths)
        self._box_artist.set_bounds(box.x_min, box.y_min, box.width_mm, box.height_mm)
        self._clearance_artist.set_bounds(
            box.x_min + box.wall_margin_mm,
            box.y_min,
            box.width_mm - 2.0 * box.wall_margin_mm,
            box.height_mm - box.wall_margin_mm,
        )
        margin = box.wall_margin_mm
        self._margin_artists[0].set_bounds(box.x_min, box.y_min, margin, box.height_mm)
        self._margin_artists[1].set_bounds(
            box.x_min + margin,
            box.y_max - margin,
            box.width_mm - 2.0 * margin,
            margin,
        )
        self._margin_artists[2].set_bounds(
            box.x_max - margin, box.y_min, margin, box.height_mm
        )
        for artist in (*self._margin_artists, self._box_artist, self._clearance_artist):
            artist.set_visible(scene_visible)
        self._motor_artist.set_visible(scene_visible)
        self._chassis_artist.set_visible(scene_visible)
        self._motor_artist.set_data(
            [mount.motor_a[0], mount.motor_b[0]], [mount.motor_a[1], mount.motor_b[1]]
        )
        self._chassis_artist.set_data(
            [mount.motor_a[0], mount.motor_b[0]], [mount.motor_a[1], mount.motor_b[1]]
        )
        if not scene_visible:
            self._motor_artist.set_data([], [])
            self._chassis_artist.set_data([], [])

        self._update_summary(resolved)
        self.ax.set_xlim(box.x_min - 15.0, box.x_max + 15.0)
        self.ax.set_ylim(box.y_min - 15.0, box.y_max + 15.0)
        self.current_frame = min(self.current_frame, max(0, self.frame_count - 1))
        self._clear_main_linkage()
        self._update_label_visibility()
        if self._linkage_visible:
            self.show_pose(self.current_frame)
        else:
            self._update_overlay_poses()
        self.draw_idle()

    def _update_summary(self, report: MultiPathReport | None) -> None:
        if self.params is None or report is None or not self._linkage_visible:
            self._summary.set_text("")
            return
        lines = [
            f"Moving length L = {self.params.total_length:.1f} mm",
            f"Worst margin = {report.worst_margin:.4f}",
        ]
        if self.tolerance is not None:
            lines.append(
                f"±{self.tolerance.delta_mm:g} mm tol: {self.tolerance.corners_passed}/4 "
                f"({self.tolerance.pass_rate_pct:g}% pass) — {self.tolerance.verdict}"
            )
        self._summary.set_text("\n".join(lines))

    @property
    def frame_count(self) -> int:
        return sum(report.n_samples for report in self.reports)

    def set_mode(self, mode: str) -> None:
        if mode not in ("view", "animation"):
            raise ValueError("mode must be view or animation")
        self.mode = mode
        self._update_label_visibility()
        self.draw_idle()

    def set_pose(self, frame: int) -> None:
        self.show_pose(frame)

    def show_pose(self, frame: int) -> None:
        if not self._linkage_visible or self.params is None or not self.reports or self.frame_count == 0:
            self._clear_main_linkage()
            self._update_overlay_poses()
            return
        self.current_frame = int(np.clip(frame, 0, self.frame_count - 1))
        pose = _pose_at_frame(self.reports, self.params, self.current_frame)
        if pose is None:
            self._clear_main_linkage()
        else:
            left, right, foot, segments = pose
            _set_segments(self._bar_artists, segments)
            self._joint_artist.set_data(
                [left[0], right[0], foot[0]], [left[1], right[1], foot[1]]
            )
            first = np.asarray(self.params.base_left)
            second = np.asarray(self.params.base_right)
            self._place_label("d", first, second, f"d = {self.params.d:.1f} mm", 10.0)
            self._place_label("a_left", first, left, f"a = {self.params.a:.1f} mm", 9.0)
            self._place_label("a_right", second, right, f"a = {self.params.a:.1f} mm", -9.0)
            self._place_label("b_left", left, foot, f"b = {self.params.b:.1f} mm", -9.0)
            self._place_label("b_right", right, foot, f"b = {self.params.b:.1f} mm", 9.0)
        self._update_label_visibility()
        self._update_overlay_poses()
        self.pose_changed.emit(self.current_frame)
        self.draw_idle()

    def _clear_main_linkage(self) -> None:
        for artist in (*self._bar_artists, self._joint_artist):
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
        visible = self.mode == "view" and self._linkage_visible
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
            color = GOAL_COLORS[goal]
            self._overlay_artists[goal] = [
                self.ax.plot(
                    [], [], lw=1.8, color=color, ls="-" if index < 2 else "--", alpha=0.85
                )[0]
                for index in range(4)
            ]
        self._update_overlay_poses()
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

    def set_drawing(self, enabled: bool) -> None:
        self.draw_enabled = bool(enabled)
        self._stroke.clear()

    def _mouse_press(self, event) -> None:
        if event.xdata is None or event.ydata is None or event.button != 1:
            return
        if self.motor_placement is not None:
            self.motor_placement = None
            self.motors_changed.emit()
            self._pending_motor_point = (float(event.xdata), float(event.ydata))
            return
        if self.draw_enabled:
            self._stroke = [(float(event.xdata), float(event.ydata))]

    def _mouse_move(self, event) -> None:
        if not self.draw_enabled or not self._stroke or event.xdata is None or event.ydata is None:
            return
        point = (float(event.xdata), float(event.ydata))
        if np.linalg.norm(np.asarray(point) - np.asarray(self._stroke[-1])) >= 1.5:
            self._stroke.append(point)

    def _mouse_release(self, event) -> None:
        if self.draw_enabled and len(self._stroke) >= 3:
            points = chaikin_smooth(np.asarray(self._stroke), self.smoothing_iterations)
            self._drawn_points = points
            self._stroke.clear()
            self.paths_changed.emit()

    def consume_drawn_points(self) -> np.ndarray | None:
        points = getattr(self, "_drawn_points", None)
        self._drawn_points = None
        return points

    def consume_motor_point(self) -> tuple[float, float] | None:
        point = getattr(self, "_pending_motor_point", None)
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
    if not selected.valid[index]:
        return None
    left = selected.knee_left[index]
    right = selected.knee_right[index]
    foot = selected.p_target[index]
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

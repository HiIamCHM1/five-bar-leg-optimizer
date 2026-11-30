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
from leg_studio_v2.core.types import MechanismParams, MultiPathReport, TaskPath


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
        self.reports: tuple = ()
        self.params: MechanismParams | None = None
        self.box: BoundingBox | None = None
        self.mount: MotorMount | None = None
        self.mode = "view"
        self.current_frame = 0
        self.draw_enabled = False
        self.smoothing_iterations = 2
        self.motor_placement: str | None = None
        self._stroke: list[tuple[float, float]] = []
        self._path_artists = []
        self._overlay_artists = {}
        self._bar_artists = [self.ax.plot([], [], lw=3.0, color="#2457a6")[0] for _ in range(4)]
        self._joint_artist = self.ax.plot([], [], "o", ms=5, color="#202832")[0]
        self._motor_artist = self.ax.plot([], [], "s", ms=8, color="#c23b3b")[0]
        self._bar_labels = {
            name: self.ax.text(0.0, 0.0, "", fontsize=9, color="#17202a", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5})
            for name in ("d", "a_left", "a_right", "b_left", "b_right")
        }
        self._summary = self.ax.text(
            0.02,
            0.98,
            "",
            transform=self.ax.transAxes,
            va="top",
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#aab2bd"},
        )
        self._box_artist = Rectangle((0, 0), 1, 1, fill=False, lw=1.8, edgecolor="#4b5563")
        self._clearance_artist = Rectangle((0, 0), 1, 1, fill=False, ls="--", lw=1.0, edgecolor="#c23b3b")
        self.ax.add_patch(self._box_artist)
        self.ax.add_patch(self._clearance_artist)
        self.mpl_connect("button_press_event", self._mouse_press)
        self.mpl_connect("motion_notify_event", self._mouse_move)
        self.mpl_connect("button_release_event", self._mouse_release)

    @property
    def bar_labels(self):
        return self._bar_labels

    def set_design(
        self,
        paths: Sequence[TaskPath],
        box: BoundingBox,
        mount: MotorMount,
        params: MechanismParams,
        report: MultiPathReport | None,
    ) -> None:
        self.paths = tuple(paths)
        self.box = box
        self.mount = mount
        self.params = params
        self.reports = () if report is None else report.verified_report.reports if hasattr(report, "verified_report") else report.reports
        for artist in self._path_artists:
            artist.remove()
        self._path_artists = []
        colors = ("#111827", "#0f766e", "#7c3aed", "#b45309")
        for index, path in enumerate(self.paths):
            points = np.vstack((path.points, path.points[0]))
            artist = self.ax.plot(points[:, 0], points[:, 1], lw=1.4, color=colors[index % len(colors)], label=path.name)[0]
            self._path_artists.append(artist)
        self._box_artist.set_bounds(box.x_min, box.y_min, box.width_mm, box.height_mm)
        self._clearance_artist.set_bounds(
            box.x_min + box.wall_margin_mm,
            box.y_min,
            box.width_mm - 2.0 * box.wall_margin_mm,
            box.height_mm - box.wall_margin_mm,
        )
        self._motor_artist.set_data([mount.motor_a[0], mount.motor_b[0]], [mount.motor_a[1], mount.motor_b[1]])
        self._summary.set_text(f"d = {params.d:.1f} mm   a = {params.a:.1f} mm   b = {params.b:.1f} mm")
        self.ax.set_xlim(box.x_min - 15.0, box.x_max + 15.0)
        self.ax.set_ylim(box.y_min - 15.0, box.y_max + 15.0)
        self.current_frame = min(self.current_frame, max(0, self.frame_count - 1))
        self.show_pose(self.current_frame)
        self.draw_idle()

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
        if self.params is None or not self.reports or self.frame_count == 0:
            return
        self.current_frame = int(np.clip(frame, 0, self.frame_count - 1))
        offset = self.current_frame
        report = self.reports[0]
        for candidate in self.reports:
            if offset < candidate.n_samples:
                report = candidate
                break
            offset -= candidate.n_samples
        index = min(offset, report.n_samples - 1)
        if not report.valid[index]:
            return
        left = report.knee_left[index]
        right = report.knee_right[index]
        foot = report.p_target[index]
        first = np.asarray(self.params.base_left)
        second = np.asarray(self.params.base_right)
        segments = ((first, left), (second, right), (left, foot), (right, foot))
        for artist, (start, end) in zip(self._bar_artists, segments):
            artist.set_data([start[0], end[0]], [start[1], end[1]])
        self._joint_artist.set_data(
            [left[0], right[0], foot[0]], [left[1], right[1], foot[1]]
        )
        self._place_label("d", first, second, f"d = {self.params.d:.1f} mm", 10.0)
        self._place_label("a_left", first, left, f"a = {self.params.a:.1f} mm", 9.0)
        self._place_label("a_right", second, right, f"a = {self.params.a:.1f} mm", -9.0)
        self._place_label("b_left", left, foot, f"b = {self.params.b:.1f} mm", -9.0)
        self._place_label("b_right", right, foot, f"b = {self.params.b:.1f} mm", 9.0)
        self.pose_changed.emit(self.current_frame)
        self.draw_idle()

    def _place_label(self, name: str, start: np.ndarray, end: np.ndarray, text: str, offset: float) -> None:
        delta = end - start
        length = max(float(np.linalg.norm(delta)), 1e-9)
        normal = np.array([-delta[1], delta[0]]) / length
        position = (start + end) / 2.0 + offset * normal
        artist = self._bar_labels[name]
        artist.set_position(position)
        artist.set_text(text)

    def _update_label_visibility(self) -> None:
        for artist in self._bar_labels.values():
            artist.set_visible(self.mode == "view")

    def set_goal_overlays(self, results: dict[str, MultiPathReport], visible_goals: set[str]) -> None:
        for artist in self._overlay_artists.values():
            artist.remove()
        self._overlay_artists.clear()
        colors = {"minimize_size": "#2563eb", "balanced": "#059669", "maximize_robustness": "#dc2626"}
        for goal in visible_goals:
            result = results.get(goal)
            if result is None:
                continue
            report = result.verified_report if hasattr(result, "verified_report") else result
            points = np.concatenate([item.p_target for item in report.reports], axis=0)
            self._overlay_artists[goal] = self.ax.plot(
                points[:, 0], points[:, 1], ":", lw=1.0, color=colors[goal], label=goal
            )[0]
        self.draw_idle()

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

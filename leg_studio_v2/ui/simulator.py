"""Interactive Z-stacked assembly viewport and synchronized motor telemetry."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from leg_studio_v2.core.io_project import MotorSelection
from leg_studio_v2.engineering.assembly import (
    AssemblyGeometry,
    build_assembly_geometry,
    dimensions_from_context,
    pose_from_profile,
    pose_from_report,
)
from leg_studio_v2.engineering.motor_control import MotorControlProfile
from .theme import (
    COLORS,
    apply_figure_theme,
    assembly_part_color,
    create_canvas,
    set_badge,
    set_status,
)


class AssemblyView(QWidget):
    """Matplotlib 3D view whose camera survives geometry-only animation updates."""

    def __init__(self) -> None:
        super().__init__()
        self.figure = Figure(figsize=(7.2, 5.2))
        self.canvas = create_canvas(self.figure)
        self.ax = self.figure.add_subplot(111, projection="3d")
        self.figure.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self.collections: dict[str, Poly3DCollection] = {}
        self.current_geometry: AssemblyGeometry | None = None
        self.path_points = np.zeros((0, 2))
        self._path_artist = None
        self._foot_artist = None
        self._camera = (22.0, -55.0)
        self.set_camera("Isometric 3D")

    def clear(self) -> None:
        self.current_geometry = None
        self.path_points = np.zeros((0, 2))
        self.collections = {}
        self._path_artist = None
        self._foot_artist = None
        self.ax.clear()
        self.ax.set_title("3D Assembly — add a Walk / Preview Path and show a design")
        apply_figure_theme(self.figure)
        self.canvas.draw_idle()

    def set_camera(self, preset: str) -> None:
        views = {
            "Isometric 3D": (22.0, -55.0),
            "Front (X-Y)": (0.0, -90.0),
            "Side Z-Stack (Y-Z)": (5.0, 0.0),
        }
        elev, azim = views[preset]
        self._camera = (elev, azim)
        self.ax.view_init(elev=elev, azim=azim)
        self.canvas.draw_idle()

    def set_geometry(self, geometry: AssemblyGeometry, path_points: np.ndarray) -> None:
        """Build static and dynamic artists once for a new mechanism/path."""
        camera = (float(self.ax.elev), float(self.ax.azim))
        self.ax.clear()
        self.current_geometry = geometry
        self.path_points = np.asarray(path_points, dtype=float).reshape(-1, 2)
        self.collections = {}
        for name, triangles in geometry.components.items():
            collection = Poly3DCollection(
                triangles,
                facecolor=assembly_part_color(name),
                edgecolor=COLORS.MESH_EDGE,
                linewidth=0.12,
                alpha=0.36 if name.startswith("hip_") else 0.94,
            )
            self.ax.add_collection3d(collection)
            self.collections[name] = collection
        self._draw_ground(geometry)
        points = self.path_points
        if len(points):
            closed = np.vstack((points, points[0]))
            self._path_artist = self.ax.plot(
                closed[:, 0], closed[:, 1], np.full(len(closed), geometry.z_dist),
                color=COLORS.ERROR, lw=1.8, ls="--", label="Target foot path",
            )[0]
        else:
            self._path_artist = None
        foot = geometry.points["foot"]
        self._foot_artist = self.ax.plot(
            [foot[0]], [foot[1]], [geometry.z_dist + geometry.dimensions.link_thickness_mm],
            marker="D", ms=6, color=COLORS.ERROR, linestyle="none",
        )[0]
        self._set_limits(geometry)
        self.ax.set_xlabel("X (mm)", labelpad=2)
        self.ax.set_ylabel("Y (mm)", labelpad=2)
        self.ax.set_zlabel("Z-stack (mm)", labelpad=2)
        self.ax.set_title("Real-dimension 5-bar assembly | distal links offset in Z", pad=4)
        self.ax.view_init(elev=camera[0], azim=camera[1])
        self._camera = camera
        apply_figure_theme(self.figure)
        self.canvas.draw_idle()

    def update_geometry(self, geometry: AssemblyGeometry) -> None:
        """Update existing Poly3D artists without resetting a mouse-orbit camera."""
        if not self.collections or set(self.collections) != set(geometry.components):
            self.set_geometry(geometry, self.path_points)
            return
        camera = (float(self.ax.elev), float(self.ax.azim))
        self.current_geometry = geometry
        for name, collection in self.collections.items():
            collection.set_verts(geometry.components[name])
        foot = geometry.points["foot"]
        if self._foot_artist is not None:
            self._foot_artist.set_data([foot[0]], [foot[1]])
            self._foot_artist.set_3d_properties(
                [geometry.z_dist + geometry.dimensions.link_thickness_mm]
            )
        # Matplotlib normally preserves these; assigning explicitly also covers
        # backends that recalculate the view while updating 3D collections.
        self.ax.view_init(elev=camera[0], azim=camera[1])
        self.canvas.draw_idle()

    def _draw_ground(self, geometry: AssemblyGeometry) -> None:
        points = np.asarray(list(geometry.points.values()), dtype=float)
        x_span = max(float(np.ptp(points[:, 0])), geometry.dimensions.motor_diameter_mm * 2.0, 80.0)
        x_mid = float(np.mean(points[:, 0]))
        z_values = [triangle[..., 2].min() for triangle in geometry.components.values()]
        z_values += [triangle[..., 2].max() for triangle in geometry.components.values()]
        z_low, z_high = min(z_values), max(z_values)
        x0, x1 = x_mid - 0.7 * x_span, x_mid + 0.7 * x_span
        z0, z1 = z_low - 12.0, z_high + 12.0
        ground = [[(x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1)]]
        self.ax.add_collection3d(
            Poly3DCollection(ground, facecolor=COLORS.LIGHT, edgecolor="none", alpha=0.18)
        )
        for x in np.linspace(x0, x1, 9):
            self.ax.plot([x, x], [0.0, 0.0], [z0, z1], color=COLORS.MUTED, lw=0.35, alpha=0.35)
        for z in np.linspace(z0, z1, 7):
            self.ax.plot([x0, x1], [0.0, 0.0], [z, z], color=COLORS.MUTED, lw=0.35, alpha=0.35)

    def _set_limits(self, geometry: AssemblyGeometry) -> None:
        points = np.asarray(list(geometry.points.values()), dtype=float)
        if len(self.path_points):
            points = np.vstack((points, self.path_points))
        pad = max(18.0, geometry.dimensions.link_width_mm)
        x_min, x_max = float(np.min(points[:, 0]) - pad), float(np.max(points[:, 0]) + pad)
        y_max = float(np.max(points[:, 1]) + pad)
        y_min = min(-0.12 * max(y_max, 80.0), -12.0)
        vertices = np.concatenate([tri.reshape(-1, 3) for tri in geometry.components.values()], axis=0)
        z_min, z_max = float(vertices[:, 2].min() - 8.0), float(vertices[:, 2].max() + 8.0)
        self.ax.set_xlim(x_min, x_max)
        self.ax.set_ylim(y_min, max(y_max, 50.0))
        self.ax.set_zlim(z_min, z_max)
        self.ax.set_box_aspect((x_max - x_min, max(y_max, 50.0) - y_min, max(z_max - z_min, 35.0)))


class MotorTelemetryPanel(QWidget):
    """Live frame card plus two profile-synchronized waveform axes."""

    def __init__(self) -> None:
        super().__init__()
        self.profiles: list[MotorControlProfile] = []
        self.profile: MotorControlProfile | None = None
        self.motor: MotorSelection | None = None
        card = QGroupBox("Live Motor Telemetry")
        card_layout = QVBoxLayout(card)
        self.time_label = QLabel("Time: no active profile")
        self.time_label.setWordWrap(True)
        self.time_label.setProperty("strong", True)
        set_status(self.time_label, "info")
        self.motor_a_label = QLabel("Motor A (Left Hip): —")
        self.motor_b_label = QLabel("Motor B (Right Hip): —")
        for label in (self.motor_a_label, self.motor_b_label):
            label.setWordWrap(True)
            label.setProperty("strong", True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.motor_a_direction = QLabel("HOLD")
        self.motor_b_direction = QLabel("HOLD")
        for badge in (self.motor_a_direction, self.motor_b_direction):
            set_badge(badge, "hold")
        card_layout.addWidget(self.time_label)
        self._direction_row(card_layout, self.motor_a_label, self.motor_a_direction)
        self._direction_row(card_layout, self.motor_b_label, self.motor_b_direction)
        self.peak_summary_label = QLabel("Peak RPM / Torque / RMS: —")
        self.peak_summary_label.setWordWrap(True)
        self.limit_status_label = QLabel("Motor limits: no motor selected")
        self.limit_status_label.setWordWrap(True)
        self.limit_status_label.setProperty("strong", True)
        set_status(self.limit_status_label, "muted")
        card_layout.addWidget(self.peak_summary_label)
        card_layout.addWidget(self.limit_status_label)

        self.waveform_figure = Figure(figsize=(5.0, 4.0), tight_layout=True)
        self.waveform_canvas = create_canvas(self.waveform_figure)
        self.speed_axis = self.waveform_figure.add_subplot(211)
        self.torque_axis = self.waveform_figure.add_subplot(212)
        self.speed_cursor = None
        self.torque_cursor = None
        self.speed_lines = []
        self.torque_lines = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(card, 0)
        layout.addWidget(self.waveform_canvas, 1)
        self.set_profiles([], None)

    @staticmethod
    def _direction_row(layout: QVBoxLayout, label: QLabel, badge: QLabel) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(label, 1)
        row.addWidget(badge, 0)
        layout.addLayout(row)

    def set_profiles(self, profiles: list[MotorControlProfile], motor: MotorSelection | None) -> None:
        self.profiles = list(profiles)
        self.motor = motor
        self.set_profile(0 if self.profiles else -1)

    def set_profile(self, index: int) -> None:
        self.profile = self.profiles[index] if 0 <= index < len(self.profiles) else None
        for axis in (self.speed_axis, self.torque_axis):
            axis.clear()
            axis.grid(True, alpha=0.35)
            axis.axhline(0.0, color=COLORS.MUTED, ls="--", lw=0.8)
        self.speed_lines = []
        self.torque_lines = []
        if self.profile is None:
            self.speed_axis.set_title("Motor Speed — no feasible active profile")
            self.torque_axis.set_title("Motor Torque")
            self.speed_axis.set_ylabel("RPM")
            self.torque_axis.set_ylabel("N·m")
            self.torque_axis.set_xlabel("Time (s)")
            self.speed_cursor = self.speed_axis.axvline(0.0, color=COLORS.ERROR, lw=1.1)
            self.torque_cursor = self.torque_axis.axvline(0.0, color=COLORS.ERROR, lw=1.1)
            self.time_label.setText("Time: no active profile | select a feasible Walk / Preview Path")
            self.motor_a_label.setText("Motor A (Left Hip): —")
            self.motor_b_label.setText("Motor B (Right Hip): —")
            self.peak_summary_label.setText("Peak RPM / Torque / RMS: —")
            self.limit_status_label.setText("Motor limits: no active profile")
            set_status(self.limit_status_label, "muted")
            apply_figure_theme(self.waveform_figure)
            self.waveform_canvas.draw_idle()
            return
        profile = self.profile
        series_colors = (COLORS.BLUE, COLORS.AMBER)
        self.speed_lines = [
            self.speed_axis.plot(profile.time_s, profile.rpm[:, column], lw=1.25,
                                 color=color, label=f"Motor {'A' if column == 0 else 'B'}")[0]
            for column, color in enumerate(series_colors)
        ]
        self.torque_lines = [
            self.torque_axis.plot(profile.time_s, profile.torque_nm[:, column], lw=1.25,
                                  color=color, label=f"Motor {'A' if column == 0 else 'B'}")[0]
            for column, color in enumerate(series_colors)
        ]
        self.speed_cursor = self.speed_axis.axvline(0.0, color=COLORS.ERROR, lw=1.1)
        self.torque_cursor = self.torque_axis.axvline(0.0, color=COLORS.ERROR, lw=1.1)
        self.speed_axis.set_title(f"Motor Speed | {profile.speed_scale:.1f}x")
        self.speed_axis.set_ylabel("RPM")
        self.torque_axis.set_title("Motor Torque")
        self.torque_axis.set_ylabel("N·m")
        self.torque_axis.set_xlabel("Time (s)")
        for axis in (self.speed_axis, self.torque_axis):
            axis.set_xlim(0.0, profile.period_s)
            axis.legend(loc="upper right")
        self._set_y_limits(self.speed_axis, profile.rpm)
        self._set_y_limits(self.torque_axis, profile.torque_nm)
        first, second = profile.requirements
        self.peak_summary_label.setText(
            f"A: Peak {first.peak_speed_rpm:.1f} RPM | {first.peak_torque_nm:.2f} N·m | "
            f"RMS {first.rms_torque_nm:.2f} N·m\n"
            f"B: Peak {second.peak_speed_rpm:.1f} RPM | {second.peak_torque_nm:.2f} N·m | "
            f"RMS {second.rms_torque_nm:.2f} N·m"
        )
        statuses = [first.within_selected_limits, second.within_selected_limits]
        if any(status is False for status in statuses):
            self.limit_status_label.setText("EXCEEDS LIMIT — review selected motor ratings")
            set_status(self.limit_status_label, "error")
        elif all(status is True for status in statuses):
            self.limit_status_label.setText("PASS — Motors A & B within selected limits")
            set_status(self.limit_status_label, "success")
        elif self.motor is not None and self.motor.motor_id:
            self.limit_status_label.setText("LIMITS N/A — selected/custom motor lacks torque or speed ratings")
            set_status(self.limit_status_label, "warning")
        else:
            self.limit_status_label.setText("Motor limits: no motor selected")
            set_status(self.limit_status_label, "muted")
        apply_figure_theme(self.waveform_figure)
        self.waveform_canvas.draw_idle()

    @staticmethod
    def _set_y_limits(axis, values: np.ndarray) -> None:
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        low = min(0.0, float(finite.min()) if finite.size else -1.0)
        high = max(0.0, float(finite.max()) if finite.size else 1.0)
        pad = max(0.5, 0.10 * (high - low))
        axis.set_ylim(low - pad, high + pad)

    def update_frame(self, index: int, report=None) -> None:
        if self.profile is None:
            if report is not None and 0 <= index < report.n_samples:
                q = np.rad2deg(report.q_wrapped[index])
                if np.all(np.isfinite(q)):
                    self.motor_a_label.setText(f"Motor A (Left Hip): q1 = {q[0]:.1f} deg | Speed/Torque: —")
                    self.motor_b_label.setText(f"Motor B (Right Hip): q2 = {q[1]:.1f} deg | Speed/Torque: —")
            return
        profile = self.profile
        index = int(np.clip(index, 0, len(profile.time_s) - 1))
        t = float(profile.time_s[index])
        self.time_label.setText(
            f"Time: t = {t:.3f} s / {profile.period_s:.3f} s  |  Speed: {profile.speed_scale:.1f}x"
        )
        for motor_index, (label, badge) in enumerate(
            ((self.motor_a_label, self.motor_a_direction), (self.motor_b_label, self.motor_b_direction))
        ):
            angle = float(np.rad2deg(profile.q_rad[index, motor_index]))
            rpm = float(profile.rpm[index, motor_index])
            torque = float(profile.torque_nm[index, motor_index])
            direction = str(profile.direction[index, motor_index])
            name = "A (Left Hip)" if motor_index == 0 else "B (Right Hip)"
            label.setText(
                f"Motor {name}: q{motor_index + 1} = {angle:.1f} deg  |  "
                f"Speed = {rpm:.1f} RPM  |  Torque = {torque:.2f} N·m"
            )
            arrow = "↺" if direction == "CCW" else "↻" if direction == "CW" else "·"
            badge.setText(f"{direction} {arrow}")
            set_badge(badge, "ccw" if direction == "CCW" else "cw" if direction == "CW" else "hold")
        # Only the cursor x arrays change during 20 FPS playback.
        self.speed_cursor.set_xdata([t, t])
        self.torque_cursor.set_xdata([t, t])
        self.waveform_canvas.draw_idle()


class AssemblySimulatorPanel(QWidget):
    """Playback controller sharing one frame index between 3D and telemetry."""

    pose_changed = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.params = None
        self.path = None
        self.path_report = None
        self.profiles: list[MotorControlProfile] = []
        self.manufacturing = None
        self.structural = None
        self.motor: MotorSelection | None = None
        self.current_frame = 0
        self._phase = 0.0
        self.assembly_view = AssemblyView()
        self.telemetry_panel = MotorTelemetryPanel()
        self.play_pause_button = QPushButton("Play")
        self.play_pause_button.setCheckable(True)
        self.speed_profile_combo = QComboBox()
        self.pose_slider = QSlider(Qt.Horizontal)
        self.pose_slider.setRange(0, 0)
        self.camera_buttons = {}
        controls = QGridLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self.play_pause_button, 0, 0)
        controls.addWidget(QLabel("Speed Profile"), 0, 1)
        controls.addWidget(self.speed_profile_combo, 0, 2)
        controls.addWidget(QLabel("Pose"), 0, 3)
        controls.addWidget(self.pose_slider, 0, 4, 1, 3)
        controls.setColumnStretch(4, 1)
        # Camera presets share a second row instead of imposing one very wide
        # native-font-dependent control row on the assembly pane.
        for index, name in enumerate(("Isometric 3D", "Front (X-Y)", "Side Z-Stack (Y-Z)")):
            button = QPushButton(name)
            button.clicked.connect(lambda _checked=False, preset=name: self.assembly_view.set_camera(preset))
            self.camera_buttons[name] = button
            controls.addWidget(button, 1, 2 * index, 1, 2)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addLayout(controls)
        left_layout.addWidget(self.assembly_view, 1)
        self.bottom_splitter = QSplitter(Qt.Horizontal)
        self.bottom_splitter.addWidget(left)
        self.bottom_splitter.addWidget(self.telemetry_panel)
        self.bottom_splitter.setStretchFactor(0, 62)
        self.bottom_splitter.setStretchFactor(1, 38)
        self.bottom_splitter.setSizes((620, 380))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.bottom_splitter)
        self.simulation_timer = QTimer(self)
        self.simulation_timer.setInterval(50)
        self.simulation_timer.timeout.connect(self._advance_frame)
        self.play_pause_button.toggled.connect(self._playback_toggled)
        self.speed_profile_combo.currentIndexChanged.connect(self._profile_changed)
        self.pose_slider.valueChanged.connect(self._slider_changed)
        self.clear()

    @property
    def current_profile(self) -> MotorControlProfile | None:
        index = self.speed_profile_combo.currentIndex()
        return self.profiles[index] if 0 <= index < len(self.profiles) else None

    @property
    def frame_count(self) -> int:
        profile = self.current_profile
        if profile is not None:
            return len(profile.time_s)
        return self.path_report.n_samples if self.path_report is not None else 0

    def clear(self) -> None:
        self.set_data(None, None, None, [], None, None, None)

    def set_data(self, params, path, path_report, profiles, manufacturing, structural, motor) -> None:
        was_playing = self.play_pause_button.isChecked()
        if was_playing:
            self.simulation_timer.stop()
        old_profile = self.current_profile
        phase = self._phase / max(1, self.frame_count)
        self.params = params
        self.path = path
        self.path_report = path_report
        self.profiles = list(profiles) if params is not None and path_report is not None else []
        self.manufacturing = manufacturing
        self.structural = structural
        self.motor = motor
        previous_speed = old_profile.speed_scale if old_profile is not None else 1.0
        self.speed_profile_combo.blockSignals(True)
        self.speed_profile_combo.clear()
        if self.profiles:
            for profile in self.profiles:
                self.speed_profile_combo.addItem(f"{profile.speed_scale:.1f}x", profile.speed_scale)
            selected = min(range(len(self.profiles)), key=lambda i: abs(self.profiles[i].speed_scale - previous_speed))
        else:
            for speed in (0.5, 1.0, 1.5, 2.0):
                self.speed_profile_combo.addItem(f"{speed:.1f}x", speed)
            selected = 1
        self.speed_profile_combo.setCurrentIndex(selected)
        self.speed_profile_combo.blockSignals(False)
        self.telemetry_panel.set_profiles(self.profiles, motor)
        self.telemetry_panel.set_profile(selected if self.profiles else -1)
        count = self.frame_count
        self.pose_slider.blockSignals(True)
        self.pose_slider.setRange(0, max(0, count - 1))
        self.current_frame = int(np.clip(round(phase * count), 0, max(0, count - 1))) if count else 0
        self._phase = float(self.current_frame)
        self.pose_slider.setValue(self.current_frame)
        self.pose_slider.blockSignals(False)
        self.play_pause_button.setEnabled(count > 1)
        self.speed_profile_combo.setEnabled(bool(self.profiles))
        if params is None:
            self.assembly_view.clear()
        else:
            self.refresh_geometry(rebuild=True)
        if was_playing and count > 1:
            self.simulation_timer.start()

    def _profile_changed(self, index: int) -> None:
        old_count = max(1, self.pose_slider.maximum() + 1)
        fraction = self.current_frame / old_count
        self.telemetry_panel.set_profile(index if self.profiles else -1)
        count = self.frame_count
        self.current_frame = int(np.clip(round(fraction * count), 0, max(0, count - 1))) if count else 0
        self._phase = float(self.current_frame)
        self.pose_slider.blockSignals(True)
        self.pose_slider.setRange(0, max(0, count - 1))
        self.pose_slider.setValue(self.current_frame)
        self.pose_slider.blockSignals(False)
        self.refresh_geometry()

    def _slider_changed(self, value: int) -> None:
        self.current_frame = int(value)
        self._phase = float(value)
        self.refresh_geometry()
        self.pose_changed.emit(int(value))

    def _playback_toggled(self, playing: bool) -> None:
        self.play_pause_button.setText("Pause" if playing else "Play")
        if playing and self.frame_count > 1:
            self.simulation_timer.start()
        else:
            self.simulation_timer.stop()

    def _advance_frame(self) -> None:
        count = self.frame_count
        if count <= 1:
            return
        profile = self.current_profile
        # Fixed real-time 50 ms steps: shorter-period profiles therefore play
        # faster by exactly their exported speed ratio.
        step = max(1.0, (profile.sample_rate_hz if profile is not None else 20.0) * 0.05)
        self._phase = (self._phase + step) % count
        self.current_frame = int(self._phase) % count
        self.pose_slider.blockSignals(True)
        self.pose_slider.setValue(self.current_frame)
        self.pose_slider.blockSignals(False)
        self.refresh_geometry()
        self.pose_changed.emit(self.current_frame)

    def refresh_geometry(self, rebuild: bool = False) -> None:
        if self.params is None or self.path is None:
            return
        profile = self.current_profile
        if profile is not None:
            pose = pose_from_profile(self.params, profile, self.current_frame)
        elif self.path_report is not None:
            pose = pose_from_report(self.params, self.path_report, self.current_frame)
        else:
            pose = None
        dimensions = dimensions_from_context(self.manufacturing, self.structural, self.motor)
        geometry = build_assembly_geometry(self.params, pose, dimensions)
        if rebuild:
            self.assembly_view.set_geometry(geometry, self.path.points)
        else:
            self.assembly_view.update_geometry(geometry)
        self.telemetry_panel.update_frame(self.current_frame, self.path_report)

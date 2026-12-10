"""Interactive Z-stacked assembly viewport and synchronized motor telemetry."""

from __future__ import annotations

import math
import time

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from PySide6.QtCore import QElapsedTimer, QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontDatabase, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from leg_studio_v2.core.io_project import MotorSelection
from leg_studio_v2.engineering.assembly import (
    build_assembly_geometry,
    dimensions_from_context,
    pose_from_profile,
    pose_from_report,
)
from leg_studio_v2.engineering.motor_control import MotorControlProfile
from .theme import (
    COLORS,
    apply_figure_theme,
    create_canvas,
    set_badge,
    set_status,
)
from .opengl_assembly import AssemblyView


def _speed_text(value: float) -> str:
    """Keep legacy one-decimal labels without rounding 0.25x to 0.2x."""
    return f"{value:.1f}" if float(value).is_integer() else f"{value:g}"


class MotorAngleDial(QWidget):
    """Lightweight QPainter circular rotary angle dial with sweep sector and direction cue."""

    def __init__(
        self,
        title: str,
        angle_symbol: str,
        accent_hex: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.angle_symbol = angle_symbol
        self.accent_hex = accent_hex
        self.current_angle_deg: float | None = None
        self.sweep_min_deg: float | None = None
        self.sweep_max_deg: float | None = None
        self.direction: str = "HOLD"
        self.setMinimumSize(96, 80)
        self.setFixedHeight(84)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_sweep(self, min_deg: float | None, max_deg: float | None) -> None:
        if (
            min_deg is not None
            and max_deg is not None
            and math.isfinite(min_deg)
            and math.isfinite(max_deg)
        ):
            self.sweep_min_deg = float(min_deg)
            self.sweep_max_deg = float(max_deg)
        else:
            self.sweep_min_deg = None
            self.sweep_max_deg = None
        self.update()

    def set_state(self, angle_deg: float | None, direction: str = "HOLD") -> None:
        if angle_deg is not None and math.isfinite(angle_deg):
            self.current_angle_deg = float(angle_deg)
        else:
            self.current_angle_deg = None
        self.direction = direction if direction in ("CW", "CCW", "HOLD") else "HOLD"
        self.update()

    def clear(self) -> None:
        self.current_angle_deg = None
        self.sweep_min_deg = None
        self.sweep_max_deg = None
        self.direction = "HOLD"
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        painter = QPainter(self)
        try:
            self._paint_dial(painter)
        finally:
            painter.end()

    def _paint_dial(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        footer_h = 15.0
        header_h = 11.0
        avail_w = max(32.0, w - 14.0)
        avail_h = max(32.0, h - footer_h - header_h - 2.0)
        radius = min(avail_w, avail_h) * 0.41
        cx = w * 0.5
        cy = header_h + avail_h * 0.5 + 1.0

        accent = QColor(self.accent_hex)
        muted = QColor(COLORS.MUTED)
        border = QColor(COLORS.BORDER)
        text_color = QColor(COLORS.TEXT)
        surface = QColor(COLORS.BASE)

        # Title at top
        title_font = QFont(self.font())
        title_font.setPointSizeF(8.5)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(accent)
        painter.drawText(
            QRectF(0.0, 0.0, w, header_h + 2.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            self.title,
        )

        # Dial background circle
        dial_rect = QRectF(cx - radius, cy - radius, 2.0 * radius, 2.0 * radius)
        painter.setBrush(QBrush(surface))
        painter.setPen(QPen(border, 1.4))
        painter.drawEllipse(dial_rect)

        # Shaded angular sweep sector [sweep_min_deg, sweep_max_deg]
        if self.sweep_min_deg is not None and self.sweep_max_deg is not None:
            span = self.sweep_max_deg - self.sweep_min_deg
            if abs(span) > 1e-3:
                span_clamped = max(-360.0, min(360.0, span))
                sector_color = QColor(accent)
                sector_color.setAlpha(60)
                painter.setBrush(QBrush(sector_color))
                painter.setPen(Qt.PenStyle.NoPen)
                # Qt drawPie uses 1/16th of a degree, 0° at 3 o'clock, positive CCW
                painter.drawPie(
                    dial_rect.adjusted(2.0, 2.0, -2.0, -2.0),
                    int(round(self.sweep_min_deg * 16.0)),
                    int(round(span_clamped * 16.0)),
                )

        # Cardinal ticks and degree labels (0°, 90°, 180°, -90°)
        tick_font = QFont(self.font())
        tick_font.setPointSizeF(7.2)
        painter.setFont(tick_font)
        for deg, label in ((0, "0°"), (90, "90°"), (180, "180°"), (-90, "-90°")):
            rad = math.radians(deg)
            ux, uy = math.cos(rad), -math.sin(rad)
            p_out = QPointF(cx + ux * radius, cy + uy * radius)
            p_in = QPointF(cx + ux * (radius - 4.5), cy + uy * (radius - 4.5))
            painter.setPen(QPen(muted, 1.2))
            painter.drawLine(p_in, p_out)
            lx = cx + ux * (radius + 11.0)
            ly = cy + uy * (radius + 9.0)
            painter.setPen(muted)
            painter.drawText(
                QRectF(lx - 16.0, ly - 7.0, 32.0, 14.0),
                Qt.AlignmentFlag.AlignCenter,
                label,
            )

        # Minor 45° ticks
        painter.setPen(QPen(border, 0.9))
        for deg in (45, 135, -135, -45):
            rad = math.radians(deg)
            ux, uy = math.cos(rad), -math.sin(rad)
            painter.drawLine(
                QPointF(cx + ux * (radius - 3.0), cy + uy * (radius - 3.0)),
                QPointF(cx + ux * radius, cy + uy * radius),
            )

        # Curved rotation direction indicator (CW / CCW arc) or HOLD dot
        if self.current_angle_deg is not None:
            if self.direction in ("CW", "CCW"):
                arc_r = radius * 0.52
                arc_rect = QRectF(cx - arc_r, cy - arc_r, 2.0 * arc_r, 2.0 * arc_r)
                dir_color = QColor(COLORS.SUCCESS if self.direction == "CCW" else COLORS.WARNING)
                painter.setPen(QPen(dir_color, 1.6))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                start_deg = self.current_angle_deg
                sweep_deg = 45.0 if self.direction == "CCW" else -45.0
                painter.drawArc(
                    arc_rect,
                    int(round(start_deg * 16.0)),
                    int(round(sweep_deg * 16.0)),
                )
                end_rad = math.radians(start_deg + sweep_deg)
                tip = QPointF(cx + arc_r * math.cos(end_rad), cy - arc_r * math.sin(end_rad))
                tangent = end_rad + (math.pi / 2.0 if self.direction == "CCW" else -math.pi / 2.0)
                head_len = 4.5
                p1 = QPointF(
                    tip.x() - head_len * math.cos(tangent - 0.55),
                    tip.y() + head_len * math.sin(tangent - 0.55),
                )
                p2 = QPointF(
                    tip.x() - head_len * math.cos(tangent + 0.55),
                    tip.y() + head_len * math.sin(tangent + 0.55),
                )
                painter.setBrush(QBrush(dir_color))
                painter.drawPolygon(QPolygonF([tip, p1, p2]))
            else:
                painter.setBrush(QBrush(muted))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(cx, cy - radius * 0.45), 2.5, 2.5)

            # Live rotating pointer needle
            rad = math.radians(self.current_angle_deg)
            tip = QPointF(cx + (radius - 4.0) * math.cos(rad), cy - (radius - 4.0) * math.sin(rad))
            painter.setPen(QPen(accent, 2.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(cx, cy), tip)

        # Center hub dot
        painter.setBrush(QBrush(accent if self.current_angle_deg is not None else muted))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), 3.2, 3.2)

        # Crisp numeric angle readout at bottom
        readout_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        readout_font.setPointSizeF(8.5)
        readout_font.setBold(True)
        painter.setFont(readout_font)
        painter.setPen(text_color)
        if self.current_angle_deg is not None:
            readout = f"{self.angle_symbol} = {self.current_angle_deg:+.1f}°"
        else:
            readout = f"{self.angle_symbol} = —"
        painter.drawText(
            QRectF(0.0, h - footer_h + 4.0, w, footer_h - 4.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            readout,
        )


class MotorTelemetryPanel(QWidget):
    """Live frame card plus two profile-synchronized waveform axes."""

    def __init__(self) -> None:
        super().__init__()
        self.profiles: list[MotorControlProfile] = []
        self.profile: MotorControlProfile | None = None
        self.motor: MotorSelection | None = None
        card = QGroupBox("Live Motor Telemetry")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(6, 2, 6, 2)
        card_layout.setSpacing(1)
        fixed_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.time_label = QLabel("Time: no active profile")
        self.time_label.setProperty("strong", True)
        self.time_label.setFont(fixed_font)
        set_status(self.time_label, "info")
        self._fix_label_geometry(self.time_label, lines=2)
        self.motor_a_label = QLabel("Motor A: —\nSpeed: —\nTorque: —")
        self.motor_b_label = QLabel("Motor B: —\nSpeed: —\nTorque: —")
        self.motor_a_label.setToolTip("Motor A (Left Hip)")
        self.motor_b_label.setToolTip("Motor B (Right Hip)")
        for label in (self.motor_a_label, self.motor_b_label):
            label.setProperty("strong", True)
            label.setFont(fixed_font)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self._fix_label_geometry(label, lines=3)
        self.motor_a_direction = QLabel("HOLD ·")
        self.motor_b_direction = QLabel("HOLD ·")
        for badge in (self.motor_a_direction, self.motor_b_direction):
            badge.setFont(fixed_font)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            set_badge(badge, "hold")
            metrics = badge.fontMetrics()
            badge.setFixedSize(
                max(metrics.horizontalAdvance("CCW ↺"), metrics.horizontalAdvance("HOLD ·")) + 14,
                metrics.lineSpacing() + 6,
            )
        card_layout.addWidget(self.time_label)
        self.motor_a_dial = MotorAngleDial("Motor A", "q1", COLORS.BLUE)
        self.motor_b_dial = MotorAngleDial("Motor B", "q2", COLORS.AMBER)
        dials_row = QHBoxLayout()
        dials_row.setContentsMargins(0, 2, 0, 2)
        dials_row.setSpacing(8)
        dials_row.addWidget(self.motor_a_dial, 1)
        dials_row.addWidget(self.motor_b_dial, 1)
        card_layout.addLayout(dials_row)
        self._direction_row(card_layout, self.motor_a_label, self.motor_a_direction)
        self._direction_row(card_layout, self.motor_b_label, self.motor_b_direction)
        self.peak_summary_label = QLabel("Peak RPM / Torque / RMS: —")
        self.peak_summary_label.setFont(fixed_font)
        self._fix_label_geometry(self.peak_summary_label, lines=2)
        self.limit_status_label = QLabel("Motor limits: no motor selected")
        self.limit_status_label.setProperty("strong", True)
        set_status(self.limit_status_label, "muted")
        self._fix_label_geometry(self.limit_status_label, lines=1)
        card_layout.addWidget(self.peak_summary_label)
        card_layout.addWidget(self.limit_status_label)

        # Layout is run once after each profile build, never during playback.
        self.waveform_figure = Figure(figsize=(5.0, 4.0))
        self.waveform_canvas = create_canvas(self.waveform_figure)
        self.speed_axis = self.waveform_figure.add_subplot(211)
        self.torque_axis = self.waveform_figure.add_subplot(212)
        self.speed_cursor = None
        self.torque_cursor = None
        self.speed_lines = []
        self.torque_lines = []
        self._waveform_background = None
        self._resize_layout_pending = False
        self.waveform_canvas.mpl_connect("draw_event", self._waveform_drawn)
        self.waveform_canvas.installEventFilter(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(card, 0)
        layout.addWidget(self.waveform_canvas, 1)
        self.set_profiles([], None)

    @staticmethod
    def _fix_label_geometry(label: QLabel, *, lines: int) -> None:
        """Prevent numeric text changes from resizing the plot below the labels."""
        label.setWordWrap(False)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        label.setFixedHeight(label.fontMetrics().lineSpacing() * lines + 2)

    @staticmethod
    def _direction_row(layout: QVBoxLayout, label: QLabel, badge: QLabel) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(label, 1)
        row.addWidget(badge, 0)
        layout.addLayout(row)

    def set_profiles(
        self,
        profiles: list[MotorControlProfile],
        motor: MotorSelection | None,
        *,
        selected_index: int = 0,
    ) -> None:
        self.profiles = list(profiles)
        self.motor = motor
        self.set_profile(selected_index if self.profiles else -1)

    def set_profile(self, index: int) -> None:
        self._waveform_background = None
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
            for axis in (self.speed_axis, self.torque_axis):
                axis.set_xlim(0.0, 1.0)
                axis.set_ylim(-1.0, 1.0)
                self._fix_axis_ticks(axis)
            self.speed_cursor = self._create_cursor(self.speed_axis)
            self.torque_cursor = self._create_cursor(self.torque_axis)
            self.time_label.setText("Time: no active profile | select a feasible Walk / Preview Path")
            self.motor_a_label.setText("Motor A: —\nSpeed: —\nTorque: —")
            self.motor_b_label.setText("Motor B: —\nSpeed: —\nTorque: —")
            self.peak_summary_label.setText("Peak RPM / Torque / RMS: —")
            self.limit_status_label.setText("Motor limits: no active profile")
            set_status(self.limit_status_label, "muted")
            self.motor_a_dial.clear()
            self.motor_b_dial.clear()
            self._finish_waveform_build()
            return
        profile = self.profile
        q_deg = np.rad2deg(profile.q_rad)
        if q_deg.size:
            self.motor_a_dial.set_sweep(float(np.nanmin(q_deg[:, 0])), float(np.nanmax(q_deg[:, 0])))
            self.motor_b_dial.set_sweep(float(np.nanmin(q_deg[:, 1])), float(np.nanmax(q_deg[:, 1])))
        else:
            self.motor_a_dial.clear()
            self.motor_b_dial.clear()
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
        self.speed_cursor = self._create_cursor(self.speed_axis)
        self.torque_cursor = self._create_cursor(self.torque_axis)
        self.speed_axis.set_title(f"Motor Speed | {_speed_text(profile.speed_scale)}x")
        self.speed_axis.set_ylabel("RPM")
        self.torque_axis.set_title("Motor Torque")
        self.torque_axis.set_ylabel("N·m")
        self.torque_axis.set_xlabel("Time (s)")
        for axis in (self.speed_axis, self.torque_axis):
            axis.set_xlim(0.0, profile.period_s)
            axis.legend(loc="upper right")
        self._set_y_limits(self.speed_axis, profile.rpm)
        self._set_y_limits(self.torque_axis, profile.torque_nm)
        for axis in (self.speed_axis, self.torque_axis):
            self._fix_axis_ticks(axis)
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
        self._finish_waveform_build()

    @staticmethod
    def _create_cursor(axis):
        cursor = axis.axvline(0.0, color=COLORS.ERROR, lw=1.1)
        cursor.set_animated(True)
        return cursor

    def _fix_axis_ticks(self, axis) -> None:
        """Use deterministic ticks with the fixed profile limits."""
        nbins = 4 if self.waveform_canvas.width() < 360 else 8
        locator = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10])
        axis.xaxis.set_major_locator(locator)
        ticks = np.asarray(locator(), dtype=float)
        decimals = 1
        while decimals < 9 and len({f"{tick:.{decimals}f}" for tick in ticks}) != len(ticks):
            decimals += 1
        axis.xaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        axis.set_autoscale_on(False)

    def _finish_waveform_build(self) -> None:
        """Theme and lay out a new profile once, then lock its geometry."""
        apply_figure_theme(self.waveform_figure)
        self.waveform_figure.tight_layout(pad=0.6)
        self.waveform_figure.set_layout_engine(None)
        self._waveform_background = None
        self.waveform_canvas.draw_idle()

    def _waveform_drawn(self, event) -> None:
        """Cache a cursor-free full draw; theme switches and resize land here."""
        if event.canvas is not self.waveform_canvas:
            return
        self._waveform_background = self.waveform_canvas.copy_from_bbox(self.waveform_figure.bbox)
        # QtAgg is already inside paintEvent here. Update the Agg buffer without
        # calling blit()/repaint() recursively; Qt will copy it on this paint.
        self._draw_cursors()
        self.waveform_canvas.update()

    def _draw_cursors(self) -> bool:
        if self._waveform_background is None or self.speed_cursor is None or self.torque_cursor is None:
            return False
        self.waveform_canvas.restore_region(self._waveform_background)
        for axis, cursor in ((self.speed_axis, self.speed_cursor), (self.torque_axis, self.torque_cursor)):
            axis.draw_artist(cursor)
            legend = axis.get_legend()
            if legend is not None:
                # Explicit blit drawing bypasses z-order; retain the legend above
                # the cursor without recreating or relayout of any static artist.
                axis.draw_artist(legend)
        return True

    def _blit_cursors(self) -> bool:
        """Repaint only the moving artists over the cached static figure."""
        if not self._draw_cursors():
            return False
        self.waveform_canvas.blit(self.waveform_figure.bbox)
        return True

    def _relayout_after_resize(self) -> None:
        """Coalesce native resize events into one non-playback layout pass."""
        self._resize_layout_pending = False
        for axis in (self.speed_axis, self.torque_axis):
            self._fix_axis_ticks(axis)
        self.waveform_figure.tight_layout(pad=0.6)
        self.waveform_figure.set_layout_engine(None)
        self._waveform_background = None
        self.waveform_canvas.draw_idle()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.waveform_canvas and event.type() == QEvent.Type.Resize:
            self._waveform_background = None
            if not self._resize_layout_pending:
                self._resize_layout_pending = True
                QTimer.singleShot(0, self._relayout_after_resize)
        return super().eventFilter(watched, event)

    @staticmethod
    def _set_y_limits(axis, values: np.ndarray) -> None:
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        low = min(0.0, float(finite.min()) if finite.size else -1.0)
        high = max(0.0, float(finite.max()) if finite.size else 1.0)
        pad = max(0.5, 0.10 * (high - low))
        axis.set_ylim(low - pad, high + pad)

    def update_frame(self, index: int, report=None, *, redraw: bool = True) -> None:
        if self.profile is None:
            if report is not None and 0 <= index < report.n_samples:
                q_all = np.rad2deg(report.q_wrapped)
                if np.any(np.isfinite(q_all)):
                    self.motor_a_dial.set_sweep(float(np.nanmin(q_all[:, 0])), float(np.nanmax(q_all[:, 0])))
                    self.motor_b_dial.set_sweep(float(np.nanmin(q_all[:, 1])), float(np.nanmax(q_all[:, 1])))
                q = np.rad2deg(report.q_wrapped[index])
                if np.all(np.isfinite(q)):
                    self.motor_a_label.setText(
                        f"Motor A: q1 = {q[0]:.1f} deg\nSpeed: —\nTorque: —"
                    )
                    self.motor_b_label.setText(
                        f"Motor B: q2 = {q[1]:.1f} deg\nSpeed: —\nTorque: —"
                    )
                    self.motor_a_dial.set_state(float(q[0]), "HOLD")
                    self.motor_b_dial.set_state(float(q[1]), "HOLD")
            return
        profile = self.profile
        index = int(np.clip(index, 0, len(profile.time_s) - 1))
        t = float(profile.time_s[index])
        self.time_label.setText(
            f"Time: t = {t:6.3f} s / {profile.period_s:6.3f} s\n"
            f"Speed: {_speed_text(profile.speed_scale)}x"
        )
        for motor_index, (label, badge, dial) in enumerate(
            (
                (self.motor_a_label, self.motor_a_direction, self.motor_a_dial),
                (self.motor_b_label, self.motor_b_direction, self.motor_b_dial),
            )
        ):
            angle = float(np.rad2deg(profile.q_rad[index, motor_index]))
            rpm = float(profile.rpm[index, motor_index])
            torque = float(profile.torque_nm[index, motor_index])
            direction = str(profile.direction[index, motor_index])
            name = "A" if motor_index == 0 else "B"
            label.setText(
                f"Motor {name}: q{motor_index + 1} = {angle:.1f} deg\n"
                f"Speed = {rpm:+8.1f} RPM\n"
                f"Torque = {torque:+7.2f} N·m"
            )
            arrow = "↺" if direction == "CCW" else "↻" if direction == "CW" else "·"
            badge.setText(f"{direction} {arrow}")
            badge_state = "ccw" if direction == "CCW" else "cw" if direction == "CW" else "hold"
            if badge.property("badge") != badge_state:
                set_badge(badge, badge_state)
            dial.set_state(angle, direction)
        # Cursor data and text stay current at render rate. Only the moving
        # artists are painted; a full draw is reserved for a missing/stale cache.
        self.speed_cursor.set_xdata([t, t])
        self.torque_cursor.set_xdata([t, t])
        if redraw and not self._blit_cursors():
            self.waveform_canvas.draw_idle()


class AssemblySimulatorPanel(QWidget):
    """Playback controller sharing one frame index between 3D and telemetry."""

    pose_changed = Signal(int)

    def __init__(self, assembly_view: AssemblyView | None = None) -> None:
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
        self._last_telemetry_redraw = 0.0
        self._playback_clock = QElapsedTimer()
        self.assembly_view = assembly_view or AssemblyView()
        self.telemetry_panel = MotorTelemetryPanel()
        self.play_pause_button = QPushButton("Play")
        self.play_pause_button.setCheckable(True)
        self.play_pause_button.setText("Pause")
        pause_width = self.play_pause_button.sizeHint().width()
        self.play_pause_button.setText("Play")
        self.play_pause_button.setFixedWidth(max(pause_width, self.play_pause_button.sizeHint().width()))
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
        preset_tooltips = {
            "Isometric 3D": "Switch to default 3D isometric orbit view (elevation 22°, azimuth −55°).",
            "Front (X-Y)": "View the mechanism straight-on in the X-Y sagittal motion plane.",
            "Side Z-Stack (Y-Z)": "Inspect the out-of-plane Z-stack link layers, spacers, and bearings.",
        }
        for index, name in enumerate(("Isometric 3D", "Front (X-Y)", "Side Z-Stack (Y-Z)")):
            button = QPushButton(name)
            button.setToolTip(preset_tooltips[name])
            button.clicked.connect(lambda _checked=False, preset=name: self.assembly_view.set_camera(preset))
            self.camera_buttons[name] = button
            controls.addWidget(button, 1, 2 * index, 1, 2)
        self.reset_view_button = QPushButton("Fit / Reset Camera")
        self.reset_view_button.setToolTip(
            "Reset camera orbit angles to Isometric 3D and fit/re-center the entire 3D assembly."
        )
        self.reset_view_button.clicked.connect(self.assembly_view.reset_camera)
        controls.addWidget(self.reset_view_button, 1, 6)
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
        self.simulation_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.simulation_timer.setInterval(33)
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
                self.speed_profile_combo.addItem(f"{_speed_text(profile.speed_scale)}x", profile.speed_scale)
            selected = min(range(len(self.profiles)), key=lambda i: abs(self.profiles[i].speed_scale - previous_speed))
        else:
            for speed in (0.5, 1.0, 1.5, 2.0):
                self.speed_profile_combo.addItem(f"{_speed_text(speed)}x", speed)
            selected = 1
        self.speed_profile_combo.setCurrentIndex(selected)
        self.speed_profile_combo.blockSignals(False)
        self.telemetry_panel.set_profiles(self.profiles, motor, selected_index=selected)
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
            self.refresh_geometry(rebuild=True, force_telemetry=True)
        if was_playing and count > 1:
            self._playback_clock.restart()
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
        self.refresh_geometry(force_telemetry=True)

    def _slider_changed(self, value: int) -> None:
        self.current_frame = int(value)
        self._phase = float(value)
        self.refresh_geometry(force_telemetry=True)
        self.pose_changed.emit(int(value))

    def _playback_toggled(self, playing: bool) -> None:
        self.play_pause_button.setText("Pause" if playing else "Play")
        if playing and self.frame_count > 1:
            self._playback_clock.restart()
            self.simulation_timer.start()
        else:
            self.simulation_timer.stop()
            self._playback_clock.invalidate()

    def _advance_frame(self) -> None:
        count = self.frame_count
        if count <= 1:
            return
        profile = self.current_profile
        if self._playback_clock.isValid():
            elapsed_s = self._playback_clock.restart() / 1000.0
        else:
            # Deterministic seam for tests and programmatic frame advancement.
            elapsed_s = self.simulation_timer.interval() / 1000.0
        if elapsed_s <= 0.0:
            elapsed_s = self.simulation_timer.interval() / 1000.0
        # Do not skip most of a cycle after a modal dialog or debugger stall.
        elapsed_s = min(elapsed_s, 0.25)
        sample_rate = profile.sample_rate_hz if profile is not None else 20.0
        self._phase = (self._phase + sample_rate * elapsed_s) % count
        self.current_frame = int(self._phase) % count
        self.pose_slider.blockSignals(True)
        self.pose_slider.setValue(self.current_frame)
        self.pose_slider.blockSignals(False)
        self.refresh_geometry()
        self.pose_changed.emit(self.current_frame)

    def refresh_geometry(self, rebuild: bool = False, *, force_telemetry: bool = False) -> None:
        if self.params is None or self.path is None:
            return
        profile = self.current_profile
        if profile is not None:
            pose = pose_from_profile(self.params, profile, self.current_frame)
        elif self.path_report is not None:
            pose = pose_from_report(self.params, self.path_report, self.current_frame)
        else:
            pose = None
        if rebuild:
            dimensions = dimensions_from_context(self.manufacturing, self.structural, self.motor)
            geometry = build_assembly_geometry(self.params, pose, dimensions)
            self.assembly_view.set_geometry(geometry, self.path.points)
        else:
            self.assembly_view.update_pose(pose)
        now = time.monotonic()
        redraw_telemetry = force_telemetry or now - self._last_telemetry_redraw >= 1.0 / 30.0
        self.telemetry_panel.update_frame(
            self.current_frame, self.path_report, redraw=redraw_telemetry
        )
        if redraw_telemetry:
            self._last_telemetry_redraw = now

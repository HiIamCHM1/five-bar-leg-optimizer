"""Regression tests for flicker-free, cursor-only motor telemetry playback."""

from __future__ import annotations

import os
from dataclasses import replace
from unittest.mock import Mock, call

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.paths import stair_up
from leg_studio_v2.core.types import EvalConfig, MechanismParams
from leg_studio_v2.engineering.motor_control import generate_motor_profile
from leg_studio_v2.ui.simulator import AssemblySimulatorPanel, MotorTelemetryPanel
from leg_studio_v2.ui.theme import (
    COLORS,
    apply_theme,
    current_theme,
    retheme_widget_tree,
)


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def stair_profile():
    return generate_motor_profile(
        MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0)),
        stair_up(),
        EvalConfig(),
        period_s=4.0,
        sample_rate_hz=20.0,
        speed_scale=0.25,
    )


@pytest.fixture
def panel(qapp, stair_profile):
    widget = MotorTelemetryPanel()
    widget.resize(520, 760)
    widget.set_profiles([stair_profile], None)
    widget.show()
    qapp.processEvents()
    widget.waveform_canvas.draw()
    qapp.processEvents()
    yield widget
    widget.close()
    qapp.processEvents()


def _axis_snapshot(axis):
    return (
        axis.get_xlim(),
        axis.get_ylim(),
        axis.get_xticks().copy(),
        tuple(label.get_text() for label in axis.get_xticklabels()),
        axis.get_yticks().copy(),
        tuple(label.get_text() for label in axis.get_yticklabels()),
        axis.get_legend(),
    )


def test_stair_up_playback_is_cursor_only_blit_with_stable_figure(panel, qapp, stair_profile):
    canvas = panel.waveform_canvas
    before = tuple(_axis_snapshot(axis) for axis in (panel.speed_axis, panel.torque_axis))
    original_lines = (tuple(panel.speed_lines), tuple(panel.torque_lines))
    original_canvas_size = (canvas.width(), canvas.height())
    original_label_heights = tuple(
        label.height()
        for label in (panel.time_label, panel.motor_a_label, panel.motor_b_label)
    )

    full_draw = Mock(wraps=canvas.draw)
    restore_region = Mock(wraps=canvas.restore_region)
    blit = Mock(wraps=canvas.blit)
    canvas.draw = full_draw
    canvas.restore_region = restore_region
    canvas.blit = blit

    frame_count = len(stair_profile.time_s)
    for index in range(frame_count):
        panel.update_frame(index, redraw=True)
        qapp.processEvents()
        assert full_draw.call_count == 0, "playback must not trigger a full figure draw"
        expected_t = stair_profile.time_s[index]
        np.testing.assert_allclose(panel.speed_cursor.get_xdata(), [expected_t, expected_t])
        np.testing.assert_allclose(panel.torque_cursor.get_xdata(), [expected_t, expected_t])
        for axis, snapshot in zip((panel.speed_axis, panel.torque_axis), before, strict=True):
            current = _axis_snapshot(axis)
            assert current[:2] == snapshot[:2]
            np.testing.assert_array_equal(current[2], snapshot[2])
            assert current[3] == snapshot[3]
            np.testing.assert_array_equal(current[4], snapshot[4])
            assert current[5] == snapshot[5]
            assert current[6] is snapshot[6]
        assert (canvas.width(), canvas.height()) == original_canvas_size
        assert tuple(
            label.height()
            for label in (panel.time_label, panel.motor_a_label, panel.motor_b_label)
        ) == original_label_heights

    assert tuple(panel.speed_lines) == original_lines[0]
    assert tuple(panel.torque_lines) == original_lines[1]
    for lines, values in ((panel.speed_lines, stair_profile.rpm), (panel.torque_lines, stair_profile.torque_nm)):
        for column, line in enumerate(lines):
            np.testing.assert_array_equal(line.get_ydata(), values[:, column])
    assert restore_region.call_count == frame_count
    assert blit.call_count == frame_count
    assert not panel.waveform_figure.get_tight_layout()


def test_telemetry_text_and_badges_have_stable_geometry(panel, qapp, stair_profile):
    labels = (panel.time_label, panel.motor_a_label, panel.motor_b_label)
    badges = (panel.motor_a_direction, panel.motor_b_direction)
    initial_label_sizes = tuple(label.size() for label in labels)
    initial_badge_sizes = tuple(badge.size() for badge in badges)
    initial_canvas_size = panel.waveform_canvas.size()

    for index in range(len(stair_profile.time_s)):
        panel.update_frame(index, redraw=False)
        qapp.processEvents()
        assert tuple(label.size() for label in labels) == initial_label_sizes
        assert tuple(badge.size() for badge in badges) == initial_badge_sizes
        assert panel.waveform_canvas.size() == initial_canvas_size

    assert not panel.time_label.wordWrap()
    assert not panel.motor_a_label.wordWrap()
    assert not panel.motor_b_label.wordWrap()


def test_play_pause_button_does_not_resize_telemetry(qapp):
    apply_theme(qapp, current_theme())
    simulator = AssemblySimulatorPanel()
    simulator.resize(600, 600)
    simulator.show()
    qapp.processEvents()
    initial_canvas_size = simulator.telemetry_panel.waveform_canvas.size()
    initial_button_size = simulator.play_pause_button.size()
    simulator.play_pause_button.setChecked(True)
    qapp.processEvents()
    assert simulator.play_pause_button.text() == "Pause"
    assert simulator.play_pause_button.size() == initial_button_size
    assert simulator.telemetry_panel.waveform_canvas.size() == initial_canvas_size
    simulator.close()
    qapp.processEvents()


def test_narrow_labels_keep_live_values_visible(panel, qapp):
    panel.resize(320, 460)
    panel.update_frame(1, redraw=False)
    qapp.processEvents()
    for label in (panel.time_label, panel.motor_a_label, panel.motor_b_label):
        for line in label.text().splitlines():
            assert label.fontMetrics().horizontalAdvance(line) <= label.width(), line


def test_resize_relayouts_once_and_keeps_axis_labels_visible(panel, qapp):
    figure = panel.waveform_figure
    tight_layout = Mock(wraps=figure.tight_layout)
    figure.tight_layout = tight_layout
    panel.resize(320, 460)
    qapp.processEvents()
    qapp.processEvents()
    panel.waveform_canvas.draw()
    qapp.processEvents()
    assert tight_layout.call_count == 1
    renderer = panel.waveform_canvas.get_renderer()
    figure_bbox = figure.bbox
    for artist in (
        panel.speed_axis.yaxis.label,
        panel.torque_axis.yaxis.label,
        panel.torque_axis.xaxis.label,
    ):
        bbox = artist.get_window_extent(renderer)
        assert bbox.x0 >= figure_bbox.x0, artist.get_text()
        assert bbox.y0 >= figure_bbox.y0, artist.get_text()
        assert bbox.x1 <= figure_bbox.x1, artist.get_text()
        assert bbox.y1 <= figure_bbox.y1, artist.get_text()
    for index in range(5):
        panel.update_frame(index, redraw=True)
        qapp.processEvents()
    assert tight_layout.call_count == 1


def test_blit_preserves_cursor_below_legend_stacking(panel):
    draw_artist = Mock(wraps=panel.speed_axis.draw_artist)
    panel.speed_axis.draw_artist = draw_artist
    panel.update_frame(1, redraw=True)
    assert draw_artist.call_args_list == [
        call(panel.speed_cursor),
        call(panel.speed_axis.get_legend()),
    ]


def test_short_profile_tick_labels_remain_unique(panel, qapp, stair_profile):
    short_profile = replace(
        stair_profile,
        period_s=0.04,
        time_s=np.linspace(0.0, 0.04, len(stair_profile.time_s), endpoint=False),
    )
    panel.set_profiles([short_profile], None)
    panel.waveform_canvas.draw()
    qapp.processEvents()
    labels = [label.get_text() for label in panel.speed_axis.get_xticklabels() if label.get_text()]
    assert len(labels) > 2
    assert len(set(labels)) == len(labels)


def test_resize_invalidates_and_recaptures_background(panel, qapp):
    canvas = panel.waveform_canvas
    previous_background = panel._waveform_background
    panel.resize(580, 800)
    assert panel._waveform_background is None
    canvas.draw()
    qapp.processEvents()
    assert panel._waveform_background is not None
    assert panel._waveform_background is not previous_background
    restore_region = Mock(wraps=canvas.restore_region)
    canvas.restore_region = restore_region
    panel.update_frame(1, redraw=True)
    assert restore_region.call_count == 1
    assert restore_region.call_args.args[0] is panel._waveform_background


def test_theme_switch_recolors_and_recaptures_background(panel, qapp):
    canvas = panel.waveform_canvas
    previous_background = panel._waveform_background
    original_theme = current_theme()
    replacement = "dark" if original_theme == "light" else "light"
    try:
        apply_theme(qapp, replacement)
        retheme_widget_tree(panel, original_theme)
        qapp.processEvents()
        assert panel._waveform_background is not None
        assert panel._waveform_background is not previous_background
        assert canvas.figure.patch.get_facecolor() == pytest.approx(to_rgba(COLORS.WINDOW))
        restore_region = Mock(wraps=canvas.restore_region)
        canvas.restore_region = restore_region
        panel.update_frame(1, redraw=True)
        assert restore_region.call_count == 1
        assert restore_region.call_args.args[0] is panel._waveform_background
    finally:
        apply_theme(qapp, original_theme)
        retheme_widget_tree(panel, replacement)
        qapp.processEvents()

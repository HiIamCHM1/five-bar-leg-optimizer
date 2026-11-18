"""Task 06 GUI gates: the real-time sidebar, the wheel guard, and the canvas.

The window is built under ``QT_QPA_PLATFORM=offscreen``, so it never needs a
display. The mouse is simulated with Matplotlib events, exactly the way the
canvas receives them from a real pointer.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QScrollArea, QTabWidget  # noqa: E402

from five_bar.app import LIVE_UPDATE_INTERVAL_MS, MainWindow  # noqa: E402
from five_bar.packaging import PackagingBox  # noqa: E402

#: The default packaging box of the application.
BOX = PackagingBox(250.0, 250.0, 5.0)


@pytest.fixture(scope="session")
def qt_app():
    """The one Qt application of the session."""
    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    return application


@pytest.fixture()
def window(qt_app):
    """A fresh application window."""
    instance = MainWindow()
    yield instance
    instance.close()


def _wheel_event(widget, delta: int = 120) -> QWheelEvent:
    """A wheel event aimed at a widget.

    Parameters
    ----------
    widget : QWidget
        The widget the event is aimed at.
    delta : int
        The vertical wheel delta.

    Returns
    -------
    QWheelEvent
        The event.
    """
    centre = QPointF(widget.rect().center())
    return QWheelEvent(
        centre,
        centre,
        QPoint(0, 0),
        QPoint(0, int(delta)),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


# --------------------------------------------------------------------------
# Gate 9: the window fits a normal laptop screen
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_window_min_height_fits_standard_laptop_screen(window) -> None:
    # The bug: the controls were stacked in one column, so the window asked
    # for 1893 px of height and every show produced a geometry warning.
    hint = window.minimumSizeHint()

    assert hint.height() <= 760, f"the window asks for {hint.height()} px of height"

    # The controls live in three tabs, each inside a scroll area.
    tabs = window.findChildren(QTabWidget)
    sidebar = window.sidebar_tabs
    assert sidebar.count() == 3
    assert [sidebar.tabText(index) for index in range(3)] == [
        "Box & Paths",
        "Linkage & Toe",
        "Optimize & Export",
    ]
    for index in range(3):
        page = sidebar.widget(index)
        assert isinstance(page, QScrollArea)
        assert page.widget() is not None

    # The scroll areas really scroll.
    assert window.linkage_page.widgetResizable() is True

    # The status labels are still on the window.
    assert window.status_label.text()
    assert window.objective_label is not None


# --------------------------------------------------------------------------
# Gate 10: the wheel does not change an unfocused input
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_wheel_guard_blocks_unfocused_spinbox_scroll(window) -> None:
    spin = window.a_spin
    before = spin.value()

    # The spin box does not have the focus, so the wheel belongs to the
    # panel and not to the value.
    spin.clearFocus()
    assert spin.hasFocus() is False

    QApplication.sendEvent(spin, _wheel_event(spin))

    assert spin.value() == before

    # The other inputs are protected the same way.
    for widget in (window.b_spin, window.d_spin, window.toe_length_spin):
        value = widget.value()
        widget.clearFocus()
        QApplication.sendEvent(widget, _wheel_event(widget))
        assert widget.value() == value

    # The slider of the canvas is protected as well.
    slider = window.smoothing_slider
    level = slider.value()
    slider.clearFocus()
    QApplication.sendEvent(slider, _wheel_event(slider))
    assert slider.value() == level


# --------------------------------------------------------------------------
# Gate 11: the live update
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_realtime_spinbox_edit_updates_report_without_clicking_analyze(
    qt_app, window
) -> None:
    # The change of the spin box alone has to refresh the verdict and the
    # stationary dimension readout. The Analyze button is never pressed.
    before = window.objective_label.text()

    window.a_spin.setValue(95.0)
    QTest.qWait(80)

    assert window.objective_label.text() != before
    assert "objective" in window.objective_label.text()

    # The dimension readout of the canvas follows the new length.
    card = window.animation_view._card_artists
    assert card, "the dimension card was never drawn"
    texts = [artist.get_text() for artist in card]
    assert any("95.0 mm" in text for text in texts), texts

    # The live update is debounced at 30 ms.
    assert LIVE_UPDATE_INTERVAL_MS == 30
    assert window._live_timer.isSingleShot() is True
    assert window._live_timer.interval() == 30

    # A second change is picked up as well.
    window.b_spin.setValue(70.0)
    QTest.qWait(80)
    texts = [artist.get_text() for artist in window.animation_view._card_artists]
    assert any("70.0 mm" in text for text in texts), texts

    # The Analyse button still works.
    window.analyze_button.click()
    assert window.objective_label.text()


# --------------------------------------------------------------------------
# Gate 12: the pinned legend and the motor dragging
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_legend_is_pinned_outside_axes_and_motor_drag_moves_pivot(window) -> None:
    # The evaluation draws the stationary dimension card.
    window.analyze_button.click()
    view = window.animation_view

    # The legend is pinned outside the axes, so it never collides with the
    # animated bars.
    legend = view.axes.get_legend()
    assert legend is not None
    anchor = legend.get_bbox_to_anchor()
    assert anchor is not None
    assert anchor.x0 > 1.0 or anchor.y0 > 1.0, (
        f"the legend anchor {anchor} is inside the axes"
    )
    assert getattr(legend, "_loc", None) != "best"

    # The right margin of the figure is reserved for the legend and the
    # dimension card.
    assert view.figure.subplotpars.right <= 0.75

    # The dimension card sits outside the axes as well.
    card = view.axes.texts
    outside = [
        artist
        for artist in card
        if artist.get_transform() is view.axes.transAxes
        and artist.get_position()[0] > 1.0
    ]
    assert outside, "the dimension card is not outside the axes"

    # A motor can be grabbed and dragged with the left button.
    window.packaging_check.setChecked(True)
    view = window.animation_view
    view.canvas.draw()

    mount = window.current_mount()
    assert mount.motor_a == (65.0, 210.0)

    transform = view.axes.transData
    x_press, y_press = transform.transform((mount.motor_a[0], mount.motor_a[1]))
    press = MouseEvent("button_press_event", view.canvas, x_press, y_press, button=1)
    view.canvas.callbacks.process("button_press_event", press)

    x_now, y_now = transform.transform((95.0, 210.0))
    motion = MouseEvent("motion_notify_event", view.canvas, x_now, y_now)
    view.canvas.callbacks.process("motion_notify_event", motion)
    view.canvas.callbacks.process(
        "button_release_event",
        MouseEvent("button_release_event", view.canvas, x_now, y_now, button=1),
    )

    moved = window.current_mount()
    assert moved.motor_a[0] == pytest.approx(95.0, abs=1.0)
    assert moved.motor_a[1] == pytest.approx(210.0, abs=1.0)


@pytest.mark.gui
def test_gui_right_drag_pans_the_animation_in_every_mode(window) -> None:
    view = window.animation_view
    window.analyze_button.click()
    before = view.axes.get_xlim()

    press = MouseEvent("button_press_event", view.canvas, 300, 300, button=3)
    view.canvas.callbacks.process("button_press_event", press)
    motion = MouseEvent("motion_notify_event", view.canvas, 360, 300)
    view.canvas.callbacks.process("motion_notify_event", motion)
    view.canvas.callbacks.process(
        "button_release_event",
        MouseEvent("button_release_event", view.canvas, 360, 300, button=3),
    )

    after = view.axes.get_xlim()
    assert after[0] < before[0], "the right drag did not move the view"
    assert after[1] - after[0] == pytest.approx(before[1] - before[0])


@pytest.mark.gui
def test_gui_motor_modes_turn_the_toolbar_pan_off(window) -> None:
    view = window.animation_view
    for action in view.toolbar.actions():
        if action.text() == "Pan":
            action.setChecked(True)

    window.canvas_mode_combo.setCurrentIndex(1)

    for action in view.toolbar.actions():
        if action.text() in ("Pan", "Zoom"):
            assert action.isChecked() is False


@pytest.mark.gui
def test_gui_advanced_controls_drive_the_extended_engine(window) -> None:
    # The asymmetric toggle, the toe, the ground guard, and the second path
    # all switch the window over to the advanced engine.
    assert window.uses_extended_engine() is False

    window.asymmetric_check.setChecked(True)
    assert window.uses_extended_engine() is True
    window.a_l_spin.setValue(95.0)
    window.b_l_spin.setValue(70.0)
    window.a_r_spin.setValue(85.0)
    window.b_r_spin.setValue(75.0)

    report = window.analyze()
    assert report is not None
    params = window.current_extended_params()
    assert params.a_l == pytest.approx(95.0)
    assert params.b_l == pytest.approx(70.0)
    assert params.a_r == pytest.approx(85.0)
    assert params.b_r == pytest.approx(75.0)

    # The toe is drawn and checked against the box.
    window.toe_length_spin.setValue(30.0)
    window.toe_angle_spin.setValue(20.0)
    params = window.current_extended_params()
    assert params.toe_length_mm == pytest.approx(30.0)
    assert params.toe_angle_deg == pytest.approx(20.0)

    window.analyze_button.click()
    assert window.objective_label.text()

    # The second gait can be drawn on its own.
    window.secondary_path_check.setChecked(True)
    assert window.current_secondary_path() is not None
    window.target_path_combo.setCurrentIndex(1)
    assert window.target_path_combo.currentData() == "B"
    assert window._target_path == "B"

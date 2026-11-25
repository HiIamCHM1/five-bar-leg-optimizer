"""Task 06 GUI gates: the real-time sidebar, the wheel guard, and the canvas.

The window is built under ``QT_QPA_PLATFORM=offscreen``, so it never needs a
display. The mouse is simulated with Matplotlib events, exactly the way the
canvas receives them from a real pointer.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
)

from five_bar.app import LIVE_UPDATE_INTERVAL_MS, MainWindow  # noqa: E402
from five_bar.extended import (  # noqa: E402
    ExtendedLinkParams,
    ExtendedOptimizationResult,
    evaluate_extended_design,
)
from five_bar.packaging import (  # noqa: E402
    MotorMount,
    PackagingBox,
    evaluate_packaged_design,
    local_to_world,
    world_to_local,
)
from five_bar.types import EvalConfig, MechanismParams, TaskPath  # noqa: E402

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
    # A doubled ampersand is how Qt shows a plain ampersand.
    assert [sidebar.tabText(index) for index in range(3)] == [
        "Box && Paths",
        "Linkage && Toe",
        "Optimize && Export",
    ]
    assert window.robustness_group.title() == "Robustness && Gait"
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

    # The stationary card of the canvas follows the new length.
    card = window.animation_view._card_artists
    assert card, "the robustness card was never drawn"
    texts = [artist.get_text() for artist in card]
    assert any("Moving length: 310.0 mm" in text for text in texts), texts
    assert any("Worst margin" in text for text in texts), texts
    assert any("tol" in text for text in texts), texts

    # The lengths of the bars live in the legend, and they are live.
    legend_texts = [
        text.get_text()
        for text in window.animation_view.axes.get_legend().get_texts()
    ]
    assert any("a_L = 95.0 mm" in text for text in legend_texts), legend_texts
    assert any("b_L = 60.0 mm" in text for text in legend_texts), legend_texts

    # The live update is debounced at 30 ms.
    assert LIVE_UPDATE_INTERVAL_MS == 30
    assert window._live_timer.isSingleShot() is True
    assert window._live_timer.interval() == 30

    # A second change is picked up as well.
    window.b_spin.setValue(70.0)
    QTest.qWait(80)
    texts = [artist.get_text() for artist in window.animation_view._card_artists]
    assert any("Moving length: 330.0 mm" in text for text in texts), texts
    legend_texts = [
        text.get_text()
        for text in window.animation_view.axes.get_legend().get_texts()
    ]
    assert any("b_L = 70.0 mm" in text for text in legend_texts), legend_texts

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


# --------------------------------------------------------------------------
# Regression checks for the layout fixes
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_legend_and_card_never_overlap(window) -> None:
    # The legend sits at the top right and the card at the bottom right, so
    # the two never meet.
    window.analyze_button.click()
    view = window.animation_view

    legend = view.axes.get_legend()
    assert legend is not None
    # The anchor is stored in display coordinates, so it is read back in
    # the axes frame of the canvas.
    anchor = legend.get_bbox_to_anchor().transformed(view.axes.transAxes.inverted())
    assert anchor.x0 == pytest.approx(1.02)
    assert anchor.y0 == pytest.approx(1.0)

    card = view._card_artists
    assert card, "the robustness card was never drawn"
    artist = card[0]
    position = artist.get_position()
    assert position[0] == pytest.approx(1.02)
    assert position[1] == pytest.approx(0.02)
    assert artist.get_verticalalignment() == "bottom"
    assert artist.get_horizontalalignment() == "left"
    assert artist.get_transform() is view.axes.transAxes

    # The card carries a rounded box with the wanted colours.
    bbox = artist.get_bbox_patch()
    assert bbox is not None
    boxstyle = bbox.get_boxstyle()
    assert type(boxstyle).__name__ == "Round"
    assert boxstyle.pad == pytest.approx(0.5)
    assert bbox.get_facecolor()[:3] == pytest.approx((248 / 255, 250 / 255, 252 / 255))
    assert bbox.get_edgecolor()[:3] == pytest.approx((203 / 255, 213 / 255, 225 / 255))

    # The card is far below the legend, so the two cannot overlap.
    assert position[1] < anchor.y0 - 0.5

    # The figure leaves the right margin free for both of them.
    margins = view.figure.subplotpars
    assert margins.right == pytest.approx(0.68)
    assert margins.left == pytest.approx(0.07)
    assert margins.top == pytest.approx(0.93)
    assert margins.bottom == pytest.approx(0.08)


@pytest.mark.gui
def test_gui_legend_entries_carry_the_live_lengths(window) -> None:
    # Every bar of the mechanism owns one legend entry, and the entry
    # carries the length of that bar.
    window.analyze_button.click()
    view = window.animation_view

    window.a_spin.setValue(108.2)
    window.b_spin.setValue(65.6)
    QTest.qWait(80)

    texts = [
        text.get_text() for text in view.axes.get_legend().get_texts()
    ]
    for expected in (
        "Ground chassis (d = 120.0 mm)",
        "Left proximal (a_L = 108.2 mm)",
        "Left distal (b_L = 65.6 mm)",
        "Right proximal (a_R = 108.2 mm)",
        "Right distal (b_R = 65.6 mm)",
        "Motors A, B",
        "Foot / Toe",
        "Target path A",
    ):
        assert expected in texts, texts

    # The proximal bars are solid and the distal ones dashed, so the legend
    # shows the same shape as the canvas.
    styles = {
        artist.get_label(): artist.get_linestyle()
        for artist in view.axes.lines
        if artist.get_label() and not artist.get_label().startswith("_")
    }
    assert styles["Left proximal (a_L = 108.2 mm)"] == "-"
    assert styles["Left distal (b_L = 65.6 mm)"] == "--"
    assert styles["Right proximal (a_R = 108.2 mm)"] == "-"
    assert styles["Right distal (b_R = 65.6 mm)"] == "--"

    # The toe only joins the legend when the leg carries one.
    assert not any("Rigid toe" in text for text in texts)
    window.toe_length_spin.setValue(30.0)
    window.toe_angle_spin.setValue(20.0)
    QTest.qWait(80)
    texts = [text.get_text() for text in view.axes.get_legend().get_texts()]
    assert any("Rigid toe (L_ext = 30.0 mm @ 20" in text for text in texts), texts


@pytest.mark.gui
def test_gui_sidebar_lives_in_a_resizable_splitter(qt_app, window) -> None:
    # The sidebar and the plot panel share a splitter, so the width of the
    # sidebar can be dragged.
    splitter = window.splitter
    assert splitter.count() == 2
    assert splitter.widget(0) is not window.plot_tabs
    assert splitter.widget(1) is window.plot_tabs
    assert splitter.widget(0).minimumWidth() == 410

    window.show()
    qt_app.processEvents()
    sizes = splitter.sizes()
    assert sizes[0] >= 410, f"the sidebar is only {sizes[0]} px wide"
    assert sizes[1] > sizes[0], "the plot panel has to be the wider one"

    # The user can make the sidebar wider.
    splitter.setSizes([600, sizes[1] + sizes[0] - 600])
    qt_app.processEvents()
    assert splitter.sizes()[0] == 600
    assert splitter.widget(0).minimumWidth() == 410


@pytest.mark.gui
def test_gui_scroll_area_keeps_the_spinbox_arrows_clear(window) -> None:
    # The content of every scroll area leaves room for the scrollbar, so it
    # never slices the arrows of a spin box.
    for page in (window.box_paths_page, window.linkage_page, window.optimize_page):
        margins = page.widget().layout().contentsMargins()
        assert margins.left() == 8
        assert margins.top() == 8
        assert margins.right() >= 14
        assert margins.bottom() == 8
        # The group boxes pack at the top, the free space is at the bottom.
        layout = page.widget().layout()
        assert layout.count() >= 2
        last = layout.itemAt(layout.count() - 1)
        assert layout.isEmpty() is False
        assert last.widget() is None


@pytest.mark.gui
def test_gui_status_texts_wrap_instead_of_being_chopped(window) -> None:
    for label in (
        window.status_label,
        window.objective_label,
        window.reasons_label,
        window.margin_label,
        window.angle_label,
        window.residual_label,
        window.packaging_label,
        window.tolerance_label,
    ):
        assert label.wordWrap() is True


@pytest.mark.gui
def test_gui_tab_titles_show_a_plain_ampersand(window) -> None:
    # Qt eats a single ampersand as an Alt shortcut, so the titles carry a
    # doubled one.
    titles = [
        window.sidebar_tabs.tabText(index) for index in range(3)
    ]
    assert titles == ["Box && Paths", "Linkage && Toe", "Optimize && Export"]
    for title in titles:
        assert "&&" in title
        assert title.replace("&&", "&").count("&") == 1
    assert window.robustness_group.title() == "Robustness && Gait"


# --------------------------------------------------------------------------
# Regression checks for the horizontal overflow of the sidebar
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_sidebar_tabs_fit_into_their_scroll_area(window) -> None:
    # The bug: the long single line values of the forms stretched the inner
    # form wider than the viewport of the scroll area. The scroll area
    # never scrolls sideways, so the up and down arrows of the spin boxes
    # and the captions of the buttons were sliced off at the right edge.
    pages = (window.box_paths_page, window.linkage_page, window.optimize_page)
    for index, page in enumerate(pages):
        content = page.widget()
        assert content is not None
        width = content.minimumSizeHint().width()
        assert width <= 390, f"tab {index} asks for {width} px of width"

        # The scroll area never scrolls sideways.
        assert page.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff


@pytest.mark.gui
def test_gui_sidebar_tabs_never_scroll_sideways(qt_app, window) -> None:
    # The content of every tab fits into the viewport of its scroll area,
    # so nothing is cut off at the right edge.
    window.show()
    for index in range(window.sidebar_tabs.count()):
        window.sidebar_tabs.setCurrentIndex(index)
        qt_app.processEvents()

        page = window.sidebar_tabs.widget(index)
        assert isinstance(page, QScrollArea)
        assert page.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        assert page.horizontalScrollBar().maximum() == 0
        assert page.widget().width() <= page.viewport().width()


@pytest.mark.gui
def test_gui_long_values_wrap_instead_of_stretching_the_form(window) -> None:
    # The status, the robustness readout, and the last written path are
    # stacked blocks: a compact header and a wrapped value below it. A
    # single long line would stretch the form and push the controls out of
    # the scroll area.
    for label in (
        window.optimize_status,
        window.tolerance_label,
        window.export_path_label,
    ):
        assert label.wordWrap() is True
        assert label.minimumWidth() == 0
        assert label.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored

    # The headers are compact and bold.
    for header in (
        window.optimize_status_header,
        window.robustness_header,
        window.export_path_header,
    ):
        assert header.wordWrap() is True
        assert header.minimumWidth() == 0
        assert header.font().bold() is True


@pytest.mark.gui
def test_gui_buttons_span_both_columns_of_their_form(qt_app, window) -> None:
    # A full width button is added with a single argument, so it spans the
    # label column and the field column. A button in the field column would
    # be squeezed into the narrow right hand column and lose its caption.
    window.show()
    # Geometry checks include advanced groups, so exercise their visible state.
    window.show_advanced_checkbox.setChecked(True)
    for index, groups in (
        (
            0,
            (
                (window.task_group, (window.import_button,)),
                (
                    window.canvas_group,
                    (window.undo_point_button, window.clear_path_button),
                ),
            ),
        ),
        (
            2,
            (
                (window.robustness_group, (window.tolerance_button,)),
                (
                    window.optimization_group,
                    (
                        window.analyze_button,
                        window.optimize_button,
                        window.compare_button,
                    ),
                ),
                (
                    window.export_group,
                    (window.export_json_button, window.export_csv_button),
                ),
            ),
        ),
    ):
        window.sidebar_tabs.setCurrentIndex(index)
        qt_app.processEvents()

        for group, buttons in groups:
            layout = group.layout()
            for button in buttons:
                assert layout.indexOf(button) >= 0

                # The button really reaches from the left edge of the form
                # to the right edge, and it keeps its whole caption.
                left = button.mapTo(group, QPoint(0, 0)).x()
                assert left <= 30, f"{button.text()} does not start at the left edge"
                assert left + button.width() >= group.width() - 30, (
                    f"{button.text()} does not reach the right edge"
                )
                assert button.width() >= button.sizeHint().width()


def test_sidebar_buttons_are_never_added_to_the_field_column() -> None:
    # A button that is added with an empty label would sit in the field
    # column, which is far too narrow for its caption.
    import inspect

    from five_bar import app as app_module

    source = inspect.getsource(app_module)
    assert 'addRow("", ' not in source
    assert "addRow('', " not in source


@pytest.mark.gui
def test_gui_spinboxes_keep_their_arrows_at_the_narrowest_sidebar(
    qt_app, window
) -> None:
    # The sidebar is never narrower than 410 px, and even there the arrows
    # of the spin boxes stay inside the column.
    window.show()
    window.show_advanced_checkbox.setChecked(True)
    window.splitter.setSizes([410, 1200])
    for index in range(window.sidebar_tabs.count()):
        window.sidebar_tabs.setCurrentIndex(index)
        qt_app.processEvents()

    for spin in (
        window.box_width_spin,
        window.motor_a_x_spin,
        window.d_spin,
        window.a_spin,
        window.ground_clearance_spin,
        window.baseline_d_spin,
        window.seeds_spin,
    ):
        assert spin.width() >= spin.minimumSizeHint().width(), (
            f"the spin box {spin.objectName() or spin.value()} is too narrow"
        )


@pytest.mark.gui
def test_gui_no_control_reaches_over_the_right_edge(qt_app, window) -> None:
    # Every control of every group stays inside its own group, so the
    # scroll area can never slice an arrow or a caption off.
    window.show()
    window.show_advanced_checkbox.setChecked(True)
    groups = {
        0: (window.task_group, window.packaging_group, window.canvas_group),
        1: (window.design_group, window.advanced_group, window.bounds_group),
        2: (
            window.robustness_group,
            window.optimization_group,
            window.export_group,
        ),
    }
    for index, tab_groups in groups.items():
        window.sidebar_tabs.setCurrentIndex(index)
        qt_app.processEvents()

        for group in tab_groups:
            layout = group.layout()
            for row in range(layout.rowCount()):
                for role in (
                    layout.ItemRole.LabelRole,
                    layout.ItemRole.FieldRole,
                ):
                    item = layout.itemAt(row, role)
                    if item is None:
                        continue
                    widget = item.widget()
                    if widget is None:
                        continue
                    right = widget.mapTo(group, widget.rect().topRight()).x()
                    assert right <= group.width(), (
                        f"{widget.__class__.__name__} in {group.title()} reaches "
                        f"{right} px of a {group.width()} px wide group"
                    )


# --------------------------------------------------------------------------
# Regression check for the pinned chassis spacing
# --------------------------------------------------------------------------


#: The box of the packaging regression test.
PACKAGING_BOX = PackagingBox(250.0, 250.0, 5.0)

#: Two motors that are 55 mm apart, below the lower bound of the spacing.
CLOSE_MOUNT = MotorMount((65.0, 210.0), (120.0, 210.0))

#: A small target square under the chassis, in box coordinates.
SQUARE_POINTS = np.array(
    [[85.0, 80.0], [95.0, 80.0], [95.0, 90.0], [85.0, 90.0]], dtype=np.float64
)


def test_packaging_locked_motors_are_not_refused_by_the_spacing_bounds() -> None:
    # The bug: in packaging mode the chassis spacing is the distance of the
    # two motors, which the user placed by hand, and the d input is greyed
    # out. The bounds violation still charged max(0, d_low - d) and refused
    # the design with the reason "bounds".
    assert CLOSE_MOUNT.distance == pytest.approx(55.0)
    config = EvalConfig()
    assert config.d_bounds[0] == pytest.approx(60.0)

    path = TaskPath(points=SQUARE_POINTS, name="square", closed=True)

    # The core engine checks the moving links only, and the spacing is
    # never charged.
    core = evaluate_packaged_design(
        MechanismParams(55.0, 90.0, 60.0),
        path,
        config,
        PACKAGING_BOX,
        CLOSE_MOUNT,
    )
    assert core.violations["bounds"] == pytest.approx(0.0)
    assert "bounds" not in core.rejection_reasons

    # The advanced engine does the same for the four moving links.
    params = ExtendedLinkParams(
        d=55.0, a_l=90.0, b_l=60.0, a_r=90.0, b_r=60.0
    )
    report = evaluate_extended_design(
        params,
        path,
        config,
        box=PACKAGING_BOX,
        mount=CLOSE_MOUNT,
    )
    assert report.violations["bounds"] == pytest.approx(0.0)
    assert "bounds" not in report.rejection_reasons

    # With the sliding pivot the spacing is a variable of the search again,
    # and the bounds apply.
    sliding = evaluate_extended_design(
        params,
        path,
        config,
        box=PACKAGING_BOX,
        mount=CLOSE_MOUNT,
        allow_slide_b=True,
    )
    assert sliding.violations["bounds"] == pytest.approx(5.0)
    assert "bounds" in sliding.rejection_reasons


@pytest.mark.gui
def test_gui_packaging_mode_accepts_the_pinned_motor_distance(window) -> None:
    # The same case through the window: the motors are 55 mm apart, the
    # spacing input is greyed out, and the design is not refused.
    window.packaging_check.setChecked(True)
    window.motor_a_x_spin.setValue(65.0)
    window.motor_a_y_spin.setValue(210.0)
    window.motor_b_x_spin.setValue(120.0)
    window.motor_b_y_spin.setValue(210.0)

    mount = window.current_mount()
    assert mount.distance == pytest.approx(55.0)
    assert window.d_spin.isEnabled() is False
    assert window.d_spin.value() == pytest.approx(55.0)

    report = window.analyze()
    assert report is not None
    assert window._packaged_report is not None
    assert window._packaged_report.violations["bounds"] == pytest.approx(0.0)
    assert "bounds" not in window._packaged_report.rejection_reasons

# --------------------------------------------------------------------------
# The optimize button, end to end
# --------------------------------------------------------------------------


def _wait_for_search(qt_app, window, timeout: float = 180.0) -> None:
    """Wait until the background search is over.

    Parameters
    ----------
    qt_app : QApplication
        The application, whose events are processed while waiting.
    window : MainWindow
        The window that runs the search.
    timeout : float
        The number of seconds to wait at most.
    """
    deadline = time.monotonic() + timeout
    while window._thread is not None and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.01)
    qt_app.processEvents()
    assert window._thread is None, "the search did not finish in time"


@pytest.mark.gui
def test_gui_optimize_button_runs_the_extended_search_end_to_end(
    qt_app, window
) -> None:
    # The whole advanced workflow, driven through the Optimize button:
    # packaging mode, the knee ground-strike guard with a 4 mm clearance,
    # the second gait, and the robustness goal.
    window.packaging_check.setChecked(True)
    window.ground_guard_check.setChecked(True)
    window.ground_clearance_spin.setValue(4.0)
    window.secondary_path_check.setChecked(True)
    window.objective_combo.setCurrentIndex(2)  # Maximize Robustness
    window.seeds_spin.setValue(1)
    window.max_iter_spin.setValue(20)
    window.population_spin.setValue(10)

    window.optimize_button.click()
    _wait_for_search(qt_app, window)

    status = window.optimize_status.text()
    assert "failed" not in status.lower(), status
    assert "error" not in status.lower(), status
    assert "done:" in status, status

    # The verdict of the search is feasible and the guard was satisfied.
    report = window._extended_report
    assert report is not None
    assert report.feasible is True, report.rejection_reasons
    assert report.violations["ground"] == pytest.approx(0.0)
    assert report.violations["envelope"] == pytest.approx(0.0)
    assert report.report_b is not None

    # The winning dimensions are written back into the inputs.
    params = window.current_extended_params()
    assert params.a_l == pytest.approx(window.a_l_spin.value())
    assert params.b_l == pytest.approx(window.b_l_spin.value())
    assert params.a_r == pytest.approx(window.a_r_spin.value())
    assert params.b_r == pytest.approx(window.b_r_spin.value())

    # And the design in the inputs really keeps the knees above the foot,
    # on both gaits.
    checked = evaluate_extended_design(
        params,
        window.current_path(),
        window.current_config(),
        secondary_path=window.current_secondary_path(),
        box=window.current_box(),
        mount=window.current_mount(),
        ground_guard_enabled=True,
        ground_clearance_mm=4.0,
    )
    assert checked.feasible is True, checked.rejection_reasons
    assert checked.violations["ground"] == pytest.approx(0.0)

    mount = window.current_mount()
    for single in checked.reports:
        valid = np.asarray(single.valid, dtype=bool)
        assert valid.any()
        knee_e = local_to_world(single.knee_e[valid], mount)
        knee_f = local_to_world(single.knee_f[valid], mount)
        foot = local_to_world(single.p[valid], mount)
        toe = local_to_world(single.toe[valid], mount)
        # The ground contact is the lowest point of the end effector.
        reference = np.minimum(foot[:, 1], toe[:, 1])
        assert np.all(knee_e[:, 1] >= reference + 4.0), single.path_name
        assert np.all(knee_f[:, 1] >= reference + 4.0), single.path_name

    # The plots and the animation follow the new design.
    assert window._analysis_params is not None
    assert window._frames, "the animation was not loaded"


@pytest.mark.gui
def test_gui_optimize_covers_every_toggle_combination(window) -> None:
    # Every combination of the toggles has to reach one of the three search
    # engines without an undefined name and without a wrong argument.
    window.seeds_spin.setValue(1)
    window.max_iter_spin.setValue(1)
    window.population_spin.setValue(3)

    combos = 0
    for packaging in (False, True):
        for asymmetric in (False, True):
            for toe in (False, True):
                for guard in (False, True):
                    for secondary in (False, True):
                        window.packaging_check.setChecked(packaging)
                        window.asymmetric_check.setChecked(asymmetric)
                        window.toe_length_spin.setValue(30.0 if toe else 0.0)
                        window.ground_guard_check.setChecked(guard)
                        window.secondary_path_check.setChecked(secondary)

                        results: list[object] = []
                        errors: list[str] = []
                        worker = window.build_optimize_worker()
                        worker.finished.connect(results.append)
                        worker.failed.connect(errors.append)
                        worker.run()

                        assert not errors, (
                            f"packaging={packaging} asymmetric={asymmetric} "
                            f"toe={toe} guard={guard} secondary={secondary}: "
                            f"{errors}"
                        )
                        assert results, "the search produced no result at all"
                        combos += 1

    # The three optimisation goals as well.
    for index, mode in enumerate(("size", "balanced", "robust")):
        window.objective_combo.setCurrentIndex(index)
        assert window.objective_combo.currentData() == mode
        results = []
        errors = []
        worker = window.build_optimize_worker()
        worker.finished.connect(results.append)
        worker.failed.connect(errors.append)
        worker.run()
        assert not errors, f"{mode}: {errors}"
        assert results

    assert combos == 32


@pytest.mark.gui
def test_gui_legend_lists_the_secondary_path(window) -> None:
    # The second gait joins the legend of the canvas as soon as it is
    # enabled.
    window.analyze_button.click()
    view = window.animation_view

    texts = [text.get_text() for text in view.axes.get_legend().get_texts()]
    assert "Target path A" in texts, texts
    assert "Target path B" not in texts, texts

    window.secondary_path_check.setChecked(True)
    window.analyze_button.click()

    texts = [text.get_text() for text in view.axes.get_legend().get_texts()]
    assert "Target path A" in texts, texts
    assert "Target path B" in texts, texts

    # The second gait is drawn in its own colour, and it is really drawn.
    assert view.secondary_target_line.get_label() == "Target path B"
    drawn = np.asarray(view.secondary_target_line.get_xydata())
    assert drawn.shape[0] > 1


def test_package_has_no_undefined_names() -> None:
    # A missing import breaks a code path only when that path runs, so the
    # whole package is checked here instead.
    import builtins
    import pathlib
    import symtable

    import five_bar

    package = pathlib.Path(five_bar.__file__).resolve().parent
    sources = sorted(package.glob("*.py"))
    sources += sorted((package.parent.parent / "tests").glob("*.py"))
    known = set(dir(builtins))

    def walk(table, top, path, problems):
        for symbol in table.get_symbols():
            name = symbol.get_name()
            if not symbol.is_referenced():
                continue
            if symbol.is_assigned() or symbol.is_parameter() or symbol.is_imported():
                continue
            if symbol.is_local() or symbol.is_free():
                continue
            if name in top or name in known:
                continue
            problems.append(f"{path}: {name!r} is used but never defined")
        for child in table.get_children():
            walk(child, top, f"{path}.{child.get_name()}", problems)

    problems: list[str] = []
    for source in sources:
        text = source.read_text(encoding="utf-8")
        table = symtable.symtable(text, str(source), "exec")
        top = {symbol.get_name() for symbol in table.get_symbols()}
        walk(table, top, source.name, problems)

    assert not problems, problems


# --------------------------------------------------------------------------
# Three-goal optimization and synchronized comparison overlays
# --------------------------------------------------------------------------


def _run_fake_three_goals(
    window,
    monkeypatch,
    *,
    toe_length_mm: float = 12.0,
    objective_index: int = 1,
    click_optimize: bool = False,
    qt_app=None,
) -> tuple[list[str], list[str]]:
    """Run the real worker/panel flow with deterministic, cheap searches."""
    window.toe_length_spin.setValue(toe_length_mm)
    window.objective_combo.setCurrentIndex(objective_index)
    calls: list[str] = []

    def fake_optimize(path, config, **kwargs):
        goal = str(kwargs["objective_mode"])
        calls.append(goal)
        base = window.current_extended_params()
        offset = {"size": 0.0, "balanced": 5.0, "robust": 10.0}[goal]
        params = ExtendedLinkParams(
            d=base.d,
            a_l=base.a_l + offset,
            b_l=base.b_l + offset,
            a_r=base.a_r + offset,
            b_r=base.b_r + offset,
            toe_length_mm=base.toe_length_mm,
            toe_angle_deg=base.toe_angle_deg,
        )
        report = evaluate_extended_design(
            params,
            path,
            config,
            secondary_path=kwargs.get("secondary_path"),
            box=kwargs.get("box"),
            mount=kwargs.get("mount"),
            ground_guard_enabled=kwargs.get("ground_guard_enabled", False),
            ground_clearance_mm=kwargs.get("ground_clearance_mm", 0.0),
            allow_slide_b=kwargs.get("allow_slide_b", False),
        )
        return ExtendedOptimizationResult(
            success=bool(report.feasible),
            found_feasible=bool(report.feasible),
            verified_feasible=bool(report.feasible),
            x=params.as_array(),
            params=params,
            objective=float(report.objective),
            report=report,
            verified_report=report,
            objective_mode=goal,
            n_evaluations=1,
            runtime_s=0.001,
            seeds=np.array([0], dtype=np.int64),
            seed_best_x=params.as_array().reshape(1, 5),
            seed_best_objective=np.array([float(report.objective)]),
            seed_feasible=np.array([bool(report.feasible)]),
            mount=kwargs.get("mount"),
        )

    monkeypatch.setattr("five_bar.app.optimize_extended_design", fake_optimize)
    if click_optimize:
        assert qt_app is not None
        window.optimize_button.click()
        _wait_for_search(qt_app, window)
        return calls, []

    worker = window.build_optimize_worker(all_three_goals=True)
    progress: list[str] = []
    errors: list[str] = []
    worker.progress.connect(progress.append)
    worker.failed.connect(errors.append)
    worker.finished.connect(window._on_optimize_finished)
    worker.run()
    assert not errors, errors
    return calls, progress


@pytest.mark.gui
def test_gui_three_goal_storage_and_active_detail_switch(window, monkeypatch) -> None:
    """One worker stores size/balanced/robust and detail switching is free."""
    calls, progress = _run_fake_three_goals(window, monkeypatch)

    assert calls == ["size", "balanced", "robust"]
    assert progress == [
        "Optimizing 1/3: Minimize Size...",
        "Optimizing 2/3: Balanced...",
        "Optimizing 3/3: Maximize Robustness...",
    ]
    assert list(window._goal_results) == ["size", "balanced", "robust"]
    assert window.objective_combo.currentData() == "balanced"
    assert window.active_goal_combo.currentData() == "balanced"
    assert window._analysis_params is window._goal_results["balanced"].params
    assert window._checked_goals() == ("balanced",)
    assert window.goal_size_check.isEnabled() is True
    assert "mm" in window.goal_size_check.text()
    assert "μ=" in window.goal_size_check.text()

    call_count = len(calls)
    robust_index = window.active_goal_combo.findData("robust")
    window.active_goal_combo.setCurrentIndex(robust_index)
    assert len(calls) == call_count, "switching details ran another optimization"
    assert window.objective_combo.currentData() == "robust"
    assert window._analysis_params is window._goal_results["robust"].params
    assert window._extended_report is window._goal_results["robust"].report
    assert window.current_extended_params().a_l == pytest.approx(
        window._goal_results["robust"].params.a_l
    )


@pytest.mark.gui
def test_gui_optimize_without_extended_toggles_still_compares_all_three(
    qt_app, window, monkeypatch
) -> None:
    """The plain configuration still runs and displays all three goals."""
    window.packaging_check.setChecked(False)
    window.asymmetric_check.setChecked(False)
    window.toe_length_spin.setValue(0.0)
    window.ground_guard_check.setChecked(False)
    window.secondary_path_check.setChecked(False)
    assert window.uses_extended_engine() is False

    calls, _progress = _run_fake_three_goals(
        window,
        monkeypatch,
        toe_length_mm=0.0,
        objective_index=0,
        click_optimize=True,
        qt_app=qt_app,
    )

    assert calls == ["size", "balanced", "robust"]
    assert "failed" not in window.optimize_status.text().lower()
    assert list(window._goal_results) == ["size", "balanced", "robust"]
    for goal, result in window._goal_results.items():
        assert result.params.is_symmetric is True
        assert result.params.toe_length_mm == pytest.approx(0.0)
        assert result.report.report_a.ground_guard_enabled is False
        assert result.report.report_b is None
        assert result.mount == window.current_mount()
        check = window.goal_checkboxes[goal]
        assert check.isEnabled() is True
        assert f"{result.report.length:.1f} mm" in check.text()
        assert f"μ={result.report.worst_margin:.2f}" in check.text()

    assert window.active_goal_combo.isEnabled() is True
    assert window.send_all_goals_button.isEnabled() is True
    window.active_goal_combo.setCurrentIndex(
        window.active_goal_combo.findData("robust")
    )
    assert window._analysis_params is window._goal_results["robust"].params

    # Check 1 -> 3, then uncheck 3 -> 2 -> 1; hidden goals leave no artists.
    window.goal_size_check.setChecked(True)
    window.goal_balanced_check.setChecked(True)
    window.goal_robust_check.setChecked(True)
    window.advance_animation(0.04)
    assert window._checked_goals() == ("size", "balanced", "robust")
    for artists in window.animation_view._overlay_artists.values():
        assert artists["left_proximal"].get_visible() is True

    window.goal_robust_check.setChecked(False)
    assert window._checked_goals() == ("size", "balanced")
    assert all(
        len(artist.get_xydata()) == 0
        for artist in window.animation_view._overlay_artists["robust"].values()
    )
    window.goal_balanced_check.setChecked(False)
    assert window._checked_goals() == ("size",)
    assert window.animation_view._overlay_artists["size"][
        "left_proximal"
    ].get_visible() is True
    assert all(
        len(artist.get_xydata()) == 0
        for artist in window.animation_view._overlay_artists["balanced"].values()
    )

    window.send_all_goals_button.click()
    names = {candidate.name for candidate in window.leg_lab.candidates}
    assert {
        "Opt: Minimize Size",
        "Opt: Balanced",
        "Opt: Max Robustness",
    } <= names


@pytest.mark.gui
def test_gui_goal_overlay_checkboxes_draw_one_two_three_and_guard_last(
    window, monkeypatch
) -> None:
    """Overlay artists persist, keep goal colours, and share one path phase."""
    _run_fake_three_goals(window, monkeypatch)
    view = window.animation_view
    window.advance_animation(0.04)

    assert window._checked_goals() == ("balanced",)
    balanced = view._overlay_artists["balanced"]
    assert balanced["left_proximal"].get_visible() is True
    assert len(balanced["left_proximal"].get_xydata()) == 2
    assert balanced["left_proximal"].get_color() != balanced["right_proximal"].get_color()
    assert len(view.left_proximal_line.get_xydata()) == 0
    identities = {
        goal: view._overlay_artists[goal]["left_proximal"]
        for goal in ("size", "balanced", "robust")
    }

    window.goal_size_check.setChecked(True)
    window.advance_animation(0.04)
    assert window._checked_goals() == ("size", "balanced")
    assert view._overlay_artists["size"]["left_proximal"].get_color() == "#0284c7"
    assert view._overlay_artists["balanced"]["left_proximal"].get_color() == "#7c3aed"
    assert len(view._overlay_artists["robust"]["left_proximal"].get_xydata()) == 0

    window.goal_robust_check.setChecked(True)
    window.advance_animation(0.04)
    assert window._checked_goals() == ("size", "balanced", "robust")
    colors = {"size": "#0284c7", "balanced": "#7c3aed", "robust": "#059669"}
    # Compare a target sample for which every design has a valid FK pose;
    # invalid samples deliberately use each design's nearest-valid fallback.
    common = next(
        index
        for index in range(len(window._frames))
        if all(window._goal_animation[goal][1][index].valid for goal in colors)
    )
    fraction = common / float(len(window._frames))
    view.update(
        window._analysis_params, window._frames[common], trace=False, fraction=fraction
    )
    feet = []
    for goal, color in colors.items():
        artist = view._overlay_artists[goal]["left_proximal"]
        assert artist is identities[goal]
        assert artist.get_color() == color
        assert artist.get_alpha() == pytest.approx(0.80)
        assert len(artist.get_xydata()) == 2
        # The tracked target is the toe tip in this extended-engine fixture.
        feet.append(np.asarray(view._overlay_artists[goal]["toe"].get_xydata())[1])
    assert feet[0] == pytest.approx(feet[1], abs=1e-6)
    assert feet[1] == pytest.approx(feet[2], abs=1e-6)
    legend = [text.get_text() for text in view.axes.get_legend().get_texts()]
    for label in ("Minimize Size", "Balanced", "Maximize Robustness"):
        assert label in legend

    for check in window.goal_checkboxes.values():
        check.setChecked(False)
    window.advance_animation(0.04)
    assert window._checked_goals() == ("robust",)
    assert window.goal_robust_check.isChecked() is True
    assert len(view.target_line.get_xydata()) > 1
    assert len(view.left_proximal_line.get_xydata()) == 0
    assert np.asarray(view.motor_markers.get_xydata()).shape == (2, 2)
    assert view._overlay_artists["robust"]["left_proximal"].get_visible() is True
    for goal in ("size", "balanced"):
        artists = view._overlay_artists[goal]
        assert artists["left_proximal"].get_visible() is False
        assert len(artists["left_proximal"].get_xydata()) == 0


@pytest.mark.gui
def test_gui_unchecking_goals_clears_artists_and_legend_immediately(
    window, monkeypatch
) -> None:
    """The exact 3 -> 2 -> 1 sequence leaves no ghost artists or labels."""
    _run_fake_three_goals(window, monkeypatch)
    view = window.animation_view
    window.animation_timer.stop()
    window.goal_size_check.setChecked(True)
    window.goal_robust_check.setChecked(True)

    def legend_labels() -> list[str]:
        legend = view.axes.get_legend()
        assert legend is not None
        return [text.get_text() for text in legend.get_texts()]

    for artists in view._overlay_artists.values():
        assert all(artist.get_visible() is True for artist in artists.values())
    labels = legend_labels()
    for label in ("Minimize Size", "Balanced", "Maximize Robustness"):
        assert label in labels
    assert "Motors A, B" in labels
    assert "Target path A" in labels

    window.goal_robust_check.setChecked(False)
    assert all(
        artist.get_visible() is False
        for artist in view._overlay_artists["robust"].values()
    )
    assert all(
        len(artist.get_xydata()) == 0
        for artist in view._overlay_artists["robust"].values()
    )
    for goal in ("size", "balanced"):
        assert all(
            artist.get_visible() is True
            for artist in view._overlay_artists[goal].values()
        )
    labels = legend_labels()
    assert "Maximize Robustness" not in labels
    assert "Minimize Size" in labels
    assert "Balanced" in labels

    window.goal_balanced_check.setChecked(False)
    assert all(
        artist.get_visible() is True
        for artist in view._overlay_artists["size"].values()
    )
    for goal in ("balanced", "robust"):
        assert all(
            artist.get_visible() is False
            for artist in view._overlay_artists[goal].values()
        )
    labels = legend_labels()
    assert "Minimize Size" in labels
    assert "Balanced" not in labels
    assert "Maximize Robustness" not in labels
    assert "Motors A, B" in labels
    assert "Target path A" in labels


@pytest.mark.gui
def test_gui_goal_metric_text_is_complete_and_fits_panel(
    qt_app, window, monkeypatch
) -> None:
    """The robustness margin is fully visible in the widened side panel."""
    _run_fake_three_goals(window, monkeypatch)
    window.show()
    qt_app.processEvents()

    panel = window.goal_comparison_group
    check = window.goal_robust_check
    expected = f"μ={window._goal_results['robust'].report.worst_margin:.2f}"
    assert expected in check.text()
    assert "\n" in check.text()
    assert panel.minimumWidth() >= 295

    metric_line = next(line.strip() for line in check.text().splitlines() if "μ=" in line)
    text_width = check.fontMetrics().horizontalAdvance(metric_line)
    assert text_width + 32 <= check.width(), (
        f"metric needs {text_width + 32}px but checkbox is {check.width()}px"
    )
    assert check.width() >= check.sizeHint().width()


@pytest.mark.gui
def test_gui_send_all_three_goals_upserts_leg_lab(window, monkeypatch) -> None:
    """The Lab receives one upserted candidate per optimized goal."""
    _run_fake_three_goals(window, monkeypatch)
    expected = {"Opt: Minimize Size", "Opt: Balanced", "Opt: Max Robustness"}

    window.send_all_goals_button.click()
    assert window.workspace_tabs.currentIndex() == 1
    names = {candidate.name for candidate in window.leg_lab.candidates}
    assert expected <= names
    count = len(window.leg_lab.candidates)

    window.send_all_goals_button.click()
    assert len(window.leg_lab.candidates) == count

    window.motor_a_x_spin.setValue(window.motor_a_x_spin.value() + 1.0)
    assert window._goal_results == {}
    assert window.send_all_goals_button.isEnabled() is False
    assert window.goal_size_check.isEnabled() is False


@pytest.mark.gui
def test_two_click_motor_placement_works_without_packaging(window) -> None:
    """Two clicks update the active mount without enabling box constraints."""
    window.packaging_check.setChecked(False)
    window.canvas_mode_combo.setCurrentIndex(
        window.canvas_mode_combo.findData("motor_pair")
    )
    assert window.packaging_check.isChecked() is False
    view = window.animation_view
    view.canvas.draw()

    for point in ((-20.0, 30.0), (100.0, 80.0)):
        x_pixel, y_pixel = view.axes.transData.transform(point)
        event = MouseEvent(
            "button_press_event", view.canvas, x_pixel, y_pixel, button=1
        )
        event.inaxes = view.axes
        view.canvas.callbacks.process("button_press_event", event)
        release = MouseEvent(
            "button_release_event", view.canvas, x_pixel, y_pixel, button=1
        )
        release.inaxes = view.axes
        view.canvas.callbacks.process("button_release_event", release)

    mount = window.current_mount()
    assert mount.motor_a == pytest.approx((-20.0, 30.0), abs=1.0)
    assert mount.motor_b == pytest.approx((100.0, 80.0), abs=1.0)
    assert window.packaging_check.isChecked() is False
    assert view.box is None
    assert view.mount == mount
    assert window.current_params().d == pytest.approx(mount.distance)

    report = window.analyze()
    local_target = world_to_local(window.current_path().points, mount)
    np.testing.assert_allclose(report.p_target[0], local_target[0], atol=1e-9)
    assert window._analysis_params.d == pytest.approx(mount.distance)
    window.seeds_spin.setValue(1)
    window.max_iter_spin.setValue(1)
    window.population_spin.setValue(3)
    worker = window.build_optimize_worker()
    assert worker._mount == mount
    assert worker._box is None
    results = []
    errors = []
    worker.finished.connect(results.append)
    worker.failed.connect(errors.append)
    worker.run()
    assert not errors
    assert len(results) == 1
    assert results[0].mount == mount
    assert results[0].report.violations["envelope"] == pytest.approx(0.0)


@pytest.mark.gui
def test_tilted_mount_places_flat_preset_on_world_horizontal_stance(window) -> None:
    """A loaded walking preset never inherits the chassis tilt."""
    window._set_motor_mount_without_signals(
        MotorMount((65.0, 200.0), (185.0, 225.0))
    )
    window.gait_preset_combo.setCurrentIndex(
        window.gait_preset_combo.findData("flat_walk_cheetah_bezier")
    )

    path = window.load_gait_preset("A")
    stance = np.asarray(window._preset_trajectories["A"].is_stance, dtype=bool)
    stance_points = np.asarray(path.points, dtype=np.float64)[stance]

    assert stance_points.shape[0] > 1
    assert abs(float(stance_points[0, 1] - stance_points[-1, 1])) < 1e-6
    assert float(np.ptp(stance_points[:, 1])) < 1e-6
    midpoint = 0.5 * (window.current_mount().a + window.current_mount().b)
    trajectory = window._preset_trajectories["A"]
    expected = trajectory.p_mm + midpoint - np.array(
        [trajectory.x_center_mm, 0.0]
    )
    np.testing.assert_allclose(path.points, expected, atol=1e-9)


@pytest.mark.gui
def test_tilted_mount_keeps_preset_stair_treads_and_risers_world_orthogonal(
    window,
) -> None:
    """The dashed terrain uses the same zero-rotation placement as its path."""
    window._set_motor_mount_without_signals(
        MotorMount((65.0, 200.0), (185.0, 225.0))
    )
    window.gait_preset_combo.setCurrentIndex(
        window.gait_preset_combo.findData("stair_ascent_ibc_step")
    )
    window.load_gait_preset("A")

    terrain = window._stair_context_for("A")
    assert terrain.shape == (4, 2)
    assert abs(float(terrain[0, 1] - terrain[1, 1])) < 1e-6
    assert abs(float(terrain[2, 1] - terrain[3, 1])) < 1e-6
    assert abs(float(terrain[1, 0] - terrain[2, 0])) < 1e-6


@pytest.mark.gui
def test_ibc_preset_auto_expands_box_without_scaling(window) -> None:
    """Auto-expand keeps the exact chassis geometry and fits path and motors."""
    window.gait_preset_combo.setCurrentIndex(
        window.gait_preset_combo.findData("stair_ascent_ibc_step")
    )
    assert window.gait_h_spin.value() == pytest.approx(350.0)
    window.packaging_check.setChecked(True)
    assert window.gait_box_fit_combo.currentData() == "expand"

    path = window.load_gait_preset("A")
    box = window.current_box()
    assert box.height_mm > 250.0
    assert "Box auto-expanded to fit stair_ascent_ibc_step" in window.status_label.text()
    all_points = np.vstack(
        (path.points, window.current_mount().a, window.current_mount().b)
    )
    assert np.all(all_points[:, 0] >= box.x_min)
    assert np.all(all_points[:, 0] <= box.x_max)
    assert np.all(all_points[:, 1] >= box.y_min)
    assert np.all(all_points[:, 1] <= box.y_max)

    chassis = world_to_local(path.points, window.current_mount())
    np.testing.assert_allclose(
        chassis, window._preset_trajectories["A"].p_mm, atol=1e-9
    )
    assert float(np.max(chassis[:, 1])) < 0.0


@pytest.mark.gui
def test_ibc_preset_explicit_scale_is_uniform_and_reported(window) -> None:
    """Only the explicit policy scales the absolute preset path."""
    window.packaging_check.setChecked(True)
    window.gait_box_fit_combo.setCurrentIndex(
        window.gait_box_fit_combo.findData("scale")
    )
    window.box_width_spin.setValue(180.0)
    window.box_height_spin.setValue(180.0)
    window.gait_preset_combo.setCurrentIndex(
        window.gait_preset_combo.findData("stair_ascent_ibc_step")
    )
    original = local_to_world(
        window.current_gait_preset_trajectory().p_mm, window.current_mount()
    )
    box = window.current_box()
    path = window.load_gait_preset("A")

    centered_original = original - np.mean(original, axis=0)
    centered_actual = path.points - np.mean(path.points, axis=0)
    scale = float(
        np.sum(centered_actual * centered_original)
        / np.sum(centered_original * centered_original)
    )
    assert 0.0 < scale < 1.0
    np.testing.assert_allclose(
        centered_actual, scale * centered_original, atol=1e-9
    )
    assert np.all(path.points[:, 0] >= box.x_min)
    assert np.all(path.points[:, 0] <= box.x_max)
    assert np.all(path.points[:, 1] >= box.y_min)
    assert np.all(path.points[:, 1] <= box.y_max)
    assert (
        f"Path scaled by {scale:.3g}x to fit box "
        "(absolute dimensions scaled by user request)"
    ) in window.status_label.text()


@pytest.mark.gui
@pytest.mark.parametrize("packaging", [False, True])
def test_move_path_translates_loaded_preset_in_both_modes(window, packaging) -> None:
    """Move Path rigidly translates a loaded preset with or without a box."""
    window.packaging_check.setChecked(packaging)
    window.gait_preset_combo.setCurrentIndex(
        window.gait_preset_combo.findData("stair_ascent_ibc_step")
    )
    before = np.asarray(window.load_gait_preset("A").points, dtype=np.float64).copy()
    snapshot = window._on_path_snapshot()
    delta = np.array([12.0, 7.0])
    window._on_path_translated(snapshot, delta)
    window._on_path_drag_finished()

    np.testing.assert_allclose(window.current_path().points, before + delta, atol=1e-9)
    assert np.asarray(window.raw_path_points).shape == before.shape


@pytest.mark.gui
def test_path_b_status_suffix_never_duplicates(window) -> None:
    """Repeated extended refreshes rebuild rather than append status text."""
    window.secondary_path_check.setChecked(True)
    window.analyze()
    window.analyze()
    assert window.packaging_label.text().count("| path B:") == 1
    window.analyze()
    assert window.packaging_label.text().count("| path B:") == 1


# --------------------------------------------------------------------------
# Essential / Advanced demo view and compact output
# --------------------------------------------------------------------------


@pytest.mark.gui
def test_gui_essential_view_defaults_and_advanced_controls_toggle(
    qt_app, window
) -> None:
    """Startup is concise, and Advanced reveals rather than recreates widgets."""
    window.show()
    qt_app.processEvents()

    assert window.show_advanced_checkbox.isChecked() is False
    assert window.show_advanced_checkbox.isVisible() is True
    assert [window.workspace_tabs.tabText(index) for index in range(3)] == [
        "Optimizer",
        "Robotic Leg Lab",
        "Motor Catalog",
    ]

    advanced = (
        (window.keep_horizontal_check, window.box_paths_page),
        (window.target_path_combo, window.box_paths_page),
        (window.smoothing_spin, window.box_paths_page),
        (window.joint_limits_check, window.linkage_page),
        (window.asymmetric_check, window.linkage_page),
        (window.toe_length_spin, window.linkage_page),
        (window.seeds_spin, window.optimize_page),
        (window.ground_guard_check, window.optimize_page),
        (window.compare_button, window.optimize_page),
    )
    essential = (
        (window.path_combo, window.box_paths_page),
        (window.packaging_check, window.box_paths_page),
        (window.gait_preset_combo, window.box_paths_page),
        (window.gait_h_spin, window.box_paths_page),
        (window.load_preset_a_button, window.box_paths_page),
        (window.d_spin, window.linkage_page),
        (window.mu1_spin, window.linkage_page),
        (window.mu2_spin, window.linkage_page),
        (window.max_step_spin, window.linkage_page),
        (window.d_min_spin, window.linkage_page),
        (window.a_max_spin, window.linkage_page),
        (window.b_max_spin, window.linkage_page),
        (window.analyze_button, window.optimize_page),
        (window.optimize_button, window.optimize_page),
        (window.export_json_button, window.optimize_page),
        (window.export_csv_button, window.optimize_page),
        (window.export_path_label, window.optimize_page),
    )

    for widget, page in advanced:
        assert widget.isVisibleTo(page.widget()) is False
    for widget, page in essential:
        assert widget.isVisibleTo(page.widget()) is True
    assert window.summary_output_group.isHidden() is False
    assert window.status_group.isHidden() is True

    widgets_before = tuple(widget for widget, _page in advanced)
    window.show_advanced_checkbox.setChecked(True)
    qt_app.processEvents()
    for widget, page in advanced:
        assert widget.isVisibleTo(page.widget()) is True
    assert widgets_before == tuple(widget for widget, _page in advanced)
    assert window.summary_output_group.isHidden() is False
    assert window.status_group.isHidden() is False

    window.show_advanced_checkbox.setChecked(False)
    qt_app.processEvents()
    for widget, page in advanced:
        assert widget.isVisibleTo(page.widget()) is False
    for widget, page in essential:
        assert widget.isVisibleTo(page.widget()) is True


@pytest.mark.gui
def test_gui_max_step_is_an_essential_eval_config_input(window) -> None:
    """The new threshold is visible and preserves the core default."""
    assert window.max_step_spin.value() == pytest.approx(EvalConfig().max_step_deg)
    assert window.max_step_spin.isVisibleTo(window.linkage_page.widget()) is True

    window.max_step_spin.setValue(25.0)
    assert window.current_config().max_step_deg == pytest.approx(25.0)


@pytest.mark.gui
def test_gui_summary_output_updates_after_analysis_and_frame_scrub(window) -> None:
    """All four bold lines track the evaluated design and the displayed pose."""
    labels = (
        window.summary_link_lengths_label,
        window.summary_feasibility_label,
        window.summary_margins_label,
        window.summary_angles_label,
    )
    for label, field in zip(
        labels,
        ("Link lengths:", "Feasibility verdict:", "Singularity margins:", "Hip angles:"),
    ):
        assert field in label.text()
        assert label.font().bold() is True
        assert label.wordWrap() is True

    window.analyze_button.click()
    report = window._analysis
    assert report is not None
    assert window.summary_link_lengths_label.text() == (
        "Link lengths: d=120.0, a=90.0, b=60.0 mm (L=300.0 mm)"
    )
    assert "FEASIBLE (analyzed)" in window.summary_feasibility_label.text()
    assert f"mu1 = {report.obs_mu1_min:.3f}" in window.summary_margins_label.text()
    assert f"mu2 = {report.obs_mu2_min:.3f}" in window.summary_margins_label.text()
    first = window._frames[0]
    assert f"q1 = {first.q_deg[0]:.1f} deg" in window.summary_angles_label.text()
    assert f"q2 = {first.q_deg[1]:.1f} deg" in window.summary_angles_label.text()
    # Hiding the detailed group never stops its established text updates.
    assert window.status_group.isHidden() is True
    assert window.status_label.text().startswith("FEASIBLE")

    window.animation_slider.setValue(500)
    frame = window.animation_view._last_frame
    assert frame is not None
    assert f"q1 = {frame.q_deg[0]:.1f} deg" in window.summary_angles_label.text()
    assert f"q2 = {frame.q_deg[1]:.1f} deg" in window.summary_angles_label.text()


@pytest.mark.gui
def test_gui_summary_output_reports_optimization_and_asymmetric_lengths(
    window, monkeypatch
) -> None:
    """Search flags and asymmetric dimensions appear without opening Advanced."""
    _run_fake_three_goals(window, monkeypatch, toe_length_mm=0.0, objective_index=0)

    result = window._goal_results["size"]
    assert result.found_feasible is True
    assert result.verified_feasible is True
    assert window.summary_feasibility_label.text() == (
        "Feasibility verdict: FEASIBLE (found & verified)"
    )
    assert "#15803d" in window.summary_feasibility_label.styleSheet()

    window.asymmetric_check.setChecked(True)
    window.a_l_spin.setValue(95.0)
    window.b_l_spin.setValue(61.0)
    window.a_r_spin.setValue(85.0)
    window.b_r_spin.setValue(59.0)
    window.analyze()

    assert window.summary_link_lengths_label.text() == (
        "Link lengths: d=120.0, a_L=95.0, b_L=61.0, a_R=85.0, b_R=59.0 mm"
    )

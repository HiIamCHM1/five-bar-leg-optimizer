"""Regression checks for native-font, mnemonic, and viewport follow-up bugs."""
from __future__ import annotations

import os

import pytest
from PySide6.QtWidgets import QAbstractButton, QApplication, QGroupBox, QTabWidget

from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.ui.app import LegStudioWindow


@pytest.fixture(scope="session")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp):
    widget = LegStudioWindow()
    widget.paths.append(flat_walk())
    widget.box_width.setValue(300.0)
    widget.box_height.setValue(300.0)
    widget._refresh_path_list()
    widget.show_default_design.setChecked(True)
    widget.refresh_design()
    widget.resize(1280, 800)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.animation_timer.stop()
    widget.export_panel.simulation_timer.stop()
    widget.close()
    qapp.processEvents()


def _qt_display_text(text: str) -> str:
    """Resolve Qt ampersand mnemonics the way button/tab painting does."""
    result: list[str] = []
    index = 0
    while index < len(text):
        if text[index] != "&":
            result.append(text[index])
            index += 1
        elif index + 1 < len(text) and text[index + 1] == "&":
            result.append("&")
            index += 2
        else:
            index += 1
    return "".join(result)


def test_workspace_tabs_render_literal_ampersands_not_mnemonic_underscores(window):
    expected = (
        "Design & Motion",
        "Margins",
        "Violations",
        "Measurements & Multi-Speed",
        "Load Capacity, Assembly BOM & Exports",
        "Design Comparison",
    )
    actual = tuple(_qt_display_text(window.tabs.tabText(index)) for index in range(window.tabs.count()))
    assert actual == expected


def test_all_other_button_tab_and_group_labels_escape_literal_ampersands(window):
    for tabs in window.findChildren(QTabWidget):
        for index in range(tabs.count()):
            text = tabs.tabText(index)
            assert _qt_display_text(text).count("&") == text.count("&&")
    for widget in (*window.findChildren(QAbstractButton), *window.findChildren(QGroupBox)):
        text = widget.text() if isinstance(widget, QAbstractButton) else widget.title()
        if "&" in text:
            assert _qt_display_text(text).count("&") == text.count("&&"), (type(widget).__name__, text)


def test_toolbox_headers_include_macos_font_padding_and_full_tooltips(window, qapp):
    headers = {
        button.text(): button
        for button in window.levels.findChildren(QAbstractButton)
        if button.metaObject().className() == "QToolBoxButton"
    }
    assert len(headers) == window.levels.count()
    for index in range(window.levels.count()):
        title = window.levels.itemText(index)
        button = headers[title]
        required_height = button.fontMetrics().height() + 16  # 7 px vertical padding + 1 px border per side
        assert button.height() >= required_height
        assert window.levels.itemToolTip(index) == title
        window.levels.setCurrentIndex(index)
        qapp.processEvents()


def test_narrow_toolbox_headers_elide_with_lossless_tooltips(window, qapp):
    original_width = window.levels.width()
    window.levels.resize(150, window.levels.height())
    window.levels.refresh_headers()
    qapp.processEvents()
    assert "…" in window.levels.itemText(1)
    assert window.levels.itemToolTip(1) == window.levels.fullItemText(1)
    assert window.levels.fullItemText(1) == "Level 2: Hardware selection (defaults provided)"
    window.levels.resize(original_width, window.levels.height())
    window.levels.refresh_headers()
    qapp.processEvents()
    assert window.levels.itemText(1) == window.levels.fullItemText(1)


def test_design_axes_use_at_least_three_quarters_of_canvas(window, qapp):
    for size in ((1280, 800), (1600, 1000)):
        window.resize(*size)
        qapp.processEvents()
        canvas = window.design_canvas
        canvas.draw()
        position = canvas.ax.get_position()
        assert position.width * position.height >= 0.75


def test_assembly_view_uses_depth_buffer_natively_and_falls_back_offscreen(window):
    view = window.export_panel.assembly_view
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        assert not view.uses_depth_buffer
        assert "3D OpenGL is unavailable" in view.fallback_label.text()
        assert view.retry_button.isEnabled()
    else:
        assert view.uses_depth_buffer
        assert view.gl_widget is not None

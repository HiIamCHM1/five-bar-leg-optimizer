"""Cross-platform appearance, contrast, and responsive-layout regressions."""

from __future__ import annotations

import os

import pytest
from matplotlib.colors import to_rgb, to_rgba
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QComboBox, QFileDialog, QGroupBox, QHeaderView, QMainWindow, QScrollArea, QTabWidget, QWidget

from leg_studio_v2.core.io_project import project_to_dict
from leg_studio_v2.ui import theme as theme_module
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.theme import (
    COLORS,
    apply_theme,
    current_theme,
    file_dialog_options,
    path_color,
    plot_font_size,
    saved_theme,
)


@pytest.fixture(scope="session")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    settings_path = tmp_path / "theme.ini"
    monkeypatch.setattr(
        theme_module,
        "QSettings",
        lambda: QSettings(str(settings_path), QSettings.Format.IniFormat),
    )
    apply_theme(qapp, "light")
    widget = LegStudioWindow()
    widget.show()
    qapp.processEvents()
    yield widget
    widget.animation_timer.stop()
    widget.export_panel.simulator.simulation_timer.stop()
    widget.close()
    apply_theme(qapp, "light")
    qapp.processEvents()


def _luminance(color: str) -> float:
    channels = [int(color[index:index + 2], 16) / 255.0 for index in (1, 3, 5)]
    linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
    return sum(value * weight for value, weight in zip(linear, (0.2126, 0.7152, 0.0722)))


def _contrast(first: str, second: str) -> float:
    light, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize("theme", ("light", "dark"))
def test_fusion_palette_font_and_all_semantic_text_colors(qapp, monkeypatch, theme):
    # Capture the base style immediately before QSS installs its proxy.
    fusion_at_qss_install = []
    original_set_stylesheet = QApplication.setStyleSheet

    def checked_set_stylesheet(app, stylesheet):
        fusion_at_qss_install.append(app.style().inherits("QFusionStyle"))
        original_set_stylesheet(app, stylesheet)

    monkeypatch.setattr(QApplication, "setStyleSheet", checked_set_stylesheet)
    apply_theme(qapp, theme)
    assert fusion_at_qss_install[-1] is True
    # The app-level QSS intentionally wraps Fusion in QStyleSheetStyle.
    assert qapp.property("legStudioThemeApplied") is True
    assert current_theme() == theme
    assert qapp.palette().color(qapp.palette().ColorRole.Window).name() == COLORS.WINDOW
    assert qapp.font().pixelSize() == -1
    assert qapp.font().pointSizeF() > 0
    palette = qapp.palette()
    for role in (
        palette.ColorRole.Window,
        palette.ColorRole.WindowText,
        palette.ColorRole.Base,
        palette.ColorRole.AlternateBase,
        palette.ColorRole.Text,
        palette.ColorRole.Button,
        palette.ColorRole.ButtonText,
        palette.ColorRole.Highlight,
        palette.ColorRole.HighlightedText,
        palette.ColorRole.ToolTipBase,
        palette.ColorRole.ToolTipText,
        palette.ColorRole.PlaceholderText,
    ):
        assert palette.color(role).isValid()

    pairs = [
        (COLORS.TEXT, COLORS.WINDOW),
        (COLORS.TEXT, COLORS.PANEL),
        (COLORS.TEXT, COLORS.BASE),
        (COLORS.TEXT, COLORS.BUTTON),
        (COLORS.MUTED, COLORS.PANEL),
        (COLORS.DISABLED, COLORS.BUTTON_DISABLED),
        (COLORS.DISABLED, COLORS.PANEL),
        (COLORS.HIGHLIGHTED_TEXT, COLORS.HIGHLIGHT),
        (COLORS.HIGHLIGHTED_TEXT, COLORS.HIGHLIGHT_DISABLED),
        (COLORS.TEXT, COLORS.TOOLTIP_BASE),
        (COLORS.INFO, COLORS.INFO_BACKGROUND),
        (COLORS.INFO, COLORS.PANEL),
        (COLORS.SUCCESS, COLORS.PANEL),
        (COLORS.WARNING, COLORS.PANEL),
        (COLORS.ERROR, COLORS.PANEL),
        (COLORS.HIGHLIGHTED_TEXT, COLORS.BADGE_HOLD),
        (COLORS.HIGHLIGHTED_TEXT, COLORS.BADGE_CCW),
        (COLORS.HIGHLIGHTED_TEXT, COLORS.BADGE_CW),
    ]
    assert all(_contrast(*pair) >= 4.5 for pair in pairs)
    for color in (COLORS.BLUE, COLORS.PURPLE, COLORS.TEAL, COLORS.AMBER, COLORS.SKY, COLORS.LIGHT, COLORS.DISTAL_RIGHT):
        assert _contrast(color, COLORS.BASE) >= 3.0


def test_theme_overrides_preexisting_light_or_dark_os_palettes(qapp):
    for os_color in ("#fafafa", "#111111"):
        qapp.setPalette(QPalette(QColor(os_color)))
        apply_theme(qapp)
        assert qapp.palette().color(QPalette.ColorRole.Window).name() == COLORS.WINDOW
        assert qapp.palette().color(QPalette.ColorRole.Text).name() == COLORS.TEXT
        assert qapp.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text).name() == COLORS.DISABLED


def test_file_dialogs_opt_out_of_os_controlled_appearance():
    assert file_dialog_options() & QFileDialog.Option.DontUseNativeDialog
    directory_options = file_dialog_options(directory=True)
    assert directory_options & QFileDialog.Option.DontUseNativeDialog
    assert directory_options & QFileDialog.Option.ShowDirsOnly


def test_no_local_stylesheets_or_pixel_font_rules_remain(window, qapp):
    assert not any(widget.styleSheet() for widget in window.findChildren(QWidget))
    assert "font-size:" not in qapp.styleSheet()
    assert "Segoe" not in qapp.styleSheet()


def test_tabs_have_separate_padded_titles_scroll_fallback_and_tooltips(window):
    for tabs in window.findChildren(QTabWidget):
        assert tabs.documentMode()
        assert tabs.tabBar().usesScrollButtons()
        assert tabs.tabBar().elideMode() == Qt.TextElideMode.ElideNone
        for index in range(tabs.count()):
            assert tabs.tabToolTip(index) == tabs.tabText(index)
            assert tabs.tabBar().tabRect(index).width() > 0


def test_sidebar_is_font_metric_sized_without_horizontal_scrolling(window):
    scroll = window.sidebar_scroll
    assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    required_header_width = max(
        window.fontMetrics().horizontalAdvance(window.levels.itemText(index))
        + 2 * window.fontMetrics().height()
        for index in range(window.levels.count())
    )
    assert scroll.minimumWidth() >= required_header_width
    assert scroll.maximumWidth() > 1000
    for page_scroll in window.levels.findChildren(QScrollArea):
        assert page_scroll.widgetResizable()
        assert page_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    for index in range(window.levels.count()):
        window.levels.setCurrentIndex(index)
        qapp = QApplication.instance()
        qapp.processEvents()
        assert scroll.widget().width() <= scroll.viewport().width()
    assert window.tabs.tabBar().count() == 5


def test_small_and_large_windows_do_not_force_horizontal_overflow(window, qapp):
    for width, height in ((1280, 800), (1920, 1200)):
        window.resize(width, height)
        qapp.processEvents()
        assert window.width() == width
        assert window.height() == height
        assert window.sidebar_scroll.widget().width() <= window.sidebar_scroll.viewport().width()


def test_group_box_titles_stay_above_their_contents(window):
    for group in window.findChildren(QGroupBox):
        assert group.contentsMargins().top() >= group.fontMetrics().height()


def test_disabled_controls_and_status_properties_use_the_shared_theme(window):
    assert not window.export_panel.play_pause_button.isEnabled()
    assert not window.export_panel.speed_profile_combo.isEnabled()
    assert window.summary_feasibility_label.property("status") == "muted"
    assert window.optimization_status_label.property("banner") is True
    assert window.warning_banner.property("status") == "warning"


def test_every_matplotlib_figure_uses_the_current_theme(window):
    panels = (
        window.design_canvas,
        window.margins_panel.canvas,
        window.violations_panel.canvas,
        window.measurements_panel.canvas,
        window.export_panel.assembly_view.canvas,
        window.export_panel.telemetry_panel.waveform_canvas,
    )
    for canvas in panels:
        assert canvas.figure.get_facecolor()[:3] == pytest.approx(to_rgb(COLORS.WINDOW))
        assert canvas.minimumWidth() == 0
        assert canvas.minimumHeight() == 0
        assert canvas.devicePixelRatioF() >= 1.0
        for axis in canvas.figure.axes:
            assert axis.get_facecolor()[:3] == pytest.approx(to_rgb(COLORS.BASE))
            assert axis.xaxis.label.get_color().lower() == COLORS.TEXT.lower()
            assert axis.title.get_fontsize() == pytest.approx(plot_font_size("title"))


def test_theme_menu_defaults_to_light_switches_live_and_persists(window, qapp):
    assert saved_theme() == "light"
    assert window.view_menu.title() == "&View"
    assert window.theme_menu.title() == "&Theme"
    assert window.theme_actions["light"].isChecked()
    window.add_preset_path()
    window.show_default_design.setChecked(True)
    qapp.processEvents()
    canvas = window.design_canvas
    original_project = project_to_dict(window.current_project())
    margin_alpha = canvas._margin_artists[0].get_facecolor()[3]
    assembly = window.export_panel.assembly_view
    assert "a_L" in assembly.collections

    window.theme_actions["dark"].trigger()
    qapp.processEvents()
    assert current_theme() == "dark"
    assert saved_theme() == "dark"
    assert window.theme_actions["dark"].isChecked()
    assert not window.theme_actions["light"].isChecked()
    assert qapp.palette().color(QPalette.ColorRole.Window).name() == COLORS.WINDOW
    assert canvas.figure.get_facecolor()[:3] == pytest.approx(to_rgb(COLORS.WINDOW))
    assert canvas._bar_artists[0].get_color() == COLORS.BLUE
    legend = canvas.ax.get_legend()
    proximal_index = next(
        index for index, text in enumerate(legend.get_texts())
        if text.get_text().startswith("Left proximal")
    )
    assert legend.legend_handles[proximal_index].get_color() == COLORS.BLUE
    assert canvas._box_artist.get_edgecolor() == pytest.approx(to_rgba(COLORS.LIGHT))
    assert canvas._margin_artists[0].get_facecolor()[3] == pytest.approx(margin_alpha)
    assert canvas._summary.get_bbox_patch().get_facecolor()[:3] == pytest.approx(to_rgb(COLORS.PANEL))
    assert assembly.collections["a_L"].get_facecolor()[0] == pytest.approx(to_rgba(COLORS.BLUE, 0.94))
    assert assembly.collections["motor_b"].get_facecolor()[0] == pytest.approx(to_rgba(COLORS.BADGE_HOLD, 0.94))
    assert assembly.collections["b_R"].get_facecolor()[0] == pytest.approx(to_rgba(COLORS.DISTAL_RIGHT, 0.94))
    assert project_to_dict(window.current_project()) == original_project

    window.theme_actions["light"].trigger()
    qapp.processEvents()
    assert current_theme() == "light"
    assert saved_theme() == "light"
    assert canvas._bar_artists[0].get_color() == COLORS.BLUE
    assert canvas.figure.get_facecolor()[:3] == pytest.approx(to_rgb(COLORS.WINDOW))
    assert project_to_dict(window.current_project()) == original_project

    window.theme_actions["dark"].trigger()
    window.preset_combo.setCurrentText("Stair Up")
    window.add_preset_path()
    assert canvas._path_artists[-1].get_color() == path_color(1)


def test_measurement_tables_stretch_and_combo_values_have_full_tooltips(window):
    assert window.findChildren(QComboBox)
    assert all(combo.minimumContentsLength() >= 14 for combo in window.findChildren(QComboBox))
    for table in (window.measurements_panel.metrics, window.measurements_panel.speed_table):
        for column in range(table.columnCount()):
            assert table.horizontalHeader().sectionResizeMode(column) == QHeaderView.ResizeMode.Stretch
    combo = window.margins_panel.goal_combo
    combo.addItem("maximize_robustness")
    combo.setCurrentText("maximize_robustness")
    assert combo.toolTip() == "maximize_robustness"
    assert combo.minimumContentsLength() >= len("maximize_robustness")


def test_legend_wraps_full_labels_instead_of_clipping_at_narrow_canvas(window):
    window.add_preset_path()
    window.show_default_design.setChecked(True)
    canvas = window.design_canvas
    canvas.resize(400, 500)
    canvas.draw()
    legend = canvas.ax.get_legend()
    bounds = legend.get_window_extent(canvas.get_renderer())
    assert bounds.x1 <= canvas.figure.bbox.x1 + 1.0
    assert any("\n" in text.get_text() for text in legend.get_texts())
    for text in legend.get_texts():
        assert "…" not in text.get_text()


def test_direct_window_construction_installs_fusion_before_qmainwindow(qapp, monkeypatch):
    apply_theme(qapp, "light")
    qapp.setProperty("legStudioThemeApplied", False)
    monkeypatch.setattr(theme_module, "saved_theme", lambda: "light")
    initialized_with_theme = []
    original_init = QMainWindow.__init__

    def checked_init(widget):
        initialized_with_theme.append(qapp.property("legStudioThemeApplied"))
        original_init(widget)

    monkeypatch.setattr(QMainWindow, "__init__", checked_init)
    widget = LegStudioWindow()
    assert initialized_with_theme == [True]
    widget.animation_timer.stop()
    widget.close()


def test_invalid_saved_theme_falls_back_to_light(window):
    theme_module.QSettings().setValue("appearance/theme", "invalid")
    assert saved_theme() == "light"

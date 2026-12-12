"""Shared cross-platform Qt and Matplotlib appearance for Leg Studio.

Qt 6 handles high-DPI scaling automatically.  This module deliberately does not
set legacy DPI attributes or pixel-sized fonts; QtAgg owns devicePixelRatio
updates when a canvas moves between displays.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import to_rgba
from PySide6.QtCore import QCoreApplication, QSettings, Qt
from PySide6.QtGui import QColor, QFontDatabase, QFontMetrics, QIcon, QPainter, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QSizePolicy,
    QTabWidget,
)


@dataclass(frozen=True)
class ThemeColors:
    WINDOW: str = "#24282e"
    PANEL: str = "#2d333b"
    BASE: str = "#1b1f24"
    ALTERNATE_BASE: str = "#252b33"
    TEXT: str = "#f2f5f7"
    MUTED: str = "#bac3cd"
    DISABLED: str = "#a6b0bc"
    BUTTON: str = "#373f49"
    BUTTON_DISABLED: str = "#2b3037"
    BUTTON_HOVER: str = "#46515e"
    BORDER: str = "#697586"
    GRID: str = "#64748b"
    HIGHLIGHT: str = "#2f6fde"
    HIGHLIGHT_DISABLED: str = "#455064"
    HIGHLIGHTED_TEXT: str = "#ffffff"
    TOOLTIP_BASE: str = "#11151a"
    INFO_BACKGROUND: str = "#17365d"
    INFO: str = "#7dd3fc"
    SUCCESS: str = "#4ade80"
    WARNING: str = "#fbbf24"
    ERROR: str = "#fb7185"
    BLUE: str = "#60a5fa"
    PURPLE: str = "#c4b5fd"
    TEAL: str = "#2dd4bf"
    AMBER: str = "#fbbf24"
    SKY: str = "#7dd3fc"
    LIGHT: str = "#e2e8f0"
    BADGE_HOLD: str = "#475569"
    BADGE_CCW: str = "#0f766e"
    BADGE_CW: str = "#92400e"
    SHADOW: str = "#11151a"
    MESH_EDGE: str = "#1e293b"
    DISTAL_RIGHT: str = "#fcd34d"


DARK_COLORS = ThemeColors()
LIGHT_COLORS = replace(
    DARK_COLORS,
    WINDOW="#efefef",
    PANEL="#f8fafc",
    BASE="#ffffff",
    ALTERNATE_BASE="#f3f4f6",
    TEXT="#17202a",
    MUTED="#4b5563",
    DISABLED="#5b6472",
    BUTTON="#efefef",
    BUTTON_DISABLED="#e5e7eb",
    BUTTON_HOVER="#e2e8f0",
    BORDER="#7b8794",
    GRID="#a4afbb",
    HIGHLIGHT_DISABLED="#64748b",
    TOOLTIP_BASE="#ffffff",
    INFO_BACKGROUND="#eff6ff",
    INFO="#1e3a8a",
    SUCCESS="#15803d",
    WARNING="#b45309",
    ERROR="#b91c1c",
    BLUE="#2563eb",
    PURPLE="#7c3aed",
    TEAL="#0f766e",
    AMBER="#d97706",
    SKY="#0284c7",
    LIGHT="#4a4a4a",
    SHADOW="#64748b",
    DISTAL_RIGHT="#a16207",
)
# Keep Matplotlib-only warning/line tokens distinct so live color remapping is
# unambiguous even though both remain high-contrast on the dark surface.
DARK_COLORS = replace(DARK_COLORS, WARNING="#f59e0b", GRID="#596779")
THEMES = {"light": LIGHT_COLORS, "dark": DARK_COLORS}


class _ColorTokens:
    """Resolve tokens at access time, including after a live theme switch."""

    def __getattr__(self, name: str) -> str:
        return getattr(THEMES[_active_theme_name], name)


_active_theme_name = "light"
COLORS = _ColorTokens()

GOAL_COLOR_TOKENS = {
    "minimize_size": "BLUE",
    "balanced": "PURPLE",
    "maximize_robustness": "TEAL",
}
PATH_COLOR_TOKENS = ("LIGHT", "TEAL", "PURPLE", "AMBER")
# Static material colors and theme-linked assembly colors share one registry.
ASSEMBLY_PART_COLORS = {
    "hip_back_plate": "#64748b",
    "hip_front_plate": "#94a3b8",
    "motor_a": "#334155",
    "motor_b": "BADGE_HOLD",
    "a_L": "BLUE",
    "a_R": "AMBER",
    "b_L": "SKY",
    "b_R": "DISTAL_RIGHT",
    "joint_pins": "#334155",
    "joint_bearings": "#a7f3d0",
    "joint_spacers": "#d1d5db",
    "joint_washers": "#d1d5db",
}

_THEME_PROPERTY = "legStudioThemeApplied"
_THEME_NAME_PROPERTY = "legStudioThemeName"
_SETTINGS_THEME_KEY = "appearance/theme"


def configure_application_metadata() -> None:
    """Set stable identities used by QSettings on both macOS and Windows."""
    QCoreApplication.setOrganizationName("FiveBarLegStudio")
    QCoreApplication.setApplicationName("FiveBarLegStudio")


def _validate_theme(theme: str) -> str:
    if theme not in THEMES:
        raise ValueError(f"Unknown theme: {theme!r}")
    return theme


def saved_theme() -> str:
    """Return the persisted choice, defaulting safely to the Windows-like Light."""
    configure_application_metadata()
    value = str(QSettings().value(_SETTINGS_THEME_KEY, "light")).lower()
    return value if value in THEMES else "light"


def save_theme(theme: str) -> None:
    """Persist only the user's UI choice; no engineering state is affected."""
    _validate_theme(theme)
    configure_application_metadata()
    settings = QSettings()
    settings.setValue(_SETTINGS_THEME_KEY, theme)
    settings.sync()


def current_theme() -> str:
    return _active_theme_name


def goal_color(goal: str) -> str:
    return getattr(COLORS, GOAL_COLOR_TOKENS[goal])


def path_color(index: int) -> str:
    return getattr(COLORS, PATH_COLOR_TOKENS[index % len(PATH_COLOR_TOKENS)])


def assembly_part_color(name: str) -> str:
    value = ASSEMBLY_PART_COLORS.get(name, "MUTED")
    return getattr(COLORS, value) if value.isupper() else value


def build_palette() -> QPalette:
    """Return the selected explicit palette regardless of OS appearance."""
    c = COLORS
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: c.WINDOW,
        QPalette.ColorRole.WindowText: c.TEXT,
        QPalette.ColorRole.Base: c.BASE,
        QPalette.ColorRole.AlternateBase: c.ALTERNATE_BASE,
        QPalette.ColorRole.Text: c.TEXT,
        QPalette.ColorRole.Button: c.BUTTON,
        QPalette.ColorRole.ButtonText: c.TEXT,
        QPalette.ColorRole.Highlight: c.HIGHLIGHT,
        QPalette.ColorRole.HighlightedText: c.HIGHLIGHTED_TEXT,
        QPalette.ColorRole.ToolTipBase: c.TOOLTIP_BASE,
        QPalette.ColorRole.ToolTipText: c.TEXT,
        QPalette.ColorRole.PlaceholderText: c.MUTED,
        QPalette.ColorRole.Link: c.INFO,
        QPalette.ColorRole.LinkVisited: c.PURPLE,
        QPalette.ColorRole.Light: c.BORDER,
        QPalette.ColorRole.Midlight: c.BUTTON_HOVER,
        QPalette.ColorRole.Mid: c.BORDER,
        QPalette.ColorRole.Dark: c.SHADOW,
        QPalette.ColorRole.Shadow: c.SHADOW,
        QPalette.ColorRole.BrightText: c.HIGHLIGHTED_TEXT,
    }
    for role, color in roles.items():
        palette.setColor(role, QColor(color))

    disabled_roles = {
        QPalette.ColorRole.WindowText: c.DISABLED,
        QPalette.ColorRole.Text: c.DISABLED,
        QPalette.ColorRole.ButtonText: c.DISABLED,
        QPalette.ColorRole.Button: c.BUTTON_DISABLED,
        QPalette.ColorRole.Highlight: c.HIGHLIGHT_DISABLED,
        QPalette.ColorRole.HighlightedText: c.HIGHLIGHTED_TEXT,
        QPalette.ColorRole.PlaceholderText: c.DISABLED,
    }
    for role, color in disabled_roles.items():
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(color))
    return palette


def build_stylesheet() -> str:
    """Build the sole application QSS from readable semantic color tokens."""
    c = COLORS
    icons = Path(__file__).with_name("icons")
    check_icon = (icons / "check.svg").as_posix()
    icon_suffix = "" if current_theme() == "dark" else "-light"
    down_icon = (icons / f"arrow-down{icon_suffix}.svg").as_posix()
    up_icon = (icons / f"arrow-up{icon_suffix}.svg").as_posix()
    app = QApplication.instance()
    font = app.font() if app is not None else QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    metrics = QFontMetrics(font)
    # QSS heights are content-box heights: Fusion adds padding and borders on
    # top. Derive the minimum from the actual system font instead of allowing
    # the native toolbox button's smaller, descender-clipping default.
    toolbox_min_height = metrics.height()
    group_title_margin = metrics.height() + 6
    comp_bg = "#1b2028" if current_theme() == "dark" else "#ffffff"
    comp_grid = "#2c3442" if current_theme() == "dark" else "#d0d7de"
    return f"""
        QMainWindow, QDialog {{ background-color: {c.WINDOW}; }}
        QWidget {{ color: {c.TEXT}; selection-background-color: {c.HIGHLIGHT}; }}
        QWidget:disabled {{ color: {c.DISABLED}; }}

        QGroupBox {{
            background-color: {c.PANEL};
            border: 1px solid {c.BORDER};
            border-radius: 6px;
            margin-top: {group_title_margin}px;
            padding-top: 6px;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            left: 8px;
            top: 0px;
            padding: 1px 4px;
            color: {c.TEXT};
            background-color: {c.PANEL};
            font-weight: 600;
        }}

        QPushButton, QComboBox, QLineEdit, QAbstractSpinBox {{
            background-color: {c.BUTTON};
            color: {c.TEXT};
            border: 1px solid {c.BORDER};
            border-radius: 4px;
            padding: 5px 9px;
        }}
        QLineEdit, QAbstractSpinBox {{ background-color: {c.BASE}; }}
        QPushButton:hover, QComboBox:hover {{ background-color: {c.BUTTON_HOVER}; }}
        QPushButton:pressed, QPushButton:checked {{
            background-color: {c.HIGHLIGHT};
            color: {c.HIGHLIGHTED_TEXT};
        }}
        QPushButton:focus, QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus {{
            border: 1px solid {c.INFO};
        }}
        QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled, QAbstractSpinBox:disabled {{
            color: {c.DISABLED};
            background-color: {c.BUTTON_DISABLED};
            border-color: {c.BORDER};
        }}
        QComboBox::drop-down {{ border: 0; width: 24px; }}
        QComboBox::down-arrow {{ image: url("{down_icon}"); width: 10px; height: 10px; }}
        QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
            width: 16px;
            border: 0;
            background: transparent;
        }}
        QAbstractSpinBox::up-arrow {{ image: url("{up_icon}"); width: 8px; height: 8px; }}
        QAbstractSpinBox::down-arrow {{ image: url("{down_icon}"); width: 8px; height: 8px; }}
        QCheckBox {{ spacing: 6px; }}
        QCheckBox::indicator, QListView::indicator {{
            width: 14px;
            height: 14px;
            background-color: {c.BASE};
            border: 1px solid {c.BORDER};
            border-radius: 3px;
        }}
        QCheckBox::indicator:checked, QListView::indicator:checked {{
            background-color: {c.HIGHLIGHT};
            border-color: {c.INFO};
            image: url("{check_icon}");
        }}
        QCheckBox::indicator:disabled, QListView::indicator:disabled {{
            background-color: {c.BUTTON_DISABLED};
            border-color: {c.BORDER};
        }}
        QCheckBox::indicator:checked:disabled, QListView::indicator:checked:disabled {{
            background-color: {c.HIGHLIGHT_DISABLED};
        }}
        QComboBox QAbstractItemView {{
            background-color: {c.BASE};
            color: {c.TEXT};
            border: 1px solid {c.BORDER};
            selection-background-color: {c.HIGHLIGHT};
            selection-color: {c.HIGHLIGHTED_TEXT};
        }}

        QTabWidget::pane {{
            background-color: {c.WINDOW};
            border: 1px solid {c.BORDER};
            top: -1px;
        }}
        QTabBar::tab {{
            background-color: {c.BUTTON};
            color: {c.TEXT};
            border: 1px solid {c.BORDER};
            border-bottom-color: {c.BORDER};
            border-top-left-radius: 4px;
            border-top-right-radius: 4px;
            padding: 7px 13px;
            margin-right: 3px;
            min-width: 56px;
        }}
        QTabBar::tab:hover {{ background-color: {c.BUTTON_HOVER}; }}
        QTabBar::tab:selected {{
            background-color: {c.HIGHLIGHT};
            color: {c.HIGHLIGHTED_TEXT};
            border-color: {c.INFO};
        }}
        QTabBar::tab:disabled {{ color: {c.DISABLED}; background-color: {c.BUTTON_DISABLED}; }}

        QToolBox::tab {{
            background-color: {c.BUTTON};
            color: {c.TEXT};
            border: 1px solid {c.BORDER};
            border-radius: 4px;
            padding: 7px;
            min-height: {toolbox_min_height}px;
        }}
        QToolBox::tab:hover {{ background-color: {c.BUTTON_HOVER}; }}
        QToolBox::tab:selected {{ background-color: {c.HIGHLIGHT}; color: {c.HIGHLIGHTED_TEXT}; }}

        QListWidget, QTableWidget, QTableView, QTreeWidget {{
            background-color: {c.BASE};
            alternate-background-color: {c.ALTERNATE_BASE};
            color: {c.TEXT};
            border: 1px solid {c.BORDER};
            gridline-color: {c.BORDER};
            selection-background-color: {c.HIGHLIGHT};
            selection-color: {c.HIGHLIGHTED_TEXT};
        }}
        QTableWidget#comparisonTable {{
            background-color: {comp_bg};
            alternate-background-color: {comp_bg};
            gridline-color: {comp_grid};
        }}
        QTableWidget#comparisonTable::item:alternate {{
            background-color: {comp_bg};
        }}
        QListWidget::item {{ padding: 4px; }}
        QHeaderView::section {{
            background-color: {c.PANEL};
            color: {c.TEXT};
            border: 0;
            border-right: 1px solid {c.BORDER};
            border-bottom: 1px solid {c.BORDER};
            padding: 5px;
            font-weight: 600;
        }}

        QToolBar {{ background-color: {c.PANEL}; border: 0; spacing: 3px; padding: 3px; }}
        QToolButton {{ background-color: transparent; border: 1px solid transparent; border-radius: 4px; padding: 4px; }}
        QToolButton:hover {{ background-color: {c.BUTTON_HOVER}; border-color: {c.BORDER}; }}
        QToolButton:pressed, QToolButton:checked {{
            background-color: {c.HIGHLIGHT};
            color: {c.HIGHLIGHTED_TEXT};
        }}
        QToolButton:disabled {{ color: {c.DISABLED}; background-color: transparent; }}

        QSlider::groove:horizontal {{ height: 5px; background: {c.BORDER}; border-radius: 2px; }}
        QSlider::sub-page:horizontal {{ background: {c.INFO}; border-radius: 2px; }}
        QSlider::handle:horizontal {{
            background: {c.TEXT};
            border: 1px solid {c.BORDER};
            width: 15px;
            margin: -6px 0;
            border-radius: 7px;
        }}
        QSlider::handle:horizontal:disabled {{ background: {c.DISABLED}; }}

        QScrollArea {{ background-color: {c.WINDOW}; border: 0; }}
        QScrollBar:vertical {{ background: {c.BASE}; width: 12px; margin: 0; }}
        QScrollBar:horizontal {{ background: {c.BASE}; height: 12px; margin: 0; }}
        QScrollBar::handle {{ background: {c.BORDER}; min-width: 24px; min-height: 24px; border-radius: 4px; }}
        QScrollBar::handle:hover {{ background: {c.MUTED}; }}
        QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
        QScrollBar::add-page, QScrollBar::sub-page {{ background: {c.BASE}; }}
        QSplitter::handle {{ background-color: {c.WINDOW}; }}
        QStatusBar {{ background-color: {c.PANEL}; color: {c.TEXT}; }}

        QMenu, QMenuBar {{ background-color: {c.PANEL}; color: {c.TEXT}; }}
        QMenu::item:selected, QMenuBar::item:selected {{
            background-color: {c.HIGHLIGHT};
            color: {c.HIGHLIGHTED_TEXT};
        }}
        QToolTip {{
            background-color: {c.TOOLTIP_BASE};
            color: {c.TEXT};
            border: 1px solid {c.BORDER};
            padding: 5px;
        }}

        QLabel[strong="true"] {{ font-weight: 600; }}
        QLabel[status="muted"] {{ color: {c.MUTED}; }}
        QLabel[status="info"] {{ color: {c.INFO}; }}
        QLabel[status="success"] {{ color: {c.SUCCESS}; font-weight: 700; }}
        QLabel[status="warning"] {{ color: {c.WARNING}; font-weight: 600; }}
        QLabel[status="error"] {{ color: {c.ERROR}; font-weight: 700; }}
        QLabel[banner="true"] {{
            background-color: {c.INFO_BACKGROUND};
            border: 1px solid {c.INFO};
            border-radius: 4px;
            padding: 7px;
        }}
        QLabel[badge="hold"], QLabel[badge="ccw"], QLabel[badge="cw"] {{
            color: {c.HIGHLIGHTED_TEXT};
            border-radius: 3px;
            padding: 2px 6px;
            font-weight: 700;
        }}
        QLabel[badge="hold"] {{ background-color: {c.BADGE_HOLD}; }}
        QLabel[badge="ccw"] {{ background-color: {c.BADGE_CCW}; }}
        QLabel[badge="cw"] {{ background-color: {c.BADGE_CW}; }}
    """


def apply_theme(app: QApplication, theme: str = "light") -> None:
    """Force Fusion and apply the selected palette, system font, and QSS."""
    global _active_theme_name
    _active_theme_name = _validate_theme(theme)
    # Drop any prior QSS proxy first; otherwise Qt can retain that proxy even
    # when setStyle("Fusion") is called during an explicit theme refresh.
    app.setStyleSheet("")
    app.setStyle("Fusion")
    system_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    if system_font.pointSizeF() <= 0.0:
        # Some headless font backends expose only a pixel size; use a portable
        # point-size fallback rather than propagating pixel-based typography.
        system_font.setPointSize(10)
    app.setFont(system_font)
    app.setPalette(build_palette())
    app.setStyleSheet(build_stylesheet())
    app.setProperty(_THEME_PROPERTY, True)
    app.setProperty(_THEME_NAME_PROPERTY, theme)


def ensure_theme() -> None:
    """Theme direct window construction with the persisted user preference."""
    app = QApplication.instance()
    if app is not None and not app.property(_THEME_PROPERTY):
        apply_theme(app, saved_theme())


def _set_semantic_property(widget, name: str, value: str | None) -> None:
    widget.setProperty(name, value)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def set_status(widget, status: str | None) -> None:
    """Set a semantic QSS property and repolish only the affected widget."""
    _set_semantic_property(widget, "status", status)


def set_badge(widget, badge: str) -> None:
    """Apply a shared direction-badge color without inline stylesheets."""
    _set_semantic_property(widget, "badge", badge)


def plot_font_size(role: str = "body") -> float:
    """Return Matplotlib point sizes relative to Qt's system font."""
    app = QApplication.instance()
    font = app.font() if app is not None else QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    base = font.pointSizeF() if font.pointSizeF() > 0.0 else 10.0
    offsets = {"small": -0.5, "tick": -1.0, "body": 0.0, "title": 1.0, "legend": 0.0}
    return max(7.0, base + offsets[role])


def style_legend(legend) -> None:
    """Theme a legend without overriding the font size selected by its plot."""
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_facecolor(COLORS.PANEL)
    frame.set_edgecolor(COLORS.BORDER)
    frame.set_alpha(0.95)
    for text in legend.get_texts():
        text.set_color(COLORS.TEXT)


def apply_figure_theme(figure) -> None:
    """Apply dark surfaces, readable text, grids, and UI-relative fonts."""
    c = COLORS
    figure.patch.set_facecolor(c.WINDOW)
    figure.patch.set_edgecolor(c.WINDOW)
    for text in figure.texts:
        text.set_color(c.TEXT)
    for axis in figure.axes:
        axis.set_facecolor(c.BASE)
        axis.title.set_color(c.TEXT)
        axis.title.set_fontsize(plot_font_size("title"))
        axis.xaxis.label.set_color(c.TEXT)
        axis.yaxis.label.set_color(c.TEXT)
        axis.xaxis.label.set_fontsize(plot_font_size("body"))
        axis.yaxis.label.set_fontsize(plot_font_size("body"))
        axis.tick_params(axis="both", colors=c.MUTED, labelsize=plot_font_size("tick"))
        for grid_axis in (axis.xaxis, axis.yaxis):
            for line in grid_axis.get_gridlines():
                line.set_color(c.GRID)
                line.set_alpha(0.35)
        for spine in axis.spines.values():
            spine.set_color(c.BORDER)
        if hasattr(axis, "zaxis"):
            axis.zaxis.label.set_color(c.TEXT)
            axis.zaxis.label.set_fontsize(plot_font_size("body"))
            axis.tick_params(axis="z", colors=c.MUTED, labelsize=plot_font_size("tick"))
            for pane_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
                pane_axis.pane.set_facecolor(c.PANEL)
                pane_axis.pane.set_edgecolor(c.BORDER)
                pane_axis.pane.set_alpha(0.96)
                for line in pane_axis.get_gridlines():
                    line.set_color(c.GRID)
                    line.set_alpha(0.35)
        style_legend(axis.get_legend())


def configure_canvas(canvas: FigureCanvasQTAgg) -> FigureCanvasQTAgg:
    """Make a canvas responsive; QtAgg retains native Retina DPR resize logic."""
    canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    canvas.setMinimumSize(0, 0)
    apply_figure_theme(canvas.figure)
    return canvas


def create_canvas(figure) -> FigureCanvasQTAgg:
    """Create and theme a responsive QtAgg canvas."""
    return configure_canvas(FigureCanvasQTAgg(figure))


def configure_tab_widget(tabs: QTabWidget) -> None:
    """Use identical tab behavior, scrolling, elision, and full-title tooltips."""
    tabs.setDocumentMode(True)
    bar = tabs.tabBar()
    bar.setUsesScrollButtons(True)
    # Never abbreviate labels when they fit; scroll buttons handle genuinely
    # narrow windows without turning long tab names into ambiguous fragments.
    bar.setElideMode(Qt.TextElideMode.ElideNone)
    bar.setExpanding(False)
    for index in range(tabs.count()):
        title = tabs.tabText(index)
        tabs.setTabToolTip(index, title.replace("&&", "&"))


def configure_combo_box(combo: QComboBox, minimum_characters: int = 14) -> None:
    """Size ordinary values fully; elide only long ones with a full tooltip."""
    def sync_text(text: str) -> None:
        combo.setToolTip(text)
        # Long motor/path names remain bounded; shorter goal/profile names get
        # enough room under both SF Pro and Segoe UI metrics.
        combo.setMinimumContentsLength(min(24, max(minimum_characters, len(text))))
        combo.updateGeometry()

    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    combo.currentTextChanged.connect(sync_text)
    sync_text(combo.currentText())


class StudioNavigationToolbar(NavigationToolbar2QT):
    """Keep navigation cursors without toggling the native wait cursor on redraw."""

    def _wait_cursor_for_draw_cm(self):
        # macOS cursor updates can re-enter AppKit during queued result draws.
        # Optimization status already reports activity; a canvas-wide spinning
        # cursor is cosmetic and is unsafe to change from this redraw callback.
        return nullcontext()


def theme_navigation_toolbar(toolbar) -> None:
    """Tint Matplotlib's monochrome toolbar icons without degrading their DPR."""
    ratio = toolbar.devicePixelRatioF()
    for action in toolbar.actions():
        icon = action.icon()
        if icon.isNull():
            continue
        pixmap = icon.pixmap(toolbar.iconSize(), ratio)
        if pixmap.isNull():
            continue
        painter = QPainter(pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(pixmap.rect(), QColor(COLORS.TEXT))
        painter.end()
        action.setIcon(QIcon(pixmap))


_FIGURE_TOKEN_NAMES = (
    "WINDOW", "PANEL", "BASE", "TEXT", "MUTED", "BORDER", "GRID",
    "SUCCESS", "WARNING", "ERROR", "BLUE", "PURPLE", "TEAL", "AMBER",
    "SKY", "LIGHT", "MESH_EDGE", "DISTAL_RIGHT",
)


def _figure_color_mapping(previous_theme: str) -> dict[str, str]:
    """Map only figure tokens; Qt-only/disabled/badge colors are not artists."""
    previous = THEMES[_validate_theme(previous_theme)]
    current = THEMES[_active_theme_name]
    return {
        getattr(previous, name): getattr(current, name)
        for name in _FIGURE_TOKEN_NAMES
        if getattr(previous, name) != getattr(current, name)
    }


def _map_color(value, mapping: dict[str, str]):
    """Recolor strings or RGB(A) arrays while preserving every alpha value."""
    if isinstance(value, str):
        return mapping.get(value.lower())
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim not in (1, 2) or array.shape[-1] not in (3, 4):
        return None
    rows = array.reshape(-1, array.shape[-1])
    if not rows.size:
        return None
    converted = []
    changed = False
    for row in rows:
        replacement = None
        for old, new in mapping.items():
            old_rgb = to_rgba(old)[:3]
            if np.allclose(row[:3], old_rgb, rtol=0.0, atol=1e-6):
                alpha = row[3] if len(row) == 4 else None
                new_rgba = to_rgba(new)
                replacement = (*new_rgba[:3], alpha) if alpha is not None else new_rgba[:3]
                changed = True
                break
        converted.append(row if replacement is None else replacement)
    if not changed:
        return None
    result = np.asarray(converted, dtype=float)
    return tuple(result[0]) if array.ndim == 1 else result


def _recolor_artist(artist, mapping: dict[str, str]) -> None:
    for getter, setter in (
        ("get_color", "set_color"),
        ("get_facecolor", "set_facecolor"),
        ("get_edgecolor", "set_edgecolor"),
        ("get_markerfacecolor", "set_markerfacecolor"),
        ("get_markeredgecolor", "set_markeredgecolor"),
    ):
        if not hasattr(artist, getter) or not hasattr(artist, setter):
            continue
        value = getattr(artist, getter)()
        mapped = _map_color(value, mapping)
        if mapped is not None:
            getattr(artist, setter)(mapped)
    if hasattr(artist, "get_bbox_patch"):
        patch = artist.get_bbox_patch()
        if patch is not None:
            _recolor_artist(patch, mapping)


def retheme_widget_tree(root, previous_theme: str) -> None:
    """Recolor existing canvases/toolbars after apply_theme, then redraw."""
    mapping = _figure_color_mapping(previous_theme)
    for canvas in root.findChildren(FigureCanvasQTAgg):
        figure = canvas.figure
        for artist in figure.texts:
            _recolor_artist(artist, mapping)
        for axis in figure.axes:
            for artist in (*axis.texts, *axis.lines, *axis.patches, *axis.collections):
                _recolor_artist(artist, mapping)
            legend = axis.get_legend()
            if legend is not None:
                handles = getattr(legend, "legend_handles", None)
                if handles is None:  # Compatibility with older Matplotlib 3.x.
                    handles = getattr(legend, "legendHandles", ())
                for artist in handles:
                    _recolor_artist(artist, mapping)
        apply_figure_theme(figure)
        canvas.draw_idle()
    for toolbar in root.findChildren(NavigationToolbar2QT):
        theme_navigation_toolbar(toolbar)


def file_dialog_options(*, directory: bool = False) -> QFileDialog.Option:
    """Use Qt dialogs so native OS light/dark panels cannot bypass the theme."""
    options = QFileDialog.Option.DontUseNativeDialog
    if directory:
        options |= QFileDialog.Option.ShowDirsOnly
    return options

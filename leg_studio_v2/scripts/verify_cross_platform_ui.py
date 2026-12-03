"""Capture every themed workspace and common transient UI for visual review.

Run from the repository root. The default is repeatable offscreen rendering;
pass --native on macOS or Windows to exercise the real display and Retina/DPI path.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

parser = argparse.ArgumentParser()
parser.add_argument("--native", action="store_true", help="Use the real desktop instead of Qt offscreen.")
parser.add_argument("--theme", choices=("light", "dark"), default="light")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
if not args.native:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox, QTabWidget, QToolTip

from leg_studio_v2.core.optimizer import optimize_three_goals
from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.theme import apply_theme


def settle(app: QApplication) -> None:
    app.processEvents()
    app.processEvents()


def grab(widget, destination: Path) -> None:
    image = widget.grab()
    if not image.save(str(destination)):
        raise RuntimeError(f"Could not save {destination}")


output = (args.output or Path(__file__).resolve().parents[1] / "verification" / f"ui-{args.theme}").resolve()
output.mkdir(parents=True, exist_ok=True)
app = QApplication.instance() or QApplication([])
apply_theme(app, args.theme)
window = LegStudioWindow()
window.paths.append(flat_walk())
window.box_width.setValue(300.0)
window.box_height.setValue(300.0)
window._refresh_path_list()
window.show_default_design.setChecked(True)
window.refresh_design()
window.resize(1600, 1000)
window.show()
settle(app)

slugs = ("design-motion", "margins", "violations", "measurements-multi-speed", "load-assembly-exports")
# Match the unoptimized baseline state before adding profiles/results.
for index, slug in enumerate(slugs):
    window.tabs.setCurrentIndex(index)
    settle(app)
    grab(window, output / f"{slug}.png")
    if index == 3:
        nested = window.measurements_panel.findChildren(QTabWidget)[0]
        nested.setCurrentIndex(1)
        settle(app)
        grab(window, output / "measurements-torque-speed-loop.png")
        nested.setCurrentIndex(0)
window.tabs.setCurrentIndex(4)
settle(app)
grab(window, output / "load-assembly-exports-disabled.png")

project = window.current_project()
window.results = optimize_three_goals(
    project.paths,
    project.eval_config,
    project.mechanism(),
    lock_a=True,
    lock_b=True,
    check_tolerance=False,
)
window.present_results()
settle(app)

for size_name, width, height in (("1600x1000", 1600, 1000), ("1280x800", 1280, 800)):
    window.resize(width, height)
    settle(app)
    if (window.width(), window.height()) != (width, height):
        raise AssertionError(f"Requested {width}x{height}, got {window.width()}x{window.height()}")
    for index, slug in enumerate(slugs):
        window.tabs.setCurrentIndex(index)
        settle(app)
        grab(window, output / f"{slug}-{size_name}.png")
        if index == 0:
            canvas = window.design_canvas
            canvas.draw()
            legend = canvas.ax.get_legend()
            renderer = canvas.get_renderer()
            if legend is not None:
                bounds = legend.get_window_extent(renderer)
                if bounds.x1 > canvas.figure.bbox.x1 + 1.0:
                    raise AssertionError(f"Design legend clips at {width}x{height}")
            tick_bounds = [
                label.get_window_extent(renderer)
                for label in canvas.ax.get_xticklabels()
                if label.get_visible() and label.get_text()
            ]
            tick_bounds.sort(key=lambda bounds: bounds.x0)
            if any(first.x1 > second.x0 + 1.0 for first, second in zip(tick_bounds, tick_bounds[1:])):
                raise AssertionError(f"Design x tick labels overlap at {width}x{height}")
        if index == 3:
            nested = window.measurements_panel.findChildren(QTabWidget)[0]
            nested.setCurrentIndex(1)
            settle(app)
            grab(window, output / f"measurements-torque-speed-loop-{size_name}.png")
            nested.setCurrentIndex(0)

window.resize(1440, 900)
window.tabs.setCurrentIndex(0)
for index in range(window.levels.count()):
    window.levels.setCurrentIndex(index)
    settle(app)
    grab(window.sidebar_scroll, output / f"sidebar-level-{index + 1}.png")

file_dialog = QFileDialog(window, "Themed file dialog")
file_dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
file_dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
file_dialog.setNameFilter("JSON (*.json)")
file_dialog.resize(720, 480)
file_dialog.show()
settle(app)
grab(file_dialog, output / "file-dialog.png")
file_dialog.close()

message = QMessageBox(QMessageBox.Icon.Information, "Themed message box", "Message and button text remain readable.", parent=window)
message.setInformativeText("Fusion and the explicit dark palette do not depend on the OS appearance.")
message.show()
settle(app)
grab(message, output / "message-box.png")
message.close()

tooltip_position = window.tabs.tabBar().mapToGlobal(QPoint(20, 20))
QToolTip.showText(tooltip_position, "Full tab titles are available as tooltips.", window.tabs.tabBar())
settle(app)
tooltips = [
    widget for widget in QApplication.topLevelWidgets()
    if isinstance(widget, QLabel) and widget.windowType() == Qt.WindowType.ToolTip and widget.isVisible()
]
if tooltips:
    grab(tooltips[0], output / "tooltip.png")
elif args.native:
    raise RuntimeError("The native tooltip did not become visible")
QToolTip.hideText()

if not args.native:
    window.theme_menu.popup(window.mapToGlobal(QPoint(40, 40)))
    settle(app)
    grab(window.theme_menu, output / "theme-menu.png")
    window.theme_menu.close()

print(f"Captured {len(list(output.glob('*.png')))} {args.theme}-theme images in {output}")
print(f"Qt style: {app.style().metaObject().className()} (Fusion selected before QSS)")
print(f"System font: {app.font().family()} {app.font().pointSizeF():g} pt")
print(f"Window DPR: {window.devicePixelRatioF():g}; design canvas DPR: {window.design_canvas.devicePixelRatioF():g}")
print(f"Tab overflow mode: scroll buttons; elide mode: {window.tabs.tabBar().elideMode()}")
window.animation_timer.stop()
window.export_panel.simulator.simulation_timer.stop()
window.close()

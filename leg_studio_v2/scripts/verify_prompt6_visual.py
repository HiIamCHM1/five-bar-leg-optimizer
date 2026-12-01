"""Render the restored V2 workspaces for a repeatable visual smoke check."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.optimizer import optimize_design
from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.ui.app import LegStudioWindow

output = Path(__file__).resolve().parents[1] / "verification"
output.mkdir(exist_ok=True)
app = QApplication.instance() or QApplication([])
window = LegStudioWindow()
window.paths.append(flat_walk())
window.box_width.setValue(300.0)
window.box_height.setValue(300.0)
window._refresh_path_list()
window.show_default_design.setChecked(True)
window.refresh_design()
window.resize(1600, 1000)
window.show()
app.processEvents()
window.grab().save(str(output / "prompt6_design.png"))

project = window.current_project()
result = optimize_design(
    project.paths,
    project.eval_config,
    project.mechanism(),
    goal="balanced",
    max_iterations=20,
    population_size=10,
    check_tolerance=False,
)
window.results = {result.goal: result}
window.present_results()
app.processEvents()
window.grab().save(str(output / "prompt6_optimized.png"))
window.margins_panel.canvas.figure.savefig(output / "prompt6_margins.png", dpi=140)
window.violations_panel.canvas.figure.savefig(output / "prompt6_violations.png", dpi=140)
print(f"balanced success={result.success} box_wall={result.verified_report.violations['box_wall']} reach={result.verified_report.violations['reach']}")
print(output)
window.animation_timer.stop()
window.close()

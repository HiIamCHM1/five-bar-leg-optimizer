from __future__ import annotations

import os

import pytest
from PySide6.QtWidgets import QApplication

from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.demo import DEMO_PRESETS


@pytest.fixture(scope="session")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    return QApplication.instance() or QApplication([])


def test_default_window_hides_demo_ui(qapp) -> None:
    win = LegStudioWindow()
    try:
        assert not win.demo_mode
        assert not hasattr(win, "demo_menu")
        assert not hasattr(win, "demo_toolbar")
    finally:
        win.animation_timer.stop()
        win.close()
        qapp.processEvents()


def test_demo_window_loads_all_presets_and_prerun_backups(qapp) -> None:
    win = LegStudioWindow(demo_mode=True)
    win.show()
    qapp.processEvents()
    try:
        assert win.demo_mode
        assert hasattr(win, "demo_menu")
        assert hasattr(win, "demo_toolbar")
        assert set(win.demo_preset_buttons) == {p.key for p in DEMO_PRESETS}
        assert not win.demo_prerun_button.isEnabled()

        # 1. Pilot 240mm box fail
        win.load_demo_preset("pilot_240mm")
        assert win.box_width.value() == 240.0
        assert win.box_height.value() == 240.0
        assert win.default_report is not None and not win.default_report.strictly_feasible
        assert "box_wall" in win.default_report.rejection_reasons
        assert not win.demo_prerun_button.isEnabled()

        # 2. Case 2 Flat Walk (waits for user click unless auto_prerun)
        win.load_demo_preset("case2_flat")
        assert win.box_width.value() == 300.0
        assert win.default_report is not None and win.default_report.strictly_feasible
        assert win.results == {}
        assert win.demo_prerun_button.isEnabled()
        win.load_current_demo_prerun()
        assert set(win.results) == {"minimize_size", "balanced", "maximize_robustness"}
        assert win.results["minimize_size"].success
        assert win.results["balanced"].success
        assert not win.results["maximize_robustness"].success

        # 3. Case 3A Transfer Fail (1.75x) -> both paths checked, fails reach on Stair Up 1.75x, recovers on prerun
        win.load_demo_preset("case3a_transfer")
        assert len(win.paths) == 2
        assert win.checked_path_indices() == (0, 1)
        assert win.walk_path_selector.currentIndex() == 1
        assert win.default_report is not None and not win.default_report.strictly_feasible
        assert "reach" in win.default_report.rejection_reasons
        assert win.results == {}
        win.load_current_demo_prerun()
        assert win.results["minimize_size"].success

        # 4. Case 3B Envelope Limit (2.25x) -> all 3 goals infeasible on prerun
        win.load_demo_preset("case3b_limit")
        assert len(win.paths) == 2
        assert win.checked_path_indices() == (0, 1)
        win.load_current_demo_prerun()
        assert not any(res.success for res in win.results.values())

        # 5. Manufacturability 3D & BOM (auto-hydrates Balanced onto Tab 4)
        win.load_demo_preset("fab_3d_bom")
        assert win.tabs.currentIndex() == 4
        assert win.goal_selector.currentText() == "balanced"
        assert win.structural_report is not None
        assert win.structural_report.thickness_mm == 1.5
        assert len(win.structural_report.bom.items) > 0

        # 6. Auto Pre-Run (2nd-PC mode) automatically hydrates Case 3A on click
        win.demo_auto_prerun_checkbox.setChecked(True)
        win.load_demo_preset("case3a_transfer")
        assert set(win.results) == {"minimize_size", "balanced", "maximize_robustness"}
        assert win.results["minimize_size"].success
    finally:
        win.animation_timer.stop()
        win.close()
        qapp.processEvents()

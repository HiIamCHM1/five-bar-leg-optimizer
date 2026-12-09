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
        assert all(btn.isCheckable() for btn in win.demo_preset_buttons.values())
        assert not any(btn.isChecked() for btn in win.demo_preset_buttons.values())
        assert not win.demo_prerun_button.isEnabled()

        # 1. Design Rescue (bad initial guess -> all 3 goals pass with distinct lengths)
        win.load_demo_preset("design_rescue")
        assert win.tabs.currentIndex() == 0
        assert win.demo_preset_buttons["design_rescue"].isChecked()
        assert win.default_report is not None and not win.default_report.strictly_feasible
        assert "reach" in win.default_report.rejection_reasons
        assert win.results == {}
        assert win.demo_prerun_button.isEnabled()
        win.load_current_demo_prerun()
        assert set(win.results) == {"minimize_size", "balanced", "maximize_robustness"}
        assert all(res.success for res in win.results.values())
        lengths = {round(res.params.total_length, 2) for res in win.results.values()}
        assert len(lengths) == 3

        # 2. Multi-Gait (3 paths checked, walk preview on Obstacle Step, prerun passes all 3 goals)
        win.load_demo_preset("multi_gait")
        assert not win.demo_preset_buttons["design_rescue"].isChecked()
        assert win.demo_preset_buttons["multi_gait"].isChecked()
        assert len(win.paths) == 3
        assert win.checked_path_indices() == (0, 1, 2)
        assert win.walk_path_selector.currentIndex() == 2
        assert win.default_report is not None and not win.default_report.strictly_feasible
        assert win.results == {}
        win.load_current_demo_prerun()
        assert all(res.success for res in win.results.values())

        # 2B. 3 Stair Heights (1.0x / 1.5x / 2.0x, preview starts on Stair High 2.0x)
        win.load_demo_preset("multi_stair_heights")
        assert not win.demo_preset_buttons["multi_gait"].isChecked()
        assert win.demo_preset_buttons["multi_stair_heights"].isChecked()
        assert len(win.paths) == 3
        assert win.checked_path_indices() == (0, 1, 2)
        assert win.walk_path_selector.currentIndex() == 2
        assert win.default_report is not None and not win.default_report.strictly_feasible
        assert win.results == {}
        win.load_current_demo_prerun()
        assert all(res.success for res in win.results.values())
        stair_lengths = {round(res.params.total_length, 2) for res in win.results.values()}
        assert len(stair_lengths) == 3

        # 3. Stock Crank & Motor (auto-hydrates onto Tab 3 with lock_a=85mm and AK60-6 motor)
        win.load_demo_preset("stock_crank_motor")
        assert win.tabs.currentIndex() == 3
        assert win.demo_preset_buttons["stock_crank_motor"].isChecked()
        assert win.lock_a.isChecked()
        assert win.a_spin.value() == pytest.approx(85.0)
        assert "AK60-6" in win.motor_combo.currentText()
        assert all(res.success for res in win.results.values())
        assert all(res.params.a == pytest.approx(85.0, abs=1e-6) for res in win.results.values())

        # 4. Envelope Limit (2 paths, prerun fails all 3 goals honestly)
        win.load_demo_preset("envelope_limit")
        assert win.tabs.currentIndex() == 0
        assert len(win.paths) == 2
        assert win.checked_path_indices() == (0, 1)
        win.load_current_demo_prerun()
        assert not any(res.success for res in win.results.values())

        # 5. Heavy-Load 3D, BOM & Exports (auto-hydrates Balanced onto Tab 4, range load 60-140 N)
        win.load_demo_preset("heavy_load_3d_bom")
        assert win.tabs.currentIndex() == 4
        assert win.demo_preset_buttons["heavy_load_3d_bom"].isChecked()
        assert win.goal_selector.currentText() == "balanced"
        assert win.load_mode.currentIndex() == 1
        assert win.structural_report is not None
        assert win.structural_report.thickness_mm >= 2.0
        assert len(win.structural_report.bom.items) > 0

        # 6. Auto Pre-Run (2nd-PC mode) automatically hydrates design_rescue and multi_gait on click
        win.demo_auto_prerun_checkbox.setChecked(True)
        win.load_demo_preset("design_rescue")
        assert all(res.success for res in win.results.values())
        win.load_demo_preset("multi_gait")
        assert all(res.success for res in win.results.values())
    finally:
        win.animation_timer.stop()
        win.close()
        qapp.processEvents()

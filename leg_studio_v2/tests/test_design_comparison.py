"""Unit and offscreen Qt regression tests for Tab 6 — Design Comparison."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from leg_studio_v2.comparison import (
    capture_current_design_for_comparison,
    load_design_for_comparison,
)
from leg_studio_v2.core.io_project import ProjectState, save_project
from leg_studio_v2.core.optimizer import optimize_three_goals
from leg_studio_v2.core.paths import get_preset
from leg_studio_v2.ui.app import LegStudioWindow


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture()
def window(qapp):
    win = LegStudioWindow()
    win.add_preset_path()
    yield win
    win.close()


def _prepare_feasible_window(
    window: LegStudioWindow,
    *,
    motor_name: str = "AK60-6 V3.0 KV80",
    load_n: float = 100.0,
    speed_text: str = "1.5x",
) -> None:
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window.load_mode.setCurrentIndex(0)
    window.load_single.setValue(load_n)
    window.speed_combo.setCurrentText(speed_text)
    idx = window.motor_combo.findText(motor_name)
    assert idx >= 0, f"Motor {motor_name!r} not found in motor_combo"
    window.motor_combo.setCurrentIndex(idx)
    window.material_combo.setCurrentText("PLA")
    window.auto_thickness.setChecked(True)
    project = window.current_project()
    window.results = optimize_three_goals(
        project.paths,
        project.eval_config,
        project.mechanism(),
        lock_a=True,
        lock_b=True,
    )
    window.present_results()


def test_json_export_roundtrip_comparison_snapshot(
    window: LegStudioWindow, tmp_path: Path
) -> None:
    """Export project JSON with motor, load, speed, structural sizing and reload via load_design_for_comparison."""
    _prepare_feasible_window(
        window,
        motor_name="AK60-6 V3.0 KV80",
        load_n=100.0,
        speed_text="1.5x",
    )
    export_path = window.export_project(tmp_path / "design_ak60.json")
    raw = json.loads(export_path.read_text(encoding="utf-8"))
    assert "comparison_snapshot" in raw

    snap = raw["comparison_snapshot"]
    assert snap["geometry"]["d_mm"] == pytest.approx(120.0)
    assert snap["geometry"]["a_mm"] == pytest.approx(70.0)
    assert snap["geometry"]["b_mm"] == pytest.approx(160.0)
    assert snap["geometry"]["L_mm"] == pytest.approx(460.0)
    assert len(snap["geometry"]["active_path_points"]) >= 3

    assert snap["kinematics"]["dense_feasible"] is True
    assert snap["kinematics"]["mu1_min"] is not None
    assert snap["kinematics"]["mu2_min"] is not None

    assert snap["motor"]["selected"] is True
    assert snap["motor"]["brand"] == "CubeMars"
    assert snap["motor"]["model"] == "AK60-6 V3.0 KV80"
    assert snap["motor"]["peak_torque_nm_limit"] == pytest.approx(9.0)

    perf = snap["motor_performance"]
    assert perf["speed_scale"] == pytest.approx(1.5)
    assert perf["applied_load_n"] == pytest.approx(100.0)
    assert perf["motor_a_peak_torque_nm"] is not None and perf["motor_a_peak_torque_nm"] > 0.0
    assert perf["motor_a_rms_torque_nm"] is not None and perf["motor_a_rms_torque_nm"] > 0.0
    assert perf["motor_a_peak_rpm"] is not None and perf["motor_a_peak_rpm"] > 0.0
    assert perf["motor_b_peak_torque_nm"] is not None and perf["motor_b_peak_torque_nm"] > 0.0
    assert perf["motor_b_rms_torque_nm"] is not None and perf["motor_b_rms_torque_nm"] > 0.0
    assert perf["motor_b_peak_rpm"] is not None and perf["motor_b_peak_rpm"] > 0.0
    assert perf["limit_status_text"] in (
        "PASS",
        "EXCEEDS TORQUE",
        "EXCEEDS RPM",
        "EXCEEDS TORQUE & RPM",
    )

    struct = snap["structural"]
    assert struct["material_name"] == "PLA"
    assert struct["thickness_mm"] is not None and struct["thickness_mm"] > 0.0
    assert struct["overall_safety_factor"] is not None and struct["overall_safety_factor"] > 0.0
    assert struct["governing_failure_mode"] is not None

    reloaded = load_design_for_comparison(export_path)
    assert reloaded.source == "design_ak60.json"
    assert reloaded.snapshot["motor"]["brand"] == "CubeMars"
    assert reloaded.snapshot["motor"]["model"] == "AK60-6 V3.0 KV80"
    assert reloaded.snapshot["motor_performance"]["applied_load_n"] == pytest.approx(100.0)
    assert reloaded.snapshot["structural"]["overall_safety_factor"] == pytest.approx(
        struct["overall_safety_factor"]
    )
    assert reloaded.trajectory is not None
    assert reloaded.trajectory.n_frames > 10


def test_legacy_json_compatibility_and_validation(tmp_path: Path) -> None:
    """Older V2 project JSONs without comparison_snapshot reconstruct cleanly; bad JSON raises ValueError."""
    legacy_project = ProjectState(paths=(get_preset("Flat Walk"),))
    legacy_path = save_project(legacy_project, tmp_path / "legacy_v2.json")
    raw = json.loads(legacy_path.read_text(encoding="utf-8"))
    assert "comparison_snapshot" not in raw

    loaded = load_design_for_comparison(legacy_path)
    assert loaded.source == "legacy_v2.json"
    assert loaded.snapshot["geometry"]["a_mm"] == pytest.approx(70.0)
    assert loaded.snapshot["geometry"]["b_mm"] == pytest.approx(160.0)
    assert loaded.snapshot["motor"]["selected"] is False
    assert loaded.snapshot["motor_performance"]["limit_status_text"] == "No Motor Selected"
    assert loaded.trajectory is not None

    # Malformed JSON
    bad_json = tmp_path / "malformed.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_design_for_comparison(bad_json)

    # Unrelated JSON
    unrelated = tmp_path / "unrelated.json"
    unrelated.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported JSON"):
        load_design_for_comparison(unrelated)


def test_max_four_selection_adaptive_split_layout_and_table(
    window: LegStudioWindow, qapp
) -> None:
    """Verify Tab 6 position, 1->2->3->4 adaptive 2D layout, max-4 cap, and comparison table cells."""
    tab_titles = [window.tabs.tabText(i).replace("&&", "&") for i in range(window.tabs.count())]
    bom_idx = tab_titles.index("Load Capacity, Assembly BOM & Exports")
    assert tab_titles[bom_idx + 1] == "Design Comparison"

    tab = window.comparison_tab
    window.tabs.setCurrentWidget(tab)
    qapp.processEvents()

    assert tab.canvas.layout_shape == (1, 1)
    assert tab.canvas.active_panel_count == 0

    _prepare_feasible_window(window, motor_name="AK60-6 V3.0 KV80", load_n=80.0, speed_text="1.0x")

    # Add 1st design -> 1x1
    d1 = tab.add_current_design()
    assert d1 is not None
    assert len(tab.checked_designs()) == 1
    assert tab.canvas.layout_shape == (1, 1)
    assert tab.canvas.active_panel_count == 1

    # Add 2nd design (different load/speed) -> 1x2
    window.load_single.setValue(120.0)
    window.speed_combo.setCurrentText("2.0x")
    d2 = tab.add_current_design()
    assert d2 is not None
    assert len(tab.checked_designs()) == 2
    assert tab.canvas.layout_shape == (1, 2)
    assert tab.canvas.active_panel_count == 2

    # Add 3rd design -> 2x2 with 3 active panels
    window.motor_combo.setCurrentText("AK70-10 KV100")
    d3 = tab.add_current_design()
    assert d3 is not None
    assert len(tab.checked_designs()) == 3
    assert tab.canvas.layout_shape == (2, 2)
    assert tab.canvas.active_panel_count == 3

    # Add 4th design -> 2x2 with 4 active panels
    window.load_single.setValue(60.0)
    d4 = tab.add_current_design()
    assert d4 is not None
    assert len(tab.checked_designs()) == 4
    assert tab.canvas.layout_shape == (2, 2)
    assert tab.canvas.active_panel_count == 4

    # Add 5th design -> added unchecked; attempting to check it is blocked at 4
    d5 = tab.add_current_design()
    assert d5 is not None
    assert tab.design_list.count() == 5
    assert tab.design_list.item(4).checkState() == Qt.CheckState.Unchecked
    tab.design_list.item(4).setCheckState(Qt.CheckState.Checked)
    qapp.processEvents()
    assert tab.design_list.item(4).checkState() == Qt.CheckState.Unchecked
    assert len(tab.checked_designs()) == 4
    assert "Maximum 4 designs" in tab.limit_hint_label.text()

    # Check comparison table columns & populated motor/torque/RPM cells
    table = tab.comparison_table
    assert table.columnCount() == 4
    row_labels = [table.verticalHeaderItem(r).text() for r in range(table.rowCount())]
    motor_row = row_labels.index("Motor Brand & Model")
    torque_a_row = row_labels.index("Motor A Peak / RMS Torque (N·m)")
    rpm_a_row = row_labels.index("Motor A Peak Speed (RPM)")
    assert "CubeMars" in table.item(motor_row, 0).text()
    assert "AK60-6 V3.0 KV80" in table.item(motor_row, 0).text()
    assert "AK70-10 KV100" in table.item(motor_row, 2).text()
    assert table.item(torque_a_row, 0).text() != "N/A"
    assert table.item(rpm_a_row, 0).text() != "N/A"


def test_synchronized_playback_and_csv_export(
    window: LegStudioWindow, qapp, tmp_path: Path
) -> None:
    """Step synchronized pose slider across 2 designs and verify CSV export."""
    _prepare_feasible_window(window, motor_name="AK60-6 V3.0 KV80", load_n=80.0, speed_text="1.0x")
    tab = window.comparison_tab
    tab.add_current_design()
    window.load_single.setValue(140.0)
    tab.add_current_design()
    assert len(tab.checked_designs()) == 2

    # Step slider across full cycle
    for pct in (0, 25, 50, 75, 100):
        tab.progress_slider.setValue(pct)
        qapp.processEvents()
        assert tab.progress_label.text() == f"{pct}%"

    # Toggle Play / Pause and Show Dimensions
    tab.play_button.setChecked(True)
    qapp.processEvents()
    tab._advance_playback()
    tab.play_button.setChecked(False)
    tab.show_dimensions_checkbox.setChecked(False)
    tab.show_dimensions_checkbox.setChecked(True)
    qapp.processEvents()

    # Export CSV and verify contents
    csv_path = tab.export_csv_to_path(tmp_path / "comparison.csv")
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][0:2] == ["Category", "Metric"]
    assert len(rows[0]) == 4  # Category, Metric, Design 1, Design 2
    metrics = [r[1] for r in rows[1:]]
    assert "Motor Brand & Model" in metrics
    assert "Motor A Peak / RMS Torque (N·m)" in metrics
    assert "Overall Safety Factor" in metrics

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

from leg_studio_v2.comparison import load_design_for_comparison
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


def test_sidebar_auto_collapse_and_manual_toggle(window: LegStudioWindow, qapp) -> None:
    """Switching to Design Comparison hides the main left sidebar; switching back restores it; manual toggle works."""
    tab = window.comparison_tab
    assert window.sidebar_scroll.isHidden() is False

    # Switch to Design Comparison -> main sidebar auto-collapses
    window.tabs.setCurrentWidget(tab)
    qapp.processEvents()
    assert window.sidebar_scroll.isHidden() is True
    assert tab.sidebar_toggle_button.isChecked() is False
    assert tab.sidebar_toggle_button.text() == "Show Sidebar"

    # Click manual toggle -> reveals sidebar
    tab.sidebar_toggle_button.click()
    qapp.processEvents()
    assert window.sidebar_scroll.isHidden() is False
    assert tab.sidebar_toggle_button.isChecked() is True
    assert tab.sidebar_toggle_button.text() == "Hide Sidebar"

    # Click manual toggle again -> hides sidebar
    tab.sidebar_toggle_button.click()
    qapp.processEvents()
    assert window.sidebar_scroll.isHidden() is True
    assert tab.sidebar_toggle_button.isChecked() is False
    assert tab.sidebar_toggle_button.text() == "Show Sidebar"

    # Switch back to Design & Motion -> restores main sidebar
    window.tabs.setCurrentIndex(0)
    qapp.processEvents()
    assert window.sidebar_scroll.isHidden() is False


def test_motor_capability_headroom_diff_highlighting_and_csv(
    window: LegStudioWindow, qapp, tmp_path: Path
) -> None:
    """Compare identical geometry/path/load with two motors (640 RPM vs 30 RPM) and verify headroom, diff highlighting, non-selectable sections, and CSV export."""
    tab = window.comparison_tab
    window.tabs.setCurrentWidget(tab)
    qapp.processEvents()

    # Design 1: CubeMars AK60-6 V3.0 KV80 (640 RPM, 9.0 Nm peak, 3.0 Nm cont, 380 g)
    _prepare_feasible_window(
        window,
        motor_name="AK60-6 V3.0 KV80",
        load_n=80.0,
        speed_text="1.5x",
    )
    d_fast = tab.add_current_design()
    assert d_fast is not None

    # Design 2: Identical geometry/path/load/speed, but goBILDA 30 RPM motor (30 RPM, 24.517 Nm stall, 528 g)
    slow_motor = "5203 Yellow Jacket 188:1 (30 RPM)"
    idx = window.motor_combo.findText(slow_motor)
    assert idx >= 0, f"Motor {slow_motor!r} not found in motor_combo"
    window.motor_combo.setCurrentIndex(idx)
    qapp.processEvents()
    d_slow = tab.add_current_design()
    assert d_slow is not None

    # 1. Verify enriched JSON motor metadata and headroom math
    m_fast = d_fast.snapshot["motor"]
    p_fast = d_fast.snapshot["motor_performance"]
    assert m_fast["brand"] == "CubeMars"
    assert m_fast["model"] == "AK60-6 V3.0 KV80"
    assert m_fast["motor_type"] == "Integrated Geared Actuator"
    assert m_fast["kv"] == pytest.approx(80.0)
    assert m_fast["rated_peak_torque_nm"] == pytest.approx(9.0)
    assert m_fast["rated_continuous_torque_nm"] == pytest.approx(3.0)
    assert m_fast["max_rpm"] == pytest.approx(640.0)
    assert m_fast["mass_g"] == pytest.approx(380.0)
    assert m_fast["voltage_v"] == pytest.approx(48.0)
    assert m_fast["gear_ratio"] == "6:1"
    assert m_fast["dimensions_mm"] != "N/A"

    m_slow = d_slow.snapshot["motor"]
    p_slow = d_slow.snapshot["motor_performance"]
    assert m_slow["brand"] == "goBILDA"
    assert m_slow["max_rpm"] == pytest.approx(30.0)
    assert m_slow["rated_peak_torque_nm"] == pytest.approx(24.517)
    assert m_slow["mass_g"] == pytest.approx(528.0)
    assert m_slow["gear_ratio"] == "188:1"
    assert m_slow["kv"] is None  # never substitute 0 for unavailable catalog field

    req_peak_tau = max(p_fast["motor_a_peak_torque_nm"], p_fast["motor_b_peak_torque_nm"])
    req_peak_rpm = max(p_fast["motor_a_peak_rpm"], p_fast["motor_b_peak_rpm"])
    assert req_peak_rpm > 30.0  # exceeds 30 RPM motor

    assert p_fast["peak_torque_utilization_pct"] == pytest.approx(100.0 * req_peak_tau / 9.0)
    assert p_fast["torque_headroom_x"] == pytest.approx(9.0 / req_peak_tau)
    assert p_fast["peak_speed_utilization_pct"] == pytest.approx(100.0 * req_peak_rpm / 640.0)
    assert p_fast["speed_headroom_rpm"] == pytest.approx(640.0 - req_peak_rpm)
    assert p_fast["limit_status_text"] == "PASS"

    assert p_slow["peak_torque_utilization_pct"] == pytest.approx(100.0 * req_peak_tau / 24.517)
    assert p_slow["torque_headroom_x"] == pytest.approx(24.517 / req_peak_tau)
    assert p_slow["peak_speed_utilization_pct"] == pytest.approx(100.0 * req_peak_rpm / 30.0)
    assert p_slow["peak_speed_utilization_pct"] > 100.0
    assert p_slow["speed_headroom_rpm"] == pytest.approx(30.0 - req_peak_rpm)
    assert p_slow["speed_headroom_rpm"] < 0.0
    assert p_slow["limit_status_text"] == "EXCEEDS RPM"

    # Graceful catalog backfill for an older V2 snapshot that only saved motor model
    partial_path = tmp_path / "partial_motor.json"
    partial_snap = json.loads(json.dumps(d_fast.snapshot))
    partial_snap["motor"] = {"selected": True, "model": "AK60-6 V3.0 KV80"}
    partial_snap["motor_performance"].pop("peak_speed_utilization_pct", None)
    partial_snap["motor_performance"].pop("speed_headroom_rpm", None)
    partial_path.write_text(json.dumps({"comparison_snapshot": partial_snap}), encoding="utf-8")
    backfilled = load_design_for_comparison(partial_path)
    assert backfilled.snapshot["motor"]["brand"] == "CubeMars"
    assert backfilled.snapshot["motor"]["max_rpm"] == pytest.approx(640.0)
    assert backfilled.snapshot["motor"]["mass_g"] == pytest.approx(380.0)
    assert backfilled.snapshot["motor_performance"]["speed_headroom_rpm"] == pytest.approx(
        p_fast["speed_headroom_rpm"]
    )

    # 2. Verify strict 2-tone opaque diff highlighting, no zebra stripes, pass/fail semantics, and non-selectable section rows
    table = tab.comparison_table
    assert table.alternatingRowColors() is False
    assert tab.highlight_diff_checkbox.isChecked() is True
    assert tab.show_diff_only_checkbox.isChecked() is False

    row_map = {table.verticalHeaderItem(r).text(): r for r in range(table.rowCount())}
    assert "▸ Motor Capability & Headroom" in row_map
    assert "▸ Motor Operating Point" in row_map

    # Helper to resolve active theme expected foregrounds & solid opaque backgrounds
    from leg_studio_v2.ui.theme import COLORS, current_theme

    dark = current_theme() == "dark"
    expected_neutral_fg = "#e6edf3" if dark else COLORS.TEXT
    expected_pass_fg = "#34d399" if dark else COLORS.SUCCESS
    expected_fail_fg = "#f87171" if dark else COLORS.ERROR
    expected_identical_hex = "#1b2028" if dark else "#ffffff"
    expected_diff_hex = "#243247" if dark else "#e8f0fe"
    expected_section_hex = "#14181f" if dark else "#f1f5f9"

    # Every section divider row must be non-selectable across all columns and use the solid opaque section background
    section_rows = [r for r in range(table.rowCount()) if table.verticalHeaderItem(r).text().startswith("▸ ")]
    assert len(section_rows) == 5
    for s_row in section_rows:
        v_hdr = table.verticalHeaderItem(s_row)
        assert v_hdr.background().color().alpha() == 255
        assert v_hdr.background().color().name().lower() == expected_section_hex
        for col in range(table.columnCount()):
            cell = table.item(s_row, col)
            assert cell is not None
            assert not (cell.flags() & Qt.ItemFlag.ItemIsSelectable)
            assert cell.background().color().alpha() == 255
            assert cell.background().color().name().lower() == expected_section_hex

    # Across ALL data rows: strict 2-tone opaque backgrounds (at most 2 distinct colors total: identical vs differing)
    all_identical_bgs: set[str] = set()
    all_diff_bgs: set[str] = set()
    for r in range(table.rowCount()):
        v_hdr = table.verticalHeaderItem(r)
        meta = v_hdr.data(Qt.ItemDataRole.UserRole)
        if meta["kind"] != "metric":
            continue
        row_items = [v_hdr] + [table.item(r, col) for col in range(table.columnCount())]
        for item in row_items:
            bg_color = item.background().color()
            assert item.background().style() == Qt.BrushStyle.SolidPattern
            assert bg_color.alpha() == 255
            if meta["differs"]:
                all_diff_bgs.add(bg_color.name().lower())
            else:
                all_identical_bgs.add(bg_color.name().lower())
    assert all_identical_bgs == {expected_identical_hex}
    assert all_diff_bgs == {expected_diff_hex}
    assert len(all_identical_bgs | all_diff_bgs) <= 2

    # Consecutive identical rows (e.g., Speed Scale & Applied Load; Material & Link Thickness) share exact same opaque background
    for m1, m2 in (
        ("Speed Scale & Cycle Period (s)", "Applied Load (N)"),
        ("Material", "Link Thickness (mm)"),
    ):
        r1, r2 = row_map[m1], row_map[m2]
        assert table.verticalHeaderItem(r1).background().color().name().lower() == expected_identical_hex
        assert table.verticalHeaderItem(r2).background().color().name().lower() == expected_identical_hex
        for col in range(table.columnCount()):
            assert table.item(r1, col).background().color().name().lower() == expected_identical_hex
            assert table.item(r2, col).background().color().name().lower() == expected_identical_hex

    # Identical rows are NOT flagged as differing, use flat opaque neutral background, and have no diamond icon
    for identical_metric in ("Total Moving Length L (mm)", "Min μ1", "Applied Load (N)", "Material"):
        r = row_map[identical_metric]
        v_hdr = table.verticalHeaderItem(r)
        meta = v_hdr.data(Qt.ItemDataRole.UserRole)
        assert meta["differs"] is False
        assert v_hdr.icon().isNull()
        assert v_hdr.background().color().alpha() == 255
        assert v_hdr.background().color().name().lower() == expected_identical_hex
        for col in range(table.columnCount()):
            cell = table.item(r, col)
            assert cell.background().color().alpha() == 255
            assert cell.background().color().name().lower() == expected_identical_hex
            assert cell.data(Qt.ItemDataRole.UserRole)["tag"] == "identical"

    # Dense Verdict is identical (both FEASIBLE): flat opaque identical background, green bold text
    dense_row = row_map["Dense Verdict"]
    for col in range(table.columnCount()):
        cell = table.item(dense_row, col)
        assert cell.text() == "FEASIBLE"
        assert cell.background().color().alpha() == 255
        assert cell.background().color().name().lower() == expected_identical_hex
        assert cell.foreground().color().name().lower() == expected_pass_fg.lower()
        assert cell.font().bold() is True
        assert cell.data(Qt.ItemDataRole.UserRole)["tag"] == "pass"

    # Motor-capability rows ARE flagged as differing and EVERY cell (header + value cols) in each differing row
    # shares the exact same uniform opaque slate-blue background (no mixed fills or alpha blending).
    diff_metrics = (
        "Motor Brand & Model",
        "Motor Rated Peak / Cont. Torque (N·m)",
        "Motor Max Rated Speed (RPM)",
        "Peak Speed Utilization (%)",
        "Speed Headroom (RPM)",
        "Peak Torque Utilization (%)",
        "Torque Headroom (×)",
        "Motor Limit Verdict",
    )
    for diff_metric in diff_metrics:
        r = row_map[diff_metric]
        v_hdr = table.verticalHeaderItem(r)
        meta = v_hdr.data(Qt.ItemDataRole.UserRole)
        assert meta["differs"] is True
        assert not v_hdr.icon().isNull()
        bgs = [v_hdr.background().color()] + [table.item(r, col).background().color() for col in range(table.columnCount())]
        assert all(c.alpha() == 255 for c in bgs)
        hexes = {c.name().lower() for c in bgs}
        assert hexes == {expected_diff_hex}, f"Row {diff_metric!r} has unexpected cell backgrounds: {hexes}"

    # Hard-failure numeric rows: failing cell has bold red text; passing cell stays neutral (not green/amber)
    spd_util_row = row_map["Peak Speed Utilization (%)"]
    assert table.item(spd_util_row, 0).data(Qt.ItemDataRole.UserRole)["tag"] == "diff"
    assert table.item(spd_util_row, 0).foreground().color().name().lower() == expected_neutral_fg.lower()
    assert table.item(spd_util_row, 0).font().bold() is False
    assert table.item(spd_util_row, 1).data(Qt.ItemDataRole.UserRole)["tag"] == "over_limit"
    assert table.item(spd_util_row, 1).foreground().color().name().lower() == expected_fail_fg.lower()
    assert table.item(spd_util_row, 1).font().bold() is True

    spd_head_row = row_map["Speed Headroom (RPM)"]
    assert table.item(spd_head_row, 0).data(Qt.ItemDataRole.UserRole)["tag"] == "diff"
    assert table.item(spd_head_row, 0).foreground().color().name().lower() == expected_neutral_fg.lower()
    assert table.item(spd_head_row, 1).data(Qt.ItemDataRole.UserRole)["tag"] == "over_limit"
    assert table.item(spd_head_row, 1).foreground().color().name().lower() == expected_fail_fg.lower()
    assert table.item(spd_head_row, 1).font().bold() is True
    assert table.item(spd_head_row, 1).text().startswith("-")

    # Verdict row: PASS is bold green, EXCEEDS RPM is bold red, both on the same uniform row background
    verdict_row = row_map["Motor Limit Verdict"]
    assert table.item(verdict_row, 0).text() == "PASS"
    assert table.item(verdict_row, 0).data(Qt.ItemDataRole.UserRole)["tag"] == "pass"
    assert table.item(verdict_row, 0).foreground().color().name().lower() == expected_pass_fg.lower()
    assert table.item(verdict_row, 0).font().bold() is True
    assert table.item(verdict_row, 1).text() == "EXCEEDS RPM"
    assert table.item(verdict_row, 1).data(Qt.ItemDataRole.UserRole)["tag"] == "over_limit"
    assert table.item(verdict_row, 1).foreground().color().name().lower() == expected_fail_fg.lower()
    assert table.item(verdict_row, 1).font().bold() is True

    # Passing differing numeric rows (torque utilization & headroom): neutral foreground text (no amber/yellow or green)
    for passing_diff_metric in ("Peak Torque Utilization (%)", "Torque Headroom (×)"):
        r = row_map[passing_diff_metric]
        for col in range(table.columnCount()):
            cell = table.item(r, col)
            assert cell.data(Qt.ItemDataRole.UserRole)["tag"] == "diff"
            assert cell.foreground().color().name().lower() == expected_neutral_fg.lower()
            assert cell.font().bold() is False

    # Unchecking Highlight Differences sets all data rows to the single flat identical background
    # and removes diamond icons, while keeping semantic green/red verdict & hard-failure text intact.
    tab.highlight_diff_checkbox.setChecked(False)
    qapp.processEvents()
    for diff_metric in diff_metrics:
        r = row_map[diff_metric]
        v_hdr = table.verticalHeaderItem(r)
        assert v_hdr.icon().isNull()
        assert v_hdr.background().color().alpha() == 255
        assert v_hdr.background().color().name().lower() == expected_identical_hex
        for col in range(table.columnCount()):
            bg = table.item(r, col).background().color()
            assert bg.alpha() == 255
            assert bg.name().lower() == expected_identical_hex
    assert table.item(verdict_row, 0).foreground().color().name().lower() == expected_pass_fg.lower()
    assert table.item(verdict_row, 1).foreground().color().name().lower() == expected_fail_fg.lower()
    assert table.item(spd_util_row, 1).foreground().color().name().lower() == expected_fail_fg.lower()
    tab.highlight_diff_checkbox.setChecked(True)
    qapp.processEvents()

    # 3. Verify Show Differences Only hides identical rows & empty sections
    tab.show_diff_only_checkbox.setChecked(True)
    qapp.processEvents()
    filtered_labels = [table.verticalHeaderItem(r).text() for r in range(table.rowCount())]
    assert "Total Moving Length L (mm)" not in filtered_labels
    assert "Min μ1" not in filtered_labels
    assert "▸ Kinematic Feasibility" not in filtered_labels
    assert "▸ Motor Capability & Headroom" in filtered_labels
    assert "Peak Speed Utilization (%)" in filtered_labels
    assert "Speed Headroom (RPM)" in filtered_labels
    assert "Motor Limit Verdict" in filtered_labels

    # 4. Verify CSV export includes all new motor capability & headroom rows
    csv_path = tab.export_csv_to_path(tmp_path / "motor_comparison.csv")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.reader(handle))
    csv_metrics = [r[1] for r in csv_rows[1:]]
    for expected in (
        "Motor Brand & Model",
        "Motor Type / kV / Gear Ratio",
        "Motor Rated Peak / Cont. Torque (N·m)",
        "Motor Max Rated Speed (RPM)",
        "Motor Mass — Single / Pair (g)",
        "Motor Physical Size (mm)",
        "Peak Torque Utilization (%)",
        "Torque Headroom (×)",
        "Peak Speed Utilization (%)",
        "Speed Headroom (RPM)",
        "Motor Limit Verdict",
    ):
        assert expected in csv_metrics


def test_dark_theme_strict_two_tone_opaque_table_rows(window: LegStudioWindow, qapp) -> None:
    """Verify dark-theme Design Comparison table has no zebra stripes and strictly 2 opaque data-row colors."""
    from leg_studio_v2.ui.theme import apply_theme, current_theme

    prev_theme = current_theme()
    try:
        apply_theme(qapp, "dark")
        tab = window.comparison_tab
        tab.retheme()
        qapp.processEvents()

        # Design 1 vs Design 2: different load & speed (so Motor A/B Torque & Speed all differ),
        # identical Material & Link Thickness / Geometry.
        _prepare_feasible_window(window, motor_name="AK60-6 V3.0 KV80", load_n=80.0, speed_text="1.0x")
        assert tab.add_current_design() is not None
        window.load_single.setValue(140.0)
        window.speed_combo.setCurrentText("2.0x")
        qapp.processEvents()
        assert tab.add_current_design() is not None

        table = tab.comparison_table
        assert table.objectName() == "comparisonTable"
        assert table.alternatingRowColors() is False
        assert "QTableWidget#comparisonTable" in qapp.styleSheet()
        assert "alternate-background-color: #1b2028;" in qapp.styleSheet()

        row_map = {table.verticalHeaderItem(r).text(): r for r in range(table.rowCount())}

        # Consecutive differing operating-point rows share exact opaque #243247
        for metric in (
            "Motor A Peak / RMS Torque (N·m)",
            "Motor A Peak Speed (RPM)",
            "Motor B Peak / RMS Torque (N·m)",
            "Motor B Peak Speed (RPM)",
        ):
            r = row_map[metric]
            items = [table.verticalHeaderItem(r)] + [table.item(r, c) for c in range(table.columnCount())]
            for item in items:
                assert item.background().color().alpha() == 255
                assert item.background().color().name().lower() == "#243247"

        # Collect all data-row background hex colors across the entire table
        data_bgs: set[str] = set()
        for r in range(table.rowCount()):
            v_hdr = table.verticalHeaderItem(r)
            meta = v_hdr.data(Qt.ItemDataRole.UserRole)
            if meta["kind"] != "metric":
                continue
            for item in [v_hdr] + [table.item(r, c) for c in range(table.columnCount())]:
                c = item.background().color()
                assert c.alpha() == 255
                data_bgs.add(c.name().lower())

        assert data_bgs == {"#1b2028", "#243247"}
        assert len(data_bgs) <= 2
    finally:
        apply_theme(qapp, prev_theme)
        window.comparison_tab.retheme()
        qapp.processEvents()

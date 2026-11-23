"""Offscreen GUI gates for workspace tab 2 (the Motor Catalog)."""

from __future__ import annotations

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QGroupBox, QLabel, QPushButton  # noqa: E402

from five_bar.app import MainWindow  # noqa: E402
from five_bar.catalog import PRIORITY_KEYS  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture(scope="session")
def qt_app():
    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    return application


@pytest.fixture()
def window(qt_app):
    instance = MainWindow()
    yield instance
    instance.close()
    qt_app.processEvents()


def test_catalog_workspace_mounts_and_loads_real_csv(window) -> None:
    tabs = window.workspace_tabs
    assert tabs.count() == 3
    assert tabs.tabText(2) == "Motor Catalog"
    assert tabs.widget(2) is window.motor_catalog_tab
    tab = window.motor_catalog_tab
    assert len(tab.entries) >= 60
    assert tab.catalog_table.rowCount() == len(tab.entries)
    assert tab.catalog_table.columnCount() == 18
    assert tab.include_provisional_check.isChecked()
    assert "Active context" in tab.context_label.text()


def test_cell_edit_updates_entry_and_blank_becomes_none(window) -> None:
    tab = window.motor_catalog_tab
    original = tab.entries[0].peak_torque_nm
    item = tab.catalog_table.item(0, 9)
    assert item is not None
    item.setText("9.25")
    assert tab.entries[0].peak_torque_nm == pytest.approx(9.25)
    assert tab.entries[0].stall_torque_nm is None
    item = tab.catalog_table.item(0, 9)
    item.setText("")
    assert tab.entries[0].peak_torque_nm is None
    assert tab.entries[0].continuous_torque_nm == pytest.approx(1.3)
    assert original != tab.entries[0].peak_torque_nm


def test_background_evaluation_cards_verdicts_and_send_to_lab(window) -> None:
    tab = window.motor_catalog_tab
    tab.evaluate_button.click()
    assert tab.wait_for_evaluation()
    assert tab.report is not None
    assert len(tab.report.rows) == len(tab.entries)
    assert tuple(tab.report.recommendations) == PRIORITY_KEYS
    assert tab.catalog_table.item(0, 0).text() != "not evaluated"

    for key in PRIORITY_KEYS:
        card = tab.recommendation_cards[key]
        assert isinstance(card, QGroupBox)
        recommendation = tab.report.recommendations[key]
        badge = card.findChild(QLabel, f"{key}Badge").text()
        if recommendation.entry is None:
            assert badge == "No qualifying motor"
        elif recommendation.is_provisional:
            assert badge == "PROVISIONAL (not_verified)"
        else:
            assert recommendation.verdict == "pass"
            assert badge == "VERIFIED"

    recommendation = tab.report.recommendations["smallest"]
    assert recommendation.entry is not None
    expected = recommendation.entry
    card_button = tab.recommendation_cards["smallest"].findChild(QPushButton, "smallestSend")
    card_button.click()
    assert window.workspace_tabs.currentIndex() == 1
    assert expected.motor_id in window.leg_lab.loaded_motor_name_label.text()
    spec = window.leg_lab.current_actuator_specs().left
    assert spec.peak_torque_nm == expected.peak_torque_nm
    assert spec.continuous_torque_nm == expected.continuous_torque_nm
    if expected.no_load_speed_rpm is None:
        assert spec.no_load_speed_rad_s is None
        assert window.leg_lab.no_load_spin.text() == "not specified"
    else:
        assert spec.no_load_speed_rad_s == pytest.approx(expected.no_load_speed_rpm * 2.0 * math.pi / 60.0)
    assert window.leg_lab._actuator_report is not None
    if expected.spec_completeness == "incomplete specs":
        assert window.leg_lab._actuator_report.verdict != "pass"

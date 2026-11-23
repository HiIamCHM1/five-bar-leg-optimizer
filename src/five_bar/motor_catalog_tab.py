"""Workspace tab for editing and evaluating the motor catalog.

This module is a Qt adapter only. The active leg context is injected by the
application, and motor transfer is emitted as a signal; there is deliberately
no import from :mod:`five_bar.app`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .catalog import (
    PRIORITY_KEYS,
    CatalogEvaluationReport,
    MotorCatalogEntry,
    evaluate_motor_catalog,
    load_motor_catalog_csv,
    save_motor_catalog_csv,
)
from .extended import ExtendedLinkParams

__all__ = ["CatalogEvalWorker", "MotorCatalogTab"]

_PRIORITY_TITLES = {
    "smallest": "Smallest",
    "fastest_cycle": "Fastest Cycle",
    "highest_load": "Highest Stance Load",
    "balanced": "Balanced",
    "lowest_price": "Lowest Price",
}
_TABLE_COLUMNS = (
    "Verdict",
    "Specs",
    "Worst Util %",
    "Manufacturer",
    "Model",
    "Type",
    "V",
    "Gear Ratio",
    "Stall [Nm]",
    "Peak [Nm]",
    "Cont [Nm]",
    "No-Load [rpm]",
    "Max [rpm]",
    "W x H x D [mm]",
    "Mass [g]",
    "Price",
    "Currency",
    "Notes",
)
_EDITABLE_FIELDS: dict[int, str] = {
    3: "manufacturer",
    4: "model",
    5: "actuator_type",
    6: "rated_voltage_v",
    7: "gear_ratio",
    8: "stall_torque_nm",
    9: "peak_torque_nm",
    10: "continuous_torque_nm",
    11: "no_load_speed_rpm",
    12: "max_speed_rpm",
    14: "mass_g",
    15: "price",
    16: "currency",
    17: "notes",
}
_NUMERIC_FIELDS = {
    "rated_voltage_v",
    "stall_torque_nm",
    "peak_torque_nm",
    "continuous_torque_nm",
    "no_load_speed_rpm",
    "max_speed_rpm",
    "mass_g",
    "price",
}
_ACTUATOR_TYPES = (
    "All",
    "integrated_geared_actuator",
    "smart_servo",
    "motor_gearbox_assembly",
)


def _label(text: str = "", *, bold: bool = False) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    if bold:
        font = label.font()
        font.setBold(True)
        label.setFont(font)
    return label


def _number(value: float | None) -> str:
    return "" if value is None else format(float(value), ".12g")


def _badge(verdict: str) -> str:
    return {
        "pass": "VERIFIED",
        "not_verified": "PROVISIONAL (not_verified)",
        "fail": "fail",
    }.get(verdict, "No qualifying motor")


class CatalogEvalWorker(QObject):
    """Evaluate an immutable catalog snapshot away from all Qt widgets."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, entries, context: Mapping[str, Any], include_provisional: bool) -> None:
        super().__init__()
        self._entries = tuple(entries)
        self._context = dict(context)
        self._include_provisional = bool(include_provisional)

    @Slot()
    def run(self) -> None:
        try:
            report = evaluate_motor_catalog(
                self._entries,
                self._context["design"],
                self._context["eval_config"],
                self._context["gait_config"],
                self._context["load_case"],
                mount=self._context.get("mount"),
                include_provisional=self._include_provisional,
                currency_filter=self._context.get("currency_filter", "USD"),
            )
        except Exception as exc:  # noqa: BLE001 - surface worker failures in the tab
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(report)


class MotorCatalogTab(QWidget):
    """Editable motor table, five recommendations, and Leg Lab transfer."""

    send_motor_to_lab = Signal(object)
    evaluation_finished = Signal(object)

    def __init__(
        self,
        get_active_context,
        catalog_path: str | Path = "data/motor_catalog.csv",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.get_active_context = get_active_context
        self.catalog_path = Path(catalog_path)
        self.entries: list[MotorCatalogEntry] = []
        self.report: CatalogEvaluationReport | None = None
        self._thread: QThread | None = None
        self._worker: CatalogEvalWorker | None = None
        self._refreshing = False
        self.recommendation_cards: dict[str, QGroupBox] = {}
        self._card_recommendations = {}
        self._build_ui()
        if self.catalog_path.is_file():
            try:
                self.load_catalog_csv(self.catalog_path)
            except (OSError, ValueError) as exc:
                self.status_label.setText(f"Startup catalog could not be loaded: {exc}")
        else:
            self._refresh_table()
            self._reset_cards()
        self.refresh_context_summary()

    @property
    def catalog_entries(self) -> list[MotorCatalogEntry]:
        """The lossless underlying list, including columns not shown in the table."""
        return self.entries

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)

        self.context_label = _label("Active context: unavailable", bold=True)
        outer.addWidget(self.context_label)

        controls = QGridLayout()
        self.evaluate_button = QPushButton("Evaluate Catalog")
        self.evaluate_button.clicked.connect(self.run_evaluation)
        self.load_button = QPushButton("Load CSV...")
        self.load_button.clicked.connect(lambda: self.load_csv())
        self.save_button = QPushButton("Save CSV")
        self.save_button.clicked.connect(lambda: self.save_csv())
        self.add_button = QPushButton("Add Row")
        self.add_button.clicked.connect(self.add_row)
        self.delete_button = QPushButton("Delete Selected")
        self.delete_button.clicked.connect(self.delete_selected)
        self.include_provisional_check = QCheckBox("Include incomplete-spec motors (Provisional)")
        self.include_provisional_check.setChecked(True)
        self.include_provisional_check.toggled.connect(self._on_filter_option_changed)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search manufacturer, model, id, part number, notes...")
        self.search_edit.textChanged.connect(self._refresh_table)
        self.type_filter_combo = QComboBox()
        self.type_filter_combo.addItems(_ACTUATOR_TYPES)
        self.type_filter_combo.currentIndexChanged.connect(self._refresh_table)
        controls.addWidget(self.evaluate_button, 0, 0)
        controls.addWidget(self.load_button, 0, 1)
        controls.addWidget(self.save_button, 0, 2)
        controls.addWidget(self.add_button, 0, 3)
        controls.addWidget(self.delete_button, 0, 4)
        controls.addWidget(self.include_provisional_check, 1, 0, 1, 3)
        controls.addWidget(self.search_edit, 1, 3, 1, 2)
        controls.addWidget(self.type_filter_combo, 2, 3, 1, 2)
        outer.addLayout(controls)

        cards_host = QWidget()
        cards = QHBoxLayout(cards_host)
        cards.setContentsMargins(0, 0, 0, 0)
        for key in PRIORITY_KEYS:
            card = QGroupBox(_PRIORITY_TITLES[key])
            card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
            layout = QVBoxLayout(card)
            model = _label("No qualifying motor", bold=True)
            model.setObjectName(f"{key}Model")
            metric = _label("—")
            metric.setObjectName(f"{key}Metric")
            badge = _label("No qualifying motor")
            badge.setObjectName(f"{key}Badge")
            detail = _label("Evaluate the catalog to populate this recommendation.")
            detail.setObjectName(f"{key}Detail")
            send = QPushButton("Send to Leg Lab")
            send.setObjectName(f"{key}Send")
            send.setEnabled(False)
            send.clicked.connect(lambda _checked=False, priority=key: self.send_recommendation(priority))
            for widget in (model, metric, badge, detail, send):
                layout.addWidget(widget)
            card.setProperty("modelLabel", model)
            card.setProperty("metricLabel", metric)
            card.setProperty("badgeLabel", badge)
            card.setProperty("detailLabel", detail)
            card.setProperty("sendButton", send)
            self.recommendation_cards[key] = card
            cards.addWidget(card, 1)
        cards_scroll = QScrollArea()
        cards_scroll.setWidgetResizable(True)
        cards_scroll.setWidget(cards_host)
        cards_scroll.setMaximumHeight(250)
        cards_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        outer.addWidget(cards_scroll)

        self.catalog_table = QTableWidget(0, len(_TABLE_COLUMNS))
        self.catalog_table.setHorizontalHeaderLabels(list(_TABLE_COLUMNS))
        self.catalog_table.verticalHeader().setVisible(False)
        self.catalog_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.catalog_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.catalog_table.setAlternatingRowColors(True)
        self.catalog_table.setWordWrap(False)
        self.catalog_table.cellChanged.connect(self._on_cell_changed)
        header = self.catalog_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(17, QHeaderView.ResizeMode.Stretch)
        self.catalog_table.setMinimumHeight(360)
        outer.addWidget(self.catalog_table, 1)

        bottom = QHBoxLayout()
        self.send_selected_button = QPushButton("Send Selected Motor to Leg Lab")
        self.send_selected_button.clicked.connect(self.send_selected_motor)
        bottom.addWidget(self.send_selected_button)
        self.status_label = _label("Ready.")
        bottom.addWidget(self.status_label, 1)
        outer.addLayout(bottom)

    def _active_context(self) -> dict[str, Any]:
        raw = self.get_active_context()
        if not isinstance(raw, Mapping):
            raise TypeError("get_active_context must return a mapping")
        context = dict(raw)
        design = context["design"]
        if hasattr(design, "params"):
            context["design"] = design.params
            context.setdefault("mount", getattr(design, "mount", None))
        if not isinstance(context["design"], ExtendedLinkParams):
            raise TypeError("active design must be ExtendedLinkParams or CandidateDesign")
        return context

    def refresh_context_summary(self) -> None:
        try:
            context = self._active_context()
            design = context["design"]
            gait = context["gait_config"]
            load = context["load_case"]
            name = context.get("design_name", "Active leg")
            text = (
                f"Active context: {name} | d={design.d:.1f}, a_L={design.a_l:.1f}, "
                f"b_L={design.b_l:.1f}, a_R={design.a_r:.1f}, b_R={design.b_r:.1f} mm | "
                f"gait T={gait.cycle_period_s:.2f} s, stride={gait.stance_travel_mm:.1f} mm | "
                f"stance F_x={load.stance_grf_n[0]:.1f} N, F_y={load.stance_grf_n[1]:.1f} N"
            )
        except Exception as exc:  # noqa: BLE001 - a context problem stays visible, not fatal
            text = f"Active context unavailable: {exc}"
        self.context_label.setText(text)

    def load_csv(self, path: str | Path | None = None) -> list[MotorCatalogEntry]:
        selected = path
        if selected is None:
            name, _ = QFileDialog.getOpenFileName(
                self, "Load motor catalog", str(self.catalog_path.parent), "CSV files (*.csv)"
            )
            if not name:
                return []
            selected = name
        return self.load_catalog_csv(selected)

    def load_catalog_csv(self, path: str | Path) -> list[MotorCatalogEntry]:
        entries = load_motor_catalog_csv(path)
        self.stop_evaluation()
        self.catalog_path = Path(path)
        self.entries = list(entries)
        self.report = None
        self._reset_cards()
        self._refresh_table()
        self.status_label.setText(f"Loaded {len(entries)} motors from {self.catalog_path}.")
        return entries

    def save_csv(self, path: str | Path | None = None) -> Path | None:
        selected = path
        if selected is None:
            name, _ = QFileDialog.getSaveFileName(
                self, "Save motor catalog", str(self.catalog_path), "CSV files (*.csv)"
            )
            if not name:
                return None
            selected = name
        destination = Path(selected)
        try:
            save_motor_catalog_csv(destination, self.entries)
        except OSError as exc:
            self.status_label.setText(f"Catalog could not be saved: {exc}")
            return None
        self.catalog_path = destination
        self.status_label.setText(f"Saved {len(self.entries)} motors to {destination}.")
        return destination

    def add_row(self) -> MotorCatalogEntry:
        index = len(self.entries) + 1
        motor_id = f"new_motor_{index}"
        existing = {entry.motor_id for entry in self.entries}
        while motor_id in existing:
            index += 1
            motor_id = f"new_motor_{index}"
        entry = MotorCatalogEntry(motor_id=motor_id)
        self.entries.append(entry)
        self.report = None
        self._reset_cards()
        self._refresh_table()
        self.status_label.setText("Added a blank motor row; unspecified numeric fields remain blank.")
        return entry

    def delete_selected(self) -> list[MotorCatalogEntry]:
        indexes = self._selected_entry_indexes()
        removed = [self.entries[index] for index in indexes]
        for index in sorted(indexes, reverse=True):
            del self.entries[index]
        if removed:
            self.report = None
            self._reset_cards()
            self._refresh_table()
            self.status_label.setText(f"Deleted {len(removed)} catalog row(s).")
        return removed

    def _selected_entry_indexes(self) -> list[int]:
        indexes = {
            int(item.data(Qt.ItemDataRole.UserRole))
            for item in self.catalog_table.selectedItems()
            if item is not None and item.data(Qt.ItemDataRole.UserRole) is not None
        }
        if not indexes:
            row = self.catalog_table.currentRow()
            item = self.catalog_table.item(row, 3) if row >= 0 else None
            if item is not None and item.data(Qt.ItemDataRole.UserRole) is not None:
                indexes.add(int(item.data(Qt.ItemDataRole.UserRole)))
        return sorted(indexes)

    def selected_entry(self) -> MotorCatalogEntry | None:
        indexes = self._selected_entry_indexes()
        return self.entries[indexes[0]] if indexes else None

    def send_selected_motor(self) -> MotorCatalogEntry | None:
        entry = self.selected_entry()
        if entry is not None:
            self.send_motor_to_lab.emit(entry)
        else:
            self.status_label.setText("Select a motor before sending it to the Leg Lab.")
        return entry

    def send_recommendation(self, priority: str) -> MotorCatalogEntry | None:
        recommendation = self._card_recommendations.get(priority)
        entry = recommendation.entry if recommendation is not None else None
        if entry is not None:
            self.send_motor_to_lab.emit(entry)
        return entry

    def _on_filter_option_changed(self, _checked: bool) -> None:
        if self.report is not None:
            self.status_label.setText("Provisional policy changed; evaluate again to refresh recommendations.")

    def run_evaluation(self) -> None:
        if self._thread is not None:
            return
        try:
            context = self._active_context()
        except (KeyError, TypeError, ValueError) as exc:
            self.status_label.setText(f"Cannot evaluate: {exc}")
            return
        self.refresh_context_summary()
        worker = CatalogEvalWorker(tuple(self.entries), context, self.include_provisional_check.isChecked())
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_evaluation_finished)
        worker.failed.connect(self._on_evaluation_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        self._worker = worker
        self.evaluate_button.setEnabled(False)
        self.status_label.setText(f"Evaluating {len(self.entries)} motors in the background ...")
        thread.start()

    def _on_evaluation_finished(self, report: CatalogEvaluationReport) -> None:
        self.report = report
        self._update_cards(report)
        self._refresh_table()
        counts = {verdict: sum(row.verdict == verdict for row in report.rows) for verdict in ("pass", "not_verified", "fail")}
        self.status_label.setText(
            f"Evaluated {len(report.rows)} motors: {counts['pass']} pass, "
            f"{counts['not_verified']} PROVISIONAL (not_verified), {counts['fail']} fail."
        )
        self.evaluation_finished.emit(report)

    def _on_evaluation_failed(self, message: str) -> None:
        self.status_label.setText(f"Catalog evaluation failed: {message}")

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self.evaluate_button.setEnabled(True)

    def wait_for_evaluation(self, timeout_ms: int = 120000) -> bool:
        deadline = time.monotonic() + timeout_ms / 1000.0
        application = QApplication.instance()
        while self._thread is not None and time.monotonic() < deadline:
            if application is not None:
                application.processEvents()
            time.sleep(0.005)
        if application is not None:
            application.processEvents()
        return self._thread is None

    def stop_evaluation(self, timeout_ms: int = 10000) -> None:
        thread = self._thread
        if thread is None:
            return
        thread.quit()
        if not thread.wait(timeout_ms):
            thread.setParent(None)
        self._thread = None
        self._worker = None
        self.evaluate_button.setEnabled(True)

    def closeEvent(self, event) -> None:
        self.stop_evaluation()
        super().closeEvent(event)

    def _reset_cards(self) -> None:
        self._card_recommendations = {}
        for key, card in self.recommendation_cards.items():
            card.findChild(QLabel, f"{key}Model").setText("No qualifying motor")
            card.findChild(QLabel, f"{key}Metric").setText("—")
            card.findChild(QLabel, f"{key}Badge").setText("No qualifying motor")
            card.findChild(QLabel, f"{key}Detail").setText("Evaluate the catalog to populate this recommendation.")
            card.findChild(QPushButton, f"{key}Send").setEnabled(False)

    def _update_cards(self, report: CatalogEvaluationReport) -> None:
        self._card_recommendations = dict(report.recommendations)
        for key, recommendation in report.recommendations.items():
            card = self.recommendation_cards[key]
            entry = recommendation.entry
            card.findChild(QLabel, f"{key}Model").setText(
                "No qualifying motor" if entry is None else f"{entry.manufacturer}\n{entry.model}"
            )
            card.findChild(QLabel, f"{key}Metric").setText(recommendation.headline_metric)
            badge = card.findChild(QLabel, f"{key}Badge")
            badge.setText(_badge(recommendation.verdict) if entry is not None else "No qualifying motor")
            if recommendation.is_provisional:
                badge.setStyleSheet("color: #a16207; font-weight: bold;")
            elif entry is not None and recommendation.verdict == "pass":
                badge.setStyleSheet("color: #15803d; font-weight: bold;")
            else:
                badge.setStyleSheet("")
            card.findChild(QLabel, f"{key}Detail").setText(recommendation.detail)
            card.findChild(QPushButton, f"{key}Send").setEnabled(entry is not None)

    def _visible_entry_indexes(self) -> list[int]:
        needle = self.search_edit.text().strip().casefold()
        actuator_type = self.type_filter_combo.currentText()
        indexes = []
        for index, entry in enumerate(self.entries):
            if actuator_type != "All" and entry.actuator_type != actuator_type:
                continue
            haystack = " ".join(
                (entry.motor_id, entry.manufacturer, entry.model, entry.part_number, entry.notes)
            ).casefold()
            if needle and needle not in haystack:
                continue
            indexes.append(index)
        return indexes

    def _row_for_entry(self, entry: MotorCatalogEntry):
        if self.report is None:
            return None
        return next((row for row in self.report.rows if row.entry == entry), None)

    def _refresh_table(self, *_args) -> None:
        if not hasattr(self, "catalog_table"):
            return
        self._refreshing = True
        table = self.catalog_table
        table.setRowCount(0)
        indexes = self._visible_entry_indexes()
        table.setRowCount(len(indexes))
        for table_row, entry_index in enumerate(indexes):
            entry = self.entries[entry_index]
            result = self._row_for_entry(entry)
            verdict = "not evaluated" if result is None else _badge(result.verdict)
            utilization = (
                ""
                if result is None or result.worst_utilization is None
                else f"{100.0 * result.worst_utilization:.2f}"
            )
            dimensions = " x ".join(
                _number(value) for value in (entry.width_mm, entry.height_mm, entry.depth_mm)
            )
            values = (
                verdict,
                entry.spec_completeness,
                utilization,
                entry.manufacturer,
                entry.model,
                entry.actuator_type,
                _number(entry.rated_voltage_v),
                entry.gear_ratio,
                _number(entry.stall_torque_nm),
                _number(entry.peak_torque_nm),
                _number(entry.continuous_torque_nm),
                _number(entry.no_load_speed_rpm),
                _number(entry.max_speed_rpm),
                dimensions,
                _number(entry.mass_g),
                _number(entry.price),
                entry.currency,
                entry.notes,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, entry_index)
                if column in (0, 1, 2):
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if column == 0:
                    if result is not None and result.verdict == "pass":
                        item.setForeground(Qt.GlobalColor.darkGreen)
                    elif result is not None and result.verdict == "not_verified":
                        item.setForeground(Qt.GlobalColor.darkYellow)
                    elif result is not None and result.verdict == "fail":
                        item.setForeground(Qt.GlobalColor.red)
                if result is not None and result.failure_summary:
                    item.setToolTip(result.failure_summary)
                table.setItem(table_row, column, item)
        self._refreshing = False

    @staticmethod
    def _edited_float(text: str) -> float | None:
        stripped = text.strip()
        if not stripped:
            return None
        value = float(stripped)
        if not math.isfinite(value):
            raise ValueError("numeric catalog fields must be finite")
        return value

    def _on_cell_changed(self, row: int, column: int) -> None:
        if self._refreshing or (column not in _EDITABLE_FIELDS and column != 13):
            return
        item = self.catalog_table.item(row, column)
        if item is None:
            return
        entry_index = int(item.data(Qt.ItemDataRole.UserRole))
        entry = self.entries[entry_index]
        try:
            if column == 13:
                text = item.text().strip()
                if not text:
                    dimensions = (None, None, None)
                else:
                    parts = [part.strip() for part in text.lower().replace("×", "x").split("x")]
                    if len(parts) != 3:
                        raise ValueError("dimensions must be W x H x D")
                    dimensions = tuple(self._edited_float(part) for part in parts)
                edited = replace(
                    entry, width_mm=dimensions[0], height_mm=dimensions[1], depth_mm=dimensions[2]
                )
            else:
                field = _EDITABLE_FIELDS[column]
                value = self._edited_float(item.text()) if field in _NUMERIC_FIELDS else item.text()
                edited = replace(entry, **{field: value})
        except ValueError as exc:
            self.status_label.setText(f"Cell edit refused: {exc}")
        else:
            self.entries[entry_index] = edited
            self.report = None
            self._reset_cards()
            self.status_label.setText("Catalog edited; save to persist and evaluate to refresh verdicts.")
        self._refresh_table()

    def show_evaluation_error(self, message: str) -> None:
        """Optional application hook for a non-modal error presentation."""
        QMessageBox.warning(self, "Motor Catalog", message)

"""Load editable data files from the V2 package."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from leg_studio_v2.core.io_project import MotorSelection

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_material_library(path: str | Path | None = None) -> dict[str, Any]:
    with Path(path or DATA_DIR / "materials.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_hardware_library(path: str | Path | None = None) -> dict[str, Any]:
    with Path(path or DATA_DIR / "hardware_library.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_motor_catalog(path: str | Path | None = None) -> list[MotorSelection]:
    target = Path(path or DATA_DIR / "motor_catalog.csv")
    motors: list[MotorSelection] = []
    with target.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            motors.append(
                MotorSelection(
                    name=row["model"],
                    motor_id=row["motor_id"],
                    kv=_optional_float(row.get("kv")),
                    diameter_mm=_optional_float(row.get("diameter_mm")),
                    size_mm=row.get("size_mm") or "N/A",
                    peak_torque_nm=_optional_float(row.get("peak_torque_nm")),
                    continuous_torque_nm=_optional_float(row.get("continuous_torque_nm")),
                    max_speed_rpm=_optional_float(row.get("max_speed_rpm") or row.get("no_load_speed_rpm")),
                )
            )
    return motors


def custom_motor(
    name: str,
    kv: float | None,
    size_mm: str,
    *,
    diameter_mm: float | None = None,
    peak_torque_nm: float | None = None,
    continuous_torque_nm: float | None = None,
    max_speed_rpm: float | None = None,
) -> MotorSelection:
    return MotorSelection(
        name,
        "user_defined",
        kv,
        diameter_mm,
        size_mm,
        peak_torque_nm,
        continuous_torque_nm,
        max_speed_rpm,
        True,
    )


def _optional_float(value: str | None) -> float | None:
    return float(value) if value not in (None, "", "N/A") else None

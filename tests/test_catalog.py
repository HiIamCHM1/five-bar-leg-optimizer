"""Qt-free gates for the editable motor catalog and five recommendations."""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from pathlib import Path

import pytest

from five_bar.catalog import (
    CATALOG_COLUMNS,
    PRIORITY_KEYS,
    MotorCatalogEntry,
    catalog_motor_radius_mm,
    entry_to_actuator_spec,
    evaluate_motor_catalog,
    load_motor_catalog_csv,
    save_motor_catalog_csv,
)
from five_bar.extended import ExtendedLinkParams
from five_bar.leg_types import ActuatorEvalConfig, AssumedLoadCase, GaitConfig

DATA = Path("data/motor_catalog.csv")
DESIGN = ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
EVAL_CONFIG = ActuatorEvalConfig()
GAIT = GaitConfig(
    ride_height_mm=120.0,
    stance_travel_mm=20.0,
    swing_clearance_mm=10.0,
    cycle_period_s=2.0,
    duty_factor=0.6,
    stride_center_x_mm=50.0,
    n_samples=20,
)
LOAD = AssumedLoadCase("catalog_test", (4.0, 30.0), is_static=True)


def _entry(motor_id: str, **changes) -> MotorCatalogEntry:
    base = MotorCatalogEntry(
        motor_id=motor_id,
        manufacturer="Test Motors",
        model=motor_id,
        actuator_type="integrated_geared_actuator",
        width_mm=20.0,
        height_mm=20.0,
        depth_mm=20.0,
        mass_g=100.0,
        stall_torque_nm=1000.0,
        peak_torque_nm=900.0,
        continuous_torque_nm=800.0,
        no_load_speed_rpm=1000.0,
        max_speed_rpm=900.0,
        price=100.0,
        currency="USD",
    )
    return replace(base, **changes)


def test_real_catalog_schema_roundtrip_and_blank_contract(tmp_path) -> None:
    entries = load_motor_catalog_csv(DATA)
    assert len(entries) >= 60
    assert len(CATALOG_COLUMNS) == 29
    first = entries[0]
    assert first.stall_torque_nm is None
    assert first.stall_torque_nm != 0.0
    assert first.max_speed_rpm is None
    assert first.spec_completeness == "incomplete specs"
    assert first.missing_evaluator_fields == ("stall_torque_nm", "max_speed_rpm")

    target = tmp_path / "roundtrip.csv"
    save_motor_catalog_csv(target, entries)
    with target.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        assert tuple(next(reader)) == CATALOG_COLUMNS
    loaded = load_motor_catalog_csv(target)
    assert loaded == entries
    save_motor_catalog_csv(target, loaded)
    assert "None" not in target.read_text(encoding="utf-8")


def test_entry_conversion_is_independent_and_exact() -> None:
    entry = _entry(
        "distinct_ratings",
        stall_torque_nm=11.0,
        peak_torque_nm=22.0,
        continuous_torque_nm=3.0,
        no_load_speed_rpm=60.0,
        max_speed_rpm=30.0,
    )
    spec = entry_to_actuator_spec(entry)
    assert spec.stall_torque_nm == 11.0
    assert spec.peak_torque_nm == 22.0
    assert spec.continuous_torque_nm == 3.0
    assert spec.no_load_speed_rad_s == pytest.approx(2.0 * math.pi)
    assert spec.max_operating_speed_rad_s == pytest.approx(math.pi)
    assert spec.stall_torque_nm != spec.peak_torque_nm
    assert spec.no_load_speed_rad_s != spec.max_operating_speed_rad_s

    blank = replace(entry, stall_torque_nm=None, max_speed_rpm=None)
    blank_spec = entry_to_actuator_spec(blank)
    assert blank_spec.stall_torque_nm is None
    assert blank_spec.max_operating_speed_rad_s is None
    assert blank_spec.peak_torque_nm == 22.0
    assert blank_spec.continuous_torque_nm == 3.0


def test_volume_requires_all_positive_dimensions() -> None:
    entry = _entry("volume", width_mm=2.0, height_mm=3.0, depth_mm=4.0)
    assert entry.volume_mm3 == 24.0
    assert replace(entry, width_mm=None).volume_mm3 is None
    assert replace(entry, width_mm=0.0).volume_mm3 is None


def test_catalog_motor_radius_square_rectangular_and_fallback() -> None:
    square = MotorCatalogEntry(width_mm=78.5, height_mm=78.5)
    assert catalog_motor_radius_mm(square) == (39.25, "catalog Ø78.5 mm")

    rectangular = MotorCatalogEntry(width_mm=28.5, height_mm=46.5)
    assert catalog_motor_radius_mm(rectangular) == (
        23.25,
        "catalog 28.5×46.5 mm (half-max)",
    )

    missing = MotorCatalogEntry(width_mm=None, height_mm=None)
    assert catalog_motor_radius_mm(missing) == (
        20.0,
        "default 20.0 mm (size not in catalog)",
    )
    assert catalog_motor_radius_mm(
        MotorCatalogEntry(width_mm=25.0, height_mm=float("nan"))
    ) == (12.5, "catalog 25.0 mm")


def test_all_priorities_prefer_verified_and_filter_prices() -> None:
    verified = _entry("verified", width_mm=30.0, price=100.0)
    provisional = _entry(
        "provisional",
        width_mm=5.0,
        continuous_torque_nm=None,
        price=1.0,
    )
    weak_ratings = {
        "stall_torque_nm": 0.001,
        "peak_torque_nm": 0.001,
        "continuous_torque_nm": 0.001,
        "no_load_speed_rpm": 0.01,
        "max_speed_rpm": 0.005,
    }
    foreign = _entry("foreign", width_mm=1.0, price=0.01, currency="CNY", **weak_ratings)
    blank_price = _entry("blank_price", width_mm=2.0, price=None, **weak_ratings)
    weak = _entry(
        "weak",
        stall_torque_nm=0.001,
        peak_torque_nm=0.001,
        continuous_torque_nm=0.001,
        no_load_speed_rpm=0.01,
        max_speed_rpm=0.005,
        price=0.01,
    )
    report = evaluate_motor_catalog(
        [provisional, foreign, weak, verified, blank_price],
        DESIGN,
        EVAL_CONFIG,
        GAIT,
        LOAD,
    )
    by_id = {row.entry.motor_id: row for row in report.rows}
    assert by_id["verified"].verdict == "pass"
    assert by_id["provisional"].verdict == "not_verified"
    assert by_id["weak"].verdict == "fail"
    assert tuple(report.recommendations) == PRIORITY_KEYS
    for key in PRIORITY_KEYS:
        recommendation = report.recommendations[key]
        assert recommendation.entry is not None
        assert recommendation.verdict == "pass"
        assert not recommendation.is_provisional
        assert recommendation.entry.motor_id == "verified"
        assert "PROVISIONAL" not in recommendation.headline_metric
    assert report.recommendations["lowest_price"].entry.price == 100.0
    assert "USD" in report.recommendations["lowest_price"].headline_metric
    assert "CNY" not in report.recommendations["lowest_price"].detail


def test_provisional_is_fallback_and_can_be_excluded() -> None:
    provisional = _entry("only_provisional", continuous_torque_nm=None, price=2.0)
    included = evaluate_motor_catalog(
        [provisional], DESIGN, EVAL_CONFIG, GAIT, LOAD, include_provisional=True
    )
    for recommendation in included.recommendations.values():
        assert recommendation.entry is not None
        assert recommendation.verdict == "not_verified"
        assert recommendation.is_provisional
    assert included.recommendations["balanced"].headline_metric == "score 1.000"

    excluded = evaluate_motor_catalog(
        [provisional], DESIGN, EVAL_CONFIG, GAIT, LOAD, include_provisional=False
    )
    assert excluded.rows[0].verdict == "not_verified"
    for recommendation in excluded.recommendations.values():
        assert recommendation.entry is None
        assert recommendation.headline_metric == "No qualifying motor"
        assert not recommendation.is_provisional


def test_failed_rows_are_never_recommended() -> None:
    failed = _entry(
        "failed",
        stall_torque_nm=0.001,
        peak_torque_nm=0.001,
        continuous_torque_nm=0.001,
        no_load_speed_rpm=0.01,
        max_speed_rpm=0.005,
    )
    report = evaluate_motor_catalog([failed], DESIGN, EVAL_CONFIG, GAIT, LOAD)
    assert report.rows[0].verdict == "fail"
    assert all(recommendation.entry is None for recommendation in report.recommendations.values())

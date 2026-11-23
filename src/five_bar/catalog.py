"""Qt-free editable motor catalog, evaluation, and priority recommendations.

The catalog is a data adapter around the existing gait and actuator engines.
It never derives linkage kinematics or torque requirements itself. Numeric CSV
blanks stay ``None`` throughout, and every torque and speed rating keeps its own
meaning; an incomplete datasheet can be useful for a provisional comparison but
can never produce a verified pass.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Literal

from .actuators import evaluate_actuator_requirements
from .extended import ExtendedLinkParams
from .gait import generate_walking_cycle
from .leg_types import (
    ActuatorEvalConfig,
    ActuatorEvalReport,
    ActuatorSpec,
    ActuatorSpecs,
    AssumedLoadCase,
    GaitConfig,
    Verdict,
)
from .packaging import MotorMount
from .types import EvalConfig

CATALOG_COLUMNS: tuple[str, ...] = (
    "motor_id",
    "manufacturer",
    "model",
    "part_number",
    "actuator_type",
    "rated_voltage_v",
    "gear_ratio",
    "rating_shaft",
    "kv_rpm_per_v",
    "width_mm",
    "height_mm",
    "depth_mm",
    "mass_g",
    "stall_torque_nm",
    "peak_torque_nm",
    "peak_duration_s",
    "continuous_torque_nm",
    "no_load_speed_rpm",
    "max_speed_rpm",
    "torque_speed_curve_url",
    "mounting_drawing_url",
    "driver_or_interface",
    "price",
    "currency",
    "price_date",
    "price_url",
    "datasheet_url",
    "source_location",
    "notes",
)

_NUMERIC_COLUMNS = frozenset(
    {
        "rated_voltage_v",
        "kv_rpm_per_v",
        "width_mm",
        "height_mm",
        "depth_mm",
        "mass_g",
        "stall_torque_nm",
        "peak_torque_nm",
        "peak_duration_s",
        "continuous_torque_nm",
        "no_load_speed_rpm",
        "max_speed_rpm",
        "price",
    }
)
_EVALUATOR_FIELDS: tuple[str, ...] = (
    "stall_torque_nm",
    "peak_torque_nm",
    "continuous_torque_nm",
    "no_load_speed_rpm",
    "max_speed_rpm",
)
PRIORITY_KEYS: tuple[str, ...] = (
    "smallest",
    "fastest_cycle",
    "highest_load",
    "balanced",
    "lowest_price",
)
_RPM_TO_RAD_S = 2.0 * math.pi / 60.0
_KGF_N = 9.80665

__all__ = [
    "CATALOG_COLUMNS",
    "PRIORITY_KEYS",
    "CatalogEvaluationReport",
    "MotorCatalogEntry",
    "MotorEvaluationRow",
    "PriorityRecommendation",
    "catalog_motor_radius_mm",
    "entry_to_actuator_spec",
    "evaluate_motor_catalog",
    "load_motor_catalog_csv",
    "save_motor_catalog_csv",
]


@dataclass(frozen=True, slots=True)
class MotorCatalogEntry:
    """One lossless row of the 29-column motor catalog."""

    motor_id: str = ""
    manufacturer: str = ""
    model: str = ""
    part_number: str = ""
    actuator_type: str = ""
    rated_voltage_v: float | None = None
    gear_ratio: str = ""
    rating_shaft: str = ""
    kv_rpm_per_v: float | None = None
    width_mm: float | None = None
    height_mm: float | None = None
    depth_mm: float | None = None
    mass_g: float | None = None
    stall_torque_nm: float | None = None
    peak_torque_nm: float | None = None
    peak_duration_s: float | None = None
    continuous_torque_nm: float | None = None
    no_load_speed_rpm: float | None = None
    max_speed_rpm: float | None = None
    torque_speed_curve_url: str = ""
    mounting_drawing_url: str = ""
    driver_or_interface: str = ""
    price: float | None = None
    currency: str = ""
    price_date: str = ""
    price_url: str = ""
    datasheet_url: str = ""
    source_location: str = ""
    notes: str = ""

    @property
    def spec_completeness(self) -> str:
        """Whether all five fields needed for a verified verdict are present."""
        return "complete specs" if not self.missing_evaluator_fields else "incomplete specs"

    @property
    def missing_evaluator_fields(self) -> tuple[str, ...]:
        """The absent evaluator fields, in stable schema order."""
        return tuple(name for name in _EVALUATOR_FIELDS if getattr(self, name) is None)

    @property
    def volume_mm3(self) -> float | None:
        """Bounding-box volume, or ``None`` unless all dimensions are usable."""
        dimensions = (self.width_mm, self.height_mm, self.depth_mm)
        if any(value is None or not math.isfinite(value) or value <= 0.0 for value in dimensions):
            return None
        width, height, depth = dimensions
        assert width is not None and height is not None and depth is not None
        return width * height * depth


@dataclass(frozen=True, slots=True)
class MotorEvaluationRow:
    """The catalog row and its metrics under the active design scenario."""

    entry: MotorCatalogEntry
    verdict: Verdict
    is_provisional: bool
    worst_utilization: float | None
    peak_torque_required_nm: float | None
    peak_speed_required_rad_s: float | None
    min_cycle_period_s: float | None
    max_stance_load_n: float | None
    failure_summary: str


@dataclass(frozen=True, slots=True)
class PriorityRecommendation:
    """One recommendation, including an explicit empty state when needed."""

    priority: str
    entry: MotorCatalogEntry | None
    verdict: str
    is_provisional: bool
    headline_metric: str
    detail: str


@dataclass(frozen=True, slots=True)
class CatalogEvaluationReport:
    """All row verdicts and the five independent priority recommendations."""

    rows: tuple[MotorEvaluationRow, ...]
    recommendations: dict[str, PriorityRecommendation]
    currency_filter: str
    include_provisional: bool


def _parse_float(value: str | None, *, column: str, line: int) -> float | None:
    text = "" if value is None else value.strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"line {line}: {column} is not numeric: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"line {line}: {column} must be finite, got {value!r}")
    return number


def load_motor_catalog_csv(path: str | Path) -> list[MotorCatalogEntry]:
    """Load the exact 29-column UTF-8 schema, preserving blanks as ``None``."""
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != CATALOG_COLUMNS:
            raise ValueError(
                "motor catalog must have the exact 29-column CATALOG_COLUMNS header"
            )
        entries: list[MotorCatalogEntry] = []
        for row in reader:
            line = reader.line_num
            if None in row:
                raise ValueError(f"line {line}: row has more than 29 fields")
            values: dict[str, str | float | None] = {}
            for column in CATALOG_COLUMNS:
                raw = row.get(column)
                if column in _NUMERIC_COLUMNS:
                    values[column] = _parse_float(raw, column=column, line=line)
                else:
                    values[column] = "" if raw is None else str(raw)
            entries.append(MotorCatalogEntry(**values))
    return entries


def save_motor_catalog_csv(path: str | Path, entries: Sequence[MotorCatalogEntry]) -> None:
    """Write a lossless UTF-8 catalog; ``None`` is always an empty field."""
    destination = Path(path)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CATALOG_COLUMNS, extrasaction="raise")
        writer.writeheader()
        for entry in entries:
            row: dict[str, str] = {}
            for descriptor in fields(MotorCatalogEntry):
                value = getattr(entry, descriptor.name)
                row[descriptor.name] = "" if value is None else str(value)
            writer.writerow(row)


def _rpm_to_rad_s(value: float | None) -> float | None:
    return None if value is None else float(value) * _RPM_TO_RAD_S


def entry_to_actuator_spec(entry: MotorCatalogEntry) -> ActuatorSpec:
    """Map each output-side rating independently, converting only rpm units."""
    return ActuatorSpec(
        stall_torque_nm=entry.stall_torque_nm,
        peak_torque_nm=entry.peak_torque_nm,
        continuous_torque_nm=entry.continuous_torque_nm,
        no_load_speed_rad_s=_rpm_to_rad_s(entry.no_load_speed_rpm),
        max_operating_speed_rad_s=_rpm_to_rad_s(entry.max_speed_rpm),
    )


def catalog_motor_radius_mm(
    entry: MotorCatalogEntry, default_radius_mm: float = 20.0
) -> tuple[float, str]:
    """Resolve a conservative circular housing envelope and its source note."""
    fallback = float(default_radius_mm)
    if not math.isfinite(fallback) or fallback <= 0.0:
        raise ValueError("default_radius_mm must be finite and positive")
    dimensions = [
        float(value)
        for value in (entry.width_mm, entry.height_mm)
        if value is not None and math.isfinite(value) and value > 0.0
    ]
    if not dimensions:
        return fallback, f"default {fallback:.1f} mm (size not in catalog)"
    if len(dimensions) == 1:
        present = dimensions[0]
        return 0.5 * present, f"catalog {present:.1f} mm"
    width, height = dimensions
    radius = 0.5 * max(width, height)
    if abs(width - height) <= 1e-6:
        return radius, f"catalog Ø{width:.1f} mm"
    return radius, f"catalog {width:.1f}×{height:.1f} mm (half-max)"


def _finite_max(values) -> float | None:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return max(finite) if finite else None


def _row_metrics(report: ActuatorEvalReport) -> tuple[float | None, float | None, float | None]:
    utilizations: list[float] = []
    torques: list[float] = []
    for case in report.case_reports:
        for name in (
            "speed_utilization",
            "torque_speed_utilization",
            "continuous_utilization",
        ):
            utilizations.extend(float(value) for value in getattr(case, name).reshape(-1))
        torques.extend(abs(float(value)) for value in case.torque_nm.reshape(-1))
    speeds = [abs(float(value)) for value in report.kinematics.q_dot_rad_s.reshape(-1)]
    return _finite_max(utilizations), _finite_max(torques), _finite_max(speeds)


def _failure_summary(report: ActuatorEvalReport) -> str:
    if report.verdict == "pass":
        return ""
    if report.verdict == "not_verified":
        return "PROVISIONAL (not_verified): " + "; ".join(
            finding.message for finding in report.findings if finding.code == "spec_incomplete"
        )
    return "; ".join(finding.message for finding in report.findings if finding.verdict == "fail")


def _make_row(
    entry: MotorCatalogEntry,
    report: ActuatorEvalReport,
) -> MotorEvaluationRow:
    worst, peak_torque, peak_speed = _row_metrics(report)
    return MotorEvaluationRow(
        entry=entry,
        verdict=report.verdict,
        is_provisional=report.verdict == "not_verified",
        worst_utilization=worst,
        peak_torque_required_nm=peak_torque,
        peak_speed_required_rad_s=peak_speed,
        min_cycle_period_s=None,
        max_stance_load_n=None,
        failure_summary=_failure_summary(report),
    )


def _invalid_row(entry: MotorCatalogEntry, message: str) -> MotorEvaluationRow:
    return MotorEvaluationRow(
        entry=entry,
        verdict="fail",
        is_provisional=False,
        worst_utilization=None,
        peak_torque_required_nm=None,
        peak_speed_required_rad_s=None,
        min_cycle_period_s=None,
        max_stance_load_n=None,
        failure_summary=message,
    )


def _period_search(
    row: MotorEvaluationRow,
    design: ExtendedLinkParams,
    eval_config: ActuatorEvalConfig,
    gait_config: GaitConfig,
    load_case: AssumedLoadCase,
    mount: MotorMount | None,
    evaluate: Callable[..., ActuatorEvalReport],
) -> float | None:
    spec = entry_to_actuator_spec(row.entry)
    if not (
        spec.no_load_speed_rad_s is not None or spec.max_operating_speed_rad_s is not None
    ) or not (
        spec.stall_torque_nm is not None
        or spec.peak_torque_nm is not None
        or spec.continuous_torque_nm is not None
    ):
        return None

    def feasible(period: float) -> bool:
        cycle = generate_walking_cycle(replace(gait_config, cycle_period_s=period), mount=mount)
        report = evaluate(
            design,
            cycle,
            [load_case],
            ActuatorSpecs.symmetric(spec),
            eval_config,
        )
        return report.verdict != "fail"

    low, high = 0.15, max(float(gait_config.cycle_period_s), 4.0)
    if feasible(low):
        return low
    if not feasible(high):
        return None
    for _ in range(10):
        middle = (low + high) / 2.0
        if feasible(middle):
            high = middle
        else:
            low = middle
    return high


def _load_search(
    row: MotorEvaluationRow,
    design: ExtendedLinkParams,
    eval_config: ActuatorEvalConfig,
    cycle,
    load_case: AssumedLoadCase,
    evaluate: Callable[..., ActuatorEvalReport],
) -> float | None:
    spec = entry_to_actuator_spec(row.entry)
    if not (
        spec.stall_torque_nm is not None
        or spec.peak_torque_nm is not None
        or spec.continuous_torque_nm is not None
    ):
        return None
    horizontal = float(load_case.stance_grf_n[0])

    def feasible(vertical: float) -> bool:
        varied = replace(load_case, stance_grf_n=(horizontal, float(vertical)))
        report = evaluate(
            design,
            cycle,
            [varied],
            ActuatorSpecs.symmetric(spec),
            eval_config,
        )
        return report.verdict != "fail"

    low, high = 0.0, 500.0
    if not feasible(low):
        return None
    if feasible(high):
        return high
    for _ in range(10):
        middle = (low + high) / 2.0
        if feasible(middle):
            low = middle
        else:
            high = middle
    return low


def _pool(
    rows: Sequence[MotorEvaluationRow],
    include_provisional: bool,
    predicate: Callable[[MotorEvaluationRow], bool],
) -> list[MotorEvaluationRow]:
    """Use verified candidates first; provisional is a per-priority fallback."""
    verified = [row for row in rows if row.verdict == "pass" and predicate(row)]
    if verified or not include_provisional:
        return verified
    return [row for row in rows if row.verdict == "not_verified" and predicate(row)]


def _empty(priority: str, detail: str) -> PriorityRecommendation:
    return PriorityRecommendation(
        priority=priority,
        entry=None,
        verdict="none",
        is_provisional=False,
        headline_metric="No qualifying motor",
        detail=detail,
    )


def _recommendation(
    priority: str,
    row: MotorEvaluationRow,
    headline: str,
    detail: str,
) -> PriorityRecommendation:
    return PriorityRecommendation(
        priority=priority,
        entry=row.entry,
        verdict=row.verdict,
        is_provisional=row.is_provisional,
        headline_metric=headline,
        detail=detail,
    )


def _normalize(value: float, low: float, high: float) -> float:
    return 1.0 if math.isclose(low, high, rel_tol=0.0, abs_tol=1e-15) else (value - low) / (high - low)


def _balanced_recommendation(
    rows: Sequence[MotorEvaluationRow],
    include_provisional: bool,
    currency: str,
) -> PriorityRecommendation:
    base = _pool(
        rows,
        include_provisional,
        lambda row: row.worst_utilization is not None
        and math.isfinite(row.worst_utilization)
        and row.entry.volume_mm3 is not None,
    )
    if not base:
        return _empty("balanced", "No qualifying row has finite utilization and bounding-box volume.")
    priced = [
        row
        for row in base
        if row.entry.price is not None
        and math.isfinite(row.entry.price)
        and row.entry.currency.strip().upper() == currency
    ]
    candidates = priced or base
    uses_price = bool(priced)
    headrooms = [1.0 - float(row.worst_utilization) for row in candidates]
    volumes = [float(row.entry.volume_mm3) for row in candidates]
    prices = [float(row.entry.price) for row in candidates] if uses_price else []
    h_low, h_high = min(headrooms), max(headrooms)
    v_low, v_high = min(volumes), max(volumes)
    p_low, p_high = (min(prices), max(prices)) if uses_price else (0.0, 0.0)

    scored: list[tuple[float, MotorEvaluationRow, float, float, float | None]] = []
    for row, headroom, volume in zip(candidates, headrooms, volumes):
        h_score = _normalize(headroom, h_low, h_high)
        compact_score = _normalize(volume, v_high, v_low)
        price_score = (
            _normalize(float(row.entry.price), p_high, p_low) if uses_price else None
        )
        components = [h_score, compact_score] + ([] if price_score is None else [price_score])
        score = sum(components) / len(components)
        scored.append((score, row, h_score, compact_score, price_score))
    scored.sort(
        key=lambda item: (
            -item[0],
            0 if item[1].verdict == "pass" else 1,
            item[1].entry.motor_id,
        )
    )
    score, row, h_score, compact_score, price_score = scored[0]
    entry = row.entry
    detail = (
        f"Equal-weight min-max score; headroom={1.0 - float(row.worst_utilization):.3f} "
        f"(normalized {h_score:.3f}), compactness volume={entry.volume_mm3:.1f} mm^3 "
        f"(normalized {compact_score:.3f})"
    )
    if uses_price:
        detail += (
            f", price={entry.price:.2f} {entry.currency.upper()} "
            f"(normalized {price_score:.3f})"
        )
    else:
        detail += "; price component omitted: no qualifying row has all three fields."
    return _recommendation("balanced", row, f"score {score:.3f}", detail)


def evaluate_motor_catalog(
    entries: Sequence[MotorCatalogEntry],
    design: ExtendedLinkParams,
    eval_config: ActuatorEvalConfig | EvalConfig,
    gait_config: GaitConfig,
    load_case: AssumedLoadCase,
    mount: MotorMount | None = None,
    include_provisional: bool = True,
    currency_filter: str = "USD",
) -> CatalogEvaluationReport:
    """Evaluate every row, then rank five priorities without mixing verdict tiers.

    The two bounded searches perform exactly ten bisection iterations after
    their endpoint checks. A provisional recommendation is considered only
    when no verified row qualifies for that particular priority.
    """
    if isinstance(eval_config, EvalConfig):
        eval_config = ActuatorEvalConfig(
            mode=eval_config.mode,
            loop_residual_tolerance_mm=eval_config.loop_residual_tol_mm,
        )
    if not isinstance(eval_config, ActuatorEvalConfig):
        raise TypeError("eval_config must be ActuatorEvalConfig or EvalConfig")
    currency = str(currency_filter).strip().upper()
    if not currency:
        raise ValueError("currency_filter cannot be blank")
    active_cycle = generate_walking_cycle(gait_config, mount=mount)
    rows: list[MotorEvaluationRow] = []
    for entry in entries:
        try:
            report = evaluate_actuator_requirements(
                design,
                active_cycle,
                [load_case],
                ActuatorSpecs.symmetric(entry_to_actuator_spec(entry)),
                eval_config,
            )
        except (TypeError, ValueError) as exc:
            rows.append(_invalid_row(entry, f"Invalid catalog specs: {exc}"))
            continue
        rows.append(_make_row(entry, report))

    # The searches reuse the same public evaluator. They are attached to each
    # row as optional metrics, so the cards and any future table view agree.
    searched: list[MotorEvaluationRow] = []
    for row in rows:
        if row.verdict == "fail":
            searched.append(row)
            continue
        minimum_period = _period_search(
            row, design, eval_config, gait_config, load_case, mount, evaluate_actuator_requirements
        )
        maximum_load = _load_search(
            row, design, eval_config, active_cycle, load_case, evaluate_actuator_requirements
        )
        searched.append(
            replace(row, min_cycle_period_s=minimum_period, max_stance_load_n=maximum_load)
        )
    rows = searched

    recommendations: dict[str, PriorityRecommendation] = {}

    small = _pool(rows, include_provisional, lambda row: row.entry.volume_mm3 is not None)
    if small:
        winner = min(
            small,
            key=lambda row: (
                float(row.entry.volume_mm3),
                row.entry.mass_g if row.entry.mass_g is not None else float("inf"),
                row.entry.motor_id,
            ),
        )
        mass = "n/a" if winner.entry.mass_g is None else f"{winner.entry.mass_g:.1f} g"
        recommendations["smallest"] = _recommendation(
            "smallest",
            winner,
            f"{winner.entry.volume_mm3:.1f} mm^3",
            f"Bounding-box volume; mass tie-break {mass}.",
        )
    else:
        recommendations["smallest"] = _empty("smallest", "No qualifying row has three positive dimensions.")

    fast = _pool(rows, include_provisional, lambda row: row.min_cycle_period_s is not None)
    if fast:
        winner = min(fast, key=lambda row: (float(row.min_cycle_period_s), row.entry.motor_id))
        period = float(winner.min_cycle_period_s)
        recommendations["fastest_cycle"] = _recommendation(
            "fastest_cycle",
            winner,
            f"T_min {period:.3f} s/step",
            f"Bounded 10-iteration search; cadence {1.0 / period:.3f} Hz.",
        )
    else:
        recommendations["fastest_cycle"] = _empty(
            "fastest_cycle", "No qualifying row has a feasible period in the bounded search."
        )

    strong = _pool(rows, include_provisional, lambda row: row.max_stance_load_n is not None)
    if strong:
        winner = max(strong, key=lambda row: (float(row.max_stance_load_n), row.entry.motor_id))
        load = float(winner.max_stance_load_n)
        recommendations["highest_load"] = _recommendation(
            "highest_load",
            winner,
            f"F_y,max {load:.2f} N",
            f"Bounded 10-iteration search; {load / _KGF_N:.3f} kgf; horizontal load preserved.",
        )
    else:
        recommendations["highest_load"] = _empty(
            "highest_load", "No qualifying row has a feasible vertical load in [0, 500] N."
        )

    recommendations["balanced"] = _balanced_recommendation(rows, include_provisional, currency)

    cheap = _pool(
        rows,
        include_provisional,
        lambda row: row.entry.price is not None
        and math.isfinite(row.entry.price)
        and row.entry.currency.strip().upper() == currency,
    )
    if cheap:
        winner = min(cheap, key=lambda row: (float(row.entry.price), row.entry.motor_id))
        recommendations["lowest_price"] = _recommendation(
            "lowest_price",
            winner,
            f"{winner.entry.price:.2f} {currency}",
            f"Only rows explicitly priced in {currency} are ranked; no currency conversion is assumed.",
        )
    else:
        recommendations["lowest_price"] = _empty(
            "lowest_price", f"No qualifying row has an explicit {currency} price."
        )

    return CatalogEvaluationReport(
        rows=tuple(rows),
        recommendations=recommendations,
        currency_filter=currency,
        include_provisional=bool(include_provisional),
    )

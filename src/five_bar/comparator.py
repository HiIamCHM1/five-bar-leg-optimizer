"""Headless post-optimization candidate and scenario comparison.

The comparator owns four things: the evaluation of every design/scenario
cell, the verdict tiers, the ranking, and the structured trade-offs. It
calls the four public operations of the suite and never reproduces their
equations, so a cell and the standalone report of the same design always
agree.

The module has no Qt imports, so a comparison runs on a machine with no
display.

See ``leg_suite_spec.md`` section 9 for the exact contract.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .actuators import evaluate_actuator_requirements
from .clearance import check_physical_clearance
from .extended import evaluate_extended_design
from .gait import generate_walking_cycle
from .leg_types import (
    CandidateComparison,
    CandidateDesign,
    ComparisonCell,
    ComparisonMatrixReport,
    ComparisonScenarios,
    EvaluationScenario,
    MetricDelta,
    TradeOffReason,
    Verdict,
)

__all__ = [
    "compare_candidate_designs",
    "CandidateComparison",
    "CandidateDesign",
    "ComparisonCell",
    "ComparisonMatrixReport",
    "ComparisonScenarios",
    "EvaluationScenario",
    "MetricDelta",
    "TradeOffReason",
]

#: The three utilization ratios of one actuator case report. The cell
#: utilization is the largest finite ratio among them.
_UTILIZATION_FIELDS: tuple[str, ...] = (
    "speed_utilization",
    "torque_speed_utilization",
    "continuous_utilization",
)


def compare_candidate_designs(
    designs: Sequence[CandidateDesign],
    scenarios: Sequence[EvaluationScenario] | ComparisonScenarios,
) -> ComparisonMatrixReport:
    """Evaluate every design/scenario cell, tier the designs, and rank them.

    The design input order and the scenario input order are preserved in the
    report. Only a design whose every cell passes receives a rank; a failed
    or unverified design stays visible with ``rank=None``.

    Parameters
    ----------
    designs : Sequence[CandidateDesign]
        The candidate designs. At least one is required, and their names must
        be unique.
    scenarios : Sequence[EvaluationScenario] or ComparisonScenarios
        The scenarios every design is evaluated against. A bare sequence
        ranks by total length.

    Returns
    -------
    ComparisonMatrixReport
        The tiered, ranked, and traded-off matrix.

    Raises
    ------
    ValueError
        When no design is supplied, when two designs share a name, or when a
        scenario asks for a working mode that differs from the mode of the
        candidate. The mode is checked before any cell is evaluated, so a
        mismatch never leaves a half-finished report behind.
    """
    design_list = tuple(designs)
    if not design_list:
        raise ValueError("at least one candidate design is required")
    names = [design.name for design in design_list]
    if len(set(names)) != len(names):
        raise ValueError("candidate design names must be unique")

    bundle = (
        scenarios
        if isinstance(scenarios, ComparisonScenarios)
        else ComparisonScenarios(tuple(scenarios))
    )

    # --- the working mode is settled before any cell runs -------------------
    effective: dict[tuple[str, str], tuple[object, object]] = {}
    for design in design_list:
        for scenario in bundle.scenarios:
            effective[(design.name, scenario.name)] = _effective_configs(
                design, scenario
            )

    # --- every cell ---------------------------------------------------------
    candidates: list[CandidateComparison] = []
    for design in design_list:
        cells: list[ComparisonCell] = []
        for scenario in bundle.scenarios:
            actuator_config, clearance_config = effective[(design.name, scenario.name)]
            cells.append(
                _evaluate_cell(design, scenario, actuator_config, clearance_config)
            )
        candidates.append(
            CandidateComparison(
                design=design,
                tier=_aggregate_tier(cells),
                rank=None,
                cells=tuple(cells),
                worst_actuator_utilization=_finite_max(
                    [cell.worst_actuator_utilization for cell in cells]
                ),
                minimum_clearance_mm=_minimum_clearance(
                    [cell.min_clearance_mm for cell in cells]
                ),
            )
        )

    # --- the ranking --------------------------------------------------------
    ranking_key = bundle.ranking_key
    scenario_names = tuple(scenario.name for scenario in bundle.scenarios)
    passing = [item for item in candidates if item.tier == "pass"]
    if ranking_key == "clearance":
        _require_clearance_measurements(passing)

    ordered = _rank(passing, ranking_key)
    ranks = {
        comparison.design.name: index
        for index, comparison in enumerate(ordered, start=1)
    }
    candidates = [
        replace(comparison, rank=ranks.get(comparison.design.name))
        for comparison in candidates
    ]

    return ComparisonMatrixReport(
        candidates=tuple(candidates),
        scenario_names=scenario_names,
        ranking_key=ranking_key,
        ranked_design_names=tuple(comparison.design.name for comparison in ordered),
        tradeoffs=_trade_offs(passing, scenario_names),
    )


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------


def _effective_configs(
    design: CandidateDesign,
    scenario: EvaluationScenario,
) -> tuple[object, object]:
    """The actuator and clearance configurations of one cell.

    The candidate's evaluation mode is authoritative. A scenario that asks
    for a different working mode is rejected before anything is evaluated,
    because a cell must never be measured in two working modes at once.

    Parameters
    ----------
    design : CandidateDesign
        The candidate under test.
    scenario : EvaluationScenario
        The scenario the cell is measured in.

    Returns
    -------
    tuple[object, object]
        The effective actuator configuration and the effective clearance
        configuration.

    Raises
    ------
    ValueError
        When a scenario configuration names a working mode that differs from
        the mode of the candidate.
    """
    mode = (int(design.eval_config.mode[0]), int(design.eval_config.mode[1]))
    actuator_mode = scenario.actuator_config.mode
    if actuator_mode is not None and tuple(actuator_mode) != mode:
        raise ValueError(
            f"scenario {scenario.name!r} asks for the actuator working mode "
            f"{tuple(actuator_mode)} but candidate {design.name!r} is evaluated "
            f"in mode {mode}"
        )
    clearance_mode = scenario.clearance_config.mode
    if clearance_mode is not None and tuple(clearance_mode) != mode:
        raise ValueError(
            f"scenario {scenario.name!r} asks for the clearance working mode "
            f"{tuple(clearance_mode)} but candidate {design.name!r} is evaluated "
            f"in mode {mode}"
        )
    return (
        replace(scenario.actuator_config, mode=mode),
        replace(scenario.clearance_config, mode=mode),
    )


def _packaging_violation(design: CandidateDesign) -> str | None:
    """The reason the placement of a candidate is invalid, or None.

    The existing extended evaluator clamps the mount into the safe envelope
    of the box. A clamped placement would hide a violation, so the original
    pivots are checked here first.

    Parameters
    ----------
    design : CandidateDesign
        The candidate under test.

    Returns
    -------
    str or None
        The description of the violation, or None when the placement is
        valid.
    """
    box = design.box
    mount = design.mount
    if box is None or mount is None:
        return None
    if not box.is_valid:
        return (
            f"the packaging box {box.width_mm:.1f} x {box.height_mm:.1f} mm with a "
            f"{box.wall_clearance_mm:.1f} mm wall clearance has no valid safe envelope"
        )
    x_min, x_max, y_min, y_max = box.safe_bounds
    for label, point in (("A", mount.motor_a), ("B", mount.motor_b)):
        x = float(point[0])
        y = float(point[1])
        if not (x_min <= x <= x_max and y_min <= y <= y_max):
            return (
                f"motor pivot {label} at ({x:.1f}, {y:.1f}) mm lies outside the safe "
                f"envelope [{x_min:.1f}, {x_max:.1f}] x [{y_min:.1f}, {y_max:.1f}] mm"
            )
    return None


# --------------------------------------------------------------------------
# The cell
# --------------------------------------------------------------------------


def _evaluate_cell(
    design: CandidateDesign,
    scenario: EvaluationScenario,
    actuator_config: object,
    clearance_config: object,
) -> ComparisonCell:
    """Evaluate one design in one scenario.

    The four operations run in a fixed order on one cycle: the gait, the
    extended kinematics, the actuator requirements, and the physical
    clearance. The actuator and the clearance receive the very same cycle
    object, so no cell mixes two different samples.

    Parameters
    ----------
    design : CandidateDesign
        The candidate under test.
    scenario : EvaluationScenario
        The scenario the cell is measured in.
    actuator_config : ActuatorEvalConfig
        The effective actuator configuration of the cell.
    clearance_config : ClearanceConfig
        The effective clearance configuration of the cell.

    Returns
    -------
    ComparisonCell
        The cell, with the four retained objects and the verdict.
    """
    cycle = generate_walking_cycle(scenario.gait_config, mount=design.mount)

    findings: list[str] = []
    violation = _packaging_violation(design)
    if violation is None:
        kinematics = evaluate_extended_design(
            design.params,
            cycle.task_path,
            design.eval_config,
            box=design.box,
            mount=design.mount,
            allow_slide_b=False,
        )
    else:
        # An invalid placement bypasses the evaluator, because the evaluator
        # would clamp the mount and hide the violation. The cycle, the
        # actuator, and the clearance are still measured.
        kinematics = None
        findings.append(f"kinematics: {violation}")

    actuator = evaluate_actuator_requirements(
        design.params,
        cycle,
        scenario.load_cases,
        scenario.actuator_specs,
        actuator_config,
    )
    clearance = check_physical_clearance(
        design.params,
        cycle,
        scenario.geometry,
        clearance_config,
    )

    if kinematics is not None and not kinematics.feasible:
        for reason in kinematics.rejection_reasons:
            findings.append(f"kinematics: {reason}")
    for finding in actuator.findings:
        findings.append(f"actuator: {finding.message}")
    for finding in clearance.findings:
        findings.append(f"clearance: {finding.message}")

    return ComparisonCell(
        candidate_name=design.name,
        scenario_name=scenario.name,
        verdict=_cell_verdict(kinematics, actuator, clearance, violation is not None),
        cycle=cycle,
        kinematics=kinematics,
        actuator=actuator,
        clearance=clearance,
        total_length_mm=float(design.params.total_length),
        worst_actuator_utilization=_cell_utilization(actuator),
        min_clearance_mm=float(clearance.min_clearance_mm),
        findings=tuple(findings),
    )


def _cell_verdict(
    kinematics: object | None,
    actuator: object,
    clearance: object,
    packaging_failed: bool,
) -> Verdict:
    """The verdict of one cell.

    A failure of any source fails the cell, and a known failure always
    beats a missing specification.

    Parameters
    ----------
    kinematics : ExtendedDualReport or None
        The extended kinematic report, or None when the placement was
        rejected before the evaluator ran.
    actuator : ActuatorEvalReport
        The actuator report.
    clearance : ClearanceReport
        The clearance report.
    packaging_failed : bool
        True when the placement was rejected before the evaluation.

    Returns
    -------
    Verdict
        The verdict of the cell.
    """
    if packaging_failed:
        return "fail"
    if kinematics is not None and not bool(kinematics.feasible):
        return "fail"
    if actuator.verdict == "fail":
        return "fail"
    if not bool(clearance.passed):
        return "fail"
    if actuator.verdict == "not_verified":
        return "not_verified"
    return "pass"


def _cell_utilization(report: object) -> float:
    """The worst actuator utilization of one cell.

    The utilization is the largest finite ratio among the speed ratio, the
    torque-at-speed ratio, and the continuous ratio, over every load case
    and every joint. A missing ratio is NaN and never contributes.

    Parameters
    ----------
    report : ActuatorEvalReport
        The actuator report of the cell.

    Returns
    -------
    float
        The utilization as a fraction, or NaN when no ratio is known.
    """
    values: list[float] = []
    for case in report.case_reports:
        for name in _UTILIZATION_FIELDS:
            array = np.asarray(getattr(case, name), dtype=np.float64).reshape(-1)
            values.extend(float(value) for value in array.tolist())
    return _finite_max(values)


def _aggregate_tier(cells: Sequence[ComparisonCell]) -> Verdict:
    """The tier of a design, aggregated over its cells.

    Parameters
    ----------
    cells : Sequence[ComparisonCell]
        The cells of the design.

    Returns
    -------
    Verdict
        The tier of the design.
    """
    if any(cell.verdict == "fail" for cell in cells):
        return "fail"
    if any(cell.verdict == "not_verified" for cell in cells):
        return "not_verified"
    return "pass"


# --------------------------------------------------------------------------
# The metrics
# --------------------------------------------------------------------------


def _finite_max(values: Sequence[float]) -> float:
    """The largest finite value of a sequence.

    Parameters
    ----------
    values : Sequence[float]
        The values to scan.

    Returns
    -------
    float
        The largest finite value, or NaN when no value is finite.
    """
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return float("nan")
    return float(max(finite))


def _minimum_clearance(values: Sequence[float]) -> float:
    """The smallest body clearance of a sequence.

    A cell that was never measured carries NaN and never takes part in the
    minimum. A cell with no Z-active body pair carries ``math.inf``, and
    that honest value survives the aggregation.

    Parameters
    ----------
    values : Sequence[float]
        The body clearances, in mm.

    Returns
    -------
    float
        The smallest clearance in mm, or NaN when no cell was measured.
    """
    measured = [float(value) for value in values if not math.isnan(float(value))]
    if not measured:
        return float("nan")
    return float(min(measured))


def _has_checked_finite_pair(report: object) -> bool:
    """True when a clearance report measured at least one finite body pair.

    Parameters
    ----------
    report : ClearanceReport
        The clearance report of a cell.

    Returns
    -------
    bool
        True when a checked body pair carries a finite measurement.
    """
    summaries = tuple(getattr(report, "pair_summaries", ()))
    if summaries:
        return any(
            bool(summary.checked) and math.isfinite(float(summary.min_clearance_mm))
            for summary in summaries
        )
    return math.isfinite(float(report.min_clearance_mm))


def _require_clearance_measurements(
    passing: Sequence[CandidateComparison],
) -> None:
    """Refuse a clearance ranking that compares unmeasured cells.

    Parameters
    ----------
    passing : Sequence[CandidateComparison]
        The designs that would be ranked.

    Raises
    ------
    ValueError
        When a cell of a ranked design carries no checked finite body-pair
        measurement.
    """
    for comparison in passing:
        for cell in comparison.cells:
            if math.isfinite(cell.min_clearance_mm) and _has_checked_finite_pair(
                cell.clearance
            ):
                continue
            raise ValueError(
                "a clearance ranking needs at least one checked finite body-pair "
                f"measurement in every cell, but the cell "
                f"{cell.candidate_name!r}/{cell.scenario_name!r} carries none"
            )


# --------------------------------------------------------------------------
# The ranking
# --------------------------------------------------------------------------


def _margin(comparison: CandidateComparison) -> float:
    """The actuator margin of a design.

    The margin is only defined for a verified-pass design, because a
    verified-pass design has every specification filled in.

    Parameters
    ----------
    comparison : CandidateComparison
        The design to measure.

    Returns
    -------
    float
        The margin as a fraction.
    """
    utilization = float(comparison.worst_actuator_utilization)
    if not math.isfinite(utilization):
        return 0.0
    return max(0.0, 1.0 - utilization)


def _rank(
    passing: Sequence[CandidateComparison],
    ranking_key: str,
) -> list[CandidateComparison]:
    """Order the verified-pass designs by the requested key.

    Parameters
    ----------
    passing : Sequence[CandidateComparison]
        The designs that may be ranked.
    ranking_key : str
        One of "total_length", "actuator_margin", or "clearance".

    Returns
    -------
    list[CandidateComparison]
        The designs in rank order.
    """
    def length(item: CandidateComparison) -> float:
        return float(item.design.params.total_length)

    if ranking_key == "total_length":
        return sorted(passing, key=lambda item: (length(item), item.design.name))
    if ranking_key == "actuator_margin":
        return sorted(
            passing,
            key=lambda item: (-_margin(item), length(item), item.design.name),
        )
    return sorted(
        passing,
        key=lambda item: (
            -float(item.minimum_clearance_mm),
            length(item),
            item.design.name,
        ),
    )


# --------------------------------------------------------------------------
# The trade-offs
# --------------------------------------------------------------------------


def _trade_offs(
    passing: Sequence[CandidateComparison],
    scenario_names: Sequence[str],
) -> tuple[TradeOffReason, ...]:
    """The measured trade-offs between the passing designs.

    Every longer passing design is compared with every shorter passing
    design. A trade-off is only reported when the longer design really
    improves the worst-cell actuator margin or the minimum body clearance.

    Parameters
    ----------
    passing : Sequence[CandidateComparison]
        The designs that may be compared.
    scenario_names : Sequence[str]
        The names of the scenarios of the run.

    Returns
    -------
    tuple[TradeOffReason, ...]
        The trade-offs.
    """
    reasons: list[TradeOffReason] = []
    for longer in passing:
        long_length = float(longer.design.params.total_length)
        for shorter in passing:
            short_length = float(shorter.design.params.total_length)
            if long_length <= short_length:
                continue
            deltas: list[MetricDelta] = []
            if float(longer.minimum_clearance_mm) > float(
                shorter.minimum_clearance_mm
            ):
                deltas.append(
                    MetricDelta(
                        metric="clearance_mm",
                        before=float(shorter.minimum_clearance_mm),
                        after=float(longer.minimum_clearance_mm),
                        unit="mm",
                        direction="increase",
                        scenario_name=None,
                    )
                )
            if float(longer.worst_actuator_utilization) < float(
                shorter.worst_actuator_utilization
            ):
                deltas.append(
                    MetricDelta(
                        metric="actuator_utilization",
                        before=float(shorter.worst_actuator_utilization),
                        after=float(longer.worst_actuator_utilization),
                        unit="fraction",
                        direction="decrease",
                        scenario_name=None,
                    )
                )
            if not deltas:
                continue
            reasons.append(
                TradeOffReason(
                    candidate_name=longer.design.name,
                    reference_name=shorter.design.name,
                    length_delta_mm=long_length - short_length,
                    metric_deltas=tuple(deltas),
                    scenario_names=tuple(scenario_names),
                    message=_trade_off_message(
                        longer.design.name,
                        shorter.design.name,
                        long_length - short_length,
                        deltas,
                        len(scenario_names),
                    ),
                )
            )
    return tuple(reasons)


def _trade_off_message(
    candidate_name: str,
    reference_name: str,
    length_delta_mm: float,
    deltas: Sequence[MetricDelta],
    scenario_count: int,
) -> str:
    """The sentence that states the cost and the measured benefit.

    Parameters
    ----------
    candidate_name : str
        The name of the longer design.
    reference_name : str
        The name of the shorter design.
    length_delta_mm : float
        The length the longer design costs, in mm.
    deltas : Sequence[MetricDelta]
        The measured benefits.
    scenario_count : int
        The number of scenarios the comparison covers.

    Returns
    -------
    str
        The sentence.
    """
    clauses: list[str] = []
    for delta in deltas:
        if delta.metric == "clearance_mm":
            clauses.append(
                f"improves minimum body clearance from {delta.before:.1f} mm to "
                f"{delta.after:.1f} mm"
            )
        else:
            clauses.append(
                f"reduces worst actuator utilization from {delta.before * 100.0:.1f}% "
                f"to {delta.after * 100.0:.1f}%"
            )
    joined = " and ".join(clauses)
    return (
        f"{candidate_name} is {length_delta_mm:.1f} mm longer than {reference_name} "
        f"but {joined} across {scenario_count} scenarios."
    )

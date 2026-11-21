"""Task 10 headless gates: the candidate comparator.

The synthetic fixture monkeypatches the four operations the comparator calls,
so the orchestration, the tiers, the ranking, and the trade-offs are checked
without touching the geometry. The last gate runs the real operations on a
real cycle, without an optimizer.

The module under test imports no Qt, so the whole file runs headless.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import five_bar
from five_bar import comparator
from five_bar.extended import ExtendedLinkParams
from five_bar.gait import generate_walking_cycle as _real_generate_walking_cycle
from five_bar.leg_types import (
    ActuatorCaseReport,
    ActuatorEvalConfig,
    ActuatorEvalReport,
    ActuatorSpec,
    ActuatorSpecs,
    AssumedLoadCase,
    CandidateDesign,
    CapsuleSpec,
    ClearanceConfig,
    ClearanceReport,
    ComparisonScenarios,
    CycleKinematics,
    EvaluationScenario,
    GaitConfig,
    LinkGeometry,
    PairClearance,
    PhysicalLegGeometry,
    ZSpan,
)
from five_bar.packaging import MotorMount, PackagingBox
from five_bar.types import MODE_O, MODE_X, EvalConfig

#: The directory that holds the package, so a subprocess can import it.
SRC_DIR = Path(five_bar.__file__).resolve().parent.parent

#: The repeated-cycle gait settings of Task 09.
GAIT = GaitConfig(
    ride_height_mm=120.0,
    stance_travel_mm=20.0,
    swing_clearance_mm=10.0,
    cycle_period_s=2.0,
    duty_factor=0.6,
    stride_center_x_mm=50.0,
    n_samples=20,
)


#: The Z span of the Task 09 link-only geometry.
SPAN = ZSpan(0.0, 4.0)

#: The Task 09 link radii.
LINKS = LinkGeometry(
    prox_l=CapsuleSpec(5.0, SPAN),
    dist_l=CapsuleSpec(3.0, SPAN),
    prox_r=CapsuleSpec(5.0, SPAN),
    dist_r=CapsuleSpec(3.0, SPAN),
    toe=CapsuleSpec(3.0, SPAN),
)

#: The link-only geometry of the synthetic scenarios.
GEOMETRY = PhysicalLegGeometry(links=LINKS)

#: One complete symmetric actuator datasheet.
SPECS = ActuatorSpecs.symmetric(
    ActuatorSpec(
        stall_torque_nm=10.0,
        peak_torque_nm=12.0,
        continuous_torque_nm=5.0,
        no_load_speed_rad_s=30.0,
        max_operating_speed_rad_s=25.0,
    )
)

#: One zero-load case.
LOAD = AssumedLoadCase("unloaded", (0.0, 0.0))

#: The short candidate, 300 mm of moving length.
SHORT = CandidateDesign("Short", ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0))

#: The long candidate, 310 mm of moving length.
LONG = CandidateDesign(
    "Long", ExtendedLinkParams(d=100.0, a_l=95.0, b_l=60.0, a_r=95.0, b_r=60.0)
)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def _scenario(name: str, **overrides) -> EvaluationScenario:
    """One synthetic scenario.

    Parameters
    ----------
    name : str
        The name of the scenario.
    **overrides
        The fields that differ from the default scenario.

    Returns
    -------
    EvaluationScenario
        The scenario.
    """
    fields = {
        "name": name,
        "gait_config": GAIT,
        "load_cases": (LOAD,),
        "actuator_specs": SPECS,
        "geometry": GEOMETRY,
        "actuator_config": ActuatorEvalConfig(mode=MODE_O),
        "clearance_config": ClearanceConfig(
            mode=MODE_O, min_clearance_mm=0.0, min_hinge_angle_rad=0.0
        ),
    }
    fields.update(overrides)
    return EvaluationScenario(**fields)


def _scenarios(*names: str) -> list[EvaluationScenario]:
    """The three synthetic scenarios.

    Parameters
    ----------
    *names : str
        The names of the scenarios.

    Returns
    -------
    list[EvaluationScenario]
        The scenarios, in order.
    """
    return [_scenario(name) for name in names]


def _plan(
    utilization: float = 0.0,
    clearance: float = 1.0,
    actuator_verdict: str = "pass",
    clearance_passed: bool = True,
    measured: bool = True,
    feasible: bool = True,
    reasons: tuple[str, ...] = (),
) -> dict:
    """What one cell of the fake rig reports.

    Parameters
    ----------
    utilization : float
        The torque-speed utilization of the cell.
    clearance : float
        The minimum body clearance of the cell, in mm.
    actuator_verdict : str
        The verdict of the actuator report.
    clearance_passed : bool
        The verdict of the clearance report.
    measured : bool
        False when the cell carries no checked body pair at all.
    feasible : bool
        The feasibility of the extended kinematic report.
    reasons : tuple[str, ...]
        The rejection reasons of the extended kinematic report.

    Returns
    -------
    dict
        The plan of the cell.
    """
    return {
        "utilization": float(utilization),
        "clearance": float(clearance),
        "actuator_verdict": str(actuator_verdict),
        "clearance_passed": bool(clearance_passed),
        "measured": bool(measured),
        "feasible": bool(feasible),
        "reasons": tuple(reasons),
    }


@dataclass(frozen=True)
class _FakeKinematics:
    """The stand-in for the extended kinematic report of a cell.

    Attributes
    ----------
    feasible : bool
        The feasibility of the report.
    rejection_reasons : tuple[str, ...]
        The names of the violated terms.
    """

    feasible: bool
    rejection_reasons: tuple[str, ...]


def _cycle_kinematics(count: int) -> CycleKinematics:
    """A benign kinematic block of a fake actuator report.

    Parameters
    ----------
    count : int
        The number of samples of the cycle.

    Returns
    -------
    CycleKinematics
        The kinematic block.
    """
    return CycleKinematics(
        valid=np.ones(count, dtype=bool),
        q_rad=np.zeros((count, 2)),
        q_dot_rad_s=np.zeros((count, 2)),
        jacobian_m_rad=np.zeros((count, 2, 2)),
        a_matrix=np.zeros((count, 2, 2)),
        b_matrix=np.zeros((count, 2, 2)),
        knee_e_mm=np.zeros((count, 2)),
        knee_f_mm=np.zeros((count, 2)),
        foot_p_mm=np.zeros((count, 2)),
        toe_t_mm=np.zeros((count, 2)),
        det_a=np.ones(count),
        det_b_normalized=np.ones(count),
    )


def _actuator_report(
    params,
    cycle,
    load_cases,
    specs,
    config,
    plan: dict,
) -> ActuatorEvalReport:
    """The fake actuator report of one cell.

    Parameters
    ----------
    params : ExtendedLinkParams
        The candidate under test.
    cycle : WalkingCycle
        The cycle of the cell.
    load_cases : tuple[AssumedLoadCase, ...]
        The load cases of the scenario.
    specs : ActuatorSpecs
        The datasheet of the scenario.
    config : ActuatorEvalConfig
        The effective actuator configuration of the cell.
    plan : dict
        The plan of the cell.

    Returns
    -------
    ActuatorEvalReport
        The report.
    """
    utilization = float(plan["utilization"])
    case = ActuatorCaseReport(
        load_case=load_cases[0],
        verdict=plan["actuator_verdict"],
        torque_nm=np.zeros((cycle.n_samples, 2)),
        available_torque_nm=np.zeros((cycle.n_samples, 2)),
        rms_torque_nm=np.zeros(2),
        static_torque_nm=None,
        max_speed_rad_s=np.zeros(2),
        torque_speed_utilization=np.array([utilization, utilization]),
        speed_utilization=np.zeros(2),
        continuous_utilization=np.zeros(2),
        findings=(),
    )
    return ActuatorEvalReport(
        params=params,
        cycle=cycle,
        actuator_specs=specs,
        working_mode=config.working_mode,
        left_branch_convention="extended_target_T",
        status="completed",
        verdict=plan["actuator_verdict"],
        kinematics=_cycle_kinematics(cycle.n_samples),
        case_reports=(case,),
        findings=(),
    )


def _clearance_report(params, cycle, config, plan: dict) -> ClearanceReport:
    """The fake clearance report of one cell.

    Parameters
    ----------
    params : ExtendedLinkParams
        The candidate under test.
    cycle : WalkingCycle
        The cycle of the cell.
    config : ClearanceConfig
        The effective clearance configuration of the cell.
    plan : dict
        The plan of the cell.

    Returns
    -------
    ClearanceReport
        The report.
    """
    if not plan["measured"]:
        return ClearanceReport(
            params=params,
            cycle=cycle,
            working_mode=config.working_mode,
            left_branch_convention="extended_target_T",
            status="completed",
            min_clearance_mm=math.inf,
            closest_pair=None,
            worst_time_s=None,
            worst_sample_index=None,
            worst_phase=None,
            witness_points_mm=None,
            pair_summaries=(),
            hinge_summaries=(),
            findings=(),
        )
    value = float(plan["clearance"])
    pair = PairClearance(
        pair=("dist_L", "prox_R"),
        checked=True,
        passed=bool(plan["clearance_passed"]),
        min_clearance_mm=value,
        axial_gap_mm=0.0,
        worst_sample_index=0,
        witness_points_mm=(np.zeros(2), np.ones(2)),
    )
    return ClearanceReport(
        params=params,
        cycle=cycle,
        working_mode=config.working_mode,
        left_branch_convention="extended_target_T",
        status="completed",
        min_clearance_mm=value,
        closest_pair=("dist_L", "prox_R"),
        worst_time_s=0.0,
        worst_sample_index=0,
        worst_phase="early_stance",
        witness_points_mm=(np.zeros(2), np.ones(2)),
        pair_summaries=(pair,),
        hinge_summaries=(),
        findings=(),
    )


class _Rig:
    """The four monkeypatched operations, with a plan per cell.

    The plan of a cell is attached to the cycle of that cell, so the fake
    actuator and clearance calls know what to report without having to
    recognise the candidate.
    """

    def __init__(self, monkeypatch, plans: list[dict]) -> None:
        """Install the four fakes.

        Parameters
        ----------
        monkeypatch : pytest.MonkeyPatch
            The patch fixture.
        plans : list[dict]
            The plans, in the order the cells are evaluated.
        """
        self.plans = list(plans)
        self.calls: list[tuple[str, object]] = []
        self.cycles: list[object] = []
        self.actuator_configs: list[object] = []
        self.clearance_configs: list[object] = []
        self.extended_paths: list[object] = []
        self.extended_kwargs: list[dict] = []
        self.kinematics: dict[int, _FakeKinematics] = {}
        self._by_cycle: dict[object, dict] = {}
        self._by_path: dict[int, object] = {}
        monkeypatch.setattr(comparator, "generate_walking_cycle", self._gait)
        monkeypatch.setattr(comparator, "evaluate_extended_design", self._extended)
        monkeypatch.setattr(
            comparator, "evaluate_actuator_requirements", self._actuator
        )
        monkeypatch.setattr(comparator, "check_physical_clearance", self._clearance)

    def _gait(self, gait_config, mount=None):
        """The fake gait generator.

        Parameters
        ----------
        gait_config : GaitConfig
            The configuration of the scenario.
        mount : MotorMount or None
            The mount of the candidate.

        Returns
        -------
        WalkingCycle
            A fresh cycle.
        """
        plan = self.plans.pop(0)
        cycle = _real_generate_walking_cycle(gait_config, mount=mount)
        self.cycles.append(cycle)
        self._by_cycle[cycle] = plan
        self._by_path[id(cycle.task_path)] = cycle
        self.calls.append(("gait", cycle))
        return cycle

    def _extended(self, params, path, config, **kwargs):
        """The fake extended kinematic evaluator.

        Parameters
        ----------
        params : ExtendedLinkParams
            The candidate under test.
        path : TaskPath
            The task path of the cell.
        config : EvalConfig
            The evaluation configuration of the candidate.
        **kwargs
            The box, the mount, and the slide flag.

        Returns
        -------
        _FakeKinematics
            The stand-in report.
        """
        cycle = self._by_path[id(path)]
        plan = self._by_cycle[cycle]
        self.calls.append(("extended", cycle))
        self.extended_paths.append(path)
        self.extended_kwargs.append(dict(kwargs))
        report = _FakeKinematics(
            feasible=bool(plan["feasible"]),
            rejection_reasons=tuple(plan["reasons"]),
        )
        self.kinematics[id(cycle)] = report
        return report

    def _actuator(self, params, cycle, load_cases, actuator_specs, config=None):
        """The fake actuator evaluator.

        Parameters
        ----------
        params : ExtendedLinkParams
            The candidate under test.
        cycle : WalkingCycle
            The cycle of the cell.
        load_cases : tuple[AssumedLoadCase, ...]
            The load cases of the scenario.
        actuator_specs : ActuatorSpecs
            The datasheet of the scenario.
        config : ActuatorEvalConfig or None
            The effective actuator configuration.

        Returns
        -------
        ActuatorEvalReport
            The report.
        """
        plan = self._by_cycle[cycle]
        self.calls.append(("actuator", cycle))
        self.actuator_configs.append(config)
        return _actuator_report(params, cycle, load_cases, actuator_specs, config, plan)

    def _clearance(self, params, cycle, geometry, config=None):
        """The fake clearance evaluator.

        Parameters
        ----------
        params : ExtendedLinkParams
            The candidate under test.
        cycle : WalkingCycle
            The cycle of the cell.
        geometry : PhysicalLegGeometry
            The geometry of the scenario.
        config : ClearanceConfig or None
            The effective clearance configuration.

        Returns
        -------
        ClearanceReport
            The report.
        """
        plan = self._by_cycle[cycle]
        self.calls.append(("clearance", cycle))
        self.clearance_configs.append(config)
        return _clearance_report(params, cycle, config, plan)


def _baseline_plans(designs, scenarios) -> list[dict]:
    """The plans of the baseline fixture.

    Parameters
    ----------
    designs : Sequence[CandidateDesign]
        The candidates.
    scenarios : Sequence[EvaluationScenario]
        The scenarios.

    Returns
    -------
    list[dict]
        The plans, design-major and then scenario-major.
    """
    plans: list[dict] = []
    for design in designs:
        for _scenario_item in scenarios:
            if design.name == "Short":
                plans.append(_plan(utilization=0.96, clearance=0.8))
            else:
                plans.append(_plan(utilization=0.71, clearance=5.4))
    return plans


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------


def test_orchestrates_every_real_cell_on_one_cycle(monkeypatch) -> None:
    """Every cell runs the four operations once, in the documented order."""
    designs = [SHORT, LONG]
    scenarios = _scenarios("walk", "stair", "stand")
    rig = _Rig(monkeypatch, _baseline_plans(designs, scenarios))

    report = comparator.compare_candidate_designs(designs, scenarios)

    kinds = [kind for kind, _cycle in rig.calls]
    assert kinds == ["gait", "extended", "actuator", "clearance"] * 6

    expected = [(design.name, item.name) for design in designs for item in scenarios]
    assert [(cell.candidate_name, cell.scenario_name) for cell in report.cells] == expected

    for index, cell in enumerate(report.cells):
        cycle = rig.cycles[index]
        assert cell.cycle is cycle
        assert cell.kinematics is rig.kinematics[id(cycle)]
        assert cell.actuator.cycle is cycle
        assert cell.clearance.cycle is cycle
        assert rig.extended_paths[index] is cycle.task_path
        assert rig.actuator_configs[index].mode == MODE_O
        assert rig.clearance_configs[index].mode == MODE_O

    assert report.candidates[0].cells[0].total_length_mm == pytest.approx(300.0)
    assert report.candidates[1].cells[0].total_length_mm == pytest.approx(310.0)


def test_total_length_rank_and_structured_tradeoff(monkeypatch) -> None:
    """The baseline report ranks by length and states one structured trade-off."""
    designs = [SHORT, LONG]
    scenarios = _scenarios("walk", "stair", "stand")
    _Rig(monkeypatch, _baseline_plans(designs, scenarios))

    report = comparator.compare_candidate_designs(designs, scenarios)

    short = report.candidates[0]
    long_ = report.candidates[1]
    assert short.tier == "pass"
    assert long_.tier == "pass"
    assert short.rank == 1
    assert long_.rank == 2
    assert report.ranked_design_names == ("Short", "Long")
    assert report.ranking_key == "total_length"

    assert len(report.tradeoffs) == 1
    reason = report.tradeoffs[0]
    assert reason.candidate_name == "Long"
    assert reason.reference_name == "Short"
    assert reason.length_delta_mm == pytest.approx(10.0)
    assert reason.scenario_names == ("walk", "stair", "stand")
    assert reason.message == (
        "Long is 10.0 mm longer than Short but improves minimum body clearance "
        "from 0.8 mm to 5.4 mm and reduces worst actuator utilization from "
        "96.0% to 71.0% across 3 scenarios."
    )

    metrics = {delta.metric: delta for delta in reason.metric_deltas}
    clearance = metrics["clearance_mm"]
    assert clearance.before == pytest.approx(0.8)
    assert clearance.after == pytest.approx(5.4)
    assert clearance.unit == "mm"
    assert clearance.direction == "increase"
    assert clearance.scenario_name is None

    utilization = metrics["actuator_utilization"]
    assert utilization.before == pytest.approx(0.96)
    assert utilization.after == pytest.approx(0.71)
    assert utilization.unit == "fraction"
    assert utilization.direction == "decrease"
    assert utilization.scenario_name is None

    assert max(0.0, 1.0 - short.worst_actuator_utilization) == pytest.approx(0.04)
    assert max(0.0, 1.0 - long_.worst_actuator_utilization) == pytest.approx(0.29)


def test_margin_and_clearance_ranking(monkeypatch) -> None:
    """The longer design wins on margin and on clearance."""
    designs = [SHORT, LONG]
    scenarios = _scenarios("walk", "stair", "stand")

    _Rig(monkeypatch, _baseline_plans(designs, scenarios))
    report = comparator.compare_candidate_designs(
        designs, ComparisonScenarios(tuple(scenarios), ranking_key="actuator_margin")
    )
    assert report.ranked_design_names == ("Long", "Short")
    assert report.candidates[0].rank == 2
    assert report.candidates[1].rank == 1

    _Rig(monkeypatch, _baseline_plans(designs, scenarios))
    report = comparator.compare_candidate_designs(
        designs, ComparisonScenarios(tuple(scenarios), ranking_key="clearance")
    )
    assert report.ranked_design_names == ("Long", "Short")

    _Rig(monkeypatch, _baseline_plans(designs, scenarios))
    report = comparator.compare_candidate_designs(designs, scenarios)
    assert report.ranking_key == "total_length"
    assert report.ranked_design_names == ("Short", "Long")


def test_incomplete_motor_case_is_visible_unranked(monkeypatch) -> None:
    """A missing motor specification unranks a design without hiding it."""
    designs = [SHORT, LONG]
    scenarios = _scenarios("walk", "stair", "stand")
    incomplete = CandidateDesign(
        "Incomplete", ExtendedLinkParams.from_symmetric(100.0, 92.0, 60.0)
    )
    designs = [*designs, incomplete]

    plans = _baseline_plans(designs[:2], scenarios)
    plans.append(_plan(utilization=0.5, clearance=2.0))
    plans.append(_plan(utilization=0.5, clearance=2.0, actuator_verdict="not_verified"))
    plans.append(_plan(utilization=0.5, clearance=2.0))
    _Rig(monkeypatch, plans)

    report = comparator.compare_candidate_designs(designs, scenarios)

    entry = report.candidates[2]
    assert entry.design.name == "Incomplete"
    assert [cell.verdict for cell in entry.cells] == ["pass", "not_verified", "pass"]
    assert entry.tier == "not_verified"
    assert entry.rank is None
    assert "Incomplete" not in report.ranked_design_names
    assert all(
        "Incomplete" not in (reason.candidate_name, reason.reference_name)
        for reason in report.tradeoffs
    )


def test_known_failure_is_unranked_and_precedes_missing_specs(monkeypatch) -> None:
    """A known failure outranks a missing specification in the tier."""
    designs = [SHORT, LONG]
    scenarios = _scenarios("walk", "stair", "stand")
    broken = CandidateDesign(
        "Broken", ExtendedLinkParams.from_symmetric(100.0, 88.0, 60.0)
    )
    designs = [*designs, broken]

    plans = _baseline_plans(designs[:2], scenarios)
    plans.append(_plan(utilization=0.5, clearance=2.0, actuator_verdict="fail"))
    plans.append(_plan(utilization=0.5, clearance=2.0, actuator_verdict="not_verified"))
    plans.append(_plan(utilization=0.5, clearance=2.0))
    _Rig(monkeypatch, plans)

    report = comparator.compare_candidate_designs(designs, scenarios)

    entry = report.candidates[2]
    assert entry.design.name == "Broken"
    assert [cell.verdict for cell in entry.cells] == ["fail", "not_verified", "pass"]
    assert entry.tier == "fail"
    assert entry.rank is None
    assert "Broken" not in report.ranked_design_names
    assert report.ranked_design_names == ("Short", "Long")


def test_every_failure_source_fails_the_cell(monkeypatch) -> None:
    """Kinematics, actuator, and clearance each fail a cell on their own."""
    scenario = _scenario("walk")
    design = SHORT

    rig = _Rig(
        monkeypatch,
        [_plan(utilization=0.2, clearance=3.0, feasible=False, reasons=("ground",))],
    )
    report = comparator.compare_candidate_designs([design], [scenario])
    cell = report.cells[0]
    assert cell.verdict == "fail"
    assert cell.actuator.verdict == "pass"
    assert cell.clearance.passed
    assert any(finding.startswith("kinematics:") for finding in cell.findings)
    assert any("ground" in finding for finding in cell.findings)
    assert not any(finding.startswith("actuator:") for finding in cell.findings)
    assert report.candidates[0].tier == "fail"
    assert report.candidates[0].rank is None

    rig = _Rig(
        monkeypatch,
        [_plan(utilization=0.2, clearance=3.0, actuator_verdict="fail")],
    )
    report = comparator.compare_candidate_designs([design], [scenario])
    cell = report.cells[0]
    assert cell.verdict == "fail"
    assert cell.kinematics.feasible
    assert cell.clearance.passed

    rig = _Rig(
        monkeypatch,
        [_plan(utilization=0.2, clearance=3.0, clearance_passed=False)],
    )
    report = comparator.compare_candidate_designs([design], [scenario])
    cell = report.cells[0]
    assert cell.verdict == "fail"
    assert cell.kinematics.feasible
    assert cell.actuator.verdict == "pass"
    assert not cell.clearance.passed


def test_ranking_tie_breaks(monkeypatch) -> None:
    """Equal keys fall back on the length and then on the name."""
    scenarios = _scenarios("walk")

    alpha = CandidateDesign(
        "Alpha", ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
    )
    zeta = CandidateDesign(
        "Zeta", ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
    )
    # The input order is reversed, so the name tie-break cannot pass by
    # accident.
    _Rig(monkeypatch, [_plan(utilization=0.5, clearance=2.0), _plan(utilization=0.5, clearance=2.0)])
    report = comparator.compare_candidate_designs([zeta, alpha], scenarios)
    assert report.ranked_design_names == ("Alpha", "Zeta")

    short_tie = CandidateDesign(
        "ShortTie", ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
    )
    long_tie = CandidateDesign(
        "LongTie", ExtendedLinkParams(d=100.0, a_l=95.0, b_l=60.0, a_r=95.0, b_r=60.0)
    )
    _Rig(monkeypatch, [_plan(utilization=0.5, clearance=2.0), _plan(utilization=0.5, clearance=2.0)])
    report = comparator.compare_candidate_designs(
        [long_tie, short_tie],
        ComparisonScenarios(tuple(scenarios), ranking_key="actuator_margin"),
    )
    assert report.ranked_design_names == ("ShortTie", "LongTie")

    _Rig(monkeypatch, [_plan(utilization=0.5, clearance=2.0), _plan(utilization=0.5, clearance=2.0)])
    report = comparator.compare_candidate_designs(
        [long_tie, short_tie],
        ComparisonScenarios(tuple(scenarios), ranking_key="clearance"),
    )
    assert report.ranked_design_names == ("ShortTie", "LongTie")


def test_clearance_rank_requires_measurements(monkeypatch) -> None:
    """A clearance ranking refuses a cell without a measured body pair."""
    scenario = _scenario("walk")

    _Rig(monkeypatch, [_plan(utilization=0.5, clearance=1.0, measured=False)])
    with pytest.raises(ValueError):
        comparator.compare_candidate_designs(
            [SHORT],
            ComparisonScenarios((scenario,), ranking_key="clearance"),
        )

    _Rig(monkeypatch, [_plan(utilization=0.5, clearance=1.0, measured=False)])
    report = comparator.compare_candidate_designs([SHORT], (scenario,))
    assert report.candidates[0].tier == "pass"
    assert report.candidates[0].minimum_clearance_mm == math.inf
    assert report.candidates[0].cells[0].min_clearance_mm == math.inf


def test_tradeoff_requires_a_real_benefit(monkeypatch) -> None:
    """Only a measured benefit produces a trade-off."""
    scenarios = _scenarios("walk")
    shorter = CandidateDesign(
        "Shorter", ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
    )
    longer = CandidateDesign(
        "Longer", ExtendedLinkParams(d=100.0, a_l=95.0, b_l=60.0, a_r=95.0, b_r=60.0)
    )

    # No benefit at all: the longer design is worse in both metrics.
    _Rig(
        monkeypatch,
        [_plan(utilization=0.5, clearance=4.0), _plan(utilization=0.9, clearance=1.0)],
    )
    report = comparator.compare_candidate_designs([shorter, longer], scenarios)
    assert report.tradeoffs == ()

    # Only the clearance improves.
    _Rig(
        monkeypatch,
        [_plan(utilization=0.5, clearance=1.0), _plan(utilization=0.5, clearance=4.0)],
    )
    report = comparator.compare_candidate_designs([shorter, longer], scenarios)
    assert len(report.tradeoffs) == 1
    metrics = [delta.metric for delta in report.tradeoffs[0].metric_deltas]
    assert metrics == ["clearance_mm"]

    # Only the utilization improves.
    _Rig(
        monkeypatch,
        [_plan(utilization=0.9, clearance=1.0), _plan(utilization=0.5, clearance=1.0)],
    )
    report = comparator.compare_candidate_designs([shorter, longer], scenarios)
    assert len(report.tradeoffs) == 1
    metrics = [delta.metric for delta in report.tradeoffs[0].metric_deltas]
    assert metrics == ["actuator_utilization"]

    # An unverified longer design never claims an improvement.
    _Rig(
        monkeypatch,
        [
            _plan(utilization=0.9, clearance=1.0),
            _plan(utilization=0.5, clearance=4.0, actuator_verdict="not_verified"),
        ],
    )
    report = comparator.compare_candidate_designs([shorter, longer], scenarios)
    assert report.tradeoffs == ()
    assert report.candidates[1].tier == "not_verified"


def test_mount_box_contract_and_no_clamping(monkeypatch) -> None:
    """A one-sided pair, a spacing mismatch, and an outside pivot are refused."""
    box = PackagingBox(250.0, 250.0, 5.0)
    mount = MotorMount((10.0, 210.0), (190.0, 210.0))

    with pytest.raises(ValueError):
        CandidateDesign(
            "OneSided",
            ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0),
            mount=mount,
        )
    with pytest.raises(ValueError):
        CandidateDesign(
            "OneSided",
            ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0),
            box=box,
        )
    with pytest.raises(ValueError):
        CandidateDesign(
            "Mismatch",
            ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0),
            mount=mount,
            box=box,
        )

    outside = MotorMount((2.0, 210.0), (190.0, 210.0))
    spacing = outside.distance
    design = CandidateDesign(
        "Outside",
        ExtendedLinkParams(d=spacing, a_l=90.0, b_l=60.0, a_r=90.0, b_r=60.0),
        mount=outside,
        box=box,
    )
    scenario = _scenario("walk")
    rig = _Rig(monkeypatch, [_plan(utilization=0.2, clearance=3.0)])

    report = comparator.compare_candidate_designs([design], [scenario])

    cell = report.cells[0]
    assert cell.kinematics is None
    assert cell.verdict == "fail"
    assert report.candidates[0].tier == "fail"
    assert report.candidates[0].rank is None
    assert any(finding.startswith("kinematics:") for finding in cell.findings)
    assert not any(kind == "extended" for kind, _cycle in rig.calls)


def test_mode_mismatch_fails_before_evaluation(monkeypatch) -> None:
    """A scenario that asks for another mode stops the run before any cell."""
    scenario = _scenario("walk", actuator_config=ActuatorEvalConfig(mode=MODE_X))
    rig = _Rig(monkeypatch, [_plan(), _plan()])

    with pytest.raises(ValueError):
        comparator.compare_candidate_designs([SHORT], [scenario])
    assert rig.calls == []

    other = _scenario("walk", clearance_config=ClearanceConfig(mode=MODE_X))
    rig = _Rig(monkeypatch, [_plan(), _plan()])
    with pytest.raises(ValueError):
        comparator.compare_candidate_designs([SHORT], [other])
    assert rig.calls == []


def test_headless_modules_have_no_qt_imports() -> None:
    """The headless modules load without a single Qt module."""
    environment = dict(os.environ)
    parts = [str(SRC_DIR)]
    existing = environment.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    environment["PYTHONPATH"] = os.pathsep.join(parts)
    for name in (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "QT_QPA_PLATFORM",
        "QT_API",
        "XDG_SESSION_TYPE",
    ):
        environment.pop(name, None)

    script = (
        "import sys\n"
        "import five_bar.leg_types\n"
        "import five_bar.gait\n"
        "import five_bar.actuators\n"
        "import five_bar.clearance\n"
        "import five_bar.comparator\n"
        "bad = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name.startswith('PySide6') or name.startswith('Qt')\n"
        ")\n"
        "print(bad)\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(SRC_DIR.parent),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.strip() == "[]"


def test_real_comparison_smoke_without_optimizer() -> None:
    """One real design against one real scenario, with no optimizer involved."""
    gait = GAIT
    config = EvalConfig(
        mode=MODE_O,
        d_bounds=(50.0, 150.0),
        a_bounds=(50.0, 150.0),
        b_bounds=(30.0, 100.0),
        sample_spacing_mm=2.0,
        mu1_min=0.0,
        mu2_min=0.0,
        max_step_deg=180.0,
    )
    scenario = EvaluationScenario(
        name="real",
        gait_config=gait,
        load_cases=(AssumedLoadCase("unloaded", (0.0, 0.0)),),
        actuator_specs=ActuatorSpecs.symmetric(
            ActuatorSpec(1000.0, 1000.0, 1000.0, 1000.0, 1000.0)
        ),
        geometry=PhysicalLegGeometry(links=LINKS),
        actuator_config=ActuatorEvalConfig(mode=MODE_O),
        clearance_config=ClearanceConfig(
            mode=MODE_O, min_clearance_mm=0.0, min_hinge_angle_rad=0.0
        ),
    )
    design = CandidateDesign(
        "Short", ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0), eval_config=config
    )

    report = comparator.compare_candidate_designs([design], [scenario])

    assert len(report.cells) == 1
    cell = report.cells[0]
    assert report.candidates[0].tier == "pass"
    assert report.candidates[0].rank == 1
    assert report.ranked_design_names == ("Short",)
    assert cell.kinematics is not None
    assert cell.kinematics.feasible
    assert cell.actuator.verdict == "pass"
    assert cell.clearance.passed
    assert cell.cycle.n_samples == 20
    assert cell.actuator.cycle is cell.cycle
    assert cell.total_length_mm == pytest.approx(300.0)
    assert math.isfinite(cell.worst_actuator_utilization)
    assert math.isfinite(cell.min_clearance_mm)

"""Task 09 headless gates: the sampled 2.5D physical-clearance evaluation.

Every gate of ``tasks/task_09_physical_clearance.md`` lives here. The module
under test imports no Qt, so the whole file runs headless.

The numerical gates use ``rtol=0`` and the stated absolute tolerance: 1e-9
for coordinates and clearances, and 1e-12 for angles. Expressions such as
``pi`` and ``sqrt`` are evaluated in the test rather than replaced by
rounded decimal constants, and the decimal values of the task file are only
used as readable approximations.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import five_bar
from five_bar.clearance import (
    _circle_box_metric,
    _segment_segment_distance,
    check_physical_clearance,
)
from five_bar.extended import ExtendedLinkParams, extended_ik
from five_bar.leg_types import (
    BoxSpec,
    CapsuleSpec,
    CircleSpec,
    ClearanceConfig,
    GaitConfig,
    JointCircleGeometry,
    LinkGeometry,
    MotorCanGeometry,
    PhysicalLegGeometry,
    WalkingCycle,
    ZSpan,
)
from five_bar.types import MODE_O, TaskPath

#: The directory that holds the package, so a subprocess can import it.
SRC_DIR = Path(five_bar.__file__).resolve().parent.parent

#: The number of samples of every synthetic cycle.
COUNT = 20

#: The square root of eleven, the constant of the symmetric fixture.
SQRT11 = math.sqrt(11.0)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def repeated_cycle(
    point: np.ndarray,
    *,
    override_index: int | None = None,
    override_point: tuple[float, float] | None = None,
) -> WalkingCycle:
    """Build a synthetic cycle of repeated exact poses.

    The cycle carries the Task 07 base gait configuration, a closed task
    path with the same twenty positions, zero velocity and zero
    acceleration, and a resolved stride centre of 50 mm. There is no
    mount.

    Parameters
    ----------
    point : (2,) float64
        The repeated active target, in mm.
    override_index : int or None
        The sample whose target is replaced.
    override_point : tuple[float, float] or None
        The replacement target, in mm.

    Returns
    -------
    WalkingCycle
        The synthetic cycle.
    """
    config = GaitConfig(
        ride_height_mm=120,
        stance_travel_mm=20,
        swing_clearance_mm=10,
        cycle_period_s=2,
        duty_factor=0.6,
        stride_center_x_mm=50,
        n_samples=COUNT,
    )
    positions = np.tile(np.asarray(point, dtype=np.float64), (COUNT, 1))
    if override_index is not None and override_point is not None:
        positions[override_index] = np.asarray(override_point, dtype=np.float64)

    phases = np.array(
        ["early_stance"] * 4
        + ["mid_stance"] * 4
        + ["late_stance"] * 4
        + ["swing"] * 8,
        dtype="<U12",
    )
    task_path = TaskPath(points=positions, name="synthetic_cycle", closed=True)

    return WalkingCycle(
        config=config,
        task_path=task_path,
        t_s=0.1 * np.arange(COUNT, dtype=np.float64),
        p_mm=positions,
        v_mm_s=np.zeros((COUNT, 2), dtype=np.float64),
        a_mm_s2=np.zeros((COUNT, 2), dtype=np.float64),
        is_stance=np.arange(COUNT) < 12,
        phase_name=phases,
        stride_center_x_mm=50.0,
        mount=None,
    )


#: The symmetric design of the exact zero-toe fixture.
BASE_PARAMS = ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)

#: The repeated target of the symmetric fixture.
BASE_P = np.array([50.0, -90.0 - 10.0 * SQRT11])

#: The synthetic cycle of the symmetric fixture.
BASE_CYCLE = repeated_cycle(BASE_P)

#: The single Z layer of every part of the fixture.
SPAN = ZSpan(0.0, 4.0)

#: The link dimensions of the fixture.
LINKS = LinkGeometry(
    prox_l=CapsuleSpec(5.0, SPAN),
    dist_l=CapsuleSpec(3.0, SPAN),
    prox_r=CapsuleSpec(5.0, SPAN),
    dist_r=CapsuleSpec(3.0, SPAN),
    toe=CapsuleSpec(3.0, SPAN),
)

#: The geometry of the fixture: the four links and nothing else.
BASE_GEOMETRY = PhysicalLegGeometry(links=LINKS)

#: The evaluation configuration of the fixture: every threshold is open.
BASE_CONFIG = ClearanceConfig(
    mode=MODE_O,
    min_clearance_mm=0.0,
    axial_clearance_mm=0.0,
    min_hinge_angle_rad=0.0,
)

#: The asymmetric design with a rigid toe.
TOE_PARAMS = ExtendedLinkParams(
    d=100,
    a_l=90,
    b_l=60,
    a_r=80,
    b_r=50,
    toe_length_mm=30,
    toe_angle_deg=20,
)

#: The repeated target of the toe fixture.
TOE_T = np.array([87.58843039402134, -104.53135561263814])

#: The synthetic cycle of the toe fixture.
TOE_CYCLE = repeated_cycle(TOE_T)

#: The motor cans of the motor fixture.
MOTORS = MotorCanGeometry(CircleSpec(10, SPAN), CircleSpec(10, SPAN))

#: The bolt heads of the bolt fixture.
BOLTS = JointCircleGeometry(
    CircleSpec(100, SPAN),
    CircleSpec(1, SPAN),
    CircleSpec(1, SPAN),
    CircleSpec(1, SPAN),
    CircleSpec(1, SPAN),
)


def _values(report) -> dict[tuple[str, str], float]:
    """The clearance of every pair summary of a report.

    Parameters
    ----------
    report : ClearanceReport
        The evaluated report.

    Returns
    -------
    dict[tuple[str, str], float]
        The minimum clearance of every pair, keyed by the pair.
    """
    return {summary.pair: summary.min_clearance_mm for summary in report.pair_summaries}


def _summary(report, pair: tuple[str, str]):
    """The summary of one pair.

    Parameters
    ----------
    report : ClearanceReport
        The evaluated report.
    pair : tuple[str, str]
        The pair, with the two names in lexical order.

    Returns
    -------
    PairClearance
        The summary of the pair.
    """
    for summary in report.pair_summaries:
        if summary.pair == pair:
            return summary
    raise AssertionError(f"the pair {pair} is not in the report")


# --------------------------------------------------------------------------
# Primitive and report mechanics
# --------------------------------------------------------------------------


def test_parallel_segment_tie_uses_segment_parameters() -> None:
    """Two parallel segments with an overlap tie on their parameters."""
    closest = _segment_segment_distance(
        (0.0, 0.0), (10.0, 0.0), (4.0, 3.0), (6.0, 3.0)
    )

    assert closest.distance == pytest.approx(3.0, abs=1e-9)
    assert closest.s == pytest.approx(0.4, abs=1e-9)
    assert closest.t == pytest.approx(0.0, abs=1e-9)
    assert closest.point_a == pytest.approx([4.0, 0.0], abs=1e-9)
    assert closest.point_b == pytest.approx([4.0, 3.0], abs=1e-9)


def test_crossing_segments_have_zero_distance() -> None:
    """Two crossing segments touch, and the metric never turns negative."""
    closest = _segment_segment_distance(
        (0.0, 0.0), (10.0, 0.0), (5.0, -5.0), (5.0, 5.0)
    )

    assert closest.distance == pytest.approx(0.0, abs=1e-9)
    assert closest.distance >= 0.0


def test_circle_box_signed_metric_covers_outside_and_inside() -> None:
    """A circle outside the box and a circle inside the box."""
    outside, _, _ = _circle_box_metric((4.0, 0.0), 1.0, (0.0, 0.0), (4.0, 4.0))
    inside, _, _ = _circle_box_metric((0.0, 0.0), 1.0, (0.0, 0.0), (4.0, 4.0))

    assert outside == pytest.approx(1.0, abs=1e-9)
    assert inside == pytest.approx(-3.0, abs=1e-9)


def test_no_qt_imports() -> None:
    """The clearance module loads without a single Qt module."""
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
        "import five_bar.clearance\n"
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


# --------------------------------------------------------------------------
# Base pose, exclusions, and hinges
# --------------------------------------------------------------------------


def test_zero_toe_cross_link_minima() -> None:
    """The cross-link minima of the base pose."""
    ik = extended_ik(BASE_PARAMS, BASE_CYCLE.p_mm, MODE_O)
    foot = np.asarray(ik["P"], dtype=np.float64)[0]
    knee_e = np.asarray(ik["E"], dtype=np.float64)[0]
    knee_f = np.asarray(ik["F"], dtype=np.float64)[0]

    assert np.linalg.norm(foot - knee_e) == pytest.approx(60.0, abs=1e-9)
    assert np.linalg.norm(foot - knee_f) == pytest.approx(60.0, abs=1e-9)

    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, BASE_GEOMETRY, BASE_CONFIG
    )
    values = _values(report)

    assert values[("prox_L", "prox_R")] == pytest.approx(90.0, abs=1e-9)
    assert values[("dist_R", "prox_L")] == pytest.approx(52.0, abs=1e-9)
    assert values[("dist_L", "prox_R")] == pytest.approx(52.0, abs=1e-9)
    assert report.min_clearance_mm == pytest.approx(52.0, abs=1e-9)
    assert report.closest_pair == ("dist_L", "prox_R")
    assert report.worst_sample_index == 0
    assert report.worst_time_s == pytest.approx(0.0, abs=1e-12)
    assert report.worst_phase == "early_stance"


def test_pinned_pairs_are_excluded_but_hinges_remain() -> None:
    """A pinned pair is not measured, and the hinge checks stay."""
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, BASE_GEOMETRY, BASE_CONFIG
    )
    pairs = {summary.pair for summary in report.pair_summaries}

    assert ("dist_L", "prox_L") not in pairs
    assert ("dist_L", "dist_R") not in pairs
    assert ("dist_R", "prox_R") not in pairs
    assert [hinge.hinge for hinge in report.hinge_summaries] == [
        "A",
        "B",
        "E",
        "F",
        "P",
    ]


def test_permanent_hardware_assemblies_are_excluded() -> None:
    """The hardware assemblies never measure their own interfaces."""
    geometry = PhysicalLegGeometry(
        links=LINKS,
        motor_cans=MOTORS,
        bracket=BoxSpec((50.0, 0.0), (140.0, 20.0), SPAN),
        bolt_heads=BOLTS,
        spacers=JointCircleGeometry.uniform(2.0, SPAN),
    )
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, geometry, BASE_CONFIG
    )
    pairs = {summary.pair for summary in report.pair_summaries}

    # The chassis bracket is behind its own hardware.
    for member in (
        "prox_L",
        "prox_R",
        "motor_A",
        "motor_B",
        "spacer_A",
        "spacer_B",
        "bolt_A",
        "bolt_B",
    ):
        assert ("chassis_bracket", member) not in pairs

    # Each motor can is behind its own shaft assembly.
    for member in ("spacer_A", "bolt_A", "prox_L"):
        assert ("motor_A", member) not in pairs
    for member in ("spacer_B", "bolt_B", "prox_R"):
        assert ("motor_B", member) not in pairs

    # At every joint the spacer and the bolt head exclude each other and
    # the links pinned at that joint.
    pinned = {
        "A": ("prox_L",),
        "B": ("prox_R",),
        "E": ("prox_L", "dist_L"),
        "F": ("prox_R", "dist_R"),
        "P": ("dist_L", "dist_R"),
    }
    for joint, links in pinned.items():
        assert (f"spacer_{joint}", f"bolt_{joint}") not in pairs
        for link in links:
            assert (f"spacer_{joint}", link) not in pairs
            assert (f"bolt_{joint}", link) not in pairs

    # A pin exclusion never reaches an unrelated part.
    assert ("bolt_A", "dist_L") in pairs
    assert ("bolt_E", "prox_R") in pairs
    assert ("bolt_E", "dist_R") in pairs


def test_base_hinge_angles_match_closed_forms() -> None:
    """The folding angles of the base pose."""
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, BASE_GEOMETRY, BASE_CONFIG
    )
    angles = {hinge.hinge: hinge.min_angle_rad for hinge in report.hinge_summaries}

    assert angles["A"] == pytest.approx(math.pi / 2, abs=1e-12)
    assert angles["B"] == pytest.approx(math.pi / 2, abs=1e-12)
    assert angles["E"] == pytest.approx(math.acos(-SQRT11 / 6.0), abs=1e-12)
    assert angles["F"] == pytest.approx(math.acos(-SQRT11 / 6.0), abs=1e-12)
    assert angles["P"] == pytest.approx(math.acos(-7.0 / 18.0), abs=1e-12)


def test_report_carries_design_cycle_and_branch_convention() -> None:
    """The report names its design, its cycle, and its branch convention."""
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, BASE_GEOMETRY, BASE_CONFIG
    )

    assert report.params is BASE_PARAMS
    assert report.cycle is BASE_CYCLE
    assert report.working_mode == MODE_O
    assert report.left_branch_convention == "extended_target_T"


def test_hinge_failure_does_not_change_body_minimum() -> None:
    """A failing hinge changes the verdict, not the body minimum."""
    config = replace(BASE_CONFIG, min_hinge_angle_rad=math.radians(100.0))
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, BASE_GEOMETRY, config
    )
    hinges = {hinge.hinge: hinge.passed for hinge in report.hinge_summaries}

    assert hinges["A"] is False
    assert hinges["B"] is False
    assert hinges["E"] is True
    assert hinges["F"] is True
    assert hinges["P"] is True
    assert report.passed is False
    assert report.min_clearance_mm == pytest.approx(52.0, abs=1e-9)


# --------------------------------------------------------------------------
# Motors, bolts, and Z activation
# --------------------------------------------------------------------------


def test_motor_clearance_and_left_tie_witnesses() -> None:
    """The motor cans, and the witnesses of the left motor pair."""
    geometry = PhysicalLegGeometry(links=LINKS, motor_cans=MOTORS)
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, geometry, BASE_CONFIG
    )

    assert _summary(report, ("dist_L", "motor_A")).min_clearance_mm == pytest.approx(
        77.0, abs=1e-9
    )
    assert _summary(report, ("dist_R", "motor_B")).min_clearance_mm == pytest.approx(
        77.0, abs=1e-9
    )
    assert report.min_clearance_mm == pytest.approx(52.0, abs=1e-9)
    assert report.closest_pair == ("dist_L", "prox_R")

    first, second = _summary(report, ("dist_L", "motor_A")).witness_points_mm
    assert first == pytest.approx([0.0, -87.0], abs=1e-9)
    assert second == pytest.approx([0.0, -10.0], abs=1e-9)
    assert np.linalg.norm(np.asarray(first) - np.asarray(second)) == pytest.approx(
        77.0, abs=1e-9
    )


def test_large_motor_reports_collision() -> None:
    """A motor can that swallows a link is a body collision."""
    geometry = PhysicalLegGeometry(
        links=LINKS,
        motor_cans=MotorCanGeometry(CircleSpec(100, SPAN), CircleSpec(10, SPAN)),
    )
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, geometry, BASE_CONFIG
    )

    assert _summary(report, ("dist_L", "motor_A")).min_clearance_mm == pytest.approx(
        -13.0, abs=1e-9
    )
    assert report.min_clearance_mm == pytest.approx(-13.0, abs=1e-9)
    assert report.passed is False

    finding = next(
        item for item in report.findings if item.pair == ("dist_L", "motor_A")
    )
    assert finding.code == "body_collision"
    assert "collision" in finding.message
    assert "minimum translation distance" not in finding.message


def test_axial_gap_strictly_greater_skips_motor_pair() -> None:
    """A pair outside the axial margin is skipped, not measured."""
    geometry = PhysicalLegGeometry(
        links=LINKS,
        motor_cans=MotorCanGeometry(CircleSpec(100, ZSpan(20, 24)), CircleSpec(10, SPAN)),
    )
    config = replace(BASE_CONFIG, axial_clearance_mm=5.0)
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, geometry, config
    )
    summary = _summary(report, ("dist_L", "motor_A"))

    assert summary.axial_gap_mm == pytest.approx(16.0, abs=1e-9)
    assert summary.checked is False
    assert summary.passed is None
    assert math.isnan(summary.min_clearance_mm)
    assert summary.witness_points_mm is None
    assert summary.worst_sample_index is None
    assert summary.skip_reason


def test_axial_gap_at_margin_activates_motor_pair() -> None:
    """A pair exactly at the axial margin is measured."""
    geometry = PhysicalLegGeometry(
        links=LINKS,
        motor_cans=MotorCanGeometry(CircleSpec(100, ZSpan(24, 28)), CircleSpec(10, SPAN)),
    )
    config = replace(BASE_CONFIG, axial_clearance_mm=20.0)
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, geometry, config
    )
    summary = _summary(report, ("dist_L", "motor_A"))

    assert summary.checked is True
    assert summary.min_clearance_mm == pytest.approx(-13.0, abs=1e-9)

    finding = next(
        item for item in report.findings if item.pair == ("dist_L", "motor_A")
    )
    assert finding.code == "axial_margin_failure"
    assert "collision" not in finding.message
    assert "minimum translation distance" not in finding.message


def test_nonincident_bolt_strikes_but_own_pin_is_excluded() -> None:
    """A bolt head strikes an unrelated link, and only that link."""
    geometry = PhysicalLegGeometry(links=LINKS, bolt_heads=BOLTS)
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, geometry, BASE_CONFIG
    )
    summary = _summary(report, ("bolt_A", "dist_L"))

    assert summary.checked is True
    assert summary.min_clearance_mm == pytest.approx(-13.0, abs=1e-9)

    first, second = summary.witness_points_mm
    assert first == pytest.approx([0.0, -100.0], abs=1e-9)
    assert second == pytest.approx([0.0, -87.0], abs=1e-9)

    pairs = {item.pair for item in report.pair_summaries}
    assert ("bolt_A", "prox_L") not in pairs
    assert not any(
        item.pair == ("bolt_A", "prox_L") for item in report.findings
    )


# --------------------------------------------------------------------------
# Toe, empty measurements, and failure honesty
# --------------------------------------------------------------------------


def test_asymmetric_toe_clearances_and_witnesses() -> None:
    """The asymmetric toe, its closest pair, and the foot hinge."""
    ik = extended_ik(TOE_PARAMS, TOE_CYCLE.p_mm, MODE_O)
    foot = np.asarray(ik["P"], dtype=np.float64)[0]
    assert foot == pytest.approx(
        [57.659473245049305, -106.59473245049296], abs=1e-9
    )

    report = check_physical_clearance(
        TOE_PARAMS, TOE_CYCLE, PhysicalLegGeometry(links=LINKS), BASE_CONFIG
    )
    values = _values(report)

    assert report.closest_pair == ("prox_R", "toe")
    assert report.min_clearance_mm == pytest.approx(19.49244383967649, abs=1e-9)

    first, second = _summary(report, ("prox_R", "toe")).witness_points_mm
    assert first == pytest.approx(
        [97.74273075206459, -84.46147235140207], abs=1e-9
    )
    assert second == pytest.approx(
        [88.94279194278259, -101.8544722017969], abs=1e-9
    )

    assert values[("dist_L", "prox_R")] == pytest.approx(42.0, abs=1e-9)
    assert values[("dist_R", "prox_L")] == pytest.approx(52.0, abs=1e-9)
    assert values[("prox_L", "toe")] == pytest.approx(52.0, abs=1e-9)
    assert values[("prox_L", "prox_R")] == pytest.approx(90.0, abs=1e-9)

    assert "P_toe_R" in [hinge.hinge for hinge in report.hinge_summaries]


def test_foot_pad_is_centered_at_toe_tip_not_p() -> None:
    """The foot pad sits at the toe tip, never at the foot hinge."""
    geometry = PhysicalLegGeometry(links=LINKS, foot_pad=CircleSpec(1.0, SPAN))
    report = check_physical_clearance(
        TOE_PARAMS, TOE_CYCLE, geometry, BASE_CONFIG
    )
    summary = _summary(report, ("foot_pad", "prox_R"))

    assert summary.min_clearance_mm == pytest.approx(21.49244383967649, abs=1e-9)

    first, _second = summary.witness_points_mm
    assert first == pytest.approx(
        [88.03988424360842, -103.63906114235773], abs=1e-9
    )


def test_zero_toe_foot_pad_shares_the_p_pin_hardware() -> None:
    """A zero-toe pad is bolted to P, but a toe-tip pad is not."""
    geometry = PhysicalLegGeometry(
        links=LINKS,
        foot_pad=CircleSpec(10.0, SPAN),
        bolt_heads=JointCircleGeometry.uniform(1.0, SPAN),
        spacers=JointCircleGeometry.uniform(2.0, SPAN),
    )
    zero_toe = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, geometry, BASE_CONFIG
    )
    zero_toe_pairs = {summary.pair for summary in zero_toe.pair_summaries}

    assert ("foot_pad", "spacer_P") not in zero_toe_pairs
    assert ("bolt_P", "foot_pad") not in zero_toe_pairs
    assert ("foot_pad", "spacer_E") in zero_toe_pairs

    with_toe = check_physical_clearance(TOE_PARAMS, TOE_CYCLE, geometry, BASE_CONFIG)
    with_toe_pairs = {summary.pair for summary in with_toe.pair_summaries}
    assert ("foot_pad", "spacer_P") in with_toe_pairs
    assert ("bolt_P", "foot_pad") in with_toe_pairs


def test_no_active_body_pairs_are_infinite_and_pass() -> None:
    """Without an active body pair the minimum is the identity element."""
    links = LinkGeometry(
        prox_l=CapsuleSpec(5.0, SPAN),
        dist_l=CapsuleSpec(3.0, SPAN),
        prox_r=CapsuleSpec(5.0, ZSpan(20, 24)),
        dist_r=CapsuleSpec(3.0, ZSpan(20, 24)),
        toe=CapsuleSpec(3.0, SPAN),
    )
    config = replace(BASE_CONFIG, axial_clearance_mm=5.0)
    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, PhysicalLegGeometry(links=links), config
    )

    assert report.min_clearance_mm == math.inf
    assert report.closest_pair is None
    assert report.witness_points_mm is None
    assert report.worst_sample_index is None
    assert report.worst_time_s is None
    assert report.worst_phase is None
    assert report.hinge_summaries
    assert all(summary.checked is False for summary in report.pair_summaries)
    assert any(finding.code == "no_active_pairs" for finding in report.findings)
    assert report.passed is True


def test_zero_b_eff_is_kinematic_failure() -> None:
    """A degenerate toe is a kinematic failure, not a division by zero."""
    params = ExtendedLinkParams(
        d=100, a_l=90, b_l=60, a_r=90, b_r=60, toe_length_mm=60, toe_angle_deg=180
    )
    report = check_physical_clearance(
        params, BASE_CYCLE, BASE_GEOMETRY, BASE_CONFIG
    )

    assert report.status == "kinematically_infeasible"
    assert report.passed is False
    assert any(finding.code == "degenerate_toe" for finding in report.findings)
    assert math.isnan(report.min_clearance_mm)
    assert report.closest_pair is None
    assert report.witness_points_mm is None
    assert report.worst_sample_index is None


def test_one_invalid_sample_invalidates_whole_cycle() -> None:
    """One unreachable sample takes the whole cycle down with it."""
    cycle = repeated_cycle(BASE_P, override_index=7, override_point=(500.0, -90.0))
    report = check_physical_clearance(
        BASE_PARAMS, cycle, BASE_GEOMETRY, BASE_CONFIG
    )

    assert report.status == "kinematically_infeasible"
    assert report.passed is False
    assert math.isnan(report.min_clearance_mm)
    assert report.closest_pair is None
    assert report.witness_points_mm is None
    assert any(finding.sample_index == 7 for finding in report.findings)


def test_witness_overlay_draws_the_closest_pair() -> None:
    """The diagnostics overlay draws the two witness points of a report."""
    from matplotlib.figure import Figure

    from five_bar.diagnostics import draw_clearance_witnesses

    report = check_physical_clearance(
        BASE_PARAMS, BASE_CYCLE, BASE_GEOMETRY, BASE_CONFIG
    )
    figure = Figure()
    axes = figure.add_subplot(111)

    artists = draw_clearance_witnesses(axes, report, label="closest pair")
    assert artists
    assert artists[0].get_label() == "closest pair"

    empty = check_physical_clearance(
        BASE_PARAMS,
        BASE_CYCLE,
        PhysicalLegGeometry(
            links=LinkGeometry(
                prox_l=CapsuleSpec(5.0, SPAN),
                dist_l=CapsuleSpec(3.0, SPAN),
                prox_r=CapsuleSpec(5.0, ZSpan(20, 24)),
                dist_r=CapsuleSpec(3.0, ZSpan(20, 24)),
                toe=CapsuleSpec(3.0, SPAN),
            )
        ),
        replace(BASE_CONFIG, axial_clearance_mm=5.0),
    )
    assert draw_clearance_witnesses(axes, empty) == []

"""Deterministic, headless presentation-asset generator for MECH6910Y.

The script builds one shared packaging arena, optimises a fixed showcase
candidate set inside it, evaluates every candidate against two actuator
tracks, and writes slide-ready figures plus companion CSV/Markdown tables
into ``docs/presentation_assets``.

Every number in the output comes from the production engine in
``src/five_bar``.  Nothing is hand-typed into a figure: the figures are
drawn from the same reports the tables are written from, so a table and a
figure can never disagree.

The run is deterministic.  The differential-evolution searches use fixed
seeds, the toe search is a deterministic pattern search, and Matplotlib runs
on the Agg backend with fixed font settings, so two runs of the same
command produce byte-identical assets.

Usage
-----
::

    python scripts/generate_presentation_assets.py            # full assets
    python scripts/generate_presentation_assets.py --fast     # CI smoke run
    python scripts/generate_presentation_assets.py --out DIR  # custom root

See ``docs/presentation_assets/ASSETS_MOC.md`` for the asset index and
``MOC.md`` / ``HOW_IT_WORKS.md`` for the production contracts this script
builds on.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mpl_colors
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle as MplCircle
from matplotlib.patches import Patch as MplPatch
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Rectangle as MplRectangle

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from five_bar.actuators import evaluate_actuator_requirements
from five_bar.clearance import check_physical_clearance
from five_bar.comparator import compare_candidate_designs
from five_bar.diagnostics import draw_clearance_witnesses, draw_packaging_overlay
from five_bar.evaluator import resample_path
from five_bar.extended import (
    ExtendedDualReport,
    ExtendedLinkParams,
    check_tolerance_robustness,
    evaluate_extended_design,
    optimize_extended_design,
)
from five_bar.gait import generate_walking_cycle
from five_bar.kinematics import chain_knees
from five_bar.leg_types import (
    ActuatorEvalConfig,
    ActuatorEvalReport,
    ActuatorSpec,
    ActuatorSpecs,
    AssumedLoadCase,
    BoxSpec,
    CandidateComparison,
    CandidateDesign,
    CapsuleSpec,
    CircleSpec,
    ClearanceConfig,
    ClearanceReport,
    ComparisonMatrixReport,
    EvaluationScenario,
    GaitConfig,
    JointCircleGeometry,
    LinkGeometry,
    MotorCanGeometry,
    PhysicalLegGeometry,
    WalkingCycle,
    ZSpan,
)
from five_bar.packaging import MotorMount, PackagingBox, local_to_world, world_to_local
from five_bar.types import WORKING_MODES, EvalConfig, TaskPath

__all__ = ["main", "generate_assets"]


# --------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------

#: Okabe-Ito, a colour-vision-deficiency-safe qualitative palette.
PALETTE: dict[str, str] = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
    "grey": "#7F7F7F",
}

#: The colour of every gait phase, in cycle order.
PHASE_COLOURS: dict[str, str] = {
    "early_stance": PALETTE["blue"],
    "mid_stance": PALETTE["green"],
    "late_stance": PALETTE["orange"],
    "swing": PALETTE["purple"],
}

#: The colour of every verdict.
VERDICT_COLOURS: dict[str, str] = {
    "pass": PALETTE["green"],
    "not_verified": PALETTE["orange"],
    "fail": PALETTE["vermillion"],
}

#: The colour of every showcase candidate, in presentation order.
CANDIDATE_COLOURS: dict[str, str] = {
    "Baseline": PALETTE["black"],
    "Minimize Size": PALETTE["blue"],
    "Balanced": PALETTE["green"],
    "Maximize Robustness": PALETTE["orange"],
    "Asymmetric + Toe": PALETTE["purple"],
}


def _apply_style() -> None:
    """Apply the deterministic, slide-ready Matplotlib style."""
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "axes.titleweight": "bold",
            "legend.fontsize": 10,
            "figure.titlesize": 15,
            "figure.titleweight": "bold",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "axes.edgecolor": "#444444",
            "lines.linewidth": 1.8,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "svg.fonttype": "none",
            "figure.autolayout": False,
        }
    )


# --------------------------------------------------------------------------
# The shared arena
# --------------------------------------------------------------------------

#: The working mode of the arena: the crossed five-bar (X).
WORKING_MODE: tuple[int, int] = (1, -1)

#: The packaging box of the arena, in mm.
BOX = PackagingBox(width_mm=250.0, height_mm=250.0, wall_clearance_mm=5.0)

#: The pinned motor placement of the arena, in box coordinates.
MOUNT = MotorMount(motor_a=(70.0, 205.0), motor_b=(180.0, 205.0))

#: The chassis spacing of the arena, in mm.  Every candidate must match it.
BASE_SPACING_MM = MOUNT.distance

#: The knee ground-strike guard of the arena, in mm.
GROUND_CLEARANCE_MM = 8.0

#: The flat-walk gait of the arena.
RIDE_HEIGHT_MM = 120.0
STANCE_TRAVEL_MM = 70.0
SWING_CLEARANCE_MM = 22.0
STRIDE_CENTER_MM = 55.0
CYCLE_PERIOD_S = 1.0
DUTY_FACTOR = 0.6

#: The stair-step path of the arena, in chassis coordinates.  The foot climbs
#: two risers, crosses two treads, and returns along the ground.
STAIR_CHASSIS_POINTS: tuple[tuple[float, float], ...] = (
    (20.0, -120.0),
    (20.0, -85.0),
    (52.0, -85.0),
    (52.0, -50.0),
    (84.0, -50.0),
    (84.0, -120.0),
)

#: The names of the two target paths.
PATH_A_NAME = "Path A (Flat Walk)"
PATH_B_NAME = "Path B (Stair Step)"


def arena_gait_config(n_samples: int, swing_profile: str = "velocity_matched") -> GaitConfig:
    """The gait configuration of the arena."""
    return GaitConfig(
        ride_height_mm=RIDE_HEIGHT_MM,
        stance_travel_mm=STANCE_TRAVEL_MM,
        swing_clearance_mm=SWING_CLEARANCE_MM,
        cycle_period_s=CYCLE_PERIOD_S,
        duty_factor=DUTY_FACTOR,
        stride_center_x_mm=STRIDE_CENTER_MM,
        n_samples=n_samples,
        swing_profile=swing_profile,
    )


def arena_eval_config() -> EvalConfig:
    """The evaluation configuration of the arena."""
    return EvalConfig(
        mode=WORKING_MODE,
        d_bounds=(60.0, 260.0),
        a_bounds=(40.0, 200.0),
        b_bounds=(20.0, 120.0),
        sample_spacing_mm=5.0,
        mu1_min=0.05,
        mu2_min=0.05,
        max_step_deg=45.0,
        verify_density_factor=5.0,
    )


def arena_geometry() -> PhysicalLegGeometry:
    """The physical geometry of the arena.

    The crossed five-bar puts the two proximal links on top of each other,
    so the left chain and the right chain live in two separate axial layers
    (a scissor layout).  The chassis plate, the motors, the bolts and the
    spacers sit on layers below the linkage, and the foot pad is a wide
    block that spans both chain layers.
    """
    left = ZSpan(0.0, 4.0)
    right = ZSpan(8.0, 12.0)
    hardware = ZSpan(-9.0, -1.0)
    return PhysicalLegGeometry(
        links=LinkGeometry(
            prox_l=CapsuleSpec(6.0, left),
            dist_l=CapsuleSpec(5.0, left),
            prox_r=CapsuleSpec(6.0, right),
            dist_r=CapsuleSpec(5.0, right),
            toe=CapsuleSpec(3.5, left),
        ),
        motor_cans=MotorCanGeometry(
            CircleSpec(20.0, ZSpan(-50.0, -12.0)),
            CircleSpec(20.0, ZSpan(-50.0, -12.0)),
        ),
        bracket=BoxSpec(
            (BASE_SPACING_MM / 2.0, 0.0),
            (BASE_SPACING_MM + 40.0, 20.0),
            ZSpan(-12.0, -10.0),
        ),
        bolt_heads=JointCircleGeometry.uniform(4.0, hardware),
        spacers=JointCircleGeometry.uniform(6.0, hardware),
        foot_pad=CircleSpec(8.0, ZSpan(0.0, 12.0)),
    )


def arena_paths(n_samples: int) -> tuple[WalkingCycle, TaskPath, TaskPath]:
    """The flat-walk cycle and the two target paths of the arena.

    The cycle keeps its analytical arrays in chassis coordinates.  Only
    ``task_path.points`` moves into box coordinates.
    """
    cycle = generate_walking_cycle(arena_gait_config(n_samples), mount=MOUNT)
    path_a = TaskPath(
        points=np.asarray(cycle.task_path.points, dtype=np.float64),
        name=PATH_A_NAME,
        closed=True,
    )
    stair = np.asarray(STAIR_CHASSIS_POINTS, dtype=np.float64) + np.asarray(
        MOUNT.motor_a, dtype=np.float64
    )
    path_b = TaskPath(points=stair, name=PATH_B_NAME, closed=True)
    return cycle, path_a, path_b


def _branch_coverage(
    path: TaskPath, params: ExtendedLinkParams, mode: tuple[int, int]
) -> tuple[int, int]:
    """How many samples of a path have both chains in the requested branch.

    The production chain solver decides whether a branch exists at a target,
    so this is the same test the evaluators apply.
    """
    local = world_to_local(np.asarray(path.points, dtype=np.float64), MOUNT)
    _knees_e, status_e, _distance_e = chain_knees(
        local, params.base_left, params.a_l, params.b_eff, mode[0]
    )
    _knees_f, status_f, _distance_f = chain_knees(
        local, params.base_right, params.a_r, params.b_r, mode[1]
    )
    usable = (status_e == 0) & (status_f == 0)
    return int(np.count_nonzero(usable)), int(local.shape[0])


def arena_mode_report(
    path_a: TaskPath,
    path_b: TaskPath,
    params: ExtendedLinkParams,
    config: EvalConfig,
) -> list[dict[str, Any]]:
    """The working-mode census of the arena.

    Every branch combination is measured on both arena paths.  The census
    is the reason the arena runs in the crossed mode: the open five-bar
    branches put a knee below the knee ground-strike guard.
    """
    rows: list[dict[str, Any]] = []
    for mode in WORKING_MODES:
        mode_config = replace(config, mode=mode)
        report = evaluate_extended_design(
            params,
            path_a,
            mode_config,
            secondary_path=path_b,
            box=BOX,
            mount=MOUNT,
            ground_guard_enabled=True,
            ground_clearance_mm=GROUND_CLEARANCE_MM,
        )
        covered_a, total_a = _branch_coverage(path_a, params, mode)
        covered_b, total_b = _branch_coverage(path_b, params, mode)
        rows.append(
            {
                "mode": mode,
                "feasible": bool(report.feasible),
                "reasons": ", ".join(report.rejection_reasons) or "none",
                "ground_violation_mm": float(report.violations.get("ground", 0.0)),
                "path_a_branch_coverage": f"{covered_a}/{total_a}",
                "path_b_branch_coverage": f"{covered_b}/{total_b}",
                "mu1_min": report.obs_mu1_min,
                "mu2_min": report.obs_mu2_min,
            }
        )
    return rows


# --------------------------------------------------------------------------
# The actuator tracks
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ActuatorTrack:
    """One named set of actuator datasheets."""

    key: str
    title: str
    folder: str
    specs: tuple[tuple[str, ActuatorSpec], ...]
    note: str


#: Track A: generic course benchmarks, no manufacturer implied.
TRACK_A = ActuatorTrack(
    key="A",
    title="Track A - Generic Course Benchmarks",
    folder="track_a_generic",
    specs=(
        (
            "Generic-Undersized",
            ActuatorSpec(
                stall_torque_nm=5.5,
                peak_torque_nm=4.5,
                continuous_torque_nm=2.0,
                no_load_speed_rad_s=12.0,
                max_operating_speed_rad_s=9.5,
            ),
        ),
        (
            "Generic-StallOnly",
            ActuatorSpec(
                stall_torque_nm=12.0,
                peak_torque_nm=None,
                continuous_torque_nm=None,
                no_load_speed_rad_s=30.0,
                max_operating_speed_rad_s=None,
            ),
        ),
        (
            "Generic-Standard",
            ActuatorSpec(
                stall_torque_nm=14.0,
                peak_torque_nm=11.0,
                continuous_torque_nm=4.0,
                no_load_speed_rad_s=32.0,
                max_operating_speed_rad_s=25.0,
            ),
        ),
    ),
    note=(
        "Generic course benchmarks. They are sizing envelopes chosen for the "
        "course, not a manufacturer datasheet."
    ),
)

#: Track B: nominal reference datasheets of real robot actuators.
TRACK_B = ActuatorTrack(
    key="B",
    title="Track B - Real Robot Reference Datasheets",
    folder="track_b_real_motors",
    specs=(
        (
            "Servo-XM430-Class (12V)",
            ActuatorSpec(
                stall_torque_nm=4.1,
                peak_torque_nm=4.1,
                continuous_torque_nm=None,
                no_load_speed_rad_s=4.82,
                max_operating_speed_rad_s=4.82,
            ),
        ),
        (
            "QDD-AK60-6-Class (24V 6:1)",
            ActuatorSpec(
                stall_torque_nm=9.5,
                peak_torque_nm=9.0,
                continuous_torque_nm=3.0,
                no_load_speed_rad_s=44.0,
                max_operating_speed_rad_s=23.0,
            ),
        ),
    ),
    note=(
        "Nominal reference specifications of real robot actuators, quoted as "
        "class datasheet values. They are not measured on our hardware."
    ),
)

TRACKS: tuple[ActuatorTrack, ...] = (TRACK_A, TRACK_B)

#: The assumed quadruped load cases of the arena.
BODY_MASS_KG = 12.0
LOAD_STANDING = AssumedLoadCase.standing_4_leg(BODY_MASS_KG)
LOAD_TROT = AssumedLoadCase.trot_2_leg(
    BODY_MASS_KG, shear_x_n=-15.0, added_vertical_n=20.0
)


# --------------------------------------------------------------------------
# The showcase candidates
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One showcase candidate of the presentation."""

    name: str
    params: ExtendedLinkParams
    source: str
    note: str


@dataclass(frozen=True)
class CandidateAssessment:
    """Everything the presentation needs to know about one candidate."""

    candidate: Candidate
    report: ExtendedDualReport
    verified_report: ExtendedDualReport
    tolerance_pass_count: int
    tolerance_total_count: int
    tolerance_pass_ratio: float
    tolerance_worst_margin: float
    clearance: ClearanceReport
    clearance_min_mm: float
    clearance_passed: bool
    closest_pair: tuple[str, str] | None
    min_hinge_angle_deg: float
    hinge_name: str
    active_pair_count: int


@dataclass(frozen=True)
class DensityTrap:
    """A design that survives the coarse sampling and fails the dense one."""

    label: str
    params: ExtendedLinkParams
    found_feasible: bool
    verified_feasible: bool
    coarse: ExtendedDualReport
    dense: ExtendedDualReport
    coarse_spacing_mm: float
    dense_spacing_mm: float


def _evaluate(
    params: ExtendedLinkParams,
    path_a: TaskPath,
    path_b: TaskPath,
    config: EvalConfig,
    *,
    density_factor: float | None = None,
) -> ExtendedDualReport:
    """Evaluate one design against both arena paths."""
    return evaluate_extended_design(
        params,
        path_a,
        config,
        secondary_path=path_b,
        box=BOX,
        mount=MOUNT,
        ground_guard_enabled=True,
        ground_clearance_mm=GROUND_CLEARANCE_MM,
        density_factor=density_factor,
    )


def _search_toe_candidate(
    path_a: TaskPath,
    path_b: TaskPath,
    config: EvalConfig,
    base: ExtendedLinkParams,
    cycle: WalkingCycle,
    geometry: PhysicalLegGeometry,
    *,
    length_steps: Sequence[float],
    toe_steps: Sequence[float],
    angle_steps: Sequence[float],
    max_sweeps: int,
    min_toe_length_mm: float = 16.0,
) -> ExtendedLinkParams:
    """Search a feasible asymmetric design that carries a nonzero rigid toe.

    ``optimize_extended_design`` always builds zero-toe candidates, so the
    toe is attached here and the whole design is re-searched with a
    deterministic pattern search on top of ``evaluate_extended_design``.

    The score is lexicographic: extended feasibility first, then a design
    that physically clears, then the worst observed singularity margin, then
    the shortest total moving length.  The toe is kept long enough for the
    foot pad to clear the shin it is welded to.
    """
    clearance_config = ClearanceConfig(mode=WORKING_MODE)

    def score(params: ExtendedLinkParams) -> tuple[int, int, float, float]:
        report = _evaluate(params, path_a, path_b, config)
        if not report.feasible:
            return (0, 0, 0.0, -report.penalty)
        clearance = check_physical_clearance(params, cycle, geometry, clearance_config)
        margin = report.worst_margin
        if not math.isfinite(margin):
            margin = 0.0
        return (
            1,
            1 if clearance.passed else 0,
            margin,
            -params.total_length,
        )

    def build(
        a_l: float,
        b_l: float,
        a_r: float,
        b_r: float,
        toe_length: float,
        toe_angle: float,
    ) -> ExtendedLinkParams:
        return ExtendedLinkParams(
            d=base.d,
            a_l=a_l,
            b_l=b_l,
            a_r=a_r,
            b_r=b_r,
            toe_length_mm=toe_length,
            toe_angle_deg=toe_angle,
        )

    current = build(
        base.a_l,
        base.b_l,
        base.a_r,
        base.b_r,
        16.0,
        0.0,
    )
    best = current
    best_score = score(current)

    length_steps = tuple(length_steps)
    toe_steps = tuple(toe_steps)
    angle_steps = tuple(angle_steps)

    def sweep(step_length: float, step_toe: float, step_angle: float) -> bool:
        nonlocal current, best, best_score
        improved = False
        axes_steps = (step_length, step_length, step_length, step_length, step_toe, step_angle)
        for index in range(6):
            for sign in (1.0, -1.0):
                delta = axes_steps[index] * sign
                values = [
                    current.a_l,
                    current.b_l,
                    current.a_r,
                    current.b_r,
                    current.toe_length_mm,
                    current.toe_angle_deg,
                ]
                values[index] = values[index] + delta
                if values[4] < min_toe_length_mm:
                    continue
                if not -180.0 < values[5] <= 180.0:
                    continue
                candidate = build(*values)
                candidate_score = score(candidate)
                if candidate_score > best_score:
                    best_score = candidate_score
                    best = candidate
                    current = candidate
                    improved = True
        return improved

    for sweep_index in range(max_sweeps):
        scale = 0.5**sweep_index
        sweep(
            length_steps[0] * scale,
            toe_steps[0] * scale,
            angle_steps[0] * scale,
        )
    return best


def build_candidates(
    path_a: TaskPath,
    path_b: TaskPath,
    config: EvalConfig,
    cycle: WalkingCycle,
    geometry: PhysicalLegGeometry,
    *,
    fast: bool,
) -> list[Candidate]:
    """Build the five showcase candidates of the presentation.

    ``Baseline`` is the declared reference design of the lab.  The next three
    are the production optimiser run with its three objective modes.  The
    last one is an asymmetric design with a nonzero rigid toe.
    """
    if fast:
        iterations, population, seeds = 8, 6, (0, 1)
    else:
        iterations, population, seeds = 30, 10, (0, 1)

    baseline = ExtendedLinkParams.from_symmetric(BASE_SPACING_MM, 95.0, 65.0)
    candidates: list[Candidate] = [
        Candidate(
            name="Baseline",
            params=baseline,
            source="declared reference design",
            note="The declared reference leg of the lab, symmetric and toe-free.",
        )
    ]

    for objective, label, note in (
        ("size", "Minimize Size", "Shortest total moving length the arena allows."),
        ("balanced", "Balanced", "Length traded against the observed singularity margin."),
        (
            "robust",
            "Maximize Robustness",
            "Margin first; the corner tolerance is the tie-breaker.",
        ),
    ):
        result = optimize_extended_design(
            path_a,
            config,
            secondary_path=path_b,
            box=BOX,
            mount=MOUNT,
            objective_mode=objective,
            symmetric=True,
            ground_guard_enabled=True,
            ground_clearance_mm=GROUND_CLEARANCE_MM,
            seeds=seeds,
            max_iterations=iterations,
            population_size=population,
        )
        candidates.append(
            Candidate(
                name=label,
                params=result.params,
                source=f"differential evolution, objective '{objective}'",
                note=note,
            )
        )

    asymmetric = optimize_extended_design(
        path_a,
        config,
        secondary_path=path_b,
        box=BOX,
        mount=MOUNT,
        objective_mode="balanced",
        symmetric=False,
        ground_guard_enabled=True,
        ground_clearance_mm=GROUND_CLEARANCE_MM,
        seeds=seeds,
        max_iterations=iterations,
        population_size=population,
    )
    if fast:
        toe_params = _search_toe_candidate(
            path_a,
            path_b,
            config,
            asymmetric.params,
            cycle,
            geometry,
            length_steps=(4.0, 2.0),
            toe_steps=(8.0, 4.0),
            angle_steps=(15.0,),
            max_sweeps=2,
        )
    else:
        toe_params = _search_toe_candidate(
            path_a,
            path_b,
            config,
            asymmetric.params,
            cycle,
            geometry,
            length_steps=(4.0, 2.0, 1.0, 0.5),
            toe_steps=(8.0, 4.0, 2.0, 1.0),
            angle_steps=(15.0, 7.5, 3.75),
            max_sweeps=4,
        )
    candidates.append(
        Candidate(
            name="Asymmetric + Toe",
            params=toe_params,
            source=(
                "asymmetric differential evolution, then a deterministic pattern "
                "search that attaches and verifies the rigid toe"
            ),
            note=(
                "Unequal chains plus a rigid toe. The production optimiser never "
                "builds a toe, so the toe is attached and re-verified here."
            ),
        )
    )
    return candidates


def assess_candidates(
    candidates: Sequence[Candidate],
    path_a: TaskPath,
    path_b: TaskPath,
    config: EvalConfig,
    cycle: WalkingCycle,
    geometry: PhysicalLegGeometry,
) -> list[CandidateAssessment]:
    """Measure every candidate on both paths and on the physical geometry."""
    clearance_config = ClearanceConfig(mode=WORKING_MODE)
    assessments: list[CandidateAssessment] = []
    for candidate in candidates:
        report = _evaluate(candidate.params, path_a, path_b, config)
        dense = _evaluate(candidate.params, path_a, path_b, config, density_factor=5.0)
        tolerance = check_tolerance_robustness(
            candidate.params,
            path_a,
            config,
            secondary_path=path_b,
            box=BOX,
            mount=MOUNT,
            ground_guard_enabled=True,
            ground_clearance_mm=GROUND_CLEARANCE_MM,
            tol_mm=0.5,
        )
        clearance = check_physical_clearance(
            candidate.params, cycle, geometry, clearance_config
        )
        hinge_name = ""
        hinge_angle = math.inf
        for hinge in clearance.hinge_summaries:
            if hinge.min_angle_rad < hinge_angle:
                hinge_angle = float(hinge.min_angle_rad)
                hinge_name = hinge.hinge
        active = [item for item in clearance.pair_summaries if item.checked]
        assessments.append(
            CandidateAssessment(
                candidate=candidate,
                report=report,
                verified_report=dense,
                tolerance_pass_count=tolerance.tol_pass_count,
                tolerance_total_count=tolerance.tol_total_count,
                tolerance_pass_ratio=tolerance.tol_pass_ratio,
                tolerance_worst_margin=tolerance.tol_worst_margin,
                clearance=clearance,
                clearance_min_mm=float(clearance.min_clearance_mm),
                clearance_passed=bool(clearance.passed),
                closest_pair=clearance.closest_pair,
                min_hinge_angle_deg=math.degrees(hinge_angle),
                hinge_name=hinge_name,
                active_pair_count=len(active),
            )
        )
    return assessments


def find_density_trap(
    path_a: TaskPath,
    path_b: TaskPath,
    config: EvalConfig,
    seed_params: ExtendedLinkParams,
    *,
    fast: bool,
) -> DensityTrap:
    """Find a design that is feasible at 5 mm and infeasible at 1 mm.

    The scan walks the shin length down in small steps from a known
    coarse-feasible design.  The dense check only runs on the designs that
    survive the coarse sampling, so the scan stays cheap.  The first
    design that survives the coarse sampling and fails the dense
    verification is the trap: the honest demonstration that a coarse
    verification can pass a design that a dense one rejects.
    """
    step = 0.25 if fast else 0.02
    max_steps = 60 if fast else 700
    coarse_spacing = float(config.sample_spacing_mm)
    dense_spacing = coarse_spacing / float(config.verify_density_factor)

    baseline = ExtendedLinkParams.from_symmetric(BASE_SPACING_MM, 95.0, 65.0)
    seeds = [seed_params]
    if seed_params.b_l != baseline.b_l:
        seeds.append(baseline)

    for seed in seeds:
        for direction in (-1.0, 1.0):
            for index in range(max_steps):
                offset = direction * step * (index + 1)
                candidate = ExtendedLinkParams(
                    d=seed.d,
                    a_l=seed.a_l,
                    b_l=seed.b_l + offset,
                    a_r=seed.a_r,
                    b_r=seed.b_r + offset,
                    toe_length_mm=seed.toe_length_mm,
                    toe_angle_deg=seed.toe_angle_deg,
                )
                if candidate.b_l <= 20.0 or candidate.b_r <= 20.0:
                    break
                coarse = _evaluate(candidate, path_a, path_b, config)
                if not coarse.feasible:
                    continue
                dense = _evaluate(candidate, path_a, path_b, config, density_factor=5.0)
                if dense.feasible:
                    continue
                return DensityTrap(
                    label=(
                        f"b_l = b_r = {candidate.b_l:.2f} mm, "
                        f"a_l = a_r = {candidate.a_l:.2f} mm"
                    ),
                    params=candidate,
                    found_feasible=bool(coarse.feasible),
                    verified_feasible=bool(dense.feasible),
                    coarse=coarse,
                    dense=dense,
                    coarse_spacing_mm=coarse_spacing,
                    dense_spacing_mm=dense_spacing,
                )
    raise RuntimeError(
        "no dense-verification trap was found in the scanned shin-length range"
    )


# --------------------------------------------------------------------------
# The scenarios
# --------------------------------------------------------------------------


def scenario_gait_config(kind: str, n_samples: int) -> GaitConfig:
    """The gait configuration of one scenario of the candidate matrix.

    ``standing`` is a near-static hold with a tiny weight shuffle,
    ``walk`` is the arena flat-walk gait, and ``trot`` is a faster and
    longer stride.
    """
    if kind == "standing":
        return GaitConfig(
            ride_height_mm=RIDE_HEIGHT_MM,
            stance_travel_mm=2.0,
            swing_clearance_mm=0.5,
            cycle_period_s=2.0,
            duty_factor=0.9,
            stride_center_x_mm=STRIDE_CENTER_MM,
            n_samples=n_samples,
            swing_profile="velocity_matched",
        )
    if kind == "walk":
        return arena_gait_config(n_samples)
    if kind == "trot":
        return GaitConfig(
            ride_height_mm=RIDE_HEIGHT_MM,
            stance_travel_mm=80.0,
            swing_clearance_mm=25.0,
            cycle_period_s=0.6,
            duty_factor=0.5,
            stride_center_x_mm=STRIDE_CENTER_MM,
            n_samples=n_samples,
            swing_profile="velocity_matched",
        )
    raise ValueError(f"unknown scenario gait {kind!r}")


def build_scenarios(
    geometry: PhysicalLegGeometry,
    spec: ActuatorSpec,
    n_samples: int,
) -> tuple[EvaluationScenario, ...]:
    """The three scenarios of the candidate/scenario matrix.

    ``Standing`` and ``Normal Walk`` share the static load case: the suite
    offers no walking ground-reaction force, so the walk is measured with
    the standing load and a walking motion.  ``Dynamic Trot`` carries the
    two-leg trot load case with its shear and added vertical force.
    """
    specs = ActuatorSpecs.symmetric(spec)
    standing = EvaluationScenario(
        name="Standing",
        gait_config=scenario_gait_config("standing", n_samples),
        load_cases=(LOAD_STANDING,),
        actuator_specs=specs,
        geometry=geometry,
        actuator_config=ActuatorEvalConfig(mode=WORKING_MODE),
        clearance_config=ClearanceConfig(mode=WORKING_MODE),
    )
    walk = EvaluationScenario(
        name="Normal Walk",
        gait_config=scenario_gait_config("walk", n_samples),
        load_cases=(LOAD_STANDING,),
        actuator_specs=specs,
        geometry=geometry,
        actuator_config=ActuatorEvalConfig(mode=WORKING_MODE),
        clearance_config=ClearanceConfig(mode=WORKING_MODE),
    )
    trot = EvaluationScenario(
        name="Dynamic Trot",
        gait_config=scenario_gait_config("trot", n_samples),
        load_cases=(LOAD_TROT,),
        actuator_specs=specs,
        geometry=geometry,
        actuator_config=ActuatorEvalConfig(mode=WORKING_MODE),
        clearance_config=ClearanceConfig(mode=WORKING_MODE),
    )
    return (standing, walk, trot)


def build_candidate_designs(
    candidates: Sequence[Candidate], config: EvalConfig
) -> list[CandidateDesign]:
    """Wrap the showcase candidates into the production candidate type."""
    designs: list[CandidateDesign] = []
    for candidate in candidates:
        designs.append(
            CandidateDesign(
                name=candidate.name,
                params=candidate.params,
                eval_config=config,
                mount=MOUNT,
                box=BOX,
                source=candidate.source,
            )
        )
    return designs


#: The order of the verdict tiers, from best to worst.
_VERDICT_ORDER: dict[str, int] = {"pass": 0, "not_verified": 1, "fail": 2}


def _worst_verdict(verdicts: Iterable[str]) -> str:
    """The worst verdict of a set of verdicts."""
    worst = "pass"
    for verdict in verdicts:
        if _VERDICT_ORDER.get(verdict, 2) > _VERDICT_ORDER[worst]:
            worst = verdict
    return worst


def merge_track_reports(
    reports: Sequence[ComparisonMatrixReport],
    *,
    tradeoff_reports: Sequence[ComparisonMatrixReport] | None = None,
) -> ComparisonMatrixReport:
    """Merge the per-datasheet comparisons of one actuator track.

    A candidate has to survive every datasheet of its track, so a cell takes
    the worst verdict of the track, the worst utilisation of the track, and
    the smallest clearance of the track.  The trade-off reasons of every
    datasheet are kept, and the ranking follows the same total-length rule
    the production comparator uses.

    ``tradeoff_reports`` overrides the source of the trade-off reasons.  The
    production comparator only compares designs that pass every scenario of
    the run, so a track whose hardest scenario excludes every candidate
    produces no trade-off at all.  Passing the comparisons of the scenarios
    that are survivable keeps the measured trade-offs visible.
    """
    if not reports:
        raise ValueError("at least one comparison report is required")
    base = reports[0]
    merged: list[CandidateComparison] = []
    for index, candidate in enumerate(base.candidates):
        cells = []
        for cell in candidate.cells:
            verdicts: list[str] = []
            utilisations: list[float] = []
            clearances: list[float] = []
            findings: list[str] = []
            for report in reports:
                other = report.candidates[index]
                match = next(
                    item for item in other.cells if item.scenario_name == cell.scenario_name
                )
                verdicts.append(match.verdict)
                utilisations.append(float(match.worst_actuator_utilization))
                clearances.append(float(match.min_clearance_mm))
                findings.extend(match.findings)
            cells.append(
                replace(
                    cell,
                    verdict=_worst_verdict(verdicts),
                    worst_actuator_utilization=max(utilisations),
                    min_clearance_mm=min(clearances),
                    findings=tuple(dict.fromkeys(findings)),
                )
            )
        merged.append(
            CandidateComparison(
                design=candidate.design,
                tier=_worst_verdict([item.verdict for item in cells]),
                rank=None,
                cells=tuple(cells),
                worst_actuator_utilization=max(
                    item.worst_actuator_utilization for item in cells
                ),
                minimum_clearance_mm=min(item.min_clearance_mm for item in cells),
            )
        )

    passing = [item for item in merged if item.tier == "pass"]
    ordered = sorted(passing, key=lambda item: item.design.params.total_length)
    ranks = {item.design.name: position for position, item in enumerate(ordered, start=1)}
    merged = [replace(item, rank=ranks.get(item.design.name)) for item in merged]

    tradeoffs = []
    seen: set[str] = set()
    for report in tradeoff_reports if tradeoff_reports else reports:
        for reason in report.tradeoffs:
            if reason.message in seen:
                continue
            seen.add(reason.message)
            tradeoffs.append(reason)

    return ComparisonMatrixReport(
        candidates=tuple(merged),
        scenario_names=base.scenario_names,
        ranking_key=base.ranking_key,
        ranked_design_names=tuple(item.design.name for item in ordered),
        tradeoffs=tuple(tradeoffs),
    )


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def arc_positions(points: np.ndarray) -> np.ndarray:
    """The cumulative arc length of a polyline, in mm."""
    array = np.asarray(points, dtype=np.float64)
    if array.shape[0] < 2:
        return np.zeros(array.shape[0], dtype=np.float64)
    steps = np.linalg.norm(np.diff(array, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(steps)))


def _fmt(value: float | None, digits: int = 2, suffix: str = "") -> str:
    """Format a number for a table cell."""
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}{suffix}"


def save_figure(figure: plt.Figure, stem: Path) -> tuple[Path, Path]:
    """Write one figure as both a PNG and an SVG."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    png = stem.with_suffix(".png")
    svg = stem.with_suffix(".svg")
    figure.savefig(png, dpi=300, bbox_inches="tight")
    figure.savefig(svg, bbox_inches="tight")
    plt.close(figure)
    return png, svg


def write_table(
    stem: Path,
    header: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    title: str,
    notes: Sequence[str] = (),
    digits: int = 3,
) -> tuple[Path, Path]:
    """Write one table as both a CSV and a Markdown file."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    md_path = stem.with_suffix(".md")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(
                [
                    item
                    if isinstance(item, str)
                    else _fmt(item, digits)
                    if isinstance(item, float)
                    else item
                    for item in row
                ]
            )

    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(str(name) for name in header) + " |")
    lines.append("|" + "|".join("---" for _ in header) + "|")
    for row in rows:
        cells = []
        for item in row:
            if item is None:
                cells.append("n/a")
            elif isinstance(item, str):
                cells.append(item.replace("|", "\\|"))
            elif isinstance(item, float):
                cells.append(_fmt(item, digits))
            else:
                cells.append(str(item))
        lines.append("| " + " | ".join(cells) + " |")
    if notes:
        lines.append("")
        lines.extend(f"- {note}" for note in notes)
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


# --------------------------------------------------------------------------
# Figure 1: synthesis and the dense trap
# --------------------------------------------------------------------------


def _draw_mechanism_skeleton(
    axes: plt.Axes,
    report: Any,
    mount: MotorMount,
    *,
    colour: str,
    alpha: float,
    samples: Sequence[int],
    linewidth: float = 1.6,
) -> None:
    """Draw the tracked skeleton of one report in box coordinates."""
    valid = np.asarray(report.valid, dtype=bool)
    for index in samples:
        index = int(index)
        if index >= valid.size or not bool(valid[index]):
            continue
        knee_e = local_to_world(report.knee_e[index], mount)
        knee_f = local_to_world(report.knee_f[index], mount)
        foot = local_to_world(report.p[index], mount)
        toe = local_to_world(report.toe[index], mount)
        axes.plot(
            [knee_e[0], foot[0]],
            [knee_e[1], foot[1]],
            color=colour,
            alpha=alpha,
            linewidth=linewidth,
            zorder=3,
        )
        axes.plot(
            [knee_f[0], foot[0]],
            [knee_f[1], foot[1]],
            color=colour,
            alpha=alpha,
            linewidth=linewidth,
            zorder=3,
        )
        axes.plot(
            [toe[0], foot[0]],
            [toe[1], foot[1]],
            color=colour,
            alpha=alpha,
            linewidth=linewidth,
            zorder=3,
        )


def figure_01(
    assessments: Sequence[CandidateAssessment],
    trap: DensityTrap,
    config: EvalConfig,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Build the synthesis overlay and the dense-verification trap figure."""
    figure = plt.figure(figsize=(15.0, 11.0), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=[1.25, 1.0])

    arena = figure.add_subplot(grid[0, 0])
    draw_packaging_overlay(arena, BOX)
    arena.set_aspect("equal", adjustable="box")
    arena.set_xlabel("x [mm]")
    arena.set_ylabel("y [mm]")
    arena.set_title(
        "Five candidate legs in the 250 x 250 mm arena\n(tracked foot path + tracked skeleton)"
    )
    for assessment in assessments:
        candidate = assessment.candidate
        colour = CANDIDATE_COLOURS.get(candidate.name, PALETTE["grey"])
        report = assessment.report.report_a
        valid = np.flatnonzero(np.asarray(report.valid, dtype=bool))
        if valid.size == 0:
            continue
        foot = local_to_world(report.p[valid], MOUNT)
        toe = local_to_world(report.toe[valid], MOUNT)
        arena.plot(
            foot[:, 0],
            foot[:, 1],
            color=colour,
            linewidth=2.2,
            label=f"{candidate.name} ({candidate.params.total_length:.0f} mm)",
            zorder=4,
        )
        if float(candidate.params.toe_length_mm) > 0.0:
            arena.plot(
                toe[:, 0],
                toe[:, 1],
                color=colour,
                linewidth=1.2,
                linestyle="--",
                zorder=4,
            )
        picks = np.linspace(0, valid.size - 1, 3).astype(int)
        _draw_mechanism_skeleton(
            arena,
            report,
            MOUNT,
            colour=colour,
            alpha=0.75,
            samples=valid[picks].tolist(),
        )
    arena.scatter(
        [MOUNT.motor_a[0], MOUNT.motor_b[0]],
        [MOUNT.motor_a[1], MOUNT.motor_b[1]],
        marker="s",
        s=70,
        color="0.2",
        zorder=6,
        label="motor pivots A / B",
    )
    arena.set_xlim(-6.0, BOX.width_mm + 6.0)
    arena.set_ylim(-6.0, BOX.height_mm + 6.0)

    summary = figure.add_subplot(grid[0, 1])
    _blank_axes(summary)
    summary.set_title("Showcase candidates - measured trade-off", fontsize=13)
    headers = (
        ("candidate", 0.06),
        ("length [mm]", 0.42),
        ("mu1", 0.56),
        ("mu2", 0.65),
        ("+-0.5 mm", 0.75),
        ("clear [mm]", 0.87),
    )
    for label, x in headers:
        summary.text(
            x,
            0.90,
            label,
            transform=summary.transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
        )
    for index, assessment in enumerate(assessments):
        candidate = assessment.candidate
        colour = CANDIDATE_COLOURS.get(candidate.name, PALETTE["grey"])
        y = 0.82 - 0.11 * index
        summary.add_patch(
            MplRectangle(
                (0.015, y - 0.018),
                0.028,
                0.036,
                transform=summary.transAxes,
                facecolor=colour,
                edgecolor="0.2",
                linewidth=0.6,
            )
        )
        summary.text(
            0.06,
            y,
            f"{candidate.name}",
            transform=summary.transAxes,
            fontsize=10.5,
            va="center",
        )
        summary.text(
            0.42,
            y,
            f"{candidate.params.total_length:.1f}",
            transform=summary.transAxes,
            fontsize=10.5,
            va="center",
        )
        summary.text(
            0.56,
            y,
            f"{assessment.report.obs_mu1_min:.3f}",
            transform=summary.transAxes,
            fontsize=10.5,
            va="center",
        )
        summary.text(
            0.65,
            y,
            f"{assessment.report.obs_mu2_min:.3f}",
            transform=summary.transAxes,
            fontsize=10.5,
            va="center",
        )
        summary.text(
            0.75,
            y,
            f"{assessment.tolerance_pass_count}/{assessment.tolerance_total_count}",
            transform=summary.transAxes,
            fontsize=10.5,
            va="center",
        )
        summary.text(
            0.87,
            y,
            f"{assessment.clearance_min_mm:.2f}",
            transform=summary.transAxes,
            fontsize=10.5,
            va="center",
            color=(
                "0.15"
                if assessment.clearance_passed
                else VERDICT_COLOURS["fail"]
            ),
        )
    summary.text(
        0.015,
        0.18,
        "Colour key: the arena overlay uses the same colour for the tracked\n"
        "foot path of each candidate. The dashed overlay of the Asymmetric +\n"
        "Toe candidate is the rigid toe tip.",
        transform=summary.transAxes,
        fontsize=10,
        va="top",
    )
    summary.text(
        0.015,
        0.06,
        "Motor pivots A and B are pinned at (70, 205) mm and (180, 205) mm,\n"
        "so the chassis spacing d is 110 mm and every candidate shares it.",
        transform=summary.transAxes,
        fontsize=10,
        va="top",
    )

    coarse = trap.coarse.report_a
    dense = trap.dense.report_a
    for column, (report, spacing, label) in enumerate(
        (
            (coarse, trap.coarse_spacing_mm, "coarse verification (5.0 mm)"),
            (dense, trap.dense_spacing_mm, "dense verification (1.0 mm)"),
        )
    ):
        axes = figure.add_subplot(grid[1, column])
        valid = np.asarray(report.valid, dtype=bool)
        distance = arc_positions(report.p_target)
        mu1 = np.where(valid, report.mu1, np.nan)
        mu2 = np.where(valid, report.mu2, np.nan)
        axes.plot(distance, mu1, color=PALETTE["blue"], label=r"$\mu_1$ (type-1)")
        axes.plot(distance, mu2, color=PALETTE["vermillion"], label=r"$\mu_2$ (type-2)")
        axes.axhline(
            config.mu1_min,
            color=PALETTE["blue"],
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
        )
        axes.axhline(
            config.mu2_min,
            color=PALETTE["vermillion"],
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
        )
        axes.set_xlabel("arc length along Path A [mm]")
        axes.set_ylabel("singularity margin [-]")
        axes.set_title(f"{label}\n{report.path_name}")
        axes.set_ylim(0.0, 0.65)
        axes.legend(loc="upper right", frameon=False)
        verdict = (
            "found_feasible = True"
            if report.feasible
            else "verified_feasible = False"
        )
        axes.text(
            0.02,
            0.04,
            f"{trap.label}\n{verdict}\nreasons: {', '.join(report.rejection_reasons) or 'none'}",
            transform=axes.transAxes,
            fontsize=10,
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.9},
        )

    figure.suptitle(
        "Figure 1 - synthesis trade-off and the dense-verification trap",
        fontsize=15,
        fontweight="bold",
    )
    return save_figure(figure, out_dir / "fig01_synthesis_and_dense_trap")


def table_01(
    assessments: Sequence[CandidateAssessment], out_dir: Path
) -> tuple[Path, Path]:
    """Write the synthesis trade-off table."""
    header = [
        "candidate",
        "source",
        "d_mm",
        "a_l_mm",
        "b_l_mm",
        "a_r_mm",
        "b_r_mm",
        "toe_length_mm",
        "toe_angle_deg",
        "total_moving_length_mm",
        "extended_feasible",
        "dense_verified_feasible",
        "mu1_min_observed",
        "mu2_min_observed",
        "worst_margin",
        "tol_pass_count_pm0.5mm",
        "tol_total_count",
        "tol_pass_ratio",
        "tol_worst_margin",
        "min_clearance_mm",
        "clearance_passed",
        "closest_pair",
        "min_hinge_angle_deg",
        "active_body_pairs",
    ]
    rows: list[list[Any]] = []
    for assessment in assessments:
        candidate = assessment.candidate
        params = candidate.params
        rows.append(
            [
                candidate.name,
                candidate.source,
                params.d,
                params.a_l,
                params.b_l,
                params.a_r,
                params.b_r,
                params.toe_length_mm,
                params.toe_angle_deg,
                params.total_length,
                str(assessment.report.feasible),
                str(assessment.verified_report.feasible),
                assessment.report.obs_mu1_min,
                assessment.report.obs_mu2_min,
                assessment.report.worst_margin,
                assessment.tolerance_pass_count,
                assessment.tolerance_total_count,
                assessment.tolerance_pass_ratio,
                assessment.tolerance_worst_margin,
                assessment.clearance_min_mm,
                str(assessment.clearance_passed),
                " / ".join(assessment.closest_pair) if assessment.closest_pair else "n/a",
                assessment.min_hinge_angle_deg,
                assessment.active_pair_count,
            ]
        )
    return write_table(
        out_dir / "table_01_synthesis_tradeoff",
        header,
        rows,
        title="Table 1 - synthesis trade-off of the showcase candidates",
        notes=[
            "All numbers are produced by the production engine in src/five_bar.",
            "The tolerance columns perturb only the four moving-link lengths by "
            "+-0.5 mm and re-evaluate every corner on both arena paths.",
            "A symmetric design has four tolerance corners; an asymmetric design "
            "has sixteen.",
            "mu1_min_observed / mu2_min_observed are the smallest margins seen over "
            "the valid samples of both paths.",
        ],
        digits=4,
    )


# --------------------------------------------------------------------------
# Figure 2: the dual-gait stroboscopic view
# --------------------------------------------------------------------------


def _ground_guard_series(report: Any, mount: MotorMount) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The contact height, the guard height, and the lowest knee height.

    All three are in box coordinates.  The guard demands that no knee drops
    more than ``GROUND_CLEARANCE_MM`` below the lowest point of the end
    effector.
    """
    valid = np.asarray(report.valid, dtype=bool)
    foot = local_to_world(report.p[valid], mount)
    toe = local_to_world(report.toe[valid], mount)
    knee_e = local_to_world(report.knee_e[valid], mount)
    knee_f = local_to_world(report.knee_f[valid], mount)
    contact = np.minimum(foot[:, 1], toe[:, 1])
    guard = contact + GROUND_CLEARANCE_MM
    lowest_knee = np.minimum(knee_e[:, 1], knee_f[:, 1])
    return contact, guard, lowest_knee


def figure_02(
    assessment: CandidateAssessment,
    out_dir: Path,
    *,
    ghost_count: int,
) -> tuple[Path, Path]:
    """Build the dual-gait stroboscopic figure."""
    candidate = assessment.candidate
    figure = plt.figure(figsize=(15.5, 12.0), layout="constrained")
    grid = figure.add_gridspec(2, 2)

    panels = (
        ("Path A (Flat Walk)", assessment.report.report_a),
        ("Path B (Stair Step)", assessment.report.report_b),
    )
    for column, (title, report) in enumerate(panels):
        if report is None:
            continue
        arena = figure.add_subplot(grid[0, column])
        draw_packaging_overlay(arena, BOX)
        arena.set_aspect("equal", adjustable="box")
        arena.set_xlabel("x [mm]")
        arena.set_ylabel("y [mm]")
        arena.set_title(f"{title} - {ghost_count} ghost poses")

        valid = np.flatnonzero(np.asarray(report.valid, dtype=bool))
        if valid.size:
            picks = np.unique(np.linspace(0, valid.size - 1, ghost_count).astype(int))
            for pick in picks:
                index = int(valid[pick])
                knee_e = local_to_world(report.knee_e[index], MOUNT)
                knee_f = local_to_world(report.knee_f[index], MOUNT)
                foot = local_to_world(report.p[index], MOUNT)
                toe = local_to_world(report.toe[index], MOUNT)
                arena.plot(
                    [knee_e[0], foot[0]],
                    [knee_e[1], foot[1]],
                    color=PALETTE["blue"],
                    linewidth=1.8,
                    alpha=0.75,
                    zorder=3,
                )
                arena.plot(
                    [knee_f[0], foot[0]],
                    [knee_f[1], foot[1]],
                    color=PALETTE["orange"],
                    linewidth=1.8,
                    alpha=0.75,
                    zorder=3,
                )
                arena.plot(
                    [toe[0], foot[0]],
                    [toe[1], foot[1]],
                    color=PALETTE["green"],
                    linewidth=2.6,
                    alpha=0.95,
                    zorder=4,
                )
                arena.plot(
                    [toe[0]],
                    [toe[1]],
                    marker="o",
                    markersize=4.0,
                    color=PALETTE["green"],
                    zorder=5,
                )
            foot_path = local_to_world(report.p[valid], MOUNT)
            arena.plot(
                foot_path[:, 0],
                foot_path[:, 1],
                color="0.35",
                linewidth=0.9,
                linestyle=":",
                zorder=2,
            )
        arena.scatter(
            [MOUNT.motor_a[0], MOUNT.motor_b[0]],
            [MOUNT.motor_a[1], MOUNT.motor_b[1]],
            marker="s",
            s=64,
            color="0.2",
            zorder=6,
        )
        arena.set_xlim(-6.0, BOX.width_mm + 6.0)
        arena.set_ylim(-6.0, BOX.height_mm + 6.0)

        trace = figure.add_subplot(grid[1, column])
        contact, guard, lowest_knee = _ground_guard_series(report, MOUNT)
        margin = lowest_knee - guard
        valid_mask = np.asarray(report.valid, dtype=bool)
        distance = arc_positions(report.p_target[valid_mask])
        trace.plot(distance, margin, color=PALETTE["blue"], linewidth=2.0)
        trace.axhline(0.0, color=PALETTE["vermillion"], linewidth=1.6, linestyle="--")
        trace.fill_between(
            distance, 0.0, margin, where=margin < 0.0, color=PALETTE["vermillion"], alpha=0.25
        )
        trace.set_xlabel("arc length along the path [mm]")
        trace.set_ylabel("knee clearance above the 8 mm guard [mm]")
        trace.set_title(
            f"{title} - knee ground-strike guard margin "
            f"(worst {margin.min():.2f} mm)"
        )
        trace.set_xlim(distance[0], distance[-1] if distance.size else 1.0)

    figure.suptitle(
        f"Figure 2 - one leg, two gaits: {candidate.name} "
        f"(total moving length {candidate.params.total_length:.1f} mm)",
        fontsize=15,
        fontweight="bold",
    )
    return save_figure(figure, out_dir / "fig02_dual_gait_stroboscopic")


def table_02(
    assessments: Sequence[CandidateAssessment],
    path_a: TaskPath,
    path_b: TaskPath,
    config: EvalConfig,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write the dual-gait metric table."""
    header = [
        "candidate",
        "path",
        "n_points",
        "path_length_mm",
        "x_min_mm",
        "x_max_mm",
        "y_min_mm",
        "y_max_mm",
        "ground_guard_mm",
        "worst_knee_guard_margin_mm",
        "min_clearance_mm",
        "clearance_passed",
        "mu1_min",
        "mu2_min",
    ]
    sources = {PATH_A_NAME: path_a, PATH_B_NAME: path_b}
    rows: list[list[Any]] = []
    for assessment in assessments:
        candidate = assessment.candidate
        for name, report in (
            (PATH_A_NAME, assessment.report.report_a),
            (PATH_B_NAME, assessment.report.report_b),
        ):
            if report is None:
                continue
            valid = np.flatnonzero(np.asarray(report.valid, dtype=bool))
            points = report.p_target[valid]
            contact, guard, lowest_knee = _ground_guard_series(report, MOUNT)
            margin = lowest_knee - guard
            _samples, length = resample_path(
                sources[name], float(config.sample_spacing_mm)
            )
            rows.append(
                [
                    candidate.name,
                    name,
                    int(points.shape[0]),
                    float(length),
                    float(points[:, 0].min()) if points.shape[0] else float("nan"),
                    float(points[:, 0].max()) if points.shape[0] else float("nan"),
                    float(points[:, 1].min()) if points.shape[0] else float("nan"),
                    float(points[:, 1].max()) if points.shape[0] else float("nan"),
                    GROUND_CLEARANCE_MM,
                    float(margin.min()) if margin.size else float("nan"),
                    assessment.clearance_min_mm,
                    str(assessment.clearance_passed),
                    report.obs_mu1_min,
                    report.obs_mu2_min,
                ]
            )
    return write_table(
        out_dir / "table_02_dual_gait_metrics",
        header,
        rows,
        title="Table 2 - dual-gait metrics of the showcase candidates",
        notes=[
            "The knee ground-strike guard demands that no knee drops more than "
            f"{GROUND_CLEARANCE_MM:.1f} mm below the lowest point of the end effector.",
            "worst_knee_guard_margin_mm is the smallest (lowest knee - guard line) "
            "over the sampled poses; a negative value is a ground-strike failure.",
            "The path extents are in chassis coordinates.",
        ],
    )


# --------------------------------------------------------------------------
# Figure 3: the gait kinematics comparison
# --------------------------------------------------------------------------


def _cycle_kinematics(
    params: ExtendedLinkParams,
    cycle: WalkingCycle,
    config: EvalConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """The actuated angles and their rates over a cycle.

    The actuator engine is the production owner of the differential
    kinematics, so it supplies both arrays.  A permissive datasheet is used
    here: the figure is about the motion, not about a motor.
    """
    permissive = ActuatorSpecs.symmetric(
        ActuatorSpec(
            stall_torque_nm=500.0,
            peak_torque_nm=500.0,
            continuous_torque_nm=500.0,
            no_load_speed_rad_s=500.0,
            max_operating_speed_rad_s=500.0,
        )
    )
    report = evaluate_actuator_requirements(
        params,
        cycle,
        (LOAD_STANDING,),
        permissive,
        ActuatorEvalConfig(mode=WORKING_MODE),
    )
    if report.status != "completed":
        raise RuntimeError(
            "the gait comparison needs a kinematically feasible cycle; the "
            "actuator engine reported "
            f"{report.status} with {[f.code for f in report.findings]}"
        )
    return report.kinematics.q_rad, report.kinematics.q_dot_rad_s


def _unwrap(angles: np.ndarray) -> np.ndarray:
    """Unwrap an angle column so the trace is continuous."""
    result = np.array(angles, dtype=np.float64, copy=True)
    for column in range(result.shape[1]):
        result[:, column] = np.unwrap(result[:, column])
    return result


def figure_03(
    params: ExtendedLinkParams,
    out_dir: Path,
    *,
    n_samples: int,
) -> tuple[Path, Path]:
    """Build the four-row gait kinematics comparison."""
    cycles: dict[str, WalkingCycle] = {}
    for profile in ("cycloid", "velocity_matched"):
        cycles[profile] = generate_walking_cycle(
            arena_gait_config(n_samples, swing_profile=profile), mount=MOUNT
        )

    data: dict[str, dict[str, np.ndarray]] = {}
    for profile, cycle in cycles.items():
        q, q_dot = _cycle_kinematics(params, cycle, arena_eval_config())
        data[profile] = {
            "t": cycle.t_s,
            "p": cycle.p_mm,
            "v": cycle.v_mm_s,
            "is_stance": cycle.is_stance,
            "q": _unwrap(q),
            "q_dot": q_dot,
        }

    figure, axes_list = plt.subplots(4, 1, figsize=(12.5, 13.5), sharex=True)
    figure.subplots_adjust(hspace=0.18, top=0.93, bottom=0.10, left=0.09, right=0.97)

    reference = data["velocity_matched"]

    def shade(axes: plt.Axes) -> None:
        stance = reference["is_stance"]
        time = reference["t"]
        if np.any(~stance):
            axes.axvspan(
                time[0],
                time[int(np.flatnonzero(~stance)[0]) - 1],
                color=PALETTE["sky"],
                alpha=0.18,
                zorder=0,
                label="stance",
            )

    rows = (
        ("foot position x, y [mm]", "p", ("x [mm]", "y [mm]")),
        ("horizontal foot velocity x_dot [mm/s]", "v", ("x_dot [mm/s]", None)),
        ("hip angles q_L, q_R [deg]", "q", ("q_L [deg]", "q_R [deg]")),
        ("hip angular speed q_dot_L, q_dot_R [rad/s]", "q_dot", ("q_dot_L [rad/s]", "q_dot_R [rad/s]")),
    )

    for row, (title, key, labels) in enumerate(rows):
        axes = axes_list[row]
        shade(axes)
        for profile, colour, marker in (
            ("cycloid", PALETTE["vermillion"], "o"),
            ("velocity_matched", PALETTE["blue"], "s"),
        ):
            block = data[profile]
            values = block[key]
            time = block["t"]
            if key == "p":
                axes.plot(time, values[:, 0], color=colour, linewidth=1.9, label=f"{profile} x")
                axes.plot(
                    time,
                    values[:, 1],
                    color=colour,
                    linewidth=1.9,
                    linestyle="--",
                    label=f"{profile} y",
                )
            elif key == "v":
                axes.plot(time, values[:, 0], color=colour, linewidth=1.9, label=profile)
            elif key == "q":
                axes.plot(
                    time,
                    np.rad2deg(values[:, 0]),
                    color=colour,
                    linewidth=1.9,
                    label=f"{profile} q_L",
                )
                axes.plot(
                    time,
                    np.rad2deg(values[:, 1]),
                    color=colour,
                    linewidth=1.9,
                    linestyle="--",
                    label=f"{profile} q_R",
                )
            else:
                axes.plot(
                    time,
                    values[:, 0],
                    color=colour,
                    linewidth=1.9,
                    label=f"{profile} q_dot_L",
                )
                axes.plot(
                    time,
                    values[:, 1],
                    color=colour,
                    linewidth=1.9,
                    linestyle="--",
                    label=f"{profile} q_dot_R",
                )
        axes.set_ylabel(title)
        if row == 1:
            cycloid = data["cycloid"]["v"][:, 0]
            stance_velocity = data["cycloid"]["v"][
                int(np.flatnonzero(data["cycloid"]["is_stance"])[-1]), 0
            ]
            axes.annotate(
                "cycloid: the horizontal velocity\nsteps at liftoff and touchdown",
                xy=(0.60, float(cycloid[0])),
                xytext=(0.06, 0.24),
                textcoords="axes fraction",
                fontsize=10,
                arrowprops={"arrowstyle": "->", "color": "0.3"},
                bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.9},
            )
            axes.annotate(
                "velocity_matched: C1 match, no step",
                xy=(0.66, stance_velocity),
                xytext=(0.30, 0.90),
                textcoords="axes fraction",
                fontsize=10,
                arrowprops={"arrowstyle": "->", "color": "0.3"},
                bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.9},
            )
    axes_list[-1].set_xlabel("cycle time [s]")
    axes_list[-1].set_xlim(0.0, CYCLE_PERIOD_S)

    handles = [
        Line2D(
            [],
            [],
            color=PALETTE["vermillion"],
            linewidth=2.2,
            label="cycloid swing profile",
        ),
        Line2D(
            [],
            [],
            color=PALETTE["blue"],
            linewidth=2.2,
            label="velocity_matched swing profile",
        ),
        Line2D(
            [],
            [],
            color="0.2",
            linewidth=2.2,
            label="foot x / q_L / q_dot_L",
        ),
        Line2D(
            [],
            [],
            color="0.2",
            linewidth=2.2,
            linestyle="--",
            label="foot y / q_R / q_dot_R",
        ),
        MplPatch(facecolor=PALETTE["sky"], alpha=0.18, label="stance phase"),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.005),
        fontsize=10.5,
    )

    figure.suptitle(
        "Figure 3 - cycloid versus velocity-matched swing over one cycle "
        "(shaded = stance)",
        fontsize=15,
        fontweight="bold",
    )
    return save_figure(figure, out_dir / "fig03_gait_kinematics_comparison")


def data_03(
    params: ExtendedLinkParams,
    out_dir: Path,
    *,
    n_samples: int,
) -> tuple[Path, Path]:
    """Write the gait time series as a CSV and a Markdown extract."""
    header = [
        "profile",
        "t_s",
        "phase",
        "is_stance",
        "foot_x_mm",
        "foot_y_mm",
        "foot_vx_mm_s",
        "foot_vy_mm_s",
        "q_L_deg",
        "q_R_deg",
        "qdot_L_rad_s",
        "qdot_R_rad_s",
    ]
    rows: list[list[Any]] = []
    for profile in ("cycloid", "velocity_matched"):
        cycle = generate_walking_cycle(
            arena_gait_config(n_samples, swing_profile=profile), mount=MOUNT
        )
        q, q_dot = _cycle_kinematics(params, cycle, arena_eval_config())
        unwrapped = _unwrap(q)
        for index in range(cycle.n_samples):
            rows.append(
                [
                    profile,
                    float(cycle.t_s[index]),
                    str(cycle.phase_name[index]),
                    str(bool(cycle.is_stance[index])),
                    float(cycle.p_mm[index, 0]),
                    float(cycle.p_mm[index, 1]),
                    float(cycle.v_mm_s[index, 0]),
                    float(cycle.v_mm_s[index, 1]),
                    float(np.rad2deg(unwrapped[index, 0])),
                    float(np.rad2deg(unwrapped[index, 1])),
                    float(q_dot[index, 0]),
                    float(q_dot[index, 1]),
                ]
            )
    csv_path = out_dir / "data_03_gait_timeseries.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)
    md_path = out_dir / "data_03_gait_timeseries.md"
    lines = [
        "# Table 3 - gait time series of the showcase leg",
        "",
        "The full series is in `data_03_gait_timeseries.csv`. The table below "
        "holds one row per profile and phase boundary.",
        "",
    ]
    for profile in ("cycloid", "velocity_matched"):
        block = [row for row in rows if row[0] == profile]
        stance = [row for row in block if row[3] == "True"]
        swing = [row for row in block if row[3] == "False"]
        lines.append(f"## {profile}")
        lines.append("")
        lines.append("| quantity | stance | swing |")
        lines.append("|---|---|---|")
        lines.append(
            f"| mean foot x [mm] | {_fmt(np.mean([r[4] for r in stance]))} | "
            f"{_fmt(np.mean([r[4] for r in swing]))} |"
        )
        lines.append(
            f"| mean foot y [mm] | {_fmt(np.mean([r[5] for r in stance]))} | "
            f"{_fmt(np.mean([r[5] for r in swing]))} |"
        )
        lines.append(
            f"| max |x_dot| [mm/s] | {_fmt(max(abs(r[6]) for r in stance))} | "
            f"{_fmt(max(abs(r[6]) for r in swing))} |"
        )
        lines.append(
            f"| q_L range [deg] | {_fmt(min(r[8] for r in stance))} .. "
            f"{_fmt(max(r[8] for r in stance))} | "
            f"{_fmt(min(r[8] for r in swing))} .. "
            f"{_fmt(max(r[8] for r in swing))} |"
        )
        lines.append(
            f"| max |q_dot| [rad/s] | {_fmt(max(abs(r[10]) for r in stance))} | "
            f"{_fmt(max(abs(r[10]) for r in swing))} |"
        )
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


# --------------------------------------------------------------------------
# Figure 4: the torque-speed envelope
# --------------------------------------------------------------------------


def _available_curve(spec: ActuatorSpec, omega: np.ndarray) -> np.ndarray:
    """The available output torque of a datasheet at the given speeds."""
    bounds: list[np.ndarray] = []
    if spec.stall_torque_nm is not None:
        bounds.append(np.full(omega.shape, float(spec.stall_torque_nm)))
    if spec.peak_torque_nm is not None:
        bounds.append(np.full(omega.shape, float(spec.peak_torque_nm)))
    if spec.stall_torque_nm is not None and spec.no_load_speed_rad_s is not None:
        bounds.append(
            float(spec.stall_torque_nm)
            * np.maximum(0.0, 1.0 - omega / float(spec.no_load_speed_rad_s))
        )
    if not bounds:
        return np.full(omega.shape, np.nan)
    available = np.minimum.reduce(bounds)
    return np.where(np.isfinite(omega), available, np.nan)


def figure_04(
    track: ActuatorTrack,
    candidates: Sequence[Candidate],
    cycle: WalkingCycle,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Build the torque-speed envelope figure of one actuator track."""
    rows = len(track.specs)
    columns = len(candidates)
    figure, axes_grid = plt.subplots(
        rows,
        columns,
        figsize=(4.3 * columns, 3.9 * rows),
        squeeze=False,
    )
    figure.subplots_adjust(hspace=0.42, wspace=0.26, top=0.88, bottom=0.10, left=0.07, right=0.98)

    for row, (spec_name, spec) in enumerate(track.specs):
        for column, candidate in enumerate(candidates):
            axes = axes_grid[row][column]
            _draw_envelope_panel(
                axes,
                spec,
                candidate,
                cycle,
                title=f"{candidate.name}\n{spec_name}",
            )

    figure.suptitle(
        f"Figure 4 - {track.title}: operating locus inside the torque-speed envelope",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.015,
        "Left motor: solid traces. Right motor: dashed traces. "
        "Stance load case: grey. Trot load case: coloured by gait phase.",
        ha="center",
        fontsize=10,
    )
    return save_figure(
        figure, out_dir / track.folder / "fig04_actuator_torque_speed_envelope"
    )


def _draw_envelope_panel(
    axes: plt.Axes,
    spec: ActuatorSpec,
    candidate: Candidate,
    cycle: WalkingCycle,
    *,
    title: str,
) -> None:
    """Draw one candidate / one datasheet envelope panel."""
    specs = ActuatorSpecs.symmetric(spec)
    report = evaluate_actuator_requirements(
        candidate.params,
        cycle,
        (LOAD_STANDING, LOAD_TROT),
        specs,
        ActuatorEvalConfig(mode=WORKING_MODE),
    )

    omega = np.abs(report.kinematics.q_dot_rad_s)
    phase = np.asarray(cycle.phase_name)

    envelope_omega = np.linspace(0.0, max(1.0, float(omega.max()) * 1.12), 400)
    if spec.no_load_speed_rad_s is not None:
        envelope_omega = np.linspace(
            0.0, max(spec.no_load_speed_rad_s, float(omega.max()) * 1.05), 400
        )
    available = _available_curve(spec, envelope_omega)

    axes.plot(
        envelope_omega,
        available,
        color="0.15",
        linewidth=2.2,
        label="available torque",
        zorder=2,
    )
    axes.fill_between(
        envelope_omega,
        0.0,
        np.nan_to_num(available, nan=0.0),
        color=PALETTE["sky"],
        alpha=0.12,
        zorder=1,
    )
    if spec.peak_torque_nm is not None:
        axes.axhline(
            spec.peak_torque_nm,
            color=PALETTE["vermillion"],
            linestyle="--",
            linewidth=1.5,
            label=f"peak {spec.peak_torque_nm:.1f} N m",
        )
    if spec.continuous_torque_nm is not None:
        axes.axhline(
            spec.continuous_torque_nm,
            color=PALETTE["green"],
            linestyle=":",
            linewidth=1.8,
            label=f"continuous {spec.continuous_torque_nm:.1f} N m",
        )
    if spec.stall_torque_nm is not None and spec.no_load_speed_rad_s is not None:
        axes.plot(
            [0.0, float(spec.no_load_speed_rad_s)],
            [float(spec.stall_torque_nm), 0.0],
            color=PALETTE["orange"],
            linewidth=1.4,
            linestyle="-.",
            label="stall to no-load droop",
        )
    if spec.max_operating_speed_rad_s is not None:
        axes.axvline(
            spec.max_operating_speed_rad_s,
            color=PALETTE["purple"],
            linestyle=":",
            linewidth=1.8,
            label=f"max speed {spec.max_operating_speed_rad_s:.1f} rad/s",
        )

    for case_index, case_report in enumerate(report.case_reports):
        torque = np.abs(case_report.torque_nm)
        if case_index == 0:
            for joint in (0, 1):
                axes.plot(
                    omega[:, joint],
                    torque[:, joint],
                    color="0.45",
                    linewidth=1.0,
                    linestyle="-" if joint == 0 else "--",
                    zorder=3,
                    label="standing" if joint == 0 else None,
                )
        else:
            for joint in (0, 1):
                for phase_name, colour in PHASE_COLOURS.items():
                    mask = phase == phase_name
                    if not np.any(mask):
                        continue
                    axes.plot(
                        omega[mask, joint],
                        torque[mask, joint],
                        linestyle="none",
                        marker="o",
                        markersize=3.4,
                        color=colour,
                        alpha=0.85,
                        zorder=4,
                        label=phase_name if joint == 0 else None,
                    )

    axes.set_title(title, fontsize=11)
    axes.set_xlabel("|q_dot| [rad/s]")
    axes.set_ylabel("|tau| [N m]")
    axes.set_xlim(left=0.0)
    axes.set_ylim(bottom=0.0)

    failures = [finding for finding in report.findings if finding.verdict == "fail"]
    if failures:
        worst = max(
            failures,
            key=lambda item: (
                float(item.observed) if item.observed is not None else 0.0
            ),
        )
        if worst.time_s is not None:
            location = f"{worst.joint} @ {worst.time_s:.2f} s"
        elif worst.phase_name:
            location = f"{worst.joint} @ {worst.phase_name.replace('_', '-')}"
        else:
            location = f"{worst.joint} (full cycle)"
        axes.text(
            0.03,
            0.96,
            f"FAIL {worst.code}\n"
            + location
            + (
                f"\nobserved {worst.observed:.3f} > limit {worst.limit:.3f} {worst.unit}"
                if worst.observed is not None and worst.limit is not None
                else ""
            ),
            transform=axes.transAxes,
            va="top",
            fontsize=9,
            color=PALETTE["vermillion"],
            bbox={"facecolor": "white", "edgecolor": PALETTE["vermillion"], "alpha": 0.92},
        )
    else:
        utilisation = 0.0
        for case_report in report.case_reports:
            for name in (
                "torque_speed_utilization",
                "speed_utilization",
                "continuous_utilization",
            ):
                values = np.asarray(getattr(case_report, name), dtype=np.float64)
                finite = values[np.isfinite(values)]
                if finite.size:
                    utilisation = max(utilisation, float(np.max(finite)))
        axes.text(
            0.03,
            0.96,
            f"{report.verdict.upper()}\nworst utilisation {utilisation * 100.0:.1f} %",
            transform=axes.transAxes,
            va="top",
            fontsize=9,
            color=VERDICT_COLOURS.get(report.verdict, "0.2"),
            bbox={"facecolor": "white", "edgecolor": "0.6", "alpha": 0.92},
        )
    axes.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92, ncol=1)


def table_04(
    track: ActuatorTrack,
    candidates: Sequence[Candidate],
    cycle: WalkingCycle,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write the actuator sizing table of one track."""
    header = [
        "candidate",
        "track",
        "actuator_spec",
        "load_case",
        "joint",
        "rms_torque_nm",
        "static_torque_nm",
        "max_speed_rad_s",
        "torque_speed_utilization",
        "speed_utilization",
        "continuous_utilization",
        "verdict",
        "finding_code",
        "finding_time_s",
        "observed",
        "limit",
        "unit",
        "message",
    ]
    rows: list[list[Any]] = []
    for candidate in candidates:
        for spec_name, spec in track.specs:
            report = evaluate_actuator_requirements(
                candidate.params,
                cycle,
                (LOAD_STANDING, LOAD_TROT),
                ActuatorSpecs.symmetric(spec),
                ActuatorEvalConfig(mode=WORKING_MODE),
            )
            for case_report in report.case_reports:
                for joint_index, joint in enumerate(("Left", "Right")):
                    findings = [
                        finding
                        for finding in case_report.findings
                        if finding.joint in (joint, "Both")
                    ]
                    first = findings[0] if findings else None
                    rows.append(
                        [
                            candidate.name,
                            track.title,
                            spec_name,
                            case_report.load_case.name,
                            joint,
                            float(case_report.rms_torque_nm[joint_index]),
                            (
                                float(case_report.static_torque_nm[joint_index])
                                if case_report.static_torque_nm is not None
                                else None
                            ),
                            float(case_report.max_speed_rad_s[joint_index]),
                            float(case_report.torque_speed_utilization[joint_index]),
                            float(case_report.speed_utilization[joint_index]),
                            float(case_report.continuous_utilization[joint_index]),
                            case_report.verdict,
                            first.code if first else "",
                            first.time_s if first and first.time_s is not None else "",
                            first.observed if first else None,
                            first.limit if first else None,
                            first.unit if first else "",
                            first.message if first else "",
                        ]
                    )
    return write_table(
        out_dir / track.folder / "table_04_actuator_sizing",
        header,
        rows,
        title=f"Table 4 - actuator sizing, {track.title}",
        notes=[
            track.note,
            "The torque-speed utilisation is |tau| divided by the available "
            "torque at the same speed; the available torque is "
            "min(peak, stall * max(0, 1 - |q_dot| / no_load_speed)).",
            "A missing datasheet field yields a NaN utilisation and a "
            "not_verified verdict, never a silent pass.",
            f"The assumed quadruped weighs {BODY_MASS_KG:.1f} kg; the standing "
            f"load case is {LOAD_STANDING.stance_grf_n} N and the trot load case is "
            f"{LOAD_TROT.stance_grf_n} N.",
        ],
        digits=4,
    )


# --------------------------------------------------------------------------
# Figure 5: the physical clearance and the axial layers
# --------------------------------------------------------------------------


def _stadium(
    start: np.ndarray, end: np.ndarray, radius: float, count: int = 16
) -> np.ndarray:
    """The outline of a capsule, in data coordinates."""
    delta = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(delta))
    if length <= 1e-9:
        angle = np.linspace(0.0, 2.0 * math.pi, count)
        return np.asarray(start, dtype=np.float64) + radius * np.column_stack(
            (np.cos(angle), np.sin(angle))
        )
    direction = delta / length
    normal = np.array([-direction[1], direction[0]])
    top = np.linspace(
        np.asarray(start, dtype=np.float64) + radius * normal,
        np.asarray(end, dtype=np.float64) + radius * normal,
        count,
    )
    angles = np.linspace(math.pi / 2.0, -math.pi / 2.0, count)
    cap_end = np.asarray(end, dtype=np.float64) + radius * (
        np.sin(angles)[:, None] * normal + np.cos(angles)[:, None] * direction
    )
    bottom = np.linspace(
        np.asarray(end, dtype=np.float64) - radius * normal,
        np.asarray(start, dtype=np.float64) - radius * normal,
        count,
    )
    angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, count)
    cap_start = np.asarray(start, dtype=np.float64) + radius * (
        np.sin(angles)[:, None] * normal - np.cos(angles)[:, None] * direction
    )
    return np.vstack((top, cap_end, bottom, cap_start))


def _pose_at(params: ExtendedLinkParams, points: np.ndarray, mode: tuple[int, int]) -> dict[str, np.ndarray]:
    """The pose points of one target, in chassis coordinates."""
    from five_bar.extended import extended_ik

    solution = extended_ik(params, points.reshape(1, 2), mode)
    return {
        "A": params.base_left.astype(np.float64),
        "B": params.base_right.astype(np.float64),
        "E": np.asarray(solution["E"], dtype=np.float64)[0],
        "F": np.asarray(solution["F"], dtype=np.float64)[0],
        "P": np.asarray(solution["P"], dtype=np.float64)[0],
        "T": np.asarray(solution["T"], dtype=np.float64)[0],
    }


def _draw_assembly(
    axes: plt.Axes,
    params: ExtendedLinkParams,
    pose: dict[str, np.ndarray],
    geometry: PhysicalLegGeometry,
    mount: MotorMount,
) -> None:
    """Render the 2.5D assembly of one pose, in box coordinates."""
    links = geometry.links
    parts: list[dict[str, Any]] = []

    def box(point: np.ndarray) -> np.ndarray:
        return local_to_world(np.asarray(point, dtype=np.float64).reshape(1, 2), mount)[0]

    def add(
        kind: str,
        name: str,
        payload: object,
        span: ZSpan,
        colour: str,
    ) -> None:
        parts.append(
            {"kind": kind, "name": name, "payload": payload, "span": span, "colour": colour}
        )

    for name, start, end, spec in (
        ("prox_L", "A", "E", links.prox_l),
        ("dist_L", "E", "P", links.dist_l),
        ("prox_R", "B", "F", links.prox_r),
        ("dist_R", "F", "P", links.dist_r),
    ):
        add(
            "capsule",
            name,
            (box(pose[start]), box(pose[end]), spec),
            spec.z_span,
            PALETTE["blue"] if "L" in name else PALETTE["orange"],
        )
    if float(params.toe_length_mm) > 0.0:
        add(
            "capsule",
            "toe",
            (box(pose["P"]), box(pose["T"]), links.toe),
            links.toe.z_span,
            PALETTE["green"],
        )
    if geometry.motor_cans is not None:
        add(
            "circle",
            "motor_A",
            (box(pose["A"]), geometry.motor_cans.motor_a),
            geometry.motor_cans.motor_a.z_span,
            PALETTE["orange"],
        )
        add(
            "circle",
            "motor_B",
            (box(pose["B"]), geometry.motor_cans.motor_b),
            geometry.motor_cans.motor_b.z_span,
            PALETTE["orange"],
        )
    if geometry.foot_pad is not None:
        anchor = "T" if float(params.toe_length_mm) > 0.0 else "P"
        add(
            "circle",
            "foot_pad",
            (box(pose[anchor]), geometry.foot_pad),
            geometry.foot_pad.z_span,
            PALETTE["sky"],
        )
    if geometry.bracket is not None:
        centre = box(np.asarray(geometry.bracket.center_xy_mm, dtype=np.float64))
        add(
            "box",
            "chassis_bracket",
            (centre, geometry.bracket.size_xy_mm, geometry.bracket),
            geometry.bracket.z_span,
            PALETTE["black"],
        )
    if geometry.bolt_heads is not None:
        bolts = geometry.bolt_heads
        for joint, spec in (
            ("A", bolts.a),
            ("B", bolts.b),
            ("E", bolts.e),
            ("F", bolts.f),
            ("P", bolts.p),
        ):
            add(
                "circle",
                f"bolt_{joint}",
                (box(pose[joint]), spec),
                spec.z_span,
                PALETTE["grey"],
            )
    if geometry.spacers is not None:
        spacers = geometry.spacers
        for joint, spec in (
            ("A", spacers.a),
            ("B", spacers.b),
            ("E", spacers.e),
            ("F", spacers.f),
            ("P", spacers.p),
        ):
            add(
                "circle",
                f"spacer_{joint}",
                (box(pose[joint]), spec),
                spec.z_span,
                PALETTE["grey"],
            )

    order = sorted(
        range(len(parts)),
        key=lambda index: (parts[index]["span"].z_min_mm, parts[index]["name"]),
    )
    for index in order:
        part = parts[index]
        kind = part["kind"]
        payload = part["payload"]
        span = part["span"]
        shade = 0.45 + 0.55 * (span.z_min_mm + 12.0) / 24.0
        shade = float(min(max(shade, 0.25), 1.0))
        colour = part["colour"]
        if kind == "capsule":
            start, end, spec = payload
            outline = _stadium(start, end, spec.radius_mm)
            axes.add_patch(
                MplPolygon(
                    outline,
                    closed=True,
                    facecolor=_fade(colour, shade),
                    edgecolor="0.15",
                    linewidth=0.9,
                    zorder=3,
                )
            )
        elif kind == "circle":
            centre, spec = payload
            axes.add_patch(
                MplCircle(
                    (centre[0], centre[1]),
                    spec.radius_mm,
                    facecolor=_fade(colour, shade),
                    edgecolor="0.15",
                    linewidth=0.9,
                    zorder=3,
                )
            )
        else:
            centre, size, spec = payload
            axes.add_patch(
                MplRectangle(
                    (centre[0] - size[0] / 2.0, centre[1] - size[1] / 2.0),
                    size[0],
                    size[1],
                    facecolor=_fade(colour, shade * 0.8),
                    edgecolor="0.15",
                    linewidth=0.9,
                    zorder=2,
                )
            )
    for key in ("A", "B"):
        point = box(pose[key])
        axes.plot(
            [point[0]],
            [point[1]],
            marker="o",
            markersize=4.0,
            color="0.1",
            zorder=6,
        )


def _fade(colour: str, factor: float) -> tuple[float, float, float]:
    """Blend a colour towards white."""
    base = mpl_colors.to_rgb(colour)
    return tuple(min(1.0, channel + (1.0 - channel) * (1.0 - factor)) for channel in base)


def _clearance_trace(
    params: ExtendedLinkParams,
    cycle: WalkingCycle,
    geometry: PhysicalLegGeometry,
    config: ClearanceConfig,
) -> np.ndarray:
    """The minimum body clearance over the cycle, one value per sample.

    The public clearance report exposes the global minimum only, so the
    per-sample trace is rebuilt with the engine's own part registry and
    distance metric.  When the engine internals are not importable the
    trace degrades to the reported minimum.
    """
    try:
        from five_bar.clearance import (
            _build_parts,
            _excluded_pairs,
            _measure,
            _resolve,
        )
    except ImportError:  # pragma: no cover - defensive
        return np.full(cycle.n_samples, float("inf"))

    from five_bar.extended import extended_ik

    solution = extended_ik(params, cycle.p_mm, config.working_mode)
    points: list[dict[str, np.ndarray]] = []
    for index in range(cycle.n_samples):
        points.append(
            {
                "A": params.base_left.astype(np.float64),
                "B": params.base_right.astype(np.float64),
                "E": np.asarray(solution["E"], dtype=np.float64)[index],
                "F": np.asarray(solution["F"], dtype=np.float64)[index],
                "P": np.asarray(solution["P"], dtype=np.float64)[index],
                "T": np.asarray(solution["T"], dtype=np.float64)[index],
            }
        )

    parts = _build_parts(params, geometry)
    excluded = _excluded_pairs(params, geometry)
    by_name = {part.name: part for part in parts}
    pairs: list[tuple[str, str]] = []
    for first in range(len(parts)):
        for second in range(first + 1, len(parts)):
            name_a = parts[first].name
            name_b = parts[second].name
            key = (name_a, name_b) if name_a < name_b else (name_b, name_a)
            if key in excluded:
                continue
            pairs.append(key)

    trace = np.full(cycle.n_samples, np.inf)
    for name_a, name_b in pairs:
        part_a = by_name[name_a]
        part_b = by_name[name_b]
        gap = part_a.span.gap_to(part_b.span)
        if gap > config.axial_clearance_mm:
            continue
        for index in range(cycle.n_samples):
            shape_a = _resolve(part_a, points[index])
            shape_b = _resolve(part_b, points[index])
            metric, _core_a, _core_b = _measure(shape_a, shape_b)
            if metric < trace[index]:
                trace[index] = metric
    return trace


def _hinge_series(
    params: ExtendedLinkParams, cycle: WalkingCycle, mode: tuple[int, int]
) -> dict[str, np.ndarray]:
    """The folding angle of every interior hinge over the cycle, in degrees."""
    from five_bar.extended import extended_ik

    solution = extended_ik(params, cycle.p_mm, mode)
    solution = dict(solution)
    solution["A"] = np.tile(params.base_left.astype(np.float64), (cycle.n_samples, 1))
    solution["B"] = np.tile(params.base_right.astype(np.float64), (cycle.n_samples, 1))
    rays = (
        ("A", "A", "B", "A", "E"),
        ("B", "B", "A", "B", "F"),
        ("E", "E", "A", "E", "P"),
        ("F", "F", "B", "F", "P"),
        ("P", "P", "E", "P", "F"),
    )
    if float(params.toe_length_mm) > 0.0:
        rays = rays + (("P_toe_R", "P", "T", "P", "F"),)

    series: dict[str, np.ndarray] = {}
    for name, first_start, first_end, second_start, second_end in rays:
        angles = np.full(cycle.n_samples, np.nan)
        for index in range(cycle.n_samples):
            first = solution[first_end][index] - solution[first_start][index]
            second = solution[second_end][index] - solution[second_start][index]
            if np.linalg.norm(first) <= 0.0 or np.linalg.norm(second) <= 0.0:
                continue
            cross = float(first[0] * second[1] - first[1] * second[0])
            dot = float(first @ second)
            angles[index] = math.degrees(math.atan2(abs(cross), dot))
        series[name] = angles
    return series


def figure_05(
    assessment: CandidateAssessment,
    cycle: WalkingCycle,
    geometry: PhysicalLegGeometry,
    config: ClearanceConfig,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Build the physical clearance and axial-layer figure."""
    candidate = assessment.candidate
    figure = plt.figure(figsize=(16.0, 10.5), layout="constrained")
    grid = figure.add_gridspec(2, 3, width_ratios=[1.25, 1.25, 1.0])

    arena = figure.add_subplot(grid[0, :2])
    draw_packaging_overlay(arena, BOX)
    arena.set_aspect("equal", adjustable="box")
    arena.set_xlabel("x [mm]")
    arena.set_ylabel("y [mm]")

    clearance = assessment.clearance
    worst_index = clearance.worst_sample_index or 0
    pose = _pose_at(
        candidate.params,
        clearance.cycle.p_mm[worst_index : worst_index + 1],
        WORKING_MODE,
    )
    _draw_assembly(arena, candidate.params, pose, geometry, MOUNT)
    draw_clearance_witnesses(
        arena,
        clearance,
        mount=MOUNT,
        color=PALETTE["vermillion"],
        marker_size=7.0,
        label="closest-pair witnesses",
    )
    arena.set_xlim(-6.0, BOX.width_mm + 6.0)
    arena.set_ylim(-6.0, BOX.height_mm + 6.0)
    arena.set_title(
        f"Worst-case assembly in the arena - closest pair "
        f"{' / '.join(assessment.closest_pair) if assessment.closest_pair else 'n/a'}"
        f" at {assessment.clearance_min_mm:.2f} mm"
    )
    arena.legend(loc="upper right", fontsize=9, frameon=True, framealpha=0.9)

    layers = figure.add_subplot(grid[0, 2])
    _draw_z_layers(layers, candidate.params, geometry)

    trace_axes = figure.add_subplot(grid[1, :2])
    trace = _clearance_trace(candidate.params, cycle, geometry, config)
    time = cycle.t_s
    trace_axes.plot(time, trace, color=PALETTE["blue"], linewidth=2.0, label="min body clearance")
    trace_axes.axhline(
        config.min_clearance_mm,
        color=PALETTE["vermillion"],
        linestyle="--",
        linewidth=1.6,
        label=f"minimum clearance {config.min_clearance_mm:.2f} mm",
    )
    trace_axes.fill_between(
        time,
        0.0,
        trace,
        where=trace < config.min_clearance_mm,
        color=PALETTE["vermillion"],
        alpha=0.25,
    )
    trace_axes.set_xlabel("cycle time [s]")
    trace_axes.set_ylabel("minimum body clearance [mm]")
    trace_axes.set_title("Full-cycle minimum body clearance")
    trace_axes.set_xlim(time[0], time[-1])
    trace_axes.legend(loc="best", fontsize=9, frameon=True, framealpha=0.9)

    hinge_axes = figure.add_subplot(grid[1, 2])
    series = _hinge_series(candidate.params, cycle, WORKING_MODE)
    threshold = math.degrees(config.min_hinge_angle_rad)
    for name, angles in series.items():
        hinge_axes.plot(
            time,
            angles,
            linewidth=1.7,
            label=f"{name} (min {np.nanmin(angles):.1f} deg)",
        )
    hinge_axes.axhline(
        threshold,
        color=PALETTE["vermillion"],
        linestyle="--",
        linewidth=1.6,
        label=f"minimum hinge angle {threshold:.1f} deg",
    )
    hinge_axes.set_xlabel("cycle time [s]")
    hinge_axes.set_ylabel("folding angle [deg]")
    hinge_axes.set_title("Interior hinge folding angles")
    hinge_axes.set_xlim(time[0], time[-1])
    hinge_axes.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        fontsize=8,
        frameon=False,
    )

    figure.suptitle(
        f"Figure 5 - physical clearance and axial layers: {candidate.name}",
        fontsize=15,
        fontweight="bold",
    )
    return save_figure(figure, out_dir / "fig05_physical_clearance_and_z_layers")


def _draw_z_layers(axes: plt.Axes, params: ExtendedLinkParams, geometry: PhysicalLegGeometry) -> None:
    """Draw the axial layer bar chart of the physical geometry."""
    links = geometry.links
    entries: list[tuple[str, ZSpan, str]] = [
        ("prox_L", links.prox_l.z_span, PALETTE["blue"]),
        ("dist_L", links.dist_l.z_span, PALETTE["blue"]),
        ("toe", links.toe.z_span, PALETTE["green"]),
        ("foot_pad", geometry.foot_pad.z_span if geometry.foot_pad else ZSpan(0.0, 1.0), PALETTE["sky"]),
        ("prox_R", links.prox_r.z_span, PALETTE["orange"]),
        ("dist_R", links.dist_r.z_span, PALETTE["orange"]),
        ("chassis_bracket", geometry.bracket.z_span if geometry.bracket else ZSpan(0.0, 1.0), PALETTE["black"]),
        ("motor_A / motor_B", geometry.motor_cans.motor_a.z_span if geometry.motor_cans else ZSpan(0.0, 1.0), PALETTE["yellow"]),
        ("bolt_A .. bolt_P", geometry.bolt_heads.a.z_span if geometry.bolt_heads else ZSpan(0.0, 1.0), PALETTE["grey"]),
        ("spacer_A .. spacer_P", geometry.spacers.a.z_span if geometry.spacers else ZSpan(0.0, 1.0), PALETTE["grey"]),
    ]
    for index, (name, span, colour) in enumerate(entries):
        axes.barh(
            index,
            span.z_max_mm - span.z_min_mm,
            left=span.z_min_mm,
            height=0.55,
            color=colour,
            edgecolor="0.2",
            linewidth=0.6,
        )
        axes.text(
            span.z_max_mm + 1.5,
            index,
            f"[{span.z_min_mm:.0f}, {span.z_max_mm:.0f}]",
            va="center",
            fontsize=8.5,
        )
    axes.set_yticks(range(len(entries)))
    axes.set_yticklabels([name for name, _span, _colour in entries], fontsize=9)
    axes.set_xlabel("axial position z [mm]")
    axes.set_title("Axial layers (ZSpan)")
    axes.set_xlim(-56.0, 34.0)
    axes.grid(axis="y", visible=False)


def table_05(
    assessments: Sequence[CandidateAssessment], out_dir: Path
) -> tuple[Path, Path]:
    """Write the clearance summary table."""
    header = [
        "candidate",
        "closest_pair",
        "min_clearance_mm",
        "worst_time_s",
        "worst_phase",
        "worst_sample_index",
        "min_hinge_angle_deg",
        "critical_hinge",
        "active_body_pairs",
        "checked_pairs",
        "verdict",
        "findings",
    ]
    rows: list[list[Any]] = []
    for assessment in assessments:
        clearance = assessment.clearance
        checked = [item for item in clearance.pair_summaries if item.checked]
        rows.append(
            [
                assessment.candidate.name,
                " / ".join(assessment.closest_pair) if assessment.closest_pair else "n/a",
                assessment.clearance_min_mm,
                clearance.worst_time_s,
                clearance.worst_phase or "",
                clearance.worst_sample_index,
                assessment.min_hinge_angle_deg,
                assessment.hinge_name,
                assessment.active_pair_count,
                len(clearance.pair_summaries),
                "pass" if assessment.clearance_passed else "fail",
                " | ".join(finding.message for finding in clearance.findings),
            ]
        )
    return write_table(
        out_dir / "table_05_clearance_summary",
        header,
        rows,
        title="Table 5 - physical clearance summary of the showcase candidates",
        notes=[
            "The clearance check is the production 2.5D body-pair and hinge check "
            "of five_bar.clearance.",
            "A pair whose axial gap exceeds the axial clearance is skipped; only "
            "the Z-active pairs are measured.",
            "min_clearance_mm is the smallest measured surface-to-surface "
            "distance over the whole cycle.",
        ],
    )


# --------------------------------------------------------------------------
# Figure 6: the candidate/scenario matrix
# --------------------------------------------------------------------------


def _blank_axes(axes: plt.Axes) -> None:
    """Hide the ticks and the frame of a text-only axes.

    ``set_axis_off()`` would take the axes out of the constrained layout,
    which collapses the gridspec cell to zero.  Hiding the decorations
    keeps the panel measurable.
    """
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)


def _cell_lookup(report: ComparisonMatrixReport) -> dict[tuple[str, str], Any]:
    """The cells of a comparison report, keyed by candidate and scenario."""
    lookup: dict[tuple[str, str], Any] = {}
    for candidate in report.candidates:
        for cell in candidate.cells:
            lookup[(cell.candidate_name, cell.scenario_name)] = cell
    return lookup


def _draw_verdict_heatmap(
    axes: plt.Axes,
    report: ComparisonMatrixReport,
    names: Sequence[str],
    scenarios: Sequence[str],
    title: str,
    *,
    show_y_labels: bool = True,
) -> None:
    """Draw the verdict heatmap of one datasheet."""
    lookup = _cell_lookup(report)
    matrix = np.empty((len(names), len(scenarios)), dtype=object)
    for row, name in enumerate(names):
        for column, scenario in enumerate(scenarios):
            cell = lookup.get((name, scenario))
            matrix[row, column] = cell.verdict if cell is not None else "not_verified"
    codes = np.zeros_like(matrix, dtype=np.float64)
    for row in range(len(names)):
        for column in range(len(scenarios)):
            codes[row, column] = list(VERDICT_COLOURS).index(matrix[row, column])
    cmap = ListedColormap(
        [VERDICT_COLOURS[key] for key in ("pass", "not_verified", "fail")]
    )
    axes.imshow(codes, cmap=cmap, vmin=-0.5, vmax=2.5, aspect="auto")
    for row in range(len(names)):
        for column in range(len(scenarios)):
            axes.text(
                column,
                row,
                matrix[row, column],
                ha="center",
                va="center",
                fontsize=10,
                color="black",
                fontweight="bold",
            )
    axes.set_xticks(range(len(scenarios)))
    axes.set_xticklabels(scenarios, fontsize=10)
    axes.set_yticks(range(len(names)))
    if show_y_labels:
        axes.set_yticklabels(names, fontsize=10)
    else:
        axes.set_yticklabels([])
    axes.set_title(title, fontsize=11)
    axes.grid(False)


def _draw_utilisation_heatmap(
    axes: plt.Axes,
    colourbar_axes: plt.Axes,
    report: ComparisonMatrixReport,
    names: Sequence[str],
    scenarios: Sequence[str],
) -> None:
    """Draw the worst-utilization heatmap of a comparison report."""
    lookup = _cell_lookup(report)
    matrix = np.zeros((len(names), len(scenarios)), dtype=np.float64)
    for row, name in enumerate(names):
        for column, scenario in enumerate(scenarios):
            cell = lookup.get((name, scenario))
            matrix[row, column] = (
                float(cell.worst_actuator_utilization) if cell is not None else float("nan")
            )
    finite = matrix[np.isfinite(matrix)]
    upper = max(1.0, float(finite.max()) * 1.05) if finite.size else 1.0
    colour_map = plt.get_cmap("viridis").copy()
    colour_map.set_bad("#E6E6E6")
    image = axes.imshow(
        np.ma.masked_invalid(matrix),
        cmap=colour_map,
        vmin=0.0,
        vmax=upper,
        aspect="auto",
    )
    for row in range(len(names)):
        for column in range(len(scenarios)):
            value = matrix[row, column]
            if not np.isfinite(value):
                axes.text(
                    column,
                    row,
                    "n/a",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="0.35",
                )
                continue
            axes.text(
                column,
                row,
                f"{value * 100.0:.0f} %",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if value > upper * 0.55 else "black",
            )
    axes.set_xticks(range(len(scenarios)))
    axes.set_xticklabels(scenarios, fontsize=10)
    axes.set_yticks(range(len(names)))
    axes.set_yticklabels(names, fontsize=10)
    axes.set_title(
        "Worst actuator utilization per cell (worst over the datasheets of the track)",
        fontsize=12,
    )
    axes.grid(False)
    owner = axes.get_figure()
    assert owner is not None
    colourbar_axes.set_xticks([])
    colourbar_axes.set_yticks([])
    owner.colorbar(image, cax=colourbar_axes)


def figure_06(
    track: ActuatorTrack,
    reports: Sequence[ComparisonMatrixReport],
    merged: ComparisonMatrixReport,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Build the candidate/scenario matrix figure of one actuator track.

    One verdict heatmap is drawn per datasheet of the track, so a missing
    datasheet field shows up as ``not_verified`` instead of being hidden by
    the worst datasheet of the track.  The utilization heatmap and the
    trade-off bars use the merged view, where a candidate has to survive
    every datasheet of the track.
    """
    names = [candidate.design.name for candidate in merged.candidates]
    scenarios = list(merged.scenario_names)
    columns = max(len(reports), 1)

    figure = plt.figure(figsize=(5.4 * columns, 15.0), layout="constrained")
    grid = figure.add_gridspec(4, columns + 1, height_ratios=[1.0, 1.0, 1.25, 1.0])

    for index, report in enumerate(reports):
        axes = figure.add_subplot(grid[0, index])
        _draw_verdict_heatmap(
            axes,
            report,
            names,
            scenarios,
            track.specs[index][0],
            show_y_labels=index == 0,
        )

    utilisation_axes = figure.add_subplot(grid[1, :columns])
    colourbar_axes = figure.add_subplot(grid[1, columns])
    _draw_utilisation_heatmap(
        utilisation_axes, colourbar_axes, merged, names, scenarios
    )

    bars = figure.add_subplot(grid[2, :])
    _draw_tradeoff_bars(bars, merged, track)

    reasons_axes = figure.add_subplot(grid[3, :])
    _blank_axes(reasons_axes)
    reasons_axes.set_title(
        "Exact TradeOffReason strings from compare_candidate_designs", fontsize=12
    )
    messages = [reason.message for reason in merged.tradeoffs]
    if messages:
        reasons_axes.text(
            0.0,
            0.98,
            "\n".join(f"- {message}" for message in messages),
            transform=reasons_axes.transAxes,
            fontsize=9.5,
            va="top",
            ha="left",
            wrap=True,
        )
    else:
        reasons_axes.text(
            0.0,
            0.98,
            "- no passing pair produced a measured trade-off in this track",
            transform=reasons_axes.transAxes,
            fontsize=9.5,
            va="top",
            ha="left",
            wrap=True,
        )

    figure.suptitle(
        f"Figure 6 - candidate / scenario matrix, {track.title}",
        fontsize=15,
        fontweight="bold",
    )
    return save_figure(figure, out_dir / track.folder / "fig06_candidate_scenario_matrix")


def _draw_tradeoff_bars(
    axes: plt.Axes, report: ComparisonMatrixReport, track: ActuatorTrack
) -> None:
    """Draw the grouped trade-off bars of the candidate comparison."""
    names = [candidate.design.name for candidate in report.candidates]
    lengths = [candidate.design.params.total_length for candidate in report.candidates]
    utilisations = [candidate.worst_actuator_utilization for candidate in report.candidates]
    clearances = [candidate.minimum_clearance_mm for candidate in report.candidates]

    groups = (
        ("Total moving length [mm]", lengths, PALETTE["blue"], 1.0),
        ("Worst motor utilization [%]", [value * 100.0 for value in utilisations], PALETTE["orange"], 1.0),
        ("Min clearance [mm]", clearances, PALETTE["green"], 1.0),
    )
    positions = np.arange(len(names), dtype=np.float64)
    width = 0.26
    for index, (label, values, colour, scale) in enumerate(groups):
        bars = axes.bar(
            positions + (index - 1) * width,
            [value * scale for value in values],
            width=width,
            color=colour,
            label=label,
            zorder=3,
        )
        for bar, value in zip(bars, values):
            axes.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{value * scale:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    axes.set_xticks(positions)
    axes.set_xticklabels(names, fontsize=10)
    axes.set_ylabel("value (see the legend for the unit)")
    axes.set_title("Grouped trade-off bars")
    axes.legend(loc="upper right", fontsize=9, frameon=False)


def table_06(
    track: ActuatorTrack,
    report: ComparisonMatrixReport,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write the candidate/scenario matrix table of one track."""
    header = [
        "candidate",
        "scenario",
        "verdict",
        "total_length_mm",
        "worst_actuator_utilization",
        "min_clearance_mm",
        "aggregate_tier",
        "rank",
        "findings",
    ]
    rows: list[list[Any]] = []
    for candidate in report.candidates:
        for cell in candidate.cells:
            rows.append(
                [
                    cell.candidate_name,
                    cell.scenario_name,
                    cell.verdict,
                    cell.total_length_mm,
                    cell.worst_actuator_utilization,
                    cell.min_clearance_mm,
                    candidate.tier,
                    candidate.rank if candidate.rank is not None else "",
                    " | ".join(cell.findings),
                ]
            )

    trade_header = [
        "candidate_name",
        "reference_name",
        "length_delta_mm",
        "scenario_names",
        "metric_deltas",
        "message",
    ]
    trade_rows = [
        [
            reason.candidate_name,
            reason.reference_name,
            reason.length_delta_mm,
            " / ".join(reason.scenario_names),
            " | ".join(
                f"{delta.metric}: {delta.before:.4f} -> {delta.after:.4f} {delta.unit}"
                for delta in reason.metric_deltas
            ),
            reason.message,
        ]
        for reason in report.tradeoffs
    ]

    csv_path = out_dir / track.folder / "table_06_candidate_matrix.csv"
    md_path = out_dir / track.folder / "table_06_candidate_matrix.md"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(
                [
                    item
                    if isinstance(item, str)
                    else _fmt(item, 4)
                    if isinstance(item, float)
                    else item
                    for item in row
                ]
            )

    lines = [
        f"# Table 6 - candidate / scenario matrix, {track.title}",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for row in rows:
        cells = []
        for item in row:
            if item is None:
                cells.append("n/a")
            elif isinstance(item, str):
                cells.append(item.replace("|", "\\|"))
            elif isinstance(item, float):
                cells.append(_fmt(item, 4))
            else:
                cells.append(str(item))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Trade-off reasons")
    lines.append("")
    lines.append("| " + " | ".join(trade_header) + " |")
    lines.append("|" + "|".join("---" for _ in trade_header) + "|")
    if trade_rows:
        for row in trade_rows:
            cells = []
            for item in row:
                if item is None:
                    cells.append("n/a")
                elif isinstance(item, str):
                    cells.append(item.replace("|", "\\|"))
                elif isinstance(item, float):
                    cells.append(_fmt(item, 4))
                else:
                    cells.append(str(item))
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append("| n/a | n/a | n/a | n/a | n/a | no passing pair produced a trade-off |")
    lines.append("")
    lines.append(f"- {track.note}")
    lines.append(
        "- A cell is `pass` only when the extended kinematics, the actuator "
        "check and the clearance check all pass. `not_verified` means a "
        "datasheet field was missing; `fail` means a known limit was exceeded."
    )
    lines.append(
        "- A candidate has to survive every datasheet of its track, so each "
        "cell reports the worst verdict, the worst utilization and the "
        "smallest clearance over the datasheets of the track."
    )
    lines.append(
        "- The trade-off reasons are the exact TradeOffReason strings of the "
        "production comparator. The comparator only compares designs that pass "
        "every scenario of a run, so the reasons are taken from the scenarios "
        "that at least one candidate survives."
    )
    lines.append(
        "- The comparator builds one fresh cycle per cell and shares it between "
        "the actuator and the clearance check."
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


# --------------------------------------------------------------------------
# The asset index
# --------------------------------------------------------------------------


def write_assets_moc(
    out_dir: Path,
    assessments: Sequence[CandidateAssessment],
    trap: DensityTrap,
    mode_report: Sequence[dict[str, Any]],
    track_reports: dict[str, ComparisonMatrixReport],
    track_stats: dict[str, list[dict[str, Any]]],
    files: Sequence[Path],
    *,
    fast: bool,
) -> Path:
    """Write the asset index of the presentation."""
    lines: list[str] = []
    lines.append("# Presentation assets - MECH6910Y robotic leg")
    lines.append("")
    lines.append(
        "Generated by `scripts/generate_presentation_assets.py`. Every figure and "
        "every number below comes from the production engine in `src/five_bar`; "
        "the script never hand-enters a result."
    )
    lines.append("")
    lines.append(
        f"- Arena: {BOX.width_mm:.0f} x {BOX.height_mm:.0f} mm box, "
        f"{BOX.wall_clearance_mm:.0f} mm wall clearance, motors at "
        f"A = {MOUNT.motor_a[0]:.0f}, {MOUNT.motor_a[1]:.0f} mm and "
        f"B = {MOUNT.motor_b[0]:.0f}, {MOUNT.motor_b[1]:.0f} mm "
        f"(d = {BASE_SPACING_MM:.0f} mm)."
    )
    lines.append(
        f"- Gaits: ride height {RIDE_HEIGHT_MM:.0f} mm, stance travel "
        f"{STANCE_TRAVEL_MM:.0f} mm, swing clearance {SWING_CLEARANCE_MM:.0f} mm, "
        f"stride centre {STRIDE_CENTER_MM:.0f} mm (d/2 in the chassis frame), "
        f"duty factor {DUTY_FACTOR:.2f}, cycle period {CYCLE_PERIOD_S:.2f} s."
    )
    lines.append(
        f"- Guard: the knee ground-strike guard demands "
        f"{GROUND_CLEARANCE_MM:.1f} mm below the lowest point of the end effector."
    )
    lines.append(
        f"- Working mode: {WORKING_MODE[0]:+d}, {WORKING_MODE[1]:+d} "
        "(the crossed five-bar)."
    )
    lines.append(f"- Load case: a {BODY_MASS_KG:.0f} kg quadruped.")
    lines.append(f"- Run mode: {'--fast (CI smoke run)' if fast else 'full'}")
    lines.append("")
    lines.append("## Where this belongs")
    lines.append("")
    lines.append("- [Project map](../../MOC.md)")
    lines.append("- [How it works](../../HOW_IT_WORKS.md)")
    lines.append("")
    lines.append("## Scenarios of the candidate matrix")
    lines.append("")
    lines.append("| scenario | gait | load case |")
    lines.append("|---|---|---|")
    lines.append(
        "| Standing | duty 0.90, 2.0 mm travel, 0.5 mm swing clearance, 2.00 s | "
        f"standing_4_leg, ({LOAD_STANDING.stance_grf_n[0]:.1f}, "
        f"{LOAD_STANDING.stance_grf_n[1]:.2f}) N |"
    )
    lines.append(
        f"| Normal Walk | duty {DUTY_FACTOR:.2f}, {STANCE_TRAVEL_MM:.1f} mm travel, "
        f"{SWING_CLEARANCE_MM:.1f} mm swing clearance, {CYCLE_PERIOD_S:.2f} s | "
        f"standing_4_leg, ({LOAD_STANDING.stance_grf_n[0]:.1f}, "
        f"{LOAD_STANDING.stance_grf_n[1]:.2f}) N |"
    )
    lines.append(
        "| Dynamic Trot | duty 0.50, 80.0 mm travel, 25.0 mm swing clearance, 0.60 s | "
        f"trot_2_leg, ({LOAD_TROT.stance_grf_n[0]:.1f}, "
        f"{LOAD_TROT.stance_grf_n[1]:.2f}) N |"
    )
    lines.append("")
    lines.append(
        "The suite offers no walking ground-reaction force, so the walk is "
        "measured with the standing load and a walking motion."
    )
    lines.append("")
    lines.append("## Working-mode census of the arena")
    lines.append("")
    lines.append(
        "Every branch combination is measured on both arena paths with the "
        "declared baseline leg. Only the crossed mode keeps the knee "
        "ground-strike guard; the open branches put a knee below the foot."
    )
    lines.append("")
    lines.append(
        "| mode (sigma_L, sigma_R) | feasible | rejection reasons | ground violation [mm] "
        "| Path A branch coverage | Path B branch coverage | mu1 min | mu2 min |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in mode_report:
        lines.append(
            f"| {row['mode'][0]:+d}, {row['mode'][1]:+d} | "
            f"{'yes' if row['feasible'] else 'no'} | {row['reasons']} | "
            f"{row['ground_violation_mm']:.2f} | "
            f"{row['path_a_branch_coverage']} | {row['path_b_branch_coverage']} | "
            f"{row['mu1_min']:.4f} | {row['mu2_min']:.4f} |"
        )
    lines.append("")
    lines.append("## Figures")
    lines.append("")

    figure_notes = {
        "fig01_synthesis_and_dense_trap": (
            "Which candidate should we build, and can a coarse verification be trusted?",
            "The overlay shows the tracked foot path and the tracked skeleton of "
            "every candidate in the 250 x 250 mm arena. The margin trace shows "
            "the same design evaluated at 5 mm and at 1 mm sampling.",
        ),
        "fig02_dual_gait_stroboscopic": (
            "Can one leg walk on the flat and climb a step without hitting the ground?",
            "Ghost poses of the same leg on Path A and Path B, with the "
            "knee ground-strike guard margin plotted underneath each panel.",
        ),
        "fig03_gait_kinematics_comparison": (
            "Why does the swing profile change the hip speeds?",
            "Four stacked time series over one cycle: foot position, horizontal "
            "foot velocity, hip angles and hip angular speeds, for the cycloid "
            "and the velocity-matched swing profiles.",
        ),
        "fig05_physical_clearance_and_z_layers": (
            "Do the real parts fit together, and can they be assembled?",
            "A 2.5D assembly of the worst-case pose with the closest-pair "
            "witnesses, the axial layer chart, the full-cycle minimum body "
            "clearance and the interior hinge folding angles.",
        ),
    }
    for stem, (question, description) in figure_notes.items():
        png = f"{stem}.png"
        svg = f"{stem}.svg"
        lines.append(f"### [{stem}]({png})")
        lines.append("")
        lines.append(f"**Slide question:** {question}")
        lines.append("")
        lines.append(description)
        lines.append("")
        lines.append(f"- PNG: [{png}]({png})")
        lines.append(f"- SVG: [{svg}]({svg})")
        lines.append("")

    for track in TRACKS:
        folder = track.folder
        lines.append(f"### [{folder}/fig04_actuator_torque_speed_envelope]({folder}/fig04_actuator_torque_speed_envelope.png)")
        lines.append("")
        lines.append("**Slide question:** Does the motor survive the motion, and where exactly does it fail?")
        lines.append("")
        lines.append(
            f"{track.title}. Each panel draws the instantaneous (|q_dot|, |tau|) "
            "operating locus of one candidate against one datasheet, with the "
            "peak ceiling, the stall-to-no-load droop, the maximum speed wall and "
            f"the continuous thermal line. {track.note}"
        )
        lines.append("")
        lines.append(f"- PNG: [{folder}/fig04_actuator_torque_speed_envelope.png]({folder}/fig04_actuator_torque_speed_envelope.png)")
        lines.append(f"- SVG: [{folder}/fig04_actuator_torque_speed_envelope.svg]({folder}/fig04_actuator_torque_speed_envelope.svg)")
        lines.append("")
        lines.append(f"### [{folder}/fig06_candidate_scenario_matrix]({folder}/fig06_candidate_scenario_matrix.png)")
        lines.append("")
        lines.append("**Slide question:** Which candidate passes which scenario, and what does the extra length buy?")
        lines.append("")
        lines.append(
            "The verdict heatmap, the utilization heatmap and the grouped "
            "trade-off bars of the candidate comparison, with the exact "
            "TradeOffReason strings of the production comparator."
        )
        lines.append("")
        lines.append(f"- PNG: [{folder}/fig06_candidate_scenario_matrix.png]({folder}/fig06_candidate_scenario_matrix.png)")
        lines.append(f"- SVG: [{folder}/fig06_candidate_scenario_matrix.svg]({folder}/fig06_candidate_scenario_matrix.svg)")
        lines.append("")

    lines.append("## Tables")
    lines.append("")
    table_notes = {
        "table_01_synthesis_tradeoff": (
            "table_01_synthesis_tradeoff",
            "The synthesis trade-off of the showcase candidates, including the "
            "+-0.5 mm corner tolerance pass ratio of every candidate.",
        ),
        "table_02_dual_gait_metrics": (
            "table_02_dual_gait_metrics",
            "The dual-gait metrics of every candidate on both arena paths.",
        ),
        "data_03_gait_timeseries": (
            "data_03_gait_timeseries",
            "The full gait time series behind Figure 3.",
        ),
        "table_05_clearance_summary": (
            "table_05_clearance_summary",
            "The physical clearance summary of every candidate.",
        ),
    }
    for stem, (_name, description) in table_notes.items():
        lines.append(f"- [{stem}.csv]({stem}.csv) - {description}")
        lines.append(f"- [{stem}.md]({stem}.md) - the same table, readable.")
    for track in TRACKS:
        for stem, description in (
            (
                "table_04_actuator_sizing",
                "the actuator sizing of every candidate, datasheet and load case.",
            ),
            (
                "table_06_candidate_matrix",
                "the candidate/scenario matrix and the trade-off reasons.",
            ),
        ):
            lines.append(
                f"- [{track.folder}/{stem}.csv]({track.folder}/{stem}.csv) - {description}"
            )
            lines.append(
                f"- [{track.folder}/{stem}.md]({track.folder}/{stem}.md) - the same table, readable."
            )
    lines.append("")

    lines.append("## Key numbers")
    lines.append("")
    lines.append("| candidate | total moving length [mm] | mu1 min | mu2 min | +-0.5 mm corner pass ratio | min clearance [mm] |")
    lines.append("|---|---|---|---|---|---|")
    for assessment in assessments:
        lines.append(
            f"| {assessment.candidate.name} | "
            f"{assessment.candidate.params.total_length:.2f} | "
            f"{assessment.report.obs_mu1_min:.4f} | "
            f"{assessment.report.obs_mu2_min:.4f} | "
            f"{assessment.tolerance_pass_count}/{assessment.tolerance_total_count} | "
            f"{assessment.clearance_min_mm:.2f} |"
        )
    lines.append("")
    lines.append(
        f"- Dense-verification trap: `{trap.label}` is feasible at "
        f"{trap.coarse_spacing_mm:.1f} mm sampling "
        f"(found_feasible = {trap.found_feasible}) and infeasible at "
        f"{trap.dense_spacing_mm:.1f} mm "
        f"(verified_feasible = {trap.verified_feasible})."
    )
    for assessment in assessments:
        if assessment.clearance_passed:
            continue
        lines.append(
            f"- {assessment.candidate.name} fails the physical clearance check: "
            f"the closest pair is "
            f"{' / '.join(assessment.closest_pair) if assessment.closest_pair else 'n/a'} "
            f"at {assessment.clearance_min_mm:.2f} mm, and the tightest hinge "
            f"folds to {assessment.min_hinge_angle_deg:.2f} deg "
            f"({assessment.hinge_name})."
        )
    for track in TRACKS:
        report = track_reports.get(track.key)
        if report is None:
            continue
        passing = [
            candidate.design.name for candidate in report.candidates if candidate.tier == "pass"
        ]
        lines.append(
            f"- {track.title}: candidates that pass every scenario of the track: "
            f"{', '.join(passing) if passing else 'none'}; "
            f"ranked: {', '.join(report.ranked_design_names) if report.ranked_design_names else 'none'}."
        )
        lines.append(
            "  The merged tier of a candidate is its worst cell over the "
            "datasheets of the track, so the dynamic trot excludes every "
            "candidate of the showcase set with these motors. Figure 6 shows "
            "the per-datasheet verdicts."
        )
        for stat in track_stats.get(track.key, []):
            lines.append(
                f"  - {stat['actuator_spec']} / {stat['load_case']}: "
                f"{stat['verdict']}"
                + (
                    f" ({stat['detail']})"
                    if stat.get("detail")
                    else ""
                )
            )
    lines.append("")
    lines.append("## How the assets were produced")
    lines.append("")
    lines.append("```text")
    lines.append("python scripts/generate_presentation_assets.py          # full assets")
    lines.append("python scripts/generate_presentation_assets.py --fast   # CI smoke run")
    lines.append("```")
    lines.append("")
    lines.append(
        "The run is deterministic: fixed differential-evolution seeds, a "
        "deterministic pattern search for the toe candidate, and the Agg "
        "Matplotlib backend with fixed font settings."
    )
    lines.append("")
    lines.append("## File list")
    lines.append("")
    for path in sorted(files, key=lambda item: str(item).lower()):
        relative = path.relative_to(out_dir).as_posix()
        lines.append(f"- [{relative}]({relative})")
    lines.append("")

    moc_path = out_dir / "ASSETS_MOC.md"
    moc_path.parent.mkdir(parents=True, exist_ok=True)
    moc_path.write_text("\n".join(lines), encoding="utf-8")
    return moc_path


# --------------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------------


def generate_assets(out_dir: Path, *, fast: bool = False) -> list[Path]:
    """Generate every presentation asset and return the written files."""
    _apply_style()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    n_samples = 60 if fast else 200
    ghost_count = 5 if fast else 9

    config = arena_eval_config()
    geometry = arena_geometry()
    cycle, path_a, path_b = arena_paths(n_samples)

    candidates = build_candidates(path_a, path_b, config, cycle, geometry, fast=fast)
    assessments = assess_candidates(
        candidates, path_a, path_b, config, cycle, geometry
    )
    mode_report = arena_mode_report(path_a, path_b, candidates[0].params, config)

    size_candidate = next(
        assessment
        for assessment in assessments
        if assessment.candidate.name == "Minimize Size"
    )
    trap = find_density_trap(
        path_a, path_b, config, size_candidate.candidate.params, fast=fast
    )

    files: list[Path] = []

    png, svg = figure_01(assessments, trap, config, out_dir)
    files.extend([png, svg])
    files.extend(table_01(assessments, out_dir))

    toe_assessment = next(
        assessment
        for assessment in assessments
        if assessment.candidate.name == "Asymmetric + Toe"
    )
    png, svg = figure_02(toe_assessment, out_dir, ghost_count=ghost_count)
    files.extend([png, svg])
    files.extend(table_02(assessments, path_a, path_b, config, out_dir))

    figure_candidate = toe_assessment.candidate.params
    png, svg = figure_03(figure_candidate, out_dir, n_samples=n_samples)
    files.extend([png, svg])
    files.extend(data_03(figure_candidate, out_dir, n_samples=n_samples))

    png, svg = figure_05(
        toe_assessment,
        cycle,
        geometry,
        ClearanceConfig(mode=WORKING_MODE),
        out_dir,
    )
    files.extend([png, svg])
    files.extend(table_05(assessments, out_dir))

    designs = build_candidate_designs(candidates, config)
    track_reports: dict[str, ComparisonMatrixReport] = {}
    track_stats: dict[str, list[dict[str, Any]]] = {}
    for track in TRACKS:
        per_spec: list[ComparisonMatrixReport] = []
        scenarios = build_scenarios(geometry, track.specs[0][1], n_samples)
        for _spec_name, spec in track.specs:
            scenarios = build_scenarios(geometry, spec, n_samples)
            per_spec.append(compare_candidate_designs(designs, scenarios))

        # The production comparator only compares designs that pass every
        # scenario, so the trade-off reasons are taken from the scenarios
        # that at least one candidate survives.
        survivable = [
            scenario
            for scenario in scenarios
            if any(
                cell.verdict == "pass"
                for per in per_spec
                for candidate in per.candidates
                for cell in candidate.cells
                if cell.scenario_name == scenario.name
            )
        ]
        tradeoff_reports: list[ComparisonMatrixReport] = []
        if survivable:
            names = {scenario.name for scenario in survivable}
            for _spec_name, spec in track.specs:
                subset = tuple(
                    scenario
                    for scenario in build_scenarios(geometry, spec, n_samples)
                    if scenario.name in names
                )
                tradeoff_reports.append(compare_candidate_designs(designs, subset))

        report = merge_track_reports(per_spec, tradeoff_reports=tradeoff_reports)
        track_reports[track.key] = report
        track_stats[track.key] = _track_statistics(track, candidates, cycle)

        png, svg = figure_04(track, candidates, cycle, out_dir)
        files.extend([png, svg])
        files.extend(table_04(track, candidates, cycle, out_dir))

        png, svg = figure_06(track, per_spec, report, out_dir)
        files.extend([png, svg])
        files.extend(table_06(track, report, out_dir))

    moc = write_assets_moc(
        out_dir,
        assessments,
        trap,
        mode_report,
        track_reports,
        track_stats,
        files,
        fast=fast,
    )
    files.append(moc)
    return files


def _track_statistics(
    track: ActuatorTrack,
    candidates: Sequence[Candidate],
    cycle: WalkingCycle,
) -> list[dict[str, Any]]:
    """One summary line per datasheet and load case of a track."""
    stats: list[dict[str, Any]] = []
    for spec_name, spec in track.specs:
        for load_case in (LOAD_STANDING, LOAD_TROT):
            worst_verdict = "pass"
            worst_detail = ""
            worst_utilisation = 0.0
            for candidate in candidates:
                report = evaluate_actuator_requirements(
                    candidate.params,
                    cycle,
                    (load_case,),
                    ActuatorSpecs.symmetric(spec),
                    ActuatorEvalConfig(mode=WORKING_MODE),
                )
                if report.verdict == "fail":
                    worst_verdict = "fail"
                elif report.verdict == "not_verified" and worst_verdict == "pass":
                    worst_verdict = "not_verified"
                for case_report in report.case_reports:
                    for name in (
                        "torque_speed_utilization",
                        "speed_utilization",
                        "continuous_utilization",
                    ):
                        values = np.asarray(getattr(case_report, name), dtype=np.float64)
                        finite = values[np.isfinite(values)]
                        if finite.size:
                            worst_utilisation = max(
                                worst_utilisation, float(np.max(finite))
                            )
                failures = [
                    finding for finding in report.findings if finding.verdict == "fail"
                ]
                if failures and not worst_detail:
                    worst = failures[0]
                    worst_detail = (
                        f"{worst.code} at {worst.time_s:.2f} s"
                        if worst.time_s is not None
                        else worst.code
                    )
            stats.append(
                {
                    "actuator_spec": spec_name,
                    "load_case": load_case.name,
                    "verdict": worst_verdict,
                    "detail": worst_detail,
                    "utilisation": worst_utilisation,
                }
            )
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    """The command-line entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate the MECH6910Y presentation figures and tables. "
            "The run is deterministic and headless."
        )
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="use tiny search budgets and few samples, for a CI smoke run",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "docs" / "presentation_assets",
        help="the output root (default: docs/presentation_assets)",
    )
    arguments = parser.parse_args(list(argv) if argv is not None else None)

    files = generate_assets(arguments.out, fast=arguments.fast)
    print(f"wrote {len(files)} files into {arguments.out.resolve()}")
    for path in files:
        print(f"  {path.relative_to(arguments.out.resolve()).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Class-demo preset definitions and instant pre-run result hydration (--demo mode)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from leg_studio_v2.core.evaluator import (
    check_fabrication_tolerance,
    evaluate_paths,
    verify_paths,
)
from leg_studio_v2.core.io_project import ProjectState
from leg_studio_v2.core.types import GOALS, MechanismParams, OptimizationResult

DEMO_PRESETS_DIR = Path(__file__).resolve().parents[1] / "demo_presets"


@dataclass(frozen=True, slots=True)
class DemoPreset:
    key: str
    button_label: str
    menu_label: str
    filename: str
    target_tab_index: int
    initial_walk_index: int
    has_prerun: bool
    always_hydrate_prerun: bool
    preferred_goal: str | None
    status_hint: str

    @property
    def path(self) -> Path:
        return DEMO_PRESETS_DIR / self.filename


DEMO_PRESETS: tuple[DemoPreset, ...] = (
    DemoPreset(
        key="design_rescue",
        button_label="1. Design Rescue (3-Goal)",
        menu_label="&1. Design Rescue: Bad Guess -> 3-Goal Trade-Off",
        filename="01_design_rescue_3goal.json",
        target_tab_index=0,
        initial_walk_index=0,
        has_prerun=True,
        always_hydrate_prerun=False,
        preferred_goal=None,
        status_hint=(
            "Loaded Act 1 (Bad guess a=55, b=115 fails reach). "
            "Click 'Run 3-Goal Optimize' or 'Load Pre-Run Results' to pass 3/3 goals."
        ),
    ),
    DemoPreset(
        key="multi_gait",
        button_label="2. Multi-Gait (3 Paths)",
        menu_label="&2. Multi-Gait Synthesis (Flat + Stair + Obstacle)",
        filename="02_multi_gait_3path.json",
        target_tab_index=0,
        initial_walk_index=2,
        has_prerun=True,
        always_hydrate_prerun=False,
        preferred_goal=None,
        status_hint=(
            "Loaded Act 2 (Flat Walk + Stair Climb + Obstacle Step). "
            "Single-gait leg fails Obstacle Step; optimize all 3 paths or load backup."
        ),
    ),
    DemoPreset(
        key="multi_stair_heights",
        button_label="2B. 3 Stair Heights",
        menu_label="&2B. Staircase Heights (1.0x / 1.5x / 2.0x)",
        filename="02b_multi_stair_heights.json",
        target_tab_index=0,
        initial_walk_index=2,
        has_prerun=True,
        always_hydrate_prerun=False,
        preferred_goal=None,
        status_hint=(
            "Loaded Act 2B (3 staircase heights: 1.0x / 1.5x / 2.0x). "
            "Single-gait leg fails 2.0x stair; optimize all 3 heights or load backup."
        ),
    ),
    DemoPreset(
        key="stock_crank_motor",
        button_label="3. Stock Crank && Motor",
        menu_label="&3. Stock Crank (lock a=85mm) & Motor Envelope",
        filename="03_stock_crank_motor_limits.json",
        target_tab_index=3,
        initial_walk_index=1,
        has_prerun=True,
        always_hydrate_prerun=True,
        preferred_goal="balanced",
        status_hint=(
            "Loaded Act 3: Stock crank locked at a=85 mm (CubeMars AK60-6). "
            "Inspect multi-speed torque-speed loops vs motor limits."
        ),
    ),
    DemoPreset(
        key="envelope_limit",
        button_label="4. Envelope Limit",
        menu_label="&4. Honest Envelope Limit (Fail-Closed Check)",
        filename="04_envelope_limit_fail_closed.json",
        target_tab_index=0,
        initial_walk_index=1,
        has_prerun=True,
        always_hydrate_prerun=False,
        preferred_goal=None,
        status_hint=(
            "Loaded Act 4 (Extreme Stair 3.5x): physically beyond box/reach envelope. "
            "Optimize or load backup to inspect honest fail-closed diagnostics."
        ),
    ),
    DemoPreset(
        key="heavy_load_3d_bom",
        button_label="5. 3D, BOM && Exports",
        menu_label="&5. Heavy-Load Sizing (60-140 N), 3D Assembly & BOM",
        filename="05_heavy_load_3d_bom.json",
        target_tab_index=4,
        initial_walk_index=0,
        has_prerun=True,
        always_hydrate_prerun=True,
        preferred_goal="balanced",
        status_hint=(
            "Loaded Act 5 (60-140 N PLA range, Balanced): auto-sized 2.0 mm links, "
            "3D Z-stack assembly, BOM, STL & motor CSV ready."
        ),
    ),
)

DEMO_PRESET_MAP: dict[str, DemoPreset] = {preset.key: preset for preset in DEMO_PRESETS}


def hydrate_prerun_results(project: ProjectState) -> dict[str, OptimizationResult]:
    """Reconstruct full OptimizationResult objects from serialized project optimization_results."""
    stored = project.optimization_results
    if not stored:
        raise ValueError("Preset contains no pre-run optimization_results.")
    results: dict[str, OptimizationResult] = {}
    for goal in GOALS:
        entry = stored.get(goal)
        if not isinstance(entry, dict):
            continue
        p_dict = entry["params"]
        params = MechanismParams(
            float(p_dict["d_mm"]),
            float(p_dict["a_mm"]),
            float(p_dict["b_mm"]),
            tuple(float(v) for v in p_dict["motor_a"]),
            tuple(float(v) for v in p_dict["motor_b"]),
        )
        coarse = evaluate_paths(params, project.paths, project.eval_config, goal)
        dense = verify_paths(params, project.paths, project.eval_config, goal)
        found = bool(coarse.strictly_feasible)
        verified = bool(dense.strictly_feasible)
        tolerance = check_fabrication_tolerance(params, project.paths, project.eval_config)
        results[goal] = OptimizationResult(
            goal=goal,
            success=found and verified,
            found_feasible=found,
            verified_feasible=verified,
            params=params,
            objective=float(coarse.objective),
            report=coarse,
            verified_report=dense,
            n_evaluations=int(entry.get("n_evaluations", 0)),
            runtime_s=float(entry.get("runtime_s", 0.0)),
            lock_a=bool(entry.get("lock_a", project.lock_a)),
            lock_b=bool(entry.get("lock_b", project.lock_b)),
            tolerance=tolerance,
        )
    if not results:
        raise ValueError("No valid goal records found in preset optimization_results.")
    return results

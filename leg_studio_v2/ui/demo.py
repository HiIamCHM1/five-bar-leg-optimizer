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
        key="pilot_240mm",
        button_label="1. Pilot 240mm (Fail)",
        menu_label="&1. Pilot: 240mm Box (Wall Fail)",
        filename="01_pilot_240mm_fail.json",
        target_tab_index=0,
        initial_walk_index=0,
        has_prerun=False,
        always_hydrate_prerun=False,
        preferred_goal=None,
        status_hint="Loaded Pilot 240x240 mm: left knee hits box_wall (why formal box expanded to 300x300 mm).",
    ),
    DemoPreset(
        key="case2_flat",
        button_label="2. Case 2: Flat Walk",
        menu_label="&2. Case 2: Flat Walk (300mm)",
        filename="02_case2_flat_walk_300mm.json",
        target_tab_index=0,
        initial_walk_index=0,
        has_prerun=True,
        always_hydrate_prerun=False,
        preferred_goal=None,
        status_hint="Loaded Case 2 (300x300 mm, 100 N PLA). Click 'Run 3-Goal Optimize' or 'Load Pre-Run Results'.",
    ),
    DemoPreset(
        key="case3a_transfer",
        button_label="3. Case 3A: 1.75x Transfer",
        menu_label="&3. Case 3A: Transfer Fail (1.75x)",
        filename="03_case3a_transfer_fail_175x.json",
        target_tab_index=0,
        initial_walk_index=1,
        has_prerun=True,
        always_hydrate_prerun=False,
        preferred_goal=None,
        status_hint="Loaded Case 3A: Case 2 Min-Size leg fails Stair 1.75x (reach). Optimize both paths or load backup.",
    ),
    DemoPreset(
        key="case3b_limit",
        button_label="4. Case 3B: 2.25x Limit",
        menu_label="&4. Case 3B: Envelope Limit (2.25x)",
        filename="04_case3b_limit_225x.json",
        target_tab_index=0,
        initial_walk_index=1,
        has_prerun=True,
        always_hydrate_prerun=False,
        preferred_goal=None,
        status_hint="Loaded Case 3B (Stair 2.25x, 103.5 mm span): beyond dual-path envelope. Optimize or load backup.",
    ),
    DemoPreset(
        key="fab_3d_bom",
        button_label="5. 3D Assembly && BOM",
        menu_label="&5. Manufacturability: 3D Assembly & BOM (Balanced)",
        filename="05_manufacturability_3d_bom_balanced.json",
        target_tab_index=4,
        initial_walk_index=0,
        has_prerun=True,
        always_hydrate_prerun=True,
        preferred_goal="balanced",
        status_hint="Loaded verified Balanced design (100 N PLA): 1.5 mm thickness, 3D Z-stack assembly, BOM & STL ready.",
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

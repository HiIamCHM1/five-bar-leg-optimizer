"""Generate validated V2 project JSON presets for class --demo mode.

Usage:
  python3 -m leg_studio_v2.demo_presets.build_demo_presets
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from leg_studio_v2.core.io_project import (
    LoadSpec,
    ManufacturingSpec,
    ProjectState,
    result_to_dict,
    save_project,
)
from leg_studio_v2.core.optimizer import optimize_three_goals
from leg_studio_v2.core.packaging import BoundingBox, MotorMount
from leg_studio_v2.core.paths import flat_walk, stair_up
from leg_studio_v2.core.types import EvalConfig, MechanismParams, TaskPath

OUT_DIR = Path(__file__).resolve().parent


def _scaled_stair(scale: float) -> TaskPath:
    base = stair_up()
    pts = np.array(base.points, dtype=float, copy=True)
    pts[:, 1] *= float(scale)
    return TaskPath(pts, f"Stair Up {scale:g}x", closed=True)


def main() -> int:
    mount = MotorMount((80.0, 180.0), (200.0, 180.0))
    load = LoadSpec(mode="single", value_n=100.0, landing_multiplier=2.0, target_safety_factor=2.0)
    mfg = ManufacturingSpec(material="PLA", auto_thickness=True, link_width_mm=20.0, bore_diameter_mm=5.0)
    path_flat = flat_walk()

    # 1. Pilot 240x240 mm wall failure
    box_240 = BoundingBox(width_mm=240.0, height_mm=240.0, wall_margin_mm=10.0)
    cfg_240 = EvalConfig(a_bounds=(60.0, 180.0), b_bounds=(50.0, 180.0), packaging_box=box_240)
    p1 = ProjectState(
        paths=(path_flat,),
        box=box_240,
        mount=mount,
        a_mm=70.0,
        b_mm=160.0,
        load=load,
        manufacturing=mfg,
        eval_config=cfg_240,
    )
    save_project(p1, OUT_DIR / "01_pilot_240mm_fail.json")

    # 2. Case 2: Flat Walk (300x300 mm)
    box_300 = BoundingBox(width_mm=300.0, height_mm=300.0, wall_margin_mm=10.0)
    cfg_300 = EvalConfig(a_bounds=(60.0, 180.0), b_bounds=(50.0, 180.0), packaging_box=box_300)
    init_default = MechanismParams(mount.distance, 70.0, 160.0, mount.motor_a, mount.motor_b)
    case2_results = optimize_three_goals((path_flat,), cfg_300, init_default)
    case2_dicts = {goal: result_to_dict(res) for goal, res in case2_results.items()}

    p2 = ProjectState(
        paths=(path_flat,),
        box=box_300,
        mount=mount,
        a_mm=70.0,
        b_mm=160.0,
        load=load,
        manufacturing=mfg,
        eval_config=cfg_300,
        optimization_results=case2_dicts,
    )
    save_project(p2, OUT_DIR / "02_case2_flat_walk_300mm.json")

    # 3. Case 3A: Unchanged Case 2 Minimize-Size leg fails on Stair Up 1.75x, recovers on dual-path optimize
    case2_min = case2_results["minimize_size"].params
    stair_175 = _scaled_stair(1.75)
    case3a_results = optimize_three_goals((path_flat, stair_175), cfg_300, case2_min)
    case3a_dicts = {goal: result_to_dict(res) for goal, res in case3a_results.items()}

    p3 = ProjectState(
        paths=(path_flat, stair_175),
        box=box_300,
        mount=mount,
        a_mm=float(case2_min.a),
        b_mm=float(case2_min.b),
        load=load,
        manufacturing=mfg,
        eval_config=cfg_300,
        optimization_results=case3a_dicts,
    )
    save_project(p3, OUT_DIR / "03_case3a_transfer_fail_175x.json")

    # 4. Case 3B: Envelope limit at Stair Up 2.25x (no verified design under tested search)
    stair_225 = _scaled_stair(2.25)
    case3b_results = optimize_three_goals((path_flat, stair_225), cfg_300, init_default)
    case3b_dicts = {goal: result_to_dict(res) for goal, res in case3b_results.items()}

    p4 = ProjectState(
        paths=(path_flat, stair_225),
        box=box_300,
        mount=mount,
        a_mm=70.0,
        b_mm=160.0,
        load=load,
        manufacturing=mfg,
        eval_config=cfg_300,
        optimization_results=case3b_dicts,
    )
    save_project(p4, OUT_DIR / "04_case3b_limit_225x.json")

    # 5. Manufacturability: 3D Assembly, Structural Sizing & BOM on verified Case 2 Balanced design
    case2_bal = case2_results["balanced"].params
    p5 = ProjectState(
        paths=(path_flat,),
        box=box_300,
        mount=mount,
        a_mm=float(case2_bal.a),
        b_mm=float(case2_bal.b),
        load=load,
        manufacturing=mfg,
        eval_config=cfg_300,
        optimization_results=case2_dicts,
    )
    save_project(p5, OUT_DIR / "05_manufacturability_3d_bom_balanced.json")

    print(f"Generated 5 demo presets in {OUT_DIR}")
    for name, res_map in (("Case 2", case2_results), ("Case 3A 1.75x", case3a_results), ("Case 3B 2.25x", case3b_results)):
        summary = ", ".join(
            f"{g}: {'PASS' if r.success else 'FAIL'} (a={r.params.a:.2f}, b={r.params.b:.2f}, L={r.params.total_length:.2f})"
            for g, r in res_map.items()
        )
        print(f"  {name}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

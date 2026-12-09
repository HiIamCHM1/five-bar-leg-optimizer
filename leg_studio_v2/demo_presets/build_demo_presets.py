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
    MotorSelection,
    ProjectState,
    result_to_dict,
    save_project,
)
from leg_studio_v2.core.optimizer import optimize_three_goals
from leg_studio_v2.core.packaging import BoundingBox, MotorMount, snap_path_to_ground
from leg_studio_v2.core.paths import chaikin_smooth, flat_walk, stair_up
from leg_studio_v2.core.types import EvalConfig, MechanismParams, TaskPath
from leg_studio_v2.engineering.libraries import (
    load_hardware_library,
    load_material_library,
    load_motor_catalog,
)
from leg_studio_v2.engineering.structural import analyze_structure

OUT_DIR = Path(__file__).resolve().parent


def _shifted_flat_walk() -> TaskPath:
    pts = np.array(flat_walk().points, dtype=float, copy=True)
    pts[:, 0] += 40.0
    return snap_path_to_ground(TaskPath(pts, "Flat Walk", closed=True))


def _scaled_stair(scale: float, name: str) -> TaskPath:
    pts = np.array(stair_up().points, dtype=float, copy=True)
    pts[:, 0] += 40.0
    pts[:, 1] *= float(scale)
    return snap_path_to_ground(TaskPath(pts, name, closed=True))


def _obstacle_step() -> TaskPath:
    polygon = np.array(
        [
            [95.0, 0.0],
            [205.0, 0.0],
            [205.0, 45.0],
            [180.0, 95.0],
            [120.0, 95.0],
            [95.0, 45.0],
        ],
        dtype=float,
    )
    return snap_path_to_ground(TaskPath(chaikin_smooth(polygon, 2), "Obstacle Step", closed=True))


def _find_motor(catalog: list[MotorSelection], motor_id: str) -> MotorSelection:
    for motor in catalog:
        if motor.motor_id == motor_id:
            return motor
    raise KeyError(f"Motor '{motor_id}' not found in motor catalog")


def main() -> int:
    box = BoundingBox(width_mm=300.0, height_mm=300.0, wall_margin_mm=10.0)
    mount = MotorMount((100.0, 195.0), (200.0, 195.0))
    cfg = EvalConfig(a_bounds=(45.0, 180.0), b_bounds=(50.0, 200.0), packaging_box=box)

    catalog = load_motor_catalog()
    motor_ak45 = _find_motor(catalog, "cubemars_ak45_10_v3_24v")
    motor_ak60 = _find_motor(catalog, "cubemars_ak60_6_v3_48v")
    materials = load_material_library()["materials"]
    hardware = load_hardware_library()

    fw = _shifted_flat_walk()
    st_16 = _scaled_stair(1.6, "Stair Climb")
    obs = _obstacle_step()
    st_35 = _scaled_stair(3.5, "Extreme Stair 3.5x")

    load_100 = LoadSpec(mode="single", value_n=100.0, landing_multiplier=2.0, target_safety_factor=2.0)
    load_120 = LoadSpec(mode="single", value_n=120.0, landing_multiplier=2.0, target_safety_factor=2.0)
    load_heavy = LoadSpec(
        mode="range",
        value_n=140.0,
        minimum_n=60.0,
        maximum_n=140.0,
        landing_multiplier=2.0,
        target_safety_factor=2.0,
    )
    mfg_pla = ManufacturingSpec(material="PLA", auto_thickness=True, link_width_mm=20.0, bore_diameter_mm=5.0)

    # Act 1: Design Rescue & 3-Goal Trade-Off (bad initial guess -> all 3 goals pass with distinct geometries)
    init_bad = MechanismParams(mount.distance, 55.0, 115.0, mount.motor_a, mount.motor_b)
    act1_results = optimize_three_goals((fw,), cfg, init_bad)
    assert all(res.success for res in act1_results.values()), "Act 1 must pass all 3 goals"
    act1_dicts = {goal: result_to_dict(res) for goal, res in act1_results.items()}

    p1 = ProjectState(
        paths=(fw,),
        box=box,
        mount=mount,
        a_mm=float(init_bad.a),
        b_mm=float(init_bad.b),
        motor=motor_ak45,
        load=load_100,
        manufacturing=mfg_pla,
        eval_config=cfg,
        optimization_results=act1_dicts,
    )
    save_project(p1, OUT_DIR / "01_design_rescue_3goal.json")

    # Act 2: Multi-Gait Simultaneous Synthesis (Flat Walk + Stair Climb + Obstacle Step)
    act1_min = act1_results["minimize_size"].params
    act2_results = optimize_three_goals((fw, st_16, obs), cfg, act1_min)
    assert all(res.success for res in act2_results.values()), "Act 2 must pass all 3 goals"
    act2_dicts = {goal: result_to_dict(res) for goal, res in act2_results.items()}

    p2 = ProjectState(
        paths=(fw, st_16, obs),
        box=box,
        mount=mount,
        a_mm=float(act1_min.a),
        b_mm=float(act1_min.b),
        motor=motor_ak45,
        load=load_100,
        manufacturing=mfg_pla,
        eval_config=cfg,
        optimization_results=act2_dicts,
    )
    save_project(p2, OUT_DIR / "02_multi_gait_3path.json")

    # Act 2B: 3 Staircase Heights (1.0x / 1.5x / 2.0x)
    st_10 = _scaled_stair(1.0, "Stair Low (1.0x)")
    st_15 = _scaled_stair(1.5, "Stair Mid (1.5x)")
    st_20 = _scaled_stair(2.0, "Stair High (2.0x)")
    act2b_results = optimize_three_goals((st_10, st_15, st_20), cfg, act1_min)
    assert all(res.success for res in act2b_results.values()), "Act 2B must pass all 3 goals"
    act2b_dicts = {goal: result_to_dict(res) for goal, res in act2b_results.items()}

    p2b = ProjectState(
        paths=(st_10, st_15, st_20),
        box=box,
        mount=mount,
        a_mm=float(act1_min.a),
        b_mm=float(act1_min.b),
        motor=motor_ak45,
        load=load_100,
        manufacturing=mfg_pla,
        eval_config=cfg,
        optimization_results=act2b_dicts,
    )
    save_project(p2b, OUT_DIR / "02b_multi_stair_heights.json")

    # Act 3: Stock Crank (lock_a=85 mm) & Motor Torque-Speed Envelope
    init_lock = MechanismParams(mount.distance, 85.0, 130.0, mount.motor_a, mount.motor_b)
    act3_results = optimize_three_goals((fw, st_16), cfg, init_lock, lock_a=True)
    assert all(res.success for res in act3_results.values()), "Act 3 must pass all 3 goals"
    assert all(abs(res.params.a - 85.0) < 1e-6 for res in act3_results.values()), "Act 3 must preserve locked a=85 mm"
    act3_dicts = {goal: result_to_dict(res) for goal, res in act3_results.items()}

    p3 = ProjectState(
        paths=(fw, st_16),
        box=box,
        mount=mount,
        a_mm=float(init_lock.a),
        b_mm=float(init_lock.b),
        lock_a=True,
        lock_b=False,
        motor=motor_ak60,
        load=load_120,
        manufacturing=mfg_pla,
        eval_config=cfg,
        optimization_results=act3_dicts,
    )
    save_project(p3, OUT_DIR / "03_stock_crank_motor_limits.json")

    # Act 4: Honest Envelope Limit (Fail-Closed Check on Extreme Stair 3.5x)
    act1_bal = act1_results["balanced"].params
    act4_results = optimize_three_goals((fw, st_35), cfg, act1_bal)
    assert not any(res.success for res in act4_results.values()), "Act 4 must fail all 3 goals"
    act4_dicts = {goal: result_to_dict(res) for goal, res in act4_results.items()}

    p4 = ProjectState(
        paths=(fw, st_35),
        box=box,
        mount=mount,
        a_mm=float(act1_bal.a),
        b_mm=float(act1_bal.b),
        motor=motor_ak60,
        load=load_100,
        manufacturing=mfg_pla,
        eval_config=cfg,
        optimization_results=act4_dicts,
    )
    save_project(p4, OUT_DIR / "04_envelope_limit_fail_closed.json")

    # Act 5: Heavy-Load Sizing (60-150 N PLA), 3D Assembly & BOM
    act5_results = optimize_three_goals((fw, st_16), cfg, act1_bal)
    assert all(res.success for res in act5_results.values()), "Act 5 must pass all 3 goals"
    act5_bal = act5_results["balanced"].params
    sr5 = analyze_structure(
        act5_bal,
        (fw, st_16),
        cfg,
        "PLA",
        materials["PLA"],
        load_heavy,
        mfg_pla,
        hardware,
    )
    assert sr5.thickness_mm >= 2.0, f"Expected Act 5 PLA thickness >= 2.0 mm, got {sr5.thickness_mm}"
    act5_dicts = {goal: result_to_dict(res) for goal, res in act5_results.items()}

    p5 = ProjectState(
        paths=(fw, st_16),
        box=box,
        mount=mount,
        a_mm=float(act5_bal.a),
        b_mm=float(act5_bal.b),
        motor=motor_ak60,
        load=load_heavy,
        manufacturing=mfg_pla,
        eval_config=cfg,
        optimization_results=act5_dicts,
    )
    save_project(p5, OUT_DIR / "05_heavy_load_3d_bom.json")

    print(f"Generated 6 demo presets in {OUT_DIR}")
    for name, res_map in (
        ("Act 1 Rescue", act1_results),
        ("Act 2 Multi-Gait", act2_results),
        ("Act 2B 3 Stair Heights", act2b_results),
        ("Act 3 Stock Crank", act3_results),
        ("Act 4 Envelope Limit", act4_results),
        ("Act 5 Heavy Load", act5_results),
    ):
        summary = ", ".join(
            f"{g}: {'PASS' if r.success else 'FAIL'} (a={r.params.a:.2f}, b={r.params.b:.2f}, L={r.params.total_length:.2f})"
            for g, r in res_map.items()
        )
        print(f"  {name}: {summary}")
    print(f"  Act 5 Structural (60-140 N PLA): t={sr5.thickness_mm:.2f} mm, SF={sr5.overall_safety_factor:.2f}, BOM={len(sr5.bom.items)} items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

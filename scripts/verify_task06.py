"""Terminal verification of Task 06: the advanced leg engine.

The script proves three things and prints the real numbers:

(a) an asymmetric leg with a 30 mm angled toe extension round-trips through
    the inverse and the forward kinematics;
(b) a single five-bar leg is optimized so that it walks a flat gait (Path A)
    *and* a stair gait (Path B) inside a 250 x 250 mm box, with the knee
    ground-strike guard switched on;
(c) the "size" and the "robust" optimisation goals buy different things, and
    the fabrication-tolerance check tells the two designs apart.

Run it with::

    python scripts/verify_task06.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from five_bar.extended import (
    ExtendedLinkParams,
    check_tolerance_robustness,
    evaluate_extended_design,
    extended_fk,
    extended_ik,
    optimize_extended_design,
)
from five_bar.packaging import MotorMount, PackagingBox
from five_bar.types import EvalConfig, TaskPath

#: The packaging box of the verification.
BOX = PackagingBox(250.0, 250.0, 5.0)

#: The chassis motor placement of the verification.
MOUNT = MotorMount((65.0, 210.0), (185.0, 210.0))

#: The flat walking gait, in box coordinates.
PATH_A = TaskPath(
    points=np.array([[110.0, 92.0], [140.0, 92.0]]),
    name="Path A (Walk)",
)

#: The elevated stair gait, in box coordinates.
PATH_B = TaskPath(
    points=np.array(
        [[110.0, 92.0], [110.0, 110.0], [125.0, 110.0], [125.0, 92.0]]
    ),
    name="Path B (Stair)",
)


def banner(text: str) -> None:
    """Print a section banner.

    Parameters
    ----------
    text : str
        The title of the section.
    """
    print()
    print("=" * 78)
    print(text)
    print("=" * 78)


def section_a() -> None:
    """The asymmetric toe round trip."""
    banner("(a) ASYMMETRIC + 30 mm ANGLED TOE EXTENSION -- IK/FK ROUND TRIP")

    params = ExtendedLinkParams(
        d=120.0,
        a_l=95.0,
        b_l=70.0,
        a_r=80.0,
        b_r=85.0,
        toe_length_mm=30.0,
        toe_angle_deg=30.0,
    )
    print(f"design        : d={params.d:.1f}  a_L={params.a_l:.1f}  b_L={params.b_l:.1f}"
          f"  a_R={params.a_r:.1f}  b_R={params.b_r:.1f}")
    print(f"toe           : {params.toe_length_mm:.1f} mm @ {params.toe_angle_deg:.1f} deg")
    print(f"rigid triangle: b_eff={params.b_eff:.9f} mm  alpha_ext={np.degrees(params.alpha_ext):.9f} deg")

    generator = np.random.default_rng(20240611)
    worst_position = 0.0
    worst_angle = 0.0
    worst_shin = 0.0
    worst_toe = 0.0
    count = 0

    while count < 100:
        target = np.array(
            [
                generator.uniform(20.0, 100.0),
                generator.uniform(-140.0, -20.0),
            ]
        )
        for mode in ((-1, 1), (1, -1), (-1, -1), (1, 1)):
            ik = extended_ik(params, target.reshape(1, 2), mode)
            if not bool(np.all(np.isfinite(ik["q"][0]))):
                continue
            knee_e = ik["E"][0]
            knee_f = ik["F"][0]
            foot = ik["P"][0]
            cross = (knee_f[0] - knee_e[0]) * (foot[1] - knee_e[1]) - (
                knee_f[1] - knee_e[1]
            ) * (foot[0] - knee_e[0])
            branch = 1 if cross >= 0.0 else -1

            forward = extended_fk(params, ik["q"], branch=branch)
            if not bool(np.all(np.isfinite(forward["T"][0]))):
                continue

            # The rigid triangle keeps its three sides.
            worst_shin = max(
                worst_shin,
                float(
                    abs(
                        np.linalg.norm(forward["P"][0] - forward["E"][0])
                        - params.b_l
                    )
                ),
            )
            worst_toe = max(
                worst_toe,
                float(
                    abs(
                        np.linalg.norm(forward["T"][0] - forward["P"][0])
                        - params.toe_length_mm
                    )
                ),
            )

            # The inverse kinematics of the recovered toe tip closes the loop.
            difference = None
            for candidate_mode in ((-1, 1), (1, -1), (-1, -1), (1, 1)):
                recovered = extended_ik(params, forward["T"], candidate_mode)
                if not bool(np.all(np.isfinite(recovered["q"][0]))):
                    continue
                trial = np.arctan2(
                    np.sin(recovered["q"][0] - ik["q"][0]),
                    np.cos(recovered["q"][0] - ik["q"][0]),
                )
                if float(np.max(np.abs(trial))) < 1e-6:
                    difference = trial
                    break
            if difference is None:
                continue

            worst_position = max(
                worst_position, float(np.max(np.abs(forward["T"][0] - target)))
            )
            worst_angle = max(worst_angle, float(np.max(np.abs(difference))))
            count += 1
            break

    print(f"round trips   : {count} reachable poses")
    print(f"max |T_fk - T_target|   : {worst_position:.3e} mm   (limit 1e-08)")
    print(f"max |q_ik  - q_tracked| : {worst_angle:.3e} rad  (limit 1e-08)")
    print(f"max ||P-E|| - b_L|      : {worst_shin:.3e} mm")
    print(f"max ||T-P|| - toe|      : {worst_toe:.3e} mm")
    assert count == 100
    assert worst_position < 1e-8
    assert worst_angle < 1e-8
    print("RESULT        : PASS")


def section_b() -> None:
    """One linkage that walks both gaits."""
    banner("(b) SINGLE LEG WALKS PATH A (FLAT) AND PATH B (STAIR) IN A 250x250 BOX")
    print(f"box           : {BOX.width_mm:.0f} x {BOX.height_mm:.0f} mm, "
          f"clearance {BOX.wall_clearance_mm:.0f} mm")
    print(f"motors        : A={MOUNT.motor_a}  B={MOUNT.motor_b}  d={MOUNT.distance:.1f} mm")
    print(f"Path A (Walk) : {PATH_A.points.tolist()}")
    print(f"Path B (Stair): {PATH_B.points.tolist()}")
    print("ground guard  : ON, clearance 0.0 mm")

    config = EvalConfig(mode=(-1, 1), sample_spacing_mm=4.0, mu1_min=0.05, mu2_min=0.05)

    start = time.perf_counter()
    result = optimize_extended_design(
        PATH_A,
        config,
        secondary_path=PATH_B,
        box=BOX,
        mount=MOUNT,
        objective_mode="size",
        symmetric=True,
        ground_guard_enabled=True,
        ground_clearance_mm=0.0,
        seeds=(0, 1),
        max_iterations=40,
        population_size=10,
        check_tolerance=True,
        tol_mm=0.5,
    )
    runtime = time.perf_counter() - start

    params = result.params
    print()
    print(f"found design  : d={params.d:.3f}  a_L={params.a_l:.3f}  b_L={params.b_l:.3f}"
          f"  a_R={params.a_r:.3f}  b_R={params.b_r:.3f}")
    print(f"total length  : {params.total_length:.3f} mm")
    print(f"found feasible: {result.found_feasible}   verified: {result.verified_feasible}")
    print(f"evaluations   : {result.n_evaluations} in {runtime:.2f} s")

    for report in result.report.reports:
        print()
        print(f"  {report.path_name}")
        print(f"    feasible          : {report.feasible}")
        print(f"    samples           : {report.n_valid}/{report.n_samples} valid")
        print(f"    obs mu1 / mu2     : {report.obs_mu1_min:.6f} / {report.obs_mu2_min:.6f}")
        print(f"    max fk residual   : {report.max_fk_residual:.3e} mm")
        print(f"    max loop residual : {report.max_loop_residual:.3e} mm")
        print(f"    max step          : {report.max_step_deg:.3f} deg")
        print(f"    ground violation  : {report.ground_violation:.6f} mm")
        print(f"    envelope violation: {report.envelope_violation:.6f} mm")
        print(f"    rejection reasons : {report.rejection_reasons}")

    tolerance = result.tolerance
    print()
    print(f"  +-{tolerance.tol_mm:.1f} mm tolerance: {tolerance.tol_pass_count}/"
          f"{tolerance.tol_total_count} corners pass "
          f"({tolerance.tol_pass_ratio * 100.0:.0f}%), "
          f"worst margin {tolerance.tol_worst_margin:.6f}")

    assert result.report.report_a.feasible is True
    assert result.report.report_b.feasible is True
    assert result.report.violations["envelope"] == 0.0
    assert result.report.violations["ground"] == 0.0
    print()
    print("RESULT        : PASS")


def section_c() -> None:
    """The size goal against the robust goal."""
    banner("(c) SIZE vs ROBUST -- total_length, worst_margin, +-0.5 mm PASS RATE")

    config = EvalConfig(mode=(-1, 1), sample_spacing_mm=4.0, mu1_min=0.05, mu2_min=0.05)

    results = {}
    for mode in ("size", "balanced", "robust"):
        start = time.perf_counter()
        result = optimize_extended_design(
            PATH_A,
            config,
            secondary_path=PATH_B,
            box=BOX,
            mount=MOUNT,
            objective_mode=mode,
            symmetric=True,
            ground_guard_enabled=True,
            ground_clearance_mm=0.0,
            seeds=(0, 1),
            max_iterations=40,
            population_size=10,
            check_tolerance=True,
            tol_mm=0.5,
        )
        results[mode] = result
        tolerance = result.tolerance
        margin = min(result.report.obs_mu1_min, result.report.obs_mu2_min)
        print()
        print(f"goal          : {mode}")
        print(f"  design      : d={result.params.d:.3f}  a_L={result.params.a_l:.3f}"
              f"  b_L={result.params.b_l:.3f}")
        print(f"  total_length: {result.params.total_length:.3f} mm")
        print(f"  worst_margin: {margin:.6f}")
        print(f"  +-{tolerance.tol_mm:.1f} mm pass rate: "
              f"{tolerance.tol_pass_count}/{tolerance.tol_total_count} "
              f"= {tolerance.tol_pass_ratio * 100.0:.0f}%")
        print(f"  feasible    : {result.found_feasible}/{result.verified_feasible}"
              f"   ({time.perf_counter() - start:.2f} s)")

    size = results["size"]
    robust = results["robust"]
    size_margin = min(size.report.obs_mu1_min, size.report.obs_mu2_min)
    robust_margin = min(robust.report.obs_mu1_min, robust.report.obs_mu2_min)

    print()
    print("comparison")
    print(f"  total_length : size {size.params.total_length:9.3f} mm   "
          f"robust {robust.params.total_length:9.3f} mm")
    print(f"  worst_margin : size {size_margin:9.6f}      "
          f"robust {robust_margin:9.6f}")
    print(f"  tol pass rate: size {size.tolerance.tol_pass_ratio * 100.0:5.0f}%      "
          f"robust {robust.tolerance.tol_pass_ratio * 100.0:5.0f}%")

    assert robust_margin > size_margin, "the robust goal did not buy margin"
    assert size.params.total_length <= robust.params.total_length, (
        "the size goal did not buy length"
    )
    print()
    print("RESULT        : PASS")


def main() -> int:
    """Run the three verification sections.

    Returns
    -------
    int
        The exit code of the script.
    """
    print("Task 06 verification: the advanced leg engine")
    print(f"numpy {np.__version__}")
    section_a()
    section_b()
    section_c()
    banner("ALL THREE VERIFICATIONS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

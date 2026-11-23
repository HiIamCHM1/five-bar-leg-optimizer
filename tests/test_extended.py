"""Task 06 headless gates: the advanced leg engine.

The engine under test is :mod:`five_bar.extended`. It never imports Qt, so
every gate here runs without a display.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from five_bar.evaluator import evaluate_design
from five_bar.extended import (
    DEFAULT_TOLERANCE_MM,
    ExtendedLinkParams,
    check_tolerance_robustness,
    evaluate_extended_design,
    extended_fk,
    extended_ik,
    extended_margins,
    optimize_extended_design,
)
from five_bar.io import sample_paths
from five_bar.packaging import MotorMount, PackagingBox, slide_bounds
from five_bar.types import EvalConfig, MechanismParams, TaskPath


# --------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------


#: The packaging box of the dual-path gates.
BOX = PackagingBox(250.0, 250.0, 5.0)

#: The chassis motor placement of the dual-path gates.
MOUNT = MotorMount((65.0, 210.0), (185.0, 210.0))

#: A flat walking gait, in box coordinates.
WALK_PATH = TaskPath(
    points=np.array([[110.0, 92.0], [140.0, 92.0]]),
    name="Path A (Walk)",
)

#: An elevated stair gait, in box coordinates.
STAIR_PATH = TaskPath(
    points=np.array(
        [[110.0, 92.0], [110.0, 110.0], [125.0, 110.0], [125.0, 92.0]]
    ),
    name="Path B (Stair)",
)


def _dual_config() -> EvalConfig:
    """The configuration of the dual-path gates."""
    return EvalConfig(
        mode=(-1, 1),
        sample_spacing_mm=4.0,
        mu1_min=0.05,
        mu2_min=0.05,
    )


@pytest.fixture(scope="module")
def dual_runs() -> dict[str, object]:
    """The size and robust searches of the dual-path task.

    The two runs are shared by the gates that need them, so the expensive
    search runs once for the whole module.
    """
    config = _dual_config()
    runs: dict[str, object] = {}
    for mode in ("size", "robust"):
        runs[mode] = optimize_extended_design(
            WALK_PATH,
            config,
            secondary_path=STAIR_PATH,
            box=BOX,
            mount=MOUNT,
            objective_mode=mode,
            symmetric=True,
            seeds=(0, 1),
            max_iterations=40,
            population_size=10,
        )
    return runs


def _reachable_poses(
    params: ExtendedLinkParams,
    count: int,
    seed: int = 20240611,
    min_margin: float = 0.1,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Random reachable poses of the extended leg.

    A pose is kept when the requested mode exists, the toe tip is finite,
    and the singularity margins are healthy. The margins matter: close to a
    singularity the circle intersection of the forward kinematics is
    ill-conditioned, and the round trip then measures the conditioning
    rather than the correctness of the generalised kinematics.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design the poses belong to.
    count : int
        The number of poses to collect.
    seed : int
        The seed of the random generator.
    min_margin : float
        The smallest margin a pose may have.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray, int]]
        The target, the tracked angles, and the forward-kinematics branch
        of every pose.
    """
    generator = np.random.default_rng(seed)
    poses: list[tuple[np.ndarray, np.ndarray, int]] = []
    attempts = 0
    while len(poses) < count and attempts < 400000:
        attempts += 1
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
            mu1, mu2, _det_a, _det_b = extended_margins(
                params, ik["q"], forward["P"], forward["T"]
            )
            if min(float(mu1[0]), float(mu2[0])) < min_margin:
                continue
            poses.append((target, ik["q"][0].copy(), branch))
            break
    return poses


# --------------------------------------------------------------------------
# Gate 1: the symmetric zero-toe design is the core design
# --------------------------------------------------------------------------


def test_symmetric_zero_toe_matches_core_evaluator_bit_for_bit() -> None:
    # The extended engine must not change a single number of the core
    # evaluator when the two chains carry the same lengths and the leg has
    # no toe.
    path = sample_paths()[0]
    config = EvalConfig(sample_spacing_mm=5.0)
    core = evaluate_design(MechanismParams(120.0, 90.0, 60.0), path, config)
    params = ExtendedLinkParams.from_symmetric(120.0, 90.0, 60.0, toe_length_mm=0.0)

    extended = evaluate_extended_design(params, path, config).report_a

    assert extended.feasible == core.feasible
    assert extended.rejection_reasons == core.rejection_reasons
    assert extended.n_valid == core.n_valid
    assert extended.length == pytest.approx(core.length)

    # The tracked angles, the knees, and the margins agree to 1e-12.
    valid = np.asarray(core.valid, dtype=bool)
    assert np.allclose(core.q[valid], extended.q[valid], rtol=0.0, atol=1e-12)
    assert np.allclose(core.q_wrapped[valid], extended.q_wrapped[valid], rtol=0.0, atol=1e-12)
    assert np.allclose(core.mu1[valid], extended.mu1[valid], rtol=0.0, atol=1e-12)
    assert np.allclose(core.mu2[valid], extended.mu2[valid], rtol=0.0, atol=1e-12)

    # The reconstruction residuals agree as well.
    assert core.max_fk_residual == pytest.approx(extended.max_fk_residual, abs=1e-12)
    assert core.max_loop_residual == pytest.approx(extended.max_loop_residual, abs=1e-12)
    assert core.max_step_deg == pytest.approx(extended.max_step_deg, abs=1e-9)


# --------------------------------------------------------------------------
# Gate 2: the asymmetric round trip
# --------------------------------------------------------------------------


def test_asymmetric_ik_fk_round_trip() -> None:
    params = ExtendedLinkParams(
        d=120.0, a_l=95.0, b_l=70.0, a_r=80.0, b_r=85.0, toe_length_mm=30.0, toe_angle_deg=30.0
    )
    poses = _reachable_poses(params, 100)

    assert len(poses) == 100

    worst_position = 0.0
    worst_angle = 0.0
    for target, angles, branch in poses:
        # The forward kinematics of the tracked angles reproduces the toe
        # tip of the pose, to 1e-8 mm.
        forward = extended_fk(params, angles.reshape(1, 2), branch=branch)
        assert bool(np.all(np.isfinite(forward["T"][0])))
        worst_position = max(
            worst_position, float(np.max(np.abs(forward["T"][0] - target)))
        )

        # The inverse kinematics of that toe tip returns the same angles,
        # to 1e-8 rad, which closes the loop.
        recovered = extended_ik(params, forward["T"], (1, 1))
        if not bool(np.all(np.isfinite(recovered["q"][0]))):
            for mode in ((-1, 1), (1, -1), (-1, -1), (1, 1)):
                recovered = extended_ik(params, forward["T"], mode)
                if bool(np.all(np.isfinite(recovered["q"][0]))):
                    break
        assert bool(np.all(np.isfinite(recovered["q"][0])))
        difference = np.arctan2(
            np.sin(recovered["q"][0] - angles), np.cos(recovered["q"][0] - angles)
        )
        # A toe tip can be reached by more than one working mode, so the
        # mode that reproduces the pose is the one that closes the loop.
        if float(np.max(np.abs(difference))) > 1e-6:
            difference = None
            for mode in ((-1, 1), (1, -1), (-1, -1), (1, 1)):
                candidate = extended_ik(params, forward["T"], mode)
                if not bool(np.all(np.isfinite(candidate["q"][0]))):
                    continue
                trial = np.arctan2(
                    np.sin(candidate["q"][0] - angles),
                    np.cos(candidate["q"][0] - angles),
                )
                if float(np.max(np.abs(trial))) < 1e-6:
                    difference = trial
                    break
        assert difference is not None, "the toe tip did not return the pose"
        worst_angle = max(worst_angle, float(np.max(np.abs(difference))))

    assert worst_position < 1e-8
    assert worst_angle < 1e-8


# --------------------------------------------------------------------------
# Gate 3: the rigid toe triangle
# --------------------------------------------------------------------------


def test_rigid_toe_extension_preserves_triangle_distances() -> None:
    params = ExtendedLinkParams(
        d=120.0, a_l=95.0, b_l=70.0, a_r=80.0, b_r=85.0, toe_length_mm=35.0, toe_angle_deg=20.0
    )
    path = TaskPath(
        points=np.array([[45.0, -115.0], [75.0, -115.0]]), name="toe path"
    )
    config = EvalConfig(mode=(-1, 1), sample_spacing_mm=4.0)

    report = evaluate_extended_design(params, path, config).report_a

    assert report.n_valid == report.n_samples
    valid = np.asarray(report.valid, dtype=bool)
    knee_e = report.knee_e[valid]
    knee_f = report.knee_f[valid]
    foot = report.p[valid]
    toe = report.toe[valid]
    target = report.p_target[valid]

    # The shin triangle keeps its three sides over the whole path.
    assert np.allclose(
        np.linalg.norm(foot - knee_e, axis=1), params.b_l, rtol=0.0, atol=1e-9
    )
    assert np.allclose(
        np.linalg.norm(toe - foot, axis=1), params.toe_length_mm, rtol=0.0, atol=1e-9
    )
    assert np.allclose(
        np.linalg.norm(toe - knee_e, axis=1), params.b_eff, rtol=0.0, atol=1e-9
    )

    # The toe tip follows the target path.
    assert np.allclose(toe, target, rtol=0.0, atol=1e-9)

    # The right chain is untouched by the toe.
    assert np.allclose(
        np.linalg.norm(foot - knee_f, axis=1), params.b_r, rtol=0.0, atol=1e-9
    )


# --------------------------------------------------------------------------
# Gate 4: the toe is checked against the packaging box
# --------------------------------------------------------------------------


def test_toe_extension_checked_against_packaging_box() -> None:
    box = PackagingBox(120.0, 120.0, 5.0)
    mount = MotorMount((30.0, 100.0), (90.0, 100.0))
    path = TaskPath(points=np.array([[50.0, 20.0], [70.0, 20.0]]), name="box path")
    config = EvalConfig(mode=(-1, 1), sample_spacing_mm=4.0)

    without_toe = ExtendedLinkParams(
        d=60.0, a_l=50.0, b_l=45.0, a_r=50.0, b_r=45.0, toe_length_mm=0.0
    )
    with_toe = ExtendedLinkParams(
        d=60.0,
        a_l=50.0,
        b_l=45.0,
        a_r=50.0,
        b_r=45.0,
        toe_length_mm=25.0,
        toe_angle_deg=0.0,
    )

    # Without the toe the design fits inside the box.
    plain = evaluate_extended_design(
        without_toe, path, config, box=box, mount=mount
    )
    assert plain.feasible is True
    assert plain.violations["envelope"] == pytest.approx(0.0)

    # With the toe the toe tip crosses the bottom wall, and the design is
    # rejected even though every other point stays inside.
    extended = evaluate_extended_design(with_toe, path, config, box=box, mount=mount)
    assert extended.feasible is False
    assert "envelope" in extended.rejection_reasons
    assert extended.violations["envelope"] > 0.0

    report = extended.report_a
    valid = np.asarray(report.valid, dtype=bool)
    toe = report.toe[valid]
    assert bool(np.any(toe[:, 1] < box.y_min))


# --------------------------------------------------------------------------
# Gate 5: the knee ground-strike guard
# --------------------------------------------------------------------------


def test_ground_guard_rejects_knee_below_foot_and_passes_normal_posture() -> None:
    # A shallow path with short links: the knees hang below the foot.
    path = TaskPath(points=np.array([[30.0, -25.0], [45.0, -25.0]]), name="shallow")
    params = ExtendedLinkParams(d=60.0, a_l=60.0, b_l=70.0, a_r=60.0, b_r=70.0)
    config = EvalConfig(mode=(-1, 1), sample_spacing_mm=2.0)

    guarded = evaluate_extended_design(
        params, path, config, ground_guard_enabled=True, ground_clearance_mm=0.0
    )
    unguarded = evaluate_extended_design(
        params, path, config, ground_guard_enabled=False
    )

    # The guard rejects the drooping knees.
    assert guarded.feasible is False
    assert "ground" in guarded.rejection_reasons
    assert guarded.violations["ground"] > 0.0
    assert guarded.report_a.ground_violation > 0.0

    # Without the guard the very same design is fine.
    assert unguarded.feasible is True
    assert "ground" not in unguarded.rejection_reasons
    assert unguarded.violations["ground"] == pytest.approx(0.0)

    # A clearance above zero only makes the guard stricter.
    stricter = evaluate_extended_design(
        params, path, config, ground_guard_enabled=True, ground_clearance_mm=25.0
    )
    assert stricter.violations["ground"] > guarded.violations["ground"]

    # The normal posture, with the motors above the foot, passes the guard.
    upright = TaskPath(
        points=np.array([[45.0, -118.0], [75.0, -118.0]]), name="upright"
    )
    tall = ExtendedLinkParams.from_symmetric(120.0, 90.0, 60.0)
    posture = evaluate_extended_design(
        tall, upright, config, ground_guard_enabled=True, ground_clearance_mm=0.0
    )
    assert posture.feasible is True
    assert posture.violations["ground"] == pytest.approx(0.0)


# --------------------------------------------------------------------------
# Gate 6: one linkage walks both gaits
# --------------------------------------------------------------------------


def test_dual_path_optimization_satisfies_both_walk_and_stair_paths(dual_runs) -> None:
    result = dual_runs["size"]

    report_a = result.report.report_a
    report_b = result.report.report_b

    assert report_a is not None
    assert report_b is not None

    # The single design satisfies both paths in the same working mode.
    assert report_a.feasible is True
    assert report_b.feasible is True
    assert result.report.feasible is True
    assert report_a.path_name == "Path A (Walk)"
    assert report_b.path_name == "Path B (Stair)"

    # Both paths are evaluated with the same design.
    assert report_a.params == report_b.params

    # The whole motion stays inside the box.
    assert result.report.violations["envelope"] == pytest.approx(0.0)

    # The knee ground guard was on and it was satisfied.
    assert report_a.ground_guard_enabled is True
    assert report_a.ground_violation == pytest.approx(0.0)


# --------------------------------------------------------------------------
# Gate 7: the optimisation goal decides what the search buys
# --------------------------------------------------------------------------


def test_robust_mode_achieves_higher_min_margin_than_size_mode(dual_runs) -> None:
    size = dual_runs["size"]
    robust = dual_runs["robust"]

    size_margin = min(size.report.obs_mu1_min, size.report.obs_mu2_min)
    robust_margin = min(robust.report.obs_mu1_min, robust.report.obs_mu2_min)

    # The robust search buys margin.
    assert robust_margin > size_margin

    # The size search buys length.
    assert size.params.total_length <= robust.params.total_length

    # Both searches really did find a feasible design.
    assert size.found_feasible is True
    assert robust.found_feasible is True
    assert size.verified_feasible is True
    assert robust.verified_feasible is True


# --------------------------------------------------------------------------
# Gate 8: the fabrication tolerance
# --------------------------------------------------------------------------


def test_tolerance_perturbation_distinguishes_fragile_vs_robust_design() -> None:
    path = TaskPath(points=np.array([[45.0, -118.0], [75.0, -118.0]]), name="flat walk")
    config = EvalConfig(
        mode=(-1, 1),
        sample_spacing_mm=4.0,
        a_bounds=(40.0, 90.0),
        b_bounds=(20.0, 120.0),
    )

    # The fragile design sits on the upper bound of the manufacturable
    # range, so a positive tolerance pushes it out of that range.
    fragile = ExtendedLinkParams.from_symmetric(120.0, 90.0, 70.0)
    # The robust design sits comfortably inside the range.
    robust = ExtendedLinkParams.from_symmetric(120.0, 80.0, 70.0)

    assert evaluate_extended_design(fragile, path, config).feasible is True
    assert evaluate_extended_design(robust, path, config).feasible is True

    fragile_report = check_tolerance_robustness(
        fragile, path, config, tol_mm=DEFAULT_TOLERANCE_MM
    )
    robust_report = check_tolerance_robustness(
        robust, path, config, tol_mm=DEFAULT_TOLERANCE_MM
    )

    # A symmetric design has four corners.
    assert fragile_report.tol_total_count == 4
    assert robust_report.tol_total_count == 4

    assert fragile_report.tol_pass_ratio < 1.0
    assert robust_report.tol_pass_ratio == 1.0
    assert fragile_report.tol_pass_count < fragile_report.tol_total_count
    assert robust_report.tol_pass_count == robust_report.tol_total_count
    assert robust_report.is_robust is True

    # An asymmetric design has sixteen corners.
    asymmetric = ExtendedLinkParams(
        d=120.0, a_l=90.0, b_l=70.0, a_r=88.0, b_r=72.0
    )
    asymmetric_report = check_tolerance_robustness(
        asymmetric, path, config, tol_mm=DEFAULT_TOLERANCE_MM
    )
    assert asymmetric_report.tol_total_count == 16
    assert asymmetric_report.tol_pass_ratio <= 1.0

    # A negative tolerance is refused.
    with pytest.raises(ValueError):
        check_tolerance_robustness(robust, path, config, tol_mm=-0.5)


# --------------------------------------------------------------------------
# The shape of the engine itself
# --------------------------------------------------------------------------


def test_extended_params_validate_their_inputs() -> None:
    with pytest.raises(ValueError):
        ExtendedLinkParams(d=0.0, a_l=90.0, b_l=60.0, a_r=90.0, b_r=60.0)
    with pytest.raises(ValueError):
        ExtendedLinkParams(d=120.0, a_l=90.0, b_l=60.0, a_r=90.0, b_r=60.0, toe_length_mm=-1.0)
    with pytest.raises(ValueError):
        ExtendedLinkParams(d=120.0, a_l=90.0, b_l=60.0, a_r=90.0, b_r=60.0, toe_angle_deg=-180.0)

    params = ExtendedLinkParams.from_symmetric(120.0, 90.0, 60.0)
    assert params.is_symmetric is True
    assert params.total_length == pytest.approx(300.0)
    assert params.b_eff == pytest.approx(60.0)
    assert params.alpha_ext == pytest.approx(0.0)
    assert params.as_array() == pytest.approx([120.0, 90.0, 60.0, 90.0, 60.0])


def test_extended_module_never_imports_qt() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path

    import five_bar

    source = Path(five_bar.__file__).resolve().parent.parent
    environment = dict(os.environ)
    parts = [str(source)]
    if environment.get("PYTHONPATH"):
        parts.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(parts)

    script = (
        "import sys\n"
        "import five_bar.extended\n"
        "bad = sorted(name for name in sys.modules "
        "if name.startswith('PySide6') or name.startswith('Qt'))\n"
        "print(bad)\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(source.parent),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_objective_modes_change_what_the_search_buys() -> None:
    config = _dual_config()
    result = optimize_extended_design(
        WALK_PATH,
        config,
        secondary_path=STAIR_PATH,
        box=BOX,
        mount=MOUNT,
        objective_mode="balanced",
        symmetric=True,
        seeds=(0,),
        max_iterations=10,
        population_size=6,
    )

    assert result.objective_mode == "balanced"
    assert math.isfinite(result.objective)
    assert result.params.total_length > 0.0


@pytest.mark.parametrize(
    "symmetric, candidate",
    [
        (True, np.array([100.0, 90.0, 60.0])),
        (False, np.array([100.0, 90.0, 60.0, 88.0, 62.0])),
    ],
)
def test_extended_optimizer_slides_motor_b_and_returns_winning_mount(
    monkeypatch, symmetric, candidate
) -> None:
    """Sliding B adds d to DE and every final report uses the slid mount."""
    config = _dual_config()
    observed: dict[str, object] = {}

    def one_candidate(objective, bounds, **_kwargs):
        observed["bounds"] = list(bounds)
        objective(candidate.copy())
        return None

    monkeypatch.setattr("five_bar.extended.differential_evolution", one_candidate)
    result = optimize_extended_design(
        WALK_PATH,
        config,
        box=BOX,
        mount=MOUNT,
        symmetric=symmetric,
        seeds=(0,),
        max_iterations=0,
        population_size=2,
        allow_slide_b=True,
    )

    expected_mount = MOUNT.slid(100.0)
    expected_slide = slide_bounds(MOUNT, BOX, config.d_bounds)
    assert observed["bounds"][0] == pytest.approx(expected_slide)
    assert len(observed["bounds"]) == len(candidate)
    assert result.params.d == pytest.approx(100.0)
    assert result.mount == expected_mount
    assert result.mount.motor_a == MOUNT.motor_a
    assert result.mount.motor_b == pytest.approx(expected_mount.motor_b)
    assert result.report.report_a.mount == expected_mount
    assert result.verified_report.report_a.mount == expected_mount

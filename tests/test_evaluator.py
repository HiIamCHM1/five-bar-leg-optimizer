"""Task 02 gates for the five-bar path evaluator.

One test per gate listed in tasks/task_02_evaluator.md. Every test asserts a
concrete quantity, so a test that would still pass with a stubbed out
implementation cannot survive.
"""

from __future__ import annotations

import numpy as np
import pytest

from five_bar.evaluator import (
    evaluate_design,
    penalty_from_violations,
    resample_path,
    residual_violation,
    verify_design,
)
from five_bar.kinematics import angle_diff, fk_roots_batch
from five_bar.types import (
    VIOLATION_KEYS,
    EvalConfig,
    MechanismParams,
    PathEvalReport,
    TaskPath,
)

PARAMS = MechanismParams(d=120.0, a=90.0, b=60.0)
CONFIG = EvalConfig()

VERTICAL = TaskPath(
    points=np.array([[60.0, -100.0], [60.0, -130.0]]), name="vertical"
)
UNREACHABLE = TaskPath(
    points=np.array([[300.0, -100.0], [300.0, -130.0]]), name="unreachable"
)
STRAIGHT = TaskPath(
    points=np.array([[-10.0, -70.0], [130.0, -50.0]]), name="straight"
)

# The tangent foot position of the left chain and the ray that reaches it.
_RAY = np.deg2rad(-60.0)
_U = np.array([np.cos(_RAY), np.sin(_RAY)])
_W = np.array([-np.sin(_RAY), np.cos(_RAY)])
TANGENT = PARAMS.base_left + (PARAMS.a + PARAMS.b) * _U

# A path that ends exactly on the tangent, reached from the inside.
WRONG_MODE_PATH = TaskPath(
    points=np.array([TANGENT - 5.0 * _U, TANGENT]), name="wrong-mode"
)
# The tangent reached from the far side, with two neighbours.
TANGENT_PATH = TaskPath(
    points=np.array([TANGENT - 2.0 * _U, TANGENT, TANGENT - 2.0 * _U + 2.0 * _W]),
    name="tangent",
)
# From the vertical foot through the midpoint of that segment onto the tangent.
SINGULAR_PATH = TaskPath(
    points=np.array(
        [
            [60.0, -100.0],
            0.5 * (np.array([60.0, -100.0]) + TANGENT),
            TANGENT,
        ]
    ),
    name="singular",
)
# The closed ellipse of the continuity gate, 72 vertices at 5 degrees.
_ELLIPSE_T = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
ELLIPSE = TaskPath(
    points=np.column_stack(
        (60.0 + 25.0 * np.cos(_ELLIPSE_T), -115.0 + 15.0 * np.sin(_ELLIPSE_T))
    ),
    name="ellipse",
    closed=True,
)
DEGENERATE_PATH = TaskPath(
    points=np.array([[10.0, -20.0], [10.0, -20.0]]), name="degenerate"
)
DEGENERATE_CIRCLES = TaskPath(
    points=np.array([[0.0, 0.0], [2.0, 0.0]]), name="degenerate-circles"
)


def _zero_violations() -> dict[str, float]:
    """A violation map with every term at zero."""
    return {key: 0.0 for key in VIOLATION_KEYS}


def _wrap_arc_length(vertices: np.ndarray, sample: np.ndarray) -> float:
    """Arc length from a sample forward around a closed polyline to vertex 0.

    The polyline is closed, so the walk always ends back at vertices[0].
    """
    count = vertices.shape[0]
    for index in range(count):
        start = vertices[index]
        end = vertices[(index + 1) % count]
        edge = end - start
        length = float(np.linalg.norm(edge))
        if length == 0.0:
            continue
        ratio = float(np.dot(sample - start, edge)) / (length * length)
        offset = sample - (start + ratio * edge)
        if -1e-9 <= ratio <= 1.0 + 1e-9 and float(np.linalg.norm(offset)) <= 1e-9:
            total = length * (1.0 - ratio)
            for step in range(1, count - index):
                total += float(
                    np.linalg.norm(
                        vertices[(index + step) % count]
                        - vertices[(index + step - 1) % count]
                    )
                )
            return total
    raise AssertionError("the sample does not lie on the closed polyline")


def _rejection_cases() -> dict[str, PathEvalReport]:
    """One infeasible report per rejection scenario the gates exercise."""
    return {
        "unreachable": evaluate_design(PARAMS, UNREACHABLE, CONFIG),
        "wrong_mode": evaluate_design(
            PARAMS, WRONG_MODE_PATH, EvalConfig(mode=(-1, +1))
        ),
        "joint_limits": evaluate_design(
            PARAMS, VERTICAL, EvalConfig(joint_limits_rad=(-0.2, 0.2))
        ),
        "out_of_bounds": evaluate_design(
            MechanismParams(d=120.0, a=500.0, b=500.0), VERTICAL, CONFIG
        ),
        "singular": evaluate_design(
            PARAMS, SINGULAR_PATH, EvalConfig(mode=(+1, +1))
        ),
        "degenerate_path": evaluate_design(PARAMS, DEGENERATE_PATH, CONFIG),
        "degenerate_circles": evaluate_design(
            MechanismParams(d=120.0, a=60.0, b=60.0), DEGENERATE_CIRCLES, CONFIG
        ),
        "continuity": evaluate_design(
            PARAMS, STRAIGHT, EvalConfig(sample_spacing_mm=60.0)
        ),
    }


# --------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------


def test_resample_produces_uniform_arc_length() -> None:
    path = TaskPath(points=np.array([[0.0, 0.0], [200.0, 0.0]]))

    samples, total = resample_path(path, 10.0)

    assert samples.shape == (21, 2)
    assert abs(total - 200.0) <= 1e-9
    spacings = np.linalg.norm(np.diff(samples, axis=0), axis=1)
    assert np.all(np.abs(spacings - 10.0) <= 1e-9)
    assert abs(float(samples[0, 0]) - 0.0) <= 1e-9
    assert abs(float(samples[-1, 0]) - 200.0) <= 1e-9


def test_resample_appends_the_open_endpoint() -> None:
    path = TaskPath(points=np.array([[0.0, 0.0], [205.0, 0.0]]))

    samples, total = resample_path(path, 10.0)

    assert samples.shape == (22, 2)
    assert abs(total - 205.0) <= 1e-9
    assert abs(float(samples[-1, 0]) - 205.0) <= 1e-9
    # The 205 mm end is only sampled because the endpoint rule appends it.
    assert abs(float(samples[-2, 0]) - 200.0) <= 1e-9


def test_resample_respects_closed_path() -> None:
    vertices = np.array(
        [[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]], dtype=np.float64
    )
    path = TaskPath(points=vertices, name="square", closed=True)

    samples, total = resample_path(path, 5.0)

    assert samples.shape == (32, 2)
    assert abs(total - 160.0) <= 1e-9
    # The first point is never repeated at the end of a closed path.
    assert np.linalg.norm(samples[0] - samples[-1]) > 1e-6
    spacings = np.linalg.norm(np.diff(samples, axis=0), axis=1)
    assert np.all(np.abs(spacings - 5.0) <= 1e-9)
    wrap = _wrap_arc_length(vertices, samples[-1])
    assert abs(float(spacings.sum()) + wrap - 160.0) <= 1e-9
    assert abs(wrap - 5.0) <= 1e-9


def test_resample_drops_duplicate_vertices() -> None:
    path = TaskPath(
        points=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [20.0, 0.0]])
    )

    samples, total = resample_path(path, 10.0)

    assert abs(total - 20.0) <= 1e-9
    assert samples.shape == (3, 2)
    spacings = np.linalg.norm(np.diff(samples, axis=0), axis=1)
    assert np.all(np.abs(spacings - 10.0) <= 1e-9)
    assert abs(float(samples[-1, 0]) - 20.0) <= 1e-9


def test_resample_reports_zero_length_for_degenerate_path() -> None:
    path = TaskPath(points=np.array([[5.0, 5.0], [5.0, 5.0]]))

    samples, total = resample_path(path, 10.0)

    assert samples.shape[0] == 0
    assert total == 0.0


def test_resample_returns_at_least_two_points() -> None:
    for path in (
        VERTICAL,
        UNREACHABLE,
        STRAIGHT,
        ELLIPSE,
        DEGENERATE_CIRCLES,
        TANGENT_PATH,
    ):
        samples, total = resample_path(path, 5.0)
        if total <= 0.0:
            continue
        assert samples.shape[0] >= 2
        assert samples.shape[1] == 2
        assert samples.dtype == np.float64


# --------------------------------------------------------------------------
# Feasibility verdicts
# --------------------------------------------------------------------------


def test_evaluate_design_accepts_a_known_feasible_design() -> None:
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)

    assert report.feasible is True
    assert abs(report.objective - 300.0) <= 1e-12
    assert report.penalty == 0.0
    assert report.length == 300.0
    assert report.n_samples == 7
    assert report.n_valid == 7
    assert abs(report.obs_mu1_min - 0.579721327) <= 1e-9
    assert abs(report.obs_mu2_min - 0.328796217) <= 1e-9
    assert report.rejection_reasons == ()


def test_evaluate_design_rejects_unreachable_path() -> None:
    report = evaluate_design(PARAMS, UNREACHABLE, CONFIG)

    assert report.feasible is False
    assert "reach" in report.rejection_reasons
    assert not np.any(report.valid)
    assert np.isnan(report.obs_mu1_min)
    assert np.isnan(report.obs_mu2_min)
    assert report.violations["reach"] > 0.0


def test_evaluate_design_rejects_wrong_mode() -> None:
    report = evaluate_design(PARAMS, WRONG_MODE_PATH, EvalConfig(mode=(-1, +1)))

    assert report.feasible is False
    assert "mode" in report.rejection_reasons
    assert report.violations["mode"] >= 1.0
    assert not np.all(report.valid)
    # The left chain is tangent there, so the +1 sign exists and the same
    # path fails for the margin instead of for the mode.
    allowed = evaluate_design(PARAMS, WRONG_MODE_PATH, EvalConfig(mode=(+1, +1)))
    assert "mode" not in allowed.rejection_reasons
    assert "margin" in allowed.rejection_reasons


def test_evaluate_design_rejects_joint_limit_violation() -> None:
    report = evaluate_design(PARAMS, VERTICAL, EvalConfig(joint_limits_rad=(-0.2, 0.2)))

    assert report.feasible is False
    assert "limits" in report.rejection_reasons
    assert abs(report.violations["limits"] - 19.191148575) <= 1e-6
    assert abs(float(np.rad2deg(report.q_wrapped[0, 0])) - (-89.465318)) <= 1e-6
    assert abs(float(np.rad2deg(report.q_wrapped[-1, 0])) - (-79.284807)) <= 1e-6

    admissible = evaluate_design(
        PARAMS, VERTICAL, EvalConfig(joint_limits_rad=(-3.2, 3.2))
    )
    assert admissible.feasible is True
    assert admissible.violations["limits"] == 0.0


def test_evaluate_design_rejects_out_of_bounds_design() -> None:
    report = evaluate_design(
        MechanismParams(d=120.0, a=500.0, b=500.0), VERTICAL, CONFIG
    )

    assert report.feasible is False
    assert "bounds" in report.rejection_reasons
    assert abs(report.violations["bounds"] - 680.0) <= 1e-9


def test_evaluate_design_rejects_singular_design() -> None:
    report = evaluate_design(PARAMS, SINGULAR_PATH, EvalConfig(mode=(+1, +1)))

    assert report.n_samples == 8
    assert np.all(report.valid)
    assert abs(float(report.mu1[-1])) <= 1e-9
    assert report.feasible is False
    assert "margin" in report.rejection_reasons
    assert report.violations["margin"] > 0.0


def test_evaluate_design_reports_degenerate_path() -> None:
    report = evaluate_design(PARAMS, DEGENERATE_PATH, CONFIG)

    assert report.feasible is False
    assert report.rejection_reasons == ("degenerate",)
    assert report.violations["degenerate"] == 1.0


def test_degenerate_circles_give_margin_not_unreachable() -> None:
    report = evaluate_design(
        MechanismParams(d=120.0, a=60.0, b=60.0), DEGENERATE_CIRCLES, CONFIG
    )

    assert report.feasible is False
    assert "margin" in report.rejection_reasons
    assert "reach" not in report.rejection_reasons
    # The sample whose foot sits on the left base pivot is invalid.
    assert not bool(report.valid[0])
    assert report.violations["degenerate"] >= 1.0


def test_rejection_reasons_are_sorted_and_unique() -> None:
    for label, report in _rejection_cases().items():
        reasons = list(report.rejection_reasons)
        assert reasons == sorted(set(reasons)), label


def test_rejection_reasons_use_the_closed_vocabulary() -> None:
    for label, report in _rejection_cases().items():
        for reason in report.rejection_reasons:
            assert reason in CONFIG.violation_weights, label


# --------------------------------------------------------------------------
# Per-sample validity and missing values
# --------------------------------------------------------------------------


def test_report_records_a_validity_mask() -> None:
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)

    assert report.valid.shape == (7,)
    assert report.valid.dtype == np.bool_
    assert np.all(report.valid)


def test_report_records_sigma_fk_per_sample() -> None:
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)

    assert report.sigma_fk.shape == (7,)
    assert report.sigma_fk.dtype == np.int8
    assert np.all(report.sigma_fk == -1)


def test_invalid_samples_carry_nan() -> None:
    report = evaluate_design(PARAMS, UNREACHABLE, CONFIG)

    for array in (report.mu1, report.mu2, report.det_A, report.det_B):
        assert np.all(np.isnan(array))
    assert np.all(np.isnan(report.q))
    assert np.all(np.isnan(report.q_wrapped))
    assert np.all(np.isnan(report.p))
    assert np.all(report.sigma_fk == 0)


def test_observed_minima_ignore_invalid_samples() -> None:
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)

    assert abs(report.obs_mu1_min - float(np.min(report.mu1[report.valid]))) <= 1e-15
    assert abs(report.obs_mu2_min - float(np.min(report.mu2[report.valid]))) <= 1e-15

    unreachable = evaluate_design(PARAMS, UNREACHABLE, CONFIG)
    assert np.isnan(unreachable.obs_mu1_min)
    assert np.isnan(unreachable.obs_mu2_min)


def test_report_records_residuals() -> None:
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)

    assert report.max_fk_residual < CONFIG.fk_residual_tol_mm
    assert report.max_loop_residual < CONFIG.loop_residual_tol_mm


def test_fk_reconstruction_matches_tracked_branch() -> None:
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)

    roots, signs, _valid, _degenerate = fk_roots_batch(report.q_wrapped, PARAMS)
    for index in range(report.n_samples):
        label = int(report.sigma_fk[index])
        slot = 0 if label == -1 else 1
        other = 1 - slot
        assert int(signs[index, slot]) == label
        assert np.linalg.norm(roots[index, slot] - report.p[index]) <= 1e-9
        assert int(signs[index, other]) == -label
        assert np.linalg.norm(roots[index, other] - report.p[index]) > 1e-6


def test_residual_passes_at_the_tolerance() -> None:
    tolerance = 1e-6

    assert residual_violation(np.array([tolerance]), np.array([0.0]), tolerance, tolerance) == 0.0
    assert residual_violation(np.array([0.0]), np.array([tolerance]), tolerance, tolerance) == 0.0
    assert (
        residual_violation(
            np.array([tolerance + 1e-12]), np.array([0.0]), tolerance, tolerance
        )
        > 0.0
    )
    assert (
        residual_violation(
            np.array([0.0]), np.array([tolerance + 1e-12]), tolerance, tolerance
        )
        > 0.0
    )
    # A feasible design charges no residual at all.
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)
    assert report.violations["residual"] == 0.0


# --------------------------------------------------------------------------
# Continuity
# --------------------------------------------------------------------------


def test_max_step_is_the_largest_adjacent_wrapped_step() -> None:
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)

    steps = np.max(
        np.abs(angle_diff(report.q_wrapped[1:], report.q_wrapped[:-1])), axis=1
    )
    assert abs(report.max_step_deg - float(np.rad2deg(np.max(steps)))) <= 1e-9
    assert abs(report.max_step_deg - 3.157536225) <= 1e-9


def test_max_step_is_not_the_endpoint_span() -> None:
    report = evaluate_design(PARAMS, STRAIGHT, CONFIG)

    assert report.n_samples == 30
    assert abs(report.max_step_deg - 6.6922) <= 1e-4
    # The accumulated motion over the whole path is far larger than one step.
    span = float(np.max(np.abs(report.q[-1] - report.q[0])))
    assert float(np.rad2deg(span)) > 4.0 * report.max_step_deg


def test_closed_path_checks_boundary_step() -> None:
    report = evaluate_design(PARAMS, ELLIPSE, CONFIG)

    assert report.n_samples == 26
    assert report.boundary_step_deg is not None
    assert abs(report.boundary_step_deg - 1.295402299) <= 1e-6
    closing = np.rad2deg(angle_diff(report.q_wrapped[0], report.q_wrapped[-1]))
    assert abs(float(closing[0]) - (-1.295402299)) <= 1e-6
    assert abs(float(closing[1]) - 1.012824584) <= 1e-6


def test_open_path_leaves_boundary_step_none() -> None:
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)

    assert report.boundary_step_deg is None


def test_continuity_violation_is_rejected() -> None:
    report = evaluate_design(PARAMS, STRAIGHT, EvalConfig(sample_spacing_mm=60.0))

    assert report.n_samples == 4
    assert abs(report.max_step_deg - 47.657320008) <= 1e-9
    assert report.feasible is False
    assert "continuity" in report.rejection_reasons
    assert abs(report.violations["continuity"] - 0.046378983415) <= 1e-9


def test_continuity_violation_scales_with_the_excess() -> None:
    coarse_report = evaluate_design(
        PARAMS, STRAIGHT, EvalConfig(sample_spacing_mm=60.0)
    )
    report = evaluate_design(PARAMS, STRAIGHT, EvalConfig(sample_spacing_mm=80.0))

    assert abs(report.max_step_deg - 60.773685065) <= 1e-9
    assert abs(report.violations["continuity"] - 0.369453157796) <= 1e-9
    assert report.violations["continuity"] > coarse_report.violations["continuity"]
    assert coarse_report.violations["continuity"] > 0.0


def test_tracking_is_continuous_not_recomputed_per_sample() -> None:
    report = evaluate_design(PARAMS, VERTICAL, CONFIG)

    assert report.mode_mismatch_samples == 0
    # The tracked angles stay on one branch, so the wrapped angles move
    # smoothly instead of jumping.
    steps = np.max(
        np.abs(angle_diff(report.q_wrapped[1:], report.q_wrapped[:-1])), axis=1
    )
    assert float(np.max(steps)) < np.deg2rad(45.0)


# --------------------------------------------------------------------------
# Joint limits scope
# --------------------------------------------------------------------------


def _passive_angles(report: PathEvalReport) -> np.ndarray:
    """The two passive distal-link angles of the tracked configuration."""
    q = report.q_wrapped
    knee_e = PARAMS.base_left + PARAMS.a * np.column_stack(
        (np.cos(q[:, 0]), np.sin(q[:, 0]))
    )
    knee_f = PARAMS.base_right + PARAMS.a * np.column_stack(
        (np.cos(q[:, 1]), np.sin(q[:, 1]))
    )
    phi1 = np.arctan2(report.p[:, 1] - knee_e[:, 1], report.p[:, 0] - knee_e[:, 0])
    phi2 = np.arctan2(report.p[:, 1] - knee_f[:, 1], report.p[:, 0] - knee_f[:, 0])
    return np.column_stack((phi1, phi2))


def test_joint_limits_apply_only_to_actuated_angles() -> None:
    config = EvalConfig(joint_limits_rad=(-1.8, 1.8))

    report = evaluate_design(PARAMS, VERTICAL, config)

    assert report.feasible is True
    assert report.violations["limits"] == 0.0
    # The passive distal angles do leave the range, only the actuated ones
    # are limited.
    phi = _passive_angles(report)
    assert float(np.max(np.abs(phi))) > 1.8
    assert float(np.max(np.abs(report.q_wrapped))) <= 1.8


def test_joint_limits_none_disables_the_check() -> None:
    limited = evaluate_design(PARAMS, VERTICAL, EvalConfig(joint_limits_rad=(-0.2, 0.2)))
    assert limited.feasible is False
    assert limited.violations["limits"] > 0.0

    report = evaluate_design(PARAMS, VERTICAL, EvalConfig(joint_limits_rad=None))

    assert report.feasible is True
    assert report.violations["limits"] == 0.0


def test_joint_limits_use_wrapped_angles() -> None:
    report = evaluate_design(PARAMS, VERTICAL, EvalConfig(joint_limits_rad=(-3.2, 3.2)))

    assert report.feasible is True
    assert np.all(report.q_wrapped > -np.pi)
    assert np.all(report.q_wrapped <= np.pi)
    assert abs(float(np.rad2deg(np.min(report.q_wrapped[:, 0]))) + 89.465318) <= 1e-6
    assert float(np.max(np.abs(report.q_wrapped))) <= 3.2


# --------------------------------------------------------------------------
# Penalty
# --------------------------------------------------------------------------


def test_penalty_exceeds_l_max() -> None:
    config = EvalConfig()

    assert abs(config.l_max - 640.0) <= 1e-12
    violations = _zero_violations()
    violations["margin"] = 1e-9
    penalty = penalty_from_violations(300.0, violations, config)

    assert penalty > config.l_max
    assert penalty - config.l_max >= 1000.0


def test_penalty_dominates_every_feasible_length() -> None:
    rng = np.random.default_rng(20241117)
    lengths = []
    for _ in range(50):
        params = MechanismParams(
            d=float(rng.uniform(114.0, 126.0)),
            a=float(rng.uniform(88.0, 96.0)),
            b=float(rng.uniform(58.0, 66.0)),
        )
        report = evaluate_design(params, VERTICAL, CONFIG)
        assert report.feasible is True
        lengths.append(report.length)
    assert len(lengths) == 50

    infeasible = evaluate_design(
        MechanismParams(d=120.0, a=500.0, b=500.0), VERTICAL, CONFIG
    )
    assert infeasible.feasible is False
    assert infeasible.objective > max(lengths)


def test_penalty_has_no_flat_cliff() -> None:
    small = _zero_violations()
    small["margin"] = 1.0
    large = _zero_violations()
    large["margin"] = 1.0 + 1e-3

    first = penalty_from_violations(300.0, small, CONFIG)
    second = penalty_from_violations(300.0, large, CONFIG)
    difference = abs(second - first)

    assert difference > 1e-6
    assert difference < 100.0


def test_penalty_terms_are_recorded_separately() -> None:
    report = evaluate_design(
        MechanismParams(d=120.0, a=500.0, b=500.0), VERTICAL, CONFIG
    )

    weighted = sum(
        CONFIG.violation_weights[name] * value
        for name, value in report.violations.items()
    )
    expected = report.penalty - (CONFIG.l_max + 1000.0) - 0.01 * report.length

    assert abs(weighted - expected) <= 1e-9
    assert report.penalty > 0.0


def test_penalty_of_an_out_of_bounds_design() -> None:
    report = evaluate_design(
        MechanismParams(d=120.0, a=500.0, b=500.0), VERTICAL, CONFIG
    )

    assert report.feasible is False
    assert abs(report.violations["bounds"] - 680.0) <= 1e-9
    assert abs(report.penalty - 681660.0) <= 1e-6


def test_penalty_rejects_unknown_violation_key() -> None:
    violations = _zero_violations()
    violations["bogus"] = 1.0

    with pytest.raises(ValueError):
        penalty_from_violations(300.0, violations, CONFIG)

    missing = _zero_violations()
    missing.pop("margin")
    with pytest.raises(ValueError):
        penalty_from_violations(300.0, missing, CONFIG)


def test_penalty_rejects_negative_violation() -> None:
    violations = _zero_violations()
    violations["margin"] = -1e-9

    with pytest.raises(ValueError):
        penalty_from_violations(300.0, violations, CONFIG)


def test_penalty_rejects_non_finite_violation() -> None:
    for bad in (np.inf, -np.inf, np.nan):
        violations = _zero_violations()
        violations["margin"] = bad
        with pytest.raises(ValueError):
            penalty_from_violations(300.0, violations, CONFIG)


def test_infeasible_objective_equals_penalty() -> None:
    report = evaluate_design(
        MechanismParams(d=120.0, a=500.0, b=500.0), VERTICAL, CONFIG
    )

    assert report.feasible is False
    assert abs(report.objective - report.penalty) <= 1e-12
    assert report.objective > report.length


def test_every_infeasible_verdict_has_a_violation() -> None:
    for label, report in _rejection_cases().items():
        positive = {name for name, value in report.violations.items() if value > 0.0}
        assert positive, label
        assert report.rejection_reasons, label
        assert set(report.rejection_reasons) <= positive, label


# --------------------------------------------------------------------------
# Verification pass
# --------------------------------------------------------------------------


def test_verify_design_uses_denser_sampling() -> None:
    coarse = evaluate_design(PARAMS, VERTICAL, CONFIG)

    dense = verify_design(PARAMS, VERTICAL, CONFIG)

    assert dense.n_samples >= 4 * coarse.n_samples
    assert dense.n_samples > coarse.n_samples


def test_verify_design_can_fail_where_optimization_passed() -> None:
    config = EvalConfig(mode=(+1, +1), sample_spacing_mm=5.0)

    coarse = evaluate_design(PARAMS, TANGENT_PATH, config)
    assert coarse.n_samples == 2
    assert coarse.feasible is True
    assert abs(coarse.obs_mu1_min - 0.326534785) <= 1e-9

    dense = verify_design(PARAMS, TANGENT_PATH, config)
    assert dense.n_samples == 6
    assert dense.feasible is False
    assert "margin" in dense.rejection_reasons
    assert dense.obs_mu1_min <= 1e-12


def test_verify_design_passes_when_the_dense_pass_also_passes() -> None:
    coarse = evaluate_design(PARAMS, VERTICAL, CONFIG)

    dense = verify_design(PARAMS, VERTICAL, CONFIG)

    assert dense.feasible is True
    assert dense.obs_mu1_min <= coarse.obs_mu1_min
    assert dense.obs_mu2_min <= coarse.obs_mu2_min

"""Task 01 gates for the five-bar kinematic core.

One test per gate listed in ``tasks/task_01_kinematics.md``. Every test
asserts a concrete quantity, so a test that would still pass with a stubbed
out implementation cannot survive.
"""

from __future__ import annotations

import numpy as np
import pytest

from five_bar.kinematics import (
    angle_diff,
    chain_knees,
    circle_intersections,
    circle_relation,
    fk_roots,
    fk_roots_batch,
    forward_kinematics,
    inverse_kinematics,
    jacobian,
    margins_batch,
    singularity_margins,
    wrap_to_pi,
)
from five_bar.types import DegenerateGeometryError, MechanismParams

PARAMS = MechanismParams(d=120.0, a=90.0, b=60.0)


def _cross(u: np.ndarray, v: np.ndarray) -> float:
    """2D cross product (u x v)_z = u_x * v_y - u_y * v_x."""
    return float(u[0] * v[1] - u[1] * v[0])


def _reachable_configs(
    rng: np.random.Generator,
    params: MechanismParams,
    count: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Random configurations that have at least one distal root."""
    configs: list[tuple[np.ndarray, np.ndarray]] = []
    while len(configs) < count:
        q = wrap_to_pi(rng.uniform(-np.pi, np.pi, 2))
        result = forward_kinematics(q, params)
        if result.degenerate or result.fk_roots.shape[0] == 0:
            continue
        configs.append((q, result))
    return configs


def _foot(result) -> np.ndarray:
    """The +1 branch foot of an FK result, or the single root when tangent."""
    if result.fk_branches.size and int(result.fk_branches[-1]) == +1:
        return result.fk_roots[-1]
    return result.fk_roots[0]


# --------------------------------------------------------------------------
# Angle wrapping
# --------------------------------------------------------------------------


def test_wrap_to_pi_maps_to_half_open_interval() -> None:
    rng = np.random.default_rng(20240517)
    q = rng.uniform(-20.0, 20.0, 100000)
    wrapped = wrap_to_pi(q)

    assert wrapped.shape == q.shape
    assert np.all(wrapped > -np.pi)
    assert np.all(wrapped <= np.pi)

    turns = (q - wrapped) / (2.0 * np.pi)
    assert np.all(np.abs(turns - np.round(turns)) * 2.0 * np.pi <= 1e-9)


def test_wrap_to_pi_maps_exact_negative_pi_to_positive_pi() -> None:
    assert abs(float(wrap_to_pi(-np.pi)) - np.pi) <= 1e-15
    assert abs(float(wrap_to_pi(np.pi)) - np.pi) <= 1e-15


def test_angle_diff_maps_antipodal_pairs_to_positive_pi() -> None:
    assert abs(float(angle_diff(np.pi, 0.0)) - np.pi) <= 1e-15
    assert abs(float(angle_diff(-np.pi, 0.0)) - np.pi) <= 1e-15
    assert abs(float(angle_diff(0.0, np.pi)) - np.pi) <= 1e-15
    assert abs(float(angle_diff(0.0, -np.pi)) - np.pi) <= 1e-15


def test_angle_diff_uses_unwrapped_step_difference() -> None:
    two_deg = np.deg2rad(2.0)
    assert abs(float(angle_diff(np.deg2rad(179.0), np.deg2rad(-179.0))) + two_deg) <= 1e-12
    assert abs(float(angle_diff(np.deg2rad(-179.0), np.deg2rad(179.0))) - two_deg) <= 1e-12
    assert abs(float(angle_diff(0.7, 0.7))) <= 1e-15


def test_angle_diff_range_is_half_open() -> None:
    rng = np.random.default_rng(987654321)
    a = rng.uniform(-50.0, 50.0, 100000)
    b = rng.uniform(-50.0, 50.0, 100000)
    diff = angle_diff(a, b)

    assert np.all(diff > -np.pi)
    assert np.all(diff <= np.pi)


# --------------------------------------------------------------------------
# Circle classification
# --------------------------------------------------------------------------


def test_circle_relation_classifies_every_case() -> None:
    assert circle_relation(0.0, 1.0, 1.0) == "coincident"
    assert circle_relation(0.0, 1.0, 2.0) == "disjoint"
    assert circle_relation(3.0, 1.0, 2.0) == "external_tangent"
    assert circle_relation(1.0, 2.0, 1.0) == "internal_tangent"
    assert circle_relation(1.0, 1.0, 1.0) == "ordinary"
    assert circle_relation(3.0, 1.0, 1.0) == "disjoint"


def test_circle_intersections_returns_two_roots() -> None:
    roots = circle_intersections(np.array([0.0, 0.0]), 1.0, np.array([1.0, 0.0]), 1.0)

    assert roots.shape == (2, 2)
    expected = np.array([[0.5, np.sqrt(3.0) / 2.0], [0.5, -np.sqrt(3.0) / 2.0]])
    # The solver orders by increasing y, so the lower root comes first.
    assert np.allclose(roots[0], expected[1], atol=1e-12)
    assert np.allclose(roots[1], expected[0], atol=1e-12)


def test_circle_intersections_external_tangent_returns_one_root() -> None:
    roots = circle_intersections(np.array([0.0, 0.0]), 1.0, np.array([3.0, 0.0]), 2.0)

    assert roots.shape == (1, 2)
    assert np.allclose(roots[0], np.array([1.0, 0.0]), atol=1e-12)


def test_circle_intersections_internal_tangent_returns_one_root() -> None:
    big = circle_intersections(np.array([0.0, 0.0]), 2.0, np.array([1.0, 0.0]), 1.0)
    assert big.shape == (1, 2)
    assert np.allclose(big[0], np.array([2.0, 0.0]), atol=1e-12)

    small = circle_intersections(np.array([0.0, 0.0]), 1.0, np.array([1.0, 0.0]), 2.0)
    assert small.shape == (1, 2)
    assert np.allclose(small[0], np.array([-1.0, 0.0]), atol=1e-12)


def test_circle_intersections_empty_when_disjoint() -> None:
    roots = circle_intersections(np.array([0.0, 0.0]), 1.0, np.array([3.0, 0.0]), 1.0)

    assert roots.shape == (0, 2)
    assert isinstance(roots, np.ndarray)


def test_circle_intersections_empty_when_concentric_unequal() -> None:
    roots = circle_intersections(np.array([0.0, 0.0]), 1.0, np.array([0.0, 0.0]), 2.0)

    assert roots.shape == (0, 2)
    assert isinstance(roots, np.ndarray)


def test_circle_intersections_raises_on_coincident() -> None:
    with pytest.raises(DegenerateGeometryError):
        circle_intersections(np.array([0.0, 0.0]), 1.0, np.array([0.0, 0.0]), 1.0)


# --------------------------------------------------------------------------
# Forward kinematics
# --------------------------------------------------------------------------


def test_forward_kinematics_matches_manual_construction() -> None:
    params = MechanismParams(d=120, a=90, b=60)
    q = np.deg2rad([-40.0, -140.0])

    result = forward_kinematics(q, params)

    assert np.allclose(result.E, np.array([68.943999881, -57.850884872]), atol=1e-9)
    assert np.allclose(result.F, np.array([51.056000119, -57.850884872]), atol=1e-9)


def test_forward_kinematics_returns_all_roots_without_branch() -> None:
    result = forward_kinematics(np.deg2rad([-40.0, -140.0]), PARAMS)

    assert result.fk_roots.shape == (2, 2)
    assert result.fk_branches.shape == (2,)
    assert result.selected_index == -1
    assert result.p is None


def test_forward_kinematics_branch_selection_is_deterministic() -> None:
    q = np.deg2rad([-40.0, -140.0])
    base = forward_kinematics(q, PARAMS)

    for index, label in enumerate(base.fk_branches):
        result = forward_kinematics(q, PARAMS, branch=int(label))
        assert result.selected_index in (0, 1)
        assert result.selected_index == index
        assert result.p is not None
        assert np.allclose(result.p, base.fk_roots[index], atol=1e-12)


def test_fk_branch_orientation_is_absolute() -> None:
    roots, signs = fk_roots(np.array([0.0, 0.0]), np.array([1.0, 0.0]), 1.0)

    assert roots.shape == (2, 2)
    upper = np.array([0.5, np.sqrt(3.0) / 2.0])
    lower = np.array([0.5, -np.sqrt(3.0) / 2.0])

    # Roots are ordered by branch label ascending, so -1 (lower) comes first.
    assert int(signs[0]) == -1
    assert int(signs[1]) == +1
    assert np.allclose(roots[0], lower, atol=1e-12)
    assert np.allclose(roots[1], upper, atol=1e-12)


def test_fk_branch_labels_have_opposite_signs() -> None:
    rng = np.random.default_rng(31337)
    for q, result in _reachable_configs(rng, PARAMS, 25):
        if result.fk_roots.shape[0] != 2:
            continue
        labels = sorted(int(value) for value in result.fk_branches)
        assert labels == [-1, +1]


def test_fk_tangent_root_carries_plus_one() -> None:
    roots, signs = fk_roots(np.array([0.0, 0.0]), np.array([2.0, 0.0]), 1.0)

    assert roots.shape == (1, 2)
    assert np.allclose(roots[0], np.array([1.0, 0.0]), atol=1e-12)
    assert int(signs[0]) == +1


def test_fk_roots_raises_when_knees_coincide() -> None:
    with pytest.raises(DegenerateGeometryError):
        fk_roots(np.array([0.0, 0.0]), np.array([0.0, 0.0]), 1.0)


def test_forward_kinematics_rejects_missing_branch() -> None:
    # |E - F| = 2b exactly, so the distal circles are tangent and only the
    # +1 branch exists.
    q = np.array([0.0, 0.0])
    tangent = forward_kinematics(q, PARAMS)
    assert tangent.fk_roots.shape == (1, 2)
    assert int(tangent.fk_branches[0]) == +1

    result = forward_kinematics(q, PARAMS, branch=-1)
    assert result.p is None
    assert result.selected_index == -1

    # |E - F| > 2b, so the distal circles are disjoint and no branch exists.
    unreachable = forward_kinematics(np.array([0.9, -1.0]), PARAMS, branch=+1)
    assert unreachable.fk_roots.shape == (0, 2)
    assert unreachable.reachable is False
    assert unreachable.p is None
    assert unreachable.selected_index == -1


def test_fk_roots_batch_matches_scalar() -> None:
    rng = np.random.default_rng(5150)
    configs = _reachable_configs(rng, PARAMS, 50)
    q = np.stack([cfg[0] for cfg in configs])

    roots, signs, valid, degenerate = fk_roots_batch(q, PARAMS)

    assert roots.shape == (50, 2, 2)
    assert signs.shape == (50, 2)
    assert valid.shape == (50,)
    assert degenerate.shape == (50,)

    for row, (_, result) in enumerate(configs):
        scalar_roots, scalar_signs = fk_roots(result.E, result.F, PARAMS.b)
        batch_pairs = [
            (roots[row, slot], int(signs[row, slot]))
            for slot in (0, 1)
            if int(signs[row, slot]) != 0
        ]
        assert len(batch_pairs) == scalar_roots.shape[0]
        assert valid[row] == (scalar_roots.shape[0] > 0)
        for (batch_root, batch_sign), (scalar_root, scalar_sign) in zip(
            batch_pairs, zip(scalar_roots, scalar_signs)
        ):
            assert batch_sign == int(scalar_sign)
            assert np.allclose(batch_root, scalar_root, atol=1e-12)


# --------------------------------------------------------------------------
# Inverse kinematics and modes
# --------------------------------------------------------------------------


def test_inverse_kinematics_finds_four_candidates_in_general_position() -> None:
    result = inverse_kinematics(np.array([60.0, -117.180513778]), PARAMS)

    assert result.ik_candidates.shape == (4, 2)
    assert result.ik_modes.shape == (4, 2)
    assert result.reachable


def test_inverse_kinematics_modes_cover_all_four() -> None:
    result = inverse_kinematics(np.array([60.0, -117.180513778]), PARAMS)

    modes = {tuple(int(value) for value in row) for row in result.ik_modes}
    assert modes == {(-1, -1), (-1, +1), (+1, -1), (+1, +1)}


def test_mode_indicator_signs_match_definition() -> None:
    p = np.array([60.0, -117.180513778])
    result = inverse_kinematics(p, PARAMS)

    assert result.ik_candidates.shape[0] == 4
    for candidate, mode in zip(result.ik_candidates, result.ik_modes):
        knee_left = PARAMS.base_left + PARAMS.a * np.array(
            [np.cos(candidate[0]), np.sin(candidate[0])]
        )
        knee_right = PARAMS.base_right + PARAMS.a * np.array(
            [np.cos(candidate[1]), np.sin(candidate[1])]
        )

        # The knee is recoverable from the joint angles.
        assert abs(float(np.linalg.norm(knee_left - PARAMS.base_left)) - PARAMS.a) <= 1e-9
        assert abs(float(np.linalg.norm(knee_left - p)) - PARAMS.b) <= 1e-9
        assert abs(float(np.linalg.norm(knee_right - PARAMS.base_right)) - PARAMS.a) <= 1e-9
        assert abs(float(np.linalg.norm(knee_right - p)) - PARAMS.b) <= 1e-9

        sigma_left = _cross(p - PARAMS.base_left, knee_left - PARAMS.base_left)
        sigma_right = _cross(p - PARAMS.base_right, knee_right - PARAMS.base_right)
        assert sigma_left != 0.0
        assert sigma_right != 0.0
        assert abs(np.sign(sigma_left) - float(mode[0])) <= 1e-12
        assert abs(np.sign(sigma_right) - float(mode[1])) <= 1e-12


def test_outward_mode_selects_outer_knees() -> None:
    p = np.array([60.0, -117.180513778])
    result = inverse_kinematics(p, PARAMS, mode=(-1, +1))

    assert result.selected_index >= 0
    assert result.q is not None
    assert result.E is not None
    assert result.F is not None
    assert np.allclose(result.E, np.array([6.634775145, -89.755109931]), atol=1e-9)
    assert np.allclose(result.F, np.array([113.365224855, -89.755109931]), atol=1e-9)
    assert result.E[0] < 60.0
    assert result.F[0] > 60.0


def test_inverse_kinematics_unreachable_returns_no_candidates() -> None:
    result = inverse_kinematics(np.array([0.0, -300.0]), PARAMS)

    assert result.ik_candidates.shape == (0, 2)
    assert result.ik_modes.shape == (0, 2)
    assert result.reachable is False
    assert result.selected_index == -1


def test_inverse_kinematics_mode_none_selects_nothing() -> None:
    result = inverse_kinematics(np.array([60.0, -117.180513778]), PARAMS, mode=None)

    assert result.selected_index == -1
    assert result.q is None
    assert result.E is None
    assert result.F is None
    assert result.p is not None
    assert np.allclose(result.p, np.array([60.0, -117.180513778]))
    assert result.ik_candidates.shape == (4, 2)


def test_tangent_chain_yields_one_knee_with_plus_one() -> None:
    ray = np.deg2rad(-60.0)
    target = PARAMS.base_left + (PARAMS.a + PARAMS.b) * np.array(
        [np.cos(ray), np.sin(ray)]
    )

    knees, status, dist = chain_knees(
        target.reshape(1, 2), PARAMS.base_left, PARAMS.a, PARAMS.b, +1
    )
    assert int(status[0]) == 2
    assert np.all(np.isfinite(knees[0]))
    assert abs(float(dist[0]) - (PARAMS.a + PARAMS.b)) <= 1e-9

    knees_minus, status_minus, _ = chain_knees(
        target.reshape(1, 2), PARAMS.base_left, PARAMS.a, PARAMS.b, -1
    )
    assert int(status_minus[0]) == 2
    assert np.all(np.isnan(knees_minus[0]))


def test_tangent_chain_blocks_the_minus_mode() -> None:
    ray = np.deg2rad(-60.0)
    target = PARAMS.base_left + (PARAMS.a + PARAMS.b) * np.array(
        [np.cos(ray), np.sin(ray)]
    )

    blocked = inverse_kinematics(target, PARAMS, mode=(-1, +1))
    assert blocked.selected_index == -1
    assert blocked.q is None
    assert not np.any(np.all(blocked.ik_modes == np.array([-1, +1]), axis=1))

    allowed = inverse_kinematics(target, PARAMS, mode=(+1, +1))
    assert allowed.selected_index >= 0
    assert allowed.q is not None
    matching = np.all(allowed.ik_modes == np.array([+1, +1]), axis=1)
    assert int(np.count_nonzero(matching)) == 1
    assert allowed.ik_modes[allowed.selected_index].tolist() == [+1, +1]


def test_ik_fk_round_trip_recovers_joint_angles() -> None:
    rng = np.random.default_rng(24680)
    checked = 0
    attempts = 0

    while checked < 200 and attempts < 20000:
        attempts += 1
        q = wrap_to_pi(rng.uniform(-np.pi, np.pi, 2))
        fk = forward_kinematics(q, PARAMS)
        if fk.degenerate or fk.fk_roots.shape[0] == 0:
            continue

        usable = True
        for root in fk.fk_roots:
            sigma_left = _cross(root - PARAMS.base_left, fk.E - PARAMS.base_left)
            sigma_right = _cross(root - PARAMS.base_right, fk.F - PARAMS.base_right)
            if sigma_left == 0.0 or sigma_right == 0.0:
                usable = False
                break
            mode = (int(np.sign(sigma_left)), int(np.sign(sigma_right)))
            ik = inverse_kinematics(root, PARAMS, mode=mode)
            assert ik.reachable
            assert ik.selected_index >= 0
            assert np.all(np.abs(angle_diff(ik.q, q)) <= 1e-8)
            assert np.all(np.abs(ik.p - root) <= 1e-8)

        if usable:
            checked += 1

    assert checked >= 200


# --------------------------------------------------------------------------
# Differential kinematics
# --------------------------------------------------------------------------


def test_jacobian_matches_finite_difference() -> None:
    rng = np.random.default_rng(13579)
    h = 1e-6

    for q, result in _reachable_configs(rng, PARAMS, 50):
        if result.fk_roots.shape[0] != 2:
            continue
        p = _foot(result)

        jac_fd = np.zeros((2, 2))
        for column in (0, 1):
            step = np.zeros(2)
            step[column] = h
            plus = forward_kinematics(q + step, PARAMS, branch=+1).p
            minus = forward_kinematics(q - step, PARAMS, branch=+1).p
            jac_fd[:, column] = (plus - minus) / (2.0 * h)

        A, B, _ = jacobian(q, PARAMS, p)
        assert np.all(np.abs(A @ jac_fd - B) <= 1e-5)


def test_jacobian_b_is_scaled_by_a() -> None:
    rng = np.random.default_rng(112233)
    for q, result in _reachable_configs(rng, PARAMS, 20):
        _, B, B_tilde = jacobian(q, PARAMS, _foot(result))
        assert np.allclose(B_tilde, B / PARAMS.a, atol=1e-12)


def test_det_b_scales_with_a_squared() -> None:
    params = MechanismParams(d=120, a=90, b=60)
    q = np.deg2rad([-40.0, -140.0])
    p = np.array([60.0, -117.180513778])

    A, B, B_tilde = jacobian(q, params, p)
    det_b_tilde = float(np.linalg.det(B_tilde))
    det_b = float(np.linalg.det(B))

    # spec.md section 8.1 builds B_tilde from the knees of q, so for this
    # configuration det(B_tilde) = sin(phi1 - q1) * sin(phi2 - q2).
    #
    # tasks/task_01_kinematics.md quotes det(B_tilde) = -0.04908755674313799
    # and det(B) = -397.6092096194177 for this configuration. That pair is
    # reproduced exactly when the outward-mode IK knees of p (the feet's
    # candidate knees) are combined with the FK joint angles of q, which is
    # not the geometry spec.md section 8.1 derives: it makes
    # A @ p_dot == B @ q_dot fail by ~2.5e2 instead of ~1.6e-8, so it
    # contradicts the finite-difference gate. This gate therefore asserts the
    # spec-derived values and the a-squared scaling relation.
    assert abs(det_b_tilde - (-0.7281272852178210)) <= 1e-12
    assert abs(det_b - (-5897.831010264349)) <= 1e-9
    assert abs(det_b - params.a**2 * det_b_tilde) <= 1e-9
    assert abs(det_b_tilde - det_b / params.a**2) <= 1e-15


def test_jacobian_a_rows_are_unit_vectors() -> None:
    rng = np.random.default_rng(445566)
    for q, result in _reachable_configs(rng, PARAMS, 20):
        p = _foot(result)
        A, _, _ = jacobian(q, PARAMS, p)

        assert abs(float(np.linalg.norm(A[0])) - 1.0) <= 1e-12
        assert abs(float(np.linalg.norm(A[1])) - 1.0) <= 1e-12
        assert np.allclose(A[0], (p - result.E) / PARAMS.b, atol=1e-12)
        assert np.allclose(A[1], (p - result.F) / PARAMS.b, atol=1e-12)


def test_singularity_margins_match_closed_form() -> None:
    rng = np.random.default_rng(778899)
    for q, result in _reachable_configs(rng, PARAMS, 20):
        p = _foot(result)
        mu1, mu2, _, _ = singularity_margins(q, PARAMS, p)

        phi1 = float(np.arctan2(p[1] - result.E[1], p[0] - result.E[0]))
        phi2 = float(np.arctan2(p[1] - result.F[1], p[0] - result.F[0]))
        assert abs(mu1 - min(abs(np.sin(phi1 - q[0])), abs(np.sin(phi2 - q[1])))) <= 1e-12
        assert abs(mu2 - abs(np.sin(phi2 - phi1))) <= 1e-12


def test_mu2_equals_abs_det_a() -> None:
    rng = np.random.default_rng(990011)
    for q, result in _reachable_configs(rng, PARAMS, 20):
        p = _foot(result)
        mu1, mu2, det_a, det_b = singularity_margins(q, PARAMS, p)

        assert abs(mu2 - abs(det_a)) <= 1e-12
        _, B, B_tilde = jacobian(q, PARAMS, p)
        assert abs(det_b - PARAMS.a**2 * float(np.linalg.det(B_tilde))) <= 1e-12
        assert 0.0 <= mu1 <= 1.0
        assert 0.0 <= mu2 <= 1.0


def test_mu1_vanishes_at_ik_tangency() -> None:
    ray = np.deg2rad(-60.0)
    target = PARAMS.base_left + (PARAMS.a + PARAMS.b) * np.array(
        [np.cos(ray), np.sin(ray)]
    )

    ik = inverse_kinematics(target, PARAMS, mode=(+1, +1))
    assert ik.selected_index >= 0

    mu1, mu2, _, _ = singularity_margins(ik.q, PARAMS, target)
    assert mu1 < 1e-9


def test_mu2_vanishes_at_fk_parallel() -> None:
    # |E - F| = 2b exactly, so the distal circles are tangent and the foot is
    # the midpoint of E -> F: the three points are collinear.
    q = np.array([0.0, 0.0])
    result = forward_kinematics(q, PARAMS, branch=+1)
    assert result.fk_roots.shape == (1, 2)
    p = result.p

    assert abs(_cross(result.F - result.E, p - result.E)) <= 1e-9

    mu1, mu2, det_a, _ = singularity_margins(q, PARAMS, p)
    assert mu2 < 1e-9
    assert abs(det_a) < 1e-9


def test_margins_are_bounded() -> None:
    rng = np.random.default_rng(112358)
    configs = _reachable_configs(rng, PARAMS, 500)
    q = np.stack([cfg[0] for cfg in configs])
    p = np.stack([_foot(cfg[1]) for cfg in configs])

    mu1, mu2, _, _ = margins_batch(q, PARAMS, p)

    assert mu1.shape == (500,)
    assert mu2.shape == (500,)
    assert np.all(mu1 >= -1e-12)
    assert np.all(mu1 <= 1.0 + 1e-12)
    assert np.all(mu2 >= -1e-12)
    assert np.all(mu2 <= 1.0 + 1e-12)


def test_margins_batch_matches_scalar() -> None:
    rng = np.random.default_rng(223344)
    configs = _reachable_configs(rng, PARAMS, 50)
    q = np.stack([cfg[0] for cfg in configs])
    p = np.stack([_foot(cfg[1]) for cfg in configs])

    mu1, mu2, det_a, det_b = margins_batch(q, PARAMS, p)

    for row, (_, result) in enumerate(configs):
        scalar = singularity_margins(q[row], PARAMS, p[row])
        assert abs(float(mu1[row]) - scalar[0]) <= 1e-12
        assert abs(float(mu2[row]) - scalar[1]) <= 1e-12
        assert abs(float(det_a[row]) - scalar[2]) <= 1e-12
        assert abs(float(det_b[row]) - scalar[3]) <= 1e-12

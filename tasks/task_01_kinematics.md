# Task 01: Kinematic core

Implement `src/five_bar/kinematics.py`. This phase delivers the tested kinematic core that every later phase depends on.

## Scope

| File | Action |
|------|--------|
| `src/five_bar/kinematics.py` | Replace every `raise NotImplementedError` with a working implementation. |
| `tests/test_kinematics.py` | New. One test per gate below. |

Do not touch `types.py`, `evaluator.py`, `optimizer.py`, or the GUI. This phase has no Qt imports and no path logic.

Every number in this file was computed from the reference implementation. The fixtures are given as exact expressions so the tests reproduce them without transcription errors.

## What to implement

1. `wrap_to_pi(q)`: wrap radians into (-π, π]. An exact -π maps to +π.
2. `angle_diff(a, b)`: `atan2(sin(a - b), cos(a - b))`, then map an exact -π to +π.
3. `circle_relation(dist, r0, r1)`: classify two circles per spec.md section 3.1. Return one of `"coincident"`, `"disjoint"`, `"external_tangent"`, `"internal_tangent"`, `"ordinary"`.
4. `circle_intersections(c0, r0, c1, r1)`: the general two-circle solver. Return (K, 2) with K in {0, 1, 2}, ordered by increasing y then increasing x. Return shape (0, 2) for disjoint circles. Raise `DegenerateGeometryError` for coincident circles.
5. `chain_knees(p, base, a, b, sigma)`: the vectorized signed chain solver, `K = H + x*e + sigma*h*n`. Return the knees (N, 2), a status (N,) int8 with 0 ok, 1 unreachable, 2 tangent, 3 degenerate, and the base-to-target distance (N,).
6. `fk_roots(E, F, b)`: the distal roots and their branch labels. Roots are ordered by label ascending, so -1 precedes +1. A single tangent root carries +1. Raise `DegenerateGeometryError` when E equals F.
7. `fk_roots_batch(q, params)`: the batch form. Return the roots (N, 2, 2), the signs (N, 2) int8, a valid (N,) bool, and a degenerate (N,) bool.
8. `forward_kinematics(q, params, branch=None)`: build E and F, solve circle(E, b) against circle(F, b), label each root with `sigma_FK = sign(((F - E) x (P - E))_z)`. When `branch` is None, select nothing. When `branch` is given, select the root whose label matches; if no root matches, leave `p` as None and `selected_index` as -1.
9. `inverse_kinematics(p, params, mode=None)`: for the left chain solve circle(A, a) against circle(P, b) to get the candidate knee E; for the right chain solve circle(B, a) against circle(P, b) to get F. Each chain contributes 0, 1, or 2 knees. Enumerate every (E, F) combination, so up to 4 candidates. Label each with `sigma_L = sign(((P - A) x (E - A))_z)` and `sigma_R = sign(((P - B) x (F - B))_z)`. When `mode` is given, select the candidate matching it; if none matches, leave `q`, `E`, `F` as None.
10. `jacobian(q, params, p)`: return `(A, B, B_tilde)` per spec.md section 8.1.
11. `margins_batch(q, params, p)` and `singularity_margins(q, params, p)`: per spec.md sections 8.2 and 8.3.

### Tangency and degeneracy policy

These rules are the core of this phase. A circle query resolves to exactly one case, with `TOL = 1e-9`:

| Condition | Case | Result |
|-----------|------|--------|
| dist <= TOL and \|r0 - r1\| <= TOL | coincident | Raise `DegenerateGeometryError` |
| dist <= TOL and \|r0 - r1\| > TOL | disjoint | No roots |
| \|dist - (r0 + r1)\| <= TOL | external tangent | One root at `c0 + r0*e` |
| dist > TOL and \|dist - \|r0 - r1\|\| <= TOL | internal tangent | One root at `c0 + r0*e` when r0 > r1, at `c0 - r0*e` when r1 > r0 |
| dist > r0 + r1 or dist < \|r0 - r1\| | disjoint | No roots |
| otherwise | ordinary | Two roots |

Equal radii with a center distance of 0 is the coincident case, not internal tangency, because |r0 - r1| = 0 and the coincident test comes first.

A tangent chain has a single knee whose cross product is exactly zero, so its sign is undefined. Assign +1 to that knee, in both IK and FK. Two consequences follow and both are tested: a tangent chain is usable in a mode that asks for +1 on that chain, and unavailable in a mode that asks for -1.

### Numerical care

- Compute `phi1` and `phi2` with `atan2` on the unit distal directions, not by angle arithmetic on raw vectors.
- Guard the tangent case against a negative square root by clamping to zero.
- `det(B) = a**2 * det(B_tilde)`. B = a * B_tilde scales every entry of a 2x2 matrix, so the determinant scales by a squared.

## Gates

Run: `python -m pytest tests/test_kinematics.py -v`

Every test below must exist, must assert the stated quantity, and must pass. A test that would still pass if the function returned `None` counts as a failure.

### Angle wrapping

| Test | Assertion |
|------|-----------|
| `test_wrap_to_pi_maps_to_half_open_interval` | For 100000 random angles drawn uniformly from [-20, 20] rad with a fixed seed, every wrapped value lies strictly above -π and at most π, and differs from its input by a multiple of 2π to within 1e-9. |
| `test_wrap_to_pi_maps_exact_negative_pi_to_positive_pi` | `wrap_to_pi(-pi)` equals π to within 1e-15, and `wrap_to_pi(pi)` equals π to within 1e-15. |
| `test_angle_diff_maps_antipodal_pairs_to_positive_pi` | `angle_diff(pi, 0)` and `angle_diff(-pi, 0)` both equal π to within 1e-15. `angle_diff(0, pi)` and `angle_diff(0, -pi)` both equal π to within 1e-15. |
| `test_angle_diff_uses_unwrapped_step_difference` | `angle_diff(deg2rad(179), deg2rad(-179))` equals `deg2rad(-2)` to within 1e-12, and the reversed pair gives `deg2rad(2)`. `angle_diff(x, x)` is 0 to within 1e-15. |
| `test_angle_diff_range_is_half_open` | For 100000 random angle pairs, every difference lies strictly above -π and at most π. |

### Circle classification

| Test | Assertion |
|------|-----------|
| `test_circle_relation_classifies_every_case` | `circle_relation(0.0, 1.0, 1.0)` is `"coincident"`, `circle_relation(0.0, 1.0, 2.0)` is `"disjoint"`, `circle_relation(3.0, 1.0, 2.0)` is `"external_tangent"`, `circle_relation(1.0, 2.0, 1.0)` is `"internal_tangent"`, `circle_relation(1.0, 1.0, 1.0)` is `"ordinary"`, and `circle_relation(3.0, 1.0, 1.0)` is `"disjoint"`. || `test_circle_intersections_returns_two_roots` | Two unit circles centered at (0, 0) and (1, 0) give exactly 2 roots, each within 1e-12 of (0.5, ±sqrt(3)/2). |
| `test_circle_intersections_external_tangent_returns_one_root` | Unit circle at (0, 0) and radius-2 circle at (3, 0) return exactly 1 root within 1e-12 of (1, 0). |
| `test_circle_intersections_internal_tangent_returns_one_root` | Radius-2 circle at (0, 0) and unit circle at (1, 0) return exactly 1 root within 1e-12 of (2, 0). The reversed radii, radius-1 at (0, 0) and radius-2 at (1, 0), return exactly 1 root within 1e-12 of (-1, 0). |
| `test_circle_intersections_empty_when_disjoint` | Two unit circles centered at (0, 0) and (3, 0) return shape (0, 2), not (0,) and not an empty list. |
| `test_circle_intersections_empty_when_concentric_unequal` | A unit circle and a radius-2 circle both at (0, 0) return shape (0, 2). |
| `test_circle_intersections_raises_on_coincident` | Two unit circles both centered at (0, 0) raise `DegenerateGeometryError`. |

### Forward kinematics

| Test | Assertion |
|------|-----------|
| `test_forward_kinematics_matches_manual_construction` | With `params = MechanismParams(d=120, a=90, b=60)` and `q = [deg2rad(-40), deg2rad(-140)]`, assert E is within 1e-9 of (68.943999881, -57.850884872) and F is within 1e-9 of (51.056000119, -57.850884872). |
| `test_forward_kinematics_returns_all_roots_without_branch` | `branch=None` gives `fk_roots` of shape (2, 2) and `fk_branches` of shape (2,). Assert `selected_index == -1` and `p is None`. |
| `test_forward_kinematics_branch_selection_is_deterministic` | For each label in `fk_branches`, calling with that branch returns the matching root, `selected_index` in {0, 1}, and `p` within 1e-12 of the corresponding entry of `fk_roots`. |
| `test_fk_branch_orientation_is_absolute` | With E = (0, 0), F = (1, 0) and b = 1, `fk_roots` returns 2 roots, the upper one at (0.5, +sqrt(3)/2) within 1e-12 and the lower at (0.5, -sqrt(3)/2) within 1e-12. The upper root carries label +1 and the lower carries -1. This test fixes the sign convention and fails if every label is flipped. |
| `test_fk_branch_labels_have_opposite_signs` | For any configuration with two roots, the two `fk_branches` entries are +1 and -1, one each. |
| `test_fk_tangent_root_carries_plus_one` | With E = (0, 0), F = (2, 0) and b = 1, `fk_roots` returns exactly 1 root at (1, 0) within 1e-12, and its label is +1. |
| `test_fk_roots_raises_when_knees_coincide` | `fk_roots` with E = F = (0, 0) raises `DegenerateGeometryError`. |
| `test_forward_kinematics_rejects_missing_branch` | Requesting a branch whose sign is absent from `fk_branches` leaves `p` as None and `selected_index` as -1. |
| `test_fk_roots_batch_matches_scalar` | For 50 random configurations, `fk_roots_batch` returns the same root positions within 1e-12 and the same labels as calling `fk_roots` on each row. |

### Inverse kinematics and modes

| Test | Assertion |
|------|-----------|
| `test_inverse_kinematics_finds_four_candidates_in_general_position` | For `params = MechanismParams(d=120, a=90, b=60)` and `p = (60, -117.180513778)`, `ik_candidates` has shape (4, 2). |
| `test_inverse_kinematics_modes_cover_all_four` | The set of `ik_modes` rows equals {(-1,-1), (-1,+1), (+1,-1), (+1,+1)}. |
| `test_mode_indicator_signs_match_definition` | For every IK candidate, recompute `sign(((P - A) x (E - A))_z)` and `sign(((P - B) x (F - B))_z)` from the candidate's knee positions and assert they equal the reported `ik_modes` row to within 1e-12. The candidate's knee must be recoverable from the joint angles to within 1e-9. |
| `test_outward_mode_selects_outer_knees` | For `p = (60, -117.180513778)` and mode (-1, +1), the left knee is at (6.634775145, -89.755109931) within 1e-9 and the right knee at (113.365224855, -89.755109931) within 1e-9. The left knee has x < 60 and the right has x > 60. |
| `test_inverse_kinematics_unreachable_returns_no_candidates` | A target at distance 300 mm from A with `a=90, b=60` gives `ik_candidates` of shape (0, 2) and `reachable` False. |
| `test_inverse_kinematics_mode_none_selects_nothing` | `mode=None` leaves `selected_index` at -1 and `q` as None, while `p` is still returned. |
| `test_tangent_chain_yields_one_knee_with_plus_one` | At `T = A + (a + b) * [cos(-60 deg), sin(-60 deg)]` the left chain is tangent. `chain_knees` with sigma = +1 returns a finite knee and status 2; with sigma = -1 it returns NaN and status 2. |
| `test_tangent_chain_blocks_the_minus_mode` | At the same tangent point, inverse kinematics in mode (-1, +1) finds no matching candidate, while mode (+1, +1) finds one. |
| `test_ik_fk_round_trip_recovers_joint_angles` | For 200 random reachable configurations in (-π, π] excluding degenerate cases, take the FK root, feed it to IK, and assert the recovered joint angles match the original to within 1e-8 rad and the recovered foot is within 1e-8 mm. |

### Differential kinematics

| Test | Assertion |
|------|-----------|
| `test_jacobian_matches_finite_difference` | For 50 random configurations, build `p_dot` by central differences of FK with `h = 1e-6`, then assert `A @ p_dot` equals `B @ q_dot` to within 1e-5 in absolute value. |
| `test_jacobian_b_is_scaled_by_a` | `B_tilde` equals `B / a` to within 1e-12. |
| `test_det_b_scales_with_a_squared` | For `params = MechanismParams(d=120, a=90, b=60)`, `q = [deg2rad(-40), deg2rad(-140)]` and `p = (60, -117.180513778)`, `det(B_tilde)` equals -0.04908755674313799 to within 1e-12 and `det(B)` equals -397.6092096194177 to within 1e-9. The relation `det(B) == a**2 * det(B_tilde)` holds to within 1e-9. |
| `test_jacobian_a_rows_are_unit_vectors` | Every row of A has norm 1 to within 1e-12, and the rows are (P-E)/b and (P-F)/b to within 1e-12. |
| `test_singularity_margins_match_closed_form` | `mu1` equals `min(abs(sin(phi1 - q1)), abs(sin(phi2 - q2)))` to within 1e-12, and `mu2` equals `abs(sin(phi2 - phi1))` to within 1e-12. |
| `test_mu2_equals_abs_det_a` | `abs(det(A))` equals `mu2` to within 1e-12, and `det_B` equals `a**2 * det(B_tilde)` to within 1e-12. |
| `test_mu1_vanishes_at_ik_tangency` | Place the foot at exactly `a + b` from A along the ray at -60 degrees. Then `mu1` is below 1e-9. |
| `test_mu2_vanishes_at_fk_parallel` | Construct a configuration where E, F, and P are collinear. Then `mu2` is below 1e-9 and `abs(det(A))` is below 1e-9. |
| `test_margins_are_bounded` | Across 500 random configurations, `mu1` and `mu2` both lie in [0, 1] to within 1e-12. |
| `test_margins_batch_matches_scalar` | For 50 random configurations, `margins_batch` returns the same mu1, mu2, det_A, and det_B as `singularity_margins` on each row, to within 1e-12. |

## Definition of done

- `python -m pytest tests/test_kinematics.py -v` exits 0 with all tests passing.
- No function in `kinematics.py` raises `NotImplementedError`.
- `kinematics.py` imports nothing from PySide6 or Qt.
- The branch signs follow spec.md sections 4.1 and 5.2 exactly. The absolute orientation gate fails any implementation that flips the FK convention, and the antipodal tests fail any implementation that leaves -π unmapped.

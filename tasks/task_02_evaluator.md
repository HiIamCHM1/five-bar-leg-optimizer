# Task 02: Path evaluator

Implement `src/five_bar/evaluator.py`. This phase turns a candidate design into a feasibility verdict with an auditable reason list.

## Scope

| File | Action |
|------|--------|
| `src/five_bar/evaluator.py` | Replace every `raise NotImplementedError` with a working implementation. |
| `tests/test_evaluator.py` | New. One test per gate below. |

Task 01 must be complete and its tests green before this phase starts. Do not touch the optimizer or the GUI.

Every number in this file was computed from the reference implementation, after the mandatory resampling. Fixtures are given as exact expressions so the tests reproduce them without transcription errors.

## What to implement

### Resampling

`resample_path(path, spacing_mm)` returns the samples and the total arc length.

1. Drop consecutive input vertices closer than 1e-9 mm.
2. Compute the total arc length L. For a closed path, L includes the segment from the last point back to the first.
3. If L < 1e-9 mm, the path is degenerate. Return zero samples and L = 0. The evaluator turns this into an infeasible verdict with reason `degenerate` and `violations['degenerate'] = 1.0`. Raise nothing.
4. Open path: place samples at arc positions 0, h, 2h, ... up to `floor(L/h)*h`, then append the exact endpoint when that final grid position is less than L - 1e-9. The endpoint is always present.
5. Closed path: place samples at arc positions 0, h, 2h, ... strictly below L. The first point is never duplicated at the end.

The verification pass uses `sample_spacing_mm / verify_density_factor`, so 5x means 5 times denser sampling, not 5 times as many points.

### Tracking

`evaluate_design(params, path, config)` runs this sequence:

1. Resample the path at `config.sample_spacing_mm`.
2. At every sample, solve the IK for the requested mode. A fixed mode determines the candidate uniquely, because the two IK roots of a chain lie on opposite sides of the line from the chain's base pivot to the foot, so each sigma value selects exactly one root.
3. Mark a sample valid when the requested mode exists there and the FK reconstruction produced a root.
4. For every valid sample compute `mu1`, `mu2`, `det_A`, `det_B`.
5. Compute the FK branch label from the tracked geometry, `sigma_FK* = sign(((F - E) x (P_target - E))_z)` with +1 at exact collinearity, then select the FK root carrying that label and compare it against the target.
6. Check joint limits on the wrapped angles in (-π, π].
7. Assemble the eight violation terms and the penalty.

### Rejection reasons

`PathEvalReport.rejection_reasons` holds sorted, unique codes drawn from a closed vocabulary: `bounds`, `continuity`, `degenerate`, `limits`, `margin`, `mode`, `reach`, `residual`. A code appears when its violation term is positive.

The `reach` term covers samples where a chain's circles are disjoint. The `mode` term covers samples where the chain is reachable but the requested sign does not exist there, which happens at a tangent chain asking for -1. The `margin` term covers both a valid sample below a threshold and a degenerate sample, whose margins are treated as 0.

### Violation terms

Per spec.md section 7.1. All eight are recorded in `PathEvalReport.violations`, each non-negative, keyed by the same vocabulary.

## Gates

Run: `python -m pytest tests/test_evaluator.py -v`

### Resampling

| Test | Assertion |
|------|-----------|
| `test_resample_produces_uniform_arc_length` | A straight 200 mm path resampled at 10 mm returns 21 samples, every consecutive spacing equal to 10 mm to within 1e-9, with the first sample at x = 0 and the last at x = 200. |
| `test_resample_appends_the_open_endpoint` | A straight 205 mm path resampled at 10 mm returns 22 samples, and the last sample sits at x = 205 within 1e-9. Without the endpoint rule the 205 mm end would never be sampled. |
| `test_resample_respects_closed_path` | A closed 40 mm square resampled at 5 mm returns 32 samples, the first point is not repeated at the end, the total arc length is 160 mm to within 1e-9, and the 31 consecutive spacings plus the wrap-around segment sum to 160 mm to within 1e-9. |
| `test_resample_drops_duplicate_vertices` | A path with three identical consecutive vertices followed by a distinct one gives a total arc length of 20 mm and 3 samples at 10 mm spacing. |
| `test_resample_reports_zero_length_for_degenerate_path` | Two identical points give zero samples and a total length of 0.0. |
| `test_resample_returns_at_least_two_points` | Every non-degenerate path returns at least 2 samples of shape (N, 2). |

### Feasibility verdicts

| Test | Assertion |
|------|-----------|
| `test_evaluate_design_accepts_a_known_feasible_design` | For `MechanismParams(d=120, a=90, b=60)` and a straight vertical path from (60, -100) to (60, -130) in mode (-1, +1), assert `report.feasible` is True, `report.objective == 300.0` to within 1e-12, and `report.penalty == 0.0`. The report holds 7 samples, all valid, with `obs_mu1_min` = 0.579721327 and `obs_mu2_min` = 0.328796217. |
| `test_evaluate_design_rejects_unreachable_path` | A path from (300, -100) to (300, -130) yields `feasible` False, `rejection_reasons` containing `reach`, and `valid` all False. `obs_mu1_min` is NaN because no sample is valid. |
| `test_evaluate_design_rejects_wrong_mode` | At the tangent foot position `T = A + (a + b) * [cos(-60 deg), sin(-60 deg)]`, only the modes (+1, -1) and (+1, +1) exist. In mode (-1, +1) the design is infeasible with reason `mode`. |
| `test_evaluate_design_rejects_joint_limit_violation` | With `joint_limits_rad = (-0.2, 0.2)` and the vertical path above, the tracked q1 runs from -89.465318 to -79.284807 degrees, so the design is infeasible with reason `limits` and a limits violation of 19.191148575 to within 1e-6. With `joint_limits_rad = (-3.2, 3.2)` the same design is feasible. |
| `test_evaluate_design_rejects_out_of_bounds_design` | A design with `a` above `a_bounds[1]` yields `feasible` False and `rejection_reasons` containing `bounds`. |
| `test_evaluate_design_rejects_singular_design` | A path running from (60, -100) through the midpoint of that segment to the tangent point `T = A + (a + b) * [cos(-60 deg), sin(-60 deg)]`, in mode (+1, +1), resamples to 8 samples whose mu1 values end at 0.0, with the last sample exactly on the tangent. Assert `feasible` False and `rejection_reasons` containing `margin`. |
| `test_evaluate_design_reports_degenerate_path` | A path of two identical points yields `feasible` False, `rejection_reasons` exactly `("degenerate",)`, `violations["degenerate"] == 1.0`, and no exception. |
| `test_degenerate_circles_give_margin_not_unreachable` | With `a == b = 60` and the foot at (0, 0), the left chain's circles coincide. The sample is invalid and the verdict contains `margin`, not `reach`. |
| `test_rejection_reasons_are_sorted_and_unique` | For every rejection case, `list(rejection_reasons) == sorted(set(rejection_reasons))`. |
| `test_rejection_reasons_use_the_closed_vocabulary` | Every code in `rejection_reasons` appears in `EvalConfig.violation_weights`. |

### Per-sample validity and missing values

| Test | Assertion |
|------|-----------|
| `test_report_records_a_validity_mask` | `report.valid` has shape (N,) and dtype bool. For the vertical path above all 7 entries are True. |
| `test_report_records_sigma_fk_per_sample` | `report.sigma_fk` has shape (N,) with dtype int8. For the vertical path every entry is -1, the branch label of the tracked foot. |
| `test_invalid_samples_carry_nan` | For the unreachable path above, every entry of `mu1`, `mu2`, `det_A`, `det_B`, `q`, `q_wrapped`, and `p` is NaN, and `sigma_fk` is 0. |
| `test_observed_minima_ignore_invalid_samples` | `report.obs_mu1_min` equals `min(report.mu1[report.valid])` to within 1e-15, and equals NaN when no sample is valid. |
| `test_report_records_residuals` | For a feasible design, `report.max_fk_residual` is below `config.fk_residual_tol_mm` and `report.max_loop_residual` is below `config.loop_residual_tol_mm`. |
| `test_fk_reconstruction_matches_tracked_branch` | At every valid sample, the FK root selected by the branch sign matches the tracked foot to within 1e-9 mm, and the opposite branch sign gives a different root. |
| `test_residual_passes_at_the_tolerance` | A residual exactly equal to the tolerance produces no residual violation. A residual above it produces a positive one. |

### Continuity

| Test | Assertion |
|------|-----------|
| `test_max_step_is_the_largest_adjacent_wrapped_step` | `report.max_step_deg` equals the largest wrapped step between consecutive valid samples, in degrees, to within 1e-9. For the vertical path above it is 3.157536225. |
| `test_max_step_is_not_the_endpoint_span` | For the straight path from (-10, -70) to (130, -50) at 5 mm spacing, the report holds 30 samples and `max_step_deg` is 6.6922 to within 1e-4. The total endpoint motion is far larger and must not appear here. |
| `test_closed_path_checks_boundary_step` | For the closed ellipse centred at (60, -115) with radii (25, 15) sampled at 5 mm, the report holds 26 samples, `boundary_step_deg` is 1.295402299 to within 1e-6, and the closing step components are -1.295402299 and +1.012824584 degrees. |
| `test_open_path_leaves_boundary_step_none` | For an open path, `report.boundary_step_deg` is None. |
| `test_continuity_violation_is_rejected` | The straight path from (-10, -70) to (130, -50) at 60 mm spacing holds 4 samples and a maximum step of 47.657320008 degrees, above the 45 degree default. Assert `feasible` False, `rejection_reasons` containing `continuity`, and a continuity violation of 0.046378983415 to within 1e-9. |
| `test_continuity_violation_scales_with_the_excess` | The same path at 80 mm spacing gives a maximum step of 60.773685065 degrees and a continuity violation of 0.369453157796 to within 1e-9, larger than at 60 mm. |
| `test_tracking_is_continuous_not_recomputed_per_sample` | Across the vertical path, no tracked sample changes the working mode: `report.mode_mismatch_samples == 0`. |

### Joint limits scope

| Test | Assertion |
|------|-----------|
| `test_joint_limits_apply_only_to_actuated_angles` | A design whose passive distal joint angles leave any range still passes when q1 and q2 stay inside the limits. Assert `feasible` True. |
| `test_joint_limits_none_disables_the_check` | With `joint_limits_rad=None`, a design that violates a limit under a different config is feasible, and `violations["limits"]` is 0.0. |
| `test_joint_limits_use_wrapped_angles` | The limits check reads the wrapped angles in (-π, π]. A limit of (-3.2, 3.2) admits the vertical path, whose q1 reaches -89.47 degrees. |

### Penalty

| Test | Assertion |
|------|-----------|
| `test_penalty_exceeds_l_max` | `penalty_from_violations` with any nonzero violation exceeds `config.l_max` by at least 1000.0. With the default bounds `l_max` is 640.0. |
| `test_penalty_dominates_every_feasible_length` | For 50 random feasible designs, the objective of an infeasible candidate exceeds the largest feasible `2a + 2b` strictly. |
| `test_penalty_has_no_flat_cliff` | Two infeasible candidates whose violation terms differ by 1e-3 have penalties differing by more than 1e-6 and by less than 100.0. The penalty responds to the violation size. |
| `test_penalty_terms_are_recorded_separately` | For an infeasible candidate, `sum(w_k * v_k)` over `report.violations` equals `report.penalty - (config.l_max + 1000.0) - 0.01 * report.length` to within 1e-9. A feasible candidate has `penalty` 0, so the identity does not apply to it. |
| `test_penalty_of_an_out_of_bounds_design` | For `d=120, a=500, b=500` against the vertical path, the bounds excess is (500 - 200) + (500 - 120) = 680, so the penalty is (640 + 1000) + 1000 * 680 + 0.01 * 2000 = 681660.0 to within 1e-6. |
| `test_penalty_rejects_unknown_violation_key` | `penalty_from_violations` with the key `bogus` raises `ValueError`. |
| `test_penalty_rejects_negative_violation` | `penalty_from_violations` with a negative value raises `ValueError`. |
| `test_penalty_rejects_non_finite_violation` | `penalty_from_violations` with `inf` or `nan` raises `ValueError`. |
| `test_infeasible_objective_equals_penalty` | For an infeasible candidate, `report.objective == report.penalty` to within 1e-12 and `report.objective > report.length`. |
| `test_every_infeasible_verdict_has_a_violation` | For every rejection case, at least one entry of `report.violations` is positive and at least one matches a listed reason. |

### Verification pass

| Test | Assertion |
|------|-----------|
| `test_verify_design_uses_denser_sampling` | `verify_design` on the same path yields a sample count at least 4 times the optimizer-time count with the default 5x factor. |
| `test_verify_design_can_fail_where_optimization_passed` | Take the path through `T = A + (a + b) * [cos(-60 deg), sin(-60 deg)]` with the two neighbours `T - 2*[cos(-60 deg), sin(-60 deg)]` and `T - 2*[cos(-60 deg), sin(-60 deg)] + 2*[-sin(-60 deg), cos(-60 deg)]`, in mode (+1, +1). At 5 mm spacing the path yields 2 samples and is feasible with `obs_mu1_min` = 0.326534785. At 1 mm spacing it yields 6 samples and fails with reason `margin` and `obs_mu1_min` = 0.0, because one sample lands exactly on the tangent. |
| `test_verify_design_passes_when_the_dense_pass_also_passes` | For the vertical path, the dense verification is feasible and its `obs_mu1_min` is no better than the optimization-time value. |

## Definition of done

- `python -m pytest tests/test_evaluator.py -v` exits 0 with all tests passing.
- `python -m pytest tests/ -v` exits 0, so task 01 stays green.
- No function in `evaluator.py` raises `NotImplementedError`.
- `evaluator.py` imports nothing from PySide6 or Qt.
- Every infeasible verdict names at least one reason code and a nonzero violation term.
- No invalid sample contributes a margin, residual, or step to the reported observations.

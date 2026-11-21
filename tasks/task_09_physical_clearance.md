# Task 09: Physical clearance

Implement `src/five_bar/clearance.py`. This phase adds sampled 2.5D body clearance, folding-angle checks, and witnesses for the extended leg.

## Scope

| File | Action |
|------|--------|
| `src/five_bar/clearance.py` | Replace `NotImplementedError` with the public clearance evaluator and private geometry helpers. |
| `tests/test_clearance.py` | New. Use the exact fixtures and gates below. |

Tasks 07 and 08 and all pre-existing tests must be green. Do not change `leg_types.py`, `gait.py`, `actuators.py`, `extended.py`, or the GUI. The clearance module remains Qt-free. It implements `leg_suite_spec.md` section 8 without exposing a general part registry.

## Implementation phases

### Phase 1: Reconstruct and validate poses

Resolve `config or ClearanceConfig()`, then reconstruct every sample with `extended_ik(params, cycle.p_mm, config.working_mode)`. Check `b_eff` before inversion. Apply the finite-value, requested-branch, loop-residual, toe-residual, and determinant gates from sections 6.1 and 6.4. A mounted cycle also requires `params.d == cycle.mount.distance` within 1e-9 mm.

Any invalid sample makes the whole report `status="kinematically_infeasible"` and `passed=False`. Use code `degenerate_toe` when `b_eff` is zero within the geometric tolerance. Do not skip bad samples, invert a singular matrix, or emit a finite body minimum. Return NaN body observations, `closest_pair=None`, no worst-sample metadata, and no witnesses. Keep a finding that identifies the failed sample when one exists. Every `ClearanceReport` carries `params`, `cycle`, `working_mode`, and `left_branch_convention="extended_target_T"`.

### Phase 2: Add primitives and deterministic witnesses

Implement private point-segment, segment-segment, and signed point-box distances. Combine them into the capsule-capsule, circle-circle, capsule-circle, circle-box, and capsule-box metrics in section 8.6. Preserve negative values and the segment parameters of the closest solution.

For every primitive pair, let `c_a,c_b` be the realizing core points on capsule centerlines, circle centers, or the closest box boundary. Set `n=(c_b-c_a)/||c_b-c_a||` when they differ, with the sole fallback `n=(1,0)` when they coincide. Return `w_a=c_a+radius_a*n` and `w_b=c_b-radius_b*n`, with zero box radius. These are the closest boundary points facing toward each other for capsule-capsule, capsule-circle, capsule-box, circle-circle, and circle-box pairs. Order equal primitive solutions by `(s,t)`. Order unordered part names lexically inside each pair. Order global minima by `(clearance,sample_index,closest_pair)`. Witness arrays follow the stored pair order and remain in chassis coordinates.

### Phase 3: Build the canonical registry and pair policies

Create `prox_L`, `dist_L`, `prox_R`, `dist_R`, optional `toe`, optional `foot_pad`, `chassis_bracket`, `motor_A`, `motor_B`, and optional bolt and spacer circles at `A,B,E,F,P`. The link segments are `A-E`, `E-P`, `B-F`, `F-P`, and `P-T`. The foot pad is centered at `T`, including when a toe exists.

Derive pairs from this one registry. Apply only the body and hardware exclusions in sections 8.3 and 8.4. Omit excluded pairs from `pair_summaries`. Do not propagate a pin exclusion to unrelated hardware. Keep hinge summaries for `A,B,E,F,P`, plus `P_toe_R` when a toe exists. Compute included angles with `atan2(abs(cross),dot)` and keep them separate from body clearance.

### Phase 4: Apply Z activation and aggregate reports

Evaluate a pair when `ZSpan.gap_to(other) <= config.axial_clearance_mm`. Exact equality activates it. A skipped pair has `checked=False`, `passed=None`, NaN clearance, no sample or witnesses, its axial gap, and a skip reason. A checked pair stores its worst sample, gap, clearance, and witnesses.

Use `clearance >= min_clearance_mm - geometry_tolerance_mm` for the body threshold and `angle >= min_hinge_angle_rad` for hinges. Equality passes. A negative metric at zero axial gap is a body collision. At positive axial gap it is an axial-margin or projection failure. Do not describe either negative metric as a general minimum translation distance.

Take the report minimum over checked body pairs only. Hinge failures change `passed` but not that minimum. If no body pair is Z-active, use `min_clearance_mm=math.inf`, `closest_pair=None`, no witnesses or worst-sample metadata, retain hinge results, and add a `no_active_pairs` finding. `passed=True` exactly when all hinge checks pass in this empty-minimum case. Sort pair summaries lexically and hinge summaries in the order stated above.

## Exact test fixtures

Build cycles directly rather than calling the optimizer. For `repeated_cycle(point)`, use `GaitConfig(ride_height_mm=120, stance_travel_mm=20, swing_clearance_mm=10, cycle_period_s=2, duty_factor=0.6, stride_center_x_mm=50, n_samples=20)`. Set `p_mm` and the closed `TaskPath.points` to 20 copies of `point`, `t_s=np.arange(20)*0.1`, velocities and accelerations to zero, and `is_stance=np.arange(20)<12`. Use four `early_stance`, four `mid_stance`, four `late_stance`, then eight `swing` labels. The resolved stride center is 50 mm and there is no mount.

Use these shared objects:

```python
BASE_PARAMS = ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
BASE_P = np.array([50.0, -90.0 - 10.0*np.sqrt(11.0)])
BASE_CYCLE = repeated_cycle(BASE_P)
SPAN = ZSpan(0.0, 4.0)
LINKS = LinkGeometry(
    prox_l=CapsuleSpec(5.0, SPAN), dist_l=CapsuleSpec(3.0, SPAN),
    prox_r=CapsuleSpec(5.0, SPAN), dist_r=CapsuleSpec(3.0, SPAN),
    toe=CapsuleSpec(3.0, SPAN),
)
BASE_GEOMETRY = PhysicalLegGeometry(links=LINKS)
BASE_CONFIG = ClearanceConfig(
    mode=MODE_O, min_clearance_mm=0.0, axial_clearance_mm=0.0,
    min_hinge_angle_rad=0.0,
)
```

Use `pytest.approx` with absolute tolerance 1e-9 for coordinates and clearances, and 1e-12 for angles. `BASE_CYCLE` reconstructs `q=(-pi/2,-pi/2)` in mode O.

## Gates

Run `python -m pytest tests/test_clearance.py -v`.

### Primitive and report mechanics

| Test | Assertion |
|------|-----------|
| `test_parallel_segment_tie_uses_segment_parameters` | Segments `(0,0)-(10,0)` and `(4,3)-(6,3)` have distance 3 and select `(s,t)=(0.4,0.0)`, with centerline witnesses `(4,0)` and `(4,3)`. |
| `test_crossing_segments_have_zero_distance` | `(0,0)-(10,0)` and `(5,-5)-(5,5)` return zero, not a negative clearance. |
| `test_circle_box_signed_metric_covers_outside_and_inside` | Box center `(0,0)`, size `(4,4)`, and radius-1 circles at `(4,0)` and `(0,0)` return clearances 1 and -3 respectively. |
| `test_no_qt_imports` | Import `five_bar.clearance` in a fresh subprocess and assert no loaded module starts with `PySide6` or `Qt`. |

### Base pose, exclusions, and hinges

| Test | Assertion |
|------|-----------|
| `test_zero_toe_cross_link_minima` | `("prox_L","prox_R")` is 90 mm. At the base pose `|P-E|=|P-F|=60 mm`, so after subtracting radii `5+3=8 mm`, `("dist_R","prox_L")` and `("dist_L","prox_R")` are each 52 mm. The report minimum is 52, its closest pair is `("dist_L","prox_R")` by the lexical tie-break, and its worst sample, time, and phase are `0`, `0.0`, and `"early_stance"`. |
| `test_pinned_pairs_are_excluded_but_hinges_remain` | Pair summaries omit `("dist_L","prox_L")`, `("dist_L","dist_R")`, and `("dist_R","prox_R")`. Hinge names are exactly `A,B,E,F,P`. |
| `test_permanent_hardware_assemblies_are_excluded` | `chassis_bracket` excludes its pairs with `prox_L`, `prox_R`, both motor cans, and A/B bolts and spacers. `motor_A` excludes `spacer_A`, `bolt_A`, and `prox_L`; `motor_B` excludes `spacer_B`, `bolt_B`, and `prox_R`. At every joint J, `spacer_J` and `bolt_J` exclude each other and every link pinned at J, while nonincident pairs such as `bolt_A-dist_L` remain checked. |
| `test_base_hinge_angles_match_closed_forms` | A and B are `pi/2`, E and F are `acos(-sqrt(11)/6)`, and P is `acos(-7/18)`. |
| `test_report_carries_design_cycle_and_branch_convention` | `report.params is BASE_PARAMS`, `report.cycle is BASE_CYCLE`, `report.working_mode == MODE_O`, and `report.left_branch_convention == "extended_target_T"`. |
| `test_hinge_failure_does_not_change_body_minimum` | Set `min_hinge_angle_rad=deg2rad(100)`. A and B fail, E, F, and P pass, `report.passed` is false, and `report.min_clearance_mm` remains 52. |

### Motors, bolts, and Z activation

Add motors with `MotorCanGeometry(CircleSpec(10,SPAN), CircleSpec(10,SPAN))` unless a test changes one radius or span. Add bolts with `JointCircleGeometry(CircleSpec(100,SPAN), CircleSpec(1,SPAN), CircleSpec(1,SPAN), CircleSpec(1,SPAN), CircleSpec(1,SPAN))`.

| Test | Assertion |
|------|-----------|
| `test_motor_clearance_and_left_tie_witnesses` | `("dist_L","motor_A")` and `("dist_R","motor_B")` each measure 77 mm. The global minimum remains 52 mm on `("dist_L","prox_R")`. For `("dist_L","motor_A")`, the motor_A witness is `(0.0,-10.0)` and the outward-facing dist_L witness is `(0.0,-87.0)`, whose separation is exactly 77 mm. |
| `test_large_motor_reports_collision` | Change motor_A to radius 100. Its dist_L pair and the report minimum are -13 mm, `passed` is false, and its finding is a body collision. |
| `test_axial_gap_strictly_greater_skips_motor_pair` | With radius-100 motor_A on `ZSpan(20,24)` and `axial_clearance_mm=5`, its dist_L pair has gap 16, `checked=False`, `passed=None`, NaN clearance, no witnesses, and a skip reason. |
| `test_axial_gap_at_margin_activates_motor_pair` | Use radius-100 motor_A on `ZSpan(24,28)` and `axial_clearance_mm=20`. Its dist_L pair is checked and measures -13. Its finding is an axial-margin failure, not a body-collision claim. |
| `test_nonincident_bolt_strikes_but_own_pin_is_excluded` | The bolt_A/dist_L pair is checked and measures -13 mm. The bolt_A witness is `(0.0,-100.0)` and the outward-facing dist_L witness is `(0.0,-87.0)`. `("bolt_A","prox_L")` is absent, so own-shaft contact creates no finding. |

### Toe, empty measurements, and failure honesty

Use `TOE_PARAMS = ExtendedLinkParams(d=100,a_l=90,b_l=60,a_r=80,b_r=50,toe_length_mm=30,toe_angle_deg=20)` and `TOE_T = np.array([87.58843039402134,-104.53135561263814])`. The reconstructed P must equal `(57.659473245049305,-106.59473245049296)`.

| Test | Assertion |
|------|-----------|
| `test_asymmetric_toe_clearances_and_witnesses` | Closest is `("prox_R","toe")` at `19.49244383967649` mm. Its prox_R witness is `(97.74273075206459,-84.46147235140207)` and toe witness is `(88.94279194278259,-101.8544722017969)`. Next are dist_L/prox_R at 42, prox_L/dist_R and prox_L/toe at 52, and prox_L/prox_R at 90. `P_toe_R` is present. |
| `test_foot_pad_is_centered_at_toe_tip_not_p` | Add a radius-1 foot pad on SPAN. The foot_pad/prox_R pair measures `21.49244383967649` mm, and the foot_pad witness is `(88.03988424360842,-103.63906114235773)`. A pad centered at P cannot satisfy these values. |
| `test_no_active_body_pairs_are_infinite_and_pass` | Put left links on `ZSpan(0,4)`, right links on `ZSpan(20,24)`, and set axial clearance 5. All three nonexcluded pairs skip. `min_clearance_mm == math.inf`, closest pair, witnesses, and worst metadata are `None`, hinge results remain, `no_active_pairs` is reported, and `passed=True` because all hinge checks pass. |
| `test_zero_b_eff_is_kinematic_failure` | Set `b_l=toe_length_mm=60` and `toe_angle_deg=180`. The call does not raise or divide by zero. Status is `kinematically_infeasible`, verdict behavior is failed, code is `degenerate_toe`, and body observations are NaN or `None`. |
| `test_one_invalid_sample_invalidates_whole_cycle` | Replace only sample 7 of BASE_P with `(500,-90)`. The report is kinematically infeasible and has NaN body observations rather than the 52 mm minimum from the other 19 samples. |

## Definition of done

- `python -m pytest tests/test_clearance.py -v` exits 0.
- `python -m pytest tests/ -v` exits 0, so all older tasks stay green.
- `clearance.py` has no `NotImplementedError` and no Qt import.
- Exclusions, Z equality, tie order, NaN kinematic failures, the `math.inf` empty-pair identity, and outward-facing witness coordinates match the exact gates above.

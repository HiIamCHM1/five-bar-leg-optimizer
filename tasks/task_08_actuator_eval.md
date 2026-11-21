# Task 08: Actuator evaluation

Implement `src/five_bar/actuators.py`. This phase reconstructs extended poses on the exact Task 07 samples, evaluates output-side speed and torque limits, and reports known failures separately from incomplete datasheets.

## Scope

| File | Action |
|------|--------|
| `src/five_bar/actuators.py` | Replace `NotImplementedError` with pose, differential-kinematics, and actuator evaluation. Private helpers are allowed; the public signature stays unchanged. |
| `tests/test_actuators.py` | New. One test per gate below. |

Task 07 must be complete and `tests/test_gait.py` must be green before this phase starts. Do not edit `gait.py`, `leg_types.py`, `extended.py`, existing tests, later suite modules, or the GUI. All pre-existing tests must remain green.

## Common synthetic cycle fixture

For unit tests, construct a `WalkingCycle` directly with N=20 repeated exact poses. Use `t_s=0.1*arange(20)`, the Task 07 base `GaitConfig`, a closed `TaskPath` containing the same 20 positions, zero acceleration, and a resolved stride center of `60.0`. Repeat the specified target and velocity at every index. Use either 20 `mid_stance` samples with `is_stance=True`, or 20 `swing` samples with `is_stance=False`. These synthetic masks are intentional: they make RMS and static limits exact without asking the gait generator to produce a different cycle.

Unless stated otherwise, the load is `AssumedLoadCase("upright", stance_grf_n=(0,100), swing_grf_n=(0,0), is_static=True)`. The default mode is O=`(-1,+1)`. Tests must compare against the literal values and exact expressions below, not against a second implementation of the solver.

## Implementation phases

### Phase 1: Pose reconstruction and validity

1. Resolve `config=None` to `ActuatorEvalConfig()` and use its `working_mode`. Solve `extended_ik(params, cycle.p_mm, mode)` on the full target array. The left sign follows the implemented extended-target convention using `(T-A)x(E-A)`, not the original P-based convention.
2. Before inversion, reject a mathematically degenerate toe. Use a private `1e-9 mm` geometry tolerance for `b_eff`; do not reuse the dimensionless singularity tolerance as a length tolerance. The code is `degenerate_toe`.
3. A valid sample has finite `q,E,F,P,T`, the requested branch, and all loop and target residuals required by spec section 6.1 within `config.loop_residual_tolerance_mm`. A mounted cycle also requires `abs(params.d-mount.distance) <= 1e-9 mm`.
4. Build every `CycleKinematics` array at shape `(N,2)`, `(N,2,2)`, or `(N,)` as declared in `leg_types.py`. Never skip a bad sample. One unreachable, ambiguous, residual-exceeding, mount-mismatched, degenerate, or singular sample makes the whole report `status="kinematically_infeasible"` and `verdict="fail"`.
5. Form `A_T,B_T` from spec section 6.3, including `kappa` and the lower-left term of `B_T`. At zero toe they must reduce to `A_P,B_P`. Compute `mu_A=abs(det(A_T))` and `mu_B=abs(det(B_T@diag(1/a_l,1/a_r)))`; either value at or below `singularity_tolerance` invalidates that sample. Do not use a pseudo-inverse.

### Phase 2: Exact differential arrays and torque

1. At valid samples use direct solves for `q_dot=B_T^-1 A_T T_dot` in rad/s and `J_m=1e-3 A_T^-1 B_T` in m/rad. The `1e-3` factor is mandatory.
2. Select `stance_grf_n` or `swing_grf_n` independently at every sample. Compute signed holding torque as `tau=-J_m.T@F_GRF` in N*m. Speed is `abs(q_dot)` and required torque is `abs(tau)` per joint.
3. Retain signed torque arrays and exact poses in the report. Store per-load available torque in `available_torque_nm`. RPM is derived only by `q_dot*60/(2*pi)`. Swing and stance link-inertia torques are excluded, and loads remain assumed static or quasi-static foot loads. Apply `abs(tau) <= tau_avail(abs(q_dot))` in both motoring and braking quadrants as a conservative two-quadrant rule; regenerative braking is not modeled. Every `ActuatorEvalReport` also carries `working_mode` and `left_branch_convention="extended_target_T"`.

### Phase 3: Instantaneous, continuous, and incomplete checks

1. When all droop fields are known, evaluate `droop=stall*max(0,1-omega/no_load)` and `available=min(peak,droop)` at the same sample as the required torque. Fail only on `required > available + torque_tolerance_nm` or `omega > max_operating_speed + speed_tolerance_rad_s`.
2. With an incomplete envelope, evaluate only the necessary upper bound supported by the fields: stall, peak, `min(stall,peak)`, droop, or `min(peak,droop)`. No stall or peak gives no instantaneous torque verdict. Passing a necessary bound does not prove sufficiency.
3. For each load case and joint compute `tau_rms=sqrt(mean(tau^2))` over all N samples, including zero-torque swing rows and without applying duty factor again. For a static load also compute the maximum stance `abs(tau)`. Check both against continuous torque independently. Set `continuous_utilization = max(tau_rms,tau_static)/continuous_torque_nm` for static cases and `tau_rms/continuous_torque_nm` otherwise.
4. Apply the verdict order in spec section 7.4: kinematic failure, then any known limit failure, then `not_verified` for missing required fields on either joint, then `pass`. Reject an empty load-case sequence with `ValueError`.
5. Emit structured findings with code, load, joint, sample context, `observed` and `limit` values, units, and message. Every numeric finding uses `observed > limit` violation polarity. Use codes `speed_limit`, `torque_at_speed`, `rms_continuous`, `static_continuous`, and `spec_incomplete`. Structured phases retain `mid_stance`; human messages use `mid-stance`. Use a both-joint incomplete finding only when both sides miss the same fields.

## Exact symmetric zero-toe fixture

Use `ExtendedLinkParams.from_symmetric(d=100,a=90,b=60)`, mode O, and repeated target/velocity:

```text
q=(-pi/2,-pi/2), E=(0,-90), F=(100,-90)
P=(50,-90-10*sqrt(11)), pdot=(60,30), F_GRF=(0,100)
A=[[5/6,-sqrt(11)/6],[-5/6,-sqrt(11)/6]]
B=diag(75,-75)
qdot=((10-sqrt(11))/15,(10+sqrt(11))/15)
    =(0.44555834730964006,0.8877749860236933)
J_m=[[0.045,0.045],[-0.06784005252999681,0.06784005252999681]]
tau=(22.5/sqrt(11),-22.5/sqrt(11))
   =(6.78400525299968,-6.78400525299968)
```

The baseline full spec is `stall=20`, `peak=15`, `continuous=100`, `no_load=1`, and `max_operating=0.9`, with units from `ActuatorSpec`. Since peak does not clip either droop value, exact available torque expressions are:

| Joint | Speed | Available at that speed | Result |
|-------|-------|--------------------------|--------|
| Left | `(10-sqrt(11))/15` | `(4/3)*(5+sqrt(11))` | `6.78400525299968` is available; no left failure. |
| Right | `(10+sqrt(11))/15` | `(4/3)*(5-sqrt(11)) = 2.2445002795261335` approximately | Only the right joint has insufficient torque. |

Use the exact expressions in assertions, with decimal values only as readable approximations. The generous full spec is `stall=100`, `peak=100`, `continuous=100`, `no_load=100`, and `max_operating=100`.

## Exact asymmetric rigid-toe fixture

Use `ExtendedLinkParams(d=100,a_l=90,b_l=60,a_r=80,b_r=50,toe_length_mm=30,toe_angle_deg=20)`, `q=(-pi/2,-pi/2)`, and lower FK branch `-1`. Mode O reconstructs this pose. The repeated target is T and the repeated velocity is `Tdot=(40,-20)`:

```text
E=(0,-90), F=(100,-80)
P=(57.659473245049305,-106.59473245049296)
T=(87.58843039402134,-104.53135561263814)
b_eff=88.78566007430068, alpha_ext=0.11582480672702504
A_T=[[0.9865155062283997,-0.16366782203880118],
     [-0.8206862536709962,-0.3744293122272614]]
B_T=[[88.78639556055595,0],
     [2.351185328521595,-67.74484280792115]]
qdot=(0.4813122147836906,0.3907384979131898)
F_GRF=(10,80), tau=(11.288908843561643,-10.834585638721466)
J_m=[[0.0652360513381396,0.022012398810542563],
     [-0.14926586696178798,0.1326807706327005]]
```

## Pytest gates

Run: `python -m pytest tests/test_actuators.py -v`

Use `rtol=0`. Matrix and vector fixtures use `atol=1e-12` unless a gate states otherwise. Every repeated fixture must be checked at all 20 samples, not only index 0.

### Symmetric kinematics and verdicts

| Test | Assertion |
|------|-----------|
| `test_zero_toe_pose_and_matrices` | All samples are valid and reproduce `q,E,F,P,A,B` above. `a_matrix` equals A, `b_matrix` equals B, and the loop residuals are at most `1e-6 mm`. |
| `test_zero_toe_qdot_jacobian_and_torque` | Every `q_dot_rad_s`, `jacobian_m_rad`, and `torque_nm` row equals the stated `qdot`, `J_m`, and signed `tau`. This gate fails a missing `1e-3` conversion or a missing torque minus sign. |
| `test_full_spec_flags_only_right_torque_at_speed` | The baseline report is `completed` and `fail`. Every left and right `available_torque_nm` row equals its exact expression above. All `torque_at_speed` findings are for Right with `observed=6.78400525299968` and `limit=2.2445002795261335`; there are no Left, speed, RMS, or static findings. Right speed still passes because `0.8877749860236933 < 0.9`. |
| `test_speed_limit_080_flags_right_joint` | Baseline with `max_operating_speed_rad_s=0.8` adds a Right `speed_limit` finding with `observed=0.8877749860236933` and `limit=0.8`. Left has no speed finding. |
| `test_continuous_five_flags_rms_and_static` | Baseline with `continuous_torque_nm=5` gives both `rms_continuous` and `static_continuous` findings for each joint. On the all-stance cycle both RMS and static values are exactly `6.78400525299968`, each has `limit=5`, and `continuous_utilization=max(rms,static)/5`. |
| `test_stall_only_is_not_verified` | `ActuatorSpec(stall_torque_nm=20)` with every other field None gives `not_verified`, not `pass`, with a `spec_incomplete` finding and no known limit failure. |
| `test_stall_five_is_known_failure` | `ActuatorSpec(stall_torque_nm=5)` with every other field None gives `fail`, not `not_verified`. Both joints have `torque_at_speed` with `observed=6.78400525299968` and `limit=5`. |
| `test_generous_full_spec_passes` | The generous full spec gives `status="completed"`, `verdict="pass"`, all valid samples, and no failure or incomplete findings. Every report contains every string in `ACTUATOR_ASSUMPTIONS`, including the conservative two-quadrant rule. Its `working_mode` is O and `left_branch_convention` is `extended_target_T`. |
| `test_swing_speed_is_checked_with_zero_torque` | Use the all-swing repeated pose, a non-static load, and the baseline spec with max operating speed `0.8`. Every torque and RMS value is exactly zero, static torque is None, and Right still gets `speed_limit`. There is no `torque_at_speed` finding. |
| `test_rms_includes_swing_zeros_once` | Use ten stance rows followed by ten zero-torque swing rows with otherwise identical repeated poses and the generous spec. RMS is `6.78400525299968/sqrt(2)` for both joints, static torque remains `6.78400525299968`, and duty factor is not applied a second time. |

### Asymmetric toe kinematics

| Test | Assertion |
|------|-----------|
| `test_asymmetric_lower_branch_pose_fixture` | `extended_fk(...,branch=-1)` establishes the lower pose, and the evaluated mode-O cycle reproduces `q,E,F,P,T` above at all samples. `params.b_eff` and `alpha_ext` match their fixture values. |
| `test_toe_tip_matrices_include_off_diagonal_term` | Every `a_matrix` and `b_matrix` equals `A_T,B_T`. In particular `B_T[1,0]=2.351185328521595`, so substituting foot-hinge matrices cannot pass. |
| `test_toe_tip_qdot_jacobian_and_torque` | Every row equals the stated asymmetric `qdot`, `J_m`, and signed `tau` for `Tdot=(40,-20)` and `F_GRF=(10,80)`. Also assert `A_T@Tdot == B_T@qdot` within `1e-12`. |
| `test_toe_determinant_identities` | Reconstruct `A_P` from the fixture and assert `det(A_T)=(b_l/b_eff)*det(A_P)` and `det(B_T@diag(1/a_l,1/a_r))=sin(psi_l-q_l)*sin(phi_r-q_r)` within `1e-12`. Both normalized determinant magnitudes exceed `1e-9`. |
| `test_toe_jacobian_matches_finite_difference` | At the exact lower-branch q, central-difference each actuated angle with `h=1e-6` using `extended_fk`. Each toe derivative column in mm/rad equals `1000*J_m[:,j]` within `1e-5`. A central difference along the stated qdot also gives `Tdot=(40,-20)` within `1e-5`. |

### Failure, ownership, and headless gates

| Test | Assertion |
|------|-----------|
| `test_degenerate_toe_fails_before_inversion` | Use `b_l=60`, `toe_length_mm=60`, and `toe_angle_deg=180`, so mathematical `b_eff=0` and numerical `b_eff < 1e-12`. The report is `kinematically_infeasible` and `fail` with code `degenerate_toe`; all valid flags are false and qdot, Jacobian, torque, RMS, static, and speed observations are NaN, never zero. |
| `test_unreachable_sample_invalidates_whole_cycle` | Change only sample 7 of an otherwise valid symmetric cycle to `(1000,1000)`. The report fails as kinematically infeasible, identifies index 7 and `t=0.7`, and does not issue a pass from the other 19 samples. Invalid-sample differential and torque entries and all aggregate metrics are NaN. |
| `test_singular_sample_is_not_pseudo_inverted` | With the symmetric params, target `(150,0)`, zero velocity, and mode `(1,1)`, the left chain is tangent and `mu_B <= 1e-9`. Assert kinematic failure with a singular finding and NaN torque and speed observations rather than pseudo-inverse output. |
| `test_loop_residual_failure_is_not_skipped` | Monkeypatch the actuator module's `extended_ik` wrapper to perturb one returned P coordinate by `2e-6 mm` after the real solve. With tolerance `1e-6 mm`, that sample invalidates the whole report with a residual finding. |
| `test_mount_spacing_mismatch_is_kinematic_failure` | Evaluate `d=100` params against a cycle mounted at distance `120`. The report fails before differential inversion and identifies the mount spacing mismatch. |
| `test_empty_loads_and_invalid_specs_are_rejected` | An empty load tuple raises `ValueError`. Nonpositive or nonfinite specified actuator fields raise `ValueError`, and `max_operating_speed_rad_s > no_load_speed_rad_s` raises `ValueError` through the existing contracts. |
| `test_report_arrays_are_read_only` | All arrays in `CycleKinematics` and `ActuatorCaseReport`, including witnesses such as `static_torque_nm` when present, have `flags.writeable == False`. `report.q_dot_rpm` is also read-only. Assignment to one torque entry and one Jacobian entry raises `ValueError`; case reports, findings, and assumptions are tuples. |
| `test_findings_keep_structured_and_human_context` | A Right torque finding has `joint="Right"`, integer sample index, matching time, `phase_name="mid_stance"`, `observed` and `limit` values with `observed > limit`, and unit `N·m`; its message contains `Right joint`, `mid-stance`, and `insufficient torque`. |
| `test_actuator_import_is_headless` | In a fresh subprocess with display variables removed and PySide6 imports blocked, importing both `five_bar.gait` and `five_bar.actuators` succeeds and loads no Qt module. |

## Definition of done

- `python -m pytest tests/test_actuators.py -v` exits 0 with every gate passing.
- `python -m pytest tests/test_gait.py tests/test_actuators.py -v` exits 0, proving Task 07 remains intact.
- `python -m pytest tests/ -v` exits 0, preserving every pre-existing test.
- `src/five_bar/actuators.py` contains no `NotImplementedError`, no pseudo-inverse, and no Qt or GUI import.
- Every invalid sample prevents verification, every known limit failure gives `fail`, and missing specifications alone give `not_verified` rather than `pass`.
- Signed torque, same-sample torque-at-speed, full-cycle RMS, static holding torque, combined continuous utilization, and zero-torque swing speed all retain their distinct meanings and units. Numeric findings use `observed > limit`, and both motoring and braking use the conservative two-quadrant envelope.

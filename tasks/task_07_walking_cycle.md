# Task 07: Walking cycle

Implement `src/five_bar/gait.py`. This phase generates the exact time samples consumed by actuator and clearance evaluation. It does not solve linkage kinematics and does not resample an existing `TaskPath`.

## Scope

| File | Action |
|------|--------|
| `src/five_bar/gait.py` | Replace `NotImplementedError` with the walking-cycle generator and private analytical profile helpers. |
| `tests/test_gait.py` | New. One test per gate below. |

Task 06 and all pre-existing tests must be complete and green before this phase starts. Do not edit `leg_types.py`, `extended.py`, the evaluator, the optimizer, later suite modules, or the GUI. The only new public function is `generate_walking_cycle(gait_config, mount=None)`.

## Required reference fixture

Unless a gate says otherwise, use this configuration:

| Parameter | Value |
|-----------|-------|
| `ride_height_mm`, H | `100.0` |
| `stance_travel_mm`, S | `80.0` |
| `swing_clearance_mm`, h | `30.0` |
| `cycle_period_s`, T | `2.0` |
| `duty_factor`, beta | `0.5` |
| `n_samples`, N | `20` |
| `stride_center_x_mm`, xc | `60.0` |
| `swing_profile` | `"velocity_matched"` |

The derived values are `dt=0.1 s`, `Tst=1.0 s`, and `Tsw=1.0 s`. The stored times are `0.0, 0.1, ..., 1.9 s`. Samples `k=0..9` are stance and samples `k=10..19` are swing. The analytical period endpoint `t=2.0 s` is not stored.

## Implementation phases

### Phase 1: Configuration and time grid

1. Accept a `GaitConfig` and optional `MotorMount`. Keep configuration validation in `GaitConfig`; do not duplicate or weaken its rules.
2. Resolve `stride_center_x_mm=None` to `mount.distance/2` when a mount is present. Without a mount, raise `ValueError` because no base spacing is available. Preserve the resolved value in `WalkingCycle.stride_center_x_mm`.
3. Construct `t_k=k*T/N` for `k=0..N-1`. Use `cycle.dt_s`, `cycle.stance_duration_s`, and `cycle.swing_duration_s` consistently rather than maintaining a second time step.
4. Compute `n_stance = math.ceil(Fraction(str(beta)) * n_samples)` once with `fractions.Fraction`, then classify stance with `k < n_stance`. This is equivalent to `Fraction(k,n_samples) < Fraction(str(beta))` and avoids binary-float boundary errors. In particular, a sample exactly at `Tst` is swing and uses the swing right-hand derivatives.
5. Assign `early_stance`, `mid_stance`, and `late_stance` at stance fractions below `1/3`, from `1/3` up to `2/3`, and from `2/3` onward. Every swing sample has phase `swing`.

### Phase 2: Analytical stance and swing profiles

1. Generate stance as `x=xc+S/2-S*t/Tst`, `y=-H`, `x_dot=-S/Tst`, and zero vertical velocity and acceleration. Stance acceleration is zero in both coordinates.
2. Keep swing evaluation in a private vectorized helper named `_swing_state(gait_config, tau, stride_center_x_mm)`. It accepts a one-dimensional tau array and returns the position, velocity, and acceleration arrays. The generator must call this helper. It remains private so the public API does not grow, and it lets tests evaluate the analytical `tau=1` boundary without storing a duplicate period endpoint.
3. For the velocity-matched profile, use section 5.2 of `leg_suite_spec.md` exactly. With `r=Tsw/Tst`, evaluate `Q`, its two derivatives, and `f=(1+r)*Q-r*tau`. Horizontal velocity and acceleration use `S/Tsw` and `S/Tsw^2`.
4. For both profiles, use `y=-H+h*sin(pi*tau)^2`, `y_dot=h*pi/Tsw*sin(2*pi*tau)`, and `y_ddot=2*h*pi^2/Tsw^2*cos(2*pi*tau)`.
5. For the cycloid profile, use `f=tau-sin(2*pi*tau)/(2*pi)`, `f'=1-cos(2*pi*tau)`, and `f''=2*pi*sin(2*pi*tau)` with the same horizontal scaling.
6. Evaluate derivatives analytically. Do not use finite differences, interpolation, path resampling, or numerical integration.

### Phase 3: Closed path, frames, and array ownership

1. Construct `p_mm`, `v_mm_s`, and `a_mm_s2` with shape `(N,2)`. These arrays always remain in chassis coordinates and describe the active toe target T.
2. Construct `TaskPath(closed=True)` with exactly N points. Do not append the first point at the end. The closing segment is implicit from sample `N-1` to sample `0`.
3. Without a mount, set `task_path.points` equal to `p_mm`. With a mount, apply `local_to_world` only to `task_path.points`. Do not transform `p_mm`, `v_mm_s`, or `a_mm_s2`.
4. Preserve the mount in `WalkingCycle.mount`. Rely on `WalkingCycle` and `TaskPath` to copy arrays and mark them read-only; do not return writable aliases.
5. Ensure the time, mask, phase, path, and analytical arrays all describe the same N samples in the same order.

### Phase 4: Profile diagnostics and limits

1. Add a warning to a velocity-matched cycle when its horizontal flare leaves the stance interval `[xc-S/2,xc+S/2]`. Position and velocity are continuous at liftoff, touchdown, and the periodic wrap, but vertical acceleration need not be continuous. Describe the matched profile as C1, not C2.
2. Add a boundary velocity-step warning to every cycloid cycle. Its horizontal endpoint velocity is zero rather than `-S/Tst`, so do not describe it as C1 at liftoff or touchdown.
3. Keep warnings as text in `WalkingCycle.warnings`. Do not add resampled points or hidden report fields to represent the continuous extremum.

## Pytest gates

Run: `python -m pytest tests/test_gait.py -v`

Every numerical comparison uses `rtol=0` and the stated absolute tolerance. Expressions such as `pi` and `sqrt` must be evaluated in the test rather than replaced by rounded decimal constants.

### Time grid, phases, and closed path

| Test | Assertion |
|------|-----------|
| `test_cycle_uses_uniform_endpoint_false_grid` | The required fixture has `dt_s=0.1`, `stance_duration_s=1.0`, `swing_duration_s=1.0`, and `t_s` exactly equal to `0.1*arange(20)` within `1e-15`. All five time-series arrays and the phase array have 20 entries, and position-like arrays have shape `(20,2)`. |
| `test_stance_membership_uses_index_rule` | `is_stance` is true exactly for indices `0..9`. Index 10 at `t=1.0` is swing. This gate must not use a tolerance around the liftoff time. |
| `test_exact_fraction_split_fixes_055_at_200_samples` | With `n_samples=200` and `duty_factor=0.55`, `n_stance` is exactly 110. Index 109 is stance and index 110 is swing. The implementation must not evaluate `ceil(N*beta)` or `k < N*beta` in binary floating point, which can produce 111 stance samples. |
| `test_stance_phase_names_match_thirds` | Indices `0,1,2,3` are `early_stance`, indices `4,5,6` are `mid_stance`, indices `7,8,9` are `late_stance`, and indices `10..19` are `swing`. In particular, `t=0.0`, `t=0.5`, and `t=0.9` are early, mid, and late stance respectively. |
| `test_task_path_is_closed_without_duplicate_endpoint` | `task_path.closed` is true, `task_path.points.shape == (20,2)`, and `t=2.0` is absent. The unmounted path equals `p_mm`. No extra row repeats the first point at the end. |

### Velocity-matched analytical fixtures

Use the required fixture for all tests in this group except the separately identified sampled-flare test.

| Time and sample | Exact expected state |
|-------------------|----------------------|
| `t=0.0`, `k=0`, early stance | `p=(100,-100)`, `v=(-80,0)`, `a=(0,0)` |
| `t=0.5`, `k=5`, mid stance | `p=(60,-100)`, `v=(-80,0)`, `a=(0,0)` |
| `t=0.9`, `k=9`, late stance | `p=(28,-100)`, `v=(-80,0)`, `a=(0,0)` |
| `t=1.0`, `k=10`, swing `tau=0` | `p=(20,-100)`, `v=(-80,0)`, `a=(0,60*pi^2)` |
| `t=1.5`, `k=15`, swing `tau=0.5` | `p=(60,-70)`, `v=(220,0)`, `a=(0,-60*pi^2)` |

| Test | Assertion |
|------|-----------|
| `test_velocity_matched_stance_fixtures` | The three stance rows above match position, velocity, and acceleration within `1e-12`. The test also checks the three phase names. |
| `test_velocity_matched_swing_fixtures` | The two swing rows above match within `1e-12`. At `t=1.5`, accepting a finite-difference velocity instead of `(220,0)` fails this gate. |
| `test_liftoff_uses_swing_right_hand_acceleration` | At `t=1.0`, `a_y` is `60*pi^2`, not the stance value zero. Horizontal acceleration is zero and horizontal velocity remains `-80`. |
| `test_velocity_matched_touchdown_and_wrap` | `_swing_state` at `tau=1` gives `p=(100,-100)`, `v=(-80,0)`, and `a=(0,60*pi^2)` within `1e-12`. Comparing these touchdown values with the `t=0` stance row proves position and velocity continuity while exposing the vertical acceleration step. |
| `test_velocity_matched_continuous_forward_maximum` | For `tau_star=(1+sqrt(1-4/sqrt(60)))/2`, assert `tau_star=0.8477075712814137` within `1e-15`. Evaluating `_swing_state` there gives `x=107.74436026086286` within `1e-12`. The y coordinate follows the common vertical lift and is not clamped. |
| `test_velocity_matched_sampled_forward_maximum` | Keep the required N=20 fixture unchanged and also generate a second fixture with only `n_samples=40`. The N=40 swing grid has `tau=0,0.05,...,0.95`; its maximum stored x is `107.74210000000008` at `tau=0.85`, `t=1.85`, within `1e-12`. Separately assert that the original N=20 cycle has its maximum stored x at `tau=0.8`, `t=1.8`, equal to `106.73280000000007`. This distinction prevents an implementation from secretly resampling the required 20-sample cycle. |
| `test_velocity_matched_warns_about_horizontal_flare` | At least one warning contains `flare`, and the N=40 sampled maximum plus the continuous maximum both exceed the touchdown x value `100`. The warning must not claim continuous vertical acceleration. |

### Cycloid analytical fixtures

Use the required fixture with `swing_profile="cycloid"`. Evaluate the three boundary rows through `_swing_state`; the generator stores only `tau=0` and interior swing samples, never `tau=1`.

| Swing fraction | Exact expected state |
|----------------|----------------------|
| `tau=0` | `p=(20,-100)`, `v=(0,0)`, `a=(0,60*pi^2)` |
| `tau=0.5` | `p=(60,-70)`, `v=(160,0)`, `a=(0,-60*pi^2)` |
| `tau=1` | `p=(100,-100)`, `v=(0,0)`, `a=(0,60*pi^2)` |

| Test | Assertion |
|------|-----------|
| `test_cycloid_boundary_and_midpoint_fixtures` | All three rows above match position, velocity, and acceleration within `1e-12`. The generator row at `t=1.0` equals the `tau=0` row. |
| `test_cycloid_has_boundary_velocity_step` | The cycloid horizontal velocity is zero at both swing boundaries, while stance velocity is `-80`. At least one warning names the boundary velocity step, and no cycloid warning claims C1 boundary continuity. |
| `test_cycloid_horizontal_position_stays_in_stance_interval` | Every stored cycloid swing x coordinate lies in `[20,100]` within `1e-12`. The vertical midpoint is exactly `-70`, so this check does not accidentally suppress the lift. |

### Mount and frame fixtures

Use `MotorMount(motor_a=(65.0,210.0), motor_b=(185.0,210.0))`, whose distance is `120 mm` and whose rotation is zero.

| Test | Assertion |
|------|-----------|
| `test_horizontal_mount_transforms_only_task_path` | With the required mounted fixture, local `p_mm[0]` remains `(100,-100)` and `task_path.points[0]` is exactly `(165,110)` within `1e-12`. Local `v_mm_s[0]` remains `(-80,0)` and `a_mm_s2[0]` remains `(0,0)`. `cycle.mount` is the supplied mount. |
| `test_every_mounted_point_uses_local_to_world` | For all 20 samples, `task_path.points` equals `local_to_world(cycle.p_mm, mount)` within `1e-12`. The test checks the complete arrays, not only the first point. |
| `test_mount_resolves_default_stride_center` | With `stride_center_x_mm=None` and the horizontal mount, the resolved center is `60.0`, the first local point is `(100,-100)`, and the first world point is `(165,110)`. |
| `test_missing_center_without_mount_is_invalid` | The required configuration with `stride_center_x_mm=None` and no mount raises `ValueError` from `generate_walking_cycle`. |

### Configuration validation

These gates protect the existing `GaitConfig` boundary as well as the new generator. Do not edit `leg_types.py` to make an invalid case pass.

| Test | Assertion |
|------|-----------|
| `test_positive_finite_scalars_are_enforced` | For each of `ride_height_mm`, `stance_travel_mm`, `swing_clearance_mm`, and `cycle_period_s`, values `0.0`, `-1.0`, `nan`, and `inf` raise `ValueError`. |
| `test_duty_factor_obeys_profile_specific_bounds` | For every profile, values `0.05`, `0.95`, `0.0`, `1.0`, `nan`, and `inf` raise `ValueError`. With `velocity_matched`, `0.25` and `0.90` are valid, `0.249` and `0.901` raise `ValueError`, and the below-range message contains `cycloid` and `[0.05, 0.25)`. With `cycloid`, `0.10` and `0.94` are valid. |
| `test_velocity_matched_fixtures_respect_duty_bounds` | Every `velocity_matched` fixture in Tasks 07 through 10 has `0.25 <= duty_factor <= 0.90`. Any lower-duty fixture uses `cycloid` explicitly. |
| `test_sample_count_is_integer_and_at_least_twenty` | `n_samples=19` raises `ValueError`. `n_samples=True`, `n_samples=20.0`, and `n_samples="20"` raise `TypeError`. `n_samples=20` and `np.int64(20)` are accepted. |
| `test_stride_center_is_finite_when_supplied` | `stride_center_x_mm=nan` and `inf` raise `ValueError`; any finite value, including a negative value, is accepted by the configuration. |
| `test_swing_profile_has_closed_vocabulary` | A profile other than `velocity_matched` or `cycloid` raises `ValueError`. |

### Ownership and headless operation

| Test | Assertion |
|------|-----------|
| `test_cycle_arrays_are_read_only` | `t_s`, `p_mm`, `v_mm_s`, `a_mm_s2`, `is_stance`, `phase_name`, and `task_path.points` all have `flags.writeable == False`. Attempting assignment to `p_mm[0,0]` and `task_path.points[0,0]` raises `ValueError`. |
| `test_walking_cycle_copies_external_arrays` | Construct a small valid `WalkingCycle` from writable source arrays, mutate every source afterward, and assert that the cycle arrays and task path retain their original values. This tests the existing contract boundary rather than adding a solver-specific copy convention. |
| `test_gait_import_is_headless` | In a fresh Python subprocess with display variables removed and imports of `PySide6` blocked, `import five_bar.gait` exits successfully and does not place any Qt module in `sys.modules`. |

## Definition of done

- `python -m pytest tests/test_gait.py -v` exits 0 with every gate passing.
- `python -m pytest tests/ -v` exits 0, so all pre-existing tests remain green.
- `src/five_bar/gait.py` contains no `NotImplementedError` and imports no Qt or GUI module.
- The required N=20 arrays contain exactly the analytical samples, with no period-end duplicate and no resampling.
- Mounted paths change only `task_path.points`; local target, velocity, and acceleration arrays remain unchanged.
- Velocity-matched and cycloid warnings state their actual boundary limitations, and no cycloid result is advertised as C1 at the boundaries.

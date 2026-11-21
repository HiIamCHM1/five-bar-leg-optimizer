# Robotic Leg Engineering Suite v4 specification

## 1. Scope and honesty limits

This document governs the new files `leg_types.py`, `gait.py`, `actuators.py`, `clearance.py`, and `comparator.py`. It does not change the existing optimizer, evaluator, tests, or GUI workflow.

The four public operations are:

```python
generate_walking_cycle(gait_config, mount=None) -> WalkingCycle
evaluate_actuator_requirements(params, cycle, load_cases, actuator_specs, config=None) -> ActuatorEvalReport
check_physical_clearance(params, cycle, geometry, config=None) -> ClearanceReport
compare_candidate_designs(designs, scenarios) -> ComparisonMatrixReport
```

The suite provides sampled kinematics, assumed static or quasi-static foot-load checks, and sampled 2.5D geometric clearance. It does not predict dynamic walking forces, full-robot balance, contact transitions, structural stress, motor temperature, or continuous-time collision freedom. Swing and stance link-inertia torques are excluded. Every actuator report must repeat those two exclusions.

The `Robotic Leg Lab` GUI is a later PySide6 adapter. None of the five headless modules imports Qt.

## 2. Existing edge cases that v4 must address

The following observations come from `extended.py`. They are design constraints, not requests to patch that working module in this phase.

1. **A rigid toe changes the differential equations.** The cycle target is the toe tip `T`. Using the foot-hinge matrices `A_P, B_P` with `T_dot` is inconsistent. Section 6 defines `A_T, B_T`, including a nonzero off-diagonal term in `B_T`.
2. **Asymmetry appears in geometry and coefficients.** Use `a_l, a_r` separately in knee positions and `b_l, b_r` separately in circle intersections and distal directions. Do not reuse the symmetric determinant scaling `a**2`.
3. **The toe can degenerate.** When `toe_length_mm == b_l` and `toe_angle_deg == 180`, `b_eff = 0` and `T = E`. Toe-target IK then loses the shin orientation. Reject the actuator and clearance evaluations as `kinematically_infeasible` with code `degenerate_toe`. Never divide by `b_eff`, call `atan2(0, 0)`, or use a pseudo-inverse.
4. **Exact tangency handling in `extended_fk` is not a v4 model.** Its `ordinary` mask includes tangency before the later `tangent` mask. It can therefore produce two identical roots labeled `-1` and `+1`. V4 pose construction uses `extended_ik` plus direct loop and determinant checks, and aborts a singular sample before inversion.
5. **Concentric unequal distal circles are disjoint, not coincident.** `E == F` with `b_l != b_r` has no roots. Equal radii at coincident knees are indeterminate. Both outcomes are invalid for a verified cycle, but diagnostics must keep their codes distinct.
6. **The existing toe margins do not prove matrix invertibility.** The minimum-of-three margin and the P-based `det_A` in `extended_margins` are not substitutes for the determinant tests in section 6.4.
7. **The left working-mode sign changes in the implemented extended IK.** `extended_ik` selects the left root using the effective chain from `A` to `T`, so its left sign is based on `(T-A) x (E-A)`. The original core sign uses `(P-A) x (E-A)`. V4 follows the implemented extended-target convention for compatibility and names it explicitly in reports. It must not describe the two conventions as identical.
8. **A mounted path changes frames.** V4 generates a flat stance in the chassis frame and applies `local_to_world` only to `TaskPath.points`. With a tilted mount, the displayed box-frame stance is rotated and is not box-horizontal. A world-flat gait would need a different contract.
9. **Box and mount are paired state.** Supplying only one is invalid in candidate comparison. Silent packaging disablement is forbidden. A mount is an input placement, not something the comparator may clamp before reporting a violation.
10. **Point containment is not physical clearance.** Checking `A, B, E, F, P, T` cannot detect wide capsules, motor cans, bolts, or foot pads crossing a boundary or another part.
11. **Pinned exclusions need hardware rules.** Excluding a knee's two links must not exclude a bolt at that knee from unrelated links. Conversely, checking a bolt against its own shaft interface would create a permanent false collision.
12. **A frozen dataclass does not freeze NumPy arrays.** New array contracts copy inputs and set `write=False`. Reports use tuples instead of mutable dictionaries.
13. **Invalid samples cannot be skipped.** One unreachable, ambiguous, residual-exceeding, or singular sample prevents actuator and clearance verification. NaN output is not a safe clearance or a zero load.
14. **The ground-guard reference differs between task text and code.** Existing code uses `min(P_y, T_y)`, while `task6.md` names `T` with a separate `P` constraint. V4 does not alter that behavior. Comparator reports identify the existing evaluator as the source of any `ground` failure rather than reinterpreting it.
15. **The extended evaluator drops FK degeneracies during root selection.** `fk_degenerate[index] = degenerate[sample_valid]` writes only false entries because `sample_valid` already excludes them. V4 therefore checks every exact cycle sample directly and never infers a valid cycle from the extended report alone.

## 3. Caller view and module shape

A headless caller uses one cycle for all later checks:

```python
from five_bar.extended import ExtendedLinkParams
from five_bar.gait import generate_walking_cycle
from five_bar.actuators import evaluate_actuator_requirements
from five_bar.clearance import check_physical_clearance
from five_bar.leg_types import (
    ActuatorSpecs,
    AssumedLoadCase,
    GaitConfig,
    PhysicalLegGeometry,
)

cycle = generate_walking_cycle(GaitConfig(
    ride_height_mm=120.0,
    stance_travel_mm=60.0,
    swing_clearance_mm=25.0,
    cycle_period_s=1.2,
    duty_factor=0.6,
    stride_center_x_mm=50.0,
    n_samples=120,
))
params = ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
loads = (AssumedLoadCase.standing_4_leg(body_mass_kg=80.0),)
specs = ActuatorSpecs.symmetric(complete_output_side_spec)
actuator_report = evaluate_actuator_requirements(params, cycle, loads, specs)
clearance_report = check_physical_clearance(
    params, cycle, PhysicalLegGeometry.single_plane()
)
```

The data flow is:

```text
GaitConfig -> WalkingCycle -> solved pose and differential arrays
                           -> ActuatorEvalReport
                           -> ClearanceReport
CandidateDesign x EvaluationScenario -> ComparisonMatrixReport
```

`WalkingCycle` owns prescribed time series. Each actuator and clearance call constructs the same extended-IK branch from the cycle target and mode. Full arrays are the calculation format. A per-sample object is allowed only for a selected witness or UI frame.

The clearance module owns a fixed canonical part registry. Callers supply dimensions and Z spans, not arbitrary placement bindings. This keeps the public interface smaller than a general geometry engine and prevents unsupported part names from reaching the pair loop.

## 4. Frames, units, and signs

### 4.1 Coordinates

The chassis frame follows `spec.md`: `A=(0,0)`, `B=(d,0)`, `+X` from A to B, and `+Y` up. Angles are counter-clockwise positive in radians.

For an extended design:

```text
E = A + a_l [cos(q_l), sin(q_l)]
F = B + a_r [cos(q_r), sin(q_r)]
P = hinge foot shared by both distal links
T = P + l [cos(phi_l + delta), sin(phi_l + delta)]
```

`phi_l` is the direction of `E -> P`, `l=toe_length_mm`, and `delta=deg2rad(toe_angle_deg)`. When `l=0`, `T=P`.

`WalkingCycle.p_mm` always contains the active extended-engine target `T` in chassis coordinates. `v_mm_s` and `a_mm_s2` are its analytical time derivatives. The force in a load case acts at this same point. A force applied at `P` while `l>0` is outside this version's contract because it needs a different wrench mapping.

When `mount` is present, `WalkingCycle.task_path.points` is `local_to_world(p_mm, mount)` in box coordinates. Otherwise it equals `p_mm` in chassis coordinates. The analytical arrays remain in chassis coordinates in both cases. `cycle.mount` preserves the transform for plotting and comparison.

### 4.2 Units

| Quantity | Contract unit |
|---|---|
| Positions, link dimensions, clearances | mm |
| Cycle velocities | mm/s |
| Cycle accelerations | mm/s^2 |
| Actuated angles | rad |
| Output shaft speeds | rad/s, with RPM derived as `rad_s * 60/(2*pi)` |
| Ground-reaction force | N |
| Jacobian used for torque | m/rad |
| Torque | N*m |
| Z spans and axial gaps | mm |

All actuator fields are output-side values after the gearbox. No gear ratio is applied again.

### 4.3 Force and torque sign

`F_GRF=[Fx,Fy]` is the assumed ground-reaction force exerted on the active end effector. Positive `Fy` is upward in the chassis frame. Positive joint torque is counter-clockwise. The holding torque opposes the generalized force from the GRF:

```text
tau = -J_m.T @ F_GRF
```

The negative sign is part of the contract. Torque comparisons use magnitude, while reports retain the signed arrays.

## 5. Module 1: walking-cycle equations

### 5.1 Time grid and stance

Let:

```text
H = ride_height_mm
S = stance_travel_mm
h = swing_clearance_mm
T = cycle_period_s
beta = duty_factor
N = n_samples
Tst = beta*T
Tsw = (1-beta)*T
dt = T/N
t_k = k*dt, k=0..N-1
xc = resolved stride_center_x_mm
```

The constraints are finite `H,S,h,T > 0`, `0.05 < beta < 0.95`, integer `N >= 20`, and finite `xc`. For `velocity_matched`, the tighter range is `0.25 <= beta <= 0.90`. Values in `[0.05,0.25)` require `cycloid` and raise `ValueError` with that advice under the matched profile. `bool` is not an integer sample count. `stride_center_x_mm=None` resolves to `mount.distance/2` when a mount exists. Without a mount, the caller must supply it because no `d` is available.

Compute the split once with exact decimal-to-rational conversion:

```text
n_stance = math.ceil(Fraction(str(beta)) * n_samples)
```

Sample `k` is in stance exactly when `k < n_stance`, equivalently `Fraction(k,n_samples) < Fraction(str(beta))`. This avoids the `N=200, beta=0.55` binary-float error. If `t_k == Tst`, the sample belongs to swing and uses the swing's right-hand derivatives.

For stance, define `sigma=t/Tst`:

```text
x = xc + S/2 - S*sigma
y = -H
x_dot = -S/Tst
y_dot = 0
x_ddot = y_ddot = 0
```

Stance phases are `early_stance` for `sigma < 1/3`, `mid_stance` for `1/3 <= sigma < 2/3`, and `late_stance` for `sigma >= 2/3`. Every swing sample has phase `swing`.

### 5.2 Velocity-matched swing

Define:

```text
tau = (t-Tst)/Tsw, 0 <= tau < 1
r = Tsw/Tst
Q(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5
Q'(tau) = 30*tau^2 - 60*tau^3 + 30*tau^4
Q''(tau) = 60*tau - 180*tau^2 + 120*tau^3
f = (1+r)*Q - r*tau
f' = (1+r)*Q' - r
f'' = (1+r)*Q''
```

Then:

```text
x = xc - S/2 + S*f
x_dot = S/Tsw * f'
x_ddot = S/Tsw^2 * f''
y = -H + h*sin(pi*tau)^2
y_dot = h*pi/Tsw * sin(2*pi*tau)
y_ddot = 2*h*pi^2/Tsw^2 * cos(2*pi*tau)
```

At both swing boundaries, `x_dot=-S/Tst`, `y_dot=0`, and `x_ddot=0`. Position and velocity are therefore continuous at liftoff, touchdown, and the periodic wrap. Vertical acceleration is generally discontinuous because stance has `y_ddot=0`, while the swing lift has nonzero endpoint curvature. This profile is C1, not C2.

The endpoint derivative can produce a horizontal flare outside `[xc-S/2,xc+S/2]`. For `r=1`, the continuous forward extremum is at:

```text
tau_star = (1 + sqrt(1 - 4/sqrt(60)))/2
x_max = xc - S/2 + S*(2*Q(tau_star) - tau_star)
```

The cycle carries a warning about this flare.

### 5.3 Cycloid swing

Use the same vertical lift and:

```text
f = tau - sin(2*pi*tau)/(2*pi)
f' = 1 - cos(2*pi*tau)
f'' = 2*pi*sin(2*pi*tau)
```

The horizontal position stays inside `[xc-S/2,xc+S/2]`. Its horizontal endpoint velocity is zero, so it does not match stance velocity `-S/Tst`. The cycle carries a boundary velocity-step warning. It must not be described as C1 at liftoff or touchdown.

### 5.4 Closed-path representation

`t_s`, `p_mm`, `v_mm_s`, `a_mm_s2`, `is_stance`, and `phase_name` all have `N` entries. `TaskPath(closed=True)` holds the same `N` positions without repeating the first point. The analytical period endpoint `t=T` is not stored. The closing polyline segment runs from sample `N-1` to sample `0`.

No operation resamples these arrays or replaces analytical derivatives with finite differences. Existing evaluators may resample `task_path` for their own path checks, but actuator and clearance calculations use the exact cycle samples.

## 6. Shared pose and differential kinematics

### 6.1 Extended pose reconstruction

At every cycle sample, solve `extended_ik(params, cycle.p_mm, mode)`. The effective left-chain dimensions are:

```text
b_eff = hypot(b_l + l*cos(delta), l*sin(delta))
alpha_ext = atan2(l*sin(delta), b_l + l*cos(delta))
psi_l = phi_l + alpha_ext
w = (T-E)/b_eff
```

Require `b_eff > geometry_tolerance_mm`, finite `E,F,P,T,q`, the requested branch at every sample, and loop residuals no greater than `1e-6 mm`. Also require:

```text
||P-E|| = b_l
||P-F|| = b_r
||T-P|| = l
||T-E|| = b_eff
T = cycle.p_mm
```

within that tolerance. A mounted cycle additionally requires `params.d == mount.distance` within `1e-9 mm`.

### 6.2 Foot-hinge matrices, including asymmetric links

For reference and for the zero-toe limit, define:

```text
u_l = (P-E)/b_l, angle phi_l
u_r = (P-F)/b_r, angle phi_r

A_P = [u_l.T]
      [u_r.T]

B_P = [a_l*sin(phi_l-q_l), 0]
      [0, a_r*sin(phi_r-q_r)]
```

Then `A_P P_dot = B_P q_dot`. Asymmetric proximal lengths give `det(B_P)=a_l*a_r*sin(phi_l-q_l)*sin(phi_r-q_r)`, not `a**2` times a symmetric factor.

### 6.3 Toe-tip matrices

For `l>0`, define the left normal operator `n(x)=(-x_y,x_x)` and:

```text
n_w = n(w)
n_toe = [-sin(phi_l+delta), cos(phi_l+delta)]
kappa = l*(u_r dot n_toe)/b_eff
```

Differentiating the two independent loop constraints and eliminating `phi_l_dot` gives:

```text
phi_l_dot = (n_w dot T_dot - a_l*cos(psi_l-q_l)*q_l_dot)/b_eff
P_dot = T_dot - l*phi_l_dot*n_toe

A_T = [w.T]
      [u_r.T - kappa*n_w.T]

B_T = [a_l*sin(psi_l-q_l), 0]
      [-kappa*a_l*cos(psi_l-q_l), a_r*sin(phi_r-q_r)]

A_T T_dot = B_T q_dot
```

At `l=0`, `kappa=0`, `b_eff=b_l`, `w=u_l`, and these matrices reduce exactly to `A_P,B_P`.

Useful determinant identities are:

```text
det(A_T) = (b_l/b_eff)*det(A_P)
det(B_T) = a_l*a_r*sin(psi_l-q_l)*sin(phi_r-q_r)
```

They are audit checks, not permission to use the P matrices with toe-tip velocity.

### 6.4 Singularity and residual gate

Define:

```text
B_T_normalized = B_T @ diag(1/a_l, 1/a_r)
mu_A = abs(det(A_T))
mu_B = abs(det(B_T_normalized))
```

Both are dimensionless. A sample is singular for this module when `mu_A <= singularity_tolerance` or `mu_B <= singularity_tolerance`, with default tolerance `1e-9`. Any such sample makes the whole report `status="kinematically_infeasible"` and `verdict="fail"`. Do not call a pseudo-inverse and do not emit torque or speed values as verified data. Return the cycle-kinematics arrays with invalid entries and one case report per requested load case, using NaN for differential, torque, speed, RMS, static, and utilization observations. An empty load-case sequence is still a `ValueError`, not a report.

### 6.5 Exact velocity, Jacobian, and torque

At every valid sample:

```text
q_dot = B_T^-1 A_T T_dot                 [rad/s]
J_m = 1e-3 * A_T^-1 B_T                  [m/rad]
tau = -J_m.T @ F_GRF                     [N*m]
```

Use direct solves, not explicit pseudo-inverses. The `1e-3` conversion is mandatory because `A_T^-1 B_T` maps rad to mm. Omitting it produces N*mm and inflates torque by 1000.

## 7. Module 2: actuator requirements

### 7.1 Load cases

`AssumedLoadCase` contains a stance GRF, a swing GRF defaulting to `[0,0]`, and `is_static`. The built-in constructors use standard gravity `g=9.80665 m/s^2`:

```text
standing_4_leg(M): stance=[0,+M*g/4], swing=[0,0], is_static=True
trot_2_leg(M,Fx,dFy): stance=[Fx,+M*g/2+dFy], swing=[0,0], is_static=False
```

These are assumed static or quasi-static foot loads. They are not dynamic walking-force predictions. No link-inertia, foot-inertia, impact, or motor-rotor torque is included.

### 7.2 Instantaneous speed and peak torque

At each sample and joint independently, compute `omega=abs(q_dot)` and `required=abs(tau)`. Speed is checked in stance and swing.

When specified:

```text
droop(omega) = stall_torque_nm * max(0, 1 - omega/no_load_speed_rad_s)
available(omega) = min(peak_torque_nm, droop(omega))
```

The same sample supplies `omega` and `required`. Never combine the maximum torque from one sample with an available torque evaluated at another sample's speed.

The envelope is a conservative two-quadrant rule. Apply `abs(tau) <= available(abs(q_dot))` in both motoring and braking quadrants. The same positive torque allowance is used for braking, and regenerative braking is not modeled. `ACTUATOR_ASSUMPTIONS` carries this rule verbatim with the load and inertia exclusions.

A known limit fails when:

```text
omega > max_operating_speed_rad_s + speed_tolerance_rad_s
required > available(omega) + torque_tolerance_nm
```

If the full droop envelope is incomplete, a known upper bound can still prove failure:

| Available fields | Necessary instantaneous bound to check |
|---|---|
| `stall` only | `required <= stall` |
| `peak` only | `required <= peak` |
| `stall + peak` | `required <= min(stall,peak)` |
| `stall + no_load_speed` | `required <= droop` |
| `stall + peak + no_load_speed` | `required <= min(peak,droop)` |
| No stall or peak | No peak-torque verdict is available |

A result within a necessary bound is not proof of sufficiency unless every required specification is present.

### 7.3 RMS and static continuous checks

The cycle has uniform `dt`, so for each joint and load case:

```text
tau_rms = sqrt((1/N) * sum_k tau_k^2)
```

The sum covers the full cycle, including zero-torque swing samples. Duty factor is not applied a second time. When `continuous_torque_nm` is known, fail if `tau_rms > continuous_torque_nm + torque_tolerance_nm`.

For `is_static=True`, also compute:

```text
tau_static = max over stance samples of abs(tau_k)
```

Fail if `tau_static > continuous_torque_nm + torque_tolerance_nm`. This is a separate continuous holding check, not a replacement for RMS. For each joint, `continuous_utilization = tau_rms/continuous_torque_nm` for a non-static case and `max(tau_rms,tau_static)/continuous_torque_nm` for a static case. It is NaN when continuous torque is unspecified.

An empty load-case sequence is invalid and cannot produce `pass`.

### 7.4 Verdict truth table

A complete output-side specification has all five fields: `stall_torque_nm`, `peak_torque_nm`, `continuous_torque_nm`, `no_load_speed_rad_s`, and `max_operating_speed_rad_s`, each finite and positive. When both speed fields are present, `max_operating_speed_rad_s <= no_load_speed_rad_s` is required.

| Condition, evaluated in this order | Verdict |
|---|---|
| Any cycle sample is unreachable, ambiguous, residual-exceeding, degenerate, or singular | `fail`, with `status="kinematically_infeasible"` |
| Any specified speed, instantaneous torque, RMS, or static continuous limit is exceeded | `fail` |
| No known limit failed, but any required field is missing on either joint | `not_verified` |
| Every required field is present and every check passes for every load case | `pass` |

Missing data never converts a known failure into `not_verified`. A stall-only datasheet can never produce `pass`.

### 7.5 Findings

Each finding carries a machine code, load-case name, joint, optional sample index, time, phase, observed value, limit value, unit, and message. Every numeric code uses `observed > limit` as its violation polarity. The per-load torque array is `available_torque_nm`. Required message forms include:

```text
Left joint · swing · 0.42 s · speed limit exceeded (16.8 rad/s > 12.5 rad/s)
Right joint · mid-stance · 0.19 s · insufficient torque at required speed (req 5.4 N·m @ 8.1 rad/s > avail 4.1 N·m)
Left joint · full-cycle · RMS continuous torque exceeded (3.6 N·m > 2.8 N·m)
Left joint · mid-stance · 0.19 s · static continuous torque exceeded (5.4 N·m > 4.0 N·m)
Both joints · spec incomplete · not verified (missing no_load_speed_rad_s, continuous_torque_nm)
```

Use `mid_stance` in structured phase data. Human messages replace its underscore with a hyphen. A both-joint incomplete message is allowed only when both sides miss the same fields; otherwise emit one finding per joint.

## 8. Module 3: 2.5D physical clearance

### 8.1 Geometry contracts

A `ZSpan` has finite `z_min_mm < z_max_mm`. Shapes carry their own spans:

- A `CapsuleSpec` has radius `width_mm/2`. Its centerline is a joint-to-joint segment at each frame.
- A `CircleSpec` has a radius and a joint-fixed or chassis-fixed center.
- A `BoxSpec` has an axis-aligned center and full X/Y sizes in the chassis frame.

Canonical moving links are `prox_L=A-E`, `dist_L=E-P`, `prox_R=B-F`, and `dist_R=F-P`. `toe=P-T` exists only when `l>0`. `foot_pad` is centered at `T`, never at `P` when a toe exists.

The fixed registry also contains `chassis_bracket`, `motor_A`, `motor_B`, and optional bolt heads and spacers at `A,B,E,F,P`. Optional hardware groups are absent as whole groups. There are no partially specified bolt or spacer objects.

`single_plane()` puts all moving links on one layer and fixed chassis hardware behind it. `staggered_scissor()` puts left and right chains on different layers and gives bolts and spacers explicit protrusions. These presets are geometry examples, not safety certification.

### 8.2 Z activation rule

For spans `z1,z2`:

```text
axial_gap = max(z1_min-z2_max, z2_min-z1_max, 0)
```

Evaluate the XY pair when `axial_gap <= axial_clearance_mm`. Skip it only when the gap is strictly greater. Record the gap and skip reason. Exact contact at the axial margin is checked.

`min_clearance_mm` is the XY signed-distance metric below. It is not a full 3D Euclidean distance. If `axial_gap>0` and the XY metric is negative, the finding is an axial-margin/projection failure, not a claim of proven 3D interpenetration. If the spans overlap and the metric is negative, the finding is a body collision.

### 8.3 Main-body pair table

Every pair uses canonical part IDs. Joint labels `A,B,E,F,P` are not part IDs.

| Pair | Policy |
|---|---|
| `chassis_bracket-prox_L` | Exclude at pin A, check folding angle A |
| `chassis_bracket-prox_R` | Exclude at pin B, check folding angle B |
| `chassis_bracket-dist_L`, `chassis_bracket-dist_R`, `chassis_bracket-toe` | Check |
| `prox_L-dist_L` | Exclude at pin E, check folding angle E |
| `prox_L-prox_R`, `prox_L-dist_R`, `prox_L-toe` | Check |
| `dist_L-prox_R` | Check |
| `dist_L-dist_R` | Exclude at pin P, check folding angle P |
| `dist_L-toe` | Exclude because `toe` is welded to `dist_L` |
| `prox_R-dist_R` | Exclude at pin F, check folding angle F |
| `prox_R-toe` | Check |
| `dist_R-toe` | Exclude at the shared P interface and check angle `P_toe_R` |

The `dist_R-toe` exclusion does not propagate to bolts, spacers, motors, or `foot_pad`. `P_toe_R` prevents a backward-folded `toe` from escaping the adjacent-body policy.

### 8.4 Hardware pair rules

Only the following hardware assemblies are excluded:

1. `chassis_bracket` with every member of `{prox_L,prox_R,motor_A,motor_B,spacer_A,spacer_B,bolt_A,bolt_B}`.
2. `motor_A` with every member of `{spacer_A,bolt_A,prox_L}`, and `motor_B` with every member of `{spacer_B,bolt_B,prox_R}`.
3. For each joint `J in {A,B,E,F,P}`, `spacer_J` and `bolt_J` with each other and with every link pinned at J. The pinned-link sets are A: `{prox_L}`, B: `{prox_R}`, E: `{prox_L,dist_L}`, F: `{prox_R,dist_R}`, and P: `{dist_L,dist_R,toe}` with `toe` present only when `l>0`.
4. `foot_pad-toe`. With zero toe, `foot_pad` is at P and its pairs with `dist_L` and `dist_R` are also excluded.

Every other unordered pair is checked when its Z spans activate. In particular, `bolt_A` is checked against `dist_L` and `dist_R`, and `bolt_E` is checked against `prox_R` and `dist_R`. Pin exclusions never propagate to unrelated hardware.

The implementation derives candidate pairs from the one canonical part list and these interface rules. There is no separately maintained list of pair minima.

### 8.5 Folding angles

All angles are the smaller included angle in `[0,pi]` between rays leaving the hinge:

| Check | Rays |
|---|---|
| A | `A->B`, `A->E` |
| B | `B->A`, `B->F` |
| E | `E->A`, `E->P` |
| F | `F->B`, `F->P` |
| P | `P->E`, `P->F` |
| `P_toe_R`, only when `l>0` | `P->T`, `P->F` |

Use `atan2(abs(cross),dot)` for numerical stability. Each angle must be at least `min_hinge_angle_rad`. Equality passes. Hinge failures affect `passed` but do not change the body-only `min_clearance_mm`.

### 8.6 XY signed-distance metric and witnesses

For disjoint shapes the metric is their Euclidean boundary separation. For overlaps it is the primitive-specific signed value below. Negative values are overlap metrics, not claims that every nested-shape value is a minimum translation distance.

| Pair | Metric |
|---|---|
| Capsule-capsule | `segment_distance(c1,c2)-r1-r2` |
| Circle-circle | `norm(center2-center1)-r1-r2` |
| Capsule-circle | `point_segment_distance(circle_center,capsule_segment)-r_capsule-r_circle` |
| Circle-box | `signed_distance_point_box(circle_center)-r_circle` |
| Capsule-box | `min_{p in capsule_segment} signed_distance_point_box(p)-r_capsule` |

For an axis-aligned box with half sizes `hx,hy`, `signed_distance_point_box` is the usual outside Euclidean distance or negative nearest-edge distance when inside.

For every primitive pair, let `c_a` and `c_b` be the core points that realize the minimum-distance segment/point query. Core points are capsule centerline points, circle centers, or the closest box-boundary point as appropriate. Define `n=(c_b-c_a)/||c_b-c_a||` when those points differ. Use the deterministic unit normal `n=(1,0)` only when `c_a == c_b`. With zero box offset, the witnesses are:

```text
w_a = c_a + radius_a*n
w_b = c_b - radius_b*n
```

Thus `(w_a,w_b)` are the closest boundary points on parts A and B facing toward each other along that realization for capsule-capsule, capsule-circle, capsule-box, circle-circle, and circle-box pairs. A box uses its closest boundary core point and zero radius. The same normal rule applies inside overlaps, with the core points determined by the signed point-box realization. Primitive solvers order equal closest solutions by segment parameters `(s,t)`. Global minima order ties by `(clearance,sample_index,closest_pair)` with pair names in canonical lexical order.

Each pair summary stores its checked state, pass/fail value when checked, minimum, worst sample, axial gap, and witnesses. A skipped pair has no pass/fail value. `ClearanceReport` also stores `closest_pair`, `worst_time_s`, `worst_sample_index`, `worst_phase`, and two `(x,y)` witness arrays in chassis coordinates.

### 8.7 Clearance verdict

`passed` is true only when every cycle sample is kinematically valid, every active nonexcluded pair has `min_clearance >= config.min_clearance_mm`, and every required hinge angle passes. Equality passes after the configured geometric tolerance is applied.

A kinematic failure gives `passed=False` and NaN body observations. If no body pair is Z-active and all hinge checks pass, `passed=True` and `min_clearance_mm=math.inf`, the identity element of the minimum operation. `closest_pair`, worst-sample metadata, and witnesses are `None`, and a `no_active_pairs` finding remains. If any hinge fails, `passed=False` even when the body minimum is `math.inf`.

## 9. Module 4: candidate comparison

### 9.1 Inputs and cell evaluation

`CandidateDesign` contains a unique name, `ExtendedLinkParams`, its `EvalConfig`, optional paired box/mount, and source label. Its `params.d` must match the mount spacing. The candidate's `eval_config.mode` is authoritative for actuator and clearance checks. A non-None mode in those scenario configs must agree with it.

`EvaluationScenario` contains a unique name, `GaitConfig`, load cases, two actuator specifications, physical geometry, and actuator/clearance tolerances. `ComparisonScenarios` wraps the scenario tuple with a global ranking key. A bare sequence uses `ranking_key="total_length"`.

For each design/scenario cell:

1. Generate the cycle with the candidate mount.
2. Require both motor pivots A and B to lie inside `box.safe_bounds` without clamping, then evaluate the existing extended kinematic and packaging report. A valid original mount makes the evaluator's internal clamp an identity operation. Reject an invalid original placement instead of letting that clamp hide it.
3. Evaluate actuator requirements on the exact cycle samples.
4. Evaluate physical clearance on those same samples.
5. Retain all reports and structured findings in the cell.

### 9.2 Cell and design tiers

| Cell condition | Cell verdict |
|---|---|
| Existing kinematic/packaging evaluation is infeasible, actuator verdict is `fail`, or clearance fails | `fail` |
| No failure, and actuator verdict is `not_verified` | `not_verified` |
| Kinematics and clearance pass, and every actuator case passes | `pass` |

Design aggregation uses `fail > not_verified > pass`. One failed scenario makes the design `fail`. Otherwise one unverified scenario makes it `not_verified`. Only all-pass cells produce a `pass` design. Not-verified and failed designs stay visible but receive no numeric rank.

### 9.3 Metrics and ranking

`total_length_mm = a_l+b_l+a_r+b_r+toe_length_mm`.

For each cell, actuator utilization is the maximum finite ratio among speed, instantaneous torque-at-speed, and the combined continuous utilization defined in section 7.3. `worst_actuator_utilization` is the maximum across its cells. `actuator_margin = max(0.0,1.0-worst_actuator_utilization)`. It is defined for a verified-pass design because all specifications are complete.

`minimum_clearance_mm` is the minimum body clearance across cells, with `math.inf` when every cell has no Z-active body pair. Hinge results remain separate. A clearance-primary ranking requires at least one checked finite body-pair measurement in every cell and raises `ValueError` otherwise.

Ranking applies only to verified-pass designs:

| Key | Primary order | Tie-break |
|---|---|---|
| `total_length` | Ascending total length | Name ascending |
| `actuator_margin` | Descending worst-cell actuator margin | Total length, then name |
| `clearance` | Descending worst-cell body clearance | Total length, then name |

### 9.4 Structured trade-offs

Compare each longer passing design with each shorter passing design. Emit a trade-off only when the longer design improves worst-cell actuator margin or minimum body clearance. Each reason contains both names, scenario scope, length delta, and a tuple of metric deltas with old value, new value, unit, and direction.

The generated text must state the cost and measured benefit, for example:

```text
Balanced DE is 14.2 mm longer than Min-Size DE but improves minimum body clearance from 0.8 mm to 5.4 mm and reduces worst actuator utilization from 96.0% to 71.0% across 3 scenarios.
```

No trade-off text is allowed to describe `not_verified` evidence as an improvement proven to pass.

## 10. Separate `Robotic Leg Lab` tab

The later UI goes in `src/five_bar/leg_lab.py`. It may import PySide6. The four core modules and `leg_types.py` remain Qt-free.

`app.py` will wrap the existing optimizer splitter in a top-level `QTabWidget` named `workspace_tabs`:

```text
Optimizer              existing sidebar, status, and five plot pages unchanged
Robotic Leg Lab        new gait, actuator, clearance, and candidate-matrix workspace
```

The new tab reads candidate designs from the current workspace or saved JSON. It calls the four public functions and displays their reports. It does not duplicate kinematics, torque, or distance equations. Its plots transform cycle-local witnesses through `cycle.mount` when needed. Existing sidebar tabs and plot tabs receive no new gait or motor controls.

Long comparison runs use the existing worker-thread pattern. Every displayed assumption and `not_verified` verdict must be visible without opening an export file.

## 11. Contract and validation summary

- All configuration, report, and geometry classes are frozen, slotted dataclasses.
- Array-holding classes use `eq=False`, copy external arrays, validate shapes, and mark arrays read-only.
- Tuples hold sequences of load cases, findings, cells, pair summaries, and trade-offs.
- `ActuatorSpecs` always has a left and right `ActuatorSpec`; a symmetric constructor removes repetition.
- `Verdict` is exactly `pass | not_verified | fail`.
- Kinematic failure has a separate status and maps to `fail` for comparison.
- `ActuatorEvalReport` and `ClearanceReport` both carry `working_mode` and `left_branch_convention`. `ClearanceReport` also carries `params` and `cycle`. The left-branch string is `extended_target_T`, matching the extended-IK convention in section 2.
- Missing actuator and kinematic observations are NaN or None. Zero Z-active clearance pairs are the explicit exception: the body minimum is `math.inf`, pair identity and witnesses are None, and the report passes only if its hinge checks pass.
- Configuration constructors reject non-finite values, invalid shapes, unknown profile or phase names, incomplete mount/box pairs, and inconsistent working modes at the boundary.

## 12. Design rationale

### Synthesis decision

The array-first design is the base because the dominant operations evaluate complete cycles and matrices. The geometry-first review contributed the canonical part registry, explicit pin interfaces, and shared pose semantics. A public arbitrary part registry was rejected because the mechanism has a fixed set of links and hardware locations. Per-sample pose objects were rejected for hot loops, but witness-specific records remain useful.

### Trade-offs accepted

- We retain duplicate pose construction in standalone actuator and clearance calls in exchange for four independent public functions. The comparator may later share a private pose batch without changing reports.
- We use a fixed physical part registry in exchange for fewer unsupported geometry states and a smaller caller interface.
- We generate chassis-flat stance before mounting in exchange for compatibility with `packaging.py`. Tilted mounts therefore rotate the displayed ground line.
- We store per-pair minima rather than every pair-by-time distance in exchange for bounded report memory. The worst witnesses retain the evidence needed for plots.
- We use primitive signed-distance conventions in exchange for direct analytical tests. Nested-shape values are not advertised as general minimum translation distances.

### Alternatives considered

A fully object-oriented `PoseSnapshot` and arbitrary `PartRegistry` design would hide placement policy well, but it would expose joint bindings and connection variants to every caller and add Python-object loops to the main calculations. It lost on interface depth for this fixed mechanism.

A pure tuple-of-arrays design with no geometry registry would be smaller, but independent part and pair lists would drift. It was rejected because bolt and pin exclusions need one owner.

### Open risks

- Sampled checks can miss an event between cycle samples. Denser sampling reduces this risk but does not remove it.
- The existing extended evaluator and the exact cycle actuator gate use different sampling rules. A cell must retain both reports so a failure source is visible.
- Linear torque droop is an approximation supplied by the contract, not a universal motor model.
- The 2.5D Z rule is a clearance screen, not a full 3D collision proof.

### Next implementation step

Implement Task 07 against the analytical gait fixtures, then proceed only when its tests and all pre-existing tests pass.

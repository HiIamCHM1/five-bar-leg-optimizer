# Five-bar dimensional optimization: mathematical specification

## 1. Scope

This document defines the geometry, kinematics, singularity metrics, path evaluation, penalty, and optimization problem for a planar five-bar leg. It is the contract for `src/five_bar/` and the four implementation phases in `tasks/`.

The minimum application optimizes link dimensions for a prescribed foot path. It does not model dynamics, loads, balance, or hardware.

## 2. Conventions

### 2.1 Coordinates and units

- Right-handed 2D chassis frame.
- Base pivot A = (0, 0).
- Base pivot B = (d, 0), with d > 0.
- +X points from A to B.
- +Y points up.
- All lengths are in millimetres.

The foot normally operates in y < 0. This is a nominal operating convention for the built-in task paths and the animation, not a feasibility rule. The evaluator does not reject a path for having y >= 0, and no violation term covers it.

### 2.2 Angles

- Angles are counter-clockwise positive from +X.
- Internal representation: radians in (-π, π].
- Step differences between consecutive angles use `atan2(sin(Δq), cos(Δq))`.
- Both `wrap_to_pi` and `angle_diff` map an exact -π to +π, so the half-open interval (-π, π] holds for every output.
- JSON/CSV exports and the UI display degrees.

### 2.3 Mechanism

Four moving links and two actuated base joints:

| Segment | Length | Angle |
|---------|--------|-------|
| A -> E | a | q1 |
| E -> P | b | φ1 |
| B -> F | a | q2 |
| F -> P | b | φ2 |

E and F are the knee joints. P is the shared distal foot point. The design variables are x = [d, a, b].

### 2.4 Numerical tolerances

One tolerance governs every geometric decision, `TOL = 1e-9`, expressed in millimetres for lengths and radians for angles. It appears in the circle-classification table (section 3.2), the dedup rule (section 6.1), and the continuity threshold (section 7.1).

## 3. Circles

### 3.1 Two-circle classification

Let `L = |c1 - c0|` be the center distance and r0, r1 the radii. Every circle query resolves to exactly one case:

| Condition | Case | Result |
|-----------|------|--------|
| L <= TOL and \|r0 - r1\| <= TOL | coincident | Infinitely many intersections. Raise `DegenerateGeometryError`. |
| L <= TOL and \|r0 - r1\| > TOL | disjoint | No roots. |
| \|L - (r0 + r1)\| <= TOL | external tangent | One root at `c0 + r0*e`, where `e = (c1 - c0)/L`. |
| L > TOL and \|L - \|r0 - r1\|\| <= TOL | internal tangent | One root at `c0 + r0*e` when r0 > r1, at `c0 - r0*e` when r1 > r0. |
| L > r0 + r1 or L < \|r0 - r1\| | disjoint | No roots. |
| otherwise | ordinary | Two roots at `c0 + x*e ± h*n`. |

`circle_relation` returns one of the six case names: `"coincident"`, `"disjoint"`, `"external_tangent"`, `"internal_tangent"`, `"ordinary"`.

Here `x = (L² + r0² - r1²) / (2L)`, `h = sqrt(max(r0² - x², 0))`, and `n = (-e_y, e_x)` is the left normal of `e`.

Note that equal radii with L <= TOL are coincident, never internally tangent: |r0 - r1| = 0, so the internal-tangency condition would need L = 0 and is preempted by the coincident case.

### 3.2 Degenerate geometry

A coincident pair has infinitely many intersections, which no fixed-shape root array can hold. `circle_intersections` raises `DegenerateGeometryError` instead of returning an empty array, because an empty array would report "unreachable" for a configuration that is actually indeterminate.

The evaluator catches this and treats the sample as invalid with `mu1 = mu2 = 0`, which produces a `margin` failure. A degenerate sample is never reported as unreachable.

Two situations reach this state in practice:

- IK: the foot coincides with a chain's base pivot while a == b, so the two chain circles coincide.
- FK: the two knees E and F coincide, so the two distal circles coincide.

## 4. Forward kinematics

Given q = [q1, q2] and params = (d, a, b):

```
E = A + a * [cos(q1), sin(q1)]
F = B + a * [cos(q2), sin(q2)]
```

P is the intersection of two circles of radius b centered at E and F. There are at most two roots, symmetric about the line EF.

### 4.1 FK branch indicator

For each root P:

```
sigma_FK = sign( ((F - E) x (P - E))_z )
```

The 2D cross product is `(u x v)_z = u_x * v_y - u_y * v_x`. sigma_FK ∈ {-1, +1}. A positive value means P lies on the counter-clockwise side of the directed line E -> F.

Absolute orientation, for E = (0, 0) and F = (1, 0) with b = 1: the upper root (0.5, +sqrt(3)/2) carries sigma_FK = +1 and the lower root (0.5, -sqrt(3)/2) carries sigma_FK = -1. Any implementation that flips this convention fails the Task 01 orientation gate.

### 4.2 FK tangency

When |E - F| = 2b exactly, the two distal circles are externally tangent and the foot has a single root at the midpoint of EF. That root's cross product is zero, so its sign is undefined. The convention assigns sigma_FK = +1 to the single tangent root, matching the IK tangent convention in section 5.2.

### 4.3 Selecting a root

`forward_kinematics` returns every valid root with its label. The caller selects a root by sigma_FK. The solver never picks one silently: when the requested branch is absent, no root is selected and `selected_index` is -1.

## 5. Inverse kinematics

Given a target foot position P, find q1 and q2.

For the left chain, E lies on the intersection of circle(A, a) and circle(P, b). For the right chain, F lies on the intersection of circle(B, a) and circle(P, b). Each chain yields zero, one, or two knee positions, so the total candidate count is at most four.

### 5.1 Working-mode indicator

For each chain i ∈ {L, R}, with H_L = A, K_L = E and H_R = B, K_R = F:

```
sigma_i = sign( ((P - H_i) x (K_i - H_i))_z )
```

sigma_i ∈ {-1, +1}. A positive value means the knee lies on the counter-clockwise side of the directed line H_i -> P.

The four supported modes:

| Name | (sigma_L, sigma_R) | Geometric meaning |
|------|--------------------|-------------------|
| O (outward) | (-1, +1) | Both knees point away from the chassis midline |
| X | (+1, -1) | Both knees point toward the chassis midline |
| << | (-1, -1) | Left knee outward, right knee inward |
| >> | (+1, +1) | Left knee inward, right knee outward |

The optimizer targets one mode. Diagnostics may optionally evaluate all four.

### 5.2 Tangent chains and the branch sign

A chain is tangent when its two circles touch, that is when |P - H_i| = a + b or |P - H_i| = |a - b|. The chain then has a single knee, and the cross product in section 5.1 is exactly zero, leaving the sign undefined.

The convention assigns sigma_i = +1 to the single tangent knee, in both IK and FK. Two consequences follow, and both are tested:

- A tangent chain still produces a valid configuration in mode (+1, ·) or (·, +1).
- A tangent chain produces no configuration in a mode requiring sigma_i = -1 on that chain. The requested mode is unavailable at that sample, which the evaluator reports as a `mode` failure.

### 5.3 Mode uniqueness

The two IK roots of a chain lie on opposite sides of the line from the chain's base pivot to the foot, so they carry opposite signs. A fixed mode therefore selects exactly one candidate per sample, and the tracking rule needs no tie-break between candidates. This is why the evaluator tracks a mode rather than choosing the nearest configuration.

## 6. Path evaluation

### 6.1 Resampling

The resampler turns an input polyline into a set of sample points at uniform arc-length intervals.

1. Drop consecutive input vertices closer than TOL. A polyline of identical points collapses to one vertex.
2. Compute the total arc length L. For a closed path, L includes the segment from the last point back to the first.
3. If L < TOL, the path is degenerate. The evaluator returns an infeasible verdict with reason `degenerate`, sets `violations['degenerate'] = 1.0`, and raises no exception. See section 7.1.
4. Open path: place samples at arc positions 0, h, 2h, ... up to floor(L/h)*h, then append the exact endpoint when that final grid position is less than L - TOL. The endpoint is always present.
5. Closed path: place samples at arc positions 0, h, 2h, ... strictly below L. The first point is never duplicated at the end.

A path is resampled at `EvalConfig.sample_spacing_mm`. The verification pass uses `sample_spacing_mm / verify_density_factor`, so a factor of 5 means 5 times denser sampling, not 5 times as many points.

The 205 mm line at 10 mm spacing therefore yields 22 samples: 21 grid positions at 0..200 plus the exact endpoint at 205. Without the endpoint rule the 205 mm end would never be examined, and an unreachable or singular endpoint would stay invisible at every density.

### 6.2 Branch tracking

For each candidate design:

1. At every sample, compute the IK candidates for the requested mode.
2. A sample is valid when the requested mode exists there and the FK reconstruction succeeds. Section 6.5 defines the per-sample validity mask.
3. Reject the design with reason `mode` when the requested mode cannot be maintained at any sample.
4. Reject the design with reason `continuity` when the tracked joint angles jump too far between adjacent valid samples. Section 7.1 defines the step metric.

### 6.3 Angle step metric

For adjacent valid samples k and k+1:

```
step_k = max over j in {1, 2} of |angle_diff(q[k+1, j], q[k, j])|
```

For a closed path, the boundary pair adds:

```
step_boundary = max over j in {1, 2} of |angle_diff(q[0, j], q[N-1, j])|
```

`PathEvalReport.max_step_deg` reports the largest interior step in degrees, and `boundary_step_deg` reports the closed-path boundary step in degrees. For an open path `boundary_step_deg` is None.

### 6.4 FK branch tracking

The IK mode does not determine sigma_FK. During reconstruction the evaluator computes the branch label from the tracked IK geometry:

```
sigma_FK* = sign( ((F - E) x (P_target - E))_z )
```

with +1 assigned at exact collinearity. It then selects the FK root whose label equals sigma_FK* and compares that root against the target. Neither IK sign is substituted for this value.

`PathEvalReport.sigma_fk` stores this per-sample label as an (N,) int8 array, with 0 for invalid samples.

### 6.5 Per-sample validity and missing values

`PathEvalReport.valid` is an (N,) bool array. A sample is valid when the requested mode exists there and the FK reconstruction produced a root.

Float arrays hold np.nan at invalid samples. The observed minima, residuals, and steps are computed over valid samples and valid adjacent pairs only:

- `obs_mu1_min` and `obs_mu2_min` are the minima over valid samples, or nan when no sample is valid.
- `max_fk_residual` and `max_loop_residual` are the maxima over valid samples, or nan when no sample is valid.
- `max_step_deg` is the largest interior step over valid adjacent pairs, or nan when there is no valid adjacent pair.

When no sample is valid, the design is infeasible: the violation terms already recorded the reason, and no minimum or residual can be reported.

A residual passes when it is at or below its tolerance. The violation term charges only the excess above the tolerance.

### 6.6 Joint limits

Optional limits `[q_min, q_max]` apply only to the actuated angles q1 and q2. Passive distal joints are unbounded. The check uses the wrapped angles in (-π, π], so a limit near ±π is interpreted consistently regardless of how many revolutions the joint made.

## 7. Infeasibility penalty

### 7.1 Violation terms

Feasible candidates return the total moving-link length:

```
L(x) = 2*a + 2*b
```

Infeasible candidates return:

```
P(x) = (L_max + 1000.0) + sum_k w_k * violation_k + 0.01 * (2*a + 2*b)
```

where `L_max = 2*a_max + 2*b_max` comes from the bounds in `EvalConfig`.

Because any feasible design has a <= a_max and b <= b_max, `L(x) <= L_max < P(x)`. No infeasible candidate can beat a feasible one.

The `0.01 * (2*a + 2*b)` term breaks ties among infeasible candidates in favor of shorter designs. It is small relative to the violation weights.

All eight violation terms are recorded separately in `PathEvalReport.violations` and are non-negative:

| Term | Definition | Unit |
|------|------------|------|
| bounds | sum over d, a, b of max(0, lo - x_i) + max(0, x_i - hi) | mm |
| reach | sum over samples and chains of the excess beyond the reachable annulus: max(0, \|P - H_i\| - (a+b) - TOL) + max(0, \|a-b\| - \|P - H_i\| - TOL) | mm |
| margin | sum over valid samples of max(0, mu1_min - mu1_k) + max(0, mu2_min - mu2_k), plus (mu1_min + mu2_min) for each degenerate sample | dimensionless |
| limits | sum over valid samples and joints of max(0, q_min - q_j) + max(0, q_j - q_max), on the wrapped angles | rad |
| mode | count of samples where the requested mode is unavailable | count |
| residual | sum over valid samples of the excess of the FK and loop residuals above their tolerances | mm |
| continuity | sum over valid adjacent pairs, including the closed-path boundary pair, of max(0, step_rad - max_step_rad) | rad |
| degenerate | 1.0 for a zero-length path, plus the count of samples with coincident circles | count |

Default weights:

```
w_bounds     = 1000.0
w_reach      = 1000.0
w_margin     = 1000.0
w_limits     = 100.0
w_mode       = 10.0
w_residual   = 1000.0
w_continuity = 500.0
w_degenerate = 1000.0
```

Weights are finite and non-negative. `EvalConfig` rejects any weight set with a missing key, an extra key, a non-finite value, or a negative value, because a negative weight would let an infeasible candidate outscore a feasible one.

The reach, margin, limits, residual, and continuity terms are continuous in x within a tracked region. The mode and degenerate counts are integer-valued and change only at branch boundaries, which are measure-zero in x-space. No term is a flat cliff.

### 7.2 Rejection reasons

`PathEvalReport.rejection_reasons` holds sorted, unique codes drawn from a closed vocabulary: `bounds`, `continuity`, `degenerate`, `limits`, `margin`, `mode`, `reach`, `residual`.

A code appears when its violation term is positive. The `degenerate` code covers both a zero-length path and samples with coincident circles.

## 8. Differential kinematics and singularity margins

### 8.1 Derivation

Differentiate the loop-closure constraints:

```
|P - E|^2 = b^2  ->  (P - E)·P_dot = (P - E)·E_dot
|P - F|^2 = b^2  ->  (P - F)·P_dot = (P - F)·F_dot
```

The knee velocities are:

```
E_dot = a * q1_dot * [-sin(q1), cos(q1)]
F_dot = a * q2_dot * [-sin(q2), cos(q2)]
```

Define unit distal-link directions:

```
u1 = (P - E) / b,   angle phi1
u2 = (P - F) / b,   angle phi2
```

Dividing each constraint by b gives:

```
u1·P_dot = a * sin(phi1 - q1) * q1_dot
u2·P_dot = a * sin(phi2 - q2) * q2_dot
```

Therefore:

```
A(q, x) * P_dot = B(q, x) * q_dot
```

with

```
A = [ u1^T ]        (2 x 2, dimensionless, rows are unit vectors)
    [ u2^T ]

B = a * [ sin(phi1 - q1)    0           ]   (2 x 2)
        [ 0                 sin(phi2 - q2) ]
```

Normalize B by the proximal length a:

```
B_tilde = B / a = [ sin(phi1 - q1)    0           ]
                  [ 0                 sin(phi2 - q2) ]
```

B_tilde is dimensionless and its entries lie in [-1, 1].

### 8.2 Type-1 margin (IK boundary)

The IK for chain i becomes singular when its two circles are tangent, i.e. when A, E, P are collinear. This occurs when sin(phi_i - q_i) = 0.

Because B_tilde is diagonal, its smallest singular value is:

```
mu_1 = sigma_min(B_tilde)
     = min( |sin(phi1 - q1)|, |sin(phi2 - q2)| )
```

mu_1 ∈ [0, 1]. A larger value is safer.

### 8.3 Type-2 margin (FK parallel)

The FK becomes singular when the two distal links are parallel, i.e. when E, F, P are collinear. Then the two FK roots coincide and A loses rank.

```
mu_2 = |det(A)| = |sin(phi2 - phi1)|
```

mu_2 ∈ [0, 1].

`det(A)` and `det(B)` are also logged in raw form for auditability.

Note on `sigma_min(A)`: for the unit-row matrix A, `sigma_min(A) = sqrt(1 - |cos(phi2 - phi1)|) = sqrt(2) * |sin((phi2 - phi1)/2)|`. This is not equal to `|det(A)|`. The spec uses `mu_2 = |det(A)|`; `sigma_min(A)` may be logged separately but must not be substituted for mu_2.

### 8.4 Determinant scaling

B = a * B_tilde scales every entry of a 2x2 matrix, so the determinant scales by a squared:

```
det(B) = a^2 * det(B_tilde)
```

Not `a * det(B_tilde)`. For a = 90 and det(B_tilde) = -0.04908755674313799, det(B) = -397.6092096194177.

### 8.5 Thresholds

A candidate is feasible only if, at every valid sample:

```
mu_1 >= EvalConfig.mu1_min
mu_2 >= EvalConfig.mu2_min
```

The selected design is re-evaluated at `verify_density_factor` times denser sampling (default 5x).

## 9. Optimization

Minimize `L(x) = 2*a + 2*b` subject to the feasibility conditions above.

Design bounds:

```
d in EvalConfig.d_bounds
a in EvalConfig.a_bounds
b in EvalConfig.b_bounds
```

The initial optimizer is SciPy's `differential_evolution`, run once per seed with a fixed budget of `max_iterations` generations and `population_size` times the dimension for the population. Results are reported across seeds. No global-optimality guarantee is claimed.

### 9.1 Coarse and dense verdicts

A run produces two distinct verdicts, exposed on `OptimizationResult`:

- `found_feasible`: the design passed at the optimization sampling density.
- `verified_feasible`: the same design passed at `verify_density_factor` times denser sampling.

A design can satisfy the first and fail the second, which happens when the coarse grid misses a singular configuration. Both reports are kept. `success` is true only when both hold.

### 9.2 Failure results

When no seed finds a feasible design, the result keeps the lowest-penalty infeasible design and its full report, so the application can always export rejection reasons, violations, and sampled data. The design vector is then that infeasible design rather than a NaN row, and `found_feasible` is false.

Non-finite values (NaN, Infinity) are serialized as JSON `null`. Both are outside the JSON standard, and the exporter must not rely on non-standard extensions.

## 10. Type contracts

The frozen dataclasses in `src/five_bar/types.py` are the public data contracts:

- `MechanismParams`: (d, a, b) in mm.
- `TaskPath`: ordered (N, 2) foot points, name, closed flag.
- `EvalConfig`: bounds, mode, thresholds, sampling, weights.
- `KinematicsResult`: result of one IK or FK query, including all candidates and a degenerate flag.
- `PathEvalReport`: full evaluation of one design along the path, with the `valid` mask and per-sample `sigma_fk`.
- `OptimizationResult`: best design, per-seed results, both verdicts, and the verified report.

All arrays are NumPy float64 unless noted. Angle arrays are in radians internally.

`EvalConfig.violation_weights` is a plain dict created by `default_factory`, so `copy.deepcopy(EvalConfig())` succeeds. The optimizer treats the dict as read-only by convention.

## 11. Vectorized evaluation

The evaluator evaluates all N samples through array operations. It does not build one `KinematicsResult` per sample.

`kinematics.py` exposes batch helpers that take (N, 2) arrays and return (N, ...) arrays:

| Helper | Purpose |
|--------|---------|
| `chain_knees(p, base, a, b, sigma)` | Signed knee positions and a per-sample status for one chain |
| `fk_roots_batch(q, params)` | Both distal roots and their branch labels per sample |
| `margins_batch(q, params, p)` | Per-sample mu1, mu2, det(A), det(B) |

The signed closed-form chain solver implements the mode directly. With `e = (P - H)/L`, `n = (-e_y, e_x)`, `x = (a² - b² + L²)/(2L)`, and `h = sqrt(max(0, a² - x²))`:

```
K = H + x*e + sigma*h*n
```

The `sigma*h*n` term is the requested working-mode sign. The general circle solver from section 3.1 stays available for diagnostics.

## 12. Diagnostics and export

### 12.1 Plot signatures

| Function | Signature |
|----------|-----------|
| Mechanism | `plot_mechanism(params, q, foot_or_branch, path=None)` |
| Margins | `plot_margins(report, config)` |
| Comparison | `plot_comparison(base_params, base_report, opt_params, opt_report)` |

`plot_margins` takes the config because the report holds observed minima, not the configured thresholds. `plot_comparison` takes both parameter sets because a report holds 2a+2b but not d, a, b separately. `plot_mechanism` takes the tracked foot or branch sign because forward kinematics has two possible roots.

### 12.2 Export

JSON export carries the design vector, the objective, both verdicts, the feasibility flag, the rejection reasons, the violation terms, the runtime, the reconstruction residuals, the per-seed summary, and the per-sample tracked joint angles and foot positions.

CSV export carries one row per sample with the columns `progress`, `q1_deg`, `q2_deg`, `foot_x_mm`, `foot_y_mm`, `mu1`, `mu2`. Angles are exported in degrees.

For a closed path, `progress` is the normalized cumulative arc length along the resampled path, which reaches 1 on the last sample.

## 13. Folder layout

```
MECH project 2/
├── pyproject.toml
├── spec.md
├── tasks/
│   ├── task_01_kinematics.md
│   ├── task_02_evaluator.md
│   ├── task_03_optimizer.md
│   └── task_04_ui_app.md
├── src/five_bar/
│   ├── __init__.py
│   ├── types.py
│   ├── kinematics.py
│   ├── evaluator.py
│   ├── optimizer.py
│   ├── io.py            # task 04: path load/save, JSON/CSV export
│   ├── diagnostics.py   # task 04: Matplotlib plots
│   ├── app.py           # task 04: PySide6 GUI
│   └── __main__.py      # task 04: entry point
└── tests/
    ├── test_kinematics.py
    ├── test_evaluator.py
    ├── test_optimizer.py
    └── test_app.py
```

The core (`types.py`, `kinematics.py`, `evaluator.py`, `optimizer.py`) has zero Qt imports.

## 14. Validation criteria

A build is acceptable when:

1. FK and IK agree on random valid configurations to the documented tolerance.
2. Known singular configurations produce mu_1 or mu_2 near zero, and coincident-circle configurations produce a `margin` failure rather than an exception or an unreachable verdict.
3. Unreachable paths are rejected with the correct violation terms.
4. The penalty strictly dominates all feasible lengths under any accepted weight set.
5. Optimized feasible designs improve the objective relative to a declared feasible baseline, or the absence of improvement is explained.
6. Import, analysis, optimization, visualization, and export work end to end.

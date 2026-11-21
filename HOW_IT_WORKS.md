# How the five-bar leg optimizer works

**Package:** `five-bar` · **Version:** 0.2.0 · **Python:** >= 3.11 · **Dependencies:** numpy, scipy, matplotlib, PySide6

This document explains the software end to end. It covers what problem the code solves, how the geometry and kinematics are computed, how the search actually works, what each module contributes, and where the limits are.

It is not an API reference. For the signature of every function, read `PROJECT_OVERVIEW.md`. For the formal mathematical contract, read `spec.md` (core mechanism) and `leg_suite_spec.md` (walking cycle, actuators, clearance, comparison). Where this document and `spec.md` disagree, the code wins.

A reader who has never seen the repository should be able to read this document and then open any file in `src/five_bar/` and know what it is for.

---

## Contents

| Section | What it covers |
|---|---|
| [1. The problem](#1-the-problem) | The mechanism, the design variables, the objective, the constraints |
| [2. Where the code lives](#2-where-the-code-lives) | What ships, what is a test, what is a specification |
| [3. Architecture](#3-architecture) | The layer stack, the rules that hold it together, the module map |
| [4. The mathematical core](#4-the-mathematical-core) | Circles, forward and inverse kinematics, singularity margins, path evaluation, the penalty |
| [5. The optimizer](#5-the-optimizer) | Differential evolution, the objective it minimises, the two-verdict protocol |
| [6. The extended engine](#6-the-extended-engine) | Asymmetric links, rigid toe, ground guard, dual path, tolerance robustness |
| [7. The packaging engine](#7-the-packaging-engine) | The box, motor placement, envelope constraint, the 2-D search |
| [8. The leg engineering suite](#8-the-leg-engineering-suite) | Walking cycle, actuator sizing, 2.5D clearance, candidate comparison |
| [9. File formats](#9-file-formats) | Task path CSV, result JSON, motion CSV, candidate JSON |
| [10. The desktop application](#10-the-desktop-application) | The window, the panels, threading, live evaluation |
| [11. The test suite](#11-the-test-suite) | What is tested and why the tests are part of the design |
| [12. Changing things](#12-changing-things) | Where to make each kind of edit |
| [13. Honest limits](#13-honest-limits) | What the results do not establish |

---

## 1. The problem

### 1.1 The mechanism

A five-bar leg is a planar linkage with two ground pivots, four moving links, and five revolute joints. Two joints are actuated, three are passive.

```
        A ●────────────────● B          ground chassis, spacing d
         \                /             A = (0, 0), B = (d, 0)
          \ a            / a
           \            /
            ● E      F ●                knee joints
             \        /
              \ b  / b
               \  /
                ● P                      foot, the shared distal point
```

| Segment | Length | Angle | Role |
|---|---|---|---|
| A to E | `a` | `q1` | proximal link, left chain, actuated |
| E to P | `b` | `phi1` | distal link, passive |
| B to F | `a` | `q2` | proximal link, right chain, actuated |
| F to P | `b` | `phi2` | distal link, passive |

Everything is millimetres. Angles are radians internally and degrees at the boundaries. The foot normally operates below the chassis (`y < 0`), which is a drawing convention, not a feasibility rule.

### 1.2 The design vector and the objective

A candidate design is three numbers:

```
x = [d, a, b]
```

The objective is the total moving-link length:

```
L(x) = 2a + 2b
```

`L` is a size proxy. It is not a mass estimate, not a footprint, and not a cost.

### 1.3 The optimization problem

The software searches for the shortest linkage that can actually trace a prescribed foot path. Formally:

```
minimize   L(x) = 2a + 2b
subject to d in d_bounds,  a in a_bounds,  b in b_bounds
           reach      : every path point lies in the annulus each chain can sweep
           mode       : one working mode holds at every path point
           margin     : mu1 >= mu1_min and mu2 >= mu2_min at every valid point
           continuity : tracked joint angles do not jump more than max_step_deg
           limits     : q1, q2 inside the optional joint limits
           residual   : forward-kinematics reconstruction closes within tolerance
```

Every one of these is checked on a resampled path, not on the raw vertices. Section 4.5 explains how.

### 1.4 What the software does not model

No dynamics, no link inertia, no ground contact mechanics, no structural deformation, no backlash, no manufacturing tolerances inside the kinematics, no actuator selection logic, no balancing.

A result is a preliminary kinematic leg design. It does not establish load-bearing capacity, walking stability, or fabrication readiness.

---

## 2. Where the code lives

```
MECH project 2/
├── src/five_bar/          the software. This is what ships.
├── tests/                 the correctness gate. 351 pytest cases.
├── tasks/                 per-phase specifications with acceptance gates
├── scripts/               standalone terminal verification scripts
├── spec.md                the mathematical contract for the core mechanism
├── leg_suite_spec.md      the mathematical contract for the leg suite
├── PROJECT_OVERVIEW.md    API reference for every public symbol
├── implementation_design_review.md, proposal.md   design history
└── pyproject.toml         build config, dependencies, console script
```

`src/five_bar/` is the software. It is roughly 19,500 lines across 17 modules.

`tests/` is not part of the software. It never ships and the application never imports it. It is the gate that decides whether a change is allowed to land. Section 11 covers how it is organised.

The two `spec.md` files are the reason the codebase is as consistent as it is. They were written before the code and the code was written to match them. When you change a formula, change the spec in the same commit.

### 2.1 Module map

| Module | Lines | Responsibility | Qt? |
|---|---:|---|---|
| `types.py` | 516 | Frozen data contracts, mode and violation constants, validation | no |
| `kinematics.py` | 802 | Forward and inverse kinematics, circle solver, singularity margins | no |
| `evaluator.py` | 664 | Path resampling, branch tracking, violation terms, the penalty | no |
| `optimizer.py` | 274 | Differential evolution driver, multi-seed, two-verdict protocol | no |
| `packaging.py` | 1647 | Packaging box, motor placement, envelope checks, box-aware search | no |
| `extended.py` | 2127 | Asymmetric links, rigid toe, ground guard, dual path, tolerance robustness | no |
| `io.py` | 855 | Task path import, JSON and CSV export, JSON-safe coercion | no |
| `diagnostics.py` | 1455 | Matplotlib figures. Renders, never checks | no |
| `leg_types.py` | 848 | Frozen contracts for the leg suite | no |
| `gait.py` | 334 | Analytical walking cycle | no |
| `actuators.py` | 1079 | Quasi-static actuator requirement evaluation | no |
| `clearance.py` | 1611 | 2.5D physical clearance and hinge angles | no |
| `comparator.py` | 722 | Candidate design comparison and ranking | no |
| `leg_lab.py` | 1394 | The Robotic Leg Lab tab | yes |
| `app.py` | 5021 | The main desktop window | yes |
| `__main__.py` | 34 | Console entry point | yes |
| `__init__.py` | 115 | Public re-exports | no |

Only `app.py` and `leg_lab.py` import PySide6. `__main__.py` imports the application lazily, so `import five_bar` never pulls a GUI toolkit into a headless process. Everything else runs on a machine with no display.

---

## 3. Architecture

### 3.1 The layer stack

```
        ┌──────────────────────────────────────────────┐
        │  app.py          main window                 │
        │  leg_lab.py      Robotic Leg Lab tab         │   the only Qt-aware code
        │  __main__.py      entry point                 │
        └───────────────────┬──────────────────────────┘
                            │
      ┌─────────────────────┼──────────────────────┐
      │                     │                      │
┌─────▼─────────┐  ┌────────▼────────┐  ┌──────────▼───────┐
│ packaging.py  │  │  diagnostics.py  │  │      io.py       │
│ extended.py   │  │  Matplotlib      │  │  import · export │
│ comparator.py │  └────────┬─────────┘  └────────┬─────────┘
│ actuators.py  │           │                      │
│ clearance.py  │  ┌────────▼──────────────────────▼─────────┐
│ gait.py       │  │  optimizer.py · comparator.py            │
└─────┬─────────┘  │  differential evolution · ranking       │
      │            └───────────────┬─────────────────────────┘
┌─────▼────────────────────────────▼─────────────────────────┐
│  evaluator.py        resample · track · violations · penalty │
└─────┬──────────────────────────────────────────────────────┘
      │
┌─────▼────────────────────────────┐
│  kinematics.py   FK · IK · circles │
└─────┬────────────────────────────┘
      │
┌─────▼─────────────────────┐
│  types.py    frozen contracts │
└───────────────────────────┘
```

### 3.2 The five rules

These rules are what keep a project of this size coherent. They are enforced by review and by the test suite.

**The core is Qt-free.** `types.py`, `kinematics.py`, `evaluator.py`, `optimizer.py`, `packaging.py`, `extended.py`, `leg_types.py`, `gait.py`, `actuators.py`, `clearance.py`, and `comparator.py` import nothing from PySide6. This is what makes the whole computation headless and testable without a display.

**The GUI recomputes nothing.** Every number shown in `app.py` and `leg_lab.py` comes from a core module. The GUI's only numeric jobs are converting radians to degrees at its own boundary and interpolating between animation frames.

**The core never touches the global Matplotlib registry.** `diagnostics.py` builds bare `Figure` objects on an Agg canvas and returns them. `plt.show()` is never called, so a figure can be produced on a machine with no display.

**Radians inside, degrees outside.** The core works in radians in `(-pi, pi]`. Conversion happens exactly once, in `io.py` at the export boundary and in `app.py` at the display boundary. No exported key carries radians.

**Standard JSON only.** NaN and Infinity are not JSON values. `io.py` converts every non-finite float to `null` and serializes with `allow_nan=False`, so every file it writes parses with the stock `json` module.

### 3.3 What each layer is allowed to know

A layer may import from any layer below it and from nothing above it. Two edges do not fit the simple stack and both are deliberate:

- `io.py` imports `packaging.py` because the JSON exporter emits a `packaging` section.
- `packaging.py` and `extended.py` import the private `_seed_keyword()` from `optimizer.py` rather than duplicating a SciPy version probe.

---

## 4. The mathematical core

This section is the software's actual reasoning. Everything in it is vectorised over the whole path, so a design is scored in one pass rather than sample by sample.

### 4.1 Two circles

Every geometric decision in the system reduces to intersecting two circles. Let `L` be the centre distance and `r0`, `r1` the radii. Each query resolves to exactly one of six cases:

| Condition | Case | Result |
|---|---|---|
| `L <= TOL` and `abs(r0 - r1) <= TOL` | coincident | infinitely many intersections, raise `DegenerateGeometryError` |
| `L <= TOL` and `abs(r0 - r1) > TOL` | disjoint | no roots |
| `abs(L - (r0 + r1)) <= TOL` | external tangent | one root at `c0 + r0*e` |
| `L > TOL` and `abs(L - abs(r0 - r1)) <= TOL` | internal tangent | one root at `c0 + r0*e` if `r0 > r1`, else `c0 - r0*e` |
| `L > r0 + r1` or `L < abs(r0 - r1)` | disjoint | no roots |
| otherwise | ordinary | two roots at `c0 + x*e +/- h*n` |

with

```
e = (c1 - c0) / L
x = (L^2 + r0^2 - r1^2) / (2L)
h = sqrt(max(r0^2 - x^2, 0))
n = (-e_y, e_x)          the left normal of e
```

`TOL = 1e-9` millimetres governs every coincidence test in the system.

The order of the tests matters. Equal radii with `L <= TOL` are coincident, never internally tangent, because `abs(r0 - r1) = 0` means the internal-tangency condition would need `L = 0`, and the coincident case preempts it.

A coincident pair has infinitely many intersections, which no fixed-shape array can hold. `kinematics.circle_intersections` raises instead of returning an empty array, because an empty array would report "unreachable" for a configuration that is actually indeterminate. The evaluator catches this and marks the sample invalid, which turns into a `margin` failure rather than a `reach` failure.

### 4.2 Forward kinematics

Given the actuated angles `q = [q1, q2]`:

```
E = A + a * [cos(q1), sin(q1)]
F = B + a * [cos(q2), sin(q2)]
```

The foot `P` is the intersection of the two circles of radius `b` centred at `E` and `F`. There are at most two roots, symmetric about the line `EF`.

Each root carries a branch label:

```
sigma_FK = sign( ((F - E) x (P - E))_z )
```

where the 2D cross product is `(u x v)_z = u_x*v_y - u_y*v_x`. A positive value means `P` lies counter-clockwise of the directed line `E` to `F`. For `E = (0,0)`, `F = (1,0)`, `b = 1`, the upper root `(0.5, +sqrt(3)/2)` carries `+1` and the lower root carries `-1`.

When `abs(E - F) = 2b` the circles are externally tangent and the foot has a single root at the midpoint of `EF`. Its cross product is exactly zero, so the convention assigns `+1`.

The solver never picks a root on its own. `forward_kinematics` returns every root with its label and leaves selection to the caller. When the requested branch is absent, `selected_index` is `-1` and `p` is `None`.

### 4.3 Inverse kinematics and the working modes

Given a target foot position `P`, the solver works backwards. The left knee `E` lies on the intersection of `circle(A, a)` and `circle(P, b)`. The right knee `F` lies on the intersection of `circle(B, a)` and `circle(P, b)`. Each chain yields zero, one, or two knees, so there are at most four joint candidates in total.

Each chain's knee carries a branch sign:

```
sigma_i = sign( ((P - H_i) x (K_i - H_i))_z )
```

with `H_L = A`, `K_L = E`, `H_R = B`, `K_R = F`. A positive value means the knee lies counter-clockwise of the directed line from the base pivot to the foot. The four supported modes:

| Name | `(sigma_L, sigma_R)` | Geometric meaning |
|---|---|---|
| O (outward) | `(-1, +1)` | both knees point away from the chassis midline |
| X | `(+1, -1)` | both knees point toward the chassis midline |
| `<<` | `(-1, -1)` | left knee outward, right knee inward |
| `>>` | `(+1, +1)` | left knee inward, right knee outward |

The two roots of a chain lie on opposite sides of the line from the base pivot to the foot, so they carry opposite signs. A fixed mode therefore selects exactly one candidate per sample, and the tracking rule needs no tie-break. This is why the evaluator tracks a mode instead of picking the nearest configuration.

**The signed closed-form solver.** The production path does not use the general circle solver. With `e = (P - H)/L`, `n = (-e_y, e_x)`, `x = (a^2 - b^2 + L^2)/(2L)`, and `h = sqrt(max(0, a^2 - x^2))`:

```
K = H + x*e + sigma*h*n
```

The `sigma*h*n` term is the requested working-mode sign, so one call produces the knee for a given mode directly. `kinematics.chain_knees` applies this to all `N` path samples at once.

**Tangent chains.** A chain is tangent when its circles touch, that is `abs(P - H_i) = a + b` or `abs(P - H_i) = abs(a - b)`. The chain then has a single knee whose sign is mathematically undefined. The convention assigns `+1`, which has two consequences: a tangent chain still produces a valid configuration in a mode requiring `+1` on that chain, and it produces no configuration at all in a mode requiring `-1`. The evaluator reports the second case as a `mode` violation.

### 4.4 Differential kinematics and the two singularity margins

Differentiate the two loop-closure constraints `abs(P - E)^2 = b^2` and `abs(P - F)^2 = b^2`:

```
E_dot = a * q1_dot * [-sin(q1), cos(q1)]
F_dot = a * q2_dot * [-sin(q2), cos(q2)]
```

Define the unit distal-link directions `u1 = (P - E)/b` with angle `phi1`, and `u2 = (P - F)/b` with angle `phi2`. Dividing each constraint by `b` gives

```
u1 . P_dot = a * sin(phi1 - q1) * q1_dot
u2 . P_dot = a * sin(phi2 - q2) * q2_dot
```

so

```
A(q, x) * P_dot = B(q, x) * q_dot

A = [ u1^T ]                  (2x2, dimensionless, rows are unit vectors)
    [ u2^T ]

B = a * [ sin(phi1 - q1)    0           ]   (2x2)
        [ 0                 sin(phi2 - q2) ]
```

Normalise `B` by the proximal length, `B_tilde = B / a`, which is dimensionless with entries in `[-1, 1]`.

**Type-1 margin, the inverse-kinematics boundary.** The IK for a chain becomes singular when its two circles are tangent, that is when `A`, `E`, `P` are collinear, which is when `sin(phi_i - q_i) = 0`. Because `B_tilde` is diagonal, its smallest singular value is

```
mu_1 = sigma_min(B_tilde) = min( abs(sin(phi1 - q1)), abs(sin(phi2 - q2)) )
```

**Type-2 margin, the forward-kinematics parallel case.** The FK becomes singular when the two distal links are parallel, that is when `E`, `F`, `P` are collinear. The two FK roots then coincide and `A` loses rank:

```
mu_2 = abs(det(A)) = abs(sin(phi2 - phi1))
```

Both margins lie in `[0, 1]`, and larger is safer. The raw `det(A)` and `det(B)` are logged for audit.

One trap worth naming: for the unit-row matrix `A`, `sigma_min(A) = sqrt(1 - abs(cos(phi2 - phi1))) = sqrt(2) * abs(sin((phi2 - phi1)/2))`. That is not `abs(det(A))`. The specification uses `mu_2 = abs(det(A))`, and `sigma_min(A)` must never be substituted for it.

**Determinant scaling.** `B = a * B_tilde` scales every entry of a 2x2 matrix, so the determinant scales by `a` squared:

```
det(B) = a^2 * det(B_tilde)
```

For `a = 90` and `det(B_tilde) = -0.04908755674313799`, `det(B) = -397.6092096194177`.

### 4.5 Path evaluation: resample, track, validate

`evaluator.evaluate_design` turns a design and a path into a verdict in one vectorised pass.

**Resampling.** The input polyline is first stripped of vertices closer than `TOL` to their predecessor. The total arc length `L` is computed, including the closing segment for a cyclic path. If `L < TOL` the path is degenerate and the evaluator returns an infeasible verdict with reason `degenerate`, without raising.

Samples are placed at uniform arc length `h = sample_spacing_mm` (5 mm by default):

- An open path places samples at `0, h, 2h, ...` up to `floor(L/h)*h`, then appends the exact endpoint when the last grid position falls short. The endpoint is always present. A 205 mm line at 10 mm spacing therefore yields 22 samples: 21 grid positions plus the endpoint at 205.
- A closed path places samples at `0, h, 2h, ...` strictly below `L`. The first point is never duplicated at the end.

That endpoint rule matters. Without it the final 5 mm of a path would never be examined, and an unreachable or singular endpoint would stay invisible at every sampling density.

**Tracking.** At each sample the evaluator solves the requested mode, then reconstructs the pose forward and compares. The forward branch is not assumed from the inverse mode. It is computed from the tracked geometry:

```
sigma_FK* = sign( ((F - E) x (P_target - E))_z )
```

with `+1` assigned at exact collinearity. The evaluator then picks the FK root whose label equals `sigma_FK*` and measures the residual against the target. Neither inverse sign is substituted for this value.

**Validity.** A sample is valid when the requested mode exists there and the forward reconstruction produced a root. Float arrays hold NaN at invalid samples. Every observed minimum, residual, and step is computed over valid samples and valid adjacent pairs only. When no sample is valid the design is infeasible, because the violation terms already recorded why.

**Continuity.** Between adjacent valid samples:

```
step_k = max over j in {1, 2} of abs(angle_diff(q[k+1, j], q[k, j]))
```

A closed path also charges the `N-1` to `0` step. `angle_diff` computes `atan2(sin(a - b), cos(a - b))`, so it is the true signed difference regardless of how many revolutions a joint made.

**Joint limits.** Optional limits on `q1` and `q2` are checked against the wrapped angles in `(-pi, pi]`, so a limit near `+/-pi` means the same thing regardless of the joint's history. The passive distal joints are unbounded.

### 4.6 The eight violation terms and the penalty

A feasible candidate returns its length. An infeasible one returns a partitioned penalty:

```
P(x) = (L_max + 1000.0) + sum_k w_k * violation_k + 0.01 * (2a + 2b)
```

where `L_max = 2*a_max + 2*b_max` comes from the bounds in `EvalConfig`. With the default bounds `L_max = 640 mm`.

The penalty always wins. Any feasible design has `a <= a_max` and `b <= b_max`, so `L(x) <= L_max < P(x)`. No infeasible candidate can ever beat a feasible one, whatever weights are configured. The `0.01 * (2a + 2b)` term breaks ties among infeasible candidates in favour of shorter designs, and is small relative to the weights.

The eight terms, all non-negative, all recorded separately:

| Term | Definition | Unit | Default weight |
|---|---|---|---:|
| `bounds` | `sum` over `d, a, b` of `max(0, lo - x) + max(0, x - hi)` | mm | 1000 |
| `reach` | `sum` over samples and chains of the excess beyond the reachable annulus: `max(0, abs(P - H_i) - (a+b) - TOL) + max(0, abs(a-b) - abs(P - H_i) - TOL)` | mm | 1000 |
| `margin` | `sum` over valid samples of `max(0, mu1_min - mu1) + max(0, mu2_min - mu2)`, plus `(mu1_min + mu2_min)` for each degenerate sample | dimensionless | 1000 |
| `limits` | `sum` over valid samples and joints of `max(0, q_min - q) + max(0, q - q_max)` | rad | 100 |
| `mode` | count of samples where the requested mode is unavailable | count | 10 |
| `residual` | `sum` over valid samples of the excess of the FK and loop residuals above their tolerances | mm | 1000 |
| `continuity` | `sum` over valid adjacent pairs of `max(0, step_rad - max_step_rad)` | rad | 500 |
| `degenerate` | `1.0` for a zero-length path, plus the count of samples with coincident circles | count | 1000 |

A residual passes when it is at or below its tolerance. Only the excess is charged.

A degenerate sample is invalid with `mu1 = mu2 = 0`, so it fails the margin thresholds by their full amount, which is why the `margin` term charges `(mu1_min + mu2_min)` for each one. A degenerate sample is never reported as unreachable.

The `reach`, `margin`, `limits`, `residual`, and `continuity` terms are continuous in `x` within a tracked region. The `mode` and `degenerate` counts are integer-valued and change only at branch boundaries, which are measure-zero in `x` space. No term is a flat cliff, which is what lets a gradient-free search make progress.

`EvalConfig` rejects any weight set with a missing key, an extra key, a non-finite value, or a negative value. A negative weight would let an infeasible candidate outscore a feasible one.

---

## 5. The optimizer

### 5.1 What differential evolution is

Differential evolution is a stochastic search for the minimum of a function that needs no gradient. It keeps a population of candidate vectors inside the bounds and improves it generation by generation.

Each generation, for every member of the population, the algorithm picks three other members `r1`, `r2`, `r3` at random and builds a **mutant**:

```
v = x_r1 + F * (x_r2 - x_r3)
```

`F` is the mutation scale, between 0.5 and 1 by default. The mutant is a difference of two population members scaled by `F`, offset by a third. This is the "differential" in the name: the search directions come from the spread of the population rather than from a derivative.

The mutant is then **recombined** with the original member. With probability `CR` (0.7 by default) each coordinate comes from the mutant, otherwise from the original, and at least one coordinate is forced from the mutant so the offspring is never a copy.

The result is **selected**: if the offspring scores better than the member it replaces, the member is replaced. Otherwise the member survives unchanged. The search ends after a generation budget or when the population stops improving.

The properties that make it a good fit here: it needs only function evaluations, it handles discontinuous objectives, it works well with a handful of variables, and it is trivially parallelisable.

### 5.2 The objective it minimises

The function handed to the optimiser is one call to the evaluator:

```
objective(candidate) -> float
    report = evaluate_design(MechanismParams(*candidate), path, config)
    return report.objective
```

`report.objective` is the length `2a + 2b` when the design is feasible and the partitioned penalty otherwise. Because the penalty always exceeds `L_max`, and every feasible design is at most `L_max`, the optimiser is effectively searching for the shortest feasible design while the penalty gives it a direction to follow when it is not yet feasible.

That direction is what makes the search work. Without it, the objective would be flat over the whole infeasible region and the population would drift randomly. With it, a design that is only slightly outside the feasible set scores better than one that is far outside, so the population concentrates toward the feasible boundary.

### 5.3 How it is wired

`optimizer.optimize_design` runs one SciPy `differential_evolution` per seed:

```python
differential_evolution(
    objective,
    bounds=[d_bounds, a_bounds, b_bounds],
    maxiter=max_iterations,
    popsize=population_size,
    tol=tolerance,
    polish=False,
    **{seed_keyword: seed},
)
```

Details that matter:

- **The population is `population_size` times the number of variables.** With three variables and `popsize=12` (the GUI default) there are 36 individuals. SciPy's `popsize` is a multiplier, not a head count.
- **The initial population is a Latin hypercube** (SciPy's default), so the starting candidates cover the bounds evenly rather than clustering.
- **`polish=False`.** SciPy's optional final step runs a local gradient method on the best point. The objective here has a cliff at the feasible boundary, where the value drops by at least 1000 in one step, so a gradient method would walk off the feasible set. The local refinement is skipped for that reason.
- **The seed keyword is probed, not assumed.** SciPy 1.15 renamed `rng` to `seed`. `optimizer._seed_keyword()` inspects the signature and picks whichever exists, so the same code runs on either release.
- **Each seed is a separate run, not a restart.** The results of all seeds are compared afterwards.

The seeds come from the GUI as `tuple(range(seeds_spin.value()))`, so two seeds means seed 0 and seed 1.

### 5.4 Two verdicts: coarse and dense

A run reports two independent verdicts for the selected design:

- `found_feasible`: the design passed at the optimisation sampling density.
- `verified_feasible`: the same design passed at `verify_density_factor` times denser sampling.

`verify_density_factor` defaults to 5, so the verification spacing is `sample_spacing_mm / 5`, that is 1 mm instead of 5 mm. `success` is true only when both hold.

The second check is not redundant. A design can pass at 5 mm spacing and fail at 1 mm, because the finer grid finds a sample between the coarse ones where the mechanism is singular or out of reach. A real run of the built-in 12 mm square cycle, three seeds and 120 generations each, shows exactly that:

```
coarse (5 mm)   mu1_min = 0.05000   mu2_min = 0.14285   -> feasible
dense  (1 mm)   mu1_min = 0.05000   mu2_min = 0.02166   -> margin and reach violations
```

The `mu2` margin collapses from 0.143 to 0.022 between the two densities, well below the 0.05 threshold. The coarse grid simply had no sample near the singular configuration. Both reports are kept on the result so the application can show why a design failed.

The dense pass also protects against an endpoint that only becomes unreachable at the very end of a path. It is the reason the resampler guarantees the exact endpoint is present.

### 5.5 When nothing is feasible

If no seed finds a feasible design, the run still returns a usable result. The lowest-penalty infeasible design is kept, together with its full `PathEvalReport`, and `found_feasible` is false. The application can then export the rejection reasons, the violation breakdown, and the sampled data, so the designer can see *why* the search failed rather than being told "no solution".

### 5.6 Comparing against a baseline

`optimize_design` accepts an optional `baseline` design. It is evaluated with the same evaluator and path, so the comparison is apples to apples. The result records `baseline_x`, `baseline_objective`, and

```
improvement = baseline_objective - objective
```

Positive means the optimiser found shorter links. Negative means it did worse than the baseline, and the code says so rather than hiding it. A baseline that does not itself satisfy the path is reported with its penalty, so the comparison cannot look like a success.

### 5.7 The three engines

There are three search entry points, and the GUI picks exactly one based on which options are enabled:

| Engine | Entry point | Search space | Extra constraints |
|---|---|---|---|
| Core | `optimizer.optimize_design` | `[d, a, b]` | none |
| Packaging | `packaging.optimize_packaged_design` | `[a, b]`, or `[d, a, b]` when the motor may slide | envelope containment in the box |
| Extended | `extended.optimize_extended_design` | `[d, a, b]` or `[d, a_l, b_l, a_r, b_r]` | envelope, ground guard, dual path, optional tolerance robustness |

Sections 6 and 7 describe the last two.

### 5.8 A complete run

For reference, this is what the core engine does on the built-in closed 12 mm square cycle with the default configuration, two seeds and 30 generations each:

```
baseline  d = 120, a = 90, b = 60   ->  feasible, L = 300.0 mm,  mu1_min = 0.669, mu2_min = 0.685
optimised d =  89.7, a = 118.1, b = 21.4  ->  found_feasible, L = 279.1 mm,  verified_feasible = false
evaluations 2232 in 1.0 s, improvement over baseline 20.9 mm
```

Both seeds found a feasible design at the coarse density, at 279.16 mm and 279.13 mm respectively. Neither survived the dense verification. The run reports `success = false` even though it beat the baseline on length, because the two facts are kept separate: the optimiser found a shorter design, and that design failed the dense check. `found_feasible` is true and `verified_feasible` is false, and the result object carries both.

---

## 6. The extended engine

`extended.py` generalises the symmetric five-bar into a more realistic leg. It is still one headless module with the same shape as the core: parameters, an evaluator, a robustness check, and an optimiser.

### 6.1 What it adds

**Asymmetric link lengths.** The left chain carries `a_l, b_l` and the right chain `a_r, b_r`. The objective becomes `a_l + b_l + a_r + b_r + toe_length_mm`.

**A rigid toe.** A triangle of length `toe_length_mm` at `toe_angle_deg` is welded to the left distal shin. The inverse kinematics therefore works backwards from the toe tip `T`:

```
delta      = radians(toe_angle_deg)
b_eff      = hypot(b_l + toe_length_mm*cos(delta), toe_length_mm*sin(delta))
alpha_ext  = atan2(toe_length_mm*sin(delta), b_l + toe_length_mm*cos(delta))
```

The left chain is solved for the knee `E` with radius `b_eff`, the shin direction is recovered as `phi1 = psi1 - alpha_ext`, and the foot `P` follows at distance `b_l` from the knee.

**A knee ground-strike guard.** The knees may never drop below the active end effector. The violation term charges the overshoot of each knee below `min(foot_y, toe_y) + clearance`.

**A dual path.** One linkage has to satisfy a flat walking path and an elevated stair path in the same working mode. The violations of both paths are summed, the rejection reasons are unioned, and the observed margins are the minimum over the two paths.

**Fabrication-tolerance robustness.** The design is re-checked at the corners of a `+/-tol_mm` box around the link lengths. This is deterministic corner enumeration, not Monte Carlo: 4 corners for a symmetric design, 16 for an asymmetric one. Each corner is fully re-evaluated. A corner that raises (because it leaves the valid design space) counts as failed. The report gives `tol_pass_ratio`, `tol_worst_margin`, and `is_robust`.

**Three objective modes**, which change what the optimiser minimises. With `margin = min(obs_mu1_min, obs_mu2_min)` clamped to `[0, 1]`:

| Mode | Objective | Effect |
|---|---|---|
| `size` | `L` | shortest links only |
| `balanced` | `L + 150*(1 - margin)` | pays for singularity margin |
| `robust` | `500*(1 - margin) + 0.05*L` | margin dominates, length barely matters |

### 6.2 Its penalty

The extended penalty uses the same structure with two extra terms:

```
floor   = L_max_ext + 2000
penalty = floor + sum_k w_k * v_k + 1000*v_envelope + 1000*v_ground + 0.01*length
```

The floor is `a_hi + b_hi + a_hi + b_hi + toe_length_mm + 2000`, which is 2640 mm for the default configuration. The two extra terms have weight 1000 each.

One rule worth knowing: if a violation term comes out non-finite it is replaced by `1e9`. A design is never accepted on the strength of an undefined term.

### 6.3 How it searches

Same machinery as the core, with two differences that matter:

**Candidates are scored at the verification density**, not the optimisation density. The ordinary sampling can miss the critical samples of a path altogether, and a design that only holds at that sampling is not a valid answer.

**The tracker keeps the top 8 candidates.** The single best candidate is often razor-thin against the feasible-set boundary, so the winner is the first kept candidate that survives a repeated dense verification. This costs a little memory and buys a lot of robustness against a lucky-but-fragile optimum.

---

## 7. The packaging engine

`packaging.py` answers a different question: not "what is the shortest leg", but "what is the shortest leg that fits in this box with the motors mounted here".

### 7.1 The box and the mount

The packaging box has its own frame. Its origin is the bottom-left corner of the box, `+X` points right and `+Y` up, and it spans `[0, W] x [0, H]`. A wall clearance `c` carves a forbidden margin off every side, so the safe inner envelope is `[c, W-c] x [c, H-c]`.

The motor mount places the two base pivots. Pivot A is the chassis origin, `+X` points from A toward B, and `d = abs(B - A)`. The two frames are related by a rigid transform, and `packaging.py` owns it:

```
world_to_local(points, mount)   box frame -> chassis frame
local_to_world(points, mount)   chassis frame -> box frame
```

### 7.2 The envelope check

The envelope violation is the summed overshoot of every tracked point beyond the safe envelope:

```
overshoot = sum over points of ( max(0, c - x) + max(0, x - (W-c)) + max(0, c - y) + max(0, y - (H-c)) )
```

The tracked points are the motor pivots A and B, both knees, the reconstructed foot, and the target path points.

The check is per-sample, not a swept volume. Between-sample excursions are only caught by the denser verification pass.

### 7.3 The search

With the motors fixed, `d` is not a search variable. The search is two-dimensional over `[a, b]`, and the `d` bounds are widened to contain the mounted spacing rather than narrowed, so a user-placed motor position is never rejected by a stale bound. With the "slide motor B" option enabled, the search becomes three-dimensional over `[d, a, b]`, with the `d` bounds intersected with the range of spacings that keep both pivots inside the box.

Everything else matches the core engine: one differential evolution run per seed, candidates scored at the verification density, top 8 kept, winner chosen by surviving dense verification.

---

## 8. The leg engineering suite

Four headless modules plus a GUI tab, specified in `leg_suite_spec.md`. They answer questions the core optimiser does not: can the leg actually walk, can the motors drive it, does it hit itself, and which of several candidates is best.

The four modules exchange frozen dataclasses defined in `leg_types.py`. All of them are Qt-free.

### 8.1 The walking cycle (`gait.py`)

`generate_walking_cycle` produces a closed cycle of foot positions with exact analytical velocities and accelerations. It does not derive joint trajectories; the inverse kinematics inside the actuator and clearance modules does that.

**The time grid.** With `N` samples over a period `T`, `dt = T/N` and `t_k = k*dt`. The stance and swing split uses exact rational arithmetic:

```
n_stance = ceil(Fraction(str(duty_factor)) * N)
```

This avoids the classic binary-float error, where `N=200` and `duty_factor=0.55` would put the liftoff sample on the wrong side of the boundary.

**Stance.** With `sigma = t/Tst`:

```
x = xc + S/2 - S*sigma
y = -H
x_dot = -S/Tst,  y_dot = 0,  x_ddot = y_ddot = 0
```

Phases are `early_stance` for `sigma < 1/3`, `mid_stance` for `1/3 <= sigma < 2/3`, `late_stance` above that.

**Swing, velocity-matched profile.** With `tau = (t - Tst)/Tsw` and `r = Tsw/Tst`:

```
Q  = 10tau^3 - 15tau^4 + 6tau^5
Q' = 30tau^2 - 60tau^3 + 30tau^4
Q'' = 60tau - 180tau^2 + 120tau^3

f  = (1+r)*Q - r*tau
f' = (1+r)*Q' - r
f'' = (1+r)*Q''

x = xc - S/2 + S*f
x_dot = S/Tsw * f'
x_ddot = S/Tsw^2 * f''
y = -H + h*sin(pi*tau)^2
y_dot = h*pi/Tsw * sin(2*pi*tau)
y_ddot = 2*h*pi^2/Tsw^2 * cos(2*pi*tau)
```

At both swing boundaries `x_dot = -S/Tst`, `y_dot = 0`, and `x_ddot = 0`, so position and velocity are continuous through liftoff, touchdown, and the periodic wrap. Vertical acceleration is discontinuous, so the profile is C1 and not C2. The cycle carries a warning saying so.

**Swing, cycloid profile.** Same vertical lift, with `f = tau - sin(2*pi*tau)/(2*pi)`. The horizontal stays inside the stance interval, but its endpoint velocity is zero, so it does not match the stance velocity. The cycle carries a warning naming that boundary velocity step.

### 8.2 Actuator requirements (`actuators.py`)

This module checks whether a given motor can drive the leg through the cycle.

**The Jacobian.** At each sample the toe-tip matrices are assembled. With `w = (T - E)/b_eff`, `n_toe = (-sin(phi_l + delta), cos(phi_l + delta))`, and `kappa = toe_length_mm * (u_r . n_toe) / b_eff`:

```
A_T = [ w^T                        ]
      [ u_r^T - kappa * n_w^T      ]

B_T = [ a_l*sin(psi_l - q_l),           0      ]
      [ -kappa*a_l*cos(psi_l - q_l), a_r*sin(phi_r - q_r) ]
```

At `toe_length_mm = 0` these reduce exactly to the foot-hinge matrices of the core. The velocity and Jacobian come from direct solves, never a pseudo-inverse:

```
q_dot = solve(B_T, A_T @ v_mm_s)          rad/s
J_m   = 1e-3 * solve(A_T, B_T)            m/rad
tau   = -J_m.T @ F_GRF                   N*m
```

The `1e-3` factor is mandatory. `A_T^-1 B_T` maps radians to millimetres, and omitting the factor produces N*mm and inflates the torque by a thousand.

**The load cases.** `AssumedLoadCase` carries a stance ground reaction force, a swing force, and a static flag. Two constructors are built in:

```
standing_4_leg(M)          stance = (0, M*g/4),            swing = (0, 0),  static
trot_2_leg(M, Fx, dFy)     stance = (Fx, M*g/2 + dFy),     swing = (0, 0),  not static
```

with `g = 9.80665 m/s^2`. These are assumed static or quasi-static foot loads, not dynamic walking-force predictions.

**The available torque envelope.** At a given speed `omega`, the module takes the minimum over whichever of these bounds the datasheet supplies:

```
stall_torque_nm
peak_torque_nm
droop(omega) = stall_torque_nm * max(0, 1 - omega/no_load_speed_rad_s)
```

So a stall-only datasheet bounds the torque at the stall value, a peak-only datasheet at the peak value, and a datasheet with both bounds it at the smaller of the two. With stall and no-load speed it bounds it at the droop curve. When neither stall nor peak is known, no peak-torque verdict is available at all.

A motor passes when `abs(tau) <= available(abs(q_dot))` at every sample, in both the motoring and the braking quadrant. Regenerative braking is not modelled. The torque and the speed are always taken from the same sample, never combined across samples.

**The checks.** Speed limit, instantaneous torque at speed, RMS continuous torque, and, for static load cases, the static holding torque:

```
tau_rms    = sqrt((1/N) * sum_k tau_k^2)         over the full cycle
tau_static = max over stance samples of abs(tau_k)
```

The RMS sum covers the whole cycle including the zero-torque swing samples. Duty factor is not applied a second time.

**The verdict.** The vocabulary is closed: `pass`, `not_verified`, `fail`. A complete datasheet has all five fields (stall, peak, continuous, no-load speed, max operating speed). The truth table:

| Condition, in order | Verdict |
|---|---|
| any cycle sample is unreachable, ambiguous, residual-exceeding, degenerate, or singular | `fail`, with `status="kinematically_infeasible"` |
| any specified speed, torque, RMS, or static limit is exceeded | `fail` |
| no known limit failed but a required datasheet field is missing | `not_verified` |
| every required field is present and every check passes | `pass` |

Missing data never converts a known failure into `not_verified`. A stall-only datasheet can never produce `pass`, but it can still prove that the motor is too weak.

**What is not modelled.** There is no link inertia, no impact, no motor rotor torque, no mass model, no material, no gearbox ratio, and no safety-factor parameter. The only conservatism is the two-quadrant envelope and the exclusion of dynamics. These three limits are written into `ACTUATOR_ASSUMPTIONS` and carried on every report, and the GUI shows them without opening an export file.

### 8.3 Physical clearance (`clearance.py`)

This module answers "does the leg hit itself".

**The parts.** The caller supplies dimensions and Z spans, never placements. The module derives the canonical parts from that list: four link capsules (`prox_L`, `dist_L`, `prox_R`, `dist_R`), an optional `toe` capsule, the foot pad, two motor cans, a chassis bracket box, and optional bolt heads and spacers. Every part carries its own Z span.

**The Z activation rule.** Two parts can only collide if they are close enough in Z:

```
axial_gap = max(z1_min - z2_max, z2_min - z1_max, 0)
```

The XY pair is evaluated when `axial_gap <= axial_clearance_mm` (0.5 mm by default) and skipped only when the gap is strictly greater.

**The metric.** Each primitive pair gets an analytic signed distance in the XY plane:

| Pair | Metric |
|---|---|
| capsule to capsule | `segment_distance(c1, c2) - r1 - r2` |
| circle to circle | `abs(center2 - center1) - r1 - r2` |
| capsule to circle | `point_segment_distance(circle_center, seg) - r_caps - r_circle` |
| circle to box | `signed_distance_point_box(center) - r_circle` |
| capsule to box | `min over the segment of signed_distance_point_box(p) - r_caps` |

The capsule-to-box minimum is found by a 65-sample scan along the centreline to bracket the minimum, then 80 iterations of golden-section refinement, because the signed distance is not smooth in the segment parameter.

**The verdict.** A pair passes when its metric is at or above `min_clearance_mm` (0.5 mm by default). Three findings distinguish the failure modes:

- `body_collision`: the metric is negative and the Z spans overlap. This is a real interpenetration.
- `axial_margin_failure`: the metric is negative but the Z spans do not overlap. This is a projection or axial-margin failure, explicitly not a claim of proven 3D interpenetration.
- `clearance_below_minimum`: the metric is non-negative but below the required clearance.

**Hinge folding angles.** Six hinges are checked: A, B, E, F, P, and `P_toe_R` when a toe exists. Each angle is the smaller included angle between two rays leaving the hinge, computed as `atan2(abs(cross), dot)` for numerical stability. Each must be at least `min_hinge_angle_rad` (5 degrees by default). A hinge failure affects the verdict but does not change the body-only minimum clearance.

**Exclusions.** Pinned and welded interfaces are excluded from the pair loop: a proximal and its own distal link, the two distal links at the shared foot, the bracket against the motors and the proximal links, and each bolt and spacer against the links pinned at the same joint. The exclusion never propagates to unrelated hardware. The pair list is derived from the canonical part list and these interface rules; there is no separately maintained list of minima.

**The edge case.** When no pair is Z-active at all, the body minimum is `math.inf`, the pair identity and witnesses are `None`, a `no_active_pairs` finding is recorded, and the report passes only if every hinge check passed. An infinite minimum is honest here, not a placeholder.

### 8.4 Candidate comparison (`comparator.py`)

`compare_candidate_designs` evaluates a matrix of candidate designs against a set of evaluation scenarios.

Each design/scenario pair is one **cell**. For each cell the comparator generates the walking cycle, evaluates the extended kinematics, evaluates the actuator requirements on that same cycle, and evaluates the physical clearance on that same cycle. One shared cycle per cell means the actuator and clearance numbers always describe the same motion.

**Working mode consistency.** The candidate's `eval_config.mode` is authoritative. If a scenario names a different explicit mode, the comparison raises rather than measuring a cell in two modes at once.

**Cell verdicts.**

| Condition | Cell verdict |
|---|---|
| kinematics infeasible, actuator `fail`, or clearance fails | `fail` |
| no failure but the actuator verdict is `not_verified` | `not_verified` |
| kinematics and clearance pass and every actuator case passes | `pass` |

**Design tiers** aggregate the cells with `fail > not_verified > pass`. One failed scenario makes the whole design `fail`.

**Metrics.** Total length is `a_l + b_l + a_r + b_r + toe_length_mm`. The worst actuator utilisation is the largest finite ratio among speed utilisation, torque-at-speed utilisation, and continuous utilisation, across every load case and both joints. The actuator margin is `max(0, 1 - worst_utilisation)`, the un-utilised fraction of the most loaded motor.

**Ranking.** Only designs whose every cell passes are ranked. The ranking key selects the primary order, and ties always break by shorter total length, then by name:

| Key | Primary order |
|---|---|
| `total_length` | ascending total length |
| `actuator_margin` | descending worst-cell actuator margin |
| `clearance` | descending worst-cell body clearance |

Ranking by clearance additionally requires a finite measured clearance in every cell, and raises rather than ranking on missing data.

**Trade-offs.** There is no Pareto front and no weighted score. The three objectives collapse into one lexicographic ordering. The multi-objective information is surfaced descriptively instead: for each longer passing design and each shorter passing design, a `TradeOffReason` is emitted when the longer design improves worst-cell actuator margin or minimum body clearance. The message states the cost and the measured benefit, for example:

```
Balanced DE is 14.2 mm longer than Min-Size DE but improves minimum body clearance
from 0.8 mm to 5.4 mm and reduces worst actuator utilization from 96.0% to 71.0%
across 3 scenarios.
```

### 8.5 The Robotic Leg Lab (`leg_lab.py`)

The Lab is the GUI for the suite. It is a candidate comparison browser, not a simulator and not a design-space explorer. It holds no equations of its own and runs no optimiser.

It builds candidates from a form, imports them from JSON, or receives them from the Optimizer tab through a single signal. It then generates a gait, evaluates actuators, evaluates clearance, and compares the candidate list in one matrix. The comparison runs on a worker thread so the window stays responsive.

---

## 9. File formats

`io.py` is the only module that writes files.

### 9.1 Task path CSV (input)

One point per line, exactly two comma-separated numbers, `x,y` in millimetres in the chassis frame:

```
44.4,-121.2
54.0,-124.0
```

A first row whose cells are all non-numeric is treated as a header and skipped. Every other row must hold exactly two finite numbers, and a malformed row raises an error naming the file and the line number. At least two points are required. The file carries no closed flag; the GUI decides whether to treat it as cyclic.

### 9.2 Result JSON (output)

`export_json` writes the design, the objective, both verdicts, the feasibility flag, the rejection reasons, the violation terms, the runtime, the reconstruction residuals, the per-seed summary, the per-sample tracked joint angles and foot positions, and optionally the packaging and extended sections.

Top-level keys include `schema` (currently `"five-bar/optimization-result/1"`), `design`, `design_vector`, `length_mm`, `objective`, `penalty`, `feasible`, `found_feasible`, `verified_feasible`, `success`, `rejection_reasons`, `violations`, `runtime_s`, `n_evaluations`, `max_fk_residual`, `max_loop_residual`, `obs_mu1_min`, `obs_mu2_min`, `max_step_deg`, `boundary_step_deg`, `n_samples`, `n_valid`, `angle_unit`, `seeds`, `seed_summary`, `baseline`, `improvement`, `q1_deg`, `q2_deg`, and `samples`.

Each `samples` entry holds `index`, `progress`, `q1_deg`, `q2_deg`, `foot_x_mm`, `foot_y_mm`, `target_x_mm`, `target_y_mm`, `mu1`, `mu2`, `valid`, and `sigma_fk`.

Every non-finite float becomes `null`, and the file is written with `allow_nan=False`. It always parses with the stock `json` module.

### 9.3 Motion CSV (output)

One row per sample:

```
progress,q1_deg,q2_deg,foot_x_mm,foot_y_mm,mu1,mu2
```

Extended reports add `toe_x_mm,toe_y_mm`. `progress` is the normalised cumulative arc length along the resampled path, reaching 1 on the last sample. Numbers are written with `repr(float)`, so the CSV round-trips exactly.

### 9.4 Candidate JSON (input, for the Lab)

A hand-authored file that `io.py` does not read. Either a bare list or `{"candidates": [...]}`:

```json
{"candidates": [
  {"name": "Baseline",
   "params": {"d": 120, "a_l": 90, "b_l": 60, "a_r": 90, "b_r": 60,
              "toe_length_mm": 0, "toe_angle_deg": 0},
   "eval_config": {"mode": [-1, 1]}}
]}
```

The `a_l`/`b_l` keys fall back to `a`/`b`. A mount and a box are optional, but if one is present the other must be too, and `params.d` must match the mount spacing.

Do not confuse this schema with the result JSON. There are two JSON formats in this project and only one of them is machine-written.

---

## 10. The desktop application

`app.py` builds one window with two workspace tabs.

### 10.1 Layout

```
QMainWindow
└─ workspace_tabs
   ├─ "Optimizer"
   │  ├─ sidebar
   │  │  ├─ "Box && Paths"       task path, packaging box, canvas editor
   │  │  ├─ "Linkage && Toe"     design, advanced leg, bounds
   │  │  ├─ "Optimize && Export" robustness and gait, optimisation, export
   │  │  └─ status group
   │  └─ plot_tabs
   │     ├─ Mechanism   ├─ Margins   ├─ Violations
   │     ├─ Comparison  └─ Animation
   └─ "Robotic Leg Lab"
```

### 10.2 The canvas editor

The canvas has five modes: view and pan, place motors by dragging, draw by clicking waypoints, draw freehand by dragging, and move an existing path. Freehand strokes are resampled at a fixed arc-length spacing of 3 mm so the vertex density does not depend on how fast the mouse moved, and mouse jitter below 1 mm is discarded.

### 10.3 Live evaluation

Any change to the design, the advanced leg, the robustness options, the sampling spacing, the smoothing level, or the target path triggers a single-shot 30 ms timer that re-runs the analysis and refreshes the verdict, the plots, the animation, and the dimension card. The Analyse button is therefore a convenience rather than a requirement.

### 10.4 Threading

The optimiser runs on a worker thread. `OptimizeWorker` picks exactly one of the three engines, emits `finished` or `failed`, and owns no widgets. A second click while a run is in progress is ignored, and closing the window quits the thread, waits ten seconds, and detaches it if it will not stop.

There is no progress bar and no per-generation callback. The status text moves from "optimizing ..." to a two-line summary: the verdict on the first line, the objective, evaluation count, and runtime on the second.

### 10.5 What is not displayed

The per-seed results live on the result object but the GUI never renders them. There is no convergence history and no objective-versus-evaluation plot; the "Comparison" tab shows the baseline against the current design, not a trace of the search. The GUI uses labels and Matplotlib figures throughout, with no data tables.

---

## 11. The test suite

351 pytest cases across 16 files, roughly 10,000 lines. They are the gate, and they are organised to match the modules.

| File | Covers |
|---|---|
| `test_kinematics.py` | circle classification, forward and inverse kinematics, margins, branch signs |
| `test_evaluator.py` | resampling, tracking, each violation term, the penalty ordering |
| `test_optimizer.py` | the search, the two verdicts, the failure path, the baseline comparison |
| `test_io.py` | path import, JSON and CSV export, JSON-safe coercion |
| `test_packaging.py` | the box, the mount, the envelope, the packaging search |
| `test_extended.py` | asymmetric links, the toe, the ground guard, dual paths, tolerance corners |
| `test_gait.py` | the time grid, the stance and swing profiles, the boundary warnings |
| `test_actuators.py` | the Jacobian, the torque envelope, the verdict truth table |
| `test_clearance.py` | the pair metrics, the Z activation, the hinge angles, the witnesses |
| `test_comparator.py` | the cell verdicts, the tiers, the ranking, the trade-offs |
| `test_diagnostics.py` | figure construction |
| `test_leg_lab.py`, `test_app*.py` | the GUI, marked `gui` so they need a display |

Run them with:

```bash
pytest                                   # everything
QT_QPA_PLATFORM=offscreen pytest         # on a headless box
pytest -m "not gui"                      # skip the GUI suite
```

The tests encode the specification. When a formula is wrong, the fix is to the code and the spec together, and the test that catches it stays.

---

## 12. Changing things

| To change | Edit | Also update |
|---|---|---|
| A formula in the core kinematics | `kinematics.py` | `spec.md`, then `test_kinematics.py` |
| The objective or a violation term | `evaluator.py`, `types.py` | `spec.md` section 7, `test_evaluator.py` |
| A default bound, threshold, or weight | `types.py` (`EvalConfig`, `DEFAULT_VIOLATION_WEIGHTS`) | `test_evaluator.py` |
| The search budget or the two-verdict protocol | `optimizer.py` | `spec.md` section 9, `test_optimizer.py` |
| The gait equations | `gait.py` | `leg_suite_spec.md` section 5, `test_gait.py` |
| The torque model or the verdict rules | `actuators.py` | `leg_suite_spec.md` section 7, `test_actuators.py` |
| The clearance metric or the pair policy | `clearance.py` | `leg_suite_spec.md` section 8, `test_clearance.py` |
| The ranking or the trade-off text | `comparator.py` | `leg_suite_spec.md` section 9, `test_comparator.py` |
| An export format | `io.py` | `test_io.py` |
| The GUI layout | `app.py`, `leg_lab.py` | nothing, but keep the core free of Qt |

Two habits keep this working. Change the specification and the code in the same commit, so the two never disagree silently. And keep the core Qt-free, so every change can be tested on a headless machine.

---

## 13. Honest limits

These are the constraints the software itself documents, on every report it produces and in the GUI without needing an export file.

**The actuator check assumes quasi-static loads.** The ground reaction forces are assumed static or quasi-static. They are not dynamic walking-force predictions. Link inertia, impact, and motor rotor torque are excluded.

**The torque-speed envelope is conservative.** The same positive torque allowance applies in the braking quadrant, and regenerative braking is not modelled.

**The clearance metric is a 2.5D signed distance.** It is not a full 3D Euclidean distance. A negative metric with non-overlapping Z spans is an axial-margin failure, not a claim of proven 3D interpenetration.

**The gait profiles are C1, not C2.** Position and velocity are continuous through the stance and swing transitions. Acceleration is not.

**No global optimality is claimed.** Differential evolution is a stochastic search. The reported design is the best one that run found.

**The objective is a size proxy.** `L = 2a + 2b` is total moving-link length. It is not mass, not footprint, and not cost.

**A design that passes the coarse sampling may fail the dense one.** This is why `success` requires both verdicts. Check `verified_feasible` before believing a result.

**The clearance and actuator modules each re-derive the pose independently.** They implement the same gate twice, with different determinant formulations. That duplication is a known cost of the module split, not an accident.

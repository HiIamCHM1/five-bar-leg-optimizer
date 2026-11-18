# Five-Bar Dimensional Optimizer — Software Reference

**Package:** `five-bar` · **Version:** 0.2.0 · **Python:** >= 3.11 · **Build:** hatchling
**Repository:** `MECH project 2` · **Branch:** `main` · **Tag:** `v2.0-packaging-canvas`
**Status at time of writing:** 187 automated tests pass (`pytest -q`), headless pipeline runs end to end.

**Audience.** Anyone — a new engineer, a reviewer, or an AI agent — who must understand, run, modify, or extend this software without prior context. Every module, every function, every parameter, and every cross-module relationship is documented here.

---

## 0. How to read this document

This file is the single hand-off artifact. It is organized so that a reader with different needs can enter at different points:

| If you want to… | Read |
|---|---|
| Run the software in the next 5 minutes | [§1 Quick start](#1-quick-start) |
| Understand what problem the software solves | [§2 What the software does](#2-what-the-software-does) |
| Know which file to open for a given job | [§3 Repository map](#3-repository-map) |
| Understand the module graph and the rules that constrain it | [§4 Architecture](#4-architecture) |
| Avoid unit/angle/branch-sign mistakes | [§5 Conventions](#5-conventions) |
| Check a formula before changing code | [§6 Mathematical core](#6-mathematical-core) |
| Look up a specific function's signature | [§7 Module reference](#7-module-reference) |
| Understand how data flows end to end | [§8 Data-flow walkthroughs](#8-data-flow-walkthroughs) |
| Change a threshold, bound, or weight | [§9 Configuration reference](#9-configuration-reference) |
| Extend the system safely | [§10 Extension points](#10-extension-points) |
| Run or add tests | [§11 Testing](#11-testing) |

**Conventions used throughout this document:**

- **Signature** lines are reproduced from the source, including type hints and defaults.
- **Parameters** are listed one per bullet with type, meaning, and valid range where constrained.
- **Returns** always states the type and what the value means.
- **Raises** is present only where the source actually raises.
- **Notes** capture behaviour a caller must know that is not obvious from the name — the traps.
- Names prefixed with a single underscore (e.g. `_evaluate`) are module-private by convention. They are documented because they hold the real algorithms, but nothing outside the module should import them.

**Sourcing.** Every statement here was read out of the source at the commit tagged `v2.0-packaging-canvas`. Where the code and `spec.md` disagree, the code wins and the discrepancy is called out explicitly in [§13](#13-known-limitations-and-divergences-from-specmd).

---

## 1. Quick start

### 1.1 Requirements

- Python 3.11 or newer
- Runtime dependencies: `numpy>=1.26`, `scipy>=1.11`, `matplotlib>=3.8`, `PySide6>=6.6`
- Dev dependency: `pytest>=8.0`

### 1.2 Install

The package uses a `src/` layout with a hatchling build backend.

```bash
# Editable install for development
pip install -e ".[dev]"

# Or plain install
pip install .
```

An editable install writes a `_editable_impl_five_bar.pth` file into site-packages that puts the `src/` directory on `sys.path`. That is why `import five_bar` resolves to `src/five_bar/` without a virtualenv or `PYTHONPATH` juggling.

### 1.3 Run the desktop application

```bash
five-bar                       # console script (defined in pyproject.toml)
python -m five_bar             # equivalent module entry point
```

Both routes land in `five_bar.__main__:main`, which lazily imports the GUI so that `import five_bar` never pulls a GUI toolkit into a headless process.

```bash
five-bar --path trajectory.csv          # load a task path at startup
five-bar --path trajectory.csv --closed # load it as a cyclic path
five-bar --version                     # print "five-bar 0.2.0" and exit
```

### 1.4 Run the headless pipeline

The entire computation core works without a display. A minimal end-to-end session:

```python
from five_bar.types import EvalConfig, MechanismParams
from five_bar.io import sample_paths, export_json, export_csv
from five_bar.evaluator import evaluate_design
from five_bar.optimizer import optimize_design

path  = sample_paths()[0]                  # "square-12mm", a closed 12 mm square cycle
config = EvalConfig()                      # defaults; see §9

# Analyze one candidate design
report = evaluate_design(MechanismParams(d=120.0, a=90.0, b=90.0), path, config)
print(report.feasible, report.rejection_reasons, report.length)

# Search for shorter links
result = optimize_design(path, config, seeds=(0, 1), max_iterations=50)
print(result.success, result.x, result.objective)

# Export
export_json(result, "out.json")
export_csv(result, "out.csv")
```

### 1.5 Run the tests

```bash
pytest                                  # all 187 tests
QT_QPA_PLATFORM=offscreen pytest        # required for the GUI-marked tests on a headless box
pytest tests/test_kinematics.py -v       # one module
pytest -m "not gui"                     # skip the GUI suite
```

Pytest options are set in `pyproject.toml`: `testpaths = ["tests"]`, `pythonpath = ["src"]`, `addopts = "-q"`, and a `gui` marker for tests that need a live `QApplication`.

### 1.6 Run the Task 05 packaging verification script

```bash
python scripts/verify_task05.py
```

Prints four scenarios with real numbers and exits non-zero if any fails.

---

## 2. What the software does

### 2.1 The problem

A five-bar leg is a planar linkage with two ground pivots, four moving links, and five revolute joints. Two of the joints are actuated; the other three are passive. A designer given a prescribed foot trajectory must choose the link dimensions so that the leg can actually trace that trajectory — and, subject to that, so the leg is as small as possible.

This software automates that choice.

**Input:** an ordered list of 2D foot positions (the task path), in millimetres, relative to the chassis.
**Output:** the link dimensions `d` (base pivot spacing), `a` (proximal link length), `b` (distal link length); the two motor-angle sequences that trace the path; and an auditable feasibility verdict.

### 2.2 The mechanism model

```
      A ●──────────────● B          ground chassis, spacing d
       \             /              A = (0,0), B = (d,0)
        \ a         / a
         \         /
          ● E     F ●               knee joints
           \     /
            \ b / b
             \ /
              ● P                     foot (the shared distal point)
```

| Segment | Length | Angle | Notes |
|---|---|---|---|
| A → E | `a` | `q1` | proximal, left chain, actuated |
| B → F | `a` | `q2` | proximal, right chain, actuated |
| E → P | `b` | `phi1` | distal, passive |
| F → P | `b` | `phi2` | distal, passive |

The design vector is **x = [d, a, b]**. The objective is the total moving-link length **L(x) = 2a + 2b**, used as a size proxy — explicitly *not* a footprint or mass estimate.

### 2.3 The optimization problem

Minimize `L(x) = 2a + 2b` subject to:

1. **Reachability** — the foot path lies inside the annulus each chain can sweep.
2. **Mode continuity** — the leg tracks one working mode (see §5.4) without jumping branches.
3. **Singularity margins** — `mu1 >= mu1_min` and `mu2 >= mu2_min` at every valid sample.
4. **Geometric bounds** — `d`, `a`, `b` inside the configured intervals.
5. **Joint limits** (optional) — `q1`, `q2` inside `[q_min, q_max]`.
6. **Numerical residuals** — FK reconstruction and loop closure within tolerance.
7. **Envelope containment** (packaging mode only) — every joint and target point inside the packaging box.

Infeasible candidates are not rejected outright. They receive a **partitioned penalty** that is guaranteed to exceed every feasible length, so the search always has a gradient to follow. See §6.5.

### 2.4 What it deliberately does not do

No dynamics, loads, torque, balance, ground contact, actuator sizing, structural deformation, backlash, collision checking, manufacturing tolerances, or hardware control. A result is a *preliminary kinematic leg design*. It does not establish load-bearing capacity, walking stability, safety, or fabrication readiness.

---

## 3. Repository map

### 3.1 Source — the subject of this document

| File | Lines | Purpose |
|---|---:|---|
| `src/five_bar/types.py` | 516 | Frozen data contracts: `MechanismParams`, `TaskPath`, `EvalConfig`, `KinematicsResult`, `PathEvalReport`, `OptimizationResult`. Plus the mode / violation / weight constants. No logic beyond validation. |
| `src/five_bar/kinematics.py` | 802 | Forward and inverse kinematics, the two-circle solver, the vectorized chain solver, and the singularity margins. The numerical heart of the core. |
| `src/five_bar/evaluator.py` | 664 | Path resampling, branch tracking, per-sample validity, the eight violation terms, and the infeasibility penalty. Turns a design + a path into a verdict. |
| `src/five_bar/optimizer.py` | 274 | SciPy `differential_evolution` driver over the design bounds, multi-seed, with the coarse-vs-dense two-verdict protocol. |
| `src/five_bar/packaging.py` | 1388 | Packaging box geometry, chassis motor placement, rigid box↔chassis transforms, envelope checks, path smoothing, and the packaging-aware optimizer. Added by Task 05. |
| `src/five_bar/io.py` | 738 | Task-path import from CSV, built-in example paths, JSON export, CSV motion export, and the JSON-safe value coercion. |
| `src/five_bar/diagnostics.py` | 722 | Matplotlib figures: mechanism, margins, comparison, penalties, packaging box. Agg canvas only — never touches the pyplot registry. |
| `src/five_bar/app.py` | 1676+ | The PySide6 desktop application: window, panels, interactive canvas, animation playback, off-thread optimization. |
| `src/five_bar/__init__.py` | 38 | Package marker. Re-exports the public types and constants; sets `__version__ = "0.2.0"`. |
| `src/five_bar/__main__.py` | 34 | Console entry point. Lazily imports the GUI so headless imports stay clean. |

### 3.2 Everything else — one line each

| File | Purpose |
|---|---|
| `pyproject.toml` | Build config, dependencies, console script, pytest settings. |
| `spec.md` | The mathematical specification this code implements: conventions, circles, FK/IK, margins, penalty, optimization. The authority for formulas; §6 condenses it. |
| `proposal.md` | The original project proposal: problem choice, scope, methods, validation criteria, development plan. |
| `implementation_design_review.md` | A design review of the proposed architecture. |
| `task5.md` | The Task 05 specification: packaging box, motor placement, envelope penalty, interactive drawing, smoothing, and the 14 acceptance gates. |
| `tasks/task_01..04_*.md` | Per-phase specifications with the exact API and the acceptance gates for each phase. |
| `tests/test_*.py` | 187 pytest gates. See §11. |
| `scripts/verify_task05.py` | Standalone terminal verification of the Task 05 behaviours against real numbers. |
| `skills/` | Agent working notes used while building the project (writing standards, design review checklists). Not imported by any code. |
| `v1.html` | A standalone HTML visual mock-up of the packaging canvas ("Sidebar Visual X-Ray"). A design artifact, not part of the application. |
| `.gitignore`, `.gitattributes` | Repository hygiene. |

---

## 4. Architecture

### 4.1 The layering

Dependencies point strictly downward. Nothing in a lower layer imports anything above it.

```
              ┌─────────────────────────────────────────┐
              │  app.py            (PySide6 GUI)         │  ← the only Qt-aware module
              │  __main__.py        (entry point)         │
              └───────────────┬─────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
┌───────▼────────┐  ┌────────▼─────────┐  ┌────────▼─────────┐
│ packaging.py   │  │  diagnostics.py   │  │      io.py        │
│ box · mount    │  │  Matplotlib figs  │  │  import · export  │
│ envelope · opt │  └────────┬─────────┘  └────────┬─────────┘
└───────┬────────┘           │                     │
        │                    │                     │
        └──────────┬─────────┴──────────┬──────────┘
                   │                    │
        ┌──────────▼─────────┐  ┌───────▼──────────┐
        │   optimizer.py     │  │   evaluator.py   │
        │  differential_evol │  │  resample·track  │
        └──────────┬─────────┘  │  violations·pen. │
                   │            └───────┬──────────┘
        ┌──────────▼────────────────────▼──────────┐
        │              kinematics.py                │
        │   FK · IK · circles · singularity margins │
        └──────────────────┬───────────────────────┘
                           │
                ┌──────────▼──────────┐
                │      types.py       │  ← frozen data contracts, no logic
                └─────────────────────┘
```

### 4.2 The hard rules

**Rule 1 — the core is Qt-free.** `types.py`, `kinematics.py`, `evaluator.py`, `optimizer.py`, and `packaging.py` contain **zero Qt imports**. This is what makes the whole computation headless and testable without a display. `io.py` and `diagnostics.py` are also Qt-free, though `diagnostics.py` does import Matplotlib.

**Rule 2 — the GUI recomputes nothing.** Every number shown in `app.py` comes from the core. The GUI's only numeric jobs are the radians→degrees conversion at its own boundary and the interpolation between animation frames.

**Rule 3 — the core never touches the global Matplotlib registry.** `diagnostics.py` builds bare `Figure` objects on an Agg canvas and returns them. `plt.show()` is never called. A figure can be produced on a machine with no display.

**Rule 4 — radians inside, degrees outside.** The core is radians in `(-pi, pi]`. The conversion happens exactly once, in `io.py` at the export boundary and in `app.py` at the display boundary. No exported key and no label carries radians.

**Rule 5 — standard JSON only.** NaN and Infinity are not JSON values. `io.py` converts every non-finite float to `null` and serializes with `allow_nan=False`, so any file it writes parses with the stock `json` module.

### 4.3 A dependency map in graph form

```mermaid
graph TD
  types[types.py]
  kin[kinematics.py]
  ev[evaluator.py]
  opt[optimizer.py]
  pkg[packaging.py]
  io[io.py]
  diag[diagnostics.py]
  app[app.py]
  main[__main__.py]
  init[__init__.py]

  init --> types
  main --> app
  kin --> types
  ev --> types
  ev --> kin
  opt --> types
  opt --> ev
  pkg --> types
  pkg --> ev
  pkg --> opt
  pkg --> kin
  io --> types
  io --> pkg
  diag --> types
  diag --> kin
  diag --> io
  diag --> pkg
  app --> types
  app --> kin
  app --> ev
  app --> opt
  app --> pkg
  app --> io
  app --> diag
```

Two arrows are worth noting because they are not part of the simple layering:

- `io.py → packaging.py` — the JSON exporter needs `PackagingBox` / `MotorMount` / `PackagedReport` to emit the `"packaging"` section.
- `packaging.py → optimizer.py` — the packaging optimizer reuses `_seed_keyword()`, the small SciPy-version probe, rather than duplicating it.

---

## 5. Conventions

Getting these wrong is the fastest way to produce plausible-looking wrong numbers. Read this section before touching any formula.

### 5.1 Units

**Everything is millimetres.** There is no unit field anywhere in the codebase. Angles are radians internally and degrees at the boundaries. Do not mix.

### 5.2 The chassis frame

- Right-handed 2D frame. `+X` points from pivot A to pivot B, `+Y` points up.
- Base pivot `A = (0, 0)`, base pivot `B = (d, 0)`, with `d > 0`.
- The foot normally operates in `y < 0` (below the chassis). **This is a nominal convention, not a feasibility rule.** The evaluator does not reject a path for having `y >= 0`, and no violation term covers it. The built-in examples and the animation assume it.

The **packaging box** uses a *different* frame: origin `(0,0)` at the bottom-left corner of the box, `+X` right, `+Y` up, spanning `[0, W] x [0, H]`. The two frames are related by a rigid transform; `packaging.py` owns that transform and nothing else converts between them.

### 5.3 Angles

- Counter-clockwise positive from `+X`.
- Internal representation: radians in the **half-open** interval `(-pi, pi]`.
- An exact `-pi` maps to `+pi`. Both `wrap_to_pi()` and `angle_diff()` enforce this, so the interval holds for every output.
- Step differences between consecutive angles use `atan2(sin(dq), cos(dq))`, never a naive subtraction.
- `PathEvalReport.q` holds the **unwrapped** tracked angles (continuous along the path); `PathEvalReport.q_wrapped` holds the same angles folded into `(-pi, pi]`. Joint limits and the continuity metric use the wrapped form.

### 5.4 Working modes and branch signs

A **mode** is the pair `(sigma_L, sigma_R)`, where for chain *i*:

```
sigma_i = sign( ((P - H_i) x (K_i - H_i))_z )
```

`H_i` is the chain's base pivot, `K_i` its knee, `P` the foot. A positive value means the knee lies on the counter-clockwise side of the directed line from the base pivot to the foot.

| Mode | `(sigma_L, sigma_R)` | Meaning |
|---|---|---|
| `MODE_O` = `(-1, +1)` | outward | both knees point away from the chassis midline — **the default** |
| `MODE_X` = `(+1, -1)` | crossed | both knees point toward the chassis midline |
| `MODE_LEFT_LEFT` = `(-1, -1)` | ‹‹ | left knee outward, right knee inward |
| `MODE_RIGHT_RIGHT` = `(+1, +1)` | ›› | left knee inward, right knee outward |

A fixed mode selects exactly **one** IK candidate per sample — the two roots of a chain lie on opposite sides of the base-to-foot line and therefore carry opposite signs. That is why the evaluator tracks a mode instead of picking the nearest configuration: there is never a tie to break.

**The separate FK branch sign.** `sigma_FK = sign( ((F - E) x (P - E))_z )`, +1 when the foot is counter-clockwise of the directed line E→F. The IK mode does **not** determine `sigma_FK`. The evaluator derives it from the tracked geometry, never by substituting an IK sign. See §7.2 `forward_kinematics`.

**Tangent convention.** When a chain is exactly tangent, the cross product is zero and the sign is undefined. The convention assigns `+1`. Consequences, both tested:
- A tangent chain still produces a valid configuration in a mode requiring `+1` on that chain.
- A tangent chain produces **no** configuration in a mode requiring `-1` on that chain. The evaluator reports that as a `mode` failure.

### 5.5 The single tolerance

One tolerance governs every geometric decision:

```python
TOL = 1e-9
```

It is expressed in millimetres for lengths and radians for angles, and it appears in exactly three places: the circle-classification table, the path dedup rule, and the continuity threshold. There is no second, competing epsilon.

### 5.6 The violation vocabulary

A closed set of exactly eight codes, defined once in `types.VIOLATION_KEYS`:

```
bounds · continuity · degenerate · limits · margin · mode · reach · residual
```

Packaging mode adds a ninth, `"envelope"`, contributed by `packaging.py`.
---

## 6. Mathematical core

A condensed version of `spec.md` — enough to check a formula without opening the specification, not a substitute for it. §7 documents the code that implements these.

### 6.1 The two-circle solver

Every geometric decision in the system reduces to intersecting two circles. Let `L = |c1 - c0|` be the center distance and `r0`, `r1` the radii. Every query resolves to exactly one case:

| Condition | Case | Result |
|---|---|---|
| `L <= TOL` and `|r0 - r1| <= TOL` | coincident | Infinitely many intersections. **Raise `DegenerateGeometryError`.** |
| `L <= TOL` and `|r0 - r1| > TOL` | disjoint | No roots. |
| `|L - (r0 + r1)| <= TOL` | external tangent | One root at `c0 + r0*e`, where `e = (c1 - c0)/L`. |
| `L > TOL` and `|L - |r0 - r1|| <= TOL` | internal tangent | One root at `c0 + r0*e` when `r0 > r1`, at `c0 - r0*e` when `r1 > r0`. |
| `L > r0 + r1` or `L < |r0 - r1|` | disjoint | No roots. |
| otherwise | ordinary | Two roots at `c0 + x*e ± h*n`. |

```
x = (L^2 + r0^2 - r1^2) / (2L)
h = sqrt(max(r0^2 - x^2, 0))
n = (-e_y, e_x)          # the left normal of e
```

**The order of the tests matters.** Equal radii with `L <= TOL` are *coincident*, never internally tangent: `|r0 - r1| = 0`, so the internal-tangency condition would need `L = 0` and the coincident case preempts it.

### 6.2 Forward kinematics

Given `q = [q1, q2]` and `params = (d, a, b)`:

```
E = A + a * [cos(q1), sin(q1)]
F = B + a * [cos(q2), sin(q2)]
```

`P` is the intersection of the two circles of radius `b` centred at `E` and `F`. There are at most two roots, symmetric about the line `EF`.

**The branch indicator.** For each root:

```
sigma_FK = sign( ((F - E) x (P - E))_z )      # (u x v)_z = u_x*v_y - u_y*v_x
```

`sigma_FK` is in `{-1, +1}`. A positive value means `P` lies on the counter-clockwise side of the directed line `E -> F`.

The absolute orientation, for `E = (0,0)`, `F = (1,0)`, `b = 1`: the upper root `(0.5, +sqrt(3)/2)` carries `sigma_FK = +1`, the lower root `(0.5, -sqrt(3)/2)` carries `-1`. **Any implementation that flips this convention fails the Task 01 orientation gate.**

**Tangency.** When `|E - F| = 2b` exactly, the two distal circles are externally tangent and the foot has a single root at the midpoint of `EF`. That root's cross product is zero, so its sign is undefined — the convention assigns `sigma_FK = +1`, matching the IK tangent convention.

### 6.3 Inverse kinematics and the working mode

Given a target foot position `P`, find `q1` and `q2`.

- The left chain's knee `E` lies on the intersection of `circle(A, a)` and `circle(P, b)`.
- The right chain's knee `F` lies on the intersection of `circle(B, a)` and `circle(P, b)`.

Each chain yields zero, one, or two knees, so the **total candidate count is at most four**.

**The mode indicator.** For each chain `i` in `{L, R}`, with `H_L = A`, `K_L = E`, `H_R = B`, `K_R = F`:

```
sigma_i = sign( ((P - H_i) x (K_i - H_i))_z )
```

A positive value means the knee lies on the counter-clockwise side of the directed line `H_i -> P`. The four supported modes:

| Name | `(sigma_L, sigma_R)` | Geometric meaning |
|---|---|---|
| O (outward) | `(-1, +1)` | Both knees point away from the chassis midline |
| X | `(+1, -1)` | Both knees point toward the chassis midline |
| << | `(-1, -1)` | Left knee outward, right knee inward |
| >> | `(+1, +1)` | Left knee inward, right knee outward |

**Mode uniqueness.** The two IK roots of a chain lie on opposite sides of the line from the chain's base pivot to the foot, so they carry opposite signs. A fixed mode therefore selects exactly one candidate per sample, and the tracking rule needs no tie-break. **This is why the evaluator tracks a mode rather than choosing the nearest configuration.**

**The signed closed-form solver.** The production path does not use the general circle solver. With `e = (P - H)/L`, `n = (-e_y, e_x)`, `x = (a^2 - b^2 + L^2)/(2L)`, and `h = sqrt(max(0, a^2 - x^2))`:

```
K = H + x*e + sigma*h*n
```

The `sigma*h*n` term *is* the requested working-mode sign. This is `kinematics.chain_knees`, vectorized over all `N` samples.

### 6.4 Differential kinematics and the singularity margins

Differentiate the loop-closure constraints:

```
|P - E|^2 = b^2   ->   (P - E) . P_dot = (P - E) . E_dot
|P - F|^2 = b^2   ->   (P - F) . P_dot = (P - F) . F_dot

E_dot = a * q1_dot * [-sin(q1), cos(q1)]
F_dot = a * q2_dot * [-sin(q2), cos(q2)]
```

Define the unit distal-link directions `u1 = (P - E)/b` (angle `phi1`) and `u2 = (P - F)/b` (angle `phi2`). Dividing each constraint by `b` gives `u1 . P_dot = a * sin(phi1 - q1) * q1_dot` and `u2 . P_dot = a * sin(phi2 - q2) * q2_dot`, so:

```
A(q, x) * P_dot = B(q, x) * q_dot

A = [ u1^T ]              (2 x 2, dimensionless, rows are unit vectors)
    [ u2^T ]

B = a * [ sin(phi1 - q1)    0           ]   (2 x 2)
        [ 0                 sin(phi2 - q2) ]
```

Normalize `B` by the proximal length: `B_tilde = B / a`, which is dimensionless with entries in `[-1, 1]`.

**Type-1 margin (IK boundary).** The IK for chain `i` becomes singular when its two circles are tangent — when `A`, `E`, `P` are collinear, i.e. when `sin(phi_i - q_i) = 0`. Because `B_tilde` is diagonal, its smallest singular value is:

```
mu_1 = sigma_min(B_tilde) = min( |sin(phi1 - q1)|, |sin(phi2 - q2)| )
```

`mu_1` is in `[0, 1]`. A larger value is safer.

**Type-2 margin (FK parallel).** The FK becomes singular when the two distal links are parallel — when `E`, `F`, `P` are collinear. The two FK roots coincide and `A` loses rank:

```
mu_2 = |det(A)| = |sin(phi2 - phi1)|
```

`mu_2` is in `[0, 1]`. The raw `det(A)` and `det(B)` are also logged, for auditability.

**A trap worth naming.** `sigma_min(A) = sqrt(1 - |cos(phi2 - phi1)|) = sqrt(2) * |sin((phi2 - phi1)/2)|` for the unit-row matrix `A`. **This is not equal to `|det(A)|`.** The spec uses `mu_2 = |det(A)|`; `sigma_min(A)` may be logged separately but must never be substituted for `mu_2`.

**Determinant scaling.** `B = a * B_tilde` scales every entry of a 2×2 matrix, so the determinant scales by `a` **squared**:

```
det(B) = a^2 * det(B_tilde)          # not a * det(B_tilde)
```

For `a = 90` and `det(B_tilde) = -0.04908755674313799`, `det(B) = -397.6092096194177`.

**Thresholds.** A candidate is feasible only if, at every valid sample, `mu_1 >= EvalConfig.mu1_min` and `mu_2 >= EvalConfig.mu2_min`. The selected design is re-evaluated at `verify_density_factor` times denser sampling.

### 6.5 The infeasibility penalty

A feasible candidate returns the total moving-link length:

```
L(x) = 2*a + 2*b
```

An infeasible candidate returns:

```
P(x) = (L_max + 1000.0) + sum_k w_k * violation_k + 0.01 * (2*a + 2*b)
```

where `L_max = 2*a_max + 2*b_max` comes from the bounds in `EvalConfig`.

**Why the penalty always wins.** Any feasible design has `a <= a_max` and `b <= b_max`, so `L(x) <= L_max < P(x)`. **No infeasible candidate can beat a feasible one.** The `0.01 * (2a + 2b)` term breaks ties among infeasible candidates in favour of shorter designs, and is small relative to the violation weights.

**The eight violation terms.** All are recorded separately in `PathEvalReport.violations` and all are non-negative:

| Term | Definition | Unit | Default weight |
|---|---|---|---|
| `bounds` | `sum` over `d, a, b` of `max(0, lo - x_i) + max(0, x_i - hi)` | mm | 1000.0 |
| `reach` | `sum` over samples and chains of `max(0, |P - H_i| - (a+b) - TOL) + max(0, |a-b| - |P - H_i| - TOL)` | mm | 1000.0 |
| `margin` | `sum` over valid samples of `max(0, mu1_min - mu1_k) + max(0, mu2_min - mu2_k)`, **plus `(mu1_min + mu2_min)` for each degenerate sample** | dimensionless | 1000.0 |
| `limits` | `sum` over valid samples and joints of `max(0, q_min - q_j) + max(0, q_j - q_max)`, on the wrapped angles | rad | 100.0 |
| `mode` | count of samples where the requested mode is unavailable | count | 10.0 |
| `residual` | `sum` over valid samples of the excess of the FK and loop residuals above their tolerances | mm | 1000.0 |
| `continuity` | `sum` over valid adjacent pairs, including the closed-path boundary pair, of `max(0, step_rad - max_step_rad)` | rad | 500.0 |
| `degenerate` | `1.0` for a zero-length path, plus the count of samples with coincident circles | count | 1000.0 |

**The degenerate-sample rule.** A degenerate sample is invalid with `mu1 = mu2 = 0`, so it fails the margin thresholds by their full amount — which is why the `margin` term charges `(mu1_min + mu2_min)` for each one. A degenerate sample is **never** reported as unreachable.

**Continuity of the objective.** The `reach`, `margin`, `limits`, `residual`, and `continuity` terms are continuous in `x` within a tracked region. The `mode` and `degenerate` counts are integer-valued and change only at branch boundaries, which are measure-zero in `x`-space. **No term is a flat cliff.**

---

## 7. Module reference

This is the bulk of the document. Each module gets: its role, its constants, every public symbol with full parameter and return documentation, and its private helpers.

---

### 7.1 `src/five_bar/types.py` — Frozen data contracts

**Role.** The vocabulary of the whole system. Every other module communicates through these types. The file holds no algorithms — only field definitions, constants, and validation — but it is where the contract is enforced, so a malformed configuration fails at construction rather than deep inside a search.

**Import surface.** `from .types import ...` — the module is Qt-free and NumPy-only.

#### Constants

| Name | Value | Meaning |
|---|---|---|
| `MODE_O` | `(-1, +1)` | Outward mode. Both knees away from the chassis midline. The default target. |
| `MODE_X` | `(+1, -1)` | Crossed mode. Both knees toward the midline. |
| `MODE_LEFT_LEFT` | `(-1, -1)` | Left knee outward, right knee inward. |
| `MODE_RIGHT_RIGHT` | `(+1, +1)` | Left knee inward, right knee outward. |
| `WORKING_MODES` | `(MODE_O, MODE_X, MODE_LEFT_LEFT, MODE_RIGHT_RIGHT)` | Every legal mode tuple, in that order. `EvalConfig` rejects any mode outside this set. |
| `VIOLATION_KEYS` | `('bounds', 'continuity', 'degenerate', 'limits', 'margin', 'mode', 'reach', 'residual')` | The closed vocabulary of violation terms. Eight codes. |
| `DEFAULT_VIOLATION_WEIGHTS` | see below | Default penalty weights. |

Default weights:

```python
{
    'bounds': 1000.0,
    'continuity': 500.0,
    'degenerate': 1000.0,
    'limits': 100.0,
    'margin': 1000.0,
    'mode': 10.0,
    'reach': 1000.0,
    'residual': 1000.0,
}
```

**Notes.** All weights are finite and non-negative. A negative weight would let an infeasible candidate outscore a feasible one, which is why `EvalConfig` rejects them.

#### `DegenerateGeometryError(ValueError)`

Raised when two circles coincide, so their intersection is an infinite set that no fixed-shape root array can hold. Raised by the circle solver in `kinematics.py`.

**Why it is an exception and not an empty result.** An empty array would report "unreachable" for a configuration that is actually *indeterminate*. The evaluator catches this exception and reports the sample as invalid with `mu1 = mu2 = 0`, which produces a `margin` failure. A degenerate sample is never reported as unreachable.

#### `_as_float_array(value, shape, name)`

**Parameters**
- `value` : `np.ndarray | None` — the value to coerce. `None` passes through as `None`.
- `shape` : `tuple[int, ...]` — the exact required shape.
- `name` : `str` — used in the error message.

**Returns** `np.ndarray | None` — the value cast to `float64`, or `None`.

**Raises** `ValueError` — when the cast array's shape differs from `shape`.

**Notes.** The name appears verbatim in the exception, so the caller knows which field was wrong.

#### `class MechanismParams` — frozen, slotted dataclass

The link dimensions of one candidate design.

| Field | Type | Meaning |
|---|---|---|
| `d` | `float` | Base pivot spacing in mm. `A = (0,0)`, `B = (d,0)`. |
| `a` | `float` | Proximal link length in mm. Segments A→E and B→F. |
| `b` | `float` | Distal link length in mm. Segments E→P and F→P. |

**`__post_init__`** — raises `ValueError` if any of `d`, `a`, `b` is not finite and strictly positive.

**Properties and methods:**

- **`base_left`** → `np.ndarray`, shape `(2,)`, float64 — position of pivot A, `(0.0, 0.0)`.
- **`base_right`** → `np.ndarray`, shape `(2,)`, float64 — position of pivot B, `(d, 0.0)`.
- **`total_length`** → `float` — the objective `L(x) = 2a + 2b` in mm.
- **`as_array()`** → `np.ndarray`, shape `(3,)`, float64 — the design vector `[d, a, b]` in mm. This is the vector the optimizer searches over.

#### `class TaskPath` — frozen, slotted, `eq=False` dataclass

An ordered target foot trajectory in the chassis frame.

| Field | Type | Meaning |
|---|---|---|
| `points` | `np.ndarray`, shape `(N, 2)` | Foot positions in mm. `N >= 2`. |
| `name` | `str` | Label used in reports and plots. |
| `closed` | `bool` | `True` for a cyclic path. Closed paths additionally check the last→first step. |

**`__post_init__`** — raises `ValueError` when `points` is not `(N, 2)`, when fewer than two points are supplied, or when any coordinate is non-finite. It rewrites `points` as a `float64` array.

**`n_points`** (property) → `int` — number of vertices.

**Notes.** `eq=False` because the dataclass-generated `__eq__` would compare NumPy arrays elementwise and raise on ambiguous truth. Instances compare by identity. The same reasoning applies to `PathEvalReport` and `OptimizationResult`.

#### `class EvalConfig` — frozen, slotted dataclass

Everything the evaluator needs besides the design and the path.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `mode` | `tuple[int, int]` | `MODE_O` | Target working mode `(sigma_L, sigma_R)`. Must be one of `WORKING_MODES`. |
| `d_bounds` | `tuple[float, float]` | `(60.0, 260.0)` | Inclusive bounds on `d` in mm. Must satisfy `0 < lo < hi`. |
| `a_bounds` | `tuple[float, float]` | `(40.0, 200.0)` | Inclusive bounds on `a` in mm. |
| `b_bounds` | `tuple[float, float]` | `(20.0, 120.0)` | Inclusive bounds on `b` in mm. |
| `sample_spacing_mm` | `float` | `5.0` | Arc-length spacing used to resample the task path. Must be finite and positive. |
| `mu1_min` | `float` | `0.05` | Required type-1 singularity margin. Must lie in `[0, 1]`. |
| `mu2_min` | `float` | `0.05` | Required type-2 singularity margin. Must lie in `[0, 1]`. |
| `joint_limits_rad` | `tuple[float, float] | None` | `None` | Optional inclusive limits on `q1` and `q2` **only**. Passive distal joints stay unbounded. Checked against the wrapped angles. |
| `fk_residual_tol_mm` | `float` | `1e-6` | Tolerance on `|P_FK - P_target|`. A residual exactly at the tolerance passes. |
| `loop_residual_tol_mm` | `float` | `1e-6` | Tolerance on the loop-closure residuals `|| |P-E| - b |` and `|| |P-F| - b |`. |
| `max_step_deg` | `float` | `45.0` | Largest allowed wrapped angle step between consecutive valid samples. Must lie in `(0, 180]`. |
| `verify_density_factor` | `float` | `5.0` | Sampling multiplier for the verification pass. Verification spacing is `sample_spacing_mm / verify_density_factor`. Must be `>= 1`. |
| `violation_weights` | `dict[str, float]` | copy of `DEFAULT_VIOLATION_WEIGHTS` | Penalty weights. |

**`__post_init__`** — validates every field listed above and raises `ValueError` on a violation. The `mode` must be in `WORKING_MODES`; bounds must satisfy `0 < lo < hi`; margins must lie in `[0, 1]`; spacings and tolerances must be finite and positive; `max_step_deg` in `(0, 180]`; `verify_density_factor >= 1`; `joint_limits_rad`, when given, must be finite with `lo < hi`.

**`_validate_weights(weights)`** (staticmethod)

- **Parameters** — `weights` : `Mapping[str, float]` — the candidate weight set.
- **Returns** — `None`.
- **Raises** — `TypeError` when `weights` is not a `Mapping`; `ValueError` when the key set is not exactly `VIOLATION_KEYS` (reporting both missing and unexpected keys), or when any weight is non-finite or negative.

**Properties and methods:**

- **`l_max`** (property) → `float` — `L_max = 2*a_max + 2*b_max`. The floor of the infeasibility penalty.
- **`max_step_rad`** (property) → `float` — `max_step_deg` converted to radians.
- **`bounds_array`** (property) → `np.ndarray`, shape `(3, 2)`, float64 — rows `[lo, hi]` for `d`, `a`, `b`.

**Notes.** `violation_weights` uses `default_factory`, so `copy.deepcopy(EvalConfig())` succeeds and two default configs never share one dict. The optimizer treats the dict as read-only by convention.

#### `class KinematicsResult` — frozen, slotted, `eq=False` dataclass

The outcome of a single kinematics query. The same type serves FK and IK; which fields are populated tells you which.

| Field | Type | Meaning |
|---|---|---|
| `reachable` | `bool` | `True` when at least one candidate exists. |
| `q` | `np.ndarray \| None`, `(2,)` | Selected actuated angles `[q1, q2]` in radians, each in `(-pi, pi]`. |
| `p` | `np.ndarray \| None`, `(2,)` | Selected foot position in mm. |
| `E`, `F` | `np.ndarray \| None`, `(2,)` | Knee positions in mm for the selected candidate. |
| `ik_candidates` | `np.ndarray`, `(K, 2)` | All IK joint candidates, `K` in `{0,1,2,3,4}`. Empty for FK. |
| `ik_modes` | `np.ndarray`, `(K, 2)` int8 | `(sigma_L, sigma_R)` per IK candidate, entries in `{-1, +1}`. |
| `fk_roots` | `np.ndarray`, `(M, 2)` | All FK foot roots, `M` in `{0,1,2}`. Empty for IK. |
| `fk_branches` | `np.ndarray`, `(M,)` int8 | `sigma_FK` per FK root. A single tangent root carries `+1`. |
| `selected_index` | `int` | Index of the selected candidate, or `-1` when none was selected. |
| `residual` | `float` | Max loop-closure residual of the selected candidate in mm; `inf` when nothing was selected. |
| `degenerate` | `bool` | `True` when the geometry was indeterminate (two coincident circles). Carries no candidates and no selected values. |

**`__post_init__`** — coerces `q`, `p`, `E`, `F` to `float64` arrays of shape `(2,)`; reshapes `ik_candidates`/`ik_modes` to `(-1, 2)` and `fk_roots`/`fk_branches` to `(-1, 2)`/`(-1,)`; raises `ValueError` if the candidate and mode row counts disagree, if the root and branch counts disagree, if more than four IK candidates are supplied, or if more than two FK roots are supplied.

**Population by direction:**

| | `q`, `E`, `F` | `p` | `ik_candidates`, `ik_modes` | `fk_roots`, `fk_branches` | `selected_index` |
|---|---|---|---|---|---|
| from `forward_kinematics` | always set | only if a root was selected | empty | populated | `-1` or the chosen index |
| from `inverse_kinematics` | only if a candidate was selected | always set | populated | empty | `-1` or the chosen index |

#### `class PathEvalReport` — frozen, slotted, `eq=False` dataclass

The full evaluation of one design along the resampled task path. This is the central result object of the system.

All per-sample arrays share the same length `N`, the number of resampled samples. **Float arrays hold `np.nan` at invalid samples.** Observed minima, residuals, and steps are computed over valid samples and valid adjacent pairs only.

| Field | Type | Meaning |
|---|---|---|
| `feasible` | `bool` | `True` when no violation term is positive. |
| `length` | `float` | `L(x) = 2a + 2b` in mm. |
| `objective` | `float` | `length` when feasible, otherwise `penalty`. This is the scalar the optimizer minimizes. |
| `penalty` | `float` | `P(x)` from §6.5. Zero when feasible. |
| `rejection_reasons` | `tuple[str, ...]` | Sorted, unique codes from the closed vocabulary. Empty when feasible. |
| `violations` | `Mapping[str, float]` | The eight partitioned terms, each `>= 0`. |
| `valid` | `np.ndarray`, `(N,)` bool | `True` where the requested mode existed **and** the FK reconstruction succeeded. |
| `sigma_fk` | `np.ndarray`, `(N,)` int8 | FK branch label per sample, `0` at invalid samples. |
| `q` | `np.ndarray`, `(N, 2)` | Tracked actuated angles in radians, **unwrapped** along the path. |
| `q_wrapped` | `np.ndarray`, `(N, 2)` | The same angles wrapped to `(-pi, pi]`. |
| `p` | `np.ndarray`, `(N, 2)` | Tracked (reconstructed) foot positions in mm. |
| `p_target` | `np.ndarray`, `(N, 2)` | Resampled target positions in mm. |
| `mu1`, `mu2` | `np.ndarray`, `(N,)` | Singularity margins per sample, in `[0, 1]`. |
| `det_A`, `det_B` | `np.ndarray`, `(N,)` | Raw determinants, for auditability. `det(B) = a**2 * det(B_tilde)`. |
| `max_fk_residual` | `float` | Max `|P_FK - P_target|` over valid samples, mm. `nan` when no sample is valid. |
| `max_loop_residual` | `float` | Max loop-closure residual over valid samples, mm. `nan` when no sample is valid. |
| `max_step_deg` | `float` | Largest wrapped angle step between consecutive valid samples, degrees. `nan` when there is no valid adjacent pair. |
| `boundary_step_deg` | `float \| None` | The last→first step for closed paths, degrees. `None` for open paths. |
| `mode_mismatch_samples` | `int` | Count of valid samples whose reconstructed branch sign disagrees with the requested mode. |

**Properties:**

- **`obs_mu1_min`** → `float` — smallest observed `mu1` over valid samples; `nan` when none is valid.
- **`obs_mu2_min`** → `float` — smallest observed `mu2` over valid samples; `nan` when none is valid.
- **`n_samples`** → `int` — `N`.
- **`n_valid`** → `int` — number of valid samples.

**Notes.** Treat every array in a result object as read-only. `PathEvalReport` has no `__post_init__` validation: it is constructed by the evaluator, which guarantees the invariants.

#### `_nanmin_over_valid(values, valid)`

- **Parameters** — `values` : `np.ndarray` — the per-sample values; `valid` : `np.ndarray` — the boolean mask.
- **Returns** `float` — the minimum over the finite valid entries, or `nan` when there are none.
- **Notes.** Non-finite entries are filtered out *after* the mask is applied, so a `nan` never poisons the result.

#### `class OptimizationResult` — frozen, slotted, `eq=False` dataclass

The outcome of a multi-seed optimization run.

| Field | Type | Meaning |
|---|---|---|
| `success` | `bool` | `True` only when the design is feasible at the optimization density **and** passes the dense verification. |
| `found_feasible` | `bool` | Some seed produced a design feasible at the optimization sampling density. |
| `verified_feasible` | `bool` | That design also passed at `verify_density_factor` times denser sampling. |
| `x` | `np.ndarray`, `(3,)` | Selected design `[d, a, b]` in mm. When nothing feasible was found this holds the **lowest-penalty infeasible design**, so the application can still export a diagnostic report. |
| `objective` | `float` | `L(x)` when feasible, otherwise the penalty. |
| `report` | `PathEvalReport \| None` | Evaluation of the selected design at the optimization sampling. |
| `verified_report` | `PathEvalReport \| None` | Re-evaluation at the denser sampling. |
| `n_evaluations` | `int` | Number of scored candidates across all seeds. |
| `runtime_s` | `float` | Wall-clock duration of the search, seconds. |
| `seeds` | `np.ndarray`, `(S,)` int64 | The random seeds used. |
| `seed_best_x` | `np.ndarray`, `(S, 3)` | Best design per seed. **NaN rows** for seeds that found no feasible design. |
| `seed_best_objective` | `np.ndarray`, `(S,)` | The objective of that seed's best design; `nan` where none was found. |
| `seed_feasible` | `np.ndarray`, `(S,)` bool | `True` for a seed that found a feasible design. |
| `baseline_x` | `np.ndarray \| None`, `(3,)` | The declared baseline design, when one was supplied. |
| `baseline_objective` | `float \| None` | The baseline's objective. |
| `improvement` | `float \| None` | `baseline_objective - objective`. Positive means shorter links. **Negative means the optimizer did worse than the baseline** and is reported as such. |

---

### 7.2 `src/five_bar/kinematics.py` — Forward and inverse kinematics

**Role.** All geometry. Circle intersection, FK, IK, and the two singularity margins. No path logic, no penalty logic, no Qt.

**Constants:** `TOL = 1e-9` (exported). Private class codes `_COINCIDENT = 0`, `_DISJOINT = 1`, `_EXTERNAL_TANGENT = 2`, `_INTERNAL_TANGENT = 3`, `_ORDINARY = 4`; private status codes `_STATUS_OK = 0`, `_STATUS_UNREACHABLE = 1`, `_STATUS_TANGENT = 2`, `_STATUS_DEGENERATE = 3`.

#### `wrap_to_pi(q)`

- **Parameters** — `q` : `np.ndarray`, shape `(...)` — angles in radians.
- **Returns** `np.ndarray` — the same shape, all values strictly greater than `-pi` and at most `pi`.
- **Notes.** An exact `-pi` maps to `+pi`. The interval is half-open at the bottom, and that half-open convention is what makes the equality comparisons in the rest of the system deterministic.

#### `angle_diff(a, b)`

- **Parameters** — `a`, `b` : `np.ndarray` — broadcastable angle arrays in radians.
- **Returns** `np.ndarray` — `atan2(sin(a - b), cos(a - b))`, with an exact `-pi` mapped to `+pi`; shape is the broadcast shape.
- **Notes.** This is the *only* way step differences are computed anywhere in the codebase. A naive `a - b` is wrong whenever the joint crosses ±pi.

#### `_circle_class(dist, r0, r1)`

- **Parameters** — `dist` : `np.ndarray` — center distance in mm; `r0`, `r1` : `np.ndarray` — radii in mm.
- **Returns** `np.ndarray` of int8 — one of the five class codes.
- **Notes.** The tests are applied in the documented order: coincident and concentric-disjoint first, then external tangency, then internal tangency, then disjointness, then ordinary. Order matters — equal radii with `L <= TOL` are *coincident*, never internally tangent, because `|r0 - r1| = 0` would need `L = 0` and the coincident case preempts it.

#### `circle_relation(dist, r0, r1)`

- **Parameters** — `dist`, `r0`, `r1` : `float` — center distance and radii in mm.
- **Returns** `str` — one of `"coincident"`, `"disjoint"`, `"external_tangent"`, `"internal_tangent"`, `"ordinary"`.
- **Notes.** The human-readable wrapper around `_circle_class`. The returned set has five names, not six: `coincident` covers both coincident and concentric-disjoint.

#### `circle_intersections(c0, r0, c1, r1)`

- **Parameters** — `c0` : `np.ndarray`, `(2,)` — first center in mm; `r0` : `float` — first radius in mm, `> 0`; `c1` : `np.ndarray`, `(2,)` — second center; `r1` : `float` — second radius, `> 0`.
- **Returns** `np.ndarray`, shape `(K, 2)` — the intersection points, `K` in `{0, 1, 2}`, **ordered by increasing y then increasing x**. Shape `(0, 2)` when the circles are disjoint.
- **Raises** `DegenerateGeometryError` — when the circles coincide.
- **Notes.** The general solver, used for diagnostics. The production IK path uses the faster signed solver `chain_knees` instead. The ordering guarantee (y then x) exists so tests can assert on exact arrays.

#### `chain_knees(p, base, a, b, sigma)`

The vectorized signed chain solver — the workhorse of the whole evaluator.

- **Parameters**
  - `p` : `np.ndarray`, `(N, 2)` — target foot positions in mm. A single `(2,)` point is accepted and reshaped to `(1, 2)`.
  - `base` : `np.ndarray`, `(2,)` — the chain's base pivot in mm.
  - `a` : `float` — proximal length in mm.
  - `b` : `float` — distal length in mm.
  - `sigma` : `int` — the requested branch sign, `+1` or `-1`.
- **Returns** a tuple of three:
  - `knees` : `np.ndarray`, `(N, 2)` — knee positions in mm. **`NaN` where the requested branch does not exist.**
  - `status` : `np.ndarray`, `(N,)` int8 — `0` ok, `1` unreachable, `2` tangent, `3` degenerate.
  - `dist` : `np.ndarray`, `(N,)` — the base-to-target distance in mm.
- **Raises** `ValueError` — when `p` is not `(N, 2)`, or when `sigma` is not `+1` or `-1`.
- **Notes.** Solves in closed form as `K = H + x*e + sigma*h*n`, so the requested sign selects the root directly and no post-hoc filtering is needed. The `sigma*h*n` term *is* the working-mode sign. A tangent chain yields a single knee whose sign is `+1` by convention, so a tangent chain with `sigma = -1` produces `NaN` knees and status `2`.

#### `fk_roots(E, F, b)`

- **Parameters** — `E` : `np.ndarray`, `(2,)` — left knee in mm; `F` : `np.ndarray`, `(2,)` — right knee in mm; `b` : `float` — distal link length in mm.
- **Returns** a tuple: `roots` : `np.ndarray`, `(K, 2)` — foot positions in mm, `K` in `{0,1,2}`, **ordered by branch label ascending so `-1` precedes `+1`**; `signs` : `np.ndarray`, `(K,)` int8 — `sigma_FK` per root, computed as `sign(((F - E) x (root - E))_z)`. A single tangent root carries `+1`.
- **Raises** `DegenerateGeometryError` — when `E` equals `F`, so the two distal circles coincide.

#### `fk_roots_batch(q, params)`

- **Parameters** — `q` : `np.ndarray`, `(N, 2)` — actuated angles `[q1, q2]` in radians; `params` : `MechanismParams` — link dimensions.
- **Returns** a four-tuple:
  - `roots` : `np.ndarray`, `(N, 2, 2)` — up to two foot positions per sample, **slot 0 always holds the `-1` branch and slot 1 the `+1` branch**; a missing root is `NaN`.
  - `signs` : `np.ndarray`, `(N, 2)` int8 — `sigma_FK` per root, `0` where the root is missing.
  - `valid` : `np.ndarray`, `(N,)` bool — `True` where at least one root exists.
  - `degenerate` : `np.ndarray`, `(N,)` bool — `True` where the knees coincide.
- **Raises** `ValueError` — when `q` is not `(N, 2)`.
- **Notes.** The fixed slot assignment is what lets the evaluator select a branch with vectorized indexing instead of a Python loop.

#### `forward_kinematics(q, params, branch=None)`

- **Parameters** — `q` : `np.ndarray`, `(2,)` — actuated angles `[q1, q2]` in radians; `params` : `MechanismParams` — link dimensions; `branch` : `int | None` — the requested `sigma_FK` in `{-1, +1}`.
- **Returns** `KinematicsResult` — `fk_roots` is `(M, 2)` and `fk_branches` is `(M,)` with `M` in `{0,1,2}`. `q`, `E`, `F` are always set. `p` is set only when a root matching `branch` was selected. `degenerate` is `True` when the knees coincide.
- **Raises** `DegenerateGeometryError` — when `E == F`.
- **Notes.** **The solver never picks a root on its own.** With `branch=None` no root is selected: `selected_index` is `-1` and `p` is `None`. A caller that wants a foot position must state which branch it wants. `E = A + a*[cos(q1), sin(q1)]` and `F = B + a*[cos(q2), sin(q2)]`; the foot is the intersection of `circle(E, b)` and `circle(F, b)`.

#### `_chain_branches(p, base, a, b)`

- **Parameters** — `p` : `np.ndarray`, `(2,)` — target foot position; `base` : `np.ndarray`, `(2,)` — chain base pivot; `a`, `b` : `float` — link lengths in mm.
- **Returns** a tuple: the knees of one chain **ordered by branch sign with `+1` first**, the matching signs, and a boolean flag telling whether the chain geometry is degenerate.
- **Notes.** The scalar counterpart of `chain_knees`, used by `inverse_kinematics` to enumerate candidates.

#### `inverse_kinematics(p, params, mode=None)`

- **Parameters** — `p` : `np.ndarray`, `(2,)` — target foot position in mm; `params` : `MechanismParams` — link dimensions; `mode` : `tuple[int, int] | None` — the requested `(sigma_L, sigma_R)`, each in `{-1, +1}`.
- **Returns** `KinematicsResult` — `ik_candidates` is `(K, 2)` and `ik_modes` is `(K, 2)` int8 with `K` in `{0,1,2,3,4}`. `p` is always set. `q`, `E`, `F` are set only when a candidate matching `mode` was selected.
- **Notes.** The left knee `E` lies on `circle(A, a)` and `circle(P, b)`; the right knee `F` lies on `circle(B, a)` and `circle(P, b)`. Each chain yields zero, one, or two knees, so the total is at most four. With `mode=None` no candidate is selected and `selected_index` is `-1`.

#### `jacobian(q, params, p)`

- **Parameters** — `q` : `np.ndarray`, `(2,)` — actuated angles in radians; `params` : `MechanismParams` — link dimensions; `p` : `np.ndarray`, `(2,)` — the foot position in mm, consistent with `q` on the tracked branch.
- **Returns** a three-tuple:
  - `A` : `np.ndarray`, `(2, 2)` — rows are the unit distal-link directions `(P - E)/b` and `(P - F)/b`.
  - `B` : `np.ndarray`, `(2, 2)` — `a * diag(sin(phi1 - q1), sin(phi2 - q2))`.
  - `B_tilde` : `np.ndarray`, `(2, 2)` — `B / a`, dimensionless, entries in `[-1, 1]`.
- **Notes.** `det(B) == a**2 * det(B_tilde)`, not `a * det(B_tilde)`. `B` scales every entry by `a`, and a 2×2 determinant scales by the square.

#### `margins_batch(q, params, p)`

- **Parameters** — `q` : `np.ndarray`, `(N, 2)` — actuated angles in radians; `params` : `MechanismParams`; `p` : `np.ndarray`, `(N, 2)` — foot positions in mm, consistent with `q`.
- **Returns** a four-tuple:
  - `mu1` : `np.ndarray`, `(N,)` — type-1 margin `min(|sin(phi1 - q1)|, |sin(phi2 - q2)|)`, in `[0, 1]`. Equals `sigma_min(B_tilde)` because `B_tilde` is diagonal.
  - `mu2` : `np.ndarray`, `(N,)` — type-2 margin `|det(A)| = |sin(phi2 - phi1)|`, in `[0, 1]`. **This is not `sigma_min(A)`** — `sigma_min(A) = sqrt(2) * |sin((phi2 - phi1)/2)|`. Do not substitute one for the other.
  - `det_A` : `np.ndarray`, `(N,)` — raw determinant of `A`.
  - `det_B` : `np.ndarray`, `(N,)` — raw determinant of `B`.
- **Raises** `ValueError` — when `q` is not `(N, 2)` or when `p` has a different shape than `q`.

#### `singularity_margins(q, params, p)`

- **Parameters** — same as `margins_batch` but for a single configuration: `q` `(2,)`, `params`, `p` `(2,)`.
- **Returns** a four-tuple of plain floats: `mu1`, `mu2`, `det_A`, `det_B`.
- **Notes.** The scalar convenience wrapper over `margins_batch`.
---

### 7.3 `src/five_bar/evaluator.py` — Path evaluation and the penalty

**Role.** Turns a candidate design plus a task path into a feasibility verdict with an auditable reason list. This is where the whole feasibility policy lives: resampling, mode tracking, per-sample validity, the eight violation terms, and the penalty that makes infeasible candidates searchable.

**Import surface.** `from .types import ...` and `from .kinematics import ...`. Qt-free.

**Public API:** `resample_path`, `evaluate_design`, `verify_design`, `penalty_from_violations`, `residual_violation`.

#### `_dedup(points)`

- **Parameters** — `points` : `np.ndarray`, `(M, 2)` — input vertices in mm.
- **Returns** `np.ndarray`, `(K, 2)` — vertices with near-duplicates removed, `K >= 1`.
- **Notes.** Drops consecutive vertices closer than `TOL` (1e-9 mm), always keeping the first. A polyline of identical points collapses to one vertex.

#### `_sample_at(points, segment_vectors, cumulative, positions)`

- **Parameters** — `points` `(M, 2)`; `segment_vectors` `(S, 2)` — segment start-to-end vectors; `cumulative` `(S+1,)` — arc length at the start of every segment plus the total length; `positions` `(N,)` — arc-length positions in mm.
- **Returns** `np.ndarray`, `(N, 2)` — the interpolated points in mm.
- **Notes.** Linear interpolation along the polyline by arc length. Shared by both the open and the closed resampling paths.

#### `resample_path(path, spacing_mm)`

- **Parameters** — `path` : `TaskPath` — the source path; `spacing_mm` : `float` — target arc-length spacing in mm, `> 0`.
- **Returns** a tuple: `samples` : `np.ndarray`, `(N, 2)` — the resampled foot positions in mm, `N >= 2` for a non-degenerate path; `total_length` : `float` — total arc length in mm, zero for a degenerate path.
- **Notes.** The resampling rules, in order:
  1. Drop consecutive vertices closer than 1e-9 mm.
  2. Compute the total arc length `L`. For a closed path, `L` includes the segment from the last point back to the first.
  3. If `L < TOL` the path is degenerate. The evaluator returns an infeasible verdict with reason `degenerate` and sets `violations['degenerate'] = 1.0` — it raises no exception.
  4. Open path: samples at arc positions `0, h, 2h, ...` up to `floor(L/h)*h`, then the exact endpoint is appended when that final grid position is less than `L - TOL`. **The endpoint is always present.**
  5. Closed path: samples at arc positions `0, h, 2h, ...` strictly below `L`. The first point is never duplicated at the end.
- **Notes.** The endpoint rule matters. A 205 mm line at 10 mm spacing yields 22 samples — 21 grid positions at 0…200 plus the exact endpoint at 205. Without it the 205 mm end would never be examined, and an unreachable or singular endpoint would stay invisible at every density.

#### `penalty_from_violations(length, violations, config)`

- **Parameters** — `length` : `float` — the total moving-link length `2a + 2b` in mm; `violations` : `Mapping[str, float]` — the partitioned terms, each `>= 0`, keyed exactly by `EvalConfig.violation_weights`; `config` : `EvalConfig` — supplies `l_max` and the weights.
- **Returns** `float` — the penalty, guaranteed greater than `config.l_max`.
- **Raises** `ValueError` — for an unknown key, a negative violation term, or a non-finite value.
- **Notes.** The formula is `P(x) = (L_max + 1000.0) + sum_k w_k * violation_k + 0.01 * length`. Because any feasible design has `a <= a_max` and `b <= b_max`, `L(x) <= L_max < P(x)`: **no infeasible candidate can beat a feasible one.** The `0.01 * length` term breaks ties among infeasible candidates in favour of shorter designs, and is small relative to the violation weights.

#### `residual_violation(fk_residuals, loop_residuals, fk_tol_mm, loop_tol_mm)`

- **Parameters** — `fk_residuals` `(N,)` — per-sample `|P_FK - P_target|` in mm; `loop_residuals` `(N,)` — per-sample loop-closure residual in mm; `fk_tol_mm`, `loop_tol_mm` : `float` — inclusive tolerances in mm.
- **Returns** `float` — the sum over samples of both excesses, in mm.
- **Notes.** A residual at the tolerance **passes**; only the excess is charged.

#### `_empty_report(params, config, violations)`

- **Parameters** — `params` : `MechanismParams`; `config` : `EvalConfig`; `violations` : `dict[str, float]` — the terms already recorded.
- **Returns** `PathEvalReport` — an infeasible report with zero-length arrays, `nan` residuals, and `rejection_reasons` derived from the positive violation terms.
- **Notes.** Used for the degenerate-path case. The report is empty, not absent, so downstream code never has to special-case `None`.

#### `_evaluate(params, path, config, spacing_mm)`

**The core scoring routine.** This is where every feasibility decision is made. The algorithm, in order:

1. **Resample** the path at `spacing_mm`.
2. **Bounds.** Compute the `bounds` violation from the design vector against `config.bounds_array`.
3. **Degenerate path.** If there are no samples, set `violations['degenerate'] = 1.0` and return `_empty_report`.
4. **Inverse kinematics, batched.** Call `chain_knees` for the left chain at `params.base_left` with `sigma_left`, and for the right chain at `params.base_right` with `sigma_right`.
5. **Mode existence.** A chain offers the requested sign when it is an ordinary circle pair, or when it is tangent and the requested sign is `+1`. `mode_exists` is the AND of the two chains.
6. **Mode missing.** A tangent chain that asked for `-1` has no configuration. `violations['mode']` counts those samples.
7. **Reach.** For each chain and sample, the excess beyond the reachable annulus: `max(0, |P - H| - (a+b) - TOL) + max(0, |a-b| - |P - H| - TOL)`. Summed over both chains into `violations['reach']`.
8. **Tracked angles.** `q1 = atan2(E_y, E_x)`, `q2 = atan2(F_y, F_x - d)`, then wrapped. Samples where the mode does not exist keep `NaN`.
9. **FK reconstruction.** For the samples where the mode exists, call `fk_roots_batch`. Compute the branch label of the *tracked geometry* as `sigma_star = sign(((F - E) x (P_target - E))_z)`, with `+1` assigned at exact collinearity. Select the FK root matching `sigma_star` and compare it against the target. **Neither IK sign is substituted for this value.**
10. **Validity.** A sample is valid when the requested mode exists there *and* the FK reconstruction produced a root.
11. **Margins.** For valid samples, `margins_batch` gives `mu1`, `mu2`, `det_A`, `det_B`. `violations['margin']` sums `max(0, mu1_min - mu1)` and `max(0, mu2_min - mu2)` over valid samples, **plus `(mu1_min + mu2_min)` for each degenerate sample** — a degenerate sample is invalid with `mu1 = mu2 = 0`, so it fails the thresholds by their full amount.
12. **Residuals.** `fk_residual = |P_FK - P_target|`; `loop_residual = max( ||P - E| - b |, ||P - F| - b | )`. `violations['residual']` is the excess above tolerance over valid samples.
13. **Joint limits.** When `joint_limits_rad` is set, the violation sums `max(0, lo - q) + max(0, q - hi)` over valid samples and both joints, on the **wrapped** angles.
14. **Continuity.** For each adjacent *valid* pair, `step = max_j |angle_diff(q[k+1, j], q[k, j])|`. For a closed path with both endpoints valid, the boundary pair `q[N-1] → q[0]` is added. `violations['continuity']` sums `max(0, step_rad - max_step_rad)` over all of them.
15. **Unwrapping.** `q` is built by accumulating `angle_diff` along the valid samples, so the tracked angles stay continuous across ±pi wrap points.
16. **Mode bookkeeping.** `mode_mismatch_samples` counts valid samples whose reconstructed branch sign disagrees with the requested mode.
17. **Verdict.** `rejection_reasons` is the sorted, unique set of violation codes with a positive value. `feasible` is `True` when that set is empty. The objective is `length` when feasible and `penalty` otherwise.

- **Parameters** — `params` : `MechanismParams`; `path` : `TaskPath`; `config` : `EvalConfig`; `spacing_mm` : `float` — the arc-length spacing to resample at.
- **Returns** `PathEvalReport`.
- **Notes.** **The whole path is evaluated with array operations.** No `KinematicsResult` is built per sample. That is why the evaluator is fast enough to sit inside a differential-evolution objective function.

#### `evaluate_design(params, path, config)`

The public entry point.

- **Parameters** — `params` : `MechanismParams` — candidate link dimensions; `path` : `TaskPath` — target foot path; `config` : `EvalConfig` — bounds, mode, thresholds, weights.
- **Returns** `PathEvalReport` — `q` and `q_wrapped` are `(N, 2)` float64 radians; `p` and `p_target` are `(N, 2)` float64 mm; `mu1`, `mu2`, `det_A`, `det_B` are `(N,)` float64; `valid` is `(N,)` bool and `sigma_fk` is `(N,)` int8. Float arrays hold `nan` at invalid samples. `objective` equals `length` when feasible and `penalty` otherwise.
- **Notes.** A degenerate path returns an infeasible report with reason `degenerate` and **no exception**. This is a thin wrapper over `_evaluate(params, path, config, config.sample_spacing_mm)`.

#### `verify_design(params, path, config, density_factor=None)`

- **Parameters** — `params` : `MechanismParams`; `path` : `TaskPath`; `config` : `EvalConfig`; `density_factor` : `float | None` — the sampling multiplier. `None` means `config.verify_density_factor` (5× by default).
- **Returns** `PathEvalReport` — the same array contract as `evaluate_design`, with a larger `N`.
- **Notes.** The effective spacing is `sample_spacing_mm / density_factor`. A factor of 5 means **5 times denser sampling**, not 5 times as many points. This is the verification pass that a design must also survive after the search.

---

### 7.4 `src/five_bar/optimizer.py` — Dimensional search

**Role.** Drives SciPy's `differential_evolution` over the design bounds, once per seed, and turns the run into an `OptimizationResult` with two independent verdicts.

**Public API:** `optimize_design`.

#### `_seed_keyword()`

- **Parameters** — none.
- **Returns** `str` — `"seed"` or `"rng"`.
- **Notes.** SciPy 1.15 introduced `seed` and kept `rng` as the legacy spelling. Inspecting the signature keeps the call correct on either release instead of guessing. Both `optimizer.py` and `packaging.py` use this.

#### `class _Best`

A single best candidate: `x` (the design vector), `objective` (its score), and `report` (the `PathEvalReport` that produced it).

- **Why it keeps the report.** The winning candidate never has to be evaluated a second time.

#### `class _Tracker`

Collects the best candidates of a run. Two bests are tracked:

- **`overall`** — the best by objective, overall across all seeds. This becomes the selected design.
- **`seed_best`** — the best *feasible* design of the current seed, which becomes one row of `seed_best_x`.

- **`begin_seed()`** — forgets the per-seed best before a new seed starts.
- **`observe(x, report)`** — records one scored candidate. It increments `n_evaluations`, updates `overall` whenever the objective improves, and updates `seed_best` only for feasible reports.
- **Notes.** Because the penalty exceeds `config.l_max` while a feasible length cannot, the overall best **is** the best feasible design whenever one exists, and the lowest-penalty infeasible design otherwise.

#### `_design_vector(x)`

- **Parameters** — `x` : `np.ndarray`, `(3,)` — the design vector `[d, a, b]` in mm.
- **Returns** `MechanismParams` — validated link dimensions.

#### `optimize_design(path, config, *, seeds=(0,), max_iterations=100, population_size=15, tolerance=1e-6, baseline=None)`

- **Parameters**
  - `path` : `TaskPath` — the target foot path. Its size and placement stay fixed during the run.
  - `config` : `EvalConfig` — bounds, working mode, thresholds, penalty weights. **Read only; nothing in it is modified.**
  - `seeds` : `Sequence[int]` — random seeds, one differential-evolution run each.
  - `max_iterations` : `int` — maximum generations per seed.
  - `population_size` : `int` — population size per seed, multiplied by the number of design variables by SciPy.
  - `tolerance` : `float` — convergence tolerance passed to the optimizer.
  - `baseline` : `MechanismParams | None` — an optional declared feasible baseline.
- **Returns** `OptimizationResult`.
- **Raises** `ValueError` — for an empty seed list, a negative `max_iterations`, a `population_size` below 1, or a non-finite/negative `tolerance`.
- **Notes.** The mechanics:
  - The search space is built from `config.d_bounds`, `config.a_bounds`, `config.b_bounds`.
  - `differential_evolution` runs once per seed with `polish=False`. The objective is a single scalar: a feasible candidate returns `2a + 2b`, an infeasible one returns `report.penalty`.
  - `evaluate_design` is called *inside* the objective and the returned report is reused for the best candidate, so the search never re-evaluates the winner.
  - The baseline is evaluated with `evaluate_design`; its recorded objective is its **penalty** if it does not satisfy the path, so the comparison cannot look like a success.
  - The selected design is then re-evaluated at `config.verify_density_factor` times denser sampling. `success` is `True` only when **both** the coarse and the dense verdict hold.
  - When no seed finds a feasible design, `x` holds the **lowest-penalty infeasible design** and `found_feasible` is `False`, so the application can still export rejection reasons, violations, and sampled data.
  - A seed that found no feasible design gets a `NaN` row in `seed_best_x` and a `NaN` entry in `seed_best_objective`.
- **Notes.** **No global-optimality guarantee is claimed.** Differential evolution is a stochastic search; the reported design is the best one *this run* found. The per-seed summary exists precisely so the run reports its own variability rather than presenting a single number as if it were certain.
---

### 7.5 `src/five_bar/packaging.py` — Box, mount, envelope, smoothing

**Role.** Everything about fitting the mechanism inside a physical package. Added by Task 05; not part of the original `spec.md` layout (§13). It is the headless half of the packaging feature — it holds no Qt, so the box geometry, the motor placement, the envelope verdict, and the path smoother can all be exercised on a machine with no display.

**Import surface.** `from .types import ...`, `from .evaluator import evaluate_design, verify_design`, `from .optimizer import _seed_keyword`. It never touches `types.py`, `kinematics.py`, `evaluator.py`, or `optimizer.py` internals — it reuses them through their public interfaces only.

**Constants:** `GRID_DIVISIONS = 5` (the 5×5 major grid), `REFERENCE_BASE_SPACING_MM = 120.0` (the chassis spacing the built-in examples were authored for), `MIN_MOUNT_SPACING_MM = 1e-3` (minimum pivot separation), `FREEHAND_MIN_SPACING_MM = 1.5` (minimum spacing between freehand stroke vertices), `SMOOTHING_MAX_LEVEL = 10`, `ENVELOPE_TOL_MM = 1e-9`, `ENVELOPE_PENALTY_WEIGHT = 1000.0`.

**Public API:** `PackagingBox`, `MotorMount`, `PackagedReport`, `PackagedOptimizationResult`, `clamp_point`, `clamp_points`, `smooth_path_points`, `world_to_local`, `local_to_world`, `evaluate_packaged_design`, `optimize_packaged_design`.

#### `class PackagingBox` — frozen, slotted dataclass

A rectangular packaging box with a wall clearance margin. The box spans `[0, width_mm] x [0, height_mm]` in millimetres, origin at the bottom-left corner. The wall clearance `c` carves a forbidden margin of width `c` off every side, so the **safe inner envelope** is `[c, W - c] x [c, H - c]`.

| Field | Type | Meaning |
|---|---|---|
| `width_mm` | `float` | Outer width of the box in mm, `> 0`. |
| `height_mm` | `float` | Outer height of the box in mm, `> 0`. |
| `wall_clearance_mm` | `float` | The forbidden margin along every wall, in mm, `>= 0`. |

**`__post_init__`** — raises `ValueError` when a dimension is not finite, when a length is not positive, or when the clearance is negative.

**Properties and methods:**

- **`is_valid`** (property) → `bool` — `True` when the safe inner envelope has a positive area. A box with `2c >= W` or `2c >= H` is degenerate and has no usable envelope.
- **`x_min`, `x_max`, `y_min`, `y_max`** (properties) → `float` — the edges of the safe inner envelope in mm.
- **`safe_bounds`** (property) → `tuple[float, float, float, float]` — `(x_min, x_max, y_min, y_max)` in mm.
- **`cell_width_mm`, `cell_height_mm`** (properties) → `float` — the size of one major grid cell, `W/5` and `H/5`.
- **`grid_label`** (property) → `str` — the on-canvas label stating the cell size, of the form `"5x5 Grid | 1 cell = {cell_w:.1f} x {cell_h:.1f} mm"`.
- **`grid_x_positions()`** → `np.ndarray`, `(6,)` float64 — the six vertical grid lines, from 0 to `width_mm`.
- **`grid_y_positions()`** → `np.ndarray`, `(6,)` float64 — the six horizontal grid lines, from 0 to `height_mm`.
- **`clamp_point(point)`** → `np.ndarray`, `(2,)` — one point in box coordinates, clamped into the safe inner envelope.
- **`clamp_points(points)`** → `np.ndarray`, `(N, 2)` — many points clamped into the safe inner envelope.
- **`overshoot(points)`** → `float` — the total distance by which the points leave the safe envelope. The overshoot of one point is the sum of the four excesses: `max(0, c - x) + max(0, x - (W - c)) + max(0, c - y) + max(0, y - (H - c))`. Zero when every point is inside.
- **`contains(point, tolerance=ENVELOPE_TOL_MM)`** → `bool` — `True` when the point lies inside the safe inner envelope, with `tolerance` mm of slack applied to every edge.

#### `class MotorMount` — frozen, slotted dataclass

Where the two chassis motors sit inside the packaging box. **The motors define the chassis frame of the mechanism:** the origin is pivot A, the `+X` axis points from A toward B, and the spacing is the distance between the two pivots.

| Field | Type | Meaning |
|---|---|---|
| `motor_a` | `tuple[float, float]` | Pivot A in box coordinates, in mm. |
| `motor_b` | `tuple[float, float]` | Pivot B in box coordinates, in mm. |

**`__post_init__`** — raises `ValueError` when a position does not hold exactly two finite numbers.

**Properties and methods:**

- **`a`, `b`** (properties) → `np.ndarray`, `(2,)` — the pivot positions in box coordinates.
- **`delta`** (property) → `np.ndarray`, `(2,)` — the vector from A to B in mm.
- **`distance`** (property) → `float` — the chassis spacing `||B - A||` in mm. This is the value of `d` in packaging mode.
- **`axis`** (property) → `np.ndarray`, `(2,)` — the unit vector from A to B. **A degenerate mount reports the `+X` axis**, so the transform stays defined even when the two pivots coincide.
- **`angle_rad`** (property) → `float` — the angle of the chassis `+X` axis in radians.
- **`is_valid`** (property) → `bool` — `True` when the pivots are at least `MIN_MOUNT_SPACING_MM` apart.
- **`with_motor_a(point)`** / **`with_motor_b(point)`** → `MotorMount` — a copy with one pivot moved.
- **`clamped(box)`** → `MotorMount` — a copy with both pivots inside the box's safe envelope.
- **`slid(distance)`** → `MotorMount` — a copy with pivot B slid along the A→B axis to the given spacing.

#### Frame transforms

##### `world_to_local(points, mount)`

- **Parameters** — `points` : `np.ndarray`, `(N, 2)` or `(2,)` — points in box coordinates in mm; `mount` : `MotorMount` — the chassis motor placement.
- **Returns** `np.ndarray` — the same shape, in chassis coordinates in mm.
- **Notes.** The chassis frame has `A = (0,0)` and `B = (d,0)`, so the mapping is a rotation by minus the mount angle followed by the shift that takes A to the origin.

##### `local_to_world(points, mount)`

- **Parameters** — the inverse: `points` in chassis coordinates, `mount` the placement.
- **Returns** `np.ndarray` — the same shape, in box coordinates.
- **Notes.** The **exact inverse** of `world_to_local`. Round-trip accuracy is `1e-12` mm and is covered by a test gate.

##### `clamp_point(point, box)` / `clamp_points(points, box)`

Module-level convenience wrappers over the equivalent `PackagingBox` methods, taking the box as an argument instead of being a method on it.

#### Smoothing

##### `_smooth_pass(points, closed)`

- **Parameters** — `points` : `np.ndarray`, `(N, 2)` — polyline vertices in mm; `closed` : `bool` — `True` when the polyline is a cycle and the ends wrap around.
- **Returns** `np.ndarray`, `(N, 2)` — the smoothed vertices. **An open polyline keeps its exact first and last points.**
- **Notes.** One pass of symmetric three-point corner cutting: `0.25 * previous + 0.5 * points + 0.25 * following`. For a closed polyline the neighbours come from `np.roll`; for an open one the end vertices are pinned exactly. Fewer than three points are returned unchanged.

##### `smooth_path_points(points, level, closed=False, box=None)`

- **Parameters** — `points` : `np.ndarray`, `(N, 2)` — the raw vertices in mm; `level` : `int` — the smoothing level, `0` to `10`; `closed` : `bool` — `True` when the polyline is a cycle; `box` : `PackagingBox | None` — when given, the result is clamped into its safe inner envelope.
- **Returns** `np.ndarray`, `(N, 2)` — the smoothed vertices in mm.
- **Raises** `ValueError` — when the points are not `(N, 2)`, or when the level is outside `0..10`.
- **Notes.** **Level 0 returns the input unchanged, bit for bit.** Level `n` applies `n` passes of the corner cutting. The operation is **non-destructive**: the raw points are never modified, so lowering the level back to 0 restores the original path exactly. This is what makes the GUI's 0–10 slider safe to move in both directions.

#### `class PackagedReport` — frozen, slotted dataclass

The verdict of one design inside a packaging box. It carries the core evaluation **plus** the envelope check, which is the part the core evaluator cannot know about.

| Field | Type | Meaning |
|---|---|---|
| `feasible` | `bool` | `True` when no violation term is positive. |
| `length` | `float` | `L(x) = 2a + 2b` in mm. |
| `objective` | `float` | The length when feasible, the penalty otherwise. |
| `penalty` | `float` | The infeasibility penalty; zero when feasible. |
| `envelope_violation` | `float` | The summed overshoot of every joint, bar end, and target point that leaves the safe envelope, in mm. |
| `rejection_reasons` | `tuple[str, ...]` | Sorted, unique codes: the eight core codes plus `"envelope"`. |
| `violations` | `Mapping[str, float]` | The eight core terms plus `"envelope"`. |
| `report` | `PathEvalReport | None` | The core evaluation of the design, in chassis coordinates. |
| `box` | `PackagingBox` | The box the design was checked against. |
| `mount` | `MotorMount` | The motor placement the design was checked against. |
| `spacing` | `float` | The chassis spacing used, in mm. |
| `knees_e`, `knees_f`, `feet` | `np.ndarray`, `(N, 2)` | The tracked knees and the reconstructed foot, in **box** coordinates. |
| `valid` | `np.ndarray`, `(N,)` bool | The validity mask of the core report. |

- **`out_of_box`** (property) → `bool` — `True` when the mechanism leaves the safe envelope during motion.
- **`n_valid`** (property) → `int` — the number of valid samples of the core report.
- **`violating_points()`** → `np.ndarray`, `(M, 2)` — the tracked points that leave the safe envelope, in box coordinates. Empty when the design stays inside.

#### `class PackagedOptimizationResult` — frozen, slotted dataclass

The outcome of a packaging-aware search. The fields mirror `OptimizationResult`, with the packaging specifics added: the mount that carries the selected design and the packaged reports of both sampling densities.

| Field | Type | Meaning |
|---|---|---|
| `success` | `bool` | `True` only when the design passed at the optimization density **and** the dense verification. |
| `found_feasible` | `bool` | The selected design passed at the optimization density. |
| `verified_feasible` | `bool` | It also passed at the dense verification. |
| `x` | `np.ndarray`, `(3,)` | The selected design `[d, a, b]` in mm. |
| `objective` | `float` | The length of a feasible design, the penalty otherwise. |
| `report` | `PackagedReport` | The verdict at the optimization density. |
| `verified_report` | `PackagedReport` | The verdict at the dense verification. |
| `mount` | `MotorMount` | The motor placement the selected design belongs to. When the optimizer was allowed to slide B, this mount carries the slid pivot. |
| `n_evaluations` | `int` | The number of scored candidates. |
| `runtime_s` | `float` | Wall-clock duration of the search, seconds. |
| `seeds` | `np.ndarray`, `(S,)` int64 | The random seeds of the run. |
| `seed_best_x` | `np.ndarray`, `(S, 3)` | The best design per seed. |
| `seed_best_objective` | `np.ndarray`, `(S,)` | The objective of the best design of each seed. |
| `seed_feasible` | `np.ndarray`, `(S,)` bool | `True` for a seed that found a feasible design. |
| `baseline_x` | `np.ndarray | None`, `(3,)` | The declared baseline design, when one was supplied. |
| `baseline_objective` | `float | None` | The objective of the baseline. |
| `improvement` | `float | None` | `baseline_objective - objective`. Positive means shorter links. |

#### `_config_for_spacing(config, spacing)`

- **Parameters** — `config` : `EvalConfig`; `spacing` : `float` — the chassis spacing in mm.
- **Returns** `EvalConfig` — a copy with the `d_bounds` widened to contain the spacing.
- **Notes.** In packaging mode the chassis spacing comes from the motor placement inside the box, so the configured bounds must not reject it. The bounds are **widened, never narrowed**, which keeps the core `bounds` violation term quiet for the design under test.

#### `_mechanism_points(params, report, mount)`

- **Parameters** — `params` : `MechanismParams`; `report` : `PathEvalReport` — the core report, in chassis coordinates; `mount` : `MotorMount`.
- **Returns** a three-tuple of `(N, 2)` float64 arrays — the knees `E`, the knees `F`, and the reconstructed foot, each in **box** coordinates.

#### `evaluate_packaged_design(params, path, config, box, mount, *, density_factor=None)`

- **Parameters** — `params` : `MechanismParams`; `path` : `TaskPath` — the target path **in box coordinates**; `config` : `EvalConfig`; `box` : `PackagingBox`; `mount` : `MotorMount`; `density_factor` : `float | None` — `None` evaluates at the configured spacing, a value of 5 verifies at five times denser sampling.
- **Returns** `PackagedReport`.
- **Raises** `ValueError` — when `density_factor` is given and is not finite or is below 1.
- **Notes.** The algorithm:
  1. Clamp the mount into the box.
  2. Transform the target path into the chassis frame and run the core `evaluate_design` (or `verify_design` when a density factor is given) with the widened `d_bounds`.
  3. Transform the tracked knees and the reconstructed foot back to box coordinates.
  4. Concatenate pivot A, pivot B, and every valid knee E, knee F, and foot into one point set.
  5. `envelope_violation = box.overshoot(tracked_points) + box.overshoot(path.points)`. Target points outside the safe box are counted too.
  6. A degenerate box or a degenerate mount has no safe envelope at all, so the violation is forced to at least `width + height` — an envelope failure by construction.
  7. Add `"envelope"` to the rejection reasons when the violation is positive.
  8. The penalty is `(L_max + 1000.0) + sum_k w_k * violation_k + 1000.0 * envelope + 0.01 * length`. The envelope term is weighted at `ENVELOPE_PENALTY_WEIGHT = 1000.0`, so no out-of-box candidate can ever beat an in-box design.

#### `_local_path(path, mount)`

- **Parameters** — `path` : `TaskPath` — the path in box coordinates; `mount` : `MotorMount`.
- **Returns** `TaskPath` — the same path in chassis coordinates, preserving `name` and `closed`.

#### `slide_bounds(mount, box)`

- **Parameters** — `mount` : `MotorMount` — pivot A and the axis toward B are held fixed, only the spacing along that axis may change; `box` : `PackagingBox` — the box both pivots have to stay inside.
- **Returns** `tuple[float, float]` — the lower and upper spacing in mm. **The bounds are equal when no positive spacing satisfies the constraint.**
- **Notes.** Computed analytically: for each axis, the spacing at which `A + d * e_x` reaches the envelope edge. An axis component below `1e-12` is treated as zero — if the start point is already outside that edge the bounds collapse to a single value.

#### `class _Tracker`

Collects the best candidates of a packaging search. **The tracker keeps the best few candidates, not only the best one.** The search pushes the link lengths against the boundary of the feasible set, so the single best candidate is often razor-thin; keeping several lets the run verify them one by one and pick the first that survives.

- Fields: `n_evaluations` : `int`; `best` : `list[tuple[np.ndarray, float, PackagedReport]]` — the best candidates seen, ordered by objective; `seed_best` : the best feasible candidate of the current seed or `None`.
- `__init__(keep=8)` — how many candidates to keep.
- `begin_seed()` — forgets the per-seed best before a new seed starts.
- `observe(candidate, report)` — records one scored candidate.

#### `optimize_packaged_design(path, config, box, mount, *, allow_slide_b=False, seeds=(0,), max_iterations=100, population_size=15, tolerance=1e-6, baseline=None)`

- **Parameters** — as listed in the signature. `allow_slide_b` selects the search dimension.
- **Returns** `PackagedOptimizationResult`.
- **Raises** `ValueError` — for an empty seed list, a negative iteration budget, a population below one, or a non-finite/negative tolerance. Also `ValueError` when `allow_slide_b=False` and the mount is degenerate (the pivots are less than `MIN_MOUNT_SPACING_MM` apart).
- **Notes.**
  - With `allow_slide_b=False` the motors stay where the user put them, `d = ||B - A||` is fixed, and the search covers the **two** dimensions `[a, b]`.
  - With `allow_slide_b=True` pivot A and the unit axis `e_x = (B - A)/||B - A||` are held fixed while the spacing slides along that axis, and the search covers the **three** dimensions `[d, a, b]`. The upper spacing comes from `slide_bounds`, so both pivots stay inside the safe envelope.
  - **Candidates are scored at the verification density**, because the ordinary sampling can miss the critical samples of a path altogether and a design that only holds there is not a valid packaging answer — its motion leaves the box between two samples.
  - After the search, the kept candidates are re-verified one by one at the dense density and the first that survives wins. If none survives, the best candidate is used as a fallback so the caller still gets a diagnostic.
  - The winner is finally reported at **both** densities, and the envelope is checked again on every dense frame.
  - `config.d_bounds` do not constrain the search: in packaging mode the chassis spacing comes from the motor placement inside the box.

---

### 7.6 `src/five_bar/io.py` — Import and export

**Role.** The boundary where data leaves the application. Task-path import, JSON export, CSV motion export, and the value coercion that keeps the output strictly valid JSON.

**Import surface.** `from .types import ...` and `from .packaging import MotorMount, PackagedReport, PackagingBox`. Qt-free, so it is usable headless.

**Public API:** `CSV_HEADER`, `load_path`, `load_path_points`, `sample_paths`, `export_json`, `export_csv`, `read_motion_csv`, `sample_progress`, `result_to_dict`.

`CSV_HEADER = "progress,q1_deg,q2_deg,foot_x_mm,foot_y_mm,mu1,mu2"`

#### `_looks_numeric(text)`

- **Parameters** — `text` : `str` — the stripped cell content.
- **Returns** `bool` — `True` when `float(text)` would succeed.
- **Notes.** `nan` and `inf` parse as floats, so a cell holding one of them counts as numeric here and is rejected later by the finiteness check.

#### `load_path_points(rows, name='', closed=False)`

- **Parameters** — `rows` : `Iterable[Sequence[float]]` — the foot positions in mm; `name` : `str` — the label carried by the returned path; `closed` : `bool` — `True` for a cyclic path.
- **Returns** `TaskPath` — the validated path.
- **Raises** `ValueError` — when a row does not hold exactly two numbers, when a number is not finite, or when fewer than two points are supplied. The message names the offending row index.

#### `load_path(path)`

- **Parameters** — `path` : `str | Path` — the CSV file to read.
- **Returns** `TaskPath` — the imported path, **open** (`closed=False`). The file stem becomes the path label.
- **Raises** `ValueError` — when the file cannot be read, when a row is malformed or not finite, or when fewer than two points are present. The message names the offending line number.
- **Notes.** The file holds one point per line, two comma-separated numbers per row. **A first row of text is detected as a header and skipped** — the test is that *every* cell of the first row fails to parse as a number. A row that reads as a number is data even when it is malformed. The file is read with `encoding="utf-8-sig"`, so a byte-order mark is tolerated.

#### `sample_paths()`

- **Parameters** — none.
- **Returns** `list[TaskPath]` — the built-in stepping-path examples, each with a descriptive name and a closed flag.
- **Notes.** The four examples, authored for a chassis spacing of `REFERENCE_BASE_SPACING_MM = 120.0` mm:

| Name | Closed | Points (mm) |
|---|---|---|
| `square-12mm` | yes | `(54,-124) (66,-124) (66,-112) (54,-112)` |
| `step-lift` | no | `(48,-118) (48,-124) (66,-124) (66,-118)` |
| `sweep-open` | no | `(45,-120) (75,-120)` |
| `triangle-closed` | yes | `(54,-112) (66,-112) (60,-124)` |

#### `sample_progress(report)`

- **Parameters** — `report` : `PathEvalReport` — its `p_target` holds the resampled targets.
- **Returns** `np.ndarray`, `(N,)` float64 — the normalized cumulative arc length along the resampled path, running from 0 on the first sample to 1 on the last one and never decreasing. An empty array for an empty report.

#### `_as_report(result)` / `_as_optimization(result)`

Small coercions that let every export function accept **either** an `OptimizationResult` or a bare `PathEvalReport`. `_as_report` always returns the report; `_as_optimization` returns the optimization result or `None` when a bare report was supplied.

#### `_json_safe(value)`

- **Parameters** — `value` : `Any`.
- **Returns** `Any` — a value that `json.dump(..., allow_nan=False)` accepts.
- **Notes.** Non-finite floats become `None`; NumPy scalars become Python scalars; `np.ndarray` becomes a nested list; mappings become dicts with string keys; lists and tuples become lists. A `bool` is checked **before** the integer check, because `bool` is a subclass of `int` in Python. Anything else falls back to `str(value)`.

#### `_packaging_payload(box, mount, packaged_report)`

- **Parameters** — `box` : `PackagingBox | None`; `mount` : `MotorMount | None`; `packaged_report` : `PackagedReport | None`.
- **Returns** `dict[str, Any] | None` — the packaging section, or `None` when no box was supplied.

#### `result_to_dict(result, box=None, mount=None, packaged_report=None)`

- **Parameters** — `result` : `OptimizationResult | PathEvalReport` — the result to describe. **A bare report carries no design vector, so the design fields are `None`.** The remaining three are the optional packaging context.
- **Returns** `dict[str, Any]` — the payload, ready for `json.dump`.
- **Notes.** The payload keys are:

| Key | Content |
|---|---|
| `schema` | `"five-bar/optimization-result/1"` |
| `design` | `{d_mm, a_mm, b_mm}` or `null` |
| `design_vector` | `[d, a, b]` or `null` |
| `length_mm`, `objective`, `penalty` | the three scores |
| `feasible`, `found_feasible`, `verified_feasible`, `success` | the verdicts |
| `rejection_reasons` | the sorted list of codes |
| `violations` | the eight terms |
| `runtime_s`, `n_evaluations` | the run statistics |
| `max_fk_residual`, `max_loop_residual` | the reconstruction residuals in mm |
| `obs_mu1_min`, `obs_mu2_min` | the observed margins |
| `max_step_deg`, `boundary_step_deg` | the continuity figures |
| `n_samples`, `n_valid` | the sample counts |
| `angle_unit` | always `"degrees"` |
| `seeds`, `seed_summary` | the per-seed summary |
| `baseline`, `improvement` | the baseline comparison |
| `q1_deg`, `q2_deg` | the tracked angles in degrees, as flat lists |
| `samples` | one record per sample: `index`, `progress`, `q1_deg`, `q2_deg`, `foot_x_mm`, `foot_y_mm`, `target_x_mm`, `target_y_mm`, `mu1`, `mu2`, `valid`, `sigma_fk` |
| `packaging` | present only when a box was supplied: box dimensions, wall clearance, safe bounds, motor placement, envelope verdict |

- **Notes.** The whole payload is passed through `_json_safe` before it is returned, so non-finite numbers are already `null` at this point.

#### `export_json(result, path, box=None, mount=None, packaged_report=None)`

- **Parameters** — as above, plus `path` : `str | Path` — the target file. **Missing parent directories are created.**
- **Returns** `Path` — the file that was written.
- **Notes.** Angles go out in degrees, and every non-finite number becomes `null`. The file is serialized with `allow_nan=False`, so it always parses with the stock `json` module.

#### `_csv_number(value)`

- **Parameters** — `value` : `Any` — the number to format.
- **Returns** `str` — the text form. **The representation round-trips exactly** (`repr` of the float).
- **Notes.** `nan` becomes `"nan"`, `inf` becomes `"inf"` or `"-inf"`.

#### `export_csv(result, path)`

- **Parameters** — `result` : `OptimizationResult | PathEvalReport` — the result whose report holds the samples; `path` : `str | Path` — the target file. Missing parent directories are created.
- **Returns** `Path` — the file that was written.
- **Notes.** One row per sample with the columns `progress`, `q1_deg`, `q2_deg`, `foot_x_mm`, `foot_y_mm`, `mu1`, `mu2`. Angles are in degrees; the progress runs from 0 to 1. The file is written with `newline="\n"` so the line endings are identical on every platform.

#### `read_motion_csv(path)`

- **Parameters** — `path` : `str | Path` — the CSV file to read.
- **Returns** `dict[str, list[float]]` — one list of floats per column, keyed by the column name.
- **Raises** `ValueError` — when the file is empty, or when a row does not hold the same number of cells as the header.

---

### 7.7 `src/five_bar/diagnostics.py` — Diagnostic figures

**Role.** Every Matplotlib figure the application produces. Each figure is built on a bare `Figure` and bound to an Agg canvas, so **nothing here touches the global pyplot registry and no figure can pop up a window**. `matplotlib.pyplot.show` is never called; the functions return the figure and let the caller decide what to do with it.

**Import surface.** `from .types import ...`, `from .kinematics import forward_kinematics`, `from .io import sample_progress`, `from .packaging import MotorMount, PackagingBox, local_to_world`. Qt-free.

**Public API:** `plot_mechanism`, `plot_margins`, `plot_comparison`, `plot_penalties`, `plot_packaging_box`, `draw_packaging_overlay`, and the four colour constants.

**Colours:** `CHASSIS_COLOR = "0.25"` (grey), `LEFT_COLOR = "tab:blue"`, `RIGHT_COLOR = "tab:orange"`, `FOOT_COLOR = "k"` (black).

#### `_select_offscreen_backend()`

Forces the Agg backend when the session has no display. The figures never use pyplot, so this only guards against a later import of pyplot picking an interactive backend that cannot open a window.

#### `_new_figure(*args, **kwargs)`

- **Parameters** — forwarded to `matplotlib.figure.Figure`.
- **Returns** `Figure` — the new figure, already carrying an Agg canvas.

#### `_resolve_foot(params, q, foot_or_branch)`

- **Parameters** — `params` : `MechanismParams`; `q` : `np.ndarray`, `(2,)` — the actuated angles in radians; `foot_or_branch` : `object` — either a `(2,)` foot position in mm or a branch sign of `-1` or `+1`.
- **Returns** `np.ndarray`, `(2,)` — the foot position in mm.
- **Raises** `ValueError` — when the argument is neither a foot position nor a valid branch sign, or when the requested branch does not exist.
- **Notes.** Forward kinematics has two roots for a given pair of joint angles, so the caller must state which one it tracked. This is why `plot_mechanism` takes `foot_or_branch` rather than just `q`.

#### `_legend_label(text)`

- **Parameters** — `text` : `str | None` — the wanted legend entry. `None` means the artist carries no entry.
- **Returns** `str` — the label to hand to Matplotlib.

#### `_draw_link(axes, params, q, foot, left_color, right_color, chassis_color=CHASSIS_COLOR, label=None, show_joint_labels=True)`

- **Parameters** — `axes` : the Axes to draw on; `params` : `MechanismParams`; `q` : `(2,)` actuated angles in radians; `foot` : `(2,)` the tracked foot position in mm; `left_color`, `right_color`, `chassis_color` : `str` — the colours of the two chains and of the ground bar; `label` : `str | None` — an optional legend label; `show_joint_labels` : `bool` — whether the joint markers get their own legend entries.
- **Returns** `None`.
- **Notes.** The mechanism has **five bars**: the ground chassis from A to B, the two proximal links A→E and B→F, and the two distal links E→P and F→P. Each one is drawn as its own segment. **The two knees are never joined to each other**, because the mechanism has no such bar and the line would read as a sixth one.

#### `draw_packaging_overlay(axes, box)`

- **Parameters** — `axes` : the Axes to draw on; `box` : `PackagingBox` — the box to draw.
- **Returns** `dict[str, Any]` — the artists that were created, keyed by their role.
- **Notes.** Three parts: the bold outer boundary of the box, the dashed inner boundary of the safe envelope with the forbidden wall margin shaded, and the 5×5 major grid with a label stating the cell size. The caller keeps the returned dictionary so it can remove them again when the box changes — `app.py` does exactly that in `_AnimationView._clear_packaging`.

#### `plot_packaging_box(box)`

- **Parameters** — `box` : `PackagingBox` — the box to draw.
- **Returns** `Figure` — a new figure with the box alone.

#### `plot_mechanism(params, q, foot_or_branch, path=None, box=None, mount=None)`

- **Parameters** — `params` : `MechanismParams`; `q` : `(2,)` actuated angles in radians; `foot_or_branch` : the tracked foot position as a `(2,)` array **or** the tracked branch sign as `-1` or `+1`; `path` : `TaskPath | None` — an optional target path drawn underneath; `box` : `PackagingBox | None` — an optional packaging box overlay; `mount` : `MotorMount | None` — the chassis motor placement.
- **Returns** `Figure` — the new figure.
- **Notes.** When a box and a mount are both given, the mechanism is placed inside the box; the overlay is drawn over the mechanism, so the mechanism has to be in the frame of the box.
- **Notes.** The signature grew beyond the original `spec.md`: `spec.md` §12.1 lists `plot_mechanism(params, q, foot_or_branch, path=None)`. The `box` and `mount` parameters were added by Task 05.

#### `plot_margins(report, config)`

- **Parameters** — `report` : `PathEvalReport` — the evaluated report; `config` : `EvalConfig` — the configuration the report was produced with.
- **Returns** `Figure` — a new figure with two stacked panels.
- **Notes.** **The config is required because the report holds observed minima, not the configured thresholds.** The thresholds are what the design has to satisfy, so they cannot be recovered from the report.

#### `_first_valid_index(report)`

- **Parameters** — `report` : `PathEvalReport` — the report to scan.
- **Returns** `int` — the index of the first valid sample, or `0` when no sample is valid.

#### `plot_comparison(base_params, base_report, opt_params, opt_report)`

- **Parameters** — `base_params` : `MechanismParams` — the baseline design; `base_report` : `PathEvalReport` — its evaluation; `opt_params` : `MechanismParams` — the optimized design; `opt_report` : `PathEvalReport` — its evaluation.
- **Returns** `Figure` — the new figure.
- **Notes.** Overlays the two designs: their foot trajectories and their link geometry. **Both parameter sets are needed** because a report holds `2a + 2b` but not `d`, `a`, `b` separately.

#### `plot_penalties(report)`

- **Parameters** — `report` : `PathEvalReport` — its `violations` mapping holds the terms.
- **Returns** `Figure` — the new figure.
- **Notes.** Draws the violation terms of an evaluated design as a bar chart.

---

### 7.8 `src/five_bar/app.py` — PySide6 desktop application

`app.py` is the PySide6 desktop front end of the five-bar dimensional optimizer. It is a thin shell over the headless core: every number it displays is produced by `five_bar.evaluator`, `five_bar.optimizer`, `five_bar.diagnostics`, `five_bar.io`, `five_bar.packaging`, or `five_bar.kinematics`, and the module itself never recomputes kinematics. The core works in radians; the GUI boundary converts to degrees in `AnimationFrame.q_deg`, in `MainWindow._angle_text`, and in the exports (which are written by `five_bar.io`). The long optimization runs in an `OptimizeWorker` living on a `QThread`, so the window stays responsive while the search is going; the worker publishes its outcome through Qt signals. The module also hosts the interactive canvas (`_AnimationView`), a matplotlib canvas that both plays the animation and lets the user draw the target path and place the chassis motors directly on it.

#### Module-level API

**`AnimationFrame`** — frozen dataclass (```dataclass(frozen=True)`), the immutable record of one pose of the mechanism along an evaluated path.

- **Fields**
  - `index: int` — index of the sample in the report.
  - `progress: float` — normalized progress of the sample, from 0 to 1.
  - `q: np.ndarray` — the two actuated angles in radians, shape (2,), float64.
  - `q_deg: np.ndarray` — the same two angles in degrees, shape (2,), float64.
  - `knee_e: np.ndarray` — the left knee position in mm, shape (2,), float64.
  - `knee_f: np.ndarray` — the right knee position in mm, shape (2,), float64.
  - `foot: np.ndarray` — the tracked foot position in mm, shape (2,), float64.
  - `sigma_fk: int` — the tracked forward-kinematics branch label.
  - `valid: bool` — True when the sample carried a tracked configuration.
- **Returns** — an instance; instances are constructed by `build_animation_frames` and `interpolate_frames`.
- **Raises** — none; it is a plain frozen dataclass (assignment raises `dataclasses.FrozenInstanceError`).
- **Notes** — the class docstring calls `progress` the "normalized arc length", but `build_animation_frames` fills it with `index / max(count - 1, 1)`, i.e. a normalized sample index, not an arc length.

**`build_animation_frames(params: MechanismParams, report: PathEvalReport) -> list[AnimationFrame]`**

- **Parameters**
  - `params: MechanismParams` — the link dimensions of the evaluated design; used for `base_left`, `base_right`, and the link length `a`.
  - `report: PathEvalReport` — the evaluated report; read for `q`, `p`, `sigma_fk`, `valid`, and `n_samples`.
- **Returns** — `list[AnimationFrame]`, one frame per sample, in path order.
- **Raises** — nothing explicitly; an inconsistent report (fewer rows than `n_samples`) would raise `IndexError` from numpy.
- **Notes** — the knee positions are computed here in closed form: `knee_e = params.base_left + params.a * [cos(q0), sin(q0)]` and `knee_f = params.base_right + params.a * [cos(q1), sin(q1)]`. The foot starts as the reported `p[index]`; for a sample that is valid and has a non-zero branch, the module calls `five_bar.kinematics.forward_kinematics(angles, params, branch=branch)` and uses `result.p` when it is not `None`, so the drawn foot is the tracked root and not its mirror. `q_deg` is filled with `np.degrees(angles)` — this is one of the two places where the GUI converts radians to degrees.

**`interpolate_frames(frames: list[AnimationFrame], phase: float) -> AnimationFrame`**

- **Parameters**
  - `frames: list[AnimationFrame]` — the frames to walk through; must not be empty.
  - `phase: float` — a position along the whole sequence, documented as `[0, 1)`. Values outside that range are not rejected: the index arithmetic wraps, so a phase of 1.0 lands on the first frame again.
- **Returns** — `AnimationFrame`, the blended frame.
- **Raises** — `ValueError("there are no frames to interpolate")` when `frames` is empty.
- **Notes** — interpolation is a linear blend between the two neighbouring frames: `scaled = phase * count`, `lower = floor(scaled)`, `fraction = scaled - lower`, `first = frames[lower % count]`, `second = frames[(lower + 1) % count]`. The modulo makes the sequence loop seamlessly. If either neighbour is invalid the function returns `first` unblended rather than producing a pose that was never evaluated. The joint angles are blended through the wrapped difference `angle_diff(second.q, first.q)` from `five_bar.kinematics`, so the motion never takes the short way round a branch cut; `progress`, `knee_e`, `knee_f`, and `foot` are interpolated linearly, `sigma_fk` is copied from `first`, and the result is always marked `valid=True`.

**`AnimationEnvelope`** — frozen dataclass, the bounding box of everything the animation draws, in mm.

- **Fields**
  - `x_min: float`, `x_max: float` — the horizontal bounds in mm.
  - `y_min: float`, `y_max: float` — the vertical bounds in mm.
- **Methods**
  - `limits(self, margin: float = 0.15) -> tuple[float, float, float, float]` — returns `(x_min, x_max, y_min, y_max)` with a margin added on every side. The pad is `span * margin` when the span is positive; for a flat envelope the pad falls back to `max(abs(min), 1.0) * margin` so the window never collapses to nothing. Returns a 4-tuple of floats; raises nothing.
- **Notes** — the envelope is the box the animation axes are fitted to, so the mechanism is never drawn outside the visible area.

**`animation_envelope(frames: list[AnimationFrame], params: MechanismParams, target_points: np.ndarray | None = None) -> AnimationEnvelope`**

- **Parameters**
  - `frames: list[AnimationFrame]` — the frames of the trajectory.
  - `params: MechanismParams` — the link dimensions of the trajectory; supplies the two base pivots.
  - `target_points: np.ndarray | None` — the target path points in mm, shape (N, 2); `None` means no target is included.
- **Returns** — `AnimationEnvelope`, the bounding box of the whole trajectory.
- **Raises** — nothing; a reshape of a malformed array would raise from numpy.
- **Notes** — the box always contains the two base pivots (`params.base_left`, `params.base_right`), plus `knee_e`, `knee_f`, and `foot` of every **valid** frame; invalid frames are skipped because their foot position is undefined. The target points are added when they are given and non-empty. Rows that are not finite are dropped before the min/max is taken. If nothing finite remains the function returns `AnimationEnvelope(0.0, 0.0, 0.0, 0.0)`.

**`OptimizeWorker(QObject)`** — the worker that runs the search off the GUI thread. It owns no widgets.

- **Signals**
  - `finished = Signal(object)` — carries the finished result: an `OptimizationResult` for the plain search or a `PackagedOptimizationResult` for the packaging-aware search.
  - `failed = Signal(str)` — carries the failure text, formatted as `f"{type(exc).__name__}: {exc}"`.
- **`__init__(self, path: TaskPath, config: EvalConfig, seeds: tuple[int, ...], max_iterations: int, population_size: int, baseline: MechanismParams | None = None, box: PackagingBox | None = None, mount: MotorMount | None = None, allow_slide_b: bool = False) -> None`**
  - **Parameters** — `path`: the task path to follow. `config`: the evaluation configuration. `seeds`: the random seeds of the search, coerced to a tuple of ints. `max_iterations`: the generation budget, coerced to int. `population_size`: the population size, coerced to int. `baseline`: the optional baseline design. `box`: the optional packaging box. `mount`: the optional motor placement inside the box. `allow_slide_b`: True when the optimizer may slide pivot B along the A-B axis.
  - **Returns** — `None`; the instance is moved to a `QThread` by the caller.
  - **Raises** — nothing.
  - **Notes** — the packaging search is chosen only when **both** `box` and `mount` are given.
- **`run(self) -> None`** (decorated ```Slot()`, triggered by `QThread.started`)
  - **Returns** — `None`.
  - **Raises** — never: every exception is caught and republished through `failed`.
  - **Notes** — packaged branch (`box is not None and mount is not None`): calls `optimize_packaged_design(path, config, box, mount, allow_slide_b=..., seeds=..., max_iterations=..., population_size=..., baseline=...)`. Plain branch: calls `optimize_design(path, config, seeds=..., max_iterations=..., population_size=..., baseline=...)`. On success the result is emitted through `finished`; on any exception the text `"{type}: {message}"` is emitted through `failed`.

**`_spin(minimum: float, maximum: float, value: float, decimals: int = 3, step: float = 1.0) -> QDoubleSpinBox`**

- **Parameters** — `minimum`, `maximum`: the allowed range of the box. `value`: the initial value. `decimals`: the number of decimals shown. `step`: the single step.
- **Returns** — a new `QDoubleSpinBox` with the range, decimals, single step, and value already applied.
- **Raises** — nothing (the range is clamped by Qt if it is invalid).
- **Notes** — a private factory used by every numeric input of the window; the decimals and step differ per field.

**`MainWindow(QMainWindow)`** — the application window; documented in full under *Class: MainWindow* below.

**`_AnimationView`** — the interactive matplotlib canvas; documented in full under *Class: _AnimationView* below.

**`run(path: str | Path | None = None, closed: bool = False) -> int`**

- **Parameters**
  - `path: str | Path | None` — an optional CSV task path to load at startup; `None` keeps the built-in example.
  - `closed: bool` — True to treat the loaded path as a cyclic path.
- **Returns** — `int`, the exit code of the Qt event loop.
- **Raises** — nothing caught: a malformed CSV raises `ValueError` out of `MainWindow.load_csv`.
- **Notes** — the QApplication ownership logic: `QApplication.instance()` is queried first; if an application already exists it is reused and `owns` stays False. Only when no instance exists is a new `QApplication(sys.argv)` created. The window is built, the CSV is loaded if `path` is not `None`, and the window is shown. If the application was **not** owned by this call the function returns 0 immediately and does **not** start the event loop — the caller keeps running the loop. Otherwise it returns `int(application.exec())`.

**`main(argv: list[str] | None = None) -> int`**

- **Parameters** — `argv: list[str] | None`: the arguments to parse; `None` makes `argparse` read `sys.argv[1:]`.
- **Returns** — `int`, the process exit code.
- **Raises** — `SystemExit` from `argparse` on a bad flag, and `ValueError` from a malformed `--path` CSV.
- **Notes** — `argparse` is imported inside the function. The parser is `prog="five-bar"` with the description "Dimensional optimization of a planar five-bar leg mechanism.". The flags are:
  - `--path` — default `None`; "CSV file with the x,y foot positions in mm to load at startup"; passed to `run(path=...)`.
  - `--closed` — `action="store_true"`, default `False`; "treat the imported path as a closed cycle"; passed to `run(closed=...)`.
  - `--version` — `action="store_true"`, default `False`; "print the version and exit". When set, the function imports `__version__` from the package, prints `f"five-bar {__version__}"`, and returns 0 without starting the GUI.
  - Without `--version` the function ends with `return run(path=arguments.path, closed=arguments.closed)`.

#### Class `MainWindow`

The window is a `QMainWindow` titled "Five-bar dimensional optimizer", resized to 2000x500. Its central widget holds a horizontal layout: on the left a vertical column of seven `QGroupBox` form panels — **Task path**, **Packaging box**, **Canvas editor**, **Design**, **Bounds**, **Optimization**, **Export** — followed by a stack of status labels and a stretch; on the right a `QTabWidget` with five pages — **Mechanism**, **Margins**, **Violations**, **Comparison**, **Animation** — where the Animation page hosts the `_AnimationView` canvas and the play/scrub/fit controls. Every widget carries a stable attribute name so the whole surface can be driven from a test without reaching into the layout. The constructor builds the panels, assembles them, synchronizes the path controls, applies the packaging state, and loads the startup animation; it starts with the first built-in example from `sample_paths()` and no analysis.

**Signals / slots**

- The only ```Slot()`-decorated method in the module is `OptimizeWorker.run`, triggered by `QThread.started`.
- `MainWindow` declares no signals of its own. Its handlers are ordinary methods (not decorated with ```Slot`) connected to widget signals: `_on_example_changed`, `_on_import_clicked`, `_on_closed_toggled`, `_on_packaging_toggled`, `_on_packaging_field_changed`, `_on_keep_horizontal_toggled`, `_on_slide_b_toggled`, `_on_mode_changed`, `_on_undo_point_clicked`, `_on_clear_path_clicked`, `_on_smoothing_slider_changed`, `_on_smoothing_spin_changed`, `_on_joint_limits_toggled`, `_on_analyze_clicked`, `_on_optimize_clicked`, `_on_compare_clicked`, `_on_export_json_clicked`, `_on_export_csv_clicked`, `_on_animation_clicked`, `_on_animation_fit_clicked`, `_on_animation_slider_changed`, `_on_animation_tick` (from the `QTimer`), `_on_optimize_finished`, `_on_optimize_failed`, and `_on_thread_finished` (from the worker and the thread).
- Three `_AnimationView` callbacks are assigned from the window: `animation_view.on_motor_dragged = self._on_motor_dragged`, `on_point_added = self._on_point_added`, `on_stroke_finished = self._on_stroke_finished`.

**Widget tree (built by the `_build_*` methods)**

- `_build_task_panel` → **Task path** `QGroupBox` with a `QFormLayout`: `path_combo` (`QComboBox` of the built-in examples from `sample_paths()`, the `TaskPath` stored as item data, row label "built-in example"), `import_button` (`QPushButton` "Import CSV..."), `closed_check` (`QCheckBox` "Closed path", row label "path type").
- `_build_packaging_panel` → **Packaging box** `QGroupBox`: `packaging_check` (`QCheckBox` "Packaging mode"), `box_width_spin` and `box_height_spin` (`QDoubleSpinBox`, 10.0–5000.0, default 250.0, 2 decimals, step 10.0), `clearance_spin` (0.0–1000.0, default 5.0, step 1.0), `motor_a_x_spin` (0.0–5000.0, default 65.0), `motor_a_y_spin` (default 210.0), `motor_b_x_spin` (default 185.0), `motor_b_y_spin` (default 210.0) — all four motor boxes 2 decimals, step 1.0 — `keep_horizontal_check` (`QCheckBox` "Keep A-B horizontal"), `slide_b_check` (`QCheckBox` "Allow optimizer to slide B along A-B axis"), and `grid_label` (`QLabel` showing `box.grid_label`). All seven numeric fields connect `valueChanged` to `_on_packaging_field_changed`.
- `_build_canvas_panel` → **Canvas editor** `QGroupBox`: `canvas_mode_combo` (`QComboBox` with four items — "View / Pan-Zoom" → `"view"`, "Place Motors (Drag A / B)" → `"motors"`, "Draw: Click Waypoints" → `"waypoints"`, "Draw: Freehand Drag" → `"freehand"`), `undo_point_button` (`QPushButton` "Undo Point"), `clear_path_button` (`QPushButton` "Clear Path"), `smoothing_slider` (`QSlider`, horizontal, 0–10, value 0), `smoothing_spin` (`QSpinBox`, 0–10, value 0), `path_info_label` (`QLabel`, initially "no drawn path").
- `_build_design_panel` → **Design** `QGroupBox`: `d_spin` (1.0–2000.0, default 120.0), `a_spin` (default 90.0), `b_spin` (default 60.0), `mode_combo` (`QComboBox` over `WORKING_MODES`, labelled with `MODE_NAMES`), `joint_limits_check` (`QCheckBox` "Apply joint limits"), `joint_low_spin` (-180.0–180.0, default -180.0, 1 decimal, step 5.0, disabled until the check is on), `joint_high_spin` (default 180.0), `mu1_spin` and `mu2_spin` (0.0–1.0, default 0.05, 4 decimals, step 0.01), `spacing_spin` (0.1–100.0, default 5.0, 3 decimals, step 1.0).
- `_build_bounds_panel` → **Bounds** `QGroupBox`: the six editable search bounds — `d_min_spin` (default 60.0), `d_max_spin` (260.0), `a_min_spin` (40.0), `a_max_spin` (200.0), `b_min_spin` (20.0), `b_max_spin` (120.0), all in 1.0–2000.0.
- `_build_optimization_panel` → **Optimization** `QGroupBox`: `seeds_spin` (`QSpinBox` 1–64, value 2), `max_iter_spin` (`QSpinBox` 1–5000, value 30), `population_spin` (`QSpinBox` 1–200, value 12), `baseline_d_spin` (120.0), `baseline_a_spin` (90.0), `baseline_b_spin` (60.0), `analyze_button` ("Analyze current design"), `optimize_button` ("Optimize"), `compare_button` ("Compare with baseline"), `optimize_status` (`QLabel`, initially "idle").
- `_build_export_panel` → **Export** `QGroupBox`: `export_json_button` ("Export JSON"), `export_csv_button` ("Export CSV"), `export_path_edit` (read-only `QLineEdit`, row label "last written").
- `_build_plot_area` → `plot_tabs` (`QTabWidget`) with the five pages `mechanism_page`, `margins_page`, `violations_page`, `comparison_page`, `animation_page`; the Animation page holds `animation_view` (`_AnimationView`), `animation_button` ("Play / pause"), `animation_slider` (`QSlider`, horizontal, 0–1000, "Scrub through the motion"), `animation_fit_button` ("Fit / Reset View"), and `animation_timer` (`QTimer`, interval 40 ms, connected to `_on_animation_tick`).
- `_build_status_area` → the seven status `QLabel`s: `status_label`, `objective_label`, `reasons_label`, `margin_label`, `residual_label`, `angle_label`, `packaging_label`.
- `_assemble` → puts the seven group boxes and the status column into the left vertical layout and the tab widget into the right side of the central horizontal layout.

**State accessors**

- `current_box(self) -> PackagingBox` — builds a `PackagingBox` from `box_width_spin`, `box_height_spin`, and `clearance_spin` (width, height, wall clearance in mm). Raises nothing.
- `current_mount(self) -> MotorMount` — builds a `MotorMount` from the four motor spin boxes; `motor_a` is `(motor_a_x, motor_a_y)` and `motor_b` is `(motor_b_x, motor_b_y)`, both in box coordinates.
- `current_params(self) -> MechanismParams` — builds the design from `d_spin`, `a_spin`, `b_spin`; in packaging mode `d` is replaced by `current_mount().distance`, because the pivots have to sit where the user put them, so the spacing input is read only outside packaging mode.
- `current_baseline_params(self) -> MechanismParams` — builds the baseline design from `baseline_d_spin`, `baseline_a_spin`, `baseline_b_spin`.
- `current_path(self) -> TaskPath` — returns the task path with the current open/closed choice: in packaging mode the path is the drawn path when one exists and the built-in example placed inside the box otherwise, named "drawn path" or "<name> (packaged)"; outside packaging mode the stored path is returned unchanged when its `closed` flag already matches the toggle, otherwise a copy with the toggled flag is built.
- `raw_path_points(self) -> tuple[tuple[float, float], ...]` (property) — the raw vertices of the drawn path in box coordinates, a copy of `self._raw_path_points`.
- `out_of_box(self) -> bool` (property) — True while the mechanism leaves the safe envelope of the box; mirrors `self._out_of_box`.
- `packaged_target_points(self) -> np.ndarray` — the target path in box coordinates, shape (N, 2): the smoothed drawn path when one was drawn, otherwise `packaged_example_points()`.
- `smoothed_path_points(self) -> np.ndarray` — the drawn path after the current smoothing level was applied, shape (N, 2); calls `smooth_path_points(raw, self._smooth_level, closed=..., box=self.current_box())` on the raw vertices, so the raw vertices are never touched and level 0 restores the original path exactly; returns an empty (0, 2) array when nothing was drawn.
- `packaged_example_points(self) -> np.ndarray` — the built-in example placed inside the box: the example points are shifted in x by `0.5 * (mount.distance - REFERENCE_BASE_SPACING_MM)` (the examples are authored for a chassis of `REFERENCE_BASE_SPACING_MM` mm) and then mapped with `local_to_world(local, mount)`.
- `current_config(self) -> EvalConfig` — builds the evaluation configuration from the Design and Bounds panels: `mode` from `mode_combo.currentData()`, the three bound pairs, `sample_spacing_mm` from `spacing_spin`, `mu1_min` and `mu2_min` from the threshold boxes, and `joint_limits_rad` converted from degrees to radians when `joint_limits_check` is on. Raises `ValueError("the joint limit high value must be above the low value")` when the high limit is not above the low limit.

**Actions**

- `analyze(self) -> PathEvalReport` — evaluates the current design and shows the verdict: reads `current_params()`, `current_path()`, `current_config()`; in packaging mode it calls `evaluate_packaged_design(params, path, config, box, mount)`, stores the packaged report and the `out_of_box` flag, raises `ValueError("the packaged evaluation produced no report")` when the packaged report has none, and shows the packaged report; otherwise it calls `evaluate_design(params, path, config)` and shows the plain report. Both branches store `_analysis`/`_analysis_params` and refresh the plots.
- `optimize(self) -> None` — starts the search in the background thread: returns immediately when a thread is already running, otherwise builds an `OptimizeWorker` with the current path, config, baseline, seeds `tuple(range(seeds_spin.value()))`, the iteration and population budgets, and (in packaging mode) the box, mount, and `allow_slide_b`; moves it to a new `QThread`, connects the worker signals to the window slots and the thread quit, disables the optimize button, sets the status to "optimizing ...", and starts the thread.
- `compare(self) -> bool` — renders the comparison view: evaluates the baseline with `evaluate_design(baseline, self._chassis_path(), config)`, evaluates the current design if it has not been analyzed yet, draws `plot_comparison(...)` into the comparison page, rebuilds the animation frames from the compared design, and switches to the comparison tab; returns False and reports the failure in the status label when anything raises, True otherwise.
- `export_json(self) -> Path` — writes the current result as JSON to `export_directory / f"{self._path.name}-design.json"` via `export_json(result, target, box=..., mount=..., packaged_report=self._packaged_report)`, where the box and mount are supplied only in packaging mode; writes the path into `export_path_edit` and returns it.
- `export_csv(self) -> Path` — writes the current result as CSV to `export_directory / f"{self._path.name}-motion.csv"` via `export_csv(result, target)`, records the path in `export_path_edit`, and returns it.
- `load_csv(self, path: str | Path, closed: bool = False) -> TaskPath` — imports a CSV task path with `load_path(path)`, rebuilds the `TaskPath` with `closed=True` when requested, stores it as `self._path`, synchronizes the path controls, and returns the imported path. Raises `ValueError` from `load_path` for a malformed file.
- `closeEvent(self, event: Any) -> None` — stops the animation timer, quits the worker thread, waits up to 10 s for it, detaches the thread with `setParent(None)` when it is still running so it is not destroyed with the window, and then calls the base implementation.
- `_export_result(self) -> OptimizationResult` — returns the finished optimization result, or, when no search has run, analyses the current design and wraps that report into a synthetic `OptimizationResult` (success/found_feasible/verified_feasible from `report.feasible`, `x=params.as_array()`, `objective=report.objective`, `n_evaluations=1`, `runtime_s=0.0`, empty seed arrays).
- `_show_report(self, report: PathEvalReport, params: MechanismParams) -> None` — fills the status labels from a plain report: the FEASIBLE/INFEASIBLE verdict with the objective and the joined rejection reasons, the objective and the moving link length `2a+2b`, the rejection reasons, the observed margins `mu1`/`mu2`, the FK and loop residuals in mm, and the joint angles through `_angle_text`.
- `_show_packaged_report(self, packaged: PackagedReport) -> None` — fills the status labels from a packaged report: shows the banner `OUT_OF_BOX_MESSAGE` and clears the objective when the design leaves the safe envelope, otherwise the "FEASIBLE (IN BOX)"/"INFEASIBLE" verdict with the objective and link length; always writes the box dimensions, clearance, safe bounds, and envelope overshoot into `packaging_label` (plus the slide range `d` from `slide_bounds` when `slide_b_check` is on) and marks the offending joints on the canvas through `animation_view.set_violations(packaged.violating_points(), packaged.out_of_box)`.
- `_update_packaging_verdict(self) -> None` — re-evaluates the packaged design and refreshes the verdict: reads the current params, path, config, box, and mount (any exception is reported as "packaging failed: ..." in the status label), calls `evaluate_packaged_design`, stores the packaged report and the `out_of_box` flag, and shows the packaged report; it runs after every change of the box, the motors, or the drawn path because the evaluation is cheap.
- `_apply_packaging_state(self) -> None` — pushes the box, the motors, and the drawn path into the canvas: updates `grid_label`, copies the canvas mode into `animation_view.mode`, calls `animation_view.set_packaging(box, mount)` with `None` for both when packaging mode is off, enables or disables `d_spin` (and sets the tooltip "the chassis spacing follows the motor placement in packaging mode"), mirrors the mount distance into `d_spin` in packaging mode, refreshes the drawn path, and refits the animation view when the overlay was rebuilt.
- `_after_packaging_change(self) -> None` — reacts to a change of the box, the motors, or the drawn path: applies the packaging state and, in packaging mode, refreshes the verdict.
- `_refresh_drawn_path(self) -> None` — draws the raw vertices and the smoothed path: writes "{n} raw points | smoothing level {level}" (or "no drawn path") into `path_info_label` and calls `animation_view.set_drawn_path(raw, self.smoothed_path_points())`.
- `_angle_text(self, report: PathEvalReport, params: MechanismParams) -> str` — returns the joint angles of the first valid sample of the report in degrees ("joint angles [deg]: q1 = ..., q2 = ..."), or "joint angles [deg]: no valid sample" when no sample is valid; this is the GUI boundary where radians become degrees.
- `_refresh_plots(self, report: PathEvalReport, params: MechanismParams, config: EvalConfig) -> None` — redraws the diagnostic figures: picks the first valid sample (index 0 when there is none), draws `plot_mechanism` into the mechanism page, `plot_margins(report, config)` into the margins page, `plot_penalties(report)` into the violations page, and loads the animation.
- `_load_animation(self, params: MechanismParams, report: PathEvalReport) -> None` — loads an evaluated trajectory into the animation: builds the frames with `build_animation_frames`, hands them and the target path (mapped through `_drawing_frame`) to `animation_view.set_trajectory`, enables the scrub slider when there are frames, and draws the first pose immediately.
- `_load_startup_animation(self) -> None` — fits the animation axes to the design and the path at startup: with no evaluated motion yet the box holds only the base pivots and the target path of the current task, and the scrub slider is disabled.
- `_chassis_path(self) -> TaskPath` — returns the current target path in the chassis frame of the core evaluator: outside packaging mode it is the path as is, in packaging mode the box-coordinate points are mapped back with `world_to_local(points, self.current_mount())`.
- `_target_in_drawing_frame(self) -> np.ndarray` — returns the current target path in the frame the canvas draws in: the packaged target points in packaging mode (the canvas draws the box), otherwise the plain task path points (the canvas draws the chassis frame).
- `_drawing_frame(self, points: np.ndarray) -> np.ndarray` — maps chassis coordinates into the frame the canvas draws in: the array unchanged outside packaging mode, and `local_to_world(array, self.current_mount())` in packaging mode.
- `_show_figure(self, page: QWidget, figure: Figure) -> None` — puts a figure into a tab page: empties the page layout, deletes the previous widgets, creates a `FigureCanvasQTAgg` and a `NavigationToolbar2QT`, adds both to the layout, draws the canvas, and pushes the drawn view as the home view of the toolbar.
- `_sync_slider_to_phase(self) -> None` — moves the scrub slider to the position of the current animation phase, blocking its signals so the move does not trigger a scrub.

**Handlers**

- `_on_packaging_toggled(self, checked: bool) -> None` — handles the switch between the plain and the packaging view: applies the packaging state, reloads the animation from the last analysis (or the startup animation), and then either refreshes the packaging verdict or clears the packaging labels and the violation markers and writes "packaging mode off".
- `_on_packaging_field_changed(self, value: float) -> None` — reacts to a change of a box, clearance, or motor input: clamps the changed motor into the safe envelope of the box (so a pivot can never be placed behind a wall), mirrors the y coordinate of the other motor when "Keep A-B horizontal" is on, and calls `_after_packaging_change`.
- `_on_keep_horizontal_toggled(self, checked: bool) -> None` — handles the horizontal chassis toggle: copies the y coordinate of motor A onto motor B when the box is checked, then calls `_after_packaging_change`.
- `_on_slide_b_toggled(self, checked: bool) -> None` — handles the "allow the optimizer to slide pivot B" toggle by calling `_after_packaging_change`.
- `_on_mode_changed(self, index: int) -> None` — handles a change of the canvas interaction mode by writing the item data of `canvas_mode_combo` into `animation_view.mode`.
- `_on_smoothing_slider_changed(self, value: int) -> None` — takes the smoothing level from the slider: stores it in `_smooth_level`, mirrors it into `smoothing_spin` with its signals blocked, refreshes the drawn path, and calls `_after_packaging_change`.
- `_on_smoothing_spin_changed(self, value: int) -> None` — takes the smoothing level from the spin box: stores it in `_smooth_level`, mirrors it into `smoothing_slider` with its signals blocked, refreshes the drawn path, and calls `_after_packaging_change`.
- `_on_undo_point_clicked(self) -> None` — removes the last vertex of the drawn path, refreshes the drawn path, and calls `_after_packaging_change`.
- `_on_clear_path_clicked(self) -> None` — drops the whole drawn path, refreshes the drawn path, and calls `_after_packaging_change`.
- `_on_motor_dragged(self, which: str, point: np.ndarray) -> None` — moves a chassis motor to the dragged position: clamps the point into the box, writes it into the A or B spin boxes, and mirrors the y coordinate onto the other motor when "Keep A-B horizontal" is on.
- `_on_point_added(self, point: np.ndarray) -> None` — appends a vertex to the drawn path in box coordinates and refreshes the drawn path.
- `_on_stroke_finished(self) -> None` — reacts to the end of a freehand stroke by refreshing the drawn path and calling `_after_packaging_change`.
- `_on_example_changed(self, index: int) -> None` — handles a change of the built-in example: stores the selected `TaskPath` as `self._path`, synchronizes the path controls, and calls `_after_packaging_change`.
- `_on_closed_toggled(self, checked: bool) -> None` — handles the open/closed toggle by replacing `self._path` with `current_path()`.
- `_on_joint_limits_toggled(self, checked: bool) -> None` — enables or disables the two joint limit inputs.
- `_on_import_clicked(self) -> None` — asks for a CSV file with `QFileDialog.getOpenFileName` and imports it with `load_csv(name, closed=self.closed_check.isChecked())`; a `ValueError` is reported as "import failed: ..." in the status label.
- `_on_analyze_clicked(self) -> None` — runs `analyze()` and reports any exception as "analysis failed: ..." in the status label.
- `_on_optimize_clicked(self) -> None` — starts the background search through `optimize()` and reports any exception as "optimization failed: ..." in `optimize_status`.
- `_on_optimize_finished(self, result: Any) -> None` — takes the result of the plain background search: stores it in `_result`, writes `result.x[0..2]` into the d, a, and b spin boxes, stores the report and the parameters, shows the report and refreshes the plots (falling back to a default `EvalConfig()` when `current_config()` raises), and writes the objective, the feasibility flags, the number of evaluations, and the runtime into `optimize_status`. A `PackagedOptimizationResult` is forwarded to `_on_packaged_optimize_finished`.
- `_on_packaged_optimize_finished(self, result: PackagedOptimizationResult) -> None` — takes the result of a packaging-aware search: stores it in `_packaged_result`, writes `result.x[1]` and `result.x[2]` into the a and b spin boxes (the d box is not touched because the chassis spacing follows the mount), writes the four motor positions from `result.mount`, stores the packaged report and the `out_of_box` flag, shows the packaged report and refreshes the plots, and writes the summary into `optimize_status`.
- `_on_optimize_failed(self, message: str) -> None` — reports a failed background search as "optimization failed: {message}" in `optimize_status`.
- `_on_thread_finished(self) -> None` — releases the worker thread: re-enables the optimize button and clears `_thread` and `_worker`.
- `_on_export_json_clicked(self) -> None` — writes the JSON export and reports any failure as "export failed: ..." in the status label.
- `_on_export_csv_clicked(self) -> None` — writes the CSV export and reports any failure as "export failed: ..." in the status label.
- `_on_compare_clicked(self) -> None` — renders the comparison view through `compare()`.
- `_on_animation_clicked(self) -> None` — starts or stops the animation: stops the timer when it runs, otherwise analyses the current design when no frames are loaded (reporting "animation failed: ..." on failure), resets the phase to 0, starts the timer, and switches to the animation tab.
- `_on_animation_fit_clicked(self) -> None` — refits the animation axes to the whole trajectory through `animation_view.fit_view()`.
- `_on_animation_slider_changed(self, value: int) -> None` — scrubs to the frame the slider points at: stops the timer, converts the slider value into a phase in [0, 1], interpolates the frames, and draws the resulting pose.
- `_on_animation_tick(self) -> None` — advances the animation by one step: the phase is increased by 0.01 modulo 1.0, the frames are interpolated, the pose is drawn, and the slider is synchronized to the new phase.

#### Class `_AnimationView`

`_AnimationView` is the interactive matplotlib canvas of the Animation tab. It is a plain Python class (not a Qt widget and not a `FigureCanvasQTAgg` subclass) that **contains** a `FigureCanvasQTAgg` (`self.canvas`) and a `NavigationToolbar2QT` (`self.toolbar`), both parented to the tab page it is given. It serves two purposes at once: it plays the animation (one linkage pose per tick, with a short trail behind the foot) and it lets the user edit the scene directly — panning and zooming, dragging the two chassis motors, clicking waypoints of the target path, and freehand drawing. The axes limits follow the trajectory: they are fitted to the envelope when a new trajectory arrives and are deliberately left alone while the animation plays, so a manual pan or zoom survives the ticks.

**Class constants**

- `VIEW_MARGIN = 0.15` — the fraction of the envelope kept empty around the mechanism.
- `WHEEL_FACTOR = 0.8` — the zoom factor of one mouse wheel notch.
- `TRACE_LENGTH = 24` — the number of foot positions kept for the trail.

**`__init__(self, page: QWidget) -> None`** — builds the canvas, the toolbar, and the artists: a `Figure(figsize=(6.0, 6.0))` with one axes (equal aspect, labelled "x [mm]" and "y [mm]", titled "Animated motion"), the five bar artists (`chassis_line`, `left_proximal_line`, `left_distal_line` dashed, `right_proximal_line`, `right_distal_line` dashed — one line per bar so that no line ever joins the left knee to the right pivot), the joint markers (`motor_markers` squares, `left_knee_marker`, `right_knee_marker` circles, `foot_marker` diamond), the `target_line` and the `trace_line`, the `drawn_path_line` and `drawn_waypoints` (purple), the red `violation_markers`, and a legend. It then initializes the state (`envelope`, `_trace`, `_pan_origin`, `_pan_limits`, `box`, `mount`, `packaging_artists`, `mode = "view"`, `out_of_box = False`, `_drag_target`, `_drag_offset`, `_stroke_active`, `_stroke_last`) and the three callbacks (`on_motor_dragged`, `on_point_added`, `on_stroke_finished`), connects the four matplotlib events (`scroll_event`, `button_press_event`, `motion_notify_event`, `button_release_event`), and draws the canvas.

**The four interaction modes**

The mode lives in `self.mode` and is set by `MainWindow._on_mode_changed` from the `canvas_mode_combo` item data.

- `"view"` — a left drag pans the canvas; the wheel zooms about the cursor. Clicking does nothing.
- `"motors"` — a left press on a pivot (within `MOTOR_PICK_RADIUS_MM` = 6.0 mm of it) starts dragging that motor; a left press anywhere else falls through to the pan behaviour.
- `"waypoints"` — a left press appends one vertex to the drawn path.
- `"freehand"` — a left press starts a stroke and adds its first vertex; dragging adds further vertices, spaced at least `FREEHAND_MIN_SPACING_MM` apart.

In every mode the toolbar's own pan/zoom modes take precedence: while the navigation toolbar is active the canvas ignores the mouse entirely.

**Methods**

- `set_trajectory(self, frames: list[AnimationFrame], params: MechanismParams, target_points: np.ndarray | None = None, closed: bool = False) -> AnimationEnvelope` — loads a trajectory and fits the axes to it: computes the envelope through `_trajectory_envelope`, clears the trail, draws the target path (closing it by repeating the first point when `closed` is set), fits the view, and returns the envelope.
- `_trajectory_envelope(self, frames: list[AnimationFrame], params: MechanismParams, target_points: np.ndarray | None) -> AnimationEnvelope` — the bounding box of the trajectory in the frame the canvas draws in: without a mount it calls `animation_envelope(frames, params, target_points)` directly, with a mount it first maps every frame's knees and foot into box coordinates with `local_to_world` (`dataclasses.replace`) and then builds the envelope.
- `fit_view(self) -> None` — shows the whole envelope with a margin: with a box the limits are the box plus 5% of its width and height and autoscale is switched off; without a box the limits come from `envelope.limits(self.VIEW_MARGIN)`; with neither, nothing happens. Both paths push the fitted view as the toolbar home view.
- `_push_home_view(self) -> None` — makes the fitted view the home view of the navigation toolbar: the navigation history is dropped first so the home button always returns to the view on screen; failures of the optional `push_current` API are swallowed.
- `update(self, params: MechanismParams, frame: AnimationFrame, trace: bool = True) -> None` — draws one pose: the axis limits are deliberately left alone so a manual pan or zoom is not undone; with a mount the base pivots, the knees, and the foot are placed in the box with `local_to_world`; the chassis, both chains, and the joints are drawn as separate artists, and all of them turn red ("tab:red") while `self.out_of_box` is set. When `trace` is True the foot leaves a trail.
- `_extend_trace(self, frame: AnimationFrame) -> None` — extends the short trail behind the foot: invalid frames are skipped, the trail is trimmed to the last `TRACE_LENGTH` positions, and the `trace_line` is updated.
- `set_packaging(self, box: PackagingBox | None, mount: MotorMount | None) -> bool` — shows the packaging box, its wall margin, and the 5x5 grid: it stores the mount, and when the box is unchanged it leaves the overlay alone and returns False; otherwise it clears the old overlay, draws the new one with `draw_packaging_overlay(self.axes, box)`, and returns True (also True when the box was removed).
- `_clear_packaging(self) -> None` — removes the packaging overlay from the axes: the "outer_line", "inner_line", and "cell_label" artists and the "clearance_patches" and "grid_lines" collections are removed and the artist dictionary is emptied.
- `set_drawn_path(self, raw_points: np.ndarray, smoothed_points: np.ndarray) -> None` — draws the path the user drew: the smoothed vertices go into `drawn_path_line` and the raw vertices into `drawn_waypoints`.
- `set_violations(self, points: np.ndarray, out_of_box: bool) -> None` — marks the joints that leave the safe envelope: stores the `out_of_box` flag and puts the offending points into the red `violation_markers`.
- `_data_point(self, event: Any) -> np.ndarray` — the position of a mouse event in data coordinates, shape (2,), in mm, through the inverted data transform.
- `_clamped_point(self, event: Any) -> np.ndarray` — the position of a mouse event clamped into the safe envelope of the box; without a box the raw point is returned.
- `_pick_motor(self, point: np.ndarray) -> str | None` — the pivot under a point: returns "A" or "B" when the point is within `MOTOR_PICK_RADIUS_MM` (6.0 mm) of `mount.a` or `mount.b`, and `None` otherwise (also `None` when there is no mount).
- `_notify_motor(self, which: str, point: np.ndarray) -> None` — tells the window that a chassis motor moved, by calling `on_motor_dragged(which, point)` when that callback is set.
- `_notify_point(self, point: np.ndarray) -> None` — tells the window that a vertex of the drawn path was added, by calling `on_point_added(point)`.
- `_notify_stroke_finished(self) -> None` — tells the window that a freehand stroke ended, by calling `on_stroke_finished()`.
- `_toolbar_is_active(self) -> bool` — True when the navigation toolbar runs a pan or zoom mode of its own, read from `toolbar.mode`.
- `_is_left_button(self, button: Any) -> bool` (static) — True when a matplotlib mouse button is the left one: it compares the integer value with `MouseButton.LEFT` and falls back to comparing the lower-cased name with "left" when the backend hands out something that is not an int.
- `on_scroll(self, event: Any) -> None` — zooms about the cursor when the wheel turns over the axes: the step is taken from `event.step` and, when that is zero, from the button name ("up" or "down"); the factor is `WHEEL_FACTOR` for a step up and its reciprocal for a step down, and the event is ignored when the step cannot be determined.
- `_zoom_at(self, x_pixels: float, y_pixels: float, factor: float) -> None` — scales the view about one point given in display pixels: the point under the cursor keeps its place, the limits are multiplied about it, and autoscale is switched off.
- `on_press(self, event: Any) -> None` — starts the interaction the current mode asks for: the event is ignored when the toolbar is active, when the button is not the left one, when the press is outside the axes, or when the coordinates are missing. In "motors" mode a press on a pivot starts a drag (the offset between the cursor and the pivot is stored so the pivot does not jump); in "waypoints" mode a vertex is added; in "freehand" mode a stroke is started and its first vertex added; in "view" mode (and on a press that hit no pivot) the pan origin and the limits are stored.
- `on_motion(self, event: Any) -> None` — carries the current interaction out: while a motor is dragged the clamped position minus the drag offset is reported; while a stroke is active a new vertex is reported once it is at least `FREEHAND_MIN_SPACING_MM` away from the last one; otherwise, when a pan is in progress, the limits are shifted by the difference between the start and the current position.
- `on_release(self, event: Any) -> None` — ends the current interaction: the drag target is cleared, an active stroke is closed and reported through `_notify_stroke_finished`, and the pan state is reset.

#### Constants and module-level state

- `MODE_NAMES: dict[tuple[int, int], str]` — the human-readable names of the four working modes, keyed by their sign pair: `(-1, 1) -> "O outward (-1, +1)"`, `(1, -1) -> "X inward (+1, -1)"`, `(-1, -1) -> "<< left-left (-1, -1)"`, `(1, 1) -> ">> right-right (+1, +1)"`. It is used to label the entries of `MainWindow.mode_combo`.
- `OUT_OF_BOX_MESSAGE` — the banner the window shows when the linkage leaves the packaging envelope: `"OUT OF BOX — Linkage exceeds packaging envelope (no valid design output)"`. The design output is dropped because no design that leaves the box is a valid answer.
- `MOTOR_PICK_RADIUS_MM = 6.0` — the pick radius of a chassis motor on the canvas, in mm.
- `__all__` — the exported names: `"AnimationEnvelope"`, `"AnimationFrame"`, `"OptimizeWorker"`, `"MainWindow"`, `"OUT_OF_BOX_MESSAGE"`, `"animation_envelope"`, `"build_animation_frames"`, `"interpolate_frames"`, `"run"`, `"main"`.
- `os.environ.setdefault("QT_API", "PySide6")` — an import-time side effect that pins the Qt binding before PySide6 is imported; it does not overwrite an existing value.
- No other module-level mutable state exists: everything else lives on the window or on the view instances. The `AnimationFrame` and `AnimationEnvelope` dataclasses are frozen.

---

### 7.9 `src/five_bar/__init__.py` and `src/five_bar/__main__.py`

#### `__init__.py` — package surface

**Role.** The package marker. It re-exports the public types and constants so that `from five_bar import EvalConfig` works without reaching into a submodule, and it declares `__version__`.

It exports: `MODE_O`, `MODE_X`, `MODE_LEFT_LEFT`, `MODE_RIGHT_RIGHT`, `WORKING_MODES`, `VIOLATION_KEYS`, `DEFAULT_VIOLATION_WEIGHTS`, `DegenerateGeometryError`, `MechanismParams`, `TaskPath`, `EvalConfig`, `KinematicsResult`, `PathEvalReport`, `OptimizationResult`, and `__version__`.

```python
__version__ = "0.2.0"
```

**Notes.** The re-export uses a *relative* import (`from .types import ...`), so importing the package does not drag in NumPy-heavy computation modules beyond `types` itself. `types.py` imports NumPy, so `import five_bar` does require NumPy — but it does **not** require SciPy, Matplotlib, or PySide6.

#### `__main__.py` — console entry point

**Role.** The `five-bar` console script and `python -m five_bar` both land here.

##### `main(argv=None)`

- **Parameters** — `argv` : `list[str] | None` — the arguments to parse. `sys.argv[1:]` when `None`.
- **Returns** `int` — the process exit code.
- **Notes.** **The Qt import is deferred into the function body.** `from .app import main as app_main` happens inside `main()`, so `import five_bar.__main__` never pulls a GUI toolkit into a headless process. The function delegates to `app.main(argv)` and returns its exit code.

---

## 8. Data-flow walkthroughs

### 8.1 Analyze one design (plain mode)

```
MainWindow.analyze()                       app.py
  ├─ current_params()      -> MechanismParams(d, a, b)      app.py
  ├─ current_path()        -> TaskPath                       app.py
  └─ current_config()      -> EvalConfig                     app.py
       │
       ▼
  evaluate_design(params, path, config)      evaluator.py
    ├─ resample_path(path, config.sample_spacing_mm)          evaluator.py
    │    ├─ _dedup(points)                                    evaluator.py
    │    └─ _sample_at(...)                                   evaluator.py
    ├─ chain_knees(samples, base_left,  a, b, sigma_L)        kinematics.py
    ├─ chain_knees(samples, base_right, a, b, sigma_R)        kinematics.py
    ├─ fk_roots_batch(q_candidate, params)                    kinematics.py
    ├─ margins_batch(q_valid, params, p_valid)               kinematics.py
    └─ penalty_from_violations(length, violations, config)    evaluator.py
       │
       ▼
  PathEvalReport  ->  _show_report(...)  ->  status labels    app.py
                     _refresh_plots(...) ->  4 figures        diagnostics.py
                     _load_animation(...) ->  animation frames app.py
```

### 8.2 Optimize

```
MainWindow.optimize()                       app.py
  └─ OptimizeWorker(path, config, seeds, ...)  ->  QThread    app.py
       │  (thread.started -> OptimizeWorker.run)
       ▼
  optimize_design(path, config, seeds=..., ...)     optimizer.py
    ├─ per seed: differential_evolution(objective, bounds=...)
    │     objective(candidate) -> evaluate_design(...) -> report.objective
    │     _Tracker.observe(candidate, report)
    ├─ selected = tracker.overall
    ├─ verify_design(params, path, config, config.verify_density_factor)
    └─ -> OptimizationResult
       │
       ▼  finished signal
  MainWindow._on_optimize_finished(result)            app.py
    ├─ writes result.x into the d/a/b spin boxes
    ├─ _show_report(result.report, params)
    └─ _refresh_plots(result.report, params, config)
```

**Notes.** The search never re-evaluates the winner: `_Tracker` keeps the `PathEvalReport` alongside the design, and `optimize_design` reuses it.

### 8.3 Packaging mode

```
MainWindow.analyze()  /  optimize()          app.py
  ├─ current_box()      -> PackagingBox        app.py / packaging.py
  ├─ current_mount()    -> MotorMount          app.py / packaging.py
  └─ path in BOX coordinates
       │
       ▼
  evaluate_packaged_design(params, path, config, box, mount)   packaging.py
    ├─ mount = mount.clamped(box)
    ├─ _local_path(path, mount)          -> path in CHASSIS coordinates
    ├─ _config_for_spacing(config, d)    -> d_bounds widened, never narrowed
    ├─ evaluate_design(...)  (core, in the chassis frame)
    ├─ _mechanism_points(params, report, mount) -> knees + foot in BOX coordinates
    ├─ box.overshoot(tracked) + box.overshoot(path.points) -> envelope_violation
    └─ -> PackagedReport (core terms + 'envelope')
       │
       ▼
  _show_packaged_report(packaged)         app.py
    ├─ banner OUT_OF_BOX_MESSAGE when out of box, and the objective is cleared
    ├─ animation_view.set_violations(packaged.violating_points(), out_of_box)
    └─ packaging_label: box size, clearance, safe bounds, overshoot, slide range
```

**The frame discipline.** The core evaluator only ever works in the chassis frame. Packaging mode transforms *in*, evaluates, transforms *out*, and checks the envelope in box coordinates. Nothing in the core knows the box exists.

### 8.4 What the GUI calls, in one list

| GUI action | Core call |
|---|---|
| Analyze | `evaluate_design` or `evaluate_packaged_design` |
| Optimize | `optimize_design` or `optimize_packaged_design` (in `OptimizeWorker.run`) |
| Compare | `evaluate_design` twice, then `plot_comparison` |
| Export JSON | `io.result_to_dict` → `io.export_json` |
| Export CSV | `io.export_csv` |
| Import CSV | `io.load_path` |
| Mechanism tab | `diagnostics.plot_mechanism` |
| Margins tab | `diagnostics.plot_margins` |
| Violations tab | `diagnostics.plot_penalties` |
| Comparison tab | `diagnostics.plot_comparison` |
| Animation tab | `app.build_animation_frames`, `app.interpolate_frames`, `app.animation_envelope` |
| Canvas overlay | `diagnostics.draw_packaging_overlay` |
| Smoothing slider | `packaging.smooth_path_points` |

---

## 9. Configuration reference

### 9.1 `EvalConfig` — the single knob set for the core

`EvalConfig` is frozen. To change a setting, build a new one with `dataclasses.replace` or by passing the field to the constructor.

```python
from dataclasses import replace
from five_bar.types import EvalConfig, MODE_X

cfg = EvalConfig()
cfg = replace(cfg, mode=MODE_X, mu1_min=0.10, mu2_min=0.10)
```

| Field | Default | Effect | Enforced in |
|---|---|---|---|
| `mode` | `MODE_O` | Which working mode the evaluator tracks. A wrong mode makes a reachable path look unreachable. | `evaluator._evaluate` |
| `d_bounds` | `(60.0, 260.0)` | Search interval for the base pivot spacing. Also contributes the `bounds` violation term. | `optimizer.optimize_design`, `evaluator._evaluate` |
| `a_bounds` | `(40.0, 200.0)` | Search interval for the proximal link length. | same |
| `b_bounds` | `(20.0, 120.0)` | Search interval for the distal link length. | same |
| `sample_spacing_mm` | `5.0` | Arc-length spacing of the optimization pass. Smaller is stricter and slower. | `evaluator.evaluate_design` |
| `mu1_min` | `0.05` | Required type-1 margin. Raising it shrinks the feasible set. | `evaluator._evaluate` |
| `mu2_min` | `0.05` | Required type-2 margin. | `evaluator._evaluate` |
| `joint_limits_rad` | `None` | Optional limits on `q1` and `q2` only. `None` disables the check entirely. | `evaluator._evaluate` |
| `fk_residual_tol_mm` | `1e-6` | Tolerance on `|P_FK - P_target|`. | `evaluator.residual_violation` |
| `loop_residual_tol_mm` | `1e-6` | Tolerance on the loop-closure residuals. | `evaluator.residual_violation` |
| `max_step_deg` | `45.0` | Largest allowed angle step between adjacent valid samples. This is the continuity gate. | `evaluator._evaluate` |
| `verify_density_factor` | `5.0` | Multiplier for the verification pass. `1.0` disables the extra density. | `evaluator.verify_design` |
| `violation_weights` | `DEFAULT_VIOLATION_WEIGHTS` | The penalty weights. Must carry exactly the eight `VIOLATION_KEYS`. | `evaluator.penalty_from_violations` |

### 9.2 The penalty weights

Changing a weight changes how the search trades one kind of infeasibility against another. The weights are applied to *partitioned* terms, so they are only comparable within a term.

| Key | Default | What it multiplies |
|---|---|---|
| `bounds` | `1000.0` | mm of bound violation |
| `reach` | `1000.0` | mm of excess beyond the reachable annulus |
| `margin` | `1000.0` | dimensionless margin shortfall |
| `limits` | `100.0` | radians of joint-limit violation |
| `mode` | `10.0` | count of samples where the mode is unavailable |
| `residual` | `1000.0` | mm of residual excess above tolerance |
| `continuity` | `500.0` | radians of excess step above the threshold |
| `degenerate` | `1000.0` | count of degenerate samples |

**The invariants that must hold:**

- Every weight is finite and non-negative. `EvalConfig` rejects anything else, because a negative weight would let an infeasible candidate outscore a feasible one.
- The penalty must exceed `config.l_max` for every infeasible candidate. The `(L_max + 1000.0)` term guarantees this independently of the weights.
- The weights must not make the objective non-continuous. `mode` and `degenerate` are integer counts that change only at branch boundaries, which are measure-zero in design space. All other terms are continuous within a tracked region. **No term is a flat cliff.**

### 9.3 The packaging constants

| Constant | Value | Meaning |
|---|---|---|
| `GRID_DIVISIONS` | `5` | The 5×5 major grid on the packaging canvas. |
| `REFERENCE_BASE_SPACING_MM` | `120.0` | The chassis spacing the built-in example paths were authored for. The GUI shifts the examples by `0.5 * (mount.distance - REFERENCE_BASE_SPACING_MM)` in x before mapping them into the box. |
| `MIN_MOUNT_SPACING_MM` | `1e-3` | Minimum separation between the two pivots. Below it the mount is degenerate and the chassis frame is undefined. |
| `FREEHAND_MIN_SPACING_MM` | `1.5` | Minimum distance between two consecutive freehand stroke vertices. Prevents a dense cloud of near-duplicate points. |
| `SMOOTHING_MAX_LEVEL` | `10` | The upper bound of the smoothing level. |
| `ENVELOPE_TOL_MM` | `1e-9` | Slack applied to every envelope edge in `PackagingBox.contains`. |
| `ENVELOPE_PENALTY_WEIGHT` | `1000.0` | How hard the penalty pushes the mechanism back inside the box. |

### 9.4 GUI-side defaults

These live in `app.py` and are **not** the same as the core defaults. The GUI is the place where a user changes them.

| Widget | Default | Core field it drives |
|---|---|---|
| `d_spin`, `a_spin`, `b_spin` | `120.0`, `90.0`, `60.0` | the analyzed design (not the core defaults) |
| `mode_combo` | `MODE_O` | `EvalConfig.mode` |
| `mu1_spin`, `mu2_spin` | `0.05` | `EvalConfig.mu1_min`, `mu2_min` |
| `spacing_spin` | `5.0` | `EvalConfig.sample_spacing_mm` |
| `joint_low_spin`, `joint_high_spin` | `-180°`, `180°` | `EvalConfig.joint_limits_rad`, when `joint_limits_check` is on |
| `d_min_spin` … `b_max_spin` | `60/260`, `40/200`, `20/120` | the three `*_bounds` fields |
| `seeds_spin` | `2` | the number of optimizer seeds (`tuple(range(seeds_spin.value()))`) |
| `max_iter_spin` | `30` | `max_iterations` |
| `population_spin` | `12` | `population_size` |
| `box_width_spin`, `box_height_spin` | `250.0` | the packaging box |
| `clearance_spin` | `5.0` | the wall clearance |
| `motor_a_*`, `motor_b_*` | `(65, 210)`, `(185, 210)` | the motor placement |
| `smoothing_slider`, `smoothing_spin` | `0` | the smoothing level |
---

## 10. Extension points

### 10.1 Adding a new violation term

This is the change most likely to be wanted, so the touch points are listed explicitly:

1. **`types.py`** — add the code to `VIOLATION_KEYS` and a default weight to `DEFAULT_VIOLATION_WEIGHTS`.
2. **`evaluator.py`** — initialise the term to `0.0` in the `violations` dict in `_evaluate`, and compute it there. The `reasons` tuple and the `feasible` flag are derived from the dict automatically, so no further change is needed there.
3. **`evaluator.penalty_from_violations`** — nothing to change; it iterates over the weight dict.
4. **`packaging.py`** — `evaluate_packaged_design` copies the core violations and loops over `VIOLATION_KEYS`, so it picks the new term up automatically. Confirm the packaged penalty still dominates every feasible length.
5. **`io.py`** — the `violations` mapping is serialized wholesale. No change needed.
6. **`diagnostics.py`** — `plot_penalties` draws the terms from the mapping. Check the bar chart still reads well with nine bars.

**The invariant to re-establish:** a feasible design must still score below every infeasible one. The `(L_max + 1000.0)` term guarantees it as long as the new weight is finite and non-negative.

### 10.2 Adding a working mode

A mode is a `(sigma_L, sigma_R)` pair, so a genuinely new mode would need a new sign combination — there are only four possible pairs of `{-1, +1}`, and all four are already defined. To change the *meaning*, edit `types.MODE_*` and `WORKING_MODES`, then check `WORKING_MODES` in `app.MODE_NAMES` (the GUI labels the combo box from that dict).

### 10.3 Adding a diagnostic figure

Write the function in `diagnostics.py` following the established pattern:

- Build the figure with `_new_figure(...)`, never with `plt.subplots()`.
- Never call `plt.show()`. Return the `Figure`.
- Draw the mechanism with `_draw_link(...)` so the five-bar rule is respected.
- Import it in `app.py` and put it on a page with `_show_figure(page, figure)`.

A test gate in `tests/test_diagnostics.py` should assert that the function returns a `Figure` and that `pyplot.show` was not called.

### 10.4 Changing the optimizer

`optimizer.optimize_design` is a thin wrapper around SciPy's `differential_evolution`. To change the search:

- **A different algorithm** — replace the `differential_evolution` call in `optimize_design`. Keep the contract: the objective is a single scalar, `_Tracker.observe` is called for every scored candidate, and the winner is verified at the dense density.
- **A different objective** — change the `objective` closure. It must stay a scalar, and it must return `report.objective` so that feasible and infeasible candidates remain comparable through the dominance penalty.
- **A different bound set** — the bounds come from `config.d_bounds`, `config.a_bounds`, `config.b_bounds`. Do not hard-code them.

**Do not** re-evaluate the winning candidate. `test_optimize` and the tracker design exist so the report produced during the search is reused.

### 10.5 Adding an export format

Add the function to `io.py`. It must:

- Accept `OptimizationResult | PathEvalReport` via the `_as_report` / `_as_optimization` helpers.
- Convert every non-finite value through `_json_safe` before serializing.
- Convert radians to degrees at the boundary.
- Create missing parent directories.
- Return the written `Path`.

### 10.6 Adding a GUI panel

- Build it in a `_build_*` method on `MainWindow` and add it to the layout in `_assemble`.
- Give every widget a stable attribute name — the test suite drives the whole surface by attribute, and an unnamed widget is untestable.
- Connect the widget signal to an `_on_*` handler. Do not recompute anything in the handler; call the core.
- If the panel changes something the plots depend on, call `_refresh_plots` and `_load_animation`.

### 10.7 What must not change

| Rule | Why |
|---|---|
| The four core modules must stay Qt-free. | Keeps the computation headless and the test suite runnable without a display. `test_core_modules_do_not_import_qt` enforces it. |
| `diagnostics.py` must not import `matplotlib.pyplot`. | Keeps figures off the global registry; no window can pop up. `test_diagnostics_do_not_call_show` enforces the behaviour. |
| The core stays in radians. | Converting earlier would break the `(-pi, pi]` half-open convention that every angle comparison relies on. |
| The GUI must not recompute kinematics. | `test_gui_runs_the_core_not_its_own_math` enforces it. Two implementations of the same math will disagree. |
| The penalty must dominate every feasible length. | Otherwise the optimizer can prefer an infeasible design. `test_penalty_dominates_every_feasible_length` enforces it. |

---

## 11. Testing

### 11.1 Running

```bash
pytest                                  # all 187 tests
pytest -m "not gui"                   # 154 headless tests
pytest tests/test_packaging.py -v      # one module
QT_QPA_PLATFORM=offscreen pytest      # GUI tests without a display
```

The `gui` marker is declared in `pyproject.toml` and applied to the 33 tests that build a real `QApplication`. On a headless machine, `QT_QPA_PLATFORM=offscreen` is required for those to run.

### 11.2 The suite at a glance

| File | Tests | GUI-marked | Phase | What it covers |
|---|---:|---:|---|---|
| `tests/test_kinematics.py` | 40 | 0 | Task 01 | Angle wrapping, the circle solver, FK/IK agreement, mode signs, tangent conventions, the Jacobian, and the singularity margins. |
| `tests/test_evaluator.py` | 46 | 0 | Task 02 | Resampling rules, every rejection reason, the validity mask, `nan` handling, residuals, continuity, joint limits, and the penalty's dominance and continuity properties. |
| `tests/test_optimizer.py` | 20 | 0 | Task 03 | Finding feasible designs, respecting bounds, per-seed reporting, reproducibility, the coarse/dense distinction, baseline comparison, and config immutability. |
| `tests/test_io.py` | 18 | 0 | Task 04 | CSV import (headers, malformed rows, non-finite values), JSON export (degrees, verdicts, runtime, seeds, failure diagnostics, `null` for non-finite), and CSV export. |
| `tests/test_diagnostics.py` | 8 | 0 | Task 04 | Every plot returns a `Figure`, the branch-sign argument works, thresholds are drawn, and no phantom knee-to-knee bar appears. |
| `tests/test_app.py` | 28 | 21 | Task 04 | The Qt-free core rule, offscreen construction, analyze/export behaviour, the animation envelope, pan/zoom/scrub, and four end-to-end scenarios. |
| `tests/test_packaging.py` | 15 | 0 | Task 05 | The Qt-free rule, clamping, the degenerate box, the 5×5 grid, the frame round-trip, the four envelope gates, the slide-bounds rule, and the smoothing properties. |
| `tests/test_app_canvas.py` | 12 | 12 | Task 05 | Slider/spinbox sync, re-smoothing, click and drag clamping, motor dragging, the horizontal lock, the grid and banner, and the packaging export section. |
| **Total** | **187** | **33** | | |

### 11.3 What the suite is actually protecting

The gates are not generic coverage — each one defends a specific property that the rest of the system depends on:

- **Orientation is absolute.** `test_fk_branch_orientation_is_absolute` pins the `sigma_FK` convention with an explicit worked example. An implementation that flips it passes most other tests and is wrong everywhere.
- **The solver never guesses.** `test_forward_kinematics_rejects_missing_branch` and `test_inverse_kinematics_mode_none_selects_nothing` enforce that a root is only selected when the caller states which branch it wants.
- **Tangency has one answer.** `test_tangent_chain_yields_one_knee_with_plus_one` and `test_tangent_chain_blocks_the_minus_mode` pin the `+1` convention and its consequence.
- **The penalty dominates.** `test_penalty_dominates_every_feasible_length` is the property that makes the whole optimization scheme sound.
- **The penalty has no cliff.** `test_penalty_has_no_flat_cliff` protects the search from a discontinuity that would strand the optimizer.
- **Coarse is not dense.** `test_found_feasible_and_verified_feasible_are_distinct` and `test_verify_design_can_fail_where_optimization_passed` keep the two-verdict protocol honest.
- **The core stays headless.** `test_core_modules_do_not_import_qt` and `test_packaging_module_does_not_import_qt` enforce the layering.
- **The GUI delegates.** `test_gui_runs_the_core_not_its_own_math` prevents a second implementation of the kinematics from creeping into the GUI.
- **Smoothing is non-destructive.** `test_smoothing_level_zero_is_identity` and `test_smoothing_is_nondestructive_and_reduces_sharp_corners` protect the raw path.

### 11.4 The full test inventory

<details>
<summary>All 187 test names, by file</summary>

```
tests/test_kinematics.py  (40)
  test_wrap_to_pi_maps_to_half_open_interval
  test_wrap_to_pi_maps_exact_negative_pi_to_positive_pi
  test_angle_diff_maps_antipodal_pairs_to_positive_pi
  test_angle_diff_uses_unwrapped_step_difference
  test_angle_diff_range_is_half_open
  test_circle_relation_classifies_every_case
  test_circle_intersections_returns_two_roots
  test_circle_intersections_external_tangent_returns_one_root
  test_circle_intersections_internal_tangent_returns_one_root
  test_circle_intersections_empty_when_disjoint
  test_circle_intersections_empty_when_concentric_unequal
  test_circle_intersections_raises_on_coincident
  test_forward_kinematics_matches_manual_construction
  test_forward_kinematics_returns_all_roots_without_branch
  test_forward_kinematics_branch_selection_is_deterministic
  test_fk_branch_orientation_is_absolute
  test_fk_branch_labels_have_opposite_signs
  test_fk_tangent_root_carries_plus_one
  test_fk_roots_raises_when_knees_coincide
  test_forward_kinematics_rejects_missing_branch
  test_fk_roots_batch_matches_scalar
  test_inverse_kinematics_finds_four_candidates_in_general_position
  test_inverse_kinematics_modes_cover_all_four
  test_mode_indicator_signs_match_definition
  test_outward_mode_selects_outer_knees
  test_inverse_kinematics_unreachable_returns_no_candidates
  test_inverse_kinematics_mode_none_selects_nothing
  test_tangent_chain_yields_one_knee_with_plus_one
  test_tangent_chain_blocks_the_minus_mode
  test_ik_fk_round_trip_recovers_joint_angles
  test_jacobian_matches_finite_difference
  test_jacobian_b_is_scaled_by_a
  test_det_b_scales_with_a_squared
  test_jacobian_a_rows_are_unit_vectors
  test_singularity_margins_match_closed_form
  test_mu2_equals_abs_det_a
  test_mu1_vanishes_at_ik_tangency
  test_mu2_vanishes_at_fk_parallel
  test_margins_are_bounded
  test_margins_batch_matches_scalar

tests/test_evaluator.py  (46)
  test_resample_produces_uniform_arc_length
  test_resample_appends_the_open_endpoint
  test_resample_respects_closed_path
  test_resample_drops_duplicate_vertices
  test_resample_reports_zero_length_for_degenerate_path
  test_resample_returns_at_least_two_points
  test_evaluate_design_accepts_a_known_feasible_design
  test_evaluate_design_rejects_unreachable_path
  test_evaluate_design_rejects_wrong_mode
  test_evaluate_design_rejects_joint_limit_violation
  test_evaluate_design_rejects_out_of_bounds_design
  test_evaluate_design_rejects_singular_design
  test_evaluate_design_reports_degenerate_path
  test_degenerate_circles_give_margin_not_unreachable
  test_rejection_reasons_are_sorted_and_unique
  test_rejection_reasons_use_the_closed_vocabulary
  test_report_records_a_validity_mask
  test_report_records_sigma_fk_per_sample
  test_invalid_samples_carry_nan
  test_observed_minima_ignore_invalid_samples
  test_report_records_residuals
  test_fk_reconstruction_matches_tracked_branch
  test_residual_passes_at_the_tolerance
  test_max_step_is_the_largest_adjacent_wrapped_step
  test_max_step_is_not_the_endpoint_span
  test_closed_path_checks_boundary_step
  test_open_path_leaves_boundary_step_none
  test_continuity_violation_is_rejected
  test_continuity_violation_scales_with_the_excess
  test_tracking_is_continuous_not_recomputed_per_sample
  test_joint_limits_apply_only_to_actuated_angles
  test_joint_limits_none_disables_the_check
  test_joint_limits_use_wrapped_angles
  test_penalty_exceeds_l_max
  test_penalty_dominates_every_feasible_length
  test_penalty_has_no_flat_cliff
  test_penalty_terms_are_recorded_separately
  test_penalty_of_an_out_of_bounds_design
  test_penalty_rejects_unknown_violation_key
  test_penalty_rejects_negative_violation
  test_penalty_rejects_non_finite_violation
  test_infeasible_objective_equals_penalty
  test_every_infeasible_verdict_has_a_violation
  test_verify_design_uses_denser_sampling
  test_verify_design_can_fail_where_optimization_passed
  test_verify_design_passes_when_the_dense_pass_also_passes

tests/test_optimizer.py  (20)
  test_optimize_finds_a_feasible_design
  test_optimize_respects_bounds
  test_optimize_reports_every_seed
  test_optimize_is_reproducible_for_a_fixed_seed
  test_optimize_records_evaluation_count_and_runtime
  test_optimize_reports_failure_when_no_design_is_feasible
  test_optimize_retains_the_best_infeasible_design
  test_objective_never_beats_a_valid_design
  test_found_feasible_and_verified_feasible_are_distinct
  test_baseline_is_evaluated_and_compared
  test_baseline_is_evaluated_for_feasibility
  test_improvement_is_positive_for_a_poor_baseline
  test_improvement_can_be_negative_and_is_reported
  test_baseline_is_none_when_not_supplied
  test_selected_design_is_verified_at_denser_sampling
  test_verified_report_is_for_the_selected_design
  test_verification_can_flag_the_selected_design
  test_optimize_handles_a_degenerate_path
  test_optimize_does_not_mutate_the_config
  test_deepcopy_of_the_config_succeeds

tests/test_io.py  (18)
  test_load_path_reads_a_two_column_csv
  test_load_path_skips_a_header_row
  test_load_path_rejects_a_malformed_row
  test_load_path_rejects_non_finite_values
  test_load_path_requires_two_points
  test_sample_paths_provide_open_and_closed_examples
  test_export_json_uses_degrees
  test_export_json_records_both_verdicts
  test_export_json_records_runtime_and_residuals
  test_export_json_records_the_per_seed_summary
  test_export_json_records_the_failure_diagnostics
  test_export_json_writes_null_for_non_finite_values
  test_export_csv_has_the_expected_header
  test_export_csv_row_count_matches_the_report
  test_export_csv_progress_runs_from_zero_to_one
  test_export_csv_angles_match_the_report
  test_export_round_trips_through_the_reader
  test_exports_return_the_written_path

tests/test_diagnostics.py  (8)
  test_plot_mechanism_returns_a_figure
  test_plot_mechanism_accepts_a_branch_sign
  test_plot_margins_draws_the_threshold
  test_plot_comparison_accepts_two_reports
  test_plot_penalties_renders_violation_terms
  test_plot_mechanism_draws_no_phantom_knee_to_knee_bar
  test_plot_comparison_draws_no_phantom_knee_to_knee_bar
  test_diagnostics_do_not_call_show

tests/test_app.py  (28, 21 gui-marked)
  test_core_modules_do_not_import_qt
  test_core_modules_pass_without_a_display
  test_gui_imports_and_builds_offscreen
  test_gui_analyze_button_reports_a_verdict
  test_gui_analyze_button_accepts_a_feasible_design
  test_gui_displays_angles_in_degrees
  test_gui_exposes_the_bounds_inputs
  test_gui_exposes_the_closed_open_toggle
  test_gui_export_writes_a_file
  test_gui_runs_the_core_not_its_own_math
  test_animation_envelope_covers_the_whole_mechanism
  test_animation_envelope_limits_carry_a_fifteen_percent_margin
  test_gui_animation_axes_span_the_whole_mechanism
  test_gui_animation_axes_are_fitted_at_startup
  test_gui_animation_draws_the_target_foot_path
  test_gui_navigation_toolbars_are_attached
  test_gui_animation_tick_keeps_the_manual_view
  test_gui_fit_button_restores_the_fitted_view
  test_gui_toolbar_home_restores_the_fitted_view
  test_gui_scroll_wheel_zooms_about_the_cursor
  test_gui_left_drag_pans_the_animation
  test_gui_frame_slider_scrubs_the_motion
  test_gui_animation_draws_the_five_bars_without_a_phantom_link
  test_gui_animation_marks_the_joints_and_leaves_a_trail
  test_end_to_end_import_optimize_export
  test_end_to_end_reports_an_infeasible_task
  test_end_to_end_exercises_the_animation
  test_end_to_end_compares_two_designs

tests/test_packaging.py  (15)
  test_packaging_module_does_not_import_qt
  test_clamp_point_respects_box_and_clearance
  test_box_rejects_a_degenerate_clearance
  test_grid_describes_five_by_five_cells
  test_world_local_transform_round_trips_tilted_motors
  test_in_box_design_passes_envelope
  test_knee_swinging_outside_box_is_rejected
  test_wall_clearance_rejects_bar_rubbing_wall
  test_shrinking_box_flags_existing_path_or_motor
  test_envelope_penalty_dominates_every_feasible_length
  test_locked_motors_optimizes_ab_with_fixed_d
  test_sliding_motor_b_optimizes_d_along_ab_axis_inside_box
  test_infeasible_tight_box_reports_failure_no_false_output
  test_smoothing_level_zero_is_identity
  test_smoothing_is_nondestructive_and_reduces_sharp_corners

tests/test_app_canvas.py  (12, all gui-marked)
  test_gui_smoothing_slider_and_spinbox_stay_synced
  test_gui_smoothing_re_smooths_the_drawn_path
  test_gui_freehand_and_waypoint_clicks_clamp_to_safe_box
  test_gui_motor_dragging_stays_inside_the_safe_box
  test_gui_keep_horizontal_syncs_the_two_pivots
  test_gui_renders_5x5_grid_and_out_of_box_banner
  test_gui_in_box_design_shows_no_banner
  test_gui_built_in_example_is_placed_inside_the_box
  test_gui_packaging_mode_toggles_cleanly
  test_gui_packaging_verdict_matches_the_core
  test_gui_packaged_optimization_reports_a_verdict
  test_gui_export_carries_the_packaging_section
```

</details>

### 11.5 Writing a new gate

Follow the house style:

- **One test per gate, named for the behaviour, not the function.** `test_penalty_dominates_every_feasible_length` says what must hold; `test_penalty` says nothing.
- **Assert on the observable value, not on a proxy.** The rule the project follows: call the code the way a user would and assert on the result they observe.
- **Give the fixture as an exact expression**, not a transcribed decimal. The task documents compute their fixtures from a reference implementation so the test reproduces them without a transcription error.
- **Use `pytest.raises` with a match** when the point is the exception.
- **Mark GUI tests with ```pytest.mark.gui`** and set `QT_QPA_PLATFORM=offscreen`.

---

## 12. Repository history and auxiliary files

### 12.1 Commit history

The project was built in five phase-sized commits, one per task, each adding an implementation together with its gates.

| Commit | Message | Contents |
|---|---|---|
| `b7d8e7a` | Lock verified spec, types, and 143 test gates | `spec.md`, `proposal.md`, `pyproject.toml`, `tasks/task_01..04`, `skills/`, the `types.py` contracts, and the *stubs* of the three core modules with their tests already written. |
| `9f04773` | Implement Task 01 kinematic core and its gate suite | `kinematics.py` completed; `tests/test_kinematics.py` (40 gates). |
| `6f7ad87` | Implement Task 02 path evaluator and its gate suite | `evaluator.py` completed; `tests/test_evaluator.py` (46 gates). |
| `92c59be` | Implement Task 03 dimensional optimizer and its gate suite | `optimizer.py` completed; `tests/test_optimizer.py` (20 gates). |
| `8e31149` | Implement Task 04 desktop application, diagnostics, and export | `io.py`, `diagnostics.py`, `app.py`, `__main__.py` added; `tests/test_io.py`, `test_diagnostics.py`, `test_app.py` added. |
| `44cb432` | Complete Task 05 packaging box, motor placement, and path drawing | `packaging.py` added; `app.py`, `diagnostics.py`, `io.py` extended; `tests/test_packaging.py`, `test_app_canvas.py` added; `scripts/verify_task05.py` added. |

**The pattern is worth understanding before you add anything:** the gates were written *before* the implementation in the first commit. Every later commit implements a specification and satisfies gates that already existed and were expected to fail. That is why the test names read as properties of the system rather than as descriptions of functions.

### 12.2 The task specifications

Each task document specifies exactly what to implement, what not to touch, and the acceptance gates for that phase.

| File | Phase | Scope |
|---|---|---|
| `tasks/task_01_kinematics.md` | 01 | `kinematics.py` only. No Qt, no path logic. Fixes the exact API: `wrap_to_pi`, `angle_diff`, `circle_relation`, `circle_intersections`, `chain_knees`, and the rest. |
| `tasks/task_02_evaluator.md` | 02 | `evaluator.py` only. The resampling rules, the violation terms, the penalty, and the report contract. |
| `tasks/task_03_optimizer.md` | 03 | `optimizer.py` only. The search space, the objective contract, the per-seed reporting, and the two-verdict protocol. |
| `tasks/task_04_ui_app.md` | 04 | `io.py`, `diagnostics.py`, `app.py`, `__main__.py`, plus the pytest `gui` marker and the console script. Includes the architecture boundary rules. |
| `task5.md` | 05 | `packaging.py` and the GUI extension. 14 named acceptance gates, the envelope penalty formula, and the strict UI no-output rule. |

**The non-breaking rule from Task 05 is a standing constraint:** all 144+ pre-existing tests must stay green, and `kinematics.py`, `evaluator.py`, `optimizer.py`, and `types.py` must stay untouched or backward-compatible with zero signature breakage. That is why `packaging.py` exists as a separate module rather than as an extension of the evaluator.

### 12.3 `scripts/verify_task05.py`

A standalone script that checks the Task 05 behaviours against real numbers, without pytest. It imports only from `five_bar.packaging` and `five_bar.types`, so it also serves as a worked example of the headless API.

| Function | What it checks |
|---|---|
| `scenario_a()` | Tilted custom motors at A = (55, 215) and B = (185, 200) inside a 250 × 250 mm box with 5 mm clearance. |
| `scenario_b()` | A hand-drawn jagged curve smoothed at level 4, and the reduction in the largest turning angle. |
| `scenario_c()` | An oversized leg whose left knee E hits the left wall. |
| `scenario_d()` | The packaging-aware search finding a compact design whose whole 5×-dense motion stays strictly inside the safe envelope. |

Supporting helpers: `rule(title)` prints a section header; `bounds(report)` returns the bounding box of the tracked joints; `turning(points)` returns the largest turning angle of a polyline in degrees. `main()` runs all four and returns `0` only when every scenario passed.

### 12.4 The `skills/` directory

Agent working notes used while building the project — writing standards, a design-review checklist, a rationale template. They are **not imported by any code and have no runtime effect**. They are useful to read if you want to understand the conventions the code follows (the code comments, the numpydoc-style docstrings, the tolerance discipline), but you can ignore them entirely if you only need to run or modify the software.

### 12.5 `v1.html`

A standalone HTML visual mock-up of the packaging canvas, titled "Five-Bar Sidebar Visual X-Ray". It is a **design artifact**, not part of the application — nothing in `src/five_bar/` reads or references it. Open it in a browser to see the intended canvas layout.

---

## 13. Known limitations and divergences from `spec.md`

### 13.1 Where the code has moved past `spec.md`

`spec.md` is the contract for the original four-phase build. Task 05 extended the system, and a few things no longer match it exactly. **The code is the authority**; this table records every divergence found.

| # | `spec.md` says | The code does | Consequence |
|---|---|---|---|
| 1 | §13 lists the folder layout as `types`, `kinematics`, `evaluator`, `optimizer`, `io`, `diagnostics`, `app`, `__main__`. | There is also **`packaging.py`** (1388 lines). | `packaging.py` is specified separately in `task5.md`. The core's Qt-free rule extends to it. |
| 2 | §12.1: `plot_mechanism(params, q, foot_or_branch, path=None)`. | `plot_mechanism(params, q, foot_or_branch, path=None, box=None, mount=None)`. | The two extra parameters are optional and additive; every old call still works. |
| 3 | §7.2 fixes the rejection vocabulary at eight codes. | Packaging mode adds a ninth, `"envelope"`. | The **core** vocabulary is still exactly eight. `packaging.py` widens it locally and sorts it into the same tuple. |
| 4 | §6.1 describes closed-path resampling as positions `0, h, 2h, ...` strictly below `L`. | The implementation adds a fallback: when fewer than two positions result, it uses `[0, 0.5 * total]`. | A closed loop shorter than one spacing still yields two samples instead of one. A strict improvement, but undocumented in the spec. |
| 5 | §13 says the core (`types`, `kinematics`, `evaluator`, `optimizer`) has zero Qt imports. | `packaging.py`, `io.py`, and `diagnostics.py` are **also** Qt-free. | The rule is stricter than the spec requires. Keep it that way. |

### 13.2 Internal inconsistencies inside the source

Two places where the code's own docstring does not match its behaviour. Both were verified against the source.

| Where | The docstring says | The code does |
|---|---|---|
| `app.py`, `AnimationFrame.progress` | "normalized arc length" | `index / max(count - 1, 1)` — a normalized **sample index**, not an arc length. |
| `app.py`, `MainWindow` export buttons | — | `export_json()` / `export_csv()` write into `self.export_directory` (default `Path.cwd()`) and **do not open a save dialog**. Only the *import* uses `QFileDialog.getOpenFileName`. The written file name follows the selected path's name, so it changes with the chosen example. |

### 13.3 Limitations you should design around

**On the optimization:**

- **No global-optimality guarantee.** Differential evolution is a stochastic search. The reported design is the best one *that run* found, not the best possible design. The per-seed summary exists so the run reports its own variability.
- **The two-verdict protocol is the safety net, not a proof.** A design can pass the coarse grid and fail the dense one, because the coarse grid can miss a singular configuration between samples. `success` requires both. Even the dense pass is **sampled-path verification, not a proof of continuous feasibility between samples**.
- **The penalty's integer terms are discontinuous.** `mode` and `degenerate` are counts that change at branch boundaries. Those boundaries are measure-zero in design space, so no term is a flat cliff, but a search can still stall near one.
- **The packaging optimizer is expensive.** It scores every candidate at the verification density (5× denser), so each evaluation costs roughly five times a plain one. The budget is per-seed `max_iterations`, not per-evaluation.

**On the model:**

- **No dynamics, loads, or balance.** The objective `2a + 2b` is a size proxy. A design with a small `2a + 2b` is not thereby light, strong, fast, or stable.
- **The foot-must-be-below-the-chassis convention is not enforced.** `y >= 0` is never rejected. If you need a leg that always hangs down, that check does not exist and would have to be added.
- **Joint limits apply only to the two actuated angles.** The passive distal joints are unbounded.
- **The singular case is reported, never raised.** A coincident-circle configuration becomes a `margin` failure, not an exception and not an unreachable verdict. This is deliberate — see §5.4 and §7.1.

**On the code:**

- **`_AnimationView` is not a Qt widget.** It is a plain Python class that *contains* a `FigureCanvasQTAgg` and a `NavigationToolbar2QT`. Adding it to a layout means adding those two children, not the view itself.
- **`interpolate_frames` does not validate or clamp `phase`.** The value is documented as `[0, 1)` but out-of-range values silently wrap through the modulo. The GUI keeps it in range.
- **`interpolate_frames` returns the first frame unblended when either neighbour is invalid**, so a returned frame can still be marked invalid even though a blended result is otherwise always stamped `valid=True`.

---

---

## 14. Appendix — symbol index

Every module-level name in the package, generated from the source. Constants show their default value; classes list their public methods (dunders and `__post_init__` are omitted).

### `src/five_bar/types.py`

**Functions**

- `_as_float_array()`
- `_nanmin_over_valid()`

**Classes**

- `DegenerateGeometryError`
- `MechanismParams`
  - `base_left()`
  - `base_right()`
  - `total_length()`
  - `as_array()`
- `TaskPath`
  - `n_points()`
- `EvalConfig`
  - `_validate_weights()`
  - `l_max()`
  - `max_step_rad()`
  - `bounds_array()`
- `KinematicsResult`
- `PathEvalReport`
  - `obs_mu1_min()`
  - `obs_mu2_min()`
  - `n_samples()`
  - `n_valid()`
- `OptimizationResult`

### `src/five_bar/kinematics.py`

**Constants**

- `TOL` = `1e-09`
- `_TWO_PI` = `2.0 * np.pi`
- `_COINCIDENT` = `0`
- `_DISJOINT` = `1`
- `_EXTERNAL_TANGENT` = `2`
- `_INTERNAL_TANGENT` = `3`
- `_ORDINARY` = `4`
- `_RELATION_NAMES` = `{_COINCIDENT: 'coincident', _DISJOINT: 'disjoint', _EXTERNAL_TANGENT: 'external_tangent', _INTERNAL_TANGENT: 'internal_tangent', _ORDINARY: 'ordinary'}`
- `_STATUS_OK` = `0`
- `_STATUS_UNREACHABLE` = `1`
- `_STATUS_TANGENT` = `2`
- `_STATUS_DEGENERATE` = `3`

**Functions**

- `wrap_to_pi()`
- `angle_diff()`
- `_circle_class()`
- `circle_relation()`
- `circle_intersections()`
- `chain_knees()`
- `fk_roots()`
- `fk_roots_batch()`
- `forward_kinematics()`
- `_chain_branches()`
- `inverse_kinematics()`
- `jacobian()`
- `margins_batch()`
- `singularity_margins()`

### `src/five_bar/evaluator.py`

**Constants**

- `_STATUS_OK` = `0`
- `_STATUS_UNREACHABLE` = `1`
- `_STATUS_TANGENT` = `2`
- `_STATUS_DEGENERATE` = `3`

**Functions**

- `_dedup()`
- `_sample_at()`
- `resample_path()`
- `penalty_from_violations()`
- `residual_violation()`
- `_empty_report()`
- `_evaluate()`
- `evaluate_design()`
- `verify_design()`

### `src/five_bar/optimizer.py`

**Functions**

- `_seed_keyword()`
- `_design_vector()`
- `optimize_design()`

**Classes**

- `_Best`
- `_Tracker`
  - `begin_seed()`
  - `observe()`

### `src/five_bar/packaging.py`

**Constants**

- `GRID_DIVISIONS` = `5`
- `REFERENCE_BASE_SPACING_MM` = `120.0`
- `MIN_MOUNT_SPACING_MM` = `0.001`
- `FREEHAND_MIN_SPACING_MM` = `1.5`
- `SMOOTHING_MAX_LEVEL` = `10`
- `ENVELOPE_TOL_MM` = `1e-09`
- `ENVELOPE_PENALTY_WEIGHT` = `1000.0`

**Functions**

- `_rotation()`
- `_as_points()`
- `world_to_local()`
- `local_to_world()`
- `clamp_point()`
- `clamp_points()`
- `_smooth_pass()`
- `smooth_path_points()`
- `_config_for_spacing()`
- `_mechanism_points()`
- `evaluate_packaged_design()`
- `_local_path()`
- `slide_bounds()`
- `optimize_packaged_design()`

**Classes**

- `PackagingBox`
  - `is_valid()`
  - `x_min()`
  - `x_max()`
  - `y_min()`
  - `y_max()`
  - `safe_bounds()`
  - `cell_width_mm()`
  - `cell_height_mm()`
  - `grid_label()`
  - `grid_x_positions()`
  - `grid_y_positions()`
  - `clamp_point()`
  - `clamp_points()`
  - `overshoot()`
  - `contains()`
- `MotorMount`
  - `a()`
  - `b()`
  - `delta()`
  - `distance()`
  - `axis()`
  - `angle_rad()`
  - `is_valid()`
  - `with_motor_a()`
  - `with_motor_b()`
  - `clamped()`
  - `slid()`
- `PackagedReport`
  - `out_of_box()`
  - `n_valid()`
  - `violating_points()`
- `PackagedOptimizationResult`
- `_Tracker`
  - `begin_seed()`
  - `observe()`

### `src/five_bar/io.py`

**Constants**

- `CSV_HEADER` = `'progress,q1_deg,q2_deg,foot_x_mm,foot_y_mm,mu1,mu2'`

**Functions**

- `_looks_numeric()`
- `load_path_points()`
- `load_path()`
- `sample_paths()`
- `sample_progress()`
- `_as_report()`
- `_as_optimization()`
- `_json_safe()`
- `_packaging_payload()`
- `result_to_dict()`
- `export_json()`
- `_csv_number()`
- `export_csv()`
- `read_motion_csv()`

### `src/five_bar/diagnostics.py`

**Constants**

- `CHASSIS_COLOR` = `'0.25'`
- `LEFT_COLOR` = `'tab:blue'`
- `RIGHT_COLOR` = `'tab:orange'`
- `FOOT_COLOR` = `'k'`

**Functions**

- `_select_offscreen_backend()`
- `_new_figure()`
- `_resolve_foot()`
- `_legend_label()`
- `_draw_link()`
- `draw_packaging_overlay()`
- `plot_packaging_box()`
- `plot_mechanism()`
- `plot_margins()`
- `_first_valid_index()`
- `plot_comparison()`
- `plot_penalties()`

### `src/five_bar/app.py`

**Constants**

- `OUT_OF_BOX_MESSAGE` = `'OUT OF BOX — Linkage exceeds packaging envelope (no valid design output)'`
- `MOTOR_PICK_RADIUS_MM` = `6.0`

**Functions**

- `build_animation_frames()`
- `interpolate_frames()`
- `animation_envelope()`
- `_spin()`
- `run()`
- `main()`

**Classes**

- `AnimationFrame`
- `AnimationEnvelope`
  - `limits()`
- `OptimizeWorker`
  - `run()`
- `MainWindow`
  - `_build_task_panel()`
  - `_build_packaging_panel()`
  - `_build_canvas_panel()`
  - `_build_design_panel()`
  - `_build_bounds_panel()`
  - `_build_optimization_panel()`
  - `_build_export_panel()`
  - `_build_plot_area()`
  - `_make_page()`
  - `_build_status_area()`
  - `_assemble()`
  - `_sync_path_controls()`
  - `current_box()`
  - `current_mount()`
  - `current_params()`
  - `current_baseline_params()`
  - `current_path()`
  - `raw_path_points()`
  - `out_of_box()`
  - `packaged_target_points()`
  - `smoothed_path_points()`
  - `packaged_example_points()`
  - `current_config()`
  - `analyze()`
  - `optimize()`
  - `export_json()`
  - `export_csv()`
  - `load_csv()`
  - `closeEvent()`
  - `_export_result()`
  - `_show_report()`
  - `_show_packaged_report()`
  - `_update_packaging_verdict()`
  - `_apply_packaging_state()`
  - `_after_packaging_change()`
  - `_refresh_drawn_path()`
  - `_angle_text()`
  - `_refresh_plots()`
  - `_load_animation()`
  - `_load_startup_animation()`
  - `_chassis_path()`
  - `_target_in_drawing_frame()`
  - `_drawing_frame()`
  - `_show_figure()`
  - `_on_packaging_toggled()`
  - `_on_packaging_field_changed()`
  - `_on_keep_horizontal_toggled()`
  - `_on_slide_b_toggled()`
  - `_on_mode_changed()`
  - `_on_smoothing_slider_changed()`
  - `_on_smoothing_spin_changed()`
  - `_on_undo_point_clicked()`
  - `_on_clear_path_clicked()`
  - `_on_motor_dragged()`
  - `_on_point_added()`
  - `_on_stroke_finished()`
  - `_on_example_changed()`
  - `_on_closed_toggled()`
  - `_on_joint_limits_toggled()`
  - `_on_import_clicked()`
  - `_on_analyze_clicked()`
  - `_on_optimize_clicked()`
  - `_on_optimize_finished()`
  - `_on_packaged_optimize_finished()`
  - `_on_optimize_failed()`
  - `_on_thread_finished()`
  - `_on_export_json_clicked()`
  - `_on_export_csv_clicked()`
  - `compare()`
  - `_on_compare_clicked()`
  - `_on_animation_clicked()`
  - `_on_animation_fit_clicked()`
  - `_on_animation_slider_changed()`
  - `_sync_slider_to_phase()`
  - `_on_animation_tick()`
- `_AnimationView`
  - `set_trajectory()`
  - `_trajectory_envelope()`
  - `fit_view()`
  - `_push_home_view()`
  - `update()`
  - `_extend_trace()`
  - `set_packaging()`
  - `_clear_packaging()`
  - `set_drawn_path()`
  - `set_violations()`
  - `_data_point()`
  - `_clamped_point()`
  - `_pick_motor()`
  - `_notify_motor()`
  - `_notify_point()`
  - `_notify_stroke_finished()`
  - `_toolbar_is_active()`
  - `_is_left_button()`
  - `on_scroll()`
  - `_zoom_at()`
  - `on_press()`
  - `on_motion()`
  - `on_release()`

# Benchmark Executive Summary — Five-Bar Leg Studio V2

**Branch / Commit:** `v2-only` @ `7f133d08bce8`  
**Environment:** Python 3.14.6, NumPy 2.4.6, SciPy 1.17.1, PySide6 6.11.0, Matplotlib 3.11.0 on macOS-27.2.1-arm64-arm-64bit-Mach-O (Apple M5 Pro)

---

## Level 1 — Basic: Analytical Verification, Workflow Roundtrip, and Deliberate Failures

- **1A Analytical & Quasi-Static Verification (`C1A-REF-COARSE`, `C1A-REF-DENSE`):** **PASS (20/20 checks).** On the 3-vertex closed triangle `(90,0) -> (94,0) -> (90,3)` with `A=(50,80)`, `B=(130,80)`, `a=b=50 mm`, Frame 0 matched every closed-form reference value within `1e-6` (knees `(50,30)` and `(130,30) mm`, motor angles `-90.0°`, `μ₁=0.80`, `μ₂=0.96`, distal axial forces `-8.333333 N`, motor holding torques `+0.333333 / -0.333333 N·m`). Sample counts were exactly `3` (coarse, `4.0 mm`) and `15` (dense, `0.8 mm`), with max dense FK residual `3.40e-14 mm` and max distal loop-closure residual `1.42e-14 mm`.
- **1B Optimization & Persistence Roundtrip (`C1B-OPT-S0`, `C1B-RELOAD`):** **PASS.** Starting from the feasible `(50, 50)` baseline (`L = 200.0 mm`), single-seed `minimize_size` reduced total link length to `L = 182.65 mm` (`a = 71.325 mm`, `b = 20.000 mm`) in `0.48 s`, strictly feasible with `n_valid == n_samples` on both grids. Saving and reloading `case1/optimized_project.json` reproduced path vertices, motor pivots, link lengths, and both coarse/dense verdicts identically.
- **1C Deliberate Failures & Offscreen GUI Integration (`C1C-REACH`, `C1C-WALL`):** **PASS (16/16 checks).**
  - *Outer reach fixture (`a=40, b=49 mm`)*: Failed on `9/15` dense frames with max overshoot `2.301698 mm` matching the independent analytical formula; unreachable rows exported blank `""` for `mu1`, `mu2`, and `knee_above_foot_mm` in `case1/failed_frames_reach.csv`.
  - *Top wall fixture (`180×85 mm`, `margin=10 mm` -> top clearance `y=75 mm`)*: Produced exactly `30` violating joint-samples, `15/15` wall-failing frames, `5.0 mm` max overshoot, `150.0 mm` summed overshoot, and worst frame `0` on tie in `case1/failed_frames_box_wall.csv`.
  - *GUI integration*: In both fixtures, clicking the violation row in `Violations` filtered and exported the exact CSV, and clicking the jump button opened `Design & Motion` on the matching goal, path, and worst frame.

---

## Level 2 — Representative Engineering: Flat Walk Optimization, Tolerance, and Structural Screening

### 2A. Three-Goal Optimization Comparison (`30` Formal Runs, Seeds `0..9`)

The reference linkage (`C2A-REF`, `a=86.909 mm`, `b=143.796 mm`, `L=461.410 mm`) was verified afresh and accepted on both grids (`μ₁_min=0.4439`, `μ₂_min=0.9410`). Across 30 independent `optimize_design()` calls, **all three goals achieved 10/10 benchmark-accepted runs**:

| Goal | Pass | Selected Run | `a` (mm) | `b` (mm) | `L` (mm) | `L - 450` (mm) | `μ₁_min` | `μ₂_min` | Min 3-Wall Clear (mm) | Median Time (s) |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `minimize_size` | 10/10 | `C2A-MS-S1` | 39.035 | 186.014 | 450.098 | 0.098 | 0.0540 | 0.7041 | 40.965 | 0.605 |
| `balanced` | 10/10 | `C2A-BAL-S1` | 86.910 | 143.790 | 461.401 | 11.401 | 0.4439 | 0.9410 | 0.469 | 0.367 |
| `maximize_robustness` | 10/10 | `C2A-MR-S8` | 79.709 | 172.544 | 504.506 | 54.506 | 0.8498 | 0.9685 | 0.299 | 0.484 |

### 2B. Fabrication-Tolerance Sensitivity (`±0.5 mm`, Coupled Corners)

Evaluating all 4 corners `(a±0.5, b±0.5)` directly on both coarse and dense grids (`case2/tolerance_corners.csv`):
- **`minimize_size` (`C2A-MS-S1`):** `2 of 4` corners pass — shrinking `a` or `b` pushes `L` below the `450 mm` reach lower bound (negative result proves `minimize_size` trades all tolerance headroom for compactness).
- **`balanced` (`C2A-BAL-S1`):** `3 of 4` corners pass — the single failing corner is a small wall-clearance overshoot because the nominal optimum sits `0.469 mm` from the left wall.
- **`maximize_robustness` (`C2A-MR-S8`):** `2 of 4` corners pass — high singularity margins (`μ₁=0.850, μ₂=0.969`) push the knee envelope within `0.299 mm` of the packaging wall.

### 2C. Prototype Structural Screening (`S1`–`S4`, PLA, `w=20 mm`, `M4`, Pocket Off)

Evaluated on the selected Balanced linkage `C2A-BAL-S1` (`case2/structural_runs.csv`):
- **`S1` (`10 N` stance / `20 N` landing, `t=2.5 mm`):** `SF = 2.319` (governing: `Buckling (Link b)`), passes `SF ≥ 2.0`.
- **`S2` (`15 N` stance / `30 N` landing, `t=2.5 mm`):** `SF = 1.546` (governing: `Buckling (Link b)`), **fails** `SF ≥ 2.0`; exact `1.5×` stress and `2/3×` SF scaling confirmed (`case2/structural_reference_checks.csv`).
- **`S3` (`15 N` stance / `30 N` landing, auto-thickness only):** Selects **`t = 3.0 mm`**, raising `SF` to `2.672` (governing: `Buckling (Link b)`), with `SF=1` stance capacity `40.080 N` and allowable stance load at `SF=2.0` of `20.040 N`.
- **`S4` (`15 N` stance, `t = 2.5 mm`):** `SF = 1.546 < 2.0`, confirming `3.0 mm` is the minimum `0.5 mm`-step thickness meeting the target safety factor.
- **BOM Pin-Length Discrepancy (`case2/bom_pin_length_check.csv`, logged in `issues.csv`):** For `S3`, the computed motor-joint Z-stack pin length is **`26.7 mm`**, exceeding the catalog `M4×20` screw length (`20.0 mm`) by **`+6.7 mm`**. The BOM accurately reports the required `26.7 mm` pin length, so procurement should specify M4×30 hardware rather than the default M4×20 catalog baseline.

---

## Level 3 — Challenging: Tighter Right-Side Envelope Redesign

- **3A Pilot & Frozen Widths (`case3/pilot_widths.csv`, `case3/formal_widths.json`):** The transferred Balanced linkage (`C2A-BAL-S1`) reaches `x_max = 255.051 mm` (at `right_knee`, frame `140`). Frozen formal widths: `nominal = 300.0 mm`, `passing_control = 258.0 mm`, `redesign = 240.0 mm`, and `hard_limit_control = 199.0 mm`.
- **3B Transfer Checks (`case3/transfer_checks.csv`):** The unchanged linkage passed at `300.0 mm` and `258.0 mm`, failed `box_wall` at `240.0 mm` (`93/268` dense frames, `right_knee` at `(255.05, 112.75) mm` overshooting by `+15.051 mm` at frame `140`), and failed deterministically at `199.0 mm` where fixed Motor B (`x = 200 mm`) overshoots by `+1.0 mm` on every frame regardless of `(a, b)`.
- **3B Formal Redesign at `W = 240.0 mm` (`case3/redesign_runs.csv`):** **10/10** Balanced seeds passed. Winner `C3B-REDESIGN-BAL-S8` (`seed 8`) shifted link lengths from `(86.910, 143.790)` to **`(39.751, 185.863) mm`** (`Δa = -47.160 mm`, `Δb = +42.073 mm`, `ΔL = -10.174 mm`), pulling the right knee inside `x ≤ 240.0 mm` (`+0.2496 mm` clearance, vs `-15.051 mm` before redesign) while maintaining `μ₁_min = 0.1921` and `μ₂_min = 0.7242`.
- **Finer-Grid Sampling Sensitivity (`case3/sampling_sensitivity_0p4mm.csv`):** Because `C3B-REDESIGN-BAL-S8` sits within `1.0 mm` of the right wall, a `0.4 mm` spacing check (`536` samples) was executed and **passed** (`min_right_wall_clearance = 0.2495 mm`, `n_valid == n_samples`).

### Case 3 Addendum (240 mm Reuse vs. Redesign)

*Note: This is a **post-benchmark fixed-geometry comparison** (two fixed-geometry evaluations only, no optimization sweep), not part of the original 10-seed Case 3 search.*

- **Direct Reuse Verdict (`case3/reuse_minimize_size_checks.csv`):** Evaluating the existing Case 2 Minimize Size winner `C2A-MS-S1` (`a = 39.035 mm`, `b = 186.014 mm`, `L = 450.098 mm`) directly at `W = 240.0 mm` **passes both grids** (`C3C-XFER-MS-W240-COARSE`: `54/54` valid, `C3C-XFER-MS-W240-DENSE`: `268/268` valid; `both_grids_accepted = true`, no rejection reasons).
- **Right-Wall Clearance Prediction Check:** Observed dense right-wall clearance is `0.965235 mm` (`0.966055 mm` on coarse), matching the `60.965235 - 60.0 = 0.965235 mm` prediction from the Case 2 `300 mm` record with `0.0 mm` absolute error (coarse right-wall clearance was not archived separately in Case 2 CSVs, so the coarse prediction cell is left blank).
- **Reuse vs. Redesign Trade-Off (`case3/comparison_at_240mm.csv`):** Compared to reusing `C2A-MS-S1` without search, the Case 3 Balanced redesign (`C3B-REDESIGN-BAL-S8`) substantially improves **singularity margins** (`μ₁_min = 0.1921` vs. `0.0540`, `3.56×` higher; `μ₂_min = 0.7242` vs. `0.7041`) and the **Balanced objective** (`400.410` vs. `407.189`, `-6.779` improvement), while giving up a small amount of **total link length** (`L = 451.226 mm` vs. `450.098 mm`, `+1.129 mm`) and **right-wall / three-wall clearance** (`0.250 mm` vs. `0.965 mm`, `-0.716 mm`). Meanwhile, the unchanged Case 2 Balanced winner (`C2A-BAL-S1`) fails `box_wall` at `240 mm` (`-15.051 mm` clearance).

---

## Explicit Traceability Audit

1. **Passing Design:** `C2A-BAL-S1` (`a = 86.910292 mm`, `b = 143.790050 mm`, `L = 461.400685 mm`, `μ₁_min = 0.4439`, `μ₂_min = 0.9410`, strictly feasible on both `4.0 mm` and `0.8 mm` grids with `n_valid == n_samples`) -> traced to `case2/runs.csv` (`run_id=C2A-BAL-S1`), `case2/per_path.csv`, and `case2/selected_designs.csv`.
2. **Diagnosed Failure:** `C3B-XFER-REDESIGN-DENSE` (transferred `C2A-BAL-S1` evaluated at `W = 240.0 mm`, failing `box_wall` on `93/268` dense frames with `right_knee` overshooting `x = 240.0 mm` by `+15.0513 mm` at frame `140`, foot target `(145.52, 19.60) mm`) -> traced to `case3/transfer_checks.csv` (`run_id=C3B-XFER-REDESIGN-DENSE`), `case3/worst_joint_check.csv`, `case3/failed_frames_transfer_box_wall.csv`, `case3/fig_3b_transfer_failure_pose.png`, and `issues.csv`.
3. **Sizing Decision:** `C2C-S3` (increasing PLA link thickness from `2.5 mm` in `C2C-S2` where distal Euler buckling yielded `SF = 1.546 < 2.0` to auto-sized `3.0 mm` in `C2C-S3`, raising `SF` to `2.672 ≥ 2.0` and allowable stance load at `SF=2.0` to `20.040 N`, verified by `C2C-S4` at `2.5 mm` and independent buckling recalculation) -> traced to `case2/structural_runs.csv` (`run_id=C2C-S2`, `C2C-S3`, `C2C-S4`), `case2/structural_reference_checks.csv`, `case2/bom_pin_length_check.csv`, and `case2/fig_2c_load_capacity_bom.png`.

**Issues Logged (`issues.csv`):** `5` total (`4` `expected_design_failure`, `1` `software_discrepancy`, `0` `run_error`).

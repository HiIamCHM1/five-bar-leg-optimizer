# Five-Bar Leg Studio V2.0 — Formal Headless Benchmark Report

## 1. Environment, Reproducibility & Unit-Test Baseline

- **Frozen CLI Command**: `/opt/anaconda3/bin/python3 /Users/chm/Desktop/MECH project 2/five-bar-leg-optimizer/leg_studio_v2/benchmarks/run_benchmarks.py --mode formal --box-width 300.0 --box-height 300.0 --stair-scales 0.75 1.00 1.25 1.50 1.75 2.00 2.25 2.50 --out-dir leg_studio_v2/benchmark_results/formal`
- **Timestamp (UTC)**: `2026-12-07T09:49:23.040435+00:00`
- **Git Commit**: `6449d012ab5f148a457c9c9c0935d73f0d5b4b21` (`dirty=True`)
- **Python / NumPy / SciPy**: `3.14.6 | packaged by Anaconda, Inc. | (main, Jul  9 2026, 14:30:20) [Clang 20.1.8 ]` | `NumPy 1.26.4` | `SciPy 1.17.1`
- **Machine / OS**: `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`arm64`, `18 CPUs`)
- **Formal Wall-Clock Time**: `97.29 s`
- **Anomalies Flagged**: `0`
- **Unit-Test Suite (kept separate from benchmark tables)**: `144 passed, 5 skipped, 144 warnings in 65.41s (0:01:05)` (full log: `unit_tests.log`)

### Pilot-to-Formal Configuration Note

The initial seed-0 pilot (`leg_studio_v2/benchmark_results/pilot/`) used a `240.0 x 240.0 mm` packaging box with motors at `A=(80, 180) mm`, `B=(200, 180) mm` (`10 mm` side/top wall margin, yielding `x in [10, 230] mm`). Under that configuration, 0 of 675 tested 5 mm grid points passed (and 0 of 3 seed-0 DE runs passed), as reaching `(65, 0) mm` on `flat_walk()` from `B=(200, 180) mm` (`a + b >= hypot(135, 180) = 225.0 mm`) pushed the outward left knee past `x = 10 mm` (`box_wall`) or collided with `reach`/`knee_above_foot` on the tested grid. Following the `300.0 x 300.0 mm` re-pilot (`pilot_300mm/`), formal Cases 2 & 3 were frozen at `300.0 x 300.0 mm` (`x in [10, 290] mm`) with stair scales `0.75..2.50` plus follow-up refinement scales `1.625` (transfer) and `2.125` (dual-path optimization) and a `675`-point grid check at `2.25x`. Case 1A remains strictly `240.0 x 240.0 mm`, and Case 3B impossible control remains unchanged.

## 2. Deliverable Tables

### Table 1 — Basic Verification (Case 1A Hand-Calculated Fixture, Torque & Unreachable Control)

| Check / Metric | Unit | Expected | Observed | Abs Error | Tolerance | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `samples[0]` foot_x | mm | 120.000000 | 120.000000 | 0.00 | 1.00e-06 | PASS |
| `samples[0]` foot_y | mm | 0.000000 | -0.000000 | 7.11e-15 | 1.00e-06 | PASS |
| `samples[0]` knee_left_x | mm | 90.000000 | 90.000000 | 1.42e-14 | 1.00e-06 | PASS |
| `samples[0]` knee_left_y | mm | 40.000000 | 40.000000 | 7.11e-15 | 1.00e-06 | PASS |
| `samples[0]` knee_right_x | mm | 150.000000 | 150.000000 | 0.00 | 1.00e-06 | PASS |
| `samples[0]` knee_right_y | mm | 40.000000 | 40.000000 | 7.11e-15 | 1.00e-06 | PASS |
| `samples[0]` motor_angle_q1_mod360 | deg | -90.000000 | -90.000000 | 2.54e-14 | 1.00e-06 | PASS |
| `samples[0]` motor_angle_q2_mod360 | deg | -90.000000 | -90.000000 | 0.00 | 1.00e-06 | PASS |
| `samples[0]` mu1_sample0 | dimless | 0.600000 | 0.600000 | 5.55e-16 | 1.00e-06 | PASS |
| `samples[0]` mu2_sample0 | dimless | 0.960000 | 0.960000 | 0.00 | 1.00e-06 | PASS |
| `samples[0]` total_length_L | mm | 160.000000 | 160.000000 | 0.00 | 1.00e-06 | PASS |
| Case 1A Dense Triangle (`verify_paths`) | samples | 17/17 valid | 17/17 valid (`max FK=2.14e-14 mm`) | N/A | 1.00e-06 | PASS |
| Case 1A `minimize_size` (seed 0) | mm | feasible (`L <= 160`) | `a=25.004, b=51.175, L=152.357` | N/A | N/A | PASS |
| Project JSON Save/Reload Roundtrip | verdict | exact reproduction | all 7 checks match | N/A | 1.00e-12 | PASS |
| Case 1B Quasi-Static Torque (`100 N` @ `(120, 0)`) | N·m | `|tau| = 1.125000` | `tau_A=-1.125000, tau_B=1.125000` | 1.11e-15 | 1.00e-06 | PASS |
| Case 1B Unreachable Control `[(30,0),(32,0),(31,2)]` | verdict | Fail (`reach`) | `coarse=False, dense=False` (`reach`) | N/A | N/A | PASS |

> **Torque sign convention**: Foot applies [0, -100] N (downward ground/load force convention in engineering/structural.py: tau = -J^T * F, where q is CCW-positive from +x; at (120,0) Motor A=-1.125 N*m, Motor B=+1.125 N*m).

### Table 2 — Independent Reference & Singularity Boundary Results (Case 1B)

- **Standalone Numerical Reference (`scipy.optimize.root`, 18 workspace poses in `case1b_poses.json`)**: `18/18` passed; max foot position diff = `4.77e-14 mm`; max wrapped motor-angle diff = `1.14e-13 deg`.

| Sweep | Coordinate (mm) | Pose Valid | Raw `mu1` | Raw `mu2` | Evaluator Feasible | Rejection Reasons |
| --- | --- | :---: | ---: | ---: | :---: | --- |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(124.000, 0.0)` | True | 0.464957 | 0.954574 | True | none |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(126.000, 0.0)` | True | 0.362458 | 0.946076 | True | none |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(127.500, 0.0)` | True | 0.248039 | 0.933788 | True | none |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(128.200, 0.0)` | True | 0.164282 | 0.923215 | True | none |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(128.500, 0.0)` | True | 0.108620 | 0.915489 | True | none |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(128.650, 0.0)` | True | 0.064141 | 0.908911 | True | none |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(128.700, 0.0)` | True | 0.039235 | 0.905066 | False | margin |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(128.720, 0.0)` | True | 0.022532 | 0.902422 | False | margin |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(128.729, 0.0)` | True | 0.006560 | 0.899842 | False | margin |
| Type-1 (`mu1 -> 0`, `x_lim=128.730`) | `(128.750, 0.0)` | False | N/A | N/A | False | reach |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 35.000)` | True | 0.905193 | 0.447950 | True | none |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 40.000)` | True | 0.845905 | 0.284444 | True | none |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 44.000)` | True | 0.793937 | 0.140786 | True | none |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 46.000)` | True | 0.767262 | 0.064606 | True | none |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 47.000)` | True | 0.753891 | 0.025426 | False | margin |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 47.400)` | True | 0.748549 | 0.009552 | False | margin |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 47.550)` | True | 0.746547 | 0.003570 | False | margin |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 47.620)` | True | 0.745614 | 0.000773 | False | margin |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 47.638)` | True | 0.745374 | 0.000053 | False | margin |
| Type-2 (`mu2 -> 0`, `y_lim=47.639`) | `(120.0, 48.000)` | True | 0.740551 | 0.014474 | False | knee_above_foot, margin |

### Table 3 — Flat-Walk Design Comparison (Case 2A / 2B, `300 x 300 mm` Box)

| Design | d (mm) | a (mm) | b (mm) | L (mm) | Coarse | Dense | Min `mu1` | Min `mu2` | Min Side/Top Wall Clr (mm)* | Max Interior Step (deg) | Last-to-First Step (deg) | ΔL vs Baseline (mm) | ΔL vs Baseline (%) | ΔL vs Best Grid (mm) |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial Baseline | 120.0 | 70.000 | 160.000 | 460.000 | True | True | 0.4391 | 0.8882 | 0.6838 (left) | 1.184 | 0.777 | 0.000 | 0.00% | 8.000 |
| Best Verified Grid (1 mm) | 120.0 | 60.000 | 166.000 | 452.000 | True | True | 0.2116 | 0.8160 | 10.0000 (left) | 2.397 | 1.820 | -8.000 | -1.74% | 0.000 |
| Optimizer: `minimize_size` (seed 4) | 120.0 | 60.007 | 165.048 | 450.110 | True | True | 0.0500 | 0.7901 | 9.9934 (left) | 4.614 | 4.267 | -9.890 | -2.15% | -1.890 |
| Optimizer: `balanced` (seed 9) | 120.0 | 70.622 | 160.679 | 462.602 | True | True | 0.4872 | 0.8976 | 0.0003 (left) | 1.063 | 0.691 | +2.602 | +0.57% | +10.602 |
| Optimizer: `maximize_robustness` (0/10 verified) | 120.0 | N/A | N/A | N/A | N/A | False | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

> *\*Wall-clearance note*: `measure_packaging().min_clearance_mm` includes the bottom ground datum (`y_min = 0.0 mm`, bottom margin `0.0 mm`). Because `flat_walk()` is ground-aligned (`min y = 0.0000 mm`), the raw all-sides minimum is `0.0000 mm` for every feasible design. Table 3 therefore reports the unrounded minimum clearance to the **side and top** walls (`left`, `right`, `top`); `balanced (seed 9)` sits `0.00027 mm` inside the left wall (`x = 10 mm`), whereas `minimize_size (seed 4)` has `+9.9934 mm` left-wall clearance.

### Table 4 — Search Repeatability & Computational Cost (Seeds 0–9)

| Task | Goal | Scale / Span | Follow-up | Pass / Total | Median L (mm) | L Range (mm) | Median Runtime (s) | Search Evals (med / tot) | Final Coarse / Dense Evals (per run) | Coarse-Pass / Dense-Fail (count & reasons) |
| --- | --- | --- | :---: | :---: | ---: | --- | ---: | --- | :---: | --- |
| Case 2 Flat Walk | `minimize_size` | N/A | False | 10/10 | 450.110 | 450.110–450.110 | 0.474 | 1665 / 16680 | 1 / 1 | 0 |
| Case 2 Flat Walk | `balanced` | N/A | False | 10/10 | 462.609 | 462.588–462.635 | 0.330 | 1155 / 11310 | 1 / 1 | 0 |
| Case 2 Flat Walk | `maximize_robustness` | N/A | False | 0/10 | N/A | N/A | 0.393 | 1425 / 14280 | 1 / 1 | 10 (box_wall:10) |
| Case 3A Dual-Path | `minimize_size` | 0.75x (34.50 mm) | False | 10/10 | 450.110 | 450.110–450.110 | 0.799 | 1545 / 15780 | 1 / 1 | 0 |
| Case 3A Dual-Path | `minimize_size` | 1x (46.00 mm) | False | 9/10 | 450.110 | 450.110–450.110 | 0.889 | 1620 / 16020 | 1 / 1 | 0 |
| Case 3A Dual-Path | `minimize_size` | 1.25x (57.50 mm) | False | 10/10 | 450.110 | 450.110–450.110 | 0.940 | 1680 / 16770 | 1 / 1 | 0 |
| Case 3A Dual-Path | `minimize_size` | 1.5x (69.00 mm) | False | 10/10 | 450.110 | 450.110–450.110 | 0.886 | 1575 / 15960 | 1 / 1 | 0 |
| Case 3A Dual-Path | `minimize_size` | 1.75x (80.50 mm) | False | 10/10 | 450.111 | 450.111–450.111 | 0.882 | 1545 / 15780 | 1 / 1 | 0 |
| Case 3A Dual-Path | `minimize_size` | 2x (92.00 mm) | False | 10/10 | 450.117 | 450.117–450.117 | 0.856 | 1485 / 15000 | 1 / 1 | 0 |
| Case 3A Dual-Path | `minimize_size` | 2.125x (97.75 mm) | True | 8/10 | 450.120 | 450.120–450.120 | 0.747 | 1335 / 13410 | 1 / 1 | 2 (margin:2) |
| Case 3A Dual-Path | `minimize_size` | 2.25x (103.50 mm) | False | 0/10 | N/A | N/A | 0.987 | 1770 / 17760 | 1 / 1 | 0 |
| Case 3A Dual-Path | `minimize_size` | 2.5x (115.00 mm) | False | 0/10 | N/A | N/A | 0.732 | 1320 / 13170 | 1 / 1 | 0 |
| Case 3A Dual-Path | `balanced` | 1x (46.00 mm) | False | 9/10 | 462.769 | 462.745–462.788 | 0.581 | 1065 / 11070 | 1 / 1 | 0 |

#### Grid Evaluation Cost Summary

| Grid | Domain / Bounds | Coarse Evals | Dense Evals | Verified Pass | Wall Clock (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Case 2 Broad 5 mm Grid | `a in [60, 180], b in [50, 180]` | 675 | 12 | 12 | 0.189 |
| Case 2 Refine 1 mm Grid | `a in [60.0, 65.0], b in [165.0, 175.0]` | 66 | 65 | 65 | 0.044 |
| Case 3A 2.25x 5 mm Grid Check | `a in [60, 180], b in [50, 180]` | 675 | 0 | 0 | 0.364 |

### Table 5 — Stair-Height Sweep, Follow-Ups, 2.25x Grid Check & Impossible Control (Case 3A / 3B)

| Scale | Vertical Span (mm) | Follow-up | Unchanged Case 2 Leg (Flat / Stair / Combined / Limiting) | Dual-Path `minimize_size` Pass/Total | Best Dual-Path `(a, b, L mm)` or Failure Status |
| ---: | ---: | :---: | --- | :---: | --- |
| 0.75x | 34.50 | False | PASS / PASS / **PASS** (`none`) | 10/10 | `(60.004, 165.051, L=450.110)` |
| 1x | 46.00 | False | PASS / PASS / **PASS** (`none`) | 9/10 | `(60.004, 165.051, L=450.110)` |
| 1.25x | 57.50 | False | PASS / PASS / **PASS** (`none`) | 10/10 | `(60.004, 165.051, L=450.110)` |
| 1.5x | 69.00 | False | PASS / PASS / **PASS** (`none`) | 10/10 | `(60.001, 165.054, L=450.110)` |
| 1.625x | 74.75 | True | PASS / PASS / **PASS** (`none`) | N/A | N/A |
| 1.75x | 80.50 | False | PASS / FAIL / **FAIL** (`reach`) | 10/10 | `(61.011, 164.045, L=450.111)` |
| 2x | 92.00 | False | PASS / FAIL / **FAIL** (`margin;reach`) | 10/10 | `(66.527, 158.531, L=450.117)` |
| 2.125x | 97.75 | True | N/A | 8/10 | `(69.277, 155.783, L=450.120)` |
| 2.25x | 103.50 | False | PASS / FAIL / **FAIL** (`reach`) | 0/10 | no verified design found under the tested search (`box_wall;reach`) |
| 2.5x | 115.00 | False | PASS / FAIL / **FAIL** (`margin;reach`) | 0/10 | no verified design found under the tested search (`box_wall;margin;reach`) |
| 1x (`balanced`) | 46.00 | False | N/A | 9/10 | `(69.999, 161.386, L=462.770)` |
| 2.25x (5 mm Grid Check) | 103.50 | False | N/A | 0/675 coarse (0 dense) | none of the 675 grid points passed the coarse screen (0 dense evaluations triggered; top coarse fails: `box_wall;knee_above_foot;margin:251, box_wall;knee_above_foot;margin;reach:127, reach:85`) |
| Case 3B Impossible Control | 4.00 | False | N/A | 0/1 (seed 0) | **PASS** — max-bound `(65, 55)` & seed-0 failed with `reach` |

### Table 6 — Spacing & Fabrication Tolerance Sensitivity (Case 3B)

**Primary Target Design**: `dual_scale_1_minimize_size` (`a=60.004 mm`, `b=165.051 mm`, `L=450.110 mm`)

#### 6A. Sampling Spacing Sensitivity (`0.8 mm` vs. `0.4 mm`)

| Design | Path | Spacing (mm) | Actual Samples | Valid Samples | Verdict | Min `mu1` | Min `mu2` | Min Box Clr (all, mm) | Min Side/Top Clr (mm) | Min Knee Clr (mm) |
| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `dual_scale_1_minimize_size` | Flat Walk | 0.8 | 268 | 268 | PASS | 0.05000 | 0.79006 | 0.0000 | 9.9962 (left) | 94.517 |
| `dual_scale_1_minimize_size` | Stair Up 1x | 0.8 | 254 | 254 | PASS | 0.45940 | 0.86561 | 0.0000 | 9.9964 (left) | 85.261 |
| `dual_scale_1_minimize_size` | Flat Walk | 0.4 | 536 | 536 | PASS | 0.05000 | 0.79006 | 0.0000 | 9.9962 (left) | 94.517 |
| `dual_scale_1_minimize_size` | Stair Up 1x | 0.4 | 508 | 508 | PASS | 0.45940 | 0.86561 | 0.0000 | 9.9962 (left) | 85.261 |
| `dual_scale_1.00_balanced_s8` | Flat Walk | 0.8 | 268 | 268 | PASS | 0.49123 | 0.89596 | 0.0000 | 0.4936 (left) | 84.527 |
| `dual_scale_1.00_balanced_s8` | Stair Up 1x | 0.8 | 254 | 254 | PASS | 0.63302 | 0.92580 | 0.0000 | 0.0008 (left) | 74.900 |
| `dual_scale_1.00_balanced_s8` | Flat Walk | 0.4 | 536 | 536 | PASS | 0.49123 | 0.89596 | 0.0000 | 0.4935 (left) | 84.527 |
| `dual_scale_1.00_balanced_s8` | Stair Up 1x | 0.4 | 508 | 508 | PASS | 0.63302 | 0.92578 | 0.0000 | 0.0008 (left) | 74.900 |

#### 6B. Fabrication Tolerance (`delta = 0.5 mm` and `1.0 mm`, Dense 4-Corner Check)

| Design | `delta` (mm) | Overall Verdict | Passed | Corner `(a, b)` (mm) | Corner `L` (mm) | Corner Feasible | Worst Margin | Rejection Reasons | Failure Category |
| --- | ---: | :---: | :---: | --- | ---: | :---: | ---: | --- | --- |
| `dual_scale_1_minimize_size` | 0.5 | Partial | 1/4 (25%) | `(60.504, 165.551)` | 452.110 | True | 0.2167 | none | `none` |
| ↳ | ↳ | ↳ | ↳ | `(60.504, 164.551)` | 450.110 | False | 0.0000 | margin | `kinematic_or_wall` |
| ↳ | ↳ | ↳ | ↳ | `(59.504, 165.551)` | 450.110 | False | 0.0000 | bounds | `search_bound_only` |
| ↳ | ↳ | ↳ | ↳ | `(59.504, 164.551)` | 448.110 | False | 0.0000 | bounds, margin, reach | `both_bound_and_kinematic_wall` |
| `dual_scale_1_minimize_size` | 1.0 | Partial | 1/4 (25%) | `(61.004, 166.051)` | 454.110 | True | 0.2993 | none | `none` |
| ↳ | ↳ | ↳ | ↳ | `(61.004, 164.051)` | 450.110 | False | 0.0000 | margin | `kinematic_or_wall` |
| ↳ | ↳ | ↳ | ↳ | `(59.004, 166.051)` | 450.110 | False | 0.0000 | bounds | `search_bound_only` |
| ↳ | ↳ | ↳ | ↳ | `(59.004, 164.051)` | 446.110 | False | 0.0000 | bounds, reach | `both_bound_and_kinematic_wall` |
| `dual_scale_1.00_balanced_s8` | 0.5 | Partial | 2/4 (50%) | `(70.499, 161.886)` | 464.770 | False | 0.0000 | box_wall | `kinematic_or_wall` |
| ↳ | ↳ | ↳ | ↳ | `(70.499, 160.886)` | 462.770 | False | 0.0000 | box_wall | `kinematic_or_wall` |
| ↳ | ↳ | ↳ | ↳ | `(69.499, 161.886)` | 462.770 | True | 0.4922 | none | `none` |
| ↳ | ↳ | ↳ | ↳ | `(69.499, 160.886)` | 460.770 | True | 0.4553 | none | `none` |
| `dual_scale_1.00_balanced_s8` | 1.0 | Partial | 2/4 (50%) | `(70.999, 162.386)` | 466.770 | False | 0.0000 | box_wall | `kinematic_or_wall` |
| ↳ | ↳ | ↳ | ↳ | `(70.999, 160.386)` | 462.770 | False | 0.0000 | box_wall | `kinematic_or_wall` |
| ↳ | ↳ | ↳ | ↳ | `(68.999, 162.386)` | 462.770 | True | 0.4931 | none | `none` |
| ↳ | ↳ | ↳ | ↳ | `(68.999, 160.386)` | 458.770 | True | 0.4147 | none | `none` |

### Table 7 — Downstream Engineering Comparison on `flat_walk()` (Case 2C)

| Design | a (mm) | b (mm) | L (mm) | Load (N) | Period (s) | Rate (Hz) | Motor A Peak RPM | Motor A Peak |τ| (N·m) | Motor B Peak RPM | Motor B Peak |τ| (N·m) | PLA Thickness (mm) | Min SF | Governing Mode | Link Mass (g) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| minimize_size (seed 4) | 60.007 | 165.048 | 450.110 | 100.0 | 1.0 | 100.0 | 34.13 | 4.914 | 129.42 | 4.095 | 1.5 | 2.687 | `hole_bearing_sf` | 18.79 |
| balanced (seed 9) | 70.622 | 160.679 | 462.602 | 100.0 | 1.0 | 100.0 | 29.07 | 5.822 | 44.59 | 5.081 | 1.5 | 2.635 | `hole_bearing_sf` | 19.25 |

## 3. Figures

- [fig1_flat_walk_feasibility_map.png](figures/fig1_flat_walk_feasibility_map.png)
- [fig2_pathwise_margins.png](figures/fig2_pathwise_margins.png)
- [fig3_stair_height_sweep.png](figures/fig3_stair_height_sweep.png)

## 4. Key Engineering Conclusions

1. **Actuator Speed vs. Link-Length Trade-off (`minimize_size` vs. `balanced`)**: On `flat_walk()`, `minimize_size` achieves `L = 450.11 mm` (`2.15%` shorter than baseline `460.00 mm`) by riding the singularity floor (`mu1_min = 0.0500`), which drives Motor B to `129.42 RPM` (verified at `t = 0.99 s`, `idx = 99/99`, `foot = (65.51, 2.08) mm` right before ground touch; a wrap-aware central-difference check agrees to `1.42e-14 RPM`, confirming a genuine near-singularity speed spike rather than a seam artefact). Trading `+12.49 mm` of link length (`balanced`: `L = 462.60 mm`) lifts `mu1_min` nearly 10x (`0.487`) and cuts Motor B peak speed by **`65.5%`** to `44.59 RPM`, at the cost of a modest `+19–24%` increase in peak quasi-static torque (`4.91 -> 5.82 N·m` Motor A, `4.10 -> 5.08 N·m` Motor B) and essentially identical PLA link mass (`~18.8–19.3 g` at `1.5 mm` thickness, hole-bearing governed).
2. **`maximize_robustness` Coarse-vs-Dense Boundary Behavior**: Across seeds `0–9`, `maximize_robustness` had `0/10` verified passes and **`10/10` coarse-pass / dense-fail** outcomes (plus `0` coarse fails). Because maximizing `mu1 + mu2 + knee_clearance` pushes `a` and `b` toward the **left box wall (`x = 10 mm`, `Flat Walk:knee_l`)**, `WALL_SAFETY_EPSILON_MM = 1e-3 mm` at `4.0 mm` coarse sampling was insufficient to prevent `0.8 mm` dense samples from overshooting the left wall by `0.00185–0.00187 mm`.
3. **Flat-to-Stair Transfer Ceiling vs. Dual-Path Re-Optimization**: The Case 2 flat-walk `minimize_size` leg transfers unchanged up to `1.625x` (`74.75 mm` span) and fails at `1.75x` (`80.50 mm`) strictly on `reach` (`Stair Up 1.75x` `obs_mu1_min = 0.0602 > 0.05`, `violations['margin'] = 0.0`). Dual-path re-optimization extends verified feasibility through `2.00x` (`92.00 mm`, `10/10` seeds) and `2.125x` (`97.75 mm`, `8/10` seeds), while at `2.25x` (`103.50 mm`) and `2.50x` (`115.00 mm`) no verified design was found under the tested search (`0/10` seeds, and none of the `675` points on the `2.25x` 5 mm grid check passed the coarse screen).
4. **Tolerance Sensitivity Near Search Bounds**: The nominal `1.00x` dual-path `minimize_size` design (`a = 60.00 mm`) passes only `1/4` (`25%`) tolerance corners at `delta = 0.5 mm` because it sits directly on `a_bounds[0] = 60.0 mm` (`search_bound_only` on `-delta_a`) and `mu1_min = 0.05` (`margin` on `-delta_b`). In contrast, nominal `1.00x` `balanced` (`a = 70.00 mm`) passes `2/4` (`50%`) at `0.5 mm`.

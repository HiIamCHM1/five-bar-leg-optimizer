# Five-Bar Leg Studio V2 — Standalone Benchmark Report Bundle

This directory (`benchmark_report_bundle/`) is a self-contained, code-free bundle of benchmark data, JSON records, high-DPI figures, offscreen GUI screenshots, and summaries for **Five-Bar Leg Studio V2** on branch `v2-only` (commit `7f133d08bce8`).

## Reproducibility & Separate Runner Code

Per the zero-code bundle rule, **no Python scripts or cache files reside in `benchmark_report_bundle/`**. All reusable benchmark driver and plotting scripts live separately in:

- `leg_studio_v2/benchmarks_v2_runner/`
  - `common.py` — shared frozen settings, acceptance rule, clearance/residual helpers, CSV/JSON writers
  - `run_case1.py` — Level 1 (1A analytical checks, 1B optimization & roundtrip, 1C failure diagnostics & GUI checks)
  - `run_case2.py` — Level 2 (2A 30 Flat Walk searches, 2B ±0.5 mm tolerance corners, 2C structural screening S1–S4 & GUI screenshot)
  - `run_case3.py` — Level 3 (3A pilot & width freeze, 3B formal transfer checks, 10 Balanced redesigns, 0.4 mm sensitivity, figures)
  - `run_case3_addendum.py` — Case 3 Addendum (post-benchmark fixed-geometry comparison of `C2A-MS-S1` at `W = 240.0 mm`; coarse and dense evaluations only, no optimization sweep)
  - `build_handoff.py` — generates `run_manifest.json`, `issues.csv`, `README.md`, and `summary.md`

### Exact Execution Commands (in Case Order)

Run from the repository root (`five-bar-leg-optimizer/`):

```bash
QT_QPA_PLATFORM=offscreen python3 -m leg_studio_v2.benchmarks_v2_runner.run_case1
QT_QPA_PLATFORM=offscreen python3 -m leg_studio_v2.benchmarks_v2_runner.run_case2
QT_QPA_PLATFORM=offscreen python3 -m leg_studio_v2.benchmarks_v2_runner.run_case3
python3 -m leg_studio_v2.benchmarks_v2_runner.build_handoff
```

To reproduce the **Case 3 Addendum** (post-benchmark fixed-geometry comparison at `W = 240.0 mm`, generating `case3/reuse_minimize_size_checks.csv` and `case3/comparison_at_240mm.csv` without modifying existing Case 1–3 artifacts):

```bash
python3 leg_studio_v2/benchmarks_v2_runner/run_case3_addendum.py
```

## Directory Contents

- `run_manifest.json` — pinned Git/environment metadata, frozen settings, pilot vs. formal labels, screenshot provenance, and post-benchmark addendum registry.
- `issues.csv` — structured log of expected design failures and software discrepancies (`5` total entries).
- `summary.md` — concise publication-ready engineering conclusions with full traceability to raw files and `run_id`s.
- `inputs/` — exact runtime copies of `materials.json` and `hardware_library.json`.
- `case1/` — Level 1 Basic verification, optimization roundtrip, and Violations tab GUI integration.
- `case2/` — Level 2 Flat Walk three-goal optimization (30 runs), fabrication-tolerance corners, and structural screening (`S1`–`S4`).
- `case3/` — Level 3 tighter right-side envelope transfer checks, formal redesign at `W = 240.0 mm`, `0.4 mm` sampling-sensitivity check, and the post-benchmark fixed-geometry addendum CSVs (`reuse_minimize_size_checks.csv` and `comparison_at_240mm.csv`).

## Screenshot Provenance & Run IDs

| Screenshot | Run ID | Tab / View | Exact Inputs |
| --- | --- | --- | --- |
| `case1/fig_1c_reach_violations.png` | `C1C-REACH` | `Violations` (filtered to `reach`) | Locked `a=40, b=49 mm`, box `180×120 mm` (`margin=10 mm`), 3-vertex reference path |
| `case1/fig_1c_box_wall_violations.png` | `C1C-WALL` | `Violations` (filtered to `box_wall`) | Locked `a=50, b=50 mm`, box `180×85 mm` (`margin=10 mm`), 3-vertex reference path |
| `case2/fig_2c_load_capacity_bom.png` | `C2C-S3` | `Load Capacity, Assembly BOM & Exports` | Balanced winner `C2A-BAL-S1` (`a=86.9103, b=143.7901 mm`), PLA, `15 N` stance (`30 N` landing), `width=20.0 mm`, `M4` bore (`4.0 mm`), `thickness=3.0 mm`, `pocket_cutout=False` |

## Deviations & Notes

1. **Flat Walk Input Source:** `10N real run.json` was not present in the repository or parent workspace; per Section 2A, `flat_walk()` from `leg_studio_v2.core.paths` was used and archived in `case2/flat_walk.csv` and `case2/input_project.json`.
2. **Quasi-Static Sign Convention (Level 1A):** `leg_studio_v2.engineering.structural.quasi_static_path()` applies an upward ground reaction vector `[0, +foot_load_n]` at the foot (`torque = -J^T * F_ground`, `axial = solve([u_L, u_R], -F_ground)`). Passing `foot_load_n = 10.0 N` directly corresponds to a `10 N` vertically upward ground reaction, yielding `-8.333333 N` compression in both distal links and `+0.333333 / -0.333333 N·m` holding torques on Motors A / B.

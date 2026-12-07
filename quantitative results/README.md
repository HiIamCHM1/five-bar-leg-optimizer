# Quantitative Benchmark Results Guide

> **TL;DR for Report Writing:** Use **`formal/`** only. It contains the final 10-seed benchmark data (`seeds 0–9`), all 7 summary tables, and all 3 publication figures. The other two folders (`pilot/` and `pilot_300mm/`) are kept only as an audit trail of the pre-formal setup checks.

---

## 1. Folder Overview

| Folder | What It Is | Use in Final Report? |
| --- | --- | --- |
| **`formal/`** | **Final frozen 10-seed benchmark run** (`seeds 0–9`, `300 x 300 mm` box for Cases 2 & 3, stair scales `0.75..2.50` + follow-ups `1.625` & `2.125`, `2.25x` grid check, 7 deliverable tables, and 3 300-DPI figures). | **Yes — use this for all tables, numbers, and figures.** |
| **`pilot/`** | **Initial seed-0 diagnostic run** (`240 x 240 mm` box). Showed `0/675` feasible points on `flat_walk()` because `B=(200, 180) mm` and reaching `(65, 0) mm` forces the left knee outside `x >= 10 mm` (`box_wall`). | **Optional audit trail only** (explains why Cases 2 & 3 moved to `300 x 300 mm`). |
| **`pilot_300mm/`** | **Intermediate seed-0 re-pilot** (`300 x 300 mm` box, stair scales `0.75..1.75`). Verified feasibility and identified the stair-height pass/fail transition before freezing `formal/`. | **No** (completely superseded by `formal/`). |

---

## 2. What Is Inside `formal/`

### Start Here (Report & Figures)
- **`formal/BENCHMARK_REPORT.md`**: Ready-to-use Markdown report containing environment metadata, the pilot-to-formal note, all **7 quantitative deliverable tables**, and key engineering conclusions.
- **`formal/figures/`** (all 300 DPI PNGs):
  - `fig1_flat_walk_feasibility_map.png` — 5 mm `(a, b)` feasibility map for `flat_walk()` showing failure modes, baseline `(70, 160)`, best 1 mm grid point, and selected optimizer designs.
  - `fig2_pathwise_margins.png` — `mu1` and `mu2` singularity margins vs. normalized `flat_walk()` progress against the `0.05` threshold.
  - `fig3_stair_height_sweep.png` — Unchanged Case 2 leg transfer vs. dual-path re-optimized link length `L` and seed success rate (`k/10`) across stair vertical spans (distinguishing main sweep vs. `follow_up=True` points and the `2.25x` grid check).

### Raw Data & Supporting Files (`formal/`)
- **`raw_runs.csv`**: One row per optimizer run (`132` rows across Case 1A, Case 2, Case 3A main + `follow_up=True` `2.125x` runs, and Case 3B impossible control), with separate search vs. final coarse/dense evaluation counts, runtime, and coarse/dense verdicts.
- **`per_path_diagnostics.csv`**: Per-path breakdown (`487` rows) including `n_samples`, `n_valid`, min `mu1`/`mu2`, box/knee clearances, `max_interior_angle_step_deg`, `last_to_first_angle_step_deg`, and `max_fk_residual_mm`.
- **`case2_broad_grid.csv`**: `675`-point `(a, b)` sweep (`a in [60, 180]`, `b in [50, 180]`, 5 mm step) on `flat_walk()` (`12/675` verified feasible).
- **`case2_refine_grid.csv`**: `66`-point 1 mm refinement grid (`a in [60, 65]`, `b in [165, 175]`) around the shortest verified broad-grid point.
- **`case3_grid_check_2.25x.csv`**: `675`-point 5 mm broad-grid check on `flat_walk + Stair Up 2.25x` confirming `0/675` feasible grid points at `2.25x` (`103.50 mm` vertical span).
- **`summary.json`**: Complete structured JSON summary behind `BENCHMARK_REPORT.md`.
- **`frozen_configs.json`**: Exact frozen path coordinates, stair scales, box/mount parameters, and optimizer settings.
- **`metadata.json`**: Exact frozen CLI command, Git commit hash, Python/NumPy/SciPy versions, CPU/OS info, and UTC timestamp.
- **`unit_tests.log`**: Separate `pytest leg_studio_v2/tests/ -v` output (`144 passed, 5 skipped`).
- **`case1a_project.json` / `case1b_poses.json` / `case2_flat_walk.csv`**: Case 1A roundtrip project file, the 18 frozen Case 1B workspace verification poses, and exported `flat_walk()` coordinates.

---

## 3. Notes on Conventions
- **`N/A` vs `0`**: Any metric that was not computed or is inapplicable (e.g., `L_mm` when `0/10` seeds succeeded) is recorded as `N/A`, never `0`.
- **`pilot/` vs `formal/` box size**: Case 1A always uses the `240 x 240 mm` box. Cases 2 & 3 use `300 x 300 mm` in `pilot_300mm/` and `formal/`, whereas `pilot/` keeps the original `240 x 240 mm` diagnostic untouched.

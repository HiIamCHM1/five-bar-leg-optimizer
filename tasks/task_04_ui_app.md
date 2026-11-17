# Task 04: Desktop application, diagnostics, and export

Build the PySide6 front end, the Matplotlib diagnostic plots, and the file import/export. This phase completes the end-to-end application.

## Scope

| File | Action |
|------|--------|
| `src/five_bar/io.py` | New. Path import, JSON and CSV export. |
| `src/five_bar/diagnostics.py` | New. Matplotlib figures. |
| `src/five_bar/app.py` | New. PySide6 window. |
| `src/five_bar/__main__.py` | New. Entry point. |
| `tests/test_io.py` | New. |
| `tests/test_diagnostics.py` | New. |
| `tests/test_app.py` | New. |
| `pyproject.toml` | Add the `five-bar` script entry point and the `gui` marker. |

Tasks 01 through 03 must be complete and their tests green before this phase starts.

Every number in this file was computed from the reference implementation.

## Architecture boundary

The core modules `types.py`, `kinematics.py`, `evaluator.py`, and `optimizer.py` keep zero Qt imports. Only `app.py` and `__main__.py` may import PySide6. This separation is what lets the headless core be tested on a machine with no display.

`app.py` holds Qt widgets. Every number-producing operation calls into the core and returns a dataclass. The GUI never recomputes kinematics itself.

## What to implement

### io.py

| Function | Contract |
|----------|-----------|
| `load_path(path)` | Read a CSV of x,y pairs in mm from disk. Return a `TaskPath`. The file's first row may hold a header, which is detected and skipped. Reject rows that do not hold exactly two finite numbers with `ValueError` naming the line number. |
| `load_path_points(rows, name, closed)` | Build a `TaskPath` from an in-memory sequence of (x, y) pairs. Validate that there are at least 2 points and that all are finite. |
| `sample_paths()` | Return the built-in stepping-path examples. Each is a `TaskPath` with a descriptive `name` and a `closed` flag. Provide at least one closed cycle and one open sweep. |
| `export_json(result, path)` | Write the optimization result as JSON. Angles go out in degrees. |
| `export_csv(result, path)` | Write the per-sample motion data as CSV with a header row. |

The JSON export carries:

- the design vector `[d, a, b]` and the objective
- `found_feasible`, `verified_feasible`, and `success`
- the feasibility flag, the sorted rejection reasons, and the violation terms
- the runtime in seconds and the evaluation count
- the reconstruction residuals `max_fk_residual` and `max_loop_residual`
- the observed margins `obs_mu1_min` and `obs_mu2_min`
- the per-seed summary: the seed list, each seed's best design, objective, and feasibility flag
- the per-sample tracked joint angles and foot positions, in degrees and mm
- the per-sample `valid` mask and `sigma_fk` labels

Non-finite values (NaN, Infinity) are serialized as JSON `null`. Neither is a standard JSON value, so the exporter must not rely on non-standard extensions. This matters for the failure case, where a report may carry NaN observations.

The CSV export carries one row per sample with the columns `progress`, `q1_deg`, `q2_deg`, `foot_x_mm`, `foot_y_mm`, `mu1`, `mu2`. `progress` runs from 0 to 1 across the samples.

Both exporters return the path they wrote so the caller can report it.

### diagnostics.py

| Function | Contract |
|----------|-----------|
| `plot_mechanism(params, q, foot_or_branch, path=None)` | Draw the linkage at a configuration: A, B, the four moving links, the knee points, and the foot. Optional target path overlay. Return a Matplotlib `Figure`. |
| `plot_margins(report, config)` | Two stacked panels over path progress: `mu1` and `mu2`, each with its threshold line drawn from `config.mu1_min` and `config.mu2_min`. Return a `Figure`. |
| `plot_comparison(base_params, base_report, opt_params, opt_report)` | Overlay the two designs' foot trajectories and link geometry. Return a `Figure`. |
| `plot_penalties(report)` | Show the violation terms of an infeasible candidate as a bar chart. Return a `Figure`. |

`plot_mechanism` takes the tracked foot or the branch sign because forward kinematics has two possible roots for a given `q`, and the caller holds the one that was tracked. `plot_margins` takes the config because the report holds observed minima, not the configured thresholds. `plot_comparison` takes both parameter sets because a report holds `2a + 2b` but not `d`, `a`, and `b` separately.

Use the Agg backend when no display is available. Never call `plt.show()` inside these functions.

### app.py

A PySide6 main window with:

- A task panel: pick a built-in example, import a CSV, and toggle the path between open and closed.
- A design panel: inputs for d, a, b, the working mode, the joint limits, the margin thresholds, and the sample spacing.
- A bounds panel: editable lower and upper bounds for d, a, and b, matching `EvalConfig.d_bounds`, `a_bounds`, and `b_bounds`.
- An **Analyze current design** button that runs `evaluate_design` and shows the feasibility verdict, the objective, the rejection reasons, and the margins. This works before any optimization runs.
- An **Optimize** button that runs `optimize_design` in a background worker thread and shows progress, so the window stays responsive.
- A comparison view: baseline design against optimized design.
- A plot area for the diagnostics figures.
- An animation of the leg motion along the path.
- Export buttons for JSON and CSV.
- An input field showing the last written export path.

Angles display in degrees. Convert at the GUI boundary only.

### __main__.py

Provide `main()` that starts the Qt application. `python -m five_bar` and the `five-bar` console script both work.

## Gates

Run: `python -m pytest tests/ -v`

### Headless core stays headless

| Test | Assertion |
|------|-----------|
| `test_core_modules_do_not_import_qt` | Import `five_bar.types`, `five_bar.kinematics`, `five_bar.evaluator`, and `five_bar.optimizer` in a fresh subprocess and assert that `sys.modules` contains no key starting with `PySide6` and no key starting with `Qt`. |
| `test_core_modules_pass_without_a_display` | The same import check runs with the environment variable `QT_QPA_PLATFORM` set to `offscreen`. |

### Import and export

| Test | Assertion |
|------|-----------|
| `test_load_path_reads_a_two_column_csv` | A CSV with 5 rows loads into a `TaskPath` with 5 points of shape (5, 2), and the values match to within 1e-12. |
| `test_load_path_skips_a_header_row` | A CSV whose first row holds text loads with the header excluded. |
| `test_load_path_rejects_a_malformed_row` | A row holding one number raises `ValueError` whose message contains the line number. |
| `test_load_path_rejects_non_finite_values` | A row holding `nan` raises `ValueError`. |
| `test_load_path_requires_two_points` | A CSV with one data row raises `ValueError`. |
| `test_sample_paths_provide_open_and_closed_examples` | `sample_paths()` returns at least two paths, at least one with `closed` True and at least one with `closed` False. |
| `test_export_json_uses_degrees` | The exported JSON contains `q1_deg` and `q2_deg` keys, and their values equal the report's radian angles converted to degrees to within 1e-9. The JSON holds no radian key for the joint angles. |
| `test_export_json_records_both_verdicts` | The exported JSON contains `found_feasible`, `verified_feasible`, and `success`. |
| `test_export_json_records_runtime_and_residuals` | The exported JSON contains the runtime in seconds and both `max_fk_residual` and `max_loop_residual`. |
| `test_export_json_records_the_per_seed_summary` | The exported JSON contains the seed list and one entry per seed with its best design and feasibility flag. |
| `test_export_json_records_the_failure_diagnostics` | For an optimization that found no feasible design, the exported JSON still carries the rejection reasons, the violation terms, and a finite design vector. |
| `test_export_json_writes_null_for_non_finite_values` | A report whose observations are NaN produces `null` in the JSON, and the file parses with the standard library `json` module. |
| `test_export_csv_has_the_expected_header` | The first CSV line equals `progress,q1_deg,q2_deg,foot_x_mm,foot_y_mm,mu1,mu2`. |
| `test_export_csv_row_count_matches_the_report` | The CSV holds one data row per sample of the exported report. For the closed 12 mm square path at 5 mm spacing the report holds 10 samples, so the CSV holds 10 data rows. |
| `test_export_csv_progress_runs_from_zero_to_one` | The first `progress` value is 0.0 and the last is 1.0, to within 1e-12, and the values increase monotonically. |
| `test_export_csv_angles_match_the_report` | The first row's `q1_deg` equals the report's first q1 in degrees to within 1e-9, which is -87.041005508 for the 12 mm square path. |
| `test_export_round_trips_through_the_reader` | Export a result to CSV, then confirm the exported joint angles match the source report's angles converted to degrees to within 1e-9. |
| `test_exports_return_the_written_path` | Both exporters return a `Path` that exists on disk and is non-empty. |

### Diagnostics

| Test | Assertion |
|------|-----------|
| `test_plot_mechanism_returns_a_figure` | The call returns a `Figure` with at least one axes and does not raise. Pass the tracked foot position as the third argument. |
| `test_plot_mechanism_accepts_a_branch_sign` | Passing the branch sign instead of the foot position also returns a figure without raising. |
| `test_plot_margins_draws_the_threshold` | The returned figure has two axes, and the threshold line appears in each panel's line list. The threshold value comes from `config.mu1_min` and `config.mu2_min`, not from the report's observed minima. |
| `test_plot_comparison_accepts_two_reports` | Two parameter sets and two reports render without raising, and the figure has at least one axes. |
| `test_plot_penalties_renders_violation_terms` | A report with three nonzero violation terms renders without raising. |
| `test_diagnostics_do_not_call_show` | Monkeypatch `matplotlib.pyplot.show` with a recorder and assert it was not called by any plotting function. |

### GUI

| Test | Assertion |
|------|-----------|
| `test_gui_imports_and_builds_offscreen` | With `QT_QPA_PLATFORM=offscreen`, importing `five_bar.app` and constructing the main window succeeds without raising. |
| `test_gui_analyze_button_reports_a_verdict` | Set the design fields to a known-infeasible design, click Analyze, and assert the status label names at least one rejection reason. |
| `test_gui_analyze_button_accepts_a_feasible_design` | Set the fields to a known-feasible design, click Analyze, and assert the status label reports feasibility with the objective. |
| `test_gui_displays_angles_in_degrees` | After an analysis, the angle labels hold degrees, so a value near -40 rad does not appear. |
| `test_gui_exposes_the_bounds_inputs` | The window has editable inputs for the d, a, and b bounds, and changing one changes the `EvalConfig` the analysis uses. |
| `test_gui_exposes_the_closed_open_toggle` | The window has a control that switches the task path between open and closed, and the choice reaches the evaluator. |
| `test_gui_export_writes_a_file` | Click Export JSON, and assert the file exists and parses as JSON with the expected top-level keys. |
| `test_gui_runs_the_core_not_its_own_math` | Assert `five_bar.app` imports `evaluate_design` from `five_bar.evaluator` and calls it, so the GUI has no private kinematics implementation. |

Run the GUI tests with `QT_QPA_PLATFORM=offscreen` set in the environment. Mark them with `@pytest.mark.gui` and register the marker in `pyproject.toml` under `[tool.pytest.ini_options] markers`.

### End to end

| Test | Assertion |
|------|-----------|
| `test_end_to_end_import_optimize_export` | Load a built-in path, optimize it, and export to JSON and CSV. Assert the JSON reports a feasible design, the CSV has one row per sample, and the exported design matches the result. |
| `test_end_to_end_reports_an_infeasible_task` | A path out of reach of every design in the bounds returns `found_feasible` False, and the exported JSON carries the rejection reasons and the retained infeasible design. |
| `test_end_to_end_exercises_the_animation` | The animation builder produces one frame per sample without raising, for both an open and a closed path. |
| `test_end_to_end_compares_two_designs` | The comparison view renders a baseline design against an optimized one and the exported JSON carries both. |

## Definition of done

- `python -m pytest tests/ -v` exits 0 with all tests passing.
- `python -m five_bar` launches the window without an import error.
- The core modules still import with zero Qt modules loaded.
- The application imports a path, analyzes a design, optimizes, compares against a baseline, animates the motion, plots the diagnostics, and exports JSON and CSV.
- A failed optimization still exports a usable diagnostic report.

# Task 10: Candidate comparator and Robotic Leg Lab

Implement `src/five_bar/comparator.py` and add the separate `Robotic Leg Lab` workspace. The comparator owns cell evaluation, verdict tiers, ranking, and trade-offs. The UI only displays headless reports.

## Scope

| File | Action |
|------|--------|
| `src/five_bar/comparator.py` | Replace `NotImplementedError` with candidate and scenario comparison. |
| `src/five_bar/leg_lab.py` | New PySide6 adapter for gait, actuator, clearance, and matrix reports. |
| `src/five_bar/app.py` | Wrap the existing splitter in `workspace_tabs` and connect current-candidate import. |
| `tests/test_comparator.py` | New. Synthetic orchestration gates and one real integration smoke test. |
| `tests/test_leg_lab.py` | New GUI gates. Keep all existing test files unchanged. |

Tasks 07 through 09 and every pre-existing test must be green. Do not change `leg_types.py`, the four public operation signatures, the existing sidebar, or the five optimizer plot pages. Only `leg_lab.py` and the existing GUI layer may import Qt.

## Implementation phases

### Phase 1: Validate inputs and orchestrate real cells

A bare scenario sequence means `ComparisonScenarios(scenarios,ranking_key="total_length")`. Require at least one design and unique design names. Preserve design input order in `candidates` and scenario input order in each `cells` tuple.

For each design/scenario cell, perform these operations in order:

1. Call `generate_walking_cycle(scenario.gait_config,mount=design.mount)`.
2. Call `evaluate_extended_design(design.params,cycle.task_path,design.eval_config,box=design.box,mount=design.mount,allow_slide_b=False)`. Retain the returned `ExtendedDualReport`, including its separate resampling behavior and any `ground` reason.
3. Call `evaluate_actuator_requirements` on the same cycle, scenario load cases and specifications, and the effective actuator config.
4. Call `check_physical_clearance` on that same cycle, scenario geometry, and the effective clearance config.
5. Store all four objects in `ComparisonCell`. Prefix cell finding strings with `kinematics:`, `actuator:`, or `clearance:` and keep the structured findings inside their reports.

`design.eval_config.mode` is authoritative. Reject a non-None scenario actuator or clearance mode that differs before evaluating any cell. Otherwise use `dataclasses.replace` to put the candidate mode into both effective configs. Never silently evaluate one cell in two working modes.

A mount and box remain paired input state. `CandidateDesign` already rejects a one-sided pair and a `params.d` mismatch. Before kinematic evaluation, verify that the box is valid and both motor pivots A and B lie inside `box.safe_bounds` without clamping. The existing evaluator clamps a mount, so an invalid placement must bypass that evaluator, set `kinematics=None`, and produce a failed packaging finding. Still retain the cycle, actuator, and clearance reports. Never substitute the clamped placement or claim that it passed packaging.

### Phase 2: Compute tiers, metrics, and ranks

A cell fails when kinematics is infeasible, actuator verdict is `fail`, clearance fails, or packaging prevalidation fails. With no failure, actuator `not_verified` makes the cell `not_verified`. Otherwise it passes. Aggregate each design with `fail > not_verified > pass`. Keep failed and unverified designs visible with `rank=None` and exclude them from `ranked_design_names`.

Use `params.total_length` for `total_length_mm`. Cell actuator utilization is the maximum finite ratio among speed, torque-at-speed, and combined continuous utilization. Aggregate maxima for utilization and minima for body clearance. Use NaN for missing actuator utilization, and `math.inf` for body clearance when no pair is Z-active. Hinge results never enter body clearance. Compute `actuator_margin = max(0.0,1.0-worst_actuator_utilization)` only for ranking verified-pass designs.

Rank only pass designs with these exact keys:

| Key | Primary order | Tie-break |
|-----|---------------|-----------|
| `total_length` | Ascending length | Name ascending |
| `actuator_margin` | Descending margin | Total length, then name |
| `clearance` | Descending minimum body clearance | Total length, then name |

Assign consecutive ranks starting at 1 in sorted order. A clearance-primary run requires at least one checked finite body-pair measurement in every cell and raises `ValueError` otherwise. Do not convert NaN or `math.inf` clearance to zero.

### Phase 3: Emit structured trade-offs

Compare every longer passing design with every shorter passing design. Emit a `TradeOffReason` only when the longer design improves worst-cell actuator margin or minimum body clearance. Record both names, all scenario names, the positive length delta, and only measured benefit deltas.

Use `MetricDelta(metric="clearance_mm",unit="mm",direction="increase")` for clearance and `MetricDelta(metric="actuator_utilization",unit="fraction",direction="decrease")` for utilization. Store utilization as a fraction, while text formats it as a percentage. `scenario_name=None` on a design-wide delta. Never rank or claim an improvement from `not_verified` evidence.

### Phase 4: Add the separate lab workspace

In `app.py`, keep `self.splitter`, its sidebar, status area, plot tabs, and sizes intact. Add `self.workspace_tabs = QTabWidget()` with exactly `Optimizer` containing the existing splitter and `Robotic Leg Lab` containing `self.leg_lab`. Do not add gait or motor controls to `sidebar_tabs` or `plot_tabs`.

`leg_lab.py` provides `LegLabWidget`, candidate import, saved-JSON loading, individual gait, actuator, and clearance actions, and candidate comparison. It calls the four public functions rather than reproducing their equations. Use the existing worker-thread pattern for comparisons. Show actuator assumptions, findings, and `not_verified` in visible labels or table cells without requiring an export. Transform plotted chassis-local witnesses with `packaging.local_to_world` when `cycle.mount` is present.

Expose `import_candidate(design)`, `show_comparison(report)`, `import_current_button`, `assumptions_label`, and `verdict_label` for tests and the app callback. The app's current-candidate callback builds a `CandidateDesign` from `current_extended_params()`, `current_config()`, and the paired current box and mount when packaging is active. `leg_lab.py` must not import `app.py`.

## Exact synthetic orchestration fixture

Use `Short = CandidateDesign("Short",ExtendedLinkParams.from_symmetric(100,90,60))`, whose moving length is 300 mm. Use `Long = CandidateDesign("Long",ExtendedLinkParams(d=100,a_l=95,b_l=60,a_r=95,b_r=60))`, whose length is 310 mm. Create scenarios named `walk`, `stair`, and `stand`, each with the repeated-cycle gait settings from Task 09, one zero-load `AssumedLoadCase`, complete symmetric actuator specifications, and the Task 09 link-only geometry.

Monkeypatch the four functions imported by `five_bar.comparator`. Return a distinct cycle and retained report object for every design/scenario key. Construct actuator and clearance reports with their candidate `params`, `cycle`, `working_mode`, and `left_branch_convention="extended_target_T"`; actuator reports also carry their `ActuatorSpecs`. Kinematics is feasible, clearance passes, and actuator verdict is `pass` except in the explicit tier cases. Give each fake actuator case report zero utilization arrays except `torque_speed_utilization=np.array([u,u])`. Give clearance one checked pair and `min_clearance_mm=c`.

| Design | Scenarios | Utilization `u` | Clearance `c` |
|--------|-----------|-----------------|---------------|
| Short | all three | 0.96 | 0.8 mm |
| Long | all three | 0.71 | 5.4 mm |

The expected call order is design-major, then scenario order, for six cells. Each operation is called once per cell. Actuator and clearance receive the identical cycle object for that cell, and kinematics receives its `task_path`. Each `ComparisonCell` retains the exact four objects returned by the monkeypatches.

The baseline synthetic report has Short rank 1 and Long rank 2 under `total_length`, `ranked_design_names=("Short","Long")`, and exactly one trade-off. Its fields are:

- `candidate_name="Long"`, `reference_name="Short"`, `length_delta_mm=10.0`, and all three scenario names.
- Clearance delta from 0.8 to 5.4 mm, an increase of 4.6 mm.
- Actuator utilization delta from 0.96 to 0.71, a reduction of 0.25 or 25 percentage points.
- Message exactly `Long is 10.0 mm longer than Short but improves minimum body clearance from 0.8 mm to 5.4 mm and reduces worst actuator utilization from 96.0% to 71.0% across 3 scenarios.`

## Comparator gates

Run `python -m pytest tests/test_comparator.py -v`.

| Test | Assertion |
|------|-----------|
| `test_orchestrates_every_real_cell_on_one_cycle` | The synthetic fixture produces the exact six-call order, object identities, effective modes, cell order, and 300 and 310 mm lengths described above. |
| `test_total_length_rank_and_structured_tradeoff` | Assert every baseline rank, delta, unit, direction, scenario scope, and the exact message above. Short margin is 0.04 and Long margin is 0.29. |
| `test_margin_and_clearance_ranking` | Under `actuator_margin` and `clearance`, Long ranks first and Short second. Bare scenarios default to total-length ranking. |
| `test_incomplete_motor_case_is_visible_unranked` | Add `Incomplete` with actuator `not_verified` only in `stair`. Its cells are pass, not_verified, pass. Its tier is `not_verified`, rank is `None`, and it appears in no rank or trade-off. |
| `test_known_failure_is_unranked_and_precedes_missing_specs` | Add `Broken` with actuator `fail` in `walk`, `not_verified` in `stair`, and pass in `stand`. Its cells receive those tiers, its design tier is `fail`, and it remains visible but unranked. |
| `test_every_failure_source_fails_the_cell` | Independently set kinematics infeasible, actuator failed, and clearance failed. Each produces a failed cell even when the other two reports pass. A `ground` reason remains attributed to `kinematics`. |
| `test_ranking_tie_breaks` | Equal total lengths use name ascending. Equal margin or clearance uses shorter length first, then name ascending. Reverse input order in the test so input order cannot pass accidentally. |
| `test_clearance_rank_requires_measurements` | With any cell containing no checked finite pair, clearance ranking raises `ValueError` even when that cell passes with `min_clearance_mm=math.inf`. Total-length ranking retains the `math.inf` clearance honestly. |
| `test_tradeoff_requires_a_real_benefit` | A longer pass design with no margin or clearance improvement emits nothing. A benefit in only one metric emits only that delta. Unverified longer designs emit nothing. |
| `test_mount_box_contract_and_no_clamping` | One-sided mount/box and `params.d != mount.distance` raise `ValueError`. An original pivot outside the safe box produces a failed unranked cell with `kinematics=None`; the extended evaluator is not called with a clamped mount. |
| `test_mode_mismatch_fails_before_evaluation` | A non-None scenario mode different from the candidate mode raises `ValueError`, and none of the four operation spies is called. |
| `test_headless_modules_have_no_qt_imports` | Import `leg_types`, `gait`, `actuators`, `clearance`, and `comparator` in a fresh subprocess. No module starts with `PySide6` or `Qt`. |

## Real integration smoke gate

`test_real_comparison_smoke_without_optimizer` uses no monkeypatched evaluator and no optimizer. Compare one `Short` design against one scenario with `GaitConfig(ride_height_mm=100,stance_travel_mm=20,swing_clearance_mm=5,cycle_period_s=2,duty_factor=0.6,stride_center_x_mm=50,n_samples=20)`. Use `EvalConfig(mode=MODE_O,d_bounds=(50,150),a_bounds=(50,150),b_bounds=(30,100),sample_spacing_mm=2,mu1_min=0,mu2_min=0,max_step_deg=180)`, one unloaded case, and `ActuatorSpec(1000,1000,1000,1000,1000)` on both joints. Use Task 09 link radii on `ZSpan(0,4)` and `ClearanceConfig(mode=MODE_O,min_clearance_mm=0,min_hinge_angle_rad=0)`.

Assert one real cell, `tier="pass"`, rank 1, `ranked_design_names=("Short",)`, feasible extended kinematics, passing actuator and clearance reports, 20 exact cycle samples, `cell.actuator.cycle is cell.cycle`, length 300 mm, and finite utilization and body clearance. This gate tests integration without depending on optimizer success or random seeds.

## Lab and app gates

Run GUI tests with `QT_QPA_PLATFORM=offscreen` and `@pytest.mark.gui`.

| Test | Assertion |
|------|-----------|
| `test_workspace_wraps_existing_optimizer_offscreen` | Construct `MainWindow`. Top-level labels are exactly `Optimizer` and `Robotic Leg Lab`; page 0 is `window.splitter`, page 1 is `window.leg_lab`. Sidebar labels remain `Box && Paths`, `Linkage && Toe`, `Optimize && Export`. Plot labels remain `Mechanism`, `Margins`, `Violations`, `Comparison`, `Animation`. |
| `test_leg_lab_constructs_offscreen_without_running_comparison` | Constructing the main window and lab raises nothing and starts no comparison worker. |
| `test_current_optimizer_candidate_imports` | Change current dimensions and toe, click `import_current_button`, and assert the selected lab `CandidateDesign` matches `current_extended_params()` and `current_config()`. In packaging mode it carries the same box and mount as a pair. |
| `test_lab_calls_public_headless_functions` | Wrap the four public functions with spies and invoke the four lab actions. Each is called once. Actuator and clearance receive the cycle returned by gait, and matrix display uses the object returned by `compare_candidate_designs`. No private UI solver supplies the result. |
| `test_not_verified_and_assumptions_are_visible` | Show the synthetic report containing `Incomplete`. `verdict_label` and the visible matrix contain `not_verified`, its rank display is blank or `None`, and `assumptions_label` contains every string in `ACTUATOR_ASSUMPTIONS`, including the conservative two-quadrant rule. No export is opened. |
| `test_comparison_uses_existing_worker_pattern` | Run an instant monkeypatched comparison through the lab worker and process events until completion. The comparator runs off the GUI thread and the returned report reaches `show_comparison`. |
| `test_mounted_witness_plot_uses_public_transform` | For a translated and rotated mount, plotted witness coordinates equal `local_to_world(report.witness_points_mm,cycle.mount)` within 1e-9. Without a mount they remain unchanged. |

## Definition of done

- `python -m pytest tests/test_comparator.py -v` and `python -m pytest tests/test_leg_lab.py -v` exit 0.
- `QT_QPA_PLATFORM=offscreen python -m pytest tests/ -v` exits 0, including every older GUI and headless test.
- Only pass designs receive ranks, and failure takes precedence over missing specifications.
- The real smoke test passes without an optimizer.
- The existing optimizer workspace is unchanged inside the new top-level tab, and the lab displays unverified results and assumptions directly.

# Five Bar production software MOC

Verified against production source on 2026-11-23. This is a static source map; the headless GUI regression suite was run under Qt's offscreen platform.

For the current GUI workflows, read [HOW_IT_WORKS.md](HOW_IT_WORKS.md). For the original conceptual guide and worked equations, read [How It Works v4.1](<HOW_IT_WORKS.md_—_Five-Bar_Robotic_Leg_Optimizer_&_Lab_(v4.1).docx>).

## How to use this map

- Treat the linked Python source as authoritative. This map routes questions; it does not replace implementation details.
- Start with the question-routing table, then read the named function, class, or small line range rather than an entire module.
- Use [types.py](src/five_bar/types.py#L93-L166), [leg_types.py](src/five_bar/leg_types.py#L128-L225), and the relevant result class to establish contracts before tracing algorithms.
- Follow the frame and unit conventions below before comparing arrays from core evaluation, packaging, gait, exports, or plots.
- The top-level package is only a partial facade. Check the actual submodule before assuming an import is public.
- Line anchors are navigation aids and should be refreshed after source edits.

## Overview

Five Bar is a Python 3.11 desktop application for five-bar linkage path evaluation, optimization, packaging, extended toe and asymmetric-link analysis, and robotic-leg engineering checks.

The core numerical stack is Qt-free. PySide6 enters through `app.py`, `leg_lab.py`, and `motor_catalog_tab.py`; Matplotlib figures are constructed in `diagnostics.py`.

```text
five-bar / python -m five_bar
              |
              v
       app.MainWindow
       |     |       |
       |     |       +------------------------------+
       |     |                                      |
       |     +--> OptimizeWorker [QThread]           v
       |     |      plain / packaged / extended   leg_lab.LegLabWidget
       |     |                                      |
       |     |                                      +--> gait
       |     |                                      +--> actuators [synchronous]
       |     |                                      +--> clearance [synchronous]
       |     |                                      +--> ComparisonWorker [QThread]
       |     |                                                           |
       v     v                                                           v
 analyze / export / animation                              comparator
       |                                                           |
       +--> core / packaged / extended evaluation <----------------+
       |                                                           |
       +--> io and diagnostics                          gait + actuators + clearance

Core stack: types -> kinematics -> evaluator -> optimizer
Packaging: box coordinates <-> chassis coordinates around core evaluation
Extended: separate toe/asymmetric evaluator, dual paths, tolerance, optimizer
```

Only optimization, Leg Lab comparison, and Motor Catalog evaluation use background workers. Ordinary analysis, live updates, the ordinary Compare action, tolerance checks, gait generation, actuator checks, clearance checks, import, export, and animation are synchronous.

### Commands and entry point

[pyproject.toml](pyproject.toml#L23-L27) registers `five-bar = "five_bar.__main__:main"`. Both entry forms reach [`app.main()`](src/five_bar/app.py#L5665-L5738):

```text
five-bar
python -m five_bar
five-bar --path path.csv
five-bar --path path.csv --closed
five-bar --version
```

- `--path CSV` loads a two-column path at startup; `--closed` marks it closed and is ignored without `--path`.
- `--version` still imports the application and Qt before handling the flag.
- There is no CLI route for headless optimization, export, or Leg Lab checks.

## Key concepts and shared conventions

### Geometry, units, and modes

- Core [`MechanismParams`](src/five_bar/types.py#L93-L133) is symmetric `[d,a,b]`. Motor A is `(0,0)`, B is `(d,0)`, and the size objective is `2a+2b`, excluding base distance `d`.
- [`ExtendedLinkParams`](src/five_bar/extended.py#L105-L280) is `[d,a_l,b_l,a_r,b_r]` with separate toe length and degree-valued toe angle. Its total length also excludes `d`.
- Lengths and positions are mm. Core calculations use radians, normally wrapped to `(-pi,pi]`; GUI controls and exports use degrees. `EvalConfig.max_step_deg` and `toe_angle_deg` are explicitly degree-valued fields.
- Modes are `O=(-1,+1)`, `X=(+1,-1)`, `LL=(-1,-1)`, and `RR=(+1,+1)` for proximal left/right branches. Distal `sigma_fk` is reconstructed per sample, not fixed by the requested proximal mode.
- Penalties combine mm, radians, dimensionless margins, and counts. A weighted penalty is a ranking scalar, not a physical length.

### Chassis and packaging frames

- Core chassis coordinates place A at the origin and +X along A to B.
- Packaging box coordinates describe the physical box, motors, safe envelope, and mounted paths. [`world_to_local()` and `local_to_world()`](src/five_bar/packaging.py#L501-L546) are rigid rotations and translations with no scaling.
- Packaging behavior requires both `PackagingBox` and `MotorMount`. Supplying only one does not activate packaging in extended evaluation.
- [`WalkingCycle`](src/five_bar/leg_types.py#L168-L225) keeps analytical `p_mm`, `v_mm_s`, and `a_mm_s2` in chassis coordinates. A mounted `cycle.task_path` is in box coordinates.
- Exported motion samples remain chassis-frame; packaging motor metadata is box-frame. Clearance witnesses are stored in chassis coordinates and transformed only for mounted drawing.

### Sampled evaluation and result families

- [`TaskPath`](src/five_bar/types.py#L137-L166) contains at least two finite XY points and an open/closed flag.
- [`resample_path()`](src/five_bar/evaluator.py#L53-L175) uses arc length. Open paths retain the exact endpoint; closed paths are endpoint-exclusive and include last-to-first continuity checks.
- Core [`PathEvalReport`](src/five_bar/types.py#L355-L457) stores sampled targets, tracked motion, joint angles, margins, residuals, validity, violations, feasibility, and rejection reasons.
- [`PackagedReport`](src/five_bar/packaging.py#L873-L967) wraps a chassis-frame core report and adds box/mount data, box-frame tracked geometry, and envelope results.
- [`ExtendedReport`](src/five_bar/extended.py#L624-L746) supports asymmetric links and toe geometry. [`ExtendedDualReport`](src/five_bar/extended.py#L748-L805) aggregates paths and requires every path to pass.
- Optimization returns distinct [`OptimizationResult`](src/five_bar/types.py#L460-L516), [`PackagedOptimizationResult`](src/five_bar/packaging.py#L1224-L1288), or [`ExtendedOptimizationResult`](src/five_bar/extended.py#L846-L900) types. They are not interchangeable exporter inputs.
- Leg Lab uses `pass`, `not_verified`, and `fail` verdicts. Incomplete actuator specifications can prevent verification even when no known limit fails.

### Public package facade

[`five_bar.__init__`](src/five_bar/__init__.py#L60-L115) exports selected core contracts, gait, actuator, clearance, and comparison APIs. It does not export the whole API.

Import these families directly from their submodules:

- `five_bar.kinematics`, `five_bar.evaluator`, and `five_bar.optimizer`
- `five_bar.extended` for extended evaluation, tolerance, and optimization
- `five_bar.packaging` for boxes, mounts, transforms, and packaged pipelines
- `five_bar.io` and `five_bar.diagnostics`
- `five_bar.app` and `five_bar.leg_lab` for Qt widgets and application helpers

Importing top-level `five_bar` does not import Qt; the desktop app is imported lazily.

## How it works

### Startup and engine selection

1. [`__main__.main()`](src/five_bar/__main__.py#L15-L34) imports `five_bar.app.main`, which creates or reuses `QApplication` and shows [`MainWindow`](src/five_bar/app.py#L1110-L1187).
2. Startup constructs panels, workspaces, figures, and animation state but does not evaluate a design.
3. [`analyze()`](src/five_bar/app.py#L2386-L2474) selects extended, packaged, then plain evaluation.
4. Extended mode is activated by asymmetric links, positive toe length, ground guard, or path B. Otherwise packaging uses the active box/mount path; plain analysis calls `evaluate_design()`.
5. [`OptimizeWorker.run()`](src/five_bar/app.py#L898-L969) uses the same extended, packaged, plain precedence. GUI optimization seeds are `0..N-1`. Extended GUI runs emit one progress message before each of the three sequential goal searches.

### Plain evaluation and optimization

1. [`evaluate_design()`](src/five_bar/evaluator.py#L309-L664) resamples the path and solves requested-mode IK with [`chain_knees()`](src/five_bar/kinematics.py#L233-L304).
2. Batch FK reconstructs the tracked point. Valid samples receive transmission margins, determinants, FK and loop residuals, joint-limit checks, and continuity checks.
3. Feasible designs have zero violation terms and objective `2a+2b`; infeasible designs use a weighted penalty.
4. [`optimize_design()`](src/five_bar/optimizer.py#L124-L273) runs one unpolished SciPy differential-evolution search per seed.
5. A tracker selects the best observed candidate rather than trusting SciPy's returned candidate. [`verify_design()`](src/five_bar/evaluator.py#L600-L664) repeats evaluation at finer spacing.
6. `success` requires both a feasible search candidate and feasible dense verification. Runtime and evaluation counts exclude baseline evaluation and final verification.

### Packaged evaluation and optimization

1. [`evaluate_packaged_design()`](src/five_bar/packaging.py#L1065-L1197) transforms box targets into chassis coordinates and calls the core evaluator.
2. Valid knees and feet are transformed back to box coordinates. Motors, tracked geometry, and original target points contribute envelope overshoot.
3. The nested core report remains chassis-frame; packaged tracked arrays are box-frame.
4. [`optimize_packaged_design()`](src/five_bar/packaging.py#L1380-L1647) searches `[a,b]` with B locked, or `[d,a,b]` with sliding B. [`slide_bounds()`](src/five_bar/packaging.py#L1291-L1329) intersects the geometric A-to-B slide range with optional configured `d_bounds`.
5. Candidates are densely scored, retained candidates are rechecked, and ordinary plus dense reports are returned with the final mount.

### Extended evaluation, optimization, and tolerance

1. [`extended_ik()` and `extended_fk()`](src/five_bar/extended.py#L311-L510) model unequal links and an optional toe. Zero toe reduces the tracked tip to the core foot point.
2. [`evaluate_extended_design()`](src/five_bar/extended.py#L1429-L1566) is a separate evaluator, not a wrapper around `evaluate_design()`. It adds envelope and ground policies and supports mounted paths.
3. Dual evaluation combines violations and reasons, then computes one aggregate penalty. GUI plots, animation, and CSV use primary `report_a`.
4. [`optimize_extended_design()`](src/five_bar/extended.py#L1795-L2127) supports `size`, `balanced`, and `robust` objectives. Packaged `allow_slide_b=True` adds `d` to the search, rebuilds B along the original A-to-B ray, and returns the winning placement as `ExtendedOptimizationResult.mount`; the GUI writes its Motor B coordinates back to the spinboxes. The GUI Optimize button requests all three goals sequentially from [`OptimizeWorker.run()`](src/five_bar/app.py#L898-L969), stores the dictionary through [`MainWindow._on_all_goals_finished()`](src/five_bar/app.py#L3860-L3883), and activates the sidebar-selected goal. Direct `build_optimize_worker()` calls default to one goal; plain and packaged GUI optimization remain single-result.
5. [`check_tolerance_robustness()`](src/five_bar/extended.py#L1574-L1719) perturbs only the four moving-link lengths. Symmetric designs produce four coupled corners; asymmetric designs produce sixteen independent corners.
6. Tolerance corners use ordinary density and all configured paths and packaging policies. Post-optimization tolerance results do not change optimization `success`.

### Leg Lab gait, actuator, clearance, and comparison

- Candidates use [`CandidateDesign`](src/five_bar/leg_types.py#L737-L754). Box and mount must occur together, and `params.d` must match mount spacing. [`MainWindow._import_current_candidate()`](src/five_bar/app.py#L2275-L2305) upserts `Optimizer (Auto-Synced)` after optimization and on entry to the Lab. The Animation comparison panel can also upsert `Opt: Minimize Size`, `Opt: Balanced`, and `Opt: Max Robustness` from the stored three-goal results.
- [`generate_walking_cycle()`](src/five_bar/gait.py#L232-L334) creates a uniform-time, endpoint-exclusive closed cycle with analytical position, velocity, acceleration, stance masks, and optional mounted task path. [`LegLabWidget._custom_cycle()`](src/five_bar/leg_lab.py#L1165-L1192) instead resamples Optimizer Path A, computes periodic derivatives, and marks every sample as stance.
- [`evaluate_actuator_requirements()`](src/five_bar/actuators.py#L515-L867) uses exact cycle samples and extended IK, solves differential kinematics, computes quasi-static signed torque `-J^T F`, and checks output-side speed and torque limits. Any invalid sample invalidates the whole report.
- [`check_physical_clearance()`](src/five_bar/clearance.py#L1248-L1611) performs sampled 2.5D body-pair and hinge checks. Z spans activate or skip pairs; Z separation is not added to XY distance.
- [`compare_candidate_designs()`](src/five_bar/comparator.py#L60-L160) creates one fresh cycle per design/scenario cell, shares it between actuator and clearance checks, evaluates extended packaging, assigns fail/not-verified/pass tiers, ranks only all-pass candidates, and reports aggregate trade-offs.
- Extended comparison evaluation arc-length-resamples the cycle path, so its arrays can have different lengths from the uniform-time actuator and clearance arrays.
- [`DesignDialog`](src/five_bar/leg_lab.py#L276-L351) edits candidate dimensions. [`LegLabWidget`](src/five_bar/leg_lab.py#L374-L443) runs gait, actuator, and clearance synchronously. Only [`ComparisonWorker`](src/five_bar/leg_lab.py#L353-L371) uses a `QThread`, and construction starts neither a worker nor a comparison.
- [`LegLabWidget.send_gait_to_optimizer()`](src/five_bar/leg_lab.py#L1194-L1207) emits a chassis-frame Path A handoff. [`MainWindow._on_lab_gait_to_optimizer()`](src/five_bar/app.py#L2312-L2338) applies the box transform when packaging is active, and [`MainWindow._provide_optimizer_path_to_lab()`](src/five_bar/app.py#L2341-L2351) performs the inverse transform for custom-path evaluation.
- The Leg Lab gait view locks a global 10%-margin bounding box for the whole cycle. Torque markers follow the animation sample, and the clearance card's `Sync with animation` toggle is off by default; when enabled, only its full-hardware subplot follows the live pose while the close-up remains at the worst-case witness.

### Motor Catalog and housing-radius transfer

- [`catalog.py`](src/five_bar/catalog.py) is Qt-free. It owns the exact 29-column CSV contract, independent actuator-rating conversion, catalog evaluation, and the five recommendation priorities. Blank numeric fields remain `None`; incomplete specifications can be provisional but never pass.
- [`MotorCatalogTab`](src/five_bar/motor_catalog_tab.py) edits all 29 fields losslessly, evaluates a snapshot through `CatalogEvalWorker` on a `QThread`, and emits `send_motor_to_lab` without importing `app.py`.
- [`catalog_motor_radius_mm()`](src/five_bar/catalog.py) resolves catalog width/height into a conservative half-max circular radius, including rectangular and single-dimension housings. Missing or invalid dimensions fall back to 20 mm with an explicit source note.
- [`LegLabWidget.apply_catalog_motor()`](src/five_bar/leg_lab.py) transfers actuator limits and housing radius together, then refreshes gait, actuator, and clearance cards. The sidebar's `Motor radius [mm]` feeds `PhysicalLegGeometry.single_plane()` through `current_geometry()`, so active clearance, comparison scenarios, both Card 2 motor circles, and the global axis bounds share one value. Manual edits are marked `custom`; Reset restores the 20 mm default.

### Export

- [`_export_result()`](src/five_bar/app.py#L2715-L2745) exports an optimization result or wraps the current analysis as a synthetic one-evaluation, zero-runtime `OptimizationResult`.
- [`export_json()`](src/five_bar/io.py#L687-L734) writes schema `five-bar/optimization-result/1`, converts non-finite values recursively to `null`, and uses `allow_nan=False`.
- [`export_csv()`](src/five_bar/io.py#L758-L814) writes progress, degree-valued q angles, foot position, margins, and optional toe position. CSV can contain `nan` or infinities.
- The GUI writes `<path.name>-design.json` and `<path.name>-motion.csv` directly into its export directory, initially `Path.cwd()`, without a save dialog.
- [`read_motion_csv()`](src/five_bar/io.py#L817-L855) returns float lists by header; it does not reconstruct a report or validate a fixed schema.

### Animation

- [`build_animation_frames()`](src/five_bar/app.py#L367-L422) and [`build_extended_animation_frames()`](src/five_bar/app.py#L677-L727) convert valid report samples into tracked-branch poses.
- Playback maps cumulative tracked-foot arc length to fractional frame position and uses [`interpolate_frames_at_distance()`](src/five_bar/app.py#L550-L596) with wrapped angular interpolation. Checked comparison goals reuse the primary path's sample fraction, so they trace the same target point in sync.
- The default physical speed is 80 mm/s. A 40 ms timer advances by wall-clock distance, with timestep capped at 0.25 s.
- [`_AnimationView.update()`](src/five_bar/app.py#L4730-L4752) can transform chassis poses into box coordinates. [`set_goal_overlays()`](src/five_bar/app.py#L4571-L4597) selects persistent one/two/three-goal artists; a single goal uses classic blue/orange, while multiple goals use their assigned colours at alpha 0.80. Every update hides and clears all unchecked groups, and every checkbox toggle rebuilds the legend immediately; unchecking the last goal is blocked. There is no GIF or MP4 exporter.
- The `motor_pair` canvas mode previews Motor A on the first click and commits both clamped motors on a valid second click through [`MainWindow._on_motor_pair_placed()`](src/five_bar/app.py#L3469-L3501). It enforces 10 mm spacing, disables sliding B, and cancels cleanly on Escape or a mode switch.

## Where things live

| File | Read these symbols for production behavior |
|---|---|
| [pyproject.toml](pyproject.toml#L5-L27) | Package metadata, Python and runtime dependencies, `five-bar` entry point |
| [__init__.py](src/five_bar/__init__.py#L60-L115) | Partial root export facade |
| [__main__.py](src/five_bar/__main__.py#L15-L34) | Lazy desktop entry, console and `python -m` support |
| [types.py](src/five_bar/types.py#L36-L71) | Modes, violation weights, core contracts; [`PathEvalReport`](src/five_bar/types.py#L355-L457) |
| [kinematics.py](src/five_bar/kinematics.py#L233-L304) | Chain IK, FK roots, scalar IK/FK, Jacobians and margins |
| [evaluator.py](src/five_bar/evaluator.py#L309-L664) | Arc-length sampling, core scoring, evaluation and dense verification |
| [optimizer.py](src/five_bar/optimizer.py#L124-L273) | Multi-seed core differential evolution and candidate tracking |
| [extended.py](src/five_bar/extended.py#L1429-L1566) | Toe/asymmetric evaluation, dual reports, tolerance and extended optimization |
| [packaging.py](src/five_bar/packaging.py#L109-L168) | Box and mount contracts, frame transforms, path editing, packaged pipelines |
| [io.py](src/five_bar/io.py#L132-L201) | CSV input, built-in paths, JSON/motion serialization |
| [diagnostics.py](src/five_bar/diagnostics.py#L890-L1038) | Agg figures, mechanism/margin/penalty plots, packaging overlays and witnesses |
| [app.py](src/five_bar/app.py#L2386-L2474) | MainWindow state and routing, optimizer worker, export, animation and plotting |
| [leg_types.py](src/five_bar/leg_types.py#L128-L164) | Gait, actuator, clearance, candidate and comparison contracts |
| [gait.py](src/five_bar/gait.py#L232-L334) | Analytical walking-cycle generation |
| [actuators.py](src/five_bar/actuators.py#L515-L867) | Exact-sample differential kinematics and actuator requirements |
| [clearance.py](src/five_bar/clearance.py#L1248-L1611) | Physical body-pair, axial-skip and hinge-angle checks |
| [comparator.py](src/five_bar/comparator.py#L348-L411) | Cell verdicts, tiers, ranking and trade-offs |
| [catalog.py](src/five_bar/catalog.py) | Qt-free motor CSV schema, actuator conversion, housing-radius helper, evaluation and recommendations |
| [motor_catalog_tab.py](src/five_bar/motor_catalog_tab.py) | Editable catalog workspace, recommendation cards, evaluation worker and Leg Lab signal |
| [leg_lab.py](src/five_bar/leg_lab.py#L374-L443) | Lab splitter, candidate dialog, path bridge, synchronous checks, animation and comparison worker |

## Question routing

| Question | Start here |
|---|---|
| How do I launch or supply a CSV? | [`app.main()`](src/five_bar/app.py#L5665-L5738), [`load_path()`](src/five_bar/io.py#L132-L201) |
| Why did analysis choose extended mode? | [`uses_extended_engine()`](src/five_bar/app.py#L2223-L2241) |
| How is a core path scored? | [`evaluate_design()`](src/five_bar/evaluator.py#L309-L664) |
| How are IK/FK branches and margins computed? | [`inverse_kinematics()`](src/five_bar/kinematics.py#L553-L655), [margin calculations](src/five_bar/kinematics.py#L658-L802) |
| Why did optimization succeed or fail verification? | [`optimize_design()`](src/five_bar/optimizer.py#L124-L273) |
| How do box and chassis coordinates relate? | [`world_to_local()`](src/five_bar/packaging.py#L501-L546) |
| Why is a packaged design outside the envelope? | [`evaluate_packaged_design()`](src/five_bar/packaging.py#L1065-L1197) |
| Where are toe, dual-path, or ground checks implemented? | [`_evaluate_one()`](src/five_bar/extended.py#L971-L1407) |
| What does fabrication tolerance actually vary? | [`check_tolerance_robustness()`](src/five_bar/extended.py#L1574-L1719) |
| What is in JSON or motion CSV? | [`result_to_dict()`](src/five_bar/io.py#L523-L684), [`export_csv()`](src/five_bar/io.py#L758-L814) |
| Which function owns a plot? | [`diagnostics.__all__`](src/five_bar/diagnostics.py#L28-L55) |
| How is walking motion generated? | [`generate_walking_cycle()`](src/five_bar/gait.py#L232-L334) |
| Why is an actuator design unverified? | [`ActuatorSpec`](src/five_bar/leg_types.py#L262-L310), [`evaluate_actuator_requirements()`](src/five_bar/actuators.py#L515-L867) |
| Why did clearance pass, skip, or fail? | [`ClearanceReport`](src/five_bar/leg_types.py#L690-L734), [`check_physical_clearance()`](src/five_bar/clearance.py#L1248-L1611) |
| How does a catalog housing resize collision math and motor circles? | [`catalog_motor_radius_mm()`](src/five_bar/catalog.py), [`PhysicalLegGeometry.single_plane()`](src/five_bar/leg_types.py), [`LegLabWidget.current_geometry()`](src/five_bar/leg_lab.py) |
| How are candidates tiered and ranked? | [`compare_candidate_designs()`](src/five_bar/comparator.py#L60-L160), [ranking](src/five_bar/comparator.py#L537-L594) |
| Which GUI action runs on a worker? | [`OptimizeWorker`](src/five_bar/app.py#L843-L969), [`ComparisonWorker`](src/five_bar/leg_lab.py#L353-L371), [`CatalogEvalWorker`](src/five_bar/motor_catalog_tab.py) |
| How do Optimizer and Lab exchange paths? | [`LegLabWidget.send_gait_to_optimizer()`](src/five_bar/leg_lab.py#L1194-L1207), [`MainWindow._provide_optimizer_path_to_lab()`](src/five_bar/app.py#L2341-L2351) |

## Gotchas

### Core invariants

- Keep `params.d`, mount spacing, and transformed motor B consistent. Direct packaged and extended evaluators do not enforce every consistency condition that `CandidateDesign` and optimizers enforce.
- Frozen dataclasses do not deeply freeze NumPy arrays or weight dictionaries. Array-bearing result types use identity equality; treat arrays as read-only.
- Arc-length evaluator samples, uniform-time gait samples, and animation-distance samples are different discretizations. Do not assume matching indices or lengths.
- Sampled clearance and residual checks are not continuous-time or continuous-path proofs.
- An actuator `pass` requires adequate known specifications; `not_verified` is distinct from `fail`.
- Clearance `passed=True` can mean all pairs were axially skipped and hinges passed, with infinite minimum clearance and a `no_active_pairs` finding.

### Current implementation quirks

- Static control flow in both path evaluators can leave FK-degenerate samples invalid without recording the degeneracy term. Feasibility does not separately require `n_valid == N`, so inspect validity alongside `feasible`.
- Scalar FK and IK APIs do not select a branch by default. Callers must supply a branch or mode and check `selected_index` and selected outputs, not only reachability.
- Extended optimization candidate constructors omit toe fields, producing zero-toe candidates even when the baseline has a toe.
- GUI optimization controls remain editable, and completion does not verify that the snapshot still matches current controls. Result panels show the ordinary report rather than `verified_report`.
- Export prefers the stored optimization `_result`, which is not invalidated by later edits, and fixed filenames overwrite previous exports. Direct exporters do not accept packaged or extended aggregate result objects without the GUI adapter.
- Ordinary Compare is synchronous and core-only. It does not reproduce extended or packaged comparison semantics.
- Leg Lab invalidates its active cycle when the candidate or scenario changes. Custom-path inspection supports the three active-design cards; the headless comparator still accepts gait scenarios rather than prebuilt custom cycles.
- Optimizer and comparison `QThread.quit()` calls are not cooperative computational cancellation. Waiting or detaching does not prove the synchronous numerical work stopped.
- Animation play/pause rewinds rather than resumes, and open paths currently wrap because the stored `closed` flag is not used by `AnimationClock.advance()`.
- The listed implementation quirks are source-derived observations, not claims of runtime-tested failures.

## Scope and maintenance

This map covers only production Python modules under `src/five_bar` and `pyproject.toml`.

Excluded by request: tests, test-only tasks and scripts, prompts, Word/Markdown/HTML inputs, and other non-software artifacts. No excluded material is needed to follow the routes above.

Refresh this map when:

- a production module or public root export is added, removed, or renamed;
- CLI options, engine-selection rules, or worker boundaries change;
- coordinate frames, units, branch conventions, or sampled-result contracts change;
- export schemas, Leg Lab verdict rules, or optimization selection semantics change;
- source edits invalidate linked line anchors.

Keep updates compact and symbol-oriented. Add a route to the exact function or contract rather than copying implementation prose into this file.

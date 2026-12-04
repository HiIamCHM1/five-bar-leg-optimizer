# Five-Bar Leg Studio V2 source code guide

_Team handbook for the `v2-only` branch: architecture, data contracts, public APIs, internal callables, workflows, and verification._

---

## 📋 Scope and conventions

This guide covers the standalone V2 package in [`leg_studio_v2/`](leg_studio_v2/). V1 source is not required at runtime. The package version is `2.0.0`, exposed by `leg_studio_v2.__version__`.

Use this document to understand how the application fits together and how to call its supported APIs. Use the companion [complete API reference](API_REFERENCE.md) for an AST-generated inventory of **every public and private function and method**, including exact parameters, defaults, return annotations, docstring summaries, and internal name-based callers.

### Runtime layers

| Layer | Modules | Dependencies | Responsibility |
| --- | --- | --- | --- |
| Core | `core/` | NumPy, SciPy for optimization | Geometry, paths, evaluation, optimization, persistence |
| Engineering | `engineering/` | NumPy and core | Structural analysis, BOM, motor profiles, meshes, exports |
| UI | `ui/` | PySide6, Matplotlib, pyqtgraph, PyOpenGL | Editing, visualization, playback, telemetry, native window |
| Utilities | `scripts/` | Relevant application layer | Checks, catalog maintenance, visual/native verification |

### Shared conventions

- Lengths and coordinates are millimetres unless a name explicitly says otherwise.
- Angles are radians in computational arrays; fields ending in `_deg` or `_rpm` use the stated unit.
- A foot path is closed, stored as an `(N,2)` array without a required duplicate closing row.
- Motor A is the left input, motor B the right input. Link `a` is proximal; link `b` is distal.
- Core and engineering modules are Qt-free. Importing `leg_studio_v2.core` loads the optimizer and therefore requires SciPy.
- Frozen dataclasses are shallowly frozen. Unless a class explicitly marks an array read-only, NumPy arrays and dictionaries inside reports remain mutable.
- Most computational functions return new objects and do not mutate inputs. UI/theme functions intentionally mutate widgets, figures, settings, or application state.
- Several UI and report-conversion interfaces are intentionally duck typed and unannotated. Expected concrete types below are derived from attribute access and actual callers.

### Launch and supported entry point

```bash
python -m pip install -r leg_studio_v2/requirements.txt
python -m leg_studio_v2
```

`leg_studio_v2.__main__.main() -> int` enables application INFO logging, configures application metadata and the OpenGL surface format **before** creating `QApplication`, applies the saved Fusion theme, constructs and shows `LegStudioWindow`, and enters the Qt event loop.

---

## 🏗️ Architecture and workflows

### Main data flow

```mermaid
flowchart LR
    accTitle: V2 Application Data Flow
    accDescr: Paths and mechanism inputs flow through evaluation and optimization into engineering reports, user interfaces, and file exports.

    inputs([👤 Paths and inputs]) --> evaluate[⚙️ Evaluate design]
    evaluate --> optimize[🔧 Optimize three goals]
    optimize --> reports[📊 Verified reports]
    reports --> engineering[⚙️ Structural and motor analysis]
    reports --> canvas[🖥️ Canvas and diagnostics]
    engineering --> simulator[🖥️ Assembly and telemetry]
    engineering --> exports[📦 CSV JSON and STL]
    inputs --> persistence[💾 Project JSON]
    reports --> persistence
```

### Optimization workflow

1. Create a `TaskPath` from a preset, CSV, Chaikin smoothing, or the canvas.
2. `snap_path_to_ground()` translates only that path so its minimum `y` is zero.
3. `MotorMount` and `BoundingBox` define fixed motor and packaging datums.
4. `ProjectState.mechanism()` creates `MechanismParams(d,a,b,motor_a,motor_b)`.
5. `evaluate_design()` performs coarse sampled evaluation; `verify_design()` performs dense verification.
6. `optimize_design()` searches unlocked `a` and `b`; `optimize_three_goals()` runs the three independent goals.
7. The optimizer re-evaluates its selected candidate at exact packaging walls and then verifies it densely.
8. `analyze_structure()` and `generate_multi_speed()` consume the verified design and paths.
9. UI panels display the reports; export functions write strict JSON, CSV, and STL artifacts.

### Canvas editing workflow

`LegCanvas` owns Matplotlib artists and transient editing state but does not directly edit the project. It emits signals for finished paths, path movement, motor placement/dragging, and pose changes. `LegStudioWindow` applies those changes, invalidates stale optimization results, and calls `refresh_design()`.

### OpenGL playback workflow

`AssemblySimulatorPanel` selects a pose from the active motor profile or path report. Ordinary frames call `AssemblyView.update_pose()`, which applies rigid XY transforms to the reference geometry and uploads changed vertex arrays without rebuilding items or touching the camera. A genuinely new design/path rebuilds the persistent scene. Opaque meshes render first with depth writes on; translucent objects follow back-to-front with depth writes off.

---

## 🧩 Core API

### `core/types.py`

#### Constants

- `MODE_OUTWARD = (-1, 1)` and `GOALS = ("minimize_size", "balanced", "maximize_robustness")`.
- `VIOLATION_KEYS` lists `bounds`, `box_wall`, `continuity`, `degenerate`, `knee_above_foot`, `limits`, `margin`, `mode`, `reach`, and `residual`.
- `DEFAULT_VIOLATION_WEIGHTS` defaults to `1000`, except `continuity=500`, `limits=100`, and `mode=10`.

#### Data contracts

`MechanismParams(d, a, b, motor_a=(0,0), motor_b=None)` stores positive base distance/link lengths and finite motor XY coordinates. `motor_b=None` becomes `(d,0)`. Motor spacing must match `d` within `1e-7 mm`.

| Member | Output | Purpose/use |
| --- | --- | --- |
| `base_left`, `base_right` | New `(2,)` arrays | Fixed motor pivots for IK, evaluation, and assembly |
| `total_length` | `2*(a+b)` | Size objective and aggregate report |
| `as_array()` | `[d,a,b]` | Optimizer/vector interchange |
| `with_links(a,b)` | New `MechanismParams` | Preserve mount while changing link lengths |

`TaskPath(points, name="Path", closed=True)` validates a finite closed `(N,2)` polyline with at least three distinct rows. It removes a repeated closing row, copies the input, and marks stored points read-only. `n_points` returns `N`. Construction does not ground-snap the path.

`EvalConfig(...)` controls outward branch mode, `a`/`b` bounds, sample spacing, singularity minima, FK/loop residual tolerances, optional joint limits, continuity step, dense factor, fabrication tolerance, packaging box, and violation weights. Important defaults are `a_bounds=(60,180)`, `b_bounds=(50,180)`, `sample_spacing_mm=4`, `mu1_min=mu2_min=0.05`, `max_step_deg=60`, and `verify_density_factor=5`. `max_step_rad` and `l_max` expose derived values. Only outward mode is accepted.

Report classes are the sampled outputs consumed throughout the application:

| Class | Contents and use |
| --- | --- |
| `PathEvalReport` | Feasibility/objective/penalty, rejection reasons, weighted violations, validity, wrapped/unwrapped motor angles, FK and target feet, knees, margins, continuity and packaging diagnostics |
| `MultiPathReport` | One mechanism plus a tuple of per-path reports; all paths must pass for aggregate feasibility |
| `FabricationCornerResult` | One coupled `(a±δ,b±δ)` corner, feasibility, worst margin, and rejection reasons |
| `FabricationToleranceReport` | Four corners plus `corners_passed`, `pass_rate_pct`, `verdict`, and `worst_corner_margin` |
| `OptimizationResult` | Goal, coarse/dense success flags, params, both reports, evaluation count, runtime, locks, and optional tolerance report |

`PathEvalReport.valid`, `mu1`, and `mu2` have shape `(N,)`; angle/foot/knee arrays have shape `(N,2)`. `has_violations`, `strictly_feasible`, `n_samples`, `n_valid`, `obs_mu1_min`, and `obs_mu2_min` provide common verdicts. `MultiPathReport` adds aggregate observations, `worst_margin`, and packaging summaries. `OptimizationResult.x` returns `[d,a,b]`.

### `core/kinematics.py`

| Function | Parameters and output | Purpose/use |
| --- | --- | --- |
| `wrap_to_pi(angles)` | Array → new wrapped array | Normalize angles to `(-π,π]` |
| `angle_diff(first,second)` | Two arrays → shortest signed difference | Continuity and periodic motor interpolation |
| `chain_knees(targets,base,a,b,sigma)` | `(N,2)` targets, base, lengths, `sigma=±1` → knees, status, distances | Two-link IK; status 0/1/2/3 means ordinary/unreachable/tangent/degenerate |
| `forward_roots(q,params)` | `(N,2)` motor angles → roots `(N,2,2)`, signs `(N,2)`, degeneracy `(N,)` | Distal-circle FK intersections and branch selection |
| `determinants_batch(q,params,feet)` | Arrays → `mu1,mu2,det_a,det_b` | Singularity diagnostics |
| `margins_batch(q,params,feet)` | Arrays → `mu1,mu2` | Evaluator margin checks |
| `differential_matrices(q,params,feet)` | Arrays → `(A,B)`, each `(N,2,2)` | Satisfies `A*foot_velocity=B*joint_velocity`; used for torque/force |
| `knee_points(q,params)` | Motor angles → left/right proximal endpoints | Assembly pose conversion |

`TOL=1e-9` supports geometric classification. The private `_circle_class()` centralizes tangent/coincident behavior.

### `core/packaging.py`

`MotorMount(motor_a=(80,180),motor_b=(200,180))` validates two finite motor coordinates; `distance` is their Euclidean spacing.

`BoundingBox(width_mm=240,height_mm=240,wall_margin_mm=10,x_center_mm=120,y_min_mm=0)` creates the fixed-origin box. The constructor intentionally overrides supplied center/y-min values to `width/2` and zero. Properties expose `x_min`, `x_max`, `y_min`, `y_max`, zero `bottom_margin_mm`, and left/right/top-inset `clearance_bounds`.

`measure_packaging(points,box,*,safety_epsilon_mm=0) -> PackagingMetrics` counts individual joint samples outside the three-wall clearance region and reports maximum/total overshoot and minimum clearance. Nonfinite points are ignored; no finite points yields zero counts and NaN clearance.

| Function/class | Output and use |
| --- | --- |
| `snap_path_to_ground(path)` | Same-name `TaskPath` translated vertically to minimum `y=0`; X is unchanged |
| `ground_y(paths)` | Minimum Y across a nonempty iterable; legacy compatibility helper |
| `snap_box_to_ground(box,paths,mount)` | `GroundSnapResult` with grounded box, the same mount object, and nonblocking motor-placement warnings |
| `BoxWarning` | Structured `code`, `motor`, and `message` |
| `GroundSnapResult.has_warnings` | Whether the UI should show placement warnings |

### `core/paths.py`

| Function | Parameters and output | Purpose/use |
| --- | --- | --- |
| `chaikin_smooth(points,iterations=2)` | Finite closed polygon → new `(N*2**iterations,2)` array | Corner cutting; 0–10 iterations, at least three points |
| `flat_walk()` | Ground-snapped `TaskPath` | 25-point stance plus 45-point cubic Bézier swing |
| `stair_up()` | Ground-snapped `TaskPath` | Seven-vertex stepped polygon with two smoothing iterations |
| `get_preset(name)` | Normalized preset name → `TaskPath` | Supports `flat_walk` and `stair_up`; otherwise raises |
| `export_path_csv(path,destination)` | Writes and returns `Path` | UTF-8 `x_mm,y_mm`; creates parents; no duplicate closing row |
| `import_path_csv(source,name=None)` | Reads CSV → grounded `TaskPath` | Optional BOM/header, exactly two finite values per row; default name is source stem |

### `core/evaluator.py`

`resample_path(path,spacing_mm) -> np.ndarray` arc-length resamples a closed path without repeating sample zero and removes consecutive near-duplicates.

`evaluate_at_spacing(params,path,config,spacing_mm,*,wall_safety_epsilon_mm=0) -> PathEvalReport` is the central evaluator. It resamples, solves both IK chains, checks reach/mode/degeneracy/bounds, reconstructs FK roots, checks residuals/margins/joint limits/packaging/knee-above-foot/continuity, and continuously unwraps valid motor angles.

| Wrapper | Behavior |
| --- | --- |
| `evaluate_design(params,path,config)` | Evaluate at `config.sample_spacing_mm` |
| `verify_design(params,path,config,density_factor=None)` | Evaluate at spacing divided by dense factor; factor defaults to config and must be at least 1 |
| `evaluate_paths(params,paths,config,goal="balanced",*,dense=False,wall_safety_epsilon_mm=0)` | Aggregate one mechanism over a nonempty path sequence into `MultiPathReport` |
| `verify_paths(...)` | Equivalent to dense `evaluate_paths` |

For feasible candidates, `minimize_size` uses total length, `balanced` trades length against singularity/knee clearance, and `maximize_robustness` weights margins more strongly. Infeasible candidates receive a large weighted penalty. See source formulas before changing optimizer behavior.

`check_fabrication_tolerance(params,paths,config,*,delta_mm=None,dense=False)` evaluates four coupled corners `(+δ,+δ),(+δ,-δ),(-δ,+δ),(-δ,-δ)`. Default delta is `config.fabrication_tolerance_mm`; a corner construction/evaluation `ValueError` becomes an infeasible corner.

### `core/optimizer.py`

`optimize_design(paths,config,initial,*,lock_a=False,lock_b=False,goal="balanced",seeds=(0,),max_iterations=100,population_size=15,tolerance=1e-6,check_tolerance=True,tolerance_delta_mm=None) -> OptimizationResult`

- Uses `scipy.optimize.differential_evolution` only for unlocked dimensions.
- Both locks bypass the search and evaluate the initial design once.
- Candidate tracking prefers any feasible candidate over an infeasible candidate, regardless of objective magnitude.
- Final exact-wall and dense evaluations are not included in `n_evaluations`.
- Optionally appends fabrication tolerance results.

`optimize_three_goals(paths,config,initial,*,progress_callback=None,**kwargs)` runs independent searches in `GOALS` order and returns `{goal: OptimizationResult}`. Progress receives start/elapsed messages. The core accepts any nonempty number of paths; the 1–3 path limit is UI policy.

`GOAL_LABELS` maps internal goal IDs to display labels. `WALL_SAFETY_EPSILON_MM=1e-3` applies only during optimization scoring, not final displayed walls.

### `core/io_project.py`

Input contracts:

- `MotorSelection`: catalog/custom identity, kV, diameter/size, peak/continuous torque, maximum speed, and custom flag.
- `LoadSpec`: single/range loads, landing multiplier, target safety factor; `design_load_n` selects single value or range maximum.
- `ManufacturingSpec`: material, auto/manual thickness, width, and bore; manual thickness must be positive and bore smaller than width.
- `ProjectState`: paths, box, mount, link lengths/locks, motor, load, manufacturing, eval config, and serialized optimization summaries. `mechanism()` returns `MechanismParams`.

| Function | Output and side effects |
| --- | --- |
| `result_to_dict(result)` | Compact JSON-compatible optimization summary, not full sampled reports |
| `project_to_dict(project)` | Schema payload; recursively rejects NaN/Infinity |
| `project_from_dict(payload)` | Validated `ProjectState`; requires exact schema |
| `save_project(project,destination)` | Creates parents and writes indented strict JSON with trailing newline |
| `load_project(source)` | Reads strict JSON, rejects nonstandard NaN/Infinity, returns `ProjectState` |

`SCHEMA = "five-bar-leg-studio/project/2.0"`. The serialized eval config does not preserve every custom residual/mode/weight field; review `project_to_dict` before relying on nondefault values round-tripping.

---

## ⚙️ Engineering API

### `engineering/libraries.py`

All loaders accept an optional path override; otherwise they read [`data/`](leg_studio_v2/data/).

| Function | Output | Purpose/use |
| --- | --- | --- |
| `load_material_library(path=None)` | Dictionary | Strength, modulus, density, and default material |
| `load_hardware_library(path=None)` | Dictionary | Bearings, screws, nuts, spacers, and plates for BOM |
| `load_motor_catalog(path=None)` | `list[MotorSelection]` | Parse catalog CSV; blank/`N/A` optional numbers become `None` |
| `custom_motor(name,kv,size_mm,*,diameter_mm=None,peak_torque_nm=None,continuous_torque_nm=None,max_speed_rpm=None)` | `MotorSelection` | ID `user_defined`, `custom=True` |

### `engineering/structural.py`

`quasi_static_path(params,report,foot_load_n) -> QuasiStaticPath` solves the Jacobian for vertical downward foot force and returns motor torque, axial link force, motor angles, and foot coordinates. Every sample must be kinematically valid.

`analyze_structure(params,paths,config,material_name,material,load,manufacturing,hardware=None) -> StructuralReport` dense-verifies paths, evaluates stance and landing loads, and calculates tension/compression yield, pin shear, hole bearing, tear-out, Euler buckling, overall safety factor, load capacity, link mass, and BOM. Auto-sizing searches thickness in `0.5 mm` increments from `0.5` through `200 mm`. It raises if no thickness meets the target.

`recommend_bom(thickness_mm,bore_mm,hardware) -> AssemblyBOM` selects the bearing/plate and derives five joint-specific pins, five nuts, ten bearings, five spacers (including separate right-knee base/extra parts), one foot washer, and two plates from the shared `ZStackModel`. `AssemblyBOM` contains `BOMItem` tuples, the model, and a human-readable three-layer Z-stack string. Pin lengths include exactly the traversed plates, links, spacers, washer, and nut; the catalog screw length is retained only as `catalog_length_mm` metadata.

`StructuralReport` is the UI/export contract. Its dictionaries hold per-link/per-motor values; `assumptions` records engineering limits. These are quasi-static two-force-link calculations, not fatigue, dynamic-impact, bearing-life, or safety certification.

### `engineering/motor_control.py`

`generate_motor_profile(params,path,config,*,period_s=1,sample_rate_hz=100,speed_scale=1,foot_load_n=100,motor=None) -> MotorControlProfile` dense-evaluates the path, periodically interpolates angles/feet onto a fixed-rate cycle, computes centered angular velocity, RPM, direction, and quasi-static torque, then derives peak/RMS requirements. The full-period endpoint is excluded. `speed_scale` is metadata here; timing comes from `period_s`.

`generate_multi_speed(params,path,config,*,speed_scales=(0.5,1,1.5,2),base_period_s=1,custom_periods_s=None,sample_rate_hz=100,foot_load_n=100,motor=None) -> list[MotorControlProfile]` creates standard `period=base_period/scale` cases or explicit custom-period cases.

`export_motor_control(profiles,directory,motor=None)` creates per-speed CSV/JSON files and `multi_speed_summary.json`, returning `{"csv": [...], "json": [...], "summary": Path}`. JSON uses `allow_nan=False`; same-name files are overwritten.

`MotorControlProfile` arrays `q_rad`, `dq_rad_s`, `rpm`, `direction`, `torque_nm`, and `foot_mm` are `(M,2)`. `CSV_COLUMNS` defines exact export order. `MotorRequirement.within_selected_limits` is determined only when selected-motor peak torque and maximum speed are both available.

### `engineering/stl_export.py`

`LinkMesh(triangles,center_length_mm,width_mm,thickness_mm,bore_diameter_mm)` stores `(T,3,3)` triangles and exposes `bounds_mm`.

| Function | Output and use |
| --- | --- |
| `rounded_dogbone_mesh(center_length_mm,width_mm=20,thickness_mm=5,bore_diameter_mm=5,segments_per_half=32)` | Closed capsule solid with real bores and outward patches; requires positive dimensions and at least eight segments |
| `validate_mesh(mesh)` | Triangle count, watertightness, nonmanifold count, positive-volume flag, signed volume |
| `write_stl(mesh,destination,*,binary=True)` | Creates parents and writes binary or ASCII STL; does not itself validate |
| `export_link_stls(a_mm,b_mm,directory,*,width_mm=20,thickness_mm=5,bore_diameter_mm=5,binary=True)` | Validates and writes `link_a.stl`/`link_b.stl`; returns their paths |

### `engineering/assembly.py`

`AssemblyPose` stores five XY arrays: motor A/B, left/right knees, and foot. `AssemblyDimensions` validates width, link thickness, spacer gap, plate thickness, bore, motor dimensions, bearing size, joint clearance, and nut thickness. `ZStackModel` is the single physical source for layer ranges, joint bearing/spacer ranges, and pin lengths: layer 1 contains both proximals, layer 2 the left distal, and layer 3 the right distal after a 0.5 mm foot washer. `AssemblyGeometry` stores that model alongside component triangle arrays and points; `z_dist_left`/`z_dist_right` expose the two distal levels, while the compatibility `z_dist` alias means the highest distal for overlays.

| Function | Output and purpose |
| --- | --- |
| `motor_dimensions_mm(motor)` | `(diameter,length)`; explicit diameter wins, otherwise parse `size_mm`, with `42×60` fallback |
| `dimensions_from_context(manufacturing,structural_report=None,motor=None)` | Derive display/export dimensions from manufacturing, BOM, and motor selection |
| `pose_from_report(params,report,index)` | Finite `AssemblyPose` from a `PathEvalReport`-like object, sanitized on missing samples |
| `pose_from_profile(params,profile,index)` | Finite pose from `MotorControlProfile`, with FK foot fallback |
| `capsule_xy_clearance_mm(first_start,first_end,second_start,second_end,first_width_mm,second_width_mm=None)` | Signed outer-capsule XY clearance for same-layer solid-collision checks; negative means overlap |
| `build_assembly_geometry(params,pose=None,dimensions=None,segments_per_half=16)` | Separate plates, motors, four links, and joint-specific pins/bearings/spacers entirely from `dimensions.z_stack()` |
| `export_assembly_preview(geometry,directory,*,binary=True)` | Validate finite nonempty geometry and write `assembly_preview.stl` with the same three-layer coordinates |

The engineering geometry is also used by STL export. The OpenGL module performs finer display-only cylinder tessellation and never mutates these source arrays.

---

## 🖥️ UI API

### `ui/app.py`

`ElidingToolBox` extends `QToolBox` with `addItem(page,title)`, `fullItemText(index)`, `refresh_headers()`, and resize/show handlers. It preserves full titles in tooltips while deriving header height/elision from font metrics.

`OptimizeWorker(paths,config,initial,**kwargs)` is a `QObject` moved to a `QThread`. Its slot `run()` calls `optimize_three_goals` and emits `finished(results)` or `failed(message)`; `progress` forwards optimizer status.

`LegStudioWindow()` builds the complete application and loads the editable libraries. Its supported application-facing methods are:

| Method | Purpose/output |
| --- | --- |
| `set_theme(theme)` | Apply/save theme, recolor plots/assembly, preserve engineering state |
| `checked_path_indices()`, `checked_paths()` | Sorted checked optimization selection |
| `add_preset_path()`, `remove_selected_path()` | Edit path list and invalidate stale results |
| `design_draw_toggled(enabled)` | Compatibility selector for freehand/view mode |
| `selected_motor()` | Catalog/no-selection/custom `MotorSelection` from widgets |
| `current_project()` | Build `ProjectState` from current controls and optimized link values |
| `wall_margin_mm_value()` | Clamp margin to valid box geometry |
| `refresh_design(*_args)` | Central nonthreaded evaluation and UI/simulator refresh |
| `optimization_running` | Whether a worker thread is active |
| `run_optimization()` | Validate selection and launch threaded three-goal optimization |
| `present_results()` | Publish results to goal controls, diagnostics, engineering, and canvas |
| `set_view_mode(mode)` | Static/animation display and timer state |
| `design_pose_changed(value)` | Scrub canvas and synchronize animation phase |
| `export_motor_profiles(directory)` | Generate active Walk/Preview profiles; return export dictionary |
| `export_printable_links(directory)` | Return `link_a`, `link_b`, and `assembly_preview` paths |
| `export_project(destination)` | Write current strict project JSON |
| `load_project_file(source)` | Restore controls/summaries, clear active full reports, refresh design |
| Dialog methods | `export_motor_dialog`, `export_stl_dialog`, `save_project_dialog`, `load_project_dialog`, `import_path_dialog`, `export_path_dialog` |

Private slots implement path/motor editing, result invalidation, goal visibility, animation timing, engineering refresh, and worker cleanup. Their exact signatures and internal callers are listed in [API_REFERENCE.md](API_REFERENCE.md).

### `ui/canvas.py`

`LegCanvas(parent=None)` is the interactive Matplotlib canvas. Signals cover pose changes, path edits/movement, motor placement/dragging, clear requests, preview updates, and status messages.

| Method/property | Purpose/output |
| --- | --- |
| `set_toolbar(toolbar)`, `reset_view()` | Connect Home handling and restore equal-scale box fit |
| `set_legend_visible(visible)` | Toggle in-axes legend without changing layout reservations |
| `set_design(paths,box,mount,params,report,tolerance=None,*,show_linkage=True,status_message="",feasibility_verdict=None)` | Replace displayed design/reports while preserving manual view |
| `frame_count`, `pose_sample(frame=None)` | Map global frame across concatenated path reports |
| `set_mode(mode)`, `set_pose(frame)`, `show_pose(frame)` | Static/animation labels and linkage pose update |
| `set_goal_overlays(results,visible_goals)` | Rebuild optimized-goal linkage overlays |
| `set_editor_mode(mode)` | Select `view`, `freehand`, `waypoints`, `move`, `motor_pair`, or `motors` |
| `set_selected_path(index)`, `set_active_path(index)` | Select edit target and emphasized Walk/Preview path separately |
| `set_drawing(enabled)` | Compatibility wrapper for freehand/view |
| `cancel_motor_pair()` | Cancel pending placement; return whether anything was pending |
| `undo_point()`, `clear_path()` | Undo transient stroke/waypoint or clear/emit clear request |
| `consume_drawn_points()`, `consume_motor_point()` | Destructively retrieve completed canvas data |

Mouse handlers implement cursor-centered clamped zoom, stable pan, freehand smoothing/ground snap, waypoint closure, whole-path movement, two-click motor-pair placement, and direct motor dragging. Escape cancels transient placement/editing.

`EDITOR_MODES`, `MIN_ZOOM_SPAN_MM=5`, and `MAX_ZOOM_SPAN_MM=5000` define interaction limits. `bar_labels`, `linkage_visible`, `violation_markers`, and `preview_line` expose key artists for integration/tests.

### `ui/simulator.py`

`MotorTelemetryPanel` owns speed/torque cards and waveforms.

- `set_profiles(profiles,motor)` stores profiles and motor selection.
- `set_profile(index)` rebuilds plots/cursors/summaries or displays inactive state.
- `update_frame(index,report=None,*,redraw=True)` updates time, joint angles, RPM, torque, direction badges, and cursors. `redraw=False` avoids waveform repaint.

`AssemblySimulatorPanel(assembly_view=None)` combines an `AssemblyView`, telemetry, speed/pose controls, camera buttons, and a 33 ms playback timer. `current_profile` and `frame_count` expose active data.

- `clear()` clears through `set_data`.
- `set_data(params,path,path_report,profiles,manufacturing,structural,motor)` installs a new design while retaining play state/speed/fractional phase where possible.
- `refresh_geometry(rebuild=False,*,force_telemetry=False)` rebuilds only when requested; otherwise performs rigid pose updates and throttles waveform repaints independently of text/slider updates.

### `ui/panels.py`

- `MarginsPanel.set_results(results,selected_goal,eval_config=None)` and `update_plot()` display dense singularity margins and packaging summaries.
- `ViolationsPanel` has the same result API and displays every violation term as bars.
- `DiagnosticsPanel` is a compatibility alias of `MarginsPanel`.
- `MeasurementsPanel.set_data(result,structural,profiles)` populates physical/tolerance/force/safety/speed tables; `update_loop()` redraws selected torque-speed curves.
- `format_buckling_sf(peak_compression_n,buckling_sf)` returns `N/A (no compression)`, `> 1000`, or three-decimal text.
- `ExportPanel` owns capacity/BOM/Z-stack widgets, export signals/buttons, and the assembly simulator. `set_structural(report)` populates values; `clear_structural()` resets them. Automation aliases expose assembly, telemetry, playback, speed, pose, and timer controls.

### `ui/theme.py`

Theme state is explicit and independent of native OS dark mode.

| Function | Purpose/side effect |
| --- | --- |
| `configure_application_metadata()` | Set stable QSettings organization/application names |
| `saved_theme()`, `save_theme(theme)`, `current_theme()` | Read/persist/inspect `appearance/theme`; default light |
| `apply_theme(app,theme="light")` | Activate tokens, Fusion, system font, palette, and QSS |
| `ensure_theme()` | Apply saved theme once when an app exists |
| `goal_color(goal)`, `path_color(index)`, `assembly_part_color(name)` | Resolve semantic part/path/goal colors |
| `plot_font_size(role="body")` | Derive minimum-7-point plot font from Qt system font |
| `build_palette()`, `build_stylesheet()` | Construct current Qt palette/QSS |
| `set_status(widget,status)`, `set_badge(widget,badge)` | Set dynamic semantic properties and repolish |
| `apply_figure_theme(figure)` | Recolor Matplotlib surfaces/artists |
| `configure_canvas(canvas)`, `create_canvas(figure)` | Configure expanding themed QtAgg canvases |
| `configure_tab_widget(tabs)`, `configure_combo_box(combo,minimum_characters=14)` | Apply full-title/tooltips/sizing behavior |
| `theme_navigation_toolbar(toolbar)` | Recolor toolbar icons at current DPR |
| `retheme_widget_tree(root,previous_theme)` | Remap existing artists between themes and redraw |
| `file_dialog_options(*,directory=False)` | Nonnative themed dialogs, optionally directory-only |

`ThemeColors`, `DARK_COLORS`, `LIGHT_COLORS`, `THEMES`, and dynamic `COLORS` define tokens. Registries map goals, paths, and assembly parts to colors. `LegStudioWindow.set_theme()` is the normal application entry point.

---

## 🌐 OpenGL viewer API

### Module responsibilities

[`ui/opengl_assembly.py`](leg_studio_v2/ui/opengl_assembly.py) isolates native OpenGL creation from context-free scene/camera logic. Tests can inject fake item classes and a fake view; importing the module does not create a context.

`configure_opengl_surface_format() -> QSurfaceFormat` requests 24-bit depth, 8-bit stencil, four-sample MSAA, and double buffering, then sets the default and returns the format. Actual driver-provided bits/samples are logged and may differ. Context initialization fails clearly below 16 actual depth bits.

### Geometry and camera helpers

| Function | Parameters and output | Use |
| --- | --- | --- |
| `assembly_bounds(geometry,path_points)` | `(low,high)` finite mm bounds | Include target path and pad flat dimensions |
| `geometry_at_pose(reference,pose)` | New `AssemblyGeometry` | Rigidly rotate links and translate joint cylinders; static parts share arrays |
| `fitted_camera(geometry,path_points,*,aspect,fov,elevation=22,azimuth=-55)` | Center/distance/FOV dictionary | Fit projected vertices with 5% margin without cropping |
| `dashed_path_points(points,z,*,dash_mm=5,gap_mm=3)` | `(M,3)` float32 line endpoints | Closed dashed GL foot-path overlay |
| `mesh_quality(triangles)` | Counts plus signed volume | Degenerate/duplicate/closure/manifold/directed-winding/outward diagnostics |
| `depth_draw_plan(items,camera_position=None)` | Ordered item list | Opaque first, translucent centroid-distance back-to-front |

### Rendering classes

`GLBackendUnavailable` is a recoverable backend-creation error. `GLItemTypes` is a dataclass containing mesh-data, mesh, line, scatter, text item types and the mesh shader.

`DepthOrderedViewMixin` customizes pyqtgraph by:

- Implements pyqtgraph-compatible painting with an observed color/depth `glClear` on every paint, depth writes enabled during the clear, and a monotonic clear counter.
- Enabling depth testing and restoring depth writes after every frame.
- Enforcing each visible item’s depth mask immediately before and after `paint()`, including QPainter-backed text. Axis labels carry `screen_space_overlay=True`: they are exempt 2D annotations, not depth-tested 3D surfaces, and their post-paint GL restoration protects later meshes.
- Calculating scene-scaled near/far planes on every projection/zoom.
- Logging actual context format/state and first-frame per-item state.
- Failing safely to the themed fallback after initialization/paint errors.

`OpenGLAssemblyBackend(view,item_types)` owns persistent items. Public integration methods:

| Method/property | Behavior |
| --- | --- |
| `build_scene(geometry,path_points)` | Rebuild a genuinely new scene, environment, display meshes, colors, and diagnostics |
| `update_scene(geometry)` | Upload changed vertices only; preserve mesh identity/camera and never upload unchanged static parts |
| `clear_scene()` | Remove all GL items and clear geometry/path state |
| `retheme()` | Recolor existing items without rebuilding |
| `camera_params()` | Center/distance/FOV/elevation/azimuth dictionary |
| `set_camera_state(params)`, `set_camera_orbit(elevation,azimuth)` | Restore full state or change only orbit angles |
| `reset_view(geometry,path_points)` | Fit at current orbit without resetting angles/FOV |
| `update_count` | Number of changed dynamic mesh uploads |

Display motors are rebuilt as 48-segment closed center-fan cylinders; pins/bearings/spacers/washers use 24 segments. Identical hardware and nested/overlapping coaxial cylinders are deduplicated only for display; contiguous coaxial spacer stacks are merged into their outer union to remove internal cap ties (including the right-knee base + extra spacer). Topology can shrink or restore as joints coincide/separate. Engineering and STL arrays retain every separate physical component. Depth ties between coplanar physical contacts use `GL_POLYGON_OFFSET_FILL`, not physical coordinate changes. The helper plane is below the lowest motor, and the foot-path overlay is `0.12 mm` above the highest distal top.

`create_default_backend()` lazily imports pyqtgraph/PyOpenGL, refuses known headless Qt platforms, installs per-context shader handling, creates the native view, and returns the backend.

### `AssemblyView`

`AssemblyView(backend_factory=None)` is the QWidget used by the simulator.

| Member | Output/behavior |
| --- | --- |
| `gl_widget` | Native view for capture/control, or `None` while fallback is active |
| `mesh_items`, `mesh_data`, `mesh_build_count`, `mesh_update_count`, `update_count` | Diagnostics and test/verification access |
| `set_geometry(geometry,path_points)` | Install a new persistent scene; auto-fit only the first scene |
| `update_pose(pose)` | Fast rigid update relative to reference; return resulting geometry or `None` |
| `update_geometry(geometry)` | Update current vertices without camera reset |
| `set_camera(preset)` | Apply `Isometric 3D`, `Front (X-Y)`, or `Side Z-Stack (Y-Z)` orbit |
| `set_camera_orbit(elevation,azimuth)` | Preserve center/distance/FOV |
| `camera_params()` | Current complete camera dictionary |
| `reset_view()` | Fit current geometry/path at current orbit |
| `retry_backend()` | Recreate a failed native backend |
| `clear()` | Clear current/reference geometry and path |
| `retheme()` | Apply current theme without scene rebuild |

Show/hide/close events suspend and resume native updates. The context watchdog and recoverable fallback keep simulation, telemetry, and export controls available when no native GL context exists.

---

## 🔧 Scripts, data, and file formats

### Utility scripts

| Script | Entry point and purpose |
| --- | --- |
| `scripts/check_project.py` | `check_project(package_root,*,import_modules=False) -> list[str]`; `main()` runs compile, symtable, unused-import, and import checks |
| `scripts/prepare_motor_catalog.py` | `main()` migrates repository-level V1 catalog data into V2; maintenance only, never normal runtime |
| `scripts/verify_prompt6_visual.py` | Import-time offscreen workflow producing design/optimized/margins/violations PNGs; not import-safe as a library |
| `scripts/verify_cross_platform_ui.py` | Import-time UI capture workflow; `--native`, `--theme`, `--output`; helper `settle(app)` and `grab(widget,destination)` |
| `scripts/verify_followup_3d.py` | `main()`; `--output`, `--seconds`, `--skip-performance`; native orbit/camera/FPS checks |
| `scripts/verify_opengl_occlusion.py` | `main()`; `--output`, `--pose=12`; native fixed-pose Light/Dark screenshots plus GL/mesh manifest and startup log |

Do not import the two top-level visual scripts for reusable computations; they execute workflows and create files.

### Runtime data files

- `data/materials.json`: default material and strength/modulus/density mappings.
- `data/motor_catalog.csv`: normalized model/id/kV/diameter/size/torque/speed fields.
- `data/hardware_library.json`: screws, nuts, bearings, spacers, and mounting plates.

Restart the application after editing libraries.

### Generated artifacts

| Artifact | Producer | Notes |
| --- | --- | --- |
| `motor_control_<speed>.csv/.json` | `export_motor_control` | Angles, velocity, RPM, direction, torque, requirements |
| `multi_speed_summary.json` | `export_motor_control` | Cross-speed summary |
| `link_a.stl`, `link_b.stl` | `export_link_stls` | Individually printable validated dogbones |
| `assembly_preview.stl` | `export_assembly_preview` | Current assembled pose in mm |
| `project.json` | `save_project` | Strict V2 schema and optimization summaries |
| Path CSV | `export_path_csv` | Two columns, no required repeated closing point |

---

## ✅ Testing and team cautions

### Verification commands

```bash
# Full normal suite; native-only tests skip automatically
python -m pytest leg_studio_v2/tests/

# Native desktop GL state and actual framebuffer pixel occlusion
RUN_NATIVE_OPENGL_TESTS=1 python -m pytest leg_studio_v2/tests/test_opengl_assembly.py -q

# Static checks
python leg_studio_v2/scripts/check_project.py

# Native screenshot/manifest capture
python -m leg_studio_v2.scripts.verify_opengl_occlusion
```

On Windows PowerShell, set `$env:RUN_NATIVE_OPENGL_TESTS = "1"` for the native test command. Do not set `QT_QPA_PLATFORM=offscreen` for native GL verification.

### Important behavioral cautions

1. Loading project JSON restores optimization summaries, not full `OptimizationResult` objects or sampled arrays.
2. `TaskPath` construction and canvas/projective math do not implicitly ground-snap unless the stated workflow calls `snap_path_to_ground`.
3. A UI infeasibility warning does not itself suppress every export; downstream generators perform their own validation.
4. `generate_motor_profile(speed_scale=...)` does not change period unless the caller also changes `period_s`; prefer `generate_multi_speed` for consistent cases.
5. Material values are editable placeholders. Structural results are design aids and require independent engineering review before fabrication or physical use.
6. Native Windows 11 behavior was not executed in the macOS verification session. Actual GL version, depth/stencil bits, MSAA, line antialiasing, polygon-offset behavior, and performance can vary by GPU/driver and desktop GL versus ANGLE translation.
7. The OpenGL capture manifest records actual driver values rather than treating requested format values as guaranteed.
8. Private methods in [API_REFERENCE.md](API_REFERENCE.md) are documented for navigation and maintenance, not as stable external API. Prefer the public methods described above.

_Last updated for the V2 OpenGL occlusion correction and native Retina verification on 2026-12-04._

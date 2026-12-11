# Five-Bar Leg Studio V2 source code guide

_Team handbook for the `v2-only` branch: architecture, data contracts, public APIs, internal callables, workflows, and verification._

---

## 📋 Scope and conventions

This guide covers the standalone V2 package in [`leg_studio_v2/`](leg_studio_v2/). V1 source is not required at runtime. The package version is `2.0.0`, exposed by `leg_studio_v2.__version__`.

Use this document to understand how the application fits together and how to call its supported APIs. Use the companion [complete API reference](API_REFERENCE.md) for an AST-generated inventory of **every public and private function and method**, including exact parameters, defaults, return annotations, docstring summaries, and internal name-based callers.

### Runtime layers

| Layer | Modules | Dependencies | Responsibility |
| --- | --- | --- | --- |
| Core | `core/` | NumPy, SciPy for optimization | Geometry, paths, adaptive bounds, evaluation, optimization, persistence |
| Engineering | `engineering/`, `cad_export.py`, `solidworks_sketch.py` | NumPy, core, optional CadQuery for STEP | Structural analysis, coupled sizing, pocket cutouts, BOM, motor profiles, STL/STEP/DXF exports |
| UI | `ui/`, `comparison.py`, `comparison_tab.py` | PySide6, Matplotlib, pyqtgraph, PyOpenGL | Editing, visualization, violation diagnostics, playback, dials/telemetry, Design Comparison (Tab 6), `--demo` mode |
| Utilities | `scripts/`, `demo_presets/` | Relevant application layer | Checks, AST API index generation, catalog maintenance, demo presets, visual/native verification |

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
python -m leg_studio_v2          # normal studio mode
python -m leg_studio_v2 --demo   # enable class-demo bar & Demo menu (demo_presets/)
```

`leg_studio_v2.__main__.main(argv=None) -> int` parses `--demo`, enables application INFO logging, configures application metadata and the OpenGL surface format **before** creating `QApplication`, applies the saved Fusion theme, constructs and shows `LegStudioWindow(demo_mode=args.demo)`, and enters the Qt event loop.

---

## 🏗️ Architecture and workflows

### Main data flow

```mermaid
flowchart LR
    accTitle: V2 Application Data Flow
    accDescr: Paths and mechanism inputs flow through adaptive-bounds evaluation, dense-feasible optimization, engineering sizing, UI diagnostics, side-by-side comparison, and CAD/SolidWorks exports.

    inputs([👤 Paths and inputs]) --> evaluate[⚙️ Evaluate design]
    evaluate --> optimize[🔧 Optimize 3 goals + dense repair/polish]
    optimize --> reports[📊 Verified reports]
    reports --> engineering[⚙️ Structural sizing, pockets & motor analysis]
    reports --> canvas[🖥️ Canvas, Margins & Violations]
    engineering --> simulator[🖥️ 3D Assembly, dials & telemetry]
    engineering --> exports[📦 STEP, STL, DXF, CSV & JSON]
    reports --> comparison[📊 Design Comparison Tab 6]
    engineering --> comparison
    inputs --> persistence[💾 Project JSON]
    reports --> persistence
    comparison --> persistence
```

### Optimization workflow

1. Create a `TaskPath` from a preset, CSV, Chaikin smoothing, or the canvas.
2. `snap_path_to_ground()` translates only that path so its minimum `y` is zero.
3. `MotorMount` and `BoundingBox` define fixed motor and packaging datums; `compute_adaptive_link_bounds()` derives box- and path-aware $(a_{\min}, a_{\max})$ and $(b_{\min}, b_{\max})$ limits unless overridden.
4. `ProjectState.mechanism()` creates `MechanismParams(d,a,b,motor_a,motor_b)`.
5. `evaluate_design()` performs coarse sampled evaluation; `verify_design()` performs 5× dense verification.
6. `optimize_design()` precomputes dense worst-case reach $r_{\max,\text{dense}}$ and extreme points, runs `differential_evolution` on unlocked `a` and `b` using coarse safety buffers (`coarse_margin_buffer`, `coarse_wall_buffer_mm`) and an analytical reach pre-check, then re-evaluates the winner at exact unmodified user walls/thresholds (coarse and dense).
7. If the Stage-1 candidate is not strictly dense-feasible, `_dense_feasibility_recovery()` searches locally on the dense evaluator; for `minimize_size`, `_dense_minimize_size_polish()` performs a strictly dense-feasible coordinate/diagonal shrink search.
8. `optimize_three_goals()` runs the three independent goals (`minimize_size`, `balanced`, `maximize_robustness`) and applies a cross-goal feasible anchor so `minimize_size` (and any other dense-infeasible goal) is rescued and shrink-polished whenever at least one goal found a strictly dense-feasible design.
9. `analyze_structure()` (with coupled $(w, t)$ sizing, `M2`–`M8` fastener auto-selection, and optional lightweight pocket cutouts) and `generate_multi_speed()` consume the verified design and paths.
10. UI panels display the reports (including worst-frame Violations diagnostics, live Motor A/B rotary dials, and Tab 6 Design Comparison); export functions write strict JSON, CSV, multi-part `.STEP`, separate/merged `.STL`, and AutoCAD R12 `.DXF` SolidWorks sketches.

### Canvas editing workflow

`LegCanvas` owns Matplotlib artists and transient editing state but does not directly edit the project. It emits signals for finished paths, path movement, motor placement/dragging, and pose changes. `LegStudioWindow` applies those changes, invalidates stale optimization results, and calls `refresh_design()`.

### OpenGL playback workflow

`AssemblySimulatorPanel` selects a pose from the active motor profile or path report. Ordinary frames call `AssemblyView.update_pose()`, which applies rigid XY transforms to the reference geometry and uploads changed vertex arrays without rebuilding items or touching the camera. A genuinely new design/path rebuilds the persistent scene. Opaque meshes render first with depth writes on; translucent objects follow back-to-front with depth writes off.

---

## 🧩 Core API

### `core/types.py`

#### Constants

- `MODE_OUTWARD = (-1, 1)` and `GOALS = ("minimize_size", "balanced", "maximize_robustness")`.
- `PHYSICAL_MIN_LINK_MM = 10.0` and `MIN_ADAPTIVE_LINK_MM = 5.0`.
- `VIOLATION_KEYS` lists `bounds`, `box_wall`, `continuity`, `degenerate`, `knee_above_foot`, `limits`, `margin`, `mode`, `reach`, and `residual`.
- `DEFAULT_VIOLATION_WEIGHTS` defaults to `1000.0`, except `continuity=500.0`, `limits=100.0`, and `mode=10.0`.

#### Adaptive link bounds

`compute_adaptive_link_bounds(box_width_mm, box_height_mm, motor_a=None, motor_b=None, paths=None) -> tuple[tuple[float, float], tuple[float, float]]` computes dynamic box- and path-aware `(a_bounds, b_bounds)` replacing legacy hardcoded `(60, 180)` / `(50, 180)` limits (see [Adaptive Bounds & Dense-Feasible Optimization](#2-adaptive-bounds--dense-feasible-optimization)).

#### Data contracts

`MechanismParams(d, a, b, motor_a=(0,0), motor_b=None)` stores positive base distance/link lengths and finite motor XY coordinates. `motor_b=None` becomes `(d,0)`. Motor spacing must match `d` within `1e-7 mm`.

| Member | Output | Purpose/use |
| --- | --- | --- |
| `base_left`, `base_right` | New `(2,)` arrays | Fixed motor pivots for IK, evaluation, and assembly |
| `total_length` | `2*(a+b)` | Size objective and aggregate report |
| `as_array()` | `[d,a,b]` | Optimizer/vector interchange |
| `with_links(a,b)` | New `MechanismParams` | Preserve mount while changing link lengths |

`TaskPath(points, name="Path", closed=True)` validates a finite closed `(N,2)` polyline with at least three distinct rows. It removes a repeated closing row, copies the input, and marks stored points read-only. `n_points` returns `N`. Construction does not ground-snap the path.

`EvalConfig(...)` controls outward branch mode, `a`/`b` bounds, sample spacing, singularity minima, FK/loop residual tolerances, optional joint limits, continuity step, dense factor, fabrication tolerance, packaging box, and violation weights. `a_bounds` and `b_bounds` default to `None`, in which case `__post_init__` computes adaptive bounds from `packaging_box` (and sets internal `a_bounds_adaptive` / `b_bounds_adaptive` flags so the optimizer can refine them with motor and path reach). Other important defaults are `sample_spacing_mm=4.0`, `mu1_min=mu2_min=0.05`, `fk_residual_tol_mm=1e-6`, `loop_residual_tol_mm=1e-6`, `max_step_deg=60.0`, `verify_density_factor=5.0`, `fabrication_tolerance_mm=0.5`, and a headless default `packaging_box=BoundingBox(width_mm=300.0, height_mm=300.0)`. `max_step_rad` and `l_max` expose derived values. Only outward mode is accepted.

Report classes are the sampled outputs consumed throughout the application:

| Class | Contents and use |
| --- | --- |
| `PathEvalReport` | Feasibility/objective/penalty, rejection reasons, weighted violations, validity, wrapped/unwrapped motor angles, FK and target feet, knees, margins, continuity and packaging diagnostics |
| `MultiPathReport` | One mechanism plus a tuple of per-path reports; all paths must pass for aggregate feasibility |
| `FabricationCornerResult` | One coupled `(a±δ,b±δ)` corner, feasibility, worst margin, and rejection reasons |
| `FabricationToleranceReport` | Four corners plus `corners_passed`, `pass_rate_pct`, `verdict`, and `worst_corner_margin` |
| `OptimizationResult` | Goal, coarse/dense success flags, params, both reports, total `n_evaluations`, `n_dense_evaluations`, runtime, locks, and optional tolerance report |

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

For feasible candidates, `minimize_size` uses total length, `balanced` trades length against singularity/knee clearance, and `maximize_robustness` weights margins more strongly. Infeasible candidates receive a large weighted penalty. See [Mathematical & Engineering Equations](#2-adaptive-bounds--dense-feasible-optimization) for the exact formulas.

`check_fabrication_tolerance(params,paths,config,*,delta_mm=None,dense=False)` evaluates four coupled corners `(+δ,+δ),(+δ,-δ),(-δ,+δ),(-δ,-δ)`. Default delta is `config.fabrication_tolerance_mm`; a corner construction/evaluation `ValueError` becomes an infeasible corner.

#### Violation diagnostics

| Symbol | Contents and use |
| --- | --- |
| `VIOLATION_UNITS` | Display unit per violation key (`"mm"`, `""`, `"deg"`, `"frames"`) |
| `VIOLATION_DESCRIPTIONS` | Human-readable meaning per key in `VIOLATION_KEYS` |
| `ViolationDetail` | Frozen dataclass: `key`, `unit`, `max_magnitude`, `total_magnitude`, `failed_count`, `total_frames`, `worst_frame`, `foot_xy`, and `format_max()` |
| `extract_violation_details(params, report, config) -> list[ViolationDetail]` | On-demand per-frame diagnostic extracting worst offending frame index and target `(x, y)` foot point for every nonzero violation term; adds zero overhead to optimization (see [Violations Magnitude Definitions](#3-violations-magnitude-definitions)) |
| `FAILED_FRAME_CSV_COLUMNS` | 12-column UTF-8 CSV header tuple: `frame_index`, `path_progress`, `target_x_mm`, `target_y_mm`, `violation_types`, `reach_overshoot_mm`, `box_wall_overshoot_mm`, `mu1`, `mu2`, `margin_shortfall`, `knee_above_foot_mm`, `angle_step_deg` |
| `FailedFrameRecord` | Frozen per-frame quantitative record for a failing sample (semicolon-joined `violation_types_str`, `term_magnitudes`, and `None` for unavailable fields such as `mu1`/`mu2`/`knee_above_foot_mm` on unreachable frames) |
| `extract_failed_frames(params, report, config, violation_type=None) -> list[FailedFrameRecord]` | Extracts ordered failing-frame records only (all active violations when `violation_type` is `None`/`""`/`"all"`, or filtered to a single violation key), sharing `_compute_per_frame_arrays()` with `extract_violation_details()` |
| `export_failed_frames_csv(output_path, records) -> int` | Writes UTF-8 CSV of failing frames using `FAILED_FRAME_CSV_COLUMNS` (strictly finite formatted values; `""` for unavailable fields on unreachable frames) and returns row count |

### `core/optimizer.py`

`optimize_design(paths, config, initial, *, lock_a=False, lock_b=False, goal="balanced", seeds=(0,), max_iterations=100, population_size=15, tolerance=1e-6, check_tolerance=True, tolerance_delta_mm=None, cancel_event=None, time_limit_s=None, coarse_margin_buffer=DEFAULT_COARSE_MARGIN_BUFFER, coarse_wall_buffer_mm=DEFAULT_COARSE_WALL_BUFFER_MM, _deadline_s=None) -> OptimizationResult`

- Resolves adaptive link bounds against active paths and motor pivots via `_resolve_config_bounds()`.
- Precomputes dense worst-case reach $r_{\max,\text{dense}}$ and extreme points (`_precompute_dense_reach_context`) and enforces an analytical reach cap (`_analytical_reach_cap`) plus extreme-point penalty (`_dense_extreme_penalty`) during coarse DE scoring so `minimize_size` never cuts corners between coarse samples.
- Uses coarse-only safety buffers (`DEFAULT_COARSE_MARGIN_BUFFER = 0.005`, `DEFAULT_COARSE_WALL_BUFFER_MM = 0.25`, box-scaled and capped against fixed motor/path clearance) during DE scoring; final public coarse and dense reports always use exact unmodified user thresholds and walls.
- Uses `scipy.optimize.differential_evolution` only for unlocked dimensions; both locks bypass the search and evaluate the initial design once. Supports cooperative cancellation (`OptimizationCancelled`) and wall-clock deadlines (`OptimizationTimeout`).
- Candidate tracking prefers any feasible candidate over an infeasible candidate, regardless of objective magnitude.
- If the Stage-1 candidate is not strictly dense-feasible, `_dense_feasibility_recovery()` (budget `DENSE_RECOVERY_MAX_EVALS = 45`, step schedule `(0.25, 0.5, 1.0, 2.0, 4.0, 8.0)` mm plus bounded local search) repairs it directly on `verify_paths()`.
- For `minimize_size`, `_dense_minimize_size_polish()` (budget `DENSE_POLISH_MAX_EVALS = 45`, steps `(2.0, 1.0, 0.5, 0.25, 0.10)` mm) performs a strictly dense-feasible coordinate/diagonal shrink search.
- `n_evaluations` includes `tracker.count + dense_polish_evals`; `n_dense_evaluations` records dense recovery/polish evaluations separately. Optionally appends fabrication tolerance results.

`optimize_three_goals(paths, config, initial, *, progress_callback=None, cancel_event=None, time_limit_s=None, **kwargs)` runs independent searches in `GOALS` order and returns `{goal: OptimizationResult}`. After the three searches complete, a **cross-goal feasible anchor** rescues `minimize_size` (and any dense-infeasible `balanced` / `maximize_robustness` goal) whenever any goal found a strictly dense-feasible candidate, polishing `minimize_size` from the shortest feasible anchor using `DENSE_ANCHOR_POLISH_STEPS_MM = (8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.10)` mm. Progress receives start/elapsed messages. The core accepts any nonempty number of paths; the 1–3 path limit is UI policy.

`GOAL_LABELS` maps internal goal IDs to display labels. `WALL_SAFETY_EPSILON_MM = 1e-3` is retained for backward compatibility.

### `core/io_project.py`

Input contracts:

- `MotorSelection`: catalog/custom identity, kV, diameter/size, peak/continuous torque, maximum speed, and custom flag.
- `LoadSpec`: single/range loads (`mode="single"`, `value_n=40.0`, `minimum_n=20.0`, `maximum_n=60.0`), `landing_multiplier=2.0`, `target_safety_factor=2.0`; `design_load_n` selects single value or range maximum.
- `FASTENER_SIZES = ("Auto", "M2", "M3", "M4", "M5", "M6", "M8")` and `FASTENER_DIAMETER_MM` map metric labels to pin/bore diameters (`2.0`–`8.0` mm).
- `ManufacturingSpec`: `material="PLA"`, `auto_thickness=True`, `thickness_mm=None`, `link_width_mm=20.0`, `bore_diameter_mm=5.0`, `auto_width=False`, `fastener_size=None`, `pocket_cutout=False`. Manual thickness must be positive; when `auto_width` is off and `fastener_size != "Auto"`, the effective bore must be smaller than `link_width_mm`.
- `ProjectState`: paths, box, mount, link lengths/locks, motor, load, manufacturing, eval config, serialized `optimization_results`, and optional enriched `comparison_snapshot` (populated for Tab 6 Design Comparison). `mechanism()` returns `MechanismParams`.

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

Constants and lookup tables:

- `DEFAULT_PIN_SHEAR_STRENGTH_MPA = 250.0` (ISO 8.8 / A2-70 steel single-shear yield strength), `MAX_AUTO_THICKNESS_MM = 200.0`, `MIN_ADAPTIVE_WIDTH_MM = 6.0`, `MAX_ADAPTIVE_WIDTH_MM = 40.0`, `MAX_COUPLED_WIDTH_MM = 60.0`.
- `METRIC_FASTENER_TABLE` / `METRIC_FASTENER_BY_SIZE`: standard metric fastener/bearing lookup covering `M2` (`682`, OD `5.0 mm`), `M3` (`683`, OD `7.0 mm`), `M4` (`684`, OD `9.0 mm`), `M5` (`685`, OD `11.0 mm`), `M6` (`686`, OD `13.0 mm`), and `M8` (`688`, OD `16.0 mm`).
- `MIN_POCKET_LINK_ASPECT = 3.5`, `MIN_POCKET_LINK_WIDTH_MM = 12.0`, `MIN_POCKET_SLOT_WIDTH_MM = 2.0` govern lightweight pocket cutout eligibility.
- `FAILURE_MODE_LABELS` maps safety-factor keys (`tension_sf`, `compression_yield_sf`, `pin_shear_sf`, `hole_bearing_sf`, `tear_out_sf`, `buckling_a_sf`, `buckling_b_sf`, `bending_a_sf`) to human-readable labels; `governing_failure_mode(safety_factors)` returns the label for the lowest finite SF.

Key functions and contracts (see [Mathematical & Engineering Equations](#5-coupled-structural-sizing-w-t--fastener-selection-m2m8) for exact formulas):

| Symbol | Parameters and output | Purpose/use |
| --- | --- | --- |
| `quasi_static_path(params, report, foot_load_n)` | Returns `QuasiStaticPath` (`torque_nm`, distal `axial_n`, `proximal_axial_n`, `q_rad`, `foot_mm`) | Solves the Jacobian and two-force equilibrium under upward ground reaction $[0, F_{\text{foot}}]^T$; every sample must be kinematically valid |
| `min_link_width_for_fastener(diameter_mm, bearing_od_mm=None)` | `float` (0.5 mm grid) | Minimum link width preserving fastener edge distance and bearing boss wall |
| `adaptive_link_width_mm(params, bore_diameter_mm=None, bearing_od_mm=None)` | `float` (0.5 mm grid) | Proportional baseline in-plane link width $w_{\text{base}}$ clamped to $[6, 40]\text{ mm}$, enlarged for fastener boss clearance when bore is supplied |
| `select_metric_fastener(peak_force_n, target_safety_factor, link_width_mm, *, requested_size="Auto", hardware=None)` | `dict[str, Any]` | Explicit (`M2`–`M8`) or scale- and pin-shear-adaptive metric fastener + bearing selection |
| `fastener_size_for_bore(bore_diameter_mm)` | `str` | Nearest metric label (e.g. `"M5"`) within `0.15 mm`, else `"Ø{d:.1f} mm"` |
| `PocketCutoutSpec` | Frozen dataclass (`length_mm`, `width_mm`, `rib_wall_mm`, `boss_clearance_mm`, `straight_length_mm`, `area_mm2`) | Closed-form central obround/stadium through-pocket for one link |
| `compute_max_pocket(link_length_mm, width_mm, bore_diameter_mm)` | `PocketCutoutSpec \| None` | Maximum geometrically safe obround pocket, or `None` if link is too short/narrow |
| `analyze_structure(params, paths, config, material_name, material, load, manufacturing, hardware=None)` | `StructuralReport` | Dense-verifies paths, resolves coupled $(w, t)$ and `M2`–`M8` fastener sizing, checks all 8 failure modes (including proximal combined bending + axial and steel pin shear), optionally sizes/narrows/skips obround pockets to preserve target SF, and generates BOM & mass |
| `recommend_bom(thickness_mm, bore_mm, hardware)` | `AssemblyBOM` | Selects matching bearing/screw/nut/spacer/plate and derives 5 joint-specific pins, 5 nuts, 10 bearings, 5 spacers (including right-knee base + extra), 1 foot washer, and 2 plates from the shared `ZStackModel` |

Auto-sizing searches thickness `t` in `0.5 mm` increments from `0.5` through `200.0 mm`. When both `auto_width` and `auto_thickness` are active and `t` reaches `200.0 mm`, `analyze_structure` widens `w` in `2.0 mm` increments up to `MAX_COUPLED_WIDTH_MM = 60.0 mm` until a feasible `(w, t)` pair is found. Pin shear is independent of `t` and raises a clear `ValueError` with `sizing_limit_reason = "pin_shear"` when `auto_thickness` is active and the selected pin cannot meet target SF.

`StructuralReport` is the UI/export contract. In addition to per-link forces, stresses, safety factors, capacity, mass, and `bom`, it exposes `recommended_thickness_mm`, `recommended_width_mm`, `link_width_mm`, `bore_diameter_mm`, `fastener_size`, `proximal_bending_mpa`, `sizing_limit_reason`, `load_mode`/`load_min_n`/`load_max_n`, and pocket fields (`pocket_cutout_enabled`, `pocket_a`, `pocket_b`, `pocket_mass_saved_g`, `pocket_mass_saved_pct`, `pocket_status`). These are quasi-static calculations, not fatigue, dynamic-impact, bearing-life, or safety certification.

### `engineering/motor_control.py`

`generate_motor_profile(params,path,config,*,period_s=1,sample_rate_hz=100,speed_scale=1,foot_load_n=100,motor=None) -> MotorControlProfile` dense-evaluates the path, periodically interpolates angles/feet onto a fixed-rate cycle, computes centered angular velocity, RPM, direction (`"CCW"`, `"CW"`, `"HOLD"`), and quasi-static torque (see [Quasi-Static Motor Torque, Speed & Capability Utilization](#4-quasi-static-motor-torque-speed--capability-utilization)), then derives peak/RMS requirements. The full-period endpoint is excluded. `speed_scale` is metadata here; timing comes from `period_s`.

`generate_multi_speed(params,path,config,*,speed_scales=(0.5,1,1.5,2),base_period_s=1,custom_periods_s=None,sample_rate_hz=100,foot_load_n=100,motor=None) -> list[MotorControlProfile]` creates standard `period=base_period/scale` cases or explicit custom-period cases.

`export_motor_control(profiles,directory,motor=None)` creates per-speed CSV/JSON files and `multi_speed_summary.json`, returning `{"csv": [...], "json": [...], "summary": Path}`. JSON uses `allow_nan=False`; same-name files are overwritten.

`MotorControlProfile` arrays `q_rad`, `dq_rad_s`, `rpm`, `direction`, `torque_nm`, and `foot_mm` are `(M,2)`. `CSV_COLUMNS` defines exact export order. `MotorRequirement.within_selected_limits` is determined only when selected-motor peak torque and maximum speed are both available.

### `engineering/stl_export.py`

`LinkMesh(triangles,center_length_mm,width_mm,thickness_mm,bore_diameter_mm)` stores `(T,3,3)` triangles and exposes `bounds_mm`.

| Function | Output and use |
| --- | --- |
| `rounded_dogbone_mesh(center_length_mm, width_mm=20.0, thickness_mm=5.0, bore_diameter_mm=5.0, segments_per_half=32, *, pocket_length_mm=0.0, pocket_width_mm=0.0)` | Closed watertight capsule solid with real bores, outward normals, and optional central obround through-pocket cutout; requires positive dimensions and at least 8 segments |
| `validate_mesh(mesh)` | Triangle count, watertightness, nonmanifold count, positive-volume flag, signed volume |
| `write_stl(mesh,destination,*,binary=True)` | Creates parents and writes binary or ASCII STL; does not itself validate |
| `export_link_stls(a_mm, b_mm, directory, *, width_mm=20.0, thickness_mm=5.0, bore_diameter_mm=5.0, binary=True, pocket_a_mm=None, pocket_b_mm=None)` | Validates and writes `link_a.stl`/`link_b.stl` (with optional `(length, width)` pockets); returns their paths |

### `engineering/assembly.py`

`AssemblyPose` stores five XY arrays: motor A/B, left/right knees, and foot. `AssemblyDimensions` validates width, link thickness, spacer gap, plate thickness, bore, motor dimensions, bearing size, joint clearance, nut thickness, and non-negative pocket dimensions (`pocket_a_length_mm`, `pocket_a_width_mm`, `pocket_b_length_mm`, `pocket_b_width_mm`). `ZStackModel` is the single physical source for layer ranges, joint bearing/spacer ranges, and pin lengths: layer 1 contains both proximals, layer 2 the left distal, and layer 3 the right distal after a 0.5 mm foot washer. `AssemblyGeometry` stores that model alongside component triangle arrays and points; `z_dist_left`/`z_dist_right` expose the two distal levels, while the compatibility `z_dist` alias means the highest distal for overlays.

| Function | Output and purpose |
| --- | --- |
| `motor_dimensions_mm(motor)` | `(diameter,length)`; explicit diameter wins, otherwise parse `size_mm`, with `42×60` fallback |
| `dimensions_from_context(manufacturing,structural_report=None,motor=None)` | Derive display/export dimensions (including coupled width, bore/bearing OD, and pocket specs) from manufacturing, BOM, and motor selection |
| `pose_from_report(params,report,index)` | Finite `AssemblyPose` from a `PathEvalReport`-like object, sanitized on missing samples |
| `pose_from_profile(params,profile,index)` | Finite pose from `MotorControlProfile`, with FK foot fallback |
| `capsule_xy_clearance_mm(first_start,first_end,second_start,second_end,first_width_mm,second_width_mm=None)` | Signed outer-capsule XY clearance for same-layer solid-collision checks; negative means overlap |
| `same_layer_xy_clearances(params, report, index, link_width_mm=20.0)` | Every same-layer outer-capsule clearance at one valid report sample |
| `build_assembly_geometry(params,pose=None,dimensions=None,segments_per_half=16)` | Delegates to `cad_export.build_assembly_parts()` + `part_spec_to_triangles()` so viewer and CAD exports share one canonical Z-stacked geometry |
| `export_assembly_preview(geometry,directory,*,binary=True)` | Validate finite nonempty geometry and write `assembly_preview.stl` with the same three-layer coordinates |

### `cad_export.py`

Unified millimeter-accurate CAD specification and STL/STEP exporter consumed by the 3D OpenGL viewer, STL exports, and SolidWorks-ready STEP exports.

- Scopes: `CAD_SCOPE_LINKS_ONLY = "links_only"` (`link_a` and `link_b` laid flat on $Z=0$) and `CAD_SCOPE_FULL_ASSEMBLY = "full_assembly"` (full Z-stacked plates, motors, 4 links, and optional pins/bearings/spacers/washers).
- Formats: `CAD_FORMAT_STEP = "step"`, `CAD_FORMAT_STL_ZIP = "stl_zip"`, `CAD_FORMAT_STL_MERGED = "stl_merged"`, `CAD_FORMAT_STL_DIR = "stl_dir"`.
- Data contracts: `AssemblyPartSpec` (millimeter-accurate component spec including `pocket_length_mm`/`pocket_width_mm`), `CADExportResult` (`path`, `format`, `scope`, `part_names`, `include_fasteners`, `output_files`, `component_count`), `CadQueryUnavailableError`, and `PART_COLORS_RGB`.

| Function | Output and purpose |
| --- | --- |
| `is_cadquery_available()` | `bool` indicating whether optional `cadquery` (OpenCASCADE) is importable |
| `build_assembly_parts(params, pose=None, dimensions=None, *, scope="full_assembly", include_fasteners=True)` | Canonical `list[AssemblyPartSpec]` shared by OpenGL viewer, STL, and STEP |
| `part_spec_to_triangles(part, *, segments_per_half=16)` | Converts one `AssemblyPartSpec` into an `(N, 3, 3)` NumPy triangle array |
| `export_stl_merged(params, destination, *, pose=None, dimensions=None, scope="full_assembly", include_fasteners=True, binary=True, segments_per_half=32)` | Combines selected parts into one binary/ASCII `.stl` file |
| `export_stl_separate(params, destination, *, pose=None, dimensions=None, scope="full_assembly", include_fasteners=True, binary=True, segments_per_half=32)` | Writes numbered per-part `01_<name>.stl` files into a `.zip` archive or directory |
| `export_step_assembly(params, destination, *, pose=None, dimensions=None, scope="full_assembly", include_fasteners=True)` | Exports analytical OpenCASCADE B-Rep multi-part STEP (AP214) assembly in mm with true cylindrical bores and through-cut obround pockets |
| `export_cad(params, destination, *, fmt="step", scope="full_assembly", pose=None, dimensions=None, include_fasteners=True, binary=True, segments_per_half=32)` | Unified dispatcher for STEP, per-part STL (ZIP/folder), and merged STL |

### `solidworks_sketch.py`

Pure-Python AutoCAD R12 (`AC1009`) ASCII `.dxf` 2D sketch exporter in millimetres (`$MEASUREMENT=1`, `$INSUNITS=4`) for SolidWorks (`Insert -> DXF/DWG` on Front Plane).

- Scopes & detail constants: `SKETCH_SCOPE_SELECTED = "selected"`, `SKETCH_SCOPE_CHECKED = "checked"`, `DEFAULT_RESAMPLE_SPACING_MM = 0.8`, `DEFAULT_SIMPLIFY_TOLERANCE_MM = 0.25`, `COARSE_SIMPLIFY_TOLERANCE_MM = 0.75`, `MOTOR_PIN_RADIUS_MM = 2.5`.
- Layers (AutoCAD Color Index): `TARGET_PATH` (or `TARGET_PATH_<SUFFIX>` per path, ACI cyan `4`), `GROUND_Y0` (ACI green `3`), `MOTORS_AB` (motor pin circles + baseline, ACI white `7`), and `PACKAGING_BOX` (outer box + inner wall-margin rectangle, ACI red `1`).

| Function | Output and purpose |
| --- | --- |
| `sanitize_dxf_layer_suffix(name)` | Uppercase alphanumeric/underscore DXF layer suffix (max 32 chars) |
| `simplify_polyline_xy(points_xy, tolerance_mm=0.25, *, closed=True)` | Seam-independent Ramer–Douglas–Peucker simplification for closed or open 2D polylines |
| `resample_polyline_xy(points_xy, spacing_mm=0.8, *, closed=True)` | Uniform arc-length resampling at $\le \text{spacing\_mm}$ |
| `export_path_dxf(filepath, paths, *, motor_a=None, motor_b=None, box_width=None, box_height=None, box_margin=None, include_references=True, closed=True, resample_spacing_mm=None, simplify_tolerance_mm=None)` | Writes a layered AutoCAD R12 `.dxf` file in millimetres and returns its `Path` |

---

## 📐 Mathematical & Engineering Equations

Every equation below is extracted directly from the current `leg_studio_v2/` implementation. Lengths are in $\text{mm}$ and angles in $\text{rad}$ unless explicitly noted.

### 1. Kinematics & Singularity Margins

Defined in [`core/kinematics.py`](leg_studio_v2/core/kinematics.py). Let motor pivots be $O_L = (x_{A}, y_{A})$, $O_R = (x_{B}, y_{B})$ with spacing $d = \|O_R - O_L\|_2$, proximal link length $a$, distal link length $b$, and target foot position $p = (x, y)$.

**Two-link inverse kinematics (`chain_knees`, outward working mode $\sigma = (\sigma_L, \sigma_R) = (-1, +1)$):**
For chain $i \in \{L, R\}$ with base $O_i$, vector $\Delta_i = p - O_i$, and distance $r_i = \|\Delta_i\|_2$:

$$\hat{u}_i = \frac{\Delta_i}{r_i}, \qquad \hat{n}_i = \begin{bmatrix} -\hat{u}_{i,y} \\ \hat{u}_{i,x} \end{bmatrix}$$

$$\ell_i = \frac{r_i^2 + a^2 - b^2}{2 r_i}, \qquad h_i = \sqrt{\max\!\left(0,\; a^2 - \ell_i^2\right)}$$

$$K_i = O_i + \ell_i \hat{u}_i + \sigma_i h_i \hat{n}_i, \qquad q_i = \operatorname{wrap}_{(-\pi,\pi]}\!\left(\operatorname{atan2}(K_{i,y} - O_{i,y},\; K_{i,x} - O_{i,x})\right)$$

**Forward kinematics (`forward_roots`):**
Given motor angles $q = (q_L, q_R)$, the knee positions are $K_L = O_L + a[\cos q_L, \sin q_L]^T$ and $K_R = O_R + a[\cos q_R, \sin q_R]^T$. With $\Delta_K = K_R - K_L$, $r_K = \|\Delta_K\|_2$, $\hat{u}_K = \Delta_K / r_K$, $\hat{n}_K = [-\hat{u}_{K,y}, \hat{u}_{K,x}]^T$, and midpoint $M_K = K_L + \frac{r_K}{2}\hat{u}_K$:

$$h_K = \sqrt{\max\!\left(0,\; b^2 - \left(\frac{r_K}{2}\right)^2\right)}, \qquad p_{\pm} = M_K \pm h_K \hat{n}_K$$

The assembly branch sign is selected by $\operatorname{sgn}\!\left((K_R - K_L) \times (p_{\text{target}} - K_L)\right)$ (zero cross product maps to $+1$).

**Differential Jacobian (`differential_matrices`) and Singularity Margins (`determinants_batch`, `margins_batch`):**
Define distal unit vectors $u_L = (p - K_L)/b$ and $u_R = (p - K_R)/b$, with angles $\phi_L = \operatorname{atan2}(u_{L,y}, u_{L,x})$ and $\phi_R = \operatorname{atan2}(u_{R,y}, u_{R,x})$. Differentiating the loop-closure constraints $\|p - K_i\|_2^2 = b^2$ gives:

$$A \dot{p} = B \dot{q}, \qquad A = \begin{bmatrix} u_L^T \\ u_R^T \end{bmatrix}, \qquad B = \begin{bmatrix} a \sin(\phi_L - q_L) & 0 \\ 0 & a \sin(\phi_R - q_R) \end{bmatrix}$$

where $\dot{p}$ is foot velocity ($\text{mm/s}$) and $\dot{q}$ is motor angular velocity ($\text{rad/s}$). The dimensionless Type-I (serial/inverse) and Type-II (parallel/direct) singularity margins and raw determinants are:

$$\mu_1 = \min\!\left(|\sin(\phi_L - q_L)|,\; |\sin(\phi_R - q_R)|\right), \qquad \mu_2 = |\det A| = |u_{L,x} u_{R,y} - u_{L,y} u_{R,x}|$$

$$\det B = a^2 \sin(\phi_L - q_L)\sin(\phi_R - q_R)$$

### 2. Adaptive Bounds & Dense-Feasible Optimization

Defined in [`core/types.py`](leg_studio_v2/core/types.py), [`core/evaluator.py`](leg_studio_v2/core/evaluator.py), and [`core/optimizer.py`](leg_studio_v2/core/optimizer.py).

**Adaptive link bounds (`compute_adaptive_link_bounds`):**
Given packaging box width $W$, height $H$ ($\text{mm}$), motor pivots $O_L, O_R$, and active paths $\{P_k\}$:

$$D_{\text{box}} = \sqrt{W^2 + H^2}, \qquad r_{\text{need}} = \max_{k,\, p \in P_k,\, O \in \{O_L, O_R\}} \|p - O\|_2$$

$$a_{\min} = b_{\min} = \max\!\left(5.0,\; \min\!\left(10.0,\; \operatorname{round}_3\!\left(0.05 \min(W, H)\right)\right)\right) \quad [\text{mm}]$$

$$a_{\max} = b_{\max} = \max\!\left(180.0,\; \operatorname{round}_1\!\left(\max\!\left(D_{\text{box}},\; 1.25\, r_{\text{need}}\right)\right)\right) \quad [\text{mm}]$$

**Dense reach lower bound & analytical reach cap (`_precompute_dense_reach_context`, `_analytical_reach_cap`):**
Using dense spacing $\Delta s_{\text{dense}} = \Delta s / f_{\text{dense}}$ (default $4.0 / 5.0 = 0.8\text{ mm}$), the optimizer precomputes the dense worst-case reach $r_{\max,\text{dense}}$ across all dense samples and both motors. With coarse-search buffered margin $\mu_{1,\text{req}} = \min(1.0,\; \mu_{1,\min} + \delta_\mu)$ ($\delta_\mu = 0.005$ by default), the maximum radius reachable while maintaining $\mu_1 \ge \mu_{1,\text{req}}$ is:

$$r_{\text{cap}}(a, b, \mu_{1,\text{req}}) = \sqrt{a^2 + b^2 + 2 a b \sqrt{\max\!\left(0,\; 1 - \mu_{1,\text{req}}^2\right)}} \quad [\text{mm}]$$

Any candidate with $r_{\text{cap}} < r_{\max,\text{dense}}$ or $a + b \le r_{\max,\text{dense}}$ incurs a pre-check shortfall penalty:

$$\Delta r = \max\!\left(\max(0,\, r_{\max,\text{dense}} - r_{\text{cap}}),\; \mathbb{I}[a+b \le r_{\max,\text{dense}}]\cdot (r_{\max,\text{dense}} - (a+b) + 10^{-6})\right)$$

$$P_{\text{precheck}} = \max(w_{\text{reach}}, 1000.0)\,\Delta r + P_{\text{extreme}}$$

where $P_{\text{extreme}}$ evaluates reach, mode, degeneracy, box-wall, margin, and knee-above-foot violations directly on the precomputed dense extreme-reach points.

**Coarse wall buffer (`_effective_coarse_wall_buffer_mm`):**
With requested buffer $\varepsilon_{\text{req}} = 0.25\text{ mm}$, box clearance interior span $S_{\text{int}} = \min(x_{\text{high}} - x_{\text{low}},\; y_{\text{high}} - y_{\min})$, and minimum fixed-point clearance $c_{\text{fixed}}$ across motors and path vertices:

$$\varepsilon_{\text{wall}} = \min\!\left(\max\!\left(\varepsilon_{\text{req}},\; 0.001 \min(W, H)\right),\; 0.25\, S_{\text{int}},\; 0.5\, c_{\text{fixed}}\right) \quad [\text{mm}]$$

(zero if $c_{\text{fixed}} \le 0$).

**Multi-path objective functions (`evaluate_paths`):**
Let total linkage length be $L_{\text{tot}} = 2(a + b)$ ($\text{mm}$), worst observed margins be $M = \min_k \mu_{1,\min}^{(k)} + \min_k \mu_{2,\min}^{(k)}$, and minimum knee-above-foot clearance be $c_{\text{knee}} = \min_k c_{\text{knee}}^{(k)}$ ($\text{mm}$). For strictly feasible designs:

$$J_{\text{minimize\_size}} = L_{\text{tot}}$$

$$J_{\text{balanced}} = L_{\text{tot}} - 50.0\, M - 0.1\,\min(c_{\text{knee}},\; 50.0)$$

$$J_{\text{maximize\_robustness}} = 0.25\, L_{\text{tot}} - 200.0\, M - \min(c_{\text{knee}},\; 50.0)$$

For infeasible designs, the penalty objective (with $L_{\max} = 2(a_{\max} + b_{\max})$) is:

$$J_{\text{penalty}} = L_{\max} + 1000.0 + \sum_{k \in \text{VIOLATION\_KEYS}} w_k V_k + 0.01\, L_{\text{tot}}$$

**Dense recovery, shrink polish, and cross-goal anchor:**
A candidate is accepted as verified only when both `report.strictly_feasible` and `verified.strictly_feasible` hold (zero violations on every key at exact unmodified user walls and thresholds). `_dense_feasibility_recovery` searches along failure-directed steps `(0.25, 0.5, 1.0, 2.0, 4.0, 8.0)` mm (plus `0.03 * max(a, b)` when `max(a, b) > 300 mm`), followed by bounded halving local search down to `0.1 mm` within `45` dense evaluations. `_dense_minimize_size_polish` shrinks $(a, b)$ along $\{(-0.5s,-0.5s), (-s,0), (0,-s), (-s,0.5s), (0.5s,-s)\}$ across $s \in (2.0, 1.0, 0.5, 0.25, 0.10)\text{ mm}$ (or $(8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.10)\text{ mm}$ from a cross-goal anchor) while maintaining strict coarse and dense feasibility.

### 3. Violations Magnitude Definitions

Defined in [`core/evaluator.py`](leg_studio_v2/core/evaluator.py) (`evaluate_at_spacing`, `extract_violation_details`, `VIOLATION_UNITS`). Let $N$ be the number of resampled frames, $\text{TOL} = 10^{-9}\text{ mm}$, and $\mathcal{V}$ be the set of kinematically valid frames.

| Key | Internal Violation Sum $V_k$ (`report.violations[key]`) | Default Weight $w_k$ | Display Unit (`VIOLATION_UNITS`) |
| --- | --- | --- | --- |
| `reach` | $\displaystyle\sum_{i=1}^{N}\sum_{s \in \{L,R\}} \Big[\max(0,\, r_{s,i} - (a+b) - \text{TOL}) + \max(0,\, |a-b| - r_{s,i} - \text{TOL})\Big]$ | `1000.0` | `mm` |
| `margin` | $\displaystyle\sum_{i \in \mathcal{V}} \Big[\max(0,\, \mu_{1,\min} - \mu_{1,i}) + \max(0,\, \mu_{2,\min} - \mu_{2,i})\Big] + N_{\text{degen}}(\mu_{1,\min} + \mu_{2,\min})$ | `1000.0` | dimensionless (`""`) |
| `box_wall` | $\displaystyle\sum_{j \in \text{finite joints}} \max\!\left(0,\, x_{\text{low}} - x_j,\, x_j - x_{\text{high}},\, y_{\text{low}} - y_j,\, y_j - y_{\text{high}}\right)$ across $\{O_L, O_R, K_L, K_R, p\}$ | `1000.0` | `mm` |
| `knee_above_foot` | $\displaystyle\sum_{i \in \mathcal{V}} \max\!\left(0,\; 10^{-6} - \min(K_{L,i,y} - p_{i,y},\; K_{R,i,y} - p_{i,y})\right)$ | `1000.0` | `mm` |
| `continuity` | $\displaystyle\sum_{\text{adj } (i, i+1) \subset \mathcal{V}} \max\!\left(0,\, \|\Delta q_{i+1,i}\|_\infty - \Delta q_{\max}\right) + \max\!\left(0,\, \|\Delta q_{0,N-1}\|_\infty - \Delta q_{\max}\right)$ (stored in $\text{rad}$; converted to $\text{deg}$ in `ViolationDetail`) | `500.0` | `deg` |
| `limits` | $\displaystyle\sum_{i \in \mathcal{V}} \sum_{s \in \{L,R\}} \Big[\max(0,\, q_{\text{low}} - q_{s,i}) + \max(0,\, q_{s,i} - q_{\text{high}})\Big]$ when `joint_limits_rad` is set (stored in $\text{rad}$; converted to $\text{deg}$ in `ViolationDetail`) | `100.0` | `deg` |
| `residual` | $\displaystyle\sum_{i \in \mathcal{V}} \Big[\max(0,\, \|p_{\text{FK},i} - p_i\|_2 - \epsilon_{\text{FK}}) + \max(0,\, \max_{s\in\{L,R\}}|\|p_{\text{FK},i} - K_{s,i}\|_2 - b| - \epsilon_{\text{loop}})\Big]$ | `1000.0` | `mm` |
| `bounds` | $\max(0, a_{\min} - a) + \max(0, a - a_{\max}) + \max(0, b_{\min} - b) + \max(0, b - b_{\max})$ | `1000.0` | `mm` |
| `degenerate` | Count of frames with coincident IK circles or coincident FK knees (or `1.0` if resampled count is 0) | `1000.0` | `frames` |
| `mode` | Count of tangent frames where outward branch $\sigma_s = -1$ has no root | `10.0` | `frames` |

### 4. Quasi-Static Motor Torque, Speed & Capability Utilization

Defined in [`engineering/structural.py`](leg_studio_v2/engineering/structural.py) (`quasi_static_path`), [`engineering/motor_control.py`](leg_studio_v2/engineering/motor_control.py) (`generate_motor_profile`), and [`comparison.py`](leg_studio_v2/comparison.py) (`compute_motor_headroom_metrics`).

**Quasi-static motor torque ($\text{N}\cdot\text{m}$):**
Let $J = 10^{-3} A^{-1} B$ be the foot Jacobian in $\text{m/rad}$ (converting $\text{mm}$ to $\text{m}$). Under a vertical upward ground reaction force $F_{\text{grf}} = [0,\; F_{\text{foot}}]^T$ ($\text{N}$) acting on the foot:

$$\tau = -J^T F_{\text{grf}} = -10^{-3} B^T A^{-T} \begin{bmatrix} 0 \\ F_{\text{foot}} \end{bmatrix} \quad [\text{N}\cdot\text{m}]$$

**Periodic velocity, RPM, direction, and RMS torque (`generate_motor_profile`):**
For cycle period $T$ ($\text{s}$), sample rate $f_s$ ($\text{Hz}$), $M = \max(4, \operatorname{round}(T f_s))$, and step $\Delta t = T / M$:

$$\dot{q}_i = \frac{q_{(i+1)\bmod M} - q_{(i-1)\bmod M}}{2\Delta t} \quad [\text{rad/s}], \qquad \text{RPM}_i = \dot{q}_i \cdot \frac{60}{2\pi}$$

$$\text{dir}_i = \begin{cases} \text{CCW} & \dot{q}_i > 10^{-9}\text{ rad/s} \\ \text{CW} & \dot{q}_i < -10^{-9}\text{ rad/s} \\ \text{HOLD} & |\dot{q}_i| \le 10^{-9}\text{ rad/s} \end{cases}, \qquad \tau_{\text{RMS},m} = \sqrt{\frac{1}{M}\sum_{i=0}^{M-1} \tau_{i,m}^2} \quad [\text{N}\cdot\text{m}]$$

**Motor capability utilization & headroom (`compute_motor_headroom_metrics`, Design Comparison Tab 6):**
Let $\tau_{\text{req}} = \max(\tau_{\text{peak},A}, \tau_{\text{peak},B})$ ($\text{N}\cdot\text{m}$) and $\omega_{\text{req}} = \max(\text{RPM}_{\text{peak},A}, \text{RPM}_{\text{peak},B})$ ($\text{RPM}$). Given selected motor rated peak torque $\tau_{\text{rated}} > 0$ and max speed $\omega_{\max} > 0$:

$$\text{Torque Utilization (\%)} = 100 \cdot \frac{\tau_{\text{req}}}{\tau_{\text{rated}}}, \qquad \text{Torque Headroom} = \frac{\tau_{\text{rated}}}{\tau_{\text{req}}} \quad [\times]$$

$$\text{Speed Utilization (\%)} = 100 \cdot \frac{\omega_{\text{req}}}{\omega_{\max}}, \qquad \text{Speed Headroom} = \omega_{\max} - \omega_{\text{req}} \quad [\text{RPM}]$$

### 5. Coupled Structural Sizing (`w`, `t`) & Fastener Selection (`M2`–`M8`)

Defined in [`engineering/structural.py`](leg_studio_v2/engineering/structural.py). Design load is $F_{\text{landing}} = F_{\text{stance}} \cdot m_{\text{land}}$ where $F_{\text{stance}} = \text{load.design\_load\_n}$ and $m_{\text{land}} = \text{load.landing\_multiplier}$ (default `2.0`).

**Proportional width & fastener edge-distance constraint (`adaptive_link_width_mm`, `min_link_width_for_fastener`):**
With mean link length $\bar{L} = \frac{1}{2}(a + b)$, pin/bore diameter $d_{\text{pin}}$, and bearing outer diameter $D_{\text{od}}$ (default $d_{\text{pin}} + 3.0\text{ mm}$):

$$w_{\text{base}} = \operatorname{round}_{0.5}\!\left(\operatorname{clip}(0.174\,\bar{L},\; 6.0,\; 40.0)\right), \qquad t_{\text{boss}} = \max(1.5,\; 0.7\,d_{\text{pin}})$$

$$w_{\min}(d_{\text{pin}}, D_{\text{od}}) = \operatorname{ceil}_{0.5}\!\left(\max(2.5\,d_{\text{pin}},\; D_{\text{od}} + 2\,t_{\text{boss}})\right), \qquad w = \max(w_{\text{base}},\; w_{\min})$$

If `auto_width` and `auto_thickness` are both enabled and $t$ exceeds $200.0\text{ mm}$, $w$ is widened in $2.0\text{ mm}$ steps up to $60.0\text{ mm}$.

**Axial link forces (`quasi_static_path`):**
With unit vectors from foot to knees $\hat{e}_L = (K_L - p)/b$, $\hat{e}_R = (K_R - p)/b$ and proximal unit vectors $\hat{c}_s = [\cos q_s, \sin q_s]^T$:

$$\begin{bmatrix} \hat{e}_L & \hat{e}_R \end{bmatrix} \begin{bmatrix} F_{b,L} \\ F_{b,R} \end{bmatrix} = -F_{\text{grf}}, \qquad F_{a,s} = -F_{b,s}\,(\hat{e}_s \cdot \hat{c}_s) \quad (s \in \{L, R\})$$

Positive values indicate tension; negative values indicate compression. Let $T_a = \max(0, \max F_a)$, $T_b = \max(0, \max F_b)$, $C_a = \max(0, -\min F_a)$, $C_b = \max(0, -\min F_b)$, and $F_{\max} = \max |F_b|$ ($\text{N}$).

**Stress, buckling, and safety factor equations (`_safety_metrics`, solid link $w_p = 0$):**
With material tensile yield $S_y$, compressive strength $S_c$, shear strength $S_s$, Young's modulus $E$ ($\text{MPa} = \text{N/mm}^2$), steel pin shear strength $S_{\text{pin}}$ (default `250.0 MPa`), link width $w$, thickness $t$, bore $d_{\text{pin}}$, and tear-out ligament $\ell_{\text{lig}} = (w - d_{\text{pin}})/2$:

- **Net-section tension:** $A_{\text{net}} = (w - d_{\text{pin}})\,t$, $\;\sigma_t = \dfrac{T}{A_{\text{net}}}$, $\;\text{SF}_{\text{tension}} = \min\!\left(\dfrac{S_y A_{\text{net},a}}{T_a},\; \dfrac{S_y A_{\text{net},b}}{T_b}\right)$
- **Compression yield:** $A = w\,t$, $\;\text{SF}_{\text{comp}} = \min\!\left(\dfrac{S_c A_a}{C_a},\; \dfrac{S_c A_b}{C_b}\right)$
- **Hole bearing:** $\sigma_b = \dfrac{F_{\max}}{d_{\text{pin}}\, t}$, $\;\text{SF}_{\text{bearing}} = \dfrac{S_c\, d_{\text{pin}}\, t}{F_{\max}}$
- **Tear-out shear:** $\tau_{\text{tear}} = \dfrac{F_{\max}}{2\, t\, \ell_{\text{lig}}}$, $\;\text{SF}_{\text{tear}} = \dfrac{S_s \cdot 2\, t\, \ell_{\text{lig}}}{F_{\max}}$
- **Single-shear steel pin:** $A_{\text{pin}} = \dfrac{\pi d_{\text{pin}}^2}{4}$, $\;\tau_{\text{pin}} = \dfrac{F_{\max}}{A_{\text{pin}}}$, $\;\text{SF}_{\text{pin}} = \dfrac{S_{\text{pin}}\, A_{\text{pin}}}{F_{\max}}$
- **Pinned-end Euler buckling ($K = 1$):**

$$I = \frac{\min(w t^3,\; t w^3)}{12} \quad [\text{mm}^4], \qquad P_{\text{cr},L} = \frac{\pi^2 E I}{(K L)^2} = \frac{\pi^2 E I}{L^2} \quad [\text{N}], \qquad \text{SF}_{\text{buck},L} = \frac{P_{\text{cr},L}}{C_L} \quad (L \in \{a, b\})$$

- **Cantilevered proximal combined in-plane bending + axial stress:**

$$Z_z = \frac{t w^2}{6} \quad [\text{mm}^3], \qquad \sigma_{\text{bend}} = \frac{10^3\,|\tau|}{Z_z} \quad [\text{MPa}], \qquad \sigma_{\text{ax},a} = \frac{F_a}{A_a}$$

$$\sigma_{a,\text{tens}} = \max(0,\; \max(\sigma_{\text{bend}} + \sigma_{\text{ax},a})), \qquad \sigma_{a,\text{comp}} = \max(0,\; \max(\sigma_{\text{bend}} - \sigma_{\text{ax},a}))$$

$$\text{SF}_{\text{bend},a} = \min\!\left(\frac{S_y}{\sigma_{a,\text{tens}}},\; \frac{S_c}{\sigma_{a,\text{comp}}}\right)$$

- **Overall safety factor & load capacities:**

$$\text{SF}_{\min} = \min\!\left(\text{SF}_{\text{tension}},\; \text{SF}_{\text{comp}},\; \text{SF}_{\text{pin}},\; \text{SF}_{\text{bearing}},\; \text{SF}_{\text{tear}},\; \text{SF}_{\text{buck},a},\; \text{SF}_{\text{buck},b},\; \text{SF}_{\text{bend},a}\right)$$

$$F_{\text{cap,stance}} = \frac{F_{\text{landing}}\,\text{SF}_{\min}}{m_{\text{land}}}, \qquad F_{\text{cap,landing}} = F_{\text{cap,stance}}\, m_{\text{land}} = F_{\text{landing}}\,\text{SF}_{\min}$$

**Scale-adaptive metric fastener selection (`select_metric_fastener`, `M2`–`M8`):**
For `requested_size="Auto"`, candidates in `METRIC_FASTENER_TABLE` are filtered to width-compatible sizes satisfying both $d_{\text{pin}} \le 0.40\,w$ and $D_{\text{od}} + 2\max(1.5,\; 0.7\,d_{\text{pin}}) \le w$ (falling back to `M2` if none fit). Among compatible fasteners with $d_{\text{pin}} \ge \min(6.0,\; 0.16\,w)$ (or the largest compatible size), the smallest fastener satisfying $\text{SF}_{\text{pin}} = S_{\text{pin}} A_{\text{pin}} / F_{\max} \ge \text{SF}_{\text{target}}$ is selected (otherwise the largest compatible size).

| Size | Pin $\varnothing\,d_{\text{pin}}$ (mm) | Bearing | Bearing OD $D_{\text{od}}$ (mm) | Bearing Width (mm) | Nut Height (mm) | Single-Shear Area $A_{\text{pin}}$ ($\text{mm}^2$) |
| --- | --- | --- | --- | --- | --- | --- |
| `M2` | `2.0` | `682` | `5.0` | `2.3` | `1.6` | `3.142` |
| `M3` | `3.0` | `683` | `7.0` | `2.0` | `2.4` | `7.069` |
| `M4` | `4.0` | `684` | `9.0` | `2.5` | `3.2` | `12.566` |
| `M5` | `5.0` | `685` | `11.0` | `3.0` | `4.0` | `19.635` |
| `M6` | `6.0` | `686` | `13.0` | `3.5` | `5.0` | `28.274` |
| `M8` | `8.0` | `688` | `16.0` | `4.0` | `6.5` | `50.265` |

### 6. Lightweight Pocket Cutout Equations

Defined in [`engineering/structural.py`](leg_studio_v2/engineering/structural.py) (`compute_max_pocket`, `_narrow_pocket`, `_safety_metrics`, `_link_mass`) and meshed in [`engineering/stl_export.py`](leg_studio_v2/engineering/stl_export.py) / [`cad_export.py`](leg_studio_v2/cad_export.py).

**Eligibility (`compute_max_pocket`):**
A link of center-to-center length $L$ and width $w$ is eligible only if:

$$w \ge 12.0\text{ mm} \quad \text{and} \quad L \ge 3.5\,w$$

**Obround/stadium slot geometry, rib wall, and end-boss clearance:**

$$t_{\text{rib,min}} = \max(2.5,\; 0.22\,w), \qquad w_{\text{slot}} = \left\lfloor 2(w - 2\,t_{\text{rib,min}}) \right\rfloor / 2 \quad [\text{mm}]$$

$$c_{\text{boss}} = \max(1.5\,d_{\text{pin}},\; 0.5\,w), \qquad L_{\text{slot}} = L - 2\,c_{\text{boss}} \quad [\text{mm}]$$

If $L_{\text{slot}} \le w_{\text{slot}} + 1.0\text{ mm}$, $w_{\text{slot}}$ is capped to $\lfloor 2(L_{\text{slot}} - 1.0)\rfloor / 2$. The pocket is skipped if $w_{\text{slot}} < 2.0\text{ mm}$. Actual rib thickness is $t_{\text{rib}} = \frac{1}{2}(w - w_{\text{slot}})$, straight segment length is $L_{\text{straight}} = \max(0,\; L_{\text{slot}} - w_{\text{slot}})$, and removed planform area is:

$$A_{\text{pocket}} = L_{\text{straight}}\,w_{\text{slot}} + \pi\left(\frac{w_{\text{slot}}}{2}\right)^2 \quad [\text{mm}^2]$$

**Reduced section properties (`_safety_metrics` with pocket width $w_p \in \{w_{p,a}, w_{p,b}\}$):**

$$A_{\text{gross,p}} = (w - w_p)\,t, \qquad A_{\text{net,p}} = \min(w - d_{\text{pin}},\; w - w_p)\,t$$

$$I_{\text{net}} = \frac{1}{12}\min\!\Big(\underbrace{(w - w_p)\,t^3}_{\text{out-of-plane}},\; \underbrace{t(w^3 - w_p^3)}_{\text{in-plane}}\Big) \quad [\text{mm}^4], \qquad Z_{z,\text{net}} = \frac{t(w^3 - w_{p,a}^3)}{6\,w} \quad [\text{mm}^3]$$

**Automatic SF-preserving narrowing/skipping (`analyze_structure`):**
Starting from `compute_max_pocket` on links $a$ and $b$, if the solid link already satisfies $\text{SF}_{\min} \ge \text{SF}_{\text{target}}$ but the pocketed link drops below $\text{SF}_{\text{target}}$, the governing link's $w_{\text{slot}}$ is narrowed in $0.5\text{ mm}$ steps (`_narrow_pocket`) until $\text{SF}_{\min} \ge \text{SF}_{\text{target}}$ or $w_{\text{slot}} < 2.0\text{ mm}$ (in which case that link's cutout is skipped with status `"Cutout skipped to preserve SF"`).

**Link mass & `% mass saved` (`_link_mass`):**
For two proximal links ($a$) and two distal links ($b$) of material density $\rho$ ($\text{kg/m}^3$):

$$A_{\text{link},L} = L\,w + \pi\left(\frac{w}{2}\right)^2 - 2\pi\left(\frac{d_{\text{pin}}}{2}\right)^2 - A_{\text{pocket},L} \quad [\text{mm}^2] \qquad (L \in \{a, b\})$$

$$m = 2\,(A_{\text{link},a} + A_{\text{link},b})\,t\,\rho \cdot 10^{-6} \quad [\text{g}], \qquad \text{\% Mass Saved} = 100 \cdot \frac{m_{\text{solid}} - m_{\text{pocket}}}{m_{\text{solid}}}$$

The engineering geometry is also used by STL export. The OpenGL module performs finer display-only cylinder tessellation and never mutates these source arrays.

---

## 🖥️ UI API

### `ui/app.py`

`ElidingToolBox` extends `QToolBox` with `addItem(page,title)`, `fullItemText(index)`, `refresh_headers()`, and resize/show handlers. It preserves full titles in tooltips while deriving header height/elision from font metrics.

`OptimizeWorker(paths,config,initial,**kwargs)` is a `QObject` moved to a `QThread`. Its slot `run()` calls `optimize_three_goals` and emits `finished(results)` or `failed(message)`; `progress` forwards optimizer status.

`LegStudioWindow(demo_mode=False)` builds the complete 6-tab application (`Design & Motion`, `Margins`, `Violations`, `Measurements & Multi-Speed`, `3D Assembly & Export`, `Design Comparison`) and loads the editable libraries. Level 3 structural/motor/tolerance controls use a 60 ms single-shot debounce timer (`_level3_refresh_timer`) that invalidates stale caches immediately and recomputes live (`flush_pending_level3_refresh()` runs queued updates synchronously before exports/snapshots). Its supported application-facing methods are:

| Method | Purpose/output |
| --- | --- |
| `set_theme(theme)` | Apply/save theme, recolor plots/assembly/comparison tab, preserve engineering state |
| `set_main_sidebar_visible(visible)` | Show/hide the main left configuration sidebar (auto-hidden when entering Tab 6 Design Comparison) |
| `checked_path_indices()`, `checked_paths()` | Sorted checked optimization selection |
| `add_preset_path()`, `remove_selected_path()` | Edit path list and invalidate stale results |
| `design_draw_toggled(enabled)` | Compatibility selector for freehand/view mode |
| `flush_pending_level3_refresh()` | Synchronously execute any queued 60 ms debounced Level 3 structural/motor refresh |
| `selected_motor()` | Catalog/no-selection/custom `MotorSelection` from widgets |
| `current_project()` | Build `ProjectState` (including enriched `comparison_snapshot`) from current controls and optimized link values |
| `wall_margin_mm_value()` | Clamp margin to valid box geometry |
| `refresh_design(*_args)` | Central nonthreaded evaluation and UI/simulator refresh |
| `optimization_running` | Whether a worker thread is active |
| `run_optimization()`, `cancel_optimization()` | Validate selection, launch threaded three-goal optimization, or trigger cooperative cancellation |
| `present_results()` | Publish results to goal controls, diagnostics, engineering, and canvas |
| `set_view_mode(mode)` | Static/animation display and timer state |
| `design_pose_changed(value)` | Scrub canvas and synchronize animation phase |
| `export_motor_profiles(directory)` | Generate active Walk/Preview profiles; return export dictionary |
| `export_printable_links(directory)` | Return `link_a`, `link_b`, and `assembly_preview` paths |
| `export_cad_file(destination, *, fmt, scope, include_fasteners)` | Export multi-part `.STEP`, separate `.STL` ZIP/folder, or merged `.STL` via `cad_export.export_cad` |
| `export_solidworks_sketch_file(destination, *, scope, simplify_tolerance_mm, include_references)` | Export layered AutoCAD R12 `.DXF` 2D sketch via `solidworks_sketch.export_path_dxf` |
| `export_project(destination)` | Write current strict project JSON |
| `load_project_file(source)` | Restore controls/summaries, clear active full reports, refresh design |
| `load_demo_preset(key)`, `load_current_demo_prerun()` | Load a `--demo` showcase preset or hydrate its pre-run results |
| Dialog methods | `export_motor_dialog`, `export_stl_dialog`, `export_solidworks_sketch_dialog`, `save_project_dialog`, `load_project_dialog`, `import_path_dialog`, `export_path_dialog` |

Private slots implement path/motor editing, result invalidation, goal visibility, animation timing, Violations "Jump to Worst Frame" (`_jump_to_violation_frame`), debounced Level 3 engineering refresh, and worker cleanup. Their exact signatures and internal callers are listed in [API_REFERENCE.md](API_REFERENCE.md).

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

`MotorAngleDial(title, angle_symbol, accent_hex, parent=None)` is a lightweight `QPainter` circular rotary angle dial widget displaying cardinal ticks (`0°`, `90°`, `180°`, `-90°`), a shaded angular sweep sector `[sweep_min_deg, sweep_max_deg]`, a live angle needle, and a `CW`/`CCW`/`HOLD` direction cue (`set_sweep()`, `set_state()`, `clear()`).

`MotorTelemetryPanel` owns live Motor A/B `MotorAngleDial` widgets, speed/torque cards, and waveforms.

- `set_profiles(profiles,motor)` stores profiles and motor selection.
- `set_profile(index)` rebuilds plots/cursors/summaries, updates both dials' sweep arcs, or displays inactive state.
- `update_frame(index,report=None,*,redraw=True)` updates time, joint angles, RPM, torque, direction badges, live dial needles, and cursors. `redraw=False` avoids waveform repaint.

`AssemblySimulatorPanel(assembly_view=None)` combines an `AssemblyView`, telemetry, speed/pose controls, camera preset buttons (`Isometric 3D`, `Front (X-Y)`, `Side Z-Stack (Y-Z)`), a `Fit / Reset Camera` button (wired to `assembly_view.reset_camera`, resetting both orbit angles to Isometric 3D and zoom/pan fit), and a 33 ms playback timer. `current_profile` and `frame_count` expose active data.

- `clear()` clears through `set_data`.
- `set_data(params,path,path_report,profiles,manufacturing,structural,motor)` installs a new design while retaining play state/speed/fractional phase where possible.
- `refresh_geometry(rebuild=False,*,force_telemetry=False)` rebuilds only when requested; otherwise performs rigid pose updates and throttles waveform repaints independently of text/slider updates.

### `ui/panels.py`

- `MarginsPanel.set_results(results,selected_goal,eval_config=None)` and `update_plot()` display dense singularity margins and packaging summaries.
- `ViolationsPanel` shares the result API and provides: (1) a per-term violation bar chart (`layout="none"`, fixed `subplots_adjust` with generous bottom margin `0.28` and `rotation=34`, `ha="right"`, `rotation_mode="anchor"` tick labels so `VIOLATION_KEYS` never overlap), (2) a units & definitions legend (`_LEGEND_TEXT`), (3) a 5-column worst-frame diagnostic table (`Violation Type`, `Max Magnitude`, `Failed Frames`, `Worst Frame #`, `Foot Point (x, y) mm`) backed by `extract_violation_details()`, (4) a fixed-geometry 2D Violation Pose Snapshot (`layout="none"`, `subplots_adjust`, 52%/44% horizontal split, `ax_pose` alias, explicit equal-aspect `(xlim, ylim)` from `_compute_pose_bounds()` with `set_aspect("equal", adjustable="box")` so repeated goal/path switches never shrink or explode axes, plus a clipped axes-coordinate corner badge), (5) an interactive failed-frame stepper above the pose plot (`Prev Failed`, `Next Failed`, status readout) backed by `extract_failed_frames()`, where clicking a summary table row filters the stepper to that violation type and jumps to its worst frame, valid-IK failures highlight violating joints/foot in red, unreachable `reach` frames plot a red `×` with dashed limiting reach circle(s) ($a+b$ or $|a-b|$) and a faded dashed nearest valid pose, and `"Show Worst Frame in Design & Motion"` (or table row double-click) emits `jump_to_frame_requested(goal, path_name, frame_index)` for the currently inspected failed frame, and (6) a 1-click `"Export Failed Frames (.csv)"` button (`export_failed_frames_to_csv()` → `export_failed_frames_csv()`, disabled when 0 failed frames).
- `DiagnosticsPanel` is a compatibility alias of `MarginsPanel`.
- `MeasurementsPanel.set_data(result,structural,profiles)` populates physical/tolerance/force/safety/speed tables (including coupled width, fastener size, proximal bending, and pocket savings); `update_loop()` redraws selected torque-speed curves.
- `format_buckling_sf(peak_compression_n,buckling_sf)` returns `N/A (no compression)`, `> 1000`, or three-decimal text.
- `CADExportDialog` lets the user select scope (`Full Z-stacked assembly` vs `Links only`), format (`STEP (.step)`, `Separate STL Parts (.zip)`, `Merged STL (.stl)`), optional fasteners checkbox, and an optional `"Also export SolidWorks path sketch (.dxf)"` companion checkbox.
- `SolidWorksSketchExportDialog` configures `.dxf` path scope (`Selected path` vs `All checked paths`), Ramer–Douglas–Peucker curve detail (`Simplified 0.25 mm`, `Coarse 0.75 mm`, `Exact`), and reference geometry (`Motors A/B`, `Ground y=0`, `Packaging Box`).
- `ExportPanel` owns capacity/BOM/Z-stack widgets, export signals (`motor_export_requested`, `stl_export_requested`, `sketch_export_requested`, `project_export_requested`), and the assembly simulator. `set_structural(report)` populates values (including pocket status and `% mass saved`); `clear_structural()` resets them. Automation aliases expose assembly, telemetry, playback, speed, pose, and timer controls.

### `comparison.py` & `comparison_tab.py` (Tab 6 — Design Comparison)

`comparison.py` defines the Qt-free snapshot, trajectory cache, motor capability/headroom metrics, legacy/enriched JSON loader, and CSV exporter:

- `CachedTrajectory` precomputes 2D pose samples along a design's active closed path; `ComparisonDesign` stores one frozen design (`design_id`, `label`, `source`, `snapshot`, `trajectory`).
- `evaluate_motor_limit_status(...)` returns `(within_motor_limits, status_text)` (`"PASS"`, `"EXCEEDS TORQUE"`, `"EXCEEDS RPM"`, `"EXCEEDS TORQUE & RPM"`, `"No Motor Selected"`, `"Limits N/A"`).
- `compute_motor_headroom_metrics(...)` computes `peak_torque_utilization_pct`, `torque_headroom_x`, `peak_speed_utilization_pct`, and `speed_headroom_rpm` (see [Quasi-Static Motor Torque, Speed & Capability Utilization](#4-quasi-static-motor-torque-speed--capability-utilization)).
- `build_comparison_snapshot(...)`, `build_snapshot_from_window(window, *, compute_missing=False)`, `capture_current_design_for_comparison(window)`, and `load_design_for_comparison(json_path)` produce/load enriched project snapshots.
- `COMPARISON_ROW_SPECS` defines the comparison table rows; `export_comparison_csv(designs, destination)` writes the side-by-side comparison table to CSV.

`comparison_tab.py` implements Tab 6 (`MAX_COMPARED_DESIGNS = 4`, `PLAYBACK_INTERVAL_MS = 50`):

- `ComparisonCanvas2D`: adaptive `1×1` (1 design), `1×2` (2 designs), or `2×2` (3–4 designs) Matplotlib split-screen with persistent artists, synchronized playback (`set_progress`, `set_playing`), dimension overlays (`set_show_dimensions`), and theme support (`retheme`).
- `DesignComparisonTab`: manages up to 4 checked designs, a `"Show/Hide Sidebar"` toggle synchronized with `LegStudioWindow`'s auto-hiding main sidebar, synchronized 2D playback controls, difference highlighting, a `"Show Differences Only"` table filter, and CSV export (`export_csv_to_path`).

### `ui/demo.py` & `demo_presets/`

`ui/demo.py` provides `DemoPreset`, `DEMO_PRESETS` (Acts 1, 2, 2B, 3, 4, and 5), and `hydrate_prerun_results(project)` for instant `--demo` mode showcase loading. `demo_presets/build_demo_presets.py` builds the bundled JSON presets.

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
| `reset_view(reset_orbit=False)` | Fit current geometry/path at current orbit, or reset orbit to Isometric 3D when `reset_orbit=True` |
| `reset_camera()` | Reset both orbit angles (to Isometric 3D) and zoom/pan fit; bound to `Fit / Reset Camera` |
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
| `scripts/generate_api_reference.py` | `generate_reference(package_root)` / `main()` regenerates the AST callable index in [`API_REFERENCE.md`](API_REFERENCE.md) |
| `scripts/prepare_motor_catalog.py` | `main()` migrates repository-level V1 catalog data into V2; maintenance only, never normal runtime |
| `scripts/verify_prompt6_visual.py` | Import-time offscreen workflow producing design/optimized/margins/violations PNGs; not import-safe as a library |
| `scripts/verify_cross_platform_ui.py` | Import-time UI capture workflow; `--native`, `--theme`, `--output`; helper `settle(app)` and `grab(widget,destination)` |
| `scripts/verify_followup_3d.py` | `main()`; `--output`, `--seconds`, `--skip-performance`; native orbit/camera/FPS checks |
| `scripts/verify_opengl_occlusion.py` | `main()`; `--output`, `--pose=12`; native fixed-pose Light/Dark screenshots plus GL/mesh manifest and startup log |
| `scripts/verify_telemetry_playback.py` | Native playback and telemetry synchronization verification |
| `scripts/verify_z_stack.py` | Physical three-layer Z-stack geometry and clearance verification |

Do not import the two top-level visual scripts for reusable computations; they execute workflows and create files.

### Runtime data files

- `data/materials.json`: default material and strength/modulus/density mappings.
- `data/motor_catalog.csv`: normalized model/id/kV/diameter/size/torque/speed fields.
- `data/hardware_library.json`: metric screws (`M2`–`M8`, ISO 8.8 / A2-70 steel shear strength `250 MPa`), matching nuts, bearings (`682`–`688`, `608`), spacers, and mounting plates (`3/5/8 mm`).

Restart the application after editing libraries.

### Generated artifacts

| Artifact | Producer | Notes |
| --- | --- | --- |
| `motor_control_<speed>.csv/.json` | `export_motor_control` | Angles, velocity, RPM, direction, torque, requirements |
| `multi_speed_summary.json` | `export_motor_control` | Cross-speed summary |
| `five_bar_leg_assembly.step` / `five_bar_leg_links.step` | `export_step_assembly` / `export_cad` | Analytical B-Rep multi-part STEP (AP214) in mm for SolidWorks (requires CadQuery) |
| `*_stl_parts.zip` or `01_<part>.stl` folder | `export_stl_separate` / `export_cad` | Numbered per-part watertight STLs (full Z-stacked assembly or links only, with pockets) |
| `five_bar_leg_assembly.stl` / `five_bar_leg_links.stl` | `export_stl_merged` / `export_cad` | Single merged binary/ASCII STL |
| `link_a.stl`, `link_b.stl` | `export_link_stls` | Individually printable validated dogbones (with optional obround pockets) |
| `assembly_preview.stl` | `export_assembly_preview` | Current assembled pose in mm |
| `<path>.dxf` / `target_paths.dxf` | `export_path_dxf` | Layered AutoCAD R12 (`AC1009`) 2D sketch in mm (`TARGET_PATH`, `GROUND_Y0`, `MOTORS_AB`, `PACKAGING_BOX`) for SolidWorks |
| `comparison.csv` | `export_comparison_csv` | Side-by-side Design Comparison table export from Tab 6 |
| `failed_frames_<goal>_<path>[_<type>].csv` | `export_failed_frames_csv` / `ViolationsPanel.export_failed_frames_to_csv` | UTF-8 failing-frames-only quantitative report (`FAILED_FRAME_CSV_COLUMNS`; empty fields for unavailable metrics on unreachable frames) |
| `project.json` | `save_project` | Strict V2 schema, optimization summaries, and optional `comparison_snapshot` |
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

_Last updated on 2026-12-11 to document adaptive link bounds, dense-feasible optimization repair/polish, Violations worst-frame diagnostics, coupled $(w, t)$ structural sizing, `M2`–`M8` metric fastener selection, lightweight obround pocket cutouts, live Motor A/B rotary dials, Design Comparison (Tab 6), multi-part STEP/STL & AutoCAD R12 DXF SolidWorks exports, `--demo` mode, and the complete Mathematical & Engineering Equations reference._

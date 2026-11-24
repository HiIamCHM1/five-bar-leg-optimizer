# Five-Bar Robotic Leg Optimizer & Lab — How It Works

The application has a headless numerical core and a PySide6 desktop shell. Link dimensions and positions are in millimetres; core joint angles are in radians and GUI angle fields are in degrees. The headless evaluators and optimizers do not import Qt.

For the original conceptual guide and worked equations, see [How It Works v4.1](<HOW_IT_WORKS.md_—_Five-Bar_Robotic_Leg_Optimizer_&_Lab_(v4.1).docx>). For a symbol-level source map, see [MOC.md](MOC.md).

## Evaluation and optimization engines

`MainWindow.analyze()` selects the engine in this order:

1. **Extended** when asymmetric links, a toe, the knee ground guard, or Path B is active.
2. **Packaged** when Packaging mode supplies a box and motor mount.
3. **Core** for the ordinary symmetric five-bar design.

The extended optimizer supports three objective goals: `size`, `balanced`, and `robust`. Packaging evaluation transforms box-frame targets into chassis coordinates, evaluates the mechanism, and transforms tracked geometry back for envelope reporting.

## Canvas motor placement

The **Canvas editor** retains **Place Motors (Drag A / B)** and also offers **Click 2 Points (Place A -> B)**. The two-click mode works with or without Packaging mode.

1. The first left click stores a pending Motor A. With Packaging active, the point is clamped to the safe inner box `[c, W-c] x [c, H-c]`; without Packaging, the canvas coordinates are retained. A preview marker and dashed rubber-band line follow the cursor.
2. The second left click applies the same placement rule and validates Motor B. A spacing below 10 mm is rejected without changing the committed motor coordinates, and Motor A stays pending for another attempt.
3. A valid pair is written to all four motor spinboxes as one operation. **Slide motor B** and **Keep A-B horizontal** are unchecked so optimization keeps the clicked placement fixed. Both controls remain available if the user wants to override that choice.
4. The preview is cleared and the ordinary debounced live analysis is requested.

**Escape** cancels a pending first click. Switching canvas modes does the same. A pending Motor A is only a preview: it does not change the spinboxes until Motor B is accepted.

## One Optimize button, three extended goals

The GUI **Optimize** button always uses the extended engine, even when the advanced controls are off, and creates one `OptimizeWorker` with `all_three_goals=True`. The worker calls `optimize_extended_design()` sequentially in this order:

1. **Minimize Size** (`size`)
2. **Balanced** (`balanced`)
3. **Maximize Robustness** (`robust`)

Before each call, the worker emits `progress(str)`, which updates the sidebar status with `Optimizing N/3: ...`. The finished signal carries a dictionary of all three `ExtendedOptimizationResult` objects. A manually constructed `OptimizeWorker(extended=False)` can still run a single-result core or packaged search, and the direct core and packaged optimizer APIs are unchanged. `MainWindow` no longer selects those legacy worker branches.

`MainWindow.build_optimize_worker()` defaults to a single extended goal for direct worker use and fast unit tests. The GUI button explicitly requests all three. The active primary result is the goal selected in **optimization goal**, so existing spinbox write-back, analysis plots, status, export, tolerance display, animation, and Leg Lab auto-sync continue to use one design at a time.

The three-result overlay set is cleared when a new optimization starts or when the target path or motor coordinates change. Editing the selected objective does not discard the stored searches.

## Compare Optimized Goals in Animation

The **Animation** tab has a **Compare Optimized Goals** panel beside the Matplotlib canvas, not inside the figure. It therefore cannot cover the figure legend or robustness card.

- Each goal checkbox is disabled and marked `not run yet` until its three-goal run completes. The 300-340 px panel then shows the goal name and either moving-link length plus the complete worst-margin value or `infeasible` on a second line.
- The goal selected in the sidebar is checked initially. Any combination of one, two, or three goals can then be displayed. Unchecking the last remaining goal is blocked so one design always stays visible.
- **Active detail** switches the spinboxes, Margins, Violations, Status, Export, and auto-synced Leg Lab design without another optimization.
- **Send All 3 to Leg Lab** upserts `Opt: Minimize Size`, `Opt: Balanced`, and `Opt: Max Robustness`, then opens the Robotic Leg Lab workspace. Repeating the action replaces those named candidates rather than adding duplicates.

### Overlay drawing and playback

All overlay artists use `alpha=0.80`. With one checked goal, the canvas uses the classic blue left chain and orange right chain. With two or three checked goals, each design uses a distinct color:

| Goal | Color |
|---|---|
| Minimize Size | Blue `#0284c7` |
| Balanced | Purple `#7c3aed` |
| Maximize Robustness | Emerald `#059669` |

Every checked design is interpolated at the same target-path sample fraction, so its tracked end effector follows the same target `P(t)` in sync. Multi-goal artists are created once and reused; updates change artist data and call `canvas.draw_idle()` rather than recreating the figure. Every frame explicitly updates all three artist groups: unchecked groups are hidden and their data cleared, while checked groups are made visible. Each checkbox toggle immediately rebuilds the legend and redraws even when paused, so unchecked goals cannot leave ghost links, joints, or legend entries.

## Reproducible gait presets

The Qt-free `gait_presets.py` module provides five analytical presets: `flat_walk_cheetah_bezier`, `fast_diagonal_trot_cheetah`, `speed_stress_test`, `stair_ascent_ibc_step`, and `stair_ascent_normalized`. Each preset records its source or proposed-benchmark status, timing, dimensions, phase definitions, and warnings.

- **Scale modes:** `relative` derives geometry from H, `absolute` uses explicit millimetre dimensions, and `use_original_dimensions` restores the authored reference geometry. Explicit overrides are not silently rescaled, and changing H does not retime the gait.
- **Path types:** The flat presets are closed stance/swing cycles. The stair presets are open, endpoint-inclusive, swing-only paths with two cubic-Bezier phases. Stair clearance covers the foot or toe point over the nosing only, not full link-terrain collision.
- **Optimizer loading:** Load a preset as Path A or Path B with its exact open/closed state. Packaging can auto-expand the box by translation only, or explicitly scale the path about its centroid to fit. The hip-line warning can set a safer H.
- **Leg Lab loading:** The preset path source adds period/swing timing to the shared scale and geometry controls. Custom and preset sources drive the active design's Cards 1-3. Card 4 still evaluates standard gait scenarios. **Send Gait to Optimizer** always sends a newly generated standard gait, not the selected custom or preset path.
- **Exports:** `<preset>_optimizer.csv` contains `x,y`; `<preset>_timed.csv` contains `time_s,x_mm,y_mm,phase`; `<preset>_meta.json` contains strict JSON provenance and resolved trajectory metadata. Export uses the analytical trajectory before mount placement, box fitting, scaling, or smoothing.

## Tilted motor mounts and world terrain

`place_path_world()` places authored ground and stair geometry by translation only: `p_world = p_source + midpoint(A, B) - [x_center, 0]`. It does not rotate flat stance, stair treads, or risers with the chassis. The general `local_to_world()` and `world_to_local()` functions remain rigid transforms for mechanism geometry.

For a tilted mount, the Leg Lab stores world positions in `cycle.task_path`, transforms solver positions back into the chassis frame, and rotates velocity and acceleration by `-mount.angle_rad`. The world-vertical stance load `(0, Fy)` receives the same chassis rotation. Cards 1 and 2 draw the mechanism and terrain in world coordinates. Horizontal mounts retain the previous behavior and values.

The Optimizer preset loader uses the same translation-only placement, including the dashed stair context. Evaluation transforms the world path back into chassis coordinates. Custom Leg Lab paths keep their existing chassis-frame behavior.

## Motor Catalog and physical motor housing

The **Motor Catalog** workspace loads and saves the complete 29-column motor CSV. Its 15 editable display columns edit 17 underlying fields and preserve the other 12 fields in the underlying entries. Blank numeric fields remain unspecified. Accepted edits clear the previous report; saving and reevaluation are separate manual actions.

**Evaluate Catalog** snapshots the active design, mount, gait parameters, first load case, and actuator configuration into a background worker. It regenerates one standard walking cycle for all motors. It does not use the selected custom or preset cycle, nor the Leg Lab's special tilted-mount reconstruction. Five recommendation cards cover smallest volume, fastest cycle, highest stance load, balanced score, and lowest price in the selected currency. Verified rows take priority. An incomplete datasheet may receive a **PROVISIONAL (not_verified)** recommendation as a per-priority fallback, but never a verified pass.

**Send Selected Motor to Leg Lab** transfers both actuator limits and housing size. The Qt-free `catalog_motor_radius_mm()` helper resolves the circular collision envelope as follows:

- Square or cylindrical housing: half the shared width/height; for example, 78.5 × 78.5 mm gives radius 39.25 mm.
- Rectangular housing: half the larger width/height dimension; for example, 28.5 × 46.5 mm gives radius 23.25 mm.
- Only one valid dimension: half that dimension.
- No valid dimensions: the 20 mm default, explicitly labelled `size not in catalog`.

The Leg Lab's **Physical Clearance Rules → Motor radius [mm]** control feeds the same `PhysicalLegGeometry` used by `check_physical_clearance()` and by Card 4 comparison scenarios. Card 2's full-hardware view and worst-case close-up draw Motor A and Motor B from that geometry too, so collision results and circle sizes cannot diverge. Changing the radius refreshes Cards 1–3 and recomputes Card 2's locked global bounds to prevent large housings from clipping.

A selected-row or recommendation-card transfer refreshes the gait, torque-speed, and clearance cards immediately. Only the five actuator limits, housing radius, and motor label are transferred. Manual radius edits are labelled `custom`. **Reset** restores the 20.0 mm radius and candidate set, but does not restore transferred actuator limits, gait, load, or path-source controls.

## Verification

The current suite contains 426 tests across 20 files. Run it headlessly:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q
```

On PowerShell, set the environment variable for the command scope first:

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest tests/ -q
```

The GUI tests simulate Matplotlib mouse events and Qt key events under the offscreen platform. The suite also checks that production and test modules contain no unresolved names through `symtable`, and that the headless core imports no Qt modules.

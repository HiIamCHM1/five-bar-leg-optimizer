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

The **Canvas editor** retains **Place Motors (Drag A / B)** and also offers **Click 2 Points (Place A -> B)**. Selecting the two-click mode enables Packaging mode if necessary.

1. The first left click stores a pending Motor A, clamped to the safe inner box `[c, W-c] x [c, H-c]`. A preview marker and dashed rubber-band line follow the cursor.
2. The second left click clamps and validates Motor B. A spacing below 10 mm is rejected without changing the committed motor coordinates.
3. A valid pair is written to all four motor spinboxes as one operation. **Slide motor B** is disabled so optimization keeps the clicked placement fixed. **Keep A-B horizontal** is also disabled because two arbitrary clicks define the axis.
4. The preview is cleared and the ordinary debounced live analysis is requested.

**Escape** cancels a pending first click. Switching canvas modes does the same. A pending Motor A is only a preview: it does not change the spinboxes until Motor B is accepted.

## One Optimize button, three extended goals

For an extended-engine run, **Optimize** creates one `OptimizeWorker` with `all_three_goals=True`. The worker calls `optimize_extended_design()` sequentially in this order:

1. **Minimize Size** (`size`)
2. **Balanced** (`balanced`)
3. **Maximize Robustness** (`robust`)

Before each call, the worker emits `progress(str)`, which updates the sidebar status with `Optimizing N/3: ...`. The finished signal carries a dictionary of all three `ExtendedOptimizationResult` objects. Ordinary core and packaged searches retain their single-result behavior.

`MainWindow.build_optimize_worker()` defaults to a single goal for direct worker use and fast unit tests. The GUI button explicitly requests all three. The active primary result is the goal selected in **optimization goal**, so existing spinbox write-back, analysis plots, status, export, tolerance display, animation, and Leg Lab auto-sync continue to use one design at a time.

The three-result overlay set is cleared when a new optimization starts or when the target path or motor coordinates change. Editing the selected objective does not discard the stored searches.

## Compare Optimized Goals in Animation

The **Animation** tab has a **Compare Optimized Goals** panel beside the Matplotlib canvas, not inside the figure. It therefore cannot cover the figure legend or robustness card.

- Each goal checkbox is disabled and marked `not run yet` until its three-goal run completes. The 300 px panel then shows the goal name and either moving-link length plus the complete worst-margin value or `infeasible` on a second line.
- The goal selected in the sidebar is checked initially. Any combination of one, two, or three goals can then be displayed. Unchecking the last remaining goal is blocked so one design always stays visible.
- **Active detail** switches the spinboxes, Margins, Violations, Status, Export, and auto-synced Leg Lab design without another optimization.
- **Send All 3 to Leg Lab** upserts `Opt: Minimize Size`, `Opt: Balanced`, and `Opt: Max Robustness`, then opens the Robotic Leg Lab workspace. Repeating the action replaces those named candidates rather than adding duplicates.

### Overlay drawing and playback

With one checked goal, the canvas uses the classic blue left chain and orange right chain. With two or three checked goals, each design uses a distinct color and `alpha=0.80` on its overlay links:

| Goal | Color |
|---|---|
| Minimize Size | Blue `#0284c7` |
| Balanced | Purple `#7c3aed` |
| Maximize Robustness | Emerald `#059669` |

Every checked design is interpolated at the same target-path sample fraction, so its tracked end effector follows the same target `P(t)` in sync. Multi-goal artists are created once and reused; updates change artist data and call `canvas.draw_idle()` rather than recreating the figure. Every frame explicitly updates all three artist groups: unchecked groups are hidden and their data cleared, while checked groups are made visible. Each checkbox toggle immediately rebuilds the legend and redraws even when paused, so unchecked goals cannot leave ghost links, joints, or legend entries.

## Motor Catalog and physical motor housing

The **Motor Catalog** workspace edits the complete 29-column motor CSV, evaluates motors against the active Leg Lab scenario in a background worker, and shows five recommendation cards. Blank numeric fields remain unspecified. An incomplete datasheet may receive a **PROVISIONAL (not_verified)** recommendation, but never a verified pass.

**Send Selected Motor to Leg Lab** transfers both actuator limits and housing size. The Qt-free `catalog_motor_radius_mm()` helper resolves the circular collision envelope as follows:

- Square or cylindrical housing: half the shared width/height; for example, 78.5 × 78.5 mm gives radius 39.25 mm.
- Rectangular housing: half the larger width/height dimension; for example, 28.5 × 46.5 mm gives radius 23.25 mm.
- Only one valid dimension: half that dimension.
- No valid dimensions: the 20 mm default, explicitly labelled `size not in catalog`.

The Leg Lab's **Physical Clearance Rules → Motor radius [mm]** control feeds the same `PhysicalLegGeometry` used by `check_physical_clearance()` and by Card 4 comparison scenarios. Card 2's full-hardware view and worst-case close-up draw Motor A and Motor B from that geometry too, so collision results and circle sizes cannot diverge. Changing the radius refreshes Cards 1–3 and recomputes Card 2's locked global bounds to prevent large housings from clipping.

A catalog transfer refreshes the gait, torque-speed, and clearance cards immediately. Manual radius edits are labelled `custom`; **Reset** restores 20.0 mm with the default source label.

## Verification

Run the complete suite headlessly:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q
```

On PowerShell, set the environment variable for the command scope first:

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest tests/ -q
```

The GUI tests simulate Matplotlib mouse events and Qt key events under the offscreen platform. The suite also checks that production and test modules contain no unresolved names through `symtable`, and that the headless core imports no Qt modules.

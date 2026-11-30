# Five-Bar Leg Studio V2.0

V2.0 is a self-contained package for closed-path, multi-path five-bar leg design. It includes a Qt-free math and engineering core, a progressive PySide6 desktop UI, strict JSON project files, and NumPy-only STL export. V1 source files outside this folder are not imported at runtime.

## Launch

Run from the repository root with Python 3.11 or newer:

```bash
python -m leg_studio_v2
```

Required packages are listed in `requirements.txt`. The UI has three cumulative input levels:

1. **Basic:** manage one or more closed paths, set the ground-aligned box, and place Motors A and B.
2. **Hardware:** set and independently lock `a` and `b`, then select a catalog motor or enter a custom motor. The motor card shows kV and physical dimensions.
3. **Manufacturability and load:** choose a single load or range, auto-size or set link thickness, and select a material.

**Run 3-Goal Optimize** evaluates `minimize_size`, `balanced`, and `maximize_robustness`. Each result keeps separate coarse and 5x dense feasibility verdicts. Static View displays dimension callouts. Animation View runs at 20 FPS without per-bar labels.

The workspace also contains singularity and violation plots, measurements, multi-speed torque-speed loops, structural capacity, the assembly BOM, and export actions.

## Paths and ground alignment

Built-in presets are Flat Walk and Stair Up. Paths can be drawn on the canvas, smoothed with Chaikin iterations, and imported or exported as two-column `x_mm,y_mm` CSV files. Open paths are rejected.

The box bottom has zero margin and snaps to the lowest y coordinate across all active paths. Only the box moves. Motor world coordinates remain fixed. The UI reports top-wall and horizontal-clearance warnings without blocking edits.

## Edit the data libraries

All runtime data lives in `data/`:

- `materials.json`: strength, elastic modulus, and density values. PLA is the default. PETG and Aluminum 6061-T6 are included as editable entries. Strengths use MPa and density uses kg/m^3.
- `motor_catalog.csv`: 66 motors with normalized `kv`, `diameter_mm`, and `size_mm` columns. Empty cells mean unpublished or unavailable data. Custom motors can be entered in the UI without editing this file.
- `hardware_library.json`: M3/M4/M5 screws and nuts, 683/684/685/608 bearings, spacers, and mounting plates used by BOM selection.

After editing, restart the app to reload the libraries. `scripts/prepare_motor_catalog.py` regenerates the normalized catalog from the repository's V1 catalog; normal V2 use does not require this script.

## Exports

The app and headless API write:

- Time-stamped motor control CSV and JSON at selectable speeds and sample rates. Exports include angles, angular velocity, RPM, direction, torque, and peak/RMS requirements.
- Watertight binary or ASCII `link_a.stl` and `link_b.stl` files with rounded ends, exact center spacing, thickness, width, and bore walls.
- Strict `project.json` files containing all input levels, active paths, box and motor coordinates, settings, and optimization summaries. NaN and Infinity are rejected.

## Tests and static checks

Run all tests from the repository root:

```bash
pytest leg_studio_v2/tests/
```

The GUI tests run headless when `QT_QPA_PLATFORM=offscreen` is set. The suite covers the core, engineering, offscreen UI behavior, and a two-path end-to-end workflow with unlocked and `lock_a` optimization.

Run the reusable compile, symtable, unused-import, and import check:

```bash
python leg_studio_v2/scripts/check_project.py
```

## Engineering limits

Structural sizing uses quasi-static vertical foot loads, two-force links, single-shear pins, and pinned-end Euler buckling. It excludes dynamic foot forces, link inertia, fatigue, and bearing life. Material values are placeholders. Validate printed-material properties, hole tolerances, fasteners, and the final assembly before physical use.

# Five-Bar Leg Studio V2

_Standalone desktop software for designing, optimizing, simulating, and exporting a physical Z-stacked five-bar robotic leg._

Five-Bar Leg Studio V2 combines closed-path kinematic design, three-goal optimization, structural sizing, motor selection, real-dimension 3D assembly playback, synchronized motor telemetry, and fabrication exports in one PySide6 application. The `v2-only` branch is self-contained: **no V1 source files are required at runtime**.

Team references: [Source code guide](SOURCE_CODE_GUIDE.md) · [Complete API reference](API_REFERENCE.md) · [OpenGL occlusion diagnosis and native verification](OPENGL_OCCLUSION_FIX.md) · [Three-layer Z-stack, BOM, collision tests, and native joint captures](Z_STACK_LAYERING_FIX.md)

---

## 🚀 Quick start

### Requirements

- Python 3.11 or newer
- A desktop environment supported by PySide6/Qt
- Dependencies listed in [`leg_studio_v2/requirements.txt`](leg_studio_v2/requirements.txt): NumPy, SciPy, Matplotlib, PySide6, pyqtgraph, and PyOpenGL

### Clone only the standalone V2 branch

```bash
git clone --branch v2-only --single-branch https://github.com/HiIamCHM1/five-bar-leg-optimizer.git
cd five-bar-leg-optimizer
python -m pip install -r leg_studio_v2/requirements.txt
python -m leg_studio_v2
```

Run the final command from the repository root—the directory containing `leg_studio_v2/`.

For an isolated Python environment, create and activate a virtual environment before installing the requirements:

```bash
python -m venv .venv
```

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

---

## ✨ What V2 includes

### Closed-path leg design and optimization

- Draw freehand paths, place click waypoints, import CSV paths, or use the Flat Walk and Stair Up presets
- Move complete paths and position or drag Motors A and B without changing the ground reference
- Optimize up to three checked paths simultaneously for minimum size, balanced performance, or maximum robustness
- Compare optimized goals and preview any stored path without re-running the optimizer
- Inspect dense feasibility results, singularity margins, hard violations, and invalid joint samples

### Physical hardware and structural engineering

- Select from the included 66-motor catalog or define a custom motor
- Automatically size link thickness or enter it manually
- Evaluate stance and landing load capacity, pin shear, hole bearing, tear-out, and Euler buckling
- Generate an assembly BOM with screws, nuts, bearings, spacers, mounting plates, and a readable Z-stack description
- Edit the local material, motor, and hardware libraries without changing the source code

### Interactive 3D assembly simulator

The **Load Capacity, Assembly BOM & Exports** tab contains a real-dimension, depth-buffered OpenGL model of the active Walk / Preview Path:

- Semi-transparent ground plane and closed 3D target foot path
- Front and rear hip mounting plates
- Motor cylinders sized from the selected catalog or custom motor dimensions
- Extruded dog-bone proximal and distal links with their actual width, thickness, and bores
- Three physical link layers: both proximals, the left distal, then the right distal with a 0.5 mm foot washer gap
- Joint-specific pins, 685 bearings, knee spacers, and a shared moving foot pin derived from the same Z-stack as the BOM
- Finite preview geometry even when the current design or pose is infeasible

| Control | Behavior |
| ------- | -------- |
| Play / Pause | Targets 30 FPS OpenGL playback, with telemetry redraws throttled independently |
| Speed Profile | Previews `0.25x`–`2.0x`; the `0.5x`, `1.0x`, `1.5x`, and `2.0x` profiles remain the motor-control export set |
| Pose | Scrubs to any profile sample and synchronizes every display |
| Isometric 3D | Sets the complete-assembly camera at `elev=22`, `azim=-55` |
| Front (X-Y) | Sets the planar camera at `elev=0`, `azim=-90` |
| Side Z-Stack (Y-Z) | Sets the layer-spacing camera at `elev=5`, `azim=0` |
| Reset view | Fits the complete assembly without changing the current pose |
| Mouse drag / wheel | Orbits, pans, and zooms freely, including during playback; animation never resets the camera |

### Synchronized motor-control dashboard

The dashboard and 3D assembly share one active speed profile and frame index:

- Time within the current cycle and active speed multiplier
- Motor A/B angles, signed RPM, torque, and color-coded CW/CCW badges
- Peak RPM, peak torque, and RMS torque for both motors
- PASS or EXCEEDS LIMIT when the selected motor has sufficient catalog ratings
- Motor-speed and motor-torque waveforms with zero-reference lines and synchronized red time cursors

---

## 🧭 Typical workflow

1. **Create or import a closed foot path** in Level 1.
2. **Set the boundary box and motor coordinates**, then check one to three paths for optimization.
3. **Choose link lengths and a motor** in Level 2.
4. **Set the material, load, and thickness policy** in Level 3.
5. **Run 3-Goal Optimize** and compare the resulting candidates.
6. **Select a Walk / Preview Path** to inspect motion, margins, violations, and structural outputs.
7. **Open Load Capacity, Assembly BOM & Exports** to play the 3D assembly, scrub poses, switch speed profiles, and inspect motor telemetry.
8. **Export motor profiles, printable links, an assembled STL preview, or the complete project**.

### Workspace tabs

| Tab | Purpose |
| --- | ------- |
| Design & Motion | Path editing, goal comparison, static dimensions, and 2D animation |
| Margins | Singularity-margin plots and packaging summaries |
| Violations | Hard-constraint violations and dense feasibility diagnostics |
| Measurements & Multi-Speed | Physical measurements, speed comparisons, and torque-speed loops |
| Load Capacity, Assembly BOM & Exports | Structural summary, BOM, 3D simulator, motor telemetry, and exports |

---

## 📦 Exports

| Export action | Generated files |
| ------------- | --------------- |
| Export Motor Control (CSV/JSON) | One `motor_control_<speed>.csv` and `.json` per speed, plus `multi_speed_summary.json` |
| Export Printable Links (.stl) | Watertight `link_a.stl`, `link_b.stl`, and current-pose `assembly_preview.stl` |
| Export Project (.json) | Strict project JSON containing paths, inputs, settings, and optimization summaries |
| Export Selected Path CSV | Two-column `x_mm,y_mm` closed-path data |

The two link files are flat, individually printable dog-bone parts. The assembly preview additionally contains the hip plates, Z-stacked links, motors, and joint hardware at the current simulator pose. STL coordinates are in millimetres.

---

## 🗂️ Project layout

```text
leg_studio_v2/
├── __main__.py                 # python -m leg_studio_v2 entry point
├── core/                      # Kinematics, paths, optimization, packaging, and project I/O
├── engineering/               # Structural analysis, motor profiles, and STL/assembly geometry
├── ui/                        # Main window, design canvas, 3D simulator, and telemetry panels
├── data/                      # Material, motor, and hardware libraries
├── scripts/                   # Standalone verification and catalog-maintenance utilities
├── tests/                     # Core, engineering, UI, export, and end-to-end tests
├── requirements.txt           # Runtime and test dependencies
└── README.md                  # Additional implementation notes
```

All runtime data is loaded from `leg_studio_v2/data/`. Normal use does not require repository-level V1 files, external CAD software, or a network connection.

---

## ✅ Tests and headless verification

Run the complete standalone suite from the repository root:

```bash
python -m pytest leg_studio_v2/tests/
```

The optional V1 numerical-parity module skips automatically when V1 is absent. All application, engineering, UI, simulator, and export tests remain standalone.

For headless Linux/macOS environments:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python -m pytest leg_studio_v2/tests/
```

For Windows PowerShell:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
$env:MPLBACKEND = "Agg"
python -m pytest leg_studio_v2/tests/
```

Run the compile, symbol-table, unused-import, and import checks with:

```bash
python leg_studio_v2/scripts/check_project.py
```

---

## 🔧 Troubleshooting

### `No module named leg_studio_v2`

Run `python -m leg_studio_v2` from the repository root, not from inside the package directory.

### Qt cannot open a display

Use a normal desktop session for the interactive application. Set `QT_QPA_PLATFORM=offscreen` only for automated tests or headless smoke checks.

### The OpenGL assembly view is unavailable

Install `pyqtgraph` and `PyOpenGL` from `requirements.txt` and use a desktop session with OpenGL 2.1 or newer. If context creation fails, the app keeps telemetry and export controls available and shows a clear fallback message instead of crashing.

### Motor profiles or engineering outputs are unavailable

Select a feasible design and Walk / Preview Path. Motor trajectories require a kinematically feasible closed path; infeasible designs remain visible for diagnosis rather than being exported as validated motor programs.

### The Z-layers are hard to see

Use **Side Z-Stack (Y-Z)** to inspect the proximal/distal spacing directly, then return to **Isometric 3D** for the complete assembly.

---

## ⚠️ Engineering limits

Structural calculations use quasi-static vertical foot loads, two-force links, single-shear pins, and pinned-end Euler buckling. They do not include dynamic foot impacts, link inertia, fatigue, bearing life, or a complete motor/controller dynamic model. Material data are editable placeholders.

Before fabrication or physical use, verify material properties, printer tolerances, hole and bearing fits, fastener lengths, motor ratings, control-loop stability, guards, and the final assembly with appropriate engineering review. The simulator and exports are design aids, not certification of a safe robot.

---

## 🌿 Branch scope

This root README belongs to the **`v2-only`** branch. GitHub displays README content from the branch currently being viewed, so this document does not replace or modify the V1 documentation on `main`.

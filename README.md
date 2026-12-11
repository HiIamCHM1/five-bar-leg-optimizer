# Five-Bar Leg Studio V2.0

**MECH 6910Y Course Submission** — Standalone desktop software for task-based kinematic analysis, multi-path dimensional optimization, structural and hardware sizing, real-dimension 3D assembly simulation, and CAD/fabrication export for a planar five-bar robotic leg.

---

## Quick Start (macOS / Windows / Linux)

**Requirements:** Python 3.11+ with a desktop environment supported by PySide6/Qt.

```bash
python -m venv .venv
```

Activate the virtual environment:
- **macOS / Linux:** `source .venv/bin/activate`
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **Windows (Command Prompt):** `.venv\Scripts\activate.bat`

Install dependencies and launch the application from the repository root:

```bash
python -m pip install -r leg_studio_v2/requirements.txt
python -m leg_studio_v2
```

---

## Key Capabilities

- **Closed-Path Kinematic Design & Multi-Path Optimization:** Create freehand or click-waypoint foot trajectories, import CSV paths, or use built-in gait presets (`Flat Walk`, `Stair Up`). Optimize link lengths and hip motor placement simultaneously across up to three checked paths for **Minimum Size**, **Balanced**, and **Maximum Robustness** goals with dense feasibility verification and singularity/packaging margin checks.
- **Structural & Hardware Sizing:** Select from the bundled 66-motor catalog or define a custom motor; configure material, fastener, and load specifications; and evaluate stance/landing load capacity, pin shear, hole bearing, tear-out, Euler buckling, and an automated Z-stacked assembly Bill of Materials (BOM).
- **3D Assembly Simulation & Synchronized Telemetry:** Inspect a real-dimension, depth-buffered OpenGL 3D assembly with three-layer link Z-stacking, playback speed profiles (`0.25x`–`2.0x`), interactive pose scrubbing, and synchronized motor angle, RPM, and torque waveforms.
- **Design Comparison & CAD/Fabrication Exports:** Compare candidate designs side by side and export STEP assemblies/parts (via CadQuery), merged or per-part STL files, SolidWorks-ready DXF sketches, motor-control CSV profiles, BOMs, and full project JSON files.

---

## Repository Structure

```text
.
├── README.md
├── .gitignore
└── leg_studio_v2/
    ├── __init__.py
    ├── __main__.py              # Application entry point (`python -m leg_studio_v2`)
    ├── requirements.txt         # Runtime Python dependencies
    ├── cad_export.py            # STEP and STL CAD export (CadQuery)
    ├── solidworks_sketch.py     # SolidWorks-compatible DXF path sketch export
    ├── comparison.py            # Multi-design snapshot and metric comparison
    ├── comparison_tab.py        # Design comparison UI tab
    ├── core/                    # Kinematics, paths, packaging, evaluator, 3-goal optimizer, project I/O
    ├── engineering/             # Structural analysis, motor control, 3D assembly geometry, STL export, libraries
    ├── ui/                      # PySide6 desktop interface, 2D canvas, OpenGL 3D simulator, panels, theme & icons
    └── data/                    # Runtime catalogs (hardware_library.json, materials.json, motor_catalog.csv)
```

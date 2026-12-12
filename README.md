# Five-Bar Leg Studio V2.0

**MECH 6910Y Course Submission** — a standalone desktop application for designing a planar five-bar robotic leg.

Five-Bar Leg Studio V2 takes you from a foot trajectory to a buildable leg in one window:

- **Synthesis:** draw, import, or pick a foot path and optimize the link lengths `a` and `b` for three goals at once (*Minimize Size*, *Balanced*, *Maximize Robustness*).
- **Feasibility diagnostics:** dense reach, singularity-margin, knee-clearance, joint-limit, continuity, and packaging-box checks, with a frame-by-frame failure stepper and CSV export.
- **Structural & motor screening:** quasi-static link loads, pin shear, hole bearing, tear-out, Euler buckling, proximal bending, automatic cross-section/fastener sizing, and motor torque/speed checks against a 66-motor catalog.
- **3D assembly preview:** a real-dimension, Z-stacked OpenGL assembly with synchronized motor telemetry and an auto-generated Bill of Materials (BOM).
- **Side-by-side comparison:** up to four designs with synchronized playback and a difference-highlighting table.
- **CAD & control export:** STEP assemblies, STL parts, SolidWorks-ready DXF sketches, motor-control profiles, and project files.

![Design & Motion tab with three optimized Flat Walk designs](docs/figures/01_design_and_motion.png)

---

## Contents

1. [Installation & Running the Software](#1-installation--running-the-software)
2. [How to Use the Software](#2-how-to-use-the-software)
3. [Guided User Examples](#3-guided-user-examples)
4. [Exports Reference](#4-exports-reference)
5. [Included Benchmark Evidence & Report Appendices](#5-included-benchmark-evidence--report-appendices)
6. [Repository Layout](#6-repository-layout)
7. [Troubleshooting & Engineering Limits](#7-troubleshooting--engineering-limits)

---

## 1. Installation & Running the Software

### Requirements

- **Python 3.11 or newer**
- A desktop session supported by Qt / PySide6 (macOS, Windows, or Linux with a graphical display). OpenGL is needed for the 3D assembly view. Everything else works without it.
- The Python packages listed in [`leg_studio_v2/requirements.txt`](leg_studio_v2/requirements.txt): NumPy, SciPy, Matplotlib, PySide6, pyqtgraph, PyOpenGL, and CadQuery (CadQuery is used for STEP export).

### Option A: Run from the unzipped Canvas submission archive

```bash
# 1. Unzip the archive and enter the project folder
cd five-bar-leg-studio-v2

# 2. (Optional, recommended) create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell
# .venv\Scripts\activate.bat       # Windows Command Prompt

# 3. Install dependencies
python -m pip install -r leg_studio_v2/requirements.txt

# 4. Launch the application
python -m leg_studio_v2
```

### Option B: Clone the submission branch from GitHub

```bash
git clone --branch v2-submission --single-branch https://github.com/HiIamCHM1/five-bar-leg-optimizer.git five-bar-leg-studio-v2
cd five-bar-leg-studio-v2
python -m venv .venv && source .venv/bin/activate     # optional
python -m pip install -r leg_studio_v2/requirements.txt
python -m leg_studio_v2
```

Always launch from the project root (the folder that contains `leg_studio_v2/`) so that `python -m leg_studio_v2` can find the package and its data files.

---

## 2. How to Use the Software

The window has a **three-level sidebar** on the left for inputs and **six tabs** on the right for results. Work through the sidebar from top to bottom. Each level adds detail on top of the one before it, and every tab updates live.

### 2.1 The three-level sidebar

| Level (on-screen title) | What you set here |
|---|---|
| **Level 1 — Path & Packaging**<br>*“Level 1: Basic (required)”* | **Target paths:** pick a preset gait (`Flat Walk`, `Stair Up`) and click **Add Preset Path**; tick 1–3 paths to optimize together. **Canvas editor** modes: `Draw: Freehand Drag`, `Draw: Click Waypoints` (double-click to finish), `Move Path (Drag Curve)`, plus **Undo Point**, **Clear Path**, and **Chaikin smoothing**. **Import Path CSV** / **Export Selected Path CSV**. **Boundary box:** `Width W`, `Height H`, and `Left/top/right margin` (the bottom of the box is the ground, y = 0). **Fixed motor coordinates:** `Motor A x/y`, `Motor B x/y`, or place them on the canvas with `Click 2 Points (Place A -> B)` / `Move Motors (Drag A / B)`. |
| **Level 2 — Linkage & Motor**<br>*“Level 2: Hardware selection (defaults provided)”* | **Link a / Link b** lengths with **Lock a** / **Lock b** toggles (a locked length is held fixed during optimization). **Motor:** choose one of the **66 catalog motors**, `User-Defined Motor` (custom name, kV, and dimensions), or `No motor selected`. |
| **Level 3 — Structure, Load & Fabrication**<br>*“Level 3: Manufacturability and load”* | **Required load input:** `Single Value (N)` or `Load Range [Min, Max] (N)`. **Auto-size link cross-section (width, thickness & screw):** on by default; turn it off to set `Link width w`, `Link thickness t`, and `Joint fastener size` (`Auto`, `M2`–`M8`) by hand. **Lightweight pocket cutout**, **Material** (`PLA`, `PETG`, `Aluminum 6061-T6`), and **Fabrication tolerance ±** (checks the four `a±δ, b±δ` corners). The landing-load multiplier (2.0×) and target safety factor (2.0) are built-in project defaults. |

Below the sidebar you will find **Summary Output** (link lengths, feasibility verdict, singularity margins, hip angles), **Run 3-Goal Optimize**, **Cancel Optimization**, **Save Project (.json)**, and **Load Project (.json)**.

### 2.2 The six result tabs

| # | Tab | What it shows / what you can do |
|---|---|---|
| 1 | **Design & Motion** | The 2D canvas with path, packaging box, motors, and linkage. **Compare Optimized Goals** overlays any of the three optimized designs, each listed with its `L` and worst margin `μ`. Use **Play**, **Speed**, the **Pose** slider, **Switch to Animation View**, **Show Default Design**, and **Show Legend**. |
| 2 | **Margins** | Singularity margins `μ₁`, `μ₂` and clearance histories over the gait cycle for the selected goal and path. |
| 3 | **Violations** | Bar chart of violation terms, a **fixed violation-pose plot**, and a table of violation types. Click a row to filter failed frames by type, step through them with **Prev Failed** / **Next Failed**, use **Show Worst Frame in Design & Motion** to jump to Tab 1, and **Export Failed Frames (.csv)**. |
| 4 | **Measurements & Multi-Speed** | Workspace and motion measurements, a **metrics and speed comparison** table (peak/RMS torque and peak RPM for each motor at several playback speeds), and a **torque–speed loop** plot. |
| 5 | **Load Capacity, Assembly BOM & Exports** | **Structural Load Capacity** (stresses, buckling, overall SF, and governing mode), **Assembly BOM** with a Z-stack description, a real-dimension **3D Z-stack simulator** (Isometric / Front / Side views, playback speed profiles), **Live Motor Telemetry** (angle, RPM, torque, and motor-limit checks), and the export buttons: **Export Motor Control (CSV/JSON)**, **Export CAD (STL / STEP)...**, **Export Sketch (.dxf)...**, and **Export Project (.json)**. |
| 6 | **Design Comparison** | Load up to **4 designs** (**Add Current Design**, **Import Design (.json)**) for **synchronized split-screen playback**, **Show Dimensions**, a side-by-side metrics table with flat two-tone **Highlight Differences** / **Show Differences Only** filters, and **Export Comparison (.csv)**. |

---

## 3. Guided User Examples

All four examples start from a freshly launched application (`python -m leg_studio_v2`).

### Example 1 — Optimize a Flat Walk leg and compare the 3 goals

1. **Level 1:** choose `Flat Walk` in the preset drop-down and click **Add Preset Path**. Make sure its checkbox is ticked in *Target paths*.
2. In *Boundary box*, set **Width W = 300 mm**, **Height H = 300 mm**, and **Left/top/right margin = 0 mm**.
3. In *Fixed motor coordinates*, set **Motor A = (80, 180) mm** and **Motor B = (200, 180) mm** (motor spacing `d = 120 mm`).
4. Click **Run 3-Goal Optimize**. The status line reports `Done: 3 goals finished in … s` after a few seconds.
5. In **Tab 1 → Compare Optimized Goals**, tick all three goals to overlay them. Use **Active detail** to choose which design drives the Summary Output and the other tabs.
6. Read the trade-off. A typical run gives:

   | Goal | Total moving length `L = 2(a+b)` | Worst singularity margin `μ` |
   |---|---|---|
   | Minimize Size | ≈ 450.1 mm | ≈ 0.06 |
   | Balanced | ≈ 461.4 mm (`a` ≈ 86.9, `b` ≈ 143.8 mm) | ≈ 0.44 |
   | Maximize Robustness | ≈ 504.5 mm | ≈ 0.85 |

   *Minimize Size* sits right at the 450 mm reach bound with almost no singularity margin. *Maximize Robustness* buys margin with longer links. *Balanced* is the usual choice for hardware.
7. Click **Play**, or drag **Pose**, to animate the selected design along the path.

![Tab 1 — Design & Motion: three optimized goals inside the 300 × 300 mm box](docs/figures/01_design_and_motion.png)

The archived benchmark repeats this study over 30 seeded runs (10 per goal). The size-versus-margin trade-off looks like this:

![Benchmark Case 2A — total link length vs. dense worst singularity margin](docs/figures/05_benchmark_tradeoff.png)

### Example 2 — Diagnose an infeasible design and export failed frames

This example reuses the *Balanced* linkage from Example 1 in a narrower box.

1. Complete Example 1, then set **Active detail = balanced**. The Level 2 link lengths now show `a ≈ 86.9 mm` and `b ≈ 143.8 mm`.
2. **Level 2:** tick **Lock a** and **Lock b** so the optimizer cannot resize the links.
3. **Level 1:** change **Width W** from `300` to **`240 mm`**. Changing the box clears the previous results.
4. Click **Run 3-Goal Optimize**. With both links locked, all three goals return the same linkage, and the verdict turns **INFEASIBLE**.
5. Open **Tab 3 — Violations**. The summary reads roughly `Box-wall violations: 93 | Max overshoot: 15.06 mm`, and the table lists `box_wall` with **93 / 268** failed frames and worst frame **#140**. At that frame the right knee pushes about 15 mm past the right wall.
6. Click the `box_wall` row to filter, then step through the failing poses with **Prev Failed** / **Next Failed**. The pose plot and the `Failed k / N (Frame #… — box_wall +… mm)` label update with each step.
7. Click **Show Worst Frame in Design & Motion** to jump to Tab 1 at that exact pose.
8. Click **Export Failed Frames (.csv)** to save one row per failed frame (frame index, foot target, joint positions, overshoot, and margins).
9. To fix the design, untick **Lock a / Lock b** and re-run the optimizer at 240 mm, or widen the box again.

*Tip:* to trigger a **`reach`** violation instead, lock very short links (for example `a = 40`, `b = 49 mm`) so the foot target falls outside `a + b`.

![Tab 3 — Violations: violation bars, fixed pose plot, failed-frame stepper, and CSV export](docs/figures/02_violations_failed_frames.png)

*(The figure shows the archived benchmark fixture `C1C-WALL`: a top-wall violation filtered to `box_wall`.)*

### Example 3 — Structural sizing, motor check, BOM, and SolidWorks export

1. Start from the *Balanced* Flat Walk design of Example 1 (300 × 300 mm box, links unlocked).
2. **Level 3:** keep **Material = PLA** and **Required load input = Single Value (N)**, and set **Single load = 15 N**. Leave **Auto-size link cross-section** ticked and **Joint fastener size = Auto**. The built-in target safety factor is **2.0**, with a **2.0×** landing multiplier (30 N landing load).
3. Open **Tab 5 — Load Capacity, Assembly BOM & Exports** and read *Structural Load Capacity*. For this design the auto-sizer selects **w = 20 mm, t = 3.0 mm, M4 (Ø4.0 mm) pins**. The **overall SF ≈ 2.67**, governed by **Buckling (Link b)**, and the stance-load capacity at SF = 1 is ≈ 40.1 N. Pin shear, hole bearing, tear-out, and tension all have much larger margins.
4. **Level 2:** pick a motor from the **Motor** list. **Live Motor Telemetry** then checks the synchronized angle, RPM, and torque traces against that motor's limits.
5. Review the **Assembly BOM**: joint-specific M4 pins (the motor-joint stack is 26.7 mm including the nut), M4 nuts, 684 bearings, spacers/washers, and the hip plate pair. Read the **Z-stack** line, and inspect the stack in the 3D view (**Isometric 3D**, **Front (X-Y)**, **Side Z-Stack (Y-Z)**). Use **Play** with a **Speed Profile** to animate it.
6. Export:
   - **Export CAD (STL / STEP)...**: choose *Printable Links Only* or *Full 3D Assembly*, optionally *Include bearings, spacers & fasteners*, then pick **STEP Assembly (.step)** (recommended for SolidWorks), **STL Separate Parts (.zip)**, or **STL Single Merged Mesh (.stl)**. Tick *Also export SolidWorks path sketch (.dxf)* if you want the path too.
   - **Export Sketch (.dxf)...**: an R12 DXF of the selected path or all checked paths, in millimetres, with optional reference geometry. In SolidWorks use *Insert → DXF/DWG (mm)* on the Front Plane.
   - **Export Motor Control (CSV/JSON)**: per-speed `motor_control_<speed>.csv` / `.json` profiles plus `multi_speed_summary.json`.

![Tab 5 — Load capacity, assembly BOM, motor telemetry, and export controls](docs/figures/03_structural_bom_assembly.png)

*(This screenshot was taken in an offscreen session, so the 3D panel shows the “OpenGL unavailable” notice. In a normal desktop session the Z-stacked 3D assembly renders in that area.)*

Sample SolidWorks verification of the exported STEP assembly ([`docs/cad/five_bar_leg_assembly.step`](docs/cad/five_bar_leg_assembly.step) and [`docs/cad/five_bar_leg_assembly.SLDASM`](docs/cad/five_bar_leg_assembly.SLDASM)):

![SolidWorks Trimetric view of exported five-bar leg STEP assembly](docs/figures/06_solidworks_trimetric.jpg)
![SolidWorks Right (Z-stack) view of exported five-bar leg STEP assembly](docs/figures/07_solidworks_side_zstack.jpg)

### Example 4 — Side-by-side design comparison

1. Complete Example 1. Set **Active detail = balanced**, open **Tab 6 — Design Comparison**, and click **Add Current Design**.
2. Switch **Active detail** to `minimize_size` (or pick a different motor or gait), then click **Add Current Design** again. Up to four designs can be ticked at once. Use **Rename Selected** to give them clear labels.
3. Click **Play**, or drag **Cycle Progress**. All panels animate in sync, and **Show Dimensions** labels `a`, `b`, and `d` on each linkage.
4. In *Side-by-Side Performance Comparison*, tick **Highlight Differences** to shade the rows that differ, or **Show Differences Only** to hide identical rows.
5. Click **Export Comparison (.csv)** to save the table. **Import Design (.json)** loads designs from saved project files.

![Tab 6 — Design Comparison: Balanced vs. Minimize Size with highlighted differences](docs/figures/04_design_comparison.png)

---

## 4. Exports Reference

| Export | Where | Output |
|---|---|---|
| Multi-part **STEP assembly** | Tab 5 → *Export CAD (STL / STEP)...* → STEP Assembly | `.step` file with separate, movable solids (links, plus bearings/spacers/fasteners if selected); requires CadQuery |
| Printable **STL** parts | Tab 5 → *Export CAD* → STL Separate Parts / STL Single Merged Mesh | `.zip` of one `.stl` per part (e.g. `link_a`, `link_b`) or one merged `.stl` mesh; scope = printable links or full Z-stacked assembly |
| 2D **DXF** path sketch | Tab 5 → *Export Sketch (.dxf)...*, Level 1 → *Export SolidWorks Sketch (.dxf)*, or the CAD dialog option | AutoCAD R12 `.dxf` (mm) with target-path and reference-geometry layers, for SolidWorks |
| **Motor control profiles** | Tab 5 → *Export Motor Control (CSV/JSON)* | `motor_control_<speed>.csv` + `.json` per speed and `multi_speed_summary.json` |
| **Failed frames** | Tab 3 → *Export Failed Frames (.csv)* | `.csv`, one row per failed frame for the selected violation filter |
| **Design comparison** | Tab 6 → *Export Comparison (.csv)* | `.csv` of the side-by-side metrics table |
| **Path** | Level 1 → *Export Selected Path CSV* / *Import Path CSV* | `.csv` of foot-path points (mm) |
| **Project** | Sidebar *Save / Load Project (.json)* or Tab 5 → *Export Project (.json)* | `.json` with paths, box, motors, links, motor, load, manufacturing, settings, and optimization results |

---

## 5. Included Benchmark Evidence & Report Appendices

### Report Appendices (`docs/appendices/`)

- [`docs/appendices/REPORT_APPENDICES.md`](docs/appendices/REPORT_APPENDICES.md) (Markdown) and [`docs/appendices/REPORT_APPENDICES.html`](docs/appendices/REPORT_APPENDICES.html) (formatted HTML tables for viewing in any browser):
  - **Appendix A — Material Input Table (`leg_studio_v2/data/materials.json`):** PLA properties used in Level 2C structural screening, buckling verification note, and all library materials.
  - **Appendix B — Motor Catalog & Datasheet Provenance (`leg_studio_v2/data/motor_catalog.csv`):** Complete 66-motor table with manufacturer, model, gear ratio, torque/speed ratings, dimensions, mass, and source/datasheet URLs.
  - **Appendix C — Hardware Library & Level 2C (Run S3) Assembly BOM:** M2–M8 nominal hardware library specifications and the complete Run S3 assembly BOM with the motor-joint pin-length check.

### Sample Exported CAD Assembly (`docs/cad/`)

- [`docs/cad/five_bar_leg_assembly.step`](docs/cad/five_bar_leg_assembly.step) — Multi-body STEP assembly exported directly from Five-Bar Leg Studio V2.
- [`docs/cad/five_bar_leg_assembly.SLDASM`](docs/cad/five_bar_leg_assembly.SLDASM) — SolidWorks assembly file verified in SolidWorks (shown above in Trimetric and Right Z-stack views).

### Benchmark Evidence (`benchmark_report_bundle/`)

[`benchmark_report_bundle/`](benchmark_report_bundle/) is a code-free archive of the standalone report benchmark results, figures, and verification summaries. It holds only data, figures, and summaries:

| Item | Contents |
|---|---|
| [`summary.md`](benchmark_report_bundle/summary.md) | Engineering conclusions for every case, traced to raw files and `run_id`s |
| [`run_manifest.json`](benchmark_report_bundle/run_manifest.json) | Pinned commit/environment metadata, frozen settings, and screenshot provenance |
| [`issues.csv`](benchmark_report_bundle/issues.csv) | Log of expected design failures and software discrepancies |
| [`inputs/`](benchmark_report_bundle/inputs/) | Exact copies of `materials.json` and `hardware_library.json` used for the runs |
| [`case1/`](benchmark_report_bundle/case1/) | Level 1: analytical reference checks, optimization/save–load roundtrip, deliberate `reach` / `box_wall` failures, and failed-frame exports |
| [`case2/`](benchmark_report_bundle/case2/) | Level 2: 30 seeded Flat Walk optimizations (2A), ±0.5 mm tolerance corners (2B), and structural screening S1–S4 with BOM pin-length check (2C) |
| [`case3/`](benchmark_report_bundle/case3/) | Level 3: box-width transfer checks, Balanced redesigns at 240 mm, sampling sensitivity, and the reuse-vs-redesign comparison |

The bundle was generated on the development branch. Its own `README.md` describes the runner scripts used there, but those scripts are intentionally **not** part of this submission. Only the resulting data is included.

---

## 6. Repository Layout

```text
five-bar-leg-studio-v2/
├── README.md                     # This user guide
├── .gitignore
├── docs/
│   ├── appendices/               # Report appendices (Materials, 66-Motor Catalog, Hardware & Run S3 BOM)
│   │   ├── REPORT_APPENDICES.md
│   │   └── REPORT_APPENDICES.html
│   ├── cad/                      # Sample exported CAD assembly (STEP + SolidWorks .SLDASM)
│   │   ├── five_bar_leg_assembly.step
│   │   └── five_bar_leg_assembly.SLDASM
│   └── figures/                  # Screenshots and figures used in this README
│       ├── 01_design_and_motion.png
│       ├── 02_violations_failed_frames.png
│       ├── 03_structural_bom_assembly.png
│       ├── 04_design_comparison.png
│       ├── 05_benchmark_tradeoff.png
│       ├── 06_solidworks_trimetric.jpg
│       └── 07_solidworks_side_zstack.jpg
├── benchmark_report_bundle/      # Archived benchmark data (CSV / JSON / PNG / MD only)
│   ├── README.md  summary.md  run_manifest.json  issues.csv
│   ├── inputs/  case1/  case2/  case3/
└── leg_studio_v2/
    ├── __init__.py
    ├── __main__.py               # Entry point: python -m leg_studio_v2
    ├── requirements.txt          # Python dependencies
    ├── cad_export.py             # STEP / STL CAD export
    ├── solidworks_sketch.py      # SolidWorks-compatible DXF path sketches
    ├── comparison.py             # Design snapshots and comparison metrics
    ├── comparison_tab.py         # Design Comparison tab
    ├── core/                     # Kinematics, paths, packaging, evaluator, 3-goal optimizer, project I/O
    ├── engineering/              # Structural sizing, BOM/Z-stack, motor control, STL export, libraries
    ├── ui/                       # PySide6 window, 2D canvas, OpenGL 3D simulator, panels, theme, icons
    └── data/                     # materials.json, hardware_library.json, motor_catalog.csv (66 motors)
```

---

## 7. Troubleshooting & Engineering Limits

### Troubleshooting

- **`ModuleNotFoundError: leg_studio_v2`**: run `python -m leg_studio_v2` from the project root, the folder that *contains* `leg_studio_v2/`.
- **Qt platform plugin errors on Linux**: run inside a graphical desktop session. Over SSH or in a container without a display, Qt cannot open a window.
- **“3D OpenGL is unavailable”** in Tab 5: the simulator controls, BOM, and telemetry still work. Update your graphics drivers or start a native (non-remote) desktop session, then click **Retry OpenGL**.
- **STEP export unavailable**: STEP needs CadQuery. Reinstall it with `python -m pip install cadquery`. STL, DXF, CSV, and JSON exports work without it.
- **Optimization results disappeared**: editing the path, box, or motor positions invalidates earlier results. Click **Run 3-Goal Optimize** again.
- **Structural outputs blank or flagged**: engineering outputs are diagnostic-only until the dense feasibility check passes. Fix any violations first (Tab 3).

### Engineering limits

- Loads are **quasi-static**: a vertical ground reaction with a fixed landing multiplier. **Dynamic impact, link inertia, and fatigue are not modelled.**
- Links are treated as two-force distal members and cantilevered proximal members. Buckling uses pinned-end Euler theory (K = 1), and pins are checked in single shear.
- Material properties (`materials.json`) and hardware dimensions (`hardware_library.json`) are **nominal library inputs**, not vendor-certified datasheet values. 3D-printed parts depend on print orientation, layer adhesion, and infill, so validate with test coupons before relying on any safety factor.
- Motor catalog values are nominal screening specifications. Confirm them against the manufacturer's current datasheet before purchase.

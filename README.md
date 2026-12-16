# Five-Bar Leg Studio V2

**Five-Bar Leg Studio V2** is a standalone desktop application for designing, verifying, and exporting planar five-bar robotic legs. Draw or import a foot trajectory, optimize link lengths across three design goals simultaneously, inspect constraint violations frame-by-frame, screen motors and quasi-static structural safety in a live 3D Z-stacked assembly, and export SolidWorks-ready STEP/DXF/STL files and motor-control profiles.

> **About This Project:** This software was originally developed as a course project for **MECH 6910Y** at the **Hong Kong University of Science and Technology (HKUST)** by **Kong Pui Ying** and **Chan Hei Ming**. Now that the course has concluded, we are open-sourcing it under the [MIT License](LICENSE) for students, researchers, and robotics builders.

![Five-Bar Leg Studio V2 — Design & Motion tab showing three optimized Flat Walk linkages](docs/figures/01_design_and_motion.png)

---

## Contents

1. [Quick Start (Get Running in 1 Minute)](#1-quick-start-get-running-in-1-minute)
2. [How to Use the Software (Step-by-Step Visual Guide)](#2-how-to-use-the-software-step-by-step-visual-guide)
3. [Try It Yourself: 2-Minute Demo Walkthrough](#3-try-it-yourself-2-minute-demo-walkthrough)
4. [How the Algorithm Works (Core Equations)](#4-how-the-algorithm-works-core-equations)
5. [Included Examples, CAD & Benchmark Data](#5-included-examples-cad--benchmark-data)
6. [Repository Layout, Troubleshooting & Engineering Limits](#6-repository-layout-troubleshooting--engineering-limits)

---

## 1. Quick Start (Get Running in 1 Minute)

**Requirements:** Python 3.11+ on macOS, Windows, or Linux (with a graphical desktop session).

```bash
git clone https://github.com/HiIamCHM1/five-bar-leg-optimizer.git
cd five-bar-leg-optimizer
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r leg_studio_v2/requirements.txt
python -m leg_studio_v2
```

- Always launch `python -m leg_studio_v2` from the repository root folder (the directory containing `leg_studio_v2/`).
- `cadquery` is only required for `.step` assembly export — all optimization, diagnostics, 3D OpenGL preview, `.stl`, `.dxf`, `.csv`, and `.json` exports work without it.

---

## 2. How to Use the Software (Step-by-Step Visual Guide)

The interface is organized as a **3-level sidebar** on the left (inputs) and **6 tabs** on the right (interactive design, diagnostics, engineering checks, and exports). Follow these six steps from top to bottom.

### Step 1 — Define Your Foot Path, Box & Motors (Level 1 Sidebar)

1. **Create or load a foot trajectory** in *Target paths* using any of three methods (tick 1–3 paths to optimize simultaneously):
   - **Built-in gait presets:** pick `Flat Walk` or `Stair Up` and click **Add Preset Path**.
   - **Draw directly on the 2D canvas:** choose `Draw: Freehand Drag` or `Draw: Click Waypoints` (double-click to finish), refine with **Chaikin smoothing**, adjust with `Move Path (Drag Curve)`, or edit with **Undo Point** / **Clear Path**.
   - **CSV import/export:** use **Import Path CSV** or **Export Selected Path CSV**.
2. **Set the packaging box:** enter `Width W`, `Height H`, and `Left/top/right margin` (the bottom edge of the box is the ground plane at $y = 0$).
3. **Place Motors A & B:** type exact `Motor A x/y` and `Motor B x/y` coordinates, click two points directly on the canvas with `Click 2 Points (Place A -> B)`, or drag them interactively with `Move Motors (Drag A / B)`.

![Step 1 — Define a foot path, resize the packaging box, and place Motors A & B](docs/figures/step1_path_box_motors.gif)

### Step 2 — Optional Hardware & Load Constraints (Levels 2 & 3)

- **Level 2 — Linkage & Motor:** inspect or override `Link a` (proximal) and `Link b` (distal), tick **Lock a** or **Lock b** to hold a length fixed during optimization (useful for evaluating existing hardware), and select a motor from the **66-motor catalog**, define a `User-Defined Motor` (name, kV, dimensions), or leave `No motor selected`.
- **Level 3 — Structure, Load & Fabrication:** set the stance load as a `Single Value (N)` or `Load Range [Min, Max] (N)`, choose a **Material** (`PLA`, `PETG`, or `Aluminum 6061-T6`), leave **Auto-size link cross-section (width, thickness & screw)** enabled (or uncheck it to set width $w$, thickness $t$, `Joint fastener size` from `M2`–`M8`, and optional **Lightweight pocket cutout** manually), and set **Fabrication tolerance ±** ($\delta$) to verify the four coupled $(a \pm \delta,\; b \pm \delta)$ manufacturing corners. The landing-load multiplier ($2.0\times$) and target safety factor ($2.0$) are built-in defaults.

![Step 2 — Optional link locks, 66-motor catalog, stance load, material, auto-sizing, and tolerance](docs/figures/step2_hardware_and_load.png)

### Step 3 — Run 3-Goal Optimization & Read the 2D Canvas (`Design & Motion` Tab)

Click **Run 3-Goal Optimize** at the bottom of the sidebar. The optimizer solves three distinct design goals in parallel:

- **Minimize Size** — shortest total moving link length $L = 2(a + b)$; sits close to workspace reach and singularity limits.
- **Balanced** — best all-around compromise between compact link lengths, singularity margin, and knee clearance for physical hardware.
- **Maximize Robustness** — maximizes singularity margins ($\mu_1, \mu_2$) and clearance using longer links.

In **Tab 1 — Design & Motion**:
- Toggle goal checkboxes under **Compare Optimized Goals** to overlay all three linkages simultaneously on the 2D canvas.
- Switch **Active detail** (`minimize_size`, `balanced`, `maximize_robustness`) to drive the sidebar **Summary Output** and all downstream tabs.
- Scrub the **Pose** slider or click **Play** (and **Switch to Animation View**) to animate the leg along the target trajectory.

![Step 3 — Run 3-Goal Optimize, overlay all 3 goals, and animate the gait cycle](docs/figures/step3_optimize_and_animate.gif)

*Benchmark trade-off across 30 seeded runs (10 per goal):*

![Size vs. singularity margin trade-off across the three optimization goals](docs/figures/05_benchmark_tradeoff.png)

### Step 4 — Inspect Margins & Diagnose Failures (`Margins` & `Violations` Tabs)

- **Tab 2 — Margins:** read $\mu_1$ (serial knee-lock margin), $\mu_2$ (parallel distal-collinearity margin), and knee-above-foot clearance across the entire gait cycle relative to the $0.05$ minimum singularity threshold.
- **Tab 3 — Violations:** whenever a candidate is **INFEASIBLE** (for example, after narrowing a box or locking short links), use this tab to pinpoint every failing pose:
  1. Read the violation bar chart and summary table (`reach`, `box_wall`, `margin`, `knee_above_foot`, `continuity`, etc.).
  2. Click any violation row (e.g., `box_wall` or `reach`) to filter to that failure type.
  3. Step exclusively through the failed frames with **Prev Failed** / **Next Failed** while watching the fixed violation-pose plot.
  4. Click **Show Worst Frame in Design & Motion** to jump straight to that pose in Tab 1, or click **Export Failed Frames (.csv)** to save per-frame coordinates, overshoots, and margins.

![Violations tab showing bar chart, failed pose plot, frame stepper, and CSV export](docs/figures/02_violations_failed_frames.png)

### Step 5 — Motor Check, Structural Sizing, 3D Assembly & CAD Export (`Measurements` & `Load Capacity / BOM` Tabs)

- **Tab 4 — Measurements & Multi-Speed:** review workspace metrics, torque–speed loops, and the multi-speed comparison table (peak/RMS torque and peak RPM for both motors across multiple playback speeds).
- **Tab 5 — Load Capacity, Assembly BOM & Exports:**
  - **Structural Load Capacity:** read the overall safety factor (SF), governing failure mode (e.g., Euler buckling of distal link $b$), stance-load capacity at $\text{SF}=1$, and per-mode margins (tension, compression, pin shear, hole bearing, tear-out, buckling).
  - **Live 3D Z-Stack Assembly & BOM:** inspect the auto-sized **Assembly BOM** (links, bearings, spacers, nuts, joint-specific pins, hip plates) and orbit the real-dimension 3D OpenGL view using **Isometric 3D**, **Front (X-Y)**, and **Side Z-Stack (Y-Z)** presets with animated **Play** and **Speed Profile** controls.
  - **Live Motor Telemetry:** verify synchronized angle, RPM, and torque curves against your selected motor's rated limits (`PASS` / `EXCEEDS LIMIT`).
  - **Exports:** click **Export CAD (STL / STEP)...** for a multi-body `.step` assembly (movable links + optional hardware for SolidWorks) or `.stl` printable links, **Export Sketch (.dxf)...** for an R12 millimeter path sketch (`Insert → DXF/DWG` in SolidWorks), **Export Motor Control (CSV/JSON)** for actuator trajectories, or **Export Project (.json)** to save your full workspace.

![Load Capacity, Assembly BOM, live 3D OpenGL Z-stack assembly, and motor telemetry](docs/figures/03_structural_bom_assembly.jpg)

![SolidWorks Trimetric view of exported five-bar leg STEP assembly](docs/figures/06_solidworks_trimetric.jpg)
![SolidWorks Right (Z-stack) view of exported five-bar leg STEP assembly](docs/figures/07_solidworks_side_zstack.jpg)

### Step 6 — Compare Multiple Designs Side-by-Side (`Design Comparison` Tab)

In **Tab 6 — Design Comparison**, click **Add Current Design** (or **Import Design (.json)**) to load up to **4 designs** simultaneously—for instance, comparing *Balanced* vs. *Minimize Size* or two different packaging boxes:

- Click **Play** (or scrub **Cycle Progress**) for synchronized split-screen animation, with **Show Dimensions** displaying $a$, $b$, and motor spacing $d$.
- Toggle **Highlight Differences** to shade differing metrics or **Show Differences Only** to filter out identical rows, then export the table via **Export Comparison (.csv)**.

![Design Comparison tab comparing Balanced vs. Minimize Size with highlighted differences](docs/figures/04_design_comparison.png)

---

## 3. Try It Yourself: 2-Minute Demo Walkthrough

Follow this quick hands-on example from a freshly launched window (`python -m leg_studio_v2`):

1. **Setup (Level 1):** select `Flat Walk` → click **Add Preset Path** (confirm it is checked). Set **Width W = `300 mm`**, **Height H = `300 mm`**, **Left/top/right margin = `0 mm`**, **Motor A = `(80, 180) mm`**, and **Motor B = `(200, 180) mm`** (motor spacing $d = 120\text{ mm}$).
2. **Load & Material (Level 3):** keep **Material = `PLA`**, **Required load input = `Single Value (N)`**, set **Single load = `15 N`**, and keep **Auto-size link cross-section** enabled.
3. **Optimize:** click **Run 3-Goal Optimize**. Within a few seconds, **Tab 1** produces three feasible designs:

   | Goal | Total moving length $L = 2(a + b)$ | Worst singularity margin $\mu$ |
   |---|---|---|
   | **Minimize Size** | $\approx 450.1\text{ mm}$ | $\approx 0.06$ |
   | **Balanced** | $\approx 461.4\text{ mm}$ ($a \approx 86.9,\; b \approx 143.8\text{ mm}$) | $\approx 0.44$ |
   | **Maximize Robustness** | $\approx 504.5\text{ mm}$ | $\approx 0.85$ |

4. **Check Structural Safety (Tab 5):** set **Active detail = `balanced`** and open **Tab 5**. The auto-sizer selects **$w = 20\text{ mm}$, $t = 3.0\text{ mm}$, M4 pins**, giving **overall $\text{SF} \approx 2.67$** governed by **Buckling (Link b)** (stance-load capacity $\approx 40.1\text{ N}$ at $\text{SF} = 1$).
5. **Try Failure Diagnostics (Tab 3):** with **Active detail = `balanced`**, tick **Lock a** and **Lock b** in Level 2, change **Width W** from `300` to **`240 mm`** in Level 1, and click **Run 3-Goal Optimize** again. The verdict switches to **INFEASIBLE**—open **Tab 3 (Violations)**, click `box_wall` (~93 failed frames, max overshoot $\approx 15.1\text{ mm}$), and step through the failing poses with **Next Failed** / **Show Worst Frame in Design & Motion**.

---

## 4. How the Algorithm Works (Core Equations)

### Kinematics & Design Space

Given fixed motor pivots $\mathbf{A}, \mathbf{B} \in \mathbb{R}^2$ separated by $d = \|\mathbf{B} - \mathbf{A}\|$, the optimizer searches over unlocked symmetric proximal and distal link lengths $(a, b)$ with total moving link length:

$$L = 2(a + b)$$

For each target foot position $\mathbf{p} = (x, y)^\top$, outward-knee closed-form inverse kinematics (IK) computes the proximal motor angles $\mathbf{q} = (q_1, q_2)^\top$ and knee coordinates $\mathbf{E}_1, \mathbf{E}_2$, paired with forward-kinematics (FK) branch verification and loop-closure residual checking ($\le 10^{-6}\text{ mm}$).

### Velocity Jacobian & Singularity Margins

Differentiating the two distal-link loop constraints $\mathbf{p} - \mathbf{E}_i(q_i) = b\,\mathbf{u}_i(\phi_i)$ ($i \in \{1, 2\}$) gives the velocity relationship:

$$\mathbf{A}\dot{\mathbf{p}} = \mathbf{B}\dot{\mathbf{q}}$$

where the rows of $\mathbf{A}$ are the distal-link unit vectors $\mathbf{u}_i = (\mathbf{p} - \mathbf{E}_i)/b$, and $\mathbf{B} = \operatorname{diag}\!\big(a\sin(\phi_1 - q_1),\; a\sin(\phi_2 - q_2)\big)$. This defines the two dimensionless singularity margins enforced across every trajectory sample ($\mu_1, \mu_2 \ge 0.05$ by default):

- **Serial (knee-lock) margin:**

$$\mu_1 = \min_{i \in \{1, 2\}} \left|\sin(\phi_i - q_i)\right|$$

- **Parallel (distal-collinearity) margin:**

$$\mu_2 = \left|\det \mathbf{A}\right|$$

### 3-Goal Differential Evolution Objectives

Over candidates satisfying all hard geometric, kinematic, continuity ($\Delta q \le 60^\circ$), knee-above-foot, and packaging-box constraints, Differential Evolution minimizes one objective per goal:

$$J_{\text{size}} = L$$

$$J_{\text{bal}} = L - 50M - 0.1C$$

$$J_{\text{rob}} = 0.25L - 200M - C$$

where $M = \min(\mu_1) + \min(\mu_2)$ is the sum of worst-case path singularity margins and $C = \min\!\big(\min(\text{knee}_y - \text{foot}_y),\; 50\text{ mm}\big)$ rewards knee-to-foot clearance.

### Coarse-to-Dense Verification & Fabrication Tolerance

Optimization searches on a **$4.0\text{ mm}$ coarse path grid** guarded by dense extreme-reach points, then promotes candidates to a **$0.8\text{ mm}$ dense verification grid** ($5\times$ sampling density) with local feasibility recovery / shrink-polish. Passing candidates are additionally checked at the four coupled fabrication-tolerance corners $(a \pm \delta,\; b \pm \delta)$.

### Quasi-Static Structural Screening

Distal links are screened as two-force members and proximal links as cantilevered beams under the factored landing load ($F_{\text{design}} = \text{load} \times 2.0$), checking net-section tension, compressive yield, single-shear pin shear, hole bearing, tear-out, and pinned-end Euler buckling:

$$P_{\mathrm{cr}} = \frac{\pi^2 E I}{(K\ell)^2}, \qquad I = \frac{w t^3}{12}, \qquad K = 1$$

---

## 5. Included Examples, CAD & Benchmark Data

- **Sample SolidWorks CAD Assembly ([`docs/cad/`](docs/cad/)):** [`five_bar_leg_assembly.step`](docs/cad/five_bar_leg_assembly.step) (multi-body STEP exported directly from Five-Bar Leg Studio V2) and [`five_bar_leg_assembly.SLDASM`](docs/cad/five_bar_leg_assembly.SLDASM) (verified SolidWorks assembly).
- **Benchmark Verification Data ([`benchmark_report_bundle/`](benchmark_report_bundle/)):** self-contained, code-free CSV/JSON/PNG archive covering analytical reference checks ([`case1/`](benchmark_report_bundle/case1/)), 30 seeded optimizations + tolerance corners + structural screening ([`case2/`](benchmark_report_bundle/case2/)), box-width transfer and sampling sensitivity ([`case3/`](benchmark_report_bundle/case3/)), [`summary.md`](benchmark_report_bundle/summary.md), and [`run_manifest.json`](benchmark_report_bundle/run_manifest.json).
- **Technical Appendices ([`docs/appendices/`](docs/appendices/)):** [`REPORT_APPENDICES.md`](docs/appendices/REPORT_APPENDICES.md) and [`REPORT_APPENDICES.html`](docs/appendices/REPORT_APPENDICES.html) documenting the full material library, all 66 catalog motors with datasheet URLs, and the hardware/BOM tables.

---

## 6. Repository Layout, Troubleshooting & Engineering Limits

### Repository Layout

```text
five-bar-leg-optimizer/
├── README.md                     # User guide and algorithm reference
├── LICENSE                       # MIT License
├── .gitignore
├── docs/
│   ├── appendices/               # Material, 66-motor catalog, and hardware/BOM tables
│   ├── cad/                      # Sample SolidWorks STEP and .SLDASM assembly
│   └── figures/                  # UI screenshots, trade-off plots, and SolidWorks views
├── benchmark_report_bundle/      # Code-free benchmark data, JSON records, and summaries
└── leg_studio_v2/
    ├── __main__.py               # Application entry point: python -m leg_studio_v2
    ├── requirements.txt          # Runtime Python dependencies
    ├── cad_export.py             # Multi-body STEP and STL export
    ├── solidworks_sketch.py      # SolidWorks-compatible R12 DXF path sketches
    ├── comparison.py             # Design snapshots and comparison metrics
    ├── comparison_tab.py         # Tab 6: Design Comparison UI
    ├── core/                     # Kinematics, paths, packaging, evaluator, 3-goal optimizer, I/O
    ├── engineering/              # Structural sizing, Z-stack BOM, motor control, STL export
    ├── ui/                       # PySide6 app, 2D canvas, OpenGL 3D simulator, panels, theme
    └── data/                     # materials.json, hardware_library.json, motor_catalog.csv
```

### Troubleshooting

- **`ModuleNotFoundError: leg_studio_v2`:** launch `python -m leg_studio_v2` from the repository root folder containing `leg_studio_v2/`.
- **Qt platform plugin error on Linux:** run inside a graphical desktop session (Qt cannot open a window over plain SSH without a display).
- **3D OpenGL unavailable in Tab 5:** update graphics drivers or run in a native desktop session, then click **Retry OpenGL** (BOM, structural calculations, and motor telemetry still function without OpenGL).
- **STEP export unavailable:** install CadQuery via `python -m pip install cadquery`; STL, DXF, CSV, and JSON exports work without CadQuery.
- **Results cleared after editing inputs:** changing the path, box, or motor coordinates invalidates earlier optimization results—click **Run 3-Goal Optimize** again.
- **Structural outputs blank or flagged:** engineering outputs are diagnostic-only until the dense feasibility check passes; inspect and resolve violations in Tab 3 first.

### Engineering Limits

- Loads are **quasi-static** (vertical ground reaction with a $2.0\times$ landing multiplier); **dynamic link inertia, impact transients, and fatigue are not modeled**.
- Distal links are modeled as two-force members with pinned-end Euler buckling ($K = 1$), proximal links as cantilevered members, and fasteners in single shear.
- [`materials.json`](leg_studio_v2/data/materials.json), [`hardware_library.json`](leg_studio_v2/data/hardware_library.json), and [`motor_catalog.csv`](leg_studio_v2/data/motor_catalog.csv) hold **nominal screening inputs**—always confirm motor ratings against manufacturer datasheets and validate 3D-printed parts with physical test coupons.

### License & Version Archive

Released under the [MIT License](LICENSE). The original V1 prototype is preserved on branch [`archive/v1`](https://github.com/HiIamCHM1/five-bar-leg-optimizer/tree/archive/v1) and tag [`v1.0-archive`](https://github.com/HiIamCHM1/five-bar-leg-optimizer/releases/tag/v1.0-archive).

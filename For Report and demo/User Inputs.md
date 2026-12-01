# Software user inputs

_All user-editable settings and selections in the current Five-Bar Robotic Leg Optimizer and Lab. Buttons that only run an action are omitted._

## Optimizer

### Paths and canvas

- **Show Advanced Settings:** show or hide the extra controls.
- **Built-in example:** `square-12mm`, `step-lift`, `sweep-open`, or `triangle-closed`.
- **Import CSV:** choose a two-column XY path file.
- **Closed path:** treat the selected path as open or closed.
- **Target path:** edit Path A (Walk) or Path B (Stair).
- **Enable path B (Stair):** include the second path in evaluation.
- **Smoothing:** drawn-path smoothing level from 0 to 10, using the slider or number box.
- **Canvas mode:**
  - View / Pan-Zoom
  - Place Motors by dragging A or B
  - Draw by clicking waypoints
  - Draw by freehand dragging
  - Move Path by dragging the whole curve
  - Click two points to place Motor A, then Motor B
- **Mouse and keyboard input:** click path points, drag a freehand stroke, drag a path, drag either motor, or click two motor positions. Escape cancels a pending Motor A. Right- or middle-drag pans, and the mouse wheel zooms.

### Gait preset library

- **Preset:** flat walk, fast diagonal trot, speed stress test, IBC stair ascent, or normalized stair ascent.
- **Scale mode:** Relative to H, Absolute (mm), or Original Robot.
- **Box fit with Packaging on:** auto-expand the box or scale the path to fit.
- **Keep current H:** preserve H when changing presets.
- **H:** hip height in mm.
- **Riser and Tread:** stair dimensions in mm.
- **Preset export folder:** destination for the preset CSV and JSON files.

### Packaging box and motors

- **Packaging mode:** enable or disable box-constrained design.
- **Box width and Box height:** packaging dimensions in mm.
- **Wall clearance:** required gap from the box walls in mm.
- **Motor A x/y and Motor B x/y:** motor coordinates in mm.
- **Keep A-B horizontal:** keep both motors at the same height.
- **Slide motor B:** allow the optimizer to move B along the A-B axis.

### Linkage and evaluation

- **a and b:** symmetric link lengths in mm. The displayed `d` value is read-only and always mirrors motor spacing.
- **Working mode:** O outward, X inward, left-left, or right-right.
- **Apply joint limits:** enable the lower and upper joint-angle limits in degrees.
- **mu1 threshold and mu2 threshold:** singularity-margin thresholds.
- **Max step:** maximum joint step in degrees.
- **Sample spacing:** path sampling spacing in mm.
- **Asymmetric links:** enable separate `a_L`, `b_L`, `a_R`, and `b_R` lengths in mm.
- **Toe length and Toe angle:** toe geometry in mm and degrees.
- **Knee ground-strike guard:** enable the ground check.
- **Ground clearance:** required ground gap in mm.

### Optimization, comparison, and playback

- **Optimization goal / active result:** Minimize Size, Balanced, or Maximize Robustness. Optimize runs all three; this chooses the primary result.
- **Search bounds:** lower and upper limits for `d`, `a`, and `b` in mm.
- **Seeds, Generations, and Population:** optimizer search settings.
- **Baseline d, a, b:** comparison dimensions in mm.
- **Goal overlays:** show any available combination of the three optimized goals.
- **Active detail:** choose which optimized goal drives the detailed results.
- **Animation speed:** 0.25x, 0.5x, 1x, 1.5x, 2x, or 3x.
- **Animation scrubber:** choose the playback position.
- **Chart toolbars:** pan or zoom charts and choose a file when saving a figure.
- **Export JSON/CSV:** these use automatic filenames and the current export folder; there is no separate filename field. CSV contains evaluated motion, not the target-path input.

## Robotic Leg Lab

### Leg designs

- **Active design:** select a design from the design list or comparison matrix.
- **Load JSON:** choose a saved candidate-design file.
- **Add/Edit Design dialog:** name, `d`, `a_L`, `b_L`, `a_R`, `b_R`, toe length, toe angle, and working mode.
- **Comparison sorting:** sort the matrix by its columns.

### Path and gait

- **Path Source:** Standard Walking Gait, Optimizer's Custom Path, or Gait Preset Library.
- **Ride height, Step length, and Foot lift:** gait geometry in mm.
- **Step period:** cycle duration in seconds.
- **Duty factor:** stance fraction of the cycle.
- **Samples:** number of path samples.
- **Auto-center stride:** center the stride at `x = d / 2`.
- **Fixed stride centre:** custom stride position in mm when auto-centering is off.
- **Preset inputs:** preset, scale mode, Keep current H, H, Period / Swing, Riser, and Tread.

### Loads, motors, and clearance

- **Stance load:** vertical foot load in N.
- **Stall, Peak, and Continuous torque:** motor limits in N m.
- **No-load and Max speed:** motor speed limits in rad/s.
- **Unspecified motor limits:** set a motor limit to zero to display `not specified`.
- **Min gap:** minimum physical clearance in mm.
- **Min hinge:** minimum hinge angle in degrees.
- **Motor radius:** motor housing radius in mm.

### Results and playback

- **Rank by:** Total Length, Actuator Margin, or Physical Clearance.
- **Animation speed:** 0.5x, 1x, or 2x.
- **Animation scrubber:** choose the gait-frame position.
- **Sync with animation:** synchronize the clearance view with playback.
- **Zoom to operating loops:** change the torque-speed plot view.
- **Chart toolbars:** pan or zoom each chart and choose a file when saving a figure.

## Motor Catalog

- **Search:** filter by manufacturer, model, ID, part number, or notes.
- **Type filter:** All, integrated geared actuator, smart servo, or motor gearbox assembly.
- **Include incomplete-spec motors:** allow provisional motors in evaluation.
- **Editable table cells:** Manufacturer, Model, Type, Voltage, Gear Ratio, Stall Torque, Peak Torque, Continuous Torque, No-Load Speed, Max Speed, Width x Height x Depth, Mass, Price, Currency, and Notes.
- **Blank numeric cells:** leave a numeric value unspecified.
- **Row content:** add a blank motor row or delete selected rows.
- **Motor selection:** select a table row or recommendation to send to Leg Lab.
- **Load/Save CSV:** choose the motor-catalog input or output file.

## Optional startup inputs

- `--path <file.csv>` loads an XY path at startup.
- `--closed` treats that path as closed.

_Source check: [Optimizer UI](../src/five_bar/app.py), [Leg Lab UI](../src/five_bar/leg_lab.py), and [Motor Catalog UI](../src/five_bar/motor_catalog_tab.py)._

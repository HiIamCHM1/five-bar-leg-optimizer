# Task 05: Packaging Bounding Box, Custom Motor Placement & Interactive Path Drawing

Extend the application so users can define a physical rectangular packaging box with wall clearance, place motors A and B inside the box, draw target trajectories directly on a 5x5 gridded canvas (both click-to-place waypoints and freehand drag with 0..10 smoothing), and optimize link dimensions strictly inside the box.

## Non-Breaking Rule

All existing 144+ tests in `tests/test_kinematics.py`, `tests/test_evaluator.py`, `tests/test_optimizer.py`, `tests/test_io.py`, `tests/test_diagnostics.py`, and `tests/test_app.py` MUST remain 100% green. Keep `kinematics.py`, `evaluator.py`, `optimizer.py`, and `types.py` untouched (or backward-compatible with zero signature breakage) by implementing the headless box/frame/smoothing logic in `src/five_bar/packaging.py`.

## Scope

| File | Action |
|------|--------|
| `src/five_bar/packaging.py` | New headless module (zero Qt imports): `PackagingBox`, `MotorMount`, 2D box<->local rigid transforms, cursor clamping, non-destructive `0..10` path smoothing, envelope evaluation, and constrained `[a, b]` / `[d, a, b]` optimization. |
| `src/five_bar/io.py` | Extend JSON export (or add `export_packaged_json`) to include box dimensions, clearance, motor A/B box coordinates, and envelope verdict when active. |
| `src/five_bar/diagnostics.py` | Optional `box: PackagingBox | None = None` overlay drawing outer walls, inner clearance dashed border, and 5x5 major grid with cell scale label. |
| `src/five_bar/app.py` | Add interactive Canvas Editor & Packaging Box controls, motor placement, click-waypoint + freehand drawing, synced 0..10 smoothing slider + spinbox, and strict "OUT OF BOX — No valid output" state. |
| `tests/test_packaging.py` | New headless test suite covering all math, clamping, smoothing, and envelope optimization gates. |
| `tests/test_app_canvas.py` | New offscreen PySide6 GUI tests (`@pytest.mark.gui`) verifying clamping, synced slider/spinbox, motor dragging, and out-of-box rejection banner. |

## Mathematical & UX Specification

### 1. Packaging Box, Clearance & 5x5 Grid (`PackagingBox`)
- Box coordinates use millimetres with origin `(0, 0)` at bottom-left, `+X` right in `[0, width_mm]`, `+Y` up in `[0, height_mm]`.
- Defaults: `width_mm = 250.0`, `height_mm = 250.0`, `wall_clearance_mm = 5.0` (`clearance >= 0`).
- Safe inner envelope is `[x_min, x_max] x [y_min, y_max] = [c, W - c] x [c, H - c]`. If `2 * c >= W` or `2 * c >= H`, the box is invalid/degenerate (`envelope` failure).
- Canvas renders:
  1. Bold outer boundary `[0, W] x [0, H]`.
  2. Dashed inner clearance boundary `[c, W - c] x [c, H - c]` (shaded outside to show the forbidden wall margin).
  3. **5 x 5 major grid** dividing `[0, W]` into 5 equal columns (`cell_w = W / 5`) and `[0, H]` into 5 equal rows (`cell_h = H / 5`), with an on-canvas label: `"5x5 Grid | 1 cell = {cell_w:.1f} x {cell_h:.1f} mm"`.

### 2. Custom Chassis Motor Placement (`Option A`)
- User defines `Motor A (x_A, y_A)` and `Motor B (x_B, y_B)` inside the safe inner box via either spinboxes or direct mouse dragging on the canvas (clamped to `[c, W - c] x [c, H - c]`).
- Defaults for a `250 x 250` box: `A = (65.0, 210.0)`, `B = (185.0, 210.0)` (`d = 120.0 mm`).
- Provide a `"Keep A-B horizontal"` checkbox (when checked, dragging/editing `A_y` or `B_y` syncs `y_B = y_A`).
- Require `||B - A|| >= 1e-3 mm` (otherwise report `'envelope'` / degenerate mount).
- **Optimizer freedom (`Option A`):**
  - **Default (`allow_slide_b = False`):** `A` and `B` stay locked where the user placed them (`d = ||B - A||` fixed). `optimize_packaged_design` searches 2D `[a, b]` inside `a_bounds x b_bounds`.
  - **Optional checkbox (`allow_slide_b = True`, "Allow optimizer to slide B along A-B axis"):** Keeps `A` and unit axis `e_x = (B - A)/||B - A||` fixed, clamps upper `d` bound so `A + d * e_x` stays inside `[c, W - c] x [c, H - c]`, and searches 3D `[d, a, b]`.

### 3. Moving-Link Envelope Check & Penalty
- Transform target box path into local chassis frame `A_local = (0,0), B_local = (d,0)`, run core `evaluate_design`, and transform tracked knees `E_k, F_k` and reconstructed foot `P_k` back to box coordinates at every valid sample.
- Check `A`, `B`, and all valid `E_k`, `F_k`, `P_k` against `[c, W - c] x [c, H - c]` (tolerance `1e-9 mm`).
- Compute continuous overshoot `envelope_violation` = sum of `max(0, c - x) + max(0, x - (W - c)) + max(0, c - y) + max(0, y - (H - c))` across `A`, `B`, and all valid `E_k, F_k, P_k` (plus any target path points outside the safe box).
- If `envelope_violation > 0`:
  - Candidate is **infeasible** with `'envelope'` included in `rejection_reasons` (sorted, unique) and `violations["envelope"] = envelope_violation`.
  - Objective switches to the dominance penalty `(L_max + 1000.0) + sum_k w_k * violation_k + 1000.0 * envelope_violation + 0.01 * (2a + 2b)` so DE smoothly pulls knees inside the box and no out-of-box candidate can ever beat an in-box design.
- Re-verify the winning design at `5x` denser sampling (`verify_density_factor = 5.0`), checking envelope containment on all dense frames too.
- **Strict UI No-Output Rule:** Whenever `Analyze` or `Optimize` fails envelope containment (either because no in-box design exists or current links swing outside the box), the UI status banner displays `"OUT OF BOX — Linkage exceeds packaging envelope (no valid design output)"`, highlights out-of-box joints/bars in red on the canvas, clears/disables "selected valid output" summary numbers, and marks `feasible: false` with `"envelope"` in any diagnostic report.

### 4. Interactive Path Drawing & Synced 0..10 Smoothing
- Add canvas interaction modes selectable via toolbar/radio buttons:
  1. **`View / Pan-Zoom`** (standard inspection)
  2. **`Place Motors (Drag A / B)`**
  3. **`Draw: Click Waypoints`** (left-click appends waypoint; `Undo Last Point` removes last; `Clear Path` resets)
  4. **`Draw: Freehand Drag`** (left-press + drag records stroke points spaced `>= 1.5 mm` apart; mouse-release finalizes stroke)
- **Real-time Cursor Clamping:** During motor dragging, waypoint clicking, and freehand dragging, clamp `(x, y)` in real time to `[c, W - c] x [c, H - c]`.
- **Non-Destructive Smoothing (`level` in `0..10`):**
  - Provide BOTH a horizontal `QSlider(0..10)` AND a `QSpinBox(0..10)`双向-synced (`valueChanged` updates each other without signal loops).
  - `level = 0`: returns exact `raw_points` unchanged.
  - `level = 1..10`: applies `level` passes of corner-cutting / symmetric 3-point smoothing (wrapping around endpoints when `closed=True`, pinning exact first and last points when `closed=False`), then clamps to `[c, W - c] x [c, H - c]`. Editing the slider/spinbox re-runs `smooth_path_points(raw_points, level, closed)` live on the canvas!

## Gates (`tests/test_packaging.py` & `tests/test_app_canvas.py`)

1. `test_clamp_point_respects_box_and_clearance`: Points outside `[0, W] x [0, H]` or inside the wall clearance strip clamp strictly to `[c, W - c] x [c, H - c]`.
2. `test_world_local_transform_round_trips_tilted_motors`: For tilted motors `A=(40, 200), B=(180, 175)`, world->local maps `A->(0,0)` and `B->(d,0)`, and local->world recovers arbitrary points to `1e-12 mm`.
3. `test_in_box_design_passes_envelope`: Known compact trajectory and `[a, b]` whose knees stay well inside `[5, 245] x [5, 245]` returns `feasible=True` and `envelope_violation == 0.0`.
4. `test_knee_swinging_outside_box_is_rejected`: Foot path stays inside the box, Motors A & B stay inside the box, but large `[a, b]` pushes left knee `E_x < c` during motion -> `feasible=False`, `'envelope'` in `rejection_reasons`, `violations['envelope'] > 0`.
5. `test_wall_clearance_rejects_bar_rubbing_wall`: Knee at `x = 3.0 mm` passes when `clearance = 0.0 mm` and fails with `'envelope'` when `clearance = 5.0 mm`.
6. `test_shrinking_box_flags_existing_path_or_motor`: Shrinking `width_mm` so `B_x > W - c` immediately flags `'envelope'` without crashing.
7. `test_locked_motors_optimizes_ab_with_fixed_d`: With `allow_slide_b=False`, `optimize_packaged_design` preserves `A` and `B` (`d` unchanged to `1e-12`) and finds a shorter feasible `[a, b]` strictly inside the box.
8. `test_sliding_motor_b_optimizes_d_along_ab_axis_inside_box`: With `allow_slide_b=True`, optimized `B` lies strictly on the ray from `A` along `e_x` and stays inside `[c, W - c] x [c, H - c]`.
9. `test_infeasible_tight_box_reports_failure_no_false_output`: When the box is too tight for any reachable `[a, b]` in bounds to keep knees inside, `result.success` is `False` and `'envelope'` is reported.
10. `test_smoothing_level_zero_is_identity`: `smooth_path_points(pts, level=0, closed=...)` equals `pts` bit-for-bit.
11. `test_smoothing_is_nondestructive_and_reduces_sharp_corners`: Increasing `level` from `0` to `5` reduces max turning angle on a jagged polyline; returning `level` to `0` restores original `raw_points`; open paths preserve exact start/end points.
12. `test_gui_smoothing_slider_and_spinbox_stay_synced`: Changing the slider updates the spinbox to the exact integer `0..10` and vice versa (`QT_QPA_PLATFORM=offscreen`).
13. `test_gui_freehand_and_waypoint_clicks_clamp_to_safe_box`: Simulated mouse clicks/drags outside `[c, W - c] x [c, H - c]` record clamped coordinates inside the safe box.
14. `test_gui_renders_5x5_grid_and_out_of_box_banner`: Assert the 5x5 grid lines and cell-dimension label exist on the canvas axes, and an out-of-box configuration triggers the `"OUT OF BOX"` status state.

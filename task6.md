# Task 06: Real-Time UI, Asymmetric Links, Rigid Toe Extension, Dual-Path Mode, Ground Guard & Robustness

Upgrade the five-bar design suite with real-time 30 ms parameter preview, a non-cramped 3-tab sidebar with scroll-wheel protection, stationary outside-axes legend & bar-length cards, reliable motor dragging, asymmetric link lengths, rigid foot/toe extension, dual-trajectory optimization, knee ground-strike protection, and kinematic/tolerance robustness modes.

## Non-Breaking Rule

All 187 existing tests in `tests/` MUST remain 100% green. Keep `types.py`, `kinematics.py`, `evaluator.py`, `optimizer.py`, and existing functions in `packaging.py` backward-compatible by implementing the generalized asymmetric/toe/multi-path/robustness engine in `src/five_bar/extended.py` (zero Qt imports).

## Scope

| File | Action |
|------|--------|
| `src/five_bar/extended.py` | New headless module (zero Qt imports): `ExtendedLinkParams`, asymmetric + rigid-toe vectorized IK/FK/margins, ground-clearance check, dual-path evaluation, `±tol_mm` dimensional perturbation robustness check, and `size` / `balanced` / `robust` SciPy DE optimization. |
| `src/five_bar/diagnostics.py` | Pin legend outside plot border (`bbox_to_anchor=(1.02, 1.0)`), add stationary color-coded Link Dimension & Robustness card in the right margin, render rigid toe segment `P -> T` and optional `Path B`. |
| `src/five_bar/io.py` | Include asymmetric lengths, toe extension, dual-path summary, ground guard, and robustness metrics in JSON/CSV export when active. |
| `src/five_bar/app.py` | 30 ms debounced real-time updates, 3-tab scrollable sidebar (`minHeight <= 760 px`) with `WheelGuardFilter`, 20 px motor hit-testing + auto-uncheck toolbar pan/zoom + right-drag camera pan, and UI controls for Asymmetric, Toe Extension, Path B, Ground Guard, and Robustness Mode. |
| `tests/test_extended.py` | New headless pytest suite covering asymmetric IK/FK, rigid toe geometry, dual-path optimization, ground guard, and tolerance robustness. |
| `tests/test_app_v3.py` | New offscreen PySide6 GUI tests (`@pytest.mark.gui`) verifying window min-height `<= 780 px`, wheel-guard behavior, live parameter updates, outside-axes legend placement, and motor dragging. |

## Mathematical & UX Specification

### 1. Asymmetric Links & Rigid Toe Extension (`ExtendedLinkParams`)
- Parameters: `d > 0`, `a_l > 0`, `b_l > 0`, `a_r > 0`, `b_r > 0`, `toe_length_mm >= 0.0` (default `0.0`), `toe_angle_deg` in `(-180, 180]` (default `0.0` deg = straight continuation of `E -> P`).
- Helper `ExtendedLinkParams.from_symmetric(d, a, b, toe_length_mm=0.0, toe_angle_deg=0.0)` sets `a_l=a, b_l=b, a_r=a, b_r=b`.
- Total moving-link length: `total_length = a_l + b_l + a_r + b_r + toe_length_mm`.
- Rigid shin triangle `E - P - T` constants:
  - `delta = deg2rad(toe_angle_deg)`
  - `b_eff = hypot(b_l + toe_length_mm * cos(delta), toe_length_mm * sin(delta))`
  - `alpha_ext = atan2(toe_length_mm * sin(delta), b_l + toe_length_mm * cos(delta))`
- **Vectorized IK (`target_toe_T -> E, F, P, q1, q2`):**
  1. Left knee `E`: `chain_knees(T_local, (0, 0), a_l, b_eff, sigma_l)`.
  2. Compute `psi1 = atan2(T_y - E_y, T_x - E_x)`, `phi1 = psi1 - alpha_ext`, and hinge `P_local = E + b_l * [cos(phi1), sin(phi1)]`.
  3. Right knee `F`: `chain_knees(P_local, (d, 0), a_r, b_r, sigma_r)`.
  4. Actuated angles `q1 = wrap_to_pi(atan2(E_y, E_x))`, `q2 = wrap_to_pi(atan2(F_y, F_x - d))`.
- **Vectorized Asymmetric FK (`q1, q2 -> E, F, P, T`):**
  - Intersect `Circle(E, b_l)` and `Circle(F, b_r)` using `x = (dist^2 + b_l^2 - b_r^2) / (2 * dist)` and `h = sqrt(max(0, b_l^2 - x^2))`, ordered by `sigma_FK = sign(((F - E) x (P - E))_z)` (`+1` at tangency).
  - Recover `phi1 = atan2(P_y - E_y, P_x - E_x)` and `T_local = P_local + toe_length_mm * [cos(phi1 + delta), sin(phi1 + delta)]`.
- **Singularity Margins:**
  - `mu1`: when `toe_length_mm == 0`, `min(|sin(phi1 - q1)|, |sin(phi2 - q2)|)`; when `toe_length_mm > 0`, `min(|sin(psi1 - q1)|, |sin(phi1 - q1)|, |sin(phi2 - q2)|)` in `[0, 1]`.
  - `mu2`: `|sin(phi2 - phi1)|` in `[0, 1]` (distal hinge `E-P-F` collinearity).

### 2. Packaging Envelope & Knee Ground-Strike Guard
- **Envelope containment:** Check `A, B, E_k, F_k, P_k, T_k` in box coordinates against `[c, W - c] x [c, H - c]`. By segment convexity, all 4 bars plus rigid toe `P -> T` stay strictly inside the safe box.
- **Ground-Strike Guard (`ground_guard_enabled: bool = True`, `ground_clearance_mm: float = 0.0`):**
  - At every valid sample `k` in box/world coordinates (`+Y` up), the ground-contact reference height is the active end-effector height `y_ref_k = T_box_y[k]`.
  - Require `E_box_y[k] >= y_ref_k + ground_clearance_mm` and `F_box_y[k] >= y_ref_k + ground_clearance_mm` (and when `toe_length_mm > 0`, `P_box_y[k] >= y_ref_k`).
  - Sum any downward overshoot into `violations["ground"]`; if `> 0`, include `'ground'` in `rejection_reasons`.

### 3. Dual-Path ("Multi-Gait") Evaluation & Optimization
- Support optional `secondary_path: TaskPath | None = None` (`Enable Secondary Path B`).
- When enabled, a candidate design is evaluated on BOTH `Path A` and `Path B` in the **same working mode** `(sigma_L, sigma_R)` and **same motor mount / packaging box**.
- Overall `feasible = report_A.feasible and report_B.feasible`. Violations sum across both paths; observed margins report `min(obs_A, obs_B)`.
- Canvas editor provides a `Target Path: [Path A (Walk)] / [Path B (Stair)]` selector so the user can draw/smooth/clear either curve independently inside the box, and the Animation tab lets the user toggle `Animate Path A` vs `Animate Path B`.

### 4. Kinematic & Fabrication-Tolerance Robustness (Zero Fake FEA)
- **Tolerance Check (`check_tolerance_robustness`):** Perturb `(a_l, b_l, a_r, b_r)` across `±tol_mm` corners (default `tol_mm = 0.5 mm`; 4 corners `[±tol, ±tol]` when symmetric, 16 corners when asymmetric) and evaluate feasibility:
  - Report `tol_pass_ratio` (e.g. `1.0` = 100% pass at `±0.5 mm`), `tol_pass_count`, `tol_total_count`, and `tol_worst_margin`.
- **Optimization Objective Modes (`objective_mode` in `{"size", "balanced", "robust"}`):**
  - Set penalty floor `P_floor = L_max_ext + 2000.0` (where `L_max_ext = a_l_max + b_l_max + a_r_max + b_r_max + toe_length_mm`), guaranteeing every feasible score is strictly `< P_floor`:
    - `"size"`: `L_total`
    - `"balanced"`: `L_total + 150.0 * (1.0 - min(obs_mu1_min, obs_mu2_min))`
    - `"robust"`: `500.0 * (1.0 - min(obs_mu1_min, obs_mu2_min)) + 0.05 * L_total`

### 5. UI Ergonomics, Real-Time Preview & Stationary Visuals
1. **Real-Time Live Updates (`30 ms` debounce):** Any edit to link lengths, toe length/angle, mode, box dimensions/clearance, motor positions, smoothing, or ground guard triggers a single-shot `30 ms` `QTimer` updating the Mechanism, Animation trajectory, Margins, Violations, and summary cards live without clicking `Analyze`. (Keep `Analyze` button working too for backward test compatibility.)
2. **3-Tab Sidebar + Wheel Guard (Fix `minHeight = 1893` bug):**
   - Organize left controls into a `QTabWidget` (`1. Box & Paths`, `2. Linkage & Toe`, `3. Optimize & Export`), each inside a `QScrollArea`, keeping `MainWindow.minimumSizeHint().height() <= 760` so zero `QWindowsWindow::setGeometry` warnings happen.
   - Install a `WheelGuardFilter` on all `QAbstractSpinBox`, `QComboBox`, and `QSlider` controls (`FocusPolicy = StrongFocus`) so mouse-wheel events scroll the sidebar unless the user explicitly clicked to focus that input widget.
3. **Pinned Outside Legend & Stationary Bar-Length Card:**
   - Never use `loc="best"` inside the animated box! Reserve right figure margin (`subplots_adjust(right=0.72)`) and pin the legend at `bbox_to_anchor=(1.02, 1.0), loc="upper left"`.
   - Below the legend in the right margin, display a **stationary Dimension & Robustness Card** with color-matched indicators showing exact current lengths (`d`, `a_L`, `b_L`, `a_R`, `b_R`, `Toe L_ext @ angle`), `Worst Margin`, and `±0.5 mm Tolerance` status—never moving with the bars!
4. **Effortless Motor Dragging vs. View Pan:**
   - Selecting `Place Motors`, `Click Waypoints`, or `Freehand` automatically unchecks Matplotlib toolbar Pan/Zoom modes if active.
   - Render Motors `A` and `B` with clear `10 pt` markers + subtle hover halo and a **20-pixel screen-space hit radius** (cursor changes to open/closed hand on hover/drag; allow direct left-drag of `A` or `B` in `View` mode too when clicking within 20 px of a motor).
   - Bind **Right-Click Drag** (and Middle-Click Drag) to pan the viewport smoothly in ANY mode so users never confuse panning with motor dragging.

## Gates (`tests/test_extended.py` & `tests/test_app_v3.py`)

1. `test_symmetric_zero_toe_matches_core_evaluator_bit_for_bit`: `ExtendedLinkParams.from_symmetric(120, 90, 60, toe_length_mm=0)` matches core `evaluate_design` angles, knees, residuals, and `mu1/mu2` to `1e-12`.
2. `test_asymmetric_ik_fk_round_trip`: With `a_l=95, b_l=70, a_r=80, b_r=85`, 100 reachable poses round-trip `IK -> Asymmetric FK -> Toe/Foot` within `1e-8 mm` and `1e-8 rad`.
3. `test_rigid_toe_extension_preserves_triangle_distances`: With `toe_length_mm=35, toe_angle_deg=20`, across an entire path `||P - E|| == b_l`, `||T - P|| == 35`, `||T - E|| == b_eff` to `1e-9 mm`, and `T` matches the target path to `1e-9 mm`.
4. `test_toe_extension_checked_against_packaging_box`: A design where `A, B, E, F, P` stay inside the box but extended `Toe T` crosses `y < c` is rejected with `'envelope'`.
5. `test_ground_guard_rejects_knee_below_foot_and_passes_normal_posture`: A drooping-knee configuration with `E_y < T_y` fails with `'ground'` when `ground_guard_enabled=True` and passes when `ground_guard_enabled=False`.
6. `test_dual_path_optimization_satisfies_both_walk_and_stair_paths`: `optimize_extended_design` with both `Path A` (flat step) and `Path B` (elevated step) finds a single linkage where BOTH `report_a.feasible` and `report_b.feasible` are `True`.
7. `test_robust_mode_achieves_higher_min_margin_than_size_mode`: On the same task, `objective_mode="robust"` yields a strictly larger `min(obs_mu1_min, obs_mu2_min)` than `objective_mode="size"`, while `objective_mode="size"` yields smaller or equal `total_length`.
8. `test_tolerance_perturbation_distinguishes_fragile_vs_robust_design`: Near-boundary design fails at least one `±0.5 mm` corner (`tol_pass_ratio < 1.0`), whereas a well-margined design passes all corners (`tol_pass_ratio == 1.0`).
9. `test_gui_window_min_height_fits_standard_laptop_screen`: Main window `minimumSizeHint().height() <= 780` (`QT_QPA_PLATFORM=offscreen`), eliminating the `1893 px` geometry overflow.
10. `test_gui_wheel_guard_blocks_unfocused_spinbox_scroll`: Sending a `QWheelEvent` to an unfocused spinbox leaves its value unchanged.
11. `test_gui_realtime_spinbox_edit_updates_report_without_clicking_analyze`: Changing `a` spinbox triggers live evaluation within 100 ms (`QTest.qWait(80)`) and updates the displayed objective and stationary dimension readout.
12. `test_gui_legend_is_pinned_outside_axes_and_motor_drag_moves_pivot`: Legend `bbox_to_anchor` sits outside `[0, 1]` axes interior so it never collides with animated links, and simulated left-press + drag on Motor A updates `A`'s box coordinates.

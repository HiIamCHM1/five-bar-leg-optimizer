# Cross-platform Light/Dark UI — Five-Bar Leg Studio V2.0

## Runtime and scope

- PySide6 `>=6.6`, Matplotlib `>=3.8`; tested with PySide6/Qt 6.12.1 and Matplotlib 3.11.2.
- Fusion is selected before any window. Explicit palettes/QSS do not depend on the host OS appearance.
- **Light** is the first-run default and follows the supplied Windows 11 appearance. **View → Theme → Light / Dark** switches immediately.
- `QSettings` stores `appearance/theme` under the stable `FiveBarLegStudio` organization/application identity. Invalid stored values safely fall back to Light.
- No dependencies were added. Optimization, engineering calculations, project formats, exports, playback, and mouse interactions are unchanged.

## Root causes corrected

1. Native platform styling and OS light/dark palettes mixed with partial hard-coded light styling.
2. Fixed sidebar/goal widths assumed Windows font metrics; internal `QToolBox` page scrollbars caused horizontal overflow.
3. Native tabs/group boxes and unstyled buttons/combos/spin boxes had inconsistent geometry and disabled/checked states.
4. Pixel-sized telemetry fonts and independent white Matplotlib defaults conflicted with native widgets.
5. Status, link, boundary, overlay, and figure colors were scattered across UI modules.

## Implementation

- `ui/theme.py` owns both token sets, active/disabled palettes, global QSS, system point fonts, semantic status/badge properties, responsive control helpers, QSettings, SVG icon selection, and Matplotlib theming.
- Existing figures are live-recolored on a switch: lines, markers, patches, boundary fill, text/cards, legends, 3D collections, and waveform artists. Alpha is preserved. New paths/goals/assembly links resolve the active token set rather than startup constants.
- `ui/app.py` adds the exclusive Theme actions, persists changes, rethemes the widget tree, and preserves the project. Sidebar width is font-metric-derived; outer and internal horizontal scrollbars are disabled.
- Tabs use explicit padding, non-elided titles, full-title tooltips, and scroll buttons only for genuine overflow. Group-box titles use consistent margins/subcontrols.
- `ui/canvas.py` reserves a legend column, fits legend typography responsively without clipping, and spaces ticks for both system-font families.
- `ui/panels.py` and `ui/simulator.py` theme every 2D/3D figure and telemetry state. Measurement/speed table columns stretch to the available width; simulator camera controls use a second row at compact widths.
- `ui/icons/*.svg` provides DPR-safe checkmarks and theme-appropriate arrows.
- Qt 6 native high-DPI handling remains enabled; QtAgg retains its devicePixelRatio resize path.

## Contrast and state verification

Automated WCAG relative-luminance tests run in **both themes** for normal, muted, disabled, selected, tooltip, info, success, warning, error, and badge text. Every tested text/background pair is at least 4.5:1. Plot line colors have a separate >=3:1 non-text check. Live-switch tests cover design links, boundary/fill alpha, the Robustness & Objective card, assembly links/motor bodies, new paths after switching, persisted settings, and unchanged serialized project state.

## Before / Light / Dark evidence

The same-state after images use the original unoptimized Flat Walk/default-design state. The linked native images additionally contain populated results, engineering data, and telemetry.

| Workspace | Before | Light after | Dark after | Populated native checks |
| --- | --- | --- | --- | --- |
| Design & Motion | [Before](ui-before/design-motion.png) | [Light](ui-light/design-motion.png) | [Dark](ui-dark/design-motion.png) | [Light 1280×800](ui-macos-light/design-motion-1280x800.png) · [Dark 1280×800](ui-macos-dark/design-motion-1280x800.png) |
| Margins | [Before](ui-before/margins.png) | [Light](ui-light/margins.png) | [Dark](ui-dark/margins.png) | [Light populated](ui-macos-light/margins-1600x1000.png) · [Dark populated](ui-macos-dark/margins-1600x1000.png) |
| Violations | [Before](ui-before/violations.png) | [Light](ui-light/violations.png) | [Dark](ui-dark/violations.png) | [Light populated](ui-macos-light/violations-1600x1000.png) · [Dark populated](ui-macos-dark/violations-1600x1000.png) |
| Measurements & Multi-Speed | [Before](ui-before/measurements-multi-speed.png) | [Light](ui-light/measurements-multi-speed.png) | [Dark](ui-dark/measurements-multi-speed.png) | [Light tables](ui-macos-light/measurements-multi-speed-1600x1000.png) · [Dark tables](ui-macos-dark/measurements-multi-speed-1600x1000.png) · [Light loop](ui-macos-light/measurements-torque-speed-loop-1600x1000.png) · [Dark loop](ui-macos-dark/measurements-torque-speed-loop-1600x1000.png) |
| Load Capacity, Assembly BOM & Exports | [Before](ui-before/load-assembly-exports.png) | [Light](ui-light/load-assembly-exports.png) | [Dark](ui-dark/load-assembly-exports.png) | [Light 1280×800](ui-macos-light/load-assembly-exports-1280x800.png) · [Dark 1280×800](ui-macos-dark/load-assembly-exports-1280x800.png) |

The application has five combined primary workspaces, not nine independent tabs. Both nested Measurements tabs are included.

### Sidebar and transient UI

Each `QToolBox` section was selected and captured individually.

- Level 1: [Before](ui-before/sidebar-level-1.png) · [Light](ui-macos-light/sidebar-level-1.png) · [Dark](ui-macos-dark/sidebar-level-1.png)
- Level 2: [Before](ui-before/sidebar-level-2.png) · [Light](ui-macos-light/sidebar-level-2.png) · [Dark](ui-macos-dark/sidebar-level-2.png) — complete title, no horizontal scrollbar
- Level 3: [Before](ui-before/sidebar-level-3.png) · [Light](ui-macos-light/sidebar-level-3.png) · [Dark](ui-macos-dark/sidebar-level-3.png) — readable disabled thickness control
- Theme menu: [Light checked](ui-light/theme-menu.png) · [Dark checked](ui-dark/theme-menu.png)
- Disabled playback/profile: [Light](ui-macos-light/load-assembly-exports-disabled.png) · [Dark](ui-macos-dark/load-assembly-exports-disabled.png)
- File dialog: [Light](ui-macos-light/file-dialog.png) · [Dark](ui-macos-dark/file-dialog.png)
- Message box: [Light](ui-macos-light/message-box.png) · [Dark](ui-macos-dark/message-box.png)
- Tooltip: [Light](ui-macos-light/tooltip.png) · [Dark](ui-macos-dark/tooltip.png)

The application does not create runtime `QMessageBox` dialogs; that capture is a theme smoke test.

## Verification results

- Baseline before edits: **66 passed, 1 skipped**.
- Final suite: **82 passed, 1 skipped** (the optional V1 parity test skips when V1 is absent).
- `scripts/check_project.py`: compile, symbol-table, unused-import, and import checks pass.
- Each theme: **26 offscreen images** and **25 native Cocoa/Retina images**, covering all workspaces and both 1600×1000 and exactly 1280×800. Additional tests cover 1920×1200.
- Native window/canvas DPR: **2.0**. Icons remain vector-based or are tinted at the current DPR.
- Capture-time assertions reject legend clipping and adjacent x-tick overlap. All sidebar sections, disabled controls, menu actions, tooltips, file dialogs, and message boxes were visually reviewed.
- Temporary INI-backed QSettings tests verify first-run Light, Light/Dark persistence, and invalid-value fallback without changing the user's real settings.
- Independent standards and spec reviews found no remaining concrete violations after fixes for legend handles, narrow-canvas wrapping, `b_R` theme contrast, and direct-construction startup ordering.

Reproduce from the repository root:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest leg_studio_v2/tests -q
python leg_studio_v2/scripts/check_project.py
python leg_studio_v2/scripts/verify_cross_platform_ui.py --theme light
python leg_studio_v2/scripts/verify_cross_platform_ui.py --theme dark
python leg_studio_v2/scripts/verify_cross_platform_ui.py --native --theme light --output leg_studio_v2/verification/ui-macos-light
python leg_studio_v2/scripts/verify_cross_platform_ui.py --native --theme dark --output leg_studio_v2/verification/ui-macos-dark
```

## Remaining platform differences / limits

- No physical Windows 11 host is available here. The shared Fusion/system-font path and offscreen tests cover the implementation, but a native Windows visual pass is still recommended.
- macOS window chrome/menu integration remains native. Windows and macOS intentionally use their own general system fonts, so wrapping need not be pixel-identical; metric-based layouts and responsive plot typography handle the difference.
- The host macOS appearance setting was not toggled. Native Cocoa captures and automated light/dark preexisting-palette tests verify that the selected application theme is independent of that setting.
- Matplotlib may emit a non-fatal `tight_layout` warning during hidden/small-panel resizing. Final visible plots were inspected, and the capture-time clipping/overlap assertions pass.

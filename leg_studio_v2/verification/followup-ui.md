# Five-Bar Leg Studio V2.0 — follow-up UI verification

Baseline commit: `89c40ec` (`82 passed, 1 skipped`). Final validation used native macOS Cocoa on a Retina display (DPR 2), Fusion, `.AppleSystemUIFont` 13 pt, PySide6 6.12.1, Matplotlib 3.11.2, pyqtgraph 0.14.0, and PyOpenGL 3.1.10.

## Renderer choice

**pyqtgraph.opengl + PyOpenGL** was selected. Its lightweight viewer layer uses the existing Qt OpenGL widget integration, exposes `GLMeshItem`/VBO vertex updates, permits explicit translucent depth-write control, and kept native dependencies small. **PyVista + pyvistaqt + VTK** was evaluated as the acceptable heavier alternative: its high-quality high-level rendering is useful for general scientific meshes, but the large VTK runtime and second scene/interactor abstraction were unnecessary for this small rigid assembly. Both routes target Qt on macOS and Windows; only the macOS native route was executed here.

## Root causes and fixes

1. **Toolbox headers:** the private `QToolBoxButton` layout supplied a 24 px header for a 16 px system font despite 7 px QSS padding. On this Qt/macOS combination, `QToolBox::tab` also ignored QSS `min-height`. The QSS now computes its minimum from `QFontMetrics`, and `ElidingToolBox` mirrors `font height + 16 px` as a minimum (not a fixed height). Headers are 32 px natively. Narrow headers elide and retain the full item/button tooltip. `QGroupBox` top spacing is also font-derived; the boundary-box title was checked at its scroll position.
2. **Mnemonic underscores:** the three workspace titles contained raw `&`. They now use `&&`; tooltips show one `&`. `&View` and `&Theme` remain intentional menu shortcuts. No other unintended button, tab, menu, or group-box mnemonic was found.
3. **2D canvas:** `subplots_adjust(right=0.47)`, an outside legend, `adjustable="box"`, and a figure-space summary card reserved a mostly empty second column. The canvas now uses constrained layout, equal aspect with `datalim`, aspect-aware 5% packaging-box fitting, current-fit Home/reset, resize/manual-view preservation, a compact in-axes legend with a Show Legend toggle, and an in-axes themed summary card.
4. **3D occlusion and camera:** mplot3d used one painter-sorted `Poly3DCollection` per part and had no depth buffer. Per-frame `view_init` and synchronous redraws provided only partial camera persistence. The replacement uses Qt-embedded pyqtgraph OpenGL meshes with depth testing, opaque-first rendering, translucent depth writes disabled and restored, persistent items, and free orbit/pan/zoom independent of playback. Presets set the camera once; Reset view uses projected-vertex fitting.
5. **Native performance/lifecycle discovered during validation:** rebuilding engineering meshes capped 100 Hz playback near 17 fps, and pyqtgraph's global raw shader handles were invalid in subsequent GL contexts. Rigid link/joint transforms now avoid ordinary-frame engineering mesh builds, telemetry repaints are throttled separately, shaders are context-local, close/hide suspends rendering, and paint exceptions lead to the themed fallback instead of crossing Qt callbacks. A hidden-tab regression test also verifies that a newly selected path rebuilds its dashes/plane/grid once on resume, while ordinary hidden poses remain vertex-only updates.

No core, optimization, engineering, project-format, motor-export, or STL-export implementation was changed. Rigid display poses match `build_assembly_geometry()` within `5.7e-14 mm`; `current_geometry` remains valid for the existing assembly STL export.

## Automated and native checks

- Full offscreen suite: **112 passed, 3 skipped** (optional V1 parity plus two explicitly native-only GL tests).
- Explicit native tests: **2 passed** — depth/camera smoke and sequential Light/Dark close/reopen in one `QApplication`.
- Static compile/symbol/import/unused-import check: **42 Python files passed**.
- Native 2D axes occupancy: **80.8%** at 1280×800, **86.1%** at 1600×1000, and **87.5%** at fullscreen 1728×1084 (all logical sizes, DPR 2).
- Native 100 Hz playback, with telemetry active and independent frame counters:

| Speed profile | Delivered GL fps |
| --- | ---: |
| 0.25x | 45.59 |
| 0.5x | 43.88 |
| 1.0x | 43.24 |
| 1.5x | 42.68 |
| 2.0x | 43.95 |

The native camera check applied orbit, pan, and zoom, advanced 12 playback frames, and found every camera field unchanged with no mesh rebuild. See `followup-after/3d-orbits/manifest.json` for the recorded values.

Windows 11 was not physically available in this session, so a Windows run is **not claimed**. The viewer uses the same PySide6/pyqtgraph/OpenGL API and has no macOS-specific source branch. On a Windows 11 desktop, run `python -m pip install -r leg_studio_v2/requirements.txt`, then `python -m leg_studio_v2.scripts.verify_followup_3d` from the repository root. The same script fails clearly below 30 fps or if native context creation fails.

## Before/after screenshots

Each comparison uses native Retina captures downsampled only for a logical-size side-by-side sheet. Original 1280×800 and 1600×1000 window captures are respectively 2560×1600 and 3200×2000 pixels.

| Theme | 1280×800 | 1600×1000 |
| --- | --- | --- |
| Light | [Before / after](followup-comparisons/design-light-1280x800.png) | [Before / after](followup-comparisons/design-light-1600x1000.png) |
| Dark | [Before / after](followup-comparisons/design-dark-1280x800.png) | [Before / after](followup-comparisons/design-dark-1600x1000.png) |
| Sidebar close-up | [Light](followup-comparisons/sidebar-light.png) | [Dark](followup-comparisons/sidebar-dark.png) |

### Native 3D orbit evidence

The 150° view is the problem-angle baseline selected from a full orbit scan; the yellow linkage was largely obscured by the dark motor collection in mplot3d. Every angle is shown paused and during playback.

| Azimuth | Paused, before / after | Playing, before / after |
| ---: | --- | --- |
| −55° | [Light comparison](followup-comparisons/3d-light--55-paused.png) | [Light comparison](followup-comparisons/3d-light--55-playing.png) |
| 35° | [Light comparison](followup-comparisons/3d-light-35-paused.png) | [Light comparison](followup-comparisons/3d-light-35-playing.png) |
| 150° | [Light comparison](followup-comparisons/3d-light-150-paused.png) | [Light comparison](followup-comparisons/3d-light-150-playing.png) |

[Dark 150° paused / playing](followup-comparisons/3d-dark-150-states.png) · [Fullscreen Dark](followup-after/fullscreen/design-fullscreen-dark.png) · [Boundary title at scroll edge](followup-after/fullscreen/boundary-box-scroll-dark.png)

## Source and test files changed

- `ui/app.py`: eliding/font-metric toolbox, escaped titles, legend toggle, live GL retheme.
- `ui/theme.py`: font-derived toolbox/group-box QSS and readable tab tooltips.
- `ui/canvas.py`: constrained full-canvas layout, fit/Home/resize, compact legend and summary.
- `ui/opengl_assembly.py` (new): persistent depth-buffered scene, rigid poses, camera, theme, fallback, lifecycle and shader isolation.
- `ui/simulator.py`: OpenGL integration, Reset view, 33 ms render timer, elapsed-time sampling, independent telemetry throttling.
- `requirements.txt`: pyqtgraph and PyOpenGL.
- `scripts/verify_followup_3d.py` (new): repeatable native orbit/camera/FPS verification.
- Tests: new `test_ui_followup.py`, `test_canvas_followup.py`, and `test_opengl_assembly.py`; updated `test_assembly_simulator.py`, `test_cross_platform_theme.py`, and `test_ux_refinements.py` to assert the new intended behavior.
- `README.md` and `leg_studio_v2/README.md`: dependencies and current viewer controls/behavior.

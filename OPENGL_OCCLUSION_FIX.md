# OpenGL assembly occlusion fix and native verification

_Root causes, scoped corrections, automated pixel evidence, and native macOS Retina captures for Five-Bar Leg Studio V2._

---

## 📋 Result summary

The assembly now uses per-pixel depth instead of insertion-order compositing. The same overlap reverses correctly when the camera moves from +Z to −Z for both yellow right links, blue left links, and a motor cylinder versus the link above it. Opaque parts no longer become ghosted by translucent scene items.

Only the OpenGL viewer/startup path, its tests, a native verification script, and documentation changed. Core kinematics, optimization, structural engineering, BOM generation, motor/export logic, STL geometry, other UI controls, camera button behavior, playback controls, and theme tokens were not changed.

## 🔍 Diagnosed root causes

### Primary defect: depth writes were disabled before opaque drawing

`DepthOrderedViewMixin._draw_ordered_roots()` pre-scanned the ordered item list for the first translucent item and called `glDepthMask(GL_FALSE)` **before entering the paint loop**. Because every real scene contains translucent items, all opaque meshes then painted with depth testing enabled but depth writes disabled.

A depth test without depth writes cannot record the nearest opaque surface. Later meshes therefore overwrite earlier meshes in fixed draw/insertion order, exactly matching the camera-independent occlusion symptom.

The pre-fix native probe recorded:

```text
DRAW_STATE a_R depth True mask False blend False
DRAW_STATE b_R depth True mask False blend False
```

At one right-link overlap from −Z, the full pair pixel was `(32,20,1,255)`, the distal-link color. The isolated lower-Z proximal-link reference was `(43,24,1,255)`. This was a deterministic pixel-level reproduction, not a visual guess.

The earlier smoke test only inspected the intended `[True,False,True]` phase trace, so it passed despite the incorrect state inside each item’s `paint()`.

### Secondary defect: QPainter-backed text restored depth writes

After the first correction, full-scene startup instrumentation exposed another leak. `GLTextItem` painting can restore arbitrary GL state, including `glDepthMask(True)`. Because the old loop changed state only at the logical opaque/translucent boundary, subsequent ground/grid/plate items could paint with depth writes back on.

The renderer now enforces the required mask immediately before **and after every visible item**. The final native trace records `depth_write=False` for hip plates, ground, and grid and `True` for opaque links/motors/hardware.

### Depth format was unspecified

Before the fix:

```text
QSurfaceFormat.defaultFormat().depthBufferSize() = -1
Widget context format depthBufferSize = 0
Actual glGetIntegerv(GL_DEPTH_BITS) = 24
```

This particular macOS driver supplied 24 depth bits despite the unspecified Qt request, so a missing physical depth buffer was **not** the direct cause on this machine. It remained a cross-driver risk: another `QOpenGLWidget` implementation can honor an unspecified request as no depth storage.

### Clip range and coplanar surfaces caused flicker

Pyqtgraph’s default projection used `near=distance*0.001` and `far=distance*1000`. The isolated pre-fix 1 mm-link probe measured approximately:

```text
near = 0.273 mm
far  = 273,227 mm
```

That million-to-one range wastes depth precision at millimetre scale. The foot-path line also shared the distal-link bottom Z, and the helper plane was close to that layer.

The mesh audit additionally measured exact coplanar contacts between separate closed parts: distal left/right links in some poses, link/bearing/spacer faces, motor/back-plate caps, pin/plate caps, and back-plate/proximal-link faces. These are cross-component depth ties, not defective triangles inside one part.

### Sawtooth was not caused by open or inward caps

The engineering dogbones, boxes, and cylinders passed winding/closure checks: positive outward volume, no intrinsic degenerate triangles, no duplicate triangles in ordinary poses, and no boundary/nonmanifold edges. Cylinders already used closed center-fan caps.

The flickering/view-dependent sawtooth was therefore explained by missing depth writes and coplanar overdraw. Coarse silhouettes were a separate contributor: motors used 24 segments and joint cylinders 16.

### Actual Z-stack was correct

For the fixed native 1 mm-link verification design:

| Component/layer | Actual source Z range |
| --- | --- |
| Motor cylinders | `-63…-3 mm` |
| Back mounting plate | `-3…0 mm` |
| Proximal links | `0…1 mm` |
| Spacers | `1…6 mm` |
| Distal links | `6…7 mm` |
| Front mounting plate | `12…15 mm` |
| Pins | `-3…15 mm` |

Thus `z_dist = 1 + 5 = 6 mm`; proximal and distal links are separated by the specified 5 mm spacer gap and are not coplanar.

## 🔧 Implemented corrections

- Request `QSurfaceFormat` depth 24, stencil 8, samples 4, and double buffering before `QApplication` in `__main__.py` and directly on the GL widget.
- Validate actual context depth at startup; fail to the existing recoverable fallback below 16 bits instead of rendering incorrectly.
- Clear color and depth each frame through pyqtgraph and restore `glDepthMask(True)` after drawing.
- Draw opaque parts first with depth test/write on, alpha 1, no additive blending, and no unverified back-face culling.
- Draw translucent parts afterward with depth test on, depth write off, standard alpha blending, and centroid-distance back-to-front sorting on every render/camera change.
- Reapply depth state around every item so QPainter-backed text cannot leak state into later meshes. Axis labels are explicitly tagged `screen_space_overlay=True`: they are exempt 2D annotations, not claims of depth-tested 3D text rasterization.
- Use display-only 48-segment motors and 24-segment pins/bearings/spacers with outward CCW side triangles and closed center-fan caps.
- Deduplicate identical whole hardware cylinders when knees coincide in a degenerate preview pose, without mutating engineering arrays.
- Resolve exact cross-part depth ties with per-item `GL_POLYGON_OFFSET_FILL`; physical part coordinates and STL export remain unchanged.
- Move the helper ground/grid below the lowest motor and place the dashed path/foot marker `0.12 mm` above the distal top as a visual overlay.
- Compute near/far from scene diameter and camera distance on every projection/zoom. Fitted native captures use `near=1 mm` and approximately `far=3.41…3.47 m`.
- Retain correct per-face normals and use camera-relative directional plus ambient lighting so the existing theme colors remain readable from every side.
- Preserve persistent mesh/item identity, vertex-only playback updates, orbit/pan/zoom, presets, Reset view, and Light/Dark retheming.

## ✅ Automated verification

### Red-capable regression before the fix

```bash
RUN_NATIVE_OPENGL_TESTS=1 .venv/bin/python -m pytest \
  leg_studio_v2/tests/test_opengl_assembly.py -q \
  -k 'depth_write_configuration or native_depth_format or native_overlap_pixels'
```

Pre-fix result: **3 failed**—opaque paint-time depth mask, explicit depth format, and actual −Z overlap pixel. The new native test runs in about two seconds for the targeted selection.

### Final native OpenGL module

```bash
RUN_NATIVE_OPENGL_TESTS=1 .venv/bin/python -m pytest \
  leg_studio_v2/tests/test_opengl_assembly.py -q
```

Result: **24 passed**.

Coverage includes:

- +Z/−Z framebuffer overlap reversal for `a_R`/`b_R`, `a_L`/`b_L`, and `a_R`/`motor_b`.
- Single-mesh reference colors at the exact projected Retina pixel, avoiding hard-coded shaded RGB guesses.
- Requested and actual depth buffer at least 16 bits.
- Opaque `glOptions`, alpha 1, and paint-time depth writes for links, motors, pins, bearings, and spacers.
- Computed MeshData normals exactly matching triangle winding, directed-edge consistency, and outward top/bottom cap normals.
- An observed color/depth clear counter that increments on every paint, with depth writes enabled during `glClear`.
- Full-scene translucent depth writes off after text painting.
- Back-to-front translucent sorting independent of insertion/depth-value ordering.
- Scene-scaled clip planes that update on zoom.
- Closed/outward display cylinders, zero degenerate/duplicate/boundary/nonmanifold triangles.
- Coincident-knee hardware deduplication without source-array mutation.
- Existing camera persistence, playback, retheme, lifecycle, fallback, and vertex-update behavior.

### Full project checks

```text
116 passed, 5 skipped, 1224 warnings in 76.33s
```

The five skips are the four explicitly native-only GL tests in the ordinary headless run plus optional V1 numerical parity. Those native tests were run separately and are included in the 24-pass native module result above. The warnings are the pre-existing Matplotlib `AA_UseHighDpiPixmaps` deprecation, not test failures.

Static validation:

```text
Checked 43 Python files with compile, symtable, and import lint.
PASS: no undefined globals, unused imports, or broken imports
```

### Final logged native format/state

```text
GL version:       2.1 Metal - 91.7
Renderer:         Apple M5 Pro
Context/profile:  2.1 / NoProfile
Depth request:    24 bits
Actual depth:     32 bits (Qt format and GL_DEPTH_BITS)
Stencil:          8 bits
MSAA:             4 requested; 0 supplied by this driver
Depth test/write: True / True at initialization
Depth clear:      observed every paint; counter increments; depth write=True
Clear mask:       GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT
Retina DPR:       2.0
```

Complete evidence is in [startup.log](leg_studio_v2/verification/opengl-occlusion/startup.log) and the machine-readable [manifest.json](leg_studio_v2/verification/opengl-occlusion/manifest.json). The manifest includes every mesh’s preset, actual options, RGBA, depth-write flag, polygon offset, source/display Z range, and mesh-quality metrics.

## 🖥️ Native macOS screenshots

Environment: native Cocoa Qt on macOS 27.2.1, Apple Silicon, Retina DPR 2. All static views use the same initial frame 12 and 1 mm-link design. Playing captures use the isometric camera with the playback timer active. Images are native 1486×1110 viewport grabs; no renderer was substituted.

| Pose/state | Light | Dark |
| --- | --- | --- |
| Top (+Z) | [Light top](leg_studio_v2/verification/opengl-occlusion/light/top.png) | [Dark top](leg_studio_v2/verification/opengl-occlusion/dark/top.png) |
| Bottom (−Z) | [Light bottom](leg_studio_v2/verification/opengl-occlusion/light/bottom.png) | [Dark bottom](leg_studio_v2/verification/opengl-occlusion/dark/bottom.png) |
| Side Z-stack | [Light side](leg_studio_v2/verification/opengl-occlusion/light/side.png) | [Dark side](leg_studio_v2/verification/opengl-occlusion/dark/side.png) |
| Isometric | [Light isometric](leg_studio_v2/verification/opengl-occlusion/light/isometric.png) | [Dark isometric](leg_studio_v2/verification/opengl-occlusion/dark/isometric.png) |
| Playing | [Light playing](leg_studio_v2/verification/opengl-occlusion/light/playing.png) | [Dark playing](leg_studio_v2/verification/opengl-occlusion/dark/playing.png) |

![Light isometric assembly with corrected depth and opaque links](leg_studio_v2/verification/opengl-occlusion/light/isometric.png)

_Light isometric: opaque links/motors retain their colors, mounting plates remain intentionally translucent, and the ground/path overlays are separated._

![Dark assembly captured during active playback](leg_studio_v2/verification/opengl-occlusion/dark/playing.png)

_Dark playing: the same renderer and camera remain active during playback._

Reproduce with:

```bash
python -m leg_studio_v2.scripts.verify_opengl_occlusion
```

Optional arguments: `--output PATH` and `--pose INDEX` (default 12).

## 🌐 Windows 11 notes

Windows 11 was not physically available in this session; no native Windows pass is claimed. The source uses the same PySide6/pyqtgraph/OpenGL path without a macOS-specific branch, but these differences should be checked on the target machine:

| Area | Possible Windows difference | Validation/mitigation |
| --- | --- | --- |
| GL backend | Desktop OpenGL versus an ANGLE/Direct3D translation route depends on Qt build, driver, and environment | Do not force a backend in application code; inspect startup GL renderer/version |
| Depth/stencil format | Actual bit depths can differ from the 24/8 request | Native test asserts requested and actual depth ≥16; context creation fails clearly otherwise |
| MSAA | A driver may ignore four samples, as this macOS Metal driver did | Treat MSAA as optional; inspect `GL_SAMPLES`, not just the request |
| GLSL | Desktop GL and ES/ANGLE shader compilers expose different precision/extension behavior | Shaders use OpenGL 2.1/ES2-compatible `attribute`/`varying`; run native tests on the actual Qt route |
| QPainter state | State restoration can differ by backend | Per-item pre/post depth-mask enforcement and full-scene native assertions cover this explicitly |
| Polygon offset | Minimum resolvable depth units and line/rasterization rules are driver-dependent | Inspect coplanar joints in top/bottom/side views and run pixel tests; offsets never alter exported mm geometry |
| Display scaling | Windows scale factor may not be 2.0 and can change between monitors | Pixel test derives coordinates from `QImage.devicePixelRatioF()` rather than assuming Retina |
| Lines/antialiasing | Width and antialiasing support vary, especially under ES/ANGLE | Verify grid/path visually; do not use line appearance to judge depth correctness |
| Performance | Driver/VBO upload cost differs | Run `verify_followup_3d` and the playback checks on the target GPU |
| Headless testing | `QT_QPA_PLATFORM=offscreen` intentionally selects the fallback, not native GL | Use a real desktop session with `RUN_NATIVE_OPENGL_TESTS=1` |

PowerShell native test setup:

```powershell
$env:RUN_NATIVE_OPENGL_TESTS = "1"
python -m pytest leg_studio_v2/tests/test_opengl_assembly.py -q
Remove-Item Env:RUN_NATIVE_OPENGL_TESTS
```

## 📦 Files changed and scope

### Application and tests

- [`leg_studio_v2/__main__.py`](leg_studio_v2/__main__.py): application INFO logging and pre-`QApplication` GL surface format.
- [`leg_studio_v2/ui/opengl_assembly.py`](leg_studio_v2/ui/opengl_assembly.py): depth/state/order/clip/mesh/display/lighting/startup diagnostics.
- [`leg_studio_v2/tests/test_opengl_assembly.py`](leg_studio_v2/tests/test_opengl_assembly.py): state, mesh, sorting, clip, and native pixel regressions.
- [`leg_studio_v2/scripts/verify_opengl_occlusion.py`](leg_studio_v2/scripts/verify_opengl_occlusion.py): repeatable native evidence capture.

### Documentation and evidence

- [`SOURCE_CODE_GUIDE.md`](SOURCE_CODE_GUIDE.md): team architecture, contracts, public usage, workflows, and caveats.
- [`API_REFERENCE.md`](API_REFERENCE.md): exhaustive 436-callable AST index across 29 production modules.
- [`README.md`](README.md): GitHub entry-point links to the team documentation and this verification report.
- [`OPENGL_OCCLUSION_FIX.md`](OPENGL_OCCLUSION_FIX.md): this report.
- [`leg_studio_v2/verification/opengl-occlusion/`](leg_studio_v2/verification/opengl-occlusion/): 10 native PNGs, startup log, and manifest.

No file under `core/` or `engineering/` was modified. No other UI implementation or export module was modified. Pre-existing untracked follow-up screenshot folders were left outside this change set.

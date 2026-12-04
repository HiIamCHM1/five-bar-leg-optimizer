# Three-layer five-bar Z-stack fix

_Physical distal-link separation, shared hardware/BOM geometry, collision evidence, and native macOS verification._

## Root cause

`build_assembly_geometry()` computed one `z_dist = link_thickness + spacer_gap` and assigned it to **both** `b_L` and `b_R`. With the reference 4 mm links and 5 mm spacer, both distal solids therefore occupied `z=9…13 mm`. Their common foot overlap was a real cross-part depth tie, not a depth-buffer defect. The approved depth-buffer/occlusion correction remains intact.

The BOM independently selected a fixed catalog screw and hard-coded quantities; it did not calculate joint stack heights. The renderer, BOM, and hardware counts could therefore disagree. The correction introduces one engineering `ZStackModel`, consumed by geometry, rigid animation updates, STL preview export, and BOM generation. No renderer-only millimetre offsets were added.

The pre-fix red-capable regression was:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg .venv/bin/python -m pytest \
  leg_studio_v2/tests/test_assembly_simulator.py -q -k separate_layers
```

It failed with `b_R z_min: expected 13.5 mm, actual 9.0 mm`. The same test passes after the correction.

## New physical Z-stack

Reference dimensions below match the native captures and `recommend_bom(4.0, 5.0, ...)`: 4 mm links, 5 mm base spacer, 0.5 mm joint clearance, 685 bearings (3 mm wide), M5 nut (4 mm), and the selected 5 mm mounting plates. Coordinates increase outward from the back motor plate; layer 1 starts at its outer face.

| Layer/interface | Part | z_min (mm) | z_max (mm) |
| --- | --- | ---: | ---: |
| Layer 1 | Left and right proximal links (`a_L`, `a_R`) | 0.0 | 4.0 |
| Left knee spacer | 5.0 mm spacer | 4.0 | 9.0 |
| Layer 2 | Left distal link (`b_L`) | 9.0 | 13.0 |
| Foot interface | Thin washer/spacer | 13.0 | 13.5 |
| Layer 3 | Right distal link (`b_R`) | 13.5 | 17.5 |
| Front stand-off region | Existing spacer gap above layer 3 | 17.5 | 22.5 |
| Front mounting plate | Selected reinforced plate | 22.5 | 27.5 |

The minimum distal-to-distal Z gap is **0.5 mm**. The right knee spacer is `4.0 + 5.0 + 0.5 = 9.5 mm`: the original 5.0 mm spacer plus the required extra `one link thickness + washer gap = 4.5 mm`. The requested layer order was retained; mirroring or placing both distals between the proximals would add churn without improving the verified collision result.

### Joint hardware derived from the same model

| Joint | Bearing Z ranges (mm) | Spacer/washer Z range (mm) | Pin Z range (mm) | Computed pin length (mm) |
| --- | --- | --- | --- | ---: |
| Motor A and B (each) | 0.0–3.0; 22.5–25.5 | 4.0–22.5 (18.5 mm stand-off) | −5.0–31.5 | 36.5 |
| Left knee | 0.0–3.0; 9.0–12.0 | 4.0–9.0 (5.0 mm) | 0.0–17.0 | 17.0 |
| Right knee | 0.0–3.0; 13.5–16.5 | Base 4.0–9.0 (5.0 mm); extra 9.0–13.5 (4.5 mm) | 0.0–21.5 | 21.5 |
| Shared foot pin | 9.0–12.0; 13.5–16.5 | Washer 13.0–13.5 (0.5 mm) | 9.0–21.5 | 12.5 |

Each length is the sum of only the plates, links, spacers/washer, and nut traversed at that joint. Bearings sit inside their associated link/plate thickness and do not add extra axial stack height. Intentional coaxial/mating hardware contacts continue to use the approved display-only polygon offsets; the two distal link solids now have a real physical clearance rather than a rendering workaround.

## BOM diff (before → after)

| Item | Before | After |
| --- | --- | --- |
| Screws/pins | M5×25, quantity 6 | Motor A/B 36.5 mm ×2; left knee 17.0 mm ×1; right knee 21.5 mm ×1; foot 12.5 mm ×1; **total 5** |
| M5 nuts | Quantity 6 | **Quantity 5**, one per joint pin |
| 685 bearings | Quantity 6 | **Quantity 10**, matching the two bearing positions at each of five joints |
| Spacers | M5 5.0 mm spacer, quantity 6 | 18.5 mm motor stand-offs ×2; 5.0 mm left-knee base ×1; 5.0 mm right-knee base ×1; **4.5 mm right-knee extra ×1**; **total 5** |
| Foot washers | No separate row | **0.5 mm foot washer ×1**, with its own mesh and BOM category |
| Mounting plates | Reinforced 5 mm pair, quantity 2 | **Unchanged** |
| Z-stack string | `Plate / motor shoulder / 5.0 mm spacer / 4.0 mm link on 685 / spacer / plate / M5 nut` | Explicit L1/L2/L3 ranges, both 685 distal bearings, 0.5 mm foot washer, 5.0/9.5 mm knee totals with right = 5.0 base + 4.5 extra, and joint-specific pins |

The catalog screw's original 25 mm value is retained as `catalog_length_mm` metadata; `length_mm` is now the exact computed requirement rather than an unrelated catalog length.

## Collision sanity result

The check uses exact outer-capsule XY clearance (including the 20 mm link widths), not merely centerline crossings or bounding boxes. Both presets were evaluated at the existing 5× dense verification sampling without changing kinematics.

| Preset | Valid dense frames | Same-layer pair(s) | Minimum XY clearance | Overlap frames |
| --- | ---: | --- | ---: | ---: |
| Flat Walk | 268 | Layer 1 `a_L/a_R` | 93.682 mm | **0** |
| Stair Up | 254 | Layer 1 `a_L/a_R` | 97.693 mm | **0** |

Layers 2 and 3 each contain only one link, so they have no same-layer pair. **No layer conflict was found, and no layer-order or kinematics change is proposed.** A synthetic noncrossing, near-parallel capsule case verifies that the checker catches solid overlap that a centerline-crossing-only test would miss. Results are reproducible in [manifest.json](leg_studio_v2/verification/z-stack/manifest.json).

## Export and load-calculation scope

- `link_a.stl` and `link_b.stl` remain flat printable parts at `z=0…thickness`, with unchanged lengths, widths, and bores.
- `assembly_preview.stl` is tested vertex-for-vertex against the current XY pose and the latest three-layer BOM dimensions. Export compares mechanism values rather than object identity and rebuilds whenever the stored display dimensions are stale; a regression explicitly covers a 3 mm-plate display stack versus the selected 5 mm-plate BOM stack.
- Project JSON remains schema **`five-bar-leg-studio/project/2.0`** and passes the same round-trip comparison. No Z-stack fields were added to persistence.
- Link lengths, optimization, quasi-static forces, pin shear, hole bearing, tear-out, buckling, capacity, and auto-thickness calculations were not changed.
- **Load-model impact:** none numerically. The existing load math does not use stack height or pin length. Longer/different pins introduce no calculated penalty because pin bending, shear-plane count, bearing life, spacer/plate stiffness, and stack-dependent load sharing are not modeled; this remains an engineering limitation, not a silently adjusted capacity.

## Native macOS screenshots

Environment: native Cocoa Qt, Apple M5 Pro / Metal OpenGL 2.1, 32-bit depth buffer, Retina DPR 2. Each source image is a native 1486×1110 viewport grab at a joint close-up. The set contains **48 captures**: left knee, right knee, and foot × top/bottom/side/isometric × paused/playing × Light/Dark. Playing captures assert that the playback timer is active.

- [Light contact sheet](leg_studio_v2/verification/z-stack/contact-sheet-light.png)
- [Dark contact sheet](leg_studio_v2/verification/z-stack/contact-sheet-dark.png)
- [Foot — Light top / layer 3](leg_studio_v2/verification/z-stack/light/foot/paused-top.png)
- [Foot — Light bottom / layer 2](leg_studio_v2/verification/z-stack/light/foot/paused-bottom.png)
- [Foot — Light side](leg_studio_v2/verification/z-stack/light/foot/paused-side.png)
- [Left knee — Light side](leg_studio_v2/verification/z-stack/light/knee-left/paused-side.png)
- [Right knee — Light side](leg_studio_v2/verification/z-stack/light/knee-right/paused-side.png)
- [Complete capture manifest, camera metadata, BOM, joint ranges, GL diagnostics, and collision results](leg_studio_v2/verification/z-stack/manifest.json)

![Native Light joint captures](leg_studio_v2/verification/z-stack/contact-sheet-light.png)

Reproduce with:

```bash
.venv/bin/python -m leg_studio_v2.scripts.verify_z_stack
```

## Automated verification

The native framebuffer regression compares the overlap pixel against single-mesh reference colors, rather than hard-coded shaded RGB values. At the foot, +Z shows `b_R` and −Z shows `b_L`; each knee similarly reverses its distal/proximal order. The same approved depth-write, depth-clear, camera, playback, and theme tests remain in the suite.

Final commands:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg .venv/bin/python -m pytest leg_studio_v2/tests/ -q
RUN_NATIVE_OPENGL_TESTS=1 .venv/bin/python -m pytest leg_studio_v2/tests/test_opengl_assembly.py -q
.venv/bin/python leg_studio_v2/scripts/check_project.py
```

Recorded final results:

- **120 passed, 5 skipped** in the complete headless suite (four explicitly native-only GL tests plus optional V1 parity; the native tests were run separately).
- **24 passed** in the complete native macOS OpenGL module, including foot/knee top/bottom overlap-color reversal and all approved depth/camera/playback checks.
- **45 Python files** pass compile, symbol-table, unused-import, and import lint.
- **48/48** native joint captures pass active-timer, stable-frame, and central-projection assertions. The only test warnings are the pre-existing Matplotlib `AA_UseHighDpiPixmaps` deprecation notices.

## Files changed

| File | Change |
| --- | --- |
| `leg_studio_v2/engineering/assembly.py` | Shared three-layer model, per-joint hardware/pins, exact capsule-clearance check |
| `leg_studio_v2/engineering/structural.py` | BOM quantities, exact pin/spacer lengths, explicit Z-stack string from the same model |
| `leg_studio_v2/ui/opengl_assembly.py` | Preserve the stack during rigid updates, diagnostics, contained/contiguous coaxial display unions; approved depth handling retained |
| `leg_studio_v2/ui/app.py` | Export the current equal-valued simulator pose with the latest BOM dimensions |
| `leg_studio_v2/ui/theme.py` | Assign the foot washer the existing spacer color; all other colors unchanged |
| `leg_studio_v2/scripts/verify_opengl_occlusion.py` | Record separate left/right distal Z values and clearance |
| `leg_studio_v2/scripts/verify_z_stack.py` | Repeatable native 48-image capture with frame/projection assertions, contact sheets, collision and BOM manifest |
| `leg_studio_v2/scripts/generate_api_reference.py` | Repeatable exhaustive AST callable-index generation |
| `leg_studio_v2/tests/test_assembly_simulator.py` | Layer regression, preset collision sweep, stale-stack/current-pose STL and schema round-trip checks |
| `leg_studio_v2/tests/test_opengl_assembly.py` | Native foot overlap reversal and corrected separate-hardware/display expectations |
| `leg_studio_v2/tests/test_phase2_engineering.py`, `test_e2e_v2.py` | Shared geometry/BOM, separate spacer/washer, and exact fastener-stack assertions |
| `README.md`, `SOURCE_CODE_GUIDE.md`, `API_REFERENCE.md`, `Z_STACK_LAYERING_FIX.md` | Updated architecture, 476-callable reference, and verification documentation |
| `leg_studio_v2/verification/z-stack/` | 48 native images, two contact sheets, startup log, and machine-readable manifest |

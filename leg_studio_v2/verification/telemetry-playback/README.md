# Motor telemetry playback flicker: diagnosis and verification

## Root cause

The playback path was:

`QTimer.timeout` → `AssemblySimulatorPanel._advance_frame()` → `refresh_geometry()` → `MotorTelemetryPanel.update_frame()` → `waveform_canvas.draw_idle()`.

`update_frame()` already changed only cursor data; it did **not** clear axes, re-plot series, recreate legends, or recolor the theme. However, every processed `draw_idle()` still performed a full Qt/Matplotlib figure draw on a `Figure(tight_layout=True)`. That reran layout and tick/layout evaluation during playback. The figure was not using blitting.

The Motor A/B labels also used word wrapping with variable numeric text. The pre-fix Stair Up reproducer measured label heights changing from 15 to 20 px and a row width changing from 455 to 446 px. At the compact 1280×800 window size, the Play → Pause transition independently widened its button from 46 to 56 px; the containing splitter took those 10 px from the telemetry canvas. Both geometry triggers forced a real resize/full layout. Timer playback blocks the pose slider's signals, so the slider was not a duplicate playback redraw source.

## Fix

- Build lines, legends, labels, limits, and deterministic tick locators/formatters on profile changes.
- Run tight layout once per profile build and once per coalesced native resize, then detach the layout engine. Playback never runs it.
- Mark cursors animated and cache a cursor-free background after each full draw.
- During playback, restore the cached region, draw only the two cursor artists plus the unchanged legends needed to preserve z-order, and blit.
- Recapture the background after native resize and theme-driven full draws; keep axis labels visible at compact sizes.
- Avoid recursive `repaint()` from inside QtAgg's `paintEvent`.
- Coalesce simulator telemetry repaints at 30 Hz; retain one update path per animation tick.
- Use fixed-height, non-wrapping, monospace telemetry labels with padded numeric fields and fixed-size direction badges. Compact motor prefixes and separate speed/torque lines keep every value visible.
- Fix the Play/Pause button to its maximum size hint so toggling playback cannot resize the splitter/canvas.
- Choose fixed x precision per profile, including unique labels for very short valid profiles; adjust tick density only on build/resize, never playback.
- Avoid the previous duplicate initial profile build in `set_data()`.

No telemetry arrays, optimization code, or 3D rendering code were changed.

## Native macOS evidence

The sequences were captured from the real application at 1280×800 using Cocoa Qt, native OpenGL, the Stair Up path, actual simulation `QTimer` playback, and device pixel ratio 2.0. Frames were grabbed from the native telemetry widget; no manual `_advance_frame()` calls were used. Every case has constant 546×970 px frames.

| Theme | Speed | Frames | Full figure draws during playback | Blits | Stable axes/ticks/legends/geometry |
| --- | ---: | ---: | ---: | ---: | --- |
| Light | 0.25x | 22 | 0 | 40 | Yes |
| Light | 1.0x | 23 | 0 | 25 | Yes |
| Dark | 0.25x | 23 | 0 | 43 | Yes |
| Dark | 1.0x | 23 | 0 | 44 | Yes |

All sequences also retained identical telemetry line data, fully visible live values and axis labels, and a locked layout engine. See `manifest.json` for per-frame cursor times, frame indices, and the complete assertions.

- `telemetry-playback-comparison.mp4`: 2.2 s, 10 fps comparison. Top: Light 0.25x and Light 1.0x. Bottom: Dark 0.25x and Dark 1.0x.
- `summary-contact-sheet.png`: one representative frame for each case.
- `{light,dark}/{0p25x,1p0x}/`: numbered native PNG frames, full simulator context, and first/middle/last contact sheet for each case.

Reproduce with:

```bash
python -m leg_studio_v2.scripts.verify_telemetry_playback --seconds 2.2 --interval-ms 100 --window-width 1280 --window-height 800
```

## Tests

The nine new regression tests simulate all 80 frames of the 0.25x Stair Up profile and assert fixed limits, tick positions/labels, legend and line identities, canvas size, label/badge geometry, and unchanged telemetry data. They also require the per-frame blit path, preserve legend stacking, verify background recapture after resize and theme changes, keep compact labels/axis titles visible, prevent Play/Pause geometry changes, and retain unique ticks for a 0.04 s profile.

Final results:

- `144 passed, 5 skipped` for the complete test suite.
- Compile/import/unused-symbol project checks pass.
- Native capture assertions pass in both themes at both requested speeds.

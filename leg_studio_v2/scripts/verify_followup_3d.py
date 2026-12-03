"""Native Retina/Windows visual and performance verification for the GL assembly.

Run from the repository root in a real desktop session:
    RUN_NATIVE_OPENGL_TESTS=1 python -m leg_studio_v2.scripts.verify_followup_3d
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.engineering.motor_control import generate_multi_speed
from leg_studio_v2.engineering.structural import analyze_structure
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.theme import apply_theme


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--skip-performance", action="store_true")
    args = parser.parse_args()
    if os.environ.get("QT_QPA_PLATFORM", "").lower() in {"offscreen", "minimal"}:
        raise RuntimeError("This verification requires the native desktop Qt platform")

    output = (
        args.output
        or Path(__file__).resolve().parents[1] / "verification" / "followup-after" / "3d-orbits"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    report = {
        "platform": "native Qt",
        "device_pixel_ratio": None,
        "captures": [],
        "performance": [],
        "camera_regression": None,
    }

    def settle() -> None:
        app.processEvents()
        app.processEvents()

    def make_window(theme: str) -> LegStudioWindow:
        apply_theme(app, theme)
        window = LegStudioWindow()
        window.paths = [flat_walk()]
        window.box_width.setValue(300.0)
        window.box_height.setValue(300.0)
        window._refresh_path_list()
        window.show_default_design.setChecked(True)
        window.refresh_design()
        project = window.current_project()
        params = window.active_display_params
        window.motor_profiles = generate_multi_speed(
            params,
            project.paths[0],
            project.eval_config,
            sample_rate_hz=100.0,
            speed_scales=(0.25, 0.5, 1.0, 1.5, 2.0),
            foot_load_n=project.load.design_load_n,
        )
        window.structural_report = analyze_structure(
            params,
            project.paths,
            project.eval_config,
            project.manufacturing.material,
            window.material_library["materials"][project.manufacturing.material],
            project.load,
            project.manufacturing,
            window.hardware_library,
        )
        window.export_panel.set_structural(window.structural_report)
        window._refresh_export_simulator()
        window.resize(1600, 1000)
        window.tabs.setCurrentIndex(4)
        window.show()
        settle()
        view = window.export_panel.assembly_view
        if not view.uses_depth_buffer:
            raise RuntimeError(view.backend_error)
        # The first scene is installed before show in this deterministic setup.
        # Fit now, once the native viewport has its real Retina aspect ratio.
        view.reset_view()
        settle()
        report["device_pixel_ratio"] = window.devicePixelRatioF()
        return window

    for theme in ("light", "dark"):
        window = make_window(theme)
        simulator = window.export_panel.simulator
        view = window.export_panel.assembly_view
        try:
            for azimuth, elevation in ((-55, 22), (35, 20), (150, 15)):
                for playing in (False, True):
                    simulator.play_pause_button.setChecked(False)
                    simulator.pose_slider.setValue(0)
                    view.set_camera_orbit(elevation, azimuth)
                    view.reset_view()
                    settle()
                    if playing:
                        simulator.play_pause_button.setChecked(True)
                        simulator._advance_frame()
                        simulator._advance_frame()
                        settle()
                    view.gl_widget.update()
                    settle()
                    destination = output / theme / (
                        f"azim-{azimuth}-{'playing' if playing else 'paused'}.png"
                    )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not view.grab().save(str(destination)):
                        raise RuntimeError(f"Could not save {destination}")
                    report["captures"].append(
                        {
                            "theme": theme,
                            "azimuth": azimuth,
                            "elevation": elevation,
                            "playing": playing,
                            "file": str(destination),
                        }
                    )

            simulator.play_pause_button.setChecked(False)
            view.set_camera_orbit(20, 35)
            view.gl_widget.orbit(17, 6)
            view.gl_widget.pan(5, -3, 0, relative="view")
            view.gl_widget.setCameraPosition(distance=view.camera_params()["distance"] * 0.91)
            simulator.play_pause_button.setChecked(True)
            before = view.camera_params()
            builds = view.mesh_build_count
            for _ in range(12):
                simulator._advance_frame()
                settle()
            after = view.camera_params()
            simulator.play_pause_button.setChecked(False)
            for key in ("center", "distance", "fov", "elevation", "azimuth"):
                if not np.allclose(before[key], after[key]):
                    raise AssertionError(f"Camera {key} changed during playback: {before} -> {after}")
            if builds != view.mesh_build_count:
                raise AssertionError("Animation rebuilt mesh items")
            report["camera_regression"] = {
                "frames": 12,
                "unchanged": True,
                "mesh_builds_unchanged": True,
                "before": before,
                "after": after,
            }

            if theme == "light" and not args.skip_performance:
                for speed in ("0.25x", "0.5x", "1.0x", "1.5x", "2.0x"):
                    simulator.speed_profile_combo.setCurrentText(speed)
                    view.set_camera_orbit(22, -55)
                    frames: list[float] = []

                    def frame_swapped() -> None:
                        frames.append(time.perf_counter())

                    view.gl_widget.frameSwapped.connect(frame_swapped)
                    simulator.play_pause_button.setChecked(True)
                    loop = QEventLoop()
                    QTimer.singleShot(int(args.seconds * 1000), loop.quit)
                    start = time.perf_counter()
                    loop.exec()
                    elapsed = time.perf_counter() - start
                    simulator.play_pause_button.setChecked(False)
                    view.gl_widget.frameSwapped.disconnect(frame_swapped)
                    fps = len(frames) / elapsed
                    report["performance"].append(
                        {
                            "speed": speed,
                            "frames": len(frames),
                            "elapsed_s": elapsed,
                            "fps": fps,
                            "sample_rate_hz": 100.0,
                        }
                    )
                    print(f"Native {speed}: {fps:.2f} delivered GL frames/s")
                    if fps < 30.0:
                        raise AssertionError(f"Playback below 30 fps at {speed}: {fps:.2f}")
        finally:
            window.animation_timer.stop()
            simulator.simulation_timer.stop()
            window.close()
            settle()

    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Captured {len(report['captures'])} native orbit images")
    print(output / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Capture native Light/Dark OpenGL occlusion evidence for a fixed 1 mm-link pose.

Run from the repository root in a native macOS or Windows desktop session:
    python -m leg_studio_v2.scripts.verify_opengl_occlusion
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.engineering.motor_control import generate_multi_speed
from leg_studio_v2.engineering.structural import analyze_structure
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.opengl_assembly import (
    configure_opengl_surface_format,
    mesh_quality,
)
from leg_studio_v2.ui.theme import apply_theme


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pose", type=int, default=12)
    args = parser.parse_args()
    if os.environ.get("QT_QPA_PLATFORM", "").lower() in {"offscreen", "minimal"}:
        raise RuntimeError("This verification requires the native desktop Qt platform")
    output = (
        args.output
        or Path(__file__).resolve().parents[1] / "verification" / "opengl-occlusion"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(output / "startup.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
    configure_opengl_surface_format()
    app = QApplication.instance() or QApplication([])
    report = {
        "platform": "native Qt",
        "device_pixel_ratio": None,
        "fixed_initial_pose": args.pose,
        "link_thickness_mm": 1.0,
        "captures": [],
        "themes": {},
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
        window.auto_thickness.setChecked(False)
        window.thickness.setValue(1.0)
        window.refresh_design()
        project = window.current_project()
        params = window.active_display_params
        if params is None:
            raise RuntimeError("The fixed native verification design is unavailable")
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
        if window.structural_report.thickness_mm != 1.0:
            raise RuntimeError("The native verification did not retain the requested 1 mm links")
        window.export_panel.set_structural(window.structural_report)
        window._refresh_export_simulator()
        window.resize(1600, 1000)
        window.tabs.setCurrentIndex(4)
        window.show()
        settle()
        simulator = window.export_panel.simulator
        simulator.pose_slider.setValue(args.pose)
        view = window.export_panel.assembly_view
        if not view.uses_depth_buffer:
            raise RuntimeError(view.backend_error)
        view.reset_view()
        settle()
        report["device_pixel_ratio"] = window.devicePixelRatioF()
        return window

    for theme in ("light", "dark"):
        window = make_window(theme)
        simulator = window.export_panel.simulator
        view = window.export_panel.assembly_view
        native_view = view.gl_widget
        try:
            theme_dir = output / theme
            theme_dir.mkdir(parents=True, exist_ok=True)
            for label, elevation, azimuth in (
                ("top", 90.0, -90.0),
                ("bottom", -90.0, -90.0),
                ("side", 5.0, 0.0),
                ("isometric", 22.0, -55.0),
            ):
                simulator.play_pause_button.setChecked(False)
                simulator.pose_slider.setValue(args.pose)
                view.set_camera_orbit(elevation, azimuth)
                view.reset_view()
                native_view.update()
                settle()
                destination = theme_dir / f"{label}.png"
                if not view.grab().save(str(destination)):
                    raise RuntimeError(f"Could not save {destination}")
                report["captures"].append(
                    {
                        "theme": theme,
                        "view": label,
                        "playing": False,
                        "frame": simulator.current_frame,
                        "file": str(destination.relative_to(output)),
                        "camera": view.camera_params(),
                        "clip_planes": native_view.clip_planes,
                    }
                )

            simulator.pose_slider.setValue(args.pose)
            view.set_camera_orbit(22.0, -55.0)
            view.reset_view()
            simulator.play_pause_button.setChecked(True)
            simulator._advance_frame()
            simulator._advance_frame()
            native_view.update()
            settle()
            destination = theme_dir / "playing.png"
            if not view.grab().save(str(destination)):
                raise RuntimeError(f"Could not save {destination}")
            if not simulator.simulation_timer.isActive():
                raise RuntimeError("Playback stopped before the playing screenshot")
            report["captures"].append(
                {
                    "theme": theme,
                    "view": "isometric",
                    "playing": True,
                    "frame": simulator.current_frame,
                    "file": str(destination.relative_to(output)),
                    "camera": view.camera_params(),
                    "clip_planes": native_view.clip_planes,
                }
            )
            simulator.play_pause_button.setChecked(False)

            geometry = view.current_geometry
            mesh_report = {}
            for name, item in view.mesh_items.items():
                vertices = view.mesh_data[name].vertexes(indexed="faces")
                mesh_report[name] = {
                    "preset": item._assembly_gl_options,
                    "actual_gl_options": item._GLGraphicsItem__glOpts,
                    "color_rgba": item.opts["color"],
                    "depth_write": item._assembly_depth_write,
                    "polygon_offset": (
                        item._assembly_polygon_offset
                        if item._assembly_polygon_offset_enabled
                        else None
                    ),
                    "source_z_range_mm": [
                        float(geometry.components[name][..., 2].min()),
                        float(geometry.components[name][..., 2].max()),
                    ],
                    "display_z_range_mm": [
                        float(vertices[..., 2].min()),
                        float(vertices[..., 2].max()),
                    ],
                    "display_quality": mesh_quality(vertices),
                }
            report["themes"][theme] = {
                "gl_diagnostics": native_view.gl_diagnostics,
                "first_frame_draw_states": native_view.startup_draw_states,
                "z_prox_mm": geometry.z_prox,
                "z_dist_left_mm": geometry.z_dist_left,
                "z_dist_right_mm": geometry.z_dist_right,
                "z_dist_mm": geometry.z_dist,
                "spacer_gap_mm": geometry.dimensions.spacer_gap_mm,
                "joint_clearance_mm": geometry.dimensions.joint_clearance_mm,
                "link_thickness_mm": geometry.dimensions.link_thickness_mm,
                "meshes": mesh_report,
            }
        finally:
            window.animation_timer.stop()
            simulator.simulation_timer.stop()
            window.close()
            settle()

    (output / "manifest.json").write_text(
        json.dumps(_json_value(report), indent=2), encoding="utf-8"
    )
    print(f"Captured {len(report['captures'])} native fixed-pose images")
    print(output / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

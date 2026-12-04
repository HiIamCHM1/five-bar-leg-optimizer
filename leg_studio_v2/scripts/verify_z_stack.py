"""Capture native joint-level Z-stack evidence and collision/BOM measurements.

Run from the repository root in a native desktop session:
    python -m leg_studio_v2.scripts.verify_z_stack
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

from leg_studio_v2.core.evaluator import verify_paths
from leg_studio_v2.core.io_project import SCHEMA
from leg_studio_v2.core.paths import flat_walk, stair_up
from leg_studio_v2.engineering.assembly import same_layer_xy_clearances
from leg_studio_v2.engineering.motor_control import generate_multi_speed
from leg_studio_v2.engineering.structural import analyze_structure
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.opengl_assembly import configure_opengl_surface_format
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


def _collision_report(params, config) -> list[dict]:
    reports = verify_paths(params, (flat_walk(), stair_up()), config).reports
    results = []
    for report in reports:
        minima = {}
        overlaps = {}
        frames = {}
        samples = [
            (index, same_layer_xy_clearances(params, report, index))
            for index in np.flatnonzero(report.valid)
        ]
        for pair in {pair for _index, values in samples for pair in values}:
            values = [(index, clearances[pair]) for index, clearances in samples]
            frame, minimum = min(values, key=lambda item: item[1])
            minima[pair] = float(minimum)
            frames[pair] = int(frame)
            overlaps[pair] = int(sum(value < 0.0 for _index, value in values))
        results.append({
            "path": report.path_name,
            "dense_samples": int(report.n_samples),
            "valid_samples": int(report.n_valid),
            "strictly_feasible": report.strictly_feasible,
            "link_width_mm": 20.0,
            "minimum_clearance_mm": minima,
            "minimum_clearance_frame": frames,
            "overlap_frames": overlaps,
        })
    return results


def _contact_sheet(theme: str, theme_dir: Path, destination: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import font_manager

    columns = tuple(
        (view, state)
        for view in ("top", "bottom", "side", "isometric")
        for state in ("paused", "playing")
    )
    rows = (("knee-left", "Left knee"), ("knee-right", "Right knee"), ("foot", "Foot"))
    cell_width, image_height, label_height = 360, 270, 30
    title_height = 48
    sheet = Image.new(
        "RGB",
        (cell_width * len(columns), title_height + len(rows) * (image_height + label_height)),
        "#ffffff" if theme == "light" else "#111827",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 16)
    title_font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 24)
    foreground = "#111827" if theme == "light" else "#f3f4f6"
    draw.text((16, 10), f"Native macOS Z-stack — {theme.title()}", fill=foreground, font=title_font)
    for row_index, (joint, joint_label) in enumerate(rows):
        for column_index, (view, state) in enumerate(columns):
            source = theme_dir / joint / f"{state}-{view}.png"
            image = Image.open(source).convert("RGB")
            image.thumbnail((cell_width, image_height), Image.Resampling.LANCZOS)
            x = column_index * cell_width
            y = title_height + row_index * (image_height + label_height)
            sheet.paste(image, (x + (cell_width - image.width) // 2, y))
            draw.text(
                (x + 8, y + image_height + 5),
                f"{joint_label} · {view.title()} · {state.title()}",
                fill=foreground,
                font=font,
            )
    sheet.save(destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pose", type=int, default=12)
    args = parser.parse_args()
    if os.environ.get("QT_QPA_PLATFORM", "").lower() in {"offscreen", "minimal"}:
        raise RuntimeError("This verification requires the native desktop Qt platform")
    output = (
        args.output
        or Path(__file__).resolve().parents[1] / "verification" / "z-stack"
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
        "fixed_initial_pose": args.pose,
        "link_thickness_mm": 4.0,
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
        window.thickness.setValue(4.0)
        window.refresh_design()
        project = window.current_project()
        params = window.active_display_params
        if params is None or not window.active_display_report.strictly_feasible:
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
        if window.structural_report.thickness_mm != 4.0:
            raise RuntimeError("The native verification did not retain 4 mm links")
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
        report.setdefault("device_pixel_ratio", window.devicePixelRatioF())
        if "collision" not in report:
            report["collision"] = _collision_report(params, project.eval_config)
            report["project_schema"] = SCHEMA
        return window

    for theme in ("light", "dark"):
        window = make_window(theme)
        simulator = window.export_panel.simulator
        view = window.export_panel.assembly_view
        native_view = view.gl_widget
        try:
            theme_dir = output / theme
            geometry = view.current_geometry
            report["themes"][theme] = {
                "gl_diagnostics": native_view.gl_diagnostics,
                "link_layers": [
                    {
                        "layer": layer.layer,
                        "parts": layer.parts,
                        "z_min_mm": layer.z_min,
                        "z_max_mm": layer.z_max,
                    }
                    for layer in geometry.stack.link_layers
                ],
                "joints": [
                    {
                        "name": joint.name,
                        "pin_z_min_mm": joint.pin_z_min,
                        "pin_z_max_mm": joint.pin_z_max,
                        "pin_length_mm": joint.pin_length_mm,
                        "spacer_z_min_mm": joint.spacer_z_min,
                        "spacer_z_max_mm": joint.spacer_z_max,
                        "spacer_length_mm": joint.spacer_length_mm,
                        "spacer_ranges_mm": joint.spacer_ranges,
                        "washer_range_mm": joint.washer_range,
                        "washer_length_mm": joint.washer_length_mm,
                        "bearing_ranges_mm": joint.bearing_ranges,
                    }
                    for joint in geometry.stack.joints
                ],
                "bom_z_stack": window.structural_report.bom.z_stack,
                "bom_items": [
                    {
                        "category": item.category,
                        "item_id": item.item_id,
                        "description": item.description,
                        "quantity": item.quantity,
                        "specifications": item.specifications,
                    }
                    for item in window.structural_report.bom.items
                ],
            }
            for joint_name, directory_name in (
                ("knee_left", "knee-left"),
                ("knee_right", "knee-right"),
                ("foot", "foot"),
            ):
                joint_dir = theme_dir / directory_name
                joint_dir.mkdir(parents=True, exist_ok=True)
                joint = geometry.stack.joint(joint_name)
                for view_name, elevation, azimuth in (
                    ("top", 90.0, -90.0),
                    ("bottom", -90.0, -90.0),
                    ("side", 5.0, 0.0),
                    ("isometric", 22.0, -55.0),
                ):
                    for playing in (False, True):
                        simulator.play_pause_button.setChecked(False)
                        simulator.pose_slider.setValue(args.pose)

                        def focus_joint() -> None:
                            point = view.current_geometry.points[joint_name]
                            center = (
                                float(point[0]), float(point[1]),
                                0.5 * (joint.pin_z_min + joint.pin_z_max),
                            )
                            view._backend.set_camera_state({
                                "center": center,
                                "distance": 65.0,
                                "fov": 45.0,
                                "elevation": elevation,
                                "azimuth": azimuth,
                            })

                        focus_joint()
                        timer_interval = simulator.simulation_timer.interval()
                        if playing:
                            # Keep playback genuinely active without allowing a
                            # slow Retina grab to advance beyond the close-up.
                            simulator.simulation_timer.setInterval(5000)
                            simulator.play_pause_button.setChecked(True)
                            simulator._advance_frame()
                            simulator._advance_frame()
                            focus_joint()
                        focused_frame = simulator.current_frame
                        native_view.update()
                        settle()
                        state = "playing" if playing else "paused"
                        point = view.current_geometry.points[joint_name]
                        world = np.array([
                            point[0], point[1],
                            0.5 * (joint.pin_z_min + joint.pin_z_max), 1.0,
                        ])
                        width, height = native_view.width(), native_view.height()
                        projection = np.asarray(
                            native_view.projectionMatrix(
                                (0, 0, width, height), (0, 0, width, height)
                            ).data()
                        ).reshape(4, 4, order="F")
                        modelview = np.asarray(native_view.viewMatrix().data()).reshape(
                            4, 4, order="F"
                        )
                        clip = projection @ modelview @ world
                        joint_ndc = clip[:2] / clip[3]
                        if not np.all(np.isfinite(joint_ndc)) or np.max(np.abs(joint_ndc)) > 0.75:
                            raise RuntimeError(f"Joint left the close-up: {joint_name} {joint_ndc}")
                        destination = joint_dir / f"{state}-{view_name}.png"
                        if not view.grab().save(str(destination)):
                            raise RuntimeError(f"Could not save {destination}")
                        if playing and not simulator.simulation_timer.isActive():
                            raise RuntimeError("Playback stopped before a playing screenshot")
                        if simulator.current_frame != focused_frame:
                            raise RuntimeError("Frame advanced during the native close-up grab")
                        simulator.simulation_timer.setInterval(timer_interval)
                        report["captures"].append({
                            "theme": theme,
                            "joint": joint_name,
                            "view": view_name,
                            "playing": playing,
                            "frame": simulator.current_frame,
                            "timer_active": simulator.simulation_timer.isActive(),
                            "file": str(destination.relative_to(output)),
                            "camera": view.camera_params(),
                            "joint_ndc": joint_ndc,
                            "clip_planes": native_view.clip_planes,
                        })
                        simulator.play_pause_button.setChecked(False)
            _contact_sheet(theme, theme_dir, output / f"contact-sheet-{theme}.png")
        finally:
            window.animation_timer.stop()
            simulator.simulation_timer.stop()
            window.close()
            settle()

    (output / "manifest.json").write_text(
        json.dumps(_json_value(report), indent=2), encoding="utf-8"
    )
    print(f"Captured {len(report['captures'])} native joint images")
    print(output / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

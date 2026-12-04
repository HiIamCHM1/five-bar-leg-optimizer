"""Capture native Retina evidence of flicker-free motor telemetry playback.

Run from the repository root in a real macOS desktop session:
    python -m leg_studio_v2.scripts.verify_telemetry_playback

The driver uses the real application, Stair Up, and actual simulation QTimer
playback. It does not run optimization or advance frames manually.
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

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication
from PIL import Image, ImageDraw

from leg_studio_v2.core.paths import stair_up
from leg_studio_v2.engineering.motor_control import generate_multi_speed
from leg_studio_v2.engineering.structural import analyze_structure
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.opengl_assembly import configure_opengl_surface_format
from leg_studio_v2.ui.theme import apply_theme


def _axis_snapshot(axis) -> tuple:
    return (
        tuple(axis.get_xlim()),
        tuple(axis.get_ylim()),
        tuple(axis.get_xticks()),
        tuple(label.get_text() for label in axis.get_xticklabels()),
        tuple(axis.get_yticks()),
        tuple(label.get_text() for label in axis.get_yticklabels()),
        id(axis.get_legend()),
        tuple(id(line) for line in axis.lines),
    )


def _widget_snapshot(panel) -> tuple:
    return (
        tuple((label.width(), label.height()) for label in (
            panel.time_label,
            panel.motor_a_label,
            panel.motor_b_label,
            panel.peak_summary_label,
            panel.limit_status_label,
        )),
        tuple((badge.width(), badge.height()) for badge in (
            panel.motor_a_direction,
            panel.motor_b_direction,
        )),
        (panel.waveform_canvas.width(), panel.waveform_canvas.height()),
    )


def _contact_sheet(frame_paths: list[Path], destination: Path, title: str) -> None:
    selected = [frame_paths[0], frame_paths[len(frame_paths) // 2], frame_paths[-1]]
    images = [Image.open(path).convert("RGB") for path in selected]
    width = 520
    resized = [
        image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
        for image in images
    ]
    header = 42
    gap = 12
    height = max(image.height for image in resized)
    sheet = Image.new("RGB", (width * 3 + gap * 4, height + header + gap * 2), "#20242b")
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 14), title, fill="white")
    for index, image in enumerate(resized):
        sheet.paste(image, (gap + index * (width + gap), header + gap))
    sheet.save(destination)


def _summary_sheet(entries: list[dict], destination: Path) -> None:
    images = [Image.open(entry["frames"][len(entry["frames"]) // 2]).convert("RGB") for entry in entries]
    width = 600
    resized = [
        image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
        for image in images
    ]
    header = 36
    gap = 16
    cell_height = max(image.height for image in resized) + header
    sheet = Image.new("RGB", (width * 2 + gap * 3, cell_height * 2 + gap * 3), "#20242b")
    draw = ImageDraw.Draw(sheet)
    for index, (entry, image) in enumerate(zip(entries, resized, strict=True)):
        column, row = index % 2, index // 2
        x = gap + column * (width + gap)
        y = gap + row * (cell_height + gap)
        draw.text((x, y + 10), f"{entry['theme'].title()} | Stair Up | {entry['speed']}", fill="white")
        sheet.paste(image, (x, y + header))
    sheet.save(destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=2.2)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--window-width", type=int, default=1280)
    parser.add_argument("--window-height", type=int, default=800)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin" or os.environ.get("QT_QPA_PLATFORM", "").lower() in {
        "offscreen", "minimal", "minimalegl",
    }:
        raise RuntimeError("This verification requires native macOS Cocoa Qt")

    output = (
        args.output
        or Path(__file__).resolve().parents[1] / "verification" / "telemetry-playback"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_opengl_surface_format()
    app = QApplication.instance() or QApplication([])
    if app.platformName().lower() != "cocoa":
        raise RuntimeError(f"Expected Cocoa Qt, got {app.platformName()}")
    manifest = {
        "platform": app.platformName(),
        "path": "Stair Up",
        "capture_seconds": args.seconds,
        "capture_interval_ms": args.interval_ms,
        "window_size": [args.window_width, args.window_height],
        "entries": [],
    }

    def settle() -> None:
        app.processEvents()
        app.processEvents()

    def make_window(theme: str) -> LegStudioWindow:
        apply_theme(app, theme)
        window = LegStudioWindow()
        window.paths = [stair_up()]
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
        window.resize(args.window_width, args.window_height)
        window.tabs.setCurrentIndex(4)
        window.show()
        settle()
        view = window.export_panel.assembly_view
        if not view.uses_depth_buffer:
            raise RuntimeError(view.backend_error)
        view.reset_view()
        settle()
        return window

    try:
        for theme in ("light", "dark"):
            window = make_window(theme)
            simulator = window.export_panel.simulator
            telemetry = simulator.telemetry_panel
            canvas = telemetry.waveform_canvas
            try:
                for speed in ("0.25x", "1.0x"):
                    simulator.play_pause_button.setChecked(False)
                    simulator.speed_profile_combo.setCurrentText(speed)
                    simulator.pose_slider.setValue(0)
                    settle()
                    # Drain the one-shot layout pass from the native window's
                    # initial/splitter resize before taking the playback baseline.
                    initial_layout = QEventLoop()
                    QTimer.singleShot(75, initial_layout.quit)
                    initial_layout.exec()
                    settle()
                    canvas.draw()
                    settle()
                    case_dir = output / theme / speed.replace(".", "p")
                    case_dir.mkdir(parents=True, exist_ok=True)
                    for stale_frame in case_dir.glob("frame-*.png"):
                        stale_frame.unlink()
                    context = case_dir / "context.png"
                    if not simulator.grab().save(str(context)):
                        raise RuntimeError(f"Could not save {context}")

                    counts = {"full_draws": 0, "restores": 0, "blits": 0}
                    original_draw = canvas.draw
                    original_restore = canvas.restore_region
                    original_blit = canvas.blit

                    def counted_draw(*draw_args, _original=original_draw, **draw_kwargs):
                        counts["full_draws"] += 1
                        return _original(*draw_args, **draw_kwargs)

                    def counted_restore(*restore_args, _original=original_restore, **restore_kwargs):
                        counts["restores"] += 1
                        return _original(*restore_args, **restore_kwargs)

                    def counted_blit(*blit_args, _original=original_blit, **blit_kwargs):
                        counts["blits"] += 1
                        return _original(*blit_args, **blit_kwargs)

                    canvas.draw = counted_draw
                    canvas.restore_region = counted_restore
                    canvas.blit = counted_blit
                    frames: list[Path] = []
                    axis_snapshots = []
                    widget_snapshots = []
                    controller_snapshots = []
                    frame_indices = []
                    cursor_times = []
                    text_visibility = []
                    axis_label_visibility = []
                    started = time.perf_counter()

                    def capture() -> None:
                        pixmap = telemetry.grab()
                        destination = case_dir / f"frame-{len(frames):03d}.png"
                        if not pixmap.save(str(destination)):
                            raise RuntimeError(f"Could not save {destination}")
                        frames.append(destination)
                        axis_snapshots.append(tuple(
                            _axis_snapshot(axis) for axis in (telemetry.speed_axis, telemetry.torque_axis)
                        ))
                        widget_snapshots.append(_widget_snapshot(telemetry))
                        controller_snapshots.append({
                            "simulator_width": simulator.width(),
                            "splitter_sizes": simulator.bottom_splitter.sizes(),
                            "play_button_width": simulator.play_pause_button.width(),
                            "speed_combo_width": simulator.speed_profile_combo.width(),
                            "pose_slider_width": simulator.pose_slider.width(),
                            "assembly_width": simulator.assembly_view.width(),
                            "telemetry_width": telemetry.width(),
                        })
                        frame_indices.append(simulator.current_frame)
                        cursor_times.append(float(telemetry.speed_cursor.get_xdata()[0]))
                        text_visibility.append(all(
                            label.fontMetrics().horizontalAdvance(line) <= label.width()
                            for label in (
                                telemetry.time_label,
                                telemetry.motor_a_label,
                                telemetry.motor_b_label,
                                telemetry.peak_summary_label,
                                telemetry.limit_status_label,
                            )
                            for line in label.text().splitlines()
                        ))
                        renderer = canvas.get_renderer()
                        figure_bbox = canvas.figure.bbox
                        axis_label_visibility.append(all(
                            artist_bbox.x0 >= figure_bbox.x0
                            and artist_bbox.y0 >= figure_bbox.y0
                            and artist_bbox.x1 <= figure_bbox.x1
                            and artist_bbox.y1 <= figure_bbox.y1
                            for artist in (
                                telemetry.speed_axis.yaxis.label,
                                telemetry.torque_axis.yaxis.label,
                                telemetry.torque_axis.xaxis.label,
                            )
                            for artist_bbox in (artist.get_window_extent(renderer),)
                        ))

                    capture_timer = QTimer()
                    capture_timer.setTimerType(Qt.TimerType.PreciseTimer)
                    capture_timer.setInterval(args.interval_ms)
                    capture_timer.timeout.connect(capture)
                    simulator.play_pause_button.setChecked(True)
                    if not simulator.simulation_timer.isActive():
                        raise AssertionError("The real simulation timer did not start")
                    capture()
                    capture_timer.start()
                    loop = QEventLoop()
                    QTimer.singleShot(round(args.seconds * 1000), loop.quit)
                    loop.exec()
                    capture_timer.stop()
                    simulator.play_pause_button.setChecked(False)
                    settle()
                    canvas.draw = original_draw
                    canvas.restore_region = original_restore
                    canvas.blit = original_blit
                    elapsed = time.perf_counter() - started

                    stable_axes = all(snapshot == axis_snapshots[0] for snapshot in axis_snapshots)
                    stable_widgets = all(snapshot == widget_snapshots[0] for snapshot in widget_snapshots)
                    geometry_changes = [
                        {"frame": index, "before": widget_snapshots[index - 1], "after": snapshot}
                        for index, snapshot in enumerate(widget_snapshots[1:], start=1)
                        if snapshot != widget_snapshots[index - 1]
                    ]
                    controller_geometry_changes = [
                        {"frame": index, "before": controller_snapshots[index - 1], "after": snapshot}
                        for index, snapshot in enumerate(controller_snapshots[1:], start=1)
                        if snapshot != controller_snapshots[index - 1]
                    ]
                    profile = simulator.current_profile
                    values_unchanged = all(
                        np.array_equal(line.get_ydata(), values[:, column])
                        for lines, values in (
                            (telemetry.speed_lines, profile.rpm),
                            (telemetry.torque_lines, profile.torque_nm),
                        )
                        for column, line in enumerate(lines)
                    )
                    entry = {
                        "theme": theme,
                        "speed": speed,
                        "device_pixel_ratio": telemetry.devicePixelRatioF(),
                        "frames": [str(path) for path in frames],
                        "context": str(context),
                        "elapsed_s": elapsed,
                        "frame_indices": frame_indices,
                        "cursor_times_s": cursor_times,
                        "stable_axis_limits_ticks_labels_legends_and_lines": stable_axes,
                        "stable_label_badge_and_canvas_geometry": stable_widgets,
                        "geometry_changes": geometry_changes,
                        "controller_geometry_changes": controller_geometry_changes,
                        "telemetry_values_unchanged": values_unchanged,
                        "live_values_fully_visible": all(text_visibility),
                        "axis_labels_inside_canvas": all(axis_label_visibility),
                        "layout_engine_locked": canvas.figure.get_layout_engine() is None,
                        **counts,
                    }
                    manifest["entries"].append(entry)
                    _contact_sheet(frames, case_dir / "contact-sheet.png", f"{theme.title()} | Stair Up | {speed}")
                    if not stable_axes or not stable_widgets or not values_unchanged:
                        raise AssertionError(f"Telemetry geometry or values changed: {entry}")
                    if not entry["live_values_fully_visible"] or not entry["axis_labels_inside_canvas"]:
                        raise AssertionError(f"Telemetry content was clipped: {entry}")
                    if counts["full_draws"] != 0 or counts["blits"] == 0 or counts["restores"] == 0:
                        raise AssertionError(f"Playback did not stay on the blit-only path: {counts}")
                    if len(set(frame_indices)) < 2:
                        raise AssertionError("Real timer playback did not advance the frame index")
                    print(f"{theme} {speed}: {len(frames)} frames, {counts}, DPR={entry['device_pixel_ratio']}")
            finally:
                window.animation_timer.stop()
                simulator.simulation_timer.stop()
                window.close()
                settle()
    finally:
        manifest_path = output / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if len(manifest["entries"]) == 4:
        _summary_sheet(manifest["entries"], output / "summary-contact-sheet.png")
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

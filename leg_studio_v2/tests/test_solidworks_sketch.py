"""Unit and headless GUI tests for SolidWorks DXF sketch export and simplification."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QPushButton

from leg_studio_v2.cad_export import is_cadquery_available
from leg_studio_v2.core.paths import flat_walk, stair_up
from leg_studio_v2.core.types import TaskPath
from leg_studio_v2.solidworks_sketch import (
    ACI_CYAN,
    ACI_GREEN,
    ACI_RED,
    ACI_WHITE,
    COARSE_SIMPLIFY_TOLERANCE_MM,
    DEFAULT_SIMPLIFY_TOLERANCE_MM,
    MOTOR_PIN_RADIUS_MM,
    export_path_dxf,
    simplify_polyline_xy,
)
from leg_studio_v2.ui import app as app_module
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.panels import CADExportDialog, SolidWorksSketchExportDialog
from leg_studio_v2.ui.theme import apply_theme


def _parse_dxf(text: str) -> dict:
    """Parse AutoCAD R12 ASCII group-code pairs into sections, layers, and entities."""
    assert "\r" not in text, "DXF must use LF line endings"
    lines = text.splitlines()
    assert len(lines) % 2 == 0, "DXF must contain even number of code/value lines"
    pairs = [(int(lines[i].strip()), lines[i + 1].strip()) for i in range(0, len(lines), 2)]

    header: dict[str, dict[int, str]] = {}
    layers: dict[str, dict[int, str]] = {}
    entities: list[dict] = []

    section: str | None = None
    in_table: str | None = None
    current_var: str | None = None
    current_layer: dict[int, str] | None = None
    current_entity: dict | None = None
    current_polyline: dict | None = None
    current_vertex: dict[int, str] | None = None
    saw_eof = False

    for code, val in pairs:
        if code == 0 and val == "EOF":
            saw_eof = True
            break
        if code == 0 and val == "SECTION":
            section = None
            continue
        if code == 0 and val == "ENDSEC":
            if current_layer is not None:
                layers[current_layer[2]] = current_layer
                current_layer = None
            if current_entity is not None:
                entities.append(current_entity)
                current_entity = None
            section = None
            in_table = None
            current_var = None
            continue

        if section is None and code == 2:
            section = val
            continue

        if section == "HEADER":
            if code == 9:
                current_var = val
                header[current_var] = {}
            elif current_var is not None:
                header[current_var][code] = val
        elif section == "TABLES":
            if code == 0 and val == "TABLE":
                in_table = None
            elif code == 0 and val == "ENDTAB":
                if current_layer is not None:
                    layers[current_layer[2]] = current_layer
                    current_layer = None
                in_table = None
            elif in_table is None and code == 2:
                in_table = val
            elif in_table == "LAYER":
                if code == 0 and val == "LAYER":
                    if current_layer is not None:
                        layers[current_layer[2]] = current_layer
                    current_layer = {}
                elif current_layer is not None:
                    current_layer[code] = val
        elif section == "ENTITIES":
            if code == 0:
                if current_vertex is not None and current_polyline is not None:
                    current_polyline["vertices"].append(current_vertex)
                    current_vertex = None
                if val == "POLYLINE":
                    if current_entity is not None:
                        entities.append(current_entity)
                        current_entity = None
                    current_polyline = {"type": "POLYLINE", "attrs": {}, "vertices": []}
                elif val == "VERTEX":
                    assert current_polyline is not None
                    current_vertex = {}
                elif val == "SEQEND":
                    assert current_polyline is not None
                    entities.append(current_polyline)
                    current_polyline = None
                else:
                    if current_entity is not None:
                        entities.append(current_entity)
                    current_entity = {"type": val, "attrs": {}}
            else:
                if current_vertex is not None:
                    current_vertex[code] = val
                elif current_polyline is not None:
                    current_polyline["attrs"][code] = val
                elif current_entity is not None:
                    current_entity["attrs"][code] = val

    return {
        "header": header,
        "layers": layers,
        "entities": entities,
        "saw_eof": saw_eof,
    }


def _max_point_to_closed_polyline_distance(points: np.ndarray, poly: np.ndarray) -> float:
    worst = 0.0
    n = len(poly)
    for pt in points:
        best = float("inf")
        for idx in range(n):
            p0 = poly[idx]
            p1 = poly[(idx + 1) % n]
            seg = p1 - p0
            len_sq = float(np.dot(seg, seg))
            if len_sq <= 1e-24:
                dist = float(np.hypot(pt[0] - p0[0], pt[1] - p0[1]))
            else:
                t = float(np.clip(np.dot(pt - p0, seg) / len_sq, 0.0, 1.0))
                proj = p0 + t * seg
                dist = float(np.hypot(pt[0] - proj[0], pt[1] - proj[1]))
            best = min(best, dist)
        worst = max(worst, best)
    return worst


def test_dxf_structural_validity_and_round_trip(tmp_path: Path) -> None:
    pts = np.array(
        [[60.0, 0.0], [110.0, 0.0], [125.0, 35.0], [90.0, 62.0], [55.0, 28.0]],
        dtype=float,
    )
    path = TaskPath(pts, "Custom Walk")
    out = export_path_dxf(tmp_path / "walk.dxf", path, include_references=False, closed=True)
    text = out.read_text(encoding="ascii")

    for token in ("SECTION", "HEADER", "$INSUNITS", "TABLES", "ENTITIES", "POLYLINE", "VERTEX", "SEQEND", "EOF"):
        assert token in text

    parsed = _parse_dxf(text)
    assert parsed["saw_eof"] is True
    header = parsed["header"]
    assert header["$ACADVER"][1] == "AC1009"
    assert int(header["$MEASUREMENT"][70]) == 1
    assert int(header["$INSUNITS"][70]) == 4
    assert float(header["$EXTMIN"][10]) == pytest.approx(55.0, abs=1e-4)
    assert float(header["$EXTMIN"][20]) == pytest.approx(0.0, abs=1e-4)
    assert float(header["$EXTMAX"][10]) == pytest.approx(125.0, abs=1e-4)
    assert float(header["$EXTMAX"][20]) == pytest.approx(62.0, abs=1e-4)

    assert list(parsed["layers"].keys()) == ["TARGET_PATH"]
    assert int(parsed["layers"]["TARGET_PATH"][62]) == ACI_CYAN

    assert len(parsed["entities"]) == 1
    poly = parsed["entities"][0]
    assert poly["type"] == "POLYLINE"
    assert poly["attrs"][8] == "TARGET_PATH"
    assert int(poly["attrs"][66]) == 1
    assert int(poly["attrs"][70]) == 1

    parsed_xy = np.array([[float(v[10]), float(v[20])] for v in poly["vertices"]], dtype=float)
    parsed_z = np.array([float(v[30]) for v in poly["vertices"]], dtype=float)
    assert np.allclose(parsed_xy, pts, atol=1e-3, rtol=0.0)
    assert np.allclose(parsed_z, 0.0, atol=1e-6)

    # Open polyline flag 70 = 0 and dense resampling at 0.8 mm.
    open_out = export_path_dxf(
        tmp_path / "open_dense.dxf",
        pts,
        include_references=False,
        closed=False,
        resample_spacing_mm=0.8,
    )
    open_parsed = _parse_dxf(open_out.read_text(encoding="ascii"))
    open_poly = open_parsed["entities"][0]
    assert int(open_poly["attrs"][70]) == 0
    dense_xy = np.array([[float(v[10]), float(v[20])] for v in open_poly["vertices"]], dtype=float)
    assert len(dense_xy) > len(pts)
    seg_lens = np.hypot(np.diff(dense_xy[:, 0]), np.diff(dense_xy[:, 1]))
    assert np.max(seg_lens) <= 0.8005


def test_dxf_simplification_reduces_points_and_collapses_collinear_edges(tmp_path: Path) -> None:
    # Rectangle with midpoint at index 0 simplifies cleanly to 4 corners.
    rect_with_midpoints = np.array(
        [
            [5.0, 0.0],
            [10.0, 0.0],
            [10.0, 2.5],
            [10.0, 5.0],
            [5.0, 5.0],
            [0.0, 5.0],
            [0.0, 2.5],
            [0.0, 0.0],
        ],
        dtype=float,
    )
    rect_simplified = simplify_polyline_xy(rect_with_midpoints, 0.01, closed=True)
    assert len(rect_simplified) == 4
    expected_corners = {(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)}
    actual_corners = {(round(float(x), 4), round(float(y), 4)) for x, y in rect_simplified}
    assert actual_corners == expected_corners

    # Flat Walk: 70 raw points collapse dramatically while preserving flat ground stance & curvature.
    walk = flat_walk()
    assert len(walk.points) == 70
    simplified_walk_out = export_path_dxf(
        tmp_path / "walk_simplified.dxf",
        walk,
        include_references=False,
        simplify_tolerance_mm=DEFAULT_SIMPLIFY_TOLERANCE_MM,
    )
    parsed = _parse_dxf(simplified_walk_out.read_text(encoding="ascii"))
    poly = parsed["entities"][0]
    assert int(poly["attrs"][70]) == 1
    simp_xy = np.array([[float(v[10]), float(v[20])] for v in poly["vertices"]], dtype=float)
    assert 3 <= len(simp_xy) <= 25
    ground_pts = simp_xy[np.isclose(simp_xy[:, 1], 0.0, atol=1e-4)]
    assert len(ground_pts) == 2
    assert _max_point_to_closed_polyline_distance(walk.points, simp_xy) <= DEFAULT_SIMPLIFY_TOLERANCE_MM + 1e-6

    # Stair Up ordering: coarse <= simplified <= exact, always closed >= 3 vertices.
    stair = stair_up()
    coarse = simplify_polyline_xy(stair, COARSE_SIMPLIFY_TOLERANCE_MM, closed=True)
    medium = simplify_polyline_xy(stair, DEFAULT_SIMPLIFY_TOLERANCE_MM, closed=True)
    assert 3 <= len(coarse) <= len(medium) <= len(stair.points)
    assert _max_point_to_closed_polyline_distance(stair.points, coarse) <= COARSE_SIMPLIFY_TOLERANCE_MM + 1e-6


def test_dxf_reference_layers_toggle_and_contents(tmp_path: Path) -> None:
    walk = flat_walk()
    with_refs = export_path_dxf(
        tmp_path / "with_refs.dxf",
        walk,
        motor_a=(80.0, 180.0),
        motor_b=(200.0, 180.0),
        box_width=240.0,
        box_height=240.0,
        box_margin=10.0,
        include_references=True,
    )
    parsed = _parse_dxf(with_refs.read_text(encoding="ascii"))
    layers = parsed["layers"]
    assert set(layers.keys()) == {"TARGET_PATH", "GROUND_Y0", "MOTORS_AB", "PACKAGING_BOX"}
    assert int(layers["TARGET_PATH"][62]) == ACI_CYAN
    assert int(layers["GROUND_Y0"][62]) == ACI_GREEN
    assert int(layers["MOTORS_AB"][62]) == ACI_WHITE
    assert int(layers["PACKAGING_BOX"][62]) == ACI_RED

    by_layer: dict[str, list[dict]] = {}
    for ent in parsed["entities"]:
        layer_name = ent["attrs"][8]
        by_layer.setdefault(layer_name, []).append(ent)

    assert len(by_layer["TARGET_PATH"]) == 1
    assert len(by_layer["GROUND_Y0"]) == 1
    ground = by_layer["GROUND_Y0"][0]
    assert ground["type"] == "LINE"
    assert float(ground["attrs"][10]) == pytest.approx(0.0)
    assert float(ground["attrs"][20]) == pytest.approx(0.0)
    assert float(ground["attrs"][11]) == pytest.approx(240.0)
    assert float(ground["attrs"][21]) == pytest.approx(0.0)

    motors = by_layer["MOTORS_AB"]
    circles = [e for e in motors if e["type"] == "CIRCLE"]
    lines = [e for e in motors if e["type"] == "LINE"]
    assert len(circles) == 2
    assert len(lines) == 1
    assert {
        (round(float(c["attrs"][10]), 3), round(float(c["attrs"][20]), 3), float(c["attrs"][40]))
        for c in circles
    } == {
        (80.0, 180.0, MOTOR_PIN_RADIUS_MM),
        (200.0, 180.0, MOTOR_PIN_RADIUS_MM),
    }

    boxes = by_layer["PACKAGING_BOX"]
    assert len(boxes) == 2
    for box_poly in boxes:
        assert box_poly["type"] == "POLYLINE"
        assert int(box_poly["attrs"][70]) == 1
        assert len(box_poly["vertices"]) == 4

    # When box_width is omitted, ground spans path x-span +/- 20 mm.
    no_box = export_path_dxf(tmp_path / "no_box.dxf", walk, include_references=True)
    parsed_no_box = _parse_dxf(no_box.read_text(encoding="ascii"))
    ground_nb = [e for e in parsed_no_box["entities"] if e["attrs"][8] == "GROUND_Y0"][0]
    assert float(ground_nb["attrs"][10]) == pytest.approx(float(np.min(walk.points[:, 0])) - 20.0, abs=1e-4)
    assert float(ground_nb["attrs"][11]) == pytest.approx(float(np.max(walk.points[:, 0])) + 20.0, abs=1e-4)

    # include_references=False emits only TARGET_PATH.
    without_refs = export_path_dxf(
        tmp_path / "without_refs.dxf",
        walk,
        motor_a=(80.0, 180.0),
        motor_b=(200.0, 180.0),
        box_width=240.0,
        box_height=240.0,
        box_margin=10.0,
        include_references=False,
    )
    parsed_wo = _parse_dxf(without_refs.read_text(encoding="ascii"))
    assert list(parsed_wo["layers"].keys()) == ["TARGET_PATH"]
    assert len(parsed_wo["entities"]) == 1
    assert parsed_wo["entities"][0]["attrs"][8] == "TARGET_PATH"


def test_multi_path_dxf_export(tmp_path: Path) -> None:
    walk = flat_walk()
    stair = stair_up()
    out = export_path_dxf(tmp_path / "multi.dxf", [walk, stair], include_references=False)
    parsed = _parse_dxf(out.read_text(encoding="ascii"))

    assert set(parsed["layers"].keys()) == {"TARGET_PATH_FLAT_WALK", "TARGET_PATH_STAIR_UP"}
    assert len(parsed["entities"]) == 2
    by_layer = {ent["attrs"][8]: ent for ent in parsed["entities"]}
    for expected_layer, source in (("TARGET_PATH_FLAT_WALK", walk), ("TARGET_PATH_STAIR_UP", stair)):
        ent = by_layer[expected_layer]
        assert int(ent["attrs"][70]) == 1
        coords = np.array([[float(v[10]), float(v[20])] for v in ent["vertices"]], dtype=float)
        assert np.allclose(coords, source.points, atol=1e-3, rtol=0.0)

    # Duplicate names deduplicate without colliding.
    dup1 = TaskPath(walk.points, "Loop")
    dup2 = TaskPath(stair.points, "Loop")
    dup_out = export_path_dxf(tmp_path / "dup.dxf", [dup1, dup2], include_references=False)
    dup_parsed = _parse_dxf(dup_out.read_text(encoding="ascii"))
    assert set(dup_parsed["layers"].keys()) == {"TARGET_PATH_LOOP", "TARGET_PATH_LOOP_2"}


def test_solidworks_sketch_error_handling(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        export_path_dxf(tmp_path / "empty.dxf", [])
    with pytest.raises(ValueError):
        export_path_dxf(tmp_path / "single.dxf", np.array([[0.0, 0.0]]))
    with pytest.raises(ValueError):
        export_path_dxf(tmp_path / "nan.dxf", np.array([[0.0, 0.0], [np.nan, 1.0], [2.0, 0.0]]))
    with pytest.raises(ValueError):
        export_path_dxf(tmp_path / "inf.dxf", np.array([[0.0, 0.0], [np.inf, 1.0], [2.0, 0.0]]))
    with pytest.raises(ValueError):
        export_path_dxf(
            tmp_path / "bad_motor.dxf",
            flat_walk(),
            motor_a=(float("nan"), 180.0),
        )
    with pytest.raises(ValueError):
        export_path_dxf(tmp_path / "bad_box.dxf", flat_walk(), box_width=-10.0, box_height=100.0)
    with pytest.raises(ValueError):
        export_path_dxf(
            tmp_path / "bad_margin.dxf",
            flat_walk(),
            box_width=100.0,
            box_height=100.0,
            box_margin=60.0,
        )
    with pytest.raises(ValueError):
        export_path_dxf(tmp_path / "neg_tol.dxf", flat_walk(), simplify_tolerance_mm=-0.1)
    with pytest.raises(ValueError):
        export_path_dxf(tmp_path / "nan_tol.dxf", flat_walk(), simplify_tolerance_mm=float("nan"))
    with pytest.raises(ValueError):
        simplify_polyline_xy(flat_walk(), tolerance_mm=-1.0)


@pytest.fixture(scope="module")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "dark")
    return app


def test_gui_solidworks_sketch_export_wiring(qapp, monkeypatch, tmp_path: Path) -> None:
    window = LegStudioWindow()
    try:
        # Ensure two paths are loaded and checked.
        window.add_preset_path()
        window.preset_combo.setCurrentText("Stair Up")
        window.add_preset_path()
        qapp.processEvents()

        # Verify Level 1 button exists right below Export Selected Path CSV (DXF-only).
        level1_page = window.levels.widget(0)
        level1_buttons = [b.text() for b in level1_page.findChildren(QPushButton)]
        csv_idx = level1_buttons.index("Export Selected Path CSV")
        sketch_idx = level1_buttons.index("Export SolidWorks Sketch (.dxf)")
        assert sketch_idx == csv_idx + 1
        assert window.export_solidworks_sketch_button.text() == "Export SolidWorks Sketch (.dxf)"
        assert window.export_panel.sketch_export_button.text() == "Export Sketch (.dxf)..."

        # 1. Default simplified DXF for selected Flat Walk via Level 1 button.
        window.path_list.setCurrentRow(0)
        simplified_out = tmp_path / "flat_simplified.dxf"

        def accept_default_simplified(dlg: SolidWorksSketchExportDialog) -> int:
            assert dlg.detail_simplified_radio.isChecked()
            assert dlg.simplify_tolerance_mm() == DEFAULT_SIMPLIFY_TOLERANCE_MM
            assert dlg.file_filter() == "SolidWorks 2D Sketch (*.dxf)"
            assert dlg.default_filename().endswith(".dxf")
            return SolidWorksSketchExportDialog.DialogCode.Accepted

        monkeypatch.setattr(SolidWorksSketchExportDialog, "exec", accept_default_simplified)
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(simplified_out), "SolidWorks 2D Sketch (*.dxf)")),
        )
        monkeypatch.setattr(
            app_module.QMessageBox,
            "critical",
            staticmethod(lambda parent, title, text: pytest.fail(f"{title}: {text}")),
        )

        window.export_solidworks_sketch_button.click()
        qapp.processEvents()

        assert simplified_out.exists()
        parsed_simp = _parse_dxf(simplified_out.read_text(encoding="ascii"))
        simp_poly = [e for e in parsed_simp["entities"] if e["attrs"][8] == "TARGET_PATH"][0]
        assert len(simp_poly["vertices"]) <= 25
        status_msg = window.statusBar().currentMessage()
        assert "pts" in status_msg
        assert "Insert → DXF/DWG" in status_msg
        assert str(simplified_out) in status_msg

        # 2. Coarse and Exact detail modes via ExportPanel button.
        coarse_out = tmp_path / "flat_coarse.dxf"
        exact_out = tmp_path / "flat_exact.dxf"

        def accept_coarse(dlg: SolidWorksSketchExportDialog) -> int:
            dlg.detail_coarse_radio.setChecked(True)
            assert dlg.simplify_tolerance_mm() == COARSE_SIMPLIFY_TOLERANCE_MM
            return SolidWorksSketchExportDialog.DialogCode.Accepted

        monkeypatch.setattr(SolidWorksSketchExportDialog, "exec", accept_coarse)
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(coarse_out), "SolidWorks 2D Sketch (*.dxf)")),
        )
        window.export_panel.sketch_export_button.click()
        qapp.processEvents()

        def accept_exact(dlg: SolidWorksSketchExportDialog) -> int:
            dlg.detail_exact_radio.setChecked(True)
            assert dlg.simplify_tolerance_mm() is None
            return SolidWorksSketchExportDialog.DialogCode.Accepted

        monkeypatch.setattr(SolidWorksSketchExportDialog, "exec", accept_exact)
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(exact_out), "SolidWorks 2D Sketch (*.dxf)")),
        )
        window.export_panel.sketch_export_button.click()
        qapp.processEvents()

        coarse_pts = len(
            [e for e in _parse_dxf(coarse_out.read_text(encoding="ascii"))["entities"] if e["attrs"][8] == "TARGET_PATH"][0]["vertices"]
        )
        exact_pts = len(
            [e for e in _parse_dxf(exact_out.read_text(encoding="ascii"))["entities"] if e["attrs"][8] == "TARGET_PATH"][0]["vertices"]
        )
        assert coarse_pts <= len(simp_poly["vertices"]) < exact_pts
        assert exact_pts == len(window.paths[0].points)

        # 3. Checked multi-path DXF via Level 1 button.
        checked_out = tmp_path / "checked_paths.dxf"

        def accept_checked_dxf(dlg: SolidWorksSketchExportDialog) -> int:
            dlg.scope_checked_radio.setChecked(True)
            dlg.include_references_checkbox.setChecked(True)
            return SolidWorksSketchExportDialog.DialogCode.Accepted

        monkeypatch.setattr(SolidWorksSketchExportDialog, "exec", accept_checked_dxf)
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(checked_out), "SolidWorks 2D Sketch (*.dxf)")),
        )
        window.export_solidworks_sketch_button.click()
        qapp.processEvents()

        parsed_checked = _parse_dxf(checked_out.read_text(encoding="ascii"))
        assert "TARGET_PATH_FLAT_WALK" in parsed_checked["layers"]
        assert "TARGET_PATH_STAIR_UP" in parsed_checked["layers"]
        assert "MOTORS_AB" in parsed_checked["layers"]
        assert "GROUND_Y0" in parsed_checked["layers"]
        assert "PACKAGING_BOX" in parsed_checked["layers"]

        # 4. CADExportDialog companion checkbox exports .dxf only (never .sldcrv).
        cad_dialog = CADExportDialog(window)
        assert cad_dialog.also_export_sketch_checkbox.text() == "Also export SolidWorks path sketch (.dxf)"
        assert cad_dialog.also_export_sketch_checkbox.isChecked() is False
        assert cad_dialog.also_export_sketch() is False

        if is_cadquery_available():
            step_out = tmp_path / "with_companion.step"
            confirmations: list[tuple[str, str]] = []

            def accept_cad_with_sketch(dlg: CADExportDialog) -> int:
                dlg.also_export_sketch_checkbox.setChecked(True)
                return CADExportDialog.DialogCode.Accepted

            monkeypatch.setattr(CADExportDialog, "exec", accept_cad_with_sketch)
            monkeypatch.setattr(
                QFileDialog,
                "getSaveFileName",
                staticmethod(lambda *args, **kwargs: (str(step_out), "STEP Assembly (*.step *.stp)")),
            )
            monkeypatch.setattr(
                QMessageBox,
                "information",
                staticmethod(lambda parent, title, text: confirmations.append((title, text))),
            )

            window.export_panel.cad_export_button.click()
            qapp.processEvents()

            assert step_out.exists()
            assert (tmp_path / "with_companion_path.dxf").exists()
            assert not (tmp_path / "with_companion_path.sldcrv").exists()
            assert len(confirmations) == 1
            assert "Companion DXF" in confirmations[0][1]
            assert "Companion Curve" not in confirmations[0][1]
    finally:
        window.animation_timer.stop()
        window.export_panel.simulator.simulation_timer.stop()
        window.close()
        qapp.processEvents()

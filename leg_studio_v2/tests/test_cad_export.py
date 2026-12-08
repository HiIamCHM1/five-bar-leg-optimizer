"""Unit and GUI smoke tests for upgraded STL and SolidWorks STEP CAD exports."""

from __future__ import annotations

import os
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from leg_studio_v2.cad_export import (
    CAD_FORMAT_STEP,
    CAD_FORMAT_STL_MERGED,
    CAD_FORMAT_STL_ZIP,
    CAD_SCOPE_FULL_ASSEMBLY,
    CAD_SCOPE_LINKS_ONLY,
    CadQueryUnavailableError,
    build_assembly_parts,
    export_cad,
    export_step_assembly,
    export_stl_merged,
    export_stl_separate,
    is_cadquery_available,
)
from leg_studio_v2.core.types import MechanismParams
from leg_studio_v2.engineering.assembly import AssemblyDimensions, AssemblyPose
from leg_studio_v2.ui import app as app_module
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.panels import CADExportDialog
from leg_studio_v2.ui.theme import apply_theme


def _sample_params() -> MechanismParams:
    return MechanismParams(
        d=60.0,
        a=90.0,
        b=120.0,
        motor_a=(-30.0, 180.0),
        motor_b=(30.0, 180.0),
    )


def _sample_pose() -> AssemblyPose:
    return AssemblyPose(
        motor_a=np.array([-30.0, 180.0]),
        motor_b=np.array([30.0, 180.0]),
        knee_left=np.array([-90.0, 112.91796]),
        knee_right=np.array([90.0, 112.91796]),
        foot=np.array([0.0, 33.54542]),
    )


def _sample_dimensions() -> AssemblyDimensions:
    return AssemblyDimensions(
        link_width_mm=20.0,
        link_thickness_mm=4.0,
        bore_diameter_mm=5.0,
    )


def _binary_stl_triangle_count(data: bytes) -> int:
    assert len(data) > 84
    count = struct.unpack("<I", data[80:84])[0]
    assert count > 0
    assert len(data) == 84 + 50 * count
    return int(count)


def test_stl_merged_links_only_and_full_assembly(tmp_path: Path) -> None:
    params = _sample_params()
    pose = _sample_pose()
    dims = _sample_dimensions()

    links_res = export_stl_merged(
        params,
        tmp_path / "links.stl",
        pose=pose,
        dimensions=dims,
        scope=CAD_SCOPE_LINKS_ONLY,
    )
    full_res = export_stl_merged(
        params,
        tmp_path / "assembly.stl",
        pose=pose,
        dimensions=dims,
        scope=CAD_SCOPE_FULL_ASSEMBLY,
        include_fasteners=True,
    )
    ascii_res = export_stl_merged(
        params,
        tmp_path / "links_ascii.stl",
        pose=pose,
        dimensions=dims,
        scope=CAD_SCOPE_LINKS_ONLY,
        binary=False,
    )

    assert links_res.path.exists()
    assert full_res.path.exists()
    assert links_res.part_names == ("link_a", "link_b")
    assert len(full_res.part_names) > len(links_res.part_names)

    links_tris = _binary_stl_triangle_count(links_res.path.read_bytes())
    full_tris = _binary_stl_triangle_count(full_res.path.read_bytes())
    assert full_tris > links_tris

    ascii_text = ascii_res.path.read_text(encoding="ascii")
    assert ascii_text.startswith("solid ")
    assert "endsolid" in ascii_text


def test_stl_separate_parts_zip_and_fasteners_toggle(tmp_path: Path) -> None:
    params = _sample_params()
    pose = _sample_pose()
    dims = _sample_dimensions()

    with_fasteners = export_stl_separate(
        params,
        tmp_path / "full_with_fasteners.zip",
        pose=pose,
        dimensions=dims,
        scope=CAD_SCOPE_FULL_ASSEMBLY,
        include_fasteners=True,
    )
    without_fasteners = export_stl_separate(
        params,
        tmp_path / "full_no_fasteners.zip",
        pose=pose,
        dimensions=dims,
        scope=CAD_SCOPE_FULL_ASSEMBLY,
        include_fasteners=False,
    )
    links_zip = export_stl_separate(
        params,
        tmp_path / "links_parts.zip",
        pose=pose,
        dimensions=dims,
        scope=CAD_SCOPE_LINKS_ONLY,
    )

    with zipfile.ZipFile(with_fasteners.path, "r") as zf:
        names_with = zf.namelist()
        assert len(names_with) == with_fasteners.component_count
        assert any("motor_plate_back.stl" in n for n in names_with)
        assert any("link_a_left.stl" in n for n in names_with)
        assert any("link_b_left.stl" in n for n in names_with)
        assert any("link_a_right.stl" in n for n in names_with)
        assert any("link_b_right.stl" in n for n in names_with)
        assert any("bearing_" in n for n in names_with)
        assert any("spacer_" in n for n in names_with)
        assert any("pin_" in n for n in names_with)
        assert any("washer_foot.stl" in n for n in names_with)
        for name in names_with:
            _binary_stl_triangle_count(zf.read(name))

    with zipfile.ZipFile(without_fasteners.path, "r") as zf:
        names_without = zf.namelist()
        assert len(names_without) == 8
        assert not any("bearing_" in n for n in names_without)
        assert not any("spacer_" in n for n in names_without)
        assert not any("pin_" in n for n in names_without)
        assert not any("washer_" in n for n in names_without)

    with zipfile.ZipFile(links_zip.path, "r") as zf:
        assert zf.namelist() == ["01_link_a.stl", "02_link_b.stl"]


def test_step_export_links_only_and_full_assembly(tmp_path: Path) -> None:
    assert is_cadquery_available(), "CadQuery must be installed in the active environment"
    import cadquery as cq

    params = _sample_params()
    pose = _sample_pose()
    dims = _sample_dimensions()

    links_step = export_step_assembly(
        params,
        tmp_path / "links.step",
        pose=pose,
        dimensions=dims,
        scope=CAD_SCOPE_LINKS_ONLY,
    )
    full_step = export_step_assembly(
        params,
        tmp_path / "full_assembly.step",
        pose=pose,
        dimensions=dims,
        scope=CAD_SCOPE_FULL_ASSEMBLY,
        include_fasteners=True,
    )

    for res in (links_step, full_step):
        text = res.path.read_text(encoding="utf-8", errors="ignore").strip()
        assert text.startswith("ISO-10303-21;")
        assert text.endswith("END-ISO-10303-21;")
        assert "MILLI" in text
        assert "CYLINDRICAL_SURFACE" in text

    links_text = links_step.path.read_text(encoding="utf-8", errors="ignore")
    assert "link_a" in links_text
    assert "link_b" in links_text

    full_text = full_step.path.read_text(encoding="utf-8", errors="ignore")
    for expected_name in (
        "motor_plate_back",
        "motor_plate_front",
        "motor_a",
        "motor_b",
        "link_a_left",
        "link_a_right",
        "link_b_left",
        "link_b_right",
        "pin_foot",
        "bearing_knee_left_1",
        "spacer_knee_left",
        "washer_foot",
    ):
        assert expected_name in full_text, f"Missing {expected_name} in STEP assembly"

    # Re-import both STEP files via CadQuery and verify non-zero mm bounding boxes.
    imported_links = cq.importers.importStep(str(links_step.path))
    bb_links = imported_links.val().BoundingBox()
    assert bb_links.xlen == pytest.approx(params.b + dims.link_width_mm, abs=0.5)
    assert bb_links.zlen == pytest.approx(dims.link_thickness_mm, abs=0.2)

    imported_full = cq.importers.importStep(str(full_step.path))
    bb_full = imported_full.val().BoundingBox()
    assert bb_full.xlen > 100.0
    assert bb_full.ylen > 100.0
    assert bb_full.zlen > dims.motor_length_mm


def test_step_export_lazy_import_error_message(monkeypatch, tmp_path: Path) -> None:
    import leg_studio_v2.cad_export as cad_mod

    def fake_missing():
        raise CadQueryUnavailableError(
            "STEP export requires CadQuery (OpenCASCADE).\n"
            "Install it with:\n\n    pip install cadquery"
        )

    monkeypatch.setattr(cad_mod, "_import_cadquery", fake_missing)
    with pytest.raises(CadQueryUnavailableError, match="pip install cadquery"):
        export_cad(
            _sample_params(),
            tmp_path / "missing.step",
            fmt=CAD_FORMAT_STEP,
            scope=CAD_SCOPE_LINKS_ONLY,
        )


@pytest.fixture(scope="module")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "dark")
    return app


def test_gui_cad_export_dialog_options_and_wiring(qapp, monkeypatch, tmp_path: Path) -> None:
    window = LegStudioWindow()
    try:
        window.add_preset_path()
        button = window.export_panel.stl_export_button
        assert button.text() == "Export CAD (STL / STEP)..."
        assert window.export_panel.cad_export_button is button

        dialog = CADExportDialog(window)
        assert dialog.scope_full_radio.isChecked()
        assert dialog.include_fasteners_checkbox.isChecked()
        assert dialog.include_fasteners_checkbox.isEnabled()
        assert dialog.format_step_radio.isChecked()
        assert dialog.selected_scope() == CAD_SCOPE_FULL_ASSEMBLY
        assert dialog.selected_format() == CAD_FORMAT_STEP
        assert dialog.default_filename().endswith(".step")

        # Switching to Printable Links Only disables fasteners checkbox.
        dialog.scope_links_radio.setChecked(True)
        assert not dialog.include_fasteners_checkbox.isEnabled()
        assert dialog.include_fasteners() is False
        assert dialog.selected_scope() == CAD_SCOPE_LINKS_ONLY

        # Switching formats updates selected_format, filename, and filter.
        dialog.format_stl_zip_radio.setChecked(True)
        assert dialog.selected_format() == CAD_FORMAT_STL_ZIP
        assert dialog.default_filename().endswith(".zip")
        assert "*.zip" in dialog.file_filter()

        dialog.format_stl_merged_radio.setChecked(True)
        assert dialog.selected_format() == CAD_FORMAT_STL_MERGED
        assert dialog.default_filename().endswith(".stl")
        assert "*.stl" in dialog.file_filter()

        # Smoke test full button click -> dialog accept -> file save -> confirmation message.
        out_step = tmp_path / "gui_exported.step"
        confirmations: list[tuple[str, str]] = []

        monkeypatch.setattr(CADExportDialog, "exec", lambda self: CADExportDialog.DialogCode.Accepted)
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(out_step), "STEP Assembly (*.step *.stp)")),
        )
        monkeypatch.setattr(
            QMessageBox,
            "information",
            staticmethod(lambda parent, title, text: confirmations.append((title, text))),
        )
        monkeypatch.setattr(
            app_module.QMessageBox,
            "warning",
            staticmethod(lambda *args, **kwargs: None),
        )
        monkeypatch.setattr(
            app_module.QMessageBox,
            "critical",
            staticmethod(lambda parent, title, text: pytest.fail(f"{title}: {text}")),
        )

        button.click()
        qapp.processEvents()

        assert out_step.exists()
        assert out_step.stat().st_size > 1000
        assert len(confirmations) == 1
        title, body = confirmations[0]
        assert "Complete" in title
        assert str(out_step) in body
        assert "STEP" in body
        assert "29" in body
    finally:
        window.animation_timer.stop()
        window.export_panel.simulator.simulation_timer.stop()
        window.close()
        qapp.processEvents()

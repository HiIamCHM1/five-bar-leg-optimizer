"""Unit and GUI tests for the closed-form Lightweight Pocket Cutout feature."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from leg_studio_v2.cad_export import (
    CAD_FORMAT_STEP,
    CAD_FORMAT_STL_MERGED,
    CAD_SCOPE_FULL_ASSEMBLY,
    CAD_SCOPE_LINKS_ONLY,
    build_assembly_parts,
    export_cad,
    is_cadquery_available,
)
from leg_studio_v2.core.evaluator import check_fabrication_tolerance, evaluate_paths, verify_paths
from leg_studio_v2.core.io_project import LoadSpec, ManufacturingSpec, load_project
from leg_studio_v2.core.packaging import MotorMount
from leg_studio_v2.core.paths import flat_walk, snap_path_to_ground
from leg_studio_v2.core.types import EvalConfig, MechanismParams, OptimizationResult
from leg_studio_v2.engineering.assembly import build_assembly_geometry, dimensions_from_context
from leg_studio_v2.engineering.libraries import load_hardware_library, load_material_library
from leg_studio_v2.engineering.stl_export import rounded_dogbone_mesh, validate_mesh
from leg_studio_v2.engineering.structural import analyze_structure, compute_max_pocket
from leg_studio_v2.ui.app import LegStudioWindow


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    return app if app is not None else QApplication([])


@pytest.fixture()
def window(qapp: QApplication):
    win = LegStudioWindow()
    yield win
    win.animation_timer.stop()
    win.export_panel.simulation_timer.stop()
    if win._level3_refresh_timer.isActive():
        win._level3_refresh_timer.stop()
    win.close()


def _wait_debounce(window: LegStudioWindow, qapp: QApplication, timeout_s: float = 1.0) -> None:
    deadline = time.monotonic() + timeout_s
    while window._level3_refresh_timer.isActive() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()


def test_pocket_geometry_eligibility_and_rib_boss_clearances() -> None:
    """Pocket cutout enforces L >= 3.5*w, w >= 12 mm, rib wall >= max(2.5, 0.22*w), and boss >= 1.5*d."""
    assert compute_max_pocket(60.0, 20.0, 5.0) is None  # L/w = 3.0 < 3.5
    assert compute_max_pocket(80.0, 10.0, 3.0) is None  # w = 10 < 12 mm

    pocket = compute_max_pocket(160.0, 20.0, 5.0)
    assert pocket is not None
    assert pocket.rib_wall_mm >= max(2.5, 0.22 * 20.0) - 1e-9
    assert pocket.boss_clearance_mm >= 1.5 * 5.0 - 1e-9
    assert pocket.length_mm > pocket.width_mm >= 2.0
    assert pocket.area_mm2 > 0.0


def test_pocket_reduces_mass_and_preserves_sf_or_skips() -> None:
    """Enabled pocket reduces mass while maintaining SF >= target_SF, or skips to preserve SF."""
    mount = MotorMount()
    params = MechanismParams(mount.distance, 70.0, 160.0, mount.motor_a, mount.motor_b)
    walk = snap_path_to_ground(flat_walk())
    cfg = EvalConfig()
    alu = load_material_library()["materials"]["Aluminum 6061-T6"]
    pla = load_material_library()["materials"]["PLA"]
    hw = load_hardware_library()

    # Generous thickness (Aluminum, 6 mm, 40 N): full pocket applies and saves substantial mass.
    solid = analyze_structure(
        params,
        [walk],
        cfg,
        "Aluminum 6061-T6",
        alu,
        LoadSpec(value_n=40.0),
        ManufacturingSpec(material="Aluminum 6061-T6", auto_thickness=False, thickness_mm=6.0, pocket_cutout=False),
        hw,
    )
    pocketed = analyze_structure(
        params,
        [walk],
        cfg,
        "Aluminum 6061-T6",
        alu,
        LoadSpec(value_n=40.0),
        ManufacturingSpec(material="Aluminum 6061-T6", auto_thickness=False, thickness_mm=6.0, pocket_cutout=True),
        hw,
    )
    assert pocketed.pocket_status == "applied"
    assert pocketed.pocket_a is not None and pocketed.pocket_b is not None
    assert pocketed.link_mass_g < solid.link_mass_g
    assert pocketed.pocket_mass_saved_g == pytest.approx(solid.link_mass_g - pocketed.link_mass_g, rel=1e-6)
    assert pocketed.pocket_mass_saved_pct > 15.0
    assert pocketed.overall_safety_factor >= 2.0

    # Marginal PLA design where SF is already below target_SF (2.0): cutout is skipped cleanly.
    skipped = analyze_structure(
        params,
        [walk],
        cfg,
        "PLA",
        pla,
        LoadSpec(value_n=80.0),
        ManufacturingSpec(material="PLA", auto_thickness=False, thickness_mm=3.0, pocket_cutout=True),
        hw,
    )
    assert skipped.pocket_a is None and skipped.pocket_b is None
    assert skipped.pocket_status == "Cutout skipped to preserve SF"
    assert skipped.pocket_mass_saved_g == 0.0


def test_pocket_stl_3d_assembly_and_step_export_integrity(tmp_path: Path) -> None:
    """Pocketed dogbone mesh is watertight, renders in 3D assembly, and exports cleanly to STL & STEP."""
    solid_mesh = rounded_dogbone_mesh(160.0, 20.0, 4.0, 5.0, segments_per_half=24)
    pocket_mesh = rounded_dogbone_mesh(
        160.0, 20.0, 4.0, 5.0, segments_per_half=24, pocket_length_mm=140.0, pocket_width_mm=10.0
    )
    r_solid = validate_mesh(solid_mesh)
    r_pocket = validate_mesh(pocket_mesh)
    assert r_pocket["watertight"] and r_pocket["nonmanifold_edges"] == 0
    assert r_pocket["positive_outward_volume"]
    assert r_pocket["signed_volume_mm3"] < r_solid["signed_volume_mm3"]

    expected_removed = ((140.0 - 10.0) * 10.0 + math.pi * 5.0**2) * 4.0
    actual_removed = r_solid["signed_volume_mm3"] - r_pocket["signed_volume_mm3"]
    assert actual_removed == pytest.approx(expected_removed, rel=0.01)

    mount = MotorMount()
    params = MechanismParams(mount.distance, 70.0, 160.0, mount.motor_a, mount.motor_b)
    walk = snap_path_to_ground(flat_walk())
    alu = load_material_library()["materials"]["Aluminum 6061-T6"]
    hw = load_hardware_library()
    mfg = ManufacturingSpec(
        material="Aluminum 6061-T6",
        auto_thickness=False,
        thickness_mm=6.0,
        pocket_cutout=True,
    )
    rep = analyze_structure(params, [walk], EvalConfig(), "Aluminum 6061-T6", alu, LoadSpec(value_n=40.0), mfg, hw)
    dims = dimensions_from_context(mfg, rep)
    assert dims.pocket_a_length_mm > 0.0 and dims.pocket_b_length_mm > 0.0

    # 3D Assembly geometry builds cleanly with pocketed links.
    geom = build_assembly_geometry(params, dimensions=dims)
    assert geom.components["b_L"].shape[0] > 0

    parts = build_assembly_parts(params, dimensions=dims, scope=CAD_SCOPE_LINKS_ONLY)
    assert all(p.pocket_length_mm > 0.0 and p.pocket_width_mm > 0.0 for p in parts)

    stl_res = export_cad(
        params,
        tmp_path / "pocket_assembly.stl",
        fmt=CAD_FORMAT_STL_MERGED,
        scope=CAD_SCOPE_FULL_ASSEMBLY,
        dimensions=dims,
    )
    assert stl_res.path.exists() and stl_res.path.stat().st_size > 0

    if is_cadquery_available():
        import cadquery as cq

        step_pocket = export_cad(
            params,
            tmp_path / "pocket_links.step",
            fmt=CAD_FORMAT_STEP,
            scope=CAD_SCOPE_LINKS_ONLY,
            dimensions=dims,
        )
        solid_dims = dimensions_from_context(
            ManufacturingSpec(material="Aluminum 6061-T6", auto_thickness=False, thickness_mm=6.0, pocket_cutout=False)
        )
        step_solid = export_cad(
            params,
            tmp_path / "solid_links.step",
            fmt=CAD_FORMAT_STEP,
            scope=CAD_SCOPE_LINKS_ONLY,
            dimensions=solid_dims,
        )
        assert step_pocket.path.exists() and step_pocket.path.stat().st_size > 0
        vol_pocket = cq.importers.importStep(str(step_pocket.path)).val().Volume()
        vol_solid = cq.importers.importStep(str(step_solid.path)).val().Volume()
        assert vol_pocket < vol_solid * 0.85


def test_gui_pocket_checkbox_live_update_and_json_roundtrip(
    window: LegStudioWindow, qapp: QApplication, tmp_path: Path
) -> None:
    """Level 3 pocket checkbox defaults OFF, updates mass saved & 3D view live, and round-trips JSON."""
    assert not window.pocket_cutout.isChecked()

    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window.add_preset_path()
    project = window.current_project()
    params = MechanismParams(
        project.mount.distance, 70.0, 160.0, project.mount.motor_a, project.mount.motor_b
    )
    coarse = evaluate_paths(params, project.paths, project.eval_config, goal="balanced")
    dense = verify_paths(params, project.paths, project.eval_config, goal="balanced")
    tol = check_fabrication_tolerance(params, project.paths, project.eval_config)
    window.results = {
        "balanced": OptimizationResult(
            goal="balanced",
            success=True,
            found_feasible=coarse.feasible,
            verified_feasible=dense.strictly_feasible,
            params=params,
            objective=coarse.objective,
            report=coarse,
            verified_report=dense,
            n_evaluations=10,
            runtime_s=0.05,
            lock_a=False,
            lock_b=False,
            tolerance=tol,
        )
    }
    window.optimized_path_indices = {0}
    window.material_combo.setCurrentText("Aluminum 6061-T6")
    window.auto_thickness.setChecked(False)
    window.link_width.setValue(20.0)
    window.thickness.setValue(6.0)
    window.present_results()
    _wait_debounce(window, qapp)

    solid_mass = window.structural_report.link_mass_g
    assert window.export_panel.capacity_labels["Lightweight pocket"].text() == "Off"

    window.pocket_cutout.setChecked(True)
    _wait_debounce(window, qapp)

    assert window.structural_report is not None
    assert window.structural_report.link_mass_g < solid_mass
    pocket_label = window.export_panel.capacity_labels["Lightweight pocket"].text()
    assert pocket_label.startswith("Mass saved:") and "(-" in pocket_label
    geom = window.export_panel.assembly_view.current_geometry
    assert geom is not None and geom.dimensions.pocket_b_length_mm > 0.0

    saved = tmp_path / "pocket_project.json"
    window.export_project(saved)
    loaded = load_project(saved)
    assert loaded.manufacturing.pocket_cutout is True

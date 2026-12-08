from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from matplotlib.colors import to_rgb
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.evaluator import (
    check_fabrication_tolerance,
    evaluate_paths,
    verify_paths,
)
from leg_studio_v2.core.optimizer import optimize_design, optimize_three_goals
from leg_studio_v2.core.packaging import BoundingBox, MotorMount
from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.core.types import EvalConfig, MechanismParams
from leg_studio_v2.ui.app import LegStudioWindow
from leg_studio_v2.ui.theme import COLORS


def reference() -> MechanismParams:
    mount = MotorMount()
    return MechanismParams(mount.distance, 70.0, 160.0, mount.motor_a, mount.motor_b)


@pytest.fixture(scope="session")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qapp):
    widget = LegStudioWindow()
    widget.show()
    qapp.processEvents()
    yield widget
    widget.animation_timer.stop()
    widget.close()
    qapp.processEvents()


@pytest.mark.parametrize(
    "box",
    [
        BoundingBox(),
        BoundingBox(width_mm=200.0),
        BoundingBox(height_mm=100.0),
    ],
    ids=["left-knee", "right-knee", "top-wall"],
)
def test_packaging_wall_violations_reject_coarse_dense_and_optimizer(box: BoundingBox) -> None:
    config = EvalConfig(packaging_box=box)
    params = reference()
    coarse = evaluate_paths(params, [flat_walk()], config)
    dense = verify_paths(params, [flat_walk()], config)
    assert not coarse.feasible and not dense.feasible
    assert "box_wall" in coarse.rejection_reasons
    assert "box_wall" in dense.rejection_reasons
    assert coarse.box_wall_violation_count > 0
    assert coarse.max_box_wall_overshoot_mm > 0.0
    assert coarse.violations["box_wall"] > 0.0

    optimized = optimize_design(
        [flat_walk()], config, params, lock_a=True, lock_b=True, check_tolerance=False
    )
    assert not optimized.found_feasible
    assert not optimized.verified_feasible
    assert not optimized.success
    assert "box_wall" in optimized.report.rejection_reasons
    assert "box_wall" in optimized.verified_report.rejection_reasons


def test_tolerance_corner_order_count_verdict_and_v1_worst_margin(monkeypatch) -> None:
    calls = []

    def two_passing_corners(params, paths, config, goal="balanced", *, dense=False):
        calls.append((params.a, params.b, tuple(paths), config, dense))
        feasible = params.a >= 70.0
        return SimpleNamespace(
            feasible=feasible,
            worst_margin=(params.a + params.b) / 1000.0 if feasible else 0.0,
            rejection_reasons=() if feasible else ("margin",),
        )

    monkeypatch.setattr("leg_studio_v2.core.evaluator.evaluate_paths", two_passing_corners)
    config = EvalConfig()
    path = flat_walk()
    report = check_fabrication_tolerance(
        reference(), [path], config, delta_mm=0.5, dense=True
    )
    assert [(call[0], call[1]) for call in calls] == [
        (70.5, 160.5),
        (70.5, 159.5),
        (69.5, 160.5),
        (69.5, 159.5),
    ]
    assert all(call[2] == (path,) for call in calls)
    assert all(call[3] is config and call[4] for call in calls)
    assert report.corners_passed == 2
    assert report.pass_rate_pct == 50.0
    assert report.verdict == "Partial"
    assert report.worst_corner_margin == 0.0


def test_actual_tolerance_robust_and_infeasible_verdicts() -> None:
    robust = check_fabrication_tolerance(reference(), [flat_walk()], EvalConfig())
    assert robust.corners_passed == 4
    assert robust.pass_rate_pct == 100.0
    assert robust.verdict == "Feasible"
    assert robust.worst_corner_margin == pytest.approx(
        min(corner.worst_margin for corner in robust.corners)
    )
    assert robust.worst_corner_margin > 0.0

    infeasible = check_fabrication_tolerance(
        reference(), [flat_walk()], EvalConfig(packaging_box=BoundingBox())
    )
    assert infeasible.corners_passed == 0
    assert infeasible.pass_rate_pct == 0.0
    assert infeasible.verdict == "Infeasible"
    assert infeasible.worst_corner_margin == 0.0


def test_empty_startup_path_only_and_failed_default_still_renders_linkage(window: LegStudioWindow) -> None:
    canvas = window.design_canvas
    assert window.paths == []
    assert not window.show_default_design.isChecked()
    assert canvas.params is None and canvas.frame_count == 0
    assert not canvas.linkage_visible
    assert canvas._box_artist.get_visible()
    assert canvas._clearance_artist.get_visible()
    assert all(artist.get_visible() for artist in canvas._margin_artists)
    assert canvas._ground_artist.get_visible()
    assert canvas._motor_artist.get_visible()
    assert all(len(artist.get_xdata()) == 0 for artist in canvas._bar_artists)

    window.paths.append(flat_walk())
    window._refresh_path_list()
    window.refresh_design()
    assert canvas._box_artist.get_visible()
    assert canvas._motor_artist.get_visible()
    assert len(canvas._path_artists) == 1
    assert not canvas.linkage_visible
    assert len(canvas._margin_artists) == 3
    assert all(artist.get_visible() for artist in canvas._margin_artists)

    # Removing the selected path removes the target curve while keeping the
    # packaging box, margins, ground line, and motors visible for drawing.
    window.path_list.setCurrentRow(0)
    window.remove_selected_path()
    assert window.paths == []
    assert len(canvas._path_artists) == 0
    assert canvas._box_artist.get_visible()
    assert canvas._clearance_artist.get_visible()
    assert all(artist.get_visible() for artist in canvas._margin_artists)
    assert canvas._ground_artist.get_visible()
    assert canvas._motor_artist.get_visible()

    window.paths.append(flat_walk())
    window._refresh_path_list()
    window.refresh_design()

    window.show_default_design.setChecked(True)
    assert window.default_report is not None
    assert not window.default_report.feasible
    assert "box_wall" in window.default_report.rejection_reasons
    assert canvas.linkage_visible
    assert all(len(artist.get_xdata()) == 2 for artist in canvas._bar_artists)
    assert "Default design cannot walk this path" in canvas._status.get_text()
    assert "showing current candidate" in canvas._status.get_text()


def test_v1_styles_badge_overlays_and_optimization_hides_default(window: LegStudioWindow) -> None:
    window.paths.append(flat_walk())
    window.box_width.setValue(300.0)
    window.box_height.setValue(300.0)
    window._refresh_path_list()
    window.show_default_design.setChecked(True)
    canvas = window.design_canvas
    assert canvas.linkage_visible
    assert [artist.get_linestyle() for artist in canvas._bar_artists] == ["-", "-", "--", "--"]
    assert [artist.get_color() for artist in canvas._bar_artists] == [
        COLORS.BLUE,
        COLORS.AMBER,
        COLORS.BLUE,
        COLORS.AMBER,
    ]
    assert canvas._chassis_artist.get_color() == COLORS.LIGHT
    assert canvas._chassis_artist.get_linestyle() == "-"
    assert canvas._motor_artist.get_marker() == "s"
    assert canvas._box_artist.get_edgecolor()[:3] == to_rgb(COLORS.LIGHT)
    assert "±0.5 mm tol: 4/4 (100% pass) — Feasible" in canvas._summary.get_text()
    assert "Moving length" in canvas._summary.get_text()
    assert "Worst margin" in canvas._summary.get_text()

    window.results = optimize_three_goals(
        window.current_project().paths,
        window.current_project().eval_config,
        window.current_project().mechanism(),
        lock_a=True,
        lock_b=True,
    )
    window.present_results()
    assert not window.show_default_design.isChecked()
    assert window.goal_checkboxes["balanced"].isChecked()
    assert not canvas._overlay_artists  # One checked goal uses the full V1 main linkage.
    window.goal_checkboxes["minimize_size"].setChecked(True)
    overlay = canvas._overlay_artists["balanced"]
    assert set(canvas._overlay_artists) == {"balanced", "minimize_size"}
    assert len(overlay) == 4
    assert [artist.get_linestyle() for artist in overlay] == ["-", "-", "--", "--"]
    assert all(artist.get_color() == COLORS.PURPLE for artist in overlay)
    assert "Box-wall violations: 0 joint-samples" in window.diagnostics_panel.packaging_summary.text()
    assert window.measurements_panel.metrics.item(0, 0).text() == "Fabrication tolerance ±0.5 mm"
    assert "4/4 (100% pass) — Feasible" in window.measurements_panel.metrics.item(0, 1).text()

    window.set_view_mode("animation")
    assert all(not label.get_visible() for label in canvas.bar_labels.values())
    assert canvas._summary.get_visible()
    window.set_view_mode("view")
    assert all(not label.get_visible() for label in canvas.bar_labels.values())  # Multi-goal overlay only.
    window.goal_checkboxes["minimize_size"].setChecked(False)
    assert all(label.get_visible() for label in canvas.bar_labels.values())

"""Task 10 GUI gates: the Robotic Leg Lab and the workspace tabs.

The window is built under ``QT_QPA_PLATFORM=offscreen``, so it never needs a
display. The lab is checked against the headless suite: the four actions
call the four public operations, and the matrix shows the tiers, the ranks,
and the assumptions without an export file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PySide6.QtCore import QThread  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from five_bar import leg_lab  # noqa: E402
from five_bar.app import MainWindow  # noqa: E402
from five_bar.catalog import MotorCatalogEntry  # noqa: E402
from five_bar.extended import ExtendedLinkParams  # noqa: E402
from five_bar.gait import generate_walking_cycle as _real_generate_walking_cycle  # noqa: E402
from five_bar.leg_types import (  # noqa: E402
    ACTUATOR_ASSUMPTIONS,
    ActuatorFinding,
    CandidateDesign,
)
from five_bar.packaging import (  # noqa: E402
    MotorMount,
    PackagingBox,
    local_to_world,
    world_to_local,
)
from five_bar.types import TaskPath  # noqa: E402


@dataclass(frozen=True)
class _FakeComparison:
    """The stand-in for one row of the comparison matrix."""

    design: CandidateDesign
    tier: str
    rank: int | None
    worst_actuator_utilization: float
    minimum_clearance_mm: float
    cells: tuple = ()


@dataclass(frozen=True)
class _FakeMatrix:
    """The stand-in for a whole comparison matrix."""

    candidates: tuple
    scenario_names: tuple
    ranking_key: str
    ranked_design_names: tuple
    tradeoffs: tuple = ()


@dataclass(frozen=True)
class _FakeActuatorReport:
    """The stand-in for an actuator report."""

    verdict: str = "pass"
    findings: tuple = ()
    cycle: object = None


@dataclass(frozen=True)
class _FakeClearanceReport:
    """The stand-in for a clearance report."""

    passed: bool = True
    findings: tuple = ()
    witness_points_mm: tuple | None = None
    cycle: object = None


@pytest.fixture(scope="session")
def qt_app():
    """The one Qt application of the session."""
    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    return application


@pytest.fixture()
def window(qt_app):
    """A fresh application window."""
    instance = MainWindow()
    yield instance
    instance.close()


# --------------------------------------------------------------------------
# The workspace
# --------------------------------------------------------------------------


def test_workspace_wraps_existing_optimizer_offscreen(window) -> None:
    """The optimizer keeps its splitter, and the lab is the second page."""
    tabs = window.workspace_tabs
    assert tabs.count() == 3
    assert [tabs.tabText(index) for index in range(tabs.count())] == [
        "Optimizer",
        "Robotic Leg Lab",
        "Motor Catalog",
    ]
    assert tabs.widget(0) is window.splitter
    assert tabs.widget(1) is window.leg_lab
    assert tabs.widget(2) is window.motor_catalog_tab

    sidebar = window.sidebar_tabs
    assert [sidebar.tabText(index) for index in range(sidebar.count())] == [
        "Box && Paths",
        "Linkage && Toe",
        "Optimize && Export",
    ]

    plots = window.plot_tabs
    assert [plots.tabText(index) for index in range(plots.count())] == [
        "Mechanism",
        "Margins",
        "Violations",
        "Comparison",
        "Animation",
    ]


def test_leg_lab_constructs_offscreen_without_running_comparison(window) -> None:
    """Building the lab starts no comparison and raises nothing."""
    lab = window.leg_lab
    assert lab is not None
    assert lab._thread is None
    assert lab.matrix_report is None
    assert lab.candidates == []
    assert lab.compare_button.isEnabled()


def test_current_optimizer_candidate_imports(window) -> None:
    """The optimizer hands its current design over to the lab."""
    window.a_spin.setValue(95.0)
    window.b_spin.setValue(58.0)
    window.toe_length_spin.setValue(12.0)
    window.toe_angle_spin.setValue(15.0)

    window.leg_lab.import_current_button.click()

    design = window.leg_lab.selected_candidate
    assert design is not None
    assert design.params == window.current_extended_params()
    assert design.eval_config.mode == window.current_config().mode
    assert design.params.toe_length_mm == pytest.approx(12.0)
    assert design.mount == window.current_mount()
    assert design.box is None

    # In packaging mode the box joins the persistent mount.
    window.packaging_check.setChecked(True)
    window.leg_lab.import_current_button.click()
    design = window.leg_lab.selected_candidate
    assert design is not None
    assert design.box == window.current_box()
    assert design.mount == window.current_mount()
    assert (design.box is None) == (design.mount is None)
    assert design.params.d == pytest.approx(window.current_mount().distance)


def test_lab_calls_public_headless_functions(window, monkeypatch) -> None:
    """Every action of the lab goes through the headless operations."""
    lab = window.leg_lab
    calls: list[str] = []
    seen: dict[str, object] = {}

    def gait_spy(gait_config, mount=None):
        calls.append("gait")
        cycle = _real_generate_walking_cycle(gait_config, mount=mount)
        seen["cycle"] = cycle
        return cycle

    def actuator_spy(params, cycle, load_cases, actuator_specs, config=None):
        calls.append("actuator")
        seen["actuator_cycle"] = cycle
        return _FakeActuatorReport(cycle=cycle)

    def clearance_spy(params, cycle, geometry, config=None):
        calls.append("clearance")
        seen["clearance_cycle"] = cycle
        return _FakeClearanceReport(cycle=cycle)

    matrix = _FakeMatrix(
        candidates=(),
        scenario_names=("lab",),
        ranking_key="total_length",
        ranked_design_names=(),
    )

    def compare_spy(designs, scenarios):
        calls.append("compare")
        seen["matrix"] = matrix
        return matrix

    monkeypatch.setattr(leg_lab, "generate_walking_cycle", gait_spy)
    monkeypatch.setattr(leg_lab, "evaluate_actuator_requirements", actuator_spy)
    monkeypatch.setattr(leg_lab, "check_physical_clearance", clearance_spy)
    monkeypatch.setattr(leg_lab, "compare_candidate_designs", compare_spy)

    lab.gait_button.click()
    lab.actuator_button.click()
    lab.clearance_button.click()
    lab.compare_button.click()
    assert lab.wait_for_comparison()

    assert calls.count("gait") == 1
    assert calls.count("actuator") == 1
    assert calls.count("clearance") == 1
    assert calls.count("compare") == 1

    assert seen["actuator_cycle"] is seen["cycle"]
    assert seen["clearance_cycle"] is seen["cycle"]
    assert lab.matrix_report is matrix


def test_not_verified_and_assumptions_are_visible(window) -> None:
    """An unverified design and the assumptions are visible right away."""
    lab = window.leg_lab
    short = CandidateDesign("Short", ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0))
    incomplete = CandidateDesign(
        "Incomplete", ExtendedLinkParams.from_symmetric(100.0, 92.0, 60.0)
    )
    matrix = _FakeMatrix(
        candidates=(
            _FakeComparison(
                design=short,
                tier="pass",
                rank=1,
                worst_actuator_utilization=0.4,
                minimum_clearance_mm=2.5,
            ),
            _FakeComparison(
                design=incomplete,
                tier="not_verified",
                rank=None,
                worst_actuator_utilization=float("nan"),
                minimum_clearance_mm=float("nan"),
            ),
        ),
        scenario_names=("walk", "stair"),
        ranking_key="total_length",
        ranked_design_names=("Short",),
    )

    lab.show_comparison(matrix)

    assert "not_verified" in lab.verdict_label.text()
    table = lab.matrix_table
    assert table.rowCount() == 2
    tier_cell = table.item(1, 3)
    rank_cell = table.item(1, 0)
    assert tier_cell is not None
    assert "not_verified" in tier_cell.text()
    assert rank_cell is not None
    assert rank_cell.text() in ("", "None")

    assumptions = lab.assumptions_label.text()
    for assumption in ACTUATOR_ASSUMPTIONS:
        assert assumption in assumptions
    assert "conservative two-quadrant rule" in assumptions


def test_comparison_uses_existing_worker_pattern(window, monkeypatch) -> None:
    """The comparison runs off the GUI thread and lands in show_comparison."""
    lab = window.leg_lab
    matrix = _FakeMatrix(
        candidates=(),
        scenario_names=("lab",),
        ranking_key="total_length",
        ranked_design_names=(),
    )
    threads: list[object] = []

    def compare_spy(designs, scenarios):
        threads.append(QThread.currentThread())
        return matrix

    monkeypatch.setattr(leg_lab, "compare_candidate_designs", compare_spy)

    lab.compare_button.click()
    assert lab.wait_for_comparison()

    assert threads, "the comparator did not run"
    assert threads[0] is not QApplication.instance().thread()
    assert lab.matrix_report is matrix


def test_mounted_witness_plot_uses_public_transform(window, monkeypatch) -> None:
    """The plotted witnesses follow the public mount transform."""
    lab = window.leg_lab
    mount = MotorMount((30.0, 40.0), (110.0, 90.0))
    spacing = mount.distance
    design = CandidateDesign(
        "Mounted",
        ExtendedLinkParams(d=spacing, a_l=90.0, b_l=60.0, a_r=90.0, b_r=60.0),
        mount=mount,
        box=PackagingBox(250.0, 250.0, 5.0),
    )
    lab.import_candidate(design)

    first = np.array([1.0, 2.0])
    second = np.array([3.0, 4.0])

    def clearance_spy(params, cycle, geometry, config=None):
        return _FakeClearanceReport(
            passed=True,
            witness_points_mm=(first, second),
            cycle=cycle,
        )

    monkeypatch.setattr(leg_lab, "check_physical_clearance", clearance_spy)

    lab.clearance_button.click()

    assert lab.witness_artists, "no witness was drawn"
    drawn = np.asarray(lab.witness_artists[0].get_xydata(), dtype=np.float64)
    expected = local_to_world(np.vstack([first, second]), mount)
    assert drawn.shape == (2, 2)
    assert np.allclose(drawn, expected, atol=1e-9)

    zoom_axes = lab.clearance_figure.axes[1]
    label = zoom_axes.texts[-1]
    assert label.get_position() in (
        (0.04, 0.96),
        (0.96, 0.96),
        (0.04, 0.04),
        (0.96, 0.04),
    )
    corner = label.get_position()
    assert label.get_horizontalalignment() == ("left" if corner[0] < 0.5 else "right")
    assert label.get_verticalalignment() == ("top" if corner[1] > 0.5 else "bottom")
    assert np.allclose(label.xy, np.mean(expected, axis=0))
    assert label.arrow_patch is not None
    callout = label.get_bbox_patch()
    assert callout is not None
    assert callout.get_facecolor() == pytest.approx((1.0, 1.0, 1.0, 0.95))
    assert callout.get_edgecolor()[:3] == pytest.approx((0.8627451, 0.14901961, 0.14901961))


def test_horizontal_mount_preserves_legacy_gait_and_gravity_frames(window) -> None:
    """A horizontal A-B mount takes the original code path without drift."""
    lab = window.leg_lab
    mount = MotorMount((65.0, 200.0), (185.0, 200.0))
    design = CandidateDesign(
        "Horizontal mount",
        ExtendedLinkParams.from_symmetric(mount.distance, 90.0, 60.0),
        mount=mount,
        box=PackagingBox(300.0, 300.0, 5.0),
    )
    lab.import_candidate(design)

    cycle = lab.run_gait()
    expected = _real_generate_walking_cycle(lab.current_gait_config(), mount=mount)
    np.testing.assert_array_equal(cycle.p_mm, expected.p_mm)
    np.testing.assert_array_equal(cycle.v_mm_s, expected.v_mm_s)
    np.testing.assert_array_equal(cycle.a_mm_s2, expected.a_mm_s2)
    np.testing.assert_array_equal(cycle.task_path.points, expected.task_path.points)
    assert lab.current_load_cases()[0].stance_grf_n == pytest.approx(
        (0.0, lab.load_spin.value())
    )
    axes = lab.gait_figure.axes[0]
    assert axes.get_xlabel() == "Chassis x [mm]"
    assert axes.get_ylabel() == "Chassis y [mm]"
    motors = next(
        line for line in axes.lines if line.get_label() == "Motors A, B"
    )
    np.testing.assert_allclose(
        motors.get_xydata(),
        np.vstack((design.params.base_left, design.params.base_right)),
    )


def test_tilted_mount_uses_world_horizontal_gait_and_vertical_world_gravity(
    window, monkeypatch
) -> None:
    """Card 1 matches Card 2 while all solver inputs use the tilted chassis."""
    lab = window.leg_lab
    mount = MotorMount((65.0, 200.0), (185.0, 225.0))
    design = CandidateDesign(
        "Tilted mount",
        ExtendedLinkParams.from_symmetric(mount.distance, 90.0, 60.0),
        mount=mount,
        box=PackagingBox(350.0, 350.0, 5.0),
    )
    lab.import_candidate(design)

    cycle = lab.run_gait()
    source = _real_generate_walking_cycle(lab.current_gait_config(), mount=None)
    midpoint = 0.5 * (mount.a + mount.b)
    expected_world = source.p_mm + midpoint - np.array(
        [source.stride_center_x_mm, 0.0]
    )
    np.testing.assert_allclose(cycle.task_path.points, expected_world, atol=1e-9)
    np.testing.assert_allclose(
        cycle.p_mm, world_to_local(expected_world, mount), atol=1e-9
    )
    stance = np.asarray(cycle.is_stance, dtype=bool)
    assert float(np.ptp(expected_world[stance, 1])) < 1e-6

    angle = -mount.angle_rad
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    np.testing.assert_allclose(cycle.v_mm_s, source.v_mm_s @ rotation.T, atol=1e-9)
    np.testing.assert_allclose(cycle.a_mm_s2, source.a_mm_s2 @ rotation.T, atol=1e-9)

    lab.run_clearance()
    card_one = lab.gait_figure.axes[0]
    card_two = lab.clearance_figure.axes[0]
    assert card_one.get_xlabel() == "World x [mm]"
    assert card_one.get_ylabel() == "World y [mm]"
    motors_one = next(
        line for line in card_one.lines if line.get_label() == "Motors A, B"
    )
    motors_two = next(
        line for line in card_two.lines if line.get_label() == "Motors A, B"
    )
    np.testing.assert_allclose(motors_one.get_xydata(), np.vstack((mount.a, mount.b)))
    np.testing.assert_allclose(motors_one.get_xydata(), motors_two.get_xydata())
    for line in card_one.lines:
        if line.get_label() == "Stance":
            points = np.asarray(line.get_xydata(), dtype=np.float64)
            assert abs(float(points[0, 1] - points[1, 1])) < 1e-6

    seen = {}

    def actuator_spy(params, reported_cycle, load_cases, actuator_specs, config=None):
        seen["cycle"] = reported_cycle
        seen["load_cases"] = load_cases
        return _FakeActuatorReport(cycle=reported_cycle)

    monkeypatch.setattr(leg_lab, "evaluate_actuator_requirements", actuator_spy)
    lab.run_actuator()
    expected_force = rotation @ np.array([0.0, float(lab.load_spin.value())])
    assert seen["cycle"] is cycle
    assert seen["load_cases"][0].stance_grf_n == pytest.approx(expected_force)


def test_unmounted_witness_plot_stays_in_the_chassis_frame(window, monkeypatch) -> None:
    """Without a mount the witnesses stay where the report put them."""
    lab = window.leg_lab
    design = CandidateDesign(
        "Plain", ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
    )
    lab.import_candidate(design)

    first = np.array([5.0, 6.0])
    second = np.array([7.0, 8.0])

    def clearance_spy(params, cycle, geometry, config=None):
        return _FakeClearanceReport(
            passed=True,
            witness_points_mm=(first, second),
            cycle=cycle,
        )

    monkeypatch.setattr(leg_lab, "check_physical_clearance", clearance_spy)

    lab.clearance_button.click()

    drawn = np.asarray(lab.witness_artists[0].get_xydata(), dtype=np.float64)
    assert np.allclose(drawn, np.vstack([first, second]), atol=1e-9)


def test_lab_assumptions_and_findings_are_visible(window) -> None:
    """The assumptions and the findings of a report are visible labels."""
    lab = window.leg_lab
    report = _FakeActuatorReport(
        verdict="not_verified",
        findings=(
            ActuatorFinding(
                code="incomplete_spec",
                verdict="not_verified",
                load_case="lab_load",
                joint="Both",
                message=(
                    "Both joints · spec incomplete · not verified (missing "
                    "no_load_speed_rad_s, continuous_torque_nm)"
                ),
            ),
        ),
    )
    lab._show_findings(lab._actuator_findings(report))
    assert "not verified" in lab.findings_label.text()

    for assumption in ACTUATOR_ASSUMPTIONS:
        assert assumption in lab.assumptions_label.text()


def test_entering_lab_auto_syncs_one_optimizer_candidate(window) -> None:
    """Opening the Lab upserts the current design without a worker."""
    window.a_spin.setValue(97.0)
    window.workspace_tabs.setCurrentIndex(1)

    lab = window.leg_lab
    assert lab._thread is None
    assert [design.name for design in lab.candidates] == [
        "Optimizer (Auto-Synced)"
    ]
    assert lab.selected_candidate.params.a_l == pytest.approx(97.0)
    assert "Auto-synced" in lab.design_table.item(0, 0).text()


def test_clear_all_and_reset_keep_lab_reusable(window) -> None:
    """Clear All exposes the empty state and Reset restores both sources."""
    lab = window.leg_lab
    lab.clear_all_button.click()
    assert lab.candidates == []
    assert lab.selected_candidate is None
    assert lab.empty_label.isVisibleTo(lab)
    assert lab._thread is None

    lab.reset_button.click()
    assert [design.name for design in lab.candidates] == [
        "Baseline",
        "Optimizer (Auto-Synced)",
    ]
    assert lab.selected_candidate.name == "Optimizer (Auto-Synced)"


def test_add_and_edit_modal_dialogs(window, monkeypatch) -> None:
    """The Add and Edit actions use the same clean dimension dialog."""
    lab = window.leg_lab

    def accept_add(dialog) -> int:
        dialog.name_edit.setText("Presentation Leg")
        dialog.a_l_spin.setValue(101.0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(leg_lab.DesignDialog, "exec", accept_add)
    lab.add_candidate_button.click()
    assert lab.selected_candidate.name == "Presentation Leg"
    assert lab.selected_candidate.params.a_l == pytest.approx(101.0)
    assert lab.selected_candidate.source == "custom"

    def accept_edit(dialog) -> int:
        dialog.b_r_spin.setValue(63.0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(leg_lab.DesignDialog, "exec", accept_edit)
    lab.edit_design_button.click()
    assert lab.selected_candidate.params.b_r == pytest.approx(63.0)
    assert len(lab.candidates) == 1


def test_send_gait_loads_optimizer_path_a_in_both_frames(window) -> None:
    """The gait bridge switches tabs and applies the box transform once."""
    lab = window.leg_lab
    sent = lab.send_gait_to_optimizer()
    assert window.workspace_tabs.currentIndex() == 0
    assert window._target_path == "A"
    assert window.current_path().closed
    expected = local_to_world(sent.points, window.current_mount())
    assert np.allclose(window.current_path().points, expected)

    window.packaging_check.setChecked(True)
    sent = lab.send_gait_to_optimizer()
    expected = local_to_world(sent.points, window.current_mount())
    assert np.allclose(window.current_path().points, expected)


def test_optimizer_custom_path_is_periodic_constant_payload(window) -> None:
    """Custom Path A becomes a uniform-time, all-stance WalkingCycle."""
    angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    points = np.column_stack((50.0 + 25.0 * np.cos(angles), -110.0 + 15.0 * np.sin(angles)))
    window._path = TaskPath(points=points, name="Custom loop", closed=True)
    window._raw_path_points = []
    lab = window.leg_lab
    lab.path_source_combo.setCurrentIndex(1)

    cycle = lab.run_gait()
    assert cycle.n_samples == int(lab.samples_spin.value())
    assert np.all(cycle.is_stance)
    assert np.all(np.isfinite(cycle.v_mm_s))
    assert np.all(np.isfinite(cycle.a_mm_s2))
    assert "constant vertical payload" in lab.path_note_label.text()
    assert lab.phase_label.text() == "CUSTOM"


def test_large_canvases_toolbars_and_animation_controls(window, monkeypatch) -> None:
    """Every chart has a save toolbar and playback uses deferred drawing."""
    lab = window.leg_lab
    assert lab.animation_timer.interval() == 50
    for canvas in (lab.gait_canvas, lab.clearance_canvas, lab.torque_canvas):
        assert canvas.minimumHeight() >= 360
    assert lab.gait_toolbar is not None
    assert lab.clearance_toolbar is not None
    assert lab.torque_toolbar is not None

    lab.run_gait()

    def reject_synchronous_draw(*_args, **_kwargs):
        raise AssertionError("animation used canvas.draw() instead of draw_idle()")

    for canvas in (lab.gait_canvas, lab.clearance_canvas, lab.torque_canvas):
        monkeypatch.setattr(canvas, "draw", reject_synchronous_draw)

    lab.animation_slider.setValue(5)
    assert int(lab._animation_index) == 5
    assert not lab.animation_timer.isActive()
    lab.animation_button.click()
    assert lab.animation_timer.isActive()
    before = lab._animation_index
    lab.advance_animation(0.25)
    assert lab._animation_index != before
    lab.animation_button.click()
    assert not lab.animation_timer.isActive()


def test_gait_axes_keep_one_precomputed_global_bounding_box(window) -> None:
    """Playing and scrubbing never refit the gait axes to the current pose."""
    lab = window.leg_lab
    lab.run_gait()
    axes = lab.gait_figure.axes[0]
    limits = (axes.get_xlim(), axes.get_ylim())
    static_artists = tuple(axes.lines)
    pose_artists = dict(lab._gait_pose_artists)

    lab.animation_slider.setValue(7)
    assert lab.gait_figure.axes[0] is axes
    assert tuple(axes.lines[: len(static_artists)]) == static_artists
    assert all(lab._gait_pose_artists[name] is artist for name, artist in pose_artists.items())
    assert axes.get_xlim() == pytest.approx(limits[0])
    assert axes.get_ylim() == pytest.approx(limits[1])
    lab.advance_animation(0.5)
    assert lab.gait_figure.axes[0] is axes
    assert all(lab._gait_pose_artists[name] is artist for name, artist in pose_artists.items())
    assert axes.get_xlim() == pytest.approx(limits[0])
    assert axes.get_ylim() == pytest.approx(limits[1])
    assert lab._gait_axis_limits == pytest.approx(limits[0] + limits[1])


def test_torque_markers_follow_slider_without_being_recreated(window) -> None:
    """The two operating-point artists move to the exact selected sample."""
    lab = window.leg_lab
    lab.run_gait()
    lab.run_actuator()
    left = lab.torque_left_marker
    right = lab.torque_right_marker
    figure = lab.torque_figure

    lab.animation_slider.setValue(9)
    report = lab._actuator_report
    case = report.case_reports[0]
    speed = np.abs(report.kinematics.q_dot_rad_s)
    torque = np.abs(case.torque_nm)
    assert np.asarray(left.get_xydata()) == pytest.approx(
        np.array([[speed[9, 0], torque[9, 0]]])
    )
    assert np.asarray(right.get_xydata()) == pytest.approx(
        np.array([[speed[9, 1], torque[9, 1]]])
    )

    lab.animation_slider.setValue(13)
    assert lab.torque_left_marker is left
    assert lab.torque_right_marker is right
    assert lab.torque_figure is figure
    assert np.asarray(left.get_xydata()) == pytest.approx(
        np.array([[speed[13, 0], torque[13, 0]]])
    )


def test_clearance_sync_moves_only_the_full_hardware_pose(window, monkeypatch) -> None:
    """Live playback reuses artists and locks the left axes and close-up."""
    lab = window.leg_lab
    lab.refresh_active_design()
    assert not lab.clearance_sync_check.isChecked()
    assert "Worst-Case" in lab.clearance_figure.axes[0].get_title()

    def patch_points(axes):
        return np.concatenate(
            [patch.get_xy() for patch in axes.patches if hasattr(patch, "get_xy")],
            axis=0,
        )

    frozen_left = patch_points(lab.clearance_figure.axes[0])
    lab.animation_slider.setValue(3)
    assert patch_points(lab.clearance_figure.axes[0]) == pytest.approx(frozen_left)

    lab.clearance_sync_check.setChecked(True)
    left_axes = lab.clearance_figure.axes[0]
    right_axes = lab.clearance_figure.axes[1]
    live_left = patch_points(left_axes)
    frozen_right = patch_points(right_axes)
    left_limits = (left_axes.get_xlim(), left_axes.get_ylim())
    left_patches = tuple(left_axes.patches)
    left_pose_artists = dict(lab._clearance_left_pose_artists)
    assert "Live Pose" in left_axes.get_title()
    assert not np.allclose(live_left, frozen_left)
    assert lab._clearance_axis_limits == pytest.approx(left_limits[0] + left_limits[1])

    def reject_synchronous_draw(*_args, **_kwargs):
        raise AssertionError("synchronized playback used canvas.draw()")

    monkeypatch.setattr(lab.clearance_canvas, "draw", reject_synchronous_draw)
    lab.animation_slider.setValue(8)
    assert lab.clearance_figure.axes[0] is left_axes
    assert lab.clearance_figure.axes[1] is right_axes
    assert tuple(left_axes.patches) == left_patches
    assert all(
        lab._clearance_left_pose_artists[name] is artist
        for name, artist in left_pose_artists.items()
    )
    assert left_axes.get_xlim() == pytest.approx(left_limits[0])
    assert left_axes.get_ylim() == pytest.approx(left_limits[1])
    assert not np.allclose(patch_points(left_axes), live_left)
    assert patch_points(right_axes) == pytest.approx(frozen_right)
    assert "Worst-Case" in right_axes.get_title()

    lab.advance_animation(0.05)
    assert left_axes.get_xlim() == pytest.approx(left_limits[0])
    assert left_axes.get_ylim() == pytest.approx(left_limits[1])
    assert patch_points(right_axes) == pytest.approx(frozen_right)


def test_catalog_motor_radius_updates_clearance_circles_and_comparison(window) -> None:
    """Large, small, and blank housings share one radius through every layer."""
    lab = window.leg_lab

    def motor_pair_gap() -> float:
        report = lab._clearance_report
        summary = next(
            item for item in report.pair_summaries if item.pair == ("motor_A", "motor_B")
        )
        return float(summary.min_clearance_mm)

    def drawn_motor_radii() -> list[dict[str, float]]:
        radii = []
        for axes in lab.clearance_figure.axes:
            by_name = {
                patch.get_label(): float(patch.radius)
                for patch in axes.patches
                if isinstance(patch, Circle)
                and patch.get_label() in ("Motor A", "Motor B")
            }
            radii.append(by_name)
        return radii

    large = MotorCatalogEntry(motor_id="large", width_mm=78.5, height_mm=78.5)
    lab.apply_catalog_motor(large)
    assert lab.motor_radius_spin.value() == pytest.approx(39.25)
    assert lab.motor_radius_source_label.text() == "catalog Ø78.5 mm"
    assert motor_pair_gap() == pytest.approx(100.0 - 2.0 * 39.25)
    assert drawn_motor_radii() == [{"Motor A": 39.25, "Motor B": 39.25}] * 2
    assert lab.current_scenario().geometry.motor_cans.motor_a.radius_mm == pytest.approx(39.25)
    large_limits = lab._clearance_axis_limits
    assert large_limits[0] <= -39.25
    assert large_limits[1] >= 100.0 + 39.25

    small = MotorCatalogEntry(motor_id="small", width_mm=25.0, height_mm=25.0)
    lab.apply_catalog_motor(small)
    assert lab.motor_radius_spin.value() == pytest.approx(12.5)
    assert motor_pair_gap() == pytest.approx(75.0)
    assert drawn_motor_radii() == [{"Motor A": 12.5, "Motor B": 12.5}] * 2
    assert lab.current_scenario().geometry.motor_cans.motor_b.radius_mm == pytest.approx(12.5)
    assert lab._clearance_axis_limits != large_limits

    blank = MotorCatalogEntry(motor_id="blank", width_mm=None, height_mm=None)
    lab.apply_catalog_motor(blank)
    assert lab.motor_radius_spin.value() == pytest.approx(20.0)
    assert lab.motor_radius_source_label.text() == "default 20.0 mm (size not in catalog)"
    assert motor_pair_gap() == pytest.approx(60.0)
    assert drawn_motor_radii() == [{"Motor A": 20.0, "Motor B": 20.0}] * 2


def test_custom_and_reset_motor_radius_refresh_lab(window) -> None:
    lab = window.leg_lab
    lab.motor_radius_spin.setValue(31.0)
    assert lab.motor_radius_source_label.text() == "custom"
    assert lab._clearance_report is not None
    assert lab.current_geometry().motor_cans.motor_a.radius_mm == pytest.approx(31.0)

    lab.reset_button.click()
    assert lab.motor_radius_spin.value() == pytest.approx(20.0)
    assert lab.motor_radius_source_label.text() == "default 20.0 mm"
    assert lab.current_geometry().motor_cans.motor_b.radius_mm == pytest.approx(20.0)


def test_extended_optimization_writes_slid_motor_b_to_spinboxes(
    window, monkeypatch
) -> None:
    """The GUI exposes the winning mount instead of hiding it in the result."""
    window.packaging_check.setChecked(True)
    winning_mount = window.current_mount().slid(100.0)
    params = ExtendedLinkParams.from_symmetric(100.0, 90.0, 60.0)
    result = SimpleNamespace(
        params=params,
        mount=winning_mount,
        tolerance=None,
        report=SimpleNamespace(report_a=SimpleNamespace()),
    )
    for name in (
        "_show_extended_report",
        "_update_dimension_card",
        "_refresh_plots",
        "_set_optimize_status",
        "_import_current_candidate",
    ):
        monkeypatch.setattr(window, name, lambda *_args, **_kwargs: None)

    window._on_extended_optimize_finished(result)

    assert window.motor_b_x_spin.value() == pytest.approx(winning_mount.motor_b[0])
    assert window.motor_b_y_spin.value() == pytest.approx(winning_mount.motor_b[1])
    assert window.current_mount() == winning_mount


def test_optimizer_loads_open_stair_preset_and_preserves_absolute_terrain(window) -> None:
    """Tab 0 loads exact open samples and H never rewrites an IBC stair."""
    index = window.gait_preset_combo.findData("stair_ascent_ibc_step")
    window.gait_preset_combo.setCurrentIndex(index)
    window.gait_h_spin.setValue(250.0)
    assert window.gait_riser_spin.value() == pytest.approx(178.0)
    assert window.gait_tread_spin.value() == pytest.approx(279.0)
    window.gait_h_spin.setValue(350.0)
    assert window.gait_riser_spin.value() == pytest.approx(178.0)
    assert window.gait_tread_spin.value() == pytest.approx(279.0)

    path = window.load_gait_preset("A")
    assert path.closed is False
    assert window.current_path().closed is False
    assert path.n_points == 100
    trajectory = window._preset_trajectories["A"]
    np.testing.assert_allclose(
        path.points, local_to_world(trajectory.p_mm, window.current_mount())
    )
    window.analyze()
    assert any(
        "Stair terrain" in line.get_label()
        for line in window._page_figures[window.mechanism_page].axes[0].lines
    )
    assert window.animation_view.stair_context_line.get_xydata().size > 0

    window.gait_preset_combo.setCurrentIndex(
        window.gait_preset_combo.findData("flat_walk_cheetah_bezier")
    )
    path_b = window.load_gait_preset("B")
    assert path_b.closed is True
    assert window.secondary_path_check.isChecked()
    assert window._path_closed == {"A": False, "B": True}
    window.target_path_combo.setCurrentIndex(window.target_path_combo.findData("A"))
    assert window.current_path().closed is False


def test_leg_lab_preset_feeds_all_three_cards_without_resampling(window) -> None:
    """Tab 1 uses exact stair samples and keeps timing and load independent."""
    lab = window.leg_lab
    lab.path_source_combo.setCurrentIndex(lab.path_source_combo.findData("preset"))
    lab.preset_combo.setCurrentIndex(lab.preset_combo.findData("stair_ascent_ibc_step"))
    lab.preset_h_spin.setValue(250.0)
    period = lab.preset_period_spin.value()
    load = lab.load_spin.value()
    riser = lab.preset_riser_spin.value()
    tread = lab.preset_tread_spin.value()
    lab.preset_h_spin.setValue(350.0)
    assert lab.preset_period_spin.value() == pytest.approx(period)
    assert lab.load_spin.value() == pytest.approx(load)
    assert lab.preset_riser_spin.value() == pytest.approx(riser)
    assert lab.preset_tread_spin.value() == pytest.approx(tread)

    lab.refresh_active_design()
    cycle = lab._cycle
    trajectory = lab._preset_trajectory
    assert cycle is not None and trajectory is not None
    assert cycle.task_path.closed is False
    assert not np.any(cycle.is_stance)
    np.testing.assert_array_equal(cycle.t_s, trajectory.t_s)
    np.testing.assert_array_equal(cycle.p_mm, trajectory.p_mm)
    np.testing.assert_array_equal(cycle.v_mm_s, trajectory.v_mm_s)
    np.testing.assert_array_equal(cycle.a_mm_s2, trajectory.a_mm_s2)
    assert lab._actuator_report.cycle is cycle
    assert lab._clearance_report.cycle is cycle
    assert lab.gait_figure.axes
    assert lab.clearance_figure.axes
    assert lab.torque_figure.axes
    assert "Point clearance only" in lab.preset_metadata_label.text()
    assert "not full-leg terrain collision" in lab.preset_metadata_label.text()
    assert any(
        "Stair terrain" in line.get_label()
        for line in lab.gait_figure.axes[0].lines
    )


def test_preset_switch_loads_nominal_h_and_safe_h_fixes_hip_warning(window) -> None:
    """Preset switches restore nominal H, and the guard repairs a low H."""
    lab = window.leg_lab
    lab.path_source_combo.setCurrentIndex(lab.path_source_combo.findData("preset"))
    lab.preset_combo.setCurrentIndex(
        lab.preset_combo.findData("stair_ascent_ibc_step")
    )
    assert lab.preset_keep_h_check.isChecked() is False
    assert lab.preset_h_spin.value() == pytest.approx(350.0)

    nominal = lab.current_preset_trajectory()
    assert float(np.max(nominal.p_mm[:, 1])) < 0.0
    midpoint = 0.5 * (
        float(np.min(nominal.p_mm[:, 0])) + float(np.max(nominal.p_mm[:, 0]))
    )
    assert midpoint == pytest.approx(lab.current_design().params.d / 2.0)
    assert lab.preset_hip_warning_label.isVisibleTo(lab.preset_controls) is False

    lab.preset_h_spin.setValue(120.0)
    warning = lab.preset_hip_warning_label
    assert warning.isVisibleTo(lab.preset_controls) is True
    max_y = float(np.max(lab.current_preset_trajectory().p_mm[:, 1]))
    assert (
        f"Warning: Path rises above hip motors (max y = {max_y:+.1f} mm)."
        in warning.text()
    )
    assert lab.preset_safe_h_button.isVisibleTo(lab.preset_controls) is True
    riser = lab.preset_riser_spin.value()
    tread = lab.preset_tread_spin.value()

    lab.preset_safe_h_button.click()
    assert lab.preset_h_spin.value() == pytest.approx(268.0)
    assert lab.preset_riser_spin.value() == pytest.approx(riser)
    assert lab.preset_tread_spin.value() == pytest.approx(tread)
    safe = lab.current_preset_trajectory()
    assert float(np.max(safe.p_mm[:, 1])) <= -60.0
    assert warning.isVisibleTo(lab.preset_controls) is False

    lab.preset_keep_h_check.setChecked(True)
    lab.preset_combo.setCurrentIndex(
        lab.preset_combo.findData("stair_ascent_normalized")
    )
    assert lab.preset_h_spin.value() == pytest.approx(268.0)
    lab.preset_keep_h_check.setChecked(False)
    lab.preset_combo.setCurrentIndex(
        lab.preset_combo.findData("flat_walk_cheetah_bezier")
    )
    lab.preset_combo.setCurrentIndex(
        lab.preset_combo.findData("stair_ascent_normalized")
    )
    assert lab.preset_h_spin.value() == pytest.approx(120.0)


def test_clearance_card_has_2_5d_explainer(window) -> None:
    """Card 2 states the Z-layer rule and worst-frame close-up scope."""
    assert window.leg_lab.clearance_explainer_label.text() == (
        "2.5D Z-layered check: stacked links on different Z-planes can cross "
        "safely; close-up shows the worst frame across the full cycle."
    )

"""Task 10 GUI gates: the Robotic Leg Lab and the workspace tabs.

The window is built under ``QT_QPA_PLATFORM=offscreen``, so it never needs a
display. The lab is checked against the headless suite: the four actions
call the four public operations, and the matrix shows the tiers, the ranks,
and the assumptions without an export file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QThread  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from five_bar import leg_lab  # noqa: E402
from five_bar.app import MainWindow  # noqa: E402
from five_bar.extended import ExtendedLinkParams  # noqa: E402
from five_bar.gait import generate_walking_cycle as _real_generate_walking_cycle  # noqa: E402
from five_bar.leg_types import (  # noqa: E402
    ACTUATOR_ASSUMPTIONS,
    ActuatorFinding,
    CandidateDesign,
)
from five_bar.packaging import MotorMount, PackagingBox, local_to_world  # noqa: E402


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
    assert tabs.count() == 2
    assert [tabs.tabText(index) for index in range(tabs.count())] == [
        "Optimizer",
        "Robotic Leg Lab",
    ]
    assert tabs.widget(0) is window.splitter
    assert tabs.widget(1) is window.leg_lab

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
    assert design.mount is None
    assert design.box is None

    # In packaging mode the box and the mount travel together.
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
    tier_cell = table.item(1, 1)
    rank_cell = table.item(1, 2)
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

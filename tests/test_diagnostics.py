"""Task 04 diagnostic gates for the five-bar application.

One test per gate listed in tasks/task_04_ui_app.md. The figures are built
on an Agg canvas, so nothing here opens a window.
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402  (the backend is fixed above)
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from five_bar.diagnostics import (  # noqa: E402
    plot_comparison,
    plot_margins,
    plot_mechanism,
    plot_penalties,
)
from five_bar.evaluator import evaluate_design  # noqa: E402
from five_bar.types import (  # noqa: E402
    EvalConfig,
    MechanismParams,
    PathEvalReport,
    TaskPath,
)

# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

#: The closed 12 mm square stepping path of the task file.
SQUARE = TaskPath(
    points=np.array(
        [
            [54.0, -124.0],
            [66.0, -124.0],
            [66.0, -112.0],
            [54.0, -112.0],
        ]
    ),
    name="square",
    closed=True,
)

REFERENCE = MechanismParams(d=120.0, a=90.0, b=60.0)
OPTIMIZED = MechanismParams(d=102.97, a=103.54, b=36.97)
CONFIG = EvalConfig()


@pytest.fixture(scope="module")
def report() -> PathEvalReport:
    """The evaluation of the reference design on the square path."""
    return evaluate_design(REFERENCE, SQUARE, CONFIG)


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------


def test_plot_mechanism_returns_a_figure(report) -> None:
    figure = plot_mechanism(REFERENCE, report.q[0], report.p[0], SQUARE)

    assert isinstance(figure, Figure)
    assert len(figure.axes) >= 1


def test_plot_mechanism_accepts_a_branch_sign(report) -> None:
    from five_bar.kinematics import forward_kinematics

    figure = plot_mechanism(REFERENCE, report.q[0], int(report.sigma_fk[0]))

    assert isinstance(figure, Figure)
    assert len(figure.axes) >= 1

    # The branch sign selects the root that was tracked, so the figure built
    # from the sign shows the same foot as the figure built from the position.
    root = forward_kinematics(
        report.q[0], REFERENCE, branch=int(report.sigma_fk[0])
    )
    assert root.p is not None
    assert np.allclose(root.p, report.p[0], rtol=0.0, atol=1e-9)


def test_plot_margins_draws_the_threshold(report) -> None:
    config = EvalConfig(mu1_min=0.25, mu2_min=0.4)

    figure = plot_margins(report, config)

    assert len(figure.axes) == 2
    for axes, threshold in zip(figure.axes, (config.mu1_min, config.mu2_min)):
        lines = axes.get_lines()
        assert len(lines) >= 2
        thresholds = [
            line
            for line in lines
            if np.allclose(np.asarray(line.get_ydata(), dtype=np.float64), threshold)
        ]
        assert len(thresholds) == 1
    # The threshold comes from the configuration, not from the observed minima.
    assert report.obs_mu1_min != config.mu1_min
    assert report.obs_mu2_min != config.mu2_min


def test_plot_comparison_accepts_two_reports(report) -> None:
    other = evaluate_design(OPTIMIZED, SQUARE, CONFIG)

    figure = plot_comparison(REFERENCE, report, OPTIMIZED, other)

    assert isinstance(figure, Figure)
    assert len(figure.axes) >= 1


def test_plot_penalties_renders_violation_terms(report) -> None:
    violations = {key: 0.0 for key in report.violations}
    violations["reach"] = 12.5
    violations["margin"] = 0.25
    violations["continuity"] = 0.75
    three_terms = replace(report, violations=violations)

    figure = plot_penalties(three_terms)

    assert isinstance(figure, Figure)
    assert len(figure.axes) >= 1
    assert sum(1 for value in three_terms.violations.values() if value > 0.0) == 3


def _knees(params: MechanismParams, rep: PathEvalReport) -> tuple:
    """The two knee positions of a design at the first valid sample."""
    from five_bar.kinematics import forward_kinematics

    valid = np.flatnonzero(np.asarray(rep.valid, dtype=bool))
    index = int(valid[0]) if valid.size else 0
    root = forward_kinematics(
        rep.q[index], params, branch=int(rep.sigma_fk[index])
    )
    assert root.E is not None and root.F is not None
    return np.asarray(root.E), np.asarray(root.F)


def _segments(line) -> list:
    """The drawn segments of a line, as pairs of points."""
    points = np.asarray(line.get_xydata(), dtype=np.float64).reshape(-1, 2)
    return list(zip(points[:-1], points[1:]))


def test_plot_mechanism_draws_no_phantom_knee_to_knee_bar(report) -> None:
    # The mechanism has five bars, and the knees are not joined to each other.
    knee_e, knee_f = _knees(REFERENCE, report)

    figure = plot_mechanism(REFERENCE, report.q[0], report.p[0], SQUARE)

    for line in figure.axes[0].get_lines():
        for start, end in _segments(line):
            joins = (np.allclose(start, knee_e) and np.allclose(end, knee_f)) or (
                np.allclose(start, knee_f) and np.allclose(end, knee_e)
            )
            assert not joins, "the knee to knee line is not a bar of the mechanism"


def test_plot_comparison_draws_no_phantom_knee_to_knee_bar(report) -> None:
    other = evaluate_design(OPTIMIZED, SQUARE, CONFIG)
    knees = [_knees(REFERENCE, report), _knees(OPTIMIZED, other)]

    figure = plot_comparison(REFERENCE, report, OPTIMIZED, other)

    for line in figure.axes[0].get_lines():
        for start, end in _segments(line):
            for knee_e, knee_f in knees:
                joins = (np.allclose(start, knee_e) and np.allclose(end, knee_f)) or (
                    np.allclose(start, knee_f) and np.allclose(end, knee_e)
                )
                assert not joins, (
                    "the knee to knee line is not a bar of the mechanism"
                )


def test_diagnostics_do_not_call_show(monkeypatch, report) -> None:
    calls: list[int] = []

    def recorder(*args, **kwargs):
        calls.append(1)
        raise AssertionError("the diagnostics must never open a window")

    monkeypatch.setattr(plt, "show", recorder)

    plot_mechanism(REFERENCE, report.q[0], report.p[0], SQUARE)
    plot_mechanism(REFERENCE, report.q[0], int(report.sigma_fk[0]))
    plot_margins(report, CONFIG)
    plot_comparison(REFERENCE, report, OPTIMIZED, report)
    plot_penalties(report)

    assert calls == []


# --------------------------------------------------------------------------
# The legend of the extended mechanism
# --------------------------------------------------------------------------


def test_plot_extended_mechanism_legend_lists_every_bar_and_both_paths() -> None:
    # The legend carries one entry per bar, with the live length of that
    # bar, and it names both gaits.
    import numpy as np

    from five_bar.diagnostics import plot_extended_mechanism
    from five_bar.extended import ExtendedLinkParams
    from five_bar.types import TaskPath

    params = ExtendedLinkParams(
        d=120.0,
        a_l=95.0,
        b_l=70.0,
        a_r=80.0,
        b_r=85.0,
        toe_length_mm=30.0,
        toe_angle_deg=20.0,
    )
    walk = TaskPath(
        points=np.array([[45.0, -115.0], [75.0, -115.0]]), name="Path A"
    )
    stair = TaskPath(
        points=np.array([[45.0, -115.0], [45.0, -100.0], [60.0, -100.0]]),
        name="Path B",
    )

    figure = plot_extended_mechanism(
        params, np.array([-1.9, -2.2]), np.array([45.0, -115.0]), walk, stair
    )
    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]

    for expected in (
        "Target path A",
        "Target path B",
        "Ground chassis (d = 120.0 mm)",
        "Left proximal (a_L = 95.0 mm)",
        "Left distal (b_L = 70.0 mm)",
        "Right proximal (a_R = 80.0 mm)",
        "Right distal (b_R = 85.0 mm)",
        "Motors A, B",
        "Foot / Toe",
    ):
        assert expected in labels, labels

    # The toe entry ends in the degree sign, so it is matched by its start.
    assert any(
        "Rigid toe (L_ext = 30.0 mm @ 20" in label for label in labels
    ), labels

    # The legend is pinned outside the axes, so it never covers the bars.
    anchor = figure.axes[0].get_legend().get_bbox_to_anchor()
    relative = anchor.transformed(figure.axes[0].transAxes.inverted())
    assert relative.x0 == pytest.approx(1.02)
    assert relative.y0 == pytest.approx(1.0)

"""Matplotlib diagnostic figures.

Every figure is built on a bare :class:`matplotlib.figure.Figure` and bound
to an Agg canvas, so nothing here touches the global pyplot registry and no
figure can pop up a window. ``matplotlib.pyplot.show`` is never called: the
functions return the figure and let the caller decide what to do with it.

The module has no Qt imports, so the figures can be produced on a machine
with no display.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .io import sample_progress
from .kinematics import forward_kinematics
from .packaging import MotorMount, PackagingBox, local_to_world
from .types import EvalConfig, MechanismParams, PathEvalReport, TaskPath

__all__ = [
    "CHASSIS_COLOR",
    "FOOT_COLOR",
    "LEFT_COLOR",
    "RIGHT_COLOR",
    "draw_packaging_overlay",
    "plot_mechanism",
    "plot_margins",
    "plot_comparison",
    "plot_penalties",
    "plot_packaging_box",
]

#: The colour of the ground chassis bar, the bar that carries the two motors.
CHASSIS_COLOR = "0.25"

#: The colour of the chain that hangs from the pivot A.
LEFT_COLOR = "tab:blue"

#: The colour of the chain that hangs from the pivot B.
RIGHT_COLOR = "tab:orange"

#: The colour of the foot marker.
FOOT_COLOR = "k"


def _select_offscreen_backend() -> None:
    """Force the Agg backend when the session has no display.

    The figures below never use pyplot, so this only guards against a later
    import of pyplot picking an interactive backend that cannot open a window.
    """
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        import matplotlib

        matplotlib.use("Agg", force=True)
        return
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        import matplotlib

        matplotlib.use("Agg", force=True)


_select_offscreen_backend()


def _new_figure(*args: object, **kwargs: object) -> Figure:
    """Create a figure bound to the offscreen Agg canvas.

    Parameters
    ----------
    *args, **kwargs
        Passed on to :class:`matplotlib.figure.Figure`.

    Returns
    -------
    Figure
        The new figure, already carrying an Agg canvas.
    """
    figure = Figure(*args, **kwargs)  # type: ignore[arg-type]
    FigureCanvasAgg(figure)
    return figure


def _resolve_foot(
    params: MechanismParams,
    q: np.ndarray,
    foot_or_branch: object,
) -> np.ndarray:
    """Resolve the foot position of a configuration.

    Forward kinematics has two roots for a given pair of joint angles, so the
    caller passes either the foot position it tracked or the branch sign it
    tracked.

    Parameters
    ----------
    params : MechanismParams
        Link dimensions.
    q : (2,) float64
        The actuated angles in radians.
    foot_or_branch : object
        Either a (2,) foot position in mm or a branch sign of -1 or +1.

    Returns
    -------
    (2,) float64
        The foot position in mm.

    Raises
    ------
    ValueError
        When the argument is neither a foot position nor a valid branch sign,
        or when the requested branch does not exist.
    """
    if isinstance(foot_or_branch, (bool, np.bool_)):
        raise ValueError("the branch sign must be -1 or +1, not a boolean")
    if isinstance(foot_or_branch, (int, np.integer)):
        branch = int(foot_or_branch)
        if branch not in (-1, 1):
            raise ValueError(f"the branch sign must be -1 or +1, got {branch!r}")
        result = forward_kinematics(q, params, branch=branch)
        if result.p is None:
            raise ValueError(
                f"the configuration has no forward-kinematics root on branch {branch}"
            )
        return np.asarray(result.p, dtype=np.float64).reshape(2)

    foot = np.asarray(foot_or_branch, dtype=np.float64).reshape(-1)
    if foot.shape != (2,):
        raise ValueError(
            f"the foot must be given as a (2,) position or a branch sign, got "
            f"shape {foot.shape}"
        )
    return foot


def _legend_label(text: str | None) -> str:
    """The legend label of an artist, or the marker that keeps it out.

    Parameters
    ----------
    text : str or None
        The wanted legend entry. None means the artist carries no entry.

    Returns
    -------
    str
        The label to hand to Matplotlib.
    """
    return "_nolegend_" if text is None else text


def _draw_link(
    axes: object,
    params: MechanismParams,
    q: np.ndarray,
    foot: np.ndarray,
    left_color: str,
    right_color: str,
    chassis_color: str = CHASSIS_COLOR,
    label: str | None = None,
    show_joint_labels: bool = True,
) -> None:
    """Draw one linkage configuration as its five bars.

    The mechanism has five bars: the ground chassis from the pivot A to the
    pivot B, the two proximal links A to E and B to F, and the two distal
    links E to P and F to P. Each one is drawn as its own segment. The two
    knees are never joined to each other, because the mechanism has no such
    bar and the line would read as a sixth one.

    Parameters
    ----------
    axes : Axes
        The axes to draw on.
    params : MechanismParams
        Link dimensions.
    q : (2,) float64
        The actuated angles in radians.
    foot : (2,) float64
        The tracked foot position in mm.
    left_color : str
        The colour of the chain that hangs from the pivot A.
    right_color : str
        The colour of the chain that hangs from the pivot B.
    chassis_color : str
        The colour of the ground chassis bar.
    label : str or None
        An optional legend label.
    show_joint_labels : bool
        True to give the joint markers their own legend entries.
    """
    angles = np.asarray(q, dtype=np.float64).reshape(2)
    knee_e = params.base_left + params.a * np.array(
        [np.cos(angles[0]), np.sin(angles[0])]
    )
    knee_f = params.base_right + params.a * np.array(
        [np.cos(angles[1]), np.sin(angles[1])]
    )
    base_left = params.base_left
    base_right = params.base_right

    # The ground chassis: the bar that carries the two motors.
    axes.plot(  # type: ignore[attr-defined]
        [base_left[0], base_right[0]],
        [base_left[1], base_right[1]],
        color=chassis_color,
        linewidth=3.0,
        zorder=1,
    )
    # The left chain: the proximal link A -> E and the distal link E -> P.
    axes.plot(  # type: ignore[attr-defined]
        [base_left[0], knee_e[0]],
        [base_left[1], knee_e[1]],
        color=left_color,
        linewidth=2.0,
        zorder=2,
        label=_legend_label(label),
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_e[0], foot[0]],
        [knee_e[1], foot[1]],
        color=left_color,
        linewidth=2.0,
        linestyle="--",
        zorder=2,
    )
    # The right chain: the proximal link B -> F and the distal link F -> P.
    axes.plot(  # type: ignore[attr-defined]
        [base_right[0], knee_f[0]],
        [base_right[1], knee_f[1]],
        color=right_color,
        linewidth=2.0,
        zorder=2,
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_f[0], foot[0]],
        [knee_f[1], foot[1]],
        color=right_color,
        linewidth=2.0,
        linestyle="--",
        zorder=2,
    )
    # The joints: the two driven motors, the two passive knees, the foot.
    axes.plot(  # type: ignore[attr-defined]
        [base_left[0], base_right[0]],
        [base_left[1], base_right[1]],
        marker="s",
        markersize=7,
        linestyle="none",
        color=chassis_color,
        zorder=4,
        label=_legend_label("actuated motors A, B" if show_joint_labels else None),
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_e[0]],
        [knee_e[1]],
        marker="o",
        markersize=6,
        linestyle="none",
        color=left_color,
        zorder=4,
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_f[0]],
        [knee_f[1]],
        marker="o",
        markersize=6,
        linestyle="none",
        color=right_color,
        zorder=4,
    )
    axes.plot(  # type: ignore[attr-defined]
        [foot[0]],
        [foot[1]],
        marker="D",
        markersize=8,
        linestyle="none",
        color=FOOT_COLOR,
        zorder=5,
        label=_legend_label("foot P" if show_joint_labels else None),
    )


def draw_packaging_overlay(axes: object, box: PackagingBox) -> dict[str, Any]:
    """Draw the packaging box, its wall margin, and the 5x5 major grid.

    The overlay has three parts: the bold outer boundary of the box, the
    dashed inner boundary of the safe envelope with the forbidden wall
    margin shaded, and the 5x5 major grid with a label that states the size
    of one cell.

    Parameters
    ----------
    axes : Axes
        The axes to draw on.
    box : PackagingBox
        The packaging box to draw.

    Returns
    -------
    dict[str, Any]
        The artists that were created, keyed by their role. The caller keeps
        them so it can remove them again when the box changes.
    """
    from matplotlib.patches import Rectangle

    width = box.width_mm
    height = box.height_mm
    clearance = box.wall_clearance_mm

    outer_line, = axes.plot(  # type: ignore[attr-defined]
        [0.0, width, width, 0.0, 0.0],
        [0.0, 0.0, height, height, 0.0],
        color="0.1",
        linewidth=2.5,
        zorder=1,
    )
    inner_line, = axes.plot(  # type: ignore[attr-defined]
        [
            box.x_min,
            box.x_max,
            box.x_max,
            box.x_min,
            box.x_min,
        ],
        [box.y_min, box.y_min, box.y_max, box.y_max, box.y_min],
        color="tab:red",
        linewidth=1.6,
        linestyle="--",
        zorder=2,
    )

    strips = (
        (0.0, 0.0, clearance, height),
        (width - clearance, 0.0, clearance, height),
        (clearance, 0.0, max(width - 2.0 * clearance, 0.0), clearance),
        (clearance, height - clearance, max(width - 2.0 * clearance, 0.0), clearance),
    )
    patches = []
    for x, y, w, h in strips:
        patch = Rectangle(
            (x, y),
            max(w, 0.0),
            max(h, 0.0),
            facecolor="tab:red",
            edgecolor="none",
            alpha=0.28,
            zorder=0,
        )
        axes.add_patch(patch)  # type: ignore[attr-defined]
        patches.append(patch)

    grid_lines = []
    grid_x = box.grid_x_positions()
    grid_y = box.grid_y_positions()
    for position in grid_x:
        (line,) = axes.plot(  # type: ignore[attr-defined]
            [position, position],
            [0.0, height],
            color="0.55",
            linewidth=0.7,
            linestyle=":",
            zorder=0,
        )
        grid_lines.append(line)
    for position in grid_y:
        (line,) = axes.plot(  # type: ignore[attr-defined]
            [0.0, width],
            [position, position],
            color="0.55",
            linewidth=0.7,
            linestyle=":",
            zorder=0,
        )
        grid_lines.append(line)

    cell_label = axes.text(  # type: ignore[attr-defined]
        box.x_min + 0.03 * width,
        height - clearance - 0.04 * height,
        box.grid_label,
        fontsize=9,
        color="0.25",
        zorder=6,
    )

    return {
        "outer_line": outer_line,
        "inner_line": inner_line,
        "clearance_patches": patches,
        "grid_lines": grid_lines,
        "cell_label": cell_label,
    }


def plot_packaging_box(box: PackagingBox) -> Figure:
    """Draw the packaging box on its own.

    Parameters
    ----------
    box : PackagingBox
        The packaging box to draw.

    Returns
    -------
    Figure
        The new figure.
    """
    figure = _new_figure(figsize=(6.0, 6.0))
    axes = figure.add_subplot(111)
    axes.set_aspect("equal", adjustable="datalim")
    axes.set_xlabel("x [mm]")
    axes.set_ylabel("y [mm]")
    axes.set_title("Packaging box")
    draw_packaging_overlay(axes, box)
    margin = 0.05 * max(box.width_mm, box.height_mm)
    axes.set_xlim(-margin, box.width_mm + margin)  # type: ignore[attr-defined]
    axes.set_ylim(-margin, box.height_mm + margin)  # type: ignore[attr-defined]
    return figure


def plot_mechanism(
    params: MechanismParams,
    q: np.ndarray,
    foot_or_branch: object,
    path: TaskPath | None = None,
    box: PackagingBox | None = None,
    mount: MotorMount | None = None,
) -> Figure:
    """Draw the linkage at one configuration.

    Parameters
    ----------
    params : MechanismParams
        Link dimensions.
    q : (2,) float64
        The actuated angles in radians.
    foot_or_branch : object
        The tracked foot position as a (2,) array, or the tracked branch sign
        as -1 or +1. Forward kinematics has two roots for a given ``q``, so
        the caller states which one it tracked.
    path : TaskPath or None
        An optional target path drawn underneath the mechanism.
    box : PackagingBox or None
        An optional packaging box. The overlay is drawn over the mechanism,
        so the mechanism has to be in the frame of the box.
    mount : MotorMount or None
        The chassis motor placement. When a box is given and a mount is
        given, the mechanism is placed inside the box.

    Returns
    -------
    Figure
        The new figure.
    """
    figure = _new_figure(figsize=(6.0, 6.0))
    axes = figure.add_subplot(111)
    axes.set_aspect("equal", adjustable="datalim")
    axes.set_xlabel("x [mm]")
    axes.set_ylabel("y [mm]")
    axes.set_title("Five-bar mechanism")

    if path is not None:
        points = np.asarray(path.points, dtype=np.float64)
        axes.plot(  # type: ignore[attr-defined]
            points[:, 0],
            points[:, 1],
            color="0.75",
            linewidth=1.0,
            zorder=0,
            label="target path",
        )

    foot = _resolve_foot(params, q, foot_or_branch)
    angles = np.asarray(q, dtype=np.float64).reshape(2)
    if box is not None and mount is not None:
        knee_e = params.base_left + params.a * np.array(
            [np.cos(angles[0]), np.sin(angles[0])]
        )
        knee_f = params.base_right + params.a * np.array(
            [np.cos(angles[1]), np.sin(angles[1])]
        )
        placed = local_to_world(
            np.vstack([params.base_left, params.base_right, knee_e, knee_f, foot]),
            mount,
        )
        axes.plot(  # type: ignore[attr-defined]
            placed[0:2, 0],
            placed[0:2, 1],
            color=CHASSIS_COLOR,
            linewidth=3.0,
            zorder=1,
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[0, 0], placed[2, 0]],
            [placed[0, 1], placed[2, 1]],
            color=LEFT_COLOR,
            linewidth=2.0,
            zorder=2,
            label="mechanism",
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[2, 0], placed[4, 0]],
            [placed[2, 1], placed[4, 1]],
            color=LEFT_COLOR,
            linewidth=2.0,
            linestyle="--",
            zorder=2,
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[1, 0], placed[3, 0]],
            [placed[1, 1], placed[3, 1]],
            color=RIGHT_COLOR,
            linewidth=2.0,
            zorder=2,
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[3, 0], placed[4, 0]],
            [placed[3, 1], placed[4, 1]],
            color=RIGHT_COLOR,
            linewidth=2.0,
            linestyle="--",
            zorder=2,
        )
        axes.plot(  # type: ignore[attr-defined]
            placed[0:2, 0],
            placed[0:2, 1],
            marker="s",
            markersize=7,
            linestyle="none",
            color=CHASSIS_COLOR,
            zorder=4,
            label="actuated motors A, B",
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[4, 0]],
            [placed[4, 1]],
            marker="D",
            markersize=8,
            linestyle="none",
            color=FOOT_COLOR,
            zorder=5,
            label="foot P",
        )
        draw_packaging_overlay(axes, box)
    else:
        _draw_link(
            axes,
            params,
            q,
            foot,
            left_color=LEFT_COLOR,
            right_color=RIGHT_COLOR,
            label="mechanism",
        )
    axes.legend(loc="best")  # type: ignore[attr-defined]
    return figure


def plot_margins(report: PathEvalReport, config: EvalConfig) -> Figure:
    """Draw the two singularity margins along the path.

    The thresholds come from the configuration, not from the report: the
    report holds the observed minima, while the thresholds are what the
    design has to satisfy.

    Parameters
    ----------
    report : PathEvalReport
        The evaluated report.
    config : EvalConfig
        The configuration the report was produced with. It supplies the
        threshold lines.

    Returns
    -------
    Figure
        The new figure, with two stacked panels.
    """
    figure = _new_figure(figsize=(8.0, 6.0))
    progress = sample_progress(report)
    mu1 = np.asarray(report.mu1, dtype=np.float64).reshape(-1)
    mu2 = np.asarray(report.mu2, dtype=np.float64).reshape(-1)

    top = figure.add_subplot(2, 1, 1)
    bottom = figure.add_subplot(2, 1, 2)

    for axes, values, threshold, name in (
        (top, mu1, float(config.mu1_min), "mu1"),
        (bottom, mu2, float(config.mu2_min), "mu2"),
    ):
        axes.plot(progress, values, color="tab:blue", linewidth=1.5, label=name)  # type: ignore[attr-defined]
        axes.plot(  # type: ignore[attr-defined]
            progress,
            np.full(progress.size, threshold, dtype=np.float64),
            color="tab:red",
            linewidth=1.2,
            linestyle="--",
            label=f"{name}_min",
        )
        axes.set_ylabel(name)  # type: ignore[attr-defined]
        axes.set_ylim(-0.05, 1.05)  # type: ignore[attr-defined]
        axes.grid(True, linewidth=0.4, alpha=0.5)  # type: ignore[attr-defined]
        axes.legend(loc="best")  # type: ignore[attr-defined]
    bottom.set_xlabel("path progress")  # type: ignore[attr-defined]
    figure.suptitle("Singularity margins")
    return figure


def _first_valid_index(report: PathEvalReport) -> int:
    """Index of the first valid sample of a report.

    Parameters
    ----------
    report : PathEvalReport
        The report to scan.

    Returns
    -------
    int
        The index, or 0 when no sample is valid.
    """
    valid = np.asarray(report.valid, dtype=bool).reshape(-1)
    where = np.flatnonzero(valid)
    return int(where[0]) if where.size else 0


def plot_comparison(
    base_params: MechanismParams,
    base_report: PathEvalReport,
    opt_params: MechanismParams,
    opt_report: PathEvalReport,
) -> Figure:
    """Overlay two designs: their foot trajectories and their link geometry.

    Parameters
    ----------
    base_params : MechanismParams
        Link dimensions of the baseline design.
    base_report : PathEvalReport
        Evaluation of the baseline design.
    opt_params : MechanismParams
        Link dimensions of the optimized design.
    opt_report : PathEvalReport
        Evaluation of the optimized design.

    Returns
    -------
    Figure
        The new figure.
    """
    figure = _new_figure(figsize=(7.0, 6.0))
    axes = figure.add_subplot(111)
    axes.set_aspect("equal", adjustable="datalim")
    axes.set_xlabel("x [mm]")
    axes.set_ylabel("y [mm]")
    axes.set_title("Baseline against optimized design")

    for params, report, color, name in (
        (base_params, base_report, "0.45", "baseline"),
        (opt_params, opt_report, "tab:blue", "optimized"),
    ):
        foot_path = np.asarray(report.p, dtype=np.float64).reshape(-1, 2)
        if foot_path.size:
            axes.plot(  # type: ignore[attr-defined]
                foot_path[:, 0],
                foot_path[:, 1],
                color=color,
                linewidth=1.6,
                label=f"{name} foot path",
            )
        index = _first_valid_index(report)
        q = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
        if q.size:
            foot = np.asarray(report.p, dtype=np.float64).reshape(-1, 2)
            if foot.size:
                # Each design keeps its own colour, so the two mechanisms
                # stay apart while the five bars of each one stay clean.
                _draw_link(
                    axes,
                    params,
                    q[index],
                    foot[index],
                    left_color=color,
                    right_color=color,
                    chassis_color=color,
                    show_joint_labels=False,
                )
    axes.legend(loc="best")  # type: ignore[attr-defined]
    return figure


def plot_penalties(report: PathEvalReport) -> Figure:
    """Draw the violation terms of an evaluated design as a bar chart.

    Parameters
    ----------
    report : PathEvalReport
        The evaluated report. Its ``violations`` mapping holds the terms.

    Returns
    -------
    Figure
        The new figure.
    """
    figure = _new_figure(figsize=(7.0, 4.5))
    axes = figure.add_subplot(111)
    terms = list(report.violations.keys())
    values = [float(report.violations[term]) for term in terms]
    colors = ["tab:red" if value > 0.0 else "0.7" for value in values]
    axes.bar(terms, values, color=colors)  # type: ignore[attr-defined]
    axes.set_ylabel("violation")  # type: ignore[attr-defined]
    axes.set_title("Violation terms")
    axes.tick_params(axis="x", labelrotation=30)  # type: ignore[attr-defined]
    axes.grid(True, axis="y", linewidth=0.4, alpha=0.5)  # type: ignore[attr-defined]
    return figure

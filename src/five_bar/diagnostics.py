"""Matplotlib diagnostic figures.

Every figure is built on a bare :class:`matplotlib.figure.Figure` and bound
to an Agg canvas, so nothing here touches the global pyplot registry and no
figure can pop up a window. ``matplotlib.pyplot.show`` is never called: the
functions return the figure and let the caller decide what to do with it.

The module has no Qt imports, so the figures can be produced on a machine
with no display.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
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
    "TOE_COLOR",
    "PATH_B_COLOR",
    "LEGEND_ANCHOR",
    "RIGHT_MARGIN",
    "FIGURE_MARGINS",
    "CARD_TITLE",
    "CARD_ANCHOR",
    "draw_packaging_overlay",
    "draw_clearance_witnesses",
    "draw_dimension_card",
    "update_dimension_card",
    "dimension_card_rows",
    "link_lengths",
    "link_legend_labels",
    "total_moving_length",
    "refresh_legend",
    "plot_mechanism",
    "plot_extended_mechanism",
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

#: The colour of the rigid toe extension.
TOE_COLOR = "tab:green"

#: The colour of the secondary path, the stair gait.
PATH_B_COLOR = "tab:cyan"

#: The anchor of the pinned legend. It sits outside the axes, so the legend
#: never moves and never collides with the animated bars.
LEGEND_ANCHOR: tuple[float, float] = (1.02, 1.0)

#: The margins of a mechanism figure. The right margin holds the legend at
#: the top and the robustness card at the bottom, so neither of them ever
#: clips against the window edge.
FIGURE_MARGINS: dict[str, float] = {
    "left": 0.07,
    "right": 0.68,
    "top": 0.93,
    "bottom": 0.08,
}

#: The fraction of the figure width that is kept free on the right, for the
#: legend and the dimension card.
RIGHT_MARGIN = 0.68

#: The title of the stationary robustness and objective card.
CARD_TITLE = "Robustness & Objective"

#: The background and the border of the card.
CARD_FACE_COLOR = "#f8fafc"
CARD_EDGE_COLOR = "#cbd5e1"

#: The anchor of the card, in axes coordinates. It sits at the bottom right,
#: so it never meets the legend at the top right.
CARD_ANCHOR: tuple[float, float] = (1.02, 0.02)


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


def _reserve_right_margin(figure: Figure) -> None:
    """Keep the right of the figure free for the legend and the card.

    Parameters
    ----------
    figure : Figure
        The figure whose layout is adjusted.
    """
    figure.subplots_adjust(**FIGURE_MARGINS)


def refresh_legend(axes: object) -> Any:
    """Rebuild the pinned legend of an axes.

    The legend is rebuilt rather than restyled, because a bar may gain or
    lose its entry when the toe appears or disappears.

    Parameters
    ----------
    axes : Axes
        The axes that carries the legend.

    Returns
    -------
    Legend
        The new legend.
    """
    old = axes.get_legend()  # type: ignore[attr-defined]
    if old is not None:
        old.remove()
    return axes.legend(  # type: ignore[attr-defined]
        loc="upper left", bbox_to_anchor=LEGEND_ANCHOR
    )


def _pin_legend(axes: object) -> Any:
    """Pin the legend of an axes outside its right wall.

    A legend placed with the automatic mode jumps around while the
    mechanism moves. Pinning it outside the axes keeps it still and keeps
    it clear of the animated bars.

    Parameters
    ----------
    axes : Axes
        The axes that carries the legend.

    Returns
    -------
    Legend or None
        The legend that was pinned.
    """
    return refresh_legend(axes)


def _card_text(
    rows: Sequence[tuple[str, str, str]],
    title: str = CARD_TITLE,
) -> str:
    """The text of the robustness and objective card.

    Parameters
    ----------
    rows : Sequence[tuple[str, str, str]]
        The rows of the card: a label, a value, and a colour.
    title : str
        The title of the card.

    Returns
    -------
    str
        The title and the rows, one per line.
    """
    lines = [title]
    lines.extend(f"{label}: {value}" for label, value, _color in rows)
    return "\n".join(lines)


def _card_colour(rows: Sequence[tuple[str, str, str]]) -> str:
    """The colour of the card, taken from its worst row.

    Parameters
    ----------
    rows : Sequence[tuple[str, str, str]]
        The rows of the card.

    Returns
    -------
    str
        The colour of the card text.
    """
    for _label, _value, color in rows:
        if color in ("tab:red", "tab:green"):
            return color
    return "0.1"


def draw_dimension_card(
    axes: object,
    rows: Sequence[tuple[str, str, str]],
    *,
    title: str = CARD_TITLE,
    x: float = CARD_ANCHOR[0],
    y: float = CARD_ANCHOR[1],
) -> list[Any]:
    """Draw the stationary robustness and objective card.

    The card lives at the bottom right of the axes, in the margin that the
    legend leaves free. The legend sits at the top right, so the two never
    meet. The card holds the moving length, the worst observed margin, and
    the fabrication-tolerance result.

    Parameters
    ----------
    axes : Axes
        The axes the card belongs to.
    rows : Sequence[tuple[str, str, str]]
        The rows of the card: a label, a value, and a colour.
    title : str
        The title of the card.
    x : float
        The horizontal position of the card, in axes coordinates.
    y : float
        The vertical position of the card, in axes coordinates. The card
        grows upward from there.

    Returns
    -------
    list[Any]
        The text artist of the card. The list can be handed to
        :func:`update_dimension_card`.
    """
    artist = axes.text(  # type: ignore[attr-defined]
        x,
        y,
        _card_text(rows, title),
        transform=axes.transAxes,  # type: ignore[attr-defined]
        fontsize=8,
        linespacing=1.5,
        va="bottom",
        ha="left",
        color=_card_colour(rows),
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor=CARD_FACE_COLOR,
            edgecolor=CARD_EDGE_COLOR,
        ),
        clip_on=False,
        zorder=8,
    )
    return [artist]


def update_dimension_card(
    artists: Sequence[Any],
    rows: Sequence[tuple[str, str, str]],
    *,
    title: str = CARD_TITLE,
) -> None:
    """Refresh the text of an existing dimension card.

    Parameters
    ----------
    artists : Sequence[Any]
        The text artists of the card, as returned by
        :func:`draw_dimension_card`.
    rows : Sequence[tuple[str, str, str]]
        The new rows of the card.
    title : str
        The title of the card.
    """
    if not artists:
        return
    artists[0].set_text(_card_text(rows, title))
    artists[0].set_color(_card_colour(rows))


def link_lengths(params: object) -> dict[str, float]:
    """The link lengths of a design, in the extended naming.

    A symmetric design carries the same length on both chains, so it is
    reported as a_l = a_r and b_l = b_r.

    Parameters
    ----------
    params : ExtendedLinkParams or MechanismParams
        The design to read.

    Returns
    -------
    dict[str, float]
        The lengths, in mm: "d", "a_l", "b_l", "a_r", "b_r", "toe_length",
        and "toe_angle".
    """
    if hasattr(params, "a_l"):
        return {
            "d": float(getattr(params, "d")),
            "a_l": float(getattr(params, "a_l")),
            "b_l": float(getattr(params, "b_l")),
            "a_r": float(getattr(params, "a_r")),
            "b_r": float(getattr(params, "b_r")),
            "toe_length": float(getattr(params, "toe_length_mm")),
            "toe_angle": float(getattr(params, "toe_angle_deg")),
        }
    return {
        "d": float(getattr(params, "d")),
        "a_l": float(getattr(params, "a")),
        "b_l": float(getattr(params, "b")),
        "a_r": float(getattr(params, "a")),
        "b_r": float(getattr(params, "b")),
        "toe_length": 0.0,
        "toe_angle": 0.0,
    }


def total_moving_length(params: object) -> float:
    """The total moving-link length of a design, in mm.

    Parameters
    ----------
    params : ExtendedLinkParams or MechanismParams
        The design to measure.

    Returns
    -------
    float
        The sum of the two chains and of the rigid toe.
    """
    if hasattr(params, "a_l"):
        return (
            float(getattr(params, "a_l"))
            + float(getattr(params, "b_l"))
            + float(getattr(params, "a_r"))
            + float(getattr(params, "b_r"))
            + float(getattr(params, "toe_length_mm"))
        )
    return 2.0 * float(getattr(params, "a")) + 2.0 * float(getattr(params, "b"))


def link_legend_labels(params: object) -> dict[str, str]:
    """The live legend labels of the bars of a design.

    The lengths live in the legend itself, so the reader never has to look
    at two places for the same number.

    Parameters
    ----------
    params : ExtendedLinkParams or MechanismParams
        The design to describe.

    Returns
    -------
    dict[str, str]
        The labels, keyed by the role of the bar: "chassis",
        "left_proximal", "left_distal", "right_proximal", "right_distal",
        and "toe" when the leg carries a toe.
    """
    lengths = link_lengths(params)
    labels = {
        "chassis": f"Ground chassis (d = {lengths['d']:.1f} mm)",
        "left_proximal": f"Left proximal (a_L = {lengths['a_l']:.1f} mm)",
        "left_distal": f"Left distal (b_L = {lengths['b_l']:.1f} mm)",
        "right_proximal": f"Right proximal (a_R = {lengths['a_r']:.1f} mm)",
        "right_distal": f"Right distal (b_R = {lengths['b_r']:.1f} mm)",
    }
    if lengths["toe_length"] > 0.0:
        labels["toe"] = (
            f"Rigid toe (L_ext = {lengths['toe_length']:.1f} mm @ "
            f"{lengths['toe_angle']:.0f}°)"
        )
    return labels


def dimension_card_rows(
    params: object,
    *,
    worst_margin: float | None = None,
    tolerance_ratio: float | None = None,
    tolerance_mm: float = 0.5,
) -> list[tuple[str, str, str]]:
    """The rows of the robustness and objective card of a design.

    The card holds the three numbers that do not belong to a single bar:
    the moving length, the worst observed margin, and the result of the
    fabrication-tolerance check. The lengths of the bars themselves live in
    the legend.

    Parameters
    ----------
    params : ExtendedLinkParams or MechanismParams
        The design the card describes.
    worst_margin : float or None
        The smallest observed singularity margin, in [0, 1].
    tolerance_ratio : float or None
        The share of the fabrication-tolerance corners the design survives,
        in [0, 1].
    tolerance_mm : float
        The half width of the tolerance box, in mm.

    Returns
    -------
    list[tuple[str, str, str]]
        The rows of the card: a label, a value, and a colour.
    """
    rows: list[tuple[str, str, str]] = [
        (
            "Moving length",
            f"{total_moving_length(params):.1f} mm",
            CHASSIS_COLOR,
        )
    ]

    if worst_margin is not None and math.isfinite(float(worst_margin)):
        value = float(worst_margin)
        rows.append(
            (
                "Worst margin",
                f"{value:.4f}",
                "tab:green" if value >= 0.05 else "tab:red",
            )
        )
    else:
        rows.append(("Worst margin", "n/a", "0.45"))
    if tolerance_ratio is not None and math.isfinite(float(tolerance_ratio)):
        value = float(tolerance_ratio)
        rows.append(
            (
                f"±{tolerance_mm:.1f} mm tol",
                f"{value * 100.0:.0f}% pass",
                "tab:green" if value >= 1.0 else "tab:red",
            )
        )
    else:
        rows.append((f"±{tolerance_mm:.1f} mm tol", "n/a", "0.45"))
    return rows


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
    labels: dict[str, str] | None = None,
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
    labels : dict[str, str] or None
        The legend labels of the bars, keyed by their role. None leaves the
        bars without their own entries.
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

    entries = labels or {}

    # The ground chassis: the bar that carries the two motors.
    axes.plot(  # type: ignore[attr-defined]
        [base_left[0], base_right[0]],
        [base_left[1], base_right[1]],
        color=chassis_color,
        linewidth=3.0,
        zorder=1,
        label=_legend_label(entries.get("chassis")),
    )
    # The left chain: the proximal link A -> E and the distal link E -> P.
    axes.plot(  # type: ignore[attr-defined]
        [base_left[0], knee_e[0]],
        [base_left[1], knee_e[1]],
        color=left_color,
        linewidth=2.0,
        zorder=2,
        label=_legend_label(entries.get("left_proximal")),
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_e[0], foot[0]],
        [knee_e[1], foot[1]],
        color=left_color,
        linewidth=2.0,
        linestyle="--",
        zorder=2,
        label=_legend_label(entries.get("left_distal")),
    )
    # The right chain: the proximal link B -> F and the distal link F -> P.
    axes.plot(  # type: ignore[attr-defined]
        [base_right[0], knee_f[0]],
        [base_right[1], knee_f[1]],
        color=right_color,
        linewidth=2.0,
        zorder=2,
        label=_legend_label(entries.get("right_proximal")),
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_f[0], foot[0]],
        [knee_f[1], foot[1]],
        color=right_color,
        linewidth=2.0,
        linestyle="--",
        zorder=2,
        label=_legend_label(entries.get("right_distal")),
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
        label=_legend_label("Motors A, B" if show_joint_labels else None),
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
        label=_legend_label("Foot / Toe" if show_joint_labels else None),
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


def draw_clearance_witnesses(
    axes: object,
    report: object,
    *,
    mount: MotorMount | None = None,
    color: str = "tab:red",
    marker_size: float = 5.0,
    label: str | None = None,
) -> list[Any]:
    """Draw the closest pair of a clearance report.

    The report carries the two boundary points of the closest pair, in the
    chassis frame. They are drawn as a line with a marker at each end, so
    the reader sees where the two parts face each other. A report without
    a measured pair draws nothing at all.

    Parameters
    ----------
    axes : Axes
        The axes to draw on.
    report : ClearanceReport
        The evaluated report.
    mount : MotorMount or None
        The chassis motor placement. When it is given, the witnesses are
        moved into the box frame, exactly like the mechanism itself.
    color : str
        The colour of the witness line and of its markers.
    marker_size : float
        The size of the two markers, in points.
    label : str or None
        The legend entry of the witness line. None leaves the line without
        an entry.

    Returns
    -------
    list[Any]
        The artists that were created. The list is empty when the report
        carries no witness.
    """
    witnesses = getattr(report, "witness_points_mm", None)
    if witnesses is None:
        return []
    first, second = witnesses
    points = np.vstack(
        [
            np.asarray(first, dtype=np.float64).reshape(1, 2),
            np.asarray(second, dtype=np.float64).reshape(1, 2),
        ]
    )
    if mount is not None:
        points = local_to_world(points, mount)

    (line,) = axes.plot(  # type: ignore[attr-defined]
        points[:, 0],
        points[:, 1],
        color=color,
        linewidth=1.6,
        marker="o",
        markersize=marker_size,
        zorder=7,
        label=_legend_label(label),
    )
    return [line]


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
    figure: Figure | None = None,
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
    figure : Figure or None
        An existing figure to draw into. It is cleared first, so the
        drawing is the same as a fresh one.

    Returns
    -------
    Figure
        The figure that carries the drawing.
    """
    if figure is None:
        figure = _new_figure(figsize=(6.0, 6.0))
    else:
        figure.clear()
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
            label="Target path A",
        )

    entries = link_legend_labels(params)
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
            label=entries["chassis"],
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[0, 0], placed[2, 0]],
            [placed[0, 1], placed[2, 1]],
            color=LEFT_COLOR,
            linewidth=2.0,
            zorder=2,
            label=entries["left_proximal"],
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[2, 0], placed[4, 0]],
            [placed[2, 1], placed[4, 1]],
            color=LEFT_COLOR,
            linewidth=2.0,
            linestyle="--",
            zorder=2,
            label=entries["left_distal"],
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[1, 0], placed[3, 0]],
            [placed[1, 1], placed[3, 1]],
            color=RIGHT_COLOR,
            linewidth=2.0,
            zorder=2,
            label=entries["right_proximal"],
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[3, 0], placed[4, 0]],
            [placed[3, 1], placed[4, 1]],
            color=RIGHT_COLOR,
            linewidth=2.0,
            linestyle="--",
            zorder=2,
            label=entries["right_distal"],
        )
        axes.plot(  # type: ignore[attr-defined]
            placed[0:2, 0],
            placed[0:2, 1],
            marker="s",
            markersize=7,
            linestyle="none",
            color=CHASSIS_COLOR,
            zorder=4,
            label="Motors A, B",
        )
        axes.plot(  # type: ignore[attr-defined]
            [placed[4, 0]],
            [placed[4, 1]],
            marker="D",
            markersize=8,
            linestyle="none",
            color=FOOT_COLOR,
            zorder=5,
            label="Foot / Toe",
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
            labels=entries,
        )
    _reserve_right_margin(figure)
    _pin_legend(axes)
    return figure


def _resolve_extended(
    params: Any,
    q: np.ndarray,
    foot_or_branch: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The knees, the foot, and the toe tip of an extended configuration.

    Parameters
    ----------
    params : ExtendedLinkParams
        The link dimensions of the extended leg.
    q : (2,) float64
        The actuated angles in radians.
    foot_or_branch : object
        The tracked toe tip as a (2,) array, or the tracked branch sign as
        -1 or +1.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        The knee E, the knee F, the foot P, and the toe tip T, each a (2,)
        float64 array in mm.
    """
    from .extended import extended_fk

    angles = np.asarray(q, dtype=np.float64).reshape(2)
    if isinstance(foot_or_branch, (bool, np.bool_)):
        raise ValueError("the branch sign must be -1 or +1, not a boolean")

    if isinstance(foot_or_branch, (int, np.integer)):
        branch = int(foot_or_branch)
        if branch not in (-1, 1):
            raise ValueError(f"the branch sign must be -1 or +1, got {branch!r}")
        result = extended_fk(params, angles.reshape(1, 2), branch=branch)
        if not bool(result["valid"][0]):
            raise ValueError(
                f"the configuration has no forward-kinematics root on branch {branch}"
            )
        return (
            np.asarray(result["E"][0], dtype=np.float64),
            np.asarray(result["F"][0], dtype=np.float64),
            np.asarray(result["P"][0], dtype=np.float64),
            np.asarray(result["T"][0], dtype=np.float64),
        )

    toe = np.asarray(foot_or_branch, dtype=np.float64).reshape(-1)
    if toe.shape != (2,):
        raise ValueError(
            f"the toe must be given as a (2,) position or a branch sign, got "
            f"shape {toe.shape}"
        )
    result = extended_fk(params, angles.reshape(1, 2))
    knee_e = np.asarray(result["E"][0], dtype=np.float64)
    knee_f = np.asarray(result["F"][0], dtype=np.float64)
    # The foot follows from the rigid shin triangle: the shin sits
    # alpha_ext away from the direction of the toe tip.
    psi1 = math.atan2(toe[1] - knee_e[1], toe[0] - knee_e[0])
    phi1 = psi1 - float(params.alpha_ext)
    foot = knee_e + float(params.b_l) * np.array(
        [math.cos(phi1), math.sin(phi1)]
    )
    return knee_e, knee_f, foot, toe


def plot_extended_mechanism(
    params: Any,
    q: np.ndarray,
    foot_or_branch: object,
    path: TaskPath | None = None,
    secondary_path: TaskPath | None = None,
    box: PackagingBox | None = None,
    mount: MotorMount | None = None,
    figure: Figure | None = None,
    card_rows: Sequence[tuple[str, str, str]] | None = None,
) -> Figure:
    """Draw the extended linkage, its rigid toe, and an optional second path.

    Parameters
    ----------
    params : ExtendedLinkParams
        The link dimensions of the extended leg.
    q : (2,) float64
        The actuated angles in radians.
    foot_or_branch : object
        The tracked toe tip as a (2,) array, or the tracked branch sign as
        -1 or +1.
    path : TaskPath or None
        The primary target path, drawn underneath the mechanism.
    secondary_path : TaskPath or None
        The optional second target path, drawn in its own colour.
    box : PackagingBox or None
        An optional packaging box.
    mount : MotorMount or None
        The chassis motor placement.
    figure : Figure or None
        An existing figure to draw into. It is cleared first.
    card_rows : Sequence[tuple[str, str, str]] or None
        The rows of the stationary dimension and robustness card.

    Returns
    -------
    Figure
        The figure that carries the drawing.
    """
    if figure is None:
        figure = _new_figure(figsize=(6.0, 6.0))
    else:
        figure.clear()
    axes = figure.add_subplot(111)
    axes.set_aspect("equal", adjustable="datalim")
    axes.set_xlabel("x [mm]")
    axes.set_ylabel("y [mm]")
    axes.set_title("Extended five-bar mechanism")

    if path is not None:
        points = np.asarray(path.points, dtype=np.float64)
        axes.plot(  # type: ignore[attr-defined]
            points[:, 0],
            points[:, 1],
            color="0.75",
            linewidth=1.0,
            zorder=0,
            label="Target path A",
        )
    if secondary_path is not None:
        points = np.asarray(secondary_path.points, dtype=np.float64)
        axes.plot(  # type: ignore[attr-defined]
            points[:, 0],
            points[:, 1],
            color=PATH_B_COLOR,
            linewidth=1.4,
            linestyle=":",
            zorder=0,
            label="Target path B",
        )

    knee_e, knee_f, foot, toe = _resolve_extended(params, q, foot_or_branch)
    base_left = np.asarray(params.base_left, dtype=np.float64)
    base_right = np.asarray(params.base_right, dtype=np.float64)

    if mount is not None:
        placed = local_to_world(
            np.vstack([base_left, base_right, knee_e, knee_f, foot, toe]),
            mount,
        )
        base_left, base_right, knee_e, knee_f, foot, toe = placed
    if box is not None:
        draw_packaging_overlay(axes, box)

    entries = link_legend_labels(params)

    # The ground chassis.
    axes.plot(  # type: ignore[attr-defined]
        [base_left[0], base_right[0]],
        [base_left[1], base_right[1]],
        color=CHASSIS_COLOR,
        linewidth=3.0,
        zorder=1,
        label=entries["chassis"],
    )
    # The left chain.
    axes.plot(  # type: ignore[attr-defined]
        [base_left[0], knee_e[0]],
        [base_left[1], knee_e[1]],
        color=LEFT_COLOR,
        linewidth=2.0,
        zorder=2,
        label=entries["left_proximal"],
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_e[0], foot[0]],
        [knee_e[1], foot[1]],
        color=LEFT_COLOR,
        linewidth=2.0,
        linestyle="--",
        zorder=2,
        label=entries["left_distal"],
    )
    # The right chain.
    axes.plot(  # type: ignore[attr-defined]
        [base_right[0], knee_f[0]],
        [base_right[1], knee_f[1]],
        color=RIGHT_COLOR,
        linewidth=2.0,
        zorder=2,
        label=entries["right_proximal"],
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_f[0], foot[0]],
        [knee_f[1], foot[1]],
        color=RIGHT_COLOR,
        linewidth=2.0,
        linestyle="--",
        zorder=2,
        label=entries["right_distal"],
    )
    # The rigid toe extension.
    if float(params.toe_length_mm) > 0.0:
        axes.plot(  # type: ignore[attr-defined]
            [foot[0], toe[0]],
            [foot[1], toe[1]],
            color=TOE_COLOR,
            linewidth=3.0,
            zorder=3,
            label=entries.get("toe", "Rigid toe"),
        )
    # The joints.
    axes.plot(  # type: ignore[attr-defined]
        [base_left[0], base_right[0]],
        [base_left[1], base_right[1]],
        marker="s",
        markersize=7,
        linestyle="none",
        color=CHASSIS_COLOR,
        zorder=4,
        label="Motors A, B",
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_e[0]], [knee_e[1]], marker="o", markersize=6, linestyle="none",
        color=LEFT_COLOR, zorder=4,
    )
    axes.plot(  # type: ignore[attr-defined]
        [knee_f[0]], [knee_f[1]], marker="o", markersize=6, linestyle="none",
        color=RIGHT_COLOR, zorder=4,
    )
    axes.plot(  # type: ignore[attr-defined]
        [foot[0]], [foot[1]], marker="D", markersize=8, linestyle="none",
        color=FOOT_COLOR, zorder=5, label="Foot / Toe",
    )
    if float(params.toe_length_mm) > 0.0:
        axes.plot(  # type: ignore[attr-defined]
            [toe[0]], [toe[1]], marker="^", markersize=8, linestyle="none",
            color=TOE_COLOR, zorder=5, label="_nolegend_",
        )

    if card_rows:
        draw_dimension_card(axes, card_rows)

    _reserve_right_margin(figure)
    _pin_legend(axes)
    return figure


def plot_margins(
    report: PathEvalReport,
    config: EvalConfig,
    figure: Figure | None = None,
) -> Figure:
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
    if figure is None:
        figure = _new_figure(figsize=(8.0, 6.0))
    else:
        figure.clear()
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
        _pin_legend(axes)
    bottom.set_xlabel("path progress")  # type: ignore[attr-defined]
    figure.suptitle("Singularity margins")
    _reserve_right_margin(figure)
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
    figure: Figure | None = None,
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
    if figure is None:
        figure = _new_figure(figsize=(7.0, 6.0))
    else:
        figure.clear()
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
    _reserve_right_margin(figure)
    _pin_legend(axes)
    return figure


def plot_penalties(report: PathEvalReport, figure: Figure | None = None) -> Figure:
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
    if figure is None:
        figure = _new_figure(figsize=(7.0, 4.5))
    else:
        figure.clear()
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

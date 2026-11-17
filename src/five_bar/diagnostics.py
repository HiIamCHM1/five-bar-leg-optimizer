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

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .io import sample_progress
from .kinematics import forward_kinematics
from .types import EvalConfig, MechanismParams, PathEvalReport, TaskPath

__all__ = [
    "plot_mechanism",
    "plot_margins",
    "plot_comparison",
    "plot_penalties",
]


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


def _draw_link(
    axes: object,
    params: MechanismParams,
    q: np.ndarray,
    foot: np.ndarray,
    color: str,
    label: str | None = None,
) -> None:
    """Draw one linkage configuration.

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
    color : str
        The line colour.
    label : str or None
        An optional legend label.
    """
    angles = np.asarray(q, dtype=np.float64).reshape(2)
    knee_e = params.base_left + params.a * np.array(
        [np.cos(angles[0]), np.sin(angles[0])]
    )
    knee_f = params.base_right + params.a * np.array(
        [np.cos(angles[1]), np.sin(angles[1])]
    )
    base = [params.base_left, params.base_right]
    axes.plot(  # type: ignore[attr-defined]
        [base[0][0], base[1][0]],
        [base[0][1], base[1][1]],
        color="0.25",
        linewidth=3.0,
        zorder=1,
    )
    for origin, knee in ((base[0], knee_e), (base[1], knee_f)):
        axes.plot(  # type: ignore[attr-defined]
            [origin[0], knee[0]],
            [origin[1], knee[1]],
            color=color,
            linewidth=2.0,
            zorder=2,
        )
        axes.plot(  # type: ignore[attr-defined]
            [knee[0], foot[0]],
            [knee[1], foot[1]],
            color=color,
            linewidth=2.0,
            linestyle="--",
            zorder=2,
        )
    axes.plot(  # type: ignore[attr-defined]
        [knee_e[0], knee_f[0]],
        [knee_e[1], knee_f[1]],
        color=color,
        linewidth=1.0,
        linestyle=":",
        zorder=1,
    )
    axes.plot(  # type: ignore[attr-defined]
        [base[0][0], base[1][0], knee_f[0], foot[0], knee_e[0], base[0][0]],
        [base[0][1], base[1][1], knee_f[1], foot[1], knee_e[1], base[0][1]],
        marker="o",
        markersize=4,
        linestyle="none",
        color=color,
        zorder=3,
        label=label,
    )


def plot_mechanism(
    params: MechanismParams,
    q: np.ndarray,
    foot_or_branch: object,
    path: TaskPath | None = None,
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
    _draw_link(axes, params, q, foot, color="tab:blue", label="mechanism")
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
                _draw_link(axes, params, q[index], foot[index], color=color)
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

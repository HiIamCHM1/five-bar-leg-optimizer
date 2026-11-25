"""PySide6 desktop application for the five-bar dimensional optimizer.

The window is a thin shell around the headless core. Every number it shows
comes from :mod:`five_bar.evaluator`, :mod:`five_bar.optimizer`,
:mod:`five_bar.diagnostics`, or :mod:`five_bar.io`; the GUI never recomputes
kinematics itself. Angles are shown in degrees, and the conversion happens
here, at the GUI boundary.

The long optimization runs in a worker thread so the window stays responsive
while the search is going.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_API", "PySide6")

import numpy as np
from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .diagnostics import (
    CHASSIS_COLOR,
    FIGURE_MARGINS,
    FOOT_COLOR,
    LEFT_COLOR,
    PATH_B_COLOR,
    RIGHT_COLOR,
    TOE_COLOR,
    draw_dimension_card,
    draw_packaging_overlay,
    dimension_card_rows,
    link_lengths,
    link_legend_labels,
    plot_comparison,
    plot_extended_mechanism,
    plot_margins,
    plot_mechanism,
    plot_penalties,
    refresh_legend,
    update_dimension_card,
)
from .extended import (
    ExtendedLinkParams,
    ExtendedOptimizationResult,
    check_tolerance_robustness,
    evaluate_extended_design,
    optimize_extended_design,
)
from . import gait_presets as gait_preset_module
from .evaluator import evaluate_design
from .io import export_csv, export_json, load_path, sample_paths
from .kinematics import angle_diff, forward_kinematics
from .leg_lab import LegLabWidget
from .leg_types import CandidateDesign
from .motor_catalog_tab import MotorCatalogTab
from .optimizer import optimize_design
from .packaging import (
    FREEHAND_JITTER_TOL_MM,
    FREEHAND_STROKE_SPACING_MM,
    REFERENCE_BASE_SPACING_MM,
    MotorMount,
    PackagedOptimizationResult,
    PackagedReport,
    PackagingBox,
    evaluate_packaged_design,
    local_to_world,
    normalize_stroke_spacing,
    optimize_packaged_design,
    place_path_world,
    slide_bounds,
    smooth_path_points,
    translate_path_clamped,
    world_to_local,
)
from .types import (
    EvalConfig,
    MechanismParams,
    OptimizationResult,
    PathEvalReport,
    TaskPath,
    WORKING_MODES,
)

__all__ = [
    "AnimationClock",
    "AnimationEnvelope",
    "AnimationFrame",
    "OptimizeWorker",
    "MainWindow",
    "OUT_OF_BOX_MESSAGE",
    "WheelGuardFilter",
    "animation_envelope",
    "build_animation_frames",
    "build_extended_animation_frames",
    "foot_arc_length",
    "frame_index_at_distance",
    "interpolate_frames",
    "interpolate_frames_at_distance",
    "run",
    "main",
]

#: Human readable names of the four working modes, keyed by their sign pair.
MODE_NAMES: dict[tuple[int, int], str] = {
    (-1, 1): "O outward (-1, +1)",
    (1, -1): "X inward (+1, -1)",
    (-1, -1): "<< left-left (-1, -1)",
    (1, 1): ">> right-right (+1, +1)",
}

#: The banner the window shows when the linkage leaves the packaging
#: envelope. The design output is dropped, because no design that leaves the
#: box is a valid answer.
OUT_OF_BOX_MESSAGE = (
    "OUT OF BOX — Linkage exceeds packaging envelope (no valid design output)"
)

#: The built-in stair gait, the second path of the multi-gait mode. It
#: lives in the chassis frame, like the built-in walking examples.
STAIR_EXAMPLE = TaskPath(
    points=np.array(
        [
            [45.0, -118.0],
            [45.0, -100.0],
            [60.0, -100.0],
            [60.0, -118.0],
        ]
    ),
    name="Path B (Stair)",
    closed=False,
)

#: The pick radius of a chassis motor on the canvas, in screen pixels. The
#: radius is a screen distance, so the pivot stays easy to grab at every
#: zoom level and on every display.
MOTOR_PICK_RADIUS_PX = 20.0

#: The debounce of the real-time live update, in milliseconds.
LIVE_UPDATE_INTERVAL_MS = 30

#: The pick radius of a chassis motor on the canvas, in mm. Kept for the
#: callers that work in data coordinates.
MOTOR_PICK_RADIUS_MM = 6.0

#: The smallest motor spacing accepted by the two-click placement tool.
MIN_MOTOR_SPACING_MM = 10.0

#: Extra breathing room used by the explicit preset box-fit policies.
PRESET_FIT_PADDING_MM = 5.0

#: The three extended-search goals, in the order the Optimize button runs them.
GOAL_ORDER: tuple[str, ...] = ("size", "balanced", "robust")
GOAL_LABELS: dict[str, str] = {
    "size": "Minimize Size",
    "balanced": "Balanced",
    "robust": "Maximize Robustness",
}
GOAL_COLORS: dict[str, str] = {
    "size": "#0284c7",
    "balanced": "#7c3aed",
    "robust": "#059669",
}
GOAL_LAB_NAMES: dict[str, str] = {
    "size": "Opt: Minimize Size",
    "balanced": "Opt: Balanced",
    "robust": "Opt: Max Robustness",
}

#: The physical speed of the foot during the animation, in mm/s.
#:
#: The animation is parameterized by the arc length of the trajectory
#: rather than by the sample index, so a path with many samples does not
#: play slower than a sparse one. The same shape always moves at the same
#: physical speed.
DEFAULT_ANIMATION_SPEED_MM_S = 80.0

#: The speed factors the speed selector of the animation offers.
ANIMATION_SPEED_FACTORS: tuple[tuple[str, float], ...] = (
    ("0.25x", 0.25),
    ("0.5x", 0.5),
    ("1.0x", 1.0),
    ("1.5x", 1.5),
    ("2.0x", 2.0),
    ("3.0x", 3.0),
)

#: The index of the speed factor the selector starts at.
ANIMATION_SPEED_DEFAULT_INDEX = 2

#: The longest time step one animation tick may advance, in seconds.
#:
#: A stall of the window must not jump the foot across the whole path.
MAX_ANIMATION_STEP_S = 0.25


# --------------------------------------------------------------------------
# The wheel guard
# --------------------------------------------------------------------------


class WheelGuardFilter(QObject):
    """Keeps the mouse wheel away from an input that does not have the focus.

    A spin box, a combo box, and a slider all react to the mouse wheel.
    Inside a scrollable sidebar that is a trap: the user scrolls the panel
    and the value under the cursor changes by accident. The filter swallows
    the wheel event of an unfocused input and scrolls the enclosing panel
    instead.

    An input that the user has clicked into keeps its own wheel behaviour,
    because there the wheel is the expected way to change the value.
    """

    def __init__(self, parent: QObject | None = None) -> None:
        """Build the filter.

        Parameters
        ----------
        parent : QObject or None
            The owner of the filter.
        """
        super().__init__(parent)

    @staticmethod
    def _scroll_area(widget: QObject | None) -> QScrollArea | None:
        """The scroll area an input sits in.

        Parameters
        ----------
        widget : QObject or None
            The input the wheel was aimed at.

        Returns
        -------
        QScrollArea or None
            The enclosing scroll area, or None when there is none.
        """
        current = widget
        while current is not None:
            if isinstance(current, QScrollArea):
                return current
            current = current.parent()
        return None

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        """Filter one event.

        Parameters
        ----------
        obj : QObject
            The object the event was aimed at.
        event : QEvent
            The event.

        Returns
        -------
        bool
            True when the event was consumed, False when it may pass.
        """
        if event.type() != QEvent.Type.Wheel:
            return False
        if isinstance(obj, QWidget) and obj.hasFocus():
            # The user clicked into the input, so the wheel belongs to it.
            return False
        area = self._scroll_area(obj)
        if area is not None:
            bar = area.verticalScrollBar()
            delta = event.angleDelta().y()
            if delta:
                bar.setValue(bar.value() - delta)
        event.ignore()
        return True


def _safe_min(*values: float) -> float:
    """The smallest of the finite values, or NaN when there is none.

    Parameters
    ----------
    *values : float
        The candidates.

    Returns
    -------
    float
        The smallest finite candidate, or NaN when every candidate is
        undefined.
    """
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return float("nan")
    return float(min(finite))


# --------------------------------------------------------------------------
# Animation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AnimationFrame:
    """One pose of the mechanism along the evaluated path.

    Attributes
    ----------
    index : int
        Index of the sample in the report.
    progress : float
        Normalized arc length of the sample, from 0 to 1.
    q : (2,) float64
        The actuated angles in radians.
    q_deg : (2,) float64
        The same angles in degrees.
    knee_e, knee_f : (2,) float64
        The knee positions in mm.
    foot : (2,) float64
        The tracked foot position in mm.
    sigma_fk : int
        The tracked forward-kinematics branch label.
    valid : bool
        Whether the sample carried a tracked configuration.
    toe : np.ndarray or None
        The toe tip of the frame, in mm. None for a leg without a toe.
    """

    index: int
    progress: float
    q: np.ndarray
    q_deg: np.ndarray
    knee_e: np.ndarray
    knee_f: np.ndarray
    foot: np.ndarray
    sigma_fk: int
    valid: bool
    toe: np.ndarray | None = None


def build_animation_frames(
    params: MechanismParams,
    report: PathEvalReport,
) -> list[AnimationFrame]:
    """Build one animation frame per sample of an evaluated report.

    The frames follow the tracked forward-kinematics branch, so the drawn foot
    is the root the evaluator tracked rather than the mirror root.

    Parameters
    ----------
    params : MechanismParams
        Link dimensions of the evaluated design.
    report : PathEvalReport
        The evaluated report.

    Returns
    -------
    list[AnimationFrame]
        One frame per sample, in path order.
    """
    q = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(report.p, dtype=np.float64).reshape(-1, 2)
    sigma = np.asarray(report.sigma_fk, dtype=np.int8).reshape(-1)
    valid = np.asarray(report.valid, dtype=bool).reshape(-1)

    count = report.n_samples
    frames: list[AnimationFrame] = []
    for index in range(count):
        angles = q[index]
        knee_e = params.base_left + params.a * np.array(
            [np.cos(angles[0]), np.sin(angles[0])]
        )
        knee_f = params.base_right + params.a * np.array(
            [np.cos(angles[1]), np.sin(angles[1])]
        )
        foot = p[index]
        branch = int(sigma[index])
        if bool(valid[index]) and branch != 0:
            result = forward_kinematics(angles, params, branch=branch)
            if result.p is not None:
                foot = np.asarray(result.p, dtype=np.float64).reshape(2)
        frames.append(
            AnimationFrame(
                index=index,
                progress=float(index / max(count - 1, 1)),
                q=angles,
                q_deg=np.degrees(angles),
                knee_e=knee_e,
                knee_f=knee_f,
                foot=foot,
                sigma_fk=branch,
                valid=bool(valid[index]),
            )
        )
    return frames


def interpolate_frames(frames: list[AnimationFrame], phase: float) -> AnimationFrame:
    """Blend two neighbouring frames so the motion stays smooth.

    The joint angles are blended through their wrapped difference, so the
    motion never takes the short way round a branch cut.

    Parameters
    ----------
    frames : list[AnimationFrame]
        The frames to walk through.
    phase : float
        A position in ``[0, 1)`` along the whole sequence.

    Returns
    -------
    AnimationFrame
        The blended frame.

    Raises
    ------
    ValueError
        When the frame list is empty.
    """
    if not frames:
        raise ValueError("there are no frames to interpolate")

    count = len(frames)
    scaled = float(phase) * count
    lower = int(math.floor(scaled))
    fraction = scaled - lower
    first = frames[lower % count]
    second = frames[(lower + 1) % count]
    if not first.valid or not second.valid:
        return first

    difference = angle_diff(second.q, first.q)
    angles = first.q + fraction * difference
    toe = None
    if first.toe is not None and second.toe is not None:
        toe = first.toe + fraction * (second.toe - first.toe)
    return AnimationFrame(
        index=first.index,
        progress=first.progress + fraction * (second.progress - first.progress),
        q=angles,
        q_deg=np.degrees(angles),
        knee_e=first.knee_e + fraction * (second.knee_e - first.knee_e),
        knee_f=first.knee_f + fraction * (second.knee_f - first.knee_f),
        foot=first.foot + fraction * (second.foot - first.foot),
        sigma_fk=first.sigma_fk,
        valid=True,
        toe=toe,
    )


def foot_arc_length(frames: list[AnimationFrame]) -> np.ndarray:
    """The cumulative arc length of the foot trajectory, in mm.

    The distances are measured along the polyline of the tracked foot, so
    they hold for the mechanism and not only for the target path. A frame
    without a tracked configuration carries no distance, so it repeats the
    distance of the frame before it.

    Parameters
    ----------
    frames : list[AnimationFrame]
        The frames of the trajectory, in path order.

    Returns
    -------
    (N,) float64
        The distance from the first frame to every frame, in mm. The first
        entry is zero, and the last one is the total length.
    """
    distances = np.zeros(len(frames), dtype=np.float64)
    if not frames:
        return distances
    total = 0.0
    previous: np.ndarray | None = None
    for index, frame in enumerate(frames):
        if frame.valid:
            foot = np.asarray(frame.foot, dtype=np.float64).reshape(2)
            if previous is not None:
                total += float(np.hypot(*(foot - previous)))
            previous = foot
        distances[index] = total
    return distances


def frame_index_at_distance(distances: np.ndarray, distance_mm: float) -> float:
    """The fractional frame index at an arc-length position.

    The bracketing segment is found with ``np.searchsorted`` on the
    cumulative distances, so the position does not depend on how many
    samples the path was evaluated with.

    Parameters
    ----------
    distances : (N,) float64
        The cumulative arc length of the trajectory, in mm.
    distance_mm : float
        The wanted distance along the trajectory, in mm. It wraps around
        the end of the trajectory.

    Returns
    -------
    float
        The fractional index of the frame, from 0 to N - 1.
    """
    values = np.asarray(distances, dtype=np.float64).reshape(-1)
    count = int(values.size)
    if count < 2:
        return 0.0
    total = float(values[-1])
    if total <= 0.0:
        return 0.0
    position = float(distance_mm) % total
    index = int(np.searchsorted(values, position, side="right")) - 1
    index = min(max(index, 0), count - 2)
    span = float(values[index + 1] - values[index])
    if span <= 0.0:
        return float(index)
    fraction = (position - float(values[index])) / span
    return float(index) + min(max(fraction, 0.0), 1.0)


def interpolate_frames_at_distance(
    frames: list[AnimationFrame],
    distance_mm: float,
    distances: np.ndarray | None = None,
) -> AnimationFrame:
    """The pose at a physical distance along the trajectory.

    The two neighbouring frames are blended through their wrapped angle
    difference, so the motion never takes the short way round a branch
    cut of the tracked forward-kinematics branch.

    Parameters
    ----------
    frames : list[AnimationFrame]
        The frames to walk through.
    distance_mm : float
        The distance along the trajectory, in mm.
    distances : (N,) float64 or None
        The cumulative arc length of the trajectory. It is computed when it
        is not given.

    Returns
    -------
    AnimationFrame
        The blended frame.

    Raises
    ------
    ValueError
        When the frame list is empty.
    """
    if not frames:
        raise ValueError("there are no frames to interpolate")
    if distances is None:
        distances = foot_arc_length(frames)
    count = len(frames)
    index = frame_index_at_distance(distances, distance_mm)
    lower = int(math.floor(index))
    if not frames[lower].valid:
        # A frame without a tracked configuration carries no pose, so the
        # nearest frame that has one is shown instead.
        valid = [position for position, frame in enumerate(frames) if frame.valid]
        if not valid:
            return frames[lower]
        nearest = min(valid, key=lambda position: abs(position - lower))
        return frames[nearest]
    return interpolate_frames(frames, index / float(count))


@dataclass
class AnimationClock:
    """The playback clock of the animated motion.

    The clock walks the foot along the trajectory at a constant physical
    speed, so the same shape always plays at the same rate, no matter how
    many samples the evaluation produced and no matter how fine the
    ``sample spacing [mm]`` of the run was.

    Attributes
    ----------
    speed_mm_s : float
        The physical speed of the foot, in mm/s.
    distance_mm : float
        The distance along the trajectory the foot has covered, in mm.
    advanced_mm : float
        The total distance the foot has walked since the trajectory was
        loaded, in mm. It keeps counting when the trajectory wraps around.
    total_length_mm : float
        The total arc length of the trajectory, in mm.
    closed : bool
        True when the trajectory is a cycle.
    """

    speed_mm_s: float = DEFAULT_ANIMATION_SPEED_MM_S
    distance_mm: float = 0.0
    advanced_mm: float = 0.0
    total_length_mm: float = 0.0
    closed: bool = True

    def set_trajectory(self, frames: list[AnimationFrame], closed: bool) -> None:
        """Attach a trajectory to the clock and rewind it.

        Parameters
        ----------
        frames : list[AnimationFrame]
            The frames of the new trajectory.
        closed : bool
            True when the trajectory is a cycle.
        """
        distances = foot_arc_length(frames)
        self.total_length_mm = float(distances[-1]) if distances.size else 0.0
        self.closed = bool(closed)
        self.distance_mm = 0.0
        self.advanced_mm = 0.0

    def advance(self, dt: float) -> float:
        """Advance the clock by a time step.

        Parameters
        ----------
        dt : float
            The time step, in seconds.

        Returns
        -------
        float
            The new distance along the trajectory, in mm. A closed
            trajectory wraps around at its end, and an open one plays from
            the start again once it is done.
        """
        step = float(self.speed_mm_s) * max(float(dt), 0.0)
        self.advanced_mm += step
        self.distance_mm += step
        total = float(self.total_length_mm)
        if total > 0.0:
            self.distance_mm = math.fmod(self.distance_mm, total)
        return self.distance_mm

    @property
    def phase(self) -> float:
        """The normalized position along the trajectory, from 0 to 1."""
        total = float(self.total_length_mm)
        if total <= 0.0:
            return 0.0
        return (float(self.distance_mm) / total) % 1.0


def build_extended_animation_frames(
    params: ExtendedLinkParams,
    report: Any,
) -> list[AnimationFrame]:
    """Build one animation frame per sample of an extended report.

    The frames carry the toe tip of the leg, so the canvas can draw the
    rigid toe extension next to the five bars of the mechanism.

    Parameters
    ----------
    params : ExtendedLinkParams
        The link dimensions of the evaluated design.
    report : ExtendedReport
        The evaluated report.

    Returns
    -------
    list[AnimationFrame]
        One frame per sample, in path order.
    """
    q = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
    toe = np.asarray(report.toe, dtype=np.float64).reshape(-1, 2)
    sigma = np.asarray(report.sigma_fk, dtype=np.int8).reshape(-1)
    valid = np.asarray(report.valid, dtype=bool).reshape(-1)

    count = int(report.n_samples)
    frames: list[AnimationFrame] = []
    for index in range(count):
        angles = q[index]
        knee_e = params.base_left + params.a_l * np.array(
            [np.cos(angles[0]), np.sin(angles[0])]
        )
        knee_f = params.base_right + params.a_r * np.array(
            [np.cos(angles[1]), np.sin(angles[1])]
        )
        frames.append(
            AnimationFrame(
                index=index,
                progress=float(index / max(count - 1, 1)),
                q=angles,
                q_deg=np.degrees(angles),
                knee_e=knee_e,
                knee_f=knee_f,
                foot=np.asarray(report.p, dtype=np.float64)[index],
                sigma_fk=int(sigma[index]),
                valid=bool(valid[index]),
                toe=toe[index],
            )
        )
    return frames


# --------------------------------------------------------------------------
# Animation envelope
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AnimationEnvelope:
    """The bounding box of everything the animation draws, in mm.

    The envelope spans the base pivots, every knee and tracked foot of every
    valid frame, and the target path points. It is the box the animation axes
    are fitted to, so the mechanism never leaves the visible area.

    Attributes
    ----------
    x_min, x_max : float
        The horizontal bounds in mm.
    y_min, y_max : float
        The vertical bounds in mm.
    """

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def limits(self, margin: float = 0.15) -> tuple[float, float, float, float]:
        """The axis limits that show the whole envelope with a margin.

        Parameters
        ----------
        margin : float
            The fraction of the span added on every side.

        Returns
        -------
        tuple[float, float, float, float]
            The x minimum, x maximum, y minimum, and y maximum.
        """
        span_x = self.x_max - self.x_min
        span_y = self.y_max - self.y_min
        # A flat envelope still needs a visible window, so the pad never
        # collapses to nothing.
        pad_x = span_x * margin if span_x > 0.0 else max(abs(self.x_min), 1.0) * margin
        pad_y = span_y * margin if span_y > 0.0 else max(abs(self.y_min), 1.0) * margin
        return (
            self.x_min - pad_x,
            self.x_max + pad_x,
            self.y_min - pad_y,
            self.y_max + pad_y,
        )


def animation_envelope(
    frames: list[AnimationFrame],
    params: MechanismParams,
    target_points: np.ndarray | None = None,
    base_points: np.ndarray | None = None,
) -> AnimationEnvelope:
    """The bounding box of the mechanism over every valid frame.

    The box holds the two base pivots, both knees and the tracked foot of
    every valid frame, and the target path points. Invalid frames are skipped
    because their foot position is undefined.

    Parameters
    ----------
    frames : list[AnimationFrame]
        The frames of the trajectory.
    params : MechanismParams
        The link dimensions of the trajectory.
    target_points : (N, 2) float64 or None
        The target path points in mm.

    Returns
    -------
    AnimationEnvelope
        The bounding box of the whole trajectory.
    """
    bases = (
        np.vstack((params.base_left, params.base_right))
        if base_points is None
        else np.asarray(base_points, dtype=np.float64).reshape(-1, 2)
    )
    chunks = [np.asarray(point, dtype=np.float64) for point in bases]
    for frame in frames:
        if not frame.valid:
            continue
        chunks.append(np.asarray(frame.knee_e, dtype=np.float64))
        chunks.append(np.asarray(frame.knee_f, dtype=np.float64))
        chunks.append(np.asarray(frame.foot, dtype=np.float64))
    if target_points is not None:
        targets = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
        if targets.size:
            chunks.append(targets)

    points = np.concatenate(
        [np.asarray(chunk, dtype=np.float64).reshape(-1, 2) for chunk in chunks],
        axis=0,
    )
    finite = points[np.all(np.isfinite(points), axis=1)]
    if finite.size == 0:
        return AnimationEnvelope(0.0, 0.0, 0.0, 0.0)
    return AnimationEnvelope(
        x_min=float(np.min(finite[:, 0])),
        x_max=float(np.max(finite[:, 0])),
        y_min=float(np.min(finite[:, 1])),
        y_max=float(np.max(finite[:, 1])),
    )


# --------------------------------------------------------------------------
# Worker thread
# --------------------------------------------------------------------------


class OptimizeWorker(QObject):
    """Runs the search off the GUI thread.

    The worker owns no widgets. It reports the finished result through the
    ``finished`` signal and any failure through the ``failed`` signal.

    When a packaging box and a motor mount are supplied the worker runs the
    packaging-aware search, which keeps every tracked joint inside the safe
    envelope of the box. Otherwise it runs the plain dimensional search.
    """

    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(
        self,
        path: TaskPath,
        config: EvalConfig,
        seeds: tuple[int, ...],
        max_iterations: int,
        population_size: int,
        baseline: MechanismParams | None = None,
        box: PackagingBox | None = None,
        mount: MotorMount | None = None,
        allow_slide_b: bool = False,
        extended: bool = False,
        secondary_path: TaskPath | None = None,
        objective_mode: str = "size",
        symmetric: bool = True,
        ground_guard_enabled: bool = False,
        ground_clearance_mm: float = 0.0,
        baseline_extended: ExtendedLinkParams | None = None,
        all_three_goals: bool = False,
    ) -> None:
        super().__init__()
        self._path = path
        self._config = config
        self._seeds = tuple(int(seed) for seed in seeds)
        self._max_iterations = int(max_iterations)
        self._population_size = int(population_size)
        self._baseline = baseline
        self._box = box
        self._mount = mount
        self._allow_slide_b = bool(allow_slide_b)
        self._extended = bool(extended)
        self._secondary_path = secondary_path
        self._objective_mode = str(objective_mode)
        self._symmetric = bool(symmetric)
        self._ground_guard_enabled = bool(ground_guard_enabled)
        self._ground_clearance_mm = float(ground_clearance_mm)
        self._baseline_extended = baseline_extended
        self._all_three_goals = bool(all_three_goals)

    @Slot()
    def run(self) -> None:
        """Execute the search and publish its outcome."""
        try:
            if self._extended:
                def search(goal: str) -> ExtendedOptimizationResult:
                    return optimize_extended_design(
                        self._path,
                        self._config,
                        secondary_path=self._secondary_path,
                        box=self._box,
                        mount=self._mount,
                        objective_mode=goal,
                        symmetric=self._symmetric,
                        ground_guard_enabled=self._ground_guard_enabled,
                        ground_clearance_mm=self._ground_clearance_mm,
                        seeds=self._seeds,
                        max_iterations=self._max_iterations,
                        population_size=self._population_size,
                        baseline=self._baseline_extended,
                        check_tolerance=True,
                        allow_slide_b=self._allow_slide_b,
                    )

                if self._all_three_goals:
                    goal_results: dict[str, ExtendedOptimizationResult] = {}
                    for index, goal in enumerate(GOAL_ORDER, start=1):
                        self.progress.emit(
                            f"Optimizing {index}/3: {GOAL_LABELS[goal]}..."
                        )
                        goal_results[goal] = search(goal)
                    result = goal_results
                else:
                    result = search(self._objective_mode)
            elif self._box is not None and self._mount is not None:
                result = optimize_packaged_design(
                    self._path,
                    self._config,
                    self._box,
                    self._mount,
                    allow_slide_b=self._allow_slide_b,
                    seeds=self._seeds,
                    max_iterations=self._max_iterations,
                    population_size=self._population_size,
                    baseline=self._baseline,
                )
            else:
                result = optimize_design(
                    self._path,
                    self._config,
                    seeds=self._seeds,
                    max_iterations=self._max_iterations,
                    population_size=self._population_size,
                    baseline=self._baseline,
                )
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(result)


# --------------------------------------------------------------------------
# Window
# --------------------------------------------------------------------------


def _spin(
    minimum: float,
    maximum: float,
    value: float,
    decimals: int = 3,
    step: float = 1.0,
) -> QDoubleSpinBox:
    """Build a double spin box.

    Parameters
    ----------
    minimum, maximum : float
        The allowed range.
    value : float
        The initial value.
    decimals : int
        The number of decimals shown.
    step : float
        The single step.

    Returns
    -------
    QDoubleSpinBox
        The new spin box.
    """
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    return box


def _shrinkable(widget: QWidget, minimum_width: int = 0) -> QWidget:
    """Let a widget shrink inside the narrow sidebar column.

    The widget keeps an explicit minimum width, so a spin box still shows
    its up and down arrows and a button still shows its text, but it no
    longer stretches the form it lives in. Without this, the longest text
    of a single row pushed the inner form wider than the viewport of the
    scroll area, and the right edge of the controls was sliced off.

    Parameters
    ----------
    widget : QWidget
        The widget to shrink.
    minimum_width : int
        The width the widget never goes below, in px.

    Returns
    -------
    QWidget
        The same widget, ready for a narrow column.
    """
    widget.setMinimumWidth(int(minimum_width))
    policy = widget.sizePolicy()
    policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
    widget.setSizePolicy(policy)
    return widget


def _wrapped_label(text: str = "", *, bold: bool = False) -> QLabel:
    """Build a label that wraps its text instead of stretching the form.

    Parameters
    ----------
    text : str
        The text of the label.
    bold : bool
        True for a bold header.

    Returns
    -------
    QLabel
        The new label.
    """
    label = QLabel(text)
    label.setWordWrap(True)
    label.setAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
    )
    if bold:
        font = label.font()
        font.setBold(True)
        label.setFont(font)
    return _shrinkable(label, 0)


def _compact_combo(combo: QComboBox, characters: int = 16) -> QComboBox:
    """Keep a combo box inside the narrow sidebar column.

    The closed box shows a shortened caption, while the drop-down still
    lists every entry with its full text.

    Parameters
    ----------
    combo : QComboBox
        The combo box to shrink.
    characters : int
        The number of characters the closed box keeps room for.

    Returns
    -------
    QComboBox
        The same combo box, ready for a narrow column.
    """
    combo.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    combo.setMinimumContentsLength(int(characters))
    return _shrinkable(combo, combo.sizeHint().width())


def _sidebar_form(group: QWidget) -> QFormLayout:
    """Build the form layout of a sidebar group.

    The layout wraps a long label onto its own line instead of pushing the
    field to the right, and the fields may shrink, so the group never asks
    for more width than the scroll area can show.

    Parameters
    ----------
    group : QWidget
        The group the layout belongs to.

    Returns
    -------
    QFormLayout
        The new layout.
    """
    layout = QFormLayout(group)
    # Every field goes onto its own line, so a long label and a long value
    # can never push a control out of the column.
    layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
    layout.setLabelAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )
    layout.setFieldGrowthPolicy(
        QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
    )
    layout.setHorizontalSpacing(6)
    layout.setVerticalSpacing(4)
    # A tight frame keeps the group inside the narrow column.
    layout.setContentsMargins(6, 6, 6, 6)
    return layout


class MainWindow(QMainWindow):
    """The application window.

    The widgets carry stable attribute names so the whole surface of the
    application can be driven from a test without reaching into the layout.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Five-bar dimensional optimizer")
        self.resize(2000, 500)

        self._path: TaskPath = sample_paths()[0]
        self._path_b: TaskPath = STAIR_EXAMPLE
        self._path_closed: dict[str, bool] = {
            "A": bool(self._path.closed),
            "B": bool(self._path_b.closed),
        }
        self._preset_trajectories: dict[str, Any] = {"A": None, "B": None}
        self._analysis: Any = None
        self._analysis_params: Any = None
        self._result: OptimizationResult | None = None
        #: The last finished search, used by the compact feasibility summary.
        self._last_optimization_result: Any = None
        self._last_optimization_signature: tuple[float, ...] | None = None
        self._baseline_report: PathEvalReport | None = None
        self._thread: QThread | None = None
        self._worker: OptimizeWorker | None = None
        self._goal_results: dict[str, ExtendedOptimizationResult] = {}
        self._goal_animation: dict[str, tuple[Any, ...]] = {}
        self._applying_goal_result = False
        self._frames: list[AnimationFrame] = []
        self._phase = 0.0
        #: The cumulative arc length of the loaded trajectory, in mm.
        self._animation_distances: np.ndarray = np.zeros(0, dtype=np.float64)
        #: The playback clock, which walks the foot at a constant physical
        #: speed along the trajectory.
        self._animation_clock = AnimationClock()
        #: The wall clock reading of the last animation tick, in seconds.
        self._animation_last_tick: float | None = None

        #: The raw vertices of the drawn target path A, in box coordinates.
        self._raw_path_points: list[tuple[float, float]] = []
        #: The raw vertices of the drawn target path B, in box coordinates.
        self._raw_path_points_b: list[tuple[float, float]] = []
        #: The gait the canvas edits, "A" or "B".
        self._target_path: str = "A"
        #: The smoothing level applied to the drawn path, from 0 to 10.
        self._smooth_level: int = 0
        #: The verdict of the last packaged evaluation.
        self._packaged_report: PackagedReport | None = None
        #: The result of the last packaging-aware search.
        self._packaged_result: PackagedOptimizationResult | None = None
        #: True while the mechanism leaves the safe envelope of the box.
        self._out_of_box: bool = False
        #: The verdict of the last extended evaluation, when the advanced
        #: engine is in charge.
        self._extended_report: Any = None
        #: The robustness check of the current design.
        self._tolerance_report: Any = None
        #: The figures of the plot pages, reused from one refresh to the next.
        self._page_figures: dict[QWidget, Figure] = {}
        self._page_canvases: dict[QWidget, Any] = {}

        #: Directory the export buttons write into.
        self.export_directory: Path = Path.cwd()

        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(LIVE_UPDATE_INTERVAL_MS)
        self._live_timer.timeout.connect(self._on_live_update)

        # Essential view is the startup default. Every control is still built;
        # this switch only changes the visibility of the advanced rows.
        self.show_advanced_checkbox = QCheckBox("Show Advanced Settings")
        self.show_advanced_checkbox.setChecked(False)
        self.show_advanced_checkbox.setToolTip(
            "Show solver tuning, joint limits, toe, robustness, and raw status details"
        )
        self.show_advanced_checkbox.toggled.connect(self._on_show_advanced_toggled)

        self._build_task_panel()
        self._build_packaging_panel()
        self._build_canvas_panel()
        self._build_design_panel()
        self._build_advanced_panel()
        self._build_gait_preset_panel()
        self._build_bounds_panel()
        self._build_optimization_panel()
        self._build_robustness_panel()
        self._build_export_panel()
        self._build_plot_area()
        self._build_status_area()
        self._build_sidebar()
        self._assemble()
        self._apply_advanced_visibility()
        self._install_wheel_guards()
        self._sync_path_controls()
        self._apply_packaging_state()
        self._load_startup_animation()
        self._warm_up_plots()

    # -- construction -------------------------------------------------------

    def _build_task_panel(self) -> None:
        """Build the task panel: example picker, import, open/closed toggle."""
        group = QGroupBox("Task path")
        layout = _sidebar_form(group)

        self.path_combo = QComboBox()
        for path in sample_paths():
            self.path_combo.addItem(path.name, path)
        self.path_combo.currentIndexChanged.connect(self._on_example_changed)

        self.import_button = QPushButton("Import CSV...")
        self.import_button.clicked.connect(self._on_import_clicked)

        self.closed_check = QCheckBox("Closed path")
        self.closed_check.toggled.connect(self._on_closed_toggled)

        # The controls shrink with the column, but never below their own
        # caption, so the scroll area can never cut them off.
        _compact_combo(self.path_combo)
        _shrinkable(self.import_button, self.import_button.sizeHint().width())
        _shrinkable(self.closed_check, self.closed_check.sizeHint().width())

        layout.addRow("built-in example", self.path_combo)
        layout.addRow(self.import_button)
        layout.addRow(self.closed_check)
        self.task_group = group

    def _build_packaging_panel(self) -> None:
        """Build the packaging panel: the box, the clearance, and the motors."""
        group = QGroupBox("Packaging box")
        layout = _sidebar_form(group)

        self.packaging_check = QCheckBox("Packaging mode")
        self.packaging_check.toggled.connect(self._on_packaging_toggled)

        self.box_width_spin = _spin(10.0, 5000.0, 250.0, decimals=2, step=10.0)
        self.box_height_spin = _spin(10.0, 5000.0, 250.0, decimals=2, step=10.0)
        self.clearance_spin = _spin(0.0, 1000.0, 5.0, decimals=2, step=1.0)

        self.motor_a_x_spin = _spin(-5000.0, 5000.0, 65.0, decimals=2, step=1.0)
        self.motor_a_y_spin = _spin(-5000.0, 5000.0, 210.0, decimals=2, step=1.0)
        self.motor_b_x_spin = _spin(-5000.0, 5000.0, 185.0, decimals=2, step=1.0)
        self.motor_b_y_spin = _spin(-5000.0, 5000.0, 210.0, decimals=2, step=1.0)

        self.keep_horizontal_check = QCheckBox("Keep A-B horizontal")
        self.keep_horizontal_check.toggled.connect(self._on_keep_horizontal_toggled)
        self.slide_b_check = QCheckBox("Slide motor B")
        self.slide_b_check.setToolTip(
            "Let the optimizer slide motor B along the A-B axis while it searches."
        )
        self.slide_b_check.toggled.connect(self._on_slide_b_toggled)

        self.grid_label = _wrapped_label(self.current_box().grid_label)

        for spin in (
            self.box_width_spin,
            self.box_height_spin,
            self.clearance_spin,
            self.motor_a_x_spin,
            self.motor_a_y_spin,
            self.motor_b_x_spin,
            self.motor_b_y_spin,
        ):
            spin.valueChanged.connect(self._on_packaging_field_changed)

        # Every control keeps a minimum width, so the arrows of a spin box
        # and the caption of a check box stay inside the column.
        for spin in (
            self.box_width_spin,
            self.box_height_spin,
            self.clearance_spin,
            self.motor_a_x_spin,
            self.motor_a_y_spin,
            self.motor_b_x_spin,
            self.motor_b_y_spin,
        ):
            _shrinkable(spin, spin.sizeHint().width() + 12)
        for check in (
            self.packaging_check,
            self.keep_horizontal_check,
            self.slide_b_check,
        ):
            _shrinkable(check, check.sizeHint().width())

        layout.addRow(self.packaging_check)
        layout.addRow("box width [mm]", self.box_width_spin)
        layout.addRow("box height [mm]", self.box_height_spin)
        layout.addRow("wall clearance [mm]", self.clearance_spin)
        layout.addRow("motor A x [mm]", self.motor_a_x_spin)
        layout.addRow("motor A y [mm]", self.motor_a_y_spin)
        layout.addRow("motor B x [mm]", self.motor_b_x_spin)
        layout.addRow("motor B y [mm]", self.motor_b_y_spin)
        layout.addRow(self.keep_horizontal_check)
        layout.addRow(self.slide_b_check)
        # The grid note spans the whole column and wraps, so it never
        # stretches the form.
        layout.addRow(self.grid_label)
        self.packaging_group = group

    def _build_canvas_panel(self) -> None:
        """Build the canvas editor panel: the mode, the tools, and the smoothing."""
        group = QGroupBox("Canvas editor")
        layout = _sidebar_form(group)

        self.canvas_mode_combo = QComboBox()
        for label, mode in (
            ("View / Pan-Zoom", "view"),
            ("Place Motors (Drag A / B)", "motors"),
            ("Draw: Click Waypoints", "waypoints"),
            ("Draw: Freehand Drag", "freehand"),
            ("Move Path (Drag Curve)", "move"),
            ("Click 2 Points (Place A -> B)", "motor_pair"),
        ):
            self.canvas_mode_combo.addItem(label, mode)
        self.canvas_mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.undo_point_button = QPushButton("Undo Point")
        self.undo_point_button.clicked.connect(self._on_undo_point_clicked)
        self.clear_path_button = QPushButton("Clear Path")
        self.clear_path_button.clicked.connect(self._on_clear_path_clicked)

        self.smoothing_slider = QSlider(Qt.Horizontal)
        self.smoothing_slider.setRange(0, 10)
        self.smoothing_slider.setValue(0)
        self.smoothing_slider.setToolTip("Smoothing level of the drawn path")
        self.smoothing_slider.valueChanged.connect(self._on_smoothing_slider_changed)

        self.smoothing_spin = QSpinBox()
        self.smoothing_spin.setRange(0, 10)
        self.smoothing_spin.setValue(0)
        self.smoothing_spin.setToolTip("Smoothing level of the drawn path")
        self.smoothing_spin.valueChanged.connect(self._on_smoothing_spin_changed)

        self.target_path_combo = QComboBox()
        self.target_path_combo.addItem("Target path: A (Walk)", "A")
        self.target_path_combo.addItem("Target path: B (Stair)", "B")
        self.target_path_combo.currentIndexChanged.connect(self._on_target_path_changed)

        self.path_info_label = _wrapped_label("no drawn path")

        _compact_combo(self.canvas_mode_combo)
        _compact_combo(self.target_path_combo)
        _shrinkable(self.undo_point_button, self.undo_point_button.sizeHint().width())
        _shrinkable(self.clear_path_button, self.clear_path_button.sizeHint().width())
        _shrinkable(self.smoothing_slider, 90)
        _shrinkable(self.smoothing_spin, self.smoothing_spin.sizeHint().width() + 6)

        layout.addRow("mode", self.canvas_mode_combo)
        layout.addRow("target path", self.target_path_combo)
        layout.addRow(self.undo_point_button)
        layout.addRow(self.clear_path_button)
        layout.addRow("smoothing", self.smoothing_slider)
        layout.addRow("smoothing level", self.smoothing_spin)
        # The note about the drawn path spans the whole column and wraps.
        layout.addRow(self.path_info_label)
        self.canvas_group = group

    def _build_design_panel(self) -> None:
        """Build the design panel: links, mode, limits, thresholds, spacing."""
        group = QGroupBox("Design")
        layout = _sidebar_form(group)

        self.d_spin = _spin(1.0, 2000.0, 120.0)
        self.a_spin = _spin(1.0, 2000.0, 90.0)
        self.b_spin = _spin(1.0, 2000.0, 60.0)

        self.mode_combo = QComboBox()
        for mode in WORKING_MODES:
            self.mode_combo.addItem(MODE_NAMES[mode], mode)

        self.joint_limits_check = QCheckBox("Apply joint limits")
        self.joint_low_spin = _spin(-180.0, 180.0, -180.0, decimals=1, step=5.0)
        self.joint_high_spin = _spin(-180.0, 180.0, 180.0, decimals=1, step=5.0)
        self.joint_limits_check.toggled.connect(self._on_joint_limits_toggled)
        self.joint_low_spin.setEnabled(False)
        self.joint_high_spin.setEnabled(False)

        self.mu1_spin = _spin(0.0, 1.0, 0.05, decimals=4, step=0.01)
        self.mu2_spin = _spin(0.0, 1.0, 0.05, decimals=4, step=0.01)
        self.max_step_spin = _spin(
            0.1, 180.0, EvalConfig().max_step_deg, decimals=1, step=1.0
        )
        self.spacing_spin = _spin(0.1, 100.0, 5.0, decimals=3, step=1.0)

        # Every input of the design panel feeds the real-time update.
        for spin in (
            self.d_spin,
            self.a_spin,
            self.b_spin,
            self.joint_low_spin,
            self.joint_high_spin,
            self.mu1_spin,
            self.mu2_spin,
            self.max_step_spin,
            self.spacing_spin,
        ):
            spin.valueChanged.connect(self._on_advanced_field_changed)
        self.mode_combo.currentIndexChanged.connect(self._on_advanced_field_changed)

        for spin in (
            self.d_spin,
            self.a_spin,
            self.b_spin,
            self.joint_low_spin,
            self.joint_high_spin,
            self.mu1_spin,
            self.mu2_spin,
            self.max_step_spin,
            self.spacing_spin,
        ):
            _shrinkable(spin, spin.sizeHint().width() + 12)
        _compact_combo(self.mode_combo)
        _shrinkable(self.joint_limits_check, self.joint_limits_check.sizeHint().width())

        layout.addRow("d [mm]", self.d_spin)
        layout.addRow("a [mm]", self.a_spin)
        layout.addRow("b [mm]", self.b_spin)
        layout.addRow("working mode", self.mode_combo)
        layout.addRow("joint limits", self.joint_limits_check)
        layout.addRow("limit low [deg]", self.joint_low_spin)
        layout.addRow("limit high [deg]", self.joint_high_spin)
        layout.addRow("mu1 threshold", self.mu1_spin)
        layout.addRow("mu2 threshold", self.mu2_spin)
        layout.addRow("max step [deg]", self.max_step_spin)
        layout.addRow("sample spacing [mm]", self.spacing_spin)
        self.design_group = group

    def _build_advanced_panel(self) -> None:
        """Build the advanced leg panel: the asymmetric links and the toe."""
        group = QGroupBox("Advanced leg")
        layout = _sidebar_form(group)

        self.asymmetric_check = QCheckBox("Asymmetric links")
        self.asymmetric_check.toggled.connect(self._on_asymmetric_toggled)

        self.a_l_spin = _spin(1.0, 2000.0, 90.0)
        self.b_l_spin = _spin(1.0, 2000.0, 60.0)
        self.a_r_spin = _spin(1.0, 2000.0, 90.0)
        self.b_r_spin = _spin(1.0, 2000.0, 60.0)

        self.toe_length_spin = _spin(0.0, 500.0, 0.0, decimals=2, step=1.0)
        self.toe_angle_spin = _spin(-179.0, 180.0, 0.0, decimals=1, step=1.0)

        for spin in (
            self.a_l_spin,
            self.b_l_spin,
            self.a_r_spin,
            self.b_r_spin,
            self.toe_length_spin,
            self.toe_angle_spin,
        ):
            spin.valueChanged.connect(self._on_advanced_field_changed)

        for spin in (
            self.a_l_spin,
            self.b_l_spin,
            self.a_r_spin,
            self.b_r_spin,
            self.toe_length_spin,
            self.toe_angle_spin,
        ):
            _shrinkable(spin, spin.sizeHint().width() + 12)
        _shrinkable(self.asymmetric_check, self.asymmetric_check.sizeHint().width())

        layout.addRow(self.asymmetric_check)
        layout.addRow("a_L [mm]", self.a_l_spin)
        layout.addRow("b_L [mm]", self.b_l_spin)
        layout.addRow("a_R [mm]", self.a_r_spin)
        layout.addRow("b_R [mm]", self.b_r_spin)
        layout.addRow("toe length [mm]", self.toe_length_spin)
        layout.addRow("toe angle [deg]", self.toe_angle_spin)
        self.advanced_group = group

    def _build_gait_preset_panel(self) -> None:
        """Build the collapsible library inside the existing Box & Paths tab."""
        group = QGroupBox("Gait Preset Library")
        group.setCheckable(True)
        group.setChecked(True)
        outer = QVBoxLayout(group)
        outer.setContentsMargins(6, 6, 6, 6)
        content = QWidget()
        layout = _sidebar_form(content)
        layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(content)
        group.toggled.connect(content.setVisible)
        self.gait_preset_content = content

        self.gait_preset_combo = QComboBox()
        for spec in gait_preset_module.list_gait_presets():
            self.gait_preset_combo.addItem(spec.preset_id, spec.preset_id)
        self.gait_scale_combo = QComboBox()
        for label, mode in (
            ("Relative to H", "relative"),
            ("Absolute (mm)", "absolute"),
            ("Original Robot", "use_original_dimensions"),
        ):
            self.gait_scale_combo.addItem(label, mode)
        self.gait_box_fit_combo = QComboBox()
        for label, mode in (
            ("Auto-expand box to fit", "expand"),
            ("Scale path to fit box (explicit)", "scale"),
        ):
            self.gait_box_fit_combo.addItem(label, mode)
        self.gait_keep_h_check = QCheckBox("Keep current H")
        self.gait_keep_h_check.setChecked(False)
        self.gait_h_spin = _spin(1.0, 2000.0, 120.0, decimals=2)
        self.gait_riser_spin = _spin(1.0, 2000.0, 178.0, decimals=2)
        self.gait_tread_spin = _spin(1.0, 2000.0, 279.0, decimals=2)

        self.load_preset_a_button = QPushButton("Load as Path A")
        self.load_preset_a_button.clicked.connect(
            lambda: self.load_gait_preset("A")
        )
        self.load_preset_b_button = QPushButton("Load as Path B (Stair)")
        self.load_preset_b_button.clicked.connect(
            lambda: self.load_gait_preset("B")
        )
        self.export_preset_button = QPushButton("Export Preset CSVs...")
        self.export_preset_button.clicked.connect(self._on_export_preset_clicked)
        self.gait_preset_note = _wrapped_label("")
        self.gait_hip_warning_label = _wrapped_label("")
        self.gait_hip_warning_label.setStyleSheet(
            "background: #b91c1c; color: white; font-weight: bold; padding: 6px;"
        )
        self.gait_safe_h_button = QPushButton("Set Safe H Below Motors")
        self.gait_safe_h_button.clicked.connect(self._on_set_safe_gait_h_clicked)
        gait_warning_row = QHBoxLayout()
        gait_warning_row.addWidget(self.gait_hip_warning_label, 1)
        gait_warning_row.addWidget(self.gait_safe_h_button)
        self.gait_hip_warning_label.setVisible(False)
        self.gait_safe_h_button.setVisible(False)

        for widget in (
            self.gait_preset_combo,
            self.gait_scale_combo,
            self.gait_box_fit_combo,
            self.gait_keep_h_check,
            self.gait_h_spin,
            self.gait_riser_spin,
            self.gait_tread_spin,
            self.load_preset_a_button,
            self.load_preset_b_button,
            self.export_preset_button,
        ):
            _shrinkable(widget, widget.sizeHint().width())
        _compact_combo(self.gait_preset_combo)
        _compact_combo(self.gait_scale_combo)
        _compact_combo(self.gait_box_fit_combo)

        layout.addRow("preset", self.gait_preset_combo)
        layout.addRow("scale mode", self.gait_scale_combo)
        layout.addRow("Box fit (when Packaging ON)", self.gait_box_fit_combo)
        layout.addRow(self.gait_keep_h_check)
        layout.addRow("H [mm]", self.gait_h_spin)
        layout.addRow("Riser [mm]", self.gait_riser_spin)
        layout.addRow("Tread [mm]", self.gait_tread_spin)
        layout.addRow(self.load_preset_a_button)
        layout.addRow(self.load_preset_b_button)
        layout.addRow(self.export_preset_button)
        layout.addRow(self.gait_preset_note)
        layout.addRow(gait_warning_row)

        self.gait_preset_combo.currentIndexChanged.connect(
            self._on_gait_preset_selected
        )
        self.gait_scale_combo.currentIndexChanged.connect(
            self._on_gait_scale_selected
        )
        self.gait_h_spin.valueChanged.connect(self._on_gait_h_changed)
        self.gait_preset_group = group
        self._sync_gait_preset_controls(reset_dimensions=True)

    def _on_gait_preset_selected(self, _index: int = 0) -> None:
        spec = gait_preset_module.get_gait_preset(
            str(self.gait_preset_combo.currentData())
        )
        self.gait_scale_combo.blockSignals(True)
        self.gait_scale_combo.setCurrentIndex(
            max(0, self.gait_scale_combo.findData(spec.default_scale_mode))
        )
        self.gait_scale_combo.blockSignals(False)
        if not self.gait_keep_h_check.isChecked():
            self.gait_h_spin.blockSignals(True)
            self.gait_h_spin.setValue(float(spec.default_H_mm))
            self.gait_h_spin.blockSignals(False)
        self._sync_gait_preset_controls(reset_dimensions=True)

    def _on_gait_scale_selected(self, _index: int = 0) -> None:
        self._sync_gait_preset_controls(reset_dimensions=True)

    def _on_gait_h_changed(self, _value: float = 0.0) -> None:
        # Absolute terrain is deliberately not rewritten when H changes.
        if self.gait_scale_combo.currentData() == "relative":
            self._sync_gait_preset_controls(reset_dimensions=True)
        else:
            self._update_gait_hip_warning()

    def _sync_gait_preset_controls(self, reset_dimensions: bool = False) -> None:
        spec = gait_preset_module.get_gait_preset(
            str(self.gait_preset_combo.currentData())
        )
        stair = not spec.closed
        for spin in (self.gait_riser_spin, self.gait_tread_spin):
            spin.setEnabled(stair)
        if stair and reset_dimensions:
            mode = str(self.gait_scale_combo.currentData())
            reference = (
                spec.reference_H_mm
                if mode == "use_original_dimensions"
                else float(self.gait_h_spin.value())
            )
            if mode == "relative":
                riser = spec.normalized["riser_over_H"] * reference
                tread = spec.normalized["tread_over_H"] * reference
            else:
                dimensions = spec.absolute or {
                    "riser_mm": spec.normalized["riser_over_H"] * spec.reference_H_mm,
                    "tread_mm": spec.normalized["tread_over_H"] * spec.reference_H_mm,
                }
                riser = dimensions["riser_mm"]
                tread = dimensions["tread_mm"]
            for spin, value in (
                (self.gait_riser_spin, riser),
                (self.gait_tread_spin, tread),
            ):
                spin.blockSignals(True)
                spin.setValue(float(value))
                spin.blockSignals(False)
        self.gait_preset_note.setText(
            f"{spec.classification} · {spec.source_title}\n{spec.warning}"
        )
        self._apply_gait_preset_visibility()
        self._update_gait_hip_warning()

    def current_gait_preset_trajectory(self, x_center_mm: float | None = None):
        """Generate the selected preset once from the current library inputs."""
        preset_id = str(self.gait_preset_combo.currentData())
        spec = gait_preset_module.get_gait_preset(preset_id)
        mode = str(self.gait_scale_combo.currentData())
        center = (
            float(self.d_spin.value()) / 2.0
            if x_center_mm is None
            else float(x_center_mm)
        )
        overrides: dict[str, float] = {}
        if not spec.closed and mode == "absolute":
            overrides = {
                "riser_mm": float(self.gait_riser_spin.value()),
                "tread_mm": float(self.gait_tread_spin.value()),
            }
        return gait_preset_module.generate_preset_trajectory(
            preset_id,
            H_mm=float(self.gait_h_spin.value()),
            scale_mode=mode,
            n_samples=100,
            x_center_mm=center,
            **overrides,
        )

    def _update_gait_hip_warning(self) -> None:
        """Show when the selected preset reaches the chassis hip line."""
        trajectory = self.current_gait_preset_trajectory()
        max_y = float(np.max(trajectory.p_mm[:, 1]))
        unsafe = max_y >= 0.0
        self.gait_hip_warning_label.setVisible(unsafe)
        self.gait_safe_h_button.setVisible(unsafe)
        if unsafe:
            self.gait_hip_warning_label.setText(
                "Warning: Path rises above hip motors "
                f"(max y = {max_y:+.1f} mm). Increase H so the foot stays below the hips."
            )
        else:
            self.gait_hip_warning_label.setText("")

    def _on_set_safe_gait_h_clicked(self) -> None:
        """Put the selected preset 60 mm below the chassis hip line."""
        trajectory = self.current_gait_preset_trajectory()
        max_above_takeoff = (
            float(np.max(trajectory.p_mm[:, 1])) + float(trajectory.H_mm)
        )
        self.gait_h_spin.setValue(float(math.ceil(max_above_takeoff + 60.0)))
        self._update_gait_hip_warning()

    def _set_motor_mount_without_signals(self, mount: MotorMount) -> None:
        """Store a complete mount without starting four partial refreshes."""
        spins = (
            self.motor_a_x_spin,
            self.motor_a_y_spin,
            self.motor_b_x_spin,
            self.motor_b_y_spin,
        )
        for spin in spins:
            spin.blockSignals(True)
        self.motor_a_x_spin.setValue(float(mount.motor_a[0]))
        self.motor_a_y_spin.setValue(float(mount.motor_a[1]))
        self.motor_b_x_spin.setValue(float(mount.motor_b[0]))
        self.motor_b_y_spin.setValue(float(mount.motor_b[1]))
        for spin in spins:
            spin.blockSignals(False)

    def _expand_box_for_preset(self, path: TaskPath) -> tuple[TaskPath, str]:
        """Fit a preset and its mount by translation and box expansion only."""
        box = self.current_box()
        mount = self.current_mount()
        points = np.asarray(path.points, dtype=np.float64).reshape(-1, 2).copy()
        everything = np.vstack((points, mount.a, mount.b))
        margin = float(box.wall_clearance_mm) + PRESET_FIT_PADDING_MM
        shift = np.array(
            [
                max(0.0, margin - float(np.min(everything[:, 0]))),
                max(0.0, margin - float(np.min(everything[:, 1]))),
            ],
            dtype=np.float64,
        )
        if np.any(shift > 0.0):
            points += shift
            shifted = MotorMount(
                motor_a=tuple(mount.a + shift),
                motor_b=tuple(mount.b + shift),
            )
            self._set_motor_mount_without_signals(shifted)
            everything = np.vstack((points, shifted.a, shifted.b))
        width = max(
            float(box.width_mm),
            math.ceil((float(np.max(everything[:, 0])) + margin) / 10.0) * 10.0,
        )
        height = max(
            float(box.height_mm),
            math.ceil((float(np.max(everything[:, 1])) + margin) / 10.0) * 10.0,
        )
        for spin, value in (
            (self.box_width_spin, width),
            (self.box_height_spin, height),
        ):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)
        moved = TaskPath(points=points, name=path.name, closed=path.closed)
        changed = (
            bool(np.any(shift > 0.0))
            or width > float(box.width_mm)
            or height > float(box.height_mm)
        )
        message = f"Box auto-expanded to fit {path.name}" if changed else ""
        return moved, message

    def _scale_preset_to_box(self, path: TaskPath) -> tuple[TaskPath, str]:
        """Scale a preset about its centroid and center it in the safe box."""
        box = self.current_box()
        points = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
        margin = min(
            float(box.wall_clearance_mm) + PRESET_FIT_PADDING_MM,
            0.45 * min(float(box.width_mm), float(box.height_mm)),
        )
        low = np.array([margin, margin], dtype=np.float64)
        high = np.array(
            [float(box.width_mm) - margin, float(box.height_mm) - margin],
            dtype=np.float64,
        )
        available = np.maximum(high - low, 1e-9)
        span = np.maximum(np.max(points, axis=0) - np.min(points, axis=0), 0.0)
        ratios = [
            float(available[axis] / span[axis])
            for axis in (0, 1)
            if span[axis] > 1e-12
        ]
        scale = min([1.0, *ratios]) if ratios else 1.0
        scale = max(float(scale), 1e-9)
        centroid = np.mean(points, axis=0)
        scaled = centroid + scale * (points - centroid)
        bounds_center = 0.5 * (np.min(scaled, axis=0) + np.max(scaled, axis=0))
        scaled += 0.5 * (low + high) - bounds_center
        moved = TaskPath(points=scaled, name=path.name, closed=path.closed)
        message = (
            f"Path scaled by {scale:.3g}x to fit box "
            "(absolute dimensions scaled by user request)"
        )
        return moved, message

    def load_gait_preset(self, which: str = "A") -> TaskPath:
        """Load one fixed preset into Path A or B with its exact closure."""
        if which not in ("A", "B"):
            raise ValueError("which must be 'A' or 'B'")
        trajectory = self.current_gait_preset_trajectory()
        local_path = trajectory.to_task_path()
        mount = self.current_mount()
        if abs(mount.angle_rad) > 1e-9:
            # Ground and stairs are world geometry. Only their placement moves
            # with the motors; the chassis tilt must not rotate that geometry.
            placed = place_path_world(
                local_path.points, mount, x_center_mm=trajectory.x_center_mm
            )
        else:
            # Keep the established horizontal-mount path bit-for-bit compatible.
            placed = local_to_world(local_path.points, mount)
        path = TaskPath(points=placed, name=local_path.name, closed=local_path.closed)
        fit_message = ""
        if self.packaging_check.isChecked():
            if self.gait_box_fit_combo.currentData() == "scale":
                path, fit_message = self._scale_preset_to_box(path)
            else:
                path, fit_message = self._expand_box_for_preset(path)

        self._preset_trajectories[which] = trajectory
        self._path_closed[which] = trajectory.closed
        if which == "A":
            self._path = local_path
        else:
            self._path_b = local_path
            self.secondary_path_check.setChecked(True)

        raw = self._raw_for(which)
        raw.clear()
        raw.extend((float(x), float(y)) for x, y in np.asarray(path.points))
        self._target_path = which
        self.target_path_combo.blockSignals(True)
        self.target_path_combo.setCurrentIndex(
            max(0, self.target_path_combo.findData(which))
        )
        self.target_path_combo.blockSignals(False)
        self.closed_check.blockSignals(True)
        self.closed_check.setChecked(trajectory.closed)
        self.closed_check.blockSignals(False)
        self._invalidate_goal_results()
        self._sync_path_controls()
        self._refresh_drawn_path()
        self._after_packaging_change()
        self._request_live_update()
        message = (
            f"Loaded {trajectory.preset_id} into Path {which} "
            f"({'closed' if trajectory.closed else 'open'})."
        )
        if fit_message:
            message += " " + fit_message
        self.status_label.setText(message)
        return self.current_path()

    def export_gait_preset(self, directory: str | Path) -> tuple[Path, Path, Path]:
        """Write the optimizer, timed, and provenance files of one preset."""
        trajectory = self.current_gait_preset_trajectory()
        folder = Path(directory)
        stem = trajectory.preset_id
        return (
            gait_preset_module.export_preset_optimizer_csv(
                trajectory, folder / f"{stem}_optimizer.csv"
            ),
            gait_preset_module.export_preset_timed_csv(
                trajectory, folder / f"{stem}_timed.csv"
            ),
            gait_preset_module.export_preset_metadata_json(
                trajectory, folder / f"{stem}_meta.json"
            ),
        )

    def _on_export_preset_clicked(self) -> None:
        name = QFileDialog.getExistingDirectory(
            self, "Export gait preset", str(self.export_directory)
        )
        if not name:
            return
        try:
            written = self.export_gait_preset(name)
        except Exception as exc:  # noqa: BLE001 - report I/O at the GUI boundary
            self.status_label.setText(f"preset export failed: {exc}")
            return
        self.export_directory = Path(name)
        self.status_label.setText(
            "Wrote " + ", ".join(path.name for path in written)
        )

    def _build_robustness_panel(self) -> None:
        """Build the robustness panel: the ground guard, path B, and the goal."""
        group = QGroupBox("Robustness && Gait")
        layout = _sidebar_form(group)

        self.ground_guard_check = QCheckBox("Knee ground-strike guard")
        self.ground_guard_check.toggled.connect(self._on_robustness_toggled)

        self.ground_clearance_spin = _spin(0.0, 200.0, 0.0, decimals=2, step=1.0)
        self.ground_clearance_spin.valueChanged.connect(self._on_advanced_field_changed)

        self.secondary_path_check = QCheckBox("Enable path B (Stair)")
        self.secondary_path_check.setToolTip(
            "Check the design against the second gait as well."
        )
        self.secondary_path_check.toggled.connect(self._on_robustness_toggled)

        self.objective_combo = QComboBox()
        for label, value in (
            ("Minimize Size", "size"),
            ("Balanced", "balanced"),
            ("Maximize Robustness", "robust"),
        ):
            self.objective_combo.addItem(label, value)
        self.objective_combo.currentIndexChanged.connect(self._on_objective_changed)

        # The robustness readout is a stacked block: a compact header and a
        # wrapped value below it. A single line would stretch the form and
        # push the controls out of the scroll area.
        self.robustness_header = _wrapped_label("robustness", bold=True)
        self.tolerance_label = _wrapped_label("tolerance: not checked yet")

        self.tolerance_button = QPushButton("Check fabrication tolerance")
        self.tolerance_button.clicked.connect(self._on_tolerance_clicked)

        _shrinkable(self.ground_guard_check, self.ground_guard_check.sizeHint().width())
        _shrinkable(
            self.ground_clearance_spin,
            self.ground_clearance_spin.sizeHint().width() + 12,
        )
        _shrinkable(
            self.secondary_path_check,
            self.secondary_path_check.sizeHint().width(),
        )
        _compact_combo(self.objective_combo)
        _shrinkable(self.tolerance_button, self.tolerance_button.sizeHint().width())

        layout.addRow(self.ground_guard_check)
        layout.addRow("ground clearance [mm]", self.ground_clearance_spin)
        layout.addRow(self.secondary_path_check)
        layout.addRow("optimization goal", self.objective_combo)
        layout.addRow(self.tolerance_button)
        layout.addRow(self.robustness_header)
        layout.addRow(self.tolerance_label)
        self.robustness_group = group

    @staticmethod
    def _set_form_row_visible(field: QWidget, visible: bool) -> None:
        """Show or hide a form field and its generated label together."""
        field.setVisible(bool(visible))
        parent = field.parentWidget()
        layout = parent.layout() if parent is not None else None
        if isinstance(layout, QFormLayout):
            label = layout.labelForField(field)
            if label is not None:
                label.setVisible(bool(visible))

    def _apply_gait_preset_visibility(self) -> None:
        """Keep the preset workflow short without losing its stair inputs."""
        advanced = bool(self.show_advanced_checkbox.isChecked())
        spec = gait_preset_module.get_gait_preset(
            str(self.gait_preset_combo.currentData())
        )
        stair = not spec.closed

        for field in (
            self.gait_box_fit_combo,
            self.gait_keep_h_check,
            self.load_preset_b_button,
            self.export_preset_button,
        ):
            self._set_form_row_visible(field, advanced)
        self._set_form_row_visible(self.gait_scale_combo, advanced or stair)
        for spin in (self.gait_riser_spin, self.gait_tread_spin):
            self._set_form_row_visible(spin, advanced or stair)
        self.gait_preset_note.setVisible(advanced)

    def _on_show_advanced_toggled(self, _checked: bool) -> None:
        """Switch between Essential and Advanced without changing any value."""
        self._apply_advanced_visibility()

    def _apply_advanced_visibility(self) -> None:
        """Apply the Essential/Advanced split to existing Optimizer widgets."""
        advanced = bool(self.show_advanced_checkbox.isChecked())

        for field in (self.keep_horizontal_check, self.slide_b_check):
            self._set_form_row_visible(field, advanced)
        for field in (
            self.target_path_combo,
            self.smoothing_slider,
            self.smoothing_spin,
        ):
            self._set_form_row_visible(field, advanced)
        for field in (
            self.joint_limits_check,
            self.joint_low_spin,
            self.joint_high_spin,
        ):
            self._set_form_row_visible(field, advanced)

        self.advanced_group.setVisible(advanced)
        self.robustness_group.setVisible(advanced)

        for field in (
            self.seeds_spin,
            self.max_iter_spin,
            self.population_spin,
            self.baseline_d_spin,
            self.baseline_a_spin,
            self.baseline_b_spin,
            self.compare_button,
        ):
            self._set_form_row_visible(field, advanced)

        # The raw labels keep receiving text even while their group is hidden.
        self.status_group.setVisible(advanced)
        self._apply_gait_preset_visibility()

    def _build_sidebar(self) -> None:
        """Organise the left controls into three scrollable tabs.

        The controls used to be stacked in one column, which pushed the
        minimum height of the window to 1893 px. Three tabs, each in its own
        scroll area, keep the window inside a normal laptop screen.
        """
        self.sidebar_tabs = QTabWidget()
        self.sidebar_tabs.setDocumentMode(True)

        self.box_paths_page = self._scroll_page(
            [
                self.task_group,
                self.gait_preset_group,
                self.packaging_group,
                self.canvas_group,
            ]
        )
        self.linkage_page = self._scroll_page(
            [self.design_group, self.advanced_group, self.bounds_group]
        )
        self.optimize_page = self._scroll_page(
            [self.robustness_group, self.optimization_group, self.export_group]
        )

        # A doubled ampersand shows a plain ampersand. A single one would
        # be eaten by Qt as an Alt shortcut.
        self.sidebar_tabs.addTab(self.box_paths_page, "Box && Paths")
        self.sidebar_tabs.addTab(self.linkage_page, "Linkage && Toe")
        self.sidebar_tabs.addTab(self.optimize_page, "Optimize && Export")

    def _scroll_page(self, groups: list[QWidget]) -> QScrollArea:
        """Build a scroll area that holds a list of control groups.

        Parameters
        ----------
        groups : list[QWidget]
            The groups of the page.

        Returns
        -------
        QScrollArea
            The scroll area of the page.
        """
        container = QWidget()
        layout = QVBoxLayout(container)
        # The right margin leaves room for the vertical scrollbar, so it
        # never slices the up and down arrows of a spin box.
        layout.setContentsMargins(8, 8, 14, 8)
        layout.setSpacing(6)
        for group in groups:
            layout.addWidget(group)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumHeight(0)
        scroll.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding
        )
        return scroll

    def _install_wheel_guards(self) -> None:
        """Protect every input of the sidebar from the mouse wheel.

        The filter is installed on every spin box, combo box, and slider of
        the window, so the wheel scrolls the sidebar instead of changing a
        value the user never aimed at.
        """
        self._wheel_guard = WheelGuardFilter(self)
        for kind in (QAbstractSpinBox, QComboBox, QSlider):
            for widget in self.findChildren(kind):
                widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                widget.installEventFilter(self._wheel_guard)

    def _warm_up_plots(self) -> None:
        """Build the canvases of the plot pages once, before the first change.

        A live update then only has to redraw the figures, which keeps the
        response time short even for the very first change.
        """
        for page, size in (
            (self.mechanism_page, (6.0, 6.0)),
            (self.margins_page, (8.0, 6.0)),
            (self.violations_page, (7.0, 4.5)),
        ):
            figure = self._page_figures.get(page)
            if figure is None:
                figure = Figure(figsize=size)
                figure.add_subplot(111)
                self._page_figures[page] = figure
            self._show_figure(page, figure)

    def _build_bounds_panel(self) -> None:
        """Build the bounds panel: the editable search bounds of d, a, and b."""
        group = QGroupBox("Bounds")
        layout = _sidebar_form(group)

        self.d_min_spin = _spin(1.0, 2000.0, 60.0)
        self.d_max_spin = _spin(1.0, 2000.0, 260.0)
        self.a_min_spin = _spin(1.0, 2000.0, 40.0)
        self.a_max_spin = _spin(1.0, 2000.0, 200.0)
        self.b_min_spin = _spin(1.0, 2000.0, 20.0)
        self.b_max_spin = _spin(1.0, 2000.0, 120.0)

        for spin in (
            self.d_min_spin,
            self.d_max_spin,
            self.a_min_spin,
            self.a_max_spin,
            self.b_min_spin,
            self.b_max_spin,
        ):
            _shrinkable(spin, spin.sizeHint().width() + 12)

        layout.addRow("d lower [mm]", self.d_min_spin)
        layout.addRow("d upper [mm]", self.d_max_spin)
        layout.addRow("a lower [mm]", self.a_min_spin)
        layout.addRow("a upper [mm]", self.a_max_spin)
        layout.addRow("b lower [mm]", self.b_min_spin)
        layout.addRow("b upper [mm]", self.b_max_spin)
        self.bounds_group = group

    def _build_optimization_panel(self) -> None:
        """Build the optimization panel: the budget, the buttons, the baseline."""
        group = QGroupBox("Optimization")
        layout = _sidebar_form(group)

        self.seeds_spin = QSpinBox()
        self.seeds_spin.setRange(1, 64)
        self.seeds_spin.setValue(2)
        self.max_iter_spin = QSpinBox()
        self.max_iter_spin.setRange(1, 5000)
        self.max_iter_spin.setValue(30)
        self.population_spin = QSpinBox()
        self.population_spin.setRange(1, 200)
        self.population_spin.setValue(12)

        self.baseline_d_spin = _spin(1.0, 2000.0, 120.0)
        self.baseline_a_spin = _spin(1.0, 2000.0, 90.0)
        self.baseline_b_spin = _spin(1.0, 2000.0, 60.0)

        self.analyze_button = QPushButton("Analyze current design")
        self.analyze_button.clicked.connect(self._on_analyze_clicked)
        self.optimize_button = QPushButton("Optimize")
        self.optimize_button.clicked.connect(self._on_optimize_clicked)
        self.compare_button = QPushButton("Compare with baseline")
        self.compare_button.clicked.connect(self._on_compare_clicked)

        # The status of the search is a stacked block as well: a compact
        # header and a wrapped value that carries the verdict on its first
        # line and the numbers on its second one.
        self.optimize_status_header = _wrapped_label("status", bold=True)
        self.optimize_status = _wrapped_label("idle")

        for spin in (
            self.seeds_spin,
            self.max_iter_spin,
            self.population_spin,
            self.baseline_d_spin,
            self.baseline_a_spin,
            self.baseline_b_spin,
        ):
            _shrinkable(spin, spin.sizeHint().width() + 12)
        for button in (
            self.analyze_button,
            self.optimize_button,
            self.compare_button,
        ):
            _shrinkable(button, button.sizeHint().width())

        layout.addRow("seeds", self.seeds_spin)
        layout.addRow("generations", self.max_iter_spin)
        layout.addRow("population", self.population_spin)
        layout.addRow("baseline d [mm]", self.baseline_d_spin)
        layout.addRow("baseline a [mm]", self.baseline_a_spin)
        layout.addRow("baseline b [mm]", self.baseline_b_spin)
        layout.addRow(self.analyze_button)
        layout.addRow(self.optimize_button)
        layout.addRow(self.compare_button)
        layout.addRow(self.optimize_status_header)
        layout.addRow(self.optimize_status)
        self.optimization_group = group

    def _build_export_panel(self) -> None:
        """Build the export panel: the export buttons and the last written path."""
        group = QGroupBox("Export")
        layout = _sidebar_form(group)

        self.export_json_button = QPushButton("Export JSON")
        self.export_json_button.clicked.connect(self._on_export_json_clicked)
        self.export_csv_button = QPushButton("Export CSV")
        self.export_csv_button.clicked.connect(self._on_export_csv_clicked)

        # The path of the last export is a stacked block: a compact header
        # and a wrapped value below it. A single line would stretch the
        # form and push the buttons out of the scroll area.
        self.export_path_header = _wrapped_label("last written", bold=True)
        self.export_path_label = _wrapped_label("nothing written yet")
        #: The old name of the label, kept so the path can still be read.
        self.export_path_edit = self.export_path_label

        _shrinkable(self.export_json_button, self.export_json_button.sizeHint().width())
        _shrinkable(self.export_csv_button, self.export_csv_button.sizeHint().width())

        layout.addRow(self.export_json_button)
        layout.addRow(self.export_csv_button)
        layout.addRow(self.export_path_header)
        layout.addRow(self.export_path_label)
        self.export_group = group

    def _build_plot_area(self) -> None:
        """Build the tabbed plot area and the animation canvas."""
        self.plot_tabs = QTabWidget()
        self.mechanism_page = self._make_page()
        self.margins_page = self._make_page()
        self.violations_page = self._make_page()
        self.comparison_page = self._make_page()
        self.animation_page = self._make_page()

        self.plot_tabs.addTab(self.mechanism_page, "Mechanism")
        self.plot_tabs.addTab(self.margins_page, "Margins")
        self.plot_tabs.addTab(self.violations_page, "Violations")
        self.plot_tabs.addTab(self.comparison_page, "Comparison")
        self.plot_tabs.addTab(self.animation_page, "Animation")

        self.animation_view = _AnimationView(self.animation_page)
        self.animation_view.on_motor_dragged = self._on_motor_dragged
        self.animation_view.on_point_added = self._on_point_added
        self.animation_view.on_stroke_finished = self._on_stroke_finished
        self.animation_view.on_path_snapshot = self._on_path_snapshot
        self.animation_view.on_path_translated = self._on_path_translated
        self.animation_view.on_path_drag_finished = self._on_path_drag_finished
        self.animation_view.on_motor_pair_placed = self._on_motor_pair_placed
        self.animation_view.on_motor_pair_status = self._on_motor_pair_status
        self.animation_view.on_cancel_pending = self._on_cancel_pending

        # The comparison controls live beside (never on top of) the figure,
        # leaving the figure's own right margin free for its legend and card.
        page_layout = self.animation_page.layout()
        page_layout.removeWidget(self.animation_view.canvas)
        animation_body = QHBoxLayout()
        animation_body.addWidget(self.animation_view.canvas, 1)
        animation_body.addWidget(self._build_goal_comparison_panel(), 0)
        page_layout.insertLayout(1, animation_body)

        self.animation_button = QPushButton("Play / pause")
        self.animation_button.clicked.connect(self._on_animation_clicked)
        self.animation_fit_button = QPushButton("Fit / Reset View")
        self.animation_fit_button.clicked.connect(self._on_animation_fit_clicked)
        self.animation_speed_combo = QComboBox()
        for label, factor in ANIMATION_SPEED_FACTORS:
            self.animation_speed_combo.addItem(label, float(factor))
        self.animation_speed_combo.setCurrentIndex(ANIMATION_SPEED_DEFAULT_INDEX)
        self.animation_speed_combo.setToolTip(
            "Speed [0.25x .. 3.0x] of the animated foot"
        )
        self.animation_speed_combo.currentIndexChanged.connect(
            self._on_animation_speed_changed
        )
        self._on_animation_speed_changed(self.animation_speed_combo.currentIndex())
        self.animation_speed_label = QLabel("Speed")
        self.animation_speed_label.setToolTip(
            "Speed [0.25x .. 3.0x] of the animated foot"
        )
        self.animation_slider = QSlider(Qt.Horizontal)
        self.animation_slider.setRange(0, 1000)
        self.animation_slider.setToolTip("Scrub through the motion")
        self.animation_slider.valueChanged.connect(self._on_animation_slider_changed)

        controls = QHBoxLayout()
        controls.addWidget(self.animation_button)
        controls.addWidget(self.animation_speed_label)
        controls.addWidget(self.animation_speed_combo)
        controls.addWidget(self.animation_slider, 1)
        controls.addWidget(self.animation_fit_button)
        self.animation_page.layout().addLayout(controls)

        self.animation_timer = QTimer(self)
        self.animation_timer.setInterval(40)
        self.animation_timer.timeout.connect(self._on_animation_tick)

    def _build_goal_comparison_panel(self) -> QGroupBox:
        """Build the Animation tab's three-goal comparison controls."""
        group = QGroupBox("Compare Optimized Goals")
        group.setMinimumWidth(300)
        group.setMaximumWidth(340)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.goal_checkboxes: dict[str, QCheckBox] = {}
        for goal in GOAL_ORDER:
            check = QCheckBox(f"{GOAL_LABELS[goal]}\n  not run yet")
            check.setEnabled(False)
            check.toggled.connect(self._on_goal_overlay_toggled)
            self.goal_checkboxes[goal] = check
            setattr(self, f"goal_{goal}_check", check)
            layout.addWidget(check)

        self.active_goal_combo = QComboBox()
        for goal in GOAL_ORDER:
            self.active_goal_combo.addItem(GOAL_LABELS[goal], goal)
        self.active_goal_combo.setEnabled(False)
        self.active_goal_combo.currentIndexChanged.connect(self._on_active_goal_changed)
        layout.addWidget(QLabel("Active detail"))
        layout.addWidget(self.active_goal_combo)

        self.send_all_goals_button = QPushButton("Send All 3 to Leg Lab")
        self.send_all_goals_button.setEnabled(False)
        self.send_all_goals_button.clicked.connect(self._on_send_all_goals_clicked)
        layout.addWidget(self.send_all_goals_button)
        layout.addStretch(1)
        self.goal_comparison_group = group
        return group

    def _make_page(self) -> QWidget:
        """Build an empty tab page that can host a figure.

        Returns
        -------
        QWidget
            The page, with a vertical layout.
        """
        page = QWidget()
        page.setLayout(QVBoxLayout())
        return page

    def _build_status_area(self) -> None:
        """Build the compact demo summary and the detailed status labels."""
        summary = QGroupBox("Summary Output")
        summary.setStyleSheet(
            "QGroupBox { background-color: #f8fafc; border: 2px solid #0f172a; "
            "border-radius: 6px; margin-top: 8px; padding-top: 8px; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; "
            "padding: 0 4px; color: #0f172a; font-weight: bold; }"
        )
        summary_layout = QVBoxLayout(summary)
        summary_layout.setContentsMargins(8, 8, 8, 8)
        summary_layout.setSpacing(5)
        self.summary_link_lengths_label = _wrapped_label(
            "Link lengths: —", bold=True
        )
        self.summary_feasibility_label = _wrapped_label(
            "Feasibility verdict: NOT ANALYZED", bold=True
        )
        self.summary_margins_label = _wrapped_label(
            "Singularity margins: mu1 = —, mu2 = —", bold=True
        )
        self.summary_angles_label = _wrapped_label(
            "Hip angles: q1 = —, q2 = —", bold=True
        )
        self.summary_output_labels = (
            self.summary_link_lengths_label,
            self.summary_feasibility_label,
            self.summary_margins_label,
            self.summary_angles_label,
        )
        for label in self.summary_output_labels:
            summary_layout.addWidget(label)
        self.summary_output_group = summary
        #: Short aliases keep the four readouts convenient to drive in tests.
        self.summary_group = summary
        self.summary_links_label = self.summary_link_lengths_label

        self.status_label = QLabel("no analysis yet")
        self.objective_label = QLabel("")
        self.reasons_label = QLabel("")
        self.margin_label = QLabel("")
        self.angle_label = QLabel("")
        self.residual_label = QLabel("")
        self.packaging_label = QLabel("")

        group = QGroupBox("Status")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(6, 6, 6, 6)
        for label in (
            self.status_label,
            self.objective_label,
            self.reasons_label,
            self.margin_label,
            self.angle_label,
            self.residual_label,
            self.packaging_label,
        ):
            # The texts are long, so they wrap instead of being chopped.
            label.setWordWrap(True)
            layout.addWidget(label)
        self.status_group = group

    def _assemble(self) -> None:
        """Put the sidebar, the status labels, and the plot area together.

        The two panels live in a splitter, so the width of the sidebar can
        be dragged by the user. The sidebar never falls below 410 px,
        because the controls would not fit any more.

        The splitter itself is the first page of the top-level workspace
        tabs. The second page is the Robotic Leg Lab, which is a separate
        workspace and never shares a control with the optimizer.
        """
        central = QWidget()
        outer = QHBoxLayout(central)
        outer.setContentsMargins(4, 4, 4, 4)

        sidebar = QWidget()
        left = QVBoxLayout(sidebar)
        left.setContentsMargins(4, 4, 4, 4)
        # The view switch stays above the sub-tabs. The compact summary is
        # always visible; only the detailed Status group follows the switch.
        left.addWidget(self.show_advanced_checkbox, 0)
        # The tab widget takes the free height, the output cards only the
        # room they need, so no dead gray space is left in between.
        left.addWidget(self.sidebar_tabs, 1)
        left.addWidget(self.summary_output_group, 0)
        left.addWidget(self.status_group, 0)
        sidebar.setMinimumWidth(410)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(sidebar)
        self.splitter.addWidget(self.plot_tabs)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([435, 1150])

        # The Robotic Leg Lab is its own workspace. It reads the candidate of
        # the optimizer through one signal, so the two workspaces never share
        # a widget.
        self.leg_lab = LegLabWidget()
        self.leg_lab.optimizer_attached = True
        self.leg_lab.current_candidate_requested.connect(
            self._import_current_candidate
        )
        self.leg_lab.gait_to_optimizer_requested.connect(
            self._on_lab_gait_to_optimizer
        )
        self.leg_lab.optimizer_path_requested.connect(
            self._provide_optimizer_path_to_lab
        )

        self.motor_catalog_tab = MotorCatalogTab(self._motor_catalog_context)
        self.motor_catalog_tab.send_motor_to_lab.connect(
            self.leg_lab.apply_catalog_motor
        )
        self.motor_catalog_tab.send_motor_to_lab.connect(
            self._show_leg_lab_from_catalog
        )

        self.workspace_tabs = QTabWidget()
        self.workspace_tabs.addTab(self.splitter, "Optimizer")
        self.workspace_tabs.addTab(self.leg_lab, "Robotic Leg Lab")
        self.workspace_tabs.addTab(self.motor_catalog_tab, "Motor Catalog")
        self.workspace_tabs.currentChanged.connect(self._on_workspace_changed)

        outer.addWidget(self.workspace_tabs)
        self.setCentralWidget(central)

    # -- state --------------------------------------------------------------

    def _sync_path_controls(self) -> None:
        """Match the path controls to the path the window currently holds."""
        index = self.path_combo.findData(self._path)
        self.path_combo.blockSignals(True)
        if index >= 0:
            self.path_combo.setCurrentIndex(index)
        else:
            self.path_combo.addItem(self._path.name, self._path)
            self.path_combo.setCurrentIndex(self.path_combo.count() - 1)
        self.path_combo.blockSignals(False)
        self.closed_check.blockSignals(True)
        self.closed_check.setChecked(self._path_closed[self._target_path])
        self.closed_check.blockSignals(False)

    def current_box(self) -> PackagingBox:
        """The packaging box the window holds.

        Returns
        -------
        PackagingBox
            The box read from the three packaging inputs.
        """
        return PackagingBox(
            width_mm=float(self.box_width_spin.value()),
            height_mm=float(self.box_height_spin.value()),
            wall_clearance_mm=float(self.clearance_spin.value()),
        )

    def current_mount(self) -> MotorMount:
        """The chassis motor placement the window holds.

        Returns
        -------
        MotorMount
            The pivot A and pivot B read from the four motor inputs.
        """
        return MotorMount(
            motor_a=(
                float(self.motor_a_x_spin.value()),
                float(self.motor_a_y_spin.value()),
            ),
            motor_b=(
                float(self.motor_b_x_spin.value()),
                float(self.motor_b_y_spin.value()),
            ),
        )

    def current_params(self) -> MechanismParams:
        """The link dimensions the window holds.

        In packaging mode the chassis spacing comes from the motor placement
        inside the box, because the pivots have to sit where the user put
        them. The spacing input is therefore read only in that mode.

        Returns
        -------
        MechanismParams
            The design read from the three link inputs.
        """
        spacing = self.current_mount().distance
        return MechanismParams(
            d=spacing,
            a=float(self.a_spin.value()),
            b=float(self.b_spin.value()),
        )

    def current_baseline_params(self) -> MechanismParams:
        """The baseline link dimensions the window holds.

        Returns
        -------
        MechanismParams
            The baseline design read from the baseline inputs.
        """
        return MechanismParams(
            d=float(self.baseline_d_spin.value()),
            a=float(self.baseline_a_spin.value()),
            b=float(self.baseline_b_spin.value()),
        )

    def current_path(self) -> TaskPath:
        """The task path with the current open or closed choice.

        In packaging mode the path lives in box coordinates: a drawn path
        when the user drew one, and the built-in example placed inside the
        box otherwise. The gait the canvas edits decides which of the two
        paths this is.

        Returns
        -------
        TaskPath
            The selected path, reopened or closed as the toggle says.
        """
        return self._path_for(self._target_path)

    def current_secondary_path(self) -> TaskPath | None:
        """The second gait of the multi-gait mode.

        Returns
        -------
        TaskPath or None
            The other gait, when the secondary path is enabled, and None
            otherwise.
        """
        if not self.secondary_path_check.isChecked():
            return None
        return self._path_for("B" if self._target_path == "A" else "A")

    def _example_for(self, which: str) -> TaskPath:
        """The built-in example of one of the two gaits.

        Parameters
        ----------
        which : str
            The gait, "A" or "B".

        Returns
        -------
        TaskPath
            The built-in example of that gait.
        """
        return self._path_b if which == "B" else self._path

    def _raw_for(self, which: str) -> list[tuple[float, float]]:
        """The drawn vertices of one of the two gaits.

        Parameters
        ----------
        which : str
            The gait, "A" or "B".

        Returns
        -------
        list[tuple[float, float]]
            The raw vertices of that gait.
        """
        return self._raw_path_points_b if which == "B" else self._raw_path_points

    def _packaged_points_for(self, which: str, use_drawn: bool = True) -> np.ndarray:
        """The target of one of the two gaits, in box coordinates.

        Parameters
        ----------
        which : str
            The gait, "A" or "B".
        use_drawn : bool
            True to prefer the drawn vertices over the built-in example.

        Returns
        -------
        (N, 2) float64
            The target positions in box coordinates, in mm.
        """
        raw = self._raw_for(which) if use_drawn else []
        if raw:
            return smooth_path_points(
                np.asarray(raw, dtype=np.float64).reshape(-1, 2),
                self._smooth_level,
                closed=self._path_closed[which],
                box=(self.current_box() if self.packaging_check.isChecked() else None),
            )
        example = self._example_for(which)
        mount = self.current_mount()
        local = np.asarray(example.points, dtype=np.float64).reshape(-1, 2).copy()
        shift = 0.5 * (mount.distance - REFERENCE_BASE_SPACING_MM)
        local[:, 0] += shift
        return local_to_world(local, mount)

    def _path_for(self, which: str) -> TaskPath:
        """The target path of one of the two gaits.

        Parameters
        ----------
        which : str
            The gait, "A" or "B".

        Returns
        -------
        TaskPath
            The path, reopened or closed as the toggle says.
        """
        closed = self._path_closed[which]
        example = self._example_for(which)
        raw = self._raw_for(which)
        points = self._packaged_points_for(which)
        name = "drawn path" if raw else f"{example.name} (placed)"
        return TaskPath(points=points, name=name, closed=closed)

    @property
    def raw_path_points(self) -> tuple[tuple[float, float], ...]:
        """The raw vertices of the drawn path, in box coordinates.

        The vertices of the gait the canvas edits are returned, so the two
        gaits can be drawn one after the other.

        Returns
        -------
        tuple[tuple[float, float], ...]
            One (x, y) pair per vertex, in mm.
        """
        return tuple(self._raw_for(self._target_path))

    @property
    def out_of_box(self) -> bool:
        """True while the mechanism leaves the safe envelope of the box."""
        return bool(self._out_of_box)

    def packaged_target_points(self) -> np.ndarray:
        """The target path in box coordinates.

        A drawn path wins over the built-in example, and the drawn path is
        smoothed with the current level before it is used.

        Returns
        -------
        (N, 2) float64
            The target foot positions in box coordinates, in mm.
        """
        return self._packaged_points_for(self._target_path)

    def smoothed_path_points(self) -> np.ndarray:
        """The drawn path after the current smoothing level was applied.

        The raw vertices are never touched: the smoother always starts from
        them again, so moving the slider back to zero restores the original
        path exactly.

        Returns
        -------
        (N, 2) float64
            The smoothed vertices in box coordinates, in mm.
        """
        raw = np.asarray(self._raw_for(self._target_path), dtype=np.float64).reshape(-1, 2)
        if raw.shape[0] == 0:
            return raw
        return smooth_path_points(
            raw,
            self._smooth_level,
            closed=self._path_closed[self._target_path],
            box=(self.current_box() if self.packaging_check.isChecked() else None),
        )

    def packaged_example_points(self) -> np.ndarray:
        """The built-in example, placed inside the packaging box.

        The examples are authored for a chassis of
        :data:``REFERENCE_BASE_SPACING_MM`` mm, so they are re-centred on
        the chassis before they are placed at pivot A.

        Returns
        -------
        (N, 2) float64
            The example vertices in box coordinates, in mm.
        """
        return self._packaged_points_for(self._target_path, use_drawn=False)

    def current_config(self) -> EvalConfig:
        """The evaluation configuration the window holds.

        Returns
        -------
        EvalConfig
            The configuration built from the design and bounds panels.
        """
        joint_limits = None
        if self.joint_limits_check.isChecked():
            low = float(self.joint_low_spin.value())
            high = float(self.joint_high_spin.value())
            if not high > low:
                raise ValueError(
                    "the joint limit high value must be above the low value"
                )
            joint_limits = (math.radians(low), math.radians(high))
        return EvalConfig(
            mode=self.mode_combo.currentData(),
            d_bounds=(float(self.d_min_spin.value()), float(self.d_max_spin.value())),
            a_bounds=(float(self.a_min_spin.value()), float(self.a_max_spin.value())),
            b_bounds=(float(self.b_min_spin.value()), float(self.b_max_spin.value())),
            sample_spacing_mm=float(self.spacing_spin.value()),
            mu1_min=float(self.mu1_spin.value()),
            mu2_min=float(self.mu2_spin.value()),
            max_step_deg=float(self.max_step_spin.value()),
            joint_limits_rad=joint_limits,
        )

    # -- the advanced engine -------------------------------------------------

    def uses_extended_engine(self) -> bool:
        """True when the advanced engine is in charge of the evaluation.

        The advanced engine handles the asymmetric links, the rigid toe,
        the knee ground guard, and the dual gait. Without any of them the
        core evaluator is used, so the plain workflow stays exactly as it
        was.

        Returns
        -------
        bool
            True when the extended evaluation is needed.
        """
        return (
            bool(self.asymmetric_check.isChecked())
            or float(self.toe_length_spin.value()) > 0.0
            or bool(self.ground_guard_check.isChecked())
            or bool(self.secondary_path_check.isChecked())
        )

    def current_extended_params(self) -> ExtendedLinkParams:
        """The link dimensions the window holds, in the extended form.

        In packaging mode the chassis spacing comes from the motor
        placement, because the pivots have to sit where the user put them.

        Returns
        -------
        ExtendedLinkParams
            The design read from the design and the advanced leg panels.
        """
        spacing = self.current_mount().distance
        if self.asymmetric_check.isChecked():
            a_l = float(self.a_l_spin.value())
            b_l = float(self.b_l_spin.value())
            a_r = float(self.a_r_spin.value())
            b_r = float(self.b_r_spin.value())
        else:
            a_l = a_r = float(self.a_spin.value())
            b_l = b_r = float(self.b_spin.value())
        return ExtendedLinkParams(
            d=spacing,
            a_l=a_l,
            b_l=b_l,
            a_r=a_r,
            b_r=b_r,
            toe_length_mm=float(self.toe_length_spin.value()),
            toe_angle_deg=float(self.toe_angle_spin.value()),
        )

    def _import_current_candidate(self) -> None:
        """Hand the current optimizer design over to the Robotic Leg Lab.

        The candidate carries the current link dimensions and the current
        evaluation configuration. In packaging mode it also carries the
        current box and the current mount, as a pair: the two belong
        together, and a one-sided pair is not a valid placement.

        Returns
        -------
        None
            Nothing. The candidate shows up in the lab.
        """
        box: PackagingBox | None = None
        mount: MotorMount = self.current_mount()
        if self.packaging_check.isChecked():
            box = self.current_box()
        try:
            design = CandidateDesign(
                name="Optimizer (Auto-Synced)",
                params=self.current_extended_params(),
                eval_config=self.current_config(),
                mount=mount,
                box=box,
                source="optimizer auto-synced",
            )
        except ValueError as exc:
            self.status_label.setText(f"The candidate was refused: {exc}")
            return
        self.leg_lab.import_candidate(design)

    def _motor_catalog_context(self) -> dict[str, Any]:
        """Inject the Lab's current scenario without coupling the two tabs."""
        design = self.leg_lab.current_design()
        return {
            "design": design,
            "design_name": design.name,
            "eval_config": self.leg_lab.current_actuator_config(),
            "gait_config": self.leg_lab.current_gait_config(),
            "load_case": self.leg_lab.current_load_cases()[0],
            "mount": design.mount,
        }

    def _show_leg_lab_from_catalog(self, _entry: object) -> None:
        self.workspace_tabs.setCurrentIndex(1)

    def _on_workspace_changed(self, index: int) -> None:
        """Auto-sync the Optimizer in the Lab and refresh catalog context."""
        if int(index) == 1:
            self._import_current_candidate()
        elif int(index) == 2:
            self.motor_catalog_tab.refresh_context_summary()

    def _on_lab_gait_to_optimizer(self, path: TaskPath) -> None:
        """Load a Lab walking cycle into Path A and show the Optimizer."""
        local = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
        placed = local_to_world(local, self.current_mount())
        self._path = TaskPath(
            points=local,
            name="Leg Lab walking gait",
            closed=True,
        )
        self._path_closed["A"] = True
        self._preset_trajectories["A"] = None
        self._invalidate_goal_results()
        self._target_path = "A"
        self.target_path_combo.blockSignals(True)
        self.target_path_combo.setCurrentIndex(
            max(0, self.target_path_combo.findData("A"))
        )
        self.target_path_combo.blockSignals(False)
        self._raw_path_points = [(float(x), float(y)) for x, y in placed]
        self.closed_check.setChecked(True)
        self._sync_path_controls()
        self._refresh_drawn_path()
        self._after_packaging_change()
        self._request_live_update()
        self.workspace_tabs.setCurrentIndex(0)

    def _provide_optimizer_path_to_lab(self) -> None:
        """Return Path A to the Lab in chassis coordinates."""
        path = self._path_for("A")
        points = world_to_local(
            np.asarray(path.points, dtype=np.float64).reshape(-1, 2),
            self.current_mount(),
        )
        self.leg_lab.set_optimizer_path(
            TaskPath(points=points, name=path.name, closed=path.closed)
        )

    def _dimension_rows(self, report: Any) -> list[tuple[str, str, str]]:
        """The rows of the stationary dimension and robustness card.

        Parameters
        ----------
        report : Any
            The report of the current evaluation.

        Returns
        -------
        list[tuple[str, str, str]]
            The rows of the card.
        """
        params = self._analysis_params
        if params is None:
            return []
        margin = None
        source = self._extended_report if self._extended_report is not None else report
        if source is not None:
            margin = _safe_min(source.obs_mu1_min, source.obs_mu2_min)
        ratio = None
        if self._tolerance_report is not None:
            ratio = float(self._tolerance_report.tol_pass_ratio)
        return dimension_card_rows(
            params, worst_margin=margin, tolerance_ratio=ratio
        )

    def _update_dimension_card(self) -> None:
        """Refresh the stationary dimension and robustness card."""
        rows = self._dimension_rows(self._analysis)
        if rows:
            self.animation_view.set_dimension_card(rows)

    @staticmethod
    def _summary_design_signature(params: Any) -> tuple[float, ...]:
        """Identify the design an optimization verdict belongs to."""
        if isinstance(params, ExtendedLinkParams):
            return (
                float(params.d),
                float(params.a_l),
                float(params.b_l),
                float(params.a_r),
                float(params.b_r),
                float(params.toe_length_mm),
                float(params.toe_angle_deg),
            )
        return (float(params.d), float(params.a), float(params.b))

    def _update_summary_output(self, frame: AnimationFrame | None = None) -> None:
        """Refresh the four high-visibility lines from the current core state."""
        params = self._analysis_params
        if params is None:
            params = (
                self.current_extended_params()
                if self.asymmetric_check.isChecked()
                else self.current_params()
            )

        if isinstance(params, ExtendedLinkParams) and (
            self.asymmetric_check.isChecked() or not params.is_symmetric
        ):
            links = (
                f"Link lengths: d={params.d:.1f}, a_L={params.a_l:.1f}, "
                f"b_L={params.b_l:.1f}, a_R={params.a_r:.1f}, "
                f"b_R={params.b_r:.1f} mm"
            )
        else:
            if isinstance(params, ExtendedLinkParams):
                a, b = float(params.a_l), float(params.b_l)
            else:
                a, b = float(params.a), float(params.b)
            links = (
                f"Link lengths: d={float(params.d):.1f}, a={a:.1f}, b={b:.1f} mm "
                f"(L={2.0 * (a + b):.1f} mm)"
            )
        self.summary_link_lengths_label.setText(links)

        result = self._last_optimization_result
        if (
            result is not None
            and self._last_optimization_signature
            != self._summary_design_signature(params)
        ):
            # A verdict from an older design must not be attached to a new one.
            result = None
        if result is not None:
            found = bool(getattr(result, "found_feasible", False))
            verified = bool(getattr(result, "verified_feasible", False))
            if found and verified:
                verdict = "FEASIBLE (found & verified)"
                color = "#15803d"
            elif found:
                verdict = "FEASIBLE (found, not verified)"
                color = "#b45309"
            else:
                verdict = "INFEASIBLE (not found)"
                color = "#b91c1c"
        else:
            report = self._analysis
            if isinstance(params, ExtendedLinkParams) and self._extended_report is not None:
                report = self._extended_report
            elif self.packaging_check.isChecked() and self._packaged_report is not None:
                report = self._packaged_report
            feasible = getattr(report, "feasible", None)
            if feasible is None:
                verdict = "NOT ANALYZED"
                color = "#334155"
            elif bool(feasible):
                verdict = "FEASIBLE (analyzed)"
                color = "#15803d"
            else:
                verdict = "INFEASIBLE (analyzed)"
                color = "#b91c1c"
        self.summary_feasibility_label.setText(f"Feasibility verdict: {verdict}")
        self.summary_feasibility_label.setStyleSheet(f"color: {color};")

        margins = self._analysis
        if isinstance(params, ExtendedLinkParams) and self._extended_report is not None:
            margins = self._extended_report

        def margin_text(value: Any) -> str:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return "—"
            return f"{number:.3f}" if math.isfinite(number) else "—"

        mu1 = margin_text(getattr(margins, "obs_mu1_min", float("nan")))
        mu2 = margin_text(getattr(margins, "obs_mu2_min", float("nan")))
        self.summary_margins_label.setText(
            f"Singularity margins: mu1 = {mu1}, mu2 = {mu2}"
        )

        pose = frame if frame is not None else self.animation_view._last_frame
        angles: np.ndarray | None = None
        if pose is not None and pose.valid:
            candidate = np.asarray(pose.q_deg, dtype=np.float64).reshape(2)
            if np.all(np.isfinite(candidate)):
                angles = candidate
        if angles is not None:
            angle_text = (
                f"Hip angles: q1 = {angles[0]:.1f} deg, "
                f"q2 = {angles[1]:.1f} deg"
            )
        else:
            angle_text = "Hip angles: q1 = —, q2 = —"
        self.summary_angles_label.setText(angle_text)

    # -- actions ------------------------------------------------------------

    def analyze(self) -> Any:
        """Evaluate the current design and show the verdict.

        In packaging mode the design is evaluated inside the box and the
        envelope verdict decides whether an output may be shown at all.
        When an advanced feature is active the extended engine is used
        instead of the core evaluator.

        Returns
        -------
        PathEvalReport or ExtendedReport
            The report produced by the evaluator.
        """
        if self.uses_extended_engine():
            return self._analyze_extended()
        params = self.current_params()
        path = self.current_path()
        config = self.current_config()
        if self.packaging_check.isChecked():
            box = self.current_box()
            mount = self.current_mount()
            packaged = evaluate_packaged_design(
                params,
                path,
                config,
                box,
                mount,
                allow_slide_b=bool(self.slide_b_check.isChecked()),
            )
            report = packaged.report
            if report is None:
                raise ValueError("the packaged evaluation produced no report")
            self._packaged_report = packaged
            self._out_of_box = packaged.out_of_box
            self._analysis = report
            self._analysis_params = params
            self._show_packaged_report(packaged)
            self._update_dimension_card()
            self._refresh_plots(report, params, config)
            return report
        report = evaluate_design(params, self._chassis_path(), config)
        self._analysis = report
        self._analysis_params = params
        self._show_report(report, params)
        self._update_dimension_card()
        self._refresh_plots(report, params, config)
        return report

    def _analyze_extended(self) -> Any:
        """Evaluate the current design with the advanced engine.

        The design is checked against the target path, against the second
        gait when it is enabled, against the safe envelope of the box, and
        against the knee ground-strike guard.

        Returns
        -------
        ExtendedReport
            The report of the primary path.
        """
        params = self.current_extended_params()
        path = self.current_path()
        secondary = self.current_secondary_path()
        config = self.current_config()

        box = self.current_box() if self.packaging_check.isChecked() else None
        mount = self.current_mount()

        dual = evaluate_extended_design(
            params,
            path,
            config,
            secondary_path=secondary,
            box=box,
            mount=mount,
            ground_guard_enabled=bool(self.ground_guard_check.isChecked()),
            ground_clearance_mm=float(self.ground_clearance_spin.value()),
            allow_slide_b=bool(self.slide_b_check.isChecked()),
        )
        self._extended_report = dual
        self._analysis = dual.report_a
        self._analysis_params = params
        self._show_extended_report(dual)
        self._update_dimension_card()
        self._refresh_plots(dual.report_a, params, config)
        return dual.report_a

    def _show_extended_report(self, dual: Any) -> None:
        """Fill the status labels from an extended evaluation.

        Parameters
        ----------
        dual : ExtendedDualReport
            The verdict over every path.
        """
        report = dual.report_a
        reasons = (
            ", ".join(dual.rejection_reasons) if dual.rejection_reasons else "none"
        )
        verdict = "FEASIBLE" if dual.feasible else "INFEASIBLE"
        self.status_label.setText(
            f"{verdict} | objective {dual.objective:.3f} mm | "
            f"rejection reasons: {reasons}"
        )
        self.objective_label.setText(
            f"objective: {dual.objective:.3f} mm   (moving links "
            f"{dual.length:.3f} mm)"
        )
        self.reasons_label.setText(f"rejection reasons: {reasons}")
        self.margin_label.setText(
            f"observed margins: mu1 = {dual.obs_mu1_min:.6f}, "
            f"mu2 = {dual.obs_mu2_min:.6f}"
        )
        self.residual_label.setText(
            f"residuals [mm]: fk = {report.max_fk_residual:.3e}, "
            f"loop = {report.max_loop_residual:.3e}"
        )
        self.angle_label.setText(self._angle_text(report, None))
        packaging_text = ""
        if self.packaging_check.isChecked():
            box = self.current_box()
            packaging_text = (
                f"box: {box.width_mm:.1f} x {box.height_mm:.1f} mm, clearance "
                f"{box.wall_clearance_mm:.1f} mm | envelope overshoot "
                f"{float(dual.violations.get('envelope', 0.0)):.3f} mm | "
                f"ground overshoot "
                f"{float(dual.violations.get('ground', 0.0)):.3f} mm"
            )
        if dual.report_b is not None:
            packaging_text += f" | path B: {dual.report_b.path_name}"
        self.packaging_label.setText(packaging_text)

    def build_optimize_worker(self, all_three_goals: bool = False) -> OptimizeWorker:
        """Build the worker that carries out the search.

        The worker is built from the state of the window, so the wiring of
        the search lives in one place. Every combination of the toggles
        ends up in exactly one of the three search engines.

        Returns
        -------
        OptimizeWorker
            The worker, ready to be moved into a thread.
        """
        path = self.current_path()
        config = self.current_config()
        baseline = self.current_baseline_params()

        box: PackagingBox | None = None
        mount: MotorMount = self.current_mount()
        if self.packaging_check.isChecked():
            box = self.current_box()

        # The advanced engine works on the extended design, so the baseline
        # has to be handed over in the same shape.
        baseline_extended = None
        if self.uses_extended_engine() or all_three_goals:
            baseline_extended = ExtendedLinkParams(
                d=baseline.d,
                a_l=baseline.a,
                b_l=baseline.b,
                a_r=baseline.a,
                b_r=baseline.b,
                toe_length_mm=float(self.toe_length_spin.value()),
                toe_angle_deg=float(self.toe_angle_spin.value()),
            )

        worker = OptimizeWorker(
            path,
            config,
            seeds=tuple(range(self.seeds_spin.value())),
            max_iterations=self.max_iter_spin.value(),
            population_size=self.population_spin.value(),
            baseline=baseline,
            box=box,
            mount=mount,
            allow_slide_b=bool(self.slide_b_check.isChecked()),
            # A mount is always active, including when the box is disabled.
            # The extended engine honors that rigid frame in either case.
            extended=True,
            secondary_path=self.current_secondary_path(),
            objective_mode=str(self.objective_combo.currentData()),
            symmetric=not bool(self.asymmetric_check.isChecked()),
            ground_guard_enabled=bool(self.ground_guard_check.isChecked()),
            ground_clearance_mm=float(self.ground_clearance_spin.value()),
            baseline_extended=baseline_extended,
            all_three_goals=bool(all_three_goals),
        )
        return worker

    def optimize(self) -> None:
        """Start the search in the background thread."""
        if self._thread is not None:
            return
        self._invalidate_goal_results()
        worker = self.build_optimize_worker(all_three_goals=True)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self.optimize_status.setText)
        worker.finished.connect(self._on_optimize_finished)
        worker.failed.connect(self._on_optimize_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)

        self._thread = thread
        self._worker = worker
        self.optimize_button.setEnabled(False)
        self.optimize_status.setText("optimizing ...")
        thread.start()

    def export_json(self) -> Path:
        """Write the current result as JSON.

        Returns
        -------
        Path
            The file that was written.
        """
        result = self._export_result()
        target = self.export_directory / f"{self._path.name}-design.json"
        box: PackagingBox | None = None
        mount: MotorMount | None = None
        if self.packaging_check.isChecked():
            box = self.current_box()
            mount = self.current_mount()
        written = export_json(
            result,
            target,
            box=box,
            mount=mount,
            packaged_report=self._packaged_report,
            extended_report=self._extended_report,
            tolerance_report=self._tolerance_report,
        )
        self.export_path_edit.setText(str(written))
        return written

    def export_csv(self) -> Path:
        """Write the current result as CSV.

        Returns
        -------
        Path
            The file that was written.
        """
        result = self._export_result()
        target = self.export_directory / f"{self._path.name}-motion.csv"
        written = export_csv(result, target)
        self.export_path_edit.setText(str(written))
        return written

    def load_csv(self, path: str | Path, closed: bool = False) -> TaskPath:
        """Import a CSV task path into the window.

        Parameters
        ----------
        path : str or Path
            The CSV file.
        closed : bool
            True to treat the imported path as cyclic.

        Returns
        -------
        TaskPath
            The imported path.
        """
        task_path = load_path(path)
        if closed:
            task_path = TaskPath(
                points=np.asarray(task_path.points, dtype=np.float64),
                name=task_path.name,
                closed=True,
            )
        self._path = task_path
        self._path_closed["A"] = bool(task_path.closed)
        self._preset_trajectories["A"] = None
        self._raw_path_points = []
        self._invalidate_goal_results()
        self._sync_path_controls()
        return task_path

    # -- helpers ------------------------------------------------------------

    def showEvent(self, event: Any) -> None:
        """Apply the initial splitter sizes once the window has its size.

        The splitter can only hand out real sizes once it knows how wide it
        is, so the sidebar is given its 435 px at that moment.

        Parameters
        ----------
        event : Any
            The show event.
        """
        super().showEvent(event)
        self._apply_initial_splitter_sizes()

    def _apply_initial_splitter_sizes(self) -> None:
        """Give the sidebar its initial width and the rest to the plots."""
        total = int(self.splitter.width())
        if total <= 600:
            return
        width = max(435, int(self.splitter.widget(0).minimumWidth()))
        width = min(width, total - 200)
        self.splitter.setSizes([width, total - width])

    def closeEvent(self, event: Any) -> None:
        """Stop the animation and the background search before closing.

        Parameters
        ----------
        event : Any
            The close event.
        """
        self.animation_timer.stop()
        self.leg_lab.animation_timer.stop()
        self._live_timer.stop()
        self.leg_lab.stop_comparison()
        self.motor_catalog_tab.stop_evaluation()
        thread = self._thread
        if thread is not None:
            thread.quit()
            if not thread.wait(10000):
                # The search is still running. Detach the thread so it is not
                # destroyed together with the window.
                thread.setParent(None)
        super().closeEvent(event)

    def _export_result(self) -> OptimizationResult:
        """The result the export buttons write.

        Returns
        -------
        OptimizationResult
            The finished optimization result, or a result carrying the
            current analysis when no search has run yet.
        """
        if self._result is not None:
            return self._result
        if self._analysis is None:
            self.analyze()
        report = self._analysis
        params = self._analysis_params
        assert report is not None and params is not None
        return OptimizationResult(
            success=bool(report.feasible),
            found_feasible=bool(report.feasible),
            verified_feasible=bool(report.feasible),
            x=params.as_array(),
            objective=float(report.objective),
            report=report,
            verified_report=report,
            n_evaluations=1,
            runtime_s=0.0,
            seeds=np.zeros(0, dtype=np.int64),
            seed_best_x=np.zeros((0, 3), dtype=np.float64),
            seed_best_objective=np.zeros(0, dtype=np.float64),
            seed_feasible=np.zeros(0, dtype=bool),
        )

    def _show_report(self, report: PathEvalReport, params: MechanismParams) -> None:
        """Fill the status labels from a report.

        Parameters
        ----------
        report : PathEvalReport
            The report to show.
        params : MechanismParams
            The design the report belongs to.
        """
        reasons = (
            ", ".join(report.rejection_reasons) if report.rejection_reasons else "none"
        )
        verdict = "FEASIBLE" if report.feasible else "INFEASIBLE"
        self.status_label.setText(
            f"{verdict} | objective {report.objective:.3f} mm | "
            f"rejection reasons: {reasons}"
        )
        self.objective_label.setText(
            f"objective: {report.objective:.3f} mm   (moving links 2a+2b = "
            f"{report.length:.3f} mm)"
        )
        self.reasons_label.setText(f"rejection reasons: {reasons}")
        self.margin_label.setText(
            f"observed margins: mu1 = {report.obs_mu1_min:.6f}, "
            f"mu2 = {report.obs_mu2_min:.6f}"
        )
        self.residual_label.setText(
            f"residuals [mm]: fk = {report.max_fk_residual:.3e}, "
            f"loop = {report.max_loop_residual:.3e}"
        )
        self.angle_label.setText(self._angle_text(report, params))

    def _show_packaged_report(self, packaged: PackagedReport) -> None:
        """Fill the status labels from a packaged report.

        A design that leaves the safe envelope has no valid output, so the
        banner names the failure and the summary numbers are cleared.

        Parameters
        ----------
        packaged : PackagedReport
            The report to show.
        """
        reasons = (
            ", ".join(packaged.rejection_reasons)
            if packaged.rejection_reasons
            else "none"
        )
        self.reasons_label.setText(f"rejection reasons: {reasons}")
        if packaged.out_of_box:
            self.status_label.setText(OUT_OF_BOX_MESSAGE)
            self.objective_label.setText("")
        else:
            verdict = "FEASIBLE" if packaged.feasible else "INFEASIBLE"
            self.status_label.setText(
                f"{verdict} (IN BOX) | objective {packaged.objective:.3f} mm | "
                f"rejection reasons: {reasons}"
            )
            self.objective_label.setText(
                f"objective: {packaged.objective:.3f} mm   (moving links 2a+2b = "
                f"{packaged.length:.3f} mm)"
            )
        box = packaged.box
        text = (
            f"box: {box.width_mm:.1f} x {box.height_mm:.1f} mm, clearance "
            f"{box.wall_clearance_mm:.1f} mm | safe [{box.x_min:.1f}, {box.x_max:.1f}] x "
            f"[{box.y_min:.1f}, {box.y_max:.1f}] | envelope overshoot "
            f"{packaged.envelope_violation:.3f} mm"
        )
        if self.slide_b_check.isChecked():
            low, high = slide_bounds(packaged.mount, box)
            text += f" | slide range d [{low:.1f}, {high:.1f}] mm"
        self.packaging_label.setText(text)
        self.animation_view.set_violations(
            packaged.violating_points(), packaged.out_of_box
        )

    def _update_packaging_verdict(self) -> None:
        """Re-evaluate the packaged design and refresh the verdict.

        The evaluation is cheap, so it runs after every change of the box,
        the motors, or the drawn path. That keeps the banner honest while
        the user drags a motor across the canvas.
        """
        try:
            params = self.current_params()
            path = self.current_path()
            config = self.current_config()
            box = self.current_box()
            mount = self.current_mount()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(
                f"packaging failed: {type(exc).__name__}: {exc}"
            )
            return
        packaged = evaluate_packaged_design(
            params,
            path,
            config,
            box,
            mount,
            allow_slide_b=bool(self.slide_b_check.isChecked()),
        )
        self._packaged_report = packaged
        self._out_of_box = packaged.out_of_box
        self._show_packaged_report(packaged)
        self._update_summary_output()

    def _apply_packaging_state(self) -> None:
        """Push the box, the motors, and the drawn path into the canvas."""
        active = bool(self.packaging_check.isChecked())
        box = self.current_box()
        mount = self.current_mount()
        self.grid_label.setText(box.grid_label)
        self.animation_view.mode = str(self.canvas_mode_combo.currentData())
        rebuilt = self.animation_view.set_packaging(box if active else None, mount)
        self.d_spin.setEnabled(False)
        self.d_spin.setToolTip("the chassis spacing follows the motor placement")
        self.d_spin.blockSignals(True)
        self.d_spin.setValue(mount.distance)
        self.d_spin.blockSignals(False)
        self._refresh_drawn_path()
        if rebuilt:
            # The box changed, so the view is fitted to it again. A pan or a
            # zoom survives a change of the motors.
            self.animation_view.fit_view()

    def _after_packaging_change(self) -> None:
        """React to a change of the box, the motors, or the drawn path."""
        self._apply_packaging_state()
        if self.packaging_check.isChecked():
            self._update_packaging_verdict()

    def _refresh_drawn_path(self) -> None:
        """Draw the raw vertices and the smoothed path of the drawn path."""
        raw = np.asarray(self._raw_for(self._target_path), dtype=np.float64).reshape(-1, 2)
        if raw.shape[0]:
            self.path_info_label.setText(
                f"{raw.shape[0]} raw points | smoothing level {self._smooth_level}"
            )
        else:
            self.path_info_label.setText("no drawn path")
        self.animation_view.set_drawn_path(raw, self.smoothed_path_points())

    def _angle_text(self, report: Any, params: Any) -> str:
        """The joint angles of a report, in degrees.

        Parameters
        ----------
        report : PathEvalReport
            The report to read.
        params : MechanismParams
            The design the report belongs to.

        Returns
        -------
        str
            The text shown in the angle label.
        """
        valid = np.asarray(report.valid, dtype=bool).reshape(-1)
        where = np.flatnonzero(valid)
        if where.size == 0:
            return "joint angles [deg]: no valid sample"
        angles = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)[int(where[0])]
        return (
            f"joint angles [deg]: q1 = {math.degrees(float(angles[0])):.3f}, "
            f"q2 = {math.degrees(float(angles[1])):.3f}"
        )

    def _refresh_plots(
        self,
        report: PathEvalReport,
        params: MechanismParams,
        config: EvalConfig,
    ) -> None:
        """Redraw the diagnostic figures.

        Parameters
        ----------
        report : PathEvalReport
            The report to draw.
        params : MechanismParams
            The design the report belongs to.
        config : EvalConfig
            The configuration the report was produced with.
        """
        if isinstance(params, ExtendedLinkParams):
            self._refresh_extended_plots(report, params, config)
            return
        valid = np.asarray(report.valid, dtype=bool).reshape(-1)
        where = np.flatnonzero(valid)
        index = int(where[0]) if where.size else 0
        angles = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
        foot = np.asarray(report.p, dtype=np.float64).reshape(-1, 2)
        if angles.size:
            mechanism = plot_mechanism(
                params,
                angles[index],
                foot[index],
                self._chassis_path(),
                figure=self._page_figures.get(self.mechanism_page),
            )
        else:
            mechanism = plot_mechanism(
                params,
                np.zeros(2),
                1,
                self._chassis_path(),
                figure=self._page_figures.get(self.mechanism_page),
            )
        self._draw_stair_context(mechanism.axes[0])
        self._page_figures[self.mechanism_page] = mechanism
        self._show_figure(self.mechanism_page, mechanism)

        margins = plot_margins(
            report, config, figure=self._page_figures.get(self.margins_page)
        )
        self._page_figures[self.margins_page] = margins
        self._show_figure(self.margins_page, margins)

        penalties = plot_penalties(
            report, figure=self._page_figures.get(self.violations_page)
        )
        self._page_figures[self.violations_page] = penalties
        self._show_figure(self.violations_page, penalties)

        self._load_animation(params, report)

    def _refresh_extended_plots(
        self,
        report: Any,
        params: ExtendedLinkParams,
        config: EvalConfig,
    ) -> None:
        """Redraw the figures of an extended evaluation.

        Parameters
        ----------
        report : ExtendedReport
            The report to draw.
        params : ExtendedLinkParams
            The design the report belongs to.
        config : EvalConfig
            The configuration the report was produced with.
        """
        valid = np.asarray(report.valid, dtype=bool).reshape(-1)
        where = np.flatnonzero(valid)
        index = int(where[0]) if where.size else 0
        angles = np.asarray(report.q, dtype=np.float64).reshape(-1, 2)
        toe = np.asarray(report.toe, dtype=np.float64).reshape(-1, 2)

        other = "B" if self._target_path == "A" else "A"
        packaging = bool(self.packaging_check.isChecked())
        box = self.current_box() if packaging else None
        mount = self.current_mount()
        target = self._path_for(self._target_path)
        secondary = (
            self._path_for(other)
            if self.secondary_path_check.isChecked()
            else None
        )

        rows = self._dimension_rows(report)
        mechanism = plot_extended_mechanism(
            params,
            angles[index] if angles.size else np.zeros(2),
            toe[index] if toe.size else 1,
            target,
            secondary,
            box,
            mount,
            figure=self._page_figures.get(self.mechanism_page),
            card_rows=rows,
        )
        self._draw_stair_context(mechanism.axes[0])
        self._page_figures[self.mechanism_page] = mechanism
        self._show_figure(self.mechanism_page, mechanism)

        margins = plot_margins(
            report, config, figure=self._page_figures.get(self.margins_page)
        )
        self._page_figures[self.margins_page] = margins
        self._show_figure(self.margins_page, margins)

        penalties = plot_penalties(
            report, figure=self._page_figures.get(self.violations_page)
        )
        self._page_figures[self.violations_page] = penalties
        self._show_figure(self.violations_page, penalties)

        self._load_animation(params, report)

    def _load_animation(
        self,
        params: MechanismParams,
        report: PathEvalReport,
    ) -> None:
        """Load an evaluated trajectory into the animation.

        The frames are built from the report and the animation axes are fitted
        to the envelope of the whole motion, so the mechanism is never drawn
        outside the visible area.

        Parameters
        ----------
        params : MechanismParams
            The design the report belongs to.
        report : PathEvalReport
            The evaluated report.
        """
        if isinstance(params, ExtendedLinkParams):
            frames = build_extended_animation_frames(params, report)
        else:
            frames = build_animation_frames(params, report)
        self._load_frames(frames, closed=bool(self.current_path().closed))
        self.animation_view.set_trajectory(
            self._frames,
            params,
            self._drawing_frame(
                np.asarray(report.p_target, dtype=np.float64).reshape(-1, 2)
            ),
            closed=bool(self.current_path().closed),
            secondary_points=self._secondary_in_drawing_frame(),
            stair_points=self._combined_stair_context(),
        )
        self.animation_slider.setEnabled(bool(self._frames))
        self._sync_goal_overlays()
        if self._frames:
            # The first pose is drawn straight away, so the canvas shows the
            # mechanism without waiting for the animation to start.
            self.animation_view.update(
                params, self._frames[0], trace=False, fraction=0.0
            )
        self._update_summary_output(self._frames[0] if self._frames else None)

    def _load_frames(self, frames: list[AnimationFrame], closed: bool) -> None:
        """Take a new trajectory and rewind the playback clock.

        The cumulative arc length of the trajectory is measured once, so
        the playback can walk the foot along it at a constant physical
        speed.

        Parameters
        ----------
        frames : list[AnimationFrame]
            The frames of the new trajectory.
        closed : bool
            True when the trajectory is a cycle.
        """
        self._frames = list(frames)
        self._animation_distances = foot_arc_length(self._frames)
        self._animation_clock.set_trajectory(self._frames, closed=closed)
        self._animation_last_tick = None
        self._phase = 0.0

    def _load_startup_animation(self) -> None:
        """Fit the animation axes to the design and the path at startup.

        There is no evaluated motion yet, so the box holds the base pivots and
        the target path of the current task.
        """
        path = self.current_path()
        self.animation_view.set_trajectory(
            [],
            self.current_params(),
            self._target_in_drawing_frame(),
            closed=bool(path.closed),
            stair_points=self._combined_stair_context(),
        )
        self.animation_slider.setEnabled(False)
        self._update_summary_output()

    def _chassis_path(self) -> TaskPath:
        """The current target path in the chassis frame of the core evaluator.

        The core evaluator works in the chassis frame, where the pivot A sits
        at the origin and the pivot B at (d, 0). In packaging mode the target
        lives in box coordinates, so it has to be transformed back.

        Returns
        -------
        TaskPath
            The target path in chassis coordinates.
        """
        path = self.current_path()
        points = world_to_local(
            np.asarray(path.points, dtype=np.float64), self.current_mount()
        )
        return TaskPath(points=points, name=path.name, closed=path.closed)

    def _target_in_drawing_frame(self) -> np.ndarray:
        """The current target path in the frame the canvas draws in.

        The plain view draws the chassis frame, so the task path is already
        in the right frame there. The packaging view draws the box, so the
        target has to be placed inside the box.

        Returns
        -------
        (N, 2) float64
            The target foot positions, in mm.
        """
        return self.packaged_target_points()

    def _secondary_in_drawing_frame(self) -> np.ndarray | None:
        """The second gait in the frame the canvas draws in.

        Returns
        -------
        (N, 2) float64 or None
            The points of the second gait, or None when it is disabled.
        """
        secondary = self.current_secondary_path()
        if secondary is None:
            return None
        return np.asarray(secondary.points, dtype=np.float64).reshape(-1, 2)

    def _drawing_frame(self, points: np.ndarray) -> np.ndarray:
        """Map chassis coordinates into the frame the canvas draws in.

        The plain view draws the chassis frame itself. The packaging view
        draws the box, so the mechanism has to be placed inside the box.

        Parameters
        ----------
        points : (N, 2) float64
            The points in chassis coordinates, in mm.

        Returns
        -------
        (N, 2) float64
            The points in the frame the canvas draws in, in mm.
        """
        array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return local_to_world(array, self.current_mount())

    def _active_stair_paths(self) -> tuple[str, ...]:
        """Paths whose stair terrain belongs in the current drawing context."""
        active = [self._target_path]
        if self.current_secondary_path() is not None:
            active.append("B" if self._target_path == "A" else "A")
        return tuple(active)

    def _stair_context_for(self, which: str) -> np.ndarray:
        trajectory = self._preset_trajectories.get(which)
        if trajectory is None or trajectory.closed:
            return np.zeros((0, 2), dtype=np.float64)
        points = gait_preset_module.stair_outline_points(trajectory)
        mount = self.current_mount()
        if abs(mount.angle_rad) > 1e-9:
            return place_path_world(
                points, mount, x_center_mm=trajectory.x_center_mm
            )
        return self._drawing_frame(points)

    def _combined_stair_context(self) -> np.ndarray:
        chunks: list[np.ndarray] = []
        for which in self._active_stair_paths():
            points = self._stair_context_for(which)
            if points.size:
                if chunks:
                    chunks.append(np.full((1, 2), np.nan, dtype=np.float64))
                chunks.append(points)
        if not chunks:
            return np.zeros((0, 2), dtype=np.float64)
        return np.vstack(chunks)

    def _draw_stair_context(self, axes: Any) -> None:
        """Lightly draw point-clearance terrain, never a collision verdict."""
        for which in self._active_stair_paths():
            points = self._stair_context_for(which)
            if points.size:
                axes.plot(
                    points[:, 0],
                    points[:, 1],
                    color="0.55",
                    linewidth=1.2,
                    linestyle="--",
                    alpha=0.75,
                    label=f"Stair terrain Path {which} (point context)",
                    zorder=0,
                )

    def _show_figure(self, page: QWidget, figure: Figure) -> None:
        """Put a figure into a tab page.

        The canvas of a page is built once and then reused. The figures are
        drawn into the same figure object again and again, so a live
        refresh does not rebuild a canvas on every change.

        Parameters
        ----------
        page : QWidget
            The page that hosts the figure.
        figure : Figure
            The figure to show.
        """
        canvas = self._page_canvases.get(page)
        if canvas is not None and canvas.figure is not figure:
            # The figure was replaced, so the canvas has to be rebuilt.
            layout = page.layout()
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
            self._page_canvases.pop(page, None)
            canvas = None
        if canvas is None:
            layout = page.layout()
            canvas = FigureCanvasQTAgg(figure)
            canvas.setParent(page)
            canvas.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            toolbar = NavigationToolbar2QT(canvas, page)
            toolbar.setParent(page)
            layout.addWidget(toolbar)
            layout.addWidget(canvas, 1)
            self._page_canvases[page] = canvas
            canvas.draw()
            # The home view of the toolbar is the view the figure was drawn
            # with.
            toolbar.push_current()
        else:
            canvas.draw_idle()

    # -- the real-time update ------------------------------------------------

    def _request_live_update(self) -> None:
        """Ask for a real-time refresh of the readouts and the figures.

        The request is debounced, so a drag over a spin box does not
        evaluate the design once per step.
        """
        self._live_timer.start()

    @Slot()
    def _on_live_update(self) -> None:
        """Refresh the readouts and the figures after a change.

        The update runs the evaluation again, so the verdict, the plots, the
        animation, and the dimension card all follow the inputs without the
        user having to press Analyze.
        """
        try:
            self.analyze()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(
                f"live update failed: {type(exc).__name__}: {exc}"
            )

    # -- slots --------------------------------------------------------------

    def _on_packaging_toggled(self, checked: bool) -> None:
        """Handle the switch between the plain and the packaging view.

        Parameters
        ----------
        checked : bool
            True when the packaging mode is on.
        """
        self._apply_packaging_state()
        if self._analysis is not None and self._analysis_params is not None:
            self._load_animation(self._analysis_params, self._analysis)
        else:
            self._load_startup_animation()
        if checked:
            self._update_packaging_verdict()
        else:
            self.status_label.setText("packaging mode off")
            self.objective_label.setText("")
            self.packaging_label.setText("")
            self.animation_view.set_violations(np.zeros((0, 2), dtype=np.float64), False)
        self._update_summary_output()

    def _on_packaging_field_changed(self, value: float) -> None:
        """React to a change of a box, clearance, or motor input.

        The motor inputs are clamped into the safe envelope of the box, so
        a pivot can never be placed behind a wall.

        Parameters
        ----------
        value : float
            The new value of the input that changed.
        """
        sender = self.sender()
        if sender in (
            self.motor_a_x_spin,
            self.motor_a_y_spin,
            self.motor_b_x_spin,
            self.motor_b_y_spin,
        ):
            self._invalidate_goal_results()
        box = self.current_box()
        active = self.packaging_check.isChecked()
        if active and sender in (self.motor_a_x_spin, self.motor_a_y_spin):
            point = box.clamp_point(
                (self.motor_a_x_spin.value(), self.motor_a_y_spin.value())
            )
            self.motor_a_x_spin.setValue(float(point[0]))
            self.motor_a_y_spin.setValue(float(point[1]))
        elif active and sender in (self.motor_b_x_spin, self.motor_b_y_spin):
            point = box.clamp_point(
                (self.motor_b_x_spin.value(), self.motor_b_y_spin.value())
            )
            self.motor_b_x_spin.setValue(float(point[0]))
            self.motor_b_y_spin.setValue(float(point[1]))
        if self.keep_horizontal_check.isChecked():
            if sender is self.motor_a_y_spin:
                self.motor_b_y_spin.setValue(self.motor_a_y_spin.value())
            elif sender is self.motor_b_y_spin:
                self.motor_a_y_spin.setValue(self.motor_b_y_spin.value())
        self._request_live_update()
        self._after_packaging_change()

    def _on_keep_horizontal_toggled(self, checked: bool) -> None:
        """Handle the horizontal chassis toggle.

        Parameters
        ----------
        checked : bool
            True when the two pivots have to share their height.
        """
        if checked:
            self.motor_b_y_spin.setValue(self.motor_a_y_spin.value())
        self._request_live_update()
        self._after_packaging_change()

    def _on_slide_b_toggled(self, checked: bool) -> None:
        """Handle the slider of pivot B toggle.

        Parameters
        ----------
        checked : bool
            True when the optimizer may slide pivot B along the A-B axis.
        """
        self._after_packaging_change()

    def _on_mode_changed(self, index: int) -> None:
        """Handle a change of the canvas interaction mode.

        The pan and zoom modes of the navigation toolbar are turned off
        when a drawing or a motor mode is entered, because the two would
        fight over the same mouse button.

        Parameters
        ----------
        index : int
            The new index of the mode picker.
        """
        mode = str(self.canvas_mode_combo.currentData())
        self.animation_view.cancel_motor_pair()
        self.animation_view.mode = mode
        if mode in ("motors", "motor_pair", "waypoints", "freehand", "move"):
            self.animation_view.disable_toolbar_pan()
        if mode in ("waypoints", "freehand"):
            self._raw_for(self._target_path).clear()
            self._preset_trajectories[self._target_path] = None
            self._invalidate_goal_results()
            self._refresh_drawn_path()
        if mode == "motor_pair":
            self.status_label.setText("Click on the canvas to place Motor A")

    def _on_smoothing_slider_changed(self, value: int) -> None:
        """Take the smoothing level from the slider.

        Parameters
        ----------
        value : int
            The new level, from 0 to 10.
        """
        level = int(value)
        self._smooth_level = level
        self._invalidate_goal_results()
        self.smoothing_spin.blockSignals(True)
        self.smoothing_spin.setValue(level)
        self.smoothing_spin.blockSignals(False)
        self._refresh_drawn_path()
        self._request_live_update()
        self._after_packaging_change()

    def _on_smoothing_spin_changed(self, value: int) -> None:
        """Take the smoothing level from the spin box.

        Parameters
        ----------
        value : int
            The new level, from 0 to 10.
        """
        level = int(value)
        self._smooth_level = level
        self._invalidate_goal_results()
        self.smoothing_slider.blockSignals(True)
        self.smoothing_slider.setValue(level)
        self.smoothing_slider.blockSignals(False)
        self._refresh_drawn_path()
        self._request_live_update()
        self._after_packaging_change()

    def _on_undo_point_clicked(self) -> None:
        """Remove the last vertex of the drawn path."""
        raw = self._raw_for(self._target_path)
        if raw:
            raw.pop()
        self._invalidate_goal_results()
        self._refresh_drawn_path()
        self._after_packaging_change()

    def _on_clear_path_clicked(self) -> None:
        """Drop the whole drawn path."""
        self._raw_for(self._target_path).clear()
        self._invalidate_goal_results()
        self._refresh_drawn_path()
        self._after_packaging_change()

    def _on_motor_dragged(self, which: str, point: np.ndarray) -> None:
        """Move a chassis motor to the dragged position.

        Parameters
        ----------
        which : str
            The name of the pivot, "A" or "B".
        point : (2,) float64
            The new position in box coordinates, in mm.
        """
        clamped = (
            self.current_box().clamp_point(point)
            if self.packaging_check.isChecked()
            else np.asarray(point, dtype=np.float64).reshape(2)
        )
        if which == "A":
            self.motor_a_x_spin.setValue(float(clamped[0]))
            self.motor_a_y_spin.setValue(float(clamped[1]))
            if self.keep_horizontal_check.isChecked():
                self.motor_b_y_spin.setValue(float(clamped[1]))
        else:
            self.motor_b_x_spin.setValue(float(clamped[0]))
            self.motor_b_y_spin.setValue(float(clamped[1]))
            if self.keep_horizontal_check.isChecked():
                self.motor_a_y_spin.setValue(float(clamped[1]))

    def _on_motor_pair_placed(self, first: np.ndarray, second: np.ndarray) -> None:
        """Commit the two clicked motor positions as one fixed placement."""
        if self.packaging_check.isChecked():
            box = self.current_box()
            motor_a = box.clamp_point(first)
            motor_b = box.clamp_point(second)
        else:
            motor_a = np.asarray(first, dtype=np.float64).reshape(2)
            motor_b = np.asarray(second, dtype=np.float64).reshape(2)
        motor_spins = (
            self.motor_a_x_spin,
            self.motor_a_y_spin,
            self.motor_b_x_spin,
            self.motor_b_y_spin,
        )
        for spin in motor_spins:
            spin.blockSignals(True)
        self.motor_a_x_spin.setValue(float(motor_a[0]))
        self.motor_a_y_spin.setValue(float(motor_a[1]))
        self.motor_b_x_spin.setValue(float(motor_b[0]))
        self.motor_b_y_spin.setValue(float(motor_b[1]))
        for spin in motor_spins:
            spin.blockSignals(False)

        # Two arbitrary clicks define the axis, so neither automatic axis
        # alignment nor optimizer sliding may move the chosen points away.
        self.keep_horizontal_check.blockSignals(True)
        self.keep_horizontal_check.setChecked(False)
        self.keep_horizontal_check.blockSignals(False)
        self.slide_b_check.blockSignals(True)
        self.slide_b_check.setChecked(False)
        self.slide_b_check.blockSignals(False)

        self._invalidate_goal_results()
        self._after_packaging_change()
        self._request_live_update()
        self.status_label.setText("Motors A and B placed — Slide motor B disabled")

    def _on_motor_pair_status(self, message: str) -> None:
        """Show the placement tool's pending or validation hint."""
        self.status_label.setText(str(message))

    def _on_cancel_pending(self) -> None:
        """Cancel a pending first motor click without changing the mode."""
        self.animation_view.cancel_motor_pair()

    def keyPressEvent(self, event: Any) -> None:
        """Let Escape cancel the two-click motor placement preview."""
        if event.key() == Qt.Key.Key_Escape and self.animation_view.cancel_motor_pair():
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_point_added(self, point: np.ndarray) -> None:
        """Append a vertex to the drawn path.

        Parameters
        ----------
        point : (2,) float64
            The vertex in box coordinates, in mm.
        """
        values = np.asarray(point, dtype=np.float64).reshape(2)
        self._raw_for(self._target_path).append((float(values[0]), float(values[1])))
        self._invalidate_goal_results()
        self._refresh_drawn_path()
        self._request_live_update()

    def _on_stroke_finished(
        self,
        points: np.ndarray | None = None,
        count: int = 0,
    ) -> None:
        """React to the end of a freehand stroke.

        The stroke is resampled at a uniform spacing before it is stored,
        so the vertex density of the drawn path does not depend on how
        fast the user dragged. The raw vertices the stroke added are
        replaced by the resampled ones.

        Parameters
        ----------
        points : (N, 2) float64 or None
            The resampled stroke, or None when the stroke was too short to
            be resampled.
        count : int
            The number of raw vertices the stroke added to the buffer.
        """
        raw = self._raw_for(self._target_path)
        if points is not None and count > 0:
            removed = min(int(count), len(raw))
            del raw[len(raw) - removed:]
            array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            raw.extend((float(x), float(y)) for x, y in array)
        self._invalidate_goal_results()
        self._refresh_drawn_path()
        self._after_packaging_change()

    def _on_path_snapshot(self) -> np.ndarray:
        """The vertices of the curve the move mode drags.

        A built-in example is copied into the custom buffer first, so a
        built-in curve can be dragged as well.

        Returns
        -------
        (N, 2) float64
            The vertices of the dragged curve, in the frame the canvas
            draws in.
        """
        raw = self._raw_for(self._target_path)
        if not raw:
            points = np.asarray(
                self.current_path().points, dtype=np.float64
            ).reshape(-1, 2)
            raw.extend((float(x), float(y)) for x, y in points)
            self._refresh_drawn_path()
        return np.asarray(raw, dtype=np.float64).reshape(-1, 2)

    def _on_path_translated(
        self, snapshot: np.ndarray, delta: np.ndarray
    ) -> None:
        """Slide the dragged curve along with the mouse.

        The whole curve is translated rigidly, so its shape never changes,
        and the translation is clamped, so the curve stops at the
        clearance wall of the box.

        Parameters
        ----------
        snapshot : (N, 2) float64
            The vertices of the curve when the drag started.
        delta : (2,) float64
            The drag of the mouse since the press, in mm.
        """
        points = np.asarray(snapshot, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] == 0:
            return
        box = self.current_box() if self.packaging_check.isChecked() else None
        moved = translate_path_clamped(
            points, np.asarray(delta, dtype=np.float64).reshape(-1), box=box
        )
        raw = self._raw_for(self._target_path)
        raw[:] = [(float(x), float(y)) for x, y in moved]
        self._invalidate_goal_results()
        self._refresh_drawn_path()
        # The live preview follows the curve while it is dragged, so the
        # mechanism is seen under its new position at once.
        self._request_live_update()

    def _on_path_drag_finished(self) -> None:
        """React to the end of a curve drag."""
        self._refresh_drawn_path()
        self._after_packaging_change()

    def _on_example_changed(self, index: int) -> None:
        """Handle a change of the built-in example.

        Parameters
        ----------
        index : int
            The new index of the example picker.
        """
        path = self.path_combo.itemData(index)
        if isinstance(path, TaskPath):
            self._path = path
            self._path_closed["A"] = bool(path.closed)
            self._preset_trajectories["A"] = None
            self._raw_path_points = []
            self._invalidate_goal_results()
            self._sync_path_controls()
            self._request_live_update()
            self._after_packaging_change()

    def _on_closed_toggled(self, checked: bool) -> None:
        """Handle the open or closed toggle.

        Parameters
        ----------
        checked : bool
            The new state of the toggle.
        """
        which = self._target_path
        self._path_closed[which] = bool(checked)
        self._invalidate_goal_results()
        self._request_live_update()

    def _on_asymmetric_toggled(self, checked: bool) -> None:
        """Enable or disable the asymmetric link inputs.

        Parameters
        ----------
        checked : bool
            True when the two chains may carry different lengths.
        """
        for spin in (
            self.a_l_spin,
            self.b_l_spin,
            self.a_r_spin,
            self.b_r_spin,
        ):
            spin.setEnabled(bool(checked))
        if checked:
            self.a_l_spin.setValue(float(self.a_spin.value()))
            self.b_l_spin.setValue(float(self.b_spin.value()))
            self.a_r_spin.setValue(float(self.a_spin.value()))
            self.b_r_spin.setValue(float(self.b_spin.value()))
        self._request_live_update()

    def _on_advanced_field_changed(self, value: float) -> None:
        """React to a change of an advanced leg input.

        Parameters
        ----------
        value : float
            The new value of the input that changed.
        """
        self._request_live_update()

    def _on_robustness_toggled(self, checked: bool) -> None:
        """React to a change of the ground guard or the secondary path.

        Parameters
        ----------
        checked : bool
            The new state of the toggle.
        """
        self._request_live_update()

    def _on_objective_changed(self, index: int) -> None:
        """React to a change of the optimisation goal.

        Parameters
        ----------
        index : int
            The new index of the goal picker.
        """
        self._request_live_update()

    def _on_target_path_changed(self, index: int) -> None:
        """Switch between the two gaits on the canvas.

        Parameters
        ----------
        index : int
            The new index of the target picker.
        """
        self._target_path = str(self.target_path_combo.currentData())
        self.closed_check.blockSignals(True)
        self.closed_check.setChecked(self._path_closed[self._target_path])
        self.closed_check.blockSignals(False)
        self._invalidate_goal_results()
        self._refresh_drawn_path()
        self._request_live_update()

    def _on_joint_limits_toggled(self, checked: bool) -> None:
        """Enable or disable the joint limit inputs.

        Parameters
        ----------
        checked : bool
            The new state of the toggle.
        """
        self.joint_low_spin.setEnabled(bool(checked))
        self.joint_high_spin.setEnabled(bool(checked))

    def _on_import_clicked(self) -> None:
        """Ask for a CSV file and import it."""
        name, _filter = QFileDialog.getOpenFileName(
            self, "Import task path", str(Path.cwd()), "CSV files (*.csv);;All files (*)"
        )
        if not name:
            return
        try:
            self.load_csv(name, closed=self.closed_check.isChecked())
        except ValueError as exc:
            self.status_label.setText(f"import failed: {exc}")

    def _on_analyze_clicked(self) -> None:
        """Run the analysis and show its verdict."""
        try:
            self.analyze()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(f"analysis failed: {type(exc).__name__}: {exc}")

    def _set_optimize_status(self, result: Any) -> None:
        """Write the two short lines of the optimization status.

        The first line carries the verdict of the search, the second one the
        numbers of the run. Two short lines wrap inside the narrow column,
        while a single long line would stretch the whole form.

        Parameters
        ----------
        result : Any
            The finished search.
        """
        self._last_optimization_result = result
        params = self._analysis_params
        if params is None:
            params = (
                self.current_extended_params()
                if self.asymmetric_check.isChecked()
                else self.current_params()
            )
        self._last_optimization_signature = self._summary_design_signature(params)

        headline = "done: Feasible (verified)"
        if not bool(getattr(result, "found_feasible", False)):
            report = getattr(result, "report", None)
            reasons = tuple(getattr(report, "rejection_reasons", ()) or ())
            headline = "Infeasible: " + ", ".join(reasons) if reasons else "Infeasible"
        elif not bool(getattr(result, "verified_feasible", False)):
            headline = "done: Feasible (not verified)"
        self.optimize_status.setText(
            f"{headline}\n"
            f"Objective: {float(result.objective):.1f} mm | "
            f"{int(result.n_evaluations)} evals in {float(result.runtime_s):.2f} s"
        )
        self._update_summary_output()

    def _on_optimize_clicked(self) -> None:
        """Start the background search."""
        try:
            self.optimize()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.optimize_status.setText(f"optimization failed: {exc}")

    def _on_optimize_finished(self, result: Any) -> None:
        """Take the result of the background search.

        Parameters
        ----------
        result : OptimizationResult or PackagedOptimizationResult
            The finished result.
        """
        if isinstance(result, dict) and set(result) == set(GOAL_ORDER):
            self._on_all_goals_finished(result)
            return
        if isinstance(result, PackagedOptimizationResult):
            self._on_packaged_optimize_finished(result)
            return
        if isinstance(result, ExtendedOptimizationResult):
            self._on_extended_optimize_finished(result)
            return
        self._result = result
        params = MechanismParams(
            d=float(result.x[0]), a=float(result.x[1]), b=float(result.x[2])
        )
        self.d_spin.setValue(params.d)
        self.a_spin.setValue(params.a)
        self.b_spin.setValue(params.b)
        self._analysis = result.report
        self._analysis_params = params
        if result.report is not None:
            self._show_report(result.report, params)
            try:
                config = self.current_config()
            except ValueError:
                config = EvalConfig()
            self._refresh_plots(result.report, params, config)
        self._set_optimize_status(result)
        self._import_current_candidate()

    def _on_packaged_optimize_finished(self, result: PackagedOptimizationResult) -> None:
        """Take the result of a packaging-aware search.

        The motor placement follows the search, because the optimizer may
        have slid pivot B along the A-B axis.

        Parameters
        ----------
        result : PackagedOptimizationResult
            The finished result.
        """
        self._packaged_result = result
        params = MechanismParams(
            d=float(result.x[0]), a=float(result.x[1]), b=float(result.x[2])
        )
        self.a_spin.setValue(params.a)
        self.b_spin.setValue(params.b)
        self.motor_a_x_spin.setValue(float(result.mount.motor_a[0]))
        self.motor_a_y_spin.setValue(float(result.mount.motor_a[1]))
        self.motor_b_x_spin.setValue(float(result.mount.motor_b[0]))
        self.motor_b_y_spin.setValue(float(result.mount.motor_b[1]))
        self._packaged_report = result.report
        self._out_of_box = result.report.out_of_box
        if result.report.report is not None:
            self._analysis = result.report.report
            self._analysis_params = params
            self._show_packaged_report(result.report)
            try:
                config = self.current_config()
            except ValueError:
                config = EvalConfig()
            self._refresh_plots(result.report.report, params, config)
        self._set_optimize_status(result)
        self._import_current_candidate()

    def _invalidate_goal_results(self) -> None:
        """Drop comparison overlays invalidated by a new run or placement edit."""
        if self._applying_goal_result:
            return
        self._goal_results = {}
        self._goal_animation = {}
        for goal, check in self.goal_checkboxes.items():
            check.blockSignals(True)
            check.setChecked(False)
            check.setEnabled(False)
            check.setText(f"{GOAL_LABELS[goal]}\n  not run yet")
            check.blockSignals(False)
        self.active_goal_combo.setEnabled(False)
        self.send_all_goals_button.setEnabled(False)
        self.animation_view.set_goal_overlays({}, ())

    def _on_all_goals_finished(
        self, results: dict[str, ExtendedOptimizationResult]
    ) -> None:
        """Store all three searches and activate the selected sidebar goal."""
        self._goal_results = dict(results)
        self._goal_animation = {}
        for goal in GOAL_ORDER:
            result = self._goal_results[goal]
            frames = build_extended_animation_frames(
                result.params, result.report.report_a
            )
            self._goal_animation[goal] = (
                result.params,
                frames,
                foot_arc_length(frames),
                result.mount,
            )
        self._refresh_goal_comparison_panel(reset_checks=True)
        self._activate_goal(str(self.objective_combo.currentData()))

    def _refresh_goal_comparison_panel(self, reset_checks: bool = False) -> None:
        """Update goal summaries, availability, and optional default checks."""
        selected = str(self.objective_combo.currentData())
        for goal, check in self.goal_checkboxes.items():
            result = self._goal_results.get(goal)
            check.blockSignals(True)
            if result is None:
                check.setChecked(False)
                check.setEnabled(False)
                check.setText(f"{GOAL_LABELS[goal]}\n  not run yet")
            else:
                check.setEnabled(True)
                if result.report.feasible:
                    check.setText(
                        f"{GOAL_LABELS[goal]}\n  {result.report.length:.1f} mm | "
                        f"μ={result.report.worst_margin:.2f}"
                    )
                else:
                    check.setText(f"{GOAL_LABELS[goal]}\n  infeasible")
                if reset_checks:
                    check.setChecked(goal == selected)
            check.blockSignals(False)
        self.active_goal_combo.blockSignals(True)
        index = self.active_goal_combo.findData(selected)
        self.active_goal_combo.setCurrentIndex(max(0, index))
        self.active_goal_combo.blockSignals(False)
        available = len(self._goal_results) == len(GOAL_ORDER)
        self.active_goal_combo.setEnabled(available)
        self.send_all_goals_button.setEnabled(available)
        self._sync_goal_overlays()

    def _checked_goals(self) -> tuple[str, ...]:
        """The goals currently enabled for animation, in canonical order."""
        return tuple(
            goal
            for goal in GOAL_ORDER
            if goal in self._goal_results and self.goal_checkboxes[goal].isChecked()
        )

    def _sync_goal_overlays(self) -> None:
        """Push the cached trajectories and checkbox selection into the view."""
        self.animation_view.set_goal_overlays(
            self._goal_animation, self._checked_goals()
        )

    def _activate_goal(self, goal: str) -> None:
        """Make one stored design active without running another search."""
        result = self._goal_results.get(goal)
        if result is None:
            return
        self._applying_goal_result = True
        try:
            self.objective_combo.blockSignals(True)
            self.objective_combo.setCurrentIndex(
                max(0, self.objective_combo.findData(goal))
            )
            self.objective_combo.blockSignals(False)
            self.active_goal_combo.blockSignals(True)
            self.active_goal_combo.setCurrentIndex(
                max(0, self.active_goal_combo.findData(goal))
            )
            self.active_goal_combo.blockSignals(False)
            self._on_extended_optimize_finished(result)
        finally:
            self.objective_combo.blockSignals(False)
            self.active_goal_combo.blockSignals(False)
            self._applying_goal_result = False
        self._sync_goal_overlays()

    def _on_goal_overlay_toggled(self, checked: bool) -> None:
        """Synchronize visibility and legend immediately on every toggle."""
        if not checked and self._goal_results and not self._checked_goals():
            sender = self.sender()
            if isinstance(sender, QCheckBox):
                sender.blockSignals(True)
                sender.setChecked(True)
                sender.blockSignals(False)
            self.optimize_status.setText("At least one comparison goal must stay checked")
        self._sync_goal_overlays()
        refresh_legend(self.animation_view.axes)
        self.animation_view.canvas.draw_idle()

    def _on_active_goal_changed(self, index: int) -> None:
        """Switch the detail panels to the chosen stored goal."""
        goal = self.active_goal_combo.itemData(index)
        if goal is not None:
            self._activate_goal(str(goal))

    def _on_send_all_goals_clicked(self) -> None:
        """Upsert every stored goal design into the Robotic Leg Lab."""
        if len(self._goal_results) != len(GOAL_ORDER):
            return
        for goal in GOAL_ORDER:
            result = self._goal_results[goal]
            box: PackagingBox | None = None
            mount: MotorMount = result.mount or self.current_mount()
            if self.packaging_check.isChecked():
                box = self.current_box()
            design = CandidateDesign(
                name=GOAL_LAB_NAMES[goal],
                params=result.params,
                eval_config=self.current_config(),
                mount=mount,
                box=box,
                source=f"optimizer three-goal comparison: {goal}",
            )
            self.leg_lab.import_candidate(design)
        self.workspace_tabs.setCurrentIndex(1)
        self.status_label.setText("Sent all 3 optimized goals to Robotic Leg Lab")

    def _on_extended_optimize_finished(self, result: Any) -> None:
        """Take the result of an advanced search.

        Parameters
        ----------
        result : ExtendedOptimizationResult
            The finished result.
        """
        params = result.params
        if result.mount is not None:
            self.motor_b_x_spin.setValue(float(result.mount.motor_b[0]))
            self.motor_b_y_spin.setValue(float(result.mount.motor_b[1]))
        self.a_spin.setValue(params.a_l)
        self.b_spin.setValue(params.b_l)
        self.a_l_spin.setValue(params.a_l)
        self.b_l_spin.setValue(params.b_l)
        self.a_r_spin.setValue(params.a_r)
        self.b_r_spin.setValue(params.b_r)
        if not self.packaging_check.isChecked():
            self.d_spin.setValue(params.d)

        self._extended_report = result.report
        self._tolerance_report = result.tolerance
        self._analysis = result.report.report_a
        self._analysis_params = params
        self._show_extended_report(result.report)
        self._update_dimension_card()
        self._update_tolerance_label()
        try:
            config = self.current_config()
        except ValueError:
            config = EvalConfig()
        self._refresh_plots(result.report.report_a, params, config)
        self._set_optimize_status(result)
        self._import_current_candidate()

    def _on_tolerance_clicked(self) -> None:
        """Check the current design against the fabrication tolerance."""
        try:
            params = self.current_extended_params()
            config = self.current_config()
            box = self.current_box() if self.packaging_check.isChecked() else None
            mount = self.current_mount()
            self._tolerance_report = check_tolerance_robustness(
                params,
                self.current_path(),
                config,
                secondary_path=self.current_secondary_path(),
                box=box,
                mount=mount,
                ground_guard_enabled=bool(self.ground_guard_check.isChecked()),
                ground_clearance_mm=float(self.ground_clearance_spin.value()),
                allow_slide_b=bool(self.slide_b_check.isChecked()),
            )
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.tolerance_label.setText(f"tolerance check failed: {exc}")
            return
        self._update_tolerance_label()
        self._update_dimension_card()

    def _update_tolerance_label(self) -> None:
        """Refresh the robustness readout of the sidebar."""
        report = self._tolerance_report
        if report is None:
            self.tolerance_label.setText("tolerance: not checked yet")
            return
        self.tolerance_label.setText(
            f"+-{report.tol_mm:.1f} mm tol: {report.tol_pass_count}/"
            f"{report.tol_total_count} corners pass "
            f"({report.tol_pass_ratio * 100.0:.0f}%)"
        )

    def _on_optimize_failed(self, message: str) -> None:
        """Report a failed background search.

        Parameters
        ----------
        message : str
            The failure text.
        """
        self.optimize_status.setText(f"optimization failed: {message}")

    def _on_thread_finished(self) -> None:
        """Release the worker thread."""
        self.optimize_button.setEnabled(True)
        self._thread = None
        self._worker = None

    def _on_export_json_clicked(self) -> None:
        """Write the JSON export and report the path."""
        try:
            self.export_json()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(f"export failed: {type(exc).__name__}: {exc}")

    def _on_export_csv_clicked(self) -> None:
        """Write the CSV export and report the path."""
        try:
            self.export_csv()
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(f"export failed: {type(exc).__name__}: {exc}")

    def compare(self) -> bool:
        """Render the comparison view: the baseline against the current design.

        Returns
        -------
        bool
            True when the comparison was rendered, False when it failed.
        """
        try:
            baseline = self.current_baseline_params()
            path = self._chassis_path()
            config = self.current_config()
            self._baseline_report = evaluate_design(baseline, path, config)
            optimized = self._analysis_params or self.current_params()
            optimized_report = self._analysis or evaluate_design(
                optimized, path, config
            )
            figure = plot_comparison(
                baseline, self._baseline_report, optimized, optimized_report
            )
        except Exception as exc:  # noqa: BLE001 - the GUI reports any failure
            self.status_label.setText(f"comparison failed: {type(exc).__name__}: {exc}")
            return False
        self._show_figure(self.comparison_page, figure)
        # The compared design becomes the motion the animation plays.
        self._analysis_params = optimized
        self._load_frames(build_animation_frames(optimized, optimized_report),
                          closed=bool(path.closed))
        self.animation_view.set_trajectory(
            self._frames,
            optimized,
            self._drawing_frame(
                np.asarray(optimized_report.p_target, dtype=np.float64).reshape(-1, 2)
            ),
            closed=bool(path.closed),
        )
        self.animation_slider.setEnabled(bool(self._frames))
        self.plot_tabs.setCurrentWidget(self.comparison_page)
        return True

    def _on_compare_clicked(self) -> None:
        """Render the comparison view."""
        self.compare()

    def _on_animation_clicked(self) -> None:
        """Start or stop the animation."""
        if self.animation_timer.isActive():
            self.animation_timer.stop()
            return
        if not self._frames:
            try:
                self.analyze()
            except Exception as exc:  # noqa: BLE001
                self.status_label.setText(f"animation failed: {exc}")
                return
        self._animation_clock.distance_mm = 0.0
        self._animation_clock.advanced_mm = 0.0
        # The clock starts now, so the first tick measures the real time
        # that has passed since the playback began.
        self._animation_last_tick = time.perf_counter()
        self._phase = 0.0
        self.animation_timer.start()
        self.plot_tabs.setCurrentWidget(self.animation_page)

    def _on_animation_fit_clicked(self) -> None:
        """Fit the animation axes to the whole trajectory again."""
        self.animation_view.fit_view()

    def _on_animation_speed_changed(self, index: int) -> None:
        """Take the playback speed from the speed selector.

        The selector carries a factor of the default physical speed, so
        the foot always moves at a speed the user can read off the
        control.

        Parameters
        ----------
        index : int
            The new index of the speed picker.
        """
        factor = self.animation_speed_combo.itemData(index)
        try:
            value = float(factor)
        except (TypeError, ValueError):
            value = 1.0
        self._animation_clock.speed_mm_s = DEFAULT_ANIMATION_SPEED_MM_S * value

    def _on_animation_slider_changed(self, value: int) -> None:
        """Scrub to the frame the slider points at.

        Parameters
        ----------
        value : int
            The slider position, from 0 to its maximum.
        """
        if not self._frames or self._analysis_params is None:
            return
        self.animation_timer.stop()
        maximum = max(int(self.animation_slider.maximum()), 1)
        self._phase = float(value) / float(maximum)
        self._animation_clock.distance_mm = self._phase * float(
            self._animation_clock.total_length_mm
        )
        frame = self._frame_at_distance(self._animation_clock.distance_mm)
        self._draw_animation_frame(frame)

    def _sync_slider_to_phase(self) -> None:
        """Move the slider to the frame the animation is showing."""
        maximum = max(int(self.animation_slider.maximum()), 1)
        self.animation_slider.blockSignals(True)
        self.animation_slider.setValue(int(round(self._phase * maximum)))
        self.animation_slider.blockSignals(False)

    def _frame_at_distance(self, distance_mm: float) -> AnimationFrame:
        """The pose at a physical distance along the trajectory.

        Parameters
        ----------
        distance_mm : float
            The distance along the trajectory, in mm.

        Returns
        -------
        AnimationFrame
            The blended pose.
        """
        return interpolate_frames_at_distance(
            self._frames, distance_mm, self._animation_distances
        )

    def _draw_animation_frame(self, frame: AnimationFrame, trace: bool = True) -> None:
        """Draw the primary and checked goals at one shared path fraction."""
        assert self._analysis_params is not None
        index = frame_index_at_distance(
            self._animation_distances, self._animation_clock.distance_mm
        )
        fraction = index / float(max(len(self._frames), 1))
        self.animation_view.update(
            self._analysis_params, frame, trace=trace, fraction=fraction
        )
        self._update_summary_output(frame)

    def advance_animation(self, dt: float) -> AnimationFrame | None:
        """Advance the animation by a time step and draw the new pose.

        The foot moves along the trajectory at a constant physical speed,
        so the same shape always plays at the same rate, no matter how
        many samples it was evaluated with and how fine the sample
        spacing of the run was.

        Parameters
        ----------
        dt : float
            The time step, in seconds.

        Returns
        -------
        AnimationFrame or None
            The pose that was drawn, or None when there is nothing to play.
        """
        if not self._frames or self._analysis_params is None:
            return None
        distance = self._animation_clock.advance(dt)
        frame = self._frame_at_distance(distance)
        self._phase = self._animation_clock.phase
        self._draw_animation_frame(frame)
        self._sync_slider_to_phase()
        return frame

    def _animation_dt(self) -> float:
        """The time since the last animation tick, in seconds.

        Returns
        -------
        float
            The time step, in seconds. A stall of the window is capped, so
            the foot never jumps across the whole path.
        """
        now = time.perf_counter()
        previous = self._animation_last_tick
        self._animation_last_tick = now
        if previous is None:
            return float(self.animation_timer.interval()) / 1000.0
        return min(max(now - previous, 0.0), MAX_ANIMATION_STEP_S)

    def _on_animation_tick(self) -> None:
        """Advance the animation by one step."""
        if not self._frames or self._analysis_params is None:
            return
        self.advance_animation(self._animation_dt())


class _AnimationView:
    """A matplotlib canvas that redraws one linkage pose per tick.

    The view owns a navigation toolbar, so the user can pan, box zoom, reset
    the home view, and save the figure. On top of that the canvas zooms about
    the cursor on a mouse wheel notch and pans on a left drag, as long as the
    toolbar is not in a pan or zoom mode of its own.

    The axes limits follow the trajectory: they are fitted to the envelope of
    the loaded motion when a new trajectory arrives, and they are left alone
    while the animation plays, so a manual pan or zoom survives the ticks.
    """

    #: The fraction of the envelope kept empty around the mechanism.
    VIEW_MARGIN = 0.15

    #: The zoom factor of one mouse wheel notch.
    WHEEL_FACTOR = 0.8

    #: The number of foot positions kept for the trail behind the foot.
    TRACE_LENGTH = 24

    def __init__(self, page: QWidget) -> None:
        """Build the canvas, the toolbar, and the artists.

        Parameters
        ----------
        page : QWidget
            The tab page that hosts the view.
        """
        self.figure = Figure(figsize=(6.0, 6.0))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setParent(page)
        self.toolbar = NavigationToolbar2QT(self.canvas, page)
        self.toolbar.setParent(page)

        layout = page.layout()
        layout.addWidget(self.toolbar)
        # The canvas takes the whole page, so the figure really grows with
        # the window instead of staying at its size hint.
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self.canvas, 1)

        self.axes = self.figure.add_subplot(111)
        self.axes.set_aspect("equal", adjustable="box")
        self.axes.set_xlabel("x [mm]")
        self.axes.set_ylabel("y [mm]")
        self.axes.set_title("Animated motion")
        # The five bars of the mechanism, each one its own artist, so that
        # no line ever joins the left knee to the right pivot.
        (self.chassis_line,) = self.axes.plot(
            [],
            [],
            color=CHASSIS_COLOR,
            linewidth=3.0,
            label="ground chassis",
            zorder=1,
        )
        (self.left_proximal_line,) = self.axes.plot(
            [], [], color=LEFT_COLOR, linewidth=2.0, label="left chain", zorder=2
        )
        (self.left_distal_line,) = self.axes.plot(
            [], [], color=LEFT_COLOR, linewidth=2.0, linestyle="--", zorder=2
        )
        (self.right_proximal_line,) = self.axes.plot(
            [], [], color=RIGHT_COLOR, linewidth=2.0, label="right chain", zorder=2
        )
        (self.right_distal_line,) = self.axes.plot(
            [], [], color=RIGHT_COLOR, linewidth=2.0, linestyle="--", zorder=2
        )
        # The rigid toe extension of the extended leg. It sits with the bars
        # in the legend, so the entry order reads like the mechanism.
        (self.toe_line,) = self.axes.plot(
            [], [], color=TOE_COLOR, linewidth=3.0, zorder=3, label="_nolegend_"
        )
        # The joints: the two driven motors, the two passive knees, the foot.
        (self.motor_markers,) = self.axes.plot(
            [],
            [],
            "s",
            color=CHASSIS_COLOR,
            markersize=7,
            linestyle="none",
            label="Motors A, B",
            zorder=4,
        )
        (self.left_knee_marker,) = self.axes.plot(
            [], [], "o", color=LEFT_COLOR, markersize=6, linestyle="none", zorder=4
        )
        (self.right_knee_marker,) = self.axes.plot(
            [], [], "o", color=RIGHT_COLOR, markersize=6, linestyle="none", zorder=4
        )
        (self.foot_marker,) = self.axes.plot(
            [],
            [],
            "D",
            color=FOOT_COLOR,
            markersize=8,
            linestyle="none",
            label="Foot / Toe",
            zorder=5,
        )
        # The path the foot has to follow, and the trail it leaves behind it.
        (self.target_line,) = self.axes.plot(
            [], [], color="0.75", linewidth=1.2, label="Target path A", zorder=0
        )
        # The second gait, drawn in its own colour when it is enabled.
        (self.secondary_target_line,) = self.axes.plot(
            [],
            [],
            color=PATH_B_COLOR,
            linewidth=1.2,
            linestyle=":",
            label="_nolegend_",
            zorder=0,
        )
        (self.stair_context_line,) = self.axes.plot(
            [], [], color="0.55", linewidth=1.2, linestyle="--",
            alpha=0.75, label="_nolegend_", zorder=0,
        )
        (self.trace_line,) = self.axes.plot(
            [], [], color=FOOT_COLOR, linewidth=1.5, alpha=0.35, zorder=3
        )

        #: Persistent artists for synchronized multi-goal comparison.
        self._overlay_data: dict[str, tuple[Any, ...]] = {}
        self._overlay_checked: tuple[str, ...] = ()
        self._overlay_artists = {
            goal: self._create_overlay_artists() for goal in GOAL_ORDER
        }
        self._overlay_legend_signature: tuple[Any, ...] | None = None
        self._last_params: Any = None
        self._last_frame: AnimationFrame | None = None
        self._last_fraction = 0.0

        # The path the user draws on the canvas, and the joints that leave
        # the safe envelope of the box.
        (self.drawn_path_line,) = self.axes.plot(
            [], [], color="tab:purple", linewidth=1.8, zorder=3
        )
        (self.drawn_waypoints,) = self.axes.plot(
            [], [], "o", color="tab:purple", markersize=4, linestyle="none", zorder=3
        )
        # The halo that marks the motor under the cursor.
        (self.motor_halo,) = self.axes.plot(
            [],
            [],
            "o",
            markersize=18,
            markerfacecolor="none",
            markeredgecolor="0.45",
            linestyle="none",
            zorder=7,
        )
        (self.pending_motor_marker,) = self.axes.plot(
            [],
            [],
            "o",
            color=LEFT_COLOR,
            markersize=10,
            markerfacecolor="none",
            markeredgewidth=2.0,
            linestyle="none",
            zorder=8,
        )
        (self.motor_rubber_band,) = self.axes.plot(
            [],
            [],
            color=LEFT_COLOR,
            linewidth=1.5,
            linestyle="--",
            alpha=0.8,
            zorder=8,
        )
        (self.violation_markers,) = self.axes.plot(
            [],
            [],
            "x",
            color="red",
            markersize=10,
            markeredgewidth=2.0,
            linestyle="none",
            zorder=6,
        )

        # The legend is pinned outside the axes, so it never moves while
        # the mechanism animates, and the right margin is reserved for it
        # and for the robustness card.
        self.figure.subplots_adjust(**FIGURE_MARGINS)
        self.axes.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))

        #: The text artists of the stationary robustness card.
        self._card_artists: list[Any] = []
        #: The link lengths the legend was last built for.
        self._legend_signature: tuple[float, ...] | None = None
        #: The bounding box of the loaded trajectory, in mm.
        self.envelope: AnimationEnvelope | None = None
        #: The recent foot positions, drawn as a short trail.
        self._trace: list[tuple[float, float]] = []
        self._pan_origin: tuple[float, float] | None = None
        self._pan_limits: tuple[tuple[float, float], tuple[float, float]] | None = None

        #: The packaging box the canvas shows, and the motor placement in it.
        self.box: PackagingBox | None = None
        self.mount: MotorMount | None = None
        #: The artists of the packaging overlay, keyed by their role.
        self.packaging_artists: dict[str, Any] = {}
        #: The interaction mode: "view", "motors", "waypoints", "freehand",
        #: or "move".
        self.mode: str = "view"
        #: True while the mechanism leaves the safe envelope of the box.
        self.out_of_box: bool = False
        #: The pivot a motor drag is holding, "A" or "B".
        self._drag_target: str | None = None
        #: The offset between the cursor and the pivot a drag holds.
        self._drag_offset: np.ndarray = np.zeros(2, dtype=np.float64)
        #: True while a freehand stroke is being recorded.
        self._stroke_active: bool = False
        #: The last recorded point of the freehand stroke.
        self._stroke_last: np.ndarray = np.zeros(2, dtype=np.float64)
        #: The raw vertices of the freehand stroke that is being recorded.
        self._stroke_points: list[np.ndarray] = []
        #: True while a curve is being dragged in the move mode.
        self._move_active: bool = False
        #: The position of the cursor when the curve drag started, in mm.
        self._move_origin: np.ndarray = np.zeros(2, dtype=np.float64)
        #: The vertices of the curve when the drag started, in mm.
        self._move_snapshot: np.ndarray = np.zeros((0, 2), dtype=np.float64)
        #: The pending Motor A of the two-click placement mode.
        self._pending_motor_a: np.ndarray | None = None

        #: Called with the pivot name and its new position while dragging.
        self.on_motor_dragged: Any = None
        #: Called with every new vertex of the drawn path.
        self.on_point_added: Any = None
        #: Called when a freehand stroke ends, with the resampled stroke.
        self.on_stroke_finished: Any = None
        #: Called for the vertices of the curve a move drag grabs.
        self.on_path_snapshot: Any = None
        #: Called with the dragged curve while a move drag is running.
        self.on_path_translated: Any = None
        #: Called when a move drag ends.
        self.on_path_drag_finished: Any = None
        #: Called with both clamped points after a valid second motor click.
        self.on_motor_pair_placed: Any = None
        #: Called with a status hint for the two-click motor placement tool.
        self.on_motor_pair_status: Any = None
        #: Called when Escape asks the window to cancel a pending interaction.
        self.on_cancel_pending: Any = None

        self.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        self.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.canvas.draw()

    def _create_overlay_artists(self) -> dict[str, Any]:
        """Create one reusable set of mechanism artists for a goal."""
        artists: dict[str, Any] = {}
        for name, linestyle in (
            ("chassis", "-"),
            ("left_proximal", "-"),
            ("left_distal", "--"),
            ("right_proximal", "-"),
            ("right_distal", "--"),
            ("toe", "-"),
        ):
            (artists[name],) = self.axes.plot(
                [], [], linestyle=linestyle, linewidth=2.0, alpha=0.80,
                label="_nolegend_", zorder=2,
            )
        (artists["motors"],) = self.axes.plot(
            [], [], "s", markersize=6, linestyle="none", alpha=0.80,
            label="_nolegend_", zorder=4,
        )
        (artists["knees"],) = self.axes.plot(
            [], [], "o", markersize=5, linestyle="none", alpha=0.80,
            label="_nolegend_", zorder=4,
        )
        (artists["foot"],) = self.axes.plot(
            [], [], "D", markersize=7, linestyle="none", alpha=0.80,
            label="_nolegend_", zorder=5,
        )
        for artist in artists.values():
            artist.set_visible(False)
        return artists

    def set_goal_overlays(
        self,
        overlays: dict[str, tuple[Any, ...]],
        checked: tuple[str, ...],
    ) -> None:
        """Attach cached goal trajectories and choose the visible ones."""
        self._overlay_data = {
            goal: overlays[goal] for goal in GOAL_ORDER if goal in overlays
        }
        self._overlay_checked = tuple(
            goal for goal in GOAL_ORDER if goal in checked and goal in self._overlay_data
        )
        self._overlay_legend_signature = None
        self._legend_signature = None
        if self._last_params is not None and self._last_frame is not None:
            self.update(
                self._last_params,
                self._last_frame,
                trace=False,
                fraction=self._last_fraction,
            )
        else:
            self._hide_overlay_artists()
            refresh_legend(self.axes)
            self.canvas.draw_idle()

    # -- trajectory ---------------------------------------------------------

    def set_trajectory(
        self,
        frames: list[AnimationFrame],
        params: MechanismParams,
        target_points: np.ndarray | None = None,
        closed: bool = False,
        secondary_points: np.ndarray | None = None,
        stair_points: np.ndarray | None = None,
    ) -> AnimationEnvelope:
        """Load a trajectory into the view and fit the axes to it.

        Parameters
        ----------
        frames : list[AnimationFrame]
            The frames of the trajectory.
        params : MechanismParams
            The link dimensions of the trajectory.
        target_points : (N, 2) float64 or None
            The target path points in mm.
        closed : bool
            True when the target path is a cycle that has to be closed.
        secondary_points : (N, 2) float64 or None
            The points of the second gait, when it is enabled.

        Returns
        -------
        AnimationEnvelope
            The bounding box the axes were fitted to.
        """
        self.envelope = self._trajectory_envelope(
            frames, params, target_points, stair_points
        )
        stairs = (
            np.asarray(stair_points, dtype=np.float64).reshape(-1, 2)
            if stair_points is not None
            else np.zeros((0, 2), dtype=np.float64)
        )
        if stairs.size:
            self.stair_context_line.set_data(stairs[:, 0], stairs[:, 1])
            self.stair_context_line.set_label("Stair terrain (point context)")
        else:
            self.stair_context_line.set_data([], [])
            self.stair_context_line.set_label("_nolegend_")
        # A new trajectory starts with a clean trail.
        self._trace.clear()
        self.trace_line.set_data([], [])
        targets = np.zeros((0, 2), dtype=np.float64)
        if target_points is not None:
            targets = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
        if targets.size:
            if closed:
                targets = np.vstack([targets, targets[0]])
            self.target_line.set_data(targets[:, 0], targets[:, 1])
        else:
            self.target_line.set_data([], [])
        second = (
            np.asarray(secondary_points, dtype=np.float64).reshape(-1, 2)
            if secondary_points is not None
            else np.zeros((0, 2), dtype=np.float64)
        )
        if second.size:
            if closed:
                second = np.vstack([second, second[0]])
            self.secondary_target_line.set_data(second[:, 0], second[:, 1])
            self.secondary_target_line.set_label("Target path B")
        else:
            self.secondary_target_line.set_data([], [])
            self.secondary_target_line.set_label("_nolegend_")
        # The legend carries the path entries, so it is built again here.
        refresh_legend(self.axes)
        self.fit_view()
        return self.envelope

    def _trajectory_envelope(
        self,
        frames: list[AnimationFrame],
        params: MechanismParams,
        target_points: np.ndarray | None,
        stair_points: np.ndarray | None = None,
    ) -> AnimationEnvelope:
        """The bounding box of the trajectory in the frame the canvas draws in.

        Parameters
        ----------
        frames : list[AnimationFrame]
            The frames of the trajectory, in chassis coordinates.
        params : MechanismParams
            The link dimensions of the trajectory.
        target_points : (N, 2) float64 or None
            The target path points, in the frame the canvas draws in.

        Returns
        -------
        AnimationEnvelope
            The bounding box of the whole trajectory.
        """
        envelope_targets = target_points
        if stair_points is not None:
            stairs = np.asarray(stair_points, dtype=np.float64).reshape(-1, 2)
            if stairs.size:
                targets = (
                    np.zeros((0, 2), dtype=np.float64)
                    if target_points is None
                    else np.asarray(target_points, dtype=np.float64).reshape(-1, 2)
                )
                envelope_targets = np.vstack((targets, stairs))
        if self.mount is None:
            return animation_envelope(frames, params, envelope_targets)
        moved = [
            replace(
                frame,
                knee_e=local_to_world(frame.knee_e, self.mount),
                knee_f=local_to_world(frame.knee_f, self.mount),
                foot=local_to_world(frame.foot, self.mount),
            )
            for frame in frames
        ]
        return animation_envelope(
            moved,
            params,
            envelope_targets,
            base_points=np.vstack((self.mount.a, self.mount.b)),
        )

    def fit_view(self) -> None:
        """Show the whole envelope with a margin around it."""
        if self.box is not None:
            margin_x = 0.05 * self.box.width_mm
            margin_y = 0.05 * self.box.height_mm
            self.axes.set_xlim(-margin_x, self.box.width_mm + margin_x)
            self.axes.set_ylim(-margin_y, self.box.height_mm + margin_y)
            self.axes.set_autoscale_on(False)
            self.canvas.draw_idle()
            self._push_home_view()
            return
        if self.envelope is None:
            return
        x_min, x_max, y_min, y_max = self.envelope.limits(self.VIEW_MARGIN)
        self.axes.set_xlim(x_min, x_max)
        self.axes.set_ylim(y_min, y_max)
        self.axes.set_autoscale_on(False)
        self.canvas.draw_idle()
        self._push_home_view()

    def _push_home_view(self) -> None:
        """Make the fitted view the home view of the navigation toolbar.

        The navigation history is dropped first, so the home button always
        returns to the view of the trajectory that is on screen.
        """
        push = getattr(self.toolbar, "push_current", None)
        if push is None:
            return
        try:
            self.toolbar.update()
            push()
        except Exception:  # noqa: BLE001 - the home view is a convenience
            pass

    # -- drawing ------------------------------------------------------------

    def update(
        self,
        params: MechanismParams,
        frame: AnimationFrame,
        trace: bool = True,
        *,
        fraction: float = 0.0,
    ) -> None:
        """Draw the classic pose or the checked synchronized goal poses."""
        self._last_params = params
        self._last_frame = frame
        self._last_fraction = float(fraction)
        if self._overlay_data:
            self._update_goal_overlays(params, frame, fraction, trace)
            return
        self._hide_overlay_artists()
        self._draw_classic_pose(params, frame, trace)

    def _draw_classic_pose(
        self,
        params: MechanismParams,
        frame: AnimationFrame,
        trace: bool = True,
    ) -> None:
        """Draw one mechanism in the classic blue/orange styling."""
        for artist in (
            self.chassis_line,
            self.left_proximal_line,
            self.left_distal_line,
            self.right_proximal_line,
            self.right_distal_line,
            self.toe_line,
            self.motor_markers,
            self.left_knee_marker,
            self.right_knee_marker,
            self.foot_marker,
            self.trace_line,
        ):
            artist.set_visible(True)
        self.motor_markers.set_label("Motors A, B")
        self.foot_marker.set_label("Foot / Toe")
        signature = tuple(link_lengths(params).values())
        if signature != self._legend_signature:
            self._legend_signature = signature
            self.sync_legend(params)

        base_left = params.base_left
        base_right = params.base_right
        knee_e = frame.knee_e
        knee_f = frame.knee_f
        foot = frame.foot
        toe = frame.toe
        if self.mount is not None:
            # The canvas draws the box, so the mechanism is placed in it.
            stack = [base_left, base_right, knee_e, knee_f, foot]
            if toe is not None:
                stack.append(toe)
            placed = local_to_world(np.vstack(stack), self.mount)
            base_left, base_right, knee_e, knee_f, foot = placed[:5]
            if toe is not None:
                toe = placed[5]
        chassis_color = "tab:red" if self.out_of_box else CHASSIS_COLOR
        left_color = "tab:red" if self.out_of_box else LEFT_COLOR
        right_color = "tab:red" if self.out_of_box else RIGHT_COLOR
        # The ground chassis runs from the pivot A to the pivot B.
        self.chassis_line.set_data(
            [base_left[0], base_right[0]], [base_left[1], base_right[1]]
        )
        self.chassis_line.set_color(chassis_color)
        # The left chain runs from the pivot A over the knee E to the foot.
        self.left_proximal_line.set_data(
            [base_left[0], knee_e[0]], [base_left[1], knee_e[1]]
        )
        self.left_proximal_line.set_color(left_color)
        self.left_distal_line.set_data(
            [knee_e[0], foot[0]], [knee_e[1], foot[1]]
        )
        self.left_distal_line.set_color(left_color)
        # The right chain runs from the pivot B over the knee F to the foot.
        self.right_proximal_line.set_data(
            [base_right[0], knee_f[0]], [base_right[1], knee_f[1]]
        )
        self.right_proximal_line.set_color(right_color)
        self.right_distal_line.set_data(
            [knee_f[0], foot[0]], [knee_f[1], foot[1]]
        )
        self.right_distal_line.set_color(right_color)
        self.motor_markers.set_data(
            [base_left[0], base_right[0]], [base_left[1], base_right[1]]
        )
        self.motor_markers.set_color(chassis_color)
        self.left_knee_marker.set_data([knee_e[0]], [knee_e[1]])
        self.left_knee_marker.set_color(left_color)
        self.right_knee_marker.set_data([knee_f[0]], [knee_f[1]])
        self.right_knee_marker.set_color(right_color)
        self.foot_marker.set_data([foot[0]], [foot[1]])
        self.foot_marker.set_color("tab:red" if self.out_of_box else FOOT_COLOR)
        # The rigid toe extension, when the leg has one.
        if toe is not None:
            self.toe_line.set_data([foot[0], toe[0]], [foot[1], toe[1]])
            self.toe_line.set_color("tab:red" if self.out_of_box else TOE_COLOR)
        else:
            self.toe_line.set_data([], [])
        if trace:
            self._extend_trace(frame)
        self.canvas.draw_idle()

    def _hide_overlay_goal(self, goal: str) -> None:
        """Hide and clear every artist owned by one unchecked goal."""
        for artist in self._overlay_artists[goal].values():
            artist.set_visible(False)
            artist.set_data([], [])
            artist.set_label("_nolegend_")

    def _hide_overlay_artists(self) -> None:
        """Hide every multi-goal artist without deleting it."""
        for goal in GOAL_ORDER:
            self._hide_overlay_goal(goal)

    def _hide_classic_pose(self, keep_motors: bool = False) -> None:
        """Hide the classic linkage, optionally leaving its two motor pivots."""
        for artist in (
            self.chassis_line,
            self.left_proximal_line,
            self.left_distal_line,
            self.right_proximal_line,
            self.right_distal_line,
            self.toe_line,
            self.left_knee_marker,
            self.right_knee_marker,
            self.foot_marker,
        ):
            artist.set_visible(False)
            artist.set_data([], [])
            artist.set_label("_nolegend_")
        self.motor_markers.set_visible(bool(keep_motors))
        self.motor_markers.set_label("Motors A, B" if keep_motors else "_nolegend_")
        if not keep_motors:
            self.motor_markers.set_data([], [])
        self.trace_line.set_visible(False)
        self.trace_line.set_data([], [])

    def _overlay_pose(self, goal: str, fraction: float) -> tuple[Any, AnimationFrame, Any]:
        """Interpolate one goal at the primary trajectory's sample fraction."""
        cached = self._overlay_data[goal]
        params, frames = cached[0], cached[1]
        mount = cached[3] if len(cached) > 3 else None
        if not frames:
            return params, AnimationFrame(
                0, 0.0, np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2),
                np.zeros(2), 0, False,
            ), mount
        return params, interpolate_frames(frames, float(fraction) % 1.0), mount

    def _draw_overlay_goal(
        self, goal: str, fraction: float, classic: bool = False
    ) -> None:
        """Make one checked goal visible and update its complete artist group."""
        params, frame, result_mount = self._overlay_pose(goal, fraction)
        artists = self._overlay_artists[goal]
        for artist in artists.values():
            artist.set_visible(True)
        for artist in artists.values():
            artist.set_label("_nolegend_")
        artists["left_proximal"].set_label(GOAL_LABELS[goal])
        if not frame.valid:
            for artist in artists.values():
                artist.set_data([], [])
            return

        base_left = np.asarray(params.base_left, dtype=np.float64)
        base_right = np.asarray(params.base_right, dtype=np.float64)
        knee_e = np.asarray(frame.knee_e, dtype=np.float64)
        knee_f = np.asarray(frame.knee_f, dtype=np.float64)
        foot = np.asarray(frame.foot, dtype=np.float64)
        toe = None if frame.toe is None else np.asarray(frame.toe, dtype=np.float64)
        mount = result_mount or self.mount
        if mount is not None:
            stack = [base_left, base_right, knee_e, knee_f, foot]
            if toe is not None:
                stack.append(toe)
            placed = local_to_world(np.vstack(stack), mount)
            base_left, base_right, knee_e, knee_f, foot = placed[:5]
            if toe is not None:
                toe = placed[5]

        goal_color = GOAL_COLORS[goal]
        segment_colors = {
            "chassis": CHASSIS_COLOR if classic else goal_color,
            "left_proximal": LEFT_COLOR if classic else goal_color,
            "left_distal": LEFT_COLOR if classic else goal_color,
            "right_proximal": RIGHT_COLOR if classic else goal_color,
            "right_distal": RIGHT_COLOR if classic else goal_color,
        }
        segments = {
            "chassis": (base_left, base_right),
            "left_proximal": (base_left, knee_e),
            "left_distal": (knee_e, foot),
            "right_proximal": (base_right, knee_f),
            "right_distal": (knee_f, foot),
        }
        for name, (start, end) in segments.items():
            artists[name].set_data([start[0], end[0]], [start[1], end[1]])
            artists[name].set_color(segment_colors[name])
        if toe is not None:
            artists["toe"].set_visible(True)
            artists["toe"].set_data([foot[0], toe[0]], [foot[1], toe[1]])
            artists["toe"].set_color(TOE_COLOR if classic else goal_color)
        else:
            artists["toe"].set_visible(False)
            artists["toe"].set_data([], [])
        artists["motors"].set_data(
            [base_left[0], base_right[0]], [base_left[1], base_right[1]]
        )
        artists["motors"].set_color(CHASSIS_COLOR if classic else goal_color)
        artists["knees"].set_data(
            [knee_e[0], knee_f[0]], [knee_e[1], knee_f[1]]
        )
        artists["knees"].set_color(LEFT_COLOR if classic else goal_color)
        artists["foot"].set_data([foot[0]], [foot[1]])
        artists["foot"].set_color(FOOT_COLOR if classic else goal_color)

    def _update_goal_overlays(
        self,
        params: MechanismParams,
        frame: AnimationFrame,
        fraction: float,
        trace: bool,
    ) -> None:
        """Synchronize every goal's visibility, coordinates, and legend entry."""
        checked = self._overlay_checked
        self._hide_classic_pose(keep_motors=True)
        self._legend_signature = None

        base_left = np.asarray(params.base_left, dtype=np.float64)
        base_right = np.asarray(params.base_right, dtype=np.float64)
        if self.mount is not None:
            base_left, base_right = local_to_world(
                np.vstack([base_left, base_right]), self.mount
            )
        self.motor_markers.set_data(
            [base_left[0], base_right[0]], [base_left[1], base_right[1]]
        )
        self.motor_markers.set_color(CHASSIS_COLOR)

        # Do not iterate only over checked goals: clearing all three groups on
        # every frame is what prevents 3 -> 2 and 2 -> 1 ghost linkages.
        for goal in GOAL_ORDER:
            if goal in checked:
                self._draw_overlay_goal(
                    goal, fraction, classic=len(checked) == 1
                )
            else:
                self._hide_overlay_goal(goal)

        signature = (checked, len(checked) == 1)
        if signature != self._overlay_legend_signature:
            self._overlay_legend_signature = signature
            refresh_legend(self.axes)
        self.canvas.draw_idle()

    def sync_legend(self, params: Any) -> None:
        """Refresh the legend with the live link lengths.

        The lengths are written into the legend labels, so the reader never
        has to look in two places for the same number. The legend keeps its
        anchor, so it never moves.

        Parameters
        ----------
        params : ExtendedLinkParams or MechanismParams
            The design the legend describes.
        """
        entries = link_legend_labels(params)
        self.chassis_line.set_label(entries["chassis"])
        self.left_proximal_line.set_label(entries["left_proximal"])
        self.left_distal_line.set_label(entries["left_distal"])
        self.right_proximal_line.set_label(entries["right_proximal"])
        self.right_distal_line.set_label(entries["right_distal"])
        toe = entries.get("toe")
        self.toe_line.set_label(toe if toe is not None else "_nolegend_")
        refresh_legend(self.axes)

    def _extend_trace(self, frame: AnimationFrame) -> None:
        """Extend the short trail that follows the foot.

        Parameters
        ----------
        frame : AnimationFrame
            The pose that was drawn.
        """
        if not frame.valid:
            return
        self._trace.append((float(frame.foot[0]), float(frame.foot[1])))
        if len(self._trace) > self.TRACE_LENGTH:
            del self._trace[: len(self._trace) - self.TRACE_LENGTH]
        points = np.asarray(self._trace, dtype=np.float64)
        self.trace_line.set_data(points[:, 0], points[:, 1])

    # -- packaging ----------------------------------------------------------

    def set_packaging(
        self,
        box: PackagingBox | None,
        mount: MotorMount | None,
    ) -> bool:
        """Show the packaging box, its wall margin, and the 5x5 grid.

        Parameters
        ----------
        box : PackagingBox or None
            The box to draw, or None to hide the overlay.
        mount : MotorMount or None
            The chassis motor placement inside the box.

        Returns
        -------
        bool
            True when the overlay was drawn again, False when the box did
            not change and the overlay was left alone.
        """
        self.mount = mount
        if box == self.box:
            # The box did not change, so the overlay stays as it is.
            self.canvas.draw_idle()
            return False
        self._clear_packaging()
        self.box = box
        if box is None:
            self.canvas.draw_idle()
            return True
        self.packaging_artists = draw_packaging_overlay(self.axes, box)
        self.canvas.draw_idle()
        return True

    def _clear_packaging(self) -> None:
        """Remove the packaging overlay from the axes."""
        artists = self.packaging_artists
        for key in ("outer_line", "inner_line", "cell_label"):
            artist = artists.get(key)
            if artist is not None:
                artist.remove()
        for artist in artists.get("clearance_patches", []):
            artist.remove()
        for artist in artists.get("grid_lines", []):
            artist.remove()
        self.packaging_artists = {}

    def set_drawn_path(
        self,
        raw_points: np.ndarray,
        smoothed_points: np.ndarray,
    ) -> None:
        """Draw the path the user drew on the canvas.

        Parameters
        ----------
        raw_points : (N, 2) float64
            The raw vertices of the drawn path, in box coordinates.
        smoothed_points : (N, 2) float64
            The smoothed vertices of the drawn path, in box coordinates.
        """
        raw = np.asarray(raw_points, dtype=np.float64).reshape(-1, 2)
        smooth = np.asarray(smoothed_points, dtype=np.float64).reshape(-1, 2)
        if smooth.size:
            self.drawn_path_line.set_data(smooth[:, 0], smooth[:, 1])
        else:
            self.drawn_path_line.set_data([], [])
        if raw.size:
            self.drawn_waypoints.set_data(raw[:, 0], raw[:, 1])
        else:
            self.drawn_waypoints.set_data([], [])
        self.canvas.draw_idle()

    def set_violations(self, points: np.ndarray, out_of_box: bool) -> None:
        """Mark the joints that leave the safe envelope of the box.

        Parameters
        ----------
        points : (M, 2) float64
            The offending points, in box coordinates.
        out_of_box : bool
            True when the mechanism leaves the safe envelope.
        """
        self.out_of_box = bool(out_of_box)
        array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if array.size:
            self.violation_markers.set_data(array[:, 0], array[:, 1])
        else:
            self.violation_markers.set_data([], [])
        self.canvas.draw_idle()

    # -- interaction --------------------------------------------------------

    def _data_point(self, event: Any) -> np.ndarray:
        """The position of a mouse event, in data coordinates.

        Parameters
        ----------
        event : Any
            The matplotlib mouse event.

        Returns
        -------
        (2,) float64
            The position, in mm.
        """
        inverse = self.axes.transData.inverted()
        x_data, y_data = inverse.transform((float(event.x), float(event.y)))
        return np.array([x_data, y_data], dtype=np.float64)

    def _clamped_point(self, event: Any) -> np.ndarray:
        """The position of a mouse event, clamped into the safe envelope.

        Parameters
        ----------
        event : Any
            The matplotlib mouse event.

        Returns
        -------
        (2,) float64
            The position, in mm, inside the safe envelope of the box.
        """
        point = self._data_point(event)
        if self.box is None:
            return point
        return self.box.clamp_point(point)

    def _motor_pixel_positions(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """The screen positions of the two chassis motors.

        Returns
        -------
        tuple[tuple[float, float], tuple[float, float]] or None
            The pixel position of pivot A and of pivot B, or None when there
            is no motor placement.
        """
        if self.mount is None:
            return None
        transform = self.axes.transData
        first = transform.transform((float(self.mount.a[0]), float(self.mount.a[1])))
        second = transform.transform((float(self.mount.b[0]), float(self.mount.b[1])))
        return (float(first[0]), float(first[1])), (float(second[0]), float(second[1]))

    def _pick_motor(self, event: Any) -> str | None:
        """The pivot under the cursor, if any.

        The pick radius is a screen distance, so a pivot stays easy to
        grab at every zoom level and on every display.

        Parameters
        ----------
        event : Any
            The matplotlib mouse event.

        Returns
        -------
        str or None
            "A" or "B" when a pivot is close enough, None otherwise.
        """
        positions = self._motor_pixel_positions()
        if positions is None:
            return None
        x = getattr(event, "x", None)
        y = getattr(event, "y", None)
        if x is None or y is None:
            return None
        (first_x, first_y), (second_x, second_y) = positions
        if math.hypot(float(x) - first_x, float(y) - first_y) <= MOTOR_PICK_RADIUS_PX:
            return "A"
        if math.hypot(float(x) - second_x, float(y) - second_y) <= MOTOR_PICK_RADIUS_PX:
            return "B"
        return None

    def _notify_motor(self, which: str, point: np.ndarray) -> None:
        """Tell the window that a chassis motor moved.

        Parameters
        ----------
        which : str
            The name of the pivot, "A" or "B".
        point : (2,) float64
            The new position, in box coordinates.
        """
        if self.on_motor_dragged is not None:
            self.on_motor_dragged(which, point)

    def _notify_point(self, point: np.ndarray) -> None:
        """Tell the window that a vertex of the drawn path was added.

        Parameters
        ----------
        point : (2,) float64
            The vertex, in box coordinates.
        """
        if self.on_point_added is not None:
            self.on_point_added(point)

    def _notify_stroke_finished(self) -> None:
        """Tell the window that a freehand stroke ended.

        The stroke is resampled at a uniform spacing first, so the vertex
        density of the drawn path does not depend on how fast the user
        dragged.
        """
        count = len(self._stroke_points)
        points = self._resampled_stroke()
        if self.on_stroke_finished is not None:
            self.on_stroke_finished(points, count)

    def _resampled_stroke(self) -> np.ndarray | None:
        """The freehand stroke, resampled at a uniform spacing.

        Returns
        -------
        (N, 2) float64 or None
            The resampled stroke, or None when the stroke was too short to
            be resampled at all.
        """
        raw = list(self._stroke_points)
        self._stroke_points = []
        if len(raw) < 2:
            return None
        points = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
        steps = np.hypot(*np.diff(points, axis=0).T)
        if float(np.sum(steps)) < 1e-6:
            # The stroke never left the spot it started at.
            return None
        # The stroke is resampled as an open polyline, so it keeps the exact
        # point it started at and the exact point it ended at. A cycle is
        # closed again by the evaluator, which adds the closing segment.
        return normalize_stroke_spacing(
            points, spacing_mm=FREEHAND_STROKE_SPACING_MM
        )

    def _request_path_snapshot(self) -> np.ndarray:
        """The vertices of the curve a move drag grabs.

        Returns
        -------
        (N, 2) float64
            The vertices of the curve, in the frame the canvas draws in.
        """
        if self.on_path_snapshot is None:
            return np.zeros((0, 2), dtype=np.float64)
        points = self.on_path_snapshot()
        if points is None:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray(points, dtype=np.float64).reshape(-1, 2)

    def _notify_path_translated(
        self, snapshot: np.ndarray, delta: np.ndarray
    ) -> None:
        """Tell the window that the dragged curve moved.

        Parameters
        ----------
        snapshot : (N, 2) float64
            The vertices of the curve when the drag started.
        delta : (2,) float64
            The drag of the mouse since the press, in mm.
        """
        if self.on_path_translated is not None:
            self.on_path_translated(snapshot, delta)

    def _notify_path_drag_finished(self) -> None:
        """Tell the window that a curve drag ended."""
        if self.on_path_drag_finished is not None:
            self.on_path_drag_finished()

    def _toolbar_is_active(self) -> bool:
        """True when the navigation toolbar runs a pan or zoom mode.

        Returns
        -------
        bool
            True when the toolbar handles the mouse on its own.
        """
        return bool(getattr(self.toolbar, "mode", None))

    @staticmethod
    def _is_left_button(button: Any) -> bool:
        """True when a matplotlib mouse button is the left one.

        Parameters
        ----------
        button : Any
            The button of the event. Matplotlib hands out an int or a
            MouseButton, but a backend may hand out a name.

        Returns
        -------
        bool
            True for the left mouse button.
        """
        try:
            return int(button) == int(MouseButton.LEFT)
        except (TypeError, ValueError):
            return str(button).strip().lower() == "left"

    @staticmethod
    def _is_right_button(button: Any) -> bool:
        """True when a matplotlib mouse button is the right one.

        Parameters
        ----------
        button : Any
            The button of the event.

        Returns
        -------
        bool
            True for the right mouse button.
        """
        try:
            return int(button) == int(MouseButton.RIGHT)
        except (TypeError, ValueError):
            return str(button).strip().lower() == "right"

    @staticmethod
    def _is_middle_button(button: Any) -> bool:
        """True when a matplotlib mouse button is the middle one.

        Parameters
        ----------
        button : Any
            The button of the event.

        Returns
        -------
        bool
            True for the middle mouse button.
        """
        try:
            return int(button) == int(MouseButton.MIDDLE)
        except (TypeError, ValueError):
            return str(button).strip().lower() == "middle"

    def disable_toolbar_pan(self) -> None:
        """Turn the pan and the zoom mode of the toolbar off.

        The two modes of the navigation toolbar grab the left mouse button,
        which is the button the canvas uses to place a motor and to draw.
        """
        for action in self.toolbar.actions():
            if action.text() in ("Pan", "Zoom") and action.isChecked():
                action.setChecked(False)
        if getattr(self.toolbar, "mode", ""):
            self.toolbar.mode = ""

    def set_dimension_card(self, rows: list[tuple[str, str, str]]) -> None:
        """Draw or refresh the stationary dimension and robustness card.

        Parameters
        ----------
        rows : list[tuple[str, str, str]]
            The rows of the card: a label, a value, and a colour.
        """
        if not rows:
            return
        if self._card_artists:
            update_dimension_card(self._card_artists, rows)
        else:
            self._card_artists = draw_dimension_card(self.axes, rows)
        self.canvas.draw_idle()

    def _motor_pair_status(self, message: str) -> None:
        """Publish a two-click placement hint to the window."""
        if self.on_motor_pair_status is not None:
            self.on_motor_pair_status(message)

    def cancel_motor_pair(self) -> bool:
        """Clear a pending Motor A and its rubber-band preview."""
        pending = self._pending_motor_a is not None
        self._pending_motor_a = None
        self.pending_motor_marker.set_data([], [])
        self.motor_rubber_band.set_data([], [])
        if pending:
            self._motor_pair_status("Motor placement cancelled")
        self.canvas.draw_idle()
        return pending

    def _place_motor_pair_point(self, point: np.ndarray) -> None:
        """Consume one clamped click of the Motor A -> B placement tool."""
        if self._pending_motor_a is None:
            self._pending_motor_a = np.asarray(point, dtype=np.float64).reshape(2).copy()
            self.pending_motor_marker.set_data(
                [float(self._pending_motor_a[0])], [float(self._pending_motor_a[1])]
            )
            self.motor_rubber_band.set_data([], [])
            self._motor_pair_status("Motor A placed — click to place Motor B")
            self.canvas.draw_idle()
            return

        first = self._pending_motor_a
        second = np.asarray(point, dtype=np.float64).reshape(2)
        if float(np.hypot(*(second - first))) < MIN_MOTOR_SPACING_MM:
            self._motor_pair_status("Motors A and B must be at least 10 mm apart")
            self.canvas.draw_idle()
            return
        self._pending_motor_a = None
        self.pending_motor_marker.set_data([], [])
        self.motor_rubber_band.set_data([], [])
        if self.on_motor_pair_placed is not None:
            self.on_motor_pair_placed(first.copy(), second.copy())
        self.canvas.draw_idle()

    def on_key_press(self, event: Any) -> None:
        """Cancel a pending first click when the canvas receives Escape."""
        if str(getattr(event, "key", "")).strip().lower() in ("escape", "esc"):
            if self.on_cancel_pending is not None:
                self.on_cancel_pending()
            else:
                self.cancel_motor_pair()

    def on_scroll(self, event: Any) -> None:
        """Zoom about the cursor when the wheel turns over the axes.

        Parameters
        ----------
        event : Any
            The matplotlib scroll event.
        """
        if event.inaxes is not self.axes:
            return
        step = int(getattr(event, "step", 0) or 0)
        if step == 0:
            button = str(getattr(event, "button", ""))
            step = 1 if button == "up" else -1 if button == "down" else 0
        if step == 0:
            return
        factor = self.WHEEL_FACTOR if step > 0 else 1.0 / self.WHEEL_FACTOR
        self._zoom_at(event.x, event.y, factor)

    def _zoom_at(self, x_pixels: float, y_pixels: float, factor: float) -> None:
        """Scale the view about one point given in display pixels.

        Parameters
        ----------
        x_pixels, y_pixels : float
            The point to keep fixed, in display pixels.
        factor : float
            The factor the span is multiplied with.
        """
        inverse = self.axes.transData.inverted()
        x_data, y_data = inverse.transform((float(x_pixels), float(y_pixels)))
        x_min, x_max = self.axes.get_xlim()
        y_min, y_max = self.axes.get_ylim()
        if x_max <= x_min or y_max <= y_min:
            return
        # Every point keeps its place relative to the cursor, so the point
        # under the cursor stays under the cursor.
        self.axes.set_xlim(
            x_data + (x_min - x_data) * factor,
            x_data + (x_max - x_data) * factor,
        )
        self.axes.set_ylim(
            y_data + (y_min - y_data) * factor,
            y_data + (y_max - y_data) * factor,
        )
        self.axes.set_autoscale_on(False)
        self.canvas.draw_idle()

    def on_press(self, event: Any) -> None:
        """Start the interaction the current mode asks for.

        In the view mode a left drag pans the canvas. In the motor mode a
        left press on a pivot drags it. In the two drawing modes a left
        press appends a vertex, and a left drag records a freehand stroke.
        In the move mode a left drag slides the whole curve along with the
        mouse.

        Parameters
        ----------
        event : Any
            The matplotlib button press event.
        """
        button = getattr(event, "button", None)
        if button is None:
            return
        if event.inaxes is not self.axes:
            return
        if event.x is None or event.y is None:
            return

        # The right and the middle button always pan the viewport, in every
        # mode. That keeps the panning clear of the motor dragging.
        if self._is_right_button(button) or self._is_middle_button(button):
            self._pan_origin = (float(event.x), float(event.y))
            self._pan_limits = (self.axes.get_xlim(), self.axes.get_ylim())
            self.canvas.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if not self._is_left_button(button):
            return
        if self._toolbar_is_active():
            return

        point = self._clamped_point(event)
        which = self._pick_motor(event)
        if which is not None and self.mode in ("motors", "view"):
            # A pivot can be grabbed directly, in the view mode as well.
            self._drag_target = which
            origin = self.mount.a if which == "A" else self.mount.b
            self._drag_offset = point - origin
            self._notify_motor(which, point - self._drag_offset)
            self.canvas.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.canvas.draw_idle()
            return
        if self.mode == "motor_pair":
            self._place_motor_pair_point(point)
            return
        if self.mode == "waypoints":
            self._notify_point(point)
            return
        if self.mode == "freehand":
            self._stroke_active = True
            self._stroke_last = point
            self._stroke_points = [point]
            self._notify_point(point)
            return
        if self.mode == "move":
            # The curve is grabbed as a whole, so the drag is measured from
            # the raw cursor position and not from the clamped one.
            self._move_active = True
            self._move_origin = self._data_point(event)
            self._move_snapshot = self._request_path_snapshot()
            self.canvas.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.canvas.draw_idle()
            return

        self._pan_origin = (float(event.x), float(event.y))
        self._pan_limits = (self.axes.get_xlim(), self.axes.get_ylim())

    def on_motion(self, event: Any) -> None:
        """Carry the current interaction out.

        Parameters
        ----------
        event : Any
            The matplotlib motion event.
        """
        if event.x is None or event.y is None:
            return
        if self.mode == "motor_pair" and self._pending_motor_a is not None:
            cursor = self._data_point(event)
            first = self._pending_motor_a
            self.motor_rubber_band.set_data(
                [float(first[0]), float(cursor[0])],
                [float(first[1]), float(cursor[1])],
            )
            self.canvas.draw_idle()
            return
        if self._drag_target is not None:
            point = self._clamped_point(event)
            self._notify_motor(self._drag_target, point - self._drag_offset)
            return
        if self._move_active:
            point = self._data_point(event)
            self._notify_path_translated(self._move_snapshot, point - self._move_origin)
            return
        if self._stroke_active:
            point = self._clamped_point(event)
            gap = float(np.hypot(*(point - self._stroke_last)))
            if gap >= FREEHAND_JITTER_TOL_MM:
                # Micro-jitter of the hand is ignored, so a shaky stroke
                # does not fill the path with pointless vertices.
                self._stroke_last = point
                self._stroke_points.append(point)
                self._notify_point(point)
            return
        if self._pan_origin is None or self._pan_limits is None:
            self._update_motor_hover(event)
            return
        inverse = self.axes.transData.inverted()
        x_start, y_start = inverse.transform(self._pan_origin)
        x_now, y_now = inverse.transform((float(event.x), float(event.y)))
        (x_min, x_max), (y_min, y_max) = self._pan_limits
        shift_x = x_start - x_now
        shift_y = y_start - y_now
        self.axes.set_xlim(x_min + shift_x, x_max + shift_x)
        self.axes.set_ylim(y_min + shift_y, y_max + shift_y)
        self.axes.set_autoscale_on(False)
        self.canvas.draw_idle()

    def _update_motor_hover(self, event: Any) -> None:
        """Show the halo of the pivot under the cursor.

        Parameters
        ----------
        event : Any
            The matplotlib motion event.
        """
        which = self._pick_motor(event)
        if which is None or self.mount is None:
            self.motor_halo.set_data([], [])
            self.canvas.setCursor(Qt.CursorShape.ArrowCursor)
            self.canvas.draw_idle()
            return
        origin = self.mount.a if which == "A" else self.mount.b
        self.motor_halo.set_data([float(origin[0])], [float(origin[1])])
        self.canvas.setCursor(Qt.CursorShape.OpenHandCursor)
        self.canvas.draw_idle()

    def on_release(self, event: Any) -> None:
        """End the current interaction.

        Parameters
        ----------
        event : Any
            The matplotlib button release event.
        """
        if self._drag_target is not None:
            self._drag_target = None
        if self._stroke_active:
            self._stroke_active = False
            self._notify_stroke_finished()
        if self._move_active:
            self._move_active = False
            self._move_snapshot = np.zeros((0, 2), dtype=np.float64)
            self._notify_path_drag_finished()
        self._pan_origin = None
        self._pan_limits = None
        self.canvas.setCursor(Qt.CursorShape.ArrowCursor)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def run(path: str | Path | None = None, closed: bool = False) -> int:
    """Start the Qt application and show the window.

    Parameters
    ----------
    path : str or Path or None
        An optional CSV task path to load at startup.
    closed : bool
        True to treat the loaded path as cyclic.

    Returns
    -------
    int
        The exit code of the Qt event loop.
    """
    application = QApplication.instance()
    owns = application is None
    if owns:
        application = QApplication(sys.argv)
    window = MainWindow()
    if path is not None:
        window.load_csv(path, closed=closed)
    window.show()
    if not owns:
        return 0
    return int(application.exec())


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Parameters
    ----------
    argv : list[str] or None
        The arguments to parse. ``sys.argv[1:]`` when None.

    Returns
    -------
    int
        The process exit code.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="five-bar",
        description="Dimensional optimization of a planar five-bar leg mechanism.",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="CSV file with the x,y foot positions in mm to load at startup",
    )
    parser.add_argument(
        "--closed",
        action="store_true",
        help="treat the imported path as a closed cycle",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version and exit",
    )
    arguments = parser.parse_args(argv)

    if arguments.version:
        from . import __version__

        print(f"five-bar {__version__}")
        return 0

    return run(path=arguments.path, closed=arguments.closed)


if __name__ == "__main__":  # pragma: no cover - exercised through the console script
    raise SystemExit(main())

"""Advanced leg engine: asymmetric links, rigid toe, dual gait, robustness.

This module is the headless half of Task 06. It generalises the symmetric
five-bar of spec.md to

* **asymmetric link lengths** -- the left chain carries a_l and b_l, the
  right chain carries a_r and b_r;
* a **rigid foot/toe extension** -- a toe of toe_length_mm welded to the
  left distal shin, at toe_angle_deg from the shin's own direction;
* a **knee ground-strike guard** -- the knees may never drop below the
  active end effector;
* a **dual path** ("multi gait") -- one linkage has to satisfy a flat walk
  path *and* an elevated stair path in the same working mode;
* **fabrication tolerance robustness** -- the design is re-checked at the
  corners of a +-tol_mm box around its link lengths.

Nothing here imports Qt, so the whole engine runs on a machine with no
display. The conventions of spec.md hold: millimetres, radians in
(-pi, pi], the base pivots A = (0, 0) and B = (d, 0).

The rigid toe is a triangle welded to the left distal shin. With

    delta      = deg2rad(toe_angle_deg)
    b_eff      = hypot(b_l + toe_length_mm * cos(delta), toe_length_mm * sin(delta))
    alpha_ext  = atan2(toe_length_mm * sin(delta), b_l + toe_length_mm * cos(delta))

the toe tip T sits at a fixed distance b_eff from the knee E and at a
fixed angle alpha_ext from the shin direction E -> P. The inverse
kinematics therefore works backwards from the toe tip: the left chain is
solved for E with the radius b_eff, the shin direction is recovered as
phi1 = psi1 - alpha_ext with psi1 the direction of E -> T, and the foot P
follows at the distance b_l.

The forward kinematics is the mirror image: the foot is the intersection of
circle(E, b_l) and circle(F, b_r), and the toe follows at the distance
toe_length_mm from the foot, rotated by delta away from the shin direction.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import differential_evolution

from .evaluator import resample_path
from .kinematics import TOL, angle_diff, chain_knees, wrap_to_pi
from .optimizer import _seed_keyword
from .packaging import (
    ENVELOPE_PENALTY_WEIGHT,
    MotorMount,
    PackagingBox,
    local_to_world,
    slide_bounds,
    spacing_is_pinned,
    world_to_local,
)
from .types import VIOLATION_KEYS, EvalConfig, TaskPath

__all__ = [
    "EXTENDED_VIOLATION_KEYS",
    "OBJECTIVE_MODES",
    "GROUND_PENALTY_WEIGHT",
    "PENALTY_FLOOR_MARGIN_MM",
    "DEFAULT_TOLERANCE_MM",
    "ExtendedLinkParams",
    "ExtendedReport",
    "ExtendedDualReport",
    "ToleranceReport",
    "ExtendedOptimizationResult",
    "extended_ik",
    "extended_fk",
    "extended_margins",
    "evaluate_extended_design",
    "evaluate_extended_dual",
    "check_tolerance_robustness",
    "optimize_extended_design",
]

#: Every violation term an extended report may carry: the eight core terms of
#: spec.md section 7.1 plus the packaging envelope and the ground guard.
EXTENDED_VIOLATION_KEYS: tuple[str, ...] = VIOLATION_KEYS + ("envelope", "ground")

#: The three optimisation goals of Task 06 section 4.
OBJECTIVE_MODES: tuple[str, ...] = ("size", "balanced", "robust")

#: The weight of the ground-guard violation inside the infeasibility penalty.
GROUND_PENALTY_WEIGHT = 1000.0

#: The gap between the largest feasible length and the penalty floor, in mm.
PENALTY_FLOOR_MARGIN_MM = 2000.0

#: The default fabrication tolerance of the robustness check, in mm.
DEFAULT_TOLERANCE_MM = 0.5


# --------------------------------------------------------------------------
# The design
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExtendedLinkParams:
    """The link dimensions of one extended candidate design.

    Attributes
    ----------
    d : float
        Base pivot spacing in mm, d > 0. A = (0, 0), B = (d, 0).
    a_l, b_l : float
        Proximal and distal length of the left chain in mm, both > 0.
        The left chain runs A -> E -> P.
    a_r, b_r : float
        Proximal and distal length of the right chain in mm, both > 0.
        The right chain runs B -> F -> P.
    toe_length_mm : float
        Length of the rigid toe welded to the left distal shin, in mm,
        >= 0. Zero means the leg has no toe.
    toe_angle_deg : float
        The angle of the toe relative to the shin direction, in degrees,
        in (-180, 180]. Zero means a straight continuation of E -> P.
    """

    d: float
    a_l: float
    b_l: float
    a_r: float
    b_r: float
    toe_length_mm: float = 0.0
    toe_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        """Validate the five lengths, the toe length, and the toe angle.

        Raises
        ------
        ValueError
            When a length is not finite and positive, when the toe length is
            negative, or when the toe angle leaves (-180, 180].
        """
        for name in ("d", "a_l", "b_l", "a_r", "b_r"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"{name} must be a finite positive length in mm, got {value!r}"
                )
            object.__setattr__(self, name, value)
        toe = float(self.toe_length_mm)
        if not math.isfinite(toe) or toe < 0.0:
            raise ValueError(
                f"toe_length_mm must be finite and non-negative, got {toe!r}"
            )
        object.__setattr__(self, "toe_length_mm", toe)
        angle = float(self.toe_angle_deg)
        if not math.isfinite(angle) or not (-180.0 < angle <= 180.0):
            raise ValueError(f"toe_angle_deg must lie in (-180, 180], got {angle!r}")
        object.__setattr__(self, "toe_angle_deg", angle)

    @classmethod
    def from_symmetric(
        cls,
        d: float,
        a: float,
        b: float,
        toe_length_mm: float = 0.0,
        toe_angle_deg: float = 0.0,
    ) -> "ExtendedLinkParams":
        """Build a design whose two chains carry the same lengths.

        Parameters
        ----------
        d : float
            Base pivot spacing in mm.
        a : float
            Proximal length of both chains in mm.
        b : float
            Distal length of both chains in mm.
        toe_length_mm : float
            Length of the rigid toe in mm.
        toe_angle_deg : float
            Angle of the toe relative to the shin, in degrees.

        Returns
        -------
        ExtendedLinkParams
            The design with a_l = a_r = a and b_l = b_r = b.
        """
        return cls(
            d=float(d),
            a_l=float(a),
            b_l=float(b),
            a_r=float(a),
            b_r=float(b),
            toe_length_mm=float(toe_length_mm),
            toe_angle_deg=float(toe_angle_deg),
        )

    @property
    def delta_rad(self) -> float:
        """The toe angle in radians."""
        return math.radians(self.toe_angle_deg)

    @property
    def b_eff(self) -> float:
        """The distance from the knee E to the toe tip T, in mm.

        This is the hypotenuse of the rigid shin triangle E - P - T.
        """
        delta = self.delta_rad
        return math.hypot(
            self.b_l + self.toe_length_mm * math.cos(delta),
            self.toe_length_mm * math.sin(delta),
        )

    @property
    def alpha_ext(self) -> float:
        """The angle of E -> T relative to the shin E -> P, in radians."""
        delta = self.delta_rad
        return math.atan2(
            self.toe_length_mm * math.sin(delta),
            self.b_l + self.toe_length_mm * math.cos(delta),
        )

    @property
    def total_length(self) -> float:
        """The objective L(x) = a_l + b_l + a_r + b_r + toe_length_mm in mm."""
        return self.a_l + self.b_l + self.a_r + self.b_r + self.toe_length_mm

    @property
    def is_symmetric(self) -> bool:
        """True when the two chains carry the same lengths."""
        return (
            math.isclose(self.a_l, self.a_r, rel_tol=0.0, abs_tol=1e-12)
            and math.isclose(self.b_l, self.b_r, rel_tol=0.0, abs_tol=1e-12)
        )

    @property
    def base_left(self) -> np.ndarray:
        """(2,) float64 position of pivot A in mm."""
        return np.array([0.0, 0.0], dtype=np.float64)

    @property
    def base_right(self) -> np.ndarray:
        """(2,) float64 position of pivot B in mm."""
        return np.array([self.d, 0.0], dtype=np.float64)

    def as_array(self) -> np.ndarray:
        """(5,) float64 design vector [d, a_l, b_l, a_r, b_r] in mm."""
        return np.array(
            [self.d, self.a_l, self.b_l, self.a_r, self.b_r], dtype=np.float64
        )

    def with_lengths(
        self,
        a_l: float | None = None,
        b_l: float | None = None,
        a_r: float | None = None,
        b_r: float | None = None,
    ) -> "ExtendedLinkParams":
        """A copy of this design with some of its link lengths replaced.

        Parameters
        ----------
        a_l, b_l, a_r, b_r : float or None
            The new lengths in mm. None keeps the current value.

        Returns
        -------
        ExtendedLinkParams
            The changed design.
        """
        return replace(
            self,
            a_l=self.a_l if a_l is None else float(a_l),
            b_l=self.b_l if b_l is None else float(b_l),
            a_r=self.a_r if a_r is None else float(a_r),
            b_r=self.b_r if b_r is None else float(b_r),
        )


# --------------------------------------------------------------------------
# Kinematics
# --------------------------------------------------------------------------


def _as_targets(targets: np.ndarray) -> np.ndarray:
    """Coerce a target array into an (N, 2) float64 array.

    Parameters
    ----------
    targets : (N, 2) float64 or (2,) float64
        The target positions in mm.

    Returns
    -------
    (N, 2) float64
        The targets, always with one row or more.
    """
    array = np.asarray(targets, dtype=np.float64)
    if array.ndim == 1:
        if array.size != 2:
            raise ValueError(f"a target must hold two coordinates, got {array.size}")
        return array.reshape(1, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"targets must have shape (N, 2), got {array.shape}")
    return array


def extended_ik(
    params: ExtendedLinkParams,
    targets: np.ndarray,
    mode: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Inverse kinematics of the extended leg, for many targets at once.

    The targets are the **toe tips** T. The left knee E is solved with the
    radius b_eff, the shin direction follows from the rigid triangle, and
    the right knee F is solved for the foot P.

    Parameters
    ----------
    params : ExtendedLinkParams
        The link dimensions.
    targets : (N, 2) float64
        The target toe positions in mm.
    mode : (int, int)
        The working mode (sigma_L, sigma_R), each in {-1, +1}.

    Returns
    -------
    dict[str, np.ndarray]
        "E", "F", "P", "T", and "q" of shape (N, 2), "status_left" and
        "status_right" of shape (N,) int8, and "dist_left" and "dist_right"
        of shape (N,) float64. The positions hold NaN where the requested
        branch does not exist.
    """
    array = _as_targets(targets)
    count = int(array.shape[0])
    sigma_left, sigma_right = int(mode[0]), int(mode[1])

    knees_e, status_left, dist_left = chain_knees(
        array, params.base_left, params.a_l, params.b_eff, sigma_left
    )

    # The shin direction follows from the rigid triangle: psi1 points at the
    # toe, and the shin sits alpha_ext away from it.
    delta = array - knees_e
    psi1 = np.arctan2(delta[:, 1], delta[:, 0])
    phi1 = psi1 - params.alpha_ext
    feet = knees_e + params.b_l * np.column_stack((np.cos(phi1), np.sin(phi1)))
    # A left chain that does not exist leaves the foot undefined.
    missing_left = ~np.all(np.isfinite(knees_e), axis=1)
    feet[missing_left] = np.nan

    knees_f, status_right, dist_right = chain_knees(
        feet, params.base_right, params.a_r, params.b_r, sigma_right
    )
    missing_right = ~np.all(np.isfinite(knees_f), axis=1)
    knees_f[missing_right] = np.nan
    # A left chain that does not exist leaves the foot undefined, so the
    # right chain cannot be reached either. The status says so explicitly,
    # because the chain solver cannot tell an undefined target from a
    # reachable one.
    status_right = np.where(missing_left, np.int8(1), status_right).astype(np.int8)
    dist_right = np.where(missing_left, np.nan, dist_right)

    angles = np.column_stack(
        (
            np.arctan2(knees_e[:, 1], knees_e[:, 0]),
            np.arctan2(knees_f[:, 1], knees_f[:, 0] - params.d),
        )
    )
    angles = wrap_to_pi(angles)
    angles[missing_left | missing_right] = np.nan

    return {
        "E": knees_e,
        "F": knees_f,
        "P": feet,
        "T": array.copy(),
        "q": angles,
        "status_left": status_left,
        "status_right": status_right,
        "dist_left": dist_left,
        "dist_right": dist_right,
    }


def extended_fk(
    params: ExtendedLinkParams,
    q: np.ndarray,
    branch: int | None = None,
) -> dict[str, np.ndarray]:
    """Forward kinematics of the extended leg, for many poses at once.

    The foot is the intersection of circle(E, b_l) and circle(F, b_r); the
    two radii differ, so the intersection is not the midpoint of E -> F any
    more.

    Parameters
    ----------
    params : ExtendedLinkParams
        The link dimensions.
    q : (N, 2) float64
        The actuated angles [q1, q2] in radians.
    branch : int or None
        The requested sigma_FK in {-1, +1}. None selects no root.

    Returns
    -------
    dict[str, np.ndarray]
        "E", "F", "P", and "T" of shape (N, 2), "roots" of shape (N, 2, 2),
        "signs" of shape (N, 2) int8, "valid" of shape (N,) bool, and
        "degenerate" of shape (N,) bool. Slot 0 of the root axis holds the
        -1 branch and slot 1 the +1 branch.
    """
    angles = np.asarray(q, dtype=np.float64)
    if angles.ndim != 2 or angles.shape[1] != 2:
        raise ValueError(f"q must have shape (N, 2), got {angles.shape}")
    count = int(angles.shape[0])

    knees_e = np.column_stack(
        (
            params.a_l * np.cos(angles[:, 0]),
            params.a_l * np.sin(angles[:, 0]),
        )
    )
    knees_f = np.column_stack(
        (
            params.d + params.a_r * np.cos(angles[:, 1]),
            params.a_r * np.sin(angles[:, 1]),
        )
    )

    delta = knees_f - knees_e
    dist = np.hypot(delta[:, 0], delta[:, 1])
    safe = np.where(dist > TOL, dist, 1.0)
    e = delta / safe[:, None]
    x = np.where(
        dist > TOL,
        (dist * dist + params.b_l * params.b_l - params.b_r * params.b_r)
        / (2.0 * safe),
        0.0,
    )
    h = np.sqrt(np.maximum(params.b_l * params.b_l - x * x, 0.0))
    n = np.column_stack((-e[:, 1], e[:, 0]))
    middle = knees_e + x[:, None] * e

    degenerate = dist <= TOL
    disjoint = (dist > params.b_l + params.b_r) | (dist < abs(params.b_l - params.b_r))
    ordinary = ~degenerate & ~disjoint

    roots = np.full((count, 2, 2), np.nan, dtype=np.float64)
    signs = np.zeros((count, 2), dtype=np.int8)

    ordinary_index = np.flatnonzero(ordinary)
    roots[ordinary_index, 0, :] = (
        middle[ordinary_index] - h[ordinary_index, None] * n[ordinary_index]
    )
    roots[ordinary_index, 1, :] = (
        middle[ordinary_index] + h[ordinary_index, None] * n[ordinary_index]
    )
    signs[ordinary_index, 0] = -1
    signs[ordinary_index, 1] = 1

    # A tangent pair has a single root, and the convention gives it +1.
    tangent = (
        ~degenerate
        & ~ordinary
        & (np.abs(dist - (params.b_l + params.b_r)) <= TOL)
    )
    tangent_index = np.flatnonzero(tangent)
    roots[tangent_index, 1, :] = knees_e[tangent_index] + params.b_l * e[tangent_index]
    signs[tangent_index, 1] = 1

    valid = ordinary | tangent

    selected = np.full(count, -1, dtype=np.int64)
    if branch is not None:
        wanted = int(branch)
        if wanted == 1:
            selected = np.where(signs[:, 1] == 1, 1, -1)
        elif wanted == -1:
            selected = np.where(signs[:, 0] == -1, 0, -1)
        else:
            raise ValueError(f"branch must be -1 or +1, got {branch!r}")

    feet = np.full((count, 2), np.nan, dtype=np.float64)
    chosen_mask = selected >= 0
    chosen = np.flatnonzero(chosen_mask)
    feet[chosen] = roots[chosen, selected[chosen]]

    shin = np.arctan2(feet[:, 1] - knees_e[:, 1], feet[:, 0] - knees_e[:, 0])
    toe = feet + params.toe_length_mm * np.column_stack(
        (np.cos(shin + params.delta_rad), np.sin(shin + params.delta_rad))
    )
    toe[~chosen_mask] = np.nan

    return {
        "E": knees_e,
        "F": knees_f,
        "P": feet,
        "T": toe,
        "roots": roots,
        "signs": signs,
        "valid": valid,
        "degenerate": degenerate,
    }


def extended_margins(
    params: ExtendedLinkParams,
    q: np.ndarray,
    p: np.ndarray,
    toe: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Singularity margins of the extended leg.

    The type-1 margin of the left chain is the smaller of the knee angle and
    the shin angle: with a toe the left chain is singular when the knee, the
    shin, and the toe are collinear, so both angles count. The type-2 margin
    is the collinearity of the hinge E - P - F and does not change.

    Parameters
    ----------
    params : ExtendedLinkParams
        The link dimensions.
    q : (N, 2) float64
        The actuated angles in radians.
    p : (N, 2) float64
        The foot positions in mm.
    toe : (N, 2) float64 or None
        The toe positions in mm. None assumes a straight shin.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        mu1, mu2, det_A, and det_B, each (N,) float64.
    """
    angles = np.asarray(q, dtype=np.float64)
    feet = np.asarray(p, dtype=np.float64)
    if angles.ndim != 2 or angles.shape[1] != 2:
        raise ValueError(f"q must have shape (N, 2), got {angles.shape}")
    if feet.shape != angles.shape:
        raise ValueError(f"p must have shape {angles.shape}, got {feet.shape}")

    knees_e = np.column_stack(
        (
            params.a_l * np.cos(angles[:, 0]),
            params.a_l * np.sin(angles[:, 0]),
        )
    )
    knees_f = np.column_stack(
        (
            params.d + params.a_r * np.cos(angles[:, 1]),
            params.a_r * np.sin(angles[:, 1]),
        )
    )

    u1 = (feet - knees_e) / params.b_l
    u2 = (feet - knees_f) / params.b_r
    phi1 = np.arctan2(u1[:, 1], u1[:, 0])
    phi2 = np.arctan2(u2[:, 1], u2[:, 0])

    sin1 = np.sin(phi1 - angles[:, 0])
    sin2 = np.sin(phi2 - angles[:, 1])

    if params.toe_length_mm > 0.0 and toe is not None:
        tips = np.asarray(toe, dtype=np.float64)
        u_toe = (tips - knees_e) / params.b_eff
        psi1 = np.arctan2(u_toe[:, 1], u_toe[:, 0])
        sin_toe = np.sin(psi1 - angles[:, 0])
        mu1 = np.minimum(np.minimum(np.abs(sin_toe), np.abs(sin1)), np.abs(sin2))
    else:
        mu1 = np.minimum(np.abs(sin1), np.abs(sin2))

    det_a = u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]
    mu2 = np.abs(det_a)
    det_b = (params.a_l * params.a_r) * (sin1 * sin2)
    return mu1, mu2, det_a, det_b


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------


def _nanmin(values: np.ndarray) -> float:
    """The smallest finite value of an array, or NaN when there is none."""
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.min(finite))


def _min_finite(*values: float) -> float:
    """The smallest of the finite values, or NaN when there is none.

    The built-in min propagates NaN in an order-dependent way, which would
    make a report with one undefined margin look defined or undefined at
    random. This helper ignores the undefined values instead.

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


@dataclass(frozen=True, slots=True, eq=False)
class ExtendedReport:
    """The verdict of one extended design along one path.

    The report carries the core evaluation of the design, the packaging
    envelope check, and the ground-strike guard. Every per-sample array
    holds NaN at an invalid sample.

    Attributes
    ----------
    feasible : bool
        True when no violation term is positive.
    length : float
        L(x) = a_l + b_l + a_r + b_r + toe_length_mm in mm.
    objective : float
        The length when the design is feasible, the penalty otherwise.
    penalty : float
        The infeasibility penalty, zero when the design is feasible.
    rejection_reasons : tuple[str, ...]
        The sorted, unique rejection codes.
    violations : Mapping[str, float]
        The ten violation terms, each >= 0.
    valid : (N,) bool
        True where the requested mode existed and the reconstruction worked.
    sigma_fk : (N,) int8
        The tracked forward-kinematics branch per sample, 0 when invalid.
    q, q_wrapped : (N, 2) float64
        The tracked actuated angles in radians.
    p : (N, 2) float64
        The reconstructed foot positions in mm.
    toe : (N, 2) float64
        The reconstructed toe positions in mm.
    knee_e, knee_f : (N, 2) float64
        The tracked knee positions in mm, in the chassis frame.
    p_target : (N, 2) float64
        The resampled toe targets in mm, in the chassis frame.
    mu1, mu2 : (N,) float64
        The singularity margins per sample.
    max_fk_residual : float
        The largest |T_FK - T_target| over the valid samples, in mm.
    max_loop_residual : float
        The largest loop-closure residual over the valid samples, in mm.
    max_step_deg : float
        The largest wrapped angle step between valid neighbours, in degrees.
    boundary_step_deg : float or None
        The closed-path boundary step in degrees, None for an open path.
    ground_violation : float
        The summed downward overshoot of the knees below the end effector,
        in mm.
    envelope_violation : float
        The summed overshoot of the tracked points outside the safe
        envelope, in mm.
    params : ExtendedLinkParams
        The design the report belongs to.
    path_name : str
        The name of the evaluated path.
    box : PackagingBox or None
        The box the envelope was checked against.
    mount : MotorMount or None
        The motor placement the envelope was checked against.
    ground_guard_enabled : bool
        True when the ground-strike guard was active.
    ground_clearance_mm : float
        The clearance the ground-strike guard demanded, in mm.
    """

    feasible: bool
    length: float
    objective: float
    penalty: float
    rejection_reasons: tuple[str, ...]
    violations: Mapping[str, float]
    valid: np.ndarray
    sigma_fk: np.ndarray
    q: np.ndarray
    q_wrapped: np.ndarray
    p: np.ndarray
    toe: np.ndarray
    knee_e: np.ndarray
    knee_f: np.ndarray
    p_target: np.ndarray
    mu1: np.ndarray
    mu2: np.ndarray
    max_fk_residual: float
    max_loop_residual: float
    max_step_deg: float
    boundary_step_deg: float | None
    ground_violation: float
    envelope_violation: float
    params: ExtendedLinkParams
    path_name: str
    box: PackagingBox | None = None
    mount: MotorMount | None = None
    ground_guard_enabled: bool = True
    ground_clearance_mm: float = 0.0

    @property
    def obs_mu1_min(self) -> float:
        """The smallest observed mu1 over the valid samples."""
        valid = np.asarray(self.valid, dtype=bool).reshape(-1)
        return _nanmin(np.asarray(self.mu1, dtype=np.float64)[valid])

    @property
    def obs_mu2_min(self) -> float:
        """The smallest observed mu2 over the valid samples."""
        valid = np.asarray(self.valid, dtype=bool).reshape(-1)
        return _nanmin(np.asarray(self.mu2, dtype=np.float64)[valid])

    @property
    def worst_margin(self) -> float:
        """The smaller of the two observed minima."""
        return _min_finite(self.obs_mu1_min, self.obs_mu2_min)

    @property
    def n_samples(self) -> int:
        """The number of resampled samples."""
        return int(np.asarray(self.valid, dtype=bool).size)

    @property
    def n_valid(self) -> int:
        """The number of valid samples."""
        return int(np.count_nonzero(np.asarray(self.valid, dtype=bool)))


@dataclass(frozen=True, slots=True, eq=False)
class ExtendedDualReport:
    """The verdict of one extended design over one or two paths.

    A design is feasible only when it is feasible on **every** path. The
    violation terms of the two paths are summed, and the observed margins
    report the smaller of the two.

    Attributes
    ----------
    report_a : ExtendedReport
        The verdict of the primary path.
    report_b : ExtendedReport or None
        The verdict of the secondary path, when one was supplied.
    feasible : bool
        True when every evaluated path is feasible.
    violations : Mapping[str, float]
        The summed violation terms of every path.
    rejection_reasons : tuple[str, ...]
        The sorted, unique rejection codes of every path.
    objective : float
        The length when the design is feasible, the penalty otherwise.
    penalty : float
        The infeasibility penalty, zero when the design is feasible.
    length : float
        The total moving-link length in mm.
    """

    report_a: ExtendedReport
    report_b: ExtendedReport | None
    feasible: bool
    violations: Mapping[str, float]
    rejection_reasons: tuple[str, ...]
    objective: float
    penalty: float
    length: float

    @property
    def reports(self) -> tuple[ExtendedReport, ...]:
        """Every evaluated report, the primary one first."""
        if self.report_b is None:
            return (self.report_a,)
        return (self.report_a, self.report_b)

    @property
    def obs_mu1_min(self) -> float:
        """The smallest observed mu1 over every path."""
        return _min_finite(*[report.obs_mu1_min for report in self.reports])

    @property
    def obs_mu2_min(self) -> float:
        """The smallest observed mu2 over every path."""
        return _min_finite(*[report.obs_mu2_min for report in self.reports])

    @property
    def worst_margin(self) -> float:
        """The smaller of the two observed minima, over every path."""
        return _min_finite(self.obs_mu1_min, self.obs_mu2_min)


@dataclass(frozen=True, slots=True)
class ToleranceReport:
    """The outcome of the fabrication-tolerance robustness check.

    Attributes
    ----------
    tol_mm : float
        The half width of the perturbation box, in mm.
    tol_pass_count : int
        The number of corners the design survived.
    tol_total_count : int
        The number of corners that were checked.
    tol_pass_ratio : float
        tol_pass_count / tol_total_count, in [0, 1].
    tol_worst_margin : float
        The smallest margin seen over the corners, in [0, 1]. A corner that
        is not feasible at all counts as a margin of zero.
    corners : tuple[tuple[float, ...], ...]
        The offsets that were checked, one tuple of four signed offsets
        (da_l, db_l, da_r, db_r) per corner.
    failing_corners : tuple[tuple[float, ...], ...]
        The offsets of the corners the design did not survive.
    """

    tol_mm: float
    tol_pass_count: int
    tol_total_count: int
    tol_pass_ratio: float
    tol_worst_margin: float
    corners: tuple[tuple[float, ...], ...] = ()
    failing_corners: tuple[tuple[float, ...], ...] = ()

    @property
    def is_robust(self) -> bool:
        """True when the design survives every corner."""
        return self.tol_total_count > 0 and self.tol_pass_ratio >= 1.0


@dataclass(frozen=True, slots=True, eq=False)
class ExtendedOptimizationResult:
    """The outcome of an extended search.

    Attributes
    ----------
    success : bool
        True when the design is feasible on every path at both densities.
    found_feasible : bool
        True when the design is feasible at the optimisation density.
    verified_feasible : bool
        True when the design is also feasible at the dense verification.
    x : (5,) float64
        The selected design [d, a_l, b_l, a_r, b_r] in mm.
    params : ExtendedLinkParams
        The selected design.
    objective : float
        The objective of the selected design.
    report : ExtendedDualReport
        The verdict at the optimisation density.
    verified_report : ExtendedDualReport
        The verdict at the dense verification.
    objective_mode : str
        The optimisation goal that produced the run.
    n_evaluations : int
        The number of scored candidates.
    runtime_s : float
        The wall clock duration of the search, in seconds.
    seeds : (S,) int64
        The random seeds of the run.
    seed_best_x : (S, 5) float64
        The best design per seed.
    seed_best_objective : (S,) float64
        The objective of the best design of each seed.
    seed_feasible : (S,) bool
        True for a seed that found a feasible design.
    tolerance : ToleranceReport or None
        The robustness check of the selected design, when one was run.
    mount : MotorMount or None
        The selected motor placement. With sliding B this is the winning
        mount rebuilt along the original A-to-B ray; otherwise it is the
        supplied mount, or None for an unpackaged search.
    """

    success: bool
    found_feasible: bool
    verified_feasible: bool
    x: np.ndarray
    params: ExtendedLinkParams
    objective: float
    report: ExtendedDualReport
    verified_report: ExtendedDualReport
    objective_mode: str
    n_evaluations: int
    runtime_s: float
    seeds: np.ndarray
    seed_best_x: np.ndarray
    seed_best_objective: np.ndarray
    seed_feasible: np.ndarray
    tolerance: ToleranceReport | None = None
    mount: MotorMount | None = None


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def _penalty_floor(config: EvalConfig, params: ExtendedLinkParams) -> float:
    """The penalty floor of an extended design, in mm.

    The floor sits above the largest feasible length, so an infeasible
    candidate can never beat a feasible one.

    Parameters
    ----------
    config : EvalConfig
        The configuration of the run. Its bounds supply the largest
        feasible lengths.
    params : ExtendedLinkParams
        The design, whose toe length is part of every feasible length.

    Returns
    -------
    float
        L_max_ext + PENALTY_FLOOR_MARGIN_MM.
    """
    l_max_ext = (
        float(config.a_bounds[1])
        + float(config.b_bounds[1])
        + float(config.a_bounds[1])
        + float(config.b_bounds[1])
        + float(params.toe_length_mm)
    )
    return l_max_ext + PENALTY_FLOOR_MARGIN_MM


def _penalty(
    length: float,
    violations: Mapping[str, float],
    config: EvalConfig,
    floor: float,
) -> float:
    """The infeasibility penalty of an extended design.

    Parameters
    ----------
    length : float
        The total moving-link length in mm.
    violations : Mapping[str, float]
        The partitioned violation terms, each >= 0.
    config : EvalConfig
        The configuration, supplying the core violation weights.
    floor : float
        The penalty floor in mm.

    Returns
    -------
    float
        The penalty, always above the floor.
    """
    weighted = 0.0
    for name in VIOLATION_KEYS:
        weighted += float(config.violation_weights[name]) * float(
            violations.get(name, 0.0)
        )
    weighted += ENVELOPE_PENALTY_WEIGHT * float(violations.get("envelope", 0.0))
    weighted += GROUND_PENALTY_WEIGHT * float(violations.get("ground", 0.0))
    return floor + weighted + 0.01 * float(length)


def _evaluate_one(
    params: ExtendedLinkParams,
    path: TaskPath,
    config: EvalConfig,
    spacing_mm: float,
    box: PackagingBox | None,
    mount: MotorMount | None,
    ground_guard_enabled: bool,
    ground_clearance_mm: float,
    check_spacing_bounds: bool = True,
) -> ExtendedReport:
    """Score one extended design along one path.

    Parameters
    ----------
    params : ExtendedLinkParams
        The candidate design.
    path : TaskPath
        The target toe path, in chassis coordinates.
    config : EvalConfig
        The bounds, the mode, the thresholds, and the weights.
    spacing_mm : float
        The arc-length spacing of the resampling.
    box : PackagingBox or None
        The box the design has to fit into.
    mount : MotorMount or None
        The motor placement inside the box.
    ground_guard_enabled : bool
        True to run the knee ground-strike guard.
    ground_clearance_mm : float
        The clearance the guard demands, in mm.
    check_spacing_bounds : bool
        True to check the chassis spacing against the configured d_bounds.
        False when the spacing is pinned by the motor placement, because a
        distance the user chose by hand must not be refused.

    Returns
    -------
    ExtendedReport
        The verdict of the design on this path.
    """
    samples, _total = resample_path(path, spacing_mm)
    count = int(samples.shape[0])
    floor = _penalty_floor(config, params)

    violations: dict[str, float] = {name: 0.0 for name in EXTENDED_VIOLATION_KEYS}

    # The bounds of the extended design. The core bounds describe the
    # symmetric case, so they are applied to both chains. The chassis
    # spacing is only checked when it is a variable of the search: a pinned
    # spacing comes from the motor placement, and the greyed out d input
    # must not refuse a design the user cannot change.
    if check_spacing_bounds:
        bounds = np.array(
            [
                config.d_bounds,
                config.a_bounds,
                config.b_bounds,
                config.a_bounds,
                config.b_bounds,
            ],
            dtype=np.float64,
        )
        x = np.array(
            [params.d, params.a_l, params.b_l, params.a_r, params.b_r],
            dtype=np.float64,
        )
    else:
        bounds = np.array(
            [
                config.a_bounds,
                config.b_bounds,
                config.a_bounds,
                config.b_bounds,
            ],
            dtype=np.float64,
        )
        x = np.array(
            [params.a_l, params.b_l, params.a_r, params.b_r],
            dtype=np.float64,
        )
    violations["bounds"] = float(
        np.sum(np.maximum(0.0, bounds[:, 0] - x) + np.maximum(0.0, x - bounds[:, 1]))
    )

    def _empty_report(
        violations_map: dict[str, float],
        penalty: float,
        reasons: tuple[str, ...],
    ) -> ExtendedReport:
        """Build the report of a path that produced no sample at all."""
        return ExtendedReport(
            feasible=False,
            length=params.total_length,
            objective=float(penalty),
            penalty=float(penalty),
            rejection_reasons=reasons,
            violations=dict(violations_map),
            valid=np.zeros(0, dtype=bool),
            sigma_fk=np.zeros(0, dtype=np.int8),
            q=np.zeros((0, 2), dtype=np.float64),
            q_wrapped=np.zeros((0, 2), dtype=np.float64),
            p=np.zeros((0, 2), dtype=np.float64),
            toe=np.zeros((0, 2), dtype=np.float64),
            knee_e=np.zeros((0, 2), dtype=np.float64),
            knee_f=np.zeros((0, 2), dtype=np.float64),
            p_target=np.zeros((0, 2), dtype=np.float64),
            mu1=np.zeros(0, dtype=np.float64),
            mu2=np.zeros(0, dtype=np.float64),
            max_fk_residual=float("nan"),
            max_loop_residual=float("nan"),
            max_step_deg=float("nan"),
            boundary_step_deg=None,
            ground_violation=0.0,
            envelope_violation=0.0,
            params=params,
            path_name=path.name,
            box=box,
            mount=mount,
            ground_guard_enabled=bool(ground_guard_enabled),
            ground_clearance_mm=float(ground_clearance_mm),
        )

    if count == 0:
        # A zero-length path is degenerate: infeasible, no exception.
        violations["degenerate"] = 1.0
        penalty = _penalty(params.total_length, violations, config, floor)
        return _empty_report(violations, penalty, ("degenerate",))

    # --- inverse kinematics of the requested mode --------------------------
    ik = extended_ik(params, samples, config.mode)
    knees_e = ik["E"]
    knees_f = ik["F"]
    feet_ik = ik["P"]
    status_left = ik["status_left"]
    status_right = ik["status_right"]
    dist_left = ik["dist_left"]
    dist_right = ik["dist_right"]

    tangent_left = status_left == 2
    tangent_right = status_right == 2
    degenerate_left = status_left == 3
    degenerate_right = status_right == 3

    branch_left = (status_left == 0) | (tangent_left & (int(config.mode[0]) == 1))
    branch_right = (status_right == 0) | (tangent_right & (int(config.mode[1]) == 1))
    mode_exists = branch_left & branch_right

    mode_missing = (tangent_left & (int(config.mode[0]) == -1)) | (
        tangent_right & (int(config.mode[1]) == -1)
    )
    violations["mode"] = float(np.count_nonzero(mode_missing))

    # Reach: the excess beyond the annulus each chain can reach. The left
    # chain works on the toe, the right chain on the foot. Where the left
    # chain does not exist the foot is undefined, so the right chain has no
    # annulus to violate; the left chain already carries the rejection.
    reach_left = np.maximum(
        0.0, dist_left - (params.a_l + params.b_eff) - TOL
    ) + np.maximum(0.0, abs(params.a_l - params.b_eff) - dist_left - TOL)
    right_known = np.isfinite(dist_right)
    reach_right_raw = np.maximum(
        0.0, dist_right - (params.a_r + params.b_r) - TOL
    ) + np.maximum(0.0, abs(params.a_r - params.b_r) - dist_right - TOL)
    reach_right = np.where(right_known, reach_right_raw, 0.0)
    violations["reach"] = float(np.sum(reach_left) + np.sum(reach_right))

    ik_degenerate = degenerate_left | degenerate_right

    # --- tracked joint angles ----------------------------------------------
    q_wrapped = np.full((count, 2), np.nan, dtype=np.float64)
    q_wrapped[mode_exists] = ik["q"][mode_exists]

    # --- forward kinematics reconstruction ---------------------------------
    valid = np.zeros(count, dtype=bool)
    sigma_fk = np.zeros(count, dtype=np.int8)
    feet = np.full((count, 2), np.nan, dtype=np.float64)
    toes = np.full((count, 2), np.nan, dtype=np.float64)
    mu1 = np.full(count, np.nan, dtype=np.float64)
    mu2 = np.full(count, np.nan, dtype=np.float64)
    fk_degenerate = np.zeros(count, dtype=bool)
    fk_residual = np.full(count, np.nan, dtype=np.float64)
    loop_residual = np.full(count, np.nan, dtype=np.float64)

    candidate_index = np.flatnonzero(mode_exists)
    if candidate_index.size:
        q_candidate = q_wrapped[candidate_index]
        knee_e_c = np.column_stack(
            (
                params.a_l * np.cos(q_candidate[:, 0]),
                params.a_l * np.sin(q_candidate[:, 0]),
            )
        )
        knee_f_c = np.column_stack(
            (
                params.d + params.a_r * np.cos(q_candidate[:, 1]),
                params.a_r * np.sin(q_candidate[:, 1]),
            )
        )
        # The branch label of the tracked geometry, +1 at exact collinearity.
        foot_ik = feet_ik[candidate_index]
        cross = (knee_f_c[:, 0] - knee_e_c[:, 0]) * (foot_ik[:, 1] - knee_e_c[:, 1]) - (
            knee_f_c[:, 1] - knee_e_c[:, 1]
        ) * (foot_ik[:, 0] - knee_e_c[:, 0])
        sigma_star = np.where(cross > 0.0, 1, np.where(cross < 0.0, -1, 1)).astype(np.int8)

        fk = extended_fk(params, q_candidate)
        roots = fk["roots"]
        signs = fk["signs"]
        degenerate = fk["degenerate"]

        foot = np.where(sigma_star[:, None] == +1, roots[:, 1, :], roots[:, 0, :])
        has_root = np.where(sigma_star == +1, signs[:, 1] == +1, signs[:, 0] == -1)
        sample_valid = has_root & ~degenerate

        index = candidate_index[sample_valid]
        valid[index] = True
        sigma_fk[index] = sigma_star[sample_valid]
        feet[index] = foot[sample_valid]
        fk_degenerate[index] = degenerate[sample_valid]

        if index.size:
            knee_e_valid = np.column_stack(
                (
                    params.a_l * np.cos(q_wrapped[index, 0]),
                    params.a_l * np.sin(q_wrapped[index, 0]),
                )
            )
            knee_f_valid = np.column_stack(
                (
                    params.d + params.a_r * np.cos(q_wrapped[index, 1]),
                    params.a_r * np.sin(q_wrapped[index, 1]),
                )
            )
            shin = np.arctan2(
                feet[index, 1] - knee_e_valid[:, 1],
                feet[index, 0] - knee_e_valid[:, 0],
            )
            toes[index] = feet[index] + params.toe_length_mm * np.column_stack(
                (np.cos(shin + params.delta_rad), np.sin(shin + params.delta_rad))
            )

            mu1_valid, mu2_valid, _det_a, _det_b = extended_margins(
                params, q_wrapped[index], feet[index], toes[index]
            )
            mu1[index] = mu1_valid
            mu2[index] = mu2_valid

            fk_residual[index] = np.linalg.norm(toes[index] - samples[index], axis=1)
            loop_residual[index] = np.maximum(
                np.abs(np.linalg.norm(feet[index] - knee_e_valid, axis=1) - params.b_l),
                np.abs(np.linalg.norm(feet[index] - knee_f_valid, axis=1) - params.b_r),
            )

    degenerate_samples = ik_degenerate | fk_degenerate
    violations["degenerate"] = float(np.count_nonzero(degenerate_samples))

    # --- margin -------------------------------------------------------------
    margin_violation = 0.0
    if np.any(valid):
        margin_violation += float(
            np.sum(np.maximum(0.0, config.mu1_min - mu1[valid]))
            + np.sum(np.maximum(0.0, config.mu2_min - mu2[valid]))
        )
    margin_violation += float(np.count_nonzero(degenerate_samples)) * (
        config.mu1_min + config.mu2_min
    )
    violations["margin"] = margin_violation

    # --- joint limits --------------------------------------------------------
    limits_violation = 0.0
    if config.joint_limits_rad is not None and np.any(valid):
        low, high = config.joint_limits_rad
        angles_valid = q_wrapped[valid]
        limits_violation = float(
            np.sum(
                np.maximum(0.0, low - angles_valid)
                + np.maximum(0.0, angles_valid - high)
            )
        )
    violations["limits"] = limits_violation

    # --- residuals -----------------------------------------------------------
    excess_fk = np.maximum(0.0, fk_residual[valid] - float(config.fk_residual_tol_mm))
    excess_loop = np.maximum(
        0.0, loop_residual[valid] - float(config.loop_residual_tol_mm)
    )
    violations["residual"] = float(np.sum(excess_fk) + np.sum(excess_loop))

    # --- continuity ----------------------------------------------------------
    step_rad = np.full(max(count - 1, 0), np.nan, dtype=np.float64)
    pair = valid[:-1] & valid[1:]
    if np.any(pair):
        index = np.flatnonzero(pair)
        difference = angle_diff(q_wrapped[index + 1], q_wrapped[index])
        step_rad[index] = np.max(np.abs(difference), axis=1)
    finite_steps = step_rad[np.isfinite(step_rad)]
    if finite_steps.size:
        max_step = float(np.max(finite_steps))
        max_step_deg = float(np.rad2deg(max_step))
        continuity_violation = float(
            np.sum(np.maximum(0.0, finite_steps - config.max_step_rad))
        )
    else:
        max_step = float("nan")
        max_step_deg = float("nan")
        continuity_violation = 0.0

    boundary_step_deg: float | None = None
    if path.closed and count >= 2 and bool(valid[0]) and bool(valid[-1]):
        boundary_difference = angle_diff(q_wrapped[0], q_wrapped[-1])
        boundary_step = float(np.max(np.abs(boundary_difference)))
        boundary_step_deg = float(np.rad2deg(boundary_step))
        if np.isfinite(max_step):
            continuity_violation += max(0.0, boundary_step - config.max_step_rad)
    violations["continuity"] = continuity_violation

    # --- unwrapped tracking angles -------------------------------------------
    q = np.full((count, 2), np.nan, dtype=np.float64)
    tracked = np.flatnonzero(valid)
    if tracked.size:
        sequence = q_wrapped[tracked]
        if sequence.shape[0] > 1:
            offsets = np.concatenate(
                (
                    np.zeros((1, 2), dtype=np.float64),
                    np.cumsum(angle_diff(sequence[1:], sequence[:-1]), axis=0),
                )
            )
            sequence = sequence[0] + offsets
        q[tracked] = sequence

    # --- packaging envelope ---------------------------------------------------
    envelope_violation = 0.0
    if box is not None and mount is not None:
        chunks = [
            mount.a.reshape(1, 2),
            (mount.a + params.d * mount.axis).reshape(1, 2),
        ]
        if np.any(valid):
            index = np.flatnonzero(valid)
            chunks.append(local_to_world(knees_e[index], mount))
            chunks.append(local_to_world(knees_f[index], mount))
            chunks.append(local_to_world(feet[index], mount))
            chunks.append(local_to_world(toes[index], mount))
        tracked_points = np.concatenate(chunks, axis=0)
        envelope_violation = box.overshoot(tracked_points)
        if not box.is_valid or not mount.is_valid:
            envelope_violation = max(
                envelope_violation, float(box.width_mm + box.height_mm)
            )
    violations["envelope"] = float(envelope_violation)

    # --- knee ground-strike guard ---------------------------------------------
    ground_violation = 0.0
    if ground_guard_enabled and np.any(valid):
        index = np.flatnonzero(valid)
        if mount is not None:
            toe_y = local_to_world(toes[index], mount)[:, 1]
            knee_e_y = local_to_world(knees_e[index], mount)[:, 1]
            knee_f_y = local_to_world(knees_f[index], mount)[:, 1]
            foot_y = local_to_world(feet[index], mount)[:, 1]
        else:
            toe_y = toes[index, 1]
            knee_e_y = knees_e[index, 1]
            knee_f_y = knees_f[index, 1]
            foot_y = feet[index, 1]
        # The ground-contact reference is the lowest point of the end
        # effector. A toe that points down makes the toe tip the contact
        # height; a toe that points up leaves the foot as the contact
        # height. Either way no part of the leg may drop below it.
        reference = np.minimum(foot_y, toe_y)
        clearance = float(ground_clearance_mm)
        overshoot_e = np.maximum(0.0, reference + clearance - knee_e_y)
        overshoot_f = np.maximum(0.0, reference + clearance - knee_f_y)
        ground_violation = float(np.sum(overshoot_e) + np.sum(overshoot_f))
        # The foot itself may never sit below the contact height.
        ground_violation += float(np.sum(np.maximum(0.0, reference - foot_y)))
    violations["ground"] = float(ground_violation)

    # --- verdict ---------------------------------------------------------------
    # A violation term that is not a finite number is a failure of the
    # evaluation itself. It is charged as a large violation, so a design is
    # never accepted on the strength of an undefined term.
    for name, value in list(violations.items()):
        if not math.isfinite(value):
            violations[name] = 1.0e9

    reasons = tuple(sorted(name for name, value in violations.items() if value > 0.0))
    length = params.total_length
    if not reasons:
        penalty = 0.0
        objective = length
        feasible = True
    else:
        penalty = _penalty(length, violations, config, floor)
        objective = penalty
        feasible = False

    if np.any(valid):
        max_fk_residual = float(np.max(fk_residual[valid]))
        max_loop_residual = float(np.max(loop_residual[valid]))
    else:
        max_fk_residual = float("nan")
        max_loop_residual = float("nan")

    return ExtendedReport(
        feasible=feasible,
        length=length,
        objective=float(objective),
        penalty=float(penalty),
        rejection_reasons=reasons,
        violations=dict(violations),
        valid=valid,
        sigma_fk=sigma_fk,
        q=q,
        q_wrapped=q_wrapped,
        p=feet,
        toe=toes,
        knee_e=knees_e,
        knee_f=knees_f,
        p_target=samples,
        mu1=mu1,
        mu2=mu2,
        max_fk_residual=max_fk_residual,
        max_loop_residual=max_loop_residual,
        max_step_deg=max_step_deg,
        boundary_step_deg=boundary_step_deg,
        ground_violation=float(ground_violation),
        envelope_violation=float(envelope_violation),
        params=params,
        path_name=path.name,
        box=box,
        mount=mount,
        ground_guard_enabled=bool(ground_guard_enabled),
        ground_clearance_mm=float(ground_clearance_mm),
    )


def _local_path(path: TaskPath, mount: MotorMount) -> TaskPath:
    """The path expressed in the chassis frame.

    Parameters
    ----------
    path : TaskPath
        The path in box coordinates.
    mount : MotorMount
        The chassis motor placement.

    Returns
    -------
    TaskPath
        The same path in chassis coordinates.
    """
    points = world_to_local(np.asarray(path.points, dtype=np.float64), mount)
    return TaskPath(points=points, name=path.name, closed=bool(path.closed))


def evaluate_extended_design(
    params: ExtendedLinkParams,
    path: TaskPath,
    config: EvalConfig,
    *,
    secondary_path: TaskPath | None = None,
    box: PackagingBox | None = None,
    mount: MotorMount | None = None,
    ground_guard_enabled: bool = True,
    ground_clearance_mm: float = 0.0,
    density_factor: float | None = None,
    allow_slide_b: bool = False,
) -> ExtendedDualReport:
    """Evaluate one extended design against one or two paths.

    With a secondary_path the design has to satisfy both paths in the same
    working mode and inside the same box. The violation terms of the two
    paths are summed, and the observed margins report the smaller of the
    two.

    Parameters
    ----------
    params : ExtendedLinkParams
        The candidate design.
    path : TaskPath
        The primary target path. It lives in box coordinates when a box and
        a mount are given, and in chassis coordinates otherwise.
    config : EvalConfig
        The bounds, the mode, the thresholds, and the weights.
    secondary_path : TaskPath or None
        The optional second target path.
    box : PackagingBox or None
        The box the design has to fit into.
    mount : MotorMount or None
        The motor placement inside the box.
    ground_guard_enabled : bool
        True to run the knee ground-strike guard.
    ground_clearance_mm : float
        The clearance the guard demands, in mm.
    density_factor : float or None
        The sampling multiplier. None evaluates at the configured spacing.
    allow_slide_b : bool
        True when the optimizer may slide pivot B along the A-B axis. The
        spacing is then a variable of the search, so the configured d_bounds
        constrain it. With locked motors the spacing comes from the motor
        placement, and the d_bounds must not reject it.

    Returns
    -------
    ExtendedDualReport
        The verdict of the design over every path.
    """
    if density_factor is None:
        spacing = float(config.sample_spacing_mm)
    else:
        factor = float(density_factor)
        if not math.isfinite(factor) or factor < 1.0:
            raise ValueError(f"density_factor must be finite and >= 1, got {factor!r}")
        spacing = float(config.sample_spacing_mm) / factor

    if mount is not None:
        if box is not None:
            mount = mount.clamped(box)
        local_path = _local_path(path, mount)
        local_secondary = (
            _local_path(secondary_path, mount) if secondary_path is not None else None
        )
    else:
        local_path = path
        local_secondary = secondary_path

    # The chassis spacing is only checked against the configured bounds when
    # it is a variable of the search. A pinned spacing is the distance of
    # two motors the user placed by hand, and the greyed out d input must
    # not refuse a design the user cannot change.
    check_spacing_bounds = not spacing_is_pinned(
        packaging=mount is not None, allow_slide_b=allow_slide_b
    )

    report_a = _evaluate_one(
        params,
        local_path,
        config,
        spacing,
        box,
        mount,
        ground_guard_enabled,
        ground_clearance_mm,
        check_spacing_bounds,
    )
    report_b = None
    if local_secondary is not None:
        report_b = _evaluate_one(
            params,
            local_secondary,
            config,
            spacing,
            box,
            mount,
            ground_guard_enabled,
            ground_clearance_mm,
            check_spacing_bounds,
        )

    violations: dict[str, float] = {name: 0.0 for name in EXTENDED_VIOLATION_KEYS}
    reasons: set[str] = set()
    feasible = True
    for report in (report_a, report_b) if report_b is not None else (report_a,):
        for name, value in report.violations.items():
            violations[name] = violations.get(name, 0.0) + float(value)
        reasons.update(report.rejection_reasons)
        feasible = feasible and bool(report.feasible)

    ordered = tuple(sorted(reasons))
    length = params.total_length
    floor = _penalty_floor(config, params)
    if feasible:
        penalty = 0.0
        objective = length
    else:
        penalty = _penalty(length, violations, config, floor)
        objective = penalty

    return ExtendedDualReport(
        report_a=report_a,
        report_b=report_b,
        feasible=feasible,
        violations=violations,
        rejection_reasons=ordered,
        objective=float(objective),
        penalty=float(penalty),
        length=float(length),
    )


#: An alias that reads well at the call site of a dual-path evaluation.
evaluate_extended_dual = evaluate_extended_design


# --------------------------------------------------------------------------
# Fabrication tolerance robustness
# --------------------------------------------------------------------------


def _tolerance_corners(
    params: ExtendedLinkParams,
    tol_mm: float,
) -> tuple[tuple[float, ...], ...]:
    """The offsets of the perturbation corners of a design.

    A symmetric design has two independent lengths, so its box has four
    corners. An asymmetric design has four independent lengths, so its box
    has sixteen.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design around which the box is built.
    tol_mm : float
        The half width of the box, in mm.

    Returns
    -------
    tuple[tuple[float, ...], ...]
        One tuple of four signed offsets per corner.
    """
    signs = (-1.0, +1.0)
    if params.is_symmetric:
        pairs = [
            (sign_a * tol_mm, sign_b * tol_mm)
            for sign_a in signs
            for sign_b in signs
        ]
        return tuple((da, db, da, db) for da, db in pairs)
    corners: list[tuple[float, ...]] = []
    for s1 in signs:
        for s2 in signs:
            for s3 in signs:
                for s4 in signs:
                    corners.append(
                        (s1 * tol_mm, s2 * tol_mm, s3 * tol_mm, s4 * tol_mm)
                    )
    return tuple(corners)


def check_tolerance_robustness(
    params: ExtendedLinkParams,
    path: TaskPath,
    config: EvalConfig,
    *,
    secondary_path: TaskPath | None = None,
    box: PackagingBox | None = None,
    mount: MotorMount | None = None,
    ground_guard_enabled: bool = True,
    ground_clearance_mm: float = 0.0,
    tol_mm: float = DEFAULT_TOLERANCE_MM,
    allow_slide_b: bool = False,
) -> ToleranceReport:
    """Check a design against the corners of a fabrication-tolerance box.

    The four link lengths are perturbed by +-tol_mm and the design is
    re-evaluated at every corner. A corner survives when the design is
    still feasible on every path.

    Parameters
    ----------
    params : ExtendedLinkParams
        The design to check.
    path : TaskPath
        The primary target path.
    config : EvalConfig
        The bounds, the mode, the thresholds, and the weights.
    secondary_path : TaskPath or None
        The optional second target path.
    box : PackagingBox or None
        The box the design has to fit into.
    mount : MotorMount or None
        The motor placement inside the box.
    ground_guard_enabled : bool
        True to run the knee ground-strike guard.
    ground_clearance_mm : float
        The clearance the guard demands, in mm.
    tol_mm : float
        The half width of the perturbation box, in mm.
    allow_slide_b : bool
        True when the optimizer may slide pivot B along the A-B axis. The
        spacing is then a variable of the search, so the configured d_bounds
        constrain it. With locked motors the spacing comes from the motor
        placement, and the d_bounds must not reject it.

    Returns
    -------
    ToleranceReport
        The pass ratio, the pass count, the total count, and the worst
        margin over the corners.
    """
    tolerance = float(tol_mm)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"tol_mm must be finite and non-negative, got {tol_mm!r}")

    corners = _tolerance_corners(params, tolerance)
    passed = 0
    failing: list[tuple[float, ...]] = []
    worst_margin = float("inf")

    for offsets in corners:
        candidate = params.with_lengths(
            a_l=params.a_l + offsets[0],
            b_l=params.b_l + offsets[1],
            a_r=params.a_r + offsets[2],
            b_r=params.b_r + offsets[3],
        )
        try:
            report = evaluate_extended_design(
                candidate,
                path,
                config,
                secondary_path=secondary_path,
                box=box,
                mount=mount,
                ground_guard_enabled=ground_guard_enabled,
                ground_clearance_mm=ground_clearance_mm,
                allow_slide_b=allow_slide_b,
            )
        except ValueError:
            # A corner that leaves the valid design space cannot survive.
            report = None
        if report is not None and report.feasible:
            passed += 1
            margin = report.worst_margin
        else:
            failing.append(offsets)
            margin = 0.0
        if math.isfinite(margin):
            worst_margin = min(worst_margin, margin)

    total = len(corners)
    ratio = 1.0 if total == 0 else passed / total
    if not math.isfinite(worst_margin):
        worst_margin = 0.0

    return ToleranceReport(
        tol_mm=tolerance,
        tol_pass_count=passed,
        tol_total_count=total,
        tol_pass_ratio=float(ratio),
        tol_worst_margin=float(worst_margin),
        corners=corners,
        failing_corners=tuple(failing),
    )


# --------------------------------------------------------------------------
# Optimization
# --------------------------------------------------------------------------


def _objective_value(mode: str, length: float, margin: float) -> float:
    """The scalar objective of one candidate.

    Parameters
    ----------
    mode : str
        The optimisation goal: "size", "balanced", or "robust".
    length : float
        The total moving-link length in mm.
    margin : float
        The smaller of the two observed margins, in [0, 1].

    Returns
    -------
    float
        The objective of the candidate.
    """
    if not math.isfinite(margin):
        margin = 0.0
    margin = min(max(margin, 0.0), 1.0)
    if mode == "size":
        return float(length)
    if mode == "balanced":
        return float(length) + 150.0 * (1.0 - margin)
    if mode == "robust":
        return 500.0 * (1.0 - margin) + 0.05 * float(length)
    raise ValueError(f"objective_mode must be one of {OBJECTIVE_MODES}, got {mode!r}")


class _Tracker:
    """Collects the best candidates of an extended search.

    The tracker keeps the best few candidates, not only the best one. The
    search pushes the link lengths against the boundary of the feasible set,
    so the single best candidate is often razor-thin. Keeping a few of them
    lets the run verify them one by one and pick the first that survives.
    """

    __slots__ = ("n_evaluations", "best", "seed_best", "keep")

    def __init__(self, keep: int = 8) -> None:
        self.n_evaluations = 0
        self.best: list[tuple[np.ndarray, float, ExtendedDualReport]] = []
        self.seed_best: tuple[np.ndarray, float, ExtendedDualReport] | None = None
        self.keep = int(keep)

    def begin_seed(self) -> None:
        """Forget the per-seed best before a new seed starts."""
        self.seed_best = None

    def observe(
        self,
        candidate: np.ndarray,
        objective: float,
        report: ExtendedDualReport,
    ) -> None:
        """Record one scored candidate."""
        self.n_evaluations += 1
        vector = np.asarray(candidate, dtype=np.float64)
        self.best.append((vector, float(objective), report))
        self.best.sort(key=lambda item: item[1])
        del self.best[self.keep:]
        if report.feasible and (
            self.seed_best is None or objective < self.seed_best[1]
        ):
            self.seed_best = (vector, float(objective), report)


def optimize_extended_design(
    path: TaskPath,
    config: EvalConfig,
    *,
    secondary_path: TaskPath | None = None,
    box: PackagingBox | None = None,
    mount: MotorMount | None = None,
    objective_mode: str = "size",
    symmetric: bool = True,
    ground_guard_enabled: bool = True,
    ground_clearance_mm: float = 0.0,
    seeds: Sequence[int] = (0,),
    max_iterations: int = 60,
    population_size: int = 12,
    tolerance: float = 1e-6,
    baseline: ExtendedLinkParams | None = None,
    check_tolerance: bool = False,
    tol_mm: float = DEFAULT_TOLERANCE_MM,
    allow_slide_b: bool = False,
) -> ExtendedOptimizationResult:
    """Search the link dimensions of an extended leg.

    Without a motor mount the search covers d, a, and b in the chassis
    frame. With a mount the chassis spacing is normally fixed by the pivot
    placement, and the search covers the link lengths only. When
    ``allow_slide_b=True``, spacing is included as the first search variable
    and pivot B is rebuilt along the original A-to-B ray for every candidate;
    the paths then live in box coordinates.

    The candidates are scored at the verification density, because the
    ordinary sampling can miss the critical samples of a path altogether.
    The winner is reported at both densities.

    Parameters
    ----------
    path : TaskPath
        The primary target path.
    config : EvalConfig
        The bounds, the mode, the thresholds, and the weights.
    secondary_path : TaskPath or None
        The optional second target path. When it is given, a candidate has
        to satisfy both paths.
    box : PackagingBox or None
        The box the design has to fit into.
    mount : MotorMount or None
        The motor placement inside the box.
    objective_mode : str
        The optimisation goal: "size", "balanced", or "robust".
    symmetric : bool
        True to search a symmetric design, so the right chain mirrors the
        left one.
    ground_guard_enabled : bool
        True to run the knee ground-strike guard.
    ground_clearance_mm : float
        The clearance the guard demands, in mm.
    seeds : Sequence[int]
        The random seeds, one differential-evolution run each.
    max_iterations : int
        The maximum generations per seed.
    population_size : int
        The population size per seed, multiplied by the number of design
        variables by SciPy.
    tolerance : float
        The convergence tolerance passed to the optimiser.
    baseline : ExtendedLinkParams or None
        An optional declared baseline.
    check_tolerance : bool
        True to run the fabrication-tolerance check on the winner.
    tol_mm : float
        The half width of the perturbation box, in mm.
    allow_slide_b : bool
        True when the optimizer may slide pivot B along the A-B axis. The
        spacing is then a variable of the search, so the configured d_bounds
        constrain it. With locked motors the spacing comes from the motor
        placement, and the d_bounds must not reject it.

    Returns
    -------
    ExtendedOptimizationResult
        The selected design and both verdicts.
    """
    if objective_mode not in OBJECTIVE_MODES:
        raise ValueError(
            f"objective_mode must be one of {OBJECTIVE_MODES}, got {objective_mode!r}"
        )
    seed_values = [int(value) for value in seeds]
    if not seed_values:
        raise ValueError("at least one seed is required")
    if int(max_iterations) < 0:
        raise ValueError(f"max_iterations must be non-negative, got {max_iterations!r}")
    if int(population_size) < 1:
        raise ValueError(f"population_size must be at least 1, got {population_size!r}")
    if not np.isfinite(tolerance) or float(tolerance) < 0.0:
        raise ValueError(f"tolerance must be finite and non-negative, got {tolerance!r}")

    mounted = mount is not None
    sliding = mounted and bool(allow_slide_b)
    spacing = 0.0
    if mounted:
        assert mount is not None
        if box is not None:
            mount = mount.clamped(box)
        spacing = mount.distance
        if not mount.is_valid:
            raise ValueError("the motor placement is degenerate")
        bounds = []
        if sliding:
            slide = (
                slide_bounds(mount, box, config.d_bounds)
                if box is not None
                else tuple(float(value) for value in config.d_bounds)
            )
            bounds.append(slide)
        if symmetric:
            bounds.extend(
                [
                    (float(config.a_bounds[0]), float(config.a_bounds[1])),
                    (float(config.b_bounds[0]), float(config.b_bounds[1])),
                ]
            )
        else:
            bounds.extend(
                [
                    (float(config.a_bounds[0]), float(config.a_bounds[1])),
                    (float(config.b_bounds[0]), float(config.b_bounds[1])),
                    (float(config.a_bounds[0]), float(config.a_bounds[1])),
                    (float(config.b_bounds[0]), float(config.b_bounds[1])),
                ]
            )
    else:
        if symmetric:
            bounds = [
                (float(config.d_bounds[0]), float(config.d_bounds[1])),
                (float(config.a_bounds[0]), float(config.a_bounds[1])),
                (float(config.b_bounds[0]), float(config.b_bounds[1])),
            ]
        else:
            bounds = [
                (float(config.d_bounds[0]), float(config.d_bounds[1])),
                (float(config.a_bounds[0]), float(config.a_bounds[1])),
                (float(config.b_bounds[0]), float(config.b_bounds[1])),
                (float(config.a_bounds[0]), float(config.a_bounds[1])),
                (float(config.b_bounds[0]), float(config.b_bounds[1])),
            ]

    tracker = _Tracker()
    seed_keyword = _seed_keyword()

    def build(candidate: np.ndarray) -> ExtendedLinkParams:
        """The design of one candidate vector."""
        if mounted:
            offset = 1 if sliding else 0
            candidate_spacing = float(candidate[0]) if sliding else spacing
            if symmetric:
                return ExtendedLinkParams(
                    d=candidate_spacing,
                    a_l=float(candidate[offset]),
                    b_l=float(candidate[offset + 1]),
                    a_r=float(candidate[offset]),
                    b_r=float(candidate[offset + 1]),
                )
            return ExtendedLinkParams(
                d=candidate_spacing,
                a_l=float(candidate[offset]),
                b_l=float(candidate[offset + 1]),
                a_r=float(candidate[offset + 2]),
                b_r=float(candidate[offset + 3]),
            )
        if symmetric:
            return ExtendedLinkParams(
                d=float(candidate[0]),
                a_l=float(candidate[1]),
                b_l=float(candidate[2]),
                a_r=float(candidate[1]),
                b_r=float(candidate[2]),
            )
        return ExtendedLinkParams(
            d=float(candidate[0]),
            a_l=float(candidate[1]),
            b_l=float(candidate[2]),
            a_r=float(candidate[3]),
            b_r=float(candidate[4]),
        )

    def mount_for(candidate: np.ndarray) -> MotorMount | None:
        """Rebuild pivot B on the fixed A-to-B ray for a sliding candidate."""
        if sliding:
            assert mount is not None
            return mount.slid(float(candidate[0]))
        return mount

    def score(candidate: np.ndarray) -> tuple[float, ExtendedDualReport]:
        """The objective and the report of one candidate."""
        params = build(candidate)
        report = evaluate_extended_design(
            params,
            path,
            config,
            secondary_path=secondary_path,
            box=box,
            mount=mount_for(candidate),
            ground_guard_enabled=ground_guard_enabled,
            ground_clearance_mm=ground_clearance_mm,
            density_factor=float(config.verify_density_factor),
            allow_slide_b=allow_slide_b,
        )
        if not report.feasible:
            return float(report.objective), report
        margin = report.worst_margin
        return _objective_value(objective_mode, params.total_length, margin), report

    def objective(candidate: np.ndarray) -> float:
        """The scalar objective handed to the differential-evolution search."""
        value, report = score(candidate)
        tracker.observe(candidate, value, report)
        return value

    baseline_x: np.ndarray | None = None
    baseline_objective: float | None = None
    if baseline is not None:
        baseline_report = evaluate_extended_design(
            baseline,
            path,
            config,
            secondary_path=secondary_path,
            box=box,
            mount=mount,
            ground_guard_enabled=ground_guard_enabled,
            ground_clearance_mm=ground_clearance_mm,
            allow_slide_b=allow_slide_b,
        )
        baseline_x = baseline.as_array()
        if baseline_report.feasible:
            baseline_objective = float(
                _objective_value(
                    objective_mode,
                    baseline.total_length,
                    baseline_report.worst_margin,
                )
            )
        else:
            baseline_objective = float(baseline_report.objective)

    seed_best_x = np.full((len(seed_values), 5), np.nan, dtype=np.float64)
    seed_best_objective = np.full(len(seed_values), np.nan, dtype=np.float64)
    seed_feasible = np.zeros(len(seed_values), dtype=bool)

    start = time.perf_counter()
    for index, seed in enumerate(seed_values):
        tracker.begin_seed()
        differential_evolution(
            objective,
            bounds=bounds,
            maxiter=int(max_iterations),
            popsize=int(population_size),
            tol=float(tolerance),
            polish=False,
            **{seed_keyword: seed},
        )
        best = tracker.seed_best
        if best is not None:
            seed_best_x[index] = build(best[0]).as_array()
            seed_best_objective[index] = best[1]
            seed_feasible[index] = True
    runtime = time.perf_counter() - start

    if not tracker.best:
        raise RuntimeError("the search scored no candidate at all")

    # The winner is the best candidate that survives the dense verification.
    selected: tuple[np.ndarray, float] | None = None
    fallback: tuple[np.ndarray, float] | None = None
    for vector, value, _report in tracker.best:
        if fallback is None:
            fallback = (vector, value)
        params = build(vector)
        dense = evaluate_extended_design(
            params,
            path,
            config,
            secondary_path=secondary_path,
            box=box,
            mount=mount_for(vector),
            ground_guard_enabled=ground_guard_enabled,
            ground_clearance_mm=ground_clearance_mm,
            density_factor=float(config.verify_density_factor),
            allow_slide_b=allow_slide_b,
        )
        if dense.feasible:
            selected = (vector, value)
            break

    if selected is None:
        assert fallback is not None
        selected = fallback
    vector, objective_value = selected
    params = build(vector)
    final_mount = mount_for(vector)

    report = evaluate_extended_design(
        params,
        path,
        config,
        secondary_path=secondary_path,
        box=box,
        mount=final_mount,
        ground_guard_enabled=ground_guard_enabled,
        ground_clearance_mm=ground_clearance_mm,
        allow_slide_b=allow_slide_b,
    )
    verified_report = evaluate_extended_design(
        params,
        path,
        config,
        secondary_path=secondary_path,
        box=box,
        mount=final_mount,
        ground_guard_enabled=ground_guard_enabled,
        ground_clearance_mm=ground_clearance_mm,
        density_factor=float(config.verify_density_factor),
        allow_slide_b=allow_slide_b,
    )

    found_feasible = bool(report.feasible)
    verified_feasible = bool(verified_report.feasible)

    tolerance_report = None
    if check_tolerance:
        tolerance_report = check_tolerance_robustness(
            params,
            path,
            config,
            secondary_path=secondary_path,
            box=box,
            mount=final_mount,
            ground_guard_enabled=ground_guard_enabled,
            ground_clearance_mm=ground_clearance_mm,
            tol_mm=tol_mm,
            allow_slide_b=allow_slide_b,
        )

    return ExtendedOptimizationResult(
        success=found_feasible and verified_feasible,
        found_feasible=found_feasible,
        verified_feasible=verified_feasible,
        x=params.as_array(),
        params=params,
        objective=float(objective_value),
        report=report,
        verified_report=verified_report,
        objective_mode=objective_mode,
        n_evaluations=tracker.n_evaluations,
        runtime_s=float(runtime),
        seeds=np.asarray(seed_values, dtype=np.int64),
        seed_best_x=seed_best_x,
        seed_best_objective=seed_best_objective,
        seed_feasible=seed_feasible,
        tolerance=tolerance_report,
        mount=final_mount,
    )

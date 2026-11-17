"""Forward and inverse kinematics of the planar five-bar leg.

Conventions live in ``spec.md``. Lengths are millimetres. Angles are radians
in (-pi, pi] unless a docstring says otherwise. No Qt imports are allowed in
this module.

The batch helpers take (N, 2) arrays and return (N, ...) arrays, so the
evaluator can score a whole path without building one ``KinematicsResult``
per sample.
"""

from __future__ import annotations

import numpy as np

from .types import DegenerateGeometryError, KinematicsResult, MechanismParams

__all__ = [
    "TOL",
    "DegenerateGeometryError",
    "wrap_to_pi",
    "angle_diff",
    "circle_relation",
    "circle_intersections",
    "chain_knees",
    "fk_roots",
    "fk_roots_batch",
    "forward_kinematics",
    "inverse_kinematics",
    "jacobian",
    "margins_batch",
    "singularity_margins",
]

#: Geometric tolerance in millimetres. Governs circle classification,
#: path vertex dedup, and every coincidence test.
TOL = 1e-9


def wrap_to_pi(q: np.ndarray) -> np.ndarray:
    """Wrap angles to (-pi, pi].

    An exact -pi maps to +pi, so the interval is half-open at the bottom.

    Parameters
    ----------
    q : (...,) float64
        Angles in radians.

    Returns
    -------
    (...,) float64
        Wrapped angles with the same shape as ``q``, all greater than -pi and
        at most pi.
    """
    raise NotImplementedError


def angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed difference ``a - b`` wrapped to (-pi, pi].

    Computed as ``atan2(sin(a - b), cos(a - b))``, with an exact -pi mapped
    to +pi.

    Parameters
    ----------
    a, b : (...,) float64
        Broadcastable angle arrays in radians.

    Returns
    -------
    (...,) float64
        Wrapped differences with the broadcast shape.
    """
    raise NotImplementedError


def circle_relation(dist: float, r0: float, r1: float) -> str:
    """Classify two circles from their center distance and radii.

    Parameters
    ----------
    dist : float
        Center distance in mm.
    r0, r1 : float
        Radii in mm.

    Returns
    -------
    str
        One of ``"coincident"``, ``"disjoint"``, ``"external_tangent"``,
        ``"internal_tangent"``, ``"ordinary"``. See spec.md section 3.1.
    """
    raise NotImplementedError


def circle_intersections(c0: np.ndarray, r0: float, c1: np.ndarray, r1: float) -> np.ndarray:
    """Intersection points of two circles.

    Parameters
    ----------
    c0 : (2,) float64
        Center of the first circle in mm.
    r0 : float
        Radius of the first circle in mm, r0 > 0.
    c1 : (2,) float64
        Center of the second circle in mm.
    r1 : float
        Radius of the second circle in mm, r1 > 0.

    Returns
    -------
    (K, 2) float64
        Intersection points with K in {0, 1, 2}, ordered by increasing y then
        increasing x. Shape (0, 2) when the circles are disjoint.

    Raises
    ------
    DegenerateGeometryError
        When the circles coincide, that is dist <= TOL and the radii match
        within TOL. The intersection is then infinite, which no fixed-shape
        array can hold.
    """
    raise NotImplementedError


def chain_knees(
    p: np.ndarray,
    base: np.ndarray,
    a: float,
    b: float,
    sigma: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed knee positions for one 2R chain over many targets.

    Solves the chain in closed form with ``K = H + x*e + sigma*h*n``, so the
    requested branch sign selects the root directly. See spec.md section 11.

    Parameters
    ----------
    p : (N, 2) float64
        Target foot positions in mm.
    base : (2,) float64
        Chain base pivot in mm.
    a : float
        Proximal length in mm.
    b : float
        Distal length in mm.
    sigma : int
        Requested branch sign, +1 or -1.

    Returns
    -------
    knees : (N, 2) float64
        Knee positions in mm. NaN where the requested branch does not exist.
    status : (N,) int8
        0 ok, 1 unreachable, 2 tangent, 3 degenerate.
    dist : (N,) float64
        Distance from the base pivot to each target in mm.
    """
    raise NotImplementedError


def fk_roots(E: np.ndarray, F: np.ndarray, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Distal roots and their branch labels for one configuration.

    Parameters
    ----------
    E : (2,) float64
        Left knee in mm.
    F : (2,) float64
        Right knee in mm.
    b : float
        Distal link length in mm.

    Returns
    -------
    roots : (K, 2) float64
        Foot positions in mm, K in {0, 1, 2}, ordered by branch label
        ascending, so -1 precedes +1.
    signs : (K,) int8
        sigma_FK per root, computed as sign(((F - E) x (root - E))_z). A
        single tangent root carries +1.

    Raises
    ------
    DegenerateGeometryError
        When E equals F, so the two distal circles coincide.
    """
    raise NotImplementedError


def fk_roots_batch(
    q: np.ndarray,
    params: MechanismParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Distal roots and branch labels for many configurations.

    Parameters
    ----------
    q : (N, 2) float64
        Actuated angles [q1, q2] in radians.
    params : MechanismParams
        Link dimensions.

    Returns
    -------
    roots : (N, 2, 2) float64
        Up to two foot positions per sample, ordered by branch label
        ascending. NaN where a root is missing.
    signs : (N, 2) int8
        sigma_FK per root. 0 where a root is missing.
    valid : (N,) bool
        True where at least one root exists.
    degenerate : (N,) bool
        True where the knees coincide, so the roots are indeterminate.
    """
    raise NotImplementedError


def forward_kinematics(
    q: np.ndarray,
    params: MechanismParams,
    branch: int | None = None,
) -> KinematicsResult:
    """Forward kinematics from the actuated angles.

    E = A + a*[cos(q1), sin(q1)] and F = B + a*[cos(q2), sin(q2)]. The foot is
    the intersection of circle(E, b) and circle(F, b).

    Parameters
    ----------
    q : (2,) float64
        Actuated angles [q1, q2] in radians.
    params : MechanismParams
        Link dimensions.
    branch : int or None
        Requested sigma_FK in {-1, +1}, where
        sigma_FK = sign(((F - E) x (P - E))_z). When None, no root is
        selected: ``selected_index`` is -1 and ``p`` is None. The solver
        never picks a root on its own.

    Returns
    -------
    KinematicsResult
        ``fk_roots`` is (M, 2) float64 and ``fk_branches`` is (M,) int8 with
        M in {0, 1, 2}. ``q``, ``E``, ``F`` are always set. ``p`` is set only
        when a root matching ``branch`` was selected. ``degenerate`` is True
        when the knees coincide.
    """
    raise NotImplementedError


def inverse_kinematics(
    p: np.ndarray,
    params: MechanismParams,
    mode: tuple[int, int] | None = None,
) -> KinematicsResult:
    """Inverse kinematics for a target foot position.

    The left knee E lies on circle(A, a) and circle(P, b). The right knee F
    lies on circle(B, a) and circle(P, b).

    Parameters
    ----------
    p : (2,) float64
        Target foot position in mm.
    params : MechanismParams
        Link dimensions.
    mode : (int, int) or None
        Requested (sigma_L, sigma_R), each in {-1, +1}, with
        sigma_i = sign(((P - H_i) x (K_i - H_i))_z). When None, no candidate
        is selected: ``selected_index`` is -1 and ``q`` is None.

    Returns
    -------
    KinematicsResult
        ``ik_candidates`` is (K, 2) float64 and ``ik_modes`` is (K, 2) int8
        with K in {0, 1, 2, 3, 4}. ``p`` is always set. ``q``, ``E``, ``F``
        are set only when a candidate matching ``mode`` was selected.
        ``degenerate`` is True when a chain's circles coincide.
    """
    raise NotImplementedError


def jacobian(
    q: np.ndarray,
    params: MechanismParams,
    p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Differential kinematics matrices from ``A * p_dot = B * q_dot``.

    Parameters
    ----------
    q : (2,) float64
        Actuated angles [q1, q2] in radians.
    params : MechanismParams
        Link dimensions.
    p : (2,) float64
        Foot position in mm, consistent with ``q`` on the tracked branch.

    Returns
    -------
    A : (2, 2) float64
        Rows are the unit distal-link directions (P - E)/b and (P - F)/b.
    B : (2, 2) float64
        ``a * diag(sin(phi1 - q1), sin(phi2 - q2))``. Note that
        ``det(B) == a**2 * det(B_tilde)``.
    B_tilde : (2, 2) float64
        ``B / a``, dimensionless, entries in [-1, 1].
    """
    raise NotImplementedError


def margins_batch(
    q: np.ndarray,
    params: MechanismParams,
    p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Singularity margins and raw determinants for many configurations.

    Parameters
    ----------
    q : (N, 2) float64
        Actuated angles [q1, q2] in radians.
    params : MechanismParams
        Link dimensions.
    p : (N, 2) float64
        Foot positions in mm, consistent with ``q`` on the tracked branch.

    Returns
    -------
    mu1 : (N,) float64
        Type-1 margin, ``min(|sin(phi1 - q1)|, |sin(phi2 - q2)|)`` in [0, 1].
        Equals ``sigma_min(B_tilde)`` because B_tilde is diagonal.
    mu2 : (N,) float64
        Type-2 margin, ``|det(A)| = |sin(phi2 - phi1)|`` in [0, 1]. This is
        not ``sigma_min(A)``; see spec.md section 8.3.
    det_A : (N,) float64
        Raw determinant of A.
    det_B : (N,) float64
        Raw determinant of B, equal to ``a**2 * det(B_tilde)``.
    """
    raise NotImplementedError


def singularity_margins(
    q: np.ndarray,
    params: MechanismParams,
    p: np.ndarray,
) -> tuple[float, float, float, float]:
    """Singularity margins and raw determinants at one configuration.

    Parameters
    ----------
    q : (2,) float64
        Actuated angles [q1, q2] in radians.
    params : MechanismParams
        Link dimensions.
    p : (2,) float64
        Foot position in mm, consistent with ``q`` on the tracked branch.

    Returns
    -------
    mu1 : float
        Type-1 margin in [0, 1].
    mu2 : float
        Type-2 margin in [0, 1].
    det_A : float
        Raw determinant of A.
    det_B : float
        Raw determinant of B, equal to ``a**2 * det(B_tilde)``.
    """
    raise NotImplementedError

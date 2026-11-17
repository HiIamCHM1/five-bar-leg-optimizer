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

_TWO_PI = 2.0 * np.pi

# Class codes for the two-circle test of spec.md section 3.1. The order of the
# tests matters, so the classification lives in one place and every entry
# point shares it.
_COINCIDENT = 0
_DISJOINT = 1
_EXTERNAL_TANGENT = 2
_INTERNAL_TANGENT = 3
_ORDINARY = 4

_RELATION_NAMES = {
    _COINCIDENT: "coincident",
    _DISJOINT: "disjoint",
    _EXTERNAL_TANGENT: "external_tangent",
    _INTERNAL_TANGENT: "internal_tangent",
    _ORDINARY: "ordinary",
}

# Status codes returned by ``chain_knees``.
_STATUS_OK = 0
_STATUS_UNREACHABLE = 1
_STATUS_TANGENT = 2
_STATUS_DEGENERATE = 3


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
    q = np.asarray(q, dtype=np.float64)
    wrapped = np.remainder(q + np.pi, _TWO_PI) - np.pi
    return np.where(wrapped <= -np.pi, wrapped + _TWO_PI, wrapped)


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
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = np.arctan2(np.sin(a - b), np.cos(a - b))
    return np.where(diff <= -np.pi, diff + _TWO_PI, diff)


def _circle_class(dist: np.ndarray, r0: np.ndarray, r1: np.ndarray) -> np.ndarray:
    """Classify circle pairs, following the order of spec.md section 3.1.

    The tests are applied in the documented order: coincident and concentric
    disjoint are settled first, then external tangency, then internal
    tangency, then disjointness, and everything else is ordinary.

    Parameters
    ----------
    dist : (...,) float64
        Center distance in mm.
    r0, r1 : (...,) float64
        Radii in mm.

    Returns
    -------
    (...,) int8
        One of the ``_COINCIDENT``, ``_DISJOINT``, ``_EXTERNAL_TANGENT``,
        ``_INTERNAL_TANGENT``, ``_ORDINARY`` class codes.
    """
    dist = np.asarray(dist, dtype=np.float64)
    r0 = np.asarray(r0, dtype=np.float64)
    r1 = np.asarray(r1, dtype=np.float64)

    same_center = dist <= TOL
    gap = np.abs(r0 - r1)
    coincident = same_center & (gap <= TOL)
    concentric_disjoint = same_center & (gap > TOL)
    external = (~same_center) & (np.abs(dist - (r0 + r1)) <= TOL)
    internal = (~same_center) & (~external) & (np.abs(dist - gap) <= TOL)
    disjoint = (
        (~same_center)
        & (~external)
        & (~internal)
        & ((dist > r0 + r1) | (dist < gap))
    )

    cls = np.where(disjoint, _DISJOINT, _ORDINARY)
    cls = np.where(internal, _INTERNAL_TANGENT, cls)
    cls = np.where(external, _EXTERNAL_TANGENT, cls)
    cls = np.where(concentric_disjoint, _DISJOINT, cls)
    cls = np.where(coincident, _COINCIDENT, cls)
    return cls.astype(np.int8)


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
    cls = int(_circle_class(np.asarray(dist, dtype=np.float64), r0, r1))
    return _RELATION_NAMES[cls]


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
    c0 = np.asarray(c0, dtype=np.float64).reshape(2)
    c1 = np.asarray(c1, dtype=np.float64).reshape(2)
    r0 = float(r0)
    r1 = float(r1)

    delta = c1 - c0
    dist = float(np.hypot(delta[0], delta[1]))
    cls = int(_circle_class(dist, r0, r1))

    if cls == _COINCIDENT:
        raise DegenerateGeometryError(
            "circle centers coincide within tolerance and the radii match; "
            "the intersection is infinite"
        )
    if cls == _DISJOINT:
        return np.zeros((0, 2), dtype=np.float64)

    e = delta / dist
    if cls == _EXTERNAL_TANGENT:
        roots = (c0 + r0 * e).reshape(1, 2)
    elif cls == _INTERNAL_TANGENT:
        direction = 1.0 if r0 > r1 else -1.0
        roots = (c0 + direction * r0 * e).reshape(1, 2)
    else:
        x = (dist * dist + r0 * r0 - r1 * r1) / (2.0 * dist)
        h = float(np.sqrt(max(r0 * r0 - x * x, 0.0)))
        n = np.array([-e[1], e[0]])
        roots = np.stack([c0 + x * e + h * n, c0 + x * e - h * n])

    order = np.lexsort((roots[:, 0], roots[:, 1]))
    return roots[order]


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
    p = np.asarray(p, dtype=np.float64)
    if p.ndim == 1 and p.shape == (2,):
        p = p.reshape(1, 2)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"p must have shape (N, 2), got {p.shape}")
    base = np.asarray(base, dtype=np.float64).reshape(2)
    a = float(a)
    b = float(b)
    sigma = int(sigma)
    if sigma not in (-1, 1):
        raise ValueError(f"sigma must be +1 or -1, got {sigma!r}")

    delta = p - base
    dist = np.hypot(delta[:, 0], delta[:, 1])
    cls = _circle_class(dist, a, b)

    status = np.full(p.shape[0], _STATUS_OK, dtype=np.int8)
    status[cls == _DISJOINT] = _STATUS_UNREACHABLE
    status[(cls == _EXTERNAL_TANGENT) | (cls == _INTERNAL_TANGENT)] = _STATUS_TANGENT
    status[cls == _COINCIDENT] = _STATUS_DEGENERATE

    ordinary = cls == _ORDINARY
    tangent = (cls == _EXTERNAL_TANGENT) | (cls == _INTERNAL_TANGENT)

    safe_dist = np.where(dist > TOL, dist, 1.0)
    e = delta / safe_dist[:, None]
    x = np.where(dist > TOL, (dist * dist + a * a - b * b) / (2.0 * safe_dist), 0.0)
    h = np.where(ordinary, np.sqrt(np.maximum(a * a - x * x, 0.0)), 0.0)
    n = np.column_stack([-e[:, 1], e[:, 0]])

    knee = base + x[:, None] * e + (sigma * h)[:, None] * n

    knees = np.full((p.shape[0], 2), np.nan, dtype=np.float64)
    # A tangent chain has a single knee whose branch sign is +1 by convention,
    # so the -1 branch does not exist there.
    keep = ordinary | (tangent & (sigma == 1))
    knees[keep] = knee[keep]
    return knees, status, dist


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
    E = np.asarray(E, dtype=np.float64).reshape(2)
    F = np.asarray(F, dtype=np.float64).reshape(2)
    b = float(b)

    delta = F - E
    dist = float(np.hypot(delta[0], delta[1]))
    cls = int(_circle_class(dist, b, b))

    if cls == _COINCIDENT:
        raise DegenerateGeometryError(
            "the knees coincide, so the two distal circles coincide and the "
            "foot position is indeterminate"
        )
    if cls == _DISJOINT:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.int8)

    e = delta / dist
    if cls == _EXTERNAL_TANGENT:
        # Single tangent root at the midpoint of E -> F. The cross product is
        # exactly zero there, so the convention assigns +1.
        return (E + b * e).reshape(1, 2), np.array([1], dtype=np.int8)

    x = dist / 2.0
    h = float(np.sqrt(max(b * b - x * x, 0.0)))
    n = np.array([-e[1], e[0]])
    # The left normal of e carries the +1 branch: the cross product
    # (F - E) x (root - E) is positive for the +h*n root.
    roots = np.stack([E + x * e - h * n, E + x * e + h * n])
    signs = np.array([-1, 1], dtype=np.int8)
    return roots, signs


def fk_roots_batch(
    q: np.ndarray,
    params: MechanismParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Distal roots and branch labels for many configurations.

    Slot 0 of the root axis always holds the -1 branch and slot 1 the +1
    branch, so a missing root is NaN and carries sign 0.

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
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError(f"q must have shape (N, 2), got {q.shape}")

    n_samples = q.shape[0]
    a = float(params.a)
    b = float(params.b)
    d = float(params.d)

    E = np.column_stack([a * np.cos(q[:, 0]), a * np.sin(q[:, 0])])
    F = np.column_stack([d + a * np.cos(q[:, 1]), a * np.sin(q[:, 1])])

    delta = F - E
    dist = np.hypot(delta[:, 0], delta[:, 1])
    cls = _circle_class(dist, b, b)

    ordinary = cls == _ORDINARY
    tangent = cls == _EXTERNAL_TANGENT
    degenerate = cls == _COINCIDENT

    safe_dist = np.where(dist > TOL, dist, 1.0)
    e = delta / safe_dist[:, None]
    x = dist / 2.0
    h = np.where(ordinary, np.sqrt(np.maximum(b * b - x * x, 0.0)), 0.0)
    n = np.column_stack([-e[:, 1], e[:, 0]])
    mid = E + x[:, None] * e

    roots = np.full((n_samples, 2, 2), np.nan, dtype=np.float64)
    signs = np.zeros((n_samples, 2), dtype=np.int8)

    ordinary_idx = np.flatnonzero(ordinary)
    roots[ordinary_idx, 0, :] = mid[ordinary_idx] - h[ordinary_idx, None] * n[ordinary_idx]
    roots[ordinary_idx, 1, :] = mid[ordinary_idx] + h[ordinary_idx, None] * n[ordinary_idx]
    signs[ordinary_idx, 0] = -1
    signs[ordinary_idx, 1] = 1

    tangent_idx = np.flatnonzero(tangent)
    roots[tangent_idx, 1, :] = E[tangent_idx] + b * e[tangent_idx]
    signs[tangent_idx, 1] = 1

    valid = ordinary | tangent
    return roots, signs, valid, degenerate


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
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if q.shape != (2,):
        raise ValueError(f"q must have shape (2,), got {q.shape}")

    a = float(params.a)
    b = float(params.b)
    E = params.base_left + a * np.array([np.cos(q[0]), np.sin(q[0])])
    F = params.base_right + a * np.array([np.cos(q[1]), np.sin(q[1])])

    try:
        roots, signs = fk_roots(E, F, b)
    except DegenerateGeometryError:
        return KinematicsResult(
            reachable=False,
            q=q,
            p=None,
            E=E,
            F=F,
            ik_candidates=np.zeros((0, 2), dtype=np.float64),
            ik_modes=np.zeros((0, 2), dtype=np.int8),
            fk_roots=np.zeros((0, 2), dtype=np.float64),
            fk_branches=np.zeros(0, dtype=np.int8),
            selected_index=-1,
            residual=float("inf"),
            degenerate=True,
        )

    selected_index = -1
    p = None
    if branch is not None:
        matches = np.flatnonzero(signs == int(branch))
        if matches.size:
            selected_index = int(matches[0])
            p = roots[selected_index]

    if p is None:
        residual = float("inf")
    else:
        residual = max(
            abs(float(np.linalg.norm(p - E)) - b),
            abs(float(np.linalg.norm(p - F)) - b),
        )

    return KinematicsResult(
        reachable=bool(roots.shape[0] > 0),
        q=q,
        p=p,
        E=E,
        F=F,
        ik_candidates=np.zeros((0, 2), dtype=np.float64),
        ik_modes=np.zeros((0, 2), dtype=np.int8),
        fk_roots=roots,
        fk_branches=signs,
        selected_index=selected_index,
        residual=residual,
        degenerate=False,
    )


def _chain_branches(
    p: np.ndarray,
    base: np.ndarray,
    a: float,
    b: float,
) -> tuple[list[np.ndarray], list[int], bool]:
    """Knees of one chain with their branch signs.

    Returns the knees ordered by branch sign (+1 first), the matching signs,
    and a flag telling whether the chain geometry is degenerate.
    """
    plus_knee, plus_status, _ = chain_knees(p, base, a, b, +1)
    minus_knee, minus_status, _ = chain_knees(p, base, a, b, -1)
    if int(plus_status[0]) == _STATUS_DEGENERATE or int(minus_status[0]) == _STATUS_DEGENERATE:
        return [], [], True

    knees: list[np.ndarray] = []
    signs: list[int] = []
    if bool(np.all(np.isfinite(plus_knee[0]))):
        knees.append(plus_knee[0])
        signs.append(+1)
    if bool(np.all(np.isfinite(minus_knee[0]))):
        knees.append(minus_knee[0])
        signs.append(-1)
    return knees, signs, False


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
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    if p.shape != (2,):
        raise ValueError(f"p must have shape (2,), got {p.shape}")

    a = float(params.a)
    b = float(params.b)
    d = float(params.d)
    target = p.reshape(1, 2)

    left_knees, left_signs, left_degenerate = _chain_branches(
        target, params.base_left, a, b
    )
    right_knees, right_signs, right_degenerate = _chain_branches(
        target, params.base_right, a, b
    )
    degenerate = left_degenerate or right_degenerate

    candidates: list[np.ndarray] = []
    modes: list[tuple[int, int]] = []
    knees: list[tuple[np.ndarray, np.ndarray]] = []
    for (E, sigma_l) in zip(left_knees, left_signs):
        for (F, sigma_r) in zip(right_knees, right_signs):
            q1 = float(np.arctan2(E[1] - 0.0, E[0] - 0.0))
            q2 = float(np.arctan2(F[1] - 0.0, F[0] - d))
            candidates.append(np.array([q1, q2], dtype=np.float64))
            modes.append((sigma_l, sigma_r))
            knees.append((E, F))

    if candidates:
        ik_candidates = np.stack(candidates)
    else:
        ik_candidates = np.zeros((0, 2), dtype=np.float64)
    ik_modes = (
        np.array(modes, dtype=np.int8).reshape(-1, 2)
        if modes
        else np.zeros((0, 2), dtype=np.int8)
    )

    selected_index = -1
    q = None
    E_sel = None
    F_sel = None
    if mode is not None:
        wanted = (int(mode[0]), int(mode[1]))
        for index, candidate_mode in enumerate(modes):
            if candidate_mode == wanted:
                selected_index = index
                break
        if selected_index >= 0:
            q = ik_candidates[selected_index]
            E_sel, F_sel = knees[selected_index]

    if q is None:
        residual = float("inf")
    else:
        residual = max(
            abs(float(np.linalg.norm(p - E_sel)) - b),
            abs(float(np.linalg.norm(p - F_sel)) - b),
        )

    return KinematicsResult(
        reachable=bool(len(candidates) > 0),
        q=q,
        p=p,
        E=E_sel,
        F=F_sel,
        ik_candidates=ik_candidates,
        ik_modes=ik_modes,
        fk_roots=np.zeros((0, 2), dtype=np.float64),
        fk_branches=np.zeros(0, dtype=np.int8),
        selected_index=selected_index,
        residual=residual,
        degenerate=degenerate,
    )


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
        Rows are the unit distal-link directions (P - E)/b and (P - F)/b,
        with E and F the knees of q, that is
        E = A + a*[cos(q1), sin(q1)] and F = B + a*[cos(q2), sin(q2)].
    B : (2, 2) float64
        ``a * diag(sin(phi1 - q1), sin(phi2 - q2))``, with phi1 and phi2 the
        angles of the unit distal directions (P - E)/b and (P - F)/b. Note
        that ``det(B) == a**2 * det(B_tilde)``.
    B_tilde : (2, 2) float64
        ``B / a``, dimensionless, entries in [-1, 1].
    """
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    if q.shape != (2,) or p.shape != (2,):
        raise ValueError("q and p must both have shape (2,)")

    a = float(params.a)
    b = float(params.b)

    E = params.base_left + a * np.array([np.cos(q[0]), np.sin(q[0])])
    F = params.base_right + a * np.array([np.cos(q[1]), np.sin(q[1])])

    u1 = (p - E) / b
    u2 = (p - F) / b
    phi1 = float(np.arctan2(u1[1], u1[0]))
    phi2 = float(np.arctan2(u2[1], u2[0]))

    A = np.array([[u1[0], u1[1]], [u2[0], u2[1]]], dtype=np.float64)
    B = a * np.diag([np.sin(phi1 - q[0]), np.sin(phi2 - q[1])])
    B_tilde = B / a
    return A, B, B_tilde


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
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError(f"q must have shape (N, 2), got {q.shape}")
    if p.shape != q.shape:
        raise ValueError(f"p must have shape {q.shape}, got {p.shape}")

    a = float(params.a)
    b = float(params.b)
    d = float(params.d)

    E = np.column_stack([a * np.cos(q[:, 0]), a * np.sin(q[:, 0])])
    F = np.column_stack([d + a * np.cos(q[:, 1]), a * np.sin(q[:, 1])])

    u1 = (p - E) / b
    u2 = (p - F) / b
    phi1 = np.arctan2(u1[:, 1], u1[:, 0])
    phi2 = np.arctan2(u2[:, 1], u2[:, 0])

    sin1 = np.sin(phi1 - q[:, 0])
    sin2 = np.sin(phi2 - q[:, 1])

    mu1 = np.minimum(np.abs(sin1), np.abs(sin2))
    det_A = u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]
    mu2 = np.abs(det_A)
    det_B = (a * a) * (sin1 * sin2)
    return mu1, mu2, det_A, det_B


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
    q = np.asarray(q, dtype=np.float64).reshape(1, 2)
    p = np.asarray(p, dtype=np.float64).reshape(1, 2)
    mu1, mu2, det_A, det_B = margins_batch(q, params, p)
    return (
        float(mu1[0]),
        float(mu2[0]),
        float(det_A[0]),
        float(det_B[0]),
    )

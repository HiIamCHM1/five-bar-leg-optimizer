"""Vectorized closed-form kinematics for a symmetrical planar five-bar."""

from __future__ import annotations

import numpy as np

from .types import MechanismParams

#: Geometric tolerance in millimetres, shared with the V1 reference solver.
TOL = 1e-9

_COINCIDENT = 0
_DISJOINT = 1
_EXTERNAL_TANGENT = 2
_INTERNAL_TANGENT = 3
_ORDINARY = 4


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    wrapped = np.remainder(np.asarray(angles, dtype=float) + np.pi, 2.0 * np.pi) - np.pi
    return np.where(wrapped <= -np.pi, wrapped + 2.0 * np.pi, wrapped)


def angle_diff(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    difference = np.arctan2(np.sin(first - second), np.cos(first - second))
    return np.where(difference <= -np.pi, difference + 2.0 * np.pi, difference)


def _circle_class(dist: np.ndarray, r0: float, r1: float) -> np.ndarray:
    """Classify two circles in the same order as the V1 reference solver."""
    dist = np.asarray(dist, dtype=float)
    r0 = np.asarray(r0, dtype=float)
    r1 = np.asarray(r1, dtype=float)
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


def chain_knees(
    targets: np.ndarray,
    base: np.ndarray,
    a: float,
    b: float,
    sigma: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve one two-link chain. Status 0 is ordinary, 1 unreachable, 2 tangent, 3 degenerate."""
    points = np.asarray(targets, dtype=float).reshape(-1, 2)
    origin = np.asarray(base, dtype=float).reshape(2)
    sigma = int(sigma)
    if sigma not in (-1, 1):
        raise ValueError(f"sigma must be +1 or -1, got {sigma!r}")

    delta = points - origin
    distance = np.hypot(delta[:, 0], delta[:, 1])
    cls = _circle_class(distance, a, b)
    status = np.zeros(len(points), dtype=np.int8)
    status[cls == _DISJOINT] = 1
    status[(cls == _EXTERNAL_TANGENT) | (cls == _INTERNAL_TANGENT)] = 2
    status[cls == _COINCIDENT] = 3

    ordinary = cls == _ORDINARY
    tangent = (cls == _EXTERNAL_TANGENT) | (cls == _INTERNAL_TANGENT)
    safe = np.where(distance > TOL, distance, 1.0)
    direction = delta / safe[:, None]
    along = np.where(distance > TOL, (distance**2 + a**2 - b**2) / (2.0 * safe), 0.0)
    height = np.where(ordinary, np.sqrt(np.maximum(a**2 - along**2, 0.0)), 0.0)
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    calculated = origin + along[:, None] * direction + (sigma * height)[:, None] * normal

    # A tangent chain has one root, assigned to sigma=+1 by convention.
    keep = ordinary | (tangent & (sigma == 1))
    knees = np.full((len(points), 2), np.nan)
    knees[keep] = calculated[keep]
    return knees, status, distance


def forward_roots(
    q: np.ndarray,
    params: MechanismParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return distal roots, their branch signs, and coincident-knee flags.

    Root slot 0 is sigma=-1 and slot 1 is sigma=+1. Missing roots remain NaN
    with sign zero; a single external-tangent root occupies the +1 slot.
    """
    angles = np.asarray(q, dtype=float).reshape(-1, 2)
    left = params.base_left + params.a * np.column_stack((np.cos(angles[:, 0]), np.sin(angles[:, 0])))
    right = params.base_right + params.a * np.column_stack((np.cos(angles[:, 1]), np.sin(angles[:, 1])))
    delta = right - left
    distance = np.hypot(delta[:, 0], delta[:, 1])
    cls = _circle_class(distance, params.b, params.b)
    ordinary = cls == _ORDINARY
    tangent = cls == _EXTERNAL_TANGENT
    degenerate = cls == _COINCIDENT

    safe = np.where(distance > TOL, distance, 1.0)
    direction = delta / safe[:, None]
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    midpoint = left + (distance / 2.0)[:, None] * direction
    height = np.where(ordinary, np.sqrt(np.maximum(params.b**2 - (distance / 2.0) ** 2, 0.0)), 0.0)

    roots = np.full((len(angles), 2, 2), np.nan)
    ordinary_indices = np.flatnonzero(ordinary)
    roots[ordinary_indices, 0, :] = (
        midpoint[ordinary_indices] - height[ordinary_indices, None] * normal[ordinary_indices]
    )
    roots[ordinary_indices, 1, :] = (
        midpoint[ordinary_indices] + height[ordinary_indices, None] * normal[ordinary_indices]
    )
    tangent_indices = np.flatnonzero(tangent)
    roots[tangent_indices, 1, :] = (left + params.b * direction)[tangent_indices]

    signs = np.zeros((len(angles), 2), dtype=np.int8)
    signs[ordinary_indices, 0] = -1
    signs[ordinary_indices, 1] = 1
    signs[tangent_indices, 1] = 1
    return roots, signs, degenerate


def determinants_batch(
    q: np.ndarray,
    params: MechanismParams,
    feet: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return V1 mu1/mu2 margins and the raw determinants of A and B."""
    angles = np.asarray(q, dtype=float).reshape(-1, 2)
    points = np.asarray(feet, dtype=float).reshape(-1, 2)
    left = params.base_left + params.a * np.column_stack((np.cos(angles[:, 0]), np.sin(angles[:, 0])))
    right = params.base_right + params.a * np.column_stack((np.cos(angles[:, 1]), np.sin(angles[:, 1])))
    u_left = (points - left) / params.b
    u_right = (points - right) / params.b
    phi_left = np.arctan2(u_left[:, 1], u_left[:, 0])
    phi_right = np.arctan2(u_right[:, 1], u_right[:, 0])
    sin_left = np.sin(phi_left - angles[:, 0])
    sin_right = np.sin(phi_right - angles[:, 1])
    mu1 = np.minimum(np.abs(sin_left), np.abs(sin_right))
    det_a = u_left[:, 0] * u_right[:, 1] - u_left[:, 1] * u_right[:, 0]
    mu2 = np.abs(det_a)
    det_b = params.a**2 * sin_left * sin_right
    return mu1, mu2, det_a, det_b


def margins_batch(
    q: np.ndarray,
    params: MechanismParams,
    feet: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the two singularity margins, preserving V2's two-value API."""
    mu1, mu2, _det_a, _det_b = determinants_batch(q, params, feet)
    return mu1, mu2


def differential_matrices(
    q: np.ndarray,
    params: MechanismParams,
    feet: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return A and B in A * foot_velocity = B * joint_velocity, with lengths in mm."""
    angles = np.asarray(q, dtype=float).reshape(-1, 2)
    points = np.asarray(feet, dtype=float).reshape(-1, 2)
    left = params.base_left + params.a * np.column_stack((np.cos(angles[:, 0]), np.sin(angles[:, 0])))
    right = params.base_right + params.a * np.column_stack((np.cos(angles[:, 1]), np.sin(angles[:, 1])))
    u_left = (points - left) / params.b
    u_right = (points - right) / params.b
    phi_left = np.arctan2(u_left[:, 1], u_left[:, 0])
    phi_right = np.arctan2(u_right[:, 1], u_right[:, 0])
    matrix_a = np.stack((u_left, u_right), axis=1)
    matrix_b = np.zeros((len(angles), 2, 2), dtype=float)
    matrix_b[:, 0, 0] = params.a * np.sin(phi_left - angles[:, 0])
    matrix_b[:, 1, 1] = params.a * np.sin(phi_right - angles[:, 1])
    return matrix_a, matrix_b


def knee_points(q: np.ndarray, params: MechanismParams) -> tuple[np.ndarray, np.ndarray]:
    angles = np.asarray(q, dtype=float).reshape(-1, 2)
    left = params.base_left + params.a * np.column_stack((np.cos(angles[:, 0]), np.sin(angles[:, 0])))
    right = params.base_right + params.a * np.column_stack((np.cos(angles[:, 1]), np.sin(angles[:, 1])))
    return left, right

"""Vectorized closed-form kinematics for a symmetrical planar five-bar."""

from __future__ import annotations

import numpy as np

from .types import MechanismParams

TOL = 1e-9


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    wrapped = np.remainder(np.asarray(angles, dtype=float) + np.pi, 2.0 * np.pi) - np.pi
    return np.where(wrapped <= -np.pi, wrapped + 2.0 * np.pi, wrapped)


def angle_diff(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    difference = np.arctan2(np.sin(first - second), np.cos(first - second))
    return np.where(difference <= -np.pi, difference + 2.0 * np.pi, difference)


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
    delta = points - origin
    distance = np.hypot(delta[:, 0], delta[:, 1])
    same_center = distance <= TOL
    external = np.isclose(distance, a + b, rtol=0.0, atol=TOL) & ~same_center
    internal = np.isclose(distance, abs(a - b), rtol=0.0, atol=TOL) & ~same_center & ~external
    disjoint = (distance > a + b + TOL) | (distance < abs(a - b) - TOL)
    coincident = same_center & np.isclose(a, b, rtol=0.0, atol=TOL)
    status = np.zeros(len(points), dtype=np.int8)
    status[disjoint | (same_center & ~coincident)] = 1
    status[external | internal] = 2
    status[coincident] = 3

    safe = np.where(distance > TOL, distance, 1.0)
    direction = delta / safe[:, None]
    along = np.where(distance > TOL, (distance**2 + a**2 - b**2) / (2.0 * safe), 0.0)
    ordinary = status == 0
    height = np.where(ordinary, np.sqrt(np.maximum(a**2 - along**2, 0.0)), 0.0)
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    calculated = origin + along[:, None] * direction + (int(sigma) * height)[:, None] * normal
    keep = ordinary | ((status == 2) & (int(sigma) == 1))
    knees = np.full((len(points), 2), np.nan)
    knees[keep] = calculated[keep]
    return knees, status, distance


def forward_roots(
    q: np.ndarray,
    params: MechanismParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return distal roots, their branch signs, and coincident-knee flags."""
    angles = np.asarray(q, dtype=float).reshape(-1, 2)
    left = params.base_left + params.a * np.column_stack((np.cos(angles[:, 0]), np.sin(angles[:, 0])))
    right = params.base_right + params.a * np.column_stack((np.cos(angles[:, 1]), np.sin(angles[:, 1])))
    delta = right - left
    distance = np.hypot(delta[:, 0], delta[:, 1])
    ordinary = (distance < 2.0 * params.b - TOL) & (distance > TOL)
    tangent = np.isclose(distance, 2.0 * params.b, rtol=0.0, atol=TOL)
    degenerate = distance <= TOL
    safe = np.where(distance > TOL, distance, 1.0)
    direction = delta / safe[:, None]
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    midpoint = left + 0.5 * delta
    height = np.where(ordinary, np.sqrt(np.maximum(params.b**2 - (distance / 2.0) ** 2, 0.0)), 0.0)
    roots = np.full((len(angles), 2, 2), np.nan)
    roots[:, 0, :] = midpoint - height[:, None] * normal
    roots[:, 1, :] = midpoint + height[:, None] * normal
    roots[tangent, 1, :] = (left + params.b * direction)[tangent]
    signs = np.zeros((len(angles), 2), dtype=np.int8)
    signs[ordinary | tangent, 1] = 1
    signs[ordinary, 0] = -1
    return roots, signs, degenerate


def margins_batch(
    q: np.ndarray,
    params: MechanismParams,
    feet: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    angles = np.asarray(q, dtype=float).reshape(-1, 2)
    points = np.asarray(feet, dtype=float).reshape(-1, 2)
    left = params.base_left + params.a * np.column_stack((np.cos(angles[:, 0]), np.sin(angles[:, 0])))
    right = params.base_right + params.a * np.column_stack((np.cos(angles[:, 1]), np.sin(angles[:, 1])))
    u_left = (points - left) / params.b
    u_right = (points - right) / params.b
    phi_left = np.arctan2(u_left[:, 1], u_left[:, 0])
    phi_right = np.arctan2(u_right[:, 1], u_right[:, 0])
    mu1 = np.minimum(
        np.abs(np.sin(phi_left - angles[:, 0])),
        np.abs(np.sin(phi_right - angles[:, 1])),
    )
    mu2 = np.abs(u_left[:, 0] * u_right[:, 1] - u_left[:, 1] * u_right[:, 0])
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

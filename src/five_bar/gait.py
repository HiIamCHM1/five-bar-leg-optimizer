"""Headless analytical walking-cycle generation.

This module produces the exact time samples that the actuator and the
clearance evaluators consume. It does not solve linkage kinematics and it
does not resample an existing ``TaskPath``: every position, velocity, and
acceleration is the analytical value of the profile at the stored sample
time.

The equations live in ``leg_suite_spec.md`` section 5:

* section 5.1 fixes the time grid, the stance profile, and the exact
  rational stance/swing split;
* section 5.2 defines the velocity-matched swing profile;
* section 5.3 defines the cycloid swing profile;
* section 5.4 defines the closed-path representation.

Nothing here imports Qt, so the whole module runs on a machine with no
display.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .leg_types import GaitConfig, WalkingCycle
from .packaging import MotorMount, local_to_world
from .types import TaskPath

__all__ = ["generate_walking_cycle"]

#: The slack used when a horizontal extreme is compared with the stance
#: interval. It only absorbs the rounding of the analytical evaluation.
_FLARE_TOL_MM = 1e-9

#: The name given to the closed task path of a generated cycle.
_TASK_PATH_NAME = "walking_cycle"


def _resolve_stride_center(
    gait_config: GaitConfig,
    mount: MotorMount | None,
) -> float:
    """Resolve the chassis x centre of the stride.

    Parameters
    ----------
    gait_config : GaitConfig
        The configuration of the cycle.
    mount : MotorMount or None
        The chassis motor placement, when the cycle is mounted in a box.

    Returns
    -------
    float
        The stride centre in chassis millimetres.

    Raises
    ------
    ValueError
        When the configuration carries no centre and no mount is supplied.
        Without a mount there is no base spacing to derive one from.
    """
    if gait_config.stride_center_x_mm is not None:
        return float(gait_config.stride_center_x_mm)
    if mount is not None:
        return float(mount.distance) / 2.0
    raise ValueError(
        "stride_center_x_mm is required when no mount is supplied: "
        "without a mount there is no base spacing to derive the stride "
        "centre from"
    )


def _swing_state(
    gait_config: GaitConfig,
    tau: np.ndarray,
    stride_center_x_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the swing profile and its two analytical derivatives.

    The helper is private on purpose: the public API of this module stays a
    single function. It is vectorised over ``tau`` so that a test can ask
    for the analytical ``tau = 1`` boundary without the generator having to
    store a duplicate period endpoint.

    Parameters
    ----------
    gait_config : GaitConfig
        The configuration of the cycle. It selects the swing profile.
    tau : (M,) float64
        The swing fractions, ``0 <= tau < 1``.
    stride_center_x_mm : float
        The resolved chassis x centre of the stride, in millimetres.

    Returns
    -------
    tuple of (M, 2) float64
        The position, the velocity, and the acceleration of the active toe
        target, in chassis coordinates, in mm, mm/s, and mm/s^2.
    """
    fractions = np.asarray(tau, dtype=np.float64).reshape(-1)
    height = gait_config.ride_height_mm
    travel = gait_config.stance_travel_mm
    clearance = gait_config.swing_clearance_mm
    period = gait_config.cycle_period_s
    stance_s = gait_config.duty_factor * period
    swing_s = (1.0 - gait_config.duty_factor) * period
    center = float(stride_center_x_mm)

    if gait_config.swing_profile == "velocity_matched":
        ratio = swing_s / stance_s
        quintic = 10.0 * fractions**3 - 15.0 * fractions**4 + 6.0 * fractions**5
        quintic_dot = 30.0 * fractions**2 - 60.0 * fractions**3 + 30.0 * fractions**4
        quintic_ddot = 60.0 * fractions - 180.0 * fractions**2 + 120.0 * fractions**3
        shape = (1.0 + ratio) * quintic - ratio * fractions
        shape_dot = (1.0 + ratio) * quintic_dot - ratio
        shape_ddot = (1.0 + ratio) * quintic_ddot
    else:
        angle = 2.0 * math.pi * fractions
        shape = fractions - np.sin(angle) / (2.0 * math.pi)
        shape_dot = 1.0 - np.cos(angle)
        shape_ddot = 2.0 * math.pi * np.sin(angle)

    x = center - travel / 2.0 + travel * shape
    x_dot = travel / swing_s * shape_dot
    x_ddot = travel / swing_s**2 * shape_ddot
    y = -height + clearance * np.sin(math.pi * fractions) ** 2
    y_dot = clearance * math.pi / swing_s * np.sin(2.0 * math.pi * fractions)
    y_ddot = (
        2.0 * clearance * math.pi**2 / swing_s**2 * np.cos(2.0 * math.pi * fractions)
    )

    return (
        np.column_stack((x, y)),
        np.column_stack((x_dot, y_dot)),
        np.column_stack((x_ddot, y_ddot)),
    )


def _matched_horizontal_extremes(
    gait_config: GaitConfig,
    stride_center_x_mm: float,
) -> tuple[float, float]:
    """The continuous horizontal extremes of the velocity-matched swing.

    The horizontal shape is ``f(tau) = (1+r)*Q(tau) - r*tau`` with
    ``r = Tsw/Tst``. Its derivative vanishes where
    ``Q'(tau) = r/(1+r)``, and ``Q'(tau) = 30*tau^2*(1-tau)^2`` is a
    symmetric parabola in ``tau*(1-tau)``. The stationary points therefore
    have a closed form, and no sampling or numerical search is needed.

    Parameters
    ----------
    gait_config : GaitConfig
        The configuration of the cycle.
    stride_center_x_mm : float
        The resolved chassis x centre of the stride, in millimetres.

    Returns
    -------
    tuple of float
        The smallest and the largest horizontal position of the swing, in
        chassis millimetres.
    """
    travel = gait_config.stance_travel_mm
    period = gait_config.cycle_period_s
    stance_s = gait_config.duty_factor * period
    swing_s = (1.0 - gait_config.duty_factor) * period
    ratio = swing_s / stance_s
    share = ratio / (1.0 + ratio)
    root = math.sqrt(share / 30.0)
    discriminant = 1.0 - 4.0 * root
    # tau = 0 and tau = 1 are the swing boundaries, the other two values
    # are the stationary points of the horizontal shape.
    taus = [0.0, 1.0]
    if discriminant >= 0.0:
        branch = math.sqrt(discriminant)
        taus.append((1.0 - branch) / 2.0)
        taus.append((1.0 + branch) / 2.0)
    positions = _swing_state(gait_config, np.array(taus), stride_center_x_mm)[0]
    return float(np.min(positions[:, 0])), float(np.max(positions[:, 0]))


def _cycle_warnings(
    gait_config: GaitConfig,
    stride_center_x_mm: float,
) -> tuple[str, ...]:
    """The honest boundary notes of one generated cycle.

    Parameters
    ----------
    gait_config : GaitConfig
        The configuration of the cycle.
    stride_center_x_mm : float
        The resolved chassis x centre of the stride, in millimetres.

    Returns
    -------
    tuple of str
        The warnings of the cycle. Empty when the profile has nothing to
        report.
    """
    travel = gait_config.stance_travel_mm
    low = float(stride_center_x_mm) - travel / 2.0
    high = float(stride_center_x_mm) + travel / 2.0

    if gait_config.swing_profile == "velocity_matched":
        minimum, maximum = _matched_horizontal_extremes(gait_config, stride_center_x_mm)
        if maximum <= high + _FLARE_TOL_MM and minimum >= low - _FLARE_TOL_MM:
            return ()
        return (
            "velocity_matched swing leaves the stance interval "
            f"[{low:.3f}, {high:.3f}] mm: the horizontal flare reaches "
            f"{maximum:.3f} mm forward and {minimum:.3f} mm backward. "
            "Position and velocity stay continuous at liftoff and touchdown, "
            "so the matched profile is C1. The vertical acceleration steps "
            "at the swing boundaries.",
        )

    stance_velocity = -travel / (gait_config.duty_factor * gait_config.cycle_period_s)
    return (
        "cycloid swing has a boundary velocity step: the horizontal endpoint "
        "velocity is 0.000 mm/s instead of the stance velocity "
        f"{stance_velocity:.3f} mm/s, so the horizontal velocity jumps at "
        "liftoff and touchdown.",
    )


def generate_walking_cycle(
    gait_config: GaitConfig,
    mount: MotorMount | None = None,
) -> WalkingCycle:
    """Generate a uniform-time closed stance/swing cycle.

    The cycle holds the exact analytical samples of the configured
    profile. The stored time grid is ``t_k = k*T/N`` for ``k = 0..N-1``,
    so the analytical period endpoint ``t = T`` is never stored and the
    closing segment from sample ``N-1`` back to sample ``0`` is implicit.

    The stance/swing split uses exact rational arithmetic:
    ``n_stance = ceil(Fraction(str(duty_factor)) * n_samples)``. A sample
    that lands exactly on the liftoff time belongs to the swing and
    therefore carries the swing right-hand derivatives.

    See ``leg_suite_spec.md`` section 5 for the exact analytical profiles.

    Parameters
    ----------
    gait_config : GaitConfig
        The configuration of the cycle. It carries its own validation.
    mount : MotorMount or None
        The chassis motor placement, when the leg is mounted inside a
        packaging box. A mount also supplies the default stride centre.

    Returns
    -------
    WalkingCycle
        The generated cycle. Its analytical arrays stay in chassis
        coordinates; only ``task_path.points`` is moved into box
        coordinates when a mount is supplied.

    Raises
    ------
    ValueError
        When the configuration carries no stride centre and no mount is
        supplied, so no base spacing is available.
    """
    count = gait_config.n_samples
    period = gait_config.cycle_period_s
    dt = period / count
    stance_s = gait_config.duty_factor * period
    swing_s = (1.0 - gait_config.duty_factor) * period
    height = gait_config.ride_height_mm
    travel = gait_config.stance_travel_mm

    center = _resolve_stride_center(gait_config, mount)

    t_s = np.arange(count, dtype=np.float64) * dt
    indices = np.arange(count)
    beta_fraction = Fraction(str(gait_config.duty_factor))
    n_stance = math.ceil(beta_fraction * count)
    is_stance = indices < n_stance

    p_mm = np.zeros((count, 2), dtype=np.float64)
    v_mm_s = np.zeros((count, 2), dtype=np.float64)
    a_mm_s2 = np.zeros((count, 2), dtype=np.float64)
    phase_name = np.full(count, "swing", dtype="<U12")

    # Stance: a straight sweep at constant height and constant speed.
    sigma = t_s[is_stance] / stance_s
    p_mm[is_stance, 0] = center + travel / 2.0 - travel * sigma
    p_mm[is_stance, 1] = -height
    v_mm_s[is_stance, 0] = -travel / stance_s

    # The stance thirds are compared with exact rationals, so a sample that
    # lands exactly on a third boundary is never misclassified by a binary
    # float.
    for index in range(n_stance):
        fraction = Fraction(index, count) / beta_fraction
        if fraction < Fraction(1, 3):
            phase_name[index] = "early_stance"
        elif fraction < Fraction(2, 3):
            phase_name[index] = "mid_stance"
        else:
            phase_name[index] = "late_stance"

    # Swing: the analytical profile and its two analytical derivatives.
    tau = (t_s[~is_stance] - stance_s) / swing_s
    swing_p, swing_v, swing_a = _swing_state(gait_config, tau, center)
    p_mm[~is_stance] = swing_p
    v_mm_s[~is_stance] = swing_v
    a_mm_s2[~is_stance] = swing_a

    # Only the task path moves into box coordinates. The analytical arrays
    # stay in the chassis frame in both cases.
    points = p_mm if mount is None else local_to_world(p_mm, mount)
    task_path = TaskPath(points=points, name=_TASK_PATH_NAME, closed=True)

    return WalkingCycle(
        config=gait_config,
        task_path=task_path,
        t_s=t_s,
        p_mm=p_mm,
        v_mm_s=v_mm_s,
        a_mm_s2=a_mm_s2,
        is_stance=is_stance,
        phase_name=phase_name,
        stride_center_x_mm=center,
        mount=mount,
        warnings=_cycle_warnings(gait_config, center),
    )

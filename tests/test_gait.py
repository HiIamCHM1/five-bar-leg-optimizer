"""Task 07 headless gates: the analytical walking cycle.

Every gate of ``tasks/task_07_walking_cycle.md`` lives here. The module
under test imports no Qt, so the whole file runs headless.

The numerical gates use ``rtol=0`` and the stated absolute tolerance.
Expressions such as ``pi`` and ``sqrt`` are evaluated in the test rather
than replaced by rounded decimal constants.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import five_bar
from five_bar.gait import _swing_state, generate_walking_cycle
from five_bar.leg_types import GaitConfig, WalkingCycle
from five_bar.packaging import MotorMount, local_to_world
from five_bar.types import TaskPath

#: The directory that holds the package, so a subprocess can import it.
SRC_DIR = Path(five_bar.__file__).resolve().parent.parent

#: The chassis motor placement used by the mount gates.
MOUNT = MotorMount((65.0, 210.0), (185.0, 210.0))


def _config(**overrides: object) -> GaitConfig:
    """Build a gait configuration from the required reference fixture.

    Parameters
    ----------
    **overrides : object
        The fields that differ from the required reference fixture.

    Returns
    -------
    GaitConfig
        The configuration.
    """
    fields: dict[str, object] = {
        "ride_height_mm": 100.0,
        "stance_travel_mm": 80.0,
        "swing_clearance_mm": 30.0,
        "cycle_period_s": 2.0,
        "duty_factor": 0.5,
        "n_samples": 20,
        "stride_center_x_mm": 60.0,
        "swing_profile": "velocity_matched",
    }
    fields.update(overrides)
    return GaitConfig(**fields)  # type: ignore[arg-type]


#: The required reference fixture.
REQUIRED = _config()

#: The required reference fixture with the cycloid swing profile.
CYCLOID = _config(swing_profile="cycloid")

#: The required reference fixture with twice the sample count.
DENSE = _config(n_samples=40)

#: A low duty factor, which only the cycloid profile accepts.
LOW_DUTY_CYCLOID = _config(duty_factor=0.20, swing_profile="cycloid")

#: Every configuration the gates below rely on.
FIXTURES: dict[str, GaitConfig] = {
    "required": REQUIRED,
    "cycloid": CYCLOID,
    "dense": DENSE,
    "low_duty_cycloid": LOW_DUTY_CYCLOID,
}

#: The touchdown x coordinate of the required fixture.
TOUCHDOWN_X_MM = 100.0


# --------------------------------------------------------------------------
# Time grid, phases, and the closed path
# --------------------------------------------------------------------------


def test_cycle_uses_uniform_endpoint_false_grid() -> None:
    cycle = generate_walking_cycle(REQUIRED)

    assert cycle.dt_s == 0.1
    assert cycle.stance_duration_s == 1.0
    assert cycle.swing_duration_s == 1.0

    expected_t = 0.1 * np.arange(20)
    np.testing.assert_allclose(cycle.t_s, expected_t, rtol=0.0, atol=1e-15)

    for array in (cycle.t_s, cycle.is_stance, cycle.phase_name):
        assert array.shape == (20,)
    for array in (cycle.p_mm, cycle.v_mm_s, cycle.a_mm_s2, cycle.task_path.points):
        assert array.shape == (20, 2)


def test_stance_membership_uses_index_rule() -> None:
    cycle = generate_walking_cycle(REQUIRED)

    expected = np.zeros(20, dtype=bool)
    expected[0:10] = True
    assert np.array_equal(cycle.is_stance, expected)
    assert bool(cycle.is_stance[9]) is True
    assert bool(cycle.is_stance[10]) is False
    # The liftoff sample sits exactly on the stance duration.
    assert cycle.t_s[10] == 1.0
    assert cycle.stance_duration_s == 1.0


def test_exact_fraction_split_fixes_055_at_200_samples() -> None:
    config = _config(n_samples=200, duty_factor=0.55)
    cycle = generate_walking_cycle(config)

    n_stance = math.ceil(Fraction(str(config.duty_factor)) * config.n_samples)
    assert n_stance == 110
    assert int(np.count_nonzero(cycle.is_stance)) == 110
    assert bool(cycle.is_stance[109]) is True
    assert bool(cycle.is_stance[110]) is False

    # The binary-float shortcut would answer 111 and misclassify index 110.
    assert math.ceil(200 * 0.55) == 111


def test_stance_phase_names_match_thirds() -> None:
    cycle = generate_walking_cycle(REQUIRED)
    phases = [str(value) for value in cycle.phase_name]

    assert phases[0:4] == ["early_stance"] * 4
    assert phases[4:7] == ["mid_stance"] * 3
    assert phases[7:10] == ["late_stance"] * 3
    assert phases[10:20] == ["swing"] * 10

    assert cycle.t_s[0] == 0.0 and phases[0] == "early_stance"
    assert cycle.t_s[5] == 0.5 and phases[5] == "mid_stance"
    assert cycle.t_s[9] == 0.9 and phases[9] == "late_stance"


def test_task_path_is_closed_without_duplicate_endpoint() -> None:
    cycle = generate_walking_cycle(REQUIRED)

    assert cycle.task_path.closed is True
    assert cycle.task_path.points.shape == (20, 2)
    assert not bool(np.any(cycle.t_s == 2.0))

    # The unmounted path is the local target, point for point.
    np.testing.assert_allclose(cycle.task_path.points, cycle.p_mm, rtol=0.0, atol=0.0)

    # No extra row repeats the first point at the end.
    assert not np.array_equal(cycle.task_path.points[-1], cycle.task_path.points[0])


# --------------------------------------------------------------------------
# The velocity-matched profile
# --------------------------------------------------------------------------


def test_velocity_matched_stance_fixtures() -> None:
    cycle = generate_walking_cycle(REQUIRED)

    rows = (
        (0, (100.0, -100.0), (-80.0, 0.0), (0.0, 0.0), "early_stance"),
        (5, (60.0, -100.0), (-80.0, 0.0), (0.0, 0.0), "mid_stance"),
        (9, (28.0, -100.0), (-80.0, 0.0), (0.0, 0.0), "late_stance"),
    )
    for index, position, velocity, acceleration, phase in rows:
        np.testing.assert_allclose(cycle.p_mm[index], position, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(cycle.v_mm_s[index], velocity, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(
            cycle.a_mm_s2[index], acceleration, rtol=0.0, atol=1e-12
        )
        assert str(cycle.phase_name[index]) == phase


def test_velocity_matched_swing_fixtures() -> None:
    cycle = generate_walking_cycle(REQUIRED)

    # t = 1.0 s, k = 10, swing tau = 0.
    np.testing.assert_allclose(cycle.p_mm[10], (20.0, -100.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(cycle.v_mm_s[10], (-80.0, 0.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        cycle.a_mm_s2[10], (0.0, 60.0 * math.pi**2), rtol=0.0, atol=1e-12
    )

    # t = 1.5 s, k = 15, swing tau = 0.5.
    np.testing.assert_allclose(cycle.p_mm[15], (60.0, -70.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(cycle.v_mm_s[15], (220.0, 0.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        cycle.a_mm_s2[15], (0.0, -60.0 * math.pi**2), rtol=0.0, atol=1e-12
    )


def test_liftoff_uses_swing_right_hand_acceleration() -> None:
    cycle = generate_walking_cycle(REQUIRED)

    assert cycle.t_s[10] == 1.0
    # The stance acceleration is zero, the swing acceleration is not.
    np.testing.assert_allclose(cycle.a_mm_s2[9], (0.0, 0.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        cycle.a_mm_s2[10], (0.0, 60.0 * math.pi**2), rtol=0.0, atol=1e-12
    )
    assert float(cycle.a_mm_s2[10][0]) == 0.0
    assert float(cycle.v_mm_s[10][0]) == -80.0


def test_velocity_matched_touchdown_and_wrap() -> None:
    position, velocity, acceleration = _swing_state(REQUIRED, np.array([1.0]), 60.0)

    np.testing.assert_allclose(position[0], (100.0, -100.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(velocity[0], (-80.0, 0.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        acceleration[0], (0.0, 60.0 * math.pi**2), rtol=0.0, atol=1e-12
    )

    # The touchdown state and the first stance row agree on position and
    # velocity, which is what makes the profile C1 across the wrap.
    cycle = generate_walking_cycle(REQUIRED)
    np.testing.assert_allclose(position[0], cycle.p_mm[0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(velocity[0], cycle.v_mm_s[0], rtol=0.0, atol=1e-12)
    # The vertical acceleration steps instead.
    assert float(acceleration[0][1]) != 0.0


def test_velocity_matched_continuous_forward_maximum() -> None:
    tau_star = (1.0 + math.sqrt(1.0 - 4.0 / math.sqrt(60.0))) / 2.0
    assert tau_star == pytest.approx(0.8477075712814137, rel=0.0, abs=1e-15)

    position, _, _ = _swing_state(REQUIRED, np.array([tau_star]), 60.0)
    assert float(position[0][0]) == pytest.approx(107.74436026086286, rel=0.0, abs=1e-12)

    # The y coordinate follows the common vertical lift and is not clamped.
    assert -100.0 < float(position[0][1]) < -70.0


def test_velocity_matched_sampled_forward_maximum() -> None:
    dense = generate_walking_cycle(DENSE)
    dense_swing = ~dense.is_stance
    dense_x = dense.p_mm[dense_swing, 0]
    dense_index = int(np.argmax(dense_x))
    dense_tau = (
        dense.t_s[dense_swing] - dense.stance_duration_s
    ) / dense.swing_duration_s

    assert float(dense_tau[dense_index]) == pytest.approx(0.85, rel=0.0, abs=1e-12)
    assert float(dense.t_s[dense_swing][dense_index]) == pytest.approx(
        1.85, rel=0.0, abs=1e-12
    )
    assert float(dense_x[dense_index]) == pytest.approx(
        107.74210000000008, rel=0.0, abs=1e-12
    )

    # The required 20-sample cycle keeps its own grid: its stored maximum
    # sits at tau = 0.8, not at the continuous extremum.
    cycle = generate_walking_cycle(REQUIRED)
    swing = ~cycle.is_stance
    stored_x = cycle.p_mm[swing, 0]
    index = int(np.argmax(stored_x))
    tau = (cycle.t_s[swing] - cycle.stance_duration_s) / cycle.swing_duration_s

    assert float(tau[index]) == pytest.approx(0.8, rel=0.0, abs=1e-12)
    assert float(cycle.t_s[swing][index]) == pytest.approx(1.8, rel=0.0, abs=1e-12)
    assert float(stored_x[index]) == pytest.approx(
        106.73280000000007, rel=0.0, abs=1e-12
    )


def test_velocity_matched_warns_about_horizontal_flare() -> None:
    cycle = generate_walking_cycle(REQUIRED)
    assert cycle.warnings
    assert any("flare" in warning.lower() for warning in cycle.warnings)

    dense = generate_walking_cycle(DENSE)
    sampled_max = float(np.max(dense.p_mm[~dense.is_stance, 0]))
    tau_star = (1.0 + math.sqrt(1.0 - 4.0 / math.sqrt(60.0))) / 2.0
    continuous_max = float(_swing_state(REQUIRED, np.array([tau_star]), 60.0)[0][0][0])

    assert sampled_max > TOUCHDOWN_X_MM
    assert continuous_max > TOUCHDOWN_X_MM

    # The matched profile is C1, so the warning must not claim a continuous
    # vertical acceleration.
    for warning in cycle.warnings:
        lowered = warning.lower()
        assert "c2" not in lowered
        assert "vertical acceleration is continuous" not in lowered
        assert re.search(r"continuous[^.]*vertical acceleration", lowered) is None
        assert re.search(r"vertical acceleration[^.]*continuous", lowered) is None


# --------------------------------------------------------------------------
# The cycloid profile
# --------------------------------------------------------------------------


def test_cycloid_boundary_and_midpoint_fixtures() -> None:
    rows = (
        (0.0, (20.0, -100.0), (0.0, 0.0), (0.0, 60.0 * math.pi**2)),
        (0.5, (60.0, -70.0), (160.0, 0.0), (0.0, -60.0 * math.pi**2)),
        (1.0, (100.0, -100.0), (0.0, 0.0), (0.0, 60.0 * math.pi**2)),
    )
    for tau, position, velocity, acceleration in rows:
        p, v, a = _swing_state(CYCLOID, np.array([tau]), 60.0)
        np.testing.assert_allclose(p[0], position, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(v[0], velocity, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(a[0], acceleration, rtol=0.0, atol=1e-12)

    # The generator stores the tau = 0 row and never the tau = 1 row.
    cycle = generate_walking_cycle(CYCLOID)
    np.testing.assert_allclose(cycle.p_mm[10], (20.0, -100.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(cycle.v_mm_s[10], (0.0, 0.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        cycle.a_mm_s2[10], (0.0, 60.0 * math.pi**2), rtol=0.0, atol=1e-12
    )


def test_cycloid_has_boundary_velocity_step() -> None:
    for tau in (0.0, 1.0):
        _, velocity, _ = _swing_state(CYCLOID, np.array([tau]), 60.0)
        assert float(velocity[0][0]) == pytest.approx(0.0, rel=0.0, abs=1e-12)

    cycle = generate_walking_cycle(CYCLOID)
    assert float(cycle.v_mm_s[0][0]) == pytest.approx(-80.0, rel=0.0, abs=1e-12)

    assert cycle.warnings
    assert any("velocity step" in warning.lower() for warning in cycle.warnings)
    # The cycloid profile must not be advertised as C1 at the boundaries.
    for warning in cycle.warnings:
        assert "c1" not in warning.lower()


def test_cycloid_horizontal_position_stays_in_stance_interval() -> None:
    cycle = generate_walking_cycle(CYCLOID)

    swing_x = cycle.p_mm[~cycle.is_stance, 0]
    assert bool(np.all(swing_x >= 20.0 - 1e-12))
    assert bool(np.all(swing_x <= 100.0 + 1e-12))

    # The vertical lift is untouched by the horizontal check.
    assert float(cycle.p_mm[15][1]) == -70.0


# --------------------------------------------------------------------------
# Mounts and frames
# --------------------------------------------------------------------------


def test_horizontal_mount_transforms_only_task_path() -> None:
    cycle = generate_walking_cycle(REQUIRED, MOUNT)

    np.testing.assert_allclose(cycle.p_mm[0], (100.0, -100.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        cycle.task_path.points[0], (165.0, 110.0), rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(cycle.v_mm_s[0], (-80.0, 0.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(cycle.a_mm_s2[0], (0.0, 0.0), rtol=0.0, atol=1e-12)
    assert cycle.mount is MOUNT


def test_every_mounted_point_uses_local_to_world() -> None:
    cycle = generate_walking_cycle(REQUIRED, MOUNT)

    expected = local_to_world(cycle.p_mm, MOUNT)
    np.testing.assert_allclose(cycle.task_path.points, expected, rtol=0.0, atol=1e-12)


def test_mount_resolves_default_stride_center() -> None:
    config = _config(stride_center_x_mm=None)
    cycle = generate_walking_cycle(config, MOUNT)

    assert cycle.stride_center_x_mm == 60.0
    np.testing.assert_allclose(cycle.p_mm[0], (100.0, -100.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        cycle.task_path.points[0], (165.0, 110.0), rtol=0.0, atol=1e-12
    )


def test_missing_center_without_mount_is_invalid() -> None:
    config = _config(stride_center_x_mm=None)
    with pytest.raises(ValueError):
        generate_walking_cycle(config)


# --------------------------------------------------------------------------
# The configuration boundary
# --------------------------------------------------------------------------


def test_positive_finite_scalars_are_enforced() -> None:
    for name in (
        "ride_height_mm",
        "stance_travel_mm",
        "swing_clearance_mm",
        "cycle_period_s",
    ):
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                _config(**{name: value})


def test_duty_factor_obeys_profile_specific_bounds() -> None:
    for profile in ("velocity_matched", "cycloid"):
        for value in (0.05, 0.95, 0.0, 1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                _config(duty_factor=value, swing_profile=profile)

    for value in (0.25, 0.90):
        _config(duty_factor=value, swing_profile="velocity_matched")
    for value in (0.249, 0.901):
        with pytest.raises(ValueError):
            _config(duty_factor=value, swing_profile="velocity_matched")

    with pytest.raises(ValueError) as info:
        _config(duty_factor=0.249, swing_profile="velocity_matched")
    message = str(info.value)
    assert "cycloid" in message
    assert "[0.05, 0.25)" in message

    for value in (0.10, 0.94):
        _config(duty_factor=value, swing_profile="cycloid")


def test_velocity_matched_fixtures_respect_duty_bounds() -> None:
    for name, config in FIXTURES.items():
        if config.swing_profile == "velocity_matched":
            assert 0.25 <= config.duty_factor <= 0.90, name
        else:
            assert config.swing_profile == "cycloid", name

    # A fixture below the matched range always says cycloid explicitly.
    for name, config in FIXTURES.items():
        if config.duty_factor < 0.25:
            assert config.swing_profile == "cycloid", name


def test_sample_count_is_integer_and_at_least_twenty() -> None:
    with pytest.raises(ValueError):
        _config(n_samples=19)

    for value in (True, 20.0, "20"):
        with pytest.raises(TypeError):
            _config(n_samples=value)

    _config(n_samples=20)
    _config(n_samples=np.int64(20))


def test_stride_center_is_finite_when_supplied() -> None:
    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            _config(stride_center_x_mm=value)

    _config(stride_center_x_mm=0.0)
    _config(stride_center_x_mm=-40.0)


def test_swing_profile_has_closed_vocabulary() -> None:
    with pytest.raises(ValueError):
        _config(swing_profile="trapezoid")


# --------------------------------------------------------------------------
# Ownership and headless operation
# --------------------------------------------------------------------------


def test_cycle_arrays_are_read_only() -> None:
    cycle = generate_walking_cycle(REQUIRED)

    for array in (
        cycle.t_s,
        cycle.p_mm,
        cycle.v_mm_s,
        cycle.a_mm_s2,
        cycle.is_stance,
        cycle.phase_name,
        cycle.task_path.points,
    ):
        assert array.flags.writeable is False

    with pytest.raises(ValueError):
        cycle.p_mm[0, 0] = 1.0
    with pytest.raises(ValueError):
        cycle.task_path.points[0, 0] = 1.0


def test_walking_cycle_copies_external_arrays() -> None:
    count = 20
    dt = 2.0 / count
    config = _config()

    t_s = np.arange(count, dtype=np.float64) * dt
    p_mm = np.zeros((count, 2), dtype=np.float64)
    v_mm_s = np.zeros((count, 2), dtype=np.float64)
    a_mm_s2 = np.zeros((count, 2), dtype=np.float64)
    is_stance = np.zeros(count, dtype=bool)
    phase_name = np.full(count, "swing", dtype="<U12")
    path_points = np.zeros((count, 2), dtype=np.float64)

    cycle = WalkingCycle(
        config=config,
        task_path=TaskPath(points=path_points, name="source", closed=True),
        t_s=t_s,
        p_mm=p_mm,
        v_mm_s=v_mm_s,
        a_mm_s2=a_mm_s2,
        is_stance=is_stance,
        phase_name=phase_name,
        stride_center_x_mm=60.0,
    )

    # Mutate every source afterwards.
    t_s[:] = 99.0
    p_mm[:] = 99.0
    v_mm_s[:] = 99.0
    a_mm_s2[:] = 99.0
    is_stance[:] = True
    phase_name[:] = "early_stance"
    path_points[:] = 99.0

    np.testing.assert_allclose(
        cycle.t_s, np.arange(count, dtype=np.float64) * dt, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(cycle.p_mm, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cycle.v_mm_s, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cycle.a_mm_s2, 0.0, rtol=0.0, atol=0.0)
    assert not bool(np.any(cycle.is_stance))
    assert all(str(value) == "swing" for value in cycle.phase_name)
    np.testing.assert_allclose(cycle.task_path.points, 0.0, rtol=0.0, atol=0.0)


def test_gait_import_is_headless() -> None:
    environment = dict(os.environ)
    parts = [str(SRC_DIR)]
    existing = environment.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    environment["PYTHONPATH"] = os.pathsep.join(parts)
    for name in (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "QT_QPA_PLATFORM",
        "QT_API",
        "XDG_SESSION_TYPE",
    ):
        environment.pop(name, None)

    script = (
        "import sys\n"
        "BLOCKED = ('PySide6', 'PyQt5', 'PyQt6', 'qtpy')\n"
        "class _Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ImportError('a Qt import is blocked in this test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import five_bar.gait\n"
        "bad = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name.split('.')[0] in BLOCKED or name.startswith('Qt')\n"
        ")\n"
        "print(bad)\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(SRC_DIR.parent),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.strip() == "[]"

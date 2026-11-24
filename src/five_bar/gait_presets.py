"""Reproducible, headless gait presets and analytical foot trajectories.

The hip frame has its origin at the nominal hip, +x forward and +y up.
Flat ground is at ``y = -H``. For a stair, H is measured above the lower
(takeoff) tread and the nosing is at world ``(0, R)``.

No function in this module imports Qt, estimates ground-reaction forces, or
rescales timing as a side effect of changing H. A preset is resolved once
into a :class:`GeneratedPresetTrajectory`; optimizers, comparisons, plots,
and exporters all consume that same fixed result.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping

import numpy as np

from .leg_types import GaitConfig, WalkingCycle
from .packaging import MotorMount, local_to_world
from .types import TaskPath

ScaleMode = Literal["relative", "absolute", "use_original_dimensions"]
Classification = Literal["source_adapted", "proposed_benchmark"]

__all__ = [
    "Classification",
    "GaitPresetSpec",
    "GeneratedPresetTrajectory",
    "ScaleMode",
    "export_preset_metadata_json",
    "export_preset_optimizer_csv",
    "export_preset_timed_csv",
    "generate_preset_trajectory",
    "get_gait_preset",
    "list_gait_presets",
    "stair_outline_points",
]

_SCALE_MODES = frozenset(("relative", "absolute", "use_original_dimensions"))

_CYCLIC_PHASES = MappingProxyType(
    {
        "early_stance": "Stance fraction sigma < 1/3.",
        "mid_stance": "Stance fraction 1/3 <= sigma < 2/3.",
        "late_stance": "Stance fraction sigma >= 2/3.",
        "swing_lift": "First half of swing, tau < 0.5.",
        "swing_descent": "Second half of swing, tau >= 0.5.",
    }
)
_STAIR_PHASES = MappingProxyType(
    {
        "stair_lift": "First Bezier phase, u < 0.5.",
        "stair_clear_and_land": (
            "Second Bezier phase, including the exact u = 0.5 boundary."
        ),
    }
)
_STAIR_WARNINGS = (
    "Fixed hip at world (0, H) during swing (simplification).",
    "Guarantees foot/toe POINT clearance over the nosing only; does NOT verify "
    "foot pad, shin, thigh, or knee collision against the stair.",
)
_CHEETAH_LOCATION = (
    "common/src/Controllers/FootSwingTrajectory.cpp & "
    "common/include/Math/Interpolation.h"
)


def _metadata(value: Mapping[str, object] | None = None) -> Mapping[str, object]:
    """Return a shallow read-only metadata mapping."""
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True, slots=True)
class GaitPresetSpec:
    """Authored provenance, geometry ratios, and timing for one preset."""

    preset_id: str
    title: str
    classification: Classification
    source_title: str
    source_url: str | None
    source_location: str
    original_robot: str | None
    original_hip_height_mm: float | None
    closed: bool
    default_scale_mode: ScaleMode
    reference_H_mm: float = 300.0
    nominal_H_mm: float | None = None
    normalized: Mapping[str, float] = field(default_factory=_metadata)
    absolute: Mapping[str, float] = field(default_factory=_metadata)
    timing: Mapping[str, object] = field(default_factory=_metadata)
    contact_schedule_metadata: Mapping[str, object] | None = None
    warnings: tuple[str, ...] = ()
    phase_definitions: Mapping[str, str] = field(default_factory=_metadata)

    def __post_init__(self) -> None:
        if not self.preset_id.strip():
            raise ValueError("preset_id cannot be empty")
        if self.default_scale_mode not in _SCALE_MODES:
            raise ValueError(f"unknown scale mode: {self.default_scale_mode}")
        if not math.isfinite(self.reference_H_mm) or self.reference_H_mm <= 0.0:
            raise ValueError("reference_H_mm must be finite and positive")
        if self.nominal_H_mm is not None:
            if not math.isfinite(self.nominal_H_mm) or self.nominal_H_mm <= 0.0:
                raise ValueError("nominal_H_mm must be finite and positive")
        object.__setattr__(self, "normalized", _metadata(self.normalized))
        object.__setattr__(self, "absolute", _metadata(self.absolute))
        object.__setattr__(self, "timing", _metadata(self.timing))
        object.__setattr__(self, "phase_definitions", _metadata(self.phase_definitions))
        object.__setattr__(self, "warnings", tuple(str(item) for item in self.warnings))
        if self.contact_schedule_metadata is not None:
            object.__setattr__(
                self,
                "contact_schedule_metadata",
                _metadata(self.contact_schedule_metadata),
            )

    @property
    def default_H_mm(self) -> float:
        """The hip height loaded when either preset selector changes."""
        return self.reference_H_mm if self.nominal_H_mm is None else self.nominal_H_mm

    @property
    def id(self) -> str:
        """Short alias used by selectors and serialization clients."""
        return self.preset_id

    @property
    def warning(self) -> str:
        """The complete honesty note as one display-ready string."""
        return " ".join(self.warnings)


_PRESETS: tuple[GaitPresetSpec, ...] = (
    GaitPresetSpec(
        preset_id="flat_walk_cheetah_bezier",
        title="Flat Walk — Cheetah Cubic Bezier",
        classification="source_adapted",
        source_title=(
            "MIT Cheetah-Software FootSwingTrajectory::computeSwingTrajectoryBezier"
        ),
        source_url="https://github.com/mit-biomimetics/Cheetah-Software",
        source_location=_CHEETAH_LOCATION,
        original_robot="MIT Mini Cheetah",
        original_hip_height_mm=300.0,
        closed=True,
        default_scale_mode="relative",
        normalized={"S_over_H": 0.40, "lift_over_H": 0.20},
        timing={"period_s": 0.80, "duty_factor": 0.75},
        contact_schedule_metadata={
            "gait_name": "lateral_sequence_walk",
            "leg_order": ("FL", "FR", "RL", "RR"),
            "phase_offsets": (0.0, 0.5, 0.75, 0.25),
            "has_flight_phase": False,
        },
        warnings=(
            "Explicit horizontal velocity step delta_vx = +/- S/T_st at liftoff "
            "and touchdown (preserved from cubicBezier, not silently smoothed).",
        ),
        phase_definitions=_CYCLIC_PHASES,
    ),
    GaitPresetSpec(
        preset_id="fast_diagonal_trot_cheetah",
        title="Fast Diagonal Trot — Cheetah",
        classification="source_adapted",
        source_title=(
            "MIT Cheetah 3 Convex MPC Trotting (Di Carlo et al., IROS 2018) "
            "+ Cheetah-Software Bezier Swing"
        ),
        source_url=(
            "https://www.researchgate.net/publication/330591547_"
            "Dynamic_Locomotion_in_the_MIT_Cheetah_3_Through_Convex_"
            "Model-Predictive_Control"
        ),
        source_location="Section V.B (Trotting) & FootSwingTrajectory.cpp",
        original_robot="MIT Mini Cheetah / Cheetah 3",
        original_hip_height_mm=300.0,
        closed=True,
        default_scale_mode="relative",
        normalized={"S_over_H": 0.60, "lift_over_H": 0.25},
        timing={"period_s": 0.40, "duty_factor": 0.50},
        contact_schedule_metadata={
            "gait_name": "diagonal_trot",
            "leg_order": ("FL", "FR", "RL", "RR"),
            "phase_offsets": (0.0, 0.5, 0.5, 0.0),
            "has_flight_phase": False,
        },
        warnings=(
            "Single-leg trajectory and quasi-static load assumptions do NOT "
            "validate dynamic trotting or running.",
            "Explicit horizontal velocity step delta_vx = +/- S/T_st at "
            "liftoff/touchdown.",
        ),
        phase_definitions=_CYCLIC_PHASES,
    ),
    GaitPresetSpec(
        preset_id="speed_stress_test",
        title="Controlled Speed Stress Test",
        classification="proposed_benchmark",
        source_title=(
            "Controlled Speed Stress Benchmark (flat_walk_cheetah_bezier "
            "geometry at 2x cadence)"
        ),
        source_url=None,
        source_location="Proposed controlled benchmark; no external source.",
        original_robot=None,
        original_hip_height_mm=300.0,
        closed=True,
        default_scale_mode="relative",
        normalized={"S_over_H": 0.40, "lift_over_H": 0.20},
        timing={"period_s": 0.40, "duty_factor": 0.75},
        warnings=(
            "Controlled speed_stress_test (NOT a reproduced trot); isolates "
            "actuator torque-speed droop at 2x cadence.",
        ),
        phase_definitions=_CYCLIC_PHASES,
    ),
    GaitPresetSpec(
        preset_id="stair_ascent_ibc_step",
        title="Stair Ascent — IBC Step",
        classification="source_adapted",
        source_title=(
            "2021 International Building Code (IBC) Section 1011.5.2 + "
            "Proposed C1 Two-Phase Bezier Swing"
        ),
        source_url=(
            "https://codes.iccsafe.org/s/IBC2021V2.0/chapter-10-means-of-egress/"
            "IBC2021V2.0-Ch10-Sec1011.5.2"
        ),
        source_location=(
            "IBC 2021 Ch. 10 §1011.5.2 (max riser 7 in = 178 mm, "
            "min tread 11 in = 279 mm)"
        ),
        original_robot=None,
        original_hip_height_mm=300.0,
        closed=False,
        default_scale_mode="absolute",
        reference_H_mm=300.0,
        nominal_H_mm=350.0,
        normalized={
            "riser_over_H": 0.50,
            "tread_over_H": 0.80,
            "takeoff_over_H": 0.35,
            "land_over_H": 0.35,
            "cx_over_H": 0.08,
            "cy_over_H": 0.12,
        },
        absolute={
            "riser_mm": 178.0,
            "tread_mm": 279.0,
            "takeoff_x_back_mm": 100.0,
            "land_x_fwd_mm": 100.0,
            "edge_clear_x_mm": 20.0,
            "edge_clear_y_mm": 30.0,
        },
        timing={"swing_duration_s": 0.60, "duty_factor": None},
        warnings=_STAIR_WARNINGS,
        phase_definitions=_STAIR_PHASES,
    ),
    GaitPresetSpec(
        preset_id="stair_ascent_normalized",
        title="Stair Ascent — Normalized Benchmark",
        classification="proposed_benchmark",
        source_title="Proposed normalized two-phase Bezier stair benchmark.",
        source_url=None,
        source_location="Proposed benchmark; no external terrain standard.",
        original_robot=None,
        original_hip_height_mm=300.0,
        closed=False,
        default_scale_mode="relative",
        reference_H_mm=300.0,
        nominal_H_mm=120.0,
        normalized={
            "riser_over_H": 0.50,
            "tread_over_H": 0.80,
            "takeoff_over_H": 0.35,
            "land_over_H": 0.35,
            "cx_over_H": 0.08,
            "cy_over_H": 0.12,
        },
        timing={"swing_duration_s": 0.60, "duty_factor": None},
        warnings=_STAIR_WARNINGS,
        phase_definitions=_STAIR_PHASES,
    ),
)
_PRESET_BY_ID = {spec.preset_id: spec for spec in _PRESETS}


def list_gait_presets() -> tuple[GaitPresetSpec, ...]:
    """List the five built-ins in their stable display order."""
    return _PRESETS


def get_gait_preset(preset_id: str) -> GaitPresetSpec:
    """Return one built-in by its stable identifier."""
    try:
        return _PRESET_BY_ID[str(preset_id)]
    except KeyError as exc:
        choices = ", ".join(_PRESET_BY_ID)
        raise KeyError(f"unknown gait preset {preset_id!r}; choose from {choices}") from exc


def _bezier(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cubic Bezier interpolation basis and its first two u derivatives."""
    value = 3.0 * u**2 - 2.0 * u**3
    first = 6.0 * u * (1.0 - u)
    second = 6.0 - 12.0 * u
    return value, first, second


def _positive(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return result


def _finite(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _original_stair_dimensions(spec: GaitPresetSpec) -> dict[str, float]:
    """Original stair dimensions, either explicit IBC or normalized reference."""
    if spec.absolute:
        return {
            "riser_mm": float(spec.absolute["riser_mm"]),
            "tread_mm": float(spec.absolute["tread_mm"]),
            "takeoff_x_back_mm": float(spec.absolute["takeoff_x_back_mm"]),
            "land_x_fwd_mm": float(spec.absolute["land_x_fwd_mm"]),
            "edge_clear_x_mm": float(spec.absolute["edge_clear_x_mm"]),
            "edge_clear_y_mm": float(spec.absolute["edge_clear_y_mm"]),
        }
    height = spec.reference_H_mm
    ratios = spec.normalized
    return {
        "riser_mm": ratios["riser_over_H"] * height,
        "tread_mm": ratios["tread_over_H"] * height,
        "takeoff_x_back_mm": ratios["takeoff_over_H"] * height,
        "land_x_fwd_mm": ratios["land_over_H"] * height,
        "edge_clear_x_mm": ratios["cx_over_H"] * height,
        "edge_clear_y_mm": ratios["cy_over_H"] * height,
    }


def _resolve_cyclic_dimensions(
    spec: GaitPresetSpec,
    H_mm: float | None,
    mode: ScaleMode,
    overrides: Mapping[str, object],
) -> tuple[float, dict[str, float]]:
    reference = spec.reference_H_mm
    original = {
        "S_mm": spec.normalized["S_over_H"] * reference,
        "lift_mm": spec.normalized["lift_over_H"] * reference,
    }
    height = reference if mode == "use_original_dimensions" or H_mm is None else _positive(H_mm, "H_mm")
    if mode == "relative":
        dimensions = {
            "S_mm": spec.normalized["S_over_H"] * height,
            "lift_mm": spec.normalized["lift_over_H"] * height,
        }
    else:
        dimensions = original
    # Explicit dimensions are always explicit; no hidden H-dependent fallback.
    if "stride_mm" in overrides and "S_mm" not in overrides:
        overrides = dict(overrides)
        overrides["S_mm"] = overrides["stride_mm"]
    if "h_mm" in overrides and "lift_mm" not in overrides:
        overrides = dict(overrides)
        overrides["lift_mm"] = overrides["h_mm"]
    for key in ("S_mm", "lift_mm"):
        if key in overrides:
            dimensions[key] = _positive(overrides[key], key)
    return height, dimensions


def _resolve_stair_dimensions(
    spec: GaitPresetSpec,
    H_mm: float | None,
    mode: ScaleMode,
    overrides: Mapping[str, object],
) -> tuple[float, dict[str, float]]:
    reference = spec.reference_H_mm
    height = reference if mode == "use_original_dimensions" or H_mm is None else _positive(H_mm, "H_mm")
    if mode == "relative":
        ratios = spec.normalized
        dimensions = {
            "riser_mm": ratios["riser_over_H"] * height,
            "tread_mm": ratios["tread_over_H"] * height,
            "takeoff_x_back_mm": ratios["takeoff_over_H"] * height,
            "land_x_fwd_mm": ratios["land_over_H"] * height,
            "edge_clear_x_mm": ratios["cx_over_H"] * height,
            "edge_clear_y_mm": ratios["cy_over_H"] * height,
        }
    else:
        # In particular, changing H in absolute mode never changes R or tread.
        dimensions = _original_stair_dimensions(spec)
    for key in tuple(dimensions):
        if key in overrides:
            dimensions[key] = _positive(overrides[key], key)
    return height, dimensions


@dataclass(frozen=True, slots=True, eq=False)
class GeneratedPresetTrajectory:
    """One immutable analytical trajectory and its fully resolved provenance."""

    spec: GaitPresetSpec
    H_mm: float
    scale_mode: ScaleMode
    dimensions_mm: Mapping[str, float]
    t_s: np.ndarray
    p_mm: np.ndarray
    v_mm_s: np.ndarray
    a_mm_s2: np.ndarray
    is_stance: np.ndarray
    phase_name: np.ndarray
    period_s: float
    duty_factor: float | None
    x_center_mm: float = 0.0
    dy_at_nosing_mm: float | None = None
    min_euclidean_point_clearance_mm: float | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        count = int(self.t_s.size)
        for name in ("t_s",):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if array.shape != (count,) or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be a finite ({count},) array")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        for name in ("p_mm", "v_mm_s", "a_mm_s2"):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if array.shape != (count, 2) or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be a finite ({count}, 2) array")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        stance = np.array(self.is_stance, dtype=bool, copy=True)
        stance.setflags(write=False)
        object.__setattr__(self, "is_stance", stance)
        phases = np.array(self.phase_name, dtype="<U32", copy=True)
        phases.setflags(write=False)
        object.__setattr__(self, "phase_name", phases)
        object.__setattr__(self, "dimensions_mm", _metadata(self.dimensions_mm))
        object.__setattr__(self, "warnings", tuple(self.warnings or self.spec.warnings))

    @property
    def preset_id(self) -> str:
        return self.spec.preset_id

    @property
    def closed(self) -> bool:
        return self.spec.closed

    @property
    def n_samples(self) -> int:
        return int(self.t_s.size)

    @property
    def reference_H_mm(self) -> float:
        return self.spec.reference_H_mm

    @property
    def classification(self) -> str:
        return self.spec.classification

    @property
    def source_url(self) -> str | None:
        return self.spec.source_url

    @property
    def time_s(self) -> np.ndarray:
        return self.t_s

    @property
    def points_mm(self) -> np.ndarray:
        return self.p_mm

    @property
    def x_mm(self) -> np.ndarray:
        return self.p_mm[:, 0]

    @property
    def y_mm(self) -> np.ndarray:
        return self.p_mm[:, 1]

    @property
    def phases(self) -> np.ndarray:
        return self.phase_name

    @property
    def timing(self) -> dict[str, float | None]:
        if self.closed:
            assert self.duty_factor is not None
            return {
                "period_s": self.period_s,
                "duty_factor": self.duty_factor,
                "stance_duration_s": self.duty_factor * self.period_s,
                "swing_duration_s": (1.0 - self.duty_factor) * self.period_s,
            }
        return {"swing_duration_s": self.period_s, "duty_factor": None}

    @property
    def stair_point_clearance_mm(self) -> dict[str, float] | None:
        if self.closed:
            return None
        assert self.dy_at_nosing_mm is not None
        assert self.min_euclidean_point_clearance_mm is not None
        return {
            "dy_at_nosing_mm": self.dy_at_nosing_mm,
            "min_euclidean_point_clearance_mm": self.min_euclidean_point_clearance_mm,
        }

    def to_task_path(self) -> TaskPath:
        """Return the exact sampled path, without adding a closing endpoint."""
        return TaskPath(
            points=self.p_mm,
            name=self.preset_id,
            closed=self.closed,
        )

    def to_walking_cycle(self, mount: MotorMount | None = None) -> WalkingCycle:
        """Adapt the fixed samples to the actuator and clearance contracts.

        Open stairs remain open, carry exact endpoint-inclusive timestamps,
        and mark every sample as swing. No stance load is invented for them.
        """
        if self.closed:
            assert self.duty_factor is not None
            duty = self.duty_factor
            travel = self.dimensions_mm["S_mm"]
            lift = self.dimensions_mm["lift_mm"]
        else:
            # GaitConfig requires a duty factor even though an open stair swing
            # has no stance. WalkingCycle's open-path duration properties do
            # not use this placeholder.
            duty = 0.5
            travel = (
                self.dimensions_mm["takeoff_x_back_mm"]
                + self.dimensions_mm["land_x_fwd_mm"]
            )
            lift = (
                self.dimensions_mm["riser_mm"]
                + self.dimensions_mm["edge_clear_y_mm"]
            )
        config = GaitConfig(
            ride_height_mm=self.H_mm,
            stance_travel_mm=max(float(travel), 1e-9),
            swing_clearance_mm=max(float(lift), 1e-9),
            cycle_period_s=self.period_s,
            duty_factor=duty,
            stride_center_x_mm=self.x_center_mm,
            n_samples=self.n_samples,
            swing_profile="cycloid",
        )
        points = self.p_mm if mount is None else local_to_world(self.p_mm, mount)
        return WalkingCycle(
            config=config,
            task_path=TaskPath(points=points, name=self.preset_id, closed=self.closed),
            t_s=self.t_s,
            p_mm=self.p_mm,
            v_mm_s=self.v_mm_s,
            a_mm_s2=self.a_mm_s2,
            is_stance=self.is_stance,
            phase_name=self.phase_name,
            stride_center_x_mm=self.x_center_mm,
            mount=mount,
            warnings=self.warnings,
        )

    def metadata(self) -> dict[str, object]:
        """Build the strict-JSON-compatible provenance record."""
        return {
            "preset_id": self.preset_id,
            "title": self.spec.title,
            "classification": self.spec.classification,
            "source_title": self.spec.source_title,
            "source_url": self.spec.source_url,
            "source_location": self.spec.source_location,
            "original_robot": self.spec.original_robot,
            "original_hip_height_mm": self.spec.original_hip_height_mm,
            "scale_mode": self.scale_mode,
            "reference_H_mm": self.reference_H_mm,
            "H_mm": self.H_mm,
            "units": {
                "position": "mm",
                "velocity": "mm/s",
                "acceleration": "mm/s^2",
                "time": "s",
            },
            "closed": self.closed,
            "n_samples": self.n_samples,
            "x_center_mm": self.x_center_mm,
            "dimensions_mm": dict(self.dimensions_mm),
            "timing": self.timing,
            "contact_schedule_metadata": (
                None
                if self.spec.contact_schedule_metadata is None
                else dict(self.spec.contact_schedule_metadata)
            ),
            "phase_definitions": dict(self.spec.phase_definitions),
            "stair_point_clearance_mm": self.stair_point_clearance_mm,
            "assumptions_and_discontinuities": list(self.warnings),
        }


def _generate_cyclic(
    spec: GaitPresetSpec,
    height: float,
    dimensions: Mapping[str, float],
    period_s: float,
    duty_factor: float,
    n_samples: int,
    x_center_mm: float,
) -> GeneratedPresetTrajectory:
    count = n_samples
    travel = dimensions["S_mm"]
    lift = dimensions["lift_mm"]
    beta = float(duty_factor)
    stance_s = beta * period_s
    swing_s = (1.0 - beta) * period_s
    t_s = np.arange(count, dtype=np.float64) * (period_s / count)
    indices = np.arange(count)
    beta_fraction = Fraction(str(beta))
    n_stance = math.ceil(beta_fraction * count)
    stance = indices < n_stance

    p_mm = np.zeros((count, 2), dtype=np.float64)
    v_mm_s = np.zeros((count, 2), dtype=np.float64)
    a_mm_s2 = np.zeros((count, 2), dtype=np.float64)
    phases = np.full(count, "swing_descent", dtype="<U32")

    sigma = t_s[stance] / stance_s
    p_mm[stance, 0] = x_center_mm + travel / 2.0 - travel * sigma
    p_mm[stance, 1] = -height
    v_mm_s[stance, 0] = -travel / stance_s
    for index in range(n_stance):
        fraction = Fraction(index, count) / beta_fraction
        if fraction < Fraction(1, 3):
            phases[index] = "early_stance"
        elif fraction < Fraction(2, 3):
            phases[index] = "mid_stance"
        else:
            phases[index] = "late_stance"

    tau = (t_s[~stance] - stance_s) / swing_s
    shape, shape_d, shape_dd = _bezier(tau)
    p_mm[~stance, 0] = x_center_mm - travel / 2.0 + travel * shape
    v_mm_s[~stance, 0] = travel / swing_s * shape_d
    a_mm_s2[~stance, 0] = travel / swing_s**2 * shape_dd

    swing_indices = np.flatnonzero(~stance)
    lift_mask = tau < 0.5
    lift_indices = swing_indices[lift_mask]
    if lift_indices.size:
        s = 2.0 * tau[lift_mask]
        shape, shape_d, shape_dd = _bezier(s)
        p_mm[lift_indices, 1] = -height + lift * shape
        v_mm_s[lift_indices, 1] = 2.0 * lift / swing_s * shape_d
        a_mm_s2[lift_indices, 1] = 4.0 * lift / swing_s**2 * shape_dd
        phases[lift_indices] = "swing_lift"
    descent_indices = swing_indices[~lift_mask]
    if descent_indices.size:
        s = 2.0 * tau[~lift_mask] - 1.0
        shape, shape_d, shape_dd = _bezier(s)
        p_mm[descent_indices, 1] = -height + lift * (1.0 - shape)
        v_mm_s[descent_indices, 1] = -2.0 * lift / swing_s * shape_d
        a_mm_s2[descent_indices, 1] = -4.0 * lift / swing_s**2 * shape_dd

    return GeneratedPresetTrajectory(
        spec=spec,
        H_mm=height,
        scale_mode="relative",  # replaced by the public resolver below
        dimensions_mm=dimensions,
        t_s=t_s,
        p_mm=p_mm,
        v_mm_s=v_mm_s,
        a_mm_s2=a_mm_s2,
        is_stance=stance,
        phase_name=phases,
        period_s=period_s,
        duty_factor=beta,
        x_center_mm=x_center_mm,
    )


def _generate_stair(
    spec: GaitPresetSpec,
    height: float,
    dimensions: Mapping[str, float],
    swing_s: float,
    n_samples: int,
    x_center_mm: float,
) -> GeneratedPresetTrajectory:
    riser = dimensions["riser_mm"]
    takeoff = dimensions["takeoff_x_back_mm"]
    landing = dimensions["land_x_fwd_mm"]
    clear_x = dimensions["edge_clear_x_mm"]
    clear_y = dimensions["edge_clear_y_mm"]
    t_s = np.linspace(0.0, swing_s, n_samples, dtype=np.float64)
    u = t_s / swing_s
    half_t = 0.5 * swing_s

    p_mm = np.zeros((n_samples, 2), dtype=np.float64)
    v_mm_s = np.zeros((n_samples, 2), dtype=np.float64)
    a_mm_s2 = np.zeros((n_samples, 2), dtype=np.float64)
    phases = np.full(n_samples, "stair_clear_and_land", dtype="<U32")

    first = u <= 0.5
    s = 2.0 * u[first]
    shape, shape_d, shape_dd = _bezier(s)
    p_mm[first, 0] = x_center_mm - takeoff + (takeoff - clear_x) * shape
    p_mm[first, 1] = -height + (riser + clear_y) * shape
    v_mm_s[first, 0] = (takeoff - clear_x) / half_t * shape_d
    v_mm_s[first, 1] = (riser + clear_y) / half_t * shape_d
    a_mm_s2[first, 0] = (takeoff - clear_x) / half_t**2 * shape_dd
    a_mm_s2[first, 1] = (riser + clear_y) / half_t**2 * shape_dd
    phases[first & (u < 0.5)] = "stair_lift"

    second = ~first
    s = 2.0 * u[second] - 1.0
    shape, shape_d, shape_dd = _bezier(s)
    p_mm[second, 0] = x_center_mm - clear_x + (landing + clear_x) * shape
    p_mm[second, 1] = riser - height + clear_y * (1.0 - shape)
    v_mm_s[second, 0] = (landing + clear_x) / half_t * shape_d
    v_mm_s[second, 1] = -clear_y / half_t * shape_d
    a_mm_s2[second, 0] = (landing + clear_x) / half_t**2 * shape_dd
    a_mm_s2[second, 1] = -clear_y / half_t**2 * shape_dd

    dy = clear_y * landing / (landing + clear_x)
    clearance = clear_y * landing / math.hypot(landing + clear_x, clear_y)
    return GeneratedPresetTrajectory(
        spec=spec,
        H_mm=height,
        scale_mode="relative",  # replaced by the public resolver below
        dimensions_mm=dimensions,
        t_s=t_s,
        p_mm=p_mm,
        v_mm_s=v_mm_s,
        a_mm_s2=a_mm_s2,
        is_stance=np.zeros(n_samples, dtype=bool),
        phase_name=phases,
        period_s=swing_s,
        duty_factor=None,
        x_center_mm=x_center_mm,
        dy_at_nosing_mm=dy,
        min_euclidean_point_clearance_mm=clearance,
    )


def generate_preset_trajectory(
    preset_id: str,
    H_mm: float | None = None,
    scale_mode: ScaleMode | None = None,
    period_s: float | None = None,
    duty_factor: float | None = None,
    n_samples: int = 100,
    x_center_mm: float = 0.0,
    **overrides: object,
) -> GeneratedPresetTrajectory:
    """Resolve and sample one preset analytically.

    ``relative`` derives dimensions from H, ``absolute`` uses mm dimensions,
    and ``use_original_dimensions`` uses the reference H and authored original
    dimensions. Explicit geometry keyword overrides are never silently
    rescaled. Period, duty, loads, and mass are independent of H.
    """
    spec = get_gait_preset(preset_id)
    mode = spec.default_scale_mode if scale_mode is None else str(scale_mode)
    if mode not in _SCALE_MODES:
        raise ValueError(f"scale_mode must be one of {sorted(_SCALE_MODES)}")
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)):
        raise TypeError("n_samples must be an integer, not bool")
    if int(n_samples) < 20:
        raise ValueError("n_samples must be at least 20")
    count = int(n_samples)
    center = _finite(x_center_mm, "x_center_mm")
    if spec.closed:
        height, dimensions = _resolve_cyclic_dimensions(spec, H_mm, mode, overrides)
        period = _positive(
            spec.timing["period_s"] if period_s is None else period_s,
            "period_s",
        )
        beta = _positive(
            spec.timing["duty_factor"] if duty_factor is None else duty_factor,
            "duty_factor",
        )
        if not 0.0 < beta < 1.0:
            raise ValueError("duty_factor must lie strictly between 0 and 1")
        trajectory = _generate_cyclic(
            spec, height, dimensions, period, beta, count, center
        )
    else:
        if duty_factor is not None:
            raise ValueError("open stair presets have no duty_factor")
        height, dimensions = _resolve_stair_dimensions(spec, H_mm, mode, overrides)
        period = _positive(
            spec.timing["swing_duration_s"] if period_s is None else period_s,
            "period_s",
        )
        trajectory = _generate_stair(
            spec, height, dimensions, period, count, center
        )
    object.__setattr__(trajectory, "scale_mode", mode)
    return trajectory


def stair_outline_points(traj: GeneratedPresetTrajectory) -> np.ndarray:
    """Return lower-tread -> riser -> upper-tread drawing vertices.

    Cyclic presets have no stair terrain and return an empty ``(0, 2)`` array.
    The outline is contextual geometry only; it is not a collision model.
    """
    if traj.closed:
        return np.zeros((0, 2), dtype=np.float64)
    dimensions = traj.dimensions_mm
    riser = dimensions["riser_mm"]
    tread = dimensions["tread_mm"]
    takeoff = dimensions["takeoff_x_back_mm"]
    landing = dimensions["land_x_fwd_mm"]
    center = traj.x_center_mm
    return np.array(
        [
            [center - max(tread, takeoff), -traj.H_mm],
            [center, -traj.H_mm],
            [center, riser - traj.H_mm],
            [center + max(tread, landing), riser - traj.H_mm],
        ],
        dtype=np.float64,
    )


def export_preset_optimizer_csv(
    traj: GeneratedPresetTrajectory, path: str | Path
) -> Path:
    """Write exact optimizer ``x,y`` coordinates in mm."""
    target = Path(path)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("x", "y"))
        for x, y in traj.p_mm:
            writer.writerow((format(float(x), ".17g"), format(float(y), ".17g")))
    return target


def export_preset_timed_csv(
    traj: GeneratedPresetTrajectory, path: str | Path
) -> Path:
    """Write exact sample time, position, and analytical phase."""
    target = Path(path)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("time_s", "x_mm", "y_mm", "phase"))
        for moment, (x, y), phase in zip(traj.t_s, traj.p_mm, traj.phase_name):
            writer.writerow(
                (
                    format(float(moment), ".17g"),
                    format(float(x), ".17g"),
                    format(float(y), ".17g"),
                    str(phase),
                )
            )
    return target


def export_preset_metadata_json(
    traj: GeneratedPresetTrajectory, path: str | Path
) -> Path:
    """Write strict RFC 8259 JSON; NaN and Infinity are hard errors."""
    target = Path(path)
    text = json.dumps(
        traj.metadata(),
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    )
    target.write_text(text + "\n", encoding="utf-8")
    return target

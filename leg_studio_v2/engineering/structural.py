"""Quasi-static link loads, structural sizing, and assembly recommendations."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from leg_studio_v2.core.evaluator import verify_paths
from leg_studio_v2.core.io_project import (
    FASTENER_DIAMETER_MM,
    LoadSpec,
    ManufacturingSpec,
)
from leg_studio_v2.core.kinematics import differential_matrices
from leg_studio_v2.core.types import EvalConfig, MechanismParams, PathEvalReport, TaskPath

from .assembly import ZStackModel
from .libraries import load_hardware_library


DEFAULT_PIN_SHEAR_STRENGTH_MPA = 250.0
MAX_AUTO_THICKNESS_MM = 200.0
MIN_ADAPTIVE_WIDTH_MM = 6.0
MAX_ADAPTIVE_WIDTH_MM = 40.0
MAX_COUPLED_WIDTH_MM = 60.0

METRIC_FASTENER_TABLE: tuple[dict[str, Any], ...] = (
    {
        "size": "M2",
        "diameter_mm": 2.0,
        "bearing": "682",
        "bearing_od_mm": 5.0,
        "bearing_width_mm": 2.3,
        "nut_height_mm": 1.6,
        "shear_strength_mpa": DEFAULT_PIN_SHEAR_STRENGTH_MPA,
        "shear_area_mm2": math.pi * 2.0**2 / 4.0,
    },
    {
        "size": "M3",
        "diameter_mm": 3.0,
        "bearing": "683",
        "bearing_od_mm": 7.0,
        "bearing_width_mm": 2.0,
        "nut_height_mm": 2.4,
        "shear_strength_mpa": DEFAULT_PIN_SHEAR_STRENGTH_MPA,
        "shear_area_mm2": math.pi * 3.0**2 / 4.0,
    },
    {
        "size": "M4",
        "diameter_mm": 4.0,
        "bearing": "684",
        "bearing_od_mm": 9.0,
        "bearing_width_mm": 2.5,
        "nut_height_mm": 3.2,
        "shear_strength_mpa": DEFAULT_PIN_SHEAR_STRENGTH_MPA,
        "shear_area_mm2": math.pi * 4.0**2 / 4.0,
    },
    {
        "size": "M5",
        "diameter_mm": 5.0,
        "bearing": "685",
        "bearing_od_mm": 11.0,
        "bearing_width_mm": 3.0,
        "nut_height_mm": 4.0,
        "shear_strength_mpa": DEFAULT_PIN_SHEAR_STRENGTH_MPA,
        "shear_area_mm2": math.pi * 5.0**2 / 4.0,
    },
    {
        "size": "M6",
        "diameter_mm": 6.0,
        "bearing": "686",
        "bearing_od_mm": 13.0,
        "bearing_width_mm": 3.5,
        "nut_height_mm": 5.0,
        "shear_strength_mpa": DEFAULT_PIN_SHEAR_STRENGTH_MPA,
        "shear_area_mm2": math.pi * 6.0**2 / 4.0,
    },
    {
        "size": "M8",
        "diameter_mm": 8.0,
        "bearing": "688",
        "bearing_od_mm": 16.0,
        "bearing_width_mm": 4.0,
        "nut_height_mm": 6.5,
        "shear_strength_mpa": DEFAULT_PIN_SHEAR_STRENGTH_MPA,
        "shear_area_mm2": math.pi * 8.0**2 / 4.0,
    },
)
METRIC_FASTENER_BY_SIZE: dict[str, dict[str, Any]] = {
    row["size"]: row for row in METRIC_FASTENER_TABLE
}


def _round_half_up(value: float) -> float:
    return math.ceil(float(value) * 2.0 - 1e-9) / 2.0


def _round_half(value: float) -> float:
    return round(float(value) * 2.0) / 2.0


def min_link_width_for_fastener(diameter_mm: float, bearing_od_mm: float | None = None) -> float:
    """Minimum link width (0.5 mm grid) giving clean fastener edge distance and bearing boss wall."""
    d_pin = float(diameter_mm)
    od = float(bearing_od_mm) if bearing_od_mm is not None else d_pin + 3.0
    min_wall = max(1.5, 0.7 * d_pin)
    return _round_half_up(max(2.5 * d_pin, od + 2.0 * min_wall))


def adaptive_link_width_mm(
    params: MechanismParams,
    bore_diameter_mm: float | None = None,
    bearing_od_mm: float | None = None,
) -> float:
    """Proportional baseline in-plane link width rounded to 0.5 mm."""
    mean_len = 0.5 * (float(params.a) + float(params.b))
    w_base = _round_half(max(MIN_ADAPTIVE_WIDTH_MM, min(MAX_ADAPTIVE_WIDTH_MM, 0.174 * mean_len)))
    if bore_diameter_mm is not None:
        return max(w_base, min_link_width_for_fastener(bore_diameter_mm, bearing_od_mm))
    return w_base


def select_metric_fastener(
    peak_force_n: float,
    target_safety_factor: float,
    link_width_mm: float,
    *,
    requested_size: str = "Auto",
    hardware: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Select an explicit or scale- and load-adaptive standard metric fastener (M2–M8)."""
    if requested_size in METRIC_FASTENER_BY_SIZE:
        spec = dict(METRIC_FASTENER_BY_SIZE[requested_size])
        if hardware is not None:
            spec["shear_strength_mpa"] = _pin_shear_strength_mpa(spec["diameter_mm"], hardware)
        return spec

    w = float(link_width_mm)
    force = max(float(peak_force_n), 1e-12)
    target_sf = max(float(target_safety_factor), 1e-9)
    d_min = min(6.0, 0.16 * w)

    compatible: list[dict[str, Any]] = []
    for row in METRIC_FASTENER_TABLE:
        d_pin = float(row["diameter_mm"])
        od = float(row["bearing_od_mm"])
        min_boss = od + 2.0 * max(1.5, 0.7 * d_pin)
        if d_pin <= 0.40 * w + 1e-9 and min_boss <= w + 1e-9:
            spec = dict(row)
            if hardware is not None:
                spec["shear_strength_mpa"] = _pin_shear_strength_mpa(d_pin, hardware)
            compatible.append(spec)

    if not compatible:
        spec = dict(METRIC_FASTENER_TABLE[0])
        if hardware is not None:
            spec["shear_strength_mpa"] = _pin_shear_strength_mpa(spec["diameter_mm"], hardware)
        return spec

    scale_candidates = [c for c in compatible if float(c["diameter_mm"]) >= d_min - 1e-9]
    ordered = scale_candidates or [compatible[-1]]

    for candidate in ordered:
        shear_sf = (
            float(candidate["shear_strength_mpa"]) * float(candidate["shear_area_mm2"]) / force
        )
        if shear_sf >= target_sf:
            return candidate

    return ordered[-1]


def fastener_size_for_bore(bore_diameter_mm: float) -> str:
    """Return the nearest metric label (e.g. 'M5') for a bore diameter."""
    for row in METRIC_FASTENER_TABLE:
        if math.isclose(float(row["diameter_mm"]), float(bore_diameter_mm), abs_tol=0.15):
            return str(row["size"])
    return f"Ø{float(bore_diameter_mm):.1f} mm"

FAILURE_MODE_LABELS: dict[str, str] = {
    "tension_sf": "Tension Yield",
    "compression_yield_sf": "Compression Yield",
    "pin_shear_sf": "Pin Shear",
    "hole_bearing_sf": "Hole Bearing",
    "tear_out_sf": "Tear-Out",
    "buckling_a_sf": "Buckling (Link a)",
    "buckling_b_sf": "Buckling (Link b)",
    "bending_a_sf": "Bending (Link a)",
}


def governing_failure_mode(safety_factors: Mapping[str, float]) -> str | None:
    """Return the human-readable label of the lowest finite safety factor."""
    finite_items = [
        (key, float(value))
        for key, value in safety_factors.items()
        if math.isfinite(float(value))
    ]
    if not finite_items:
        return None
    worst_key, _ = min(finite_items, key=lambda item: item[1])
    return FAILURE_MODE_LABELS.get(
        worst_key, worst_key.replace("_sf", "").replace("_", " ").title()
    )


@dataclass(frozen=True, slots=True, eq=False)
class QuasiStaticPath:
    path_name: str
    torque_nm: np.ndarray
    axial_n: np.ndarray
    q_rad: np.ndarray
    foot_mm: np.ndarray
    proximal_axial_n: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class BOMItem:
    category: str
    item_id: str
    description: str
    quantity: int
    specifications: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AssemblyBOM:
    items: tuple[BOMItem, ...]
    z_stack: str
    stack: ZStackModel


@dataclass(frozen=True, slots=True)
class PocketCutoutSpec:
    """Closed-form central obround/stadium pocket cutout for one link."""

    length_mm: float
    width_mm: float
    rib_wall_mm: float
    boss_clearance_mm: float

    @property
    def straight_length_mm(self) -> float:
        return max(0.0, self.length_mm - self.width_mm)

    @property
    def area_mm2(self) -> float:
        r = 0.5 * self.width_mm
        return self.straight_length_mm * self.width_mm + math.pi * r * r


MIN_POCKET_LINK_ASPECT = 3.5
MIN_POCKET_LINK_WIDTH_MM = 12.0
MIN_POCKET_SLOT_WIDTH_MM = 2.0


def compute_max_pocket(
    link_length_mm: float,
    width_mm: float,
    bore_diameter_mm: float,
) -> PocketCutoutSpec | None:
    """Return the maximum safe geometric obround pocket for a link, or None if too small."""
    length = float(link_length_mm)
    w = float(width_mm)
    bore = float(bore_diameter_mm)
    if w < MIN_POCKET_LINK_WIDTH_MM - 1e-9 or length < MIN_POCKET_LINK_ASPECT * w - 1e-9:
        return None
    rib_wall = max(2.5, 0.22 * w)
    max_slot_w = math.floor((w - 2.0 * rib_wall) * 2.0 + 1e-9) / 2.0
    if max_slot_w < MIN_POCKET_SLOT_WIDTH_MM:
        return None
    boss_clearance = max(1.5 * bore, 0.5 * w)
    slot_length = length - 2.0 * boss_clearance
    if slot_length <= max_slot_w + 1.0:
        # Try narrowing slot width so straight length remains positive.
        max_slot_w = min(max_slot_w, math.floor((slot_length - 1.0) * 2.0 + 1e-9) / 2.0)
        if max_slot_w < MIN_POCKET_SLOT_WIDTH_MM:
            return None
    actual_rib = 0.5 * (w - max_slot_w)
    return PocketCutoutSpec(
        length_mm=round(slot_length, 3),
        width_mm=float(max_slot_w),
        rib_wall_mm=float(actual_rib),
        boss_clearance_mm=float(boss_clearance),
    )


def _narrow_pocket(pocket: PocketCutoutSpec | None, width_mm: float) -> PocketCutoutSpec | None:
    if pocket is None:
        return None
    next_w = round((pocket.width_mm - 0.5) * 2.0) / 2.0
    if next_w < MIN_POCKET_SLOT_WIDTH_MM:
        return None
    return PocketCutoutSpec(
        length_mm=pocket.length_mm,
        width_mm=next_w,
        rib_wall_mm=0.5 * (width_mm - next_w),
        boss_clearance_mm=pocket.boss_clearance_mm,
    )


@dataclass(frozen=True, slots=True)
class StructuralReport:
    material_name: str
    thickness_mm: float
    auto_sized: bool
    design_stance_load_n: float
    design_landing_load_n: float
    peak_tension_n: dict[str, float]
    peak_compression_n: dict[str, float]
    pin_shear_mpa: dict[str, float]
    hole_bearing_mpa: float
    tear_out_mpa: float
    buckling_critical_n: dict[str, float]
    safety_factors: dict[str, float]
    overall_safety_factor: float
    stance_load_capacity_n: float
    landing_load_capacity_n: float
    link_mass_g: float
    bom: AssemblyBOM
    assumptions: tuple[str, ...]
    recommended_thickness_mm: float | None = None
    load_mode: str = "single"
    load_min_n: float | None = None
    load_max_n: float | None = None
    proximal_bending_mpa: float = 0.0
    sizing_limit_reason: str | None = None
    link_width_mm: float = 20.0
    bore_diameter_mm: float = 5.0
    fastener_size: str = "M5"
    recommended_width_mm: float | None = None
    pocket_cutout_enabled: bool = False
    pocket_a: PocketCutoutSpec | None = None
    pocket_b: PocketCutoutSpec | None = None
    pocket_mass_saved_g: float = 0.0
    pocket_mass_saved_pct: float = 0.0
    pocket_status: str = ""


def quasi_static_path(
    params: MechanismParams,
    report: PathEvalReport,
    foot_load_n: float,
) -> QuasiStaticPath:
    """Solve motor torque and signed link axial loads under upward ground reaction."""
    if foot_load_n < 0.0 or not math.isfinite(foot_load_n):
        raise ValueError("foot_load_n must be finite and non-negative")
    valid = np.asarray(report.valid, dtype=bool)
    if not np.all(valid):
        raise ValueError("quasi-static analysis requires a kinematically valid path")
    q = np.asarray(report.q_wrapped, dtype=float)
    feet = np.asarray(report.p_target, dtype=float)
    left = np.asarray(report.knee_left, dtype=float)
    right = np.asarray(report.knee_right, dtype=float)
    matrix_a, matrix_b = differential_matrices(q, params, feet)
    jacobian_m_rad = 1e-3 * np.linalg.solve(matrix_a, matrix_b)
    ground_reaction = np.tile(np.array([0.0, float(foot_load_n)]), (len(q), 1))
    torque = -np.einsum("nji,nj->ni", jacobian_m_rad, ground_reaction)

    left_direction = (left - feet) / params.b
    right_direction = (right - feet) / params.b
    axial_matrix = np.stack((left_direction, right_direction), axis=2)
    axial = np.linalg.solve(axial_matrix, -ground_reaction[..., None])[..., 0]

    prox_left = np.column_stack((np.cos(q[:, 0]), np.sin(q[:, 0])))
    prox_right = np.column_stack((np.cos(q[:, 1]), np.sin(q[:, 1])))
    proximal_axial = np.column_stack(
        (
            -axial[:, 0] * np.sum(left_direction * prox_left, axis=1),
            -axial[:, 1] * np.sum(right_direction * prox_right, axis=1),
        )
    )
    return QuasiStaticPath(report.path_name, torque, axial, q, feet, proximal_axial)


def _select_fastener_hardware(
    bore_mm: float, hardware: Mapping[str, Any]
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    bearings = sorted(
        hardware["bearings"],
        key=lambda item: (float(item["bore_mm"]), float(item["outer_diameter_mm"])),
    )
    bearing = next((item for item in bearings if float(item["bore_mm"]) >= bore_mm - 1e-9), bearings[-1])
    screws = sorted(hardware["screws"], key=lambda item: float(item["diameter_mm"]))
    screw = max(
        (item for item in screws if float(item["diameter_mm"]) <= float(bearing["bore_mm"]) + 1e-9),
        key=lambda item: float(item["diameter_mm"]),
    )
    return bearing, screw


def _pin_shear_strength_mpa(bore_mm: float, hardware: Mapping[str, Any]) -> float:
    """Return single-shear yield strength (MPa) for the BOM steel screw matching bore_mm."""
    try:
        _, screw = _select_fastener_hardware(bore_mm, hardware)
    except (KeyError, IndexError, ValueError, TypeError):
        return DEFAULT_PIN_SHEAR_STRENGTH_MPA
    return float(screw.get("shear_strength_mpa", DEFAULT_PIN_SHEAR_STRENGTH_MPA))


def analyze_structure(
    params: MechanismParams,
    paths: Sequence[TaskPath],
    config: EvalConfig,
    material_name: str,
    material: Mapping[str, float],
    load: LoadSpec,
    manufacturing: ManufacturingSpec,
    hardware: Mapping[str, Any] | None = None,
) -> StructuralReport:
    """Size thickness for the landing case, then report capacity at the same load basis."""
    reports = verify_paths(params, paths, config).reports
    landing_load = load.design_load_n * load.landing_multiplier
    samples = tuple(quasi_static_path(params, report, landing_load) for report in reports)
    axial_b = np.concatenate([sample.axial_n for sample in samples], axis=0)
    axial_a = np.concatenate([sample.proximal_axial_n for sample in samples], axis=0)
    torque_nm = np.concatenate([sample.torque_nm for sample in samples], axis=0)
    hw = hardware or load_hardware_library()
    maximum_force = float(np.max(np.abs(axial_b)))

    # Resolve coupled link width and metric fastener/bearing size.
    base_width = (
        adaptive_link_width_mm(params)
        if manufacturing.auto_width
        else float(manufacturing.link_width_mm)
    )
    if manufacturing.fastener_size == "Auto":
        fastener = select_metric_fastener(
            maximum_force,
            load.target_safety_factor,
            base_width,
            requested_size="Auto",
            hardware=hw,
        )
        bore = float(fastener["diameter_mm"])
        fastener_label = str(fastener["size"])
        bearing_od = float(fastener["bearing_od_mm"])
    elif manufacturing.fastener_size in FASTENER_DIAMETER_MM:
        fastener = select_metric_fastener(
            maximum_force,
            load.target_safety_factor,
            base_width,
            requested_size=str(manufacturing.fastener_size),
            hardware=hw,
        )
        bore = float(fastener["diameter_mm"])
        fastener_label = str(fastener["size"])
        bearing_od = float(fastener["bearing_od_mm"])
    else:
        bore = float(manufacturing.bore_diameter_mm)
        fastener_label = fastener_size_for_bore(bore)
        bearing_od = None

    if manufacturing.auto_width:
        width = max(base_width, min_link_width_for_fastener(bore, bearing_od))
    else:
        width = float(manufacturing.link_width_mm)
        if bore >= width:
            raise ValueError(
                f"Selected fastener {fastener_label} ({bore:.1f} mm) does not fit inside "
                f"manual link width {width:.1f} mm. Increase link width or select a smaller fastener."
            )

    effective_manufacturing = replace(
        manufacturing,
        link_width_mm=width,
        bore_diameter_mm=bore,
    )
    pin_shear_strength = _pin_shear_strength_mpa(bore, hw)
    metrics_at_max = _safety_metrics(
        params,
        axial_b,
        axial_a,
        torque_nm,
        material,
        MAX_AUTO_THICKNESS_MM,
        effective_manufacturing,
        pin_shear_strength,
    )
    pin_sf = metrics_at_max["pin_shear_sf"]
    recommended_width = width
    if pin_sf < load.target_safety_factor:
        recommended = None
        sizing_limit_reason = "pin_shear"
        if manufacturing.auto_thickness:
            link_only_t = _recommended_thickness_mm(
                params,
                axial_b,
                axial_a,
                torque_nm,
                material,
                load.target_safety_factor,
                effective_manufacturing,
                pin_shear_strength,
                ignore_pin_shear=True,
            )
            link_note = (
                f"; link alone needs {link_only_t:.1f} mm"
                if link_only_t is not None
                else "; link alone also exceeds 200 mm"
            )
            raise ValueError(
                f"Pin shear safety factor ({pin_sf:.2f}) is below target "
                f"({load.target_safety_factor:.2f}) for a "
                f"{bore:.1f} mm ({fastener_label}) steel pin "
                f"(independent of link thickness{link_note}). "
                "Reduce the load or increase the pin/bore size."
            )
    else:
        recommended = _recommended_thickness_mm(
            params,
            axial_b,
            axial_a,
            torque_nm,
            material,
            load.target_safety_factor,
            effective_manufacturing,
            pin_shear_strength,
        )
        # If coupled auto-width is active and thickness hit the ceiling, widen w until feasible.
        if recommended is None and manufacturing.auto_width and manufacturing.auto_thickness:
            candidate_w = _round_half_up(width + 2.0)
            while candidate_w <= MAX_COUPLED_WIDTH_MM + 1e-9:
                widened_mfg = replace(effective_manufacturing, link_width_mm=candidate_w)
                candidate_t = _recommended_thickness_mm(
                    params,
                    axial_b,
                    axial_a,
                    torque_nm,
                    material,
                    load.target_safety_factor,
                    widened_mfg,
                    pin_shear_strength,
                )
                if candidate_t is not None:
                    width = candidate_w
                    recommended_width = candidate_w
                    effective_manufacturing = widened_mfg
                    recommended = candidate_t
                    break
                candidate_w = _round_half_up(candidate_w + 2.0)

        sizing_limit_reason = None if recommended is not None else "max_thickness"
        if manufacturing.auto_thickness and recommended is None:
            governing = governing_failure_mode(
                {k: v for k, v in metrics_at_max.items() if k.endswith("_sf")}
            ) or "Link stress"
            raise ValueError(
                f"No link thickness up to {MAX_AUTO_THICKNESS_MM:.0f} mm meets target safety "
                f"factor {load.target_safety_factor:.2f} (at {MAX_AUTO_THICKNESS_MM:.1f} mm: "
                f"{governing} SF = {metrics_at_max['overall']:.2f}). "
                "Reduce the load, increase link width, or choose a stronger material."
            )
    if manufacturing.auto_thickness:
        thickness = recommended
    else:
        thickness = float(manufacturing.thickness_mm)
    metrics = _safety_metrics(
        params,
        axial_b,
        axial_a,
        torque_nm,
        material,
        thickness,
        effective_manufacturing,
        pin_shear_strength,
    )
    solid_mass = _link_mass(params, thickness, effective_manufacturing, material)

    pocket_a: PocketCutoutSpec | None = None
    pocket_b: PocketCutoutSpec | None = None
    pocket_status = ""
    mass_saved_g = 0.0
    mass_saved_pct = 0.0
    if manufacturing.pocket_cutout:
        cand_a = compute_max_pocket(params.a, width, bore)
        cand_b = compute_max_pocket(params.b, width, bore)
        if cand_a is None and cand_b is None:
            pocket_status = "Cutout skipped (link below min size)"
        elif metrics["overall"] < load.target_safety_factor:
            pocket_status = "Cutout skipped to preserve SF"
        else:
            while cand_a is not None or cand_b is not None:
                p_metrics = _safety_metrics(
                    params,
                    axial_b,
                    axial_a,
                    torque_nm,
                    material,
                    thickness,
                    effective_manufacturing,
                    pin_shear_strength,
                    pocket_a=cand_a,
                    pocket_b=cand_b,
                )
                if p_metrics["overall"] >= load.target_safety_factor:
                    pocket_a = cand_a
                    pocket_b = cand_b
                    metrics = p_metrics
                    pocket_status = "applied"
                    break
                # Narrow whichever link is governing the SF drop (or both).
                sf_a = min(p_metrics["buckling_a_sf"], p_metrics["bending_a_sf"])
                sf_b = p_metrics["buckling_b_sf"]
                if cand_a is not None and (cand_b is None or sf_a <= sf_b):
                    cand_a = _narrow_pocket(cand_a, width)
                elif cand_b is not None:
                    cand_b = _narrow_pocket(cand_b, width)
                else:
                    break
            if pocket_status != "applied":
                pocket_status = "Cutout skipped to preserve SF"

    ligament = (width - bore) / 2.0
    pin_area = math.pi * bore**2 / 4.0
    pin_shear = {
        "hip": maximum_force / pin_area,
        "knee": maximum_force / pin_area,
        "foot": maximum_force / pin_area,
    }
    bearing = maximum_force / (bore * thickness)
    tear_out = maximum_force / (2.0 * thickness * ligament)
    overall = metrics["overall"]
    stance_capacity = landing_load * overall / load.landing_multiplier
    mass = _link_mass(
        params,
        thickness,
        effective_manufacturing,
        material,
        pocket_a=pocket_a,
        pocket_b=pocket_b,
    )
    if pocket_a is not None or pocket_b is not None:
        mass_saved_g = max(0.0, solid_mass - mass)
        mass_saved_pct = (100.0 * mass_saved_g / solid_mass) if solid_mass > 1e-9 else 0.0
    bom = recommend_bom(thickness, bore, hw)
    return StructuralReport(
        material_name,
        thickness,
        manufacturing.auto_thickness,
        load.design_load_n,
        landing_load,
        {"a": metrics["tension_a"], "b": metrics["tension_b"]},
        {"a": metrics["compression_a"], "b": metrics["compression_b"]},
        pin_shear,
        bearing,
        tear_out,
        {"a": metrics["buckling_a"], "b": metrics["buckling_b"]},
        {key: value for key, value in metrics.items() if key.endswith("_sf")},
        overall,
        stance_capacity,
        stance_capacity * load.landing_multiplier,
        mass,
        bom,
        (
            "Quasi-static vertical ground reaction; dynamic foot forces and link inertia are excluded.",
            f"Two-force distal links, cantilevered proximal links (in-plane bending + axial), single-shear {fastener_label} steel pins ({pin_shear_strength:.0f} MPa), pinned-end Euler buckling (K=1).",
            "Material values are editable placeholders. Printed parts require coupon testing and hole-tolerance review.",
        ),
        recommended_thickness_mm=recommended,
        load_mode=load.mode,
        load_min_n=load.minimum_n,
        load_max_n=load.maximum_n,
        proximal_bending_mpa=metrics["proximal_bending_mpa"],
        sizing_limit_reason=sizing_limit_reason,
        link_width_mm=width,
        bore_diameter_mm=bore,
        fastener_size=fastener_label,
        recommended_width_mm=recommended_width,
        pocket_cutout_enabled=bool(manufacturing.pocket_cutout),
        pocket_a=pocket_a,
        pocket_b=pocket_b,
        pocket_mass_saved_g=mass_saved_g,
        pocket_mass_saved_pct=mass_saved_pct,
        pocket_status=pocket_status,
    )


def _recommended_thickness_mm(
    params: MechanismParams,
    axial_b: np.ndarray,
    axial_a: np.ndarray,
    torque_nm: np.ndarray,
    material: Mapping[str, float],
    target_safety_factor: float,
    manufacturing: ManufacturingSpec,
    pin_shear_strength_mpa: float = DEFAULT_PIN_SHEAR_STRENGTH_MPA,
    *,
    ignore_pin_shear: bool = False,
) -> float | None:
    max_steps = int(MAX_AUTO_THICKNESS_MM * 2)
    for step in range(1, max_steps + 1):
        thickness = 0.5 * step
        metrics = _safety_metrics(
            params,
            axial_b,
            axial_a,
            torque_nm,
            material,
            thickness,
            manufacturing,
            pin_shear_strength_mpa,
        )
        if ignore_pin_shear:
            worst_sf = min(
                value
                for key, value in metrics.items()
                if key.endswith("_sf") and key != "pin_shear_sf"
            )
        else:
            worst_sf = metrics["overall"]
        if worst_sf >= target_safety_factor:
            return thickness
    return None


def _safety_metrics(
    params: MechanismParams,
    axial_b: np.ndarray,
    axial_a: np.ndarray,
    torque_nm: np.ndarray,
    material: Mapping[str, float],
    thickness: float,
    manufacturing: ManufacturingSpec,
    pin_shear_strength_mpa: float = DEFAULT_PIN_SHEAR_STRENGTH_MPA,
    *,
    pocket_a: PocketCutoutSpec | None = None,
    pocket_b: PocketCutoutSpec | None = None,
) -> dict[str, float]:
    width = manufacturing.link_width_mm
    bore = manufacturing.bore_diameter_mm
    wp_a = pocket_a.width_mm if pocket_a is not None else 0.0
    wp_b = pocket_b.width_mm if pocket_b is not None else 0.0

    area_a = (width - wp_a) * thickness
    area_b = (width - wp_b) * thickness
    net_area_a = min(width - bore, width - wp_a) * thickness
    net_area_b = min(width - bore, width - wp_b) * thickness

    tension_a = max(0.0, float(np.max(axial_a)))
    tension_b = max(0.0, float(np.max(axial_b)))
    compression_a = max(0.0, -float(np.min(axial_a)))
    compression_b = max(0.0, -float(np.min(axial_b)))
    maximum = max(float(np.max(np.abs(axial_b))), 1e-12)
    tensile = float(material["tensile_yield_mpa"])
    compressive = float(material["compressive_strength_mpa"])
    shear = float(material["shear_strength_mpa"])
    modulus = float(material["youngs_modulus_mpa"])

    inertia_a = min((width - wp_a) * thickness**3, thickness * (width**3 - wp_a**3)) / 12.0
    inertia_b = min((width - wp_b) * thickness**3, thickness * (width**3 - wp_b**3)) / 12.0
    buckling_a = math.pi**2 * modulus * inertia_a / params.a**2
    buckling_b = math.pi**2 * modulus * inertia_b / params.b**2
    ligament = (width - bore) / 2.0

    section_modulus_z = thickness * (width**3 - wp_a**3) / (6.0 * width)
    bending_stress = (np.abs(torque_nm) * 1e3) / section_modulus_z
    axial_stress_a = axial_a / area_a
    prox_tensile_mpa = max(0.0, float(np.max(bending_stress + axial_stress_a)))
    prox_compressive_mpa = max(0.0, float(np.max(bending_stress - axial_stress_a)))
    proximal_bending_mpa = max(prox_tensile_mpa, prox_compressive_mpa)

    tension_sf = min(
        tensile * net_area_a / max(tension_a, 1e-12),
        tensile * net_area_b / max(tension_b, 1e-12),
    )
    compression_yield_sf = min(
        compressive * area_a / max(compression_a, 1e-12),
        compressive * area_b / max(compression_b, 1e-12),
    )

    values = {
        "tension_sf": tension_sf,
        "compression_yield_sf": compression_yield_sf,
        "pin_shear_sf": pin_shear_strength_mpa * math.pi * bore**2 / 4.0 / maximum,
        "hole_bearing_sf": compressive * bore * thickness / maximum,
        "tear_out_sf": shear * 2.0 * thickness * ligament / maximum,
        "buckling_a_sf": buckling_a / max(compression_a, 1e-12),
        "buckling_b_sf": buckling_b / max(compression_b, 1e-12),
        "bending_a_sf": min(
            tensile / max(prox_tensile_mpa, 1e-12),
            compressive / max(prox_compressive_mpa, 1e-12),
        ),
    }
    return {
        "tension_a": tension_a,
        "tension_b": tension_b,
        "compression_a": compression_a,
        "compression_b": compression_b,
        "buckling_a": buckling_a,
        "buckling_b": buckling_b,
        "proximal_bending_mpa": proximal_bending_mpa,
        **values,
        "overall": min(values.values()),
    }


def recommend_bom(thickness_mm: float, bore_mm: float, hardware: Mapping[str, Any]) -> AssemblyBOM:
    bearing, screw = _select_fastener_hardware(bore_mm, hardware)
    nut = next(item for item in hardware["nuts"] if item["size"] == screw["size"])
    spacer = next(item for item in hardware["spacers"] if item["size"] == screw["size"])
    plate = next((item for item in hardware["plates"] if item["thickness_mm"] >= thickness_mm), hardware["plates"][-1])
    stack = ZStackModel(
        link_thickness_mm=thickness_mm,
        spacer_gap_mm=float(spacer["length_mm"]),
        plate_thickness_mm=float(plate["thickness_mm"]),
        bearing_width_mm=float(bearing["width_mm"]),
        nut_thickness_mm=float(nut["thickness_mm"]),
    )
    joints = stack.joints
    joint_rows = (
        (stack.joint("motor_a"), 2, "motor_a/b", "motor_pair"),
        (stack.joint("knee_left"), 1, "knee_left", "knee_left"),
        (stack.joint("knee_right"), 1, "knee_right", "knee_right"),
        (stack.joint("foot"), 1, "foot", "foot"),
    )
    screw_items = []
    for joint, quantity, joint_label, part_key in joint_rows:
        specifications = dict(screw)
        specifications.update(
            length_mm=joint.pin_length_mm,
            catalog_length_mm=float(screw["length_mm"]),
            joint=joint_label,
            pin_z_min_mm=joint.pin_z_min,
            pin_z_max_mm=joint.pin_z_max,
            includes_nut_mm=stack.nut_thickness_mm,
        )
        screw_items.append(
            BOMItem(
                "screws",
                f"{screw['size'].lower()}_{part_key}_computed_pin",
                f"{screw['size']} {joint_label} pin/screw, "
                f"{joint.pin_length_mm:.1f} mm including {stack.nut_thickness_mm:.1f} mm nut",
                quantity,
                specifications,
            )
        )

    def hardware_spacer(
        joint_name: str,
        z_range: tuple[float, float],
        quantity: int,
        role: str,
        part_key: str,
        *,
        category: str = "spacers",
        extra: bool = False,
    ) -> BOMItem:
        z0, z1 = z_range
        length = z1 - z0
        specifications = dict(spacer)
        specifications.update(
            length_mm=length,
            catalog_length_mm=float(spacer["length_mm"]),
            joint=joint_name,
            z_min_mm=z0,
            z_max_mm=z1,
        )
        if extra:
            specifications["extra_spacer_mm"] = stack.right_knee_extra_spacer_mm
        return BOMItem(
            category,
            f"{spacer['id']}_{part_key}",
            f"{spacer['size']} {role}, {length:.1f} mm",
            quantity,
            specifications,
        )

    right_knee = stack.joint("knee_right")
    foot = stack.joint("foot")
    spacer_items = (
        hardware_spacer(
            "motor_a/b", stack.joint("motor_a").spacer_ranges[0], 2,
            "motor stand-off", "motor_pair",
        ),
        hardware_spacer(
            "knee_left", stack.joint("knee_left").spacer_ranges[0], 1,
            "left-knee base spacer", "knee_left_base",
        ),
        hardware_spacer(
            "knee_right", right_knee.spacer_ranges[0], 1,
            "right-knee base spacer", "knee_right_base",
        ),
        hardware_spacer(
            "knee_right", right_knee.spacer_ranges[1], 1,
            "right-knee extra spacer (link thickness + washer gap)",
            "knee_right_extra", extra=True,
        ),
    )
    washer_item = hardware_spacer(
        "foot", foot.washer_range, 1, "foot washer", "foot_washer",
        category="washers",
    )

    items = (
        *screw_items,
        BOMItem("nuts", nut["id"], f"{nut['size']} nut", len(joints), dict(nut)),
        BOMItem(
            "bearings", bearing["id"],
            f"{bearing['designation']} bearing, {bearing['bore_mm']} mm bore",
            sum(len(joint.bearing_ranges) for joint in joints), dict(bearing),
        ),
        *spacer_items,
        washer_item,
        BOMItem("plates", plate["id"], plate["description"], 2, dict(plate)),
    )
    t = stack.link_thickness_mm
    z_stack = (
        f"+Z from back motor plate — L1 proximal A/B: {stack.z_prox:.1f}–{stack.z_prox + t:.1f} mm; "
        f"L2 left distal: {stack.z_dist_left:.1f}–{stack.z_dist_left + t:.1f} mm on {bearing['designation']}; "
        f"foot washer: {stack.joint_clearance_mm:.1f} mm; "
        f"L3 right distal: {stack.z_dist_right:.1f}–{stack.z_dist_right + t:.1f} mm on {bearing['designation']}; "
        f"left/right knee spacer totals: {stack.spacer_gap_mm:.1f}/"
        f"{stack.joint('knee_right').spacer_length_mm:.1f} mm "
        f"(right = {stack.spacer_gap_mm:.1f} base + {stack.right_knee_extra_spacer_mm:.1f} extra); "
        "joint-specific pins include traversed plates, links, spacers, washers, and nut."
    )
    return AssemblyBOM(items, z_stack, stack)


def _link_mass(
    params: MechanismParams,
    thickness: float,
    manufacturing: ManufacturingSpec,
    material: Mapping[str, float],
    *,
    pocket_a: PocketCutoutSpec | None = None,
    pocket_b: PocketCutoutSpec | None = None,
) -> float:
    width = manufacturing.link_width_mm
    bore = manufacturing.bore_diameter_mm
    radius = width / 2.0
    # Capsule area: rectangle between centers plus one full end-circle area, less two bores and optional pocket.
    area_a = params.a * width + math.pi * radius**2 - 2.0 * math.pi * (bore / 2.0) ** 2
    area_b = params.b * width + math.pi * radius**2 - 2.0 * math.pi * (bore / 2.0) ** 2
    if pocket_a is not None:
        area_a = max(0.0, area_a - pocket_a.area_mm2)
    if pocket_b is not None:
        area_b = max(0.0, area_b - pocket_b.area_mm2)
    volume_mm3 = 2.0 * (area_a + area_b) * thickness
    return volume_mm3 * float(material["density_kg_m3"]) * 1e-6

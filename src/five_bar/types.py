"""Public data contracts for the five-bar optimizer.

Conventions are defined in ``spec.md``. Lengths are millimetres. Angles are
radians in (-pi, pi] inside the core; exports and the UI use degrees.

Classes that hold NumPy arrays use ``eq=False``: the dataclass-generated
``__eq__`` would compare arrays elementwise and raise on ambiguous truth
values. Those classes compare by identity. Treat every array in a result
object as read-only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "MODE_O",
    "MODE_X",
    "MODE_LEFT_LEFT",
    "MODE_RIGHT_RIGHT",
    "WORKING_MODES",
    "VIOLATION_KEYS",
    "DEFAULT_VIOLATION_WEIGHTS",
    "DegenerateGeometryError",
    "MechanismParams",
    "TaskPath",
    "EvalConfig",
    "KinematicsResult",
    "PathEvalReport",
    "OptimizationResult",
]

# Working modes as (sigma_L, sigma_R). See spec.md section 5.1.
MODE_O: tuple[int, int] = (-1, 1)
MODE_X: tuple[int, int] = (1, -1)
MODE_LEFT_LEFT: tuple[int, int] = (-1, -1)
MODE_RIGHT_RIGHT: tuple[int, int] = (1, 1)
WORKING_MODES: tuple[tuple[int, int], ...] = (
    MODE_O,
    MODE_X,
    MODE_LEFT_LEFT,
    MODE_RIGHT_RIGHT,
)

#: Every violation term the evaluator may report. See spec.md section 7.1.
VIOLATION_KEYS: tuple[str, ...] = (
    "bounds",
    "continuity",
    "degenerate",
    "limits",
    "margin",
    "mode",
    "reach",
    "residual",
)

#: Default penalty weights. Non-negative and finite, so the penalty of any
#: infeasible candidate exceeds every feasible length.
DEFAULT_VIOLATION_WEIGHTS: dict[str, float] = {
    "bounds": 1000.0,
    "continuity": 500.0,
    "degenerate": 1000.0,
    "limits": 100.0,
    "margin": 1000.0,
    "mode": 10.0,
    "reach": 1000.0,
    "residual": 1000.0,
}


class DegenerateGeometryError(ValueError):
    """Two circles coincide, so their intersection is not a finite root set.

    Raised by the circle solver when the center distance is below tolerance
    and the radii match. The evaluator catches this and reports the sample as
    invalid with ``mu1 = mu2 = 0``.
    """


def _as_float_array(value: np.ndarray | None, shape: tuple[int, ...], name: str) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr


@dataclass(frozen=True, slots=True)
class MechanismParams:
    """Link dimensions of one candidate design.

    Attributes
    ----------
    d : float
        Base pivot spacing in mm, d > 0. A = (0, 0), B = (d, 0).
    a : float
        Proximal link length in mm, a > 0. Segments A->E and B->F.
    b : float
        Distal link length in mm, b > 0. Segments E->P and F->P.
    """

    d: float
    a: float
    b: float

    def __post_init__(self) -> None:
        for name in ("d", "a", "b"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a finite positive length in mm, got {value!r}")

    @property
    def base_left(self) -> np.ndarray:
        """(2,) float64 position of pivot A in mm."""
        return np.array([0.0, 0.0], dtype=np.float64)

    @property
    def base_right(self) -> np.ndarray:
        """(2,) float64 position of pivot B in mm."""
        return np.array([self.d, 0.0], dtype=np.float64)

    @property
    def total_length(self) -> float:
        """Objective L(x) = 2a + 2b in mm."""
        return 2.0 * self.a + 2.0 * self.b

    def as_array(self) -> np.ndarray:
        """(3,) float64 design vector [d, a, b] in mm."""
        return np.array([self.d, self.a, self.b], dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class TaskPath:
    """Ordered target foot positions in the chassis frame.

    Attributes
    ----------
    points : (N, 2) float64
        Foot positions in mm, N >= 2.
    name : str
        Label used in reports and plots.
    closed : bool
        True for a cyclic path. Closed paths also check the N-1 -> 0 step.
    """

    points: np.ndarray
    name: str = ""
    closed: bool = False

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"points must have shape (N, 2), got {pts.shape}")
        if pts.shape[0] < 2:
            raise ValueError("a task path needs at least two points")
        if not np.all(np.isfinite(pts)):
            raise ValueError("points must be finite")
        object.__setattr__(self, "points", pts)

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Everything the evaluator needs besides the design and the path.

    Attributes
    ----------
    mode : (int, int)
        Target working mode (sigma_L, sigma_R). Default O = (-1, +1).
    d_bounds, a_bounds, b_bounds : (float, float)
        Inclusive (lo, hi) design bounds in mm, 0 < lo < hi.
    sample_spacing_mm : float
        Arc-length spacing used to resample the task path.
    mu1_min, mu2_min : float
        Required singularity margins in [0, 1].
    joint_limits_rad : (float, float) or None
        Optional inclusive limits on the actuated angles q1 and q2 only.
        Checked against the wrapped angles in (-pi, pi].
    fk_residual_tol_mm : float
        Tolerance on |P_FK - P_target|. A residual at the tolerance passes.
    loop_residual_tol_mm : float
        Tolerance on the loop-closure residuals | |P - E| - b | and
        | |P - F| - b |. A residual at the tolerance passes.
    max_step_deg : float
        Largest allowed wrapped angle step between consecutive valid samples.
    verify_density_factor : float
        Sampling multiplier for the post-optimization verification pass. The
        verification spacing is sample_spacing_mm / verify_density_factor.
    violation_weights : dict[str, float]
        Weights w_k in the infeasibility penalty. Must carry exactly the keys
        in VIOLATION_KEYS, each finite and non-negative. Treated as
        read-only by convention.
    """

    mode: tuple[int, int] = MODE_O
    d_bounds: tuple[float, float] = (60.0, 260.0)
    a_bounds: tuple[float, float] = (40.0, 200.0)
    b_bounds: tuple[float, float] = (20.0, 120.0)
    sample_spacing_mm: float = 5.0
    mu1_min: float = 0.05
    mu2_min: float = 0.05
    joint_limits_rad: tuple[float, float] | None = None
    fk_residual_tol_mm: float = 1e-6
    loop_residual_tol_mm: float = 1e-6
    max_step_deg: float = 45.0
    verify_density_factor: float = 5.0
    violation_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_VIOLATION_WEIGHTS)
    )

    def __post_init__(self) -> None:
        if tuple(self.mode) not in WORKING_MODES:
            raise ValueError(f"mode must be one of {WORKING_MODES}, got {self.mode!r}")
        for name in ("d_bounds", "a_bounds", "b_bounds"):
            lo, hi = getattr(self, name)
            if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi):
                raise ValueError(f"{name} must satisfy 0 < lo < hi, got {(lo, hi)!r}")
        for name in ("mu1_min", "mu2_min"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value!r}")
        for name in ("sample_spacing_mm", "fk_residual_tol_mm", "loop_residual_tol_mm"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        if not np.isfinite(self.max_step_deg) or not 0.0 < self.max_step_deg <= 180.0:
            raise ValueError("max_step_deg must lie in (0, 180]")
        if not np.isfinite(self.verify_density_factor) or self.verify_density_factor < 1.0:
            raise ValueError("verify_density_factor must be finite and >= 1")
        if self.joint_limits_rad is not None:
            lo, hi = self.joint_limits_rad
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError("joint_limits_rad must satisfy finite lo < hi")
        self._validate_weights(self.violation_weights)

    @staticmethod
    def _validate_weights(weights: Mapping[str, float]) -> None:
        if not isinstance(weights, Mapping):
            raise TypeError(f"violation_weights must be a mapping, got {type(weights).__name__}")
        keys = set(weights)
        expected = set(VIOLATION_KEYS)
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        if missing or extra:
            raise ValueError(
                f"violation_weights keys must be exactly {VIOLATION_KEYS}; "
                f"missing={missing} unexpected={extra}"
            )
        for name, value in weights.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"violation_weights[{name!r}] must be finite and non-negative, got {value!r}"
                )

    @property
    def l_max(self) -> float:
        """L_max = 2*a_max + 2*b_max in mm. Used in the infeasibility penalty."""
        return 2.0 * self.a_bounds[1] + 2.0 * self.b_bounds[1]

    @property
    def max_step_rad(self) -> float:
        """max_step_deg converted to radians."""
        return float(np.deg2rad(self.max_step_deg))

    @property
    def bounds_array(self) -> np.ndarray:
        """(3, 2) float64 rows [lo, hi] for d, a, b."""
        return np.array([self.d_bounds, self.a_bounds, self.b_bounds], dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class KinematicsResult:
    """Outcome of one kinematics query.

    For ``forward_kinematics``: q, E, F are set, ik_candidates and ik_modes are
    empty, and fk_roots/fk_branches list every distal root. p is set only when
    a root was selected.

    For ``inverse_kinematics``: p is set, fk_roots and fk_branches are empty,
    and ik_candidates/ik_modes list every joint candidate. q, E, F are set only
    when a candidate was selected.

    Attributes
    ----------
    reachable : bool
        True when at least one candidate exists.
    degenerate : bool
        True when the geometry was indeterminate, that is two coincident
        circles. The result carries no candidates and no selected values.
        The evaluator reports this as a `margin` failure, not as unreachable.
    q : (2,) float64 or None
        Selected actuated angles [q1, q2] in radians, each in (-pi, pi].
    p : (2,) float64 or None
        Selected foot position in mm.
    E, F : (2,) float64 or None
        Knee positions in mm for the selected candidate.
    ik_candidates : (K, 2) float64
        All IK joint candidates, K in {0, 1, 2, 3, 4}. Empty for FK.
    ik_modes : (K, 2) int8
        (sigma_L, sigma_R) per IK candidate, entries in {-1, +1}.
    fk_roots : (M, 2) float64
        All FK foot roots, M in {0, 1, 2}. Empty for IK.
    fk_branches : (M,) int8
        sigma_FK per FK root, entries in {-1, +1}. A single tangent root
        carries +1.
    selected_index : int
        Index of the selected candidate, or -1 when none was selected.
    residual : float
        Max loop-closure residual of the selected candidate in mm.
        ``inf`` when nothing was selected.
    """

    reachable: bool
    q: np.ndarray | None
    p: np.ndarray | None
    E: np.ndarray | None
    F: np.ndarray | None
    ik_candidates: np.ndarray
    ik_modes: np.ndarray
    fk_roots: np.ndarray
    fk_branches: np.ndarray
    selected_index: int
    residual: float
    degenerate: bool = False

    def __post_init__(self) -> None:
        for name in ("q", "p", "E", "F"):
            object.__setattr__(self, name, _as_float_array(getattr(self, name), (2,), name))
        cand = np.asarray(self.ik_candidates, dtype=np.float64).reshape(-1, 2)
        modes = np.asarray(self.ik_modes, dtype=np.int8).reshape(-1, 2)
        roots = np.asarray(self.fk_roots, dtype=np.float64).reshape(-1, 2)
        branches = np.asarray(self.fk_branches, dtype=np.int8).reshape(-1)
        if cand.shape[0] != modes.shape[0]:
            raise ValueError("ik_candidates and ik_modes must have the same row count")
        if roots.shape[0] != branches.shape[0]:
            raise ValueError("fk_roots and fk_branches must have the same row count")
        if cand.shape[0] > 4:
            raise ValueError("a five-bar has at most four IK candidates")
        if roots.shape[0] > 2:
            raise ValueError("two circles have at most two intersections")
        object.__setattr__(self, "ik_candidates", cand)
        object.__setattr__(self, "ik_modes", modes)
        object.__setattr__(self, "fk_roots", roots)
        object.__setattr__(self, "fk_branches", branches)


@dataclass(frozen=True, slots=True, eq=False)
class PathEvalReport:
    """Full evaluation of one design along the resampled task path.

    All per-sample arrays share the same length N, the number of resampled
    samples. Float arrays hold np.nan at invalid samples. The observed minima,
    residuals, and steps are computed over valid samples and valid adjacent
    pairs only.

    Attributes
    ----------
    feasible : bool
    length : float
        L(x) = 2a + 2b in mm.
    objective : float
        ``length`` when feasible, otherwise ``penalty``.
    penalty : float
        P(x) from spec.md section 7. Zero when feasible.
    rejection_reasons : tuple[str, ...]
        Sorted, unique codes drawn from the closed vocabulary in spec.md
        section 7.2. Empty when feasible.
    violations : Mapping[str, float]
        Partitioned violation terms, each >= 0, keyed by VIOLATION_KEYS.
    valid : (N,) bool
        True where the requested mode existed and the FK reconstruction
        succeeded.
    sigma_fk : (N,) int8
        FK branch label per sample, computed from the tracked IK geometry as
        sign(((F - E) x (P_target - E))_z) with +1 at exact collinearity.
        0 at invalid samples.
    q : (N, 2) float64
        Tracked actuated angles in radians, unwrapped along the path.
    q_wrapped : (N, 2) float64
        The same angles wrapped to (-pi, pi].
    p : (N, 2) float64
        Tracked foot positions in mm.
    p_target : (N, 2) float64
        Resampled target positions in mm.
    mu1, mu2 : (N,) float64
        Singularity margins per sample, in [0, 1].
    det_A, det_B : (N,) float64
        Raw determinants for auditability. det(B) = a^2 * det(B_tilde).
    max_fk_residual : float
        Max |P_FK - P_target| over valid samples, in mm. NaN when no sample
        is valid.
    max_loop_residual : float
        Max loop-closure residual over valid samples, in mm. NaN when no
        sample is valid.
    max_step_deg : float
        Largest wrapped angle step between consecutive valid samples, in
        degrees. NaN when there is no valid adjacent pair.
    boundary_step_deg : float or None
        The N-1 -> 0 step for closed paths, in degrees. None for open paths.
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
    p_target: np.ndarray
    mu1: np.ndarray
    mu2: np.ndarray
    det_A: np.ndarray
    det_B: np.ndarray
    max_fk_residual: float
    max_loop_residual: float
    max_step_deg: float
    boundary_step_deg: float | None
    mode_mismatch_samples: int = 0

    @property
    def obs_mu1_min(self) -> float:
        """Smallest observed mu1 over valid samples. NaN when none is valid."""
        return _nanmin_over_valid(self.mu1, self.valid)

    @property
    def obs_mu2_min(self) -> float:
        """Smallest observed mu2 over valid samples. NaN when none is valid."""
        return _nanmin_over_valid(self.mu2, self.valid)

    @property
    def n_samples(self) -> int:
        return int(self.valid.shape[0])

    @property
    def n_valid(self) -> int:
        return int(np.count_nonzero(self.valid))


def _nanmin_over_valid(values: np.ndarray, valid: np.ndarray) -> float:
    if valid.size == 0 or not np.any(valid):
        return float("nan")
    picked = np.asarray(values, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    picked = picked[np.isfinite(picked)]
    if picked.size == 0:
        return float("nan")
    return float(np.min(picked))


@dataclass(frozen=True, slots=True, eq=False)
class OptimizationResult:
    """Result of a multi-seed optimization run.

    Attributes
    ----------
    success : bool
        True only when a design was found feasible at the optimization
        density and also passed the dense verification.
    found_feasible : bool
        True when some seed produced a design feasible at the optimization
        sampling density.
    verified_feasible : bool
        True when that design also passed at verify_density_factor times
        denser sampling.
    x : (3,) float64
        Selected design [d, a, b] in mm. When no feasible design was found,
        this holds the lowest-penalty infeasible design so the application
        can still export a diagnostic report.
    objective : float
        L(x) of the selected design when feasible, otherwise its penalty.
    report : PathEvalReport or None
        Evaluation of the selected design at the optimization sampling.
    verified_report : PathEvalReport or None
        Re-evaluation at verify_density_factor times denser sampling.
    n_evaluations : int
    runtime_s : float
    seeds : (S,) int64
    seed_best_x : (S, 3) float64
        Best design per seed. NaN rows for seeds without a feasible design.
    seed_best_objective : (S,) float64
        The objective of that seed's best design.
    seed_feasible : (S,) bool
    baseline_x : (3,) float64 or None
        Declared feasible baseline design, when supplied.
    baseline_objective : float or None
    improvement : float or None
        ``baseline_objective - objective``. Positive means shorter links.
        Negative means the optimizer did worse than the baseline.
    """

    success: bool
    found_feasible: bool
    verified_feasible: bool
    x: np.ndarray
    objective: float
    report: PathEvalReport | None
    verified_report: PathEvalReport | None
    n_evaluations: int
    runtime_s: float
    seeds: np.ndarray
    seed_best_x: np.ndarray
    seed_best_objective: np.ndarray
    seed_feasible: np.ndarray
    baseline_x: np.ndarray | None = None
    baseline_objective: float | None = None
    improvement: float | None = None

"""Headless sampled 2.5D physical-clearance evaluation."""

from __future__ import annotations

from .extended import ExtendedLinkParams
from .leg_types import (
    ClearanceConfig,
    ClearanceReport,
    PhysicalLegGeometry,
    WalkingCycle,
)

__all__ = ["check_physical_clearance"]


def check_physical_clearance(
    params: ExtendedLinkParams,
    cycle: WalkingCycle,
    geometry: PhysicalLegGeometry,
    config: ClearanceConfig | None = None,
) -> ClearanceReport:
    """Check active non-pinned shape pairs and hinge folding angles."""
    raise NotImplementedError("Task 09 implements check_physical_clearance")

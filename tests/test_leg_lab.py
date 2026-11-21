"""The Task 10 lab gates, under the file name of the task sheet.

The gates themselves live in ``test_app_leg_lab.py``. This module re-exports
them together with their fixtures, so the file name of the task sheet runs
green on its own as well.
"""

from __future__ import annotations

from test_app_leg_lab import (  # noqa: F401
    qt_app,
    test_comparison_uses_existing_worker_pattern,
    test_current_optimizer_candidate_imports,
    test_lab_assumptions_and_findings_are_visible,
    test_lab_calls_public_headless_functions,
    test_leg_lab_constructs_offscreen_without_running_comparison,
    test_mounted_witness_plot_uses_public_transform,
    test_not_verified_and_assumptions_are_visible,
    test_unmounted_witness_plot_stays_in_the_chassis_frame,
    test_workspace_wraps_existing_optimizer_offscreen,
    window,
)

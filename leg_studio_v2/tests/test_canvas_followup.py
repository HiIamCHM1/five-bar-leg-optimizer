"""Focused regressions for the full-canvas Design/Motion follow-up."""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from PySide6.QtWidgets import QApplication

from leg_studio_v2.core.packaging import BoundingBox, MotorMount
from leg_studio_v2.core.paths import flat_walk
from leg_studio_v2.core.types import MechanismParams
from leg_studio_v2.ui.canvas import LegCanvas
from leg_studio_v2.ui.theme import plot_font_size


@pytest.fixture(scope="session")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    return QApplication.instance() or QApplication([])


@pytest.fixture
def canvas(qapp):
    widget = LegCanvas()
    widget.resize(900, 600)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.close()
    qapp.processEvents()


def install_design(canvas: LegCanvas, box: BoundingBox) -> None:
    canvas.set_design([flat_walk()], box, MotorMount(), None, None)
    canvas.draw()


def assert_box_fit(canvas: LegCanvas, box: BoundingBox) -> None:
    """The shorter data direction has 5% margins; the other may be larger."""
    x_min, x_max = canvas.ax.get_xlim()
    y_min, y_max = canvas.ax.get_ylim()
    margins = np.array(
        [
            (box.x_min - x_min) / box.width_mm,
            (x_max - box.x_max) / box.width_mm,
            (box.y_min - y_min) / box.height_mm,
            (y_max - box.y_max) / box.height_mm,
        ]
    )
    assert np.all(margins >= 0.049)
    assert np.min(margins) == pytest.approx(0.05, abs=0.015)
    mm_per_pixel_x = (x_max - x_min) / canvas.ax.bbox.width
    mm_per_pixel_y = (y_max - y_min) / canvas.ax.bbox.height
    assert mm_per_pixel_x == pytest.approx(mm_per_pixel_y, rel=0.01)


@pytest.mark.parametrize("size", [(900, 600), (600, 900)])
def test_automatic_fit_has_five_percent_margin_and_equal_scale(canvas, qapp, size):
    box = BoundingBox(width_mm=240.0, height_mm=180.0)
    canvas.resize(*size)
    qapp.processEvents()
    install_design(canvas, box)

    assert_box_fit(canvas, box)
    position = canvas.ax.get_position()
    assert position.width * position.height >= 0.75


def test_reset_view_restores_the_automatic_fit_after_manual_zoom(canvas):
    box = BoundingBox(width_mm=240.0, height_mm=180.0)
    install_design(canvas, box)
    fitted = (canvas.ax.get_xlim(), canvas.ax.get_ylim())

    canvas.ax.set_xlim(30.0, 100.0)
    canvas.ax.set_ylim(40.0, 110.0)
    canvas.draw()
    assert canvas._manually_positioned()
    canvas.reset_view()
    canvas.draw()

    np.testing.assert_allclose(canvas.ax.get_xlim(), fitted[0], atol=1e-7)
    np.testing.assert_allclose(canvas.ax.get_ylim(), fitted[1], atol=1e-7)
    assert not canvas._manually_positioned()


def test_existing_toolbar_home_action_returns_to_current_packaging_fit(canvas, qapp):
    install_design(canvas, BoundingBox(width_mm=240.0, height_mm=180.0))
    toolbar = NavigationToolbar2QT(canvas, canvas)
    canvas.set_toolbar(toolbar)
    larger_box = BoundingBox(width_mm=300.0, height_mm=300.0)
    install_design(canvas, larger_box)

    # The toolbar's original stack entry is the smaller startup design. Home's
    # adapter must fit the current box rather than restoring that stale entry.
    home = next(action for action in toolbar.actions() if action.text() == "Home")
    home.trigger()
    qapp.processEvents()
    canvas.draw()

    assert_box_fit(canvas, larger_box)
    assert not canvas._manually_positioned()


def test_legend_toggle_is_inside_and_does_not_move_axes(canvas):
    install_design(canvas, BoundingBox())
    canvas.draw()
    legend = canvas.ax.get_legend()
    assert legend is not None
    assert legend._get_loc() in (1, 2, 3, 4)
    assert all(text.get_fontsize() < plot_font_size("legend") for text in legend.get_texts())
    assert 0.0 < legend.get_frame().get_alpha() < 1.0
    assert canvas._summary in canvas.ax.texts
    assert canvas._summary not in canvas.figure.texts
    assert canvas._summary.get_transform() == canvas.ax.transAxes

    position = canvas.ax.get_position().bounds
    limits = (canvas.ax.get_xlim(), canvas.ax.get_ylim())
    canvas.set_legend_visible(False)
    canvas.draw()
    assert canvas.ax.get_legend() is legend
    assert not legend.get_visible()
    np.testing.assert_array_equal(canvas.ax.get_position().bounds, position)
    np.testing.assert_array_equal(canvas.ax.get_xlim(), limits[0])
    np.testing.assert_array_equal(canvas.ax.get_ylim(), limits[1])

    canvas.set_legend_visible(True)
    canvas.draw()
    assert canvas.ax.get_legend() is legend
    assert legend.get_visible()
    np.testing.assert_array_equal(canvas.ax.get_position().bounds, position)


def test_dense_legend_and_summary_cards_stay_inside_axes(canvas):
    mount = MotorMount()
    params = MechanismParams(mount.distance, 70.0, 160.0, mount.motor_a, mount.motor_b)
    report = SimpleNamespace(
        reports=(), strictly_feasible=True, rejection_reasons=(), worst_margin=0.125
    )
    canvas.set_design([flat_walk()], BoundingBox(), mount, params, report)
    canvas.draw()
    renderer = canvas.get_renderer()
    axes_bounds = canvas.ax.bbox
    legend_bounds = canvas.ax.get_legend().get_window_extent(renderer)
    summary_bounds = canvas._summary.get_window_extent(renderer)

    for bounds in (legend_bounds, summary_bounds):
        assert bounds.x0 >= axes_bounds.x0 - 1.0
        assert bounds.x1 <= axes_bounds.x1 + 1.0
        assert bounds.y0 >= axes_bounds.y0 - 1.0
        assert bounds.y1 <= axes_bounds.y1 + 1.0
    assert not legend_bounds.overlaps(summary_bounds)
    assert "Robustness & Objective" in canvas._summary.get_text()
    assert 0.0 < canvas._summary.get_bbox_patch().get_alpha() < 1.0


def test_long_overlay_cards_are_excluded_from_constrained_layout(canvas):
    install_design(canvas, BoundingBox())
    position = canvas.ax.get_position().bounds
    limits = (canvas.ax.get_xlim(), canvas.ax.get_ylim())
    canvas._status.set_text(
        "Default design cannot walk this path; showing current candidate and diagnostics"
    )
    canvas._summary.set_text(
        "Robustness & Objective\nFeasibility = INFEASIBLE\nWorst margin = -0.1250"
    )
    canvas.draw()

    np.testing.assert_array_equal(canvas.ax.get_position().bounds, position)
    np.testing.assert_array_equal(canvas.ax.get_xlim(), limits[0])
    np.testing.assert_array_equal(canvas.ax.get_ylim(), limits[1])
    assert not canvas._status.get_in_layout()
    assert not canvas._summary.get_in_layout()
    assert not canvas.ax.get_legend().get_in_layout()
    assert canvas.ax.get_position().width * canvas.ax.get_position().height >= 0.75


def test_resize_refits_only_automatic_view_and_refresh_preserves_manual_view(canvas, qapp):
    box = BoundingBox(width_mm=240.0, height_mm=180.0)
    install_design(canvas, box)
    wide_limits = (canvas.ax.get_xlim(), canvas.ax.get_ylim())

    canvas.resize(600, 900)
    qapp.processEvents()
    canvas.draw()
    assert_box_fit(canvas, box)
    assert not np.allclose(canvas.ax.get_xlim(), wide_limits[0])

    canvas.ax.set_xlim(35.0, 125.0)
    canvas.ax.set_ylim(45.0, 135.0)
    canvas.draw()
    manual = (canvas.ax.get_xlim(), canvas.ax.get_ylim())
    install_design(canvas, box)
    np.testing.assert_allclose(canvas.ax.get_xlim(), manual[0], atol=1e-9)
    np.testing.assert_allclose(canvas.ax.get_ylim(), manual[1], atol=1e-9)

    center = (np.mean(manual[0]), np.mean(manual[1]))
    canvas.resize(900, 600)
    qapp.processEvents()
    canvas.draw()
    resized_manual = (canvas.ax.get_xlim(), canvas.ax.get_ylim())
    np.testing.assert_allclose(
        (np.mean(resized_manual[0]), np.mean(resized_manual[1])), center, atol=1e-7
    )
    assert canvas._manually_positioned()
    install_design(canvas, box)
    np.testing.assert_allclose(canvas.ax.get_xlim(), resized_manual[0], atol=1e-9)
    np.testing.assert_allclose(canvas.ax.get_ylim(), resized_manual[1], atol=1e-9)

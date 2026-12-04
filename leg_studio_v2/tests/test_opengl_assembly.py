"""Context-free tests for the persistent OpenGL assembly scene and its fallback."""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

if os.environ.get("RUN_NATIVE_OPENGL_TESTS") != "1":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest
from PySide6.QtGui import QColor, QSurfaceFormat
from PySide6.QtWidgets import QApplication, QWidget

from leg_studio_v2.core.types import MechanismParams
from leg_studio_v2.engineering.assembly import (
    AssemblyDimensions,
    AssemblyPose,
    build_assembly_geometry,
)
from leg_studio_v2.ui.opengl_assembly import (
    AssemblyView,
    DepthOrderedViewMixin,
    GLItemTypes,
    OpenGLAssemblyBackend,
    dashed_path_points,
    depth_draw_plan,
    fitted_camera,
    mesh_quality,
)
from leg_studio_v2.ui.simulator import AssemblySimulatorPanel, MotorTelemetryPanel
import leg_studio_v2.ui.simulator as simulator_module
from leg_studio_v2.ui.theme import (
    COLORS,
    apply_theme,
    assembly_part_color,
    current_theme,
)


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


class FakeVector:
    def __init__(self, *args):
        values = args[0] if len(args) == 1 and not np.isscalar(args[0]) else args
        self.values = np.asarray(values, dtype=float)

    def x(self):
        return float(self.values[0])

    def y(self):
        return float(self.values[1])

    def z(self):
        return float(self.values[2])


class FakeItem:
    def __init__(self, **kwargs):
        self.opts = dict(kwargs)
        for name, value in kwargs.items():
            setattr(self, name, value)
        self._depth = 0.0
        self._visible = True
        self._id = id(self)
        self.gl_options = None
        self.paint_count = 0

    def setGLOptions(self, options):
        self.gl_options = options

    def setDepthValue(self, value):
        self._depth = float(value)

    def depthValue(self):
        return self._depth

    def parentItem(self):
        return None

    def visible(self):
        return self._visible

    def setData(self, **kwargs):
        self.opts.update(kwargs)
        for name, value in kwargs.items():
            setattr(self, name, value)

    def paint(self):
        self.paint_count += 1


class FakeMeshData:
    def __init__(self, vertexes=None):
        self._vertexes = None
        self.set_calls = []
        self.setVertexes(vertexes, indexed="faces")

    def setVertexes(self, verts=None, indexed=None, resetNormals=True):
        assert indexed == "faces"
        self._vertexes = np.ascontiguousarray(verts, dtype=np.float32)
        self.set_calls.append((indexed, resetNormals))

    def vertexes(self, indexed=None):
        assert indexed == "faces"
        return self._vertexes


class FakeMeshItem(FakeItem):
    def __init__(self, meshdata=None, **kwargs):
        super().__init__(**kwargs)
        self.meshdata = meshdata
        self.color = (1.0, 1.0, 1.0, 1.0)
        self.upload_count = 0

    def setColor(self, color):
        self.color = tuple(color)

    def meshDataChanged(self):
        self.upload_count += 1


class FakeView(QWidget):
    def __init__(self):
        super().__init__()
        self.opts = {
            "center": FakeVector(0.0, 0.0, 0.0),
            "distance": 10.0,
            "fov": 60.0,
            "elevation": 22.0,
            "azimuth": -55.0,
        }
        self.items = []
        self.background = None
        self.update_count = 0
        self.resize(800, 500)

    def addItem(self, item):
        self.items.append(item)

    def removeItem(self, item):
        self.items.remove(item)

    def setCameraPosition(
        self, pos=None, distance=None, elevation=None, azimuth=None, rotation=None
    ):
        if pos is not None:
            self.opts["center"] = pos
        if distance is not None:
            self.opts["distance"] = float(distance)
        if elevation is not None:
            self.opts["elevation"] = float(elevation)
        if azimuth is not None:
            self.opts["azimuth"] = float(azimuth)

    def setBackgroundColor(self, color):
        self.background = color.getRgbF()

    def cameraPosition(self):
        center = self.opts["center"]
        return FakeVector(center.x(), center.y(), center.z() + self.opts["distance"])

    def update(self, *args):
        self.update_count += 1
        super().update(*args)


@pytest.fixture
def backend(qapp):
    return OpenGLAssemblyBackend(
        FakeView(),
        GLItemTypes(
            mesh_data=FakeMeshData,
            mesh=FakeMeshItem,
            line=FakeItem,
            scatter=FakeItem,
            text=FakeItem,
        ),
    )


@pytest.fixture
def assembly(qapp, backend):
    widget = AssemblyView(backend_factory=lambda: backend)
    yield widget
    widget.close()


def geometry_pair():
    params = MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0))
    first = build_assembly_geometry(params)
    pose = AssemblyPose(
        params.base_left,
        params.base_right,
        np.array([105.0, 125.0]),
        np.array([178.0, 118.0]),
        np.array([146.0, 43.0]),
    )
    second = build_assembly_geometry(params, pose)
    path = np.array([[80.0, 35.0], [130.0, 20.0], [205.0, 42.0], [150.0, 58.0]])
    return first, second, path


def assert_rgba(actual, color, alpha=1.0):
    expected = QColor(color).getRgbF()
    assert actual[:3] == pytest.approx(expected[:3])
    assert actual[3] == pytest.approx(alpha)


def test_mesh_and_item_identity_survive_vertex_only_updates(assembly, backend):
    first, second, path = geometry_pair()
    assembly.set_geometry(first, path)
    original_items = dict(backend.mesh_items)
    original_data = dict(backend.mesh_data)
    original_builds = backend.mesh_build_count

    assembly.update_geometry(second)

    assert backend.mesh_build_count == original_builds
    assert set(backend.mesh_items) == set(original_items)
    for name, item in backend.mesh_items.items():
        assert item is original_items[name]
        assert backend.mesh_data[name] is original_data[name]
        assert item.opts["smooth"] is False
        assert item.opts["shader"] == "shaded"
        assert item.opts["computeNormals"] is True
        assert item.opts["drawEdges"] is False
    assert backend.mesh_update_count == 8  # four links + four joint hardware meshes
    assert backend.static_mesh_update_count == 0
    for name in ("hip_back_plate", "hip_front_plate", "motor_a", "motor_b"):
        assert original_items[name].upload_count == 0
    for name in (
        "a_L", "a_R", "b_L", "b_R", "joint_pins", "joint_bearings",
        "joint_spacers", "joint_washers",
    ):
        assert original_items[name].upload_count == 1
    np.testing.assert_allclose(
        backend.mesh_data["a_L"].vertexes(indexed="faces"), second.components["a_L"]
    )

    # Repeating an identical frame performs no vertex upload at all.
    assembly.update_geometry(second)
    assert backend.mesh_update_count == 8


def test_display_cylinders_have_closed_outward_high_segment_caps(assembly, backend):
    first, _second, path = geometry_pair()
    assembly.set_geometry(first, path)
    expected_triangle_counts = {
        "motor_a": 48 * 4,
        "motor_b": 48 * 4,
        "joint_pins": 5 * 24 * 4,
        "joint_bearings": 10 * 24 * 4,
        "joint_spacers": 4 * 24 * 4,  # Right base + extra merge for display only.
        "joint_washers": 1 * 24 * 4,
    }
    for name, expected in expected_triangle_counts.items():
        vertices = backend.mesh_data[name].vertexes(indexed="faces")
        quality = mesh_quality(vertices)
        assert quality["triangles"] == expected
        assert quality["degenerate_triangles"] == 0, name
        assert quality["duplicate_triangles"] == 0, name
        assert quality["boundary_edges"] == 0, name
        assert quality["nonmanifold_edges"] == 0, name
        assert quality["same_direction_edges"] == 0, name
        assert quality["signed_volume_mm3"] > 0.0, name
        normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        z_max = float(vertices[..., 2].max())
        z_min = float(vertices[..., 2].min())
        top_caps = np.all(vertices[..., 2] == z_max, axis=1)
        bottom_caps = np.all(vertices[..., 2] == z_min, axis=1)
        assert np.any(top_caps) and np.all(normals[top_caps, 2] > 0.0), name
        assert np.any(bottom_caps) and np.all(normals[bottom_caps, 2] < 0.0), name


def test_coincident_knees_deduplicate_display_hardware_only(assembly, backend):
    params = MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0))
    knee = np.array([140.0, 180.0])
    pose = AssemblyPose(
        params.base_left,
        params.base_right,
        knee,
        knee.copy(),
        np.array([140.0, 20.0]),
    )
    geometry = build_assembly_geometry(params, pose)
    original_pins = geometry.components["joint_pins"].copy()

    assembly.set_geometry(geometry, np.array([[80.0, 35.0], [140.0, 20.0], [200.0, 35.0]]))

    # The left/right knee pins and spacers now have different physical stack
    # lengths. In this degenerate pose the longer coaxial display cylinder
    # contains the shorter one; engineering/export arrays remain untouched.
    expected = {
        "joint_pins": 4, "joint_bearings": 9,
        "joint_spacers": 3, "joint_washers": 1,
    }
    for name, cylinder_count in expected.items():
        vertices = backend.mesh_data[name].vertexes(indexed="faces")
        assert len(vertices) == cylinder_count * 24 * 4
        quality = mesh_quality(vertices)
        assert quality["duplicate_triangles"] == 0
        assert quality["nonmanifold_edges"] == 0
        assert quality["boundary_edges"] == 0
    np.testing.assert_array_equal(geometry.components["joint_pins"], original_pins)


def test_coplanar_display_ties_use_offsets_without_moving_geometry(assembly, backend):
    first, _second, path = geometry_pair()
    original = {name: triangles.copy() for name, triangles in first.components.items()}
    assembly.set_geometry(first, path)
    expected_offsets = {
        "hip_back_plate": (0.0, 2.0),
        "motor_a": (0.0, 1.0),
        "motor_b": (0.0, 1.0),
        "a_R": (0.0, -1.0),
        "b_R": (0.0, -1.0),
        "joint_spacers": (0.0, 1.0),
        "joint_washers": (0.0, 1.0),
        "joint_bearings": (0.0, -2.0),
        "joint_pins": (0.0, -3.0),
    }
    for name, item in backend.mesh_items.items():
        assert item._assembly_polygon_offset_enabled is (name in expected_offsets)
        assert item._assembly_polygon_offset == expected_offsets.get(name, (0.0, 0.0))
    for name, triangles in first.components.items():
        np.testing.assert_array_equal(triangles, original[name])


def test_missing_joint_item_is_rebuilt_from_raw_not_refined_triangles(assembly, backend):
    first, second, path = geometry_pair()
    assembly.set_geometry(first, path)
    backend._remove_item(backend.mesh_items.pop("joint_pins"))
    backend.mesh_data.pop("joint_pins")
    backend._topology.pop("joint_pins")

    assembly.update_geometry(second)

    assert len(backend.mesh_data["joint_pins"].vertexes(indexed="faces")) == 5 * 24 * 4


def test_only_changed_topology_is_rebuilt(assembly, backend):
    first, second, path = geometry_pair()
    assembly.set_geometry(first, path)
    assembly.update_geometry(second)
    original_items = dict(backend.mesh_items)
    original_builds = backend.mesh_build_count
    components = dict(second.components)
    components["a_L"] = np.concatenate((components["a_L"], components["a_L"][:1]), axis=0)
    changed_topology = replace(second, components=components)

    assembly.update_geometry(changed_topology)

    assert backend.mesh_build_count == original_builds + 1
    assert backend.mesh_items["a_L"] is not original_items["a_L"]
    for name in set(original_items) - {"a_L"}:
        assert backend.mesh_items[name] is original_items[name]


def test_depth_write_configuration_and_opaque_first_draw_order(assembly, backend):
    first, _second, path = geometry_pair()
    assembly.set_geometry(first, path)
    for name, item in backend.mesh_items.items():
        translucent = name.startswith("hip_")
        assert item._assembly_translucent is translucent
        assert item._assembly_depth_write is (not translucent)
        assert item.gl_options == ("translucent" if translucent else "opaque")
    assert backend.ground_item._assembly_translucent
    assert not backend.ground_item._assembly_depth_write
    assert backend.grid_item._assembly_translucent
    assert not backend.path_item._assembly_translucent

    class PaintProbe(DepthOrderedViewMixin):
        pass

    class GLProbe:
        GL_DEPTH_TEST = 1
        GL_TRUE = True
        GL_FALSE = False

        def __init__(self):
            self.calls = []
            self.depth_mask = True

        def glEnable(self, value):
            self.calls.append(("enable", value))

        def glDepthMask(self, value):
            self.depth_mask = value
            self.calls.append(("depth_mask", value))

    probe = PaintProbe()
    probe.default_vao = None
    probe._itemNames = {}
    probe.cameraPosition = lambda: FakeVector(0.0, 0.0, 100.0)
    link = FakeItem()
    link._assembly_name = "link"
    link._assembly_translucent = False
    near_plate = FakeItem()
    near_plate._assembly_name = "near_plate"
    near_plate._assembly_translucent = True
    near_plate._assembly_sort_center = np.array([0.0, 0.0, 90.0])
    near_plate.setDepthValue(-20.0)  # Must not override camera-distance sorting.
    far_plate = FakeItem()
    far_plate._assembly_name = "far_plate"
    far_plate._assembly_translucent = True
    far_plate._assembly_sort_center = np.array([0.0, 0.0, 0.0])
    far_plate.setDepthValue(20.0)
    # Intentionally insert translucent items first to prove painter order is fixed.
    probe.items = [near_plate, link, far_plate]
    gl = GLProbe()
    paint_depth_masks = []
    for drawable in (link, near_plate, far_plate):
        drawable.paint = lambda drawable=drawable: paint_depth_masks.append(
            (drawable._assembly_name, gl.depth_mask)
        )
    probe._draw_ordered_roots(probe.items, False, gl)

    assert paint_depth_masks == [
        ("link", True),
        ("far_plate", False),
        ("near_plate", False),
    ]
    assert probe.last_draw_order == ["link", "far_plate", "near_plate"]
    assert depth_draw_plan(probe.items, probe.cameraPosition()) == [link, far_plate, near_plate]
    assert probe.depth_write_trace == [True, False, True]
    assert gl.calls[-1] == ("depth_mask", True)


def test_paint_exception_restores_depth_and_stops_without_crossing_qt():
    class PaintProbe(DepthOrderedViewMixin):
        pass

    class SignalProbe:
        def __init__(self):
            self.messages = []

        def emit(self, message):
            self.messages.append(message)

    class GLProbe:
        GL_DEPTH_TEST = 1
        GL_TRUE = True
        GL_FALSE = False

        def __init__(self):
            self.depth_masks = []

        def glEnable(self, _value):
            pass

        def glDepthMask(self, value):
            self.depth_masks.append(value)

    probe = PaintProbe()
    probe.context_error = None
    probe.contextFailed = SignalProbe()
    probe.default_vao = None
    probe._itemNames = {}
    probe.cameraPosition = lambda: FakeVector(0.0, 0.0, 100.0)
    failing = FakeItem()
    failing._assembly_name = "broken_old_context_item"
    failing._assembly_translucent = False
    failing.paint = Mock(side_effect=RuntimeError("stale GL context"))
    after = FakeItem()
    after._assembly_name = "must_not_paint"
    after._assembly_translucent = False
    gl = GLProbe()

    probe._draw_ordered_roots([failing, after], False, gl)
    probe._draw_ordered_roots([failing, after], False, gl)

    assert "stale GL context" in probe.context_error
    assert len(probe.contextFailed.messages) == 1
    assert after.paint_count == 0
    assert gl.depth_masks[-1] is True


def test_path_grid_triad_and_marker_are_persistent_features(assembly, backend):
    first, second, path = geometry_pair()
    assembly.set_geometry(first, path)
    path_item = backend.path_item
    foot_item = backend.foot_item
    original_path = np.asarray(path_item.pos).copy()
    assert path_item.mode == "lines"
    assert len(original_path) > 4 and len(original_path) % 2 == 0
    distal_top = first.z_dist + first.dimensions.link_thickness_mm
    assert np.all(original_path[:, 2] > distal_top)
    ground_z = backend.ground_item.meshdata.vertexes(indexed="faces")[..., 2]
    assert np.all(ground_z < np.min(first.triangles[..., 2]))
    assert np.all(backend.grid_item.pos[:, 2] < first.z_prox)
    assert backend.foot_item.pos[0, 2] > distal_top
    assert backend.grid_item.mode == "lines"
    assert len(backend.grid_item.pos) >= 16
    assert {label.text for label in backend.axis_labels.values()} == {
        "X (mm)", "Y (mm)", "Z (mm)"
    }
    for legend in ("Grid: millimetres", "X red", "Y green", "Z blue"):
        assert legend in assembly.caption.text()

    assembly.update_geometry(second)
    assert backend.path_item is path_item
    assert backend.foot_item is foot_item
    np.testing.assert_array_equal(backend.path_item.pos, original_path)
    np.testing.assert_allclose(foot_item.pos[0, :2], second.points["foot"])
    assert foot_item.pos[0, 2] > second.z_dist + second.dimensions.link_thickness_mm


def test_presets_fit_and_resize_do_not_reset_user_camera(assembly, backend, qapp):
    first, _second, path = geometry_pair()
    assembly.set_geometry(first, path)
    backend.view.setCameraPosition(pos=FakeVector(12.0, -8.0, 25.0), distance=345.0)
    backend.view.opts["fov"] = 47.0

    for preset, angles in (
        ("Isometric 3D", (22.0, -55.0)),
        ("Front (X-Y)", (0.0, -90.0)),
        ("Side Z-Stack (Y-Z)", (5.0, 0.0)),
    ):
        before = assembly.camera_params()
        assembly.set_camera(preset)
        after = assembly.camera_params()
        assert (after["elevation"], after["azimuth"]) == angles
        for key in ("center", "distance", "fov"):
            assert after[key] == before[key]

    assembly.set_camera_orbit(31.0, -17.0)
    angles = (31.0, -17.0)
    expected_fit = fitted_camera(
        first, path, aspect=800.0 / 500.0, fov=47.0, elevation=31.0, azimuth=-17.0
    )
    assembly.reset_view()
    fitted = assembly.camera_params()
    assert fitted["center"] == pytest.approx(expected_fit["center"])
    assert fitted["distance"] == pytest.approx(expected_fit["distance"])
    assert (fitted["elevation"], fitted["azimuth"]) == angles
    before_resize = assembly.camera_params()
    assembly.resize(400, 700)
    qapp.processEvents()
    assert assembly.camera_params() == before_resize


def test_camera_survives_many_advance_frame_calls_and_playback(assembly, backend, qapp):
    first, second, path = geometry_pair()
    panel = AssemblySimulatorPanel(assembly_view=assembly)
    assembly.set_geometry(first, path)
    assembly.set_camera_orbit(33.0, -21.0)
    backend.view.setCameraPosition(pos=FakeVector(4.0, 8.0, -3.0), distance=287.0)
    backend.view.opts["fov"] = 52.0
    before = assembly.camera_params()
    panel.params = object()
    panel.path = object()
    panel.path_report = SimpleNamespace(n_samples=100)
    panel.pose_slider.setRange(0, 99)
    panel.refresh_geometry = lambda rebuild=False, force_telemetry=False: assembly.update_geometry(second)

    for _ in range(12):
        panel._advance_frame()
    assert panel.current_frame > 0
    assert assembly.camera_params() == before
    assert panel.simulation_timer.interval() == 33

    panel.play_pause_button.setChecked(True)
    assert panel.simulation_timer.isActive()
    panel.play_pause_button.setChecked(False)
    assert not panel.simulation_timer.isActive()
    assert assembly.camera_params() == before
    panel.close()


def test_update_pose_matches_engineering_builder_for_every_component(assembly, backend):
    first, second, path = geometry_pair()
    assembly.set_geometry(first, path)
    pose = AssemblyPose(
        second.points["motor_a"], second.points["motor_b"],
        second.points["knee_left"], second.points["knee_right"], second.points["foot"],
    )
    original_builds = backend.mesh_build_count

    result = assembly.update_pose(pose)

    assert result is assembly.current_geometry
    assert backend.mesh_build_count == original_builds
    for name, expected in second.components.items():
        np.testing.assert_allclose(result.components[name], expected, rtol=0.0, atol=1e-10)
    for name, expected in second.points.items():
        np.testing.assert_allclose(result.points[name], expected, rtol=0.0, atol=0.0)
    for name in ("hip_back_plate", "hip_front_plate", "motor_a", "motor_b"):
        assert result.components[name] is first.components[name]
    assert result.dimensions == second.dimensions
    assert result.z_prox == second.z_prox and result.z_dist == second.z_dist

    # Returning to the original pose must still use the original reference,
    # not accumulate floating-point transforms from the preceding frame.
    original_pose = AssemblyPose(
        first.points["motor_a"], first.points["motor_b"],
        first.points["knee_left"], first.points["knee_right"], first.points["foot"],
    )
    restored = assembly.update_pose(original_pose)
    for name, expected in first.components.items():
        np.testing.assert_allclose(restored.components[name], expected, rtol=0.0, atol=1e-10)


def test_ordinary_simulator_frames_bypass_engineering_builder(
    assembly, backend, qapp, monkeypatch
):
    first, second, path = geometry_pair()
    params = MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0))
    poses = [AssemblyPose(
        first.points["motor_a"], first.points["motor_b"],
        first.points["knee_left"], first.points["knee_right"], first.points["foot"],
    )]
    moved_pose = AssemblyPose(
        second.points["motor_a"], second.points["motor_b"],
        second.points["knee_left"], second.points["knee_right"], second.points["foot"],
    )
    panel = AssemblySimulatorPanel(assembly_view=assembly)
    panel.params = params
    panel.path = SimpleNamespace(points=path)
    panel.path_report = SimpleNamespace(n_samples=2)
    panel.telemetry_panel.update_frame = Mock()
    monkeypatch.setattr(simulator_module, "pose_from_report", lambda *args: poses[0])
    panel.refresh_geometry(rebuild=True)
    forbidden_builder = Mock(side_effect=AssertionError("ordinary frame rebuilt engineering meshes"))
    monkeypatch.setattr(simulator_module, "build_assembly_geometry", forbidden_builder)

    poses[0] = moved_pose
    panel.current_frame = 1
    panel.refresh_geometry()

    assert forbidden_builder.call_count == 0
    for name, expected in second.components.items():
        np.testing.assert_allclose(
            panel.assembly_view.current_geometry.components[name], expected,
            rtol=0.0, atol=1e-10,
        )
    panel.close()


def test_fallback_presets_geometry_and_retry_never_need_a_context(qapp, backend):
    widget = AssemblyView(backend_factory=lambda: (_ for _ in ()).throw(RuntimeError("no test GL")))
    assert not widget.uses_depth_buffer
    assert "no test GL" in widget.fallback_label.text()
    first, second, path = geometry_pair()
    widget.set_geometry(first, path)
    widget.update_geometry(second)
    widget.set_camera("Front (X-Y)")
    assert widget.camera_params()["elevation"] == 0.0
    assert widget.current_geometry is second

    widget._backend_factory = lambda: backend
    widget.retry_button.click()
    assert widget.uses_depth_buffer
    assert widget.gl_widget is backend.view
    assert set(widget.mesh_items) == set(second.components)
    np.testing.assert_allclose(
        widget.mesh_data["a_L"].vertexes(indexed="faces"), second.components["a_L"]
    )
    widget.clear()
    assert widget.current_geometry is None
    widget.close()


def test_close_suspends_native_updates_and_watchdog(assembly, backend, qapp):
    first, second, path = geometry_pair()
    assembly.set_geometry(first, path)
    assembly.show()
    qapp.processEvents()
    assert assembly.uses_depth_buffer
    assembly.close()
    qapp.processEvents()

    assert not assembly.uses_depth_buffer
    assert assembly.gl_widget is None
    assert backend.view._assembly_suspended
    assert not backend.view.updatesEnabled()
    assert not assembly._context_watchdog_timer.isActive()
    uploads = backend.mesh_update_count
    pose = AssemblyPose(
        second.points["motor_a"], second.points["motor_b"],
        second.points["knee_left"], second.points["knee_right"], second.points["foot"],
    )
    assembly.update_pose(pose)
    assert backend.mesh_update_count == uploads
    assembly.show()
    qapp.processEvents()
    assert assembly.uses_depth_buffer
    np.testing.assert_allclose(
        backend.mesh_data["a_L"].vertexes(indexed="faces"),
        assembly.current_geometry.components["a_L"],
    )
    assembly.close()


def test_new_path_while_hidden_is_rebuilt_on_resume(assembly, backend, qapp):
    first, second, path = geometry_pair()
    assembly.set_geometry(first, path)
    assembly.show()
    qapp.processEvents()
    assembly.close()
    qapp.processEvents()
    new_path = path + np.array([12.0, -7.0])

    assembly.set_geometry(second, new_path)
    assembly.show()
    qapp.processEvents()

    np.testing.assert_allclose(
        backend.path_item.pos,
        dashed_path_points(new_path, float(backend.path_item.pos[0, 2])),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(backend._path_points, new_path)
    assert assembly.uses_depth_buffer
    assembly.close()


def test_visible_context_watchdog_handles_initialize_gl_never_running(assembly, backend, qapp):
    assembly.show()
    qapp.processEvents()
    assert assembly.uses_depth_buffer
    # Directly expire the child timer's callback to avoid a two-second test wait.
    # FakeView intentionally has no context_ready flag, like a failed native view.
    assembly._context_watchdog()
    assert not assembly.uses_depth_buffer
    assert assembly.gl_widget is None
    assert "did not initialize" in assembly.fallback_label.text()
    assert assembly.retry_button.isEnabled()
    assembly.close()


def test_live_retheme_recolors_without_rebuild_or_camera_reset(assembly, backend, qapp):
    first, _second, path = geometry_pair()
    assembly.set_geometry(first, path)
    original_theme = current_theme()
    original_items = dict(backend.mesh_items)
    original_builds = backend.mesh_build_count
    assembly.set_camera_orbit(27.0, -31.0)
    before_camera = assembly.camera_params()
    try:
        apply_theme(qapp, "dark" if original_theme == "light" else "light")
        assembly.retheme()
        for name, item in backend.mesh_items.items():
            assert_rgba(item.color, assembly_part_color(name), 0.36 if name.startswith("hip_") else 1.0)
            assert item is original_items[name]
        assert_rgba(backend.grid_item.color, COLORS.GRID, 0.30)
        assert_rgba(backend.path_item.color, COLORS.ERROR)
        assert_rgba(backend.foot_item.color, COLORS.ERROR)
        assert backend.view.background[:3] == pytest.approx(QColor(COLORS.BASE).getRgbF()[:3])
        assert backend.axis_labels["X"].color.name().lower() == QColor(COLORS.TEXT).name().lower()
        assert backend.mesh_build_count == original_builds
        assert assembly.camera_params() == before_camera
    finally:
        apply_theme(qapp, original_theme)
        assembly.retheme()


def test_telemetry_cursor_and_labels_update_without_waveform_repaint(qapp):
    panel = MotorTelemetryPanel()
    panel.profile = SimpleNamespace(
        time_s=np.array([0.0, 0.1, 0.2]),
        period_s=0.3,
        speed_scale=1.0,
        q_rad=np.zeros((3, 2)),
        rpm=np.ones((3, 2)) * 12.0,
        torque_nm=np.ones((3, 2)) * 0.25,
        direction=np.asarray([["CW", "CCW"]] * 3, dtype=object),
    )
    panel.waveform_canvas.draw_idle = Mock()
    panel.update_frame(1, redraw=False)
    assert panel.waveform_canvas.draw_idle.call_count == 0
    np.testing.assert_allclose(panel.speed_cursor.get_xdata(), [0.1, 0.1])
    assert "12.0 RPM" in panel.motor_a_label.text()
    panel.update_frame(2, redraw=True)
    assert panel.waveform_canvas.draw_idle.call_count == 1
    np.testing.assert_allclose(panel.torque_cursor.get_xdata(), [0.2, 0.2])
    panel.close()


def test_simulator_throttles_waveform_repaints_but_not_slider_updates(
    assembly, backend, qapp, monkeypatch
):
    panel = AssemblySimulatorPanel(assembly_view=assembly)
    params = MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0))
    panel.params = params
    panel.path = SimpleNamespace(points=np.array([[80.0, 35.0], [200.0, 35.0]]))
    panel.telemetry_panel.update_frame = Mock()
    times = iter((10.0, 10.010, 10.020, 10.034, 10.035))
    monkeypatch.setattr(simulator_module.time, "monotonic", lambda: next(times))

    panel.refresh_geometry(rebuild=True)
    panel.refresh_geometry()
    panel.refresh_geometry()
    panel.refresh_geometry()
    panel.refresh_geometry(force_telemetry=True)  # Slider/preset path is immediate.

    assert [call.kwargs["redraw"] for call in panel.telemetry_panel.update_frame.call_args_list] == [
        True, False, False, True, True
    ]
    panel.close()


@pytest.mark.skipif(
    os.environ.get("RUN_NATIVE_OPENGL_TESTS") != "1",
    reason="native OpenGL smoke requires RUN_NATIVE_OPENGL_TESTS=1 and a native Qt session",
)
def test_native_depth_buffer_and_camera_smoke(qapp):
    widget = AssemblyView()
    first, second, path = geometry_pair()
    widget.set_geometry(first, path)
    widget.show()
    qapp.processEvents()
    assert widget.uses_depth_buffer
    assert widget.gl_widget is not None
    assert not widget.grab().isNull()
    assert widget.gl_widget.depth_write_trace == [True, False, True]
    order = widget.gl_widget.last_draw_order
    assert order.index("a_L") < order.index("hip_front_plate")
    assert order.index("a_L") < order.index("path_plane")
    assert order.index("hip_front_plate") > order.index("motor_a")
    widget.set_camera_orbit(29.0, -13.0)
    before = widget.camera_params()
    for _ in range(5):
        widget.update_geometry(second)
    assert widget.camera_params() == before
    widget.close()


@pytest.mark.skipif(
    os.environ.get("RUN_NATIVE_OPENGL_TESTS") != "1",
    reason="native sequential OpenGL lifecycle requires RUN_NATIVE_OPENGL_TESTS=1",
)
def test_native_sequential_light_dark_views_close_cleanly(qapp):
    first, _second, path = geometry_pair()
    original_theme = current_theme()
    try:
        for theme in ("light", "dark"):
            apply_theme(qapp, theme)
            widget = AssemblyView()
            widget.set_geometry(first, path)
            widget.resize(640, 420)
            widget.show()
            qapp.processEvents()
            assert widget.uses_depth_buffer
            assert not widget.grab().isNull()
            native_view = widget.gl_widget
            widget.close()
            qapp.processEvents()
            assert not widget.uses_depth_buffer
            assert native_view._assembly_suspended
            assert not native_view.updatesEnabled()
            widget.deleteLater()
            qapp.processEvents()
    finally:
        apply_theme(qapp, original_theme)


def _native_pixel(view, image, point):
    """Project a world point into the Retina framebuffer's pixel coordinates."""
    width, height = view.width(), view.height()
    projection = np.asarray(
        view.projectionMatrix((0, 0, width, height), (0, 0, width, height)).data(),
        dtype=float,
    ).reshape(4, 4, order="F")
    modelview = np.asarray(view.viewMatrix().data(), dtype=float).reshape(4, 4, order="F")
    clip = projection @ modelview @ np.asarray([*point, 1.0])
    ndc = clip[:2] / clip[3]
    ratio = image.devicePixelRatioF()
    return (
        int(round((ndc[0] + 1.0) * 0.5 * width * ratio)),
        int(round((1.0 - ndc[1]) * 0.5 * height * ratio)),
    )


def _native_frame(qapp, view):
    view.update()
    qapp.processEvents()
    image = view.grabFramebuffer()
    assert not image.isNull()
    return image


def _assert_pair_reverses_with_camera(qapp, widget, upper, lower, point):
    """Compare full-pair pixels with single-mesh references from both cameras."""
    view = widget.gl_widget
    names = {upper, lower}
    for item in view.items:
        item.setVisible(getattr(item, "_assembly_name", "") in names)

    widget.set_camera_orbit(90.0, -90.0)
    widget.reset_view()
    top = _native_frame(qapp, view)
    top_xy = _native_pixel(view, top, point)
    widget.mesh_items[lower].setVisible(False)
    upper_reference = _native_frame(qapp, view)
    assert top.pixelColor(*top_xy).getRgb() == upper_reference.pixelColor(*top_xy).getRgb(), (
        f"+Z overlap must show higher-Z {upper}, not lower-Z {lower}"
    )
    widget.mesh_items[lower].setVisible(True)

    # Keep center/distance/FOV fixed so this is the same projected world overlap.
    widget.set_camera_orbit(-90.0, -90.0)
    bottom = _native_frame(qapp, view)
    bottom_xy = _native_pixel(view, bottom, point)
    widget.mesh_items[upper].setVisible(False)
    lower_reference = _native_frame(qapp, view)
    assert bottom.pixelColor(*bottom_xy).getRgb() == lower_reference.pixelColor(*bottom_xy).getRgb(), (
        f"-Z overlap must show lower-Z {lower}, not higher-Z {upper}"
    )
    widget.mesh_items[upper].setVisible(True)


@pytest.mark.skipif(
    os.environ.get("RUN_NATIVE_OPENGL_TESTS") != "1",
    reason="native OpenGL pixel occlusion requires RUN_NATIVE_OPENGL_TESTS=1",
)
def test_native_depth_format_and_opaque_mesh_options(qapp):
    from OpenGL import GL

    widget = AssemblyView()
    widget.resize(480, 320)
    widget.show()
    qapp.processEvents()
    assert widget.uses_depth_buffer, widget.backend_error
    view = widget.gl_widget
    view.makeCurrent()
    assert QSurfaceFormat.defaultFormat().depthBufferSize() >= 16
    assert view.format().depthBufferSize() >= 16
    assert int(GL.glGetIntegerv(GL.GL_DEPTH_BITS)) >= 16

    first, _second, path = geometry_pair()
    widget.set_geometry(first, path)
    widget.reset_view()
    _native_frame(qapp, view)
    initial_clear_count = view.depth_clear_count
    assert initial_clear_count >= 1
    assert view.gl_diagnostics["depth_clear_each_frame"] is True
    assert view.gl_diagnostics["observed_depth_clears"] == initial_clear_count
    assert view.gl_diagnostics["depth_write_during_clear"] is True
    assert view.gl_diagnostics["depth_clear_mask"] & GL.GL_DEPTH_BUFFER_BIT
    near, far = view.clip_planes
    assert 0.01 <= near <= 1.0
    assert far >= 10.0 * view._assembly_scene_diameter
    assert far / near < 10000.0
    old_far = far
    view.setCameraPosition(distance=view.opts["distance"] * 1.2)
    _native_frame(qapp, view)
    assert view.depth_clear_count > initial_clear_count
    assert view.clip_planes[1] > old_far
    view._assembly_trace_next_frame = True
    _native_frame(qapp, view)
    for name in ("hip_back_plate", "hip_front_plate", "path_plane", "millimetre_grid"):
        assert view.startup_draw_states[name]["depth_test"] is True, name
        assert view.startup_draw_states[name]["depth_write"] is False, name
    for name in (
        "a_L", "a_R", "b_L", "b_R", "motor_a", "motor_b",
        "joint_pins", "joint_bearings", "joint_spacers", "joint_washers",
    ):
        assert view.startup_draw_states[name]["depth_test"] is True, name
        assert view.startup_draw_states[name]["depth_write"] is True, name
    assert all(state["depth_test"] for state in view.startup_draw_states.values())
    for axis in ("x", "y", "z"):
        label_state = view.startup_draw_states[f"axis_{axis}_label"]
        assert label_state["screen_space_overlay"] is True
    assert not view.startup_draw_states["hip_front_plate"]["screen_space_overlay"]
    qapp.processEvents()
    for name, item in widget.mesh_items.items():
        if name.startswith("hip_"):
            continue
        options = item._GLGraphicsItem__glOpts
        assert options[GL.GL_DEPTH_TEST] is True, name
        assert options[GL.GL_BLEND] is False, name
        assert item._assembly_depth_write is True, name
        assert item.opts["color"][3] == pytest.approx(1.0), name
        vertices = widget.mesh_data[name].vertexes(indexed="faces")
        expected_normals = np.cross(
            vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
        )
        computed_normals = widget.mesh_data[name].faceNormals()
        assert np.all(np.isfinite(computed_normals)), name
        np.testing.assert_array_equal(computed_normals, expected_normals)
    widget.close()
    qapp.processEvents()


@pytest.mark.skipif(
    os.environ.get("RUN_NATIVE_OPENGL_TESTS") != "1",
    reason="native OpenGL pixel occlusion requires RUN_NATIVE_OPENGL_TESTS=1",
)
def test_native_overlap_pixels_reverse_from_top_and_bottom(qapp):
    params = MechanismParams(120.0, 70.0, 160.0, (80.0, 180.0), (200.0, 180.0))
    geometry = build_assembly_geometry(
        params,
        dimensions=AssemblyDimensions(link_thickness_mm=1.0, spacer_gap_mm=5.0),
    )
    path = np.array([[80.0, 35.0], [130.0, 20.0], [205.0, 42.0], [150.0, 58.0]])
    widget = AssemblyView()
    widget.resize(640, 480)
    widget.set_geometry(geometry, path)
    widget.show()
    qapp.processEvents()
    assert widget.uses_depth_buffer, widget.backend_error

    try:
        for proximal, distal, joint in (
            ("a_R", "b_R", "knee_right"),
            ("a_L", "b_L", "knee_left"),
        ):
            knee = geometry.points[joint]
            point = (
                float(knee[0]),
                float(knee[1] + 7.0),
                float(geometry.components[distal][..., 2].max()),
            )
            _assert_pair_reverses_with_camera(qapp, widget, distal, proximal, point)

        foot = geometry.points["foot"]
        foot_overlap = (
            float(foot[0]),
            float(foot[1] + 7.0),
            float(geometry.components["b_R"][..., 2].max()),
        )
        _assert_pair_reverses_with_camera(qapp, widget, "b_R", "b_L", foot_overlap)

        motor = geometry.points["motor_b"]
        motor_overlap = (
            float(motor[0]),
            float(motor[1] + 7.0),
            float(geometry.components["a_R"][..., 2].max()),
        )
        _assert_pair_reverses_with_camera(qapp, widget, "a_R", "motor_b", motor_overlap)
    finally:
        widget.close()
        qapp.processEvents()

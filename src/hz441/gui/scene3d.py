"""A pygfx 3D scene as a Qt widget, with what panels need around it (used by the Map panel).

- On-demand canvas, renderer, perspective camera with Z up, camera controls (`Turning`, also used by the 3D views and the 3D surface): left-drag rotates as a trackball (the
  default) or orbits with Z up, one choice for all scenes (`rotation`, `set_rotation`, View menu).
- `cameraMoved` after a frame drawn from a new view (orbit, zoom, resize).
- Pointer events turned into Qt signals: `hovered(pick_info | None)`, `clicked(pick_info, modifiers)`
  (a press and release without moving), `doubleClicked(pick_info)`.
- Ctrl+drag draws a rectangle on an overlay (the camera stays still) and emits `rectPicked(QRectF)`
  in canvas pixels; `project(points)` gives points' canvas pixels, to test which fall inside.
- Camera presets: `home(radius)`, `look_along(axis)`; `save_image`; `close()` stops the draw scheduler
  (call it before the widget is deleted).
- Text: `set_labels([Label, ...])`, painted by Qt over each frame (`labels3d.py`).
"""

from __future__ import annotations

import weakref

import numpy as np
import pygfx as gfx
import pylinalg as la
from PySide6.QtCore import QRectF, QSettings, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .labels3d import Label, LabelCanvas, image_with_labels
from .labels3d import project as project_points

BACKGROUND = "#121216"


def add_lights(scene: gfx.Scene, camera: gfx.Camera) -> None:
    """Lights for the shaded surfaces (Phong materials; points and lines are unlit): a soft
    ambient, a headlight (attached to the camera, it shines along the view, so faces brighten as
    they turn towards the viewer) and a fixed light from above, so a relief reads from any side."""
    scene.add(gfx.AmbientLight("#ffffff", 0.55))
    camera.add(gfx.DirectionalLight("#ffffff", 1.6))
    scene.add(camera)                       # the headlight moves with it
    top = gfx.DirectionalLight("#ffffff", 0.9)
    top.local.position = (0.4, -0.6, 1.0)
    scene.add(top)


def perspective_camera(fov: float) -> gfx.PerspectiveCamera:
    """A Z-up perspective camera for our scenes, which span a few units. pygfx derives the clip
    planes from a default scene size of about 100, which puts the near plane ~2 units from the
    camera and cuts the scene when orbiting or zooming close; these planes suit scenes of 1-10 (the
    32-bit depth buffer keeps ample precision with them)."""
    camera = gfx.PerspectiveCamera(fov, 16 / 9, depth_range=(0.02, 1000.0))
    camera.world.reference_up = (0, 0, 1)
    return camera


ROTATIONS = {"trackball": "&Trackball (turns freely)", "orbit": "&Orbit (Z stays up)"}
ROTATION_KEY = "view/rotation3d"
_turnings: "weakref.WeakSet[Turning]" = weakref.WeakSet()


def rotation() -> str:
    """How left-drag turns the 3D scenes: "trackball" (the default) or "orbit"."""
    mode = QSettings().value(ROTATION_KEY, "trackball")
    return mode if mode in ROTATIONS else "trackball"


def set_rotation(mode: str) -> None:
    """Remember `mode` and switch every open 3D scene to it."""
    QSettings().setValue(ROTATION_KEY, mode)
    for turning in list(_turnings):
        turning.use(mode)


class _Trackball(gfx.TrackballController):
    """pygfx's trackball, turning about the target. pygfx 0.18 ignores a set target when the
    trackball rotates: it pivots about a point in front of the camera at a distance worked out
    from the frustum's size, far from the centre of our small scenes, so the scene swings away.

    A drag of (dx, dy) radians turns the camera by q = q_y q_x in its own frame (about its up and
    right axes), so its rotation goes from R1 to R2 = R1 q. The target stays put on screen when
    the camera-to-target vector turns with it: p2 = c - (R2 R1^-1)(c - p1)."""

    def _update_rotate(self, delta):
        if self._custom_target is None:
            return super()._update_rotate(delta)
        dx, dy = delta
        state = self._get_camera_state()
        rot1, pos1 = state["rotation"], state["position"]
        turn = la.quat_mul(la.quat_from_axis_angle((0, 1, 0), -dx), la.quat_from_axis_angle((1, 0, 0), -dy))
        rot2 = la.quat_mul(rot1, turn)
        world = la.quat_mul(rot2, la.quat_inv(rot1))
        centre = self._custom_target
        pos2 = centre - la.vec_transform_quat(centre - pos1, world)
        self._set_camera_state({"position": pos2, "rotation": rot2})


def _controller(kind, camera: gfx.Camera, renderer: gfx.Renderer, target):
    controller = kind(camera, register_events=renderer, target=target)
    # Quick zoom towards the pointer on the middle button: pygfx puts it on the back button only,
    # which many mice lack.
    controller.controls["mouse3"] = controller.controls["mouse4"]
    return controller


class Turning:
    """The camera controls of one 3D scene: right-drag pan, wheel zoom, Alt+wheel field of view,
    middle-drag quick zoom, and left-drag rotation in one of two ways (`ROTATIONS`), switched for
    all scenes at once by `set_rotation`:

    - trackball: the drag turns the scene about the screen's axes, so it can be rolled over and
      looked at from any side, upside down included;
    - orbit: the drag turns it about the up axis and tilts it, short of the poles; Z stays up.

    The two controllers (pygfx's orbit, our `_Trackball`) both sit on the camera, only the chosen
    one enabled. Switching passes the target over; switching to orbit also levels the camera again
    (Z up)."""

    def __init__(self, camera: gfx.Camera, renderer: gfx.Renderer, target):
        self.camera = camera
        self.renderer = renderer
        self._all = {"trackball": _controller(_Trackball, camera, renderer, target),
                     "orbit": _controller(gfx.OrbitController, camera, renderer, target)}
        self.mode = ""
        self.use(rotation())
        _turnings.add(self)

    @property
    def active(self) -> gfx.OrbitController:
        return self._all[self.mode]

    @property
    def target(self):
        return self.active.target

    @target.setter
    def target(self, value) -> None:
        for controller in self._all.values():
            controller.target = value

    def use(self, mode: str) -> None:
        if mode == self.mode or mode not in self._all:
            return
        target = tuple(self.active.target) if self.mode else None
        for name, controller in self._all.items():
            controller.enabled = name == mode
        self.mode = mode
        if target is not None:
            self.target = target
            if mode == "orbit":
                self.camera.look_at(target)          # roll left by the trackball goes
                self.renderer.request_draw()


CLICK_SLOP = 4          # pixels a press may move and still count as a click


class Scene3D(QWidget):
    hovered = Signal(object)            # pick_info dict, or None when over nothing
    clicked = Signal(object, object)    # pick_info, modifiers (tuple of "Shift", "Control"…)
    doubleClicked = Signal(object)      # pick_info
    rectPicked = Signal(object)         # QRectF in canvas pixels (logical)
    cameraMoved = Signal()              # the view changed since the last frame (emitted after drawing it)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = LabelCanvas(self, update_mode="ondemand", vsync=True)
        self.renderer = gfx.WgpuRenderer(self.canvas)
        self.scene = gfx.Scene()
        self.scene.add(gfx.Background.from_color(BACKGROUND))
        self.camera = perspective_camera(40)
        self.camera.local.position = (3.2, -3.6, 2.4)
        self.camera.look_at((0, 0, 0))
        add_lights(self.scene, self.camera)
        self.canvas.camera = self.camera
        self.controller = Turning(self.camera, self.renderer, (0, 0, 0))

        # Overlay in screen pixels (origin bottom-left) for the picking rectangle.
        self.overlay = gfx.Scene()
        self.overlay_camera = gfx.ScreenCoordsCamera()
        self.band = gfx.Line(gfx.Geometry(positions=np.zeros((5, 3), np.float32)),
                             gfx.LineMaterial(thickness=1.5, color="#ffffff"))
        self.band.visible = False
        self.overlay.add(self.band)

        self._down: tuple[float, float] | None = None
        self._last_view = None
        self._rect_from: tuple[float, float] | None = None
        self.canvas.request_draw(self._draw)
        self.renderer.add_event_handler(self._on_pointer, "pointer_down", "pointer_up", "pointer_move",
                                        "double_click")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

    # --- drawing ------------------------------------------------------------------------

    def _draw(self) -> None:
        self.renderer.render(self.scene, self.camera, flush=False)
        self.renderer.render(self.overlay, self.overlay_camera)
        view = (np.asarray(self.camera.camera_matrix).tobytes(), tuple(self.canvas.get_logical_size()))
        if view != self._last_view:
            self._last_view = view
            self.cameraMoved.emit()

    def request_draw(self) -> None:
        self.canvas.request_draw()

    def home(self, radius: float = 1.0) -> None:
        """Look at the origin from the default direction, far enough to see a sphere of `radius`."""
        d = np.array([0.6, -0.68, 0.42])
        self.camera.world.reference_up = (0, 0, 1)
        self.camera.local.position = tuple(d / np.linalg.norm(d) * 2.9 * radius)
        self.camera.look_at((0, 0, 0))
        self.controller.target = (0, 0, 0)
        self.request_draw()

    def look_along(self, axis: int, radius: float = 1.0) -> None:
        """Look straight down axis 0, 1 or 2 (towards negative values), the others on screen."""
        pos = np.zeros(3)
        pos[axis] = 2.9 * radius
        self.camera.world.reference_up = (0, 0, 1) if axis != 2 else (0, 1, 0)
        self.camera.local.position = tuple(pos)
        self.camera.look_at((0, 0, 0))
        self.controller.target = (0, 0, 0)
        self.request_draw()

    def project(self, points: np.ndarray) -> np.ndarray:
        """(n, 3) world points → (n, 2) canvas pixels (logical, origin top-left); NaN behind the camera."""
        w, h = self.canvas.get_logical_size()
        return project_points(self.camera, points, w, h)

    def set_labels(self, labels: list[Label]) -> None:
        """The text shown with the scene (replaces the previous labels)."""
        self.canvas.set_labels(labels)

    def save_image(self, path: str) -> bool:
        self._draw()
        return image_with_labels(self.canvas, self.renderer.snapshot()[:, :, :4]).save(path)

    def close_canvas(self) -> None:
        """Stop the draw scheduler; call before the widget is deleted."""
        self.canvas.close()

    # --- pointer ------------------------------------------------------------------------

    def _set_band(self, x0: float, y0: float, x1: float, y1: float) -> None:
        h = self.canvas.get_logical_size()[1]
        ys = (h - y0, h - y1)
        pts = np.array([[x0, ys[0], 0], [x1, ys[0], 0], [x1, ys[1], 0], [x0, ys[1], 0], [x0, ys[0], 0]],
                       np.float32)
        self.band.geometry.positions.data[:] = pts
        self.band.geometry.positions.update_full()
        self.band.visible = True
        self.request_draw()

    def _on_pointer(self, event) -> None:
        mods = tuple(getattr(event, "modifiers", ()) or ())
        info = getattr(event, "pick_info", None) or {}
        if event.type == "double_click":
            self.doubleClicked.emit(info)
            return
        if event.type == "pointer_down" and event.button == 1:
            self._down = (event.x, event.y)
            if "Control" in mods:
                self._rect_from = (event.x, event.y)
                self.controller.enabled = False
        elif event.type == "pointer_move" and self._rect_from is not None:
            self._set_band(*self._rect_from, event.x, event.y)
        elif event.type == "pointer_up" and event.button == 1:
            if self._rect_from is not None:
                x0, y0 = self._rect_from
                self._rect_from = None
                self.band.visible = False
                self.controller.enabled = True
                self.request_draw()
                if abs(event.x - x0) > CLICK_SLOP or abs(event.y - y0) > CLICK_SLOP:
                    self._down = None
                    self.rectPicked.emit(QRectF(min(x0, event.x), min(y0, event.y),
                                                abs(event.x - x0), abs(event.y - y0)))
                    return
            if self._down is not None:
                dx, dy = event.x - self._down[0], event.y - self._down[1]
                self._down = None
                if dx * dx + dy * dy <= CLICK_SLOP ** 2:
                    self.clicked.emit(info, mods)
        elif event.type == "pointer_move" and not event.buttons:
            self.hovered.emit(info or None)

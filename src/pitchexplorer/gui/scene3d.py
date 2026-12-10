"""A pygfx 3D scene as a Qt widget, with what panels need around it (used by the Map panel).

- On-demand canvas, renderer, perspective camera with Z up, orbit controller (`orbit_controller`,
  also used by the 3D views and the 3D surface).
- Pointer events turned into Qt signals: `hovered(pick_info | None)`, `clicked(pick_info, modifiers)`
  (a press and release without moving), `doubleClicked(pick_info)`.
- Ctrl+drag draws a rectangle on an overlay (the camera stays still) and emits `rectPicked(QRectF)`
  in canvas pixels; `project(points)` gives points' canvas pixels, to test which fall inside.
- Camera presets: `home(radius)`, `look_along(axis)`; `save_image`; `close()` stops the draw scheduler
  (call it before the widget is deleted).
"""

from __future__ import annotations

import numpy as np
import pygfx as gfx
from PySide6.QtCore import QRectF, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget
from rendercanvas.qt import QRenderWidget

BACKGROUND = "#121216"


def orbit_controller(camera: gfx.Camera, renderer: gfx.Renderer, target) -> gfx.OrbitController:
    """pygfx's orbit controller (left-drag orbit, right-drag pan, wheel zoom, Alt+wheel field of
    view), with quick zoom towards the pointer on the middle button: pygfx puts it on the back
    button only, which many mice lack."""
    controller = gfx.OrbitController(camera, register_events=renderer, target=target)
    controller.controls["mouse3"] = controller.controls["mouse4"]
    return controller
CLICK_SLOP = 4          # pixels a press may move and still count as a click


class Scene3D(QWidget):
    hovered = Signal(object)            # pick_info dict, or None when over nothing
    clicked = Signal(object, object)    # pick_info, modifiers (tuple of "Shift", "Control"…)
    doubleClicked = Signal(object)      # pick_info
    rectPicked = Signal(object)         # QRectF in canvas pixels (logical)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = QRenderWidget(self, update_mode="ondemand", vsync=True)
        self.renderer = gfx.WgpuRenderer(self.canvas)
        self.scene = gfx.Scene()
        self.scene.add(gfx.Background.from_color(BACKGROUND))
        self.camera = gfx.PerspectiveCamera(40, 16 / 9)
        self.camera.world.reference_up = (0, 0, 1)
        self.camera.local.position = (3.2, -3.6, 2.4)
        self.camera.look_at((0, 0, 0))
        self.controller = orbit_controller(self.camera, self.renderer, (0, 0, 0))

        # Overlay in screen pixels (origin bottom-left) for the picking rectangle.
        self.overlay = gfx.Scene()
        self.overlay_camera = gfx.ScreenCoordsCamera()
        self.band = gfx.Line(gfx.Geometry(positions=np.zeros((5, 3), np.float32)),
                             gfx.LineMaterial(thickness=1.5, color="#ffffff"))
        self.band.visible = False
        self.overlay.add(self.band)

        self._down: tuple[float, float] | None = None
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
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        hom = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(self.camera.camera_matrix).T
        with np.errstate(divide="ignore", invalid="ignore"):
            ndc = hom[:, :2] / hom[:, 3:4]
        out = np.column_stack([(ndc[:, 0] + 1) / 2 * w, (1 - ndc[:, 1]) / 2 * h])
        out[hom[:, 3] <= 0] = np.nan
        return out

    def save_image(self, path: str) -> bool:
        from PySide6.QtGui import QImage

        self._draw()
        rgba = np.ascontiguousarray(self.renderer.snapshot()[:, :, :4])
        h, w = rgba.shape[:2]
        return QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy().save(path)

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

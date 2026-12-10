"""Text labels for the pygfx views, painted by Qt over the rendered frame.

pygfx's screen-space text draws nothing on wgpu's OpenGL backend (used when no Vulkan driver is
installed), so labels are painted with QPainter instead: rendercanvas's Qt widget presents each
frame as a bitmap in `paintEvent`, and `LabelCanvas` paints the labels right after it, so they
follow the camera frame by frame on every backend. Saved images get them through `paint_labels`.

Labels have a priority (higher first) and may be `optional`: an optional label that would overlap
one already painted is left out, so thousands of song names stay readable instead of piling up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter
from rendercanvas.qt import QRenderWidget

MAX_PAINTED = 400        # labels painted at most (more cannot be read anyway)
CELL = 32                # grid cell (px) for overlap tests
GAP = 3.0                # px between a point and a label anchored beside it


@dataclass
class Label:
    pos: tuple[float, float, float]     # world position
    text: str
    color: str = "#c8c8d0"
    size: float = 11.0                  # pixel size of the font
    anchor: str = "bottom-left"         # "<top|middle|bottom>-<left|center|right>": which side touches pos
    priority: int = 0                   # higher first
    optional: bool = False              # left out if it would overlap a label painted before it


class _Prepared:
    """Labels sorted by priority, with their positions, colours, fonts and sizes ready for painting."""

    def __init__(self, labels: list[Label]):
        order = sorted(range(len(labels)), key=lambda i: -labels[i].priority)
        self.labels = [labels[i] for i in order]
        self.pos = np.array([lb.pos for lb in self.labels], float).reshape(-1, 3)
        self.fonts: dict[float, QFont] = {}
        self.colors: dict[str, QColor] = {}
        self.boxes = np.zeros((len(self.labels), 4))   # dx, dy (top-left from the anchor point), w, h
        self.ascent = np.zeros(len(self.labels))
        for k, lb in enumerate(self.labels):
            font = self.fonts.get(lb.size)
            if font is None:
                font = self.fonts[lb.size] = QFont()
                font.setPixelSize(max(1, round(lb.size)))
            self.colors.setdefault(lb.color, QColor(lb.color))
            fm = QFontMetricsF(font)
            w, h = fm.horizontalAdvance(lb.text), fm.height()
            v, _, hz = lb.anchor.partition("-")
            dx = {"left": GAP, "center": -w / 2, "right": -w - GAP}.get(hz, -w / 2)
            dy = {"top": 0.0, "middle": -h / 2, "bottom": -h}.get(v, -h / 2)
            self.boxes[k] = (dx, dy, w, h)
            self.ascent[k] = fm.ascent()


def project(camera, points: np.ndarray, w: float, h: float) -> np.ndarray:
    """World points (n, 3) → logical pixels (n, 2), origin top-left; NaN where the point is clipped
    by the near plane (or behind the camera), so a label disappears with what it labels."""
    pts = np.asarray(points, float).reshape(-1, 3)
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(camera.camera_matrix).T
    with np.errstate(divide="ignore", invalid="ignore"):
        ndc = hom[:, :2] / hom[:, 3:4]
    out = np.column_stack([(ndc[:, 0] + 1) / 2 * w, (1 - ndc[:, 1]) / 2 * h])
    out[hom[:, 3] < max(getattr(camera, "near", 0.0), 1e-9)] = np.nan     # w: distance along the view
    return out


def paint_labels(painter: QPainter, prepared: _Prepared, screen: np.ndarray, w: float, h: float) -> None:
    """Paint prepared labels at their screen positions (logical pixels), leaving out optional ones that
    would overlap a label already painted, and any whose anchor is off screen or behind the camera."""
    grid: dict[tuple[int, int], list[QRectF]] = {}
    painted = 0
    font = None
    for k, lb in enumerate(prepared.labels):
        x, y = screen[k]
        if not (np.isfinite(x) and np.isfinite(y)) or not (0 <= x <= w and 0 <= y <= h):
            continue
        dx, dy, bw, bh = prepared.boxes[k]
        rect = QRectF(x + dx, y + dy, bw, bh)
        cells = [(cx, cy) for cx in range(int(rect.left() // CELL), int(rect.right() // CELL) + 1)
                 for cy in range(int(rect.top() // CELL), int(rect.bottom() // CELL) + 1)]
        if lb.optional:
            if painted >= MAX_PAINTED:
                continue
            tight = rect.adjusted(1, 2, -1, -2)
            if any(tight.intersects(r) for c in cells for r in grid.get(c, ())):
                continue
        for c in cells:
            grid.setdefault(c, []).append(rect)
        f = prepared.fonts[lb.size]
        if f is not font:
            painter.setFont(f)
            font = f
        painter.setPen(prepared.colors[lb.color])
        painter.drawText(rect.left(), rect.top() + prepared.ascent[k], lb.text)
        painted += 1


class LabelCanvas(QRenderWidget):
    """A rendercanvas Qt widget that paints `Label`s over every frame (see the module docstring)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.camera = None
        self._prepared = _Prepared([])

    def set_labels(self, labels: list[Label]) -> None:
        self._prepared = _Prepared(labels)
        self.update()

    def paint_onto(self, painter: QPainter, w: float, h: float) -> None:
        """Paint the labels with `painter` on a surface of logical size w × h (e.g. a saved image)."""
        if self.camera is None or not len(self._prepared.labels):
            return
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        paint_labels(painter, self._prepared, project(self.camera, self._prepared.pos, w, h), w, h)

    def paintEvent(self, event):  # noqa: N802 - Qt API
        super().paintEvent(event)
        if getattr(self, "_present_to_screen", False):     # a native surface cannot be painted on
            return
        painter = QPainter(self)
        self.paint_onto(painter, self.width(), self.height())
        painter.end()


def image_with_labels(canvas: LabelCanvas, rgba: np.ndarray):
    """A QImage of a rendered frame (physical pixels) with the canvas's labels painted on it."""
    from PySide6.QtGui import QImage

    h, w = rgba.shape[:2]
    image = QImage(np.ascontiguousarray(rgba).data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
    lw, lh = canvas.width() or w, canvas.height() or h
    painter = QPainter(image)
    painter.scale(w / lw, h / lh)
    canvas.paint_onto(painter, lw, lh)
    painter.end()
    return image

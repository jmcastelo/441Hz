"""A song against itself (`song_squares`) as a small picture (`MatrixView`), to stand beside other pictures: time goes across and
down, without axes. The playhead is a line in both directions; under the mouse are the two moments, and what the square says of
them. A click plays the moment across, a double-click plays on from there, as in the Song panel."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QTimer
from PySide6.QtGui import QImage, QPaintEngine, QPainter, QPen

from .portrait_view import BACKGROUND, HAND, PortraitView
from .song_squares import Square, clock

EDGE = 4.0                      # pixels round the square
FEWEST, MOST = 50, 1200         # points a side
FINE = 2.0                      # points for a pixel in a drawing, which has no pixels of its own
SETTLE_MS = 80                  # after another size, before it is worked out anew
NEAR, FARTHEST = 2.0, 8         # what is so many pixels away is still under the mouse, but no farther than so many beats


def as_qimage(points: np.ndarray) -> QImage:
    """An image from (k, k, 3) uint8, the first axis across."""
    rgb = np.ascontiguousarray(points.transpose(1, 0, 2))
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format.Format_RGB888).copy()


class MatrixView(PortraitView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.square: Square | None = None
        self.track_id = -1
        self._painting = False                              # on the screen: there the last image does while the size is changing
        self._image: tuple[int, QImage] | None = None       # (points asked for, the image), as last drawn on the screen
        self._settled = QTimer(self, singleShot=True, interval=SETTLE_MS)
        self._settled.timeout.connect(self._sharpen)

    @property
    def drawn(self):
        return self.square

    def set_square(self, square: Square | None, track_id: int = -1, title: str = "", message: str = "No song") -> None:
        self.square, self.track_id, self.title, self.message = square, track_id, title, message
        self._image = None
        self._redraw()

    # --- drawing ---

    def _place(self, w: float, h: float) -> QRectF:
        """Where the square is, in whole pixels."""
        top = self.headroom()
        side = float(int(max(10.0, min(w, h - top) - 2 * EDGE)))
        return QRectF(int((w - side) / 2), int(top + (h - top - side) / 2), side, side)

    def render(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        if self.square is None:
            self._paint_message(p, w, h)
            return
        place, engine = self._place(w, h), p.paintEngine()
        vector = engine is not None and engine.type() == QPaintEngine.Type.SVG
        bins = int(np.clip(round(place.width() * (FINE if vector else p.deviceTransform().m11())), FEWEST, MOST))
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        p.drawImage(place, self._points(bins, self._painting))
        p.restore()
        self._paint_title(p, w)

    def _points(self, bins: int, screen: bool) -> QImage:
        if screen and self._image is not None and self._image[0] != bins:
            self._settled.start()
            return self._image[1]
        if self._image is not None and self._image[0] == bins:
            return self._image[1]
        image = as_qimage(self.square.image(bins))
        if screen:
            self._image = bins, image
        return image

    def _sharpen(self) -> None:
        self._image = None
        self._redraw()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._painting = True
        super().paintEvent(event)
        self._painting = False

    def _paint_playhead(self, p: QPainter, _cx: float, _cy: float, _radius: float) -> None:
        if self.square is None:
            return
        place = self._place(self.width(), self.height())
        at = float(np.clip(self.playhead / self.square.beats.duration, 0, 1)) * place.width()
        p.setPen(QPen(HAND, 1.0))
        p.drawLine(QPointF(place.left() + at, place.top()), QPointF(place.left() + at, place.bottom()))
        p.drawLine(QPointF(place.left(), place.top() + at), QPointF(place.right(), place.top() + at))

    # --- the mouse ---

    def _seconds(self, x: float, y: float) -> tuple[float, float] | None:
        """The two moments at (x, y)."""
        place = self._place(self.width(), self.height())
        if self.square is None or not place.contains(x, y):
            return None
        scale = self.square.beats.duration / place.width()
        return (x - place.left()) * scale, (y - place.top()) * scale

    def beat_under(self, x: float, y: float) -> int | None:
        """The beat across."""
        at = self._seconds(x, y)
        return None if at is None else self.square.beats.at(at[0])

    def text_under(self, x: float, y: float, b: int) -> str:
        beats, (across, down) = self.square.beats, self._seconds(x, y)
        pixel = beats.duration / self._place(self.width(), self.height()).width()
        reach = int(np.clip(round(NEAR * pixel * len(beats.times) / beats.duration), 1, FARTHEST))
        said = self.square.says(b, beats.at(down), reach)
        return f"{clock(across)} across, {clock(down)} down" + (f"\n{said}" if said else "")

    def beat_span(self, b: int) -> tuple[int, float, float]:
        beats = self.square.beats
        return self.track_id, float(beats.times[b]), float(beats.ends[b] - beats.times[b])

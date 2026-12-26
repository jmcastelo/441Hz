"""A `song_shape.SongShape` as a small picture, to stand beside others: the river, question and answer, the painted score. Time goes
from left to right, without an axis; the playhead is a line. Under the mouse are the moment and what the shape says of it. A click plays
that moment, a double-click plays on from there."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QPainter, QPen

from .portrait_view import BACKGROUND, HAND, PortraitView
from .song_shape import SongShape
from .song_squares import clock

EDGE = 4.0              # pixels round it


class ShapeView(PortraitView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.shape: SongShape | None = None
        self.track_id = -1

    @property
    def drawn(self):
        return self.shape

    def set_shape(self, shape: SongShape | None, track_id: int = -1, title: str = "", message: str = "No song") -> None:
        self.shape, self.track_id, self.title, self.message = shape, track_id, title, message
        self._redraw()

    # --- drawing ---

    def _place(self, w: float, h: float) -> QRectF:
        top = self.headroom() + EDGE
        return QRectF(EDGE, top, max(10.0, w - 2 * EDGE), max(10.0, h - top - EDGE))

    def _scale(self, place: QRectF) -> float:
        """Pixels a second."""
        return place.width() / float(self.shape.edges[-1])

    def render(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        if self.shape is None:
            self._paint_message(p, w, h)
            return
        place = self._place(w, h)
        p.save()
        p.setClipRect(place)
        self.shape.paint(p, self.shape.lay_out(self._scale(place), place.left(), -place.height(), place.bottom(), 0.0,
                                               float(self.shape.edges[-1])))
        p.restore()
        self._paint_title(p, w)

    def _paint_playhead(self, p: QPainter, _cx: float, _cy: float, _radius: float) -> None:
        if self.shape is None:
            return
        place = self._place(self.width(), self.height())
        x = place.left() + float(np.clip(self.playhead, 0, self.shape.edges[-1])) * self._scale(place)
        p.setPen(QPen(HAND, 1.0))
        p.drawLine(QPointF(x, place.top()), QPointF(x, place.bottom()))

    # --- the mouse ---

    def _under(self, x: float, y: float) -> tuple[float, float] | None:
        """(the moment in seconds, the height from 0 to 1) at (x, y)."""
        place = self._place(self.width(), self.height())
        if self.shape is None or not place.contains(x, y):
            return None
        return (x - place.left()) / self._scale(place), (place.bottom() - y) / place.height()

    def beat_under(self, x: float, y: float) -> int | None:
        at = self._under(x, y)
        return None if at is None else self.shape.beat_at(at[0])

    def text_under(self, x: float, y: float, b: int) -> str:
        seconds, height = self._under(x, y)
        said = self.shape.describe(seconds, height, 1 / self._scale(self._place(self.width(), self.height())))
        return clock(seconds) + (f"\n{said}" if said else "")

    def beat_span(self, b: int) -> tuple[int, float, float]:
        start, end = self.shape.edges[b:b + 2]
        return self.track_id, float(start), float(end - start)

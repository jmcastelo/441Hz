"""What the pictures of a band along a song's time have in common, the river (`river`), question and answer (`talk`) and the painted
score (`score`): a `SongShape` knows its beats, lays itself out in pixels for any size and stretch of the song, paints that, and says
what is under the mouse. It is drawn as a track of Timelines by `ShapeItem`, and small, beside other pictures, by
`shape_view.ShapeView`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtGui import QPainter


class SongShape:
    """Something over the seconds of a song (or of a walk), 1 high."""

    def __init__(self, times: np.ndarray, duration: float):
        self.edges = np.append(np.asarray(times, np.float64), float(duration))
        self.middles = (self.edges[:-1] + self.edges[1:]) / 2
        self.beat = float(np.median(np.diff(self.edges)))

    def beat_at(self, seconds: float) -> int:
        return int(np.clip(np.searchsorted(self.edges, seconds, side="right") - 1, 0, len(self.middles) - 1))

    def describe(self, x: float, y: float, pixel: float) -> str:
        """What is at a moment and a height (0–1), "" if nothing is. A `pixel` is as many seconds as one lasts where it is drawn."""
        raise NotImplementedError

    def lay_out(self, scale: float, left: float, tall: float, foot: float, start: float, end: float) -> Any:
        """What is seen from `start` to `end` (seconds), in pixels: a second is `scale` of them and the first is at `left`, the shape
        is −`tall` high (up is less) with its foot at `foot`."""
        raise NotImplementedError

    def paint(self, p: QPainter, laid: Any) -> None:
        """Draw what was laid out."""
        raise NotImplementedError


class ShapeItem(pg.GraphicsObject):
    """A `SongShape` as an item of a chart, over the time axis."""

    def __init__(self, shape: SongShape):
        super().__init__()
        self.shape = shape
        self.laid: Any = None                   # what was drawn last …
        self._made_for: tuple | None = None     # … and for what place

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt API
        return QRectF(0.0, 0.0, max(float(self.shape.edges[-1]), 1e-6), 1.0)

    def pixel(self) -> float:
        """How many seconds one lasts."""
        size = self.pixelVectors()[0]
        return size.x() if size is not None else 0.0

    def describe(self, x: float, y: float) -> str:
        return self.shape.describe(x, y, self.pixel())

    def paint(self, p: QPainter, *_args) -> None:
        p.save()
        try:
            self._paint(p)
        finally:                # (an error that left the painter as it is here would bring the program down)
            p.restore()

    def _paint(self, p: QPainter) -> None:
        to_px = p.worldTransform()
        view = (self.viewRect() or self.boundingRect()).intersected(self.boundingRect())
        made_for = to_px.m11(), to_px.dx(), to_px.m22(), to_px.dy(), view.left(), view.right()
        if made_for != self._made_for:          # (the playhead repaints it many times a second)
            self._made_for, self.laid = made_for, self.shape.lay_out(*made_for)
        p.resetTransform()
        self.shape.paint(p, self.laid)

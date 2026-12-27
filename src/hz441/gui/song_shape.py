"""What the pictures of a band along a song's time have in common, the river (`river`), question and answer (`talk`) and the painted
score (`score`): a `SongShape` knows its beats, lays itself out in pixels for any size and stretch of the song, paints that, and says
what is under the mouse. It is drawn as a track of Timelines by `ShapeItem`, as a row for each of several songs by `song_rows`, and
small, beside other pictures, by `shape_view.ShapeView`.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any, Self

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtGui import QPainter


class SongShape:
    """Something over the seconds of a song (or of a walk), 1 high."""

    def __init__(self, times: np.ndarray, duration: float):
        self._lay_beats(np.append(np.asarray(times, np.float64), float(duration)))

    def _lay_beats(self, edges: np.ndarray) -> None:
        self.edges = edges
        self.middles = (edges[:-1] + edges[1:]) / 2
        self.beat = float(np.median(np.diff(edges))) or float(np.diff(edges).mean())    # (aligned, many may have no length)

    def placed(self, to_x: Callable[[np.ndarray], np.ndarray]) -> Self | None:
        """The same over another axis, on which the moments of the song are at `to_x`, in the same order, or nowhere (NaN) before and
        after some stretch of it. None if nothing of it is there."""
        at = np.asarray(to_x(self.edges), np.float64)
        there = np.flatnonzero(np.isfinite(at))
        if len(there) < 2 or at[there[0]] >= at[there[-1]]:
            return None
        first, last = there[0], there[-1]
        before, now, new = self.edges[first:last + 1], at[first:last + 1], copy.copy(self)
        new._lay_beats(now)
        new._keep(slice(first, last), lambda seconds: np.interp(seconds, before, now))
        return new

    def _keep(self, beats: slice, moved: Callable[[np.ndarray], np.ndarray]) -> None:
        """Of what is drawn, only these beats, with its moments `moved` to where they are now."""
        raise NotImplementedError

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
        self.drawn = shape
        self.laid: Any = None                   # what was drawn last …
        self._made_for: tuple | None = None     # … and for what place

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt API
        start, end = self.drawn.edges[[0, -1]].tolist()
        return QRectF(start, 0.0, max(end - start, 1e-6), 1.0)

    def pixel(self) -> float:
        """How many seconds one lasts."""
        size = self.pixelVectors()[0]
        return size.x() if size is not None else 0.0

    def describe(self, x: float, y: float) -> str:
        return self.drawn.describe(x, y, self.pixel())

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
            self._made_for, self.laid = made_for, self.drawn.lay_out(*made_for)
        p.resetTransform()
        self.drawn.paint(p, self.laid)

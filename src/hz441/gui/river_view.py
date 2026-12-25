"""The river of a song's band (`river.RiverShape`) as a small picture, to stand beside others: the view (`RiverView`), and the picture
that puts songs in it (`RiverPicture`). Time goes from left to right, without an axis; the playhead is a line. Under the mouse are
the moment and whose stream it is. A click plays that moment, a double-click plays on from there."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QPainter, QPen

from ..analysis.parts import label
from ..analysis.river import ORDER
from .part_colours import COLOURS
from .picture_data import PictureData
from .picture_keys import Key
from .picture_options import RiverOptions
from .pictures import Picture
from .portrait_view import BACKGROUND, HAND, PortraitView
from .river import RiverShape, seen
from .song_squares import clock

EDGE = 4.0              # pixels round it


class RiverView(PortraitView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.river: RiverShape | None = None
        self.track_id = -1

    @property
    def drawn(self):
        return self.river

    def set_river(self, river: RiverShape | None, track_id: int = -1, title: str = "", message: str = "No song") -> None:
        self.river, self.track_id, self.title, self.message = river, track_id, title, message
        self._redraw()

    # --- drawing ---

    def _place(self, w: float, h: float) -> QRectF:
        top = self.headroom() + EDGE
        return QRectF(EDGE, top, max(10.0, w - 2 * EDGE), max(10.0, h - top - EDGE))

    def _scale(self, place: QRectF) -> float:
        """Pixels a second."""
        return place.width() / float(self.river.edges[-1])

    def render(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        if self.river is None:
            self._paint_message(p, w, h)
            return
        place = self._place(w, h)
        p.save()
        p.setClipRect(place)
        self.river.paint(p, self.river.lay_out(self._scale(place), place.left(), -place.height(), place.bottom(), 0.0,
                                               float(self.river.edges[-1])))
        p.restore()
        self._paint_title(p, w)

    def _paint_playhead(self, p: QPainter, _cx: float, _cy: float, _radius: float) -> None:
        if self.river is None:
            return
        place = self._place(self.width(), self.height())
        x = place.left() + float(np.clip(self.playhead, 0, self.river.edges[-1])) * self._scale(place)
        p.setPen(QPen(HAND, 1.0))
        p.drawLine(QPointF(x, place.top()), QPointF(x, place.bottom()))

    # --- the mouse ---

    def _under(self, x: float, y: float) -> tuple[float, float] | None:
        """(the moment in seconds, the height from 0 to 1) at (x, y)."""
        place = self._place(self.width(), self.height())
        if self.river is None or not place.contains(x, y):
            return None
        return (x - place.left()) / self._scale(place), (place.bottom() - y) / place.height()

    def beat_under(self, x: float, y: float) -> int | None:
        at = self._under(x, y)
        return None if at is None else self.river.beat_at(at[0])

    def text_under(self, x: float, y: float, b: int) -> str:
        seconds, height = self._under(x, y)
        said = self.river.describe(seconds, height, 1 / self._scale(self._place(self.width(), self.height())))
        return clock(seconds) + (f"\n{said}" if said else "")

    def beat_span(self, b: int) -> tuple[int, float, float]:
        start, end = self.river.edges[b:b + 2]
        return self.track_id, float(start), float(end - start)


class RiverPicture(Picture):
    name = label = file = "River"
    tip = ("The band as one stream from left to right: each part or instrument is a band of colour as wide as it is loud, so you see "
           "who fills the sound, who comes in and who leaves (songs separated into their parts)")
    view = RiverView

    def __init__(self, data: PictureData, options: RiverOptions):
        super().__init__(data, options)
        self.options = options
        data.state.partsChanged.connect(self.remake)

    def draw(self, view, tid):
        river = self.data.river(tid, self.options.shares())
        if river is None:
            view.set_river(None, message=self.data.why_no_river(tid))
        else:
            view.set_river(river, tid, self.data.state.label(tid))

    def key(self):
        rivers = [view.drawn for view in self.shown if view.drawn is not None]
        there = {name for river in rivers for name in seen(river.streams, river.width)}
        shares = self.options.shares()
        return Key(patches=tuple((label(name), COLOURS[name]) for name in ORDER[::-1] if name in there),
                   notes=("Width: its share of what sounds" if shares else "Width: how loud", "Time: from left to right"),
                   same=("colour: the part or the instrument", "order: from the drums at the foot to the voice at the top",
                         *(["width: the share of what sounds"] if shares else [])),
                   own=(*([] if shares else ["width: the loudest moment of each song fills the height"]),
                        "time: every song fills the width, long or short"))

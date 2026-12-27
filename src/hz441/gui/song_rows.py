"""Pictures along time of several songs under each other on one axis (Timelines, *One track, several songs*): those of a band, *Who plays*,
the river, its shares, question and answer, the painted score; and the image tracks, the spectrogram, the notes, harmony and so on.

Each is a `song_shape.SongShape` (of a band: the one that Timelines draws of one song, `shape_of`; else `image_shape.ImageShape`), placed
on the common axis (`SongShape.placed`): in seconds, as a share of each song, or at the matching moments of the reference. A `RowItem`
holds it in the row of its song. In a picture of a band every song has its own parts and instruments in its row; their colours and their
order are the same in all, and `colours_text` names them. The rows of an image are named beside it, by a `RowScale`.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF
from PySide6.QtGui import QFont, QFontMetrics, QTransform

from ..analysis.parts import label
from ..analysis.river import ORDER
from ..analysis.timeline import BAND_TRACKS, Series
from ..parts.pair import LEFT
from .part_colours import COLOURS, named
from .plot_style import TICK
from .river import RiverShape, seen
from .score import ScoreShape
from .song_shape import ShapeItem, SongShape
from .talk import TalkShape
from .who_shape import WhoShape

PICTURES = (*BAND_TRACKS, "score")      # the tracks that show a band
GAP = 0.08                              # between two songs, as a share of a row
NAME_TALL, NAMES = 13.0, 7              # `RowScale`: pixels between two names at least, and names for a song at most


def shape_of(key: str, s: Series, span: tuple[int, int] | None = None, named_cs: bool = False) -> SongShape:
    """The shape of one of the `PICTURES` of a song. A painted score has room for the notes of `span`, and names the C's in it if asked."""
    if key == "score":
        return ScoreShape(s.times, s.duration, s.score, span, named_cs)
    if key == "talk":
        return TalkShape(s.times, s.values, s.duration, s.talk)
    if key == "parts":
        lanes = _lanes(s)
        return WhoShape(s.times, s.duration, s.values[:, list(lanes.values())], list(lanes))
    return RiverShape(s.times, s.values, s.rows, s.duration, shares=key == "shares")


def _lanes(s: Series) -> dict[str, int]:
    """The parts and instruments of *Who plays*, from the foot up, and their columns: without the rest where its instruments are there,
    as in the river (the names of the lanes are not beside them to tell the one from the others)."""
    lanes = {named(name.removeprefix("· ")): i for i, name in enumerate(s.rows)}
    return {name: i for name, i in lanes.items() if not (name == "rest" and LEFT in lanes)}


def one_span(series: Iterable[Series]) -> tuple[int, int]:
    """A range with room for the notes of all these scores, so that their heights compare."""
    lows, highs = zip(*(s.score.span() for s in series))
    return min(lows), max(highs)


def who_is_in(key: str, s: Series) -> list[str]:
    """The parts and instruments one sees in it."""
    if key == "score":
        return [name for name, long in zip(s.score.names, s.score.seconds()) if long > 0]
    return list(_lanes(s)) if key == "parts" else seen(s.rows, s.values)


def colours_text(names: Collection[str]) -> str:
    """These parts and instruments from the top down, each with its colour (rich text)."""
    rows = [f"<tr><td><span style='color: {COLOURS[n].name()}'>●</span><span style='font-size: 8pt'>&nbsp;{label(n)}</span></td></tr>"
            for n in ORDER[::-1] if n in names]
    return f"<table cellspacing='0' cellpadding='0'>{''.join(rows)}</table>"


def in_row(row: int) -> QTransform:
    """From a shape, 1 high, to its row of a chart whose rows go from the top down, one high each (its foot is below)."""
    return QTransform(1, 0, 0, GAP - 1, 0, row + 1 - GAP / 2)


def rows_named(names: Sequence[str], tall: float) -> list[int]:
    """Which rows of an image that is `tall` pixels high have their name beside it: the C's of all the notes, the middle one of each
    band of the modulation spectrum, else any; all of these, or every other one, … as there is room, and not more than `NAMES`."""
    first, step = (0, 12) if names[0] == "C1" else (2, 5) if " · " in names[0] else (0, 1)
    rows = range(first, len(names), step)
    each = int(np.ceil(len(rows) / min(NAMES, max(1, int(tall / NAME_TALL)))))
    return list(rows[each // 2::each])


class RowScale(pg.AxisItem):
    """Names, at the right of a chart of several songs, the rows of the image in each of its rows."""

    def __init__(self, images: dict[int, Sequence[str]], font: QFont):
        """`images`: {row of the chart: the names of the rows of its image, from the foot up}."""
        super().__init__("right")
        self.images = {row: [name.partition(" · ")[0] for name in names] for row, names in images.items()}      # (a band without its rates)
        self.whole = images
        self._name: dict[float, str] = {}
        self.enableAutoSIPrefix(False)
        self.setStyle(tickLength=TICK, tickFont=font)
        self.setWidth(max((QFontMetrics(font).horizontalAdvance(n) for names in self.images.values() for n in set(names)), default=0) + 14)

    def tickValues(self, minVal, maxVal, size):  # noqa: N802, N803 - pyqtgraph API
        tall = (1 - GAP) * size / max(abs(maxVal - minVal), 1e-9)
        self._name = {in_row(row).map(0.0, (i + 0.5) / len(names))[1]: self.images[row][i]
                      for row, names in self.whole.items() for i in rows_named(names, tall)}
        return [(1.0, list(self._name))]

    def tickStrings(self, values, scale, spacing):  # noqa: N802 - pyqtgraph API
        return [self._name[v] for v in values]


class RowItem(ShapeItem):
    """A shape in a row of a chart (`in_row`)."""

    def __init__(self, shape: SongShape, row: int):
        super().__init__(shape)
        self.setTransform(in_row(row))

    def said(self, x: float, y: float) -> str:
        """What is at a place of the chart."""
        at = self.mapFromParent(QPointF(x, y))
        return self.describe(at.x(), at.y()) if 0 <= at.y() <= 1 else ""


def has_values(s: Series) -> bool:
    return bool(np.isfinite(s.values).any())

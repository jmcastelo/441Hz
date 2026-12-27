"""The pictures of a band along time, of several songs under each other on one axis (Timelines, *One track, several songs*): *Who plays*,
the river, its shares, question and answer, the painted score.

Each is the `song_shape.SongShape` that Timelines draws of one song (`shape_of`), placed on the common axis (`SongShape.placed`): in
seconds, as a share of each song, or at the matching moments of the reference. A `RowItem` holds it in the row of its song. Every song
has its own parts and instruments in its row; their colours and their order are the same in all, and `colours_text` names them.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QTransform

from ..analysis.parts import label
from ..analysis.river import ORDER
from ..analysis.timeline import BAND_TRACKS, Series
from ..parts.pair import LEFT
from .part_colours import COLOURS, named
from .river import RiverShape, seen
from .score import ScoreShape
from .song_shape import ShapeItem, SongShape
from .talk import TalkShape
from .who_shape import WhoShape

PICTURES = (*BAND_TRACKS, "score")      # the tracks that are drawn so
GAP = 0.08                              # between two songs, as a share of a row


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


class RowItem(ShapeItem):
    """A shape in a row of a chart whose rows go from the top down, one high each."""

    def __init__(self, shape: SongShape, row: int):
        super().__init__(shape)
        self.setTransform(QTransform(1, 0, 0, GAP - 1, 0, row + 1 - GAP / 2))       # (its foot is below)

    def said(self, x: float, y: float) -> str:
        """What is at a place of the chart."""
        at = self.mapFromParent(QPointF(x, y))
        return self.describe(at.x(), at.y()) if 0 <= at.y() <= 1 else ""


def has_values(s: Series) -> bool:
    return bool(np.isfinite(s.values).any())

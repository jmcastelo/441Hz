"""The painted score of a song (`analysis.score`): pitch upwards, with a line at each C, time to the right, and every note in the
colour of its part, brighter the louder. Who leads is bright and thicker, the others are dim behind.

With the whole song in sight a note begins and ends with a beat; zoomed in, once a beat has `ROOM`, with a quarter of one.
`ScoreShape` is a track of Timelines (`song_shape.ShapeItem`), and a small picture beside others (`score_view`).
"""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication

from ..analysis.parts import label
from ..analysis.score import Score
from ..features.fine_notes import STEPS
from ..features.pitch import note_name
from .part_colours import shade
from .song_shape import SongShape

ROOM = 12.0                     # pixels: a beat this wide is drawn in quarters
LEADING, BEHIND = (0.55, 1.0), (0.26, 0.66)     # how bright (`shade`), from the softest note to the loudest
SHADES = 8                      # between them
THICK, THICKER = 0.7, 1.4       # the height of a note, in semitones, and of one that leads
GAP = 1.0                       # pixels between a note and the next, but no more than a quarter of it
ROUND = 4.0                     # pixels: from this thickness on a note has round corners
NAME_ROOM = 12.0                # pixels: from the name of a C to the next
OCTAVES = QColor(255, 255, 255, 26)
NAMES = QColor("#8a8a94")


class LaidScore(NamedTuple):
    """Where things are, in pixels."""
    notes: list[tuple[QColor, list[QRectF]]]        # in the order they are drawn
    octaves: list[tuple[str, float]]                # the C's and how far down
    left: float
    right: float


class ScoreShape(SongShape):
    """`span`: the lowest note it has room for and the one above the highest; `named`: the C's are named in it."""

    def __init__(self, times: np.ndarray, duration: float, score: Score, span: tuple[int, int] | None = None, named: bool = False):
        super().__init__(times, duration)
        self.score, self.named = score, named
        self.low, self.high = span or score.span()
        self.font = QFont(QApplication.font())
        self.font.setPointSizeF(7.5)

    def _keep(self, beats, moved):
        notes = {k: replace(n, start=moved(n.start), end=moved(n.end)) for k, n in self.score.notes.items()}
        self.score = replace(self.score, level=self.score.level[:, beats], notes={k: n.of(n.end > n.start) for k, n in notes.items()})

    def height(self, pitch: float) -> float:
        """Where a note begins, from 0 at the foot to 1."""
        return (pitch - self.low) / (self.high - self.low)

    def octaves(self) -> list[int]:
        """The C's it has room for, as MIDI numbers."""
        return list(range(-(-self.low // 12) * 12, self.high, 12))

    def steps(self, pixel: float) -> int:
        """The steps a beat that there is room for."""
        return STEPS if pixel > 0 and self.beat / pixel >= ROOM else 1

    def describe(self, x: float, y: float, pixel: float) -> str:
        """"Saxophone, E♭4, −4 dB, leads": the note at a moment and height, or a semitone beside, whoever leads first."""
        at, notes = self.low + y * (self.high - self.low), self.score.notes[self.steps(pixel)]
        off = np.abs(notes.pitch + 0.5 - at)
        near = np.flatnonzero((notes.start <= x) & (x < notes.end) & (off <= 1.5))
        if not len(near):
            return ""
        i = min(near, key=lambda i: (round(off[i]), not notes.leads[i], off[i]))
        level = self.score.level[notes.part[i], self.beat_at(x)]
        return (f"{label(self.score.names[notes.part[i]])}, {note_name(notes.pitch[i])}, {level:.0f} dB".replace("-", "−")
                + (", leads" if notes.leads[i] else ""))

    def lay_out(self, scale: float, left: float, tall: float, foot: float, start: float, end: float) -> LaidScore:
        notes = self.score.notes[self.steps(1 / scale)]
        notes = notes.of((notes.end > start) & (notes.start < end) & (notes.pitch >= self.low) & (notes.pitch < self.high))
        semitone = -tall / (self.high - self.low)
        x, long = left + scale * notes.start, scale * (notes.end - notes.start)
        wide = np.maximum(long - np.minimum(GAP, long / 4), 1.0)
        high = np.maximum(semitone * np.where(notes.leads, THICKER, THICK), 1.0)
        y = foot + tall * (notes.pitch + 0.5 - self.low) / (self.high - self.low) - high / 2
        bright = np.round(np.clip(notes.strength, 0, 1) * (SHADES - 1)).astype(int)
        group = SHADES * (len(self.score.names) * notes.leads + notes.part) + bright         # (who leads comes last)
        found = []
        for g in np.unique(group):
            of = np.flatnonzero(group == g)
            part, s = notes.part[of[0]], bright[of[0]] / (SHADES - 1)
            low, full = LEADING if notes.leads[of[0]] else BEHIND
            found.append((shade(self.score.names[part], low + (full - low) * s),
                          [QRectF(*box) for box in np.column_stack([x, y, wide, high])[of].tolist()]))
        octaves = [(note_name(c), foot + tall * self.height(c)) for c in self.octaves()]
        return LaidScore(found, octaves, left + scale * start, left + scale * end)

    def paint(self, p: QPainter, laid: LaidScore) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(OCTAVES, 1.0))
        for _name, y in laid.octaves:
            p.drawLine(QPointF(laid.left, y), QPointF(laid.right, y))
        p.setPen(Qt.PenStyle.NoPen)
        for colour, boxes in laid.notes:
            p.setBrush(colour)
            if boxes[0].height() < ROUND:           # (all of a group are as thick)
                p.drawRects(boxes)
                continue
            for box in boxes:
                r = min(box.height(), box.width()) / 4
                p.drawRoundedRect(box, r, r)
        if self.named:
            p.setFont(self.font)
            p.setPen(NAMES)
            apart = abs(laid.octaves[1][1] - laid.octaves[0][1]) if len(laid.octaves) > 1 else NAME_ROOM
            for name, y in laid.octaves[::max(1, int(np.ceil(NAME_ROOM / max(apart, 1e-6))))]:       # (as many as there is room for)
                p.drawText(QPointF(laid.left + 2, y - 2), name)

"""Question and answer (`analysis.turns`): the two sides of a song's band, one up from a line and the other down, each part as wide
as it is loud, bright where they take turns and dim elsewhere.

`TalkShape` is a river (`river.RiverShape`) whose streams lie on two sides. So it is a track of Timelines as the river is
(`song_shape.ShapeItem`), and a small picture beside others (`talk_view`).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen

from ..analysis.turns import TURNS, Talk, brightness, facing, full_side
from .part_colours import GROUND
from .river import Laid, RiverShape

LIGHT_EVERY = 4.0               # pixels between two places at which the brightness is told
LINE = QColor(255, 255, 255, 90)
SAID = QColor("#c8c8d0")
NOTHING_CLEAR = "No clear turns"


class TalkShape(RiverShape):
    """`width` (beats, streams): of `talk.sides.streams`, from the foot up."""

    def __init__(self, times: np.ndarray, width: np.ndarray, duration: float, talk: Talk):
        super().__init__(times, width, talk.sides.streams, duration)
        self.talk, self.below, self.clear = talk, len(talk.sides.below), talk.clear
        self.full = full_side(width, self.below)
        self.bright = brightness(talk.turns)

    def _keep(self, beats, moved):
        super()._keep(beats, moved)
        self.bright, self.talk = self.bright[beats], replace(self.talk, turns=self.talk.turns[beats])

    def banks(self, at: np.ndarray, pixel: float) -> np.ndarray:
        return facing(self.widths(at, pixel), self.below, self.full)

    def also(self, b: int, _share: float) -> str:
        return "taking turns" if self.talk.turns[b] > TURNS else "not taking turns"

    def lay_out(self, scale: float, left: float, tall: float, foot: float, start: float, end: float) -> Laid:
        laid = super().lay_out(scale, left, tall, foot, start, end)
        x0, x1 = scale * start + left, scale * end + left
        x = np.linspace(x0, x1, max(2, int((x1 - x0) / LIGHT_EVERY)))
        return laid._replace(light=np.stack([x, np.interp((x - left) / scale, self.middles, self.bright)]), line=foot + tall / 2,
                             top=foot + tall)

    def paint(self, p: QPainter, laid: Laid) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.paint_streams(p, laid)
        x, light = laid.light
        box = QRectF(x[0], laid.top, x[-1] - x[0], 2 * (laid.line - laid.top))
        veil = QLinearGradient(QPointF(x[0], 0), QPointF(x[-1], 0))         # the ground laid over them: as `part_colours.shade`
        veil.setStops([(float(u), QColor(*GROUND.getRgb()[:3], round(255 * (1 - v)))) for u, v in zip(np.linspace(0, 1, len(x)), light)])
        p.fillRect(box, veil)
        p.setPen(QPen(LINE, 1.0))
        p.drawLine(QPointF(x[0], laid.line), QPointF(x[-1], laid.line))
        self.paint_names(p, laid)
        if not self.clear:
            p.setPen(SAID)
            p.drawText(QRectF(x[0] + 8, laid.top + 4, 400, 30), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, NOTHING_CLEAR)

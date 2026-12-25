"""The river of a song's band (`analysis.river`), as loudness or as shares: drawn for any size (`RiverShape`), and as the tracks
*River* and *Shares* of Timelines (`River`). Small, beside other pictures, it is in `river_view`.

The streams are drawn in pixels: their edges are softened over at least `BEATS` beats and at least `PIXELS` pixels, so a
whole song shows its shape and a few bars show who enters when. A stream has its name where there is room for it, about once
every `NAME_EVERY` pixels, at its widest place there; the colours of the others are named beside the track (`key_text`) and
under the mouse (`describe`).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QApplication
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from ..analysis.parts import label
from ..analysis.river import banks, between, full_width, softened
from .part_colours import COLOURS, GROUND

BEATS, PIXELS = 1.5, 4.0        # how soft the edges are: beats, and pixels
STEP = 1.5                      # pixels between two points of an edge
NAME_EVERY = 400                # pixels
MARGIN = 4                      # pixels round a name
SHOWN = 0.01                    # a stream with less of the river than this is not named beside it
INKS = (QColor("#121216"), QColor("#ffffff"))


def _light(colour: QColor) -> float:
    """The relative luminance of a colour (WCAG)."""
    c = np.array(colour.getRgbF()[:3])
    return float(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ (0.2126, 0.7152, 0.0722))


def ink(colour: QColor) -> QColor:
    """The colour of a name on a stream: whichever of dark and white stands out more."""
    on = _light(colour) + 0.05
    return max(INKS, key=lambda c: max(on, _light(c) + 0.05) / min(on, _light(c) + 0.05))


class Laid(NamedTuple):
    """Where things are, in pixels."""
    streams: list[tuple[str, QPolygonF]]
    names: list[tuple[str, float, float]]           # with their centres


def seen(names: list[str], width: np.ndarray) -> list[str]:
    """The streams from the top down, without those of which there is hardly anything (`SHOWN`)."""
    area = np.nan_to_num(width).sum(axis=0)
    return [name for name, a in zip(names[::-1], area[::-1]) if a > SHOWN * max(area.sum(), 1e-9)]


def key_text(title: str, names: list[str], width: np.ndarray) -> str:
    """The name of the track, and under it the streams from the top down, each with its colour (rich text)."""
    rows = [f"<tr><td align='right' style='font-size: 8pt'>{label(n)}&nbsp;</td><td style='color: {COLOURS[n].name()}'>●</td></tr>"
            for n in seen(names, width)]
    return f"<table cellspacing='0' cellpadding='0'><tr><td align='right' colspan='2'>{title}</td></tr>{''.join(rows)}</table>"


class RiverShape:
    """The river of one song (or of a walk), 1 high, over its seconds. `width` (beats, names): `analysis.river.streams`. A `pixel`
    is as many seconds as one lasts where it is drawn."""

    def __init__(self, times: np.ndarray, width: np.ndarray, names: list[str], duration: float, shares: bool = False):
        self.edges = np.append(np.asarray(times, np.float64), float(duration))
        self.middles = (self.edges[:-1] + self.edges[1:]) / 2
        self.beat = float(np.median(np.diff(self.edges)))
        self.width, self.streams, self.shares = width, list(names), shares
        self.full = full_width(width)
        self.font = QFont(QApplication.font())
        self.font.setPointSizeF(9.0)
        self.font.setBold(True)
        self._soft: tuple[float, np.ndarray] = (-1.0, width)    # (beats, the widths softened so)

    def beat_at(self, seconds: float) -> int:
        return int(np.clip(np.searchsorted(self.edges, seconds, side="right") - 1, 0, len(self.middles) - 1))

    def banks(self, at: np.ndarray, pixel: float) -> np.ndarray:
        """(streams + 1, moments) the edges of the streams at moments (seconds)."""
        beats = max(BEATS, PIXELS * pixel / self.beat)
        if beats != self._soft[0]:
            self._soft = beats, softened(self.width, beats)
        return banks(between(self._soft[1], np.interp(at, self.middles, np.arange(len(self.middles)))), self.full, self.shares)

    def at(self, x: float, y: float, pixel: float) -> int:
        """The number of the stream at a moment and height, −1 beside the river."""
        edges = self.banks(np.array([x]), pixel)[:, 0]
        return int(np.searchsorted(edges, y, side="right")) - 1 if edges[0] <= y < edges[-1] else -1

    def describe(self, x: float, y: float, pixel: float) -> str:
        """"Saxophone, −4 dB, 38 % of the band": the stream at a moment and height, as loud as it is on that beat; "" beside
        the river."""
        i = self.at(x, y, pixel) if 0 <= x < self.edges[-1] else -1
        if i < 0:
            return ""
        now, name = np.nan_to_num(self.width[self.beat_at(x)]), label(self.streams[i])
        if now[i] <= 0:                 # (its soft edge)
            return f"{name}, not playing on this beat"
        return f"{name}, {20 * np.log10(now[i]):.0f} dB, ".replace("-", "−") + f"{100 * now[i] / now.sum():.0f} % of the band"

    def lay_out(self, scale: float, left: float, tall: float, foot: float, start: float, end: float) -> Laid:
        """What is seen from `start` to `end` (seconds), in pixels: a second is `scale` of them and the first is at `left`, the river
        is −`tall` high (up is less) with its foot at `foot`."""
        fm = QFontMetricsF(self.font)
        x = np.arange(scale * start + left, scale * end + left + STEP, STEP)
        if len(x) < 2:
            return Laid([], [])
        edges = tall * self.banks((x - left) / scale, 1 / scale) + foot
        shapes, names = [], []
        for name, low, high in zip(self.streams, edges[:-1], edges[1:]):
            if (low - high).max() < 0.1:
                continue
            shapes.append((name, QPolygonF([QPointF(*q) for q in zip(x.tolist(), low.tolist())] +
                                           [QPointF(*q) for q in zip(x[::-1].tolist(), high[::-1].tolist())])))
            box = int(np.ceil((fm.horizontalAdvance(label(name)) + 2 * MARGIN) / STEP)) | 1
            if box >= len(x):
                continue
            under, over = minimum_filter1d(low, box, mode="nearest"), maximum_filter1d(high, box, mode="nearest")
            room = under - over
            room[:box // 2] = room[len(x) - box // 2:] = 0              # (the whole name within the picture)
            for part in np.array_split(np.arange(len(x)), max(1, round(len(x) * STEP / NAME_EVERY))):
                best = part[np.argmax(room[part])]
                if room[best] >= fm.height() - 2 and not (names and names[-1][0] == name and x[best] - names[-1][1] < NAME_EVERY / 2):
                    names.append((name, float(x[best]), float((under[best] + over[best]) / 2)))
        return Laid(shapes, names)

    def paint(self, p: QPainter, laid: Laid) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(GROUND, 1.0))
        for name, shape in laid.streams:
            p.setBrush(COLOURS[name])
            p.drawPolygon(shape)
        p.setFont(self.font)
        for name, x, y in laid.names:
            p.setPen(ink(COLOURS[name]))
            p.drawText(QRectF(x - 200, y - 20, 400, 40), Qt.AlignmentFlag.AlignCenter, label(name))


class River(pg.GraphicsObject):
    """A `RiverShape` as an item of a chart, 1 high, over the time axis."""

    def __init__(self, times: np.ndarray, width: np.ndarray, names: list[str], duration: float, shares: bool = False):
        super().__init__()
        self.river = RiverShape(times, width, names, duration, shares)
        self.streams, self.shares = self.river.streams, shares
        self.names: list[tuple[str, float, float]] = []         # those drawn last and their centres (pixels)
        self._drawn: tuple[tuple | None, Laid] = (None, Laid([], []))       # (what it was made for, the streams and the names)

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt API
        return QRectF(0.0, 0.0, max(float(self.river.edges[-1]), 1e-6), 1.0)

    def _pixel(self) -> float:
        size = self.pixelVectors()[0]
        return size.x() if size is not None else 0.0

    def describe(self, x: float, y: float) -> str:
        return self.river.describe(x, y, self._pixel())

    def at(self, x: float, y: float) -> int:
        return self.river.at(x, y, self._pixel())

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
        if made_for != self._drawn[0]:          # (the playhead repaints the river many times a second)
            self._drawn = made_for, self.river.lay_out(*made_for)
        self.names = self._drawn[1].names
        p.resetTransform()
        self.river.paint(p, self._drawn[1])

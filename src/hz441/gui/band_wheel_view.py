"""Drawing band wheels (`analysis.band_wheel`): one song's large (`BandWheelView`), or many as the herbarium's thumbnails
(`paint_band_wheel`).

Each ring is a part in its own colour (`part_colours`), the brighter the harder and the more often its notes start at that place
of the bar: of the *average bar*, or of *every bar*, one within another from the song's start (inside) to its end; there the
places in which the part does not play are left empty. While the song plays, the notes of the very bar that sounds are light marks
in their places, so that one sees how it differs from the average: bright once the hand has passed them, faint until then.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen

from ..analysis.band_wheel import RING_IN, RING_OUT, STARTS, BandWheel, Ring
from ..analysis.parts import label
from ..analysis.score import readers
from ..features.hits import PLACES
from .legend_rows import paint_rows
from .part_colours import COLOURS, shade
from .portrait_view import BACKGROUND, DIM, HAND, PortraitView, _clock, _point
from .rhythm_view import TICK, what_first, why_group

DARK = 0.07                     # of its colour: a part that plays, where it starts nothing
FAINT = 0.01                    # weaker than this is drawn as nothing
GAP, OF_RING = 1.2, 0.06        # pixels between a ring and the next, on each side; at most this share of its width
BAR = 2.2                       # pixels a bar takes at least, of every bar …
LIT_BAR = 3.5                   # … and the one that sounds
SEAM = 0.3                      # pixels a bar reaches under the next
NUMBERS, NUMBER_SIZE = 1.03, 0.032      # the numbers of the beats: how far out, and how tall, as shares of the radius …
SMALLEST, NUMBERS_FROM = 9, 110         # … but not under so many pixels, and none under this radius
LIT, TO_COME = 0.8, 0.35        # the marks of the notes of the bar that sounds: how much white is in them, how opaque they are before
MARK = 0.3, 0.75                # their size at most: along the ring's width and along the place, as shares
SWEEP = QColor(255, 255, 255, 70)       # the hand over the rings


def annulus(cx: float, cy: float, ri: float, ro: float, a0: float, a1: float) -> QPainterPath:
    """What lies between two radii (pixels) and two angles (radians clockwise from twelve o'clock)."""
    def square(r: float) -> QRectF:
        return QRectF(cx - r, cy - r, 2 * r, 2 * r)

    start, sweep = 90 - math.degrees(a0), -math.degrees(a1 - a0)
    path = QPainterPath()
    path.arcMoveTo(square(ro), start)
    path.arcTo(square(ro), start, sweep)
    path.arcTo(square(ri), start + sweep, -sweep)
    path.closeSubpath()
    return path


def room(ring: Ring, radius: float) -> tuple[float, float]:
    """The radii a ring is drawn between, in pixels."""
    gap = min(GAP, OF_RING * (ring.outer - ring.inner) * radius)
    return ring.inner * radius + gap, ring.outer * radius - gap


def _runs(there: np.ndarray) -> list[tuple[int, int]]:
    """The stretches (from, to) in which it is true."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], there, [False]]).astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _paint_places(p: QPainter, bw: BandWheel, part: str, glow: np.ndarray, cx: float, cy: float, ri: float, ro: float) -> None:
    """The places of one ring, or of one bar of it, as bright as `glow` (NaN: left empty)."""
    p.setBrush(shade(part, DARK))
    for a, e in _runs(np.isfinite(glow)):
        p.drawPath(annulus(cx, cy, ri, ro, bw.edges(a)[0], bw.edges(e - 1)[1]))
    for k in np.flatnonzero(np.nan_to_num(glow) > FAINT).tolist():
        p.setBrush(shade(part, DARK + (1 - DARK) * float(glow[k])))
        p.drawPath(annulus(cx, cy, ri, ro, *bw.edges(k)))


def paint_band_wheel(p: QPainter, bw: BandWheel, cx: float, cy: float, radius: float, every: bool = False) -> None:
    """Draw `bw` centred at (cx, cy) with `radius` (pixels), its average bar or `every` one; small, without the beats' numbers."""
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    for ring in bw.rings:
        ri, ro = room(ring, radius)
        if not every:
            _paint_places(p, bw, ring.part, ring.glow, cx, cy, ri, ro)
            continue
        bars = ring.glow_by_bars(int((ro - ri) / BAR))
        step = (ro - ri) / len(bars)
        for i, glow in enumerate(bars):
            _paint_places(p, bw, ring.part, glow, cx, cy, ri + i * step, min(ri + (i + 1) * step + SEAM, ro))
    font = QFont(p.font())
    font.setPixelSize(max(SMALLEST, round(NUMBER_SIZE * radius)))
    p.setFont(font)
    for q in range(bw.wheel.group):
        a = 2 * math.pi * q / bw.wheel.group
        p.setPen(QPen(TICK, max(1.0, radius * 0.004)))
        p.drawLine(_point(cx, cy, (RING_OUT + 0.01) * radius, a), _point(cx, cy, (RING_OUT + 0.04) * radius, a))
        if radius >= NUMBERS_FROM:
            at, half = _point(cx, cy, NUMBERS * radius, a), font.pixelSize()
            p.setPen(DIM)
            p.drawText(QRectF(at.x() - half, at.y() - half, 2 * half, 2 * half), Qt.AlignmentFlag.AlignCenter, str(q + 1))
    p.restore()


def paint_sounding(p: QPainter, bw: BandWheel, seconds: float, cx: float, cy: float, radius: float, every: bool) -> None:
    """The notes of the bar that sounds at `seconds`, and the hand."""
    p.save()
    bar, now = bw.cell(seconds)
    p.setPen(Qt.PenStyle.NoPen)
    for ring in bw.rings:
        ri, ro = room(ring, radius)
        if every:
            which = ring.bins(int((ro - ri) / BAR))
            middle = ri + (which[bar] + 0.5) * (ro - ri) / (which[-1] + 1)
            ri, ro = max(ri, middle - LIT_BAR / 2), min(ro, middle + LIT_BAR / 2)
        light = [round(c + LIT * (255 - c)) for c in COLOURS[ring.part].getRgb()[:3]]
        strength = np.nan_to_num(ring.bars[bar])
        for k in np.flatnonzero(strength >= STARTS).tolist():
            size, (a0, a1) = float(strength[k]), bw.edges(k)
            trim = (1 - MARK[1]) / 2 * (a1 - a0)
            half = (ro - ri) / 2 * (1 if every else MARK[0] * size)
            p.setBrush(QColor(*light, 255 if k <= now else round(255 * TO_COME)))
            p.drawPath(annulus(cx, cy, (ri + ro) / 2 - half, (ri + ro) / 2 + half, a0 + trim, a1 - trim))
    theta = bw.wheel.hand(seconds)
    p.setPen(QPen(SWEEP, 1.0))
    p.drawLine(_point(cx, cy, RING_IN * radius, theta), _point(cx, cy, RING_OUT * radius, theta))
    p.setPen(QPen(HAND, 1.5))
    p.drawLine(_point(cx, cy, 0.04 * radius, theta), _point(cx, cy, RING_IN * radius * 0.9, theta))
    p.restore()


def say_place(k: int) -> str:
    """Where in the bar a place is, in words."""
    beat, into = k // PLACES + 1, Fraction(k % PLACES, PLACES)
    if not into:
        return f"on beat {beat}"
    return f"half a beat after beat {beat}" if into == Fraction(1, 2) else f"{into} of a beat after beat {beat}"


def describe_place(bw: BandWheel, ring: Ring, k: int, bar: int | None) -> str:
    """A place of a ring, for a tooltip; `bar`: the one that a click plays."""
    what = "It is hit" if ring.part == "drums" else "A note starts"
    often = round(100 * float(ring.often[k]))
    lines = [f"{ring.name}, {say_place(k)}", f"{what} here, or just beside, in {often} % of the bars in which it plays"]
    turn = None if bar is None else bw.turn(bar, k)
    if turn is not None:
        lines.append(f"Click to play bar {bar + 1} from here ({_clock(turn[0])}), once round")
    return "\n".join(lines)


def _percent(share: float) -> str:
    return "under 1 %" if share < 0.01 else f"{round(100 * share)} %"


def paint_band_legend(p: QPainter, bw: BandWheel, x: float, y: float, every: bool) -> QRectF:
    """The rings from the rim in, as they are met from above, and how to read them."""
    w, rows = bw.wheel, []
    for ring in reversed(bw.rings):
        if ring.part != "drums":
            rows.append((COLOURS[ring.part], f"{ring.name}: plays in {_percent(ring.share)} of the song"))
    drums = [ring for ring in bw.rings if ring.part == "drums"]
    if drums:
        inwards = ", ".join(ring.name.lower() for ring in reversed(drums))
        rows.append((COLOURS["drums"], f"{label('drums')}: {inwards}; play in {_percent(drums[0].share)}"))
    texts = [f"Once round: {w.group} beats ({why_group(w)}), clockwise", f"At twelve o'clock: {what_first(w)}",
             "Bright: where its notes start, beside its own strongest place",
             f"Notes read by {readers([bw])}",
             *(["Within a ring: every bar, from the song's start (inside) to its end", "Empty: it does not play"] if every
               else ["The average of the bars in which it plays"]),
             "White marks: the notes of the bar that sounds"]
    return paint_rows(p, rows + [(None, text) for text in texts], x, y)


class BandWheelView(PortraitView):
    """One song's band wheel, as large as fits. The hand turns as in the rhythm wheel, and the notes of the bar that sounds are lit.
    A click plays once round from the place under the mouse: in the bar that sounds, else in the first one with a note there; of
    every bar, in that very one. A double-click plays on from there."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.band: BandWheel | None = None
        self.every = False

    @property
    def drawn(self):
        return self.band

    def set_band(self, band: BandWheel | None, title: str = "", message: str = "No song") -> None:
        self.band, self.title, self.message = band, title, message
        self._redraw()

    def set_every(self, on: bool) -> None:
        if on != self.every:
            self.every = on
            self._redraw()

    def draw(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.band is None:
            self._paint_message(p, w, h)
            return
        paint_band_wheel(p, self.band, *self._frame(w, h), self.every)
        self._paint_title(p, w)
        if self.legend:
            paint_band_legend(p, self.band, 6, self.headroom() + 4, self.every)

    def _paint_playhead(self, p: QPainter, cx: float, cy: float, radius: float) -> None:
        if self.band is not None and len(self.band.wheel.times):
            paint_sounding(p, self.band, self.playhead, cx, cy, radius, self.every)

    # --- the mouse ---

    def place_under(self, x: float, y: float) -> tuple[Ring, int, int | None] | None:
        """(the ring, the place, the bar that a click there plays) at (x, y)."""
        if self.band is None:
            return None
        cx, cy, radius = self._frame(self.width(), self.height())
        r, k = math.hypot(x - cx, y - cy), self.band.place_at(math.atan2(x - cx, cy - y))
        ring = self.band.ring_at(r / radius)
        if ring is None:
            return None
        bars = None
        if self.every:
            ri, ro = room(ring, radius)
            which = ring.bins(int((ro - ri) / BAR))
            bars = which == np.clip(int((r - ri) / (ro - ri) * (which[-1] + 1)), 0, which[-1])
        elif self.playhead is not None:
            bar = self.band.cell(self.playhead)[0]
            if self.band.beat(bar, k) is not None:
                return ring, k, bar
        return ring, k, ring.first_bar(k, bars)

    def beat_under(self, x: float, y: float) -> int | None:
        """The beat of the song that a click there plays from."""
        at = self.place_under(x, y)
        return None if at is None or at[2] is None else self.band.beat(at[2], at[1])

    def text_under(self, x: float, y: float, b: int) -> str:
        return describe_place(self.band, *self.place_under(x, y))

    def _span_under(self, x: float, y: float) -> tuple[int, float, float] | None:
        at = self.place_under(x, y)
        turn = None if at is None or at[2] is None else self.band.turn(at[2], at[1])
        return None if turn is None else (self.band.track_id, *turn)

"""Drawing rhythm wheels and groove signatures (`analysis.rhythm_wheel`): one song's wheel large
(`WheelView`), or signatures as the herbarium's thumbnails (`paint_signature`).

`paint_wheel` draws a wheel with any QPainter (screen, PNG, SVG): each step of each beat an annular
cell, at its place in the group (angle) and in its group's ring (radius), coloured by its strength,
on the inferno colour map (*Strength*) or as the lightness of its part's colour (*Parts*); ticks on
the rim mark the beats. `paint_signature` draws the mean strength round the group as a closed curve,
with a translucent band between its quartiles, and spokes at the beats. The wheel's legend shows the
likeness the group is read from (`paint_likeness`).
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen

from ..analysis.pattern import LAGS
from ..analysis.rhythm_wheel import RING_IN, RING_OUT, STEPS, RhythmScales, Wheel
from .form_strip import form_rgba
from .portrait_view import BACKGROUND, DIM, HAND, LEGEND_EDGE, LEGEND_FILL, TEXT, PortraitView, _point

COLOURS = {"strength": "Strength", "parts": "Parts"}
FAINT = 0.03            # cells weaker than this are left dark
TICK = QColor(255, 255, 255, 90)
SIGNATURE = QColor(255, 190, 90)
SIGNATURE_BAND = QColor(255, 170, 60, 70)
SIG_IN, SIG_SPAN = 0.25, 0.70      # a signature's radius: SIG_IN + SIG_SPAN · strength (shares)
LIKE_BAR, LIKE_GROUP = QColor(255, 255, 255, 70), QColor(255, 190, 90)     # its bars; those of the group
LIKE_WIDTH, LIKE_HEIGHT = 11.0, 44.0                                       # a bar's place, the bars' height
_INFERNO: list[QColor] = []


def inferno(v: float) -> QColor:
    """The inferno colour map at v (0–1): dark violet to yellow, even in lightness."""
    if not _INFERNO:
        import pyqtgraph as pg

        lut = pg.colormap.get("inferno").getLookupTable(0.0, 1.0, 256)
        _INFERNO.extend(QColor(int(c[0]), int(c[1]), int(c[2])) for c in lut)
    return _INFERNO[int(np.clip(v, 0.0, 1.0) * 255)]


def _cell(cx: float, cy: float, ri: float, ro: float, a0: float, a1: float) -> QPainterPath:
    path = QPainterPath(_point(cx, cy, ri, a0))
    path.lineTo(_point(cx, cy, ro, a0))
    path.lineTo(_point(cx, cy, ro, a1))
    path.lineTo(_point(cx, cy, ri, a1))
    path.closeSubpath()
    return path


def sector(cx: float, cy: float, ri: float, ro: float, angles: list[float]) -> QPainterPath:
    """The outline of neighbouring cells of one ring: out along the first edge, along the rim through
    every cell's corners (`angles`, in order), and back along the inner edge, as the cells are drawn."""
    path = QPainterPath(_point(cx, cy, ri, angles[0]))
    for a in angles:
        path.lineTo(_point(cx, cy, ro, a))
    for a in reversed(angles):
        path.lineTo(_point(cx, cy, ri, a))
    path.closeSubpath()
    return path


def paint_wheel(p: QPainter, w: Wheel, cx: float, cy: float, radius: float, colour: str = "strength") -> None:
    """Draw `w` centred at (cx, cy) with `radius` (pixels)."""
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    form = form_rgba(w.parts) if colour == "parts" and w.parts is not None else None
    col = QColor()
    for b in np.flatnonzero(w.audible):
        r0, r1 = w.radii(int(w.ring[b]))
        ri, ro = r0 * radius, r1 * radius
        hue = sat = None
        if form is not None:
            hue, sat, _l, _a = QColor.fromRgbF(*[float(x) for x in form[b][:3]]).getHslF()
        for k in range(STEPS):
            v = float(w.strength[b, k])
            if v < FAINT:
                continue
            if hue is None:
                p.setBrush(inferno(v))
            else:
                col.setHslF(max(hue, 0.0), sat, 0.08 + 0.6 * v)
                p.setBrush(col)
            p.drawPath(_cell(cx, cy, ri, ro, *w.angles(int(b), k)))
    p.setPen(QPen(TICK, max(1.0, radius * 0.006)))
    for q in range(w.group):                       # the beats on the rim
        a = 2 * math.pi * q / w.group
        p.drawLine(_point(cx, cy, (RING_OUT + 0.015) * radius, a), _point(cx, cy, (RING_OUT + 0.05) * radius, a))
    p.restore()


def paint_signature(p: QPainter, w: Wheel, cx: float, cy: float, radius: float) -> None:
    """Draw `w`'s groove signature centred at (cx, cy) with `radius` (pixels)."""
    p.save()
    n = len(w.signature)
    rad = lambda v: (SIG_IN + SIG_SPAN * float(v)) * radius

    def curve(values) -> QPainterPath:
        path = QPainterPath()
        for i in range(n + 1):
            pt = _point(cx, cy, rad(values[i % n]), 2 * math.pi * (i % n) / n)
            if i == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        path.closeSubpath()
        return path

    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(255, 255, 255, 30), 1.0))
    p.drawEllipse(QPointF(cx, cy), rad(0), rad(0))
    p.drawEllipse(QPointF(cx, cy), rad(1), rad(1))
    p.setPen(QPen(TICK, 1.0))
    for q in range(w.group):
        p.drawLine(QPointF(cx, cy), _point(cx, cy, rad(1), 2 * math.pi * q / w.group))
    if n and np.any(w.signature > 0):
        band = curve(w.high).subtracted(curve(w.low))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(SIGNATURE_BAND)
        p.drawPath(band)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(SIGNATURE, max(1.0, radius * 0.02)))
        p.drawPath(curve(w.signature))
    p.restore()


def _clock(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:04.1f}"


def describe_wheel_beat(w: Wheel, b: int) -> str:
    """A beat's time, place in its group and strengths, for a tooltip."""
    lines = [f"{_clock(float(w.times[b]))}  beat {int(w.place[b]) + 1} of {w.group}, group {int(w.ring[b]) + 1}"]
    if not w.audible[b]:
        return lines[0] + "  silence"
    lines.append(f"Percussive loudness: {w.loudness[b]:.1f} dB")
    lines.append("Strength at the 8 steps: " + " ".join(f"{v:.2f}" for v in w.strength[b]))
    if w.parts is not None and w.parts[b] >= 0:
        lines.append(f"Part {chr(ord('A') + int(w.parts[b]))}")
    return "\n".join(lines)


def wheel_summary(w: Wheel) -> str:
    steady = "–" if not np.isfinite(w.steadiness) else f"{w.steadiness:.2f}"
    return (f"{w.tempo:.0f} beats a minute; steadiness {steady}; {w.points:.1f} points a beat; "
            f"drum level {w.level:.2f}")


def _why(w: Wheel) -> str:
    if not w.auto_group:
        return "chosen"
    return "its rhythm comes round in them" if w.pattern.found else "the usual: no other group stands out"


def _first(w: Wheel) -> str:
    """What is at twelve o'clock, and how sure it is."""
    how = f"{100 * w.sure:.0f} % sure" if w.bars.found else "a guess: no beat stands out"
    return f"the bar's first beat ({how})" if w.turn == 0 else f"turned {w.turn} from the bar's first beat ({how})"


def paint_likeness(p: QPainter, w: Wheel, x: float, y: float) -> None:
    """How alike the grooves of beats 1 to `LAGS` apart are, as bars from (x, y), the group's multiples lit and
    numbered."""
    v = w.pattern.likeness
    low, high = min(0.0, float(v.min())), max(0.0, float(v.max()))
    unit = LIKE_HEIGHT / max(high - low, 1e-9)
    base = y + high * unit
    fm = p.fontMetrics()
    for i, value in enumerate(v):
        lit = (i + 1) % w.group == 0
        left = x + i * LIKE_WIDTH
        size = max(abs(float(value)) * unit, 0.5)
        p.fillRect(QRectF(left + 1.5, base - size if value >= 0 else base, LIKE_WIDTH - 3, size),
                   LIKE_GROUP if lit else LIKE_BAR)
        if lit:
            p.drawText(QRectF(left - 10, y + LIKE_HEIGHT + 1, LIKE_WIDTH + 20, fm.height()),
                       Qt.AlignmentFlag.AlignCenter, str(i + 1))


def paint_wheel_legend(p: QPainter, w: Wheel, sc: RhythmScales, x: float, y: float, colour: str) -> QRectF:
    """The channels in a frame whose top left is (x, y), over the wheel; a colour bar for *Strength*."""
    p.save()
    font = QFont(p.font())
    font.setPointSizeF(8.5)
    p.setFont(font)
    fm = p.fontMetrics()
    rows = [
        f"Angle: the place in a group of {w.group} beats ({_why(w)}), clockwise",
        f"At twelve o'clock: {_first(w)}",
        "Rings: one a group, from the centre (start) to the rim (end)",
        f"Colour: how hard the drums hit (groove × percussive loudness {sc.loud_low:.0f} to {sc.loud_high:.0f} dB)"
        if colour == "strength" else
        "Colour: the part (A B A …); lightness: how hard the drums hit",
        wheel_summary(w).capitalize(),
    ]
    curve = bool(np.isfinite(w.pattern.likeness).all())
    if curve:
        rows.append(f"How alike the rhythm is 1 to {LAGS} beats on (lit: whole groups)")
    pad, bar = 8.0, 10.0
    width = max(max(fm.horizontalAdvance(r) for r in rows), LIKE_WIDTH * LAGS if curve else 0) + 2 * pad
    top = bar + 6 if colour == "strength" else 0.0
    height = pad + top + len(rows) * (fm.height() + 1) + pad
    if curve:
        height += 4 + LIKE_HEIGHT + fm.height()
    frame = QRectF(x, y, width, height)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(LEGEND_EDGE, 1.0))
    p.setBrush(LEGEND_FILL)
    p.drawRoundedRect(frame, 6, 6)
    if colour == "strength":
        grad = QLinearGradient(x + pad, 0, x + width - pad, 0)
        for i in range(11):
            grad.setColorAt(i / 10, inferno(i / 10))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawRect(QRectF(x + pad, y + pad, width - 2 * pad, bar))
    ty = y + pad + top
    p.setPen(TEXT)
    for row in rows:
        p.drawText(QPointF(x + pad, ty + fm.ascent()), row)
        ty += fm.height() + 1
    if curve:
        paint_likeness(p, w, x + pad, ty + 4)
    p.restore()
    return frame


class WheelView(PortraitView):
    """One song's rhythm wheel, as large as fits; the playhead points to the moment in the group and
    outlines the cells of the beat it is in; hover, clicks, the legend and export as in the portrait."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.wheel: Wheel | None = None
        self.rscales: RhythmScales | None = None
        self.colour = "strength"

    @property
    def drawn(self):
        return self.wheel

    def set_wheel(self, wheel: Wheel | None, scales: RhythmScales | None, title: str = "",
                  message: str = "No song") -> None:
        self.wheel, self.rscales, self.title, self.message = wheel, scales, title, message
        self._redraw()

    def set_colour(self, colour: str) -> None:
        self.colour = colour
        self._redraw()

    def render(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.wheel is None:
            p.setPen(DIM)
            p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        cx, cy, radius = self._frame(w, h)
        paint_wheel(p, self.wheel, cx, cy, radius, self.colour)
        p.setPen(TEXT)
        p.drawText(QRectF(8, 4, w - 16, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideRight, int(w - 16)))
        if self.legend and self.rscales is not None:
            paint_wheel_legend(p, self.wheel, self.rscales, 6, 30, self.colour)

    def _paint_playhead(self, p: QPainter, cx: float, cy: float, radius: float) -> None:
        w = self.wheel
        if w is None or not len(w.times):
            return
        b = w.beat_under_hand(self.playhead)
        r0, r1 = w.radii(int(w.ring[b]))
        p.setPen(QPen(HAND, 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(sector(cx, cy, r0 * radius, r1 * radius, w.edges(b)))
        theta = w.hand(self.playhead)
        p.setPen(QPen(HAND, 1.0))
        p.drawLine(_point(cx, cy, 0.04 * radius, theta), _point(cx, cy, RING_IN * radius * 0.9, theta))

    def beat_under(self, x: float, y: float) -> int | None:
        w = self.wheel
        if w is None:
            return None
        cx, cy, radius = self._frame(self.width(), self.height())
        dx, dy = x - cx, y - cy
        return w.beat_at(math.atan2(dx, -dy), math.hypot(dx, dy) / radius)

    def describe(self, b: int) -> str:
        return describe_wheel_beat(self.wheel, b)

    def beat_span(self, b: int) -> tuple[int, float, float]:
        w = self.wheel
        return w.track_id, float(w.times[b]), float(w.durations[b])

"""Drawing the portrait of who leads in a song (`analysis.lead_portrait`): large (`LeadView`), or as the herbarium's thumbnails
(`paint_lead`).

The ribbon is the leader's line, a wedge for each beat in the leader's colour (`part_colours`), paler the softer it is; a drum
solo is a spoke for each beat. Faint circles mark the octaves. On the rim, an arc for each stretch in the colour of who leads it,
and outside it the name, where there is room, written round the circle so that the picture is as large as that of the sound.
The *others* (an option) are drawn behind: everybody who plays without leading, thinner and darker.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen, QPolygonF

from ..analysis.lead_portrait import HIGHEST, LOWEST, LeadPortrait, distance, half_thickness, loudness
from ..analysis.parts import label
from ..analysis.portrait import OUTER
from ..features.pitch import note_name
from .part_colours import COLOURS, shade
from .portrait_view import (BACKGROUND, DIM, LANES_END, LEGEND_EDGE, LEGEND_FILL, PHRASES, PHRASES_FROM, PHRASES_WIDTH, PIECE_LIGHT,
                            RIM, RIM_WIDTH, TEXT, PortraitView, _beats, _clock, _paint_arc, _point)

INNER, EDGE = PHRASES - PHRASES_WIDTH / 2, RIM + RIM_WIDTH / 2      # the ring of who leads: where the parts and the phrases are
GAP = 0.005                 # radians, each side of a stretch
NAMES = 1.012               # the foot of the names outside it …
NAME_SIZE = 0.042           # … and their height, as shares of the radius
OCTAVES = range(36, int(HIGHEST), 12)       # C2 to C6
OCTAVE = QColor(255, 255, 255, 22)
SOFTEST = 0.5               # the quietest leader's share of its colour
SPOKE_WIDTH = 0.65          # of its beat
SEAM = 0.003                # radians a beat's wedge reaches under the next one
OTHERS_THIN, OTHERS_DARK = 0.35, 0.34       # those behind, beside a leader's thickness and colour


def _shown(level: float) -> float:
    return SOFTEST + (1 - SOFTEST) * float(loudness(level))


def _wedge(cx: float, cy: float, ri: float, ro: float, t0: float, t1: float) -> QPolygonF:
    return QPolygonF([_point(cx, cy, ri, t0), _point(cx, cy, ro, t0), _point(cx, cy, ro, t1), _point(cx, cy, ri, t1)])


def _paint_others(p: QPainter, pt: LeadPortrait, cx: float, cy: float, radius: float) -> None:
    lead = pt.lead
    for i in pt.behind():
        r, half = distance(pt.heights[i]) * radius, OTHERS_THIN * half_thickness(lead.levels[i]) * radius
        for b in np.flatnonzero(np.isfinite(pt.heights[i]) & (pt.who != i)).tolist():
            p.setBrush(shade(lead.names[i], OTHERS_DARK * _shown(lead.levels[i, b])))
            p.drawPolygon(_wedge(cx, cy, r[b] - half[b], r[b] + half[b], pt.start[b], pt.end[b] + SEAM))


def _paint_leader(p: QPainter, pt: LeadPortrait, cx: float, cy: float, radius: float) -> None:
    lead = pt.lead
    for b in np.flatnonzero(pt.audible).tolist():
        i = int(lead.who[b])
        t0, t1 = pt.start[b], pt.end[b] + SEAM
        if lead.names[i] == "drums":
            trim = (1 - SPOKE_WIDTH) * (pt.end[b] - pt.start[b]) / 2
            t0, t1 = pt.start[b] + trim, pt.end[b] - trim
        p.setBrush(shade(lead.names[i], _shown(pt.level[b])))
        p.drawPolygon(_wedge(cx, cy, (pt.radius[b] - pt.half[b]) * radius, (pt.radius[b] + pt.half[b]) * radius, t0, t1))


def _name_font(p: QPainter, radius: float) -> QFont:
    font = QFont(p.font())
    font.setPixelSize(max(1, round(NAME_SIZE * radius)))
    return font


def paint_round(p: QPainter, text: str, cx: float, cy: float, r: float, theta: float) -> None:
    """A line of text along the circle of radius r (pixels), its middle at `theta`, outside it and never upside down."""
    fm = QFontMetricsF(p.font())
    below = math.cos(theta) < 0                 # read the other way round, its head towards the centre
    foot = -r if not below else r + fm.capHeight()
    widths = [fm.horizontalAdvance(c) for c in text]
    at = -sum(widths) / 2
    for c, width in zip(text, widths):
        turn = (at + width / 2) / r
        p.save()
        p.translate(cx, cy)
        p.rotate(math.degrees(theta + math.pi - turn if below else theta + turn))
        p.drawText(QPointF(-width / 2, foot), c)
        p.restore()
        at += width


def paint_lead(p: QPainter, pt: LeadPortrait, cx: float, cy: float, radius: float, others: bool = False) -> None:
    """Draw `pt` centred at (cx, cy) with `radius` (pixels); small, without the octaves and the names."""
    large = radius >= PHRASES_FROM
    p.save()
    if large:
        p.setBrush(Qt.BrushStyle.NoBrush)
        for note in OCTAVES:
            r = float(distance(note)) * radius
            p.setPen(QPen(OCTAVE, 1.0))
            p.drawEllipse(QPointF(cx, cy), r, r)
    p.setPen(Qt.PenStyle.NoPen)
    if others:
        _paint_others(p, pt, cx, cy, radius)
    _paint_leader(p, pt, cx, cy, radius)
    names = pt.lead.names
    for a, e, i in pt.stretches:
        gap = min(GAP, float(pt.end[e - 1] - pt.start[a]) / 4)
        _paint_arc(p, pt, a, e, cx, cy, (INNER + EDGE) / 2 * radius, (EDGE - INNER) * radius, COLOURS[names[i]], (gap, gap))
    if large:
        font = _name_font(p, radius)
        p.setFont(font)
        p.setPen(TEXT)
        room = QFontMetricsF(font)
        for a, e, i in pt.stretches:
            t0, t1, name = float(pt.start[a]), float(pt.end[e - 1]), label(names[i])
            if (t1 - t0) * NAMES * radius >= room.horizontalAdvance(name):
                paint_round(p, name, cx, cy, NAMES * radius, (t0 + t1) / 2)
        small = QFont(font)
        small.setPixelSize(max(1, round(0.75 * font.pixelSize())))
        p.setFont(small)
        p.setPen(DIM)
        for note in OCTAVES:                    # (over the ribbon: a turn begins there, mostly with nobody)
            p.drawText(QPointF(cx + 3, cy - float(distance(note)) * radius - 2), note_name(note))
    p.restore()


def describe_lead_beat(pt: LeadPortrait, b: int, others: bool = False) -> str:
    """A beat's time, who leads there, what they play and how loudly, for a tooltip; and with `others`, who else plays."""
    m, s = divmod(pt.times[b], 60)
    lead, i = pt.lead, int(pt.who[b])

    def said(k: int, level: float) -> str:
        note = f"{note_name(float(lead.lines[k, b]))}, " if np.isfinite(lead.lines[k, b]) else ""
        return f"{label(lead.names[k])}: {note}{level:+.0f} dB".replace("-", "−")

    leader = "Nobody leads" if i < 0 else said(i, pt.level[b]) if pt.audible[b] else f"{label(lead.names[i])} rests"
    behind = [said(k, lead.levels[k, b]) for k in pt.behind() if k != i and np.isfinite(lead.lines[k, b])] if others else []
    return "\n".join([f"{int(m)}:{s:04.1f}", leader, *(["Behind:"] if behind else []), *behind])


def describe_stretch(pt: LeadPortrait, a: int, e: int) -> str:
    """A stretch of one leader, for a tooltip."""
    i = next(i for x, _, i in pt.stretches if x == a)
    same = [x for x, _, k in pt.stretches if k == i]
    name = pt.lead.names[i]
    end = pt.times[e] if e < len(pt.times) else pt.times[0] + pt.duration
    which = f" ({same.index(a) + 1} of {len(same)})" if len(same) > 1 else ""
    return (f"{'Drum solo' if name == 'drums' else f'{label(name)} leads'}{which}\n{_clock(pt.times[a])}–{_clock(end)}, {_beats(e - a)}\n"
            "Click to play it")


def paint_lead_legend(p: QPainter, pt: LeadPortrait, x: float, y: float, others: bool) -> QRectF:
    """Who leads and for how much of the song, and what the shape means, in a frame whose top left is (x, y)."""
    p.save()
    font = QFont(p.font())
    font.setPointSizeF(8.5)
    p.setFont(font)
    fm = p.fontMetrics()
    shares = pt.shares()
    rows = [(COLOURS[name], f"{label(name)}: {'under 1' if share < 0.01 else round(100 * share)} % of the song") for name, share in shares.items()]
    behind = [name for name in (pt.lead.names[i] for i in pt.behind()) if name not in shares] if others else []
    rows += [(COLOURS[name], f"{label(name)}: never leads") for name in behind]
    rows += [(None, text) for text in (
        "Ribbon: the tune of who leads" + (", the others behind" if others else ""),
        f"Distance from the centre: its height, {note_name(LOWEST)} to {note_name(HIGHEST)}",
        "Thickness: how loud the leader is",
        *(["Spokes: a drum solo, one a beat"] if "drums" in shares else []),
        "Rim: who leads; open where nobody does", "Time: clockwise from the top")]
    pad, side = 8.0, 0.7 * fm.ascent()
    left = {True: side + 6, False: 0.0}
    width = max(fm.horizontalAdvance(text) + left[c is not None] for c, text in rows) + 2 * pad
    frame = QRectF(x, y, width, len(rows) * (fm.height() + 1) + 2 * pad)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(LEGEND_EDGE, 1.0))
    p.setBrush(LEGEND_FILL)
    p.drawRoundedRect(frame, 6, 6)
    p.setPen(TEXT)
    ty = y + pad
    for colour, text in rows:
        if colour is not None:
            p.fillRect(QRectF(x + pad, ty + fm.ascent() - side, side, side), colour)
        p.drawText(QPointF(x + pad + left[colour is not None], ty + fm.ascent()), text)
        ty += fm.height() + 1
    p.restore()
    return frame


class LeadView(PortraitView):
    """The portrait of who leads, as large as fits; the playhead, hover, clicks, the legend and export as in the portrait of the
    sound. On the ring, and on the names outside it, a click plays the stretch."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.others = False

    def set_lead(self, portrait: LeadPortrait | None, title: str = "", message: str = "No song") -> None:
        self.portrait, self.title, self.message = portrait, title, message
        self._piece = None
        self._redraw()

    def set_others(self, on: bool) -> None:
        self.others = on
        self._redraw()

    def render(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.portrait is None:
            p.setPen(DIM)
            p.drawText(QRectF(12, 0, w - 24, h), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        paint_lead(p, self.portrait, *self._frame(w, h), self.others)
        self._paint_title(p, w)
        if self.legend:
            paint_lead_legend(p, self.portrait, 6, 30, self.others)

    def _paint_overlay(self, p: QPainter) -> None:
        if self._piece is None or self.portrait is None:
            return
        a, e, _ = self._piece
        cx, cy, radius = self._frame(self.width(), self.height())
        gap = min(GAP, float(self.portrait.end[e - 1] - self.portrait.start[a]) / 4)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        _paint_arc(p, self.portrait, a, e, cx, cy, (INNER + EDGE) / 2 * radius, (EDGE - INNER) * radius, PIECE_LIGHT, (gap, gap))

    def reach(self) -> float:
        return LANES_END

    def piece_under(self, x: float, y: float) -> tuple[int, int, bool] | None:
        """The stretch whose arc or name is under (x, y): (first beat, end beat, False)."""
        b = self.beat_under(x, y)
        if b is None:
            return None
        cx, cy, radius = self._frame(self.width(), self.height())
        if math.hypot(x - cx, y - cy) <= OUTER * radius:
            return None
        return next(((a, e, False) for a, e, _ in self.portrait.stretches if a <= b < e), None)

    def text_under(self, x: float, y: float, b: int) -> str:
        piece = self.piece_under(x, y)
        return describe_lead_beat(self.portrait, b, self.others) if piece is None else describe_stretch(self.portrait, *piece[:2])

    def describe(self, b: int) -> str:
        return describe_lead_beat(self.portrait, b, self.others)

"""Drawing portraits (`analysis.portrait`): one song large (`PortraitView`), or a selection as a grid of
small ones (`HerbariumView`).

`paint_portrait` draws a portrait with any QPainter: on the screen, into an image (PNG) or an SVG
file. Each beat is an annular wedge (its angles, its centre radius ± half its thickness), filled in
its HSL colour; the parts are arcs on the rim in the letters' colours of the Form track, their phrases thinner arcs just
inside, in the part's colour, every other one lighter; repeats,
when given, are bands joining a passage to its return (`paint_chords`): each end follows its wedges'
inner edge a small gap inside, runs straight towards the centre within the passage's angles, and the
two ends meet in a curve with a waist inside the disk the ribbon never enters, so a band crosses only
other bands; it is shaded from the passage's colour to its return's.

Of a song that has been separated into parts, four thin **lanes** outside the rim show who plays (`paint_lanes`): the
voice outermost, then the rest, the bass and the drums, each in a light colour of its own, as bright as it is loud there.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QScrollArea, QSizePolicy, QToolTip, QWidget

from ..analysis import keys as K
from ..analysis.meters import format_value
from ..analysis.chords import ChordOptions, Found
from ..analysis.parts import LABELS, PLAYS
from ..analysis.portrait import OUTER, ChordBand, Portrait, Scales, Turn
from ..parts import PARTS
from .form_strip import form_rgba
from .part_colours import COLOURS, of_levels
from .part_colours import GROUND as BACKGROUND

TEXT = QColor("#c8c8d0")
DIM = QColor("#8a8a94")
RIM = 0.979           # the parts' arcs, as a share of the radius (outside the ribbon's OUTER)
RIM_WIDTH = 0.022     # … their width
PHRASES = 0.955       # the phrases' arcs, inside the parts'
PHRASES_WIDTH = 0.014
PHRASE_GAP = 0.005    # radians, each side
PHRASE_LIGHT = 0.45   # every other phrase is this share of the way to white
PIECE_LIGHT = QColor(255, 255, 255, 110)   # laid over the part or phrase under the mouse
PHRASES_FROM = 150    # pixels: smaller portraits (the herbarium's) go without them
LANES = 0.999         # the lanes of who plays, outside the rim: where the innermost starts …
LANE_STEP = 0.020     # … from one to the next …
LANE_WIDTH = 0.016    # … and a lane's width
LANES_END = LANES + (len(PARTS) - 1) * LANE_STEP + LANE_WIDTH
LANES_ROW = "     ".join(LABELS.values())    # the legend's row of their names, each after a patch of its colour
RIM_GAP = 0.012       # the gap between two parts (radians, each side)
CHORD_GAP = 0.012     # between a wedge's inner edge and its chord's end, as a share of the radius
CHORD_WAIST = 0.25    # a chord's curve: its control points at this share of the inner disk's radius
LIGHT = 0.82          # the lightness the chords' colours are lifted towards (`ChordOptions.lighten`)
OPACITY = 0.92        # the wedges'
HAND = QColor(255, 255, 255, 200)
PLAYING = QColor(255, 255, 255, 235)       # the playing beat's wedge, its arrowhead and its threads
ECHO = QColor(255, 255, 255, 150)          # the beat it returns as (or came from), and its arrowhead
BAND_LIGHT = QColor(255, 255, 255, 60)     # laid over a chord the playing beat is in
ARROW_HALF = 0.018                         # the arrowhead's half width at the rim (radians)
LEGEND_FILL = QColor(18, 18, 22, 175)     # the legend's background: the portrait shows through
LEGEND_EDGE = QColor(255, 255, 255, 40)
TITLE = 26.0          # pixels: the line of the title, over the picture


def _point(cx: float, cy: float, r: float, theta: float) -> QPointF:
    return QPointF(cx + r * math.sin(theta), cy - r * math.cos(theta))


def wedge_path(pt: Turn, b: int, cx: float, cy: float, radius: float) -> QPainterPath:
    """Beat b's wedge: its angles, its centre radius ± half its thickness, straight from corner to corner."""
    rc, h = pt.radius[b] * radius, pt.half[b] * radius
    t0, t1 = float(pt.start[b]), float(max(pt.end[b], pt.start[b] + 1e-3))
    ri, ro = max(rc - h, 0.0), rc + h
    path = QPainterPath(_point(cx, cy, ri, t0))
    path.lineTo(_point(cx, cy, ro, t0))
    path.lineTo(_point(cx, cy, ro, t1))
    path.lineTo(_point(cx, cy, ri, t1))
    path.closeSubpath()
    return path


def phrase_places(pt: Portrait) -> list[tuple[int, int, int, int, int]]:
    """(first beat, end beat, part, its number in the part from 0, phrases in the part) of each phrase."""
    of = [part for _, _, part in pt.phrases]
    out, seen = [], {}
    for a, b, part in pt.phrases:
        k = seen.get(part, 0)
        seen[part] = k + 1
        out.append((a, b, part, k, of.count(part)))
    return out


def _paint_arc(p: QPainter, pt: Turn, a: int, b: int, cx: float, cy: float, r: float, width: float,
               colour: np.ndarray | QColor, gaps: tuple[float, float]) -> None:
    """Beats a to b (excluded) as an arc of radius r (pixels), less a gap (radians) at each end."""
    start, stop = float(pt.start[a]) + gaps[0], float(pt.end[b - 1]) - gaps[1]
    if stop <= start:
        return
    if not isinstance(colour, QColor):
        colour = QColor.fromRgbF(*[float(v) for v in colour])
    pen = QPen(colour, width)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(QRectF(cx - r, cy - r, 2 * r, 2 * r), int((90 - math.degrees(start)) * 16),
              int(-math.degrees(stop - start) * 16))


def paint_portrait(p: QPainter, pt: Portrait, cx: float, cy: float, radius: float,
                   chords: list[ChordBand] | None = None, rim: bool = True,
                   style: ChordOptions | None = None) -> None:
    """Draw `pt` centred at (cx, cy) with `radius` (pixels), with `chords` (`merge_chords`) if given,
    coloured as `style` says (its `lighten` and `opacity`; the defaults if None)."""
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    color = QColor()
    for i in np.flatnonzero(pt.audible):
        path = wedge_path(pt, int(i), cx, cy, radius)
        color.setHslF(float(pt.hue[i]), float(min(pt.saturation[i], 1.0)), float(min(pt.lightness[i], 1.0)), OPACITY)
        p.setBrush(color)
        p.drawPath(path)
    if rim and pt.parts:
        rgb = form_rgba(np.array([letter for _, _, letter in pt.parts]))[:, :3]
        for (a, b, _), c in zip(pt.parts, rgb):
            _paint_arc(p, pt, a, b, cx, cy, RIM * radius, max(1.5, RIM_WIDTH * radius), c, (RIM_GAP, RIM_GAP))
        if radius >= PHRASES_FROM:
            for a, b, part, k, _ in phrase_places(pt):
                first, end, _ = pt.parts[part]     # a part's first and last phrase end with it
                gaps = (RIM_GAP if a == first else PHRASE_GAP, RIM_GAP if b == end else PHRASE_GAP)
                c = rgb[part] + (1 - rgb[part]) * PHRASE_LIGHT * (k % 2)
                _paint_arc(p, pt, a, b, cx, cy, PHRASES * radius, PHRASES_WIDTH * radius, c, gaps)
    if chords:
        paint_chords(p, pt, chords, cx, cy, radius, style)
    p.restore()


def paint_lanes(p: QPainter, pt: Portrait, levels: np.ndarray, cx: float, cy: float, radius: float) -> None:
    """Who plays: `levels` ((4, beats) dB, `analysis.parts.over_beats`) as lanes outside the rim."""
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    for lane, part in enumerate(reversed(LABELS)):          # outwards, so that the first label is outermost
        ri = (LANES + lane * LANE_STEP) * radius
        ro = ri + LANE_WIDTH * radius
        rgb = of_levels(levels[PARTS.index(part)], COLOURS[part])
        for b in range(len(rgb)):
            t0, t1 = float(pt.start[b]), float(pt.end[b])
            if b + 1 < len(rgb):
                t1 += 0.3 * (float(pt.end[b + 1]) - t1)     # under the next one: no seam between two beats
            p.setBrush(QColor(*rgb[b].tolist()))
            p.drawPolygon(QPolygonF([_point(cx, cy, ri, t0), _point(cx, cy, ro, t0), _point(cx, cy, ro, t1),
                                     _point(cx, cy, ri, t1)]))
    p.restore()


def lane_at(r: float) -> str | None:
    """The part whose lane is at radius r (share), if any."""
    lane = int(math.floor((r - LANES) / LANE_STEP))
    return list(reversed(LABELS))[lane] if 0 <= lane < len(LABELS) else None


def describe_lane(pt: Portrait, levels: np.ndarray, b: int, part: str) -> str:
    """How loud a part is at a beat, for a tooltip."""
    m, s = divmod(pt.times[b], 60)
    level = float(levels[PARTS.index(part), b])
    said = f"{level:+.0f} dB beside the song's loudness".replace("-", "−") if level > PLAYS else "does not play"
    return f"{int(m)}:{s:04.1f}\n{LABELS[part]}: {said}"


def chord_disk(pt: Portrait) -> float:
    """The radius (share) of the disk inside every wedge, less the gap: where chords may curve."""
    inner = (pt.radius - pt.half)[pt.audible]
    return max(float(inner.min()) - CHORD_GAP, 0.05) if len(inner) else 0.25


def _end(pt: Portrait, first: int, end: int, rd: float, cx: float, cy: float, radius: float) -> list[QPointF]:
    """A chord's end, clockwise: each beat's wedge's inner edge less the gap, straight from corner to
    corner as the wedges are drawn (a silent beat, which has no wedge, at the disk)."""
    out = []
    for b in range(first, end):
        r = max(float(pt.radius[b] - pt.half[b]) - CHORD_GAP, rd) if pt.audible[b] else rd
        out += [_point(cx, cy, r * radius, float(pt.start[b])), _point(cx, cy, r * radius, float(pt.end[b]))]
    return out


def chord_path(pt: Portrait, band: ChordBand, cx: float, cy: float, radius: float, rd: float) -> QPainterPath:
    """One chord's outline: out of the disk (radius share `rd`) to the passage's end, along it, back
    into the disk; a curve to the return, out, along it, back; a curve home. The curves' control points
    lie inside the disk, so the curves do too (a Bézier curve lies within its points' hull), and
    their tangents are radial where they meet the straight sides."""
    r, k = rd * radius, CHORD_WAIST * rd * radius
    a0, a1 = float(pt.start[band.a0]), float(pt.end[band.a1 - 1])
    b0, b1 = float(pt.start[band.b0]), float(pt.end[band.b1 - 1])
    path = QPainterPath(_point(cx, cy, r, a0))
    for q in _end(pt, band.a0, band.a1, rd, cx, cy, radius):
        path.lineTo(q)
    path.lineTo(_point(cx, cy, r, a1))
    path.cubicTo(_point(cx, cy, k, a1), _point(cx, cy, k, b0), _point(cx, cy, r, b0))
    for q in _end(pt, band.b0, band.b1, rd, cx, cy, radius):
        path.lineTo(q)
    path.lineTo(_point(cx, cy, r, b1))
    path.cubicTo(_point(cx, cy, k, b1), _point(cx, cy, k, a0), _point(cx, cy, r, a0))
    path.closeSubpath()
    return path


def chord_echoes(bands: list[ChordBand], b: int) -> list[tuple[ChordBand, int]]:
    """The chords beat b is in, each with the beat b returns as (b in the passage) or came from (b in
    the return): the same place in the other end."""
    out = []
    for band in bands:
        if band.a0 <= b < band.a1 and band.b0 + (b - band.a0) < band.b1:
            out.append((band, band.b0 + (b - band.a0)))
        elif band.b0 <= b < band.b1 and band.a0 + (b - band.b0) < band.a1:
            out.append((band, band.a0 + (b - band.b0)))
    return out


def _middle(pt: Portrait, b: int) -> float:
    return (float(pt.start[b]) + float(pt.end[b])) / 2


def thread_path(pt: Portrait, b: int, e: int, cx: float, cy: float, radius: float, rd: float) -> QPainterPath:
    """A line through a chord from beat b to beat e, as the chord's own sides run: from b's end of the
    band straight to the disk (radius share `rd`), a Bézier curve with its waist to e's angle, out to
    e's end."""
    r, k = rd * radius, CHORD_WAIST * rd * radius

    def edge(x: int) -> float:
        return (max(float(pt.radius[x] - pt.half[x]) - CHORD_GAP, rd) if pt.audible[x] else rd) * radius

    tb, te = _middle(pt, b), _middle(pt, e)
    path = QPainterPath(_point(cx, cy, edge(b), tb))
    path.lineTo(_point(cx, cy, r, tb))
    path.cubicTo(_point(cx, cy, k, tb), _point(cx, cy, k, te), _point(cx, cy, r, te))
    path.lineTo(_point(cx, cy, edge(e), te))
    return path


def arrow_path(theta: float, cx: float, cy: float, radius: float) -> QPainterPath:
    """An arrowhead pointing inwards at `theta`: its base on the rim's outer edge, its tip just outside
    the ribbon's farthest reach (`OUTER`), so it notches the part's arc and crosses the gap."""
    r_out, r_tip = (RIM + RIM_WIDTH / 2) * radius, (OUTER + 0.003) * radius
    path = QPainterPath(_point(cx, cy, r_out, theta - ARROW_HALF))
    path.lineTo(_point(cx, cy, r_out, theta + ARROW_HALF))
    path.lineTo(_point(cx, cy, r_tip, theta))
    path.closeSubpath()
    return path


def passage_colour(pt: Portrait, first: int, end: int, alpha: float = ChordOptions.opacity,
                   lighten: float = 0.0) -> QColor:
    """The mean colour of a passage's wedges (grey if all are silent), its lightness lifted the share
    `lighten` of the way towards `LIGHT` (so that a dark song's chords stand out)."""
    c, rgb = QColor(), []
    for b in range(first, end):
        if pt.audible[b]:
            c.setHslF(float(pt.hue[b]), float(min(pt.saturation[b], 1.0)), float(min(pt.lightness[b], 1.0)))
            rgb.append((c.redF(), c.greenF(), c.blueF()))
    m = np.mean(rgb, axis=0) if rgb else (0.6, 0.6, 0.6)
    out = QColor.fromRgbF(float(m[0]), float(m[1]), float(m[2]), alpha)
    if lighten > 0:
        h, sat, light, _a = out.getHslF()
        if light < LIGHT:
            out.setHslF(max(h, 0.0), sat, light + (LIGHT - light) * lighten, alpha)
    return out


def paint_chords(p: QPainter, pt: Portrait, bands: list[ChordBand], cx: float, cy: float, radius: float,
                 style: ChordOptions | None = None) -> None:
    """The chords as bands, the longest on top, each shaded from its passage's colour to its return's,
    lightened and as opaque as `style` says."""
    style = style or ChordOptions()
    n = len(pt.start)
    rd = chord_disk(pt)
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    for band in sorted(bands, key=lambda b: b.beats):
        if band.b1 > n or band.a1 <= band.a0 or band.b1 <= band.b0:
            continue
        am = (float(pt.start[band.a0]) + float(pt.end[band.a1 - 1])) / 2
        bm = (float(pt.start[band.b0]) + float(pt.end[band.b1 - 1])) / 2
        shade = QLinearGradient(_point(cx, cy, rd * radius, am), _point(cx, cy, rd * radius, bm))
        shade.setColorAt(0.0, passage_colour(pt, band.a0, band.a1, style.opacity, style.lighten))
        shade.setColorAt(1.0, passage_colour(pt, band.b0, band.b1, style.opacity, style.lighten))
        p.setBrush(shade)
        p.drawPath(chord_path(pt, band, cx, cy, radius, rd))
    p.restore()


def _beats(n: int) -> str:
    return f"{n} beat" if n == 1 else f"{n} beats"


def chords_caption(found: Found | None, opts: ChordOptions, source: str = "") -> str:
    """The legend's row for the chords: what is drawn and how it was found (the held sounds, the gaps
    and the threshold always, the other options when they differ from the defaults), and the space
    they were found in when not the current one."""
    how = [{"blocks": "blocks dropped", "stays": "stays dropped", "keep": "held sounds kept"}[opts.held],
           f"gaps of {_beats(opts.gap)}" if opts.gap else "no gaps bridged",
           f"{round(opts.rate * 100)} %"]
    d = ChordOptions()
    if opts.line != d.line:
        how.append(f"lines of {_beats(opts.line)}")
    if opts.shortest != d.shortest:
        how.append(f"from {_beats(opts.shortest)}")
    if opts.most != d.most:
        how.append(f"the {opts.most} longest")
    if source:
        how.append(f"in '{source}'")
    what = "Chords"
    if opts.show == "next":
        lag = (found.lag if found is not None else None) or opts.lag
        apart = f"{_beats(lag)} apart" if lag else "no repeat period"
        tol = f" ± {opts.tolerance}" if opts.tolerance and lag else ""
        what = f"Chords, each repeat to the next ({apart}{tol})"
    if found is None:
        return f"{what}: being found ({', '.join(how)})"
    if not found.bands:
        return f"{what}: none found ({', '.join(how)})"
    bands = "1 band" if len(found.bands) == 1 else f"{len(found.bands)} bands"
    return f"{what}: {bands}, {round(found.coverage * 100)} % of the beats ({', '.join(how)})"


def describe_beat(pt: Portrait, i: int) -> str:
    """A beat's time and values, for a tooltip."""
    t = pt.times[i]
    m, s = divmod(t, 60)
    lines = [f"{int(m)}:{s:04.1f}"]
    if not pt.audible[i]:
        return lines[0] + "  silence"
    for name in ("loudness", "brightness", "register"):
        lines.append(f"{name.capitalize()}: {format_value(name, float(pt.values[name][i]))}")
    clarity = float(pt.clarity[i])
    key = K.place_name(int(pt.places[i])) if clarity >= K.CLEAR else "unclear"
    lines.append(f"Key: {key} (clarity {clarity:.2f})")
    part = next((letter for a, b, letter in pt.parts if a <= i < b), None)
    if part is not None:
        lines.append(f"Part {chr(ord('A') + part)}")
    phrase = next((q for q in phrase_places(pt) if q[0] <= i < q[1]), None)
    if phrase is not None:
        a, b, _, k, of = phrase
        lines.append(f"Phrase {k + 1} of {of} in it: {b - a} beats")
    return "\n".join(lines)


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def piece_at(pt: Portrait, b: int, r: float, phrases: bool = True) -> tuple[int, int, bool] | None:
    """The piece of the song whose arc is at beat b and radius r (share): (first beat, end beat, whether it is a
    phrase), or None nearer the centre than the rings. `phrases`: their ring is drawn."""
    if r <= OUTER or not pt.parts:
        return None
    phrase = phrases and bool(pt.phrases) and r < (PHRASES + PHRASES_WIDTH / 2 + RIM - RIM_WIDTH / 2) / 2
    return next(((a, e, phrase) for a, e, _ in (pt.phrases if phrase else pt.parts) if a <= b < e), None)


def describe_piece(pt: Portrait, a: int, e: int, phrase: bool) -> str:
    """A part or a phrase, for a tooltip: which it is, its times, its beats."""
    end = pt.times[e] if e < len(pt.times) else pt.times[0] + pt.duration
    if phrase:
        _, _, part, k, of = next(q for q in phrase_places(pt) if q[0] == a)
        name = f"Phrase {k + 1} of {of} in part {chr(ord('A') + pt.parts[part][2])}"
    else:
        letter = next(v for x, _, v in pt.parts if x == a)
        same = [x for x, _, v in pt.parts if v == letter]
        name = f"Part {chr(ord('A') + letter)}" + (f" ({same.index(a) + 1} of {len(same)})" if len(same) > 1 else "")
    return f"{name}\n{_clock(pt.times[a])}–{_clock(end)}, {_beats(e - a)}\nClick to play it"


def paint_legend(p: QPainter, sc: Scales, x: float, y: float, chords: str | None = None,
                 lanes: bool = False) -> QRectF:
    """The channels and their scales in a frame whose top left is (x, y), over whatever is drawn there:
    a wheel of the twelve places, then a line a channel, on a dark background that lets the portrait
    show through (`LEGEND_FILL`). `chords`: the chords' row (`chords_caption`), if they are shown; `lanes`:
    whether those of who plays are.
    Returns the frame."""
    p.save()
    font = QFont(p.font())
    font.setPointSizeF(8.5)
    p.setFont(font)
    fm = p.fontMetrics()
    lo, hi = sc.low, sc.high
    rows = [
        "Hue: key on the circle of fifths",
        "Saturation: how clear the key is",
        f"Lightness: brightness {format_value('brightness', lo['brightness'])}–"
        f"{format_value('brightness', hi['brightness'])}",
        f"Distance from the centre: register {format_value('register', lo['register'])}–"
        f"{format_value('register', hi['register'])}",
        f"Thickness: loudness {format_value('loudness', lo['loudness'])} to "
        f"{format_value('loudness', hi['loudness'])}",
        "Rim: the song's parts (A B A …); inside it, their phrases",
    ]
    if lanes:
        rows += ["Outside it, who plays, the brighter the louder; inwards:", LANES_ROW]
    if chords:
        rows.append(chords)
    rows.append("Time: clockwise from the top")
    pad, r = 8.0, 34.0
    wheel = 2 * (r + 16)                                   # the wheel and its labels
    width = max(wheel, max(fm.horizontalAdvance(row) for row in rows)) + 2 * pad
    height = pad + wheel + 4 + len(rows) * (fm.height() + 1) + pad
    frame = QRectF(x, y, width, height)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(LEGEND_EDGE, 1.0))
    p.setBrush(LEGEND_FILL)
    p.drawRoundedRect(frame, 6, 6)
    cx, cy = x + pad + wheel / 2, y + pad + wheel / 2
    color = QColor()
    for k in range(K.PLACES):                         # the wheel: each place in its hue, clockwise from C
        t0, t1 = 2 * math.pi * (k - 0.5) / K.PLACES, 2 * math.pi * (k + 0.5) / K.PLACES
        path = QPainterPath(_point(cx, cy, 0.55 * r, t0))
        path.lineTo(_point(cx, cy, r, t0))
        path.lineTo(_point(cx, cy, r, t1))
        path.lineTo(_point(cx, cy, 0.55 * r, t1))
        path.closeSubpath()
        color.setHslF(k / K.PLACES, 0.95, 0.53, 1.0)
        p.fillPath(path, color)
        p.setPen(TEXT)
        q = _point(cx, cy, r + 9, (t0 + t1) / 2)
        p.drawText(QRectF(q.x() - 10, q.y() - 7, 20, 14), Qt.AlignmentFlag.AlignCenter, K.TONICS[k])
    ty = y + pad + wheel + 4
    p.setPen(TEXT)
    for row in rows:
        if row == LANES_ROW:
            at, side = x + pad, 0.6 * fm.ascent()
            for part, name in LABELS.items():
                p.fillRect(QRectF(at, ty + fm.ascent() - side, side, side), COLOURS[part])
                p.drawText(QPointF(at + side + 4, ty + fm.ascent()), name)
                at += side + 4 + fm.horizontalAdvance(name) + 12
        else:
            p.drawText(QPointF(x + pad, ty + fm.ascent()), row)
        ty += fm.height() + 1
    p.restore()
    return frame


class PortraitView(QWidget):
    """One song's portrait, as large as fits; the playhead as a hand; hover names a beat; a click plays
    it, a double-click plays on from it (`beatClicked(track, seconds, beat seconds)`,
    `beatDoubleClicked(track, seconds)`). On the rings, the same with the part or the phrase, lit under the
    mouse."""

    beatClicked = Signal(int, float, float)
    beatDoubleClicked = Signal(int, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.portrait: Turn | None = None
        self.scales: Scales | None = None
        self.chords: Found | None = None  # the chords found (None: being found)
        self.chords_from = ""             # the space the chords were found in, when not the current one
        self.chord_options = ChordOptions()
        self.lanes: np.ndarray | None = None      # who plays: (4, beats) dB, of a song separated into parts
        self.bands: list[ChordBand] = []  # the chords as drawn
        self.title = ""
        self.titled = True                # the title is written over the picture
        self.message = "No song"
        self.legend = True
        self.playhead: float | None = None
        self._piece: tuple[int, int, bool] | None = None      # the part or phrase under the mouse
        self._cache: QPixmap | None = None

    # --- content ---

    @property
    def drawn(self):
        """What it draws; None if there is nothing to draw."""
        return self.portrait

    def set_portrait(self, portrait: Portrait | None, scales: Scales | None, title: str = "",
                     message: str = "No song") -> None:
        self.portrait, self.scales, self.title, self.message = portrait, scales, title, message
        self.chords, self.chords_from, self.bands = None, "", []
        self.lanes = None
        self._piece = None
        self._redraw()

    def set_lanes(self, levels: np.ndarray | None) -> None:
        """How loud each part of the song is at each beat (`analysis.parts.over_beats`), None if not separated."""
        if levels is not None or self.lanes is not None:
            self.lanes = levels
            self._redraw()

    def set_chords(self, found: Found | None, source: str = "", options: ChordOptions | None = None) -> None:
        """The chords found for this portrait (`chords.find`), the space they were found in when not the
        current one, and the options they were found and are drawn with."""
        self.chords, self.chords_from = found, source
        if options is not None:
            self.chord_options = options
        self.bands = list(found.bands) if found is not None else []
        self._redraw()

    def update_chord_style(self) -> None:
        """`chord_options` changed what is drawn of the same chords."""
        self._redraw()

    def set_legend(self, on: bool) -> None:
        self.legend = on
        self._redraw()

    def set_titled(self, on: bool) -> None:
        """Without its title (one that stands elsewhere), the picture takes the title's line too."""
        self.titled = on
        self._redraw()

    def set_playhead(self, seconds: float | None) -> None:
        if seconds != self.playhead:
            self.playhead = seconds
            self.update()

    def _redraw(self) -> None:
        self._cache = None
        self.update()

    # --- geometry ---

    def headroom(self) -> float:
        """The pixels kept for the title."""
        return TITLE if self.titled else 0.0

    def _frame(self, w: float, h: float) -> tuple[float, float, float]:
        """(centre x, centre y, radius) for a canvas of w × h, under the title's line (the legend
        is drawn over the portrait, which keeps its size). The lanes have their room even when there are none, so that
        songs compare."""
        top = self.headroom()
        radius = max(10.0, min(w, h - top) / 2 * 0.99 / LANES_END)
        return w / 2, top + (h - top) / 2, radius

    def render(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        """Everything but the playhead, onto any painter of w × h."""
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.portrait is None:
            self._paint_message(p, w, h)
            return
        cx, cy, radius = self._frame(w, h)
        shown = chords and self.chord_options.show != "off"
        paint_portrait(p, self.portrait, cx, cy, radius, self.bands if shown and self.bands else None,
                       style=self.chord_options)
        if self.lanes is not None:
            paint_lanes(p, self.portrait, self.lanes, cx, cy, radius)
        self._paint_title(p, w)
        if self.legend and self.scales is not None:
            row = chords_caption(self.chords, self.chord_options, self.chords_from) if shown else None
            paint_legend(p, self.scales, 6, self.headroom() + 4, row, self.lanes is not None)

    def _paint_message(self, p: QPainter, w: float, h: float) -> None:
        """Why there is nothing to draw, on as many lines as it takes."""
        p.setPen(DIM)
        p.drawText(QRectF(12, 0, w - 24, h), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)

    def _paint_title(self, p: QPainter, w: float) -> None:
        if not self.titled:
            return
        p.setPen(TEXT)
        p.drawText(QRectF(8, 4, w - 16, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideRight, int(w - 16)))

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        ratio = self.devicePixelRatioF()
        if self._cache is None or self._cache.size() != self.size() * ratio:
            pix = QPixmap(self.size() * ratio)
            pix.setDevicePixelRatio(ratio)
            painter = QPainter(pix)
            self.render(painter, self.width(), self.height())
            painter.end()
            self._cache = pix
        p = QPainter(self)
        p.drawPixmap(0, 0, self._cache)
        if self.playhead is not None:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint_playhead(p, *self._frame(self.width(), self.height()))
        self._paint_overlay(p)
        p.end()

    def _paint_overlay(self, p: QPainter) -> None:
        """Drawn over the cached picture on every paint: the part or phrase under the mouse, lit."""
        if self._piece is None or self.portrait is None:
            return
        a, e, phrase = self._piece
        cx, cy, radius = self._frame(self.width(), self.height())
        r, width = (PHRASES, PHRASES_WIDTH) if phrase else (RIM, RIM_WIDTH)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        gap = PHRASE_GAP if phrase else RIM_GAP
        _paint_arc(p, self.portrait, a, e, cx, cy, r * radius, width * radius, PIECE_LIGHT, (gap, gap))

    def playing_beat(self) -> int | None:
        pt = self.portrait
        if pt is None or self.playhead is None or not len(pt.times):
            return None
        return int(np.clip(np.searchsorted(pt.times, self.playhead, side="right") - 1, 0, len(pt.times) - 1))

    def _paint_playhead(self, p: QPainter, cx: float, cy: float, radius: float) -> None:
        """Over the cached picture, on the screen only (never saved): the playing beat's wedge lit, an
        arrowhead at the rim; each chord it is in lit, with a thread to the beat it returns as (or came
        from), that beat lit fainter and given a fainter arrowhead."""
        pt, b = self.portrait, self.playing_beat()
        if b is None:
            return
        rim_edge = QPen(BACKGROUND, 1.0)
        if self.chord_options.show != "off" and self.bands:
            rd = chord_disk(pt)
            for band, e in chord_echoes(self.bands, b):
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(BAND_LIGHT)
                p.drawPath(chord_path(pt, band, cx, cy, radius, rd))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(PLAYING, max(1.2, radius * 0.0035)))
                p.drawPath(thread_path(pt, b, e, cx, cy, radius, rd))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(ECHO)
                if pt.audible[e]:
                    p.drawPath(wedge_path(pt, e, cx, cy, radius))
                p.setPen(rim_edge)
                p.drawPath(arrow_path(_middle(pt, e), cx, cy, radius))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PLAYING)
        if pt.audible[b]:
            p.drawPath(wedge_path(pt, b, cx, cy, radius))
        p.setPen(rim_edge)
        p.drawPath(arrow_path(pt.angle(self.playhead), cx, cy, radius))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._cache = None
        super().resizeEvent(event)

    # --- the mouse ---

    def reach(self) -> float:
        """How far from the centre (share) the mouse still finds a beat."""
        return LANES_END if self.lanes is not None else RIM + 0.03

    def beat_under(self, x: float, y: float) -> int | None:
        """The beat under (x, y): its wedge's angle, and anywhere within the ribbon's reach."""
        pt = self.portrait
        if pt is None:
            return None
        cx, cy, radius = self._frame(self.width(), self.height())
        dx, dy = x - cx, y - cy
        r = math.hypot(dx, dy) / radius
        if r < 0.1 or r > self.reach():
            return None
        return pt.beat_at(math.atan2(dx, -dy))

    def describe(self, b: int) -> str:
        return describe_beat(self.portrait, b)

    def text_under(self, x: float, y: float, b: int) -> str:
        """What the mouse says at (x, y), over beat b: the lane, the part or the phrase there, else the beat."""
        lane = self.lane_under(x, y)
        if lane is not None:
            return describe_lane(self.portrait, self.lanes, b, lane)
        piece = self.piece_under(x, y)
        return self.describe(b) if piece is None else describe_piece(self.portrait, *piece)

    def piece_under(self, x: float, y: float) -> tuple[int, int, bool] | None:
        """The part or the phrase whose arc is under (x, y): (first beat, end beat, whether it is a phrase)."""
        b = self.beat_under(x, y) if self.portrait is not None else None
        if b is None or self.lane_under(x, y) is not None:
            return None
        cx, cy, radius = self._frame(self.width(), self.height())
        return piece_at(self.portrait, b, math.hypot(x - cx, y - cy) / radius, radius >= PHRASES_FROM)

    def lane_under(self, x: float, y: float) -> str | None:
        """The part whose lane is under (x, y)."""
        if self.portrait is None or self.lanes is None:
            return None
        cx, cy, radius = self._frame(self.width(), self.height())
        return lane_at(math.hypot(x - cx, y - cy) / radius)

    def _beats_span(self, a: int, e: int) -> tuple[int, float, float]:
        pt = self.portrait
        end = pt.times[e] if e < len(pt.times) else pt.times[0] + pt.duration
        return pt.track_id, float(pt.times[a]), float(end - pt.times[a])

    def beat_span(self, b: int) -> tuple[int, float, float]:
        """(track, start, duration) of beat b."""
        return self._beats_span(b, b + 1)

    def _span_under(self, x: float, y: float) -> tuple[int, float, float] | None:
        """(track, start, duration) of what is under (x, y): a part or a phrase on the rings, else a beat."""
        piece = self.piece_under(x, y)
        if piece is not None:
            return self._beats_span(piece[0], piece[1])
        b = self.beat_under(x, y)
        return None if b is None else self.beat_span(b)

    def _set_piece(self, piece: tuple[int, int, bool] | None) -> None:
        if piece != self._piece:
            self._piece = piece
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        x, y = event.position().x(), event.position().y()
        self._set_piece(self.piece_under(x, y))
        b = self.beat_under(x, y)
        if b is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPosition().toPoint(), self.text_under(x, y, b), self)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._set_piece(None)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            return
        span = self._span_under(event.position().x(), event.position().y())
        if span is not None:
            self.beatClicked.emit(*span)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            return
        span = self._span_under(event.position().x(), event.position().y())
        if span is not None:
            self.beatDoubleClicked.emit(span[0], span[1])

    # --- export ---

    def save(self, path: str, size: int = 1600) -> None:
        """Write the portrait (legend as shown, over it) to `path`, `size` pixels square: SVG when it ends
        in .svg, else an image."""
        width = size
        if path.lower().endswith(".svg"):
            from PySide6.QtSvg import QSvgGenerator

            gen = QSvgGenerator()
            gen.setFileName(path)
            gen.setSize(QSize(width, size))
            gen.setViewBox(QRectF(0, 0, width, size))
            gen.setTitle(self.title)
            p = QPainter(gen)
            self.render(p, width, size)
            p.end()
            return
        img = QImage(width, size, QImage.Format.Format_ARGB32)
        p = QPainter(img)
        self.render(p, width, size)
        p.end()
        if not img.save(path):
            raise OSError(f"Could not write {path}")


class HerbariumView(QScrollArea):
    """Many songs' pictures (portraits, or groove signatures) in a grid, in order; a click chooses a song (`songClicked`), a double-click
    plays it (`songDoubleClicked`). Thumbnails are drawn a few at a time (`CHUNK` a tick, or as many as `PATIENCE` allows) into a cache,
    so a large library fills in without stopping the window."""

    songClicked = Signal(int)
    songDoubleClicked = Signal(int)
    CHUNK, PATIENCE = 24, 0.05      # thumbnails, and seconds, a tick
    LABEL = 16          # pixels under each thumbnail for its name

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.grid = _Grid(self)
        self.setWidget(self.grid)
        self.setStyleSheet("QScrollArea { background: #121216; border: none; }")

    def set_songs(self, songs: list[tuple[int, str]], make: Callable[[int], object | None],
                  size: int, paint: Callable | None = None) -> None:
        """`songs`: (track id, name) in order; `make(track)` the picture of a song (None: not drawn);
        `paint(painter, picture, cx, cy, radius)` draws it (default: a portrait)."""
        self.grid.set_songs(songs, make, size, paint)

    def set_marks(self, focus: int, playing: int) -> None:
        self.grid.set_marks(focus, playing)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.grid.relayout(self.viewport().width())


class _Grid(QWidget):
    def __init__(self, view: HerbariumView):
        super().__init__()
        self.view = view
        self.setMouseTracking(True)
        self.songs: list[tuple[int, str]] = []
        self.make: Callable[[int], object | None] | None = None
        self.paint: Callable = paint_portrait
        self.size_px = 120
        self.cols = 1
        self.focus = self.playing = -1
        self.cache: dict[int, QPixmap | None] = {}
        self.timer = QTimer(self)
        self.timer.setInterval(0)
        self.timer.timeout.connect(self._fill)

    def set_songs(self, songs, make, size: int, paint: Callable | None = None) -> None:
        self.songs, self.make, self.size_px = list(songs), make, int(size)
        self.paint = paint or paint_portrait
        self.cache = {}
        self.relayout(self.view.viewport().width())
        self.timer.start()

    def set_marks(self, focus: int, playing: int) -> None:
        if (focus, playing) != (self.focus, self.playing):
            self.focus, self.playing = focus, playing
            self.update()

    def cell(self) -> tuple[int, int]:
        return self.size_px + 8, self.size_px + 8 + HerbariumView.LABEL

    def relayout(self, width: int) -> None:
        cw, ch = self.cell()
        self.cols = max(1, width // cw)
        rows = math.ceil(len(self.songs) / self.cols) if self.songs else 0
        self.setMinimumHeight(rows * ch + 8)
        self.update()

    def done(self) -> bool:
        return len(self.cache) >= len(self.songs)

    def _fill(self) -> None:
        """Draw the next thumbnails (those on screen first)."""
        if self.make is None or self.done():
            self.timer.stop()
            return
        cw, ch = self.cell()
        top = max(0, self.view.verticalScrollBar().value() // ch * self.cols)
        order = list(range(top, len(self.songs))) + list(range(0, top))
        ratio = self.devicePixelRatioF()
        drawn, started = 0, time.monotonic()
        for k in order:
            tid = self.songs[k][0]
            if tid in self.cache:
                continue
            pt = self.make(tid)
            if pt is None:
                self.cache[tid] = None
            else:
                pix = QPixmap(QSize(self.size_px, self.size_px) * ratio)
                pix.setDevicePixelRatio(ratio)
                pix.fill(Qt.GlobalColor.transparent)
                p = QPainter(pix)
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                half = self.size_px / 2
                self.paint(p, pt, half, half, half * 0.98)
                p.end()
                self.cache[tid] = pix
            drawn += 1
            if drawn >= HerbariumView.CHUNK or time.monotonic() - started > HerbariumView.PATIENCE:
                break
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.fillRect(event.rect(), BACKGROUND)
        if not self.songs:
            p.setPen(DIM)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No songs")
            return
        cw, ch = self.cell()
        font = QFont(p.font())
        font.setPointSizeF(7.5)
        p.setFont(font)
        first = max(0, event.rect().top() // ch * self.cols)
        last = min(len(self.songs), (event.rect().bottom() // ch + 1) * self.cols)
        for k in range(first, last):
            tid, name = self.songs[k]
            r, c = divmod(k, self.cols)
            x, y = c * cw + 4, r * ch + 4
            pix = self.cache.get(tid)
            if pix is not None:
                p.drawPixmap(x, y, pix)
            elif tid not in self.cache:
                p.setPen(QColor(60, 60, 68))
                p.drawEllipse(QRectF(x + 2, y + 2, self.size_px - 4, self.size_px - 4))
            if tid in (self.focus, self.playing):
                p.setPen(QPen(QColor("#ffffff") if tid == self.focus else QColor("#e0b060"), 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(QRectF(x - 2, y - 2, self.size_px + 4, self.size_px + 4 + HerbariumView.LABEL), 4, 4)
            p.setPen(TEXT if tid == self.focus else DIM)
            p.drawText(QRectF(x, y + self.size_px, self.size_px, HerbariumView.LABEL),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, self.size_px))
        p.end()

    def song_at(self, x: float, y: float) -> int | None:
        cw, ch = self.cell()
        c, r = int(x // cw), int(y // ch)
        k = r * self.cols + c
        if c >= self.cols or not 0 <= k < len(self.songs):
            return None
        return self.songs[k][0]

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        tid = self.song_at(event.position().x(), event.position().y())
        name = next((n for t, n in self.songs if t == tid), None) if tid is not None else None
        if name is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPosition().toPoint(), name, self)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            tid = self.song_at(event.position().x(), event.position().y())
            if tid is not None:
                self.view.songClicked.emit(tid)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            tid = self.song_at(event.position().x(), event.position().y())
            if tid is not None:
                self.view.songDoubleClicked.emit(tid)

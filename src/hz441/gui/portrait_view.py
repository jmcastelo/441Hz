"""Drawing portraits (`analysis.portrait`): one song large (`PortraitView`), or a selection as a grid of
small ones (`HerbariumView`).

`paint_portrait` draws a portrait with any QPainter: on the screen, into an image (PNG) or an SVG
file. Each beat is an annular wedge (its angles, its centre radius ± half its thickness), filled in
its HSL colour; the parts are arcs on the rim in the letters' colours of the Form track; repeats,
when given, are thin curves through the centre joining the middles of a passage and its return.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QScrollArea, QSizePolicy, QToolTip, QWidget

from ..analysis import keys as K
from ..analysis.meters import format_value
from ..analysis.portrait import CHORD_BEATS, Chord, Portrait, Scales
from .form_strip import form_rgba

BACKGROUND = QColor("#121216")
TEXT = QColor("#c8c8d0")
DIM = QColor("#8a8a94")
RIM = 0.97            # the parts' arcs, as a share of the radius (outside the ribbon's OUTER)
RIM_WIDTH = 0.025     # … their width
RIM_GAP = 0.012       # the gap between two parts (radians, each side)
CHORD_RADIUS = 0.27   # where chords meet the ring
OPACITY = 0.92        # the wedges'
HAND = QColor(255, 255, 255, 200)
LEGEND_FILL = QColor(18, 18, 22, 175)     # the legend's background: the portrait shows through
LEGEND_EDGE = QColor(255, 255, 255, 40)


def _point(cx: float, cy: float, r: float, theta: float) -> QPointF:
    return QPointF(cx + r * math.sin(theta), cy - r * math.cos(theta))


def paint_portrait(p: QPainter, pt: Portrait, cx: float, cy: float, radius: float,
                   chords: list[Chord] | None = None, rim: bool = True) -> None:
    """Draw `pt` centred at (cx, cy) with `radius` (pixels)."""
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    color = QColor()
    for i in np.flatnonzero(pt.audible):
        rc, h = pt.radius[i] * radius, pt.half[i] * radius
        t0, t1 = float(pt.start[i]), float(max(pt.end[i], pt.start[i] + 1e-3))
        ri, ro = max(rc - h, 0.0), rc + h
        path = QPainterPath(_point(cx, cy, ri, t0))
        path.lineTo(_point(cx, cy, ro, t0))
        path.lineTo(_point(cx, cy, ro, t1))
        path.lineTo(_point(cx, cy, ri, t1))
        path.closeSubpath()
        color.setHslF(float(pt.hue[i]), float(min(pt.saturation[i], 1.0)), float(min(pt.lightness[i], 1.0)), OPACITY)
        p.setBrush(color)
        p.drawPath(path)
    if rim and pt.parts:
        letters = np.array([letter for _, _, letter in pt.parts])
        rgba = form_rgba(letters)
        rr = RIM * radius
        rect = QRectF(cx - rr, cy - rr, 2 * rr, 2 * rr)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for (a, b, _), c in zip(pt.parts, rgba):
            pen = QPen(QColor.fromRgbF(*[float(v) for v in c[:3]]), max(1.5, RIM_WIDTH * radius))
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            p.setPen(pen)
            start, stop = float(pt.start[a]) + RIM_GAP, float(pt.end[b - 1]) - RIM_GAP
            if stop <= start:
                continue
            p.drawArc(rect, int((90 - math.degrees(start)) * 16), int(-math.degrees(stop - start) * 16))
    if chords:
        n = len(pt.start)
        rc = CHORD_RADIUS * radius
        p.setBrush(Qt.BrushStyle.NoBrush)
        for c in sorted(chords, key=lambda c: c.beats):       # the longest on top
            if c.second + c.beats > n:
                continue
            ma = (pt.start[c.first] + pt.end[c.first + c.beats - 1]) / 2
            mb = (pt.start[c.second] + pt.end[c.second + c.beats - 1]) / 2
            path = QPainterPath(_point(cx, cy, rc, ma))
            path.quadTo(QPointF(cx, cy), _point(cx, cy, rc, mb))
            alpha = int(min(210, 60 + 5 * c.beats))
            p.setPen(QPen(QColor(255, 255, 255, alpha), max(0.6, radius * 0.0035 * min(c.beats, 32) / CHORD_BEATS)))
            p.drawPath(path)
    p.restore()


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
    return "\n".join(lines)


def paint_legend(p: QPainter, sc: Scales, x: float, y: float, chords: bool, chords_from: str = "") -> QRectF:
    """The channels and their scales in a frame whose top left is (x, y), over whatever is drawn there:
    a wheel of the twelve places, then a line a channel, on a dark background that lets the portrait
    show through (`LEGEND_FILL`). `chords_from` names the space the chords were measured in, when
    not the current one. Returns the frame."""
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
        "Rim: the song's parts (A B A …)",
    ]
    if chords:
        where = f", in '{chords_from}'" if chords_from else ""
        rows.append(f"Chords: passages that return ({CHORD_BEATS} beats or more{where})")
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
        p.drawText(QPointF(x + pad, ty + fm.ascent()), row)
        ty += fm.height() + 1
    p.restore()
    return frame


class PortraitView(QWidget):
    """One song's portrait, as large as fits; the playhead as a hand; hover names a beat; a click plays
    it, a double-click plays on from it (`beatClicked(track, seconds, beat seconds)`,
    `beatDoubleClicked(track, seconds)`)."""

    beatClicked = Signal(int, float, float)
    beatDoubleClicked = Signal(int, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.portrait: Portrait | None = None
        self.scales: Scales | None = None
        self.chords: list[Chord] | None = None
        self.chords_from = ""             # the space the chords were measured in, when not the current one
        self.title = ""
        self.message = "No song"
        self.legend = True
        self.playhead: float | None = None
        self._cache: QPixmap | None = None

    # --- content ---

    def set_portrait(self, portrait: Portrait | None, scales: Scales | None, title: str = "",
                     message: str = "No song") -> None:
        self.portrait, self.scales, self.title, self.message = portrait, scales, title, message
        self.chords, self.chords_from = None, ""
        self._redraw()

    def set_chords(self, chords: list[Chord] | None, source: str = "") -> None:
        self.chords, self.chords_from = chords, source
        self._redraw()

    def set_legend(self, on: bool) -> None:
        self.legend = on
        self._redraw()

    def set_playhead(self, seconds: float | None) -> None:
        if seconds != self.playhead:
            self.playhead = seconds
            self.update()

    def _redraw(self) -> None:
        self._cache = None
        self.update()

    # --- geometry ---

    def _frame(self, w: float, h: float) -> tuple[float, float, float]:
        """(centre x, centre y, radius) for a canvas of w × h, a line for the title at the top (the legend
        is drawn over the portrait, which keeps its size)."""
        top = 26.0
        radius = max(10.0, min(w, h - top) / 2 * 0.96)
        return w / 2, top + (h - top) / 2, radius

    def render(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        """Everything but the playhead, onto any painter of w × h."""
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.portrait is None:
            p.setPen(DIM)
            p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        cx, cy, radius = self._frame(w, h)
        paint_portrait(p, self.portrait, cx, cy, radius, self.chords if chords else None)
        p.setPen(TEXT)
        p.drawText(QRectF(8, 4, w - 16, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideRight, int(w - 16)))
        if self.legend and self.scales is not None:
            paint_legend(p, self.scales, 6, 30, bool(self.chords), self.chords_from)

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
        """Drawn over the cached picture on every paint (the tapestry's hovered cells); nothing here."""

    def _paint_playhead(self, p: QPainter, cx: float, cy: float, radius: float) -> None:
        pt = self.portrait
        if pt is not None:
            theta = pt.angle(self.playhead)
            p.setPen(QPen(HAND, 1.5))
            p.drawLine(_point(cx, cy, 0.12 * radius, theta), _point(cx, cy, RIM * radius, theta))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._cache = None
        super().resizeEvent(event)

    # --- the mouse ---

    def beat_under(self, x: float, y: float) -> int | None:
        """The beat under (x, y): its wedge's angle, and anywhere within the ribbon's reach."""
        pt = self.portrait
        if pt is None:
            return None
        cx, cy, radius = self._frame(self.width(), self.height())
        dx, dy = x - cx, y - cy
        r = math.hypot(dx, dy) / radius
        if r < 0.1 or r > RIM + 0.03:
            return None
        return pt.beat_at(math.atan2(dx, -dy))

    def describe(self, b: int) -> str:
        return describe_beat(self.portrait, b)

    def beat_span(self, b: int) -> tuple[int, float, float]:
        """(track, start, duration) of beat b."""
        pt = self.portrait
        end = pt.times[b + 1] if b + 1 < len(pt.times) else pt.times[0] + pt.duration
        return pt.track_id, float(pt.times[b]), float(end - pt.times[b])

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        b = self.beat_under(event.position().x(), event.position().y())
        if b is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPosition().toPoint(), self.describe(b), self)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            return
        b = self.beat_under(event.position().x(), event.position().y())
        if b is not None:
            self.beatClicked.emit(*self.beat_span(b))

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            return
        b = self.beat_under(event.position().x(), event.position().y())
        if b is not None:
            tid, start, _d = self.beat_span(b)
            self.beatDoubleClicked.emit(tid, start)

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
    plays it (`songDoubleClicked`). Thumbnails are drawn a few at a time (`CHUNK` a tick) into a cache,
    so a large library fills in without stopping the window."""

    songClicked = Signal(int)
    songDoubleClicked = Signal(int)
    CHUNK = 24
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
        drawn = 0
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
            if drawn >= HerbariumView.CHUNK:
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

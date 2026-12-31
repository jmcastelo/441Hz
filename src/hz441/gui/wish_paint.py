"""How the strip of wishes above the lanes of a mixed walk is drawn (M57): the picture of the rows that `wish_rows.WishRows` lays out.

Names are blocks and numbers a line, from mark to mark. In grey what the walk did, asked or not: its line behind that of the numbers, or under a
name how much of each bar is as it was asked for. In blue how many songs can do what is asked for (`who_can`), the darker the more: behind numbers
for each height, above names along their upper edge, and in words where there is room.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPalette, QPen

from ..analysis.harmony import NONE, chord_name
from ..parts_walk import BAR
from ..who_can import GRID, Span
from ..wish_words import at, mark_name, row_name, songs_named
from ..wishes import GLIDES, LETTERS, Row
from .chord_band import PALETTE
from .form_strip import form_rgba
from .part_colours import COLOURS

if TYPE_CHECKING:
    from .wish_rows import Hand, WishRows

UNDER = 4                       # the height of the bar under the key, the chords, or a section
STRIPE = 6                      # that of the chords' colours where there is no room for their names,
ROOM = 6                        # which is this much more than a name is wide
DOT = 4.2
CAME = 0.4                      # of its colour is left to what comes back with a section
WORDS = 110                     # the widest a number's words may be
HINT = "Click where it should begin"
NOBODY = QColor("#4a4a52")
EDGING = 3                      # the height of the line above a name that says how many songs can
MANY = 100                      # songs: with so many or more it is as dark as it gets
FEWEST, DARKEST = 0.12, 0.6     # of its colour, with one song and with so many


class Paint:
    """One painting of the rows."""

    def __init__(self, rows: WishRows, painter: QPainter):
        self.rows, self.view, self.p = rows, rows.view, painter
        colour = rows.palette().color
        self.ink, self.ground = colour(QPalette.ColorRole.WindowText), colour(QPalette.ColorRole.Base)
        self.gray, self.faint, self.thin = (_pale(self.ink, share) for share in (0.6, 0.07, 0.4))
        self.line = QColor("#ffd166" if self.ground.lightnessF() < 0.5 else "#a86f00")
        self.blue = QColor("#4d9fff" if self.ground.lightnessF() < 0.5 else "#1c6fd6")
        self.metrics = QFontMetricsF(rows.font())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    def row(self, row: Row) -> None:
        rows, p, box = self.rows, self.p, self.rows.rect_of(row)
        p.setClipping(False)
        p.fillRect(box, self.faint)
        left = Qt.AlignmentFlag.AlignLeft
        self.words(QRectF(4, box.y(), 14, box.height()), "×", self.gray, left)
        self.words(QRectF(0, box.y(), self.view.gutter - 6, box.height()), row_name(row.what, row.lane, self.view.names, short=True), self.gray, Qt.AlignmentFlag.AlignRight)
        p.setClipRect(QRectF(self.view.gutter - (DOT + 1 if row.what in GLIDES else 0), box.y(), box.width() + DOT + 1, box.height()))
        if not row.marks:
            self.words(box.adjusted(8, 0, -8, 0), HINT, self.thin, left)
        ends = [rows.moment(row, k) for k in range(len(row.marks))][1:] + [self.view.extent]
        spans = [(k, self.view.x_of(rows.moment(row, k)), self.view.x_of(end)) for k, end in enumerate(ends[:len(row.marks)])]
        can = rows.can and bool(row.marks)          # (what is known may be of marks that are gone)
        if can and row.what in GLIDES:
            self.songs_behind(row, box)
        if rows.did:
            self.done(row, box, spans)
        (self.numbers if row.what in GLIDES else self.blocks)(row, box, spans)
        if can and row.what not in GLIDES:
            self.songs_above(row, box)

    def words(self, box: QRectF, text: str, colour: QColor, side: Qt.AlignmentFlag) -> None:
        if box.width() > 10:
            self.p.setPen(colour)
            self.p.drawText(box, side | Qt.AlignmentFlag.AlignVCenter, self.metrics.elidedText(text, Qt.TextElideMode.ElideRight, box.width()))

    # how many songs can

    def songs_behind(self, row: Row, box: QRectF) -> None:
        """Behind a row of numbers: for each height, and all along it, the darker the more."""
        limits, spans = self.rows.limits(row), self.rows.spans(row)
        high = max(1, round(box.height() * self.p.device().devicePixelRatioF()))
        values = self.rows.values_at(row, box.top() + (np.arange(high) + 0.5) / high * box.height(), limits)
        for span in spans:
            a, b = self._stretch(span, spans)
            if span.over is None or b <= a:
                continue
            column = np.zeros((high, 1, 4), np.uint8)
            column[:, 0, :3] = self.blue.red(), self.blue.green(), self.blue.blue()
            column[:, 0, 3] = np.round(255 * dark(np.interp(values, GRID[row.what], span.over)))
            image = QImage(column.tobytes(), 1, high, 4, QImage.Format.Format_RGBA8888)
            self.p.drawImage(QRectF(a, box.y(), b - a, box.height()), image)

    def songs_above(self, row: Row, box: QRectF) -> None:
        """Along the upper edge of a row of names."""
        spans = self.rows.spans(row)
        self.p.setPen(Qt.PenStyle.NoPen)
        for span in spans:
            a, b = self._stretch(span, spans)
            if span.songs and span.alone is not None and b > a:
                self.p.setBrush(_pale(self.blue, float(dark(span.songs)) / DARKEST))
                self.p.drawRect(QRectF(a, box.y(), b - a, EDGING))

    def _stretch(self, span: Span, spans: list[Span]) -> tuple[float, float]:
        """From where to where it is seen (pixels), on whole ones of the screen, or a seam would be seen between two."""
        end, ratio = self.rows.width() if span is spans[-1] else self.view.x_of(span.end), self.p.device().devicePixelRatioF()
        return max(round(self.view.x_of(span.start) * ratio) / ratio, self.view.gutter), min(round(end * ratio) / ratio, self.rows.width())

    # what was asked for

    def blocks(self, row: Row, box: QRectF, spans) -> None:
        for k, a, b in spans:
            r = QRectF(a, box.y(), max(b - a - 2, 1.0), box.height() - (UNDER + 1 if row.what in ("key", "chords", "section") and self.rows.did else 0))
            key = self.rows.key_named(row, k)
            colours, fell = self.colours(row, k, key), self.rows.fell(row, k)
            met, own = fell is None or not fell.why, self.rows.out.origin(row, k).kind == "own"
            ink = self.ink
            if row.marks[k].value is None:
                self.p.setPen(QPen(self.thin, 1, Qt.PenStyle.DotLine))
                self.p.setBrush(Qt.BrushStyle.NoBrush)
                ink = self.gray
            else:
                fill = QLinearGradient(r.topLeft(), r.topRight())
                for i, colour in enumerate(colours):
                    fill.setColorAt(i / max(1, len(colours) - 1), _pale(colour, (0.85 if own else CAME) if met else 0.32))
                self.p.setPen(Qt.PenStyle.NoPen if met else QPen(colours[0], 1.4, Qt.PenStyle.DashLine))
                self.p.setBrush(QBrush(fill))
                ink = _on(colours[0]) if met and own else self.ink
            self.p.drawRoundedRect(r.adjusted(0.7, 0.7, -0.7, -0.7), 3, 3)
            if row.what == "chords" and row.marks[k].value is not None:
                r = self.chords(row, k, r, own and met)
            left = max(r.x(), self.view.gutter) + 5
            room = QRectF(left, r.y(), r.right() - left - 2, r.height())
            self.words(room, mark_name(row, k, key), ink, Qt.AlignmentFlag.AlignLeft)
            songs = self.rows.fewest(row, self.view.time_at(a), self.view.time_at(b)) if self.rows.can and row.marks[k].value is not None else None
            if songs is not None and self.metrics.horizontalAdvance(mark_name(row, k, key) + songs_named(songs)) + 4 * ROOM < room.width():
                self.words(room.adjusted(0, 0, -ROOM, 0), songs_named(songs), ink, Qt.AlignmentFlag.AlignRight)

    def chords(self, row: Row, k: int, r: QRectF, strong: bool) -> QRectF:
        """The chords of a mark in their colours: with their names if there is room for each, or as a stripe at the foot of its block. Returns where
        there is room left for what they are."""
        end = self.view.time_at(r.right() + 2)
        cells = [(self.view.x_of(a), self.view.x_of(b), chord) for a, b, chord in self.rows.cells(row, k, end)]
        names = {chord: chord_name(chord, short=True) for _, _, chord in cells}
        named = all(b - a >= self.metrics.horizontalAdvance(names[chord]) + ROOM for a, b, chord in cells[:-1] or cells)
        top = r.y() if named else r.bottom() - STRIPE
        self.p.setPen(Qt.PenStyle.NoPen)
        for a, b, chord in cells:
            if b > self.view.gutter and a < self.rows.width():
                colour, cell = _chord_colour(chord), QRectF(a, top, max(min(b, r.right()) - a - 1, 1.0), r.bottom() - top)
                self.p.setBrush(_pale(colour, 1.0 if strong else CAME))
                self.p.drawRect(cell)
                if named:
                    self.words(cell.adjusted(ROOM / 2, 0, 0, 0), names[chord], _on(colour) if strong else self.ink, Qt.AlignmentFlag.AlignLeft)
                    self.p.setPen(Qt.PenStyle.NoPen)
        return QRectF(r.x(), r.y(), 0.0 if named else r.width(), r.height() - STRIPE)

    def colours(self, row: Row, k: int, key: int | None) -> list[QColor]:
        if row.what == "key":
            return [NOBODY if key is None else QColor.fromRgbF(*np.asarray(PALETTE)[key, :3].tolist())]
        if row.what == "section":
            return [letter_colour(str(row.marks[k].value))]
        if row.what == "chords":
            return [_between(self.ground, self.ink, 0.15)]
        return [COLOURS.get(name, NOBODY) for name in row.names(k)] or [NOBODY]

    def numbers(self, row: Row, box: QRectF, spans) -> None:
        rows, p = self.rows, self.p
        middle = box.center().y()
        limits = rows.limits(row)
        for k, a, b in spans:
            value, fell = row.number(k), rows.fell(row, k)
            if value is None:
                p.setPen(QPen(self.thin, 1, Qt.PenStyle.DotLine))
                p.drawLine(QPointF(a, middle), QPointF(b - 4, middle))
                continue
            y, then = rows.y_of(row, value, limits), row.number(k + 1) if k + 1 < len(row.marks) else None
            p.setPen(QPen(self.line, 2, Qt.PenStyle.DashLine if fell is not None and fell.why else Qt.PenStyle.SolidLine))
            p.drawLine(QPointF(a, y), QPointF(b, rows.y_of(row, then, limits) if row.glides(k) and then is not None else y))
            if then is not None and not row.glides(k):
                p.setPen(QPen(_pale(self.line, 0.45), 1))
                p.drawLine(QPointF(b, y), QPointF(b, rows.y_of(row, then, limits)))
        for k, a, b in spans:
            at, free, kind = rows.point_of(row, k), row.marks[k].value is None, rows.out.origin(row, k).kind
            p.setPen(QPen(self.gray, 1.4) if free else QPen(self.line, 1.6) if kind == "copy" else QPen(self.ground, 1.5))
            p.setBrush(self.ground if free or kind == "copy" else self.line)
            if kind != "set":
                p.drawEllipse(at, DOT, DOT)
            if rows.held(row, k):
                continue                                                    # (the overlay says it)
            high = at.y() < box.y() + 0.45 * box.height()
            h = self.metrics.height()
            left = max(a, self.view.gutter) + 8
            self.words(QRectF(left, min(at.y() + 1, box.bottom() - h) if high else max(at.y() - h - 1, box.y()), min(WORDS, b - left - 2), h),
                       mark_name(row, k), self.gray if free or kind != "own" else self.ink, Qt.AlignmentFlag.AlignLeft)

    # what the walk did

    def done(self, row: Row, box: QRectF, spans) -> None:
        plan = self.view.plan
        if plan is None or plan.did is None:
            return
        if row.what == "key":
            for k, a, b in spans:
                if (key := self.rows.key_of(row, k)) is not None:
                    self.bars(box, a, b, plan, plan.did.keys[:, key])
        elif row.what == "chords":
            for k, a, b in spans:
                if self.rows.fell(row, k) is not None:          # (of others than it was planned by it is not known)
                    self.bars(box, a, b, plan, plan.did.fit)
        elif row.what == "section":
            self.bars(box, self.view.gutter, self.rows.width(), plan, plan.did.back)
        elif row.what == "tempo":
            self.steps(row, self.rows._tempo())
        elif row.what == "busy":
            self.steps(row, plan.did.busy.get(row.lane, ()))
        elif not row.lane and plan.fades is not None:
            self.steps(row, [(plan.fades[0], plan.fades[1], 0.0)], falls=box.bottom() - 1)

    def steps(self, row: Row, spans, falls: float | None = None) -> None:
        """A grey line that is level over each span; `falls`: down to this height."""
        path, last, limits = QPainterPath(), None, self.rows.limits(row)
        for a, b, value in spans:
            y = self.rows.y_of(row, value, limits)
            (path.lineTo if last == a else path.moveTo)(self.view.x_of(a), y)
            path.lineTo(self.view.x_of(b), y if falls is None else falls)
            last = b
        self.p.setPen(QPen(self.thin, 1.2))
        self.p.setBrush(Qt.BrushStyle.NoBrush)
        self.p.drawPath(path)

    def bars(self, box: QRectF, a: float, b: float, plan, share) -> None:
        """At the foot of a row, from a to b (pixels), a share (0–1) of each bar of the walk: the lighter, the more. Nothing where it is NaN."""
        left = self.view.x_of(0.0) + np.asarray(plan.when(np.arange(len(share) + 1) * BAR), float) * self.view.scale
        self.p.setPen(Qt.PenStyle.NoPen)
        for i in np.flatnonzero((left[:-1] < min(b, self.rows.width()) - 1) & (left[1:] > max(a, self.view.gutter) + 1) & ~np.isnan(share)):
            self.p.setBrush(_pale(self.ink, 0.12 + 0.75 * float(share[i])))
            self.p.drawRect(QRectF(left[i], box.bottom() - UNDER, left[i + 1] - left[i] - 1, UNDER))

    # above all

    def borders(self) -> None:
        """Where the sections begin, through the rows below theirs."""
        row = self.rows.out.wishes.row("section")
        if row is not None:
            self.p.setClipRect(QRectF(self.view.gutter, 0, self.rows.width(), self.rows.height()))
            self.p.setPen(QPen(self.thin, 1, Qt.PenStyle.DotLine))
            for k in range(len(row.marks)):
                x = self.view.x_of(self.rows.moment(row, k))
                self.p.drawLine(QPointF(x, self.rows.rect_of(row).bottom()), QPointF(x, self.rows.height()))

    def playhead(self) -> None:
        view = self.view
        self.p.setClipRect(QRectF(view.gutter, 0, self.rows.width(), self.rows.height()))
        for t, pen in ((view.mark, QPen(self.ink, 1, Qt.PenStyle.DotLine)), (view.time if view.plan is not None else None, QPen(self.ink, 2))):
            if t is not None:
                self.p.setPen(pen)
                self.p.drawLine(QPointF(view.x_of(t), 0), QPointF(view.x_of(t), self.rows.height()))

    def overlay(self, hand: Hand) -> None:
        """What the mark in the hand says now, beside it."""
        place, row, spot = hand.now, hand.now.row, self.rows.spot(hand.now)
        unit = " beats a minute" if row.what == "tempo" else ""
        key = self.rows.key_at(place) if row.what == "key" else None
        text = f"{at(place.at, self.view.length)}: {mark_name(row, place.k, key)}{unit}"
        w, h = self.metrics.horizontalAdvance(text) + 14, self.metrics.height() + 6
        x = spot.x() + 12 if spot.x() + 12 + w < self.rows.width() else spot.x() - 12 - w
        y = min(max(spot.y() - h / 2, 1.0), max(1.0, self.rows.height() - h - 1))
        box = QRectF(x, y, w, h)
        self.p.setClipping(False)
        if row.what in GLIDES:
            self.p.setPen(QPen(self.ink, 1.5))
            self.p.setBrush(self.line)
            self.p.drawEllipse(spot, DOT + 1.5, DOT + 1.5)
        self.p.setPen(QPen(self.thin, 1))
        self.p.setBrush(self.ground)
        self.p.drawRoundedRect(box, 3, 3)
        self.words(box.adjusted(7, 0, 0, 0), text, self.ink, Qt.AlignmentFlag.AlignLeft)


def dark(songs):
    """How dark some numbers of songs are drawn, 0–1: with none not at all, and each time that there are so many times more by as much more."""
    return np.where(np.asarray(songs) < 0.5, 0.0, FEWEST + (DARKEST - FEWEST) * np.minimum(np.log(np.maximum(songs, 1)) / math.log(MANY), 1.0))


def letter_colour(letter: str) -> QColor:
    """Of a section: that of the same letter in the form of a song."""
    return QColor.fromRgbF(*form_rgba(np.array([LETTERS.find(letter)]))[0, :3].tolist())


def _chord_colour(chord: int) -> QColor:
    """As in the Timelines; grey where anything may sound."""
    return NOBODY if chord == NONE else QColor.fromRgbF(*np.asarray(PALETTE)[chord, :3].tolist())


def _pale(colour: QColor, share: float) -> QColor:
    colour = QColor(colour)
    colour.setAlphaF(share)
    return colour


def _between(a: QColor, b: QColor, share: float) -> QColor:
    return QColor.fromRgbF(*(of(a) + (of(b) - of(a)) * share for of in (QColor.redF, QColor.greenF, QColor.blueF)))


def _on(colour: QColor) -> QColor:
    """What can be read on a colour."""
    light = 0.299 * colour.redF() + 0.587 * colour.greenF() + 0.114 * colour.blueF()
    return QColor("#101216" if light > 0.5 else "#ffffff")

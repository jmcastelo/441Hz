"""The rows of the strip of wishes (`wishes`): what is asked of a mixed walk, and from when on, above its lanes and on their axis of time.

A row of names (the key, who plays) is made of blocks, one of numbers (tempo, loudness, how busy) of a line with a dot at each mark. In
grey, if one wants it, what the walk did: its tempo, how busy each piece is, where the end fades, and under the key how much of the
harmony lies in it, bar by bar. A mark stands where the change fell, on a bar. What could not be met is dashed, and its tip says why.

By hand: a press where nothing is puts a mark, which can be dragged at once; a drag moves a mark, in time and, a number, up and down; a
click on one, or a right click anywhere after it, asks for its card (`wish_card`); the × beside a row's name takes the row away.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..parts_walk import BAR
from ..parts_wishes import Told
from ..wish_words import at, mark_name, row_name, told
from ..wishes import GLIDES, LIMITS, Mark, Row, Wishes
from .chord_band import PALETTE
from .part_colours import COLOURS

NAMES, NUMBERS = 26, 38         # pixels: how high a row of names is, and one of numbers
BETWEEN = 3                     # two rows
EDGE = 6                        # a row of numbers and its highest or lowest
UNDER = 4                       # the height of the bar under the key
GRAB = 8                        # so near to a mark the hand takes it
STILL = 4                       # so far the hand may move before the mark does
DOT = 4.2
CLOSE = "×  "                   # before a row's name
WORDS = 110                     # the widest a number's words may be
SNAP = {"tempo": 1.0, "loudness": 1.0, "busy": 0.05}       # what a drag goes by
LOUDNESS = (-12.0, 6.0)         # dB, unless a mark is softer
AROUND = 12.0                   # beats a minute seen above and below what a row of tempos holds
TEMPOS = (80.0, 130.0)          # … where it holds none yet
HINT = "Click where it should begin"
NOBODY = QColor("#4a4a52")


@dataclass
class Hand:
    """A mark that is being moved."""
    row: Row
    k: int
    at: QPointF                     # where the button went down
    off: QPointF                    # from there to the mark
    limits: tuple[float, float]     # of the row's numbers, which stay while the hand holds one
    new: bool = False
    along: bool = False             # it has left its moment
    up: bool = False                # … its height


class WishRows(QWidget):
    changed = Signal(object)                    # the wishes, after a change by hand
    cardRequested = Signal(object, int, QPoint, bool)      # the card of a mark: its row, which one, where on the screen, whether it is new

    def __init__(self, view, parent=None):
        """`view`: the lanes (`part_lanes.LanesView`), whose axis of time this stands on."""
        super().__init__(parent)
        self.view = view
        self.wishes = Wishes()
        self.told: dict[tuple[str, str, Mark], Told] = {}       # what came of the marks that the walk was planned with
        self.did = True                 # what the walk did is seen
        self.hand: Hand | None = None
        self._picture: tuple[tuple, QPixmap] | None = None      # the rows as they were drawn last, and for what
        self.setMouseTracking(True)     # (for the pointer's shape)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        view.moved.connect(self.update)

    # --- what is shown ----------------------------------------------------------------------

    def show_wishes(self, wishes: Wishes) -> None:
        self.wishes, self.hand = wishes, None
        self.updateGeometry()
        self._changed()

    def _changed(self) -> None:
        """What is drawn is no longer right."""
        self._picture = None
        self.update()

    def hear(self) -> None:
        """The walk has gone on, or is another."""
        plan, self.told = self.view.plan, {}
        for one in plan.told if plan is not None else ():
            if one.row < len(plan.wishes.rows) and one.mark < len(plan.wishes.rows[one.row].marks):
                row = plan.wishes.rows[one.row]
                self.told[row.what, row.lane, row.marks[one.mark]] = one
        self._changed()

    def show_did(self, on: bool) -> None:
        self.did = on
        self._changed()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        self._changed()                 # (other colours, or letters)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(200, sum(_height(row) + BETWEEN for row in self.wishes.rows))

    # --- geometry ---------------------------------------------------------------------------

    def rect_of(self, row: Row) -> QRectF:
        """A row, from the axis' beginning to the right edge."""
        before = self.wishes.rows[:self.wishes.rows.index(row)]
        return QRectF(self.view.gutter, sum(_height(other) + BETWEEN for other in before), max(0, self.width() - self.view.gutter), _height(row))

    def row_at(self, y: float) -> Row | None:
        return next((row for row in self.wishes.rows if self.rect_of(row).top() <= y < self.rect_of(row).bottom() + BETWEEN), None)

    def close_rect(self, row: Row) -> QRectF:
        """The × of a row."""
        lane = self.rect_of(row)
        return QRectF(0, lane.y(), 18, lane.height())

    def fell(self, row: Row, k: int) -> Told | None:
        """What came of a mark, if the walk was planned with it and has got there."""
        return self.told.get((row.what, row.lane, row.marks[k]))

    def moment(self, row: Row, k: int) -> float:
        """Where a mark stands (s): where the change fell, if that is known."""
        fell = self.fell(row, k)
        return row.marks[k].at if fell is None else fell.at

    def limits(self, row: Row) -> tuple[float, float]:
        """The lowest and the highest number that a row shows."""
        if self.hand is not None and self.hand.row is row:
            return self.hand.limits
        values = [value for k in range(len(row.marks)) if (value := row.number(k)) is not None]
        if row.what == "busy":
            return LIMITS["busy"]
        if row.what == "loudness":
            return (LIMITS["loudness"][0] if min(values, default=0.0) < LOUDNESS[0] else LOUDNESS[0]), LOUDNESS[1]
        values += [v for _, _, v in self._tempo()] if self.did else []
        low, high = min(values, default=TEMPOS[0]), max(values, default=TEMPOS[1])
        return max(LIMITS["tempo"][0], low - AROUND), min(LIMITS["tempo"][1], high + AROUND)

    def y_of(self, row: Row, value: float, limits: tuple[float, float] | None = None) -> float:
        """The height of a number. `limits`: those of the row, for who asks often."""
        box, (low, high) = self.rect_of(row), limits or self.limits(row)
        share = (min(max(value, low), high) - low) / (high - low)
        return box.bottom() - EDGE - share * (box.height() - 2 * EDGE)

    def value_at(self, row: Row, y: float) -> float:
        """The number at a height, in steps of `SNAP`."""
        box, (low, high) = self.rect_of(row), self.limits(row)
        value = low + (box.bottom() - EDGE - y) / (box.height() - 2 * EDGE) * (high - low)
        step = SNAP[row.what]
        return round(min(max(round(value / step) * step, low), high), 2)

    def point_of(self, row: Row, k: int) -> QPointF:
        """Where the hand finds a mark: its dot, or the left edge of its block."""
        value = row.number(k) if row.what in GLIDES else None
        y = self.rect_of(row).center().y() if value is None else self.y_of(row, value)
        return QPointF(self.view.x_of(self.moment(row, k)), y)

    def mark_at(self, pos) -> tuple[Row, int] | None:
        """The mark under the pointer; the nearest, if there are two."""
        row = self.row_at(pos.y())
        if row is None or pos.x() < self.view.gutter - GRAB:
            return None
        near = []
        for k in range(len(row.marks)):
            d = self.point_of(row, k) - QPointF(pos)
            if abs(d.x()) <= GRAB and (row.what not in GLIDES or abs(d.y()) <= GRAB):
                near.append((d.x() ** 2 + (d.y() ** 2 if row.what in GLIDES else 0), -k))
        return (row, -min(near)[1]) if near else None

    def _in_force(self, row: Row, t: float) -> int:
        """The mark that holds at a time, as they are drawn; −1: none yet."""
        return max((k for k in range(len(row.marks)) if self.moment(row, k) <= t), default=-1)

    # --- what the walk does -------------------------------------------------------------------

    def key_of(self, row: Row, k: int) -> int | None:
        """The key a mark asks for; none if that is free, or steps from what is not known."""
        return row.key(k, lambda j: self.played(row.marks[j].at))

    def played(self, t: float) -> int | None:
        """The key that holds most of the harmony before a moment."""
        plan = self.view.plan
        did = None if plan is None else plan.did
        if did is None or not len(did.keys):
            return None
        bar = min(plan.bar_at(t) // BAR, len(did.keys))
        return int(did.keys[max(0, bar - 16):bar or 16].sum(0).argmax())

    def _tempo(self) -> list[tuple[float, float, float]]:
        """(from s, to s, beats a minute) of each bar of the walk."""
        plan = self.view.plan
        if plan is None:
            return []
        if plan.grid is None:
            return [(0.0, plan.length, 60 / plan.beat)]
        bars = plan.grid[::BAR]
        return [(a, b, 60 * BAR / (b - a)) for a, b in zip(bars, bars[1:]) if b > a]

    # --- hands --------------------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        pos = event.position()
        row = self.row_at(pos.y())
        if event.button() != Qt.MouseButton.LeftButton or row is None:
            return
        found = self.mark_at(pos)
        if found is not None:
            row, k = found
            self.hand = Hand(row, k, pos, self.point_of(row, k) - pos, self.limits(row))
            self._changed()
        elif self.close_rect(row).contains(pos):
            self._say(self.wishes.without(row.what, row.lane))
        elif pos.x() >= self.view.gutter:
            self._put(row, pos)

    def _put(self, row: Row, pos: QPointF) -> None:
        """A new mark where nothing is."""
        t, limits = self.view.time_at(pos.x()), self.limits(row)
        k = self._in_force(row, t)
        value = self.value_at(row, pos.y()) if row.what in GLIDES else self._name_at(row, k, t)
        mark = Mark(_within(t, row.room(k, k + 1, self.view.length)), value, glide=k >= 0 and row.glides(k))
        new = dataclasses.replace(row, marks=(*row.marks[:k + 1], mark, *row.marks[k + 1:]))
        self.show_wishes(self.wishes.put(new))
        self.hand = Hand(new, k + 1, pos, QPointF(0, 0), limits, new=True)
        self.view.show_mark(mark.at)

    def _name_at(self, row: Row, k: int, t: float) -> float | str:
        """What holds at a moment: what the mark there says, or what the walk does without one."""
        if row.what == "who":
            there = row.marks[k].value if k >= 0 else None
            return row.lane if there is None else there
        key = self.key_of(row, k) if k >= 0 else None
        return (self.played(t) or 0) if key is None else key

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos, hand = event.position(), self.hand
        if hand is None:
            self._shape(pos)
            return
        moved = pos - hand.at
        hand.along = hand.along or abs(moved.x()) > STILL
        hand.up = hand.up or (abs(moved.y()) > STILL and hand.row.what in GLIDES and hand.row.marks[hand.k].value is not None)
        if not (hand.along or hand.up):
            return
        mark, to = hand.row.marks[hand.k], pos + hand.off
        if hand.along:
            mark = dataclasses.replace(mark, at=_within(self.view.time_at(to.x()), hand.row.room(hand.k - 1, hand.k + 1, self.view.length)))
        if hand.up:
            mark = dataclasses.replace(mark, value=self.value_at(hand.row, to.y()))
        hand.row = hand.row.replaced(hand.k, mark)
        self.wishes = self.wishes.put(hand.row)
        self.view.show_mark(mark.at)
        self._changed()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        hand, self.hand = self.hand, None
        if hand is None or event.button() != Qt.MouseButton.LeftButton:
            self.hand = hand
            return
        self.view.show_mark(None)
        self._changed()
        still = not (hand.along or hand.up)
        if hand.new or not still:
            self._say(self.wishes)
        if still and (not hand.new or hand.row.what not in GLIDES):         # (a number has its height; a name has yet to be chosen)
            self.cardRequested.emit(hand.row, hand.k, event.globalPosition().toPoint(), hand.new)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        found = self._told_at(event.pos())
        if found is not None and self.hand is None:
            self.cardRequested.emit(*found, event.globalPos(), False)

    def _told_at(self, pos) -> tuple[Row, int] | None:
        """The mark under the pointer, or the one that holds there."""
        found, row = self.mark_at(pos), self.row_at(pos.y())
        if found is not None or row is None or pos.x() < self.view.gutter:
            return found
        k = self._in_force(row, self.view.time_at(pos.x()))
        return (row, k) if k >= 0 else None

    def wheelEvent(self, event) -> None:  # noqa: N802
        self.view.wheelEvent(event)

    def _say(self, wishes: Wishes) -> None:
        self.show_wishes(wishes)
        self.changed.emit(wishes)

    def _shape(self, pos) -> None:
        found, row = self.mark_at(pos), self.row_at(pos.y())
        self.setCursor(
            (Qt.CursorShape.SizeAllCursor if found[0].what in GLIDES else Qt.CursorShape.SizeHorCursor) if found is not None
            else Qt.CursorShape.PointingHandCursor if row is not None and self.close_rect(row).contains(QPointF(pos))
            else Qt.CursorShape.ArrowCursor)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            QToolTip.showText(event.globalPos(), self.tip(event.pos()), self)
            return True
        return super().event(event)

    def tip(self, pos) -> str:
        row = self.row_at(pos.y())
        if row is None:
            return ""
        if pos.x() < self.view.gutter:
            return "Take this row away" if self.close_rect(row).contains(QPointF(pos)) else ""
        found = self._told_at(pos)
        if found is None:
            return "Before the first mark the walk does as it likes. Click: a mark from here on"
        row, k = found
        fell, lines = self.fell(row, k), [told(row, k, self.view.names, self.view.length, self.key_of(row, k) if row.what == "key" else None)]
        if fell is not None and fell.why:
            lines.append(f"Not met: {fell.why}")
        return "\n".join((*lines, "Drag: another moment" + (" or value" if row.what in GLIDES else "") + ". Right-click: all about it"))

    # --- painting -------------------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._drawn())
        paint = _Paint(self, painter)
        paint.playhead()
        if self.hand is not None:
            paint.overlay(self.hand)

    def _drawn(self) -> QPixmap:
        """The rows without the playhead, which would have them drawn anew thirty times a second."""
        view, ratio = self.view, self.devicePixelRatioF()
        seen = (self.width(), self.height(), ratio, view.gutter, view.scale, view.horizontalScrollBar().value(), view.extent)
        if self._picture is None or self._picture[0] != seen:
            picture = QPixmap(round(self.width() * ratio), round(self.height() * ratio))
            picture.setDevicePixelRatio(ratio)
            picture.fill(self.palette().color(QPalette.ColorRole.Base))
            painter = QPainter(picture)
            painter.setFont(self.font())
            paint = _Paint(self, painter)
            for row in self.wishes.rows:
                paint.row(row)
            painter.end()
            self._picture = seen, picture
        return self._picture[1]


class _Paint:
    """One painting of the rows."""

    def __init__(self, rows: WishRows, painter: QPainter):
        self.rows, self.view, self.p = rows, rows.view, painter
        colour = rows.palette().color
        self.ink, self.ground = colour(QPalette.ColorRole.WindowText), colour(QPalette.ColorRole.Base)
        self.gray, self.faint, self.thin = (_pale(self.ink, share) for share in (0.6, 0.07, 0.4))
        self.line = QColor("#ffd166" if self.ground.lightnessF() < 0.5 else "#a86f00")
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
        if rows.did:
            self.done(row, box, spans)
        (self.numbers if row.what in GLIDES else self.blocks)(row, box, spans)

    def words(self, box: QRectF, text: str, colour: QColor, side: Qt.AlignmentFlag) -> None:
        if box.width() > 10:
            self.p.setPen(colour)
            self.p.drawText(box, side | Qt.AlignmentFlag.AlignVCenter, self.metrics.elidedText(text, Qt.TextElideMode.ElideRight, box.width()))

    # what was asked for

    def blocks(self, row: Row, box: QRectF, spans) -> None:
        for k, a, b in spans:
            r = QRectF(a, box.y(), max(b - a - 2, 1.0), box.height() - (UNDER + 1 if row.what == "key" and self.rows.did else 0))
            key = self.rows.key_of(row, k) if row.what == "key" else None
            colours, fell = self.colours(row, k, key), self.rows.fell(row, k)
            met = fell is None or not fell.why
            ink = self.ink
            if row.marks[k].value is None:
                self.p.setPen(QPen(self.thin, 1, Qt.PenStyle.DotLine))
                self.p.setBrush(Qt.BrushStyle.NoBrush)
                ink = self.gray
            else:
                fill = QLinearGradient(r.topLeft(), r.topRight())
                for i, colour in enumerate(colours):
                    fill.setColorAt(i / max(1, len(colours) - 1), _pale(colour, 0.85 if met else 0.32))
                self.p.setPen(Qt.PenStyle.NoPen if met else QPen(colours[0], 1.4, Qt.PenStyle.DashLine))
                self.p.setBrush(QBrush(fill))
                ink = _on(colours[0]) if met else self.ink
            self.p.drawRoundedRect(r.adjusted(0.7, 0.7, -0.7, -0.7), 3, 3)
            left = max(r.x(), self.view.gutter) + 5
            self.words(QRectF(left, r.y(), r.right() - left - 2, r.height()), mark_name(row, k, key), ink, Qt.AlignmentFlag.AlignLeft)

    def colours(self, row: Row, k: int, key: int | None) -> list[QColor]:
        if row.what == "key":
            return [NOBODY if key is None else QColor.fromRgbF(*np.asarray(PALETTE)[key, :3].tolist())]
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
            at, free = rows.point_of(row, k), row.marks[k].value is None
            p.setPen(QPen(self.gray, 1.4) if free else QPen(self.ground, 1.5))
            p.setBrush(self.ground if free else self.line)
            p.drawEllipse(at, DOT, DOT)
            if rows.hand is not None and rows.hand.row is row and rows.hand.k == k:
                continue                                                    # (the overlay says it)
            high = at.y() < box.y() + 0.45 * box.height()
            h = self.metrics.height()
            left = max(a, self.view.gutter) + 8
            self.words(QRectF(left, min(at.y() + 1, box.bottom() - h) if high else max(at.y() - h - 1, box.y()), min(WORDS, b - left - 2), h),
                       mark_name(row, k), self.gray if free else self.ink, Qt.AlignmentFlag.AlignLeft)

    # what the walk did

    def done(self, row: Row, box: QRectF, spans) -> None:
        plan = self.view.plan
        if plan is None or plan.did is None:
            return
        if row.what == "key":
            self.in_key(row, box, spans, plan)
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

    def in_key(self, row: Row, box: QRectF, spans, plan) -> None:
        """Under each key how much of the harmony lies in it, bar by bar: the lighter, the more."""
        times = np.asarray(plan.when(np.arange(len(plan.did.keys) + 1) * BAR), float)
        left = self.view.x_of(0.0) + times * self.view.scale
        self.p.setPen(Qt.PenStyle.NoPen)
        for k, a, b in spans:
            key = self.rows.key_of(row, k)
            if key is None:
                continue
            for i in np.flatnonzero((left[:-1] < min(b, self.rows.width()) - 1) & (left[1:] > max(a, self.view.gutter) + 1)):
                self.p.setBrush(_pale(self.ink, 0.12 + 0.75 * float(plan.did.keys[i, key])))
                self.p.drawRect(QRectF(left[i], box.bottom() - UNDER, left[i + 1] - left[i] - 1, UNDER))

    # above all

    def playhead(self) -> None:
        view = self.view
        self.p.setClipRect(QRectF(view.gutter, 0, self.rows.width(), self.rows.height()))
        for t, pen in ((view.mark, QPen(self.ink, 1, Qt.PenStyle.DotLine)), (view.time if view.plan is not None else None, QPen(self.ink, 2))):
            if t is not None:
                self.p.setPen(pen)
                self.p.drawLine(QPointF(view.x_of(t), 0), QPointF(view.x_of(t), self.rows.height()))

    def overlay(self, hand: Hand) -> None:
        """What the mark in the hand says now, beside it."""
        row, k, spot = hand.row, hand.k, self.rows.point_of(hand.row, hand.k)
        unit = " beats a minute" if row.what == "tempo" else ""
        text = f"{at(row.marks[k].at, self.view.length)}: {mark_name(row, k, self.rows.key_of(row, k) if row.what == 'key' else None)}{unit}"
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


def _height(row: Row) -> int:
    return NUMBERS if row.what in GLIDES else NAMES


def _within(t: float, room: tuple[float, float]) -> float:
    """A whole second, if there is one between these two moments."""
    return min(max(float(round(t)), room[0]), room[1])


def _pale(colour: QColor, share: float) -> QColor:
    colour = QColor(colour)
    colour.setAlphaF(share)
    return colour


def _on(colour: QColor) -> QColor:
    """What can be read on a colour."""
    light = 0.299 * colour.redF() + 0.587 * colour.greenF() + 0.114 * colour.blueF()
    return QColor("#101216" if light > 0.5 else "#ffffff")

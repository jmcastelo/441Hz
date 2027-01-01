"""The rows of the strip of wishes (`wishes`): what is asked of a mixed walk, and from when on, above its lanes and on their axis of time.

A row of names (the sections, the key, the chords, who plays) is made of blocks, one of numbers (tempo, loudness, how busy) of a line with a dot
at each mark. The chords have their colours, as in the Timelines, on the beats on which they are asked for, and their names there if there is room. In
grey, if one wants it, what the walk did: its tempo, how busy each piece is, where the end fades, and bar by bar, under the key how much of the
harmony lies in it, under chords how much of it is on them, under a section that comes back how much of its notes. In blue, if one wants that, how many
songs can do what is asked for (`walk_advice`). A mark stands where the change fell, on a bar. What could not be met is dashed, and its tip says why.
How all this is drawn: `wish_paint`.

The rows are drawn with their sections written out (`sections.unfolded`): what comes back with a section stands there too, paler, its dots
hollow. A hand on it moves the mark that it comes from (`wish_marks.Place`).

By hand: a press where nothing is puts a mark, which can be dragged at once; a drag moves a mark, in time and, a number, up and down; a
click on one, or a right click anywhere after it, asks for its card (`wish_card`); the × beside a row's name takes the row away. The lower edge
of a row can be dragged, and it gets another height (`lane_height`).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..parts_walk import BAR
from ..parts_wishes import Told
from ..sections import times, unfolded
from ..wish_marks import Place, letters, put, snapped
from ..wish_words import clock, comes_back, songs_can, told
from ..wishes import GLIDES, LETTERS, LIMITS, Mark, Row, Wishes
from ..written_chords import by_the_beat
from .lane_height import GRAB as EDGE_GRAB, RowHeights
from .walk_advice import Advice, Span
from .wish_paint import Paint

BETWEEN = 3                     # pixels between two rows
EDGE = 6                        # a row of numbers and its highest or lowest
GRAB = 8                        # so near to a mark the hand takes it, and so near to a border between sections it means that
STILL = 4                       # so far the hand may move before the mark does
CLOSE = "×  "                   # before a row's name
SNAP = {"tempo": 1.0, "loudness": 1.0, "busy": 0.05}       # what a drag goes by
LOUDNESS = (-12.0, 6.0)         # dB, unless a mark is softer
AROUND = 12.0                   # beats a minute seen above and below what a row of tempos holds
TEMPOS = (80.0, 130.0)          # … where it holds none yet
FIRST_CHORDS = "C F C G"        # of a new mark: most songs can play these


@dataclass
class Hand:
    """A mark that is being moved."""
    start: Place                    # as the hand took it
    now: Place
    at: QPointF                     # where the button went down
    off: QPointF                    # from there to the mark
    limits: tuple[float, float]     # of the row's numbers, which stay while the hand holds one
    new: bool = False
    along: bool = False             # it has left its moment
    up: bool = False                # … its height


class WishRows(QWidget):
    changed = Signal(object)                    # the wishes, after a change by hand
    cardRequested = Signal(object, QPoint, bool)       # the card of a mark: its `Place`, where on the screen, whether it is new
    heightened = Signal()                       # a row has another height

    def __init__(self, view, parent=None):
        """`view`: the lanes (`part_lanes.LanesView`), whose axis of time this stands on."""
        super().__init__(parent)
        self.view = view
        self.wishes = Wishes()          # as they are written
        self.out = unfolded(self.wishes)        # … and as they are seen, sections written out
        self.told: dict[tuple[str, str, Mark], Told] = {}       # what came of the marks that the walk was planned with
        self.did = True                 # what the walk did is seen
        self.advice = Advice(parent=self)
        self.can = True                 # how many songs can do what is asked for is seen
        self.hand: Hand | None = None
        self.heights = RowHeights()
        self._picture: tuple[tuple, QPixmap] | None = None      # the rows as they were drawn last, and for what
        self.setMouseTracking(True)     # (for the pointer's shape)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        view.moved.connect(self.update)

    def offer(self, advice: Advice) -> None:
        """Who counts the songs."""
        self.advice = advice
        advice.counted.connect(self._changed)

    # --- what is shown ----------------------------------------------------------------------

    def show_wishes(self, wishes: Wishes) -> None:
        self.wishes, self.out, self.hand = wishes, unfolded(wishes), None
        self.updateGeometry()
        self._changed()
        self.wonder()

    def wonder(self) -> None:
        """How many songs can do what is seen in the rows, each mark where its change fell."""
        rows = [Row(row.what, tuple(self._as_seen(row, k) for k in range(len(row.marks))), row.lane) for row in self.out.wishes.rows if row.what != "section"]
        if any(row.marks for row in rows):
            plan = self.view.plan
            last = max(mark.at for row in rows for mark in row.marks)
            self.advice.wonder(Wishes(tuple(rows)), None if plan is None or plan.did is None else plan.did.home, last + 1.0)

    def _as_seen(self, row: Row, k: int) -> Mark:
        mark = row.marks[k]
        return Mark(self.moment(row, k), self.key_of(row, k) if row.what == "key" else mark.value, row.glides(k))

    def spans(self, row: Row | Place) -> list[Span]:
        """How many songs can, all along a row; the last one goes on for ever. None if it is not known."""
        return self.advice.spans.get((row.what, row.lane), [])

    def span_at(self, row: Row | Place, t: float) -> Span | None:
        return next((span for span in reversed(self.spans(row)) if span.start <= t + 1e-6), None)

    def span_of(self, place: Place) -> Span | None:
        """The same where a mark begins."""
        row = self.out.wishes.row(place.what, place.lane)
        k = next((k for k in range(len(row.marks)) if abs(row.marks[k].at - place.at) < 1e-3), None) if row is not None else None
        return None if row is None or k is None else self.span_at(row, self.moment(row, k))

    def fewest(self, row: Row, a: float, b: float) -> int | None:
        """How many songs can do what is asked for in a stretch of a row at the least."""
        songs = [span.songs for i, span in enumerate(self.spans(row)) if span.songs is not None and span.start < b - 1e-6 and (
            span.end > a + 1e-6 or i == len(self.spans(row)) - 1)]
        return min(songs, default=None)

    def _changed(self) -> None:
        """What is drawn is no longer right."""
        self._picture = None
        self.update()

    def hear(self) -> None:
        """The walk has gone on, or is another."""
        plan, self.told = self.view.plan, {}
        rows = () if plan is None else unfolded(plan.wishes).wishes.rows
        for one in plan.told if plan is not None else ():
            if one.row < len(rows) and one.mark < len(rows[one.row].marks):
                row = rows[one.row]
                self.told[row.what, row.lane, row.marks[one.mark]] = one
        if plan is not None:
            self.advice.wake()
        self._changed()
        self.wonder()

    def show_did(self, on: bool) -> None:
        self.did = on
        self._changed()

    def show_can(self, on: bool) -> None:
        self.can = on
        self._changed()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        self._changed()                 # (other colours, or letters)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(200, round(sum(self.heights.of(row) + BETWEEN for row in self.wishes.rows)))

    # --- geometry ---------------------------------------------------------------------------

    def rect_of(self, row: Row) -> QRectF:
        """A row, from the axis' beginning to the right edge."""
        before = [_same(other, row) for other in self.wishes.rows].index(True)
        top = sum(self.heights.of(other) + BETWEEN for other in self.wishes.rows[:before])
        return QRectF(self.view.gutter, top, max(0, self.width() - self.view.gutter), self.heights.of(row))

    def row_at(self, y: float) -> Row | None:
        return next((row for row in self.out.wishes.rows if self.rect_of(row).top() <= y < self.rect_of(row).bottom() + BETWEEN), None)

    def edge_at(self, y: float) -> Row | None:
        """The row whose lower edge is there."""
        return next((row for row in self.out.wishes.rows if abs(y - self.rect_of(row).bottom() - BETWEEN / 2) <= EDGE_GRAB), None)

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
        if self.hand is not None and _same(self.hand.now, row):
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

    def values_at(self, row: Row, y: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
        """The numbers at some heights, also a little beyond the lowest and the highest that the row shows."""
        box, (low, high) = self.rect_of(row), limits
        return low + (box.bottom() - EDGE - y) / (box.height() - 2 * EDGE) * (high - low)

    def point_of(self, row: Row, k: int) -> QPointF:
        """Where the hand finds a mark: its dot, or the left edge of its block."""
        value = row.number(k) if row.what in GLIDES else None
        y = self.rect_of(row).center().y() if value is None else self.y_of(row, value)
        return QPointF(self.view.x_of(self.moment(row, k)), y)

    def mark_at(self, pos) -> tuple[Row, int] | None:
        """The mark under the pointer, of those one can take; the nearest, if there are two."""
        row = self.row_at(pos.y())
        if row is None or pos.x() < self.view.gutter - GRAB:
            return None
        near = []
        for k in range(len(row.marks)):
            d = self.point_of(row, k) - QPointF(pos)
            if self.out.origin(row, k).kind != "set" and abs(d.x()) <= GRAB and (row.what not in GLIDES or abs(d.y()) <= GRAB):
                near.append((d.x() ** 2 + (d.y() ** 2 if row.what in GLIDES else 0), -k))
        return (row, -min(near)[1]) if near else None

    def _in_force(self, row: Row, t: float) -> int:
        """The mark that holds at a time, as they are drawn; −1: none yet."""
        return max((k for k in range(len(row.marks)) if self.moment(row, k) <= t), default=-1)

    def place_of(self, row: Row, k: int) -> Place | None:
        """A mark that is seen, as the one that is written; none if it says no more than that the walk is free as it was."""
        mark, kind = self.out.origin(row, k)
        if mark < 0:
            return None
        place = Place(self.wishes, row.what, row.lane, mark)
        return dataclasses.replace(place, shift=row.marks[k].at - place.at) if kind == "copy" else place

    def held(self, row: Row, k: int) -> bool:
        """Whether the hand has it."""
        now = self.hand.now if self.hand is not None else None
        return now is not None and _same(now, row) and self.out.origin(row, k).mark == now.k and abs(row.marks[k].at - now.at) < 1e-3

    def spot(self, place: Place) -> QPointF:
        """`point_of` a mark in the hand; also of one that is not seen, as it says there what is said already."""
        row = next(row for row in self.out.wishes.rows if _same(row, place))
        if (k := next((k for k in range(len(row.marks)) if self.held(row, k)), None)) is not None:
            return self.point_of(row, k)
        value = place.row.number(place.k) if row.what in GLIDES else None
        return QPointF(self.view.x_of(place.at), self.rect_of(row).center().y() if value is None else self.y_of(row, value))

    # --- what the walk does -------------------------------------------------------------------

    def key_of(self, row: Row, k: int) -> int | None:
        """The key a mark asks for; none if that is free, or steps from what is not known."""
        return self.out.key(row, k, lambda j: self.played(row.marks[j].at))

    def home_of(self, row: Row, k: int) -> int | None:
        """The key in which the chords of a mark sound when it begins: that which is asked for then, or the one that the walk has found."""
        keys = self.out.wishes.row("key")
        there = -1 if keys is None else keys.before(row.marks[k].at + 1e-6)
        if keys is not None and there >= 0 and (key := self.key_of(keys, there)) is not None:
            return key
        plan = self.view.plan
        return None if plan is None or plan.did is None else plan.did.home

    def key_named(self, row: Row, k: int) -> int | None:
        """The key that belongs to the name of a mark (`wish_words.mark_name`), if one does."""
        return self.key_of(row, k) if row.what == "key" else self.home_of(row, k) if row.what == "chords" else None

    def key_before(self, place: Place) -> int | None:
        """The key from which the mark of a place changes to another: that of the mark before, or the one in which the walk is then."""
        row = self.out.wishes.row(place.what, place.lane)
        k = next((k for k in range(len(row.marks)) if self.out.origin(row, k) == (place.k, "own")), 0) if row is not None else 0
        key = self.key_of(row, k - 1) if row is not None and k else None
        return self.played(place.at) if key is None else key

    def key_at(self, place: Place) -> int | None:
        """The same of a mark by its place."""
        row = self.out.wishes.row(place.what, place.lane)
        if row is None:
            return None
        if row.what == "chords":
            return next((self.home_of(row, k) for k in range(len(row.marks)) if self.out.origin(row, k).mark == place.k), None)
        if row.what != "key":
            return None
        return next((self.key_of(row, k) for k in range(len(row.marks)) if self.out.origin(row, k) == (place.k, "own")), None)

    def played(self, t: float) -> int | None:
        """The key that holds most of the harmony before a moment."""
        plan = self.view.plan
        did = None if plan is None else plan.did
        if did is None or not len(did.keys):
            return None
        bar = min(plan.bar_at(t) // BAR, len(did.keys))
        return int(did.keys[max(0, bar - 16):bar or 16].sum(0).argmax())

    def beats_from(self, a: float, b: float) -> np.ndarray:
        """When the beats come (s) from a moment to the first one after another; where the walk is not planned, as fast as it is then."""
        plan, known = self.view.plan, np.array([a])
        beat = 0.5 if plan is None else plan.beat
        if plan is not None and plan.length > a:
            on = plan.beat_at(a)
            known = np.asarray(plan.when(np.arange(on, max(plan.beat_at(min(b, plan.length)), on) + 1)), float)
        row = self.wishes.row("tempo")
        k = -1 if row is None else row.before(known[-1])
        if row is not None and k >= 0 and (bpm := row.number(k, known[-1])):
            beat = 60 / bpm
        return np.concatenate([known, np.arange(known[-1] + beat, max(b, a) + beat, beat)])

    def cells(self, row: Row, k: int, end: float) -> list[tuple[float, float, int]]:
        """The chords of a mark until a moment (s): (from s, to s, the chord), one that goes on in one piece."""
        start = self.moment(row, k)
        beats, chords = self.beats_from(start, end), by_the_beat(str(row.marks[k].value))
        there = chords[(self._gone(row, k) + np.arange(len(beats) - 1)) % len(chords)]
        cuts = np.flatnonzero(np.diff(there, prepend=-1, append=-1))
        return [(float(beats[a]), min(float(beats[b]), end), int(there[a])) for a, b in zip(cuts, cuts[1:]) if beats[a] < end]

    def _gone(self, row: Row, k: int) -> int:
        """How many beats of its round are over where a mark stands. In a section that comes back it goes on where it did the first time, and after
        chords that were for one section only it goes on as if there had been none."""
        came, t = self.out.origin(row, k), row.marks[k].at
        if came.kind != "set":
            return 0
        here = next((one for one in self.out.sections if one.first is not None and one.start <= t < one.end), None)
        if here is not None and here.first is not None:
            t -= max((x for x in times(here) if x <= t + 1e-6), default=here.start) - here.first.start
            j = row.before(t + 1e-6)
        else:
            j = next((j for j in range(k) if self.out.origin(row, j) == (came.mark, "own")), k)
        if not 0 <= j < k:
            return 0
        return len(self.beats_from(self.moment(row, j), t + 1e-3)) - 2 + self._gone(row, j)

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
        row, edge = self.row_at(pos.y()), self.edge_at(pos.y())
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if edge is not None:
            self.heights.take(edge, event.globalPosition().y())
            return
        self.advice.wake()
        if row is None:
            return
        found = self.mark_at(pos)
        place = None if found is None else self.place_of(*found)
        if found is not None and place is not None:
            self.hand = Hand(place, place, pos, self.point_of(*found) - pos, self.limits(row))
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
        # (after the marks that are seen before it, and before the others, wherever their changes fell)
        t = min(max(self._meant(row.what, t), row.marks[k].at if k >= 0 else 0.0), row.marks[k + 1].at - 1e-3 if k + 1 < len(row.marks) else math.inf)
        place = put(self.wishes, row.what, row.lane, t, value)
        self.show_wishes(place.wishes)
        self.hand = Hand(place, place, pos, QPointF(0, 0), limits, new=True)
        self.view.show_mark(place.at)

    def _meant(self, what: str, t: float, place: Place | None = None) -> float:
        """The moment that a hand at `t` means, which moves this mark, or puts a new one."""
        return snapped(self.wishes if place is None else place.wishes, what, t, GRAB / self.view.scale, None if place is None else place.k)

    def _name_at(self, row: Row, k: int, t: float) -> float | str:
        """What holds at a moment: what the mark there says, or what the walk does without one; for a section, a letter that is not there yet."""
        if row.what == "section":
            return letters(self.wishes, -1)[1] or LETTERS[0]
        if row.what in ("who", "chords"):
            there = row.marks[k].value if k >= 0 else None
            return there if there is not None else row.lane or FIRST_CHORDS
        key = self.key_of(row, k) if k >= 0 else None
        return (self.played(t) or 0) if key is None else key

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        edge = self.edge_at(event.position().y())
        if event.button() == Qt.MouseButton.LeftButton and edge is not None:
            self.heights.by_itself(edge)
            self._heighten()
        else:
            self.mousePressEvent(event)

    def _heighten(self) -> None:
        self.updateGeometry()
        self._changed()
        self.heightened.emit()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos, hand = event.position(), self.hand
        if self.heights.hand.hold is not None:
            if self.heights.drag(event.globalPosition().y()):
                self._heighten()
            return
        if hand is None:
            self._shape(pos)
            return
        moved = pos - hand.at
        hand.along = hand.along or abs(moved.x()) > STILL
        hand.up = hand.up or (abs(moved.y()) > STILL and hand.start.what in GLIDES and hand.start.mark.value is not None)
        if not (hand.along or hand.up):
            return
        place, to = hand.start, pos + hand.off
        if hand.along:
            place = place.moved(self._meant(place.what, self.view.time_at(to.x()), place))
        if hand.up:
            place = place.replaced(dataclasses.replace(place.mark, value=self.value_at(place.row, to.y())))
        hand.now = place
        self.wishes, self.out = place.wishes, unfolded(place.wishes)
        self.view.show_mark(place.at)
        self._changed()
        self.wonder()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.heights.leave()
        hand, self.hand = self.hand, None
        if hand is None or event.button() != Qt.MouseButton.LeftButton:
            self.hand = hand
            return
        self.view.show_mark(None)
        self._changed()
        still = not (hand.along or hand.up)
        if hand.new or not still:
            self._say(self.wishes)
        if still and (not hand.new or hand.now.what not in GLIDES):         # (a number has its height; a name has yet to be chosen)
            self.cardRequested.emit(hand.now, event.globalPosition().toPoint(), hand.new)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        found = self._told_at(event.pos())
        place = None if found is None else self.place_of(*found)
        if place is not None and self.hand is None:
            self.cardRequested.emit(place, event.globalPos(), False)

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
            Qt.CursorShape.SplitVCursor if self.edge_at(pos.y()) is not None
            else (Qt.CursorShape.SizeAllCursor if found[0].what in GLIDES else Qt.CursorShape.SizeHorCursor) if found is not None
            else Qt.CursorShape.PointingHandCursor if row is not None and self.close_rect(row).contains(QPointF(pos))
            else Qt.CursorShape.ArrowCursor)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            QToolTip.showText(event.globalPos(), self.tip(event.pos()), self)
            return True
        return super().event(event)

    def tip(self, pos) -> str:
        row = self.row_at(pos.y())
        if self.edge_at(pos.y()) is not None:
            return "Drag: a higher or lower row. Double-click: as it was"
        if row is None:
            return ""
        if pos.x() < self.view.gutter:
            return "Take this row away" if self.close_rect(row).contains(QPointF(pos)) else ""
        found = self._told_at(pos)
        if found is None:
            return "Before the first mark the walk does as it likes. Click: a mark from here on"
        row, k = found
        fell, lines = self.fell(row, k), [told(row, k, self.view.names, self.view.length, self.key_named(row, k))]
        lines += filter(None, (songs_can(self.span_at(row, self.view.time_at(pos.x())), self.view.names), self._came(row, k), self._on_them(row, k), f"Not met: {fell.why}" if fell is not None and fell.why else ""))
        return "\n".join((*lines, "Drag: another moment" + (" or value" if row.what in GLIDES else "") + ". Right-click: all about it"))

    def _on_them(self, row: Row, k: int) -> str:
        """How much of the harmony has the chords that are asked for, where they are met."""
        plan, fell = self.view.plan, self.fell(row, k)
        if row.what != "chords" or plan is None or plan.did is None or fell is None or fell.why:
            return ""
        end = self.moment(row, k + 1) if k + 1 < len(row.marks) else math.inf
        share = plan.did.fit[plan.bar_at(fell.at) // BAR:None if end == math.inf else plan.bar_at(end) // BAR]
        share = share[~np.isnan(share)]
        return f"The harmony is on these chords for {100 * share.mean():.0f} % of the time" if len(share) else ""

    def _came(self, row: Row, k: int) -> str:
        """What a mark has to do with a section that comes back."""
        if row.what == "section":
            return next((comes_back(one, self.wishes.back) for one in self.out.sections if one.mark == k), "")
        place = self.place_of(row, k)
        others = () if place is None else place.others
        if place is None or not others:
            return ""
        if self.out.origin(row, k).kind == "own":
            return f"Here only, not each time that {others[0].letter} comes" if place.only else f"Each time that {others[0].letter} comes"
        return f"As at {clock(place.mark.at + 0.5)}: what is changed here changes there too"

    # --- painting -------------------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._drawn())
        paint = Paint(self, painter)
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
            paint = Paint(self, painter)
            for row in self.out.wishes.rows:
                paint.row(row)
            paint.borders()
            painter.end()
            self._picture = seen, picture
        return self._picture[1]


def _same(a: Row | Place, b: Row | Place) -> bool:
    """Whether both are of the same row."""
    return (a.what, a.lane) == (b.what, b.lane)

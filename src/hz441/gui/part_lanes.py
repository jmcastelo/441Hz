"""A walk that mixes parts, as a picture: a lane for each part, its pieces one after the other, one colour for each song.

Time runs to the right. A block is a piece: its song, the semitones it was moved, and below, where there is room, where in
the song it starts. Clicking plays the walk from there; a right click asks for a menu for the piece. The wheel moves along the walk, with Ctrl
it changes how much of it is seen. While the walk plays the picture keeps up with it, unless it was moved away from the
playhead. Below the lanes, what each part is playing.

The lower edge of a lane can be dragged, and all lanes get another height (`lane_height`). The higher they are, the more lines a name has.

A lane that is off in the mixer (`lane_mixer`) is faint, and says so.

Where instruments may take the place of a part (M52), its lane is called after its work, *Harmony* or *Tune*, and each piece says
who plays it. While the harmony holds the tune, as a solo came with it (M57), the lane of the tune says so.

`LanesView` keeps the time: what is above it, the `Ruler` and the strip of wishes (`wish_strip`, seen with a patchwork), stands on its axis
(`x_of`, `time_at`, `gutter`) and hears of every change of it (`moved`). It reaches past what is planned, to the length the walk is to have.
What was planned by other wishes than those in the strip is hatched (`older`).
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping

from PySide6.QtCore import QEvent, QPoint, QRectF, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QPainter, QPalette, QPen
from PySide6.QtWidgets import QAbstractScrollArea, QFrame, QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from ..analysis.parts import label as part_label
from ..parts import PARTS
from ..parts_walk import LANES, player
from ..wish_words import clock
from .lane_height import GAP, LEAST, LaneHeight
from .wish_strip import WishStrip

SCALES = (2.0, 60.0)            # pixels a second
SCALE = 12.0
RULER = 18                      # pixels
UNDER = 4                       # between the lanes and the words below them
TICKS = (1, 2, 5, 10, 15, 30, 60, 120, 300)     # s between the ruler's marks: the first at least `TICK_ROOM` apart
TICK_ROOM = 50
SILENT = 0.22                   # of its colour is left to a piece of a lane that is not heard
FOLLOW = 0.8                    # the playhead past this share of the width brings the next stretch in
NAMED = 12                      # pixels beside a lane's name
AHEAD, ROOM = 60.0, 180.0       # s: a walk without an end is seen so far past what is planned, and so far at least, to put marks there


def moved(up: int) -> str:
    """"+2", "−1", or nothing for a piece in its own key."""
    return f"{'+' if up > 0 else '−'}{abs(up)}" if up else ""


def folded(text: str, width: float, lines: int, metrics: QFontMetricsF) -> list[str]:
    """A text in so many lines at the most; what does not fit is cut off."""
    out, words = [], text.split(" ")
    while words and len(out) < lines - 1:
        n = 1
        while n < len(words) and metrics.horizontalAdvance(" ".join(words[:n + 1])) <= width:
            n += 1
        out.append(" ".join(words[:n]))
        words = words[n:]
    return [metrics.elidedText(line, Qt.TextElideMode.ElideRight, width) for line in (*out, " ".join(words)) if line]


class LanesView(QAbstractScrollArea):
    clicked = Signal(float)                 # walk time (s)
    menuRequested = Signal(object, QPoint)  # the piece, where on the screen
    moved = Signal()                        # the axis of time is another, or the playhead is elsewhere on it

    def __init__(self, label, color, parent=None):
        """`label(track_id)`, `color(track_id)`: a song's name and QColor."""
        super().__init__(parent)
        self._label, self._color = label, color
        self.plan = None
        self.names = LANES                      # the lanes'
        self.silent: frozenset[str] = frozenset()       # those that are not heard
        self.time = 0.0
        self.length: float | None = None        # s: that the walk is to have
        self.labels: tuple[str, ...] = ()       # what else stands in the gutter, above
        self.older: dict[str, float] = {}       # lane -> from which moment (s) on it was planned by other wishes
        self.mark: float | None = None          # the moment of a mark that is being moved
        self.high = LaneHeight(len(PARTS))
        self.scale = min(max(float(QSettings().value("walks/lanes_scale", SCALE)), SCALES[0]), SCALES[1])
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)     # (always, or the lanes would jump)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setFrameShape(QFrame.Shape.NoFrame)        # (so that x is the same above)
        self.horizontalScrollBar().valueChanged.connect(lambda _: self._show())
        self.setToolTip("Click: play from there. Right-click a piece for more. Wheel: along the walk; Ctrl+wheel: more or "
                        "less of it. Drag the lower edge of a lane: higher or lower lanes; double-click it: as they were")
        self.viewport().setMouseTracking(True)          # (for the pointer's shape)

    # --- what is shown ----------------------------------------------------------------------

    def set_plan(self, plan) -> None:
        self.plan, self.time, self.older = plan, 0.0, {}
        self.names = LANES if plan is None else plan.names
        self.horizontalScrollBar().setValue(0)
        self.grown()

    def go_on(self, plan) -> None:
        """The same walk, planned again from some moment on."""
        self.plan, self.older = plan, {}
        self.grown()

    def grown(self) -> None:
        """The plan has more pieces, or the walk another length."""
        self._range()
        self._show()

    def show_older(self, older: dict[str, float]) -> None:
        self.older = older
        self.viewport().update()

    def show_mark(self, t: float | None) -> None:
        self.mark = t
        self.viewport().update()

    def _show(self) -> None:
        self.viewport().update()
        self.moved.emit()

    def show_silent(self, lanes) -> None:
        """These lanes are not heard."""
        self.silent = frozenset(lanes)
        self.viewport().update()

    def set_time(self, t: float) -> None:
        bar, before = self.horizontalScrollBar(), self.x_of(self.time)
        seen = self.gutter <= before <= self.viewport().width()
        self.time = t
        x = self.x_of(t)
        room = self.viewport().width() - self.gutter
        if seen and not bar.isSliderDown() and not self.gutter <= x <= self.gutter + FOLLOW * room:
            bar.setValue(int(t * self.scale - 0.15 * room))
        self._show()

    # --- geometry ---------------------------------------------------------------------------

    @property
    def gutter(self) -> int:
        """The width of the lanes' names, and of what stands above them."""
        return int(max(QFontMetricsF(self.font()).horizontalAdvance(n) for n in (*self.names.values(), *self.labels))) + NAMED

    def x_of(self, t: float) -> float:
        return self.gutter + t * self.scale - self.horizontalScrollBar().value()

    def time_at(self, x: float) -> float:
        return (x - self.gutter + self.horizontalScrollBar().value()) / self.scale

    @property
    def lane(self) -> float:
        """The height of a lane."""
        return self.high.within(self.viewport().height())

    def lane_rect(self, part: str) -> QRectF:
        h = self.lane
        return QRectF(self.gutter, PARTS.index(part) * (h + GAP), max(0, self.viewport().width() - self.gutter), h)

    def piece_at(self, pos) -> object | None:
        if self.plan is None or pos.x() < self.gutter:
            return None
        part = next((p for p in PARTS if self.lane_rect(p).contains(pos.x(), pos.y())), None)
        return self.plan.lanes[part].piece_at(self.time_at(pos.x())) if part else None

    def _planned(self) -> float:
        pieces = [lane.pieces[-1] for lane in self.plan.lanes.values() if lane.pieces] if self.plan is not None else []
        return max((p.at + p.length for p in pieces), default=0.0)

    @property
    def extent(self) -> float:
        """How far (s) the axis goes."""
        if self.length:
            return max(self._planned(), self.length)
        return max(self._planned() + AHEAD, ROOM) if self.labels else self._planned()

    def show_whole(self) -> None:
        """As small as it takes to see all of the walk."""
        self._set_scale((self.viewport().width() - self.gutter - 8) / max(self.extent, 1.0))
        self.horizontalScrollBar().setValue(0)

    def _set_scale(self, scale: float) -> None:
        self.scale = min(max(scale, SCALES[0]), SCALES[1])
        QSettings().setValue("walks/lanes_scale", self.scale)
        self.grown()

    def _range(self) -> None:
        room = max(1, self.viewport().width() - self.gutter)
        bar = self.horizontalScrollBar()
        bar.setRange(0, max(0, math.ceil(self.extent * self.scale - room + 8)))
        bar.setPageStep(room)
        bar.setSingleStep(max(1, room // 12))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(420, self.high.total(self.high.wanted) + self.horizontalScrollBar().sizeHint().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, self.high.total(LEAST) + self.horizontalScrollBar().sizeHint().height())

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.grown()

    # --- hands ------------------------------------------------------------------------------

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = (event.angleDelta().y() or event.angleDelta().x()) / 120
        bar = self.horizontalScrollBar()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            x = max(event.position().x(), self.gutter)
            t = self.time_at(x)
            self._set_scale(self.scale * 1.25 ** steps)
            bar.setValue(int(round(t * self.scale - (x - self.gutter))))       # what is under the pointer stays there
        else:
            bar.setValue(int(bar.value() - steps * bar.pageStep() / 6))
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        t, edge = self.time_at(event.position().x()), self.high.edge_at(event.position().y(), self.lane)
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if edge is not None:
            self.high.hand.take(edge, self.lane, event.globalPosition().y())
        elif event.position().x() >= self.gutter and 0 <= t < self._planned():
            self.clicked.emit(t)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.high.hand.hold is not None:
            if self.high.drag(event.globalPosition().y()):
                self._heighten()
        elif self.high.edge_at(event.position().y(), self.lane) is not None:
            self.viewport().setCursor(Qt.CursorShape.SplitVCursor)
        else:
            self.viewport().unsetCursor()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.high.leave()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.high.edge_at(event.position().y(), self.lane) is not None:
            self.high.by_itself()
            self._heighten()
        else:
            self.mousePressEvent(event)

    def _heighten(self) -> None:
        self.updateGeometry()           # (`PartLanes` hears of it, and shares out its height anew)
        self.viewport().update()

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        piece = self.piece_at(event.pos())
        if piece is not None:
            self.menuRequested.emit(piece, event.globalPos())

    def viewportEvent(self, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.ToolTip:
            piece = self.piece_at(event.pos())
            if piece is not None:
                QToolTip.showText(event.globalPos(), self.describe(piece), self)
                return True
        return super().viewportEvent(event)

    def describe(self, p) -> str:
        """A piece in full, for its tooltip."""
        who = player(p, self.names)
        lines = [f"{self.names[p.lane]}{f' ({who.lower()})' if who else ''}: {self._label(p.track_id)}",
                 f"from {clock(p.start)}, {p.beats} beats, at {clock(p.at)} in the walk"]
        if p.of >= 0 and self.plan is not None:
            shared = "" if p.like == 1 or math.isnan(p.like) else f": {p.like:.0%} of its notes are the same".replace("%", " %")
            lines.append(f"{'as' if p.like == 1 else 'like'} at {clock(self.plan.when(p.of))}, when the section was there first{shared}")
        if p.lane in self.silent:
            lines.append("not heard: off in the Mixer")
        if p.up:
            lines.append(f"moved {'up' if p.up > 0 else 'down'} {abs(p.up)} semitone{'s' * (abs(p.up) > 1)}")
        faster = (p.source_length / p.length - 1) * 100 if p.length > 0 else 0.0
        if abs(faster) >= 0.5:
            lines.append(f"played {abs(faster):.0f} % {'faster' if faster > 0 else 'slower'}")
        if not math.isnan(p.distance):
            lines.append(f"its chords agree with the others': {1 - p.distance:.2f} of 1")
        return "\n".join(lines)

    # --- painting ---------------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self.viewport())
        ink = self.palette().color(QPalette.ColorRole.WindowText)
        faint = QColor(ink)
        faint.setAlphaF(0.07)
        gray = QColor(ink)
        gray.setAlphaF(0.6)
        width, metrics = self.viewport().width(), QFontMetricsF(self.font())
        for part in PARTS:
            lane = self.lane_rect(part)
            painter.fillRect(lane, faint)
            painter.setPen(gray)
            painter.drawText(QRectF(0, lane.y(), self.gutter - 6, lane.height()),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.names[part])
        if self.plan is None:
            return
        painter.setClipRect(QRectF(self.gutter, 0, width - self.gutter, self.viewport().height()))
        first, last = self.time_at(self.gutter), self.time_at(width)
        for part in PARTS:
            for p in self.plan.lanes[part].pieces:
                if p.at + p.length > first and p.at < last:
                    self._paint_piece(painter, p, self.lane_rect(part), metrics)
        for a, b, who in self.plan.solos:
            self._paint_solo(painter, a, b, who, gray, metrics)
        for lane, t in self.older.items():
            self._paint_older(painter, self.lane_rect(lane), t, self.plan.end(lane))
        bottom = int(self.lane_rect(PARTS[-1]).bottom())
        for t, pen in ((self.mark, QPen(ink, 1, Qt.PenStyle.DotLine)), (self.time, QPen(ink, 2))):
            if t is not None:
                painter.setPen(pen)
                painter.drawLine(int(self.x_of(t)), 0, int(self.x_of(t)), bottom)

    def _paint_solo(self, painter, a: float, b: float, who: str, gray: QColor, metrics) -> None:
        """The lane of the tune rests, but somebody plays it: in the harmony."""
        lane = self.lane_rect("voice")
        box = QRectF(self.x_of(a), lane.y(), (b - a) * self.scale - GAP, lane.height())
        painter.setPen(QPen(gray, 1, Qt.PenStyle.DotLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
        left = max(box.x(), self.gutter) + 4
        painter.drawText(QRectF(left, box.y(), box.right() - left - 2, box.height()), Qt.AlignmentFlag.AlignVCenter, metrics.elidedText(
            solo_text(who, self.names), Qt.TextElideMode.ElideRight, box.right() - left - 2))

    def _paint_older(self, painter, lane: QRectF, a: float, b: float) -> None:
        box = QRectF(self.x_of(a), lane.y() - GAP / 2, (b - a) * self.scale, lane.height() + GAP)
        veil, lines = self.palette().color(QPalette.ColorRole.Base), self.palette().color(QPalette.ColorRole.WindowText)
        veil.setAlphaF(0.6)
        lines.setAlphaF(0.25)
        painter.fillRect(box, veil)
        painter.fillRect(box, QBrush(lines, Qt.BrushStyle.BDiagPattern))

    def _paint_piece(self, painter, p, lane: QRectF, metrics) -> None:
        x, w = self.x_of(p.at), p.length * self.scale
        box = QRectF(x, lane.y(), max(1.0, w - GAP), lane.height())
        color = QColor(self._color(p.track_id))
        sounding = p.at <= self.time < p.at + p.length
        if p.lane in self.silent:
            color.setAlphaF(SILENT)
        elif not sounding:
            color.setAlphaF(0.72)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(box, 3, 3)
        ground = self.palette().color(QPalette.ColorRole.Base)
        a = color.alphaF()
        light = sum(k * (a * c + (1 - a) * g) for k, c, g in zip(
            (0.299, 0.587, 0.114), color.getRgbF()[:3], ground.getRgbF()[:3]))
        painter.setPen(QColor("#101216") if light > 0.5 else QColor("#ffffff"))
        # The words stay in sight while any of the piece is.
        left = max(box.x(), self.gutter) + 4
        text = QRectF(left, box.y(), box.right() - left - 2, box.height())
        if text.width() < 14:
            return
        painter.drawText(text, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         "\n".join(self._words(p, text.width(), int((box.height() - 2) / metrics.height()), metrics)))

    def _words(self, p, width: float, room: int, metrics: QFontMetricsF) -> list[str]:
        """What is written in a piece with room for so many lines: its song and who plays, and, if there is more than one, where it starts."""
        who, name = player(p, self.names), " ".join(t for t in (moved(p.up), self._label(p.track_id)) if t)
        if room < 2:
            return folded(f"{who}: {name}" if who else name, width, 1, metrics)
        return [*folded(name, width, room - 1, metrics), *folded(f"{who}, from {clock(p.start)}" if who else f"from {clock(p.start)}", width, 1, metrics)]


def solo_text(who: str, names: Mapping[str, str]) -> str:
    return f"{part_label(who)}, in the {names['rest'].lower()}"


class Ruler(QWidget):
    """The time of the walk, above the lanes."""

    def __init__(self, view: LanesView, parent=None):
        super().__init__(parent)
        self.view = view
        self.setFixedHeight(RULER)
        self.setToolTip("Double-click: all of the walk in sight")
        view.moved.connect(self.update)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.view.show_whole()
        event.accept()

    def wheelEvent(self, event) -> None:  # noqa: N802
        self.view.wheelEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        view, painter = self.view, QPainter(self)
        painter.fillRect(self.rect(), self.palette().color(QPalette.ColorRole.Base))
        ink = self.palette().color(QPalette.ColorRole.WindowText)
        gray = QColor(ink)
        gray.setAlphaF(0.6)
        painter.setClipRect(QRectF(view.gutter, 0, self.width() - view.gutter, RULER))
        painter.setPen(gray)
        first, last = view.time_at(view.gutter), view.time_at(self.width())
        step = next((t for t in TICKS if t * view.scale >= TICK_ROOM), TICKS[-1])
        for k in range(int(first // step), int(last // step) + 1):
            x = view.x_of(k * step)
            painter.drawText(QRectF(x + 3, 0, 80, RULER), Qt.AlignmentFlag.AlignVCenter, clock(k * step))
            painter.drawLine(int(x), 4, int(x), RULER - 3)
        if view.plan is not None:
            painter.setPen(QPen(ink, 2))
            painter.drawLine(int(view.x_of(view.time)), 0, int(view.x_of(view.time)), RULER)


class PartLanes(QWidget):
    """The lanes under their ruler, and what sounds written below them. Between the ruler and the lanes, the strip of wishes (`wishes`)."""

    def __init__(self, label, color, parent=None):
        super().__init__(parent)
        self._label, self._color = label, color
        self.view = LanesView(label, color)
        self.clicked, self.menuRequested = self.view.clicked, self.view.menuRequested
        self.words = QLabel(textFormat=Qt.TextFormat.RichText)
        self.words.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.words.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._sounding: list = []
        self.ruler, self.wishes = Ruler(self.view), WishStrip(self.view)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.ruler)
        layout.addWidget(self.wishes)
        self.wishes.hide()
        layout.addWidget(self.view)
        layout.addSpacing(UNDER)
        layout.addWidget(self.words)
        layout.addStretch(1)

    def event(self, event) -> bool:
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            self._share()
        return super().event(event)

    def _share(self) -> None:
        """How high the lanes can be made here, and what is left for the rows of wishes if they are as high as a hand made them."""
        view, strip = self.view, self.wishes
        room = self.height() - RULER - UNDER - self.words.sizeHint().height() - view.horizontalScrollBar().sizeHint().height()
        least = 0
        if not strip.isHidden():
            room -= strip.buttons.heightForWidth(self.width())
            least = strip.window_.least
        view.high.room = max(LEAST, (room - least) / len(PARTS) - GAP)
        strip.window_.give(math.inf if view.high.own is None else room - view.high.total(view.high.own))

    def set_plan(self, plan) -> None:
        self.view.set_plan(plan)
        self.wishes.name_rows()
        self.wishes.rows.hear()
        self._sounding = []
        self.words.setText("")
        if plan is not None:
            self.set_time(0.0)

    def go_on(self, plan) -> None:
        """The same walk, planned again from some moment on."""
        self.view.go_on(plan)
        self.wishes.rows.hear()
        self.set_time(self.view.time)

    def call(self, names: Mapping[str, str]) -> None:
        """What the lanes are called from now on."""
        if names != self.view.names:
            self.view.names = dict(names)
            self._sounding = []
            self.wishes.show_wishes(self.wishes.wishes)
            self.set_time(self.view.time)

    @property
    def names(self) -> dict[str, str]:
        """What the lanes are called."""
        return self.view.names

    def grown(self) -> None:
        self.wishes.rows.hear()
        self.view.grown()

    def set_time(self, t: float) -> None:
        self.view.set_time(t)
        plan = self.view.plan
        found = plan.sounding(t) if plan is not None else {}
        solo = next((who for a, b, who in plan.solos if a <= t < b), "") if plan is not None else ""
        now = [*(found.get(part) for part in PARTS), solo]
        if len(now) != len(self._sounding) or any(a is not b for a, b in zip(now, self._sounding)):
            self._sounding = now
            self.words.setText("<table cellspacing='0'>" + "".join(
                self._line(part, found.get(part), solo if part == "voice" else "") for part in PARTS) + "</table>")

    def _line(self, part: str, p, solo: str = "") -> str:
        """A lane's row: who plays, where in its song the piece starts, how far it was moved, and the song (last: a long name is
        cut). `solo`: who plays the tune while its lane rests."""
        gray = "color:gray; padding-right:8px"
        if p is None:
            rest = solo_text(solo, self.names) if solo else "–"
            return f"<tr><td style='{gray}'>{self.names[part]}</td><td style='{gray}'{' colspan=3' * bool(solo)}>{rest}</td></tr>"
        who = player(p, self.names)
        return (f"<tr><td style='{gray}'>{self.names[part]}</td>"
                f"<td style='{gray}'>{f'{who.lower()}, ' if who else ''}from {clock(p.start)}</td>"
                f"<td style='{gray}'>{moved(p.up)}</td>"
                f"<td style='white-space:nowrap'><span style='color:{self._color(p.track_id).name()}'>■</span> "
                f"{html.escape(self._label(p.track_id))}</td></tr>")

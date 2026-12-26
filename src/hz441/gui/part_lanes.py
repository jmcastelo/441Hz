"""A walk that mixes parts, as a picture: a lane for each part, its pieces one after the other, one colour for each song.

Time runs to the right. A block is a piece: its song, the semitones it was moved, and below, where there is room, where in
the song it starts. Clicking plays the walk from there; a right click asks for a menu for the piece. The wheel moves along the walk, with Ctrl
it changes how much of it is seen. While the walk plays the picture keeps up with it, unless it was moved away from the
playhead. Below the lanes, what each part is playing.

Where instruments may take the place of a part (M52), its lane is called after its work, *Harmony* or *Tune*, and each piece says
who plays it.
"""

from __future__ import annotations

import html
import math

from PySide6.QtCore import QEvent, QPoint, QRectF, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPalette, QPen
from PySide6.QtWidgets import QAbstractScrollArea, QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from ..analysis.parts import label as part_label
from ..parts import PARTS
from ..parts_walk import OWN_PARTS

NAMES = {"drums": "Drums", "bass": "Bass", "rest": "Rest", "voice": "Voice"}
WORK = {"rest": ("mix_harmony", "Harmony"), "voice": ("mix_tune", "Tune")}      # lane → whose choice, and its name then
SCALES = (2.0, 60.0)            # pixels a second
SCALE = 12.0
LANE = (20, 46)                 # pixels: a lane's least and greatest height
GAP = 2                         # between lanes, and between a lane's pieces
RULER = 18
TICKS = (1, 2, 5, 10, 15, 30, 60, 120, 300)     # s between the ruler's marks: the first at least `TICK_ROOM` apart
TICK_ROOM = 50
FOLLOW = 0.8                    # the playhead past this share of the width brings the next stretch in


def clock(seconds: float) -> str:
    m, s = divmod(int(max(0.0, seconds)), 60)
    return f"{m}:{s:02d}"


def moved(up: int) -> str:
    """"+2", "−1", or nothing for a piece in its own key."""
    return f"{'+' if up > 0 else '−'}{abs(up)}" if up else ""


def lane_names(options) -> dict[str, str]:
    """What the lanes of a walk with these options are called."""
    return NAMES | {lane: work for lane, (option, work) in WORK.items()
                    if options is not None and options.mix == "patchwork" and getattr(options, option) != OWN_PARTS[option]}


class LanesView(QAbstractScrollArea):
    clicked = Signal(float)                 # walk time (s)
    menuRequested = Signal(object, QPoint)  # the piece, where on the screen

    def __init__(self, label, color, parent=None):
        """`label(track_id)`, `color(track_id)`: a song's name and QColor."""
        super().__init__(parent)
        self._label, self._color = label, color
        self.plan = None
        self.names = NAMES                      # the lanes'
        self.time = 0.0
        self.scale = min(max(float(QSettings().value("walks/lanes_scale", SCALE)), SCALES[0]), SCALES[1])
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)     # (always, or the lanes would jump)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.horizontalScrollBar().valueChanged.connect(lambda _: self.viewport().update())
        self.setToolTip("Click: play from there. Right-click a piece for more. Wheel: along the walk; Ctrl+wheel: more or "
                        "less of it")

    # --- what is shown ----------------------------------------------------------------------

    def set_plan(self, plan) -> None:
        self.plan, self.time = plan, 0.0
        self.names = lane_names(plan.lanes["rest"].options if plan is not None else None)
        self.horizontalScrollBar().setValue(0)
        self.grown()

    def grown(self) -> None:
        """The plan has more pieces."""
        self._range()
        self.viewport().update()

    def set_time(self, t: float) -> None:
        bar, before = self.horizontalScrollBar(), self.x_of(self.time)
        seen = self.gutter <= before <= self.viewport().width()
        self.time = t
        x = self.x_of(t)
        room = self.viewport().width() - self.gutter
        if seen and not bar.isSliderDown() and not self.gutter <= x <= self.gutter + FOLLOW * room:
            bar.setValue(int(t * self.scale - 0.15 * room))
        self.viewport().update()

    def player(self, p) -> str:
        """The part or instrument that plays a piece; nothing if its lane is named after it."""
        return "" if p.source == p.lane and self.names[p.lane] == NAMES[p.lane] else part_label(p.source)

    # --- geometry ---------------------------------------------------------------------------

    @property
    def gutter(self) -> int:
        """The width of the lanes' names."""
        return int(max(QFontMetricsF(self.font()).horizontalAdvance(n) for n in self.names.values())) + 12

    def x_of(self, t: float) -> float:
        return self.gutter + t * self.scale - self.horizontalScrollBar().value()

    def time_at(self, x: float) -> float:
        return (x - self.gutter + self.horizontalScrollBar().value()) / self.scale

    def _lane_height(self) -> float:
        h = (self.viewport().height() - RULER) / len(PARTS) - GAP
        return min(max(h, LANE[0]), LANE[1])

    def lane_rect(self, part: str) -> QRectF:
        h = self._lane_height()
        return QRectF(self.gutter, RULER + PARTS.index(part) * (h + GAP), max(0, self.viewport().width() - self.gutter), h)

    def piece_at(self, pos) -> object | None:
        if self.plan is None or pos.x() < self.gutter:
            return None
        part = next((p for p in PARTS if self.lane_rect(p).contains(pos.x(), pos.y())), None)
        return self.plan.lanes[part].piece_at(self.time_at(pos.x())) if part else None

    def _end(self) -> float:
        pieces = [lane.pieces[-1] for lane in self.plan.lanes.values() if lane.pieces] if self.plan is not None else []
        return max((p.at + p.length for p in pieces), default=0.0)

    def _range(self) -> None:
        room = max(1, self.viewport().width() - self.gutter)
        bar = self.horizontalScrollBar()
        bar.setRange(0, max(0, math.ceil(self._end() * self.scale - room + 8)))
        bar.setPageStep(room)
        bar.setSingleStep(max(1, room // 12))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(420, RULER + len(PARTS) * (LANE[1] + GAP) + self.horizontalScrollBar().sizeHint().height() + 4)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, RULER + len(PARTS) * (LANE[0] + GAP) + self.horizontalScrollBar().sizeHint().height() + 4)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._range()

    # --- hands ------------------------------------------------------------------------------

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = (event.angleDelta().y() or event.angleDelta().x()) / 120
        bar = self.horizontalScrollBar()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            x = max(event.position().x(), self.gutter)
            t = self.time_at(x)
            self.scale = min(max(self.scale * 1.25 ** steps, SCALES[0]), SCALES[1])
            QSettings().setValue("walks/lanes_scale", self.scale)
            self._range()
            bar.setValue(int(round(t * self.scale - (x - self.gutter))))       # what is under the pointer stays there
            self.viewport().update()
        else:
            bar.setValue(int(bar.value() - steps * bar.pageStep() / 6))
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        t = self.time_at(event.position().x())
        if event.button() == Qt.MouseButton.LeftButton and event.position().x() >= self.gutter and 0 <= t < self._end():
            self.clicked.emit(t)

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
        who = self.player(p)
        lines = [f"{self.names[p.lane]}{f' ({who.lower()})' if who else ''}: {self._label(p.track_id)}",
                 f"from {clock(p.start)}, {p.beats} beats, at {clock(p.at)} in the walk"]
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
        step = next((t for t in TICKS if t * self.scale >= TICK_ROOM), TICKS[-1])
        for k in range(int(first // step), int(last // step) + 1):
            painter.setPen(gray)
            painter.drawText(QRectF(self.x_of(k * step) + 3, 0, 80, RULER), Qt.AlignmentFlag.AlignVCenter, clock(k * step))
            painter.drawLine(int(self.x_of(k * step)), 4, int(self.x_of(k * step)), RULER - 3)
        for part in PARTS:
            for p in self.plan.lanes[part].pieces:
                if p.at + p.length > first and p.at < last:
                    self._paint_piece(painter, p, self.lane_rect(part), metrics)
        x = self.x_of(self.time)
        painter.setPen(QPen(ink, 2))
        painter.drawLine(int(x), 0, int(x), int(self.lane_rect(PARTS[-1]).bottom()))

    def _paint_piece(self, painter, p, lane: QRectF, metrics) -> None:
        x, w = self.x_of(p.at), p.length * self.scale
        box = QRectF(x, lane.y(), max(1.0, w - GAP), lane.height())
        color = QColor(self._color(p.track_id))
        sounding = p.at <= self.time < p.at + p.length
        if not sounding:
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
        who, name = self.player(p), " ".join(t for t in (moved(p.up), self._label(p.track_id)) if t)
        if box.height() >= 2 * metrics.height() + 2:
            lines = [name, f"{who}, from {clock(p.start)}" if who else f"from {clock(p.start)}"]
        else:
            lines = [f"{who}: {name}" if who else name]
        painter.drawText(text, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         "\n".join(metrics.elidedText(line, Qt.TextElideMode.ElideRight, text.width()) for line in lines))


class PartLanes(QWidget):
    """The lanes, and what sounds written below them."""

    def __init__(self, label, color, parent=None):
        super().__init__(parent)
        self._label, self._color = label, color
        self.view = LanesView(label, color)
        self.clicked, self.menuRequested = self.view.clicked, self.view.menuRequested
        self.words = QLabel(textFormat=Qt.TextFormat.RichText)
        self.words.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.words.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._sounding: list = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        layout.addWidget(self.words)
        layout.addStretch(1)

    def set_plan(self, plan) -> None:
        self.view.set_plan(plan)
        self._sounding = []
        self.words.setText("")
        if plan is not None:
            self.set_time(0.0)

    @property
    def names(self) -> dict[str, str]:
        """What the lanes are called."""
        return self.view.names

    def grown(self) -> None:
        self.view.grown()

    def set_time(self, t: float) -> None:
        self.view.set_time(t)
        plan = self.view.plan
        found = plan.sounding(t) if plan is not None else {}
        now = [found.get(part) for part in PARTS]
        if len(now) != len(self._sounding) or any(a is not b for a, b in zip(now, self._sounding)):
            self._sounding = now
            self.words.setText("<table cellspacing='0'>" + "".join(self._line(part, p) for part, p in zip(PARTS, now)) + "</table>")

    def _line(self, part: str, p) -> str:
        """A lane's row: who plays, where in its song the piece starts, how far it was moved, and the song (last: a long name is
        cut)."""
        gray = "color:gray; padding-right:8px"
        if p is None:
            return f"<tr><td style='{gray}'>{self.names[part]}</td><td style='{gray}'>–</td></tr>"
        who = self.view.player(p)
        return (f"<tr><td style='{gray}'>{self.names[part]}</td>"
                f"<td style='{gray}'>{f'{who.lower()}, ' if who else ''}from {clock(p.start)}</td>"
                f"<td style='{gray}'>{moved(p.up)}</td>"
                f"<td style='white-space:nowrap'><span style='color:{self._color(p.track_id).name()}'>■</span> "
                f"{html.escape(self._label(p.track_id))}</td></tr>")

"""The names of the grid of pictures side by side: of a song (`SongName`), with what tells two takes of a tune apart, and of a
picture (`PictureName`), with what its colours stand for. `paint_on` draws them in a saved image, as names only: without what
answers the mouse, or tells what is going on in the program."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from .picture_keys import Key, KeyView, key_font, paint_key
from .portrait_view import DIM, TEXT
from .song_squares import clock

FOCUSED, PLAYING = QColor("#ffffff"), QColor("#e0b060")     # the frames of the herbarium
WIDTH = 160             # pixels, where the songs go down
MARGIN = 6
DOT = 4.0               # the radius of the song's colour
TITLE_LINES = 2
KEY_WIDTH, KEY_LINES = 136, 5.6     # the room for a picture's key: pixels where the pictures go down, lines where they go across
BUTTON = (f"QPushButton {{ color: {TEXT.name()}; border: none; border-radius: 4px; padding: 2px 4px 2px 0; font-weight: bold; text-align: left; }}"
          "QPushButton:hover { background: rgba(255, 255, 255, 35); }")
ELLIPSIS = Qt.TextElideMode.ElideRight


def wrapped(text: str, fm: QFontMetrics, width: int, most: int) -> list[str]:
    """`text` on at most so many lines that are no wider than `width`; what does not fit is left out, with an ellipsis."""
    lines: list[str] = []
    words = text.split()
    while words:
        if len(lines) == most - 1:
            return [*lines, fm.elidedText(" ".join(words), ELLIPSIS, width)]
        n = 1
        while n < len(words) and fm.horizontalAdvance(" ".join(words[:n + 1])) <= width:
            n += 1
        lines.append(fm.elidedText(" ".join(words[:n]), ELLIPSIS, width))
        words = words[n:]
    return lines


class SongName(QWidget):
    """A song's title, its artist, its length and its album, with a dot in the colour it has in the 3D view. A click chooses it, a
    double-click plays it; framed as in the herbarium, white when it is focused and amber when it plays."""

    clicked = Signal(int)
    doubleClicked = Signal(int)

    def __init__(self, track, colour: QColor, parent=None):
        super().__init__(parent)
        self.track_id, self.colour = int(track.id), colour
        self.title, self.artist = track.title or Path(track.path).stem, track.artist or ""
        self.more = " · ".join(x for x in (clock(track.duration) if track.duration else "", track.album or "") if x)
        self.focused = self.playing = False
        self.bold = QFont(self.font())
        self.bold.setBold(True)
        self.setToolTip("\n".join(x for x in (self.title, self.artist, self.more) if x) + "\n\nClick to focus it, double-click to play it")

    def set_marks(self, focused: bool, playing: bool) -> None:
        if (focused, playing) != (self.focused, self.playing):
            self.focused, self.playing = focused, playing
            self.update()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(WIDTH, (TITLE_LINES + 2) * self.fontMetrics().height() + 2 * MARGIN)

    def lines(self, width: int) -> list[tuple[str, bool]]:
        """What is written in this width: (line, whether it is of the title)."""
        room = int(width - 4 * MARGIN - 2 * DOT)
        title = wrapped(self.title, QFontMetrics(self.bold), room, TITLE_LINES)
        return [*((line, True) for line in title),
                *((self.fontMetrics().elidedText(line, ELLIPSIS, room), False) for line in (self.artist, self.more) if line)]

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.focused or self.playing:
            p.setPen(QPen(FOCUSED if self.focused else PLAYING, 1.5))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 4, 4)
        self.paint_on(p, self.width(), self.height())
        p.end()

    def paint_on(self, p: QPainter, width: float, height: float) -> None:
        lines, high = self.lines(int(width)), self.fontMetrics().height()
        y = (height - len(lines) * high) / 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.colour)
        p.drawEllipse(QPointF(MARGIN + DOT, y + high / 2), DOT, DOT)
        for text, title in lines:
            p.setFont(self.bold if title else self.font())
            p.setPen(TEXT if title else DIM)
            p.drawText(QRectF(2 * MARGIN + 2 * DOT, y, width, high), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
            y += high

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.track_id)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit(self.track_id)


class PictureName(QWidget):
    """What a row, or a column, of pictures shows: a button with its name, for its options, and under it what its colours stand for.
    It asks for the same room whatever they stand for, so that the pictures do not move."""

    def __init__(self, name: str, tip: str = "", parent=None):
        super().__init__(parent)
        self.name = name
        self.button = QPushButton()
        self.button.setText(f"{name} ▾")
        self.button.setStyleSheet(BUTTON)
        self.view = KeyView()
        self.setToolTip(f"{tip}\n\nClick the name for its options".strip())
        column = QVBoxLayout(self)
        column.setContentsMargins(MARGIN, MARGIN // 2, MARGIN, MARGIN)
        column.setSpacing(MARGIN // 2)
        column.addWidget(self.button, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        column.addWidget(self.view, 1)

    def set_key(self, key: Key) -> None:
        self.view.set_key(key)

    def set_legend(self, on: bool) -> None:
        self.view.setVisible(on)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        name, line = self.button.sizeHint(), QFontMetricsF(key_font(self.font())).height()
        wide, high = (KEY_WIDTH, round(KEY_LINES * line) + MARGIN // 2) if not self.view.isHidden() else (0, 0)
        return QSize(max(name.width(), wide) + 2 * MARGIN, name.height() + high + 2 * MARGIN)

    def paint_on(self, p: QPainter, width: float, height: float) -> None:
        bold = QFont(self.font())
        bold.setBold(True)
        p.setFont(bold)
        p.setPen(TEXT)
        high = QFontMetrics(bold).height()
        p.drawText(QRectF(MARGIN, MARGIN, width, high), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.name)
        if not self.view.isHidden():
            p.setFont(self.font())
            top = 2 * MARGIN + high
            paint_key(p, self.view.key, MARGIN, top, width - 2 * MARGIN, height - top)

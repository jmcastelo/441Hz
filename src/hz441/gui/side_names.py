"""The names of the grid of pictures side by side: of a song (`SongName`), with what tells two takes of a tune apart, and of a
picture (`PictureName`)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QLabel, QWidget

from .portrait_view import DIM, TEXT
from .song_matrix import clock

FOCUSED, PLAYING = QColor("#ffffff"), QColor("#e0b060")     # the frames of the herbarium
WIDTH = 160             # pixels, where the songs go down
MARGIN = 6
DOT = 4.0               # the radius of the song's colour
TITLE_LINES = 2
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
        lines, high = self.lines(self.width()), self.fontMetrics().height()
        y = (self.height() - len(lines) * high) / 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.colour)
        p.drawEllipse(QPointF(MARGIN + DOT, y + high / 2), DOT, DOT)
        for text, title in lines:
            p.setFont(self.bold if title else self.font())
            p.setPen(TEXT if title else DIM)
            p.drawText(QRectF(2 * MARGIN + 2 * DOT, y, self.width(), high), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
            y += high
        p.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.track_id)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit(self.track_id)


class PictureName(QLabel):
    """What a row, or a column, of pictures shows."""

    def __init__(self, text: str, tip: str = "", parent=None):
        super().__init__(text, parent)
        self.setToolTip(tip)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMargin(MARGIN)
        self.setStyleSheet(f"color: {TEXT.name()};")

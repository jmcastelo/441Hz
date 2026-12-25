"""A grid of square cells whose names stay in sight while it scrolls (`PictureGrid`): one row of names over it, one column beside it.

It knows nothing of songs or pictures: it is given the widgets (`lay`) and only places them. The cells are all as large, either as
large as fits, so that everything is in sight (`fitted`), or of a side of one's own (`set_side`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PySide6.QtCore import QSize
from PySide6.QtGui import QPainter, QPalette
from PySide6.QtWidgets import QFrame, QScrollArea, QWidget

from .part_colours import GROUND

GAP = 4                 # pixels between two cells
SMALLEST = 200          # of a cell that is made to fit: from there on one scrolls


def fitted(width: int, height: int, across: int, down: int) -> int:
    """The side of the largest square cells of which `across` × `down` fit in `width` × `height`; never under `SMALLEST`."""
    if not across or not down:
        return SMALLEST
    return max(SMALLEST, min((width - GAP * (across - 1)) // across, (height - GAP * (down - 1)) // down))


def _ground(widget: QWidget) -> QWidget:
    """The pictures' ground behind it. (By its palette: a style sheet would reach the scroll bars.)"""
    palette = widget.palette()
    palette.setColor(QPalette.ColorRole.Window, GROUND)
    widget.setPalette(palette)
    widget.setAutoFillBackground(True)
    return widget


class _Names(QWidget):
    """The names along one edge, seen through a window of their own that follows the cells."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.strip = QWidget(self)
        self.widgets: list[QWidget] = []

    def thickness(self, across: bool) -> int:
        hints = [w.sizeHint() for w in self.widgets]
        return max((h.height() if across else h.width() for h in hints), default=0)


class PictureGrid(QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.board = QWidget()
        self.setWidget(self.board)
        self.over, self.beside, self.corner = _Names(self), _Names(self), QWidget(self)
        for w in (self.board, self.over, self.beside, self.corner):
            _ground(w)
        self.cells: dict[tuple[int, int], QWidget] = {}         # (column, row) → what stands there
        self.side = 0                                           # of a cell, as asked for; 0: as fits
        self._margins = (0, 0)
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            bar.valueChanged.connect(self._follow)

    def lay(self, over: Sequence[QWidget], beside: Sequence[QWidget], cells: Mapping[tuple[int, int], QWidget]) -> None:
        """Show these names, from left to right and from top to bottom, and these cells, by (column, row). What was here and is no
        longer among them is hidden."""
        old = {*self.over.widgets, *self.beside.widgets, *self.cells.values()}
        self.over.widgets, self.beside.widgets, self.cells = list(over), list(beside), dict(cells)
        for parent, widgets in ((self.over.strip, over), (self.beside.strip, beside), (self.board, cells.values())):
            for w in widgets:
                if w.parentWidget() is not parent:
                    w.setParent(parent)
        for w in old - {*over, *beside, *cells.values()}:
            w.hide()
        self.arrange()
        for w in (*over, *beside, *cells.values()):
            w.show()

    def set_side(self, side: int) -> None:
        """The side of the cells in pixels; 0: as large as fits."""
        self.side = side
        self.arrange()

    def cell(self) -> int:
        """The side of the cells as drawn."""
        room = self.maximumViewportSize()
        return self.side or fitted(room.width(), room.height(), len(self.over.widgets), len(self.beside.widgets))

    def margins(self) -> tuple[int, int]:
        """(width of the names beside, height of those over the cells)."""
        return self._margins

    def arrange(self) -> None:
        """Place everything for the room there is."""
        margins = self.beside.thickness(False), self.over.thickness(True)
        if margins != self._margins:
            self._margins = margins                 # (setting them calls `resizeEvent`, and so this again)
            self.setViewportMargins(*margins, 0, 0)
        across, down, side = len(self.over.widgets), len(self.beside.widgets), self.cell()
        size = QSize(*(max(0, n * (side + GAP) - GAP) for n in (across, down)))
        self.board.resize(size)
        for (column, row), w in self.cells.items():
            w.setGeometry(column * (side + GAP), row * (side + GAP), side, side)
        for i, w in enumerate(self.over.widgets):
            w.setGeometry(i * (side + GAP), 0, side, margins[1])
        for i, w in enumerate(self.beside.widgets):
            w.setGeometry(0, i * (side + GAP), margins[0], side)
        self.over.strip.resize(size.width(), margins[1])
        self.beside.strip.resize(margins[0], size.height())
        self._follow()

    def _follow(self) -> None:
        """The names stand where their cells are."""
        seen, (left, top) = self.viewport().geometry(), self._margins
        self.corner.setGeometry(seen.x() - left, seen.y() - top, left, top)
        self.over.setGeometry(seen.x(), seen.y() - top, seen.width(), top)
        self.beside.setGeometry(seen.x() - left, seen.y(), left, seen.height())
        self.over.strip.move(-self.horizontalScrollBar().value(), 0)
        self.beside.strip.move(0, -self.verticalScrollBar().value())

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        """The room beside the cells. (A palette will not do here: the style sheet of the docks takes it over.)"""
        p = QPainter(self.viewport())
        p.fillRect(event.rect(), GROUND)
        p.end()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.arrange()

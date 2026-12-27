"""A chart of pyqtgraph as one drawing, with its title: as it stands on the screen, but finer, and without the playhead and the line
that follows the mouse (Timelines, *Save image…*)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import pyqtgraph as pg
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem, QWidget

from .image_file import fineness, write

EDGE = 10.0             # pixels at the sides of the title, and above it
APART = 24.0            # at least, between the title and what is said beside it
TITLE, SAID = QColor("#e4e4ea"), QColor("#9a9aa4")


class ChartImage:
    """`title` in bold, and what is `said` beside it, or under it if both do not fit; `unseen`: items that are left out."""

    def __init__(self, chart: pg.GraphicsView, title: str, said: str = "", unseen: Iterable[QGraphicsItem] = ()):
        self.chart, self.title, self.said, self.unseen = chart, title, said, list(unseen)
        self.plain, self.bold = QFont(chart.font()), QFont(chart.font())
        self.bold.setBold(True)
        self.line = math.ceil(QFontMetricsF(self.bold).height()) + 2        # (whole pixels: else a line shows at the edge of the chart)
        room = chart.width() - 2 * EDGE - APART
        self.beside = QFontMetricsF(self.bold).horizontalAdvance(title) + QFontMetricsF(self.plain).horizontalAdvance(said) <= room
        self.head = EDGE + self.line * (1 if self.beside or not said else 2)

    @property
    def width(self) -> float:
        return float(self.chart.width())

    @property
    def height(self) -> float:
        return self.head + self.chart.height()

    def save(self, path: str) -> None:
        """OSError if it cannot be written."""
        write(path, self.width, self.height, self.paint, fineness(self.width, self.height), self.title)

    def paint(self, p: QPainter) -> None:
        p.fillRect(QRectF(0, 0, self.width, self.height), self.chart.backgroundBrush())
        self._write(p, self.bold, TITLE, self.title, EDGE, Qt.AlignmentFlag.AlignLeft)
        self._write(p, self.plain, SAID, self.said, EDGE if self.beside else EDGE + self.line,
                    Qt.AlignmentFlag.AlignRight if self.beside else Qt.AlignmentFlag.AlignLeft)
        with self._as_drawn(p.worldTransform().m11()):
            p.save()
            p.translate(0, self.head)
            QWidget.render(self.chart, p, QPoint(0, 0))         # (as a widget: the view's own `render` makes everything smaller)
            p.restore()

    def _write(self, p: QPainter, font: QFont, colour: QColor, text: str, top: float, side: Qt.AlignmentFlag) -> None:
        room = self.width - 2 * EDGE
        p.setFont(font)
        p.setPen(colour)
        p.drawText(QRectF(EDGE, top, room, self.line), side | Qt.AlignmentFlag.AlignVCenter,
                   QFontMetricsF(font).elidedText(text, Qt.TextElideMode.ElideRight, room))

    @contextmanager
    def _as_drawn(self, fine: float) -> Iterator[None]:
        """Without what is left out, and with curves as thick as on the screen: their pens count the pixels of the image, which has
        `fine` of them for each."""
        before = [item.opacity() for item in self.unseen]
        curves = [item for item in self.chart.scene().items() if isinstance(item, (pg.PlotCurveItem, pg.PlotDataItem))]
        pens = [item.opts["pen"] for item in curves]
        try:
            for item in self.unseen:
                item.setOpacity(0.0)        # (hidden, the chart would find its scale anew)
            for item, pen in zip(curves, pens):
                if pen is not None:
                    item.opts["pen"] = wider = QPen(pg.mkPen(pen))
                    wider.setWidthF(wider.widthF() * fine)
            yield
        finally:
            for item, pen in zip(curves, pens):
                item.opts["pen"] = pen
            for item, opacity in zip(self.unseen, before):
                item.setOpacity(opacity)

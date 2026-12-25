"""The legend of a large picture whose colours are the parts: rows of text in a frame, some after a patch of their colour."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPen

from .portrait_view import LEGEND_EDGE, LEGEND_FILL, TEXT

PAD = 8.0
PATCH = 0.7             # of the letters' height
BESIDE = 6.0            # pixels from a patch to its text


def paint_rows(p: QPainter, rows: Sequence[tuple[QColor | None, str]], x: float, y: float) -> QRectF:
    """(its patch or None, the text) of each row, in a frame whose top left is (x, y); returns the frame."""
    p.save()
    font = QFont(p.font())
    font.setPointSizeF(8.5)
    p.setFont(font)
    fm = p.fontMetrics()
    side = PATCH * fm.ascent()
    left = {True: side + BESIDE, False: 0.0}
    width = max(fm.horizontalAdvance(text) + left[c is not None] for c, text in rows) + 2 * PAD
    frame = QRectF(x, y, width, len(rows) * (fm.height() + 1) + 2 * PAD)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(LEGEND_EDGE, 1.0))
    p.setBrush(LEGEND_FILL)
    p.drawRoundedRect(frame, 6, 6)
    p.setPen(TEXT)
    ty = y + PAD
    for colour, text in rows:
        if colour is not None:
            p.fillRect(QRectF(x + PAD, ty + fm.ascent() - side, side, side), colour)
        p.drawText(QPointF(x + PAD + left[colour is not None], ty + fm.ascent()), text)
        ty += fm.height() + 1
    p.restore()
    return frame

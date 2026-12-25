"""The pictures side by side as one drawing, with their names: everything, also what is out of sight (`paint_grid`)."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF
from PySide6.QtGui import QPainter

from .part_colours import GROUND
from .picture_grid import GAP, PictureGrid

FINE = 2.0                      # pixels of an image for each on the screen …
LONGEST, MOST = 16_000, 80e6    # … unless it had more than these: on a side, in all


def size(grid: PictureGrid) -> tuple[int, int]:
    """(width, height) of all of it, names and cells, as large as on the screen."""
    left, top = grid.margins()
    across, down = len(grid.over.widgets), len(grid.beside.widgets)
    return left + across * (grid.cell() + GAP), top + down * (grid.cell() + GAP)


def fineness(width: float, height: float) -> float:
    return min(FINE, LONGEST / max(width, height), math.sqrt(MOST / (width * height)))


def paint_grid(p: QPainter, grid: PictureGrid) -> None:
    (left, top), side = grid.margins(), grid.cell()
    step = side + GAP

    def draw(paint, x: float, y: float, width: float, height: float) -> None:
        p.save()
        p.translate(x, y)
        p.setClipRect(QRectF(0, 0, width, height))
        paint(p, width, height)
        p.restore()

    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.fillRect(QRectF(0, 0, *size(grid)), GROUND)
    for i, name in enumerate(grid.over.widgets):
        draw(name.paint_on, left + i * step, 0, side, top)
    for i, name in enumerate(grid.beside.widgets):
        draw(name.paint_on, 0, top + i * step, left, side)
    for (column, row), view in grid.cells.items():
        draw(view.render, left + column * step, top + row * step, side, side)

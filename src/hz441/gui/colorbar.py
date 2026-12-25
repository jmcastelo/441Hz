"""Colour bars: which number each colour of an image or a 3D view stands for.

- `image_bar`: a pyqtgraph ColorBarItem (not interactive) for the 2D images. Attached to an
  ImageItem, the bar owns the image's colour map and levels, so set levels through `bar.setLevels`.
- `ColorBar`: a small horizontal bar as a Qt widget, for the pygfx views (3D view, 3D surface).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPalette
from PySide6.QtWidgets import QWidget

BAR_WIDTH = 10


def image_bar(cmap: str | pg.ColorMap, label: str = "") -> pg.ColorBarItem:
    """A vertical colour bar for an image; `label` says what the colours measure (with the unit)."""
    bar = pg.ColorBarItem(values=(0.0, 1.0), width=BAR_WIDTH,
                          colorMap=pg.colormap.get(cmap) if isinstance(cmap, str) else cmap,
                          interactive=False, colorMapMenu=False)
    bar.getAxis("right").setStyle(tickFont=_small_font())
    bar.getAxis("right").enableAutoSIPrefix(False)      # real values, not "(x0.001)"
    if label:
        bar.getAxis("right").setLabel(label, **{"font-size": "8pt", "color": "#aaaab4"})
    return bar


def attach(bar: pg.ColorBarItem, image: pg.ImageItem, plot: pg.PlotItem) -> None:
    """Put the bar at the right of the plot, driving the image's colours."""
    bar.setImageItem(image, insert_in=plot)


def set_levels(bar: pg.ColorBarItem, lo: float, hi: float) -> None:
    lo, hi = float(lo), float(hi)
    bar.setLevels((lo, hi if hi > lo else lo + 1e-6))


def _small_font() -> QFont:
    f = QFont()
    f.setPointSizeF(8)
    return f


def _fmt(v: float) -> str:
    return f"{v:.3g}"


class ColorBar(QWidget):
    """A horizontal colour bar: title above, gradient, and the values at both ends and the middle."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image: QImage | None = None
        self._lo = self._hi = 0.0
        self._title = ""
        self._fmt = _fmt
        self.setFixedHeight(42)
        self.setMinimumWidth(160)
        self.setMaximumWidth(360)

    def set_scale(self, cmap: str | pg.ColorMap, lo: float, hi: float, title: str = "", fmt=_fmt) -> None:
        cmap = pg.colormap.get(cmap) if isinstance(cmap, str) else cmap
        colors = cmap.map(np.linspace(0, 1, 256), mode="byte")[:, :3]
        row = np.ascontiguousarray(colors.astype(np.uint8)[None, :, :])
        self._image = QImage(row.data, 256, 1, 256 * 3, QImage.Format.Format_RGB888).copy()
        self._lo, self._hi, self._title, self._fmt = float(lo), float(hi), title, fmt
        self.setToolTip(f"{title}: {fmt(lo)} → {fmt(hi)}" if title else "")
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        if self._image is None:
            return
        p = QPainter(self)
        p.setFont(_small_font())
        fm = p.fontMetrics()
        text = self.palette().color(QPalette.ColorRole.WindowText)
        dim = QColor(text)
        dim.setAlphaF(0.65)
        p.setPen(dim)
        p.drawText(QRectF(4, 0, self.width() - 8, 13), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(self._title, Qt.TextElideMode.ElideRight, self.width() - 8))
        left, right = 4, self.width() - 4
        bar = QRectF(left, 14, max(10, right - left), 9)
        p.drawImage(bar, self._image)
        p.setPen(dim)
        p.drawRect(bar)
        for q, align in ((0.0, Qt.AlignmentFlag.AlignLeft), (0.5, Qt.AlignmentFlag.AlignHCenter),
                         (1.0, Qt.AlignmentFlag.AlignRight)):
            x = bar.left() + q * bar.width()
            p.drawLine(int(x), int(bar.bottom()), int(x), int(bar.bottom()) + 3)
            v = self._lo + q * (self._hi - self._lo)
            w = 90
            x0 = x if q == 0 else x - w if q == 1 else x - w / 2
            p.setPen(text)
            p.drawText(QRectF(x0, bar.bottom() + 3, w, 14), align | Qt.AlignmentFlag.AlignTop, self._fmt(v))
            p.setPen(dim)
        p.end()

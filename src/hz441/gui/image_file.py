"""A drawing in a file: asking where (`ask`), and writing it (`write`), as an image or, if the name ends in .svg, as a drawing."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QRectF, QSettings, QSize
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QFileDialog, QWidget

FOLDER = "portraits/dir"                # the setting with the folder of the last one
ENDINGS = (".png", ".svg", ".jpg", ".jpeg")


def ask(parent: QWidget, what: str, name: str) -> str | None:
    """Where to save it, starting with this `name` (no ending) in the last folder; None if nowhere."""
    start = str(Path(QSettings().value(FOLDER, str(Path.home()))) / f"{name}.png")
    path, _ = QFileDialog.getSaveFileName(parent, f"Save {what}", start, "PNG image (*.png);;SVG drawing (*.svg)")
    if not path:
        return None
    return path if path.lower().endswith(ENDINGS) else path + ".png"


def write(path: str, width: float, height: float, paint: Callable[[QPainter], None], scale: float = 1.0, title: str = "") -> None:
    """Write what `paint` draws on `width` × `height`; an image has `scale` pixels for each of these. OSError if it cannot be."""
    if path.lower().endswith(".svg"):
        from PySide6.QtSvg import QSvgGenerator

        device = QSvgGenerator()
        device.setFileName(path)
        device.setSize(QSize(round(width), round(height)))
        device.setViewBox(QRectF(0, 0, width, height))
        device.setTitle(title)
        scale = 1.0
    else:
        device = QImage(round(width * scale), round(height * scale), QImage.Format.Format_ARGB32)
    p = QPainter()
    if not p.begin(device):
        raise OSError(f"Could not write {path}")
    p.scale(scale, scale)
    paint(p)
    p.end()
    if isinstance(device, QImage) and not device.save(path):
        raise OSError(f"Could not write {path}")
    QSettings().setValue(FOLDER, str(Path(path).parent))

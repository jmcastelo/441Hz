"""A drawing in a file: asking where (`ask`), and writing it (`write`), as an image or, if the name ends in .svg, as a drawing."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QRectF, QSettings, QSize
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtWidgets import QFileDialog, QWidget

FOLDER = "portraits/dir"                # the setting with the folder of the last one
ENDINGS = (".png", ".svg", ".jpg", ".jpeg")
FINE = 2.0                      # pixels of an image for each on the screen …
LONGEST, MOST = 16_000, 80e6    # … unless it had more than these: on a side, in all


def fineness(width: float, height: float) -> float:
    """The `scale` of an image of something that is `width` × `height` on the screen."""
    return min(FINE, LONGEST / max(width, height), math.sqrt(MOST / (width * height)))


def file_name(text: str) -> str:
    """The name of a song, or another title, without what a file cannot have in its name on some system."""
    return "".join("_" if ch in '<>:"/\\|?*' or not ch.isprintable() else ch for ch in text).strip(" .")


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
        device.setResolution(round(QGuiApplication.primaryScreen().logicalDotsPerInch()))      # (letters as large as on the screen)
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

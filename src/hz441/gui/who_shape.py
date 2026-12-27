"""*Who plays* of a song as a shape for any size: a lane for each part and instrument in its own colour, as bright as it is loud. For
several songs, a row each (`song_rows`); of one song, Timelines draws it as an image with the names beside it."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter

from ..analysis.parts import PLAYS, label
from .part_colours import COLOURS, of_levels
from .song_shape import SongShape


class LaidLanes(NamedTuple):
    place: QRectF           # in pixels
    image: QImage           # a pixel wide for each pixel, and a lane high for each lane


class WhoShape(SongShape):
    """`level` (beats, names): how loud each is, in dB beside the song's loudness, from the foot up."""

    def __init__(self, times: np.ndarray, duration: float, level: np.ndarray, names: list[str]):
        super().__init__(times, duration)
        self.level, self.names = level, list(names)

    def _keep(self, beats, moved):
        self.level = self.level[beats]

    def describe(self, x: float, y: float, _pixel: float) -> str:
        """"Saxophone, −4 dB": the lane at a height, and how loud it is at a moment."""
        if not (self.edges[0] <= x < self.edges[-1] and 0 <= y < 1):
            return ""
        i = int(y * len(self.names))
        level = self.level[self.beat_at(x), i]
        return f"{label(self.names[i])}, " + (f"{level:.0f} dB".replace("-", "−") if level > PLAYS else "not playing")

    def lay_out(self, scale: float, left: float, tall: float, foot: float, start: float, end: float) -> LaidLanes:
        wide = scale * (end - start)
        n = max(1, int(np.ceil(wide)))
        at = np.searchsorted(self.edges, start + (np.arange(n) + 0.5) / n * (end - start), side="right") - 1
        now = self.level[np.clip(at, 0, len(self.level) - 1)]
        lanes = [of_levels(now[:, i], COLOURS[name]) for i, name in enumerate(self.names)][::-1]        # (an image goes from the top down)
        pixels = np.stack(lanes).astype(np.uint8)
        image = QImage(pixels.tobytes(), n, len(lanes), 3 * n, QImage.Format.Format_RGB888).copy()
        return LaidLanes(QRectF(left + scale * start, foot + tall, wide, -tall), image)

    def paint(self, p: QPainter, laid: LaidLanes) -> None:
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)       # (lanes with sharp edges)
        p.drawImage(laid.place, laid.image)

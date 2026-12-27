"""An image track of a song (the spectrogram, the notes, harmony …) as a shape for any size, for several songs a row each (`song_rows`); of
one song, Timelines draws it as an image of its own. All the songs share one `Scale` of colours, so that the same colour is the same
value in every row."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter

from .song_shape import SongShape

COLORMAPS = {"spectrogram": "magma", "measure:spectrum": "magma", "pitch_energy": "magma", "notes": "inferno"}      # (others: viridis)
DEEP = {"spectrogram": 70.0, "pitch_energy": 60.0}      # dB from the bright end to the dark one
ENOUGH = 4000           # moments of a song, to find its ends


@dataclass(frozen=True)
class Scale:
    """The colours of an image track: which map, and the values at its dark and its bright end."""
    colours: str
    low: float
    high: float

    @cached_property
    def table(self) -> np.ndarray:
        return pg.colormap.get(self.colours).getLookupTable(nPts=256, alpha=True).astype(np.uint8)

    def rgba(self, values: np.ndarray) -> np.ndarray:
        """(…, 4) the colours of these values; where there is none, nothing."""
        there = np.isfinite(values)
        step = (np.where(there, values, self.low) - self.low) / max(self.high - self.low, 1e-9)
        out = self.table[np.clip(step * 255, 0, 255).astype(np.uint8)]
        out[~there] = 0
        return out


def scale_of(key: str, songs: Iterable[np.ndarray]) -> Scale:
    """The colours of a track of these songs, wide enough for each of them."""
    ends = [np.percentile(v[np.isfinite(v)], [2, 99.5]) for v in (s[::max(1, len(s) // ENOUGH)] for s in songs) if np.isfinite(v).any()]
    low, high = (min(e[0] for e in ends), max(e[1] for e in ends)) if ends else (0.0, 1.0)
    low = high - DEEP[key] if key in DEEP else 0.0 if key == "notes" else low
    return Scale(COLORMAPS.get(key, "viridis"), float(low), float(high))


def over_columns(values: np.ndarray, first: np.ndarray, end: int) -> np.ndarray:
    """(columns, rows) the mean of the values in each column: from that at `first` on, up to the first of the next column (the last one:
    up to `end`); or that at `first` alone, if the next column begins with the same."""
    many = np.maximum(np.diff(np.append(first, end)), 1)
    return np.add.reduceat(values[:end], first, axis=0) / many[:, None]


def over_rows(values: np.ndarray, tall: int) -> np.ndarray:
    """(columns, tall) fewer rows than there were, each the mean of those that it covers, also where it covers a part of one."""
    n = values.shape[1]
    old, new = np.arange(n + 1) / n, np.arange(tall + 1) / tall
    covers = np.minimum(old[1:, None], new[1:]) - np.maximum(old[:-1, None], new[:-1])
    return values @ (np.clip(covers, 0, None) * tall).astype(values.dtype)


class LaidImage(NamedTuple):
    place: QRectF           # in pixels
    image: QImage           # a pixel wide for each pixel, and at most as high


class ImageShape(SongShape):
    """`values` (beats or frames, rows), the first row at the foot, with the names of the `rows`; `unit`: what follows a value."""

    def __init__(self, times: np.ndarray, duration: float, values: np.ndarray, rows: Sequence[str], scale: Scale, unit: str = ""):
        super().__init__(times, duration)
        self.values, self.rows, self.scale, self.unit = np.asarray(values, np.float32), list(rows), scale, unit

    def _keep(self, beats, moved):
        self.values = self.values[beats]

    def describe(self, x: float, y: float, _pixel: float) -> str:
        """"A4, 0.62": the row at a height, and its value at a moment."""
        if not (self.edges[0] <= x < self.edges[-1] and 0 <= y < 1):
            return ""
        i = int(y * len(self.rows))
        value = float(self.values[self.beat_at(x), i])
        said = "–" if not np.isfinite(value) else f"{value:.0f} {self.unit}" if self.unit else f"{value:.3g}"
        return f"{self.rows[i]}, " + said.replace("-", "−")

    def lay_out(self, scale: float, left: float, tall: float, foot: float, start: float, end: float) -> LaidImage:
        wide = scale * (end - start)
        n = max(1, int(np.ceil(wide)))
        first = np.searchsorted(self.edges, start + np.arange(n) / n * (end - start), side="right") - 1
        first = np.clip(first, 0, len(self.values) - 1)
        pixels = over_columns(self.values, first, max(int(np.searchsorted(self.edges[:-1], end)), first[-1] + 1))
        if pixels.shape[1] > abs(tall):
            pixels = over_rows(pixels, max(1, int(abs(tall))))
        rgba = np.ascontiguousarray(self.scale.rgba(pixels.T[::-1]))            # (an image goes from the top down)
        image = QImage(rgba.tobytes(), n, len(rgba), 4 * n, QImage.Format.Format_RGBA8888).copy()
        return LaidImage(QRectF(left + scale * start, foot + tall, wide, -tall), image)

    def paint(self, p: QPainter, laid: LaidImage) -> None:
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)       # (beats and rows with sharp edges)
        p.drawImage(laid.place, laid.image)

"""The chords of a song drawn as a band (the Timelines' *Chords* track, `analysis.harmony`).

- **Colour**: the chord's place on the circle of fifths, in the hues of the portraits: C major and its relative A minor
  red, G major and E minor next to it, and so on round the colour wheel, so that chords that share notes look alike. A
  minor chord is the darker of the two.
- **Height**: how sure the chord is, from nothing to the whole track. Below `NAMED` it is as often wrong as right, and
  goes without its name.
- **Name**: where there is room for it, which grows as the track is zoomed.
- **The note under it**, if it is wanted and known, where it is not the chord's root: "C/E". Where only that note changes along
  a chord, it stands alone at its place, as musicians write it: "/E", and "/C" as the root comes back.
- **Mark**: a line along the foot of a seventh or a diminished chord (`harmony.NAMED`) whose name does not say so for
  want of room.

Colours are set in OKLCH (Ottosson 2020), where equal steps look equal: all major chords have one lightness and all minor ones
another, whatever their hue.
"""

from __future__ import annotations

import colorsys

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter
from PySide6.QtWidgets import QApplication

from ..analysis.harmony import IN_WORDS, NONE, chord_name
from ..features.pitch import NOTE_NAMES

LIGHTNESS = (0.80, 0.55)        # of a major and of a minor chord (OKLCH, 0–1)
CHROMA = 0.13
NAMED = 0.5                     # surer than this, a chord is named
INK = ("#101014", "#ffffff")    # its name, on a major and on a minor chord
ROW = 0.9                       # several songs: the share of its row a wholly sure chord fills, so that rows stay apart
MARGIN = 3                      # pixels round a name
MARK = 2.0                      # the height of the mark (pixels), as far from the foot of the band

_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                 [0.0883024619, 0.2817188376, 0.6299787005]])
_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                 [0.0259040371, 0.7827717662, -0.8086757660]])


def _hue(rgb) -> float:
    """The OKLCH hue (radians) of an sRGB colour."""
    c = np.asarray(rgb, np.float64)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    _l, a, b = _LAB @ np.cbrt(_LMS @ linear)
    return float(np.arctan2(b, a))


def _rgb(lightness: float, chroma: float, hue: float) -> np.ndarray:
    """sRGB (0–1) of an OKLCH colour, with as much of the chroma as the screen can show."""
    for c in np.linspace(chroma, 0.0, 40):
        linear = np.linalg.solve(_LMS, np.linalg.solve(_LAB, [lightness, c * np.cos(hue), c * np.sin(hue)]) ** 3)
        if linear.min() >= -1e-3 and linear.max() <= 1 + 1e-3:
            break
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def _palette() -> np.ndarray:
    """(25, 3) sRGB of each chord (`analysis.harmony`: major on C, C♯ …, minor, none)."""
    out = np.zeros((NONE + 1, 3))
    for chord in range(NONE):
        minor = chord >= 12
        place = 7 * (chord + 3 * minor) % 12            # (a minor chord's relative major is 3 semitones higher)
        out[chord] = _rgb(LIGHTNESS[minor], CHROMA, _hue(colorsys.hls_to_rgb(place / 12, 0.53, 0.95)))
    return out


PALETTE = _palette()


def known(values: np.ndarray) -> np.ndarray:
    """Where a chord is known to sound, in the values (…, 6) of a "chords" series (`timeline.chord_values`)."""
    chord = np.nan_to_num(values[..., 0], nan=NONE)
    return chord != NONE


def rows_rgba(values: np.ndarray, steps: int) -> np.ndarray:
    """(rows · steps, columns, 4): the bands of several songs, from their values (rows, columns, 6), each `steps` pixels
    high, from the top down."""
    chord = np.nan_to_num(values[..., 0], nan=NONE).astype(int)
    height = np.where(known(values), ROW * np.nan_to_num(values[..., 1]), 0.0)
    out = np.zeros((len(values), steps, values.shape[1], 4), np.float32)
    out[..., :3] = PALETTE[chord][:, None]
    out[..., 3] = ((steps - np.arange(steps) - 0.5) / steps)[None, :, None] < height[:, None]
    marked = known(values) & (values[..., 1] >= NAMED) & (values[..., 2] >= 0)
    ink = np.array([QColor(c).getRgbF()[:3] for c in INK])[(chord >= 12).astype(int)]
    out[:, steps - 2, :, :3] = np.where(marked[..., None], ink, out[:, steps - 2, :, :3])
    return out.reshape(-1, values.shape[1], 4)


def describe(times: np.ndarray, values: np.ndarray, t: float, lowest: bool = True) -> str:
    """"A minor, 84 % sure" at a moment, "C7: C major with a minor seventh, 62 % sure (C major, 90 %)", "C/E: C major over E, 81 % sure
    (C major, 90 %)", "no chord, 95 % sure"; "" where the chords are not known. `lowest`: with the notes under them."""
    i = int(np.searchsorted(times, t, side="right")) - 1
    if i < 0 or not np.isfinite(values[i]).all():
        return ""
    chord, sure, kind, kind_sure = int(values[i, 0]), 100 * values[i, 1], int(values[i, 2]), values[i, 3]
    under, under_sure = (int(values[i, 4]), values[i, 5]) if lowest else (-1, 0.0)
    if kind < 0 and under < 0:
        return f"{chord_name(chord)}, {sure:.0f} % sure"
    words = chord_name(chord) if kind < 0 else f"{NOTE_NAMES[chord % 12]} {IN_WORDS[kind]}"
    if under >= 0:
        words += f" over {NOTE_NAMES[under]}"
    all_sure = sure * (kind_sure if kind >= 0 else 1) * (under_sure if under >= 0 else 1)
    return f"{chord_name(chord, True, kind, under)}: {words}, {all_sure:.0f} % sure ({chord_name(chord)}, {sure:.0f} %)"


class ChordBand(pg.GraphicsObject):
    """The band of one song (or of a walk), 1 high, over the time axis. `lowest`: with the notes under the chords."""

    def __init__(self, times: np.ndarray, values: np.ndarray, duration: float, lowest: bool = True):
        super().__init__()
        self.edges = np.append(np.asarray(times, np.float64), float(duration))
        self.on = known(values)
        self.chord = np.nan_to_num(values[:, 0], nan=NONE).astype(int)
        self.sure = np.nan_to_num(values[:, 1]).astype(np.float64)
        self.kind = np.nan_to_num(values[:, 2], nan=-1).astype(int)
        self.lowest = np.nan_to_num(values[:, 4], nan=-1).astype(int) if lowest else np.full(len(values), -1)
        cuts = np.flatnonzero((np.diff(self.chord) != 0) | (np.diff(self.kind) != 0)) + 1
        self.runs = list(zip(np.r_[0, cuts].tolist(), np.r_[cuts, len(self.chord)].tolist())) if len(self.chord) else []
        self.font = QFont(QApplication.font())
        self.font.setPointSizeF(9.0)
        self.names: list[tuple[str, float]] = []        # the names drawn last and where they begin (pixels)
        self.marks: list[tuple[float, float]] = []      # the marks drawn last, from and to

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt API
        return QRectF(0.0, 0.0, max(float(self.edges[-1]), 1e-6), 1.0)

    def paint(self, p: QPainter, *_args) -> None:
        p.save()
        try:
            self._paint(p)
        finally:                # (an error that left the painter as it is here would bring the program down)
            p.restore()

    def _paint(self, p: QPainter) -> None:
        # Drawn in pixels: beats then meet without a seam, and the names keep their size.
        to_px = p.worldTransform()
        view = self.viewRect() or self.boundingRect()
        a = max(int(np.searchsorted(self.edges, view.left(), side="right")) - 1, 0)
        b = min(int(np.searchsorted(self.edges, view.right())), len(self.chord))
        x = np.round(to_px.m11() * self.edges + to_px.dx()).astype(int)
        base, tall = to_px.dy(), to_px.m22()            # (m22 < 0: up is less)
        p.resetTransform()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        for i in range(a, b):
            if self.on[i]:
                p.fillRect(QRectF(x[i], base, max(x[i + 1] - x[i], 1), tall * self.sure[i]).normalized(),
                           QColor.fromRgbF(*PALETTE[self.chord[i]]))
        self.names, self.marks = [], []
        p.setFont(self.font)
        fm = QFontMetricsF(self.font)
        left, right = to_px.m11() * view.left() + to_px.dx(), to_px.m11() * view.right() + to_px.dx()
        for i, j in self.runs:
            if j <= a or i >= b or not self.on[i]:
                continue
            sure = float(np.average(self.sure[i:j], weights=np.maximum(np.diff(self.edges[i:j + 1]), 1e-9)))
            if sure < NAMED:
                continue
            chord, kind, ink = int(self.chord[i]), int(self.kind[i]), QColor(INK[int(self.chord[i] >= 12)])
            at, end = max(float(x[i]), left), min(float(x[j]), right)
            under = self._under(i, j, x, left)
            names = [chord_name(chord, True, kind, under[0][1]), chord_name(chord, True, kind), chord_name(chord, True)]
            high = fm.height() <= abs(tall) * NAMED
            fits = [name for name in names if high and fm.horizontalAdvance(name) + 2 * MARGIN <= end - at]
            if kind >= 0 and (not fits or fits[0] not in names[:2]):
                p.fillRect(QRectF(x[i], base - 2 * MARK, max(x[j] - x[i], 1), MARK), ink)
                self.marks.append((at, end))
            if not fits:
                continue
            p.setPen(ink)
            free = at                               # from where on there is room
            for name, start in [(fits[0], at)] + [("/" + NOTE_NAMES[chord % 12 if note < 0 else note], float(x[b])) for b, note in under[1:]]:
                wide = fm.horizontalAdvance(name) + 2 * MARGIN
                if free <= start and start + wide <= end:
                    p.drawText(QRectF(start + MARGIN, base - fm.height() - 1, wide, fm.height()),
                               Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
                    self.names.append((name, start))
                    free = start + wide

    def _under(self, i: int, j: int, x: np.ndarray, left: float) -> list[tuple[int, int]]:
        """[(beat, note)]: where the note under the chord of the beats i to j changes, from the first that is in sight on."""
        seen = max(i, min(int(np.searchsorted(x[i + 1:j + 1], left, side="right")) + i, j - 1))
        return [(b, int(self.lowest[b])) for b in range(seen, j) if b == seen or self.lowest[b] != self.lowest[b - 1]]

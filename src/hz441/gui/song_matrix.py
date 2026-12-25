"""The Song panel's square (`SongMatrix`): a song against itself, time across and down, in one of several pictures.

Each picture is a class of its own (a `Picture`), which knows how to draw itself, how it is read (its title and tooltip) and what
is under the mouse (`says`); it can be made and tested alone on a plot. It is given what it draws and works nothing out:

- `SimilarityPicture`: how alike every two moments sound;
- `RecurrencePicture`: where the song comes back, with the returns that the chord options find;
- `ReturnsPicture`: where each part or instrument plays the same again (`analysis.comes_back`), in its own colour. Where several
  do, the colour is their mixture, and the brighter the more of those who play there repeat themselves. Darker ground: none of
  them plays.

A click plays from that moment (`pointed`, in seconds).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QToolTip

from ..analysis.comes_back import BEATS, Returns
from ..analysis.parts import label
from ..analysis.similarity import time_grid
from .colorbar import attach, image_bar, set_levels
from .form_strip import form_rgba
from .part_colours import COLOURS, GROUND
from .plot_style import frame, limit, show_all

GRID_BINS = 1200      # time resolution of the images
FEWEST_BINS = 100     # … that of what comes back follows the pixels there are, down to this
SETTLE_MS = 80        # after another size or zoom, before it is drawn anew
BACKGROUND = GROUND.name()
PLAYHEAD = pg.mkPen("#ffffff", width=1.5)
RETURN = pg.mkPen("#ffffff", width=1.5, style=Qt.PenStyle.DashLine)    # the longest return, outlined
OUTLINE = pg.mkPen((140, 220, 255, 200), width=1.2)    # the other returns the chord options find
HELD_RGBA = np.array([110, 110, 120, 140], np.uint8)   # a recurrence dropped as a held sound
NEAR_BEATS = 2                                         # hovering this near a return's line names it
WHITE = np.array([1.0, 1.0, 1.0, 1.0], np.float32)
FAINT, CURVE = 0.36, 1.3                # passages this share of the limit alike begin to show; the limit has the full colour
TOGETHER = 0.7                          # below 1: brighter where only some of the parts repeat
QUIET = 0.55                            # the ground where none of the parts shown plays, beside the other
NEAR_PIXELS, FARTHEST = 2, 8            # a part's return is named so near the mouse, but no farther than so many beats …
AWAY = 0.02                             # … and rather than one a beat nearer if it is so much more alike
TITLE = {"color": "#aaaab4", "size": "9pt"}


class Beats(NamedTuple):
    """When the beats of a song begin and end, and how long it is, in seconds."""

    times: np.ndarray
    ends: np.ndarray
    duration: float

    def at(self, seconds: float) -> int:
        return int(np.clip(np.searchsorted(self.times, seconds, side="right") - 1, 0, len(self.times) - 1))


def clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def set_title(plot: pg.PlotItem, title: str, tip: str) -> None:
    """A short title over the plot; the tooltip explains how to read it."""
    plot.setTitle(title, **TITLE)
    plot.setToolTip(tip)
    # pyqtgraph sizes the title row to the whole text, which would push a narrow plot (and its colour
    # bar) out of its pane; let the title shrink instead (a narrow pane then clips it).
    text = plot.titleLabel
    if getattr(text, "_shrinks", False):
        return
    update_min = text.updateMin            # recomputed on every resize and text change

    def height_only():
        update_min()
        text.setMinimumWidth(0)
        for hint in (Qt.SizeHint.MinimumSize, Qt.SizeHint.PreferredSize):
            text._sizeHint[hint] = (0, text._sizeHint[hint][1])
        text.updateGeometry()

    text.updateMin, text._shrinks = height_only, True
    height_only()


class Picture:
    """One way to draw the song against itself."""

    title = tip = ""

    def __init__(self, plot: pg.PlotItem) -> None:
        self.plot = plot
        self.items: list = []

    def _add(self, item):
        self.plot.addItem(item)
        self.items.append(item)
        return item

    def show(self, on: bool) -> None:
        for item in self.items:
            item.setVisible(on)

    def clear(self) -> None:
        """Nothing to draw."""

    def says(self, x: float, y: float) -> str:
        """What is at this place (seconds across and down); nothing if there is nothing to tell."""
        return ""


class SimilarityPicture(Picture):
    title = "Self-similarity: bright = alike"
    tip = ("Each point compares two moments of the song (time across and down): bright where they "
           "sound alike.\nRepeated sections show as bright squares and diagonal stripes; the "
           "diagonal is each moment with itself.\nClick to play from that moment.")

    def __init__(self, plot: pg.PlotItem) -> None:
        super().__init__(plot)
        self.image = self._add(pg.ImageItem())
        self.bar = image_bar("inferno", "similarity (cosine)")
        attach(self.bar, self.image, plot)
        self.items.append(self.bar)

    def draw(self, image: np.ndarray, levels: tuple[float, float], duration: float) -> None:
        self.image.setImage(image, levels=levels)
        set_levels(self.bar, *levels)
        self.image.setRect(0, 0, duration, duration)

    def clear(self) -> None:
        self.image.clear()


def recurrence_image(beats: Beats, matrix: np.ndarray, rows: np.ndarray, held: np.ndarray | None, labels: np.ndarray) -> np.ndarray:
    """(bins, bins, 4) uint8 a recurrence plot on a grid of time (first axis across). `matrix`: which pairs of the audible beats
    `rows` recur; each is in the colour of the part of the song that its column's beat belongs to (`labels`: A = 0; −1, none,
    white), or grey where it was dropped as a `held` sound. Transparent elsewhere."""
    idx, _ = time_grid(beats.times, beats.duration, GRID_BINS)
    audible = np.full(len(beats.times), -1)
    audible[rows] = np.arange(len(rows))
    at = audible[idx]
    ok = at >= 0
    cells = np.ix_(np.maximum(at, 0), np.maximum(at, 0))
    hit = matrix[cells] & ok[:, None] & ok[None, :]
    of = labels[idx] if len(labels) == len(beats.times) else np.full(len(idx), -1)
    colors = form_rgba(of)
    colors[of < 0] = WHITE
    col8 = (colors * 255).astype(np.uint8)
    img = np.where(hit[:, :, None], col8[:, None, :], np.uint8(0))
    if held is not None:
        img[held[cells] & hit] = HELD_RGBA
    return img


class RecurrencePicture(Picture):
    title = "Recurrence: where the song comes back"
    tip = ("A point where two beats of the song (time across and down) are nearer than its own threshold "
           "in the current space (5 % of the pairs of beats; those under 4 beats apart left out), in the "
           "colour of the part the beat across belongs to (white: no part); grey: dropped as a held "
           "sound.\nDiagonal lines are passages that come back as passages (loops, riffs, choruses); "
           "blocks and vertical lines, a sound that stays (held chords, drones).\nRead with the chord "
           "options (Chords): the blue lines outline the returns found (the portrait's chords), the "
           "dashed line the longest. Hover a line to name it; click to play from that moment.")

    def __init__(self, plot: pg.PlotItem) -> None:
        super().__init__(plot)
        self.image = self._add(pg.ImageItem())
        self.outlines = self._add(pg.PlotDataItem(pen=OUTLINE, connect="finite"))
        self.longest = self._add(pg.PlotDataItem(pen=RETURN, connect="finite"))
        self.beats: Beats | None = None
        self.bands: list = []

    def draw(self, beats: Beats, image: np.ndarray, bands: Sequence, longest: tuple[int, int, int, int] | None) -> None:
        """`bands`: the returns to outline, in beats (`chords.Band`), the longest first; `longest`: the beats (from, to, from, to)
        of the one drawn dashed when there are none."""
        self.beats, self.bands = beats, list(bands)
        self.image.setImage(image, levels=(0, 255))
        self.image.setRect(0, 0, beats.duration, beats.duration)
        spans = [(b.a0, b.a1, b.b0, b.b1) for b in self.bands]
        self.outlines.setData(*self._segments(spans[1:]))
        self.longest.setData(*self._segments(spans[:1] or ([longest] if longest else [])))

    def _segments(self, spans: Sequence[tuple[int, int, int, int]]) -> tuple[list, list]:
        t, end = self.beats.times, self.beats.ends
        xs, ys = [], []
        for a0, a1, b0, b1 in spans:
            x0, x1, y0, y1 = float(t[a0]), float(end[a1 - 1]), float(t[b0]), float(end[b1 - 1])
            xs += [x0, x1, np.nan, y0, y1, np.nan]
            ys += [y0, y1, np.nan, x0, x1, np.nan]
        return xs, ys

    def clear(self) -> None:
        self.beats, self.bands = None, []
        self.image.clear()
        self.outlines.setData([], [])
        self.longest.setData([], [])

    def band_at(self, x: float, y: float):
        """The outlined return under (x, y) seconds (a band, the longest first), or None."""
        if self.beats is None or not self.bands:
            return None
        i, j = self.beats.at(x), self.beats.at(y)
        for b in self.bands:
            for p, q in ((i, j), (j, i)):
                if b.a0 <= p < b.a1 and b.b0 - NEAR_BEATS <= q < b.b1 + NEAR_BEATS \
                        and abs((q - b.b0) - (p - b.a0)) <= NEAR_BEATS:
                    return b
        return None

    def says(self, x: float, y: float) -> str:
        b = self.band_at(x, y)
        if b is None:
            return ""
        t = self.beats.times
        return f"{b.beats} beats at {clock(float(t[b.a0]))} come back at {clock(float(t[b.b0]))}"


def strength(alike: np.ndarray, most: float) -> np.ndarray:
    """0–1: how much of its colour a pair of passages gets, all of it from the limit (`most`) up; 0 for NaN."""
    share = (np.nan_to_num(alike, nan=0.0) / most - FAINT) / (1 - FAINT)
    return np.clip(share, 0.0, 1.0) ** CURVE


def returns_image(found: Sequence[tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
    """(k, k, 3) uint8 from the (likeness (k, k), colour (3,) in 0–1, limit) of each part shown: the mixture of the colours of those
    that repeat themselves at each point, and the brighter the more of those that play there do."""
    ground = np.array(GROUND.getRgbF()[:3], np.float32)
    shape = found[0][0].shape
    mixed, total, playing = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for alike, colour, most in found:
        v = strength(alike, most).astype(np.float32)
        mixed += v[..., None] * np.asarray(colour, np.float32)
        total += v
        playing += np.isfinite(alike)
    hue = mixed / np.maximum(total, 1e-6)[..., None]
    amount = total / np.maximum(playing, 1)
    if len(found) > 1:
        amount = amount ** TOGETHER
    image = ground + (hue - ground) * amount[..., None]
    image[playing == 0] = ground * QUIET
    return (255 * np.clip(image, 0, 1)).round().astype(np.uint8)


class ReturnsPicture(Picture):
    title = "What comes back: where each part plays the same again"
    tip = (f"Each point compares what a part or instrument plays in the {BEATS} beats from two moments of the song (time across and "
           "down), whatever the octave; of the drums, their hits. It shows in the part's own colour where the two are alike.\n"
           "Diagonal lines are tunes, riffs or patterns that are played again; blocks, something repeated all the time. Black: it "
           "does not play there.\nOf several parts, the colour says who repeats, and it is the brighter the more of them do.\n"
           "Hover to name them; click to play from that moment.")

    def __init__(self, plot: pg.PlotItem) -> None:
        super().__init__(plot)
        self.image = self._add(pg.ImageItem())
        self.beats: Beats | None = None
        self.shown: dict[str, Returns] = {}
        self.bins = 0
        self._later = QTimer(plot, singleShot=True, interval=SETTLE_MS)
        self._later.timeout.connect(self._redraw)
        plot.vb.sigRangeChanged.connect(lambda *_a: self._later.start())
        plot.vb.sigResized.connect(lambda *_a: self._later.start())

    def draw(self, beats: Beats, shown: dict[str, Returns]) -> None:
        """The parts to show, each with what comes back of it."""
        if not shown:
            self.clear()
            return
        self.beats, self.shown = beats, shown
        self._paint(self._pixels())

    def _pixels(self) -> int:
        """How many pixels the whole song takes from side to side: each shows the most alike of the passages in it, so that a
        thin diagonal is not lost, as it is when a larger image is made smaller."""
        return int(np.clip(self.beats.duration / max(self._pixel(), 1e-9), FEWEST_BINS, GRID_BINS))

    def _pixel(self) -> float:
        """The seconds of a pixel."""
        return max(abs(v) for v in self.plot.vb.viewPixelSize())

    def _redraw(self) -> None:
        if self.beats is not None and self.image.isVisible() and self._pixels() != self.bins:
            self._paint(self._pixels())

    def _paint(self, bins: int) -> None:
        beats, shown, self.bins = self.beats, self.shown, bins
        idx, _ = time_grid(beats.times, beats.duration, bins)
        cuts, at = np.unique(idx, return_inverse=True)
        image = returns_image([(r.pooled(cuts), COLOURS[name].getRgbF()[:3], r.limit) for name, r in shown.items()])
        self.image.setImage(image[at][:, at], levels=(0, 255))
        self.image.setRect(0, 0, beats.duration, beats.duration)

    def clear(self) -> None:
        self.beats, self.shown = None, {}
        self.image.clear()

    def repeats_at(self, x: float, y: float, reach: int = 1) -> tuple[list[str], int, int] | None:
        """(the parts, the beat, the other beat) of the passages that are the same within `reach` beats of (x, y) seconds, the
        beats of the most alike and nearest; None if there are none, or if they are one and the same."""
        if self.beats is None:
            return None
        i, j = self.beats.at(x), self.beats.at(y)
        near = np.arange(-reach, reach + 1)
        a, b = i + near[:, None], j + near[None, :]
        apart = np.abs(a - b) >= BEATS
        away = AWAY * (np.abs(near)[:, None] + np.abs(near))
        names, best, where = [], -np.inf, (0, 0)
        for name, r in self.shown.items():
            alike = np.where(apart, np.nan_to_num(r.alike(a, b), nan=-1.0), -1.0) / r.limit
            if alike.max() > 1:
                names.append(name)
                score = np.where(alike > 1, alike - away, -np.inf)
                if score.max() > best:
                    best, (k, m) = score.max(), np.unravel_index(score.argmax(), score.shape)
                    where = int(a[k, 0]), int(b[0, m])
        return (names, *sorted(where)) if names else None

    def says(self, x: float, y: float) -> str:
        if self.beats is None:
            return ""
        beat = self.beats.duration / len(self.beats.times)
        found = self.repeats_at(x, y, int(np.clip(round(NEAR_PIXELS * self._pixel() / beat), 1, FARTHEST)))
        if found is None:
            return ""
        names, first, second = found
        t = self.beats.times
        return (f"{', '.join([label(names[0]), *(label(n).lower() for n in names[1:])])}: {BEATS} beats at "
                f"{clock(float(t[first]))} come back at {clock(float(t[second]))}")


PICTURES = {"similarity": SimilarityPicture, "recurrence": RecurrencePicture, "returns": ReturnsPicture}


class SongMatrix(pg.PlotWidget):
    pointed = Signal(float)         # a click, in seconds

    def __init__(self, parent=None) -> None:
        super().__init__(parent, background=BACKGROUND)
        plot = self.getPlotItem()
        self.setAspectLocked(True)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.invertY(True)
        self.setLabel("bottom", "time (s)")
        frame(self)
        plot.layout.setContentsMargins(2, 2, 2, 2)   # its colour bar has room
        self.pictures: dict[str, Picture] = {key: kind(plot) for key, kind in PICTURES.items()}
        self.similarity, self.recurrence, self.returns = self.pictures.values()
        self.playheads = [pg.InfiniteLine(angle=angle, pen=PLAYHEAD) for angle in (90, 0)]
        for line in self.playheads:
            self.addItem(line)
        self.duration = 0.0
        self.chosen = "similarity"
        self.choose(self.chosen)
        self.scene().sigMouseClicked.connect(self._click)
        self.scene().sigMouseMoved.connect(self._hover)

    def choose(self, key: str) -> None:
        """Show this picture, and hide the others."""
        self.chosen = key
        for k, picture in self.pictures.items():
            picture.show(k == key)
        set_title(self.getPlotItem(), self.pictures[key].title, self.pictures[key].tip)

    def set_duration(self, seconds: float) -> None:
        """Another song: all of it in view."""
        self.duration = seconds
        limit(self, (0, seconds), (0, seconds))
        show_all(self)

    def clear_pictures(self) -> None:
        for picture in self.pictures.values():
            picture.clear()

    def move_playhead(self, seconds: float, here: bool) -> None:
        for line in self.playheads:
            line.setVisible(here)
            line.setValue(seconds)

    def _click(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.plotItem.sceneBoundingRect().contains(event.scenePos()):
            self.pointed.emit(self.plotItem.vb.mapSceneToView(event.scenePos()).x())

    def _hover(self, scene_pos) -> None:
        if not self.sceneBoundingRect().contains(scene_pos):
            return
        at = self.plotItem.vb.mapSceneToView(scene_pos)
        inside = 0 <= at.x() < self.duration and 0 <= at.y() < self.duration
        text = self.pictures[self.chosen].says(at.x(), at.y()) if inside else ""
        if text:
            QToolTip.showText(self.mapToGlobal(self.mapFromScene(scene_pos)), text, self)
        elif QToolTip.isVisible() and self.chosen != "similarity":
            QToolTip.hideText()

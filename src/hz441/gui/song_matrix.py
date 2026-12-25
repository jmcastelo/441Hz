"""The Song panel's square (`SongMatrix`): a song against itself, time across and down, in one of several pictures.

Each picture is a class of its own (a `Picture`), which knows how to draw itself, how it is read (its title and tooltip) and what
is under the mouse (`says`); it can be made and tested alone on a plot. It is given what it draws and works nothing out:

- `SimilarityPicture`: how alike every two moments sound;
- `RecurrencePicture`: where the song comes back, with the returns that the chord options find;
- `ReturnsPicture`: where each part or instrument, or the tune, plays the same again.

The last two draw a square of `song_squares`, as fine as the pixels there are (`FollowingPicture`).

A click plays from that moment (`pointed`, in seconds).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QToolTip

from ..analysis.comes_back import BEATS
from .colorbar import attach, image_bar, set_levels
from .part_colours import GROUND
from .plot_style import frame, limit, show_all
from .song_squares import Beats, ReturnsSquare, Square, clock

GRID_BINS = 1200      # time resolution of the images
FEWEST_BINS = 100     # … those that follow the pixels there are go down to this
SETTLE_MS = 80        # after another size or zoom, before it is drawn anew
BACKGROUND = GROUND.name()
PLAYHEAD = pg.mkPen("#ffffff", width=1.5)
RETURN = pg.mkPen("#ffffff", width=1.5, style=Qt.PenStyle.DashLine)    # the longest return, outlined
OUTLINE = pg.mkPen((140, 220, 255, 200), width=1.2)    # the other returns the chord options find
NEAR_BEATS = 2                                         # hovering this near a return's line names it
NEAR_PIXELS, FARTHEST = 2, 8            # a part's return is named so near the mouse, but no farther than so many beats
TITLE = {"color": "#aaaab4", "size": "9pt"}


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


class FollowingPicture(Picture):
    """A `Square` drawn as fine as the pixels there are, and anew after another size or zoom: each point then stands for all the
    beats in it, so that a thin diagonal is not lost, as it is when a larger image is made smaller."""

    def __init__(self, plot: pg.PlotItem) -> None:
        super().__init__(plot)
        self.image = self._add(pg.ImageItem())
        self.square: Square | None = None
        self.bins = 0
        self._later = QTimer(plot, singleShot=True, interval=SETTLE_MS)
        self._later.timeout.connect(self._redraw)
        plot.vb.sigRangeChanged.connect(lambda *_a: self._later.start())
        plot.vb.sigResized.connect(lambda *_a: self._later.start())

    def put(self, square: Square) -> None:
        self.square = square
        self._paint(self._pixels())

    def _pixel(self) -> float:
        """The seconds of a pixel."""
        return max(abs(v) for v in self.plot.vb.viewPixelSize())

    def _pixels(self) -> int:
        """How many pixels the whole song takes from side to side."""
        return int(np.clip(self.square.beats.duration / max(self._pixel(), 1e-9), FEWEST_BINS, GRID_BINS))

    def _redraw(self) -> None:
        if self.square is not None and self.image.isVisible() and self._pixels() != self.bins:
            self._paint(self._pixels())

    def _paint(self, bins: int) -> None:
        self.bins = bins
        self.image.setImage(self.square.image(bins), levels=(0, 255))
        self.image.setRect(0, 0, self.square.beats.duration, self.square.beats.duration)

    def clear(self) -> None:
        self.square = None
        self.image.clear()


class RecurrencePicture(FollowingPicture):
    title = "Recurrence: where the song comes back"
    tip = ("A point where two beats of the song (time across and down) are nearer than its own threshold "
           "in the current space (5 % of the pairs of beats; those under 4 beats apart left out), in the "
           "colour of the part the beat across belongs to (white: no part); grey: dropped as a held "
           "sound. Where a point has room for several pairs, it is the brighter the more of them are.\nDiagonal lines are passages that come back as passages (loops, riffs, choruses); "
           "blocks and vertical lines, a sound that stays (held chords, drones).\nRead with the chord "
           "options (Chords): the blue lines outline the returns found (the portrait's chords), the "
           "dashed line the longest. Hover a line to name it; click to play from that moment.")

    def __init__(self, plot: pg.PlotItem) -> None:
        super().__init__(plot)
        self.outlines = self._add(pg.PlotDataItem(pen=OUTLINE, connect="finite"))
        self.longest = self._add(pg.PlotDataItem(pen=RETURN, connect="finite"))
        self.bands: list = []

    def draw(self, square: Square, bands: Sequence, longest: tuple[int, int, int, int] | None) -> None:
        """`bands`: the returns to outline, in beats (`chords.Band`), the longest first; `longest`: the beats (from, to, from, to)
        of the one drawn dashed when there are none."""
        self.put(square)
        self.bands = list(bands)
        spans = [(b.a0, b.a1, b.b0, b.b1) for b in self.bands]
        self.outlines.setData(*self._segments(spans[1:]))
        self.longest.setData(*self._segments(spans[:1] or ([longest] if longest else [])))

    def _segments(self, spans: Sequence[tuple[int, int, int, int]]) -> tuple[list, list]:
        t, end = self.square.beats.times, self.square.beats.ends
        xs, ys = [], []
        for a0, a1, b0, b1 in spans:
            x0, x1, y0, y1 = float(t[a0]), float(end[a1 - 1]), float(t[b0]), float(end[b1 - 1])
            xs += [x0, x1, np.nan, y0, y1, np.nan]
            ys += [y0, y1, np.nan, x0, x1, np.nan]
        return xs, ys

    def clear(self) -> None:
        super().clear()
        self.bands = []
        self.outlines.setData([], [])
        self.longest.setData([], [])

    def band_at(self, x: float, y: float):
        """The outlined return under (x, y) seconds (a band, the longest first), or None."""
        if self.square is None or not self.bands:
            return None
        beats: Beats = self.square.beats
        i, j = beats.at(x), beats.at(y)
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
        t = self.square.beats.times
        return f"{b.beats} beats at {clock(float(t[b.a0]))} come back at {clock(float(t[b.b0]))}"


class ReturnsPicture(FollowingPicture):
    title = "What comes back: where each part plays the same again"
    tip = (f"Each point compares what a part or instrument plays in the {BEATS} beats from two moments of the song (time across and "
           "down), whatever the octave; of the drums, their hits. It shows in the part's own colour where the two are alike.\n"
           "The tune is what whoever leads plays, in the colour of the one who leads at the moment across.\n"
           "Diagonal lines are tunes, riffs or patterns that are played again; blocks, something repeated all the time. Black: it "
           "does not play there.\nOf several parts, the colour says who repeats, and it is the brighter the more of them do.\n"
           "Hover to name them; click to play from that moment.")

    def draw(self, square: ReturnsSquare) -> None:
        """The parts to show, each with what comes back of it."""
        if square.shown:
            self.put(square)
        else:
            self.clear()

    def says(self, x: float, y: float) -> str:
        if self.square is None:
            return ""
        beats = self.square.beats
        reach = round(NEAR_PIXELS * self._pixel() * len(beats.times) / beats.duration)
        return self.square.says(beats.at(x), beats.at(y), int(np.clip(reach, 1, FARTHEST)))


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

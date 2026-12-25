"""The pictures of a song against itself, for songs side by side: `SimilarityMatrix`, `RecurrenceMatrix` and `ReturnsMatrix`. They
are pictures like the others (`pictures.Picture`), in small views of their own (`matrix_view`), and draw what the Song panel's
square draws (`song_squares`)."""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QColor

from ..analysis.comes_back import TUNE
from ..analysis.parts import label
from .matrix_view import MatrixView
from .part_colours import COLOURS, GROUND
from .picture_data import EVERY, LENGTH, PictureData
from .picture_keys import Bar, Key, strength
from .picture_options import EveryOption, RecurrenceOptions, ReturnsOptions
from .pictures import Picture, pictures_of
from .song_squares import FULL, PLAIN, brightness

TIME = "Time: across and down"
PLACE = "place: two moments of the song, one across and one down"
LONG = "time: every song fills its square, long or short"


class MatrixPicture(Picture):
    """A `song_squares.Square` for each song, or why there is none."""

    view = MatrixView

    def square(self, tid: int):
        raise NotImplementedError

    def why_none(self, tid: int) -> str:
        return self.data.nothing()

    def draw(self, view, tid):
        square = self.square(tid)
        if square is None:
            view.set_square(None, message=self.why_none(tid))
        else:
            view.set_square(square, tid, self.data.state.label(tid))


class SimilarityMatrix(MatrixPicture):
    name = label = file = "Self-similarity"
    tip = ("How alike every two moments of the song sound, one across and one down: sections that return are bright squares and "
           "diagonal stripes")

    def square(self, tid):
        return self.data.similarity(tid)

    def key(self):
        return Key(bars=(("Two moments sound", strength("unlike", "alike")),), notes=(TIME,),
                   same=(PLACE, "brightness: how alike they sound, beside the average sound of the song"), own=(LONG,))


class RecurrenceMatrix(MatrixPicture):
    name = label = file = "Recurrence"
    tip = ("Where the song comes back: a point is lit where its two moments, one across and one down, are among the nearest pairs of "
           "the song. Diagonal lines are passages that return, blocks a sound that stays")

    def __init__(self, data: PictureData, options: RecurrenceOptions):
        super().__init__(data, options)
        self.options = options

    def square(self, tid):
        return self.data.recurrence(tid, self.options.coloured())

    def why_none(self, tid):
        return LENGTH if self.data.has(tid) else super().why_none(tid)

    def key(self):
        ground, parts = np.array(GROUND.getRgbF()[:3]), self.options.coloured()
        lit = ground + (PLAIN - ground) * brightness(np.linspace(0, FULL, 9))[:, None]
        return Key(bars=(("Pairs that come back", Bar(tuple(QColor.fromRgbF(*map(float, c)) for c in lit), "none", "half")),),
                   notes=(*(["Colours: each song's own parts"] if parts else []), TIME), same=(PLACE,),
                   own=("how much comes back: the nearest 5 % of the pairs of beats of every song are lit, so it shows where, not how much",
                        *(["colours: part A of a song is not part A of another"] if parts else []), LONG))


class ReturnsMatrix(MatrixPicture):
    name = label = file = "What comes back"
    tip = ("Where the tune, or a part, plays the same again: a point compares the passages that begin at its two moments, one across "
           "and one down. Diagonal lines are passages played again (songs separated into their parts)")

    def __init__(self, data: PictureData, options: ReturnsOptions):
        super().__init__(data, options)
        self.options = options
        for signal in (data.state.partsChanged, data.state.partNotesRead):
            signal.connect(self._parts_changed)

    def _parts_changed(self) -> None:
        self.data.forget_returns()
        self.remake()

    def square(self, tid):
        return self.data.returns(tid, self.options.of())

    def why_none(self, tid):
        return self.data.why_no_returns(tid, self.options.of())

    def key(self):
        of, there = self.options.of(), set()
        for square in (view.drawn for view in self.shown if view.drawn is not None):
            there |= square.players()
        whose = {TUNE: "colour: who leads at the moment across", EVERY: "colour: who plays the same again; mixed where several do"}
        return Key(patches=tuple((label(name), colour) for name, colour in COLOURS.items() if name in there),
                   notes=("Brighter: more alike", "Dark: it does not play", TIME),
                   same=(PLACE, *([whose[of]] if of in whose else []), "brightness: how alike the two passages are"), own=(LONG,))


def every_picture(data: PictureData, options: EveryOption) -> dict[str, Picture]:
    """Those of `pictures_of`, and a song against itself."""
    return {**pictures_of(data, options), "similarity": SimilarityMatrix(data), "recurrence": RecurrenceMatrix(data, options.recurrence),
            "returns": ReturnsMatrix(data, options.returns)}

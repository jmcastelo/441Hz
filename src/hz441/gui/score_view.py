"""The painted score (`score.ScoreShape`) as a picture beside others. Every song has the same range of notes in it, `RANGE`, so that
their heights compare."""

from __future__ import annotations

from ..analysis.parts import label
from ..analysis.river import ORDER
from ..features.pitch import note_name
from .part_colours import COLOURS
from .picture_data import SCORE_RANGE, PictureData
from .picture_keys import Key
from .picture_options import ScoreOptions
from .pictures import Picture
from .shape_view import ShapeView


class ScorePicture(Picture):
    name = label = "Painted score"
    file = "score"
    tip = ("The notes of the bass, the voice and the instruments, as on the roll of a player piano: up are the higher ones, with a line at "
           "each C, and time goes to the right. Who leads is bright and thicker, the others are dim behind (songs separated into their "
           "parts)")
    view = ShapeView

    def __init__(self, data: PictureData, options: ScoreOptions):
        super().__init__(data, options)
        self.options = options
        for signal in (data.state.partsChanged, data.state.partNotesRead):
            signal.connect(self.remake)

    def draw(self, view, tid):
        shape = self.data.score(tid, self.options.of())
        if shape is None:
            view.set_shape(None, message=self.data.why_no_score(tid, self.options.of()))
        else:
            view.set_shape(shape, tid, self.data.state.label(tid))

    def key(self):
        there = set()
        for shape in (view.drawn for view in self.shown if view.drawn is not None):
            there |= {name for name, long in zip(shape.score.names, shape.score.seconds()) if long > 0}
        low, high = (note_name(p) for p in SCORE_RANGE)
        return Key(patches=tuple((label(name), COLOURS[name]) for name in ORDER[::-1] if name in there),
                   notes=("Up: the higher notes", "Bright and thick: who leads", "Dimmer: softer"),
                   same=("colour: the part or the instrument", f"height: the note, from {low} to {high}"),
                   own=("brightness: how loud, beside the song itself", "time: every song fills the width, long or short"))

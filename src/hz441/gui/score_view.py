"""The painted score (`score.ScoreShape`) as a picture beside others. Every song has the same range of notes in it, `SCORE_RANGE`, so that
their heights compare."""

from __future__ import annotations

from ..analysis.parts import label
from ..analysis.river import ORDER
from ..analysis.score import LESS_SURE, readers
from ..features.pitch import note_name
from .part_colours import COLOURS
from .picture_data import SCORE_RANGE, PictureData
from .picture_keys import Key
from .picture_options import NoteReading, ScoreOptions
from .pictures import Picture
from .shape_view import ShapeView


class ScorePicture(Picture):
    name = label = "Painted score"
    file = "score"
    tip = ("The notes of the bass, the voice and the instruments, as on the roll of a player piano: up are the higher ones, with a line at "
           "each C, and time goes to the right. Who leads is bright and thicker, the others are dim behind (songs separated into their "
           "parts)")
    view = ShapeView

    def __init__(self, data: PictureData, options: ScoreOptions, reading: NoteReading):
        super().__init__(data, options, reading)
        self.options, self.reading = options, reading
        for signal in (data.state.partsChanged, data.state.partNotesRead, data.state.notesHeard):
            signal.connect(self.remake)

    def draw(self, view, tid):
        self.reading.offer(self.data.heard_notes(self.shown.values()))
        what = self.options.of(), self.reading.finer.isChecked(), self.reading.sure()
        shape = self.data.score(tid, *what, outlined=self.reading.outlined())
        if shape is None:
            view.set_shape(None, message=self.data.why_no_score(tid, *what))
        else:
            view.set_shape(shape, tid, self.data.state.label(tid))

    def key(self):
        shapes = [view.drawn for view in self.shown if view.drawn is not None]
        there = {name for shape in shapes for name, long in zip(shape.score.names, shape.score.seconds()) if long > 0}
        outlines = any(shape.outlined and (shape.score.notes[1].sure < LESS_SURE).any() for shape in shapes)
        low, high = (note_name(p) for p in SCORE_RANGE)
        return Key(patches=tuple((label(name), COLOURS[name]) for name in ORDER[::-1] if name in there),
                   notes=("Up: the higher notes", "Bright and thick: who leads", "Dimmer: softer", *(["Outlined: less sure"] if outlines else []),
                          *([f"Read by {readers(shape.score for shape in shapes)}"] if shapes else [])),
                   same=("colour: the part or the instrument", f"height: the note, from {low} to {high}"),
                   own=("brightness: how loud, beside the song itself", "time: every song fills the width, long or short"))

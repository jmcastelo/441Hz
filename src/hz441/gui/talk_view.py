"""Question and answer (`talk.TalkShape`) as a picture beside others: in the view they share (`shape_view`), with what its legend says. The sides are those
proposed, or those chosen by hand in Timelines (`AppState.sides`)."""

from __future__ import annotations

from ..analysis.parts import label
from ..analysis.river import ORDER
from .part_colours import COLOURS
from .picture_data import PictureData
from .picture_keys import Key
from .pictures import Picture
from .river import seen
from .shape_view import ShapeView


class TalkPicture(Picture):
    name = label = "Question and answer"
    file = "question and answer"
    tip = ("Two sides of the band, one above a line and the other below, each part as wide as it is loud: bright where they take turns, "
           "as a singer and a trumpet that answers (songs separated into their parts). The program proposes the sides; they can be "
           "chosen in Timelines")
    view = ShapeView

    def __init__(self, data: PictureData):
        super().__init__(data)
        data.state.partsChanged.connect(self.remake)
        data.state.sidesChanged.connect(self._chosen)

    def _chosen(self, tid: int) -> None:
        """Other sides for a song."""
        for view in [view for view, shown in self.shown.items() if shown == tid]:
            (self.later or self.draw)(view, tid)

    def draw(self, view, tid):
        found = self.data.talk(tid)
        if found is None:
            view.set_shape(None, message=self.data.why_no_talk(tid))
        else:
            view.set_shape(found, tid, self.data.state.label(tid))

    def key(self):
        shapes = [view.drawn for view in self.shown if view.drawn is not None]
        there = {name for shape in shapes for name in seen(shape.streams, shape.width)}
        return Key(patches=tuple((label(name), COLOURS[name]) for name in ORDER[::-1] if name in there),
                   notes=("Above and below the line: two sides of the band", "Bright: they take turns", "Width: how loud"),
                   same=("colour: the part or the instrument", "brightness: how much the two sides take turns"),
                   own=("who is on each side", "width: the loudest moment of each song fills the height",
                        "time: every song fills the width, long or short"))

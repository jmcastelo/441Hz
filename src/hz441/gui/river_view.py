"""The river of a song's band (`river.RiverShape`) as a small picture beside others."""

from __future__ import annotations

from ..analysis.parts import label
from ..analysis.river import ORDER
from .part_colours import COLOURS
from .picture_data import PictureData
from .picture_keys import Key
from .picture_options import RiverOptions
from .pictures import Picture
from .river import seen
from .shape_view import ShapeView


class RiverPicture(Picture):
    name = label = file = "River"
    tip = ("The band as one stream from left to right: each part or instrument is a band of colour as wide as it is loud, so you see "
           "who fills the sound, who comes in and who leaves (songs separated into their parts)")
    view = ShapeView

    def __init__(self, data: PictureData, options: RiverOptions):
        super().__init__(data, options)
        self.options = options
        data.state.partsChanged.connect(self.remake)

    def draw(self, view, tid):
        river = self.data.river(tid, self.options.shares())
        if river is None:
            view.set_shape(None, message=self.data.why_no_river(tid))
        else:
            view.set_shape(river, tid, self.data.state.label(tid))

    def key(self):
        rivers = [view.drawn for view in self.shown if view.drawn is not None]
        there = {name for river in rivers for name in seen(river.streams, river.width)}
        shares = self.options.shares()
        return Key(patches=tuple((label(name), COLOURS[name]) for name in ORDER[::-1] if name in there),
                   notes=("Width: its share of what sounds" if shares else "Width: how loud", "Time: from left to right"),
                   same=("colour: the part or the instrument", "order: from the drums at the foot to the voice at the top",
                         *(["width: the share of what sounds"] if shares else [])),
                   own=(*([] if shares else ["width: the loudest moment of each song fills the height"]),
                        "time: every song fills the width, long or short"))

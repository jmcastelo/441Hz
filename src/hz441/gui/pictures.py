"""The pictures of a song, each knowing its options and how to put a song in a view: `SoundPicture`, `LeadPicture`,
`WheelPicture`, `BandWheelPicture`, `TapestryPicture`, `KeyPathPicture`.

A picture makes views (`view`) and puts songs in them (`put(view, song)`): as many views as wanted, of the same song or of
others, until told to `forget` one. It draws them again by itself when its options or what it draws change; `changed` says that
its small drawings (`thumbnail`, for the herbarium) are other ones too. `key` tells what its colours stand for in the songs it
shows, and what of it may be compared from song to song.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from PySide6.QtCore import QObject, Signal

from ..analysis import tapestry as T
from ..analysis.parts import LABELS, label
from ..analysis.river import ORDER
from ..analysis.score import readers
from .band_wheel_view import BandWheelView, paint_band_wheel
from .lead_view import LeadView, paint_lead
from .part_colours import COLOURS
from .picture_data import NO_PERCUSSION, PictureData
from .picture_keys import Key, hues, strength
from .picture_options import (BandOptions, FoldOptions, KeyPathOptions, Options, PictureOptions, PortraitOptions, WeaveOptions,
                              WheelOptions)
from .portrait_view import PortraitView, paint_portrait
from .rhythm_view import WheelView, paint_signature
from .tapestry_view import TIME_FROM, KeyPathView, TapestryView, measure_label, paint_key_path, paint_weave_thumb, value_text

AROUND = "once round: all of the song, long or short"
THUMB_KEY_PATH = 0.9       # a key path's rim in a thumbnail, as a share of its radius (the places outside)


def fold_key(group: int | None) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """What once round a wheel is, on groups of so many beats (None: each rhythm's own): a note, and what of it is the same in every
    song, and what is each song's own."""
    if group is None:
        return "Once round: as suits each rhythm", (), ("once round: as many beats as each song's rhythm takes to come round",)
    return f"Once round: {group} beats", (f"once round: {group} beats",), ()


def paint_key_thumb(p, picture, cx: float, cy: float, radius: float, colour: str = "parts") -> None:
    """A key path in a herbarium's thumbnail: `picture` is (path, loudness)."""
    paint_key_path(p, picture[0], picture[1], cx, cy, radius * THUMB_KEY_PATH, colour, labels=False)


class Picture(QObject):
    changed = Signal()              # its thumbnails are drawn otherwise
    name = ""                       # what it is, in words …
    label = tip = ""                # … and beside others: its name in a word or two, and how it is read
    file = ""                       # what is added to the song's name in the file of an image
    view: type[PortraitView] = PortraitView

    def __init__(self, data: PictureData, *options: Options):
        super().__init__()
        self.data = data
        self.shown: dict[PortraitView, int] = {}
        self.later: Callable[[PortraitView, int], None] | None = None       # who sees to `put` them again, each in its turn
        for group in options:
            group.changed.connect(self.remake)
            group.largeChanged.connect(self.again)

    def put(self, view: PortraitView, tid: int) -> None:
        """Show the song in the view, and keep it up to date; without the song, why there is none."""
        self.shown[view] = tid
        self.draw(view, tid)

    def forget(self, view: PortraitView) -> None:
        """The view shows something else now, or is hidden: it is left as it is."""
        self.shown.pop(view, None)

    def again(self) -> None:
        for view, tid in list(self.shown.items()):
            (self.later or self.draw)(view, tid)

    def remake(self) -> None:
        self.again()
        self.changed.emit()

    def draw(self, view: PortraitView, tid: int) -> None:
        raise NotImplementedError

    def key(self) -> Key:
        """What its colours stand for, in the songs it shows and with its options as they are."""
        raise NotImplementedError

    def thumbnail(self) -> tuple[Callable, Callable]:
        """(what makes a song's picture, None if it has none; what paints it): `HerbariumView.set_songs`."""
        raise NotImplementedError


class SoundPicture(Picture):
    """The portrait of the sound, with who plays outside it and the chords inside: those come once they are worked out."""

    name, label = "portrait", "The sound"
    tip = ("The portrait of the sound: clockwise, how high, loud and bright each beat is, its hue the key; on the rim the parts and the "
           "phrases, and outside it who plays")

    def __init__(self, data: PictureData, options: PortraitOptions):
        super().__init__(data, options)
        self.options, self.finder = options, data.state.chords
        self.finder.answered.connect(self._answered)
        self.finder.optionsChanged.connect(self._chord_options)
        for signal in (data.state.partsChanged, data.state.partNotesRead):
            signal.connect(self._lanes)

    def draw(self, view, tid):
        portrait = self.data.portrait(tid, self.options.smooth())
        view.chord_options = self.finder.options
        if portrait is None:
            view.set_portrait(None, None, message=self.data.nothing())
            return
        view.set_portrait(portrait, self.data.scales(), self.data.state.label(tid))
        view.set_lanes(self.data.part_levels(tid))
        self._chords(view, tid)

    def _chords(self, view, tid) -> None:
        """The song's chords at the options chosen, if they are known; else they are worked out, and `_answered`. A context space's
        are measured in its source (passages played again)."""
        answer = self.finder.answer(tid, source=True)
        if answer is not None:
            view.set_chords(answer.found, answer.source, self.finder.options)

    def _answered(self, key) -> None:
        for view, tid in self.shown.items():
            if self.data.has(tid) and key == self.finder.key(tid):
                self._chords(view, tid)

    def _chord_options(self, new, old) -> None:
        """Drawn again at once if only the colours changed; else when the chords are found again, those shown staying meanwhile."""
        for view, tid in self.shown.items():
            view.chord_options = new
            if new.detection() == old.detection() or new.show == "off":       # (hiding them does not wait)
                view.update_chord_style()
            if new.detection() != old.detection() and self.data.has(tid):
                self._chords(view, tid)

    def _lanes(self) -> None:
        for view, tid in self.shown.items():
            view.set_lanes(self.data.part_levels(tid))

    def key(self):
        parted = any(view.lanes is not None for view in self.shown)
        return Key(bars=(("Hue: the key", hues()),), patches=tuple((LABELS[part], COLOURS[part]) for part in LABELS) if parted else (),
                   notes=("Rim: each song's own parts",),
                   same=("hue: the key", "distance from the centre: how high", "thickness: how loud", "lightness: how bright",
                         *(["outside the rim: who plays"] if parted else [])),
                   own=("the rim's colours: part A of a song is not part A of another", AROUND))

    def thumbnail(self):
        smooth = self.options.smooth()
        return lambda tid: self.data.portrait(tid, smooth), paint_portrait


class LeadPicture(Picture):
    """The portrait of who leads, of a song whose instruments were separated and their notes read."""

    name, label, file, view = "portrait of who leads", "Who leads", "who leads", LeadView
    tip = ("The portrait of who leads: clockwise, the tune of the singer or the instrument that leads at each moment, in its own colour "
           "(songs separated into their instruments)")

    def __init__(self, data: PictureData, options: PortraitOptions):
        super().__init__(data, options)
        self.options = options
        options.finer_there = lambda small: data.finer_tune(data.every_song() if small else self.shown.values())
        for signal in (data.state.partsChanged, data.state.partNotesRead, data.state.notesHeard):
            signal.connect(self.remake)

    def draw(self, view, tid):
        self.options.look_again()
        view.set_others(self.options.others.isChecked())
        portrait = self.data.lead(tid, self.options.smooth(), self.options.finer.isChecked())
        if portrait is None:
            view.set_lead(None, message=self.data.why_no_leader(tid))
        else:
            view.set_lead(portrait, self.data.state.label(tid))

    def key(self):
        others, drawn = self.options.others.isChecked(), [view.drawn for view in self.shown if view.drawn is not None]
        lead = {name for portrait in drawn for name in portrait.shares()}
        behind = {portrait.lead.names[i] for portrait in drawn for i in portrait.behind()} if others else set()
        return Key(patches=tuple((label(name), colour) for name, colour in COLOURS.items() if name in lead | behind),
                   notes=("Thin and dark: they do not lead",) if others and drawn else (),
                   same=("colour: the singer or the instrument", "distance from the centre: how high, from E1 to E6"),
                   own=("thickness: how loud, beside the song itself", AROUND))

    def thumbnail(self):
        smooth, finer = self.options.smooth(), self.options.finer.isChecked()
        self.options.look_again()
        return lambda tid: self.data.lead(tid, smooth, finer), paint_lead


class WheelPicture(Picture):
    """The rhythm wheel; small, the groove signature."""

    name, label, file, view = "rhythm wheel", "Rhythm wheel", "rhythm", WheelView
    tip = "The rhythm: a ring for each group of beats, from the centre out, brighter where the drums hit harder"

    def __init__(self, data: PictureData, fold: FoldOptions, options: WheelOptions):
        super().__init__(data, fold, options)
        self.fold, self.options = fold, options

    def draw(self, view, tid):
        view.set_colour(self.options.colour.currentData())
        wheel, scales = self.data.wheel(tid, self.fold.group(), self.fold.turn()), self.data.rhythm_scales()
        if wheel is not None:
            view.set_wheel(wheel, scales, self.data.state.label(tid))
        else:
            no_drums = self.data.state.embedding is not None and scales is None
            view.set_wheel(None, None, message=NO_PERCUSSION if no_drums else self.data.nothing())

    def key(self):
        parts, hard = self.options.colour.currentData() == "parts", "how hard the drums hit"
        note, same, own = fold_key(self.fold.group())
        return Key(bars=() if parts else (("The drums", strength("soft", "hard")),),
                   notes=(*(["Colours: each song's own parts", "Lighter: the drums hit harder"] if parts else []),
                          note),
                   same=(f"lightness: {hard}" if parts else f"colour: {hard}", *same),
                   own=(*(["the hues: part A of a song is not part A of another"] if parts else []), *own))

    def thumbnail(self):
        group, turn = self.fold.group(), self.fold.turn()
        return lambda tid: self.data.wheel(tid, group, turn), paint_signature


class BandWheelPicture(Picture):
    """The band wheel, of a song whose parts were separated and read; small, its average bar."""

    name, label, file, view = "band wheel", "Band wheel", "band wheel", BandWheelView
    tip = ("The rhythm of the band: a ring for each part or instrument, bright at the places of the bar where it starts its notes, so "
           "you see who plays together and who in between (songs separated into their parts)")

    def __init__(self, data: PictureData, fold: FoldOptions, options: BandOptions):
        super().__init__(data, fold, options)
        self.fold, self.options = fold, options
        options.finer_there = lambda small: data.heard_notes(data.every_song() if small else self.shown.values())
        for signal in (data.state.partsChanged, data.state.partNotesRead, data.state.notesHeard):
            signal.connect(self.remake)

    def draw(self, view, tid):
        self.options.look_again()
        view.set_every(self.options.every())
        band = self.data.band_wheel(tid, self.fold.group(), self.fold.turn(), self.options.finer.isChecked())
        if band is None:
            view.set_band(None, message=self.data.why_no_band(tid))
        else:
            view.set_band(band, self.data.state.label(tid))

    def key(self):
        drawn = [view.drawn for view in self.shown if view.drawn is not None]
        there = {ring.part for band in drawn for ring in band.rings}
        note, same, own = fold_key(self.fold.group())
        return Key(patches=tuple((label(name), COLOURS[name]) for name in ORDER[::-1] if name in there),
                   notes=("Bright: notes start there", "Within a ring: every bar, the first inside" if self.options.every() else "The average bar",
                          *(["The drums inside: kick, snare, cymbals"] if "drums" in there else []), note,
                          *([f"Notes read by {readers(drawn)}"] if drawn else [])),
                   same=("colour: the part or the instrument", "order: from the drums inside to the voice at the rim",
                         "the angle: the place in the bar, its first beat at the top" if not self.fold.turn() else "the angle: the place in the bar",
                         *same),
                   own=("brightness: beside the strongest place of each ring", *own))

    def thumbnail(self):
        group, turn, finer = self.fold.group(), self.fold.turn(), self.options.finer.isChecked()
        self.options.look_again()
        return lambda tid: self.data.band_wheel(tid, group, turn, finer), paint_band_wheel


class TapestryPicture(Picture):
    """The tapestry; small, its first measure on the space's scale. *Try* offers the row lengths of one song (`offer`)."""

    name, label, file, view = "tapestry", "Tapestry", "tapestry", TapestryView
    tip = "The beats woven in rows, by the parts of the form, coloured by how they sound"

    def __init__(self, data: PictureData, options: WeaveOptions, fold: FoldOptions):
        super().__init__(data, options, fold)
        self.options, self.fold, self.finder = options, fold, data.state.chords
        self.offered = -1
        self.finder.answered.connect(self._answered)
        data.state.stateColorsChanged.connect(self._colours)
        fold.changed.connect(lambda: self.offer(self.offered))

    def draw(self, view, tid):
        rows, keys = self.options.rows(self.fold.group(), self.fold.turn()), self.options.measures.keys()
        weave = self.data.tapestry(tid, rows, tuple(keys), self.options.scale.currentData())
        if weave is None:
            view.set_weave(None, message=self.data.nothing())
        else:
            view.set_weave(weave, self.data.state.label(tid))

    def offer(self, tid: int) -> None:
        """*Try* is for this song: its repeat period too, once it is worked out (with its chords)."""
        self.offered = tid
        answer = self.finder.answer(tid, source=True)
        period = None if answer is None else answer.period
        self.options.offer(self.data.row_lengths(tid, self.fold.group(), self.fold.turn(), period), answer is None and self.data.has(tid))

    def _answered(self, key) -> None:
        if self.data.has(self.offered) and key == self.finder.key(self.offered):
            self.offer(self.offered)

    def _colours(self) -> None:
        self.data.forget_weaves()
        self.remake()

    def key(self):
        measures, space = self.options.measures.keys(), self.options.scale.currentData() == "space"
        values = [m for m in measures if not T.is_category(m)]
        bars, notes, same, own = [], [], [], []
        if "key" in measures:
            bars.append(("Hue: the key", hues()))
            same.append("hue: the key")
        if values:
            low, high = "low", "high"
            context = self.data.weave_context()
            if len(values) == 1 and space and context is not None:
                low, high = (value_text(values[0], v) for v in context.scale(values[0]))
            bars.append((measure_label(values[0]) if len(values) == 1 else "Each measure", strength(low, high)))
            said = "dark to bright: " + ", ".join(measure_label(m).lower() for m in values)
            (same if space else own).append(said)
            if not space:
                notes.append("Low and high: each song's own")
        if "state" in measures:
            notes.append("A sound state has one colour in every song")
            same.append("colours of the sound states")
        if "part" in measures:
            notes.append("Part: each song's own")
            own.append("colours of the parts: part A of a song is not part A of another")
        if self.options.sequential():
            same.append(f"a row: {self.options.beats.value()} beats")
        else:
            own.append("a row: as many beats as suit the song, a part of it on rows of its own")
        return Key(tuple(bars), (), tuple(notes), tuple(same), tuple(own))

    def thumbnail(self):
        rows, first = self.options.rows(self.fold.group(), self.fold.turn()), tuple(self.options.measures.keys()[:1])
        return lambda tid: self.data.tapestry(tid, rows, first, "space"), paint_weave_thumb


class KeyPathPicture(Picture):
    name, label, file, view = "key path", "Key path", "key path", KeyPathView
    tip = "The harmony as a line in the circle of fifths: near the rim, a clear key"

    def __init__(self, data: PictureData, options: KeyPathOptions):
        super().__init__(data, options)
        self.options = options

    def draw(self, view, tid):
        view.set_colour(self.options.colour.currentData())
        made = self.data.key_path(tid, self.options.smoothing())
        if made is None:
            view.set_path(None, None, None, message=self.data.nothing())
        else:
            view.set_path(*made, self.data.scales(), self.data.state.label(tid))

    def key(self):
        same = ("place on the circle: the key", "distance from the centre: how clear the key is", "width: how loud")
        if self.options.colour.currentData() == "time":
            return Key(bars=(("Time", strength("start", "end", TIME_FROM)),), same=same, own=("colour: from the start of each song to its end",))
        return Key(notes=("Colours: each song's own parts",), same=same, own=("colours: part A of a song is not part A of another",))

    def thumbnail(self):
        smoothing, colour = self.options.smoothing(), self.options.colour.currentData()
        return lambda tid: self.data.key_path(tid, smoothing), partial(paint_key_thumb, colour=colour)


def pictures_of(data: PictureData, options: PictureOptions) -> dict[str, Picture]:
    """Every picture, under the names of `ViewOptions.picture`."""
    return {"sound": SoundPicture(data, options.portrait), "lead": LeadPicture(data, options.portrait),
            "wheel": WheelPicture(data, options.fold, options.wheel), "band": BandWheelPicture(data, options.fold, options.band),
            "tapestry": TapestryPicture(data, options.weave, options.fold), "keypath": KeyPathPicture(data, options.key_path)}

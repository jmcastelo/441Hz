"""The options of the Portraits panel, a small class for each group of controls: made and tested alone, laid in one row that wraps.

A group knows the pictures it belongs to (`pictures`) and shows its controls with them (`refresh`): some with the large picture
only, not with the herbarium's small ones. It tells of an edit: `changed` when every drawing of the picture is another,
`largeChanged` when only the large one is.

- `ViewOptions`: which picture, and whether of one song, large, or of every song, small (the herbarium);
- `PortraitOptions`, `WeaveOptions`, `FoldOptions`, `WheelOptions`, `BandOptions`, `KeyPathOptions`: how each picture is drawn,
  together in `PictureOptions`;
- `RecurrenceOptions`, `ReturnsOptions`, `RiverOptions`, `ScoreOptions`, `NoteReading`: how a song against itself is, the river, and
  the painted score, with the others in `EveryOption` (Timelines has a `NoteReading` too);
- `ImageOptions`: the chords, the legend, saving an image;
- the herbarium's songs, their order and size are in `herbarium.HerbariumOptions`.

Every control is remembered under `portraits/…`; the groups of `PictureOptions` can be made again for another panel, under a name
of its own (`under`).
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QCheckBox, QMenu, QPushButton, QToolButton, QWidget

from ..analysis import key_path as KP
from ..analysis import portrait as P
from ..analysis import rhythm_wheel as RW
from ..analysis import tapestry as T
from ..analysis.comes_back import BEATS, TUNE
from ..analysis.lead_portrait import SMOOTH
from ..analysis.parts import label
from .chord_options import ChordForm, ChordsButton
from .controls import choice, choose, edited, number, tick
from .flow_layout import FlowLayout, pair
from .persist import remember
from ..parts.voices import BACKING
from .part_ticks import EVERYBODY
from .picture_data import EVERY, Rows
from .rhythm_view import COLOURS
from .tapestry_view import KEY_COLOURS, MeasureChooser

HOME = "portraits"      # the settings of the Portraits panel
VIEWS = {"portrait": "Portrait", "wheel": "Rhythm wheel", "tapestry": "Tapestry", "keypath": "Key path",
         "herbarium": "Herbarium"}
OF = {"sound": "The sound", "lead": "Who leads"}
WHEELS = {"wheel": "The mix", "band": "The band"}
SMALL = {"portraits": "Portraits", "grooves": "Grooves", "tapestries": "Tapestries", "keypaths": "Key paths"}
PICTURE_OF = {"tapestries": "tapestry", "keypaths": "keypath"}      # … drawn small (portraits: `OF`, grooves: `WHEELS`)
RIBBONS = {"hairy": "Hairy", "smooth": "Smooth"}
LAYOUTS = {"parts": "By parts", "sequential": "Sequential"}
BARS = {0: "Auto", 1: "1 group", 2: "2 groups", 4: "4 groups"}
SCALES = {"song": "Song", "space": "Space"}
GROUPS = {0: "Auto", **{n: f"{n} beats" for n in RW.GROUPS}}
RINGS = {"average": "Average bar", "every": "Every bar"}
PLOTS = {"plain": "Plain", "parts": "Parts"}
RETURNS = {TUNE: "The tune", EVERY: "Every part", **{name: label(name) for name in EVERYBODY if name != BACKING}}
NOTES = {EVERY: "Every part", TUNE: "Who leads", **{name: label(name) for name in EVERYBODY if name != "drums"}}
WIDTHS = {"loudness": "Loudness", "shares": "Shares"}
UNSURE = {"outlined": "Outlined", "alike": "Like the others", "out": "Left out"}
PATHS = {"chords": "Chords (8 beats)", "sections": "Sections (32 beats)"}


class Options(QObject):
    """A group of controls: `widgets`, in the order they are laid."""

    changed = Signal()
    largeChanged = Signal()
    pictures: tuple[str, ...] = ()

    def __init__(self):
        super().__init__()
        self.widgets: list[QWidget] = []
        self._large: list[QWidget] = []
        self._shown = ("", False)

    def add(self, control: QWidget, label: str = "", large: bool = False) -> QWidget:
        """`large`: shown with the large picture only."""
        widget = pair(label, control) if label else control
        self.widgets.append(widget)
        if large:
            self._large.append(widget)
        return widget

    def tell(self, *controls: QWidget, large: bool = False) -> None:
        """An edit of any of these is told: `changed`, or `largeChanged` if only the `large` picture shows it."""
        signal = self.largeChanged if large else self.changed
        for control in controls:
            edited(control).connect(lambda *_: signal.emit())

    def refresh(self, picture: str, small: bool) -> None:
        """Show the controls that belong to `picture`, drawn large or `small`."""
        self._shown = picture, small
        for w in self.widgets:
            w.setVisible(picture in self.pictures and not (small and w in self._large))


class OptionsRow(QWidget):
    """Groups of controls in a row that wraps."""

    def __init__(self, *groups: Options):
        super().__init__()
        self.groups = groups
        row = FlowLayout(self)
        row.setContentsMargins(4, 4, 4, 2)
        for group in groups:
            for w in group.widgets:
                row.addWidget(w)

    def refresh(self, picture: str, small: bool) -> None:
        for group in self.groups:
            group.refresh(picture, small)


# --- which picture -------------------------------------------------------------------------------


class ViewOptions(Options):
    """Which picture is shown (`picture`), and whether it is large, of one song, or small, of every song (`small`)."""

    def __init__(self):
        super().__init__()
        self.view = choice(VIEWS, "Portrait: the focused song, large. Rhythm wheel: its rhythm round a group of beats. "
                           "Tapestry: its beats woven in rows, coloured by any measures. Key path: its harmony as a line in the "
                           "circle of fifths. Herbarium: the songs of the space, small, in an order", "portraits/view")
        self.of = choice(OF, "The sound: how high, loud, bright and in which key everybody sounds together. Who leads: the tune of "
                         "the singer or the instrument that leads at each moment, each in its own colour; click the ring to play a "
                         "stretch, such as a solo (songs separated into their instruments)", "portraits/of")
        self.wheel_of = choice(WHEELS, "The mix: how hard the drums hit, a ring for each group of beats. The band: where in the bar "
                               "each part or instrument plays, a ring for each in its own colour (songs separated into their parts)",
                               "portraits/wheelof")
        self.drawn = choice(SMALL, "Portraits; grooves (of the mix, each song's rhythm wheel averaged into one curve round the group "
                            "of beats; of the band, its band wheel); tapestries (the first measure chosen for the tapestry, on the space's scale); or key paths",
                            "portraits/pictures")
        self.add(self.view, "View:")
        self._drawn = self.add(self.drawn, "Pictures:")
        self._of = self.add(self.of, "Portrait of:")
        self._wheel_of = self.add(self.wheel_of, "Wheel of:")
        self.tell(self.view, self.of, self.wheel_of, self.drawn)

    def small(self) -> bool:
        return self.view.currentData() == "herbarium"

    def picture(self) -> str:
        """"sound", "lead", "wheel", "band", "tapestry" or "keypath"."""
        view = self.view.currentData()
        two = {"portrait": self.of, "wheel": self.wheel_of}
        return self.small_picture() if view == "herbarium" else two[view].currentData() if view in two else view

    def small_picture(self) -> str:
        """The herbarium's picture, whether or not it is shown now."""
        drawn = self.drawn.currentData()
        return PICTURE_OF.get(drawn) or (self.wheel_of if drawn == "grooves" else self.of).currentData()

    def refresh(self, picture: str, small: bool) -> None:
        self._drawn.setVisible(small)
        self._of.setVisible(picture in OF)
        self._wheel_of.setVisible(picture in WHEELS)


# --- how it is drawn -----------------------------------------------------------------------------


class FinerOptions(Options):
    """A group with the tick *Finer notes* (`finer`, which it makes itself) for one of its pictures, `finer_in`: there only if a song
    that is shown, or small any song, has notes that Dettato heard, which `finer_there` tells."""

    finer_in = ""
    finer: QCheckBox

    def __init__(self):
        super().__init__()
        self.finer_there: Callable[[bool], bool] = lambda _small: False

    def refresh(self, picture: str, small: bool) -> None:
        super().refresh(picture, small)
        self.finer.setVisible(picture == self.finer_in and self.finer_there(small))

    def look_again(self) -> None:
        """Other songs are shown, or they have other notes."""
        self.refresh(*self._shown)


class PortraitOptions(FinerOptions):
    pictures = ("sound", "lead")
    finer_in = "lead"

    def __init__(self, under: str = HOME):
        super().__init__()
        self.ribbon = choice(RIBBONS, "Hairy: every beat as it is (a leaping melody draws spikes). Smooth: the register's median "
                             f"over {P.SMOOTH_REGISTER} beats and the loudness's mean over {P.SMOOTH_LOUDNESS}, so the ribbon "
                             f"follows the sections; of who leads, their note's median over {SMOOTH} beats", f"{under}/ribbon")
        self.others = tick("The others", "Draw those who play without leading too, faintly behind", key=f"{under}/others")
        self.finer = tick("Finer notes", "The tune of an instrument that leads is the top line of the notes that Dettato, a network, heard in its part.\n"
                          "Off: the line that 441Hz follows itself, as it always does for a singer", on=True, key=f"{under}/finer_tune")
        self.add(self.ribbon, "Ribbon:")
        self.add(self.others)
        self.add(self.finer)
        self.tell(self.ribbon, self.finer)
        self.tell(self.others, large=True)

    def smooth(self) -> bool:
        return self.ribbon.currentData() == "smooth"

    def refresh(self, picture: str, small: bool) -> None:
        super().refresh(picture, small)
        self.others.setVisible(picture == "lead" and not small)


class WeaveOptions(Options):
    """The tapestry's rows, measures and scale."""

    pictures = ("tapestry",)

    def __init__(self, under: str = HOME, scale: str = "song"):
        """`scale`: the one of `SCALES` it starts with."""
        super().__init__()
        self.layout = choice(LAYOUTS, "By parts: rows of whole groups of beats, each part of the form on new rows. Sequential: the "
                             "beats in reading order, as many a row as you choose (at a repeat's length like stacks on like in "
                             "vertical stripes; one beat off they lean)", f"{under}/layout")
        self.bars = choice(BARS, "Groups of beats a row. Auto: about square", f"{under}/bars")
        self.beats = number(1, T.MAX_WIDTH, "Beats a row: step one at a time and watch stripes straighten or lean", suffix=" beats",
                            value=16, key=f"{under}/beats")
        self.suggest = QToolButton()
        self.suggest.setText("Try")
        self.suggest.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.suggest.setMenu(QMenu(self.suggest))
        self.suggest.setToolTip("Row lengths worth trying: the group times 1, 2, 4 and 8, and the song's repeat period")
        self.measures = MeasureChooser(f"{under}/measures")
        self.scale = choice(SCALES, "Values from the song's 5th to 95th percentile (patterns within it at full contrast), or the "
                            "space's (so songs compare; the herbarium always uses it)")
        choose(self.scale, scale)
        remember(self.scale, f"{under}/scale")
        self.add(self.layout, "Layout:")
        self._bars, self._beats = self.add(self.bars, "Row:"), self.add(self.beats, "Row:")
        self.add(self.suggest)
        self.add(self.measures, "Measures:")
        self.add(self.scale, "Scale:", large=True)
        self.tell(self.layout, self.bars, self.beats, self.measures)
        self.tell(self.scale, large=True)
        self.layout.currentIndexChanged.connect(lambda _i: self.refresh(*self._shown))      # another Row

    def sequential(self) -> bool:
        return self.layout.currentData() == "sequential"

    def rows(self, group: int | None, turn: int) -> Rows:
        """How the beats are laid, on that `group` of beats turned by `turn` (of no use in sequence)."""
        return Rows(beats=self.beats.value()) if self.sequential() else Rows(0, self.bars.currentData(), group, turn)

    def offer(self, lengths: list[tuple[int, str]], waiting: bool) -> None:
        """The row lengths *Try* offers: (beats, why); `waiting`: the repeat period is still to come."""
        menu = self.suggest.menu()
        menu.clear()
        for n, why in lengths:
            menu.addAction(f"{n} beats ({why})").triggered.connect(lambda _on=False, n=n: self.beats.setValue(n))
        if waiting:
            menu.addAction("The repeat period: being worked out…").setEnabled(False)

    def refresh(self, picture: str, small: bool) -> None:
        super().refresh(picture, small)
        on, sequential = picture in self.pictures, self.sequential()
        self._bars.setVisible(on and not sequential)
        self._beats.setVisible(on and sequential)
        self.suggest.setVisible(on and sequential and not small)


class FoldOptions(Options):
    """The group of beats a song is folded on, for the rhythm wheel, the band wheel and the tapestry."""

    pictures = ("wheel", "band", "tapestry")

    def __init__(self, under: str = HOME):
        super().__init__()
        self.group_box = choice(GROUPS, "The beats in a group (once round the wheel). Auto: the beats the rhythm takes to come round "
                                "(3, 4, 5 or 7, or 10 or 14 where the beats go twice as fast as the metre), 4 unless another stands "
                                "out. The wheel's legend shows how alike the beats are at each distance: its peaks are the groups "
                                "worth trying", f"{under}/group")
        self.turn_box = number(0, max(RW.GROUPS) - 1, "Turn the wheel by whole beats. At 0 the bar's first beat is at twelve "
                               "o'clock, read from the drums, the harmony and the loudness; the wheel's legend says how sure it is",
                               suffix=" beats", key=f"{under}/turn")
        self.turn_box.setWrapping(True)               # round the group of the song shown: `fit`
        self.add(self.group_box, "Group:")
        self.add(self.turn_box, "Turn:")
        self.tell(self.group_box, self.turn_box)

    def group(self) -> int | None:
        """The beats in a group; None: as the rhythm takes to come round."""
        return self.group_box.currentData() or None

    def turn(self) -> int:
        return self.turn_box.value()

    def fit(self, group: int) -> None:
        """Turn goes once round the `group` of the song shown; a turn past it is the same wheel as what is left. No edit."""
        turn = self.turn() % group
        self.turn_box.blockSignals(True)
        self.turn_box.setRange(0, group - 1)
        self.turn_box.setValue(turn)
        self.turn_box.blockSignals(False)


class WheelOptions(Options):
    pictures = ("wheel",)

    def __init__(self, under: str = HOME):
        super().__init__()
        self.colour = choice(COLOURS, "Strength: how hard the drums hit, dark to yellow. Parts: the part's colour (as in the Form "
                             "track), lighter where the drums hit harder", f"{under}/colour")
        self.add(self.colour, "Colour:", large=True)
        self.tell(self.colour, large=True)


class BandOptions(FinerOptions):
    pictures = ("band",)
    finer_in = "band"

    def __init__(self, under: str = HOME):
        super().__init__()
        self.rings = choice(RINGS, "Average bar: where in the bar each part starts its notes on the whole. Every bar: within the ring of "
                            "each part all the bars of the song, from its start (inside) to its end, where one sees a part come in, "
                            "leave or play another pattern", f"{under}/rings")
        self.finer = tick("Finer notes", "A ring is bright where the notes start that Dettato, a network, heard in the part: the more of the bars have "
                          "one there,\nthe brighter. So strings and other soft instruments show too. Off: where the part grows louder, which shows what is\n"
                          "struck or plucked, as it always is for the drums", on=True, key=f"{under}/finer_rings")
        self.add(self.rings, "Rings:", large=True)
        self.add(self.finer)
        self.tell(self.rings, large=True)
        self.tell(self.finer)

    def every(self) -> bool:
        return self.rings.currentData() == "every"


class KeyPathOptions(Options):
    pictures = ("keypath",)

    def __init__(self, under: str = HOME):
        super().__init__()
        self.colour = choice(KEY_COLOURS, "Parts: the part's colour (as in the Form track). Time: dark at the start, bright at the "
                             "end", f"{under}/keycolour")
        self.path = choice(PATHS, "The pitch classes averaged over 8 beats (the path follows the chords) or 32 (it follows the key "
                           "at a section's scale)", f"{under}/path")
        self.add(self.colour, "Colour:")
        self.add(self.path, "Path:")
        self.tell(self.colour, self.path)

    def smoothing(self) -> int:
        """The beats the pitch classes are averaged over."""
        return KP.SMOOTHING[self.path.currentData()]


class PictureOptions:
    """How every picture is drawn: a group for each, in the order they are laid; remembered `under` a name, the panel's."""

    def __init__(self, under: str = HOME, scale: str = "song"):
        self.portrait, self.weave, self.fold = PortraitOptions(under), WeaveOptions(under, scale), FoldOptions(under)
        self.wheel, self.band, self.key_path = WheelOptions(under), BandOptions(under), KeyPathOptions(under)
        self.groups = (self.portrait, self.weave, self.fold, self.wheel, self.band, self.key_path)


class RecurrenceOptions(Options):
    pictures = ("recurrence",)

    def __init__(self, under: str = HOME):
        super().__init__()
        self.colour = choice(PLOTS, "Parts: the colour of the form's part (as in the Form track) that the moment across is in",
                             f"{under}/recurrence_colour")
        self.add(self.colour, "Colour:")
        self.tell(self.colour)

    def coloured(self) -> bool:
        return self.colour.currentData() == "parts"


class ReturnsOptions(Options):
    pictures = ("returns",)

    def __init__(self, under: str = HOME):
        super().__init__()
        self.of_box = choice(RETURNS, f"Whose passages of {BEATS} beats are compared. The tune: what the singer or the instrument "
                             "that leads plays, whoever it is, so that songs with other instruments compare too. Every part: all of "
                             "them together, each in its colour", f"{under}/returns_of")
        self.add(self.of_box, "Of:")
        self.tell(self.of_box)

    def of(self) -> str:
        """`TUNE`, `EVERY` or the name of a part."""
        return self.of_box.currentData()


class RiverOptions(Options):
    pictures = ("river",)

    def __init__(self, under: str = HOME):
        super().__init__()
        self.measure = choice(WIDTHS, "Loudness: each part is as wide as it is loud, so the river narrows when the band plays softly. "
                              "Shares: the river fills the height, and each part has its share of what sounds", f"{under}/river_width")
        self.add(self.measure, "Width:")
        self.tell(self.measure)

    def shares(self) -> bool:
        return self.measure.currentData() == "shares"


class ScoreOptions(Options):
    pictures = ("score",)

    def __init__(self, under: str = HOME):
        super().__init__()
        self.of_box = choice(NOTES, "Whose notes are drawn: all but the drums', which have none; only those of the singer or the "
                             "instrument that leads at each moment; or one part's", f"{under}/score_of")
        self.add(self.of_box, "Notes of:")
        self.tell(self.of_box)

    def of(self) -> str:
        """`EVERY`, `TUNE` or the name of a part."""
        return self.of_box.currentData()


class NoteReading(Options):
    """Whether a painted score, or a tune, has the finer notes, and how those of a score are drawn that are less sure. They are there
    only for songs whose notes Dettato has heard: `offer` says whether one of those shown is."""

    pictures = ("score", "tune")

    def __init__(self, under: str = HOME):
        super().__init__()
        self._offered = False
        self.finer = tick("Finer notes", "The notes that Dettato, a network, heard in the parts: each from its start to its end, and again when\n"
                          "it is struck again. Of an instrument that leads, the tune is their top line. Off: those that 441Hz reads itself,\n"
                          "by quarters of a beat, and the lines that it follows itself, as it always does for a singer", on=True,
                          key=f"{under}/finer_notes")
        self.unsure = choice(UNSURE, "The notes of which the network is less than 50 % sure: about half of them are right. An outline needs some "
                             "room, so zoom in; the mouse tells how sure each note is", f"{under}/unsure_notes")
        self.add(self.finer)
        self._unsure = self.add(self.unsure, "Less sure notes:")
        self.finer.toggled.connect(lambda _on: self.refresh(*self._shown))
        self.tell(self.finer, self.unsure)

    def offer(self, there: bool) -> None:
        self._offered = there
        self.refresh(*self._shown)

    def refresh(self, picture: str, small: bool) -> None:
        super().refresh(picture, small)
        self.finer.setVisible(self._offered and picture in self.pictures)
        self._unsure.setVisible(self._offered and self.finer.isChecked() and picture == "score")

    def sure(self) -> bool:
        """Whether only the sure ones are drawn."""
        return self.unsure.currentData() == "out"

    def outlined(self) -> bool:
        return self.unsure.currentData() == "outlined"


class EveryOption(PictureOptions):
    """Also those of a song against itself, of the river and of the painted score."""

    def __init__(self, under: str = HOME, scale: str = "song"):
        super().__init__(under, scale)
        self.recurrence, self.returns, self.river = RecurrenceOptions(under), ReturnsOptions(under), RiverOptions(under)
        self.score, self.reading = ScoreOptions(under), NoteReading(under)
        self.groups = (*self.groups, self.recurrence, self.returns, self.river, self.score, self.reading)


# --- the image -----------------------------------------------------------------------------------


class ImageOptions(Options):
    """What goes with a large picture: the chords drawn in it (`finder`: `chord_finder.ChordFinder`), its legend, saving it."""

    pictures = ("sound", "lead", "wheel", "band", "tapestry", "keypath")

    def __init__(self, finder):
        super().__init__()
        self.chord_form = ChordForm(finder)
        self.chords = ChordsButton(self.chord_form)
        self.legend = tick("Legend", "Which measure each channel shows, and its scale (off: a clean picture)", on=True,
                           key="portraits/legend")
        self.save = QPushButton("Save image…")
        self.save.setToolTip("Save the picture as a PNG image or an SVG drawing (by the file's extension)")
        for w in (self.chords, self.legend, self.save):
            self.add(w, large=True)

    def refresh(self, picture: str, small: bool) -> None:
        super().refresh(picture, small)
        self.chords.setVisible(picture == "sound" and not small)

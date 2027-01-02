"""The options of the Walks panel: a column of groups of controls (`WalkControls`).

Each group is a class of its own (`SongsGroup`, `RouteGroup`, `PartsGroup`, `FormGroup`, `PiecesGroup`, `JudgeGroup`,
`SoundGroup`, `SteeringGroup`), which can be made and tested alone. It knows

- the walk options its controls stand for (`fields`: option of `walk.WalkOptions` → how to read and to show it);
- the settings of its lists that are no walk options (`kept`: where a walk starts, how long it lasts …);
- which of its controls apply (`refresh`): a walk that mixes parts, or a song walk, does not use them all. Those that do not are
  hidden, a group whole if nothing in it does (`whole_songs`), and do nothing; greyed is only what the songs lack something for.

`WalkControls` puts them together: it gathers the options, keeps them in the settings, and does what concerns more than one
group: a preset, the parts mixed, a song walk's palette, another space. `changed` fires on every edit, `said` when there is
something to tell. Every option of a walk belongs to exactly one group (`test_every_walk_option_has_a_control`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from typing import Any, NamedTuple

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..analysis.parts import players
from ..blocks import BLOCKS, CHORDS, LABELS, PRESENT, PRESENT_CHORDS, SCORES, SPACE, WEIGHTED, as_weights, score_weights
from ..lanes import BANDS, OWN_PARTS
from ..parts_walk import BAR
from ..song import NAMED_FORMS, parse_form
from ..walk import PRESETS, WalkOptions, song_states
from ..wish_words import clock
from .controls import choice, choose, edited, number, percent, tick
from .persist import restore_combo
from .picker import PickerCombo
from .space_pool import SpacePool
from .state import AppState
from .who_plays import BandForm, band_in

SETTINGS = "walks"      # the group of the settings
CUSTOM = "Custom"
NOT_SEPARATED = "No song is separated into parts yet: Music → Library…"

LENGTHS = {0: "Endless", 60: "1 min", 120: "2 min", 300: "5 min", 600: "10 min", 1800: "30 min"}
STARTS = {"now": "The playing moment", "focus": "The focused song", "beginning": "The focused song's beginning",
          "state": "A sound state", "fits": "Where the wishes fit best"}
FITS_TIP = ("With whichever song has the first chords, the key, the tempo and so on that are asked for in the strip of wishes; each new walk may find "
            "another")
FADES = {0: "Off", 2: "2 bars", 4: "4 bars", 8: "8 bars", 16: "16 bars"}
ENDS = {"anywhere": "Anywhere", "focus": "At the focused song", "song_end": "End of a song"}
JOURNEYS = {"off": "None", "waypoints": "Through the waypoints"}

MIXES = {"off": "Off", "patchwork": "Patchwork of parts", "handover": "Handover"}
MIX_TIPS = {"off": "One song at a time, whole",
            "patchwork": "The drums, bass, rest and voice each go from song to song by themselves, on one beat; the bass and "
                         "the voice agree with the chords of the rest",
            "handover": "One song at a time; the next one comes in part by part: drums, bass, rest and voice"}

TEMPOS = {"harmony": "The harmony's", "start": "The starting song's", "set": "Set to"}
TEMPO_TIPS = {"harmony": "The song that carries the harmony (the chords) plays exactly as recorded, and the others are laid on its beats. "
                         "When the harmony goes on to another song, the tempo becomes that song's; in a handover, little by little",
              "start": "One steady tempo from start to end, that of the starting song, and everybody is laid on it",
              "set": "One steady tempo, which you give; the starting song follows it too"}
WHO = {"parts": "Four parts", "leads": "Whoever leads", "winds": "Piano and winds", "any": "Any instrument", "own": "Choose…"}
WHO_TIPS = {"parts": "The rest of a song carries the harmony (the chords under the tune), and its voice the tune",
            "leads": "The rest carries the harmony, and the tune passes from singers to whichever instrument leads its song: a "
                     "saxophone, a guitar solo",
            "winds": "A piano alone carries the harmony, and the tune goes to trumpets, low brass, saxophones and woodwinds",
            "any": "One guitar or keyboard at a time carries the harmony, and the tune goes to singers or to whichever instrument "
                   "leads its song",
            "own": "Tick who may carry the harmony, who the tune, and who may take the place of the drums"}

FORMS = {"free": "Free walk", **{name: name for name in NAMED_FORMS}, "structure": "From the start's song",
         "custom": "Custom…"}
DEFAULT_CUSTOM = "A32 B32 x x C24 x x x"

PRESET_TIPS = {
    "Collage": "Pieces of half a second (about a beat): a collage of many songs",
    "Patchwork": "Pieces of about 2 s, each a continuation of what would have come next",
    "Drift": "Pieces of about 4 s cut at the best jump, judged on 4 beats back and 2 ahead",
    "Wander": "Shorter pieces (about 2 s), lightly smoothed: moves around more",
    "DJ": "Long pieces (about 12 s) joined at the best place, crossfaded over a beat, holding the key",
}
# What presets leave as it is: which walk it is, its sound and its steering.
NOT_OF_PRESETS = ("seed", "other_songs", "tempo", "beat", "momentum", "anchor", "palette", "palette_size", "bar", "quiet",
                  "singers", "plan_ahead", "weights", "mix", "mix_keys", "mix_stretch", "mix_steady", "mix_beat", "mix_alike",
                  "mix_harmony", "mix_tune", "mix_drums", "mix_finish", "mix_few", "mix_fit", "mix_beats", "mix_fade", "mix_more")
MIXED = "The bar is always kept, and loudness evened out. Options for walks of whole songs are hidden."
OWN = " So are Start and Tempo: {} plays a part itself, so the walk starts with it, has its beats and is no longer than it."
ALIKE_TIP = ("How much it counts that sounds go together: the drums, the bass and the tune come from songs that sound like the one "
             "that carries the harmony, and that one sounds like the one before it. In a handover, the next song sounds like the one it "
             "takes over from. What counts is the colour of the sound, its height, loudness and rhythm, of the songs whole. off: "
             "whatever fits in chords and beat")
FINISH_TIP = ("The harmony, the bass and the tune change song where no long note is cut in two, if such a place fits as well. For songs "
              "whose notes Dettato has read (Music → Library…)")
FEW_TIP = ("How much it counts that the walk has played a song already: the more, the fewer songs it goes through, and the more often they "
           "come back. At 70 % about half as many are heard. off: whichever song fits")
FADE_TIP = "How long the walk fades out at its end. Records that fade take some 4 to 8 bars. Off: it stops on its last beat"
PIECE_TIP = ("How long pieces last: each ends between half and twice this (about 15 % above it, typically), at the beat where "
             "its jump joins best (sooner at a song's end, before silence or before its key changes)")
MIX_PIECE_TIPS = {      # patchwork with pieces as long as they fit, or all alike; handover
    "fit": "How long the bass and the tune stay with a song, on average: a piece lasts a bar, or up to twice this, or anything between. The "
           "drums and the harmony stay twice this on average, each time from half to one and a half times as long. The shorter, the better the "
           "chords agree",
    "alike": "How long the bass and the tune stay with a song, in whole bars; the drums and the harmony stay twice as long. The shorter, "
             "the better the chords agree",
    "handover": "How long a song stays, in whole bars, or up to twice that"}
MIX_PIECE, MIX_BEATS = 8.0, 16      # s, beats: the pieces' length while parts are mixed, at first (kept apart from the other walks')
MOST_BEATS = 128
UNIT_TIP = ("In seconds, a fast walk has more beats in each piece than a slow one; in beats, the pieces hold the same amount of music at any "
            "tempo. Four beats are a bar. Each has a number of its own")
FITS = {True: "As long as they fit", False: "All alike"}
FITS_TIPS = {True: "The bass and the tune stay with a song for as long as its chords go along with the harmony: now for one bar, now for eight. "
                   "The harmony and the drums leave a song where another can best go on, the harmony mostly at the end of a phrase. The chords agree "
                   "better so",
             False: "Every piece of a lane has the same length, but where a wish or the end of the walk cuts it"}

NAMED_SCORES = (PRESENT, PRESENT_CHORDS, SPACE, *SCORES)
SCORE_TIPS = {
    PRESENT: "The space's blocks, percussion raised: jumps judged much as before blocks (the default)",
    PRESENT_CHORDS: "As Present, and jumps land on the chord that was due: for songs whose chords have been heard "
                    "(Music menu), or that are separated into parts",
    SPACE: "The blocks of the space's measures, each counting the same",
    "Full Spectrum": "All nine blocks, each counting the same",
    "Rhythm Lock": "Keep the rhythm: percussion first, some dynamics, a little spectrum and harmony",
    "Harmonic Lock": "Keep the harmony: harmony, pitch and bass sharing one weight, and the register",
    "Timbral Drift": "Keep the sound's colour: spectrum and timbre, some dynamics",
    "Dynamic Pulse": "Keep the energy: dynamics, percussion and modulation",
}

KEY_TIP = ("Hold the key: each piece ends before its key changes, and jumps land at most one step round the "
           "circle of fifths from the key the piece held (a major key and its relative minor count as one), so "
           "the walk modulates to neighbouring keys instead of cutting across. Passages with no clear key "
           "(drums, noise) join anything")
NO_KEYS = " (this space has no pitch classes: open it again to read them from the analysis)"
BAR_TIP = ("Keep the bar: a jump lands on the beat that was due (after beat 2, beat 3), so the count goes on across "
           "songs. Between songs whose bars differ in length, it waits for the bar to end and lands on a first beat. "
           "Passages whose bar is not clear join anything. off: jumps land on any beat")
SINGERS_TIP = ("Let singers finish: jumps leave a song, and enter the next, where nobody is singing or where the singer takes a "
               "breath, not in the middle of a word. The joins become a little rougher. Pieces of a beat, as in "
               "Collage, have no room for a phrase: there it helps in part. Songs that are not separated into parts can be used, but "
               "nothing is known of their singers. off: jumps come where they join best")
NO_SINGERS = " (it needs songs separated into parts: Music menu)"
ANCHORS = {"start": "the starting song", "focus": "the focused song", "state": "a sound state",
           "waypoints": "the waypoints"}


# --- a group of controls -------------------------------------------------------------------------


class Field(NamedTuple):
    """How a walk option is read from its control, and shown in it."""
    read: Callable[[], object]
    show: Callable[[object], None]


def as_is(box: QSpinBox | QDoubleSpinBox) -> Field:
    return Field(box.value, box.setValue)


def share(box: QSpinBox) -> Field:
    """An option from 0 to 1, shown in per cent."""
    return Field(lambda: box.value() / 100.0, lambda v: box.setValue(int(round(v * 100))))


def chosen(box: QComboBox) -> Field:
    return Field(box.currentData, lambda v: choose(box, v))


def ticked(box: QCheckBox) -> Field:
    return Field(box.isChecked, box.setChecked)


class Row:
    """A row of a form (its label and field), shown or hidden whole."""

    def __init__(self, form: QFormLayout, field: QWidget):
        self.form, self.field = form, field

    def setVisible(self, on: bool) -> None:  # noqa: N802 - as QWidget's
        self.form.setRowVisible(self.field, on)

    def isVisibleTo(self, widget: QWidget) -> bool:  # noqa: N802
        return self.field.isVisibleTo(widget)


def row_of(*widgets) -> QWidget:
    """Widgets side by side, as one field of a form."""
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    for w in widgets:
        row.addWidget(w)
    row.addStretch(1)
    return box


class Group(QGroupBox):
    """A titled column of labelled controls. `changed`: an edit by hand, not what `show_options` or `restore` put in."""

    changed = Signal()
    heading = tip = ""
    whole_songs = False     # only walks of whole songs use it

    def __init__(self, heading: str = ""):
        super().__init__(heading or self.heading)
        self.setToolTip(self.tip)
        self.fields: dict[str, Field] = {}
        self.kept: dict[str, QComboBox] = {}
        self._quiet = 0
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(6, 4, 6, 4)
        self.column.setSpacing(4)
        self._form = QFormLayout()
        self._form.setVerticalSpacing(3)
        self._form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        self._form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._form.setContentsMargins(0, 0, 0, 0)
        self.column.addLayout(self._form)

    def add(self, label: str, field: QWidget) -> Row:
        self._form.addRow(label, field)
        return Row(self._form, field)

    def tell(self, *boxes: QWidget) -> None:
        """An edit of any of these fires `changed`."""
        for box in boxes:
            edited(box).connect(self._edited)

    def _edited(self, *_) -> None:
        if not self._quiet:
            self.changed.emit()

    @contextmanager
    def quietly(self):
        """What is shown meanwhile is no edit."""
        self._quiet += 1
        try:
            yield
        finally:
            self._quiet -= 1

    def options(self) -> dict[str, Any]:
        return {name: field.read() for name, field in self.fields.items()}

    def show_options(self, options: WalkOptions) -> None:
        with self.quietly():
            for name, field in self.fields.items():
                field.show(getattr(options, name))

    def save(self, settings: QSettings) -> None:
        for key, box in self.kept.items():
            if box.currentData() is not None:
                settings.setValue(key, box.currentData())

    def restore(self, settings: QSettings) -> None:
        with self.quietly():
            for key, box in self.kept.items():
                restore_combo(box, settings.value(key))

    def refresh(self, mixing: bool, free: bool) -> None:
        """Show the controls that apply: is the walk one that mixes parts, is it free (not a song walk)?"""


def refill(box: PickerCombo, items, key: str) -> None:
    """Other `items` (data, name) in a list, which keeps its choice, or else takes the one saved; no edit."""
    keep = box.currentData()
    if keep is None:
        keep = QSettings().value(f"{SETTINGS}/{key}")
    box.blockSignals(True)
    box.clear()
    for data, name in items:
        box.add(name, data)
    if box.count():
        choose(box, None if keep is None else int(keep))
    box.blockSignals(False)


# --- the groups ----------------------------------------------------------------------------------


class SongsGroup(Group):
    heading = "Songs"
    tip = "Where the walk goes: the space it is judged in and the songs it may use"

    def __init__(self, state: AppState):
        super().__init__()
        self.chooser = SpacePool(state, SETTINGS, "the walk", self)
        self.space, self.pool = self.chooser.space, self.chooser.pool
        self.other_songs = tick("Other songs only", "Never jump within the song playing (nor to another version of it)")
        self.fields = {"other_songs": ticked(self.other_songs)}
        self.add("Space:", self.space)
        self.add("Songs:", self.pool)
        self._form.addRow(self.other_songs)
        self.other_songs_row = Row(self._form, self.other_songs)
        self.tell(self.other_songs)

    def refresh(self, mixing: bool, free: bool) -> None:
        self.other_songs_row.setVisible(not mixing)


class RouteGroup(Group):
    """Where the walk starts, passes and ends, and how long it lasts."""

    heading = "Walk"
    tip = "Where it starts, how long it lasts, the waypoints it passes and how it ends"

    def __init__(self):
        super().__init__()
        self.start_from = choice(STARTS, "Where a new walk starts: the moment playing now (in the player, on the decks or in a "
                                 "walk), the focused song's most typical moment, its very beginning (so the walk starts as a song "
                                 "does), or a long stretch of a sound state", tips={"fits": FITS_TIP})
        self.state_box = PickerCombo()
        self.state_box.setToolTip("The sound state a new walk starts in (type to search its name)")
        self.length = choice(LENGTHS, "How long a walk lasts; an endless one is planned on while it plays")
        self.fade = choice(FADES, FADE_TIP)
        self.journey = choice(JOURNEYS, "A journey through the waypoints (in order), jumping through other songs where that joins "
                              "better than going straight there; it ends a little after the last (whatever the length), unless an "
                              "End comes after them")
        self.waypoints = QLabel("none")
        self.waypoints.setToolTip("Ctrl+Shift+click in a 3D view adds a waypoint (the beat clicked, or the one drawn nearest); a "
                                  "journey passes within a few beats of each")
        self.clear = QPushButton("Clear")
        self.clear.setToolTip("Forget the waypoints")
        self.end = choice(ENDS, "Where the walk ends. Anywhere: where its length runs out. At the focused song: it is routed there "
                          "and ends a little after it arrives (whatever the length). End of a song: it walks freely until about "
                          "half a minute before its length (at once if endless), then is routed to the song's last beats and plays "
                          "on to its real end, fade included. A song walk: after its last part, Anywhere fades out; the others are "
                          "routed to the song's end (the chosen song's, else the focused song's, else the start's song's)")
        self.end_song = PickerCombo()
        self.end_song.setToolTip("The song whose end the walk ends with (type to search)")
        self.own = False                    # a song plays a part itself: the walk starts with it
        self._fits = False                  # it was to start where the wishes fit best, when that could not be offered any more
        self.fields = {"mix_fade": chosen(self.fade)}
        self.kept = {"start": self.start_from, "start_state": self.state_box, "length": self.length, "journey": self.journey,
                     "end": self.end, "end_song": self.end_song}
        self.start_row = self.add("Start:", self.start_from)
        self.state_row = self.add("State:", self.state_box)
        self.length_row = self.add("Length:", self.length)
        self.fade_row = self.add("Fade out:", self.fade)
        self.journey_row = self.add("Journey:", self.journey)
        self.waypoints_row = self.add("Waypoints:", row_of(self.waypoints, self.clear))
        self.end_row = self.add("End:", self.end)
        self.end_song_row = self.add("Song:", self.end_song)
        self.tell(*self.kept.values(), self.fade)

    def fill(self, states, songs) -> None:
        """The sound states a walk may start in, and the songs it may end with: (number, name) of each."""
        refill(self.state_box, states, "start_state")
        refill(self.end_song, [(-1, "The focused song"), *songs], "end_song")

    def restore(self, settings: QSettings) -> None:
        saved = settings.value("length")
        try:
            self.offer_length(float(saved or 0))                # (one that is not in the list)
        except (TypeError, ValueError):
            pass
        super().restore(settings)

    def offer_length(self, seconds: float) -> None:
        """A length of its own in the list, that of a song, beside the round ones; the last such one goes."""
        with self.quietly():
            for k in reversed(range(self.length.count())):
                if self.length.itemData(k) not in LENGTHS and self.length.itemData(k) != seconds:
                    self.length.removeItem(k)
            if self.length.findData(seconds) < 0:
                self.length.insertItem(sum(s < seconds for s in LENGTHS), clock(seconds + 0.5), seconds)

    def offer_fits(self, on: bool) -> None:
        """Whether it can start where the wishes fit best: only a patchwork goes by any."""
        at = self.start_from.findData("fits")
        if on == (at >= 0):
            return
        with self.quietly():
            if on:
                self.start_from.addItem(STARTS["fits"], "fits")
                self.start_from.setItemData(self.start_from.count() - 1, FITS_TIP, Qt.ItemDataRole.ToolTipRole)
                if self._fits and self.start_from.currentData() == "now":
                    choose(self.start_from, "fits")
            else:
                self._fits = self.start_from.currentData() == "fits"
                self.start_from.removeItem(at)
                if self._fits:
                    choose(self.start_from, "now")

    def be_like(self, seconds: float, fade: int) -> None:
        """As a song: as long, fading out for so many bars, and starting where what it does is met best."""
        self.offer_length(seconds)
        with self.quietly():
            for box, value in ((self.length, seconds), (self.fade, fade), (self.start_from, "fits")):
                choose(box, value)
        self.changed.emit()

    def show_waypoints(self, n: int) -> None:
        self.waypoints.setText(str(n) if n else "none")

    def refresh(self, mixing: bool, free: bool) -> None:
        self.start_row.setVisible(not self.own)
        self.state_row.setVisible(not self.own and self.start_from.currentData() == "state")
        self.length_row.setVisible(free or mixing)              # (a song walk's form sets it)
        self.fade_row.setVisible(mixing and bool(self.length.currentData()))
        self.journey_row.setVisible(free and not mixing)
        self.waypoints_row.setVisible(not mixing)               # (a song walk may have its anchor there)
        self.clear.setEnabled(self.waypoints.text() != "none")
        self.end_row.setVisible(not mixing)
        self.end_song_row.setVisible(not mixing and self.end.currentData() == "song_end")


class PartsGroup(Group):
    """Who plays is a choice by name (`lanes.BANDS`), or one's own, ticked in a form that remembers it. It shows in a
    patchwork, once instruments of the walk's songs have been separated; until then the four parts play, whatever was chosen."""

    heading = "Parts"
    tip = "The drums, bass, voice and rest of different songs together, for songs separated into parts"
    mixed = Signal()        # mixing was chosen, or another way of it, or none (`changed`: how it is done)
    said = Signal(str)

    def __init__(self):
        super().__init__()
        self.mix = choice(MIXES, "Mix the parts of different songs: " + "; ".join(
            f"{MIXES[k]}: {MIX_TIPS[k][0].lower() + MIX_TIPS[k][1:]}" for k in ("patchwork", "handover"))
            + ". For songs separated into parts whose bars have four beats. The options that only walks of whole songs have are hidden "
            "meanwhile", tips=MIX_TIPS)
        self.who = choice(WHO, "Who carries the harmony (the chords under the tune) and who the tune: the parts of the songs, or their "
                               "instruments one by one. Each piece takes whichever fits best. An instrument takes the tune only where it "
                               "leads its own song, and is made as loud as what it stands for", tips=WHO_TIPS)
        self.band = BandForm()
        self.instruments = self.notes = True        # some of the walk's songs have theirs separated, or their notes read
        self.songs_with: dict[str, int] = {}        # how many of the walk's songs have each instrument
        self.own = ""                       # what the song is called that plays a part itself, if one does: the walk has its beats
        self._own = False                   # the form holds a choice of one's own, not the last by name
        self.keys = number(0, 3, "How far a piece may be moved up or down so that its chords agree with what sounds. More finds "
                           "better matches, but changes the colour of a voice. The drums are never moved", suffix=" semitones",
                           zero="not at all")
        self.stretch = number(1, 50, "How much faster or slower than in its song a piece may be played, to follow the walk's tempo; and "
                                     "how far the tempo may step when it passes to another song. Songs that sound together must "
                                     "share one beat, so it cannot be nothing: the less, the fewer songs fit",
                              suffix=" %")
        self.tempo = choice(TEMPOS, "The songs that sound together share one beat: that of the song that carries the harmony, or a "
                                    "steady one", tips=TEMPO_TIPS)
        self.bpm = number(40, 240, "The walk's tempo, in beats per minute", suffix=" BPM", value=120)
        self.alike = percent(ALIKE_TIP)
        self.few = percent(FEW_TIP)
        self.finish = tick("Notes finish", FINISH_TIP, on=True)
        self.note = QLabel(MIXED)
        self.note.setWordWrap(True)
        self.fields = {"mix": chosen(self.mix), "mix_keys": as_is(self.keys), "mix_stretch": share(self.stretch), "mix_alike": share(self.alike),
                       "mix_few": share(self.few), "mix_finish": ticked(self.finish),
                       "mix_steady": Field(lambda: self.tempo.currentData() != "harmony",
                                           lambda steady: choose(self.tempo, "start" if steady else "harmony")),
                       "mix_beat": Field(lambda: 60.0 / self.bpm.value() if self.sets_tempo() else 0.0, self._show_beat),   # (after it)
                       # (shown together, by `_show_band`)
                       **{option: Field(lambda option=option: self._playing()[option], lambda _v: None) for option in OWN_PARTS}}
        self.kept = {"who": self.who}
        self.add("Mix parts:", self.mix)
        self.who_row = self.add("Who plays:", self.who)
        self._form.addRow(self.band)
        self.band_row = Row(self._form, self.band)
        self.tempo_row = self.add("Tempo:", row_of(self.tempo, self.bpm))
        self.rows = [self.add("Stretch by:", self.stretch), self.add("Change key by:", self.keys), self.add("Alike sounds:", self.alike)]
        self.few_row = self.add("Few songs:", self.few)
        self._form.addRow(self.finish)
        self.finish_row = Row(self._form, self.finish)
        self._form.addRow(self.note)
        self.rows.append(Row(self._form, self.note))
        self.who.currentIndexChanged.connect(self._on_who)      # (before `changed` is sent)
        self.band.changed.connect(self._on_tick)
        self.band.said.connect(self.said)
        self.tell(self.who, self.band, self.tempo, self.bpm, self.keys, self.stretch, self.alike, self.few, self.finish)
        self.tempo.currentIndexChanged.connect(lambda _i: self.bpm.setVisible(self.sets_tempo()))
        self.bpm.setVisible(False)
        self.mix.currentIndexChanged.connect(lambda _i: self._quiet or self.mixed.emit())

    def mixing(self) -> bool:
        return self.mix.currentData() != "off"

    def sets_tempo(self) -> bool:
        return self.tempo.currentData() == "set"

    def _show_beat(self, beat: float) -> None:
        if beat > 0 and self.tempo.currentData() != "harmony":
            choose(self.tempo, "set")
            self.bpm.setValue(int(round(60.0 / beat)))

    # --- who plays ---

    def chosen_band(self) -> dict[str, str]:
        return BANDS.get(self.who.currentData()) or self.band.band()

    def _playing(self) -> dict[str, str]:
        return self.chosen_band() if self.instruments else OWN_PARTS

    def _on_who(self) -> None:
        """A choice by name is where one's own starts from, until there is one."""
        if self.who.currentData() != "own" and not self._own:
            self.band.show_band(self.chosen_band())

    def _on_tick(self) -> None:
        self._own = True

    def _show_band(self, band: dict[str, str]) -> None:
        """The name of this choice; without one, or if it is the one ticked, the form."""
        if self.who.currentData() == "own" and self.band.band() == band:
            return
        name = next((name for name, options in BANDS.items() if options == band), "own")
        if name == "own":
            self.band.show_band(band)
            self._own = True
        choose(self.who, name)

    def know_instruments(self, songs: Mapping[str, int]) -> None:
        """How many of the walk's songs have each instrument."""
        self.instruments, self.songs_with = any(songs.values()), dict(songs)
        self.band.count(songs)

    def know_notes(self, songs: int) -> None:
        """In how many of the walk's songs Dettato has read the notes."""
        self.notes = songs > 0

    def show_options(self, options: WalkOptions) -> None:
        super().show_options(options)
        with self.quietly():
            self._show_band(band_in(options))

    def save(self, settings: QSettings) -> None:
        """Who plays as it was chosen, also while no song has instruments; and one's own choice while another is made."""
        super().save(settings)
        for option, names in self.chosen_band().items():
            settings.setValue(option, names)
        if self._own:
            for option, names in self.band.band().items():
                settings.setValue(f"own_{option}", names)

    def restore(self, settings: QSettings) -> None:
        super().restore(settings)
        own = {option: settings.value(f"own_{option}") for option in OWN_PARTS}
        self._own = all(isinstance(names, str) for names in own.values())
        self.band.show_band(own if self._own else self.chosen_band())

    def refresh(self, mixing: bool, free: bool) -> None:
        for row in self.rows:
            row.setVisible(mixing)
        self.tempo_row.setVisible(mixing and not self.own)
        self.note.setText(MIXED + (OWN.format(self.own) if self.own else ""))
        patchwork = self.mix.currentData() == "patchwork"
        self.few_row.setVisible(patchwork)
        self.finish_row.setVisible(patchwork and self.notes)
        asked = self.instruments and patchwork
        self.who_row.setVisible(asked)
        self.band_row.setVisible(asked and self.who.currentData() == "own")


class FormGroup(Group):
    """The form of a song walk; `said`: what is wrong with the typed one."""

    heading = "Form"
    tip = "A song walk: parts that come back, as songs have (or a free walk)"
    whole_songs = True
    said = Signal(str)

    def __init__(self):
        super().__init__()
        self.which = choice(FORMS, "A song walk: parts that come back, as in a song. Each part is the walk going on the first time; "
                            "after, it replays what it played, joined at the best cut. Free walk: no form. From the start's song: "
                            "the form of the song the walk starts in. Custom: typed. The form sets the length; the Palette is "
                            "turned on with it", tips=NAMED_FORMS)
        self.text = QLineEdit()
        self.text.setMinimumWidth(180)
        self.text.setToolTip("Parts as letters (A B A C: the same letter, the same part), x for whichever earlier part joins best. "
                             "After a letter, its length in beats (32 by default) and a tempo: @96 (BPM), @-10% (relative to the "
                             "song's), @>80 (a gradual change over the part). Example: A32 B24 x x C16@>90 x")
        self.kept = {"form": self.which}
        self.add("Form:", self.which)
        self.text_row = self.add("Parts:", self.text)
        self.which.currentIndexChanged.connect(self._on_which)
        self.text.textEdited.connect(self._on_text)

    def free(self) -> bool:
        return self.which.currentData() == "free"

    def form(self):
        """None (a free walk), a Form, "structure", or why the typed form cannot be read."""
        which = self.which.currentData()
        if which in ("free", "structure"):
            return None if which == "free" else which
        try:
            return parse_form(NAMED_FORMS.get(which, self.text.text()))
        except ValueError as exc:
            return f"The form cannot be read: {exc}."

    def show_form(self, form) -> None:
        """A song walk's form (a loaded recipe's): a named one, or typed."""
        named = next((k for k, v in NAMED_FORMS.items() if parse_form(v) == form), None)
        with self.quietly():
            choose(self.which, named or "custom")
        self.text.setText(NAMED_FORMS[named] if named else form.text)
        if not named:
            self._keep_text()
        self.check()

    def restore(self, settings: QSettings) -> None:
        super().restore(settings)
        self._fill_text()

    def _fill_text(self) -> None:
        """The parts of the form chosen (of the start's song's own, not known yet, none)."""
        self.text.setText(NAMED_FORMS.get(self.which.currentData(), self._kept_text()))

    def _kept_text(self) -> str:
        return QSettings().value(f"{SETTINGS}/custom_form", DEFAULT_CUSTOM)

    def _keep_text(self) -> None:
        QSettings().setValue(f"{SETTINGS}/custom_form", self.text.text())

    def _on_which(self) -> None:
        if self._quiet:
            return
        if self.which.currentData() in (*NAMED_FORMS, "custom"):
            self._fill_text()
        self.check()
        self.changed.emit()

    def _on_text(self, _text: str = "") -> None:
        if self.which.currentData() == "custom":
            self._keep_text()
        self.check()

    def check(self) -> str:
        """The typed form's error (shown in red, and said), or ""."""
        error = ""
        if self.which.currentData() == "custom":
            try:
                parse_form(self.text.text())
            except ValueError as exc:
                error = str(exc)
        self.text.setStyleSheet("color: #c03030;" if error else "")
        if error:
            self.said.emit(f"The form: {error}.")
        return error

    def refresh(self, mixing: bool, free: bool) -> None:
        self.text_row.setVisible(self.which.currentData() not in ("free", "structure"))
        self.text.setReadOnly(self.which.currentData() != "custom")


class PiecesGroup(Group):
    """How the walk is cut and joined. Walks that mix parts have a length of pieces of their own (`other_piece` is that of the
    walks not chosen now)."""

    heading = "Pieces"
    tip = "How the walk is cut and joined (what presets set)"
    preset_chosen = Signal(str)

    def __init__(self):
        super().__init__()
        self.other_piece, self.mixing = MIX_PIECE, False
        self.preset = choice({**{name: name for name in PRESETS}, CUSTOM: CUSTOM},
                             "Useful combinations of the options; changing an option makes it Custom", tips=PRESET_TIPS)
        self.piece = QDoubleSpinBox(minimum=0.25, maximum=60.0, singleStep=0.25, decimals=2, suffix=" s")
        self.beats = number(BAR, MOST_BEATS, step=BAR, suffix=" beats", value=MIX_BEATS)
        self.unit = choice({"s": "in seconds", "beats": "in beats"}, UNIT_TIP)
        self.length_row = row_of(self.piece, self.beats, self.unit)
        self.fit = choice(FITS, "How long the pieces of each lane are", tips=FITS_TIPS)
        self.patchwork = False          # is the walk one?
        self.regularity = percent("How much pieces keep to the length: lengths away from it cost (at 100 %, half or twice the length "
                                  "costs as much as a typical jump)")
        self.look_back = number(0, 16, "Smoothness: the beats just played are compared with what precedes each candidate in its own "
                                "song", suffix=" beats")
        self.look_ahead = number(1, 16, "Continuation: what would have come next in the song being left is compared with each "
                                 "candidate and its following beats", suffix=" beats")
        self.variety = number(1, 20, "Pick among the best N jumps, weighted towards the best (1: always the best)")
        self.seed = number(0, 9999, "Another seed, another walk (with variety above 1); the same seed gives the same walk")
        new_seed = QPushButton("New")
        new_seed.setToolTip("A new seed: another walk")
        new_seed.clicked.connect(lambda: self.seed.setValue((self.seed.value() + 1) % 10000))
        self.seed_row = row_of(self.seed, new_seed)
        self.no_repeat = number(0, 50, "A song is not jumped to again within this many pieces (the song playing counts: with this "
                                "on, the walk never jumps within it)", suffix=" pieces")
        self.plan_ahead = choice({0: "off", 2: "2 pieces", 3: "3 pieces"},
                                 "Before each jump, try the best few on copies of the walk this many pieces on, and take the first "
                                 "move of the best route: smoother joins, about five times the planning (2 pieces), more for 3")
        self.fields = {"piece": as_is(self.piece), "mix_beats": Field(lambda: self.beats.value() if self.in_beats() else 0, self._show_beats),
                       "mix_fit": chosen(self.fit), "regularity": share(self.regularity), "look_back": as_is(self.look_back),
                       "look_ahead": as_is(self.look_ahead), "variety": as_is(self.variety), "seed": as_is(self.seed),
                       "no_repeat": as_is(self.no_repeat), "plan_ahead": chosen(self.plan_ahead)}
        cuts, jumps = Group("Cuts"), Group("Jumps")
        rows = {self.preset: self.add("Preset:", self.preset)}
        for group in (cuts, jumps):
            self.column.addWidget(group)
        for group, label, field in ((cuts, "Length:", self.length_row), (cuts, "Pieces:", self.fit), (cuts, "Regularity:", self.regularity),
                                    (jumps, "Look back:", self.look_back), (jumps, "Look ahead:", self.look_ahead),
                                    (jumps, "Variety:", self.variety), (jumps, "Seed:", self.seed_row),
                                    (jumps, "No repeats:", self.no_repeat), (jumps, "Plan ahead:", self.plan_ahead)):
            rows[field] = group.add(label, field)
        self.whole_songs_rows = [rows[w] for w in (self.preset, self.regularity, self.look_back, self.look_ahead, self.plan_ahead)]
        self.drawn_row, self.fit_row = rows[self.seed_row], rows[self.fit]
        self.tell(self.piece, self.beats, self.unit, self.fit, self.regularity, self.look_back, self.look_ahead, self.variety, self.seed, self.no_repeat,
                  self.plan_ahead)

        self.preset.currentIndexChanged.connect(self._on_preset)

    def in_beats(self) -> bool:
        return self.unit.currentData() == "beats"

    def _show_beats(self, option: object) -> None:
        """An option's length in beats; none (0) if it is in seconds."""
        beats = int(str(option))
        choose(self.unit, "beats" if beats else "s")
        if beats:
            self.beats.setValue(beats)

    def _on_preset(self) -> None:
        if not self._quiet and self.preset.currentData() != CUSTOM:
            self.preset_chosen.emit(self.preset.currentData())

    def show_preset(self, name: str) -> None:
        with self.quietly():
            choose(self.preset, name)

    def set_mixing(self, mixing: bool) -> None:
        """Walks that mix parts, or the others: the length of the pieces of each."""
        if mixing != self.mixing:
            with self.quietly():
                piece, self.other_piece, self.mixing = self.other_piece, self.piece.value(), mixing
                self.piece.setValue(piece)

    def save(self, settings: QSettings) -> None:
        super().save(settings)
        settings.setValue("other_piece", self.other_piece)
        settings.setValue("in_beats", self.beats.value())
        settings.setValue("preset", self.preset.currentData())

    def restore(self, settings: QSettings) -> None:
        super().restore(settings)
        try:
            self.other_piece = float(settings.value("other_piece", MIX_PIECE))
            with self.quietly():
                self.beats.setValue(int(str(settings.value("in_beats", MIX_BEATS))))
        except (TypeError, ValueError):
            pass

    def refresh(self, mixing: bool, free: bool) -> None:
        for row in self.whole_songs_rows:
            row.setVisible(not mixing)
        self.fit_row.setVisible(mixing and self.patchwork)
        self.unit.setVisible(mixing)
        self.beats.setVisible(mixing and self.in_beats())
        self.piece.setVisible(not (mixing and self.in_beats()))
        tip = PIECE_TIP if not mixing else MIX_PIECE_TIPS["handover" if not self.patchwork else "fit" if self.fit.currentData() else "alike"]
        for box in (self.piece, self.beats):
            box.setToolTip(tip)
        self.drawn_row.setVisible(self.variety.value() > 1)     # (always the best jump: nothing is drawn)


class JudgeGroup(Group):
    """What jumps are judged on: a named score, or weights of one's own. `space_blocks()`: the blocks of the walk's space."""

    heading = "Judge jumps by"
    tip = ("What a jump must keep: the blocks of measures it is judged on, and how much each counts (only their ratios "
           "matter)")
    whole_songs = True

    def __init__(self, space_blocks: Callable[[], tuple[str, ...]] = lambda: BLOCKS):
        super().__init__()
        self.space_blocks = space_blocks
        self.score = choice({name: name for name in (*NAMED_SCORES, CUSTOM)},
                            "Which blocks of measures a jump is judged on: a starting point (Present: as before); changing a weight "
                            "makes it Custom", tips=SCORE_TIPS)
        self.weights = {b: percent(f"How much {LABELS[b].lower()} counts in judging a jump (relative to the others; off: not at "
                                   "all, nor searched)", high=1000) for b in WEIGHTED}
        self.weights[CHORDS].setToolTip("How much it counts that a jump lands on the chord that was due (off: not at all). It needs "
                                        "songs whose chords have been heard (Music menu), or that are separated; any other counts as "
                                        "being on another chord")
        self.fields = {"weights": Field(self._read, self._show)}
        self.add("Score:", self.score)
        for b, box in self.weights.items():
            self.add(f"{LABELS[b]}:", box)
            box.valueChanged.connect(self._on_weight)
        self.score.currentIndexChanged.connect(self._on_score)

    def _read(self):
        """The weights as chosen: none for Present (it follows the walk's space), else the boxes'."""
        if self.score.currentData() == PRESENT:
            return ()
        return as_weights({b: box.value() / 100.0 for b, box in self.weights.items()})

    def _show(self, weights) -> None:
        """An option's weights (none: Present for the walk's space), and the score that has them."""
        with self.quietly():
            self._show_weights(weights or score_weights(PRESENT, self.space_blocks()))
            choose(self.score, self.named() if weights else PRESENT)

    def _show_weights(self, weights) -> None:
        """Into the boxes; blocks not named are off."""
        shown = dict(weights)
        with self.quietly():
            for b, box in self.weights.items():
                box.setValue(int(round(100 * shown.get(b, 0.0))))

    def named(self) -> str:
        """The named score the boxes show, or Custom."""
        space = self.space_blocks()
        for name in NAMED_SCORES:
            w = dict(score_weights(name, space))
            if all(box.value() == int(round(100 * w.get(b, 0.0))) for b, box in self.weights.items()):
                return name
        return CUSTOM

    def another_space(self) -> None:
        """A named score has other weights in another space."""
        if self.score.currentData() not in (CUSTOM, None):
            self._show_weights(score_weights(self.score.currentData(), self.space_blocks()))

    def _on_score(self) -> None:
        if not self._quiet and self.score.currentData() != CUSTOM:
            self.another_space()
            self.changed.emit()

    def _on_weight(self) -> None:
        if not self._quiet:
            with self.quietly():
                choose(self.score, self.named())
            self.changed.emit()

    def save(self, settings: QSettings) -> None:
        """The weights as text, with the score's name."""
        settings.setValue("weights", ",".join(f"{b}:{w:g}" for b, w in self._read()))
        settings.setValue("judge", self.score.currentData())

    def saved(self, settings: QSettings) -> tuple:
        """The weights saved; a named score's, for the space there is now."""
        score = settings.value("judge")
        if score in NAMED_SCORES and score != PRESENT:
            return score_weights(score, self.space_blocks())
        return read_weights(settings.value("weights"))


class SoundGroup(Group):
    heading = "Sound"
    tip = "Tempo, beat and crossfade"
    whole_songs = True

    def __init__(self):
        super().__init__()
        self.tempo = choice({"free": "Free", "stretch": "Stretch"},
                            "Free: every beat at its own length. Stretch: every piece stretched (pitch kept) so its beats last the "
                            "walk's beat (folded by factors of 2)")
        self.bpm = number(0, 300, "Stretch: the walk's tempo (beats per minute); by default the starting song's", suffix=" BPM",
                          zero="the start's")
        self.crossfade = QDoubleSpinBox()
        self.crossfade.setToolTip("Crossfade at each jump")
        self.unit = choice({"ms": "ms", "beats": "beats"}, "In milliseconds, or in beats of the walk")
        self.crossfade_row = row_of(self.crossfade, self.unit)
        self._set_range()
        # The two options of the crossfade share a control: its unit says which of them counts.
        self.fields = {
            "tempo": chosen(self.tempo),
            "beat": Field(lambda: 60.0 / self.bpm.value() if self.bpm.value() else 0.0,
                          lambda v: self.bpm.setValue(int(round(60.0 / v)) if v > 0 else 0)),
            "crossfade": Field(lambda: 0.04 if self.in_beats() else self.crossfade.value() / 1000.0,
                               lambda v: self._show_crossfade("ms", v * 1000.0)),
            "crossfade_beats": Field(lambda: self.crossfade.value() if self.in_beats() else 0.0,
                                     lambda v: self._show_crossfade("beats", v) if v > 0 else None)}
        self.add("Tempo:", self.tempo)
        self.bpm_row = self.add("Beat:", self.bpm)
        self.add("Crossfade:", self.crossfade_row)
        self.tell(self.tempo, self.bpm, self.crossfade)
        self.unit.currentIndexChanged.connect(self._on_unit)

    def in_beats(self) -> bool:
        return self.unit.currentData() == "beats"

    def _set_range(self) -> None:
        beats = self.in_beats()
        self.crossfade.setRange(*((0.05, 4.0) if beats else (1.0, 1000.0)))
        self.crossfade.setDecimals(2 if beats else 0)
        self.crossfade.setSingleStep(0.25 if beats else 5.0)

    def _show_crossfade(self, unit: str, value: float) -> None:
        with self.quietly():
            choose(self.unit, unit)
            self._set_range()
            self.crossfade.setValue(value)

    def _on_unit(self) -> None:
        if not self._quiet:
            self._show_crossfade(self.unit.currentData(), 1.0 if self.in_beats() else 40.0)
            self.changed.emit()

    def refresh(self, mixing: bool, free: bool) -> None:
        self.bpm_row.setVisible(self.tempo.currentData() == "stretch")


class SteeringGroup(Group):
    heading = "Steering"
    tip = "Momentum, key, bar, singers, quiet landings, palette and anchor: what weighs each jump"
    whole_songs = True

    def __init__(self):
        super().__init__()
        self.momentum = percent("Prefer jumps that carry on in the direction the walk has been heading in the space, so it travels "
                                "rather than circles")
        self.key = percent(KEY_TIP, step=25)
        self.bar = percent(BAR_TIP, step=25)
        self.singers = percent(SINGERS_TIP, step=25)
        self.quiet = percent("Avoid landing where the music is far quieter than at the start (more than the 12 dB the walk's gain "
                             "can make up); off: quiet passages come as they are", step=25)
        self.palette_box = percent("Keep the walk to a song's few sounds: once it has played the palette's size in sound states, "
                                   "jumps into states it has not played cost more, so it sounds like one piece rather than a medley "
                                   "(it still draws on many songs)")
        self.palette_size = number(0, 256, "Sound states the walk plays freely before new ones cost; auto: as many as this space's "
                                   "songs play (their median)", zero="auto")
        self.anchor = percent("Prefer jumps near the anchor, so the walk does not drift away for good")
        self.anchor_to = choice(ANCHORS, "What the anchor pulls towards: the song the walk starts in, the focused song, a sound "
                                "state, or the waypoints (Ctrl+Shift+click in a 3D view)")
        self.anchor_state = PickerCombo()
        self.anchor_state.setToolTip("The sound state the anchor pulls towards (type to search its name)")
        self.fields = {"momentum": share(self.momentum), "key": share(self.key), "bar": share(self.bar), "singers": share(self.singers),
                       "quiet": share(self.quiet),
                       "palette": share(self.palette_box), "palette_size": as_is(self.palette_size), "anchor": share(self.anchor)}
        self.kept = {"anchor_to": self.anchor_to, "anchor_state": self.anchor_state}
        for label, box in (("Momentum:", self.momentum), ("Key:", self.key), ("Bar:", self.bar), ("Singers finish:", self.singers),
                           ("Quiet landings:", self.quiet)):
            self.add(label, box)
        palette, anchor = Group("Palette"), Group("Anchor")
        for group in (palette, anchor):
            self.column.addWidget(group)
        palette.add("Strength:", self.palette_box)
        self.palette_size_row = palette.add("Size:", self.palette_size)
        anchor.add("Strength:", self.anchor)
        self.anchor_to_row = anchor.add("To:", self.anchor_to)
        self.anchor_state_row = anchor.add("State:", self.anchor_state)
        self.tell(self.momentum, self.key, self.bar, self.singers, self.quiet, self.palette_box, self.palette_size, self.anchor,
                  self.anchor_to, self.anchor_state)

    def fill(self, states, keys: bool, played: int | None) -> None:
        """The space's sound states (number, name), whether its keys are known, and how many states its songs play."""
        refill(self.anchor_state, states, "anchor_state")
        self.key.setEnabled(keys)
        self.key.setToolTip(KEY_TIP if keys else KEY_TIP + NO_KEYS)
        self.palette_size.setSpecialValueText("auto" if played is None else f"auto ({played})")

    def know_singers(self, known: bool) -> None:
        """Whether any of the space's songs has been separated into parts."""
        self.singers.setEnabled(known)
        self.singers.setToolTip(SINGERS_TIP if known else SINGERS_TIP + NO_SINGERS)

    def refresh(self, mixing: bool, free: bool) -> None:
        self.palette_size_row.setVisible(self.palette_box.value() > 0)
        self.anchor_to_row.setVisible(self.anchor.value() > 0)
        self.anchor_state_row.setVisible(self.anchor.value() > 0 and self.anchor_to.currentData() == "state")


# --- all of them ---------------------------------------------------------------------------------


def preset_of(o: WalkOptions) -> str:
    """The preset these options are (the options presets leave alone aside), or Custom."""
    d = WalkOptions()
    o = dataclasses.replace(o, **{name: getattr(d, name) for name in NOT_OF_PRESETS})
    return next((n for n, p in PRESETS.items() if p == o), CUSTOM)


def read_weights(text) -> tuple:
    """Weights saved as text ("harmony:1,timbre:0.5"); none (Present) if empty or unreadable."""
    try:
        pairs = [item.split(":") for item in str(text or "").split(",") if item]
        return as_weights({k: float(v) for k, v in pairs})
    except (TypeError, ValueError):
        return ()


class WalkControls(QWidget):
    changed = Signal()          # an edit by hand (it is saved already), or a recipe's options
    said = Signal(str)          # something to tell, after `changed`

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._own = ""              # what the song is called that would play a part of a patchwork itself
        self.songs, self.route, self.parts, self.form = SongsGroup(state), RouteGroup(), PartsGroup(), FormGroup()
        self.pieces, self.judge = PiecesGroup(), JudgeGroup(self.space_blocks)
        self.sound, self.steering = SoundGroup(), SteeringGroup()
        self.groups: dict[str, Group] = {g.heading: g for g in (self.songs, self.route, self.parts, self.form, self.pieces, self.judge,
                                                              self.sound, self.steering)}
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        for group in self.groups.values():
            column.addWidget(group)
        column.addStretch(1)
        self.restore()
        self._fill()
        self._connect()

    def _connect(self) -> None:
        for group in (self.songs, self.route, self.parts, self.pieces, self.judge, self.sound, self.steering):
            group.changed.connect(self._on_edit)
        self.parts.mixed.connect(self._on_mixed)
        self.parts.said.connect(self.said)
        self.form.changed.connect(self._on_form)
        self.form.said.connect(self.said)
        self.pieces.preset_chosen.connect(self._on_preset)
        self.songs.chooser.changed.connect(self._on_space)
        self.route.clear.clicked.connect(self.state.clear_waypoints)
        self.state.waypointsChanged.connect(self._on_waypoints)
        for changed in (self.state.partsChanged, self.state.notesHeard):
            changed.connect(self._ask_who_there_is)

    # --- the options ---

    def options(self) -> WalkOptions:
        return WalkOptions(**{name: value for group in self.groups.values() for name, value in group.options().items()})

    def show_options(self, o: WalkOptions) -> None:
        self.pieces.set_mixing(o.mix != "off")
        for group in self.groups.values():
            group.show_options(o)
        self.refresh()

    def load(self, o: WalkOptions, form=None) -> None:
        """The options of a recipe, and its form if it is a song walk's."""
        self.show_options(o)
        if form is not None:
            self.form.show_form(form)
        self._on_edit()

    def space_blocks(self) -> tuple[str, ...]:
        emb = self.songs.chooser.embedding()
        return self.state.project.walk_space(emb, self.state.sel) if emb is not None else BLOCKS

    def know_own(self, title: str) -> None:
        """The song that is to play a part of a patchwork itself, "" if none: the walk has its start and its beats, whatever is chosen here."""
        self._own = title
        self.refresh()

    def refresh(self) -> None:
        """Every group shows what applies, and the preset the options are."""
        patchwork = self.parts.mix.currentData() == "patchwork"
        self.route.offer_fits(patchwork)
        self.parts.own = self._own if patchwork else ""
        self.route.own, self.pieces.patchwork = bool(self.parts.own), patchwork
        for group in self.groups.values():
            group.refresh(self.parts.mixing(), self.form.free())
            group.setVisible(not (group.whole_songs and self.parts.mixing()))
        self.pieces.show_preset(preset_of(self.options()))

    # --- edits ---

    def _on_edit(self) -> None:
        self.refresh()
        self.save()
        self.changed.emit()

    def _on_preset(self, name: str) -> None:
        """A preset's options, but for those it leaves alone (`NOT_OF_PRESETS`)."""
        now = self.options()
        self.show_options(dataclasses.replace(PRESETS[name], **{n: getattr(now, n) for n in NOT_OF_PRESETS}))
        self._on_edit()

    def _on_mixed(self) -> None:
        self.pieces.set_mixing(self.parts.mixing())
        self._on_edit()
        if self.parts.mixing():
            self.said.emit(f"{self.parts.mix.currentText()}: New walk starts one." if self.state.project.parts.ids()
                           else NOT_SEPARATED)

    def _on_form(self) -> None:
        """A song walk turns the palette on."""
        note = ""
        if not self.form.free() and self.steering.palette_box.value() == 0:
            with self.steering.quietly():
                self.steering.palette_box.setValue(100)
            note = " The palette is on (100 %): a song keeps to a few sounds."
        self._on_edit()
        if not self.form.free():
            self.said.emit(f"Song walk: {self.form.which.currentText()}. New walk starts one.{note}")

    def _on_waypoints(self) -> None:
        self.route.show_waypoints(len(self.state.waypoints))
        self.refresh()

    def _on_space(self) -> None:
        self._fill()
        self._on_edit()

    def _fill(self) -> None:
        """What depends on the space and its songs: the lists of states and songs, a named score's weights."""
        chooser = self.songs.chooser
        emb = chooser.embedding()
        info = self.state.state_info(emb) if emb is not None else None
        states = [(int(s), info.name(int(s))) for s in info.order] if info is not None else []
        songs = []
        if emb is not None:
            pool = chooser.playable_ids()
            within = None if pool is None else set(pool)
            songs = sorted(((int(t), self.state.label(int(t))) for t in emb.track_ids if within is None or int(t) in within),
                           key=lambda song: song[1].lower())
        self.route.fill(states, songs)
        self.steering.fill(states, emb is None or getattr(emb, "pitch_classes", None) is not None,
                           song_states(emb) if emb is not None else None)
        self._ask_who_there_is()
        self.judge.another_space()

    def _ask_who_there_is(self) -> None:
        """Which of the space's songs are separated, and the instruments of those the walk may use."""
        emb, pool, store = self.songs.chooser.embedding(), self.songs.chooser.playable_ids(), self.state.project.parts
        apart = set() if emb is None else store.ids() & {int(t) for t in emb.track_ids}
        self.steering.know_singers(bool(apart))
        there = apart if pool is None else apart & {int(t) for t in pool}
        self.parts.know_instruments(players(store, there))
        self.parts.know_notes(len(store.with_played() & there))
        self.parts.refresh(self.parts.mixing(), self.form.free())

    # --- the settings ---

    def save(self) -> None:
        s = QSettings()
        s.beginGroup(SETTINGS)
        for name, value in dataclasses.asdict(self.options()).items():
            if name not in ("weights", "mix_more"):             # (kept by their group, as text)
                s.setValue(name, value)
        for group in self.groups.values():
            group.save(s)
        s.endGroup()

    def restore(self) -> None:
        s = QSettings()
        s.beginGroup(SETTINGS)
        values = {"weights": self.judge.saved(s)}
        for f in dataclasses.fields(WalkOptions):
            v = s.value(f.name)
            if f.name in ("weights", "mix_more") or v is None:
                continue
            try:
                values[f.name] = (v in (True, "true")) if isinstance(f.default, bool) else type(f.default)(v)
            except (TypeError, ValueError):
                pass
        for group in self.groups.values():
            group.restore(s)
        self.pieces.mixing = values.get("mix", "off") != "off"
        self.show_options(dataclasses.replace(PRESETS.get(s.value("preset", "Drift"), WalkOptions()), **values))
        s.endGroup()

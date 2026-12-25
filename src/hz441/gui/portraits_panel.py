"""The Portraits panel: the focused song as a portrait, or the songs of the space as a herbarium.

A portrait (`analysis.portrait`) draws a song round a circle, seven measures in their own visual
channels; the herbarium lays out the portraits of the songs of the current space (all, the checked
ones, an artist or an album) as a grid, in an order (artist and album, year, a measure, a song statistic), so songs, albums and artists compare at
a glance. Every portrait of a space is drawn on the same scale (the space's 5th and 95th
percentiles), so a quiet song looks quiet next to a loud one. Of a song whose instruments were separated there is a second
portrait, of who leads in it (`analysis.lead_portrait`), chosen by *Portrait of*.

A rhythm wheel (`analysis.rhythm_wheel`) folds the focused song on groups of beats (as many as its
rhythm takes to come round, or as chosen), one ring a group, each step as bright as the drums hit there; the herbarium can show groove signatures (each
song's wheel averaged into one curve) instead of portraits, and be ordered by rhythm.

A tapestry (`analysis.tapestry`) weaves the focused song's beats in rows, by parts or in sequence,
coloured by one or more measures; a key path (`analysis.key_path`) draws its harmony as a line inside
the circle of fifths. The herbarium can show tapestries (the first measure chosen, on the space's
scale) or key paths, and be ordered by the key path's focus, spread and wandering (*Harmony*) or by
the tapestry's recurring rows (*Rhythm*).

Portrait and wheel: a click on a beat plays it, a double-click plays on from there (as in the 3D view); on the
portrait's rings, a click plays the part or the phrase, and it alone;
the playhead is marked while the song plays; repeats are drawn as chords once worked out (by the
application's `ChordFinder`, in the background, at the chord options shared with the Song panel). In a
context space they are measured in its source space: a context space places each beat by the states
of the ±w beats around it, so its returns are sections coming back (which the rim shows), not passages
played again. Herbarium: a click focuses a song, a double-click plays it.

While a walk plays with the Walks panel's *Follow the walk* on, the portrait, wheel, tapestry and key
path show the walk's song instead (`AppState.viewed_song`), its playhead where the walk is in it.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QMenu, QMessageBox, QPushButton, QSpinBox,
                               QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from ..analysis import key_path as KP
from ..analysis import portrait as P
from ..analysis import rhythm_wheel as RW
from ..analysis import tapestry as T
from ..analysis.lead import who_leads
from ..analysis.lead_portrait import SMOOTH, LeadPortrait, lead_portrait
from ..analysis.parts import over_beats
from ..analysis.song_stats import STATS
from ..features.part_notes import unread
from .flow_layout import FlowLayout, pair
from .chord_options import ChordForm, ChordsButton
from .lead_view import LeadView, paint_lead
from .persist import remember
from .picker import PickerCombo
from .portrait_view import HerbariumView, PortraitView
from .rhythm_view import COLOURS, WheelView, paint_signature
from .space_pool import SpacePool
from .state import AppState
from .tapestry_view import (KEY_COLOURS, KeyPathView, MeasureChooser, TapestryView, WeaveContext, key_loudness,
                            make_weave, paint_key_path, paint_weave_thumb)

VIEWS = {"portrait": "Portrait", "wheel": "Rhythm wheel", "tapestry": "Tapestry", "keypath": "Key path",
         "herbarium": "Herbarium"}
OF = {"sound": "The sound", "lead": "Who leads"}
NO_INSTRUMENTS = "The instruments of this song have not been separated yet (Music → Separate into parts…)"
NOT_READ = "The notes of its instruments have not been read yet (it is done in the background, once)"
NO_LEADER = "Nobody is known to lead in this song"
LAYOUTS = {"parts": "By parts", "sequential": "Sequential"}
BARS = {0: "Auto", 1: "1 group", 2: "2 groups", 4: "4 groups"}
SCALES = {"song": "Song", "space": "Space"}
PATHS = {"chords": "Chords (8 beats)", "sections": "Sections (32 beats)"}
PICTURES = {"portraits": "Portraits", "grooves": "Grooves", "tapestries": "Tapestries", "keypaths": "Key paths"}
GROUPS = {0: "Auto", **{n: f"{n} beats" for n in RW.GROUPS}}
RIBBONS = {"hairy": "Hairy", "smooth": "Smooth"}
LIBRARY_ORDERS = {"artist": "Artist and album", "year": "Year", "title": "Title", "duration": "Duration"}
PORTRAIT_ORDERS = {"loudness": "Loudness", "brightness": "Brightness", "register": "Register",
                   "clarity": "Key clarity"}
RHYTHM_ORDERS = {"steadiness": "Groove steadiness", "level": "Drum level", "points": "Points a beat",
                 "tempo": "Tempo", "recurring": "Recurring rows"}
HARMONY_ORDERS = {"focus": "Key focus", "spread": "Key spread", "wandering": "Key wandering"}
THUMB_KEY_PATH = 0.9       # a key path's rim in a thumbnail, as a share of its radius (the places outside)
NO_PERCUSSION = "This space has no percussive measures (refit it to draw rhythm wheels)"
SIZES = (80, 200)


def paint_key_thumb(p, picture, cx: float, cy: float, radius: float, colour: str = "parts") -> None:
    """A key path in a herbarium's thumbnail: `picture` is (path, loudness)."""
    paint_key_path(p, picture[0], picture[1], cx, cy, radius * THUMB_KEY_PATH, colour, labels=False)


class PortraitsPanel(QWidget):
    def __init__(self, state: AppState, jobs=None, parent=None):
        super().__init__(parent)
        self.state, self.jobs = state, jobs
        self._scales: P.Scales | None = None
        self._scales_of = None
        self._portraits: dict[tuple, P.Portrait] = {}
        self._rscales: RW.RhythmScales | None = None
        self._rscales_of = None
        self._wheels: dict[tuple, RW.Wheel] = {}
        self._weave_ctx: WeaveContext | None = None
        self._weaves: dict[tuple, object] = {}
        self._paths: dict[tuple, tuple] = {}
        # The tapestry's choices, read from its controls (`_read_tapestry`).
        self.tapestry_keys: list[str] = ["state"]
        self.tapestry_layout = "parts"            # or "sequential"
        self.tapestry_bars = 0                    # groups a row by parts (0: Auto)
        self.tapestry_beats = 16                  # beats a row in sequence
        self.tapestry_scale = "song"
        self.finder = state.chords                # the chord options and chords, shared with the Song panel
        self._track = -1
        self._herbarium_dirty = True

        self.view_box = QComboBox()
        for key, label in VIEWS.items():
            self.view_box.addItem(label, key)
        self.view_box.setToolTip("Portrait: the focused song, large. Rhythm wheel: its rhythm, one ring a group "
                                 "of beats. Tapestry: its beats woven in rows, coloured by any measures. Key "
                                 "path: its harmony as a line in the circle of fifths. Herbarium: the songs of "
                                 "the space, small, in an order")
        remember(self.view_box, "portraits/view")
        self.of_box = QComboBox()
        for key, label in OF.items():
            self.of_box.addItem(label, key)
        self.of_box.setToolTip("The sound: how high, loud, bright and in which key everybody sounds together. Who leads: the tune "
                               "of the singer or the instrument that leads at each moment, each in its own colour; click the ring "
                               "to play a stretch, such as a solo (songs separated into their instruments)")
        remember(self.of_box, "portraits/of")
        self.others = QCheckBox("The others")
        self.others.setToolTip("Draw those who play without leading too, faintly behind")
        remember(self.others, "portraits/others")
        self.ribbon = QComboBox()
        for key, label in RIBBONS.items():
            self.ribbon.addItem(label, key)
        self.ribbon.setToolTip("Hairy: every beat as it is (a leaping melody draws spikes). Smooth: the register's "
                               f"median over {P.SMOOTH_REGISTER} beats and the loudness's mean over "
                               f"{P.SMOOTH_LOUDNESS}, so the ribbon follows the sections; of who leads, their note's median "
                               f"over {SMOOTH} beats")
        remember(self.ribbon, "portraits/ribbon")
        self.group_box = QComboBox()
        for key, label in GROUPS.items():
            self.group_box.addItem(label, key)
        self.group_box.setToolTip("The beats in a group (a ring of the wheel). Auto: the beats the rhythm takes to "
                                  "come round (3, 4, 5 or 7, or 10 or 14 where the beats go twice as fast as "
                                  "the metre), 4 unless another stands out. The wheel's legend shows how alike "
                                  "the beats are at each distance: its peaks are the groups worth trying")
        remember(self.group_box, "portraits/group")
        self.turn_box = QSpinBox()
        self.turn_box.setRange(0, max(RW.GROUPS) - 1)     # then the shown song's group: `_fit_turn`
        self.turn_box.setWrapping(True)
        self.turn_box.setSuffix(" beats")
        self.turn_box.setToolTip("Turn the wheel by whole beats. At 0 the bar's first beat is at twelve o'clock, "
                                 "read from the drums, the harmony and the loudness; the wheel's legend says "
                                 "how sure it is")
        remember(self.turn_box, "portraits/turn")
        self.colour_box = QComboBox()
        for key, label in COLOURS.items():
            self.colour_box.addItem(label, key)
        self.colour_box.setToolTip("Strength: how hard the drums hit, dark to yellow. Parts: the part's colour "
                                   "(as in the Form track), lighter where the drums hit harder")
        remember(self.colour_box, "portraits/colour")
        self.pictures = QComboBox()
        for key, label in PICTURES.items():
            self.pictures.addItem(label, key)
        self.pictures.setToolTip("Portraits; groove signatures (each song's rhythm wheel averaged into one curve "
                                 "round the group of beats); tapestries (the first measure chosen for the "
                                 "tapestry, on the space's scale); or key paths")
        remember(self.pictures, "portraits/pictures")
        self.layout_box = QComboBox()
        for key, label in LAYOUTS.items():
            self.layout_box.addItem(label, key)
        self.layout_box.setToolTip("By parts: rows of whole groups of beats, each part of the form on new rows. "
                                   "Sequential: the beats in reading order, as many a row as you choose (at a "
                                   "repeat's length like stacks on like in vertical stripes; one beat off they lean)")
        remember(self.layout_box, "portraits/layout")
        self.bars_box = QComboBox()
        for key, label in BARS.items():
            self.bars_box.addItem(label, key)
        self.bars_box.setToolTip("Groups of beats a row. Auto: about square")
        remember(self.bars_box, "portraits/bars")
        self.beats_box = QSpinBox()
        self.beats_box.setRange(1, T.MAX_WIDTH)
        self.beats_box.setValue(16)
        self.beats_box.setSuffix(" beats")
        self.beats_box.setToolTip("Beats a row: step one at a time and watch stripes straighten or lean")
        remember(self.beats_box, "portraits/beats")
        self.try_button = QToolButton()
        self.try_button.setText("Try")
        self.try_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.try_button.setMenu(QMenu(self.try_button))
        self.try_button.setToolTip("Row lengths worth trying: the group times 1, 2, 4 and 8, and the song's "
                                   "repeat period")
        self.measures = MeasureChooser("portraits/measures")
        self.scale_box = QComboBox()
        for key, label in SCALES.items():
            self.scale_box.addItem(label, key)
        self.scale_box.setToolTip("Values from the song's 5th to 95th percentile (patterns within it at full "
                                  "contrast), or the space's (so songs compare; the herbarium always uses it)")
        remember(self.scale_box, "portraits/scale")
        self.key_colour = QComboBox()
        for key, label in KEY_COLOURS.items():
            self.key_colour.addItem(label, key)
        self.key_colour.setToolTip("Parts: the part's colour (as in the Form track). Time: dark at the start, "
                                   "bright at the end")
        remember(self.key_colour, "portraits/keycolour")
        self.path_box = QComboBox()
        for key, label in PATHS.items():
            self.path_box.addItem(label, key)
        self.path_box.setToolTip("The pitch classes averaged over 8 beats (the path follows the chords) or 32 "
                                 "(it follows the key at a section's scale)")
        remember(self.path_box, "portraits/path")
        self.legend = QCheckBox("Legend")
        self.legend.setChecked(True)
        self.legend.setToolTip("Which measure each channel shows, and its scale (off: a clean picture)")
        remember(self.legend, "portraits/legend")
        self.chord_form = ChordForm(self.finder)
        self.chords_button = ChordsButton(self.chord_form)
        self.save_button = QPushButton("Save image…")
        self.save_button.setToolTip("Save the portrait as a PNG image or an SVG drawing (by the file's extension)")
        self.order = PickerCombo()
        self.order.setToolTip("The herbarium's order (type to search)")
        for key, label in LIBRARY_ORDERS.items():
            self.order.add(label, key, ("Library",))
        for key, label in PORTRAIT_ORDERS.items():
            self.order.add(f"{label} (median)", key, ("Portrait measures",), label)
        for key, label in RHYTHM_ORDERS.items():
            self.order.add(label, f"rhythm.{key}", ("Rhythm",), label)
        for key, label in HARMONY_ORDERS.items():
            self.order.add(label, f"harmony.{key}", ("Harmony",), label)
        for st in STATS:
            self.order.add(f"{st.label} (song statistic)", f"songstat.{st.key}", ("Song statistics", st.group),
                           st.label)
        remember(self.order, "portraits/order")
        self.size_box = QSpinBox()
        self.size_box.setRange(*SIZES)
        self.size_box.setSingleStep(20)
        self.size_box.setValue(120)
        self.size_box.setSuffix(" px")
        self.size_box.setToolTip("The herbarium's portraits' size")
        remember(self.size_box, "portraits/size")
        # The herbarium's songs: all of the space, the checked ones, an artist or an album (the chooser of
        # Statistics and Walks; its space stays the toolbar's, so the portraits keep one scale).
        self.songs = SpacePool(state, "portraits", "the herbarium", self)
        self.songs.pool.setToolTip("The songs in the herbarium: all songs of the space, the checked ones, an "
                                   "artist or an album (type to search)")

        controls = QWidget()
        row = FlowLayout(controls)
        row.setContentsMargins(4, 4, 4, 2)
        row.addWidget(pair("View:", self.view_box))
        self.of_pair = pair("Portrait of:", self.of_box)
        self.ribbon_pair = pair("Ribbon:", self.ribbon)
        self.group_pair = pair("Group:", self.group_box)
        self.turn_pair = pair("Turn:", self.turn_box)
        self.colour_pair = pair("Colour:", self.colour_box)
        self.pictures_pair = pair("Pictures:", self.pictures)
        self.layout_pair = pair("Layout:", self.layout_box)
        self.bars_pair = pair("Row:", self.bars_box)
        self.beats_pair = pair("Row:", self.beats_box)
        self.measures_pair = pair("Measures:", self.measures)
        self.scale_pair = pair("Scale:", self.scale_box)
        self.key_colour_pair = pair("Colour:", self.key_colour)
        self.path_pair = pair("Path:", self.path_box)
        for w in (self.pictures_pair, self.of_pair, self.ribbon_pair, self.others, self.layout_pair, self.bars_pair, self.beats_pair,
                  self.try_button, self.measures_pair, self.scale_pair, self.group_pair, self.turn_pair,
                  self.colour_pair, self.key_colour_pair, self.path_pair):
            row.addWidget(w)
        self.songs_pair = pair("Songs:", self.songs.pool)
        self.order_pair = pair("Order:", self.order)
        self.size_pair = pair("Size:", self.size_box)
        for w in (self.chords_button, self.legend, self.save_button, self.songs_pair, self.order_pair,
                  self.size_pair):
            row.addWidget(w)

        self.portrait_view = PortraitView()
        self.portrait_view.set_legend(self.legend.isChecked())
        self.portrait_view.chord_options = self.chord_options
        self.lead_view = LeadView()
        self.lead_view.set_legend(self.legend.isChecked())
        self.lead_view.set_others(self.others.isChecked())
        self.wheel_view = WheelView()
        self.wheel_view.set_legend(self.legend.isChecked())
        self.wheel_view.set_colour(self.colour_box.currentData())
        self.tapestry_view = TapestryView()
        self.tapestry_view.set_legend(self.legend.isChecked())
        self.key_view = KeyPathView()
        self.key_view.set_legend(self.legend.isChecked())
        self.key_view.set_colour(self.key_colour.currentData())
        self.herbarium = HerbariumView()
        self.stack = QStackedWidget()
        for v in (self.portrait_view, self.lead_view, self.wheel_view, self.tapestry_view, self.key_view, self.herbarium):
            self.stack.addWidget(v)
        self._read_tapestry()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(controls)
        layout.addWidget(self.stack, 1)

        self.view_box.currentIndexChanged.connect(lambda _i: self._on_view())
        self.of_box.currentIndexChanged.connect(lambda _i: (self._on_view(), self._refill_herbarium()))
        self.others.toggled.connect(self.lead_view.set_others)
        self.ribbon.currentIndexChanged.connect(lambda _i: self._on_ribbon())
        self.legend.toggled.connect(self.portrait_view.set_legend)
        self.legend.toggled.connect(self.lead_view.set_legend)
        self.finder.optionsChanged.connect(self._apply_chord_options)
        self.finder.answered.connect(self._on_answered)
        self.legend.toggled.connect(self.wheel_view.set_legend)
        self.legend.toggled.connect(self.tapestry_view.set_legend)
        self.legend.toggled.connect(self.key_view.set_legend)
        for box in (self.layout_box, self.bars_box, self.scale_box):
            box.currentIndexChanged.connect(lambda _i: self._on_tapestry_controls())
        self.beats_box.valueChanged.connect(lambda _v: self._on_tapestry_controls())
        self.measures.changed.connect(lambda _k: self._on_tapestry_controls())
        self.key_colour.currentIndexChanged.connect(lambda _i: self._on_key_controls())
        self.path_box.currentIndexChanged.connect(lambda _i: self._on_key_controls())
        self.group_box.currentIndexChanged.connect(lambda _i: self._on_wheel_shape())
        self.turn_box.valueChanged.connect(lambda _v: self._on_wheel_shape())
        self.colour_box.currentIndexChanged.connect(lambda _i: self.wheel_view.set_colour(self.colour_box.currentData()))
        self.pictures.currentIndexChanged.connect(lambda _i: (self._on_view(), self._refill_herbarium()))
        self.save_button.clicked.connect(self._save)
        self.order.currentIndexChanged.connect(lambda _i: self._refill_herbarium())
        self.size_box.valueChanged.connect(lambda _v: self._refill_herbarium())
        self.songs.changed.connect(self._refill_herbarium)
        self.portrait_view.beatClicked.connect(
            lambda tid, t, d: self.state.request_excerpts([(tid, t, t + d)]))
        self.portrait_view.beatDoubleClicked.connect(self.state.request_seek)
        self.wheel_view.beatClicked.connect(lambda tid, t, d: self.state.request_excerpts([(tid, t, t + d)]))
        self.wheel_view.beatDoubleClicked.connect(self.state.request_seek)
        for v in (self.lead_view, self.tapestry_view, self.key_view):
            v.beatClicked.connect(lambda tid, t, d: self.state.request_excerpts([(tid, t, t + d)]))
            v.beatDoubleClicked.connect(self.state.request_seek)
        self.herbarium.songClicked.connect(self.state.set_focus)
        self.herbarium.songDoubleClicked.connect(lambda tid: self.state.request_seek(tid, 0.0))
        state.embeddingChanged.connect(lambda _e: self._on_space())
        state.stateColorsChanged.connect(self._on_state_colors)
        state.focusChanged.connect(lambda _t: self._choose())
        state.followChanged.connect(lambda _t: self._choose())
        state.shownChanged.connect(lambda _ids: self._choose())
        state.libraryChanged.connect(lambda: self._refill_herbarium())
        state.partsChanged.connect(self._on_parts)
        state.partNotesRead.connect(self._on_parts)
        state.currentTrackChanged.connect(lambda _t: self._on_playing())
        state.positionChanged.connect(lambda _s: self._move_playhead())
        self._on_view()
        self._on_space()

    # --- helpers ---

    def mode(self) -> str:
        return self.view_box.currentData()

    def smooth(self) -> bool:
        return self.ribbon.currentData() == "smooth"

    def of_lead(self) -> bool:
        """Whether the portraits are of who leads, not of the sound."""
        return self.of_box.currentData() == "lead"

    def scales(self) -> P.Scales | None:
        emb = self.state.embedding
        if emb is None:
            return None
        if self._scales_of is not emb:
            self._scales, self._scales_of = P.scales(emb), emb
            self._portraits.clear()
        return self._scales

    def rscales(self) -> RW.RhythmScales | None:
        emb = self.state.embedding
        if emb is None:
            return None
        if self._rscales_of is not emb:
            self._rscales, self._rscales_of = RW.rhythm_scales(emb), emb
            self._wheels.clear()
        return self._rscales

    def wheel(self, tid: int, group: int | None = -1, turn: int | None = None) -> RW.Wheel | None:
        """The song's rhythm wheel, by default with the Group and Turn chosen (`group` None: auto)."""
        emb, sc = self.state.embedding, self.rscales()
        if emb is None or sc is None or tid < 0 or tid not in emb:
            return None
        group = (self.group_box.currentData() or None) if group == -1 else group
        turn = self.turn_box.value() if turn is None else turn
        key = (tid, group, turn)
        if key not in self._wheels:
            self._wheels[key] = RW.rhythm_wheel(emb, tid, sc, group, turn)
        return self._wheels[key]

    def weave_context(self) -> WeaveContext | None:
        emb = self.state.embedding
        if emb is None:
            return None
        if self._weave_ctx is None or self._weave_ctx.emb is not emb:
            self._weave_ctx = WeaveContext(emb, self.state.state_palette(emb))
            self._weaves.clear()
            self._paths.clear()
        return self._weave_ctx

    def _fold(self, tid: int) -> tuple[int, np.ndarray]:
        """(group, count of the beats) the tapestry folds the song on: the rhythm wheel's with the Group and
        Turn chosen, or 4 from the first beat in a space without percussive measures."""
        w = self.wheel(tid)
        if w is not None:
            return w.group, w.count
        sl = self.state.embedding.rows(tid)
        return 4, np.arange(sl.stop - sl.start)

    def tapestry_of(self, tid: int, keys: list[str] | None = None, scale: str | None = None):
        """The song's tapestry (a `Weave`) with the layout chosen, of `keys` (default: the measures chosen)
        on `scale` (default: the scale chosen)."""
        ctx, emb = self.weave_context(), self.state.embedding
        if ctx is None or tid < 0 or tid not in emb:
            return None
        keys = list(keys or self.tapestry_keys)
        scale = scale or self.tapestry_scale
        sl = emb.rows(tid)
        n = sl.stop - sl.start
        if self.tapestry_layout == "sequential":
            shape: tuple = ("sequential", self.tapestry_beats)
        else:
            shape = ("parts", self.group_box.currentData(), self.turn_box.value(), self.tapestry_bars)
        key = (tid, shape, tuple(keys), scale)
        if key not in self._weaves:
            if shape[0] == "sequential":
                layout = T.sequential(n, shape[1])
            else:
                parts = np.asarray(emb.parts[sl]) if getattr(emb, "parts", None) is not None else None
                layout = T.by_parts(n, parts, *self._fold(tid), self.tapestry_bars)
            self._weaves[key] = make_weave(ctx, tid, layout, keys, scale)
        return self._weaves[key]

    def tapestry_thumb(self, tid: int):
        """The herbarium's tapestry of a song: the first measure chosen, on the space's scale."""
        return self.tapestry_of(tid, self.tapestry_keys[:1], "space")

    def path_smoothing(self) -> int:
        return KP.SMOOTHING[self.path_box.currentData() or "chords"]

    def key_path_of(self, tid: int, smooth: int = KP.SMOOTHING["chords"]) -> tuple | None:
        """(the song's key path, its beats' loudness 0–1 on the portrait's scale)."""
        ctx, emb, sc = self.weave_context(), self.state.embedding, self.scales()
        if ctx is None or sc is None or tid < 0 or tid not in emb:
            return None
        key = (tid, smooth)
        if key not in self._paths:
            self._paths[key] = (KP.key_path(emb, tid, smooth), key_loudness(emb, tid, sc))
        return self._paths[key]

    def portrait(self, tid: int) -> P.Portrait | None:
        emb, sc = self.state.embedding, self.scales()
        if emb is None or sc is None or tid < 0 or tid not in emb:
            return None
        key = (tid, self.smooth())
        if key not in self._portraits:
            self._portraits[key] = P.song_portrait(emb, tid, sc, smooth=self.smooth())
        return self._portraits[key]

    def lead_portrait(self, tid: int) -> LeadPortrait | None:
        """The portrait of who leads in the song (some 20 ms); None if it is not known."""
        emb = self.state.embedding
        if emb is None or tid < 0 or tid not in emb:
            return None
        project, beats = self.state.project, (emb.times[emb.rows(tid)], emb.durations[emb.rows(tid)])
        try:
            lead = who_leads(project.parts, tid, project.cfg, *beats)
        except (OSError, ValueError):           # removed meanwhile, or damaged
            return None
        return None if lead is None else lead_portrait(tid, *beats, lead, self.smooth())

    def _why_no_leader(self, tid: int) -> str:
        parts = self.state.project.parts
        if not parts.exists(tid) or not parts.instruments(tid):
            return NO_INSTRUMENTS
        return NOT_READ if unread(parts, self.state.project.store, [tid]) else NO_LEADER

    def part_levels(self, tid: int) -> np.ndarray | None:
        """(4, beats) how loud each part of the song is, in dB; None if it has not been separated."""
        emb, parts = self.state.embedding, self.state.project.parts
        if emb is None or tid < 0 or tid not in emb or not parts.exists(tid):
            return None
        rows = emb.rows(tid)
        return over_beats(parts.levels(tid), emb.times[rows], emb.durations[rows])

    # --- the portrait ---

    def _on_view(self) -> None:
        mode = self.mode()
        herbarium, wheel = mode == "herbarium", mode == "wheel"
        pictures = self.pictures.currentData()
        grooves = herbarium and pictures == "grooves"
        woven = herbarium and pictures == "tapestries"
        tapestry, keypath = mode == "tapestry", mode == "keypath"
        lead = mode == "portrait" and self.of_lead()
        self.stack.setCurrentWidget({"herbarium": self.herbarium, "wheel": self.wheel_view,
                                     "tapestry": self.tapestry_view, "keypath": self.key_view}
                                    .get(mode, self.lead_view if lead else self.portrait_view))
        for w in (self.legend, self.save_button):
            w.setVisible(not herbarium)
        self.chords_button.setVisible(mode == "portrait" and not lead)
        self.others.setVisible(lead)
        for w in (self.songs_pair, self.order_pair, self.size_pair, self.pictures_pair):
            w.setVisible(herbarium)
        for w in (self.of_pair, self.ribbon_pair):
            w.setVisible(mode == "portrait" or (herbarium and pictures == "portraits"))
        for w in (self.group_pair, self.turn_pair):
            w.setVisible(wheel or grooves or woven or tapestry)
        self.colour_pair.setVisible(wheel)
        weaving = tapestry or woven
        sequential = self.layout_box.currentData() == "sequential"
        for w in (self.layout_pair, self.measures_pair):
            w.setVisible(weaving)
        self.bars_pair.setVisible(weaving and not sequential)
        self.beats_pair.setVisible(weaving and sequential)
        self.try_button.setVisible(tapestry and sequential)
        self.scale_pair.setVisible(tapestry)
        paths = herbarium and pictures == "keypaths"
        self.key_colour_pair.setVisible(keypath or paths)
        self.path_pair.setVisible(keypath or paths)
        if tapestry:
            self._show_tapestry()
        elif keypath:
            self._show_key_path()
        elif lead:
            self._show_lead()
        if herbarium and self._herbarium_dirty:
            self._refill_herbarium()

    def _on_ribbon(self) -> None:
        self._track = -1
        self._choose()
        self._refill_herbarium()

    def _on_wheel_shape(self) -> None:
        self._show_wheel()
        if self.mode() == "tapestry":
            self._show_tapestry()
        if self.pictures.currentData() in ("grooves", "tapestries"):
            self._refill_herbarium()

    def _show_wheel(self) -> None:
        tid, emb = self._track, self.state.embedding
        w = self.wheel(tid)
        if w is not None:
            self._fit_turn(w.group)
            self.wheel_view.set_wheel(w, self.rscales(), self.state.label(tid))
        else:
            msg = ("No space loaded" if emb is None else NO_PERCUSSION if self.rscales() is None
                   else "No song: click one in Songs")
            self.wheel_view.set_wheel(None, None, message=msg)

    def _fit_turn(self, group: int) -> None:
        """Turn goes once round the shown song's group; a turn past it is the same wheel as what is left."""
        turn = self.turn_box.value() % group
        self.turn_box.blockSignals(True)
        self.turn_box.setRange(0, group - 1)
        self.turn_box.setValue(turn)
        self.turn_box.blockSignals(False)

    def _on_state_colors(self) -> None:
        """Tapestries are woven in the states' colours: woven again."""
        self._weave_ctx = None
        self._weaves.clear()
        if self.mode() == "tapestry":
            self._show_tapestry()
        self._refill_herbarium()

    def _on_parts(self) -> None:
        """Songs were separated, their parts removed or their notes read."""
        self.portrait_view.set_lanes(self.part_levels(self._track))
        if self.of_lead():
            if self.mode() == "portrait":
                self._show_lead()
            self._refill_herbarium()

    def _show_lead(self) -> None:
        tid, emb = self._track, self.state.embedding
        pt = self.lead_portrait(tid)
        if pt is not None:
            self.lead_view.set_lead(pt, self.state.label(tid))
        else:
            self.lead_view.set_lead(None, message="No space loaded" if emb is None else "No song: click one in Songs"
                                    if tid < 0 or tid not in emb else self._why_no_leader(tid))

    def _on_space(self) -> None:
        self._track = -1
        self._choose()
        self._refill_herbarium()

    def _choose(self) -> None:
        tid = self.state.viewed_song()
        if tid == self._track:
            return
        self._track = tid
        emb = self.state.embedding
        pt = self.portrait(tid)
        if pt is None:
            msg = "No space loaded" if emb is None else "No song: click one in Songs"
            self.portrait_view.set_portrait(None, None, message=msg)
        else:
            self.portrait_view.set_portrait(pt, self.scales(), self.state.label(tid))
            self.portrait_view.set_lanes(self.part_levels(tid))
            self._ask_chords(tid)
        self._show_wheel()
        if self.mode() == "tapestry":
            self._show_tapestry()
        elif self.mode() == "keypath":
            self._show_key_path()
        elif self.mode() == "portrait" and self.of_lead():
            self._show_lead()
        self._move_playhead()
        self._mark()

    @property
    def chord_options(self):
        return self.finder.options

    def _ask_chords(self, tid: int) -> None:
        """The focused song's chords at the current options: from the finder, else when it answers
        (`_on_answered`). A context space's are measured in its source (passages played again)."""
        a = self.finder.answer(tid, source=True)
        if a is not None:
            self.portrait_view.set_chords(a.found, a.source, self.chord_options)
            self._fill_try()

    def _on_answered(self, key) -> None:
        if self._track >= 0 and self.portrait(self._track) is not None and key == self.finder.key(self._track):
            self._ask_chords(self._track)

    def _apply_chord_options(self, new, old) -> None:
        """The shared options changed: redrawn at once when only the colours changed, else the chords
        found again."""
        view = self.portrait_view
        if new.detection() == old.detection():
            view.set_chords(view.chords, view.chords_from, new)
            return
        view.chord_options = new
        if new.show == "off":
            view.update_chord_style()        # hidden at once: nothing to wait for
        if self._track >= 0 and self.portrait(self._track) is not None:
            self._ask_chords(self._track)

    def repeat_period(self, tid: int) -> int | None:
        """The song's repeat period in beats, once worked out (with its chords), else None."""
        return self.finder.period(tid)

    def _move_playhead(self) -> None:
        playing = self.state.current_track
        at = self.state.position if playing >= 0 and playing == self._track else None
        for v in (self.portrait_view, self.lead_view, self.wheel_view, self.tapestry_view, self.key_view):
            v.set_playhead(at)

    def _on_playing(self) -> None:
        self._move_playhead()
        self._mark()

    def _mark(self) -> None:
        self.herbarium.set_marks(self._track, self.state.current_track)

    def _save(self) -> None:
        mode = self.mode()
        view, shown, suffix, what = {
            "wheel": (self.wheel_view, self.wheel_view.wheel, "rhythm", "rhythm wheel"),
            "tapestry": (self.tapestry_view, self.tapestry_view.weave, "tapestry", "tapestry"),
            "keypath": (self.key_view, self.key_view.path, "key path", "key path"),
        }.get(mode, (self.lead_view, self.lead_view.portrait, "who leads", "portrait of who leads") if self.of_lead()
              else (self.portrait_view, self.portrait_view.portrait, "", "portrait"))
        if shown is None:
            return
        name = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in self.state.label(shown.track_id)).strip()
        name = f"{name} {suffix}" if suffix and name else name
        start = str(Path(QSettings().value("portraits/dir", str(Path.home()))) / f"{name or 'portrait'}.png")
        path, _ = QFileDialog.getSaveFileName(self, f"Save {what}", start, "PNG image (*.png);;SVG drawing (*.svg)")
        if not path:
            return
        if not path.lower().endswith((".png", ".svg", ".jpg", ".jpeg")):
            path += ".png"
        try:
            view.save(path)
        except OSError as exc:
            QMessageBox.warning(self, "Save portrait", str(exc))
            return
        QSettings().setValue("portraits/dir", str(Path(path).parent))

    # --- the tapestry and the key path ---

    def _read_tapestry(self) -> None:
        self.tapestry_keys = self.measures.keys()
        self.tapestry_layout = self.layout_box.currentData() or "parts"
        self.tapestry_bars = int(self.bars_box.currentData() or 0)
        self.tapestry_beats = int(self.beats_box.value())
        self.tapestry_scale = self.scale_box.currentData() or "song"

    def _on_tapestry_controls(self) -> None:
        self._read_tapestry()
        self._on_view()                                  # Row: groups by parts, beats in sequence
        if self.pictures.currentData() == "tapestries":
            self._refill_herbarium()

    def _on_key_controls(self) -> None:
        self.key_view.set_colour(self.key_colour.currentData())
        if self.mode() == "keypath":
            self._show_key_path()
        if self.pictures.currentData() == "keypaths":
            self._refill_herbarium()

    def _show_tapestry(self) -> None:
        tid, emb = self._track, self.state.embedding
        weave = self.tapestry_of(tid)
        if weave is None:
            msg = "No space loaded" if emb is None else "No song: click one in Songs"
            self.tapestry_view.set_weave(None, message=msg)
        else:
            self.tapestry_view.set_weave(weave, self.state.label(tid))
        self._fill_try()

    def _show_key_path(self) -> None:
        tid, emb = self._track, self.state.embedding
        got = self.key_path_of(tid, self.path_smoothing())
        if got is None:
            msg = "No space loaded" if emb is None else "No song: click one in Songs"
            self.key_view.set_path(None, None, None, message=msg)
        else:
            self.key_view.set_path(got[0], got[1], self.scales(), self.state.label(tid))

    def suggested_lengths(self) -> list[tuple[int, str]]:
        """(beats, why) the row lengths worth trying for the focused song."""
        tid = self._track
        emb = self.state.embedding
        if emb is None or tid < 0 or tid not in emb:
            return []
        group, _count = self._fold(tid)
        period = self.repeat_period(tid)
        out = []
        for n in T.suggested_lengths(group, period):
            k = n // group if n % group == 0 else 0
            why = []
            if k:
                why.append("a group" if k == 1 else f"{k} groups")
            if period and n == period:
                why.append("the repeat period")
            out.append((n, ", ".join(why)))
        return out

    def _fill_try(self) -> None:
        menu = self.try_button.menu()
        menu.clear()
        for n, why in self.suggested_lengths():
            act = menu.addAction(f"{n} beats ({why})")
            act.triggered.connect(lambda _c=False, n=n: self.beats_box.setValue(n))
        if self._track >= 0 and not self.finder.measured(self._track):
            act = menu.addAction("The repeat period: being worked out…")
            act.setEnabled(False)

    # --- the herbarium ---

    def order_values(self, ids: list[int], key: str) -> np.ndarray | None:
        """The value each song is ordered by (NaN: last), or None when not known yet (song statistics
        being computed)."""
        emb = self.state.embedding
        if key in PORTRAIT_ORDERS:
            out = []
            for tid in ids:
                sl = emb.rows(tid)
                audible = ~emb.silent[sl]
                if key == "clarity":
                    pt = self.portrait(tid)
                    v = pt.clarity[audible] if pt is not None else np.zeros(0)
                else:
                    v = emb.scalar(key)[sl][audible]
                v = v[np.isfinite(v)]
                out.append(float(np.median(v)) if len(v) else np.nan)
            return np.array(out)
        if key == "rhythm.recurring":
            out = []
            for tid in ids:
                w = self.wheel(tid, None, 0)          # folded as the wheel chosen from the grooves
                if w is None or emb.states is None:
                    out.append(np.nan)
                    continue
                parts = np.asarray(emb.parts[emb.rows(tid)]) if getattr(emb, "parts", None) is not None else None
                out.append(T.recurring_rows(np.asarray(emb.states[emb.rows(tid)]), parts, w.group, w.count))
            return np.array(out)
        if key.startswith("rhythm."):
            out = []
            for tid in ids:
                w = self.wheel(tid, None, 0)          # the measures of the wheel as chosen from the grooves
                out.append(np.nan if w is None else float(getattr(w, key[7:])))
            return np.array(out)
        if key.startswith("harmony."):
            out = []
            for tid in ids:
                kp = self.key_path_of(tid)           # over 8 beats, whatever Path is chosen
                out.append(np.nan if kp is None else float(getattr(kp[0], key[8:])))
            return np.array(out)
        if key.startswith("songstat."):
            stats = (self.state.song_stats_soon(emb, self.jobs, lambda _s: self._refill_herbarium())
                     if self.jobs is not None else self.state.song_stats(emb))
            if stats is None:
                return None
            col = stats.column(key[9:])
            return np.array([float(col[stats.row(t)]) if t in set(stats.track_ids.tolist()) else np.nan for t in ids])
        tracks = self.state.project.tracks()
        if key == "year":
            return np.array([float(tracks[t].year) if t in tracks and tracks[t].year else np.nan for t in ids])
        if key == "duration":
            return np.array([float(emb.durations[emb.rows(t)].sum()) for t in ids])
        return None

    def ordered(self) -> list[int]:
        emb = self.state.embedding
        if emb is None:
            return []
        chosen = self.songs.pool_ids()
        ids = [int(t) for t in emb.track_ids] if chosen is None else [int(t) for t in chosen if int(t) in emb]
        tracks = self.state.project.tracks()

        def text(t, *fields):
            tr = tracks.get(t)
            return tuple(((getattr(tr, f) or "") if tr is not None else "").lower() for f in fields)

        key = self.order.currentData() or "artist"
        if key == "artist":
            return sorted(ids, key=lambda t: (*text(t, "artist", "album"),
                                              (tracks[t].tracknumber or 0) if t in tracks else 0, *text(t, "title")))
        if key == "title":
            return sorted(ids, key=lambda t: text(t, "title"))
        values = self.order_values(ids, key)
        if values is None:
            return sorted(ids, key=lambda t: text(t, "artist", "album", "title"))
        order = sorted(range(len(ids)), key=lambda i: (not np.isfinite(values[i]), values[i] if np.isfinite(values[i]) else 0))
        return [ids[i] for i in order]

    def _refill_herbarium(self) -> None:
        if self.mode() != "herbarium":
            self._herbarium_dirty = True
            return
        self._herbarium_dirty = False
        songs = [(t, self.state.label(t)) for t in self.ordered()]
        pictures = self.pictures.currentData()
        if pictures == "grooves":
            self.herbarium.set_songs(songs, self.wheel, self.size_box.value(), paint_signature)
        elif pictures == "tapestries":
            self.herbarium.set_songs(songs, self.tapestry_thumb, self.size_box.value(), paint_weave_thumb)
        elif pictures == "keypaths":
            smooth, colour = self.path_smoothing(), self.key_colour.currentData()
            self.herbarium.set_songs(songs, lambda t: self.key_path_of(t, smooth), self.size_box.value(),
                                     partial(paint_key_thumb, colour=colour))
        elif self.of_lead():
            self.herbarium.set_songs(songs, self.lead_portrait, self.size_box.value(), paint_lead)
        else:
            self.herbarium.set_songs(songs, self.portrait, self.size_box.value())
        self._mark()

"""Timelines: measures, components and states against time, sharing one time axis with the playhead.

Two modes:
- *One song, several tracks*: stacked tracks (curves, images, the state strip) for the focused
  song (clicked in the song list or played; else the first checked one; the song a walk plays
  while the Walks panel's *Follow the walk* is on). Tracks are added from a menu, reordered by
  dragging in the list, removed with Delete; arrangements are kept as presets.
- *One track, several songs*: the checked songs overlaid as curves (in their colours) or stacked as
  rows of an image; or an image, or a picture of the band, of each in a row of its own (`gui/song_rows.py`). Time in
  seconds, as a percentage of each song, or aligned to a reference song (dynamic time warping in the current space, as in
  Compare two songs), to compare versions at matching moments. The track is any that *Add track* has but those of the other
  spaces, in the same groups.

- *The walk*: the walk playing in the Walks panel (or a song walk) on its own clock: song tracks
  made of its pieces' stretches, and tracks only a walk has (its songs, parts, junctions, groove
  change, palette, tempo, gain; `analysis/walk_timeline.py`). The playhead follows the walk; a click
  plays the walk from there. Per frame, each piece is analysed on its own (an excerpt of its song).
  In a walk that mixes parts, the tracks of the parts come from its lanes, that is from the parts and
  instruments that play in them, and all else from the sound of the walk itself, analysed in the
  background (`analysis/mixed_walk.py`, `gui/heard.py`).

The *Form* track shows the song's labelled parts (`analysis.structure`), in
fixed colours per letter (as a song walk's Parts track): hovering names the part (one song), and
Shift+click on two parts puts them on the Audition decks.

The *Chords* track (songs whose chords have been heard, or that are separated) is a band in the colours of the circle of
fifths, as high as each chord is sure (`gui/chord_band.py`); hovering names the chord, and the line under the tracks says
what they were read from.

The *River* (songs that are separated) draws the parts and instruments as streams, as wide as they are loud, and *Shares*
the same always as wide (`gui/river.py`); hovering says who it is and how loud. *Question and answer* draws them on two sides of
a line, bright where they take turns (`gui/talk.py`): the sides that the program proposes, or those chosen in *Sides…*
(`gui/sides_form.py`). The *Painted score* has the notes of the bass, the voice and the instruments (`gui/score.py`), of those ticked
in a row above the tracks (`gui/part_ticks.py`). A walk has neither of these two.

Resolution: per beat (stored, instant) or per frame (about 43 values a second, from an analysis of
the audio made in the background; see `gui/frames.py`). Clicking anywhere plays from that moment.
*Save image…* writes what is shown, in any of the modes, to a file (`gui/chart_image.py`).
"""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable, Iterable, Sequence
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout,
                               QInputDialog, QLabel, QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton,
                               QSizePolicy, QSpinBox, QSplitter, QToolButton, QVBoxLayout, QWidget)

from ..analysis.align import Alignment, align
from ..analysis.meters import format_value
from ..analysis.mixed_walk import from_sound, lane_labels, mixed_label, mixed_series, n_beats, players
from ..analysis.similarity import time_grid
from ..analysis.lead import Lead, has_tops
from ..analysis.parts import LABELS as PART_LABELS
from ..analysis.parts import PLAYS
from ..analysis.parts import label as part_label
from ..analysis.river import streams
from ..analysis.score import Score, readers
from ..analysis.timeline import (LINES, ONE_SONG, RECURRENCE_TRACKS, Series, SongContext, is_part, needs_frames, reads_parts,
                                 resample, smooth, song_series, track_keys, track_label)
from ..analysis.walk_timeline import (WALK_PRESET, WALK_TRACKS, piece_at, song_time, span_of, walk_label,
                                      walk_length, walk_series)
from ..features.pitch import N_NOTES, note_name
from ..parts import PARTS
from ..parts_walk import player
from ..analysis.structure import track_structure
from ..audition import DeckSpec
from . import chord_band, image_file
from .chart_image import ChartImage
from .colorbar import image_bar, set_levels
from .form_strip import describe_part, draw_form, form_rgba, part_at, part_bounds
from .flow_layout import FlowLayout, pair
from .image_shape import COLORMAPS, ImageShape, scale_of
from .part_colours import COLOURS, named, of_levels
from .part_lanes import moved
from .part_ticks import PartTicks
from .picker import PickerCombo
from .picture_data import ALL_UNSURE
from .picture_options import NoteReading
from .plot_names import label_rows
from .river import key_text, seen
from .sides_form import SidesButton
from .song_rows import PICTURES, RowItem, RowScale, colours_text, has_values, one_span, shape_of, who_is_in
from .song_shape import ShapeItem, SongShape
from .space_view import SILENT_RGBA
from .plot_style import frame, limit, numbered
from .persist import remember
from .state import AppState
from .talk import NOTHING_CLEAR

BG = "#121216"
PLAYHEAD = pg.mkPen("#ffffff", width=1.5)
CURSOR = pg.mkPen("#f5a623", width=1.5, style=Qt.PenStyle.DashLine)   # follows the mouse
MAX_SONGS = 12          # in "several songs" mode
COMPONENTS = 4          # of the current space, among the tracks to compare
MAX_COLUMNS = 4000      # time resolution of images
GRID = 1200             # common time grid of the "rows" display
LABEL_WIDTH = 110       # column of track names

PRESETS: dict[str, list[str]] = {
    "Song": ["spectrogram", "states", "form", "novelty"],
    "Dynamics": [f"measure:{s}" for s in ("loudness", "brightness", "noisiness", "onset")],
    "Variation": [f"measure:{s}" for s in ("loudness_var", "brightness_var", "noisiness_var", "onset_var")],
    "Pitch": ["pitch_energy", "notes", "tune", "bass_note", "measure:bass", "measure:register"],
    "Chords": ["chords", "bass_note", "tune", "form"],
    "Harmony": ["measure:harmony", "pc:harmony:0", "pc:harmony:1"],
    "Timbre": ["measure:timbre", "pc:timbre:0", "pc:timbre:1"],
    "Modulation": ["measure:modulation", "measure:mod_depth", "measure:mod_rate"],
    "Parts": ["parts", *(f"part:{p}" for p in PART_LABELS), "form"],
    "River": ["river", "shares", "form"],
    "Question and answer": ["talk", "river", "form"],
    "Painted score": ["score", "chords", "form"],
    "Components": ["pc:@:0", "pc:@:1", "pc:@:2", "pc:@:3", "states"],
    "Walk": WALK_PRESET,
    "Walk of mixed parts": ["walk:songs", "chords", "tune", "bass_note", "parts", "spectrogram", "states"],
}
WALK_REDRAW_MS = 1200   # The walk: redraw at most this often as the walk grows (or its pieces are analysed)
FRAME_SECONDS = 512 / 22050   # a frame (per-frame walk images: columns no finer)
STEM = "#3dd6d0"
RETURN = "#f5a623"      # a song walk's returns among the junctions
AXIS_WIDTH, AXIS_MARGIN = 56, 16        # pixels: of the numbers beside a track; around the names of the instruments
STRETCH = {"score": 7, "river": 4, "talk": 4, "image": 3, "curve": 2, "chords": 2, "stems": 2, "lanes": 2, "strip": 1, "form": 1, "bands": 1}     # heights
ROW_STRETCH = 0.7       # the height of a row of *Who plays*, where a curve has 2
PART_RANGE = (-45.0, 8.0)       # dB beside the song's loudness: the scale of the parts' tracks, one for all
PART_BAR = "#d8d8e0"            # *Who plays* has a colour a row: its bar shows how they darken on this grey
NOT_SEPARATED = "not separated into parts yet (Music → Library…)"
NOT_READ = "the notes of its parts have not been read yet (it is done in the background, once)"
ONLY_SONGS = "of one song only"
NONE_TICKED = "no notes of those that are ticked"
NO_MATCH = "no matching moments"
NOT_HEARD = "no chords yet (Music → Library…)"
HARDLY = 0.005          # painted score: a part with a note in less of the song cannot be ticked
CHORD_STEPS = 24        # several songs: pixels in the height of a chord band, for how sure the chords are
# What the colours of an image track measure (others: the track's name and unit).
BAR_LABELS = {"spectrogram": "level (dB)", "measure:spectrum": "dB vs. the average band",
              "measure:harmony": "pitch-class strength (0–1)", "measure:timbre": "MFCC value",
              "parts": "dB beside the song's loudness", "pitch_energy": "dB", "notes": "strength (√)", "measure:pitch": "√ share",
              "measure:bass": "share of notes", "measure:modulation": "log10 power of the depth"}
# The 3D surface's caption across the bands, per track (others: frequency).
BAND_CAPTIONS = {"measure:harmony": "pitch class →", "measure:timbre": "timbre coefficient →",
                 "measure:bass": "pitch class →", "measure:pitch": "note →", "pitch_energy": "note →",
                 "notes": "note →", "measure:modulation": "band and rate →"}


# Curves of measures stored as logarithms: their axis is labelled in their units at round values
# (base of the logarithm, the values).
LOG_TICKS = {
    "measure:brightness": (2.0, (100, 200, 500, 1000, 2000, 5000, 10000)),
    "measure:mod_rate": (2.0, (2, 3, 4, 6, 8, 12, 16, 24, 32)),
    "measure:mod_depth": (10.0, (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)),
}


def unit_ticks(key: str, lo: float, hi: float) -> list[list[tuple[float, str]]] | None:
    """Axis ticks of a logarithmic measure in its units ("2000 Hz", "20 %"), at the round values
    between lo and hi, at least a quarter of the range apart; None when fewer than two fall there
    (the plain numbers are kept)."""
    base, values = LOG_TICKS[key]
    name = key.partition(":")[2]
    ticks = [(float(np.log(v) / np.log(base)), format_value(name, float(np.log(v) / np.log(base))))
             for v in values]
    kept: list[tuple[float, str]] = []
    for t, label in sorted(ticks, reverse=True):        # from the top, at least a quarter of the range apart
        if lo <= t <= hi and (not kept or kept[-1][0] - t >= (hi - lo) / 4):
            kept.append((t, label))
    return [kept] if len(kept) >= 2 else None


def _label_axis(plot, key: str, values: np.ndarray) -> None:
    """Units on the left axis of a curve track: note names for the register and the lines, round values in hertz
    or percent for the logarithmic measures."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return
    lo, hi = float(finite.min()), float(finite.max())
    if key in ("measure:register", "tune", "bass_note"):
        plot.getAxis("left").setTicks(note_ticks(lo - 2, hi + 2))
    elif key in LOG_TICKS:
        ticks = unit_ticks(key, lo, hi)
        if ticks:
            plot.getAxis("left").setTicks(ticks)


def note_ticks(lo: float, hi: float) -> list[list[tuple[float, str]]]:
    """Axis ticks naming notes (MIDI numbers) between lo and hi: every other C over a wide range,
    every C over a middling one, C and F♯ over a narrow one (tracks are often short)."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return [[]]
    step = 24 if hi - lo > 36 else 12 if hi - lo > 15 else 6
    first = int(np.ceil(lo / step) * step)
    return [[(float(m), note_name(m)) for m in range(first, int(hi) + 1, step)]]


def is_note_rows(rows: list[str] | None) -> bool:
    return bool(rows) and len(rows) == N_NOTES and rows[0] == "C1"


def bar_label(key: str, s: Series) -> str:
    return BAR_LABELS.get(key, s.label + (f" ({s.unit})" if s.unit and s.unit not in s.label else ""))


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _fmt_precise(seconds: float) -> str:
    m, s = divmod(max(float(seconds), 0.0), 60)
    return f"{int(m)}:{s:04.1f}"


class _Aligner(QObject):
    """Aligns songs with a reference in a background thread."""
    done = Signal(object, object)   # key, Alignment or Exception

    def run(self, key, fn) -> None:
        def work():
            try:
                self.done.emit(key, fn())
            except Exception as exc:  # noqa: BLE001 - shown as a status text
                self.done.emit(key, exc)

        threading.Thread(target=work, daemon=True).start()


class TimelinesPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.track = -1                       # one-song mode: the song shown
        self.duration = 0.0                   # length of the time axis (s, or 100 for percentages)
        self.images: list = []
        self.songs: list[int] = []            # several-songs mode: the songs shown, reference first
        self.plots: list[pg.PlotItem] = []
        self._form_cache: tuple = (None, None)  # ((space, song), its structure): the Form track's hover
        self._picked_part: int | None = None    # a part Shift+clicked on the Form track, waiting for a second
        self.playheads: list[pg.InfiniteLine] = []
        self.cursors: list[pg.InfiniteLine] = []    # dashed lines following the mouse
        self._chords: dict[int, Series] = {}  # the chords drawn, by song (-1: the walk's), for hovering
        self._leaders: tuple[np.ndarray, Lead] | None = None    # the beats of the song drawn and who leads at each, if known
        self._rows: list[int] = []            # several songs, rows display: track id of each row
        self._x_of: dict[int, tuple] = {}     # several songs: track id -> (to_x, from_x) time maps
        self._alignments: dict[tuple, Alignment | Exception] = {}
        self._surface = None
        self._show_surface = lambda: None
        self._aligner = _Aligner(self)
        self._aligner.done.connect(self._aligned)
        self._redraw = QTimer(self, singleShot=True, interval=200)   # batches analyses finishing together
        self._redraw.timeout.connect(self._draw)
        self._walk_redraw = QTimer(self, singleShot=True, interval=WALK_REDRAW_MS)   # the walk grows
        self._walk_redraw.timeout.connect(lambda: self.mode.currentData() == "walk" and self._draw())
        self._walk_cache: dict = {}           # the walk's songs' series (key, track, per frame) and coordinates
        self._walk_shown = 0                  # pieces drawn
        self._pictures: dict[tuple[str, int], Series] = {}      # several songs: what the pictures drawn last were made from
        settings = QSettings()

        # --- controls ---
        self.mode = QComboBox()
        self.mode.addItem("One song, several tracks", "song")
        self.mode.addItem("One track, several songs", "songs")
        self.mode.addItem("The walk", "walk")
        self.mode.setToolTip("One song with several tracks; one track across the checked songs; or the walk "
                             "playing in the Walks panel, on its own clock, with tracks only a walk has")
        self.resolution = QComboBox()
        self.resolution.addItem("Per beat", "beat")
        self.resolution.addItem("Per frame", "frame")
        self.resolution.setToolTip("Per beat: the stored values, instant. Per frame: about 43 values a second, "
                                   "from an analysis of the audio (about a second per song)")
        self.smoothing = QDoubleSpinBox(minimum=0, maximum=30, singleStep=0.5, decimals=1, suffix=" s")
        self.smoothing.setToolTip("Moving average over this many seconds (0 = none)")
        self.follow = QCheckBox("Follow playhead")
        self.span = QSpinBox(minimum=5, maximum=600, value=30, suffix=" s")
        self.span.setToolTip("Width of the time window that follows the playhead")
        remember(self.span, "timelines/window")
        self.preset = QComboBox()
        self.preset.setToolTip("Track arrangements: built-in ones and your own (Save…)")
        save = QPushButton("Save…")
        save.setToolTip("Keep the current tracks as a preset")
        save.clicked.connect(self._save_preset)
        self.source = PickerCombo()
        self.source.setToolTip("What to compare across the songs: any track, in the groups of Add track. Type to search")
        self.time_mode = QComboBox()
        self.time_mode.addItem("Seconds", "seconds")
        self.time_mode.addItem("% of each song", "percent")
        self.time_mode.addItem("Aligned to the reference", "aligned")
        self.time_mode.setToolTip("Aligned: every song's time is mapped onto the reference song (the focused "
                                  "one if checked, else the first checked) by dynamic time warping in the "
                                  "current space")
        self.display = QComboBox()
        self.display.addItem("Overlay", "overlay")
        self.display.addItem("Rows", "rows")
        self.notes_of = PartTicks("{name} has a note in {share} % of the song", "timelines/score_parts", "Who leads")
        self.notes_of.changed.connect(lambda: self._draw())
        self.reading = NoteReading("timelines")
        self.reading.changed.connect(self._read_otherwise)
        self.lowest = QCheckBox("Lowest notes")
        self.lowest.setToolTip("Write the note under a chord where it is not the one the chord is named after: C/E is C major\n"
                               "with E in the bass. Heard by Tsumugi; in pop about four in five are right. Not in songs full\n"
                               "of sevenths, such as most jazz, whose bass walks around")
        surface = QPushButton("3D surface")
        surface.setToolTip("Open the 3D surface panel (choose there what it shows)")
        surface.clicked.connect(self._open_surface)
        self.save = QPushButton("Save image…")
        self.save.setToolTip("Save what is shown as a PNG image or an SVG drawing, with its title and without the playhead")
        self.save.clicked.connect(self._save_image)
        self.save.setEnabled(False)             # (until something is drawn)

        self.song_controls = [pair("Preset:", self.preset), save]
        self.sides = SidesButton()
        self.sides.changed.connect(lambda sides: self.state.set_sides(self.track, sides))
        self.how_shown = pair("Display:", self.display)          # (only curves can be laid one over another)
        self.songs_controls = [pair("Track:", self.source), pair("Time:", self.time_mode), self.how_shown]
        controls = QWidget()
        flow = FlowLayout(controls)
        for w in [self.mode, self.resolution, pair("Smoothing:", self.smoothing), self.follow, self.span,
                  *self.song_controls, self.sides, *self.songs_controls, *self.reading.widgets, self.lowest, surface, self.save]:
            flow.addWidget(w)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        controls.setSizePolicy(policy)

        self.title = QLabel()
        self.title.setStyleSheet("font-weight: bold;")
        self.info = QLabel()
        self.info.setStyleSheet("color: gray;")
        head = QHBoxLayout()
        head.addWidget(self.title)
        self.cursor_text = QLabel()
        self.cursor_text.setStyleSheet("color: #f5a623;")
        self.cursor_text.setMinimumWidth(self.cursor_text.fontMetrics().horizontalAdvance("▸ 00:00.0") + 8)
        self.cursor_text.setToolTip("Where the mouse is (the dashed line): click plays from there")
        head.addSpacing(12)
        head.addWidget(self.cursor_text)
        head.addStretch(1)
        head.addWidget(self.info)

        # --- track list (one-song mode) ---
        self.list = QListWidget()
        self.list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list.setToolTip("Drag to reorder; Delete removes the selected track")
        self.list.model().rowsMoved.connect(lambda *_: self._tracks_changed())
        QShortcut(QKeySequence.StandardKey.Delete, self.list, self._remove_track,
                  context=Qt.ShortcutContext.WidgetShortcut)
        self.add_button = QToolButton()
        self.add_button.setText("Add track")
        self.add_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.add_menu = QMenu(self)
        self.add_menu.aboutToShow.connect(self._fill_add_menu)
        self.add_button.setMenu(self.add_menu)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove_track)
        self.list_box = QWidget()
        lb = QVBoxLayout(self.list_box)
        lb.setContentsMargins(0, 0, 0, 0)
        lb.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(remove)
        lb.addLayout(buttons)

        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground(BG)
        self.glw.scene().sigMouseClicked.connect(self._click)
        self.glw.scene().sigMouseMoved.connect(self._hover)
        self.glw.viewport().installEventFilter(self)      # hide the cursor when the mouse leaves
        splitter = QSplitter()
        splitter.addWidget(self.list_box)
        splitter.addWidget(self.glw)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([170, 800])
        remember(splitter, "timelines/splitter")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addWidget(controls)
        layout.addWidget(self.notes_of)
        layout.addLayout(head)
        layout.addWidget(splitter, 1)

        # --- restore and connect ---
        self._fill_presets()
        mode = settings.value("timelines/mode")
        keys = settings.value(self._tracks_setting(mode))
        self._set_tracks(list(keys) if keys else self._default_tracks(mode))
        for box, key in ((self.mode, "mode"), (self.resolution, "resolution"), (self.time_mode, "time"),
                         (self.display, "display")):
            i = box.findData(settings.value(f"timelines/{key}"))
            if i >= 0:
                box.setCurrentIndex(i)
            box.currentIndexChanged.connect(lambda _i, box=box, key=key: self._option_changed(key, box))
        self.smoothing.setValue(float(settings.value("timelines/smoothing", 0.0)))
        self.follow.setChecked(settings.value("timelines/follow", "false") == "true")
        self.smoothing.valueChanged.connect(lambda v: (QSettings().setValue("timelines/smoothing", v),
                                                       self._draw()))
        self.follow.toggled.connect(lambda on: (QSettings().setValue("timelines/follow", on),
                                                self._fit_x(), self.span.setEnabled(on)))
        self.lowest.setChecked(bool(settings.value("timelines/lowest", True, type=bool)))
        self.lowest.toggled.connect(lambda on: (QSettings().setValue("timelines/lowest", on), self._draw()))
        self.span.setEnabled(self.follow.isChecked())
        self.span.valueChanged.connect(lambda _v: self._fit_x())
        self.preset.activated.connect(self._preset_chosen)
        self.source.currentIndexChanged.connect(lambda _i: self.mode.currentData() == "songs" and self._draw())
        self._show_mode_controls()

        state.embeddingChanged.connect(self._on_embedding)
        state.stateColorsChanged.connect(lambda: self.state.embedding is not None and self._draw())
        state.focusChanged.connect(lambda _t: self._choose())
        state.followChanged.connect(lambda _t: self.mode.currentData() == "song" and self._choose())
        state.currentTrackChanged.connect(lambda _t: self._move_playhead(self.state.position))
        state.shownChanged.connect(lambda _ids: self._choose())
        state.positionChanged.connect(self._move_playhead)
        state.frames.ready.connect(self._frames_ready)
        state.heard.ready.connect(self._walk_heard)
        state.heard.failed.connect(lambda msg: self.info.setText(f"Could not analyse the walk: {msg}"))
        state.partsChanged.connect(self._on_parts)
        state.partNotesRead.connect(self._on_parts)
        state.notesHeard.connect(self._read_otherwise)
        state.sidesChanged.connect(self._sides_chosen)
        state.chordsHeard.connect(self._on_chords)
        state.walkPlanChanged.connect(self._on_walk_plan)
        state.walkTimeChanged.connect(lambda t: self.mode.currentData() == "walk" and self._move_playhead(t))
        state.frames.failed.connect(lambda tid, msg: self.info.setText(f"Could not analyse the audio: {msg}"))

    # --- tracks and presets -----------------------------------------------------------

    def keys(self) -> list[str]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())]

    @staticmethod
    def _tracks_setting(mode) -> str:
        """The tracks of the one-song mode and of the walk mode are kept apart."""
        return "timelines/walk_tracks" if mode == "walk" else "timelines/tracks"

    @staticmethod
    def _default_tracks(mode) -> list[str]:
        return list(WALK_PRESET if mode == "walk" else PRESETS["Song"])

    def _set_tracks(self, keys: list[str]) -> None:
        self.list.clear()
        for key in keys:
            item = QListWidgetItem(self._name(key))
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.list.addItem(item)

    def _relabel(self) -> None:
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setText(self._name(item.data(Qt.ItemDataRole.UserRole)))

    def _name(self, key: str) -> str:
        """What a track is called, in the list and beside it."""
        mix = self.state.walk_parts if self.mode.currentData() == "walk" else None
        return walk_label(key, self.state.embedding) if mix is None else mixed_label(key, mix, self.state.embedding)

    def _tracks_changed(self) -> None:
        QSettings().setValue(self._tracks_setting(self.mode.currentData()), self.keys())
        self._draw()

    def _fill_add_menu(self) -> None:
        self.add_menu.clear()
        emb = self.state.embedding
        others = [n for n in self.state.space_names() if emb is None or n != emb.name]
        groups = track_keys(others)
        if self.mode.currentData() == "walk":
            groups = [("Walk", [(label, key) for key, label in WALK_TRACKS.items()])] + [
                (group, [(label, key) for label, key in entries if key not in ONE_SONG]) for group, entries in groups]
        for group, entries in groups:
            sub = self.add_menu.addMenu(group)
            for label, key in entries:
                sub.addAction(label, lambda key=key: self._add_track(key))

    def _add_track(self, key: str) -> None:
        self._set_tracks(self.keys() + [key])
        self._tracks_changed()

    def _remove_track(self) -> None:
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))
        self._tracks_changed()

    def _user_presets(self) -> dict[str, list[str]]:
        s = QSettings()
        s.beginGroup("timelines/presets")
        return {name: list(s.value(name) or []) for name in s.childKeys()}

    def _fill_presets(self) -> None:
        self.preset.blockSignals(True)
        self.preset.clear()
        self.preset.addItem("Choose…", None)
        for name in PRESETS:
            self.preset.addItem(name, name)
        user = self._user_presets()
        if user:
            self.preset.insertSeparator(self.preset.count())
            for name in user:
                self.preset.addItem(name, f"user:{name}")
        self.preset.blockSignals(False)

    def _preset_chosen(self, _i: int) -> None:
        name = self.preset.currentData()
        if name is None:
            return
        keys = self._user_presets().get(name[5:], []) if name.startswith("user:") else PRESETS[name]
        self._set_tracks(keys)
        self._tracks_changed()
        self.preset.setCurrentIndex(0)

    def _save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save preset", "Name of the preset:")
        name = name.strip().replace("/", "-")
        if ok and name:
            QSettings().setValue(f"timelines/presets/{name}", self.keys())
            self._fill_presets()

    # --- options ----------------------------------------------------------------------

    def _option_changed(self, key: str, box: QComboBox) -> None:
        QSettings().setValue(f"timelines/{key}", box.currentData())
        if key == "mode":
            mode = box.currentData()
            keys = QSettings().value(self._tracks_setting(mode))
            self._set_tracks(list(keys) if keys else self._default_tracks(mode))
            self._show_mode_controls()
            self._choose(force=True)
        else:
            self._draw()

    def _show_mode_controls(self) -> None:
        one = self.mode.currentData() in ("song", "walk")
        for w in self.song_controls:
            w.setVisible(one)
        for w in self.songs_controls:
            w.setVisible(not one)
        self.list_box.setVisible(one)

    def _has(self, key: str) -> bool:
        """Whether this is among the tracks of one song."""
        return self.mode.currentData() == "song" and key in self.keys()

    def _compares(self, key: str) -> bool:
        """Whether this is the track of several songs."""
        return self.mode.currentData() == "songs" and self.source.currentData() == key

    def _draws_tune(self) -> bool:
        """Whether the tune is shown, of songs or of a walk."""
        return self._compares("tune") or (self.mode.currentData() != "songs" and "tune" in self.keys())

    def _fill_sources(self) -> None:
        emb = self.state.embedding
        current = self.source.currentData()
        self.source.blockSignals(True)
        self.source.clear()
        for group, entries in track_keys([], min(COMPONENTS, emb.coords.shape[1]) if emb is not None else 0):
            for label, key in entries:
                self.source.add(track_label(key, emb), key, (group,), label)
        i = self.source.findData(current or QSettings().value("timelines/source"))
        self.source.setCurrentIndex(max(i, 0))
        self.source.blockSignals(False)

    # --- which songs ------------------------------------------------------------------

    def _on_embedding(self, _emb) -> None:
        self._alignments.clear()
        self._walk_cache.clear()
        self._pictures.clear()
        self._relabel()
        self._fill_sources()
        self._choose(force=True)

    def _on_parts(self) -> None:
        """Songs were separated into parts, or no longer are, or the notes of their parts have been read."""
        self._walk_cache.clear()
        self._pictures.clear()
        if any(reads_parts(k) for k in [*self.keys(), str(self.source.currentData())]):
            self._draw()

    def _read_otherwise(self) -> None:
        """Dettato has heard the notes of some songs, or a painted score or a tune is to have others, or to draw them otherwise."""
        self._pictures.clear()
        self._walk_cache.clear()
        if self._has("score") or self._compares("score") or self._draws_tune():
            self._draw()

    def _sides_chosen(self, tid: int) -> None:
        """Other sides of a song for question and answer."""
        self._pictures.pop(("talk", tid), None)
        if (tid == self.track and self._has("talk")) or (tid in self.songs and self._compares("talk")):
            self._draw()

    def _on_chords(self) -> None:
        """Networks have heard the chords of songs, or what they heard was removed."""
        self._walk_cache.clear()
        if "chords" in [*self.keys(), self.source.currentData()]:
            self._draw()

    def _state_colors(self, n: int) -> np.ndarray:
        """(≥ n, 4) the current space's state colours (grey past its states)."""
        pal = self.state.state_palette()
        if len(pal) < n:
            pal = np.vstack([pal, np.tile(np.float32([0.5, 0.5, 0.5, 1.0]), (n - len(pal), 1))])
        return pal

    def _choose(self, force: bool = False) -> None:
        emb = self.state.embedding
        if emb is None:
            return
        if self.mode.currentData() == "walk":
            if force:
                self._draw()
            return
        if self.mode.currentData() == "song":
            tid = self.state.viewed_song()
            if tid != self.track or force:
                self.track = tid
                self._draw()
            return
        songs = [t for t in self.state.shown if t in emb]
        focus = self.state.focus
        if focus in songs:                       # the focused song is the reference
            songs = [focus] + [t for t in songs if t != focus]
        songs = songs[:MAX_SONGS]
        if songs != self.songs or force:
            self.songs = songs
            self._draw()

    def _context(self, tid: int, per_frame: bool, alone: bool = False) -> SongContext:
        emb = self.state.embedding
        frames = None
        if per_frame:
            frames = self.state.frames.get(tid, float(np.median(emb.durations[emb.rows(tid)])))
        return SongContext(tid, emb, self.state.get_embedding, self.state.get_model, self.state.project.store,
                           frames, self.state.project.parts, self.state.project.heard,
                           alone=alone or self.mode.currentData() == "song", sides=self.state.sides.get(tid),
                           finer=self.reading.finer.isChecked())

    def _frames_ready(self, tid: int) -> None:
        if self.resolution.currentData() != "frame":
            return
        if self.mode.currentData() == "walk":
            if any(p.track_id == tid for p in self.state.walk_pieces) and not self._walk_redraw.isActive():
                self._walk_redraw.start()
        elif tid == self.track or tid in self.songs:
            self._redraw.start()

    # --- drawing ----------------------------------------------------------------------

    def _clear(self) -> None:
        self.glw.clear()
        self.save.setEnabled(False)
        self.plots, self.playheads, self.cursors = [], [], []
        self._chords, self._leaders, self._axis_width = {}, None, AXIS_WIDTH
        self._finer_tune = False                                # whether a tune drawn has finer notes
        self._scores: list[Score] = []                          # those drawn
        self._forms: dict[int, Series] = {}                     # of several songs
        self._shapes: dict[str | int, ShapeItem] = {}           # by track, or of several songs by song
        self.cursor_text.setText("")
        self._picked_part = None

    def _make_room(self, names: Iterable[str]) -> None:
        """Beside all the tracks, for these names of rows: one that is wider than its axis would not be drawn."""
        self._axis_width = max([self._axis_width, *(AXIS_MARGIN + self.fontMetrics().horizontalAdvance(name) for name in names)])

    def _new_plot(self, row: int, label: str | None) -> pg.PlotItem:
        if label is not None:     # track name in a column of its own (None: the title says it)
            name = self.glw.addLabel(label, row=row, col=0, justify="right", color="#aaaab4", size="9pt")
            name.setFixedWidth(LABEL_WIDTH)
        p = self.glw.addPlot(row=row, col=1)
        p.setMenuEnabled(False)
        p.hideButtons()
        p.setMouseEnabled(x=True, y=False)
        p.getAxis("left").setWidth(self._axis_width)
        frame(p, bottom=False)      # a closed box; only the last track numbers the time axis
        if self.plots:
            p.setXLink(self.plots[0])
        line = pg.InfiniteLine(angle=90, pen=PLAYHEAD)
        line.setVisible(False)
        line.setZValue(20)        # above images, which are added later
        p.addItem(line)
        cursor = pg.InfiniteLine(angle=90, pen=CURSOR)
        cursor.setVisible(False)
        cursor.setZValue(21)
        p.addItem(cursor, ignoreBounds=True)
        self.plots.append(p)
        self.playheads.append(line)
        self.cursors.append(cursor)
        return p

    def _draw(self) -> None:
        self._redraw.stop()
        self._walk_redraw.stop()
        self._clear()
        self.sides.setVisible(self._has("talk"))
        self.sides.setEnabled(False)            # (until there is somebody)
        mode, score = self.mode.currentData(), self._has("score") or self._compares("score")
        songs = [self.track] if mode == "song" else [] if mode == "walk" else self.songs
        self.notes_of.setVisible(score)
        self._offer_notes(score, songs)
        per_frame = self.resolution.currentData() == "frame"
        self.state.frames.want("timelines", [t for t in songs if t >= 0] if per_frame else [])
        if self.state.embedding is None:
            self.lowest.hide()
            return
        if mode != "walk":
            self.state.frames.excerpts("timelines-walk", [])    # the walk's excerpts are not shown
            self.state.heard.get(None)
        if mode == "walk":
            self._draw_walk()
        elif mode == "song":
            self._draw_song()
        else:
            self._draw_songs()
        self.save.setEnabled(bool(self.plots))
        self.lowest.setVisible(any((s.values[:, 4] >= 0).any() for s in self._chords.values()))
        if self.plots:
            numbered(self.plots[-1].getAxis("bottom"))
        self._fit_x()
        self._move_playhead(self.state.position)
        if self._surface is not None and self._surface.isVisible():
            self.feed_surface()      # new song, tracks or resolution, or per-frame values arrived

    def _offer_notes(self, score: bool, songs: Sequence[int]) -> None:
        """The controls of the finer notes: those of a painted score, if one of its songs has them, or of a tune that gets other lines."""
        parts, tune = self.state.project.parts, self._draws_tune()
        self.reading.refresh("score" if score else "tune" if tune else "", small=False)
        if self.mode.currentData() == "walk":
            mix = self.state.walk_parts
            songs = list(mix.songs() if mix is not None else {p.track_id for p in self.state.walk_pieces})
        there = parts.has_played if score else partial(has_tops, parts)
        self.reading.offer((score or tune) and any(there(t) for t in songs if t >= 0))

    def _draw_song(self) -> None:
        tid = self.track
        if tid < 0:
            self.title.setText("No song: click one in the song list")
            self.info.setText("")
            return
        self.title.setText(self.state.label(tid))
        per_frame = self.resolution.currentData() == "frame" and any(needs_frames(k) for k in self.keys())
        ctx = self._context(tid, per_frame)
        error = self.state.frames.error(tid) if per_frame else None
        waiting = per_frame and ctx.frames is None and error is None
        self.duration = ctx.duration
        self.images: list[Series] = []
        if "parts" in self.keys() and ctx.instrument_levels()[0]:       # their names are longer than numbers
            self._make_room(song_series("parts", ctx).rows)
        if "tune" in self.keys() and (leaders := ctx.leaders()) is not None:
            self._leaders = ctx.beat_times, leaders
            self._finer_tune = leaders.finer
        for i, key in enumerate(self.keys()):
            p = self._new_plot(i, track_label(key, ctx.emb).replace(" and ", " and<br>"))
            try:
                s = smooth(song_series(key, ctx, per_frame), self.smoothing.value())
            except Exception as exc:  # noqa: BLE001 - e.g. a space that is not fitted in this selection
                text = pg.TextItem(f"{track_label(key, ctx.emb)}: {exc}", color="#d9822b")
                p.addItem(text)
                continue
            if s.kind == "score":
                s = self._chosen_notes(s)
            self._draw_series(p, s, key, i)
            if s.kind == "talk":
                self._show_sides(ctx, s)
            self.glw.ci.layout.setRowStretchFactor(i, self._stretch(key, s))
        if self.plots:
            self.plots[-1].setLabel("bottom", "time (s)")
        res = "per frame" if per_frame and not waiting else "per beat"
        self.info.setText(f"{_fmt_time(ctx.duration)} · {res}" + self._chords_from() + self._notes_from() + self._turns_text() +
                          (" · analysing the audio for per-frame values…" if waiting else "") +
                          (f" · per-frame analysis failed ({error})" if error else ""))

    @staticmethod
    def _stretch(key: str, s: Series) -> int:
        """The height of a track beside the others'."""
        return max(STRETCH[s.kind], round(ROW_STRETCH * len(s.rows))) if key == "parts" else STRETCH[s.kind]

    def _show_sides(self, ctx: SongContext, s: Series) -> None:
        """The form of question and answer, with the parts of the song that play."""
        level = ctx.levels()
        if not np.isfinite(level["voice"]).any():
            return
        names = seen(*streams(level))
        self.sides.setEnabled(len(names) > 1)
        self.sides.form.show_sides(names, s.talk.sides if s.talk is not None else self.state.sides.get(self.track),
                                   self.track in self.state.sides, self._turns_said(s))

    def _turns_said(self, s: Series) -> str:
        if s.talk is None:
            return s.why
        whose = "chosen by you" if self.track in self.state.sides else "proposed by the program"
        much = f"take turns in {100 * s.talk.share:.0f} % of the song"
        return f"Sides {whose}: " + (f"they {much}" if s.talk.clear else f"{NOTHING_CLEAR.lower()} (they {much})")

    def _turns_text(self) -> str:
        """" · Sides proposed by the program: they take turns in 34 % of the song", if question and answer is shown."""
        said = self.sides.form.said.text() if self._has("talk") and self.sides.isEnabled() else ""
        return f" · {said[0].lower()}{said[1:]}" if said else ""

    # --- the walk -----------------------------------------------------------------------

    def _on_walk_plan(self) -> None:
        """The walk grew, was rebuilt or is gone: redrawn soon (at once when it starts or ends)."""
        if self.mode.currentData() != "walk":
            return
        n = len(self._walk_pieces())
        if not n or not self._walk_shown or n < self._walk_shown:
            self._draw()
        elif not self._walk_redraw.isActive():
            self._walk_redraw.start()

    def _walk_pieces(self) -> list:
        """What the walk plays; of one that mixes parts, in all its lanes. None as long as one of these is not planned: it has no beat yet."""
        mix = self.state.walk_parts
        return self.state.walk_pieces if mix is None else mix.pieces if n_beats(mix) else []

    def _walk_context(self, tid: int) -> SongContext:
        return self._context(tid, False)

    def _walk_heard(self) -> None:
        if self.mode.currentData() == "walk" and self.state.walk_parts is not None and not self._walk_redraw.isActive():
            self._walk_redraw.start()

    def _walk_frames(self, pieces) -> tuple[object, int]:
        """Per frame: a function giving each piece's analysis (None until it is ready), and how many
        pieces have one; the others are analysed in the background."""
        spans = [span_of(p) for p in pieces]
        got = self.state.frames.excerpts("timelines-walk", spans, self.state.embedding)
        return (lambda p: got.get(span_of(p))), sum(s in got for s in spans)

    def _draw_walk(self) -> None:
        pieces = self._walk_pieces()
        self._walk_shown = len(pieces)
        self._relabel()
        if not pieces:
            self.title.setText("No walk: start one in the Walks panel")
            self.info.setText("")
            self.duration = 0.0
            self.state.heard.get(None)
            return
        emb = self.state.embedding
        mix = self.state.walk_parts
        if any(t not in emb for t in (mix.songs() if mix is not None else {p.track_id for p in pieces})):
            self.title.setText("The walk is not in the current space: choose its space in the toolbar")
            self.info.setText("")
            return
        song = any(getattr(p, "part", "") for p in pieces)
        songs = len({p.track_id for p in pieces})
        self.title.setText(f"{'Song walk' if song else 'Walk'} · {len(pieces)} pieces from {songs} songs" if mix is None else
                           f"Walk that mixes parts · {len(mix.pieces)} pieces from {len(mix.songs())} songs")
        self.duration = walk_length(pieces) if mix is None else mix.length
        self.images = []
        per_frame = self.resolution.currentData() == "frame" and any(needs_frames(k) for k in self.keys())
        frames_for, ready = self._walk_frames(pieces) if per_frame and mix is None else (None, 0)
        if not per_frame or mix is not None:
            self.state.frames.excerpts("timelines-walk", [])
        listen = mix is not None and any(from_sound(k) for k in self.keys())
        heard, stretches = self.state.heard.get(mix if listen else None, self.state.walk_time)
        if mix is not None:
            self._make_room([*(lane_labels(mix).values() if {"walk:songs", "walk:gain"} & {*self.keys()} else ()),
                             *(map(part_label, players(mix)) if "parts" in self.keys() else ())])
        for i, key in enumerate(self.keys()):
            label = self._name(key)
            p = self._new_plot(i, label)
            if key in ONE_SONG:
                self._draw_note(p, ONLY_SONGS, self.duration)
                continue
            try:
                series = (walk_series(key, pieces, self._walk_context, emb, per_frame, self._walk_cache, frames_for) if mix is None
                          else mixed_series(key, mix, self._walk_context, emb, heard, per_frame, self._walk_cache))
                s = smooth(series, self.smoothing.value())
            except Exception as exc:  # noqa: BLE001 - e.g. a space that is not fitted in this selection
                p.addItem(pg.TextItem(f"{label}: {exc}", color="#d9822b"))
                continue
            self._draw_series(p, s, key, i)
            self.glw.ci.layout.setRowStretchFactor(i, self._stretch(key, s))
        if self.plots:
            self.plots[-1].setLabel("bottom", "time in the walk (s)")
        if mix is not None:
            res = ("per frame" if per_frame else "per beat") + (
                f" · analysing the sound of the walk ({len(heard)} of {stretches} stretches ready)…"
                if len(heard) < stretches else "")
        elif per_frame:
            res = "per frame" + (f" · analysing the pieces ({ready} of {len(pieces)} ready)…"
                                 if ready < len(pieces) else "")
        else:
            res = "per beat"
        self.info.setText(f"{_fmt_time(self.duration)} · {res}")

    @staticmethod
    def _draw_note(p: pg.PlotItem, text: str, duration: float) -> None:
        """A track with nothing in it but why."""
        note = pg.TextItem(text, color="#808088", anchor=(0, 0.5))
        note.setPos(0.0, 0.5)
        p.addItem(note)
        p.setXRange(0, duration, padding=0)
        p.setYRange(0, 1, padding=0)
        p.getAxis("left").setTicks([[]])

    def _draw_bands(self, p: pg.PlotItem, s: Series, key: str) -> None:
        """A band per piece: its song's colour, or its part's (with the part named where it begins)."""
        if key == "walk:parts" and (not len(s.values) or s.values.max() < 0):
            self._draw_note(p, "(song walks only)", s.duration)
            return
        if key == "walk:songs":
            colors = np.array([self.state.color(int(t)).getRgbF() for t in s.values], np.float32)
        else:                     # parts: a letter's colour, as in the Form track (A = 0 …)
            letters = sorted({n[:1] for n in (s.rows or []) if n[:1].isupper()})
            values = np.array([ord(letters[v]) - ord("A") if v >= 0 else -1 for v in s.values], np.int64)
            colors = form_rgba(values).astype(np.float32)
        idx, _ = time_grid(s.times, s.duration, MAX_COLUMNS)
        img = pg.ImageItem((colors[idx][:, None, :] * 255).astype(np.uint8))
        img.setRect(0, 0, s.duration, 1)
        p.addItem(img)
        p.getAxis("left").setTicks([[]])
        if key == "walk:parts" and s.rows:
            for i, name in enumerate(s.rows):
                if name and (i == 0 or s.rows[i - 1] != name):
                    text = pg.TextItem(name, color="#ffffff", anchor=(0, 0.5))
                    text.setPos(float(s.times[i]), 0.5)
                    p.addItem(text)

    def _draw_lanes(self, p: pg.PlotItem, s: Series) -> None:
        """A walk that mixes parts: a row for each part, in the colours of the songs it plays."""
        rgba = np.zeros((*s.values.shape, 4), np.float32)
        for tid in np.unique(s.values[s.values >= 0]):
            rgba[s.values == tid] = self.state.color(int(tid)).getRgbF()
        rgba[1:][s.values[1:] != s.values[:-1], 3] *= 0.35         # where a piece starts
        img = pg.ImageItem((rgba[:, ::-1] * 255).astype(np.uint8))  # (rows go from the bottom up)
        rows = s.values.shape[1]
        img.setRect(0, 0, s.duration, rows)
        p.addItem(img)
        p.setYRange(0, rows, padding=0)
        p.getAxis("left").setTicks([[(rows - i - 0.5, name) for i, name in enumerate(s.rows)]])

    def _draw_stems(self, p: pg.PlotItem, s: Series) -> None:
        """A stem at each jump, as tall as its value; marked ones (returns) in another colour."""
        ok = np.isfinite(s.values)
        marks = s.marks if s.marks is not None else np.zeros(len(s.values), bool)
        for sel, color in ((ok & ~marks, STEM), (ok & marks, RETURN)):
            t, v = s.times[sel], s.values[sel]
            if not len(t):
                continue
            x = np.column_stack([t, t, np.full(len(t), np.nan)]).reshape(-1)
            y = np.column_stack([np.zeros(len(v)), v, np.full(len(v), np.nan)]).reshape(-1)
            p.plot(x, y, pen=pg.mkPen(color, width=1.2), connect="finite")
            p.plot(t, v, pen=None, symbol="o", symbolSize=4, symbolBrush=color, symbolPen=None)
        if (ok & marks).any():
            note = pg.TextItem("● returns", color=RETURN, anchor=(1, 0))
            note.setPos(s.duration, float(np.nanmax(s.values)))
            p.addItem(note, ignoreBounds=True)
        p.setYRange(0, float(np.nanmax(s.values)) * 1.05 if ok.any() else 1.0, padding=0)

    def _draw_series(self, p: pg.PlotItem, s: Series, key: str, row: int) -> None:
        if s.kind == "bands":
            self._draw_bands(p, s, key)
            return
        if s.kind == "stems":
            self._draw_stems(p, s)
            return
        if s.kind == "lanes":
            self._draw_lanes(p, s)
            return
        if s.kind == "form":
            draw_form(p, s.times, s.values, s.duration)
            return
        if (is_part(key) or s.kind in ("chords", "score")) and not np.isfinite(s.values).any():
            self._draw_note(p, s.why or self._why_missing(key), s.duration)
            return
        if s.kind == "chords":
            self._chords[self.track if self.mode.currentData() == "song" else -1] = s
            p.addItem(chord_band.ChordBand(s.times, s.values, s.duration, self.lowest.isChecked()))
            p.addItem(pg.InfiniteLine(chord_band.NAMED, angle=0, pen=pg.mkPen("#55555f", style=Qt.PenStyle.DashLine)))
            p.setYRange(0, 1, padding=0)
            p.getAxis("left").setTicks([[(0.5, "50 %"), (1.0, "sure")]])
            return
        if s.kind in ("river", "talk"):
            if s.kind == "talk" or not {"river", "shares"} & set(self._shapes):         # (the second river has the same streams)
                below = len(s.talk.sides.below) if s.kind == "talk" else 0
                title = track_label(key).replace(" and ", " and<br>")          # (it is wider than its column)
                self.glw.getItem(row, 0).setText(key_text(title, s.rows, s.values, below))
            self._shapes[key] = ShapeItem(shape_of(key, s))
            p.addItem(self._shapes[key])
            p.setYRange(0, 1, padding=0.02)
            p.getAxis("left").setTicks([[]])
            return
        if s.kind == "score" and s.score is not None:
            shape = shape_of(key, s, outlined=self.reading.outlined())
            self._scores = [s.score]
            self.glw.getItem(row, 0).setText(key_text(track_label(key), s.rows, s.score.seconds()[None]))
            self._shapes[key] = ShapeItem(shape)
            p.addItem(self._shapes[key])
            p.setYRange(0, 1, padding=0)
            # (every other C, and those between if there is room)
            p.getAxis("left").setTicks([[(shape.height(c), note_name(c)) for c in shape.octaves() if c % 24 == odd] for odd in (0, 12)])
            return
        if s.kind == "curve":
            step = "right" if key in LINES and not s.per_frame else None        # a note lasts its beat
            colour = COLOURS[key.partition(":")[2]] if is_part(key) else "#3dd6d0"
            p.plot(s.times, s.values, pen=pg.mkPen(colour, width=1.2), connect="finite", stepMode=step)
            _label_axis(p, key, s.values)
            if key in RECURRENCE_TRACKS:           # shares of the recurrences: one scale for both
                p.setYRange(0, 1, padding=0.02)
            elif is_part(key):                     # so that the parts compare; under the line, one does not play
                p.addItem(pg.InfiniteLine(PLAYS, angle=0, pen=pg.mkPen("#55555f", style=Qt.PenStyle.DashLine)))
                p.setYRange(*PART_RANGE, padding=0)
            return
        if s.kind == "strip":
            colors = self._state_colors(int(s.values.max()) + 1)[np.maximum(s.values, 0)]
            colors[s.values < 0] = SILENT_RGBA
            idx, _ = time_grid(s.times, s.duration, MAX_COLUMNS)
            img = pg.ImageItem((colors[idx][:, None, :] * 255).astype(np.uint8))
            img.setRect(0, 0, s.duration, 1)
            p.addItem(img)
            p.getAxis("left").setTicks([[]])
            return
        values = self._uniform(s)
        self.images.append(Series("image", s.times, values, s.duration, s.label, s.rows, s.unit, s.per_frame))
        if key == "parts":
            self._draw_who(p, s, values, row)
            p.setYRange(0, len(s.rows), padding=0)
            p.getAxis("left").setTicks([[(i + 0.5, name) for i, name in enumerate(s.rows)]])
            return
        img, scale = pg.ImageItem(values), scale_of(key, [values])
        # The colour bar sits in a column of its own, so every track keeps the same width.
        bar = image_bar(scale.colours, bar_label(key, s))
        self.glw.addItem(bar, row=row, col=2)
        bar.setImageItem(img)
        set_levels(bar, scale.low, scale.high)
        img.setRect(0, 0, s.duration, values.shape[1])
        p.addItem(img)
        p.setYRange(0, values.shape[1], padding=0)
        if is_note_rows(s.rows):        # pitch over octaves: C2, C4, C6 (every C would crowd a short track)
            p.getAxis("left").setTicks([[(i + 0.5, s.rows[i]) for i in range(12, len(s.rows), 24)]])
        elif s.rows:
            step = max(1, int(np.ceil(len(s.rows) / 4)))
            p.getAxis("left").setTicks([[(i + 0.5, s.rows[i]) for i in range(0, len(s.rows), step)]])

    def _draw_who(self, p: pg.PlotItem, s: Series, values: np.ndarray, row: int) -> None:
        """*Who plays*: a row for each part or instrument in its own colour, as bright as it is loud."""
        rgba = np.zeros((*values.shape, 4), np.uint8)
        for i, name in enumerate(s.rows):
            rgba[:, i, :3] = of_levels(values[:, i], COLOURS[named(name.removeprefix("· "))])
        rgba[..., 3] = 255 * np.isfinite(values)
        img = pg.ImageItem(rgba, levels=(0, 255))          # (as they are, not stretched to black and white)
        img.setRect(0, 0, s.duration, values.shape[1])
        p.addItem(img)
        steps = np.linspace(*PART_RANGE, 64)
        bar = image_bar(pg.ColorMap(None, of_levels(steps, pg.mkColor(PART_BAR)).astype(np.uint8)), bar_label("parts", s))
        self.glw.addItem(bar, row=row, col=2)
        set_levels(bar, *PART_RANGE)

    @staticmethod
    def _with_notes(s: Series) -> dict[str, float]:
        """Who can be ticked in a painted score, and in how much of the song each has a note."""
        return {name: v for name, v in s.score.shares.items() if v >= HARDLY} if s.score is not None else {}

    def _chosen_notes(self, s: Series) -> Series:
        """A painted score with the notes of those that are ticked; the ticks are those of its parts."""
        self.notes_of.show_parts(self._with_notes(s))
        return self._ticked_notes(s, "No part is ticked")

    def _ticked_notes(self, s: Series, none: str) -> Series:
        """A painted score with the notes of those that are ticked; without values, and `none` for a reason, if it has no such note."""
        if s.score is None:
            return s
        of_these = s.score.only(self.notes_of.ticked())
        drawn = of_these.surely() if self.reading.sure() else of_these
        if len(drawn.notes[1]):
            return dataclasses.replace(s, score=drawn)
        return dataclasses.replace(s, values=np.full_like(s.values, np.nan),
                                   why=ALL_UNSURE if len(of_these.notes[1]) else none if self._with_notes(s) else "No notes were found in its parts")

    def _why_missing(self, key: str, songs: Iterable[int] | None = None) -> str:
        """Why a track of the parts is empty, of these songs (None: of what is shown)."""
        parts = self.state.project.parts
        mix = self.state.walk_parts
        if songs is None:
            songs = ([self.track] if self.mode.currentData() == "song" else mix.songs() if mix is not None
                     else {p.track_id for p in self.state.walk_pieces})
        if key not in ("chords", "score"):
            return NOT_SEPARATED
        if key == "score":
            return NOT_READ if any(parts.exists(t) for t in songs) else NOT_SEPARATED
        return NOT_READ if any(parts.exists(t) for t in songs) else NOT_HEARD

    def _chords_from(self) -> str:
        """" · chords read from Tsumugi and BTC", if the chords of songs are shown."""
        found = sorted({s.source for s in self._chords.values() if s.source})
        return f" · chords read from {' / '.join(found)}" if found else ""

    def _notes_from(self) -> str:
        """" · notes read by Dettato", if a painted score is shown; and of a tune, if instruments lead there on their finer notes."""
        return (f" · notes read by {readers(self._scores)}" if self._scores else "") + (
            " · tune of the instruments read by Dettato" if self._finer_tune else "")

    def _uniform(self, s: Series) -> np.ndarray:
        """An image (time, rows) on a uniform time grid (beats are not evenly spaced)."""
        if s.per_frame and self.mode.currentData() == "walk":   # frames of many pieces, some stretched
            bins = int(min(MAX_COLUMNS, max(1, np.ceil(s.duration / FRAME_SECONDS))))
            centres = (np.arange(bins) + 0.5) * s.duration / bins
            idx = np.clip(np.searchsorted(s.times, centres, side="right") - 1, 0, len(s.times) - 1)
            return s.values[idx].astype(np.float32)
        if s.per_frame:
            v = s.values
            f = int(np.ceil(len(v) / MAX_COLUMNS))
            if f > 1:
                m = len(v) // f * f
                v = v[:m].reshape(-1, f, v.shape[1]).mean(axis=1)
            return v.astype(np.float32)
        idx, _ = time_grid(s.times, s.duration, MAX_COLUMNS)
        return s.values[idx].astype(np.float32)

    # --- several songs ----------------------------------------------------------------

    def _draw_songs(self) -> None:
        self._rows, self._x_of = [], {}
        key = self.source.currentData()
        QSettings().setValue("timelines/source", key)
        if not self.songs:
            self.title.setText("Check songs in the song list (the focused one is the reference)")
            self.info.setText("")
            return
        emb = self.state.embedding
        per_frame = self.resolution.currentData() == "frame" and needs_frames(key)
        ref = self.songs[0]
        mode = self.time_mode.currentData()
        self.title.setText(f"{track_label(key, emb)} · {len(self.songs)} songs"
                           + (f" · reference: {self.state.label(ref)}" if mode == "aligned" else ""))
        series, waiting, aligning = {}, 0, 0
        for tid in self.songs:
            ctx = self._context(tid, per_frame, alone=key in PICTURES)
            waiting += per_frame and ctx.frames is None and self.state.frames.error(tid) is None
            series[tid] = self._pictures.get((key, tid)) or song_series(key, ctx, per_frame)
            if key == "tune" and (leaders := ctx.leaders()) is not None:
                self._finer_tune |= leaders.finer
        self._pictures = {(key, tid): s for tid, s in series.items()} if key in PICTURES else {}
        series = {tid: smooth(s, self.smoothing.value()) for tid, s in series.items()}
        self.how_shown.setVisible(series[ref].kind == "curve")
        ref_duration = series[ref].duration
        for tid, s in series.items():
            maps = self._time_maps(mode, ref, tid, s.duration)
            if maps is None:
                aligning += 1
                continue
            self._x_of[tid] = maps
        if mode == "seconds":
            x_end = max(s.duration for s in series.values())
        elif mode == "percent":
            x_end = 100.0
        else:
            x_end = ref_duration
        self.duration = x_end

        rows = self.display.currentData() == "rows" or series[ref].kind != "curve"
        p = self._new_plot(0, None if rows else track_label(key, emb))
        p.setLabel("bottom", {"seconds": "time (s)", "percent": "% of each song",
                              "aligned": "time in the reference song (s)"}[mode])
        if key in PICTURES or series[ref].kind == "image":
            self._draw_pictures(p, series, key)
        elif rows:
            self._draw_rows(p, series, key, x_end)
        else:
            legend = p.addLegend(offset=(-10, 5))
            legend.setBrush(pg.mkBrush(18, 18, 22, 200))
            for tid in self.songs:
                if tid not in self._x_of:
                    continue
                s = series[tid]
                x = self._x_of[tid][0](s.times)
                pen = pg.mkPen(self.state.color(tid), width=2.0 if tid == ref else 1.2)
                p.plot(x, s.values, pen=pen, connect="finite", name=self.state.label(tid))
            if self._x_of:
                _label_axis(p, key, np.concatenate([series[t].values for t in self._x_of]))
        notes = []
        if waiting:
            notes.append(f"analysing {waiting} songs for per-frame values…")
        if aligning:
            notes.append(f"aligning {aligning} songs…")
        self.info.setText(" · ".join(notes + [said.removeprefix(" · ") for said in (self._chords_from(), self._notes_from()) if said]))

    def _time_maps(self, mode: str, ref: int, tid: int, duration: float):
        """(song time -> x, x -> song time) for one song, or None while its alignment is computed."""
        if mode == "seconds" or (mode == "aligned" and tid == ref):
            return (lambda t: np.asarray(t, np.float64), lambda x: np.asarray(x, np.float64))
        if mode == "percent":
            d = max(duration, 1e-6)
            return (lambda t: np.asarray(t, np.float64) / d * 100, lambda x: np.asarray(x, np.float64) * d / 100)
        emb = self.state.embedding
        key = (emb.name, ref, tid)
        if key not in self._alignments:
            self._alignments[key] = None              # None: being computed
            ra, rb = emb.rows(ref), emb.rows(tid)
            x, tx, y, ty = emb.coords[ra], emb.times[ra], emb.coords[rb], emb.times[rb]
            self._aligner.run(key, lambda: align(x, tx, y, ty))
            return None
        al = self._alignments[key]
        if al is None or isinstance(al, Exception):
            return None

        def to_x(t, al=al):
            t = np.asarray(t, np.float64)
            out = np.interp(t, al.path_b, al.path_a)
            out[(t < al.path_b[0]) | (t > al.path_b[-1])] = np.nan
            return out

        def from_x(x, al=al):
            x = np.asarray(x, np.float64)
            out = np.interp(x, al.path_a, al.path_b)
            out[(x < al.path_a[0]) | (x > al.path_a[-1])] = np.nan
            return out

        return to_x, from_x

    def _aligned(self, key, result) -> None:
        self._alignments[key] = result
        emb = self.state.embedding
        if emb is not None and key[0] == emb.name and self.mode.currentData() == "songs" \
                and self.time_mode.currentData() == "aligned":
            if all(self._alignments.get((emb.name, self.songs[0], t)) is not None
                   for t in self.songs[1:]):
                self._draw()

    def _draw_rows(self, p: pg.PlotItem, series: dict[int, Series], key: str, x_end: float) -> None:
        grid = (np.arange(GRID) + 0.5) * x_end / GRID
        rows = [t for t in self.songs if t in self._x_of]
        self._rows = rows
        first = series[rows[0]] if rows else None
        if first is None:
            return
        if first.kind == "strip":
            palette = self._state_colors(int(max(series[t].values.max() for t in rows)) + 1)
            rgba = np.zeros((len(rows), GRID, 4), np.float32)
            for i, tid in enumerate(rows):
                v = resample(series[tid], grid, self._x_of[tid][1](grid))
                rgba[i] = palette[np.maximum(v, 0)]
                rgba[i][v == -1] = SILENT_RGBA
                rgba[i][v == -2] = (0, 0, 0, 0)
        elif first.kind == "form":
            rgba = np.zeros((len(rows), GRID, 4), np.float32)
            for i, tid in enumerate(rows):
                rgba[i] = form_rgba(resample(series[tid], grid, self._x_of[tid][1](grid)))
            self._forms = {tid: series[tid] for tid in rows}
        elif first.kind == "chords":
            self._chords = {tid: series[tid] for tid in rows}
            rgba = chord_band.rows_rgba(np.stack([resample(series[tid], grid, self._x_of[tid][1](grid))
                                                  for tid in rows]), CHORD_STEPS)
        else:
            vals = np.vstack([resample(series[tid], grid, self._x_of[tid][1](grid)) for tid in rows])
            finite = vals[np.isfinite(vals)]
            lo, hi = np.percentile(finite, [2, 98]) if finite.size else (0.0, 1.0)
            norm = np.clip((vals - lo) / max(hi - lo, 1e-9), 0, 1)
            rgba = pg.colormap.get("viridis").map(np.nan_to_num(norm).reshape(-1), mode="float")
            rgba = rgba.reshape(len(rows), GRID, 4).astype(np.float32)
            rgba[~np.isfinite(vals)] = (0, 0, 0, 0)
            bar = image_bar("viridis", bar_label(key, first))     # a scale only (the image is RGBA)
            self.glw.addItem(bar, row=0, col=2)
            set_levels(bar, lo, hi)
        img = pg.ImageItem((rgba.transpose(1, 0, 2) * 255).astype(np.uint8))
        img.setRect(0, 0, x_end, len(rows))
        p.addItem(img)
        p.invertY(True)
        p.setYRange(0, len(rows), padding=0)
        label_rows(p.getAxis("left"), [self.state.label(t) for t in rows], self.font())
        self.glw.ci.layout.setRowStretchFactor(0, 1)

    def _draw_pictures(self, p: pg.PlotItem, series: dict[int, Series], key: str) -> None:
        """An image or a picture of the band for each song, in its row; or why there is none."""
        self._rows = rows = [t for t in self.songs if t in self._x_of]
        if key == "score":
            self.notes_of.show_parts(dict.fromkeys((name for t in rows for name in self._with_notes(series[t])), np.nan))
            series = {t: self._ticked_notes(series[t], NONE_TICKED) for t in rows}
        there = {t: series[t] for t in rows if has_values(series[t])}
        make = self._shape_maker(p, key, {rows.index(t): s for t, s in there.items()})
        for row, tid in enumerate(rows):
            shape = make(there[tid]).placed(self._x_of[tid][0]) if tid in there else None
            if shape is None:
                note = pg.TextItem(NO_MATCH if tid in there else series[tid].why or self._why_missing(key, [tid]), color="#808088", anchor=(0, 0.5))
                note.setPos(0.0, row + 0.5)
                p.addItem(note, ignoreBounds=True)
                continue
            self._shapes[tid] = RowItem(shape, row)
            p.addItem(self._shapes[tid])
        p.invertY(True)
        p.setYRange(0, max(len(rows), 1), padding=0)
        label_rows(p.getAxis("left"), [self.state.label(t) for t in rows], self.font())

    def _shape_maker(self, p: pg.PlotItem, key: str, there: dict[int, Series]) -> Callable[[Series], SongShape]:
        """What makes the picture of a song, alike for all of them ({its row: the song}); and beside the rows, what the colours mean."""
        if key in PICTURES:
            self.glw.addLabel(colours_text({name for s in there.values() for name in who_is_in(key, s)}), row=0, col=2, justify="left", color="#aaaab4")
            span = one_span(there.values()) if key == "score" and there else None
            self._scores = [s.score for s in there.values() if s.score is not None]
            return lambda s: shape_of(key, s, span=span, named=True, outlined=self.reading.outlined())
        scale = scale_of(key, [s.values for s in there.values()])
        said = bar_label(key, next(iter(there.values()))) if there else ""
        bar = image_bar(scale.colours, said)
        self.glw.addItem(bar, row=0, col=2)
        set_levels(bar, scale.low, scale.high)
        p.setAxisItems({"right": RowScale({row: s.rows for row, s in there.items()}, self.font())})
        return lambda s: ImageShape(s.times, s.duration, s.values, s.rows, scale, "dB" if "dB" in said else "")

    # --- time axis, playhead, clicks --------------------------------------------------

    def _fit_x(self) -> None:
        if not self.plots:
            return
        duration = getattr(self, "duration", 0.0) or 1.0
        for p in self.plots:
            limit(p, (0, duration))
        x = self._playhead_x(self.state.position)
        if self.follow.isChecked() and x is not None:
            w = float(self.span.value())
            if self.mode.currentData() == "songs" and self.time_mode.currentData() == "percent":
                w = w / max(self.duration_of(self.state.current_track), 1e-6) * 100
            self.plots[0].setXRange(x - w / 2, x + w / 2, padding=0)
        else:
            self.plots[0].setXRange(0, duration, padding=0)

    def duration_of(self, tid: int) -> float:
        emb = self.state.embedding
        if emb is None or tid not in emb:
            return 0.0
        r = emb.rows(tid)
        return float(emb.times[r][-1] + emb.durations[r][-1])

    def _playhead_x(self, seconds: float) -> float | None:
        cur = self.state.current_track
        if self.mode.currentData() == "walk":
            return self.state.walk_time if self._walk_shown else None
        if self.mode.currentData() == "song":
            return seconds if cur >= 0 and cur == self.track else None
        if cur in self._x_of:
            x = float(self._x_of[cur][0](np.array([seconds]))[0])
            return x if np.isfinite(x) else None
        return None

    def _move_playhead(self, seconds: float) -> None:
        x = self._playhead_x(seconds)
        for line in self.playheads:
            line.setVisible(x is not None)
            if x is not None:
                line.setValue(x)
        if x is not None and self.follow.isChecked() and self.plots:
            self._fit_x()
        if self._surface is not None and self._surface.isVisible():
            if self.mode.currentData() == "walk":
                if getattr(self, "_surface_track", -1) == "walk" and x is not None:
                    self._surface.set_playhead(x)
            elif getattr(self, "_surface_track", -1) == self.state.current_track:
                self._surface.set_playhead(seconds)

    def _hover(self, scene_pos) -> None:
        """A dashed line across all tracks at the mouse, and what is there."""
        plot = next((p for p in self.plots if p.sceneBoundingRect().contains(scene_pos)), None)
        if plot is None:
            self._hide_cursor()
            return
        pos = plot.vb.mapSceneToView(scene_pos)
        x = pos.x()
        for line in self.cursors:
            line.setValue(x)
            line.setVisible(True)
        keys = self.keys()
        i = self.plots.index(plot)
        self.cursor_text.setText(self._describe_x(x, pos.y(), keys[i] if len(keys) == len(self.plots) else ""))

    def _hide_cursor(self) -> None:
        for line in self.cursors:
            line.setVisible(False)
        self.cursor_text.setText("")

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Leave:
            self._hide_cursor()
        return super().eventFilter(obj, event)

    def _under_the_mouse(self, x: float, y: float, key: str) -> tuple[str, list]:
        """In a walk that mixes parts, what the place in this track is of, and the pieces that play it then: in *Who plays* and the
        rivers a part or an instrument, in whichever lanes it plays; elsewhere a lane, that of the harmony if no other."""
        mix, river = self.state.walk_parts, self._shapes.get(key)
        who = players(mix)[int(np.clip(y, 0, len(players(mix)) - 1))] if key == "parts" else ""
        if river is not None and (stream := river.drawn.at(x, y, river.pixel())) >= 0:
            who = river.drawn.streams[stream]
        if who:
            return part_label(who), [p for p in mix.sounding(x).values() if p.source == who]
        rows = [*PARTS][::-1] if key == "walk:songs" else [*PART_LABELS][::-1] if key == "walk:gain" else []
        kind, _, name = key.partition(":")
        lane = rows[int(np.clip(y, 0, len(rows) - 1))] if rows else name if kind == "part" else LINES[key][0] if key in LINES else "rest"
        found, instrument = mix.lanes[lane].piece_at(x), ""
        if found is not None and (instrument := player(found, mix.names)):
            instrument = f" ({instrument.lower()})"
        return mix.names[lane] + instrument, [] if found is None else [found]

    def _describe_mix(self, x: float, y: float, key: str) -> str:
        """A moment of a walk that mixes parts: who plays under the mouse, and of which song."""
        if not 0 <= x < self.state.walk_parts.length:
            return ""
        who, pieces = self._under_the_mouse(x, y, key)

        def said(p) -> str:
            at = float(np.interp(x - p.at, p.laid or np.linspace(0, p.length, len(p.marks)), p.marks))
            return f"{self.state.label(p.track_id)} at {_fmt_precise(at)}" + (f", {moved(p.up)}" if p.up else "")
        return f"▸ {_fmt_precise(x)} · {who}: " + (" and ".join(map(said, pieces)) or "–") + self._chord_text(-1, x)

    def _describe_x(self, x: float, y: float, key: str = "") -> str:
        if self.mode.currentData() == "walk" and self.state.walk_parts is not None:
            return self._describe_mix(x, y, key)
        if self.mode.currentData() == "walk":
            pieces = self.state.walk_pieces
            i = piece_at(pieces, x) if pieces else -1
            if i < 0:
                return ""
            p = pieces[i]
            part = getattr(p, "part", "")
            return (f"▸ {_fmt_precise(x)} · {self.state.label(p.track_id)} at {_fmt_precise(song_time(p, x))}"
                    + (f" · {part}" if part else "") + f" · piece {i + 1}" + self._river_text(x, y, key) + self._chord_text(-1, x))
        if self.mode.currentData() == "song":
            if not 0 <= x <= self.duration:
                return ""
            text = f"▸ {_fmt_precise(x)}"
            part = self._song_part(x) if "form" in self.keys() else None
            if part is not None:
                st, i, times, durations = part
                text += " · " + describe_part(st, times, durations, i)
                if self._picked_part is not None:
                    text += f" · Shift+click to put it on the decks beside part {st.parts[self._picked_part].label}"
            return text + (self._who_text(x, y) if key == "parts" else self._river_text(x, y, key)) + self._leader_text(x) + self._chord_text(self.track, x)
        mode = self.time_mode.currentData()
        text = {"seconds": f"▸ {_fmt_precise(x)}", "percent": f"▸ {x:.1f} %",
                "aligned": f"▸ reference at {_fmt_precise(x)}"}[mode]
        if self._rows and 0 <= int(np.floor(y)) < len(self._rows) and mode != "seconds":
            tid = self._rows[int(np.floor(y))]
            if tid in self._x_of:
                t = float(self._x_of[tid][1](np.array([x]))[0])
                text += (f" · {self.state.label(tid)} at {_fmt_precise(t)}" + self._row_text(tid, x, y, t) + self._chord_text(tid, t)
                         if np.isfinite(t) else f" · {self.state.label(tid)}: no matching moment")
        elif self._rows and 0 <= int(np.floor(y)) < len(self._rows):
            tid = self._rows[int(np.floor(y))]
            text += f" · {self.state.label(tid)}" + self._row_text(tid, x, y, x) + self._chord_text(tid, x)
        return text

    def _row_text(self, tid: int, x: float, y: float, t: float) -> str:
        """" · Saxophone, −4 dB": who is under the mouse in the picture of one of several songs; or " · part B" of its form. `t`: the
        moment of the song that is at x."""
        found = self._shapes[tid].said(x, y) if tid in self._shapes else ""
        form = self._forms.get(tid)
        if form is not None and 0 <= t < form.duration:
            found = f"part {chr(ord('A') + form.values[int(np.searchsorted(form.times, t, side='right')) - 1])}"
        return f" · {found}" if found else ""

    def _who_text(self, x: float, y: float) -> str:
        """" · Saxophone, −4 dB": the part or the instrument under the mouse in *Who plays*, of one song."""
        s = next((s for s in self.images if s.label == track_label("parts")), None)
        if s is None or not 0 <= y < len(s.rows):
            return ""
        level = s.values[min(int(x / s.duration * len(s.values)), len(s.values) - 1), int(y)]
        name = s.rows[int(y)].removeprefix("· ")
        return f" · {name}, " + (f"{level:.0f} dB".replace("-", "−") if level > PLAYS else "not playing")

    def _river_text(self, x: float, y: float, key: str) -> str:
        """" · Saxophone, −4 dB, 38 % of the band": the stream under the mouse, in a river."""
        found = self._shapes[key].describe(x, y) if key in self._shapes else ""
        return f" · {found}" if found else ""

    def _leader_text(self, x: float) -> str:
        """" · tune: saxophone": who carries the tune at a moment of the song shown, if its *Tune* follows its instruments; or that
        the drums play alone."""
        if self._leaders is None:
            return ""
        times, found = self._leaders
        name = found.names[found.who[max(0, int(np.searchsorted(times, x, side="right")) - 1)]]
        return " · drum solo" if name == "drums" else f" · tune: {part_label(name).lower()}"

    def _chord_text(self, tid: int, t: float) -> str:
        """" · A minor, 84 % sure": the chord at time t of a song (-1: of the walk), if the chords are shown."""
        s = self._chords.get(tid)
        found = chord_band.describe(s.times, s.values, t, self.lowest.isChecked()) if s is not None and 0 <= t <= s.duration else ""
        return f" · {found}" if found else ""

    def _song_part(self, x: float):
        """(structure, the part at time x, beat times, durations) of the song shown, or None."""
        emb = self.state.embedding
        if emb is None or self.track < 0 or self.track not in emb:
            return None
        key = (id(emb), self.track)
        if self._form_cache[0] != key:
            self._form_cache = (key, track_structure(emb, self.track))
        st = self._form_cache[1]
        rows = emb.rows(self.track)
        i = part_at(st, emb.times[rows], x)
        return (st, i, emb.times[rows], emb.durations[rows]) if i >= 0 else None

    def _pick_part(self, x: float) -> None:
        """Shift+click on the Form track (one song): the first part is remembered, the second puts both
        on the Audition decks."""
        part = self._song_part(x)
        if part is None:
            return
        st, i, times, durations = part
        if self._picked_part is None or self._picked_part == i:
            self._picked_part = i
            self.cursor_text.setText(f"part {st.parts[i].label} picked: Shift+click another part to put both on "
                                     "the decks")
            return
        cues = [part_bounds(st, times, durations, j)[0] for j in (self._picked_part, i)]
        self._picked_part = None
        self.state.send_to_decks([DeckSpec(self.track, c) for c in cues], replace=True)

    def _click(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier and self.mode.currentData() == "song"
                and "form" in self.keys()):
            p = self.plots[self.keys().index("form")] if len(self.plots) == len(self.keys()) else None
            if p is not None and p.sceneBoundingRect().contains(event.scenePos()):
                self._pick_part(p.vb.mapSceneToView(event.scenePos()).x())
                return
        for p in self.plots:
            if p.sceneBoundingRect().contains(event.scenePos()):
                pos = p.vb.mapSceneToView(event.scenePos())
                self._seek_at(pos.x(), pos.y())
                return

    def _seek_at(self, x: float, y: float) -> None:
        if self.mode.currentData() == "walk":
            if self._walk_pieces():
                self.state.request_walk_seek(max(float(x), 0.0))
            return
        if self.mode.currentData() == "song":
            if self.track >= 0:
                self.state.request_seek(self.track, float(np.clip(x, 0, max(self.duration - 0.1, 0))))
            return
        if self._rows:
            i = int(np.floor(y))
            if not 0 <= i < len(self._rows):
                return
            tid = self._rows[i]
        else:
            cur = self.state.current_track
            tid = cur if cur in self._x_of else (self.songs[0] if self.songs else -1)
        if tid in self._x_of:
            t = float(self._x_of[tid][1](np.array([x]))[0])
            if np.isfinite(t):
                self.state.request_seek(tid, max(t, 0.0))

    # --- the image in a file ----------------------------------------------------------

    def _image_name(self) -> str:
        """What its file is called, unless one chooses another name."""
        if self.mode.currentData() == "songs":
            return image_file.file_name(f"{track_label(self.source.currentData(), self.state.embedding)} of {len(self.songs)} songs")
        return image_file.file_name(f"{'walk' if self.mode.currentData() == 'walk' else self.state.label(self.track)} timelines")

    def _save_image(self) -> None:
        path = image_file.ask(self, "the timelines", self._image_name())
        if path is None:
            return
        try:
            ChartImage(self.glw, self.title.text(), self.info.text(), [*self.playheads, *self.cursors]).save(path)
        except OSError as exc:
            QMessageBox.warning(self, "Save image", str(exc))

    # --- 3D surface -------------------------------------------------------------------

    def attach_surface(self, surface, show) -> None:
        """The 3D surface panel, and a function that shows it (the app owns the panel)."""
        self._surface, self._show_surface = surface, show
        surface.whatChanged.connect(lambda _key: self.feed_surface())

    def _surface_song(self) -> int:
        """The song the 3D surface shows: this panel's song, or in "several songs" mode the reference
        (the focused song if checked, else the first checked one)."""
        if self.mode.currentData() == "song":
            return self.track
        return self.songs[0] if self.songs else -1

    def feed_surface(self) -> None:
        if self._surface is None or self.state.embedding is None:
            return
        if self.mode.currentData() == "walk":
            self._feed_surface_walk()
            return
        tid = self._surface_song()
        if tid < 0 or tid not in self.state.embedding:
            self._surface.clear("No song: click one in the song list")
            return
        key = self._surface.what_key()
        per_frame = self.resolution.currentData() == "frame"
        s = song_series(key, self._context(tid, per_frame), per_frame)
        bands = BAND_CAPTIONS.get(key, "frequency →")
        ticks = [(i, s.rows[i]) for i in range(0, len(s.rows), 12)] if is_note_rows(s.rows) else None
        self._surface_track = tid
        self._surface.set_data(self._uniform(s), s.duration, f"{self.state.label(tid)} · {s.label}",
                               bands=bands, colormap=COLORMAPS.get(key, "viridis"), measure=bar_label(key, s),
                               ticks=ticks)
        if tid == self.state.current_track:
            self._surface.set_playhead(self.state.position)
        else:
            self._surface.playhead.visible = False

    def _feed_surface_walk(self) -> None:
        pieces, mix = self._walk_pieces(), self.state.walk_parts
        if not pieces or any(t not in self.state.embedding for t in (mix.songs() if mix is not None else
                                                                    {p.track_id for p in pieces})):
            self._surface.clear("No walk in this space: start one in the Walks panel")
            return
        key = self._surface.what_key()
        per_frame = self.resolution.currentData() == "frame"
        if mix is not None:
            heard = self.state.heard.get(mix, self.state.walk_time)[0]
            s = mixed_series(key, mix, self._walk_context, self.state.embedding, heard, per_frame, self._walk_cache)
        else:
            frames_for = self._walk_frames(pieces)[0] if per_frame else None
            s = walk_series(key, pieces, self._walk_context, self.state.embedding, per_frame, self._walk_cache,
                            frames_for)
        if s.kind != "image":
            self._surface.clear(f"{s.label} is not an image track")
            return
        ticks = [(i, s.rows[i]) for i in range(0, len(s.rows), 12)] if is_note_rows(s.rows) else None
        self._surface_track = "walk"
        self._surface.set_data(self._uniform(s), s.duration, f"The walk · {s.label}",
                               bands=BAND_CAPTIONS.get(key, "frequency →"), colormap=COLORMAPS.get(key, "viridis"),
                               measure=bar_label(key, s), ticks=ticks)
        self._surface.set_playhead(self.state.walk_time)

    def _open_surface(self) -> None:
        if self._surface is not None:
            self._show_surface()
            self.feed_surface()

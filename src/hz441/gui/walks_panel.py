"""Walks: new music stitched from consecutive pieces of the selection's songs, played live.

The planning is in `walk.py` (no Qt); the walk is played by the shadow's stream (`ShadowStream`,
its clock the master: there is no song to follow) through its own audio output. A walk is planned
in one background thread, a stretch ahead of where it plays (`PLAN_AHEAD`, `PLAN_CHUNK`; a new walk
`FIRST_CHUNK` first, so that it starts soon): endless
walks go on for as long as they play; walks of a set length stop at its end.

While a walk plays, its sounding piece is the program's current song and position (as the Audition
board's sounding deck), so the 3D views, Timelines and Meters follow it. The walk, the player and
the board never play together (`AppState.soundStarted`); Space pauses whichever plays.

The strip of pieces is on the left and the controls on the right (a splitter between them): the
actions (Play, New walk, Keep) above the options in groups (Songs, Walk, Pieces, Sound, Steering;
some with groups nested), each a column of labelled controls, in one column that scrolls.

A walk may start at the focused song's very beginning, and end anywhere, at the focused song (a
journey there) or at a song's end (an `Ending`: routed to its last beats from half a minute before
the length, then played to its real end).

Steering: *momentum*, the *key* (pieces end before their key changes and jumps land within a step
of it round the circle of fifths), a *palette* (a song's few sounds) and an *anchor* (the starting
or focused song, a sound state or the waypoints) weigh each jump; a *journey* routes the walk through the
waypoints (Ctrl+Shift+click in a 3D view), then to the End's song if any, and ends there.

A **song walk** has a form (the Form group: named forms, the start's song's own form, or typed):
parts that come back, planned whole on the planner thread (`song.py`); the strip shows each piece's
part, and a part can be re-rolled (walked anew wherever it comes back).

A walk may **mix parts** (`parts_walk.py`, `parts_sound.py`): the drums, bass, rest and voice of different songs together.
It is planned on the same thread and played by a stream of its own (`self.stream` is whichever plays); the strip becomes four
lanes (`part_lanes.py`), and what follows the walk follows the song whose rest sounds. The options it does not use are greyed.

Keeping a walk: the strip's pieces can be re-rolled from one on (another jump into it, planned on
from there) or removed, and sent to the decks; the walk is exported to WAV, saved as a recipe (JSON,
loaded back as it was: a loaded walk is not planned on, unless re-rolled) or as a playlist of its songs.
"""

from __future__ import annotations

import bisect
import dataclasses
import html
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QPushButton, QScrollArea,
                               QSpinBox, QSplitter, QStackedWidget, QStyle, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..analysis.bars import broken
from ..analysis.keys import CLEAR, place_name
from ..analysis.recurrence import rows_rqa
from ..analysis.song_stats import song_likeness
from ..audition import MAX_DECKS, SR, DeckSpec, typical_moment
from ..parts_sound import PartsStream, render_parts
from ..parts_walk import Material, PartsPlan, PartsWalk, Recorded, Unfit, copied, songs_lacking
from ..parts_walk import from_recipe as parts_from_recipe
from ..parts_walk import to_recipe as parts_to_recipe
from ..shadow import ShadowStream, render_alone, write_wav
from ..song import (INTRO, NAMED_FORMS, OUTRO, SongWalk, form_from_structure, parse_form, part_label, reroll,
                    rows_of, song_from_recipe, song_walk, to_song_recipe)
from ..blocks import BLOCKS, CHORDS, LABELS, PRESENT, PRESENT_CHORDS, SCORES, SPACE, WEIGHTED, as_weights, score_weights
from ..walk import (ENDING_LEAD, PRESETS, Ending, Walker, WalkOptions, from_recipe, recipe_notes,
                    recipe_options, remove, rows_near,
                    song_end_rows, song_rows, song_states, to_recipe)
from .across_panel import _save_playlist
from .audition_panel import BUFFER_FRAMES, AudioEngine
from .part_lanes import NAMES, PartLanes
from .picker import PickerCombo
from .space_pool import SpacePool
from .state import AppState

LATENCY = BUFFER_FRAMES / SR
FOLLOW_AFTER = 1.0      # s a piece sounds before the one-song views follow it (Follow the walk)
PREFETCH = 4           # pieces (the current one and the next) analysed ahead for the Meters
PLAN_AHEAD = 20.0      # s: plan more when less than this is planned ahead of the walk
PLAN_CHUNK = 30.0      # s planned at a time
FIRST_CHUNK = 10.0     # s planned before a new walk starts (planning ahead takes longer: it starts as soon)
PREFETCH_MS = 250
JOURNEY_MAX = 1800.0   # s: a journey is planned at once, up to this long
CUSTOM = "Custom"
KEY_TIP = ("Hold the key: each piece ends before its key changes, and jumps land at most one step round the "
           "circle of fifths from the key the piece held (a major key and its relative minor count as one), so "
           "the walk modulates to neighbouring keys instead of cutting across. Passages with no clear key "
           "(drums, noise) join anything")
BAR_TIP = ("Keep the bar: a jump lands on the beat that was due (after beat 2, beat 3), so the count goes on across "
           "songs. Between songs whose bars differ in length, it waits for the bar to end and lands on a first beat. "
           "Passages whose bar is not clear join anything. off: jumps land on any beat")
GROUP_TIPS = {                       # the option groups beside the strip
    "Songs": "Where the walk goes: the space it is judged in and the songs it may use",
    "Walk": "Where it starts, how long it lasts, the waypoints it passes and how it ends",
    "Parts": "The drums, bass, voice and rest of different songs together, for songs separated into parts",
    "Form": "A song walk: parts that come back, as songs have (or a free walk)",
    "Pieces": "How the walk is cut and joined (what presets set)",
    "Judge jumps by": "What a jump must keep: the blocks of measures it is judged on, and how much each "
                      "counts (only their ratios matter)",
    "Sound": "Tempo, beat and crossfade",
    "Steering": "Momentum, key, bar, quiet landings, palette and anchor: what weighs each jump",
}
LENGTHS = [(0, "Endless"), (60, "1 min"), (120, "2 min"), (300, "5 min"), (600, "10 min"), (1800, "30 min")]
STARTS = {"now": "The playing moment", "focus": "The focused song", "beginning": "The focused song's beginning",
          "state": "A sound state"}
ENDS = {"anywhere": "Anywhere", "focus": "At the focused song", "song_end": "End of a song"}
ANCHORS = {"start": "the starting song", "focus": "the focused song", "state": "a sound state",
           "waypoints": "the waypoints"}
JOURNEYS = {"off": "None", "waypoints": "Through the waypoints"}
FORMS = {"free": "Free walk", **{name: name for name in NAMED_FORMS}, "structure": "From the start's song",
         "custom": "Custom…"}
MIXES = {"off": "Off", "patchwork": "Patchwork of parts", "handover": "Handover"}
MIX_TIPS = {"off": "One song at a time, whole",
            "patchwork": "The drums, bass, rest and voice each go from song to song by themselves, on one beat; the bass and "
                         "the voice agree with the chords of the rest",
            "handover": "One song at a time; the next one comes in part by part: drums, bass, rest and voice"}
PIECE_TIP = ("How long pieces last: each ends between half and twice this (about 15 % above it, typically), at the beat where "
             "its jump joins best (sooner at a song's end, before silence or before its key changes)")
MIX_PIECE_TIP = ("How long a part stays with a song, in whole bars. Patchwork of parts: the bass and the voice this long, the "
                 "drums and the rest twice as long. Handover: how long a song stays, or up to twice that. The shorter, the "
                 "better the chords agree")
NOT_SEPARATED = "No song is separated into parts yet: Music → Separate into parts…"
MIX_PIECE = 8.0           # s: the pieces' length while parts are mixed, at first (kept apart from the other walks')
FEW_SONGS = 30            # with fewer songs to mix than this, it is said why
EXPORT_FADE = 3.0         # s: a walk that mixes parts and has no end of its own fades out over this in a file
DEFAULT_CUSTOM = "A32 B32 x x C24 x x x"
BAR_SURE = 0.6            # a piece's beat of the bar is named from this sure on
COLUMNS = ["At", "Part", "Song", "From", "Beats", "Junction", "Seam"]
PART_COL, SONG_COL = 1, 2
UNSAVED = ("weights",)          # options saved apart (the weights: as text, with the score's name)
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
JUNCTION_TIP = ("How well the jump into the piece joins: in units of a typical distance between two beats on "
                "the blocks jumps are judged by (0: as the song itself goes on; 1: as far as two beats at random)")
SEAM_TIP = ("How smooth the jump is on a fixed ruler, whatever the blocks judge it: the change from the last beat "
            "played to the first beat landed, on all nine blocks alike, as a percentile of the changes between "
            "consecutive beats within songs (50: as ordinary as a song's next beat; 0: smaller than any; "
            "100: larger than any)")
PRESET_TIPS = {
    "Collage": "Pieces of half a second (about a beat): a collage of many songs",
    "Patchwork": "Pieces of about 2 s, each a continuation of what would have come next",
    "Drift": "Pieces of about 4 s cut at the best jump, judged on 4 beats back and 2 ahead",
    "Wander": "Shorter pieces (about 2 s), lightly smoothed: moves around more",
    "DJ": "Long pieces (about 12 s) joined at the best place, crossfaded over a beat, holding the key",
}


@dataclasses.dataclass
class _Made:
    """What a walk is made with (kept for its re-rolls and its recipe)."""
    emb: object
    pool: list | None
    pool_key: str
    options: WalkOptions
    goals: list = dataclasses.field(default_factory=list)   # journey: arrays of rows
    anchor: object = None                                    # rows, or None: the starting song
    ending: object = None                                    # walk.Ending, or None
    form: object = None                                      # a song walk: song.Form, or "structure"


def _clock(seconds: float) -> str:
    m, s = divmod(int(max(0.0, seconds)), 60)
    return f"{m}:{s:02d}"


class _Row:
    """A row of a form (its label and field), shown or hidden whole."""

    def __init__(self, form: QFormLayout, field: QWidget):
        self.form, self.field = form, field

    def setVisible(self, on: bool) -> None:  # noqa: N802 - as QWidget's
        self.form.setRowVisible(self.field, on)

    def isVisibleTo(self, widget: QWidget) -> bool:  # noqa: N802
        return self.field.isVisibleTo(widget)


def _row_of(*widgets) -> QWidget:
    """Widgets side by side, as one field of a form."""
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    for w in widgets:
        row.addWidget(w)
    row.addStretch(1)
    return box


def _group(title: str, rows, handles: dict, nested=()) -> QGroupBox:
    """A group box: a form of labelled controls (a bare widget spans the row), then nested groups
    under it.
    Each row's handle goes into `handles` by its label, also as "title/label"."""
    box = QGroupBox(title)
    v = QVBoxLayout(box)
    v.setContentsMargins(6, 4, 6, 4)
    v.setSpacing(4)
    form = QFormLayout()
    form.setVerticalSpacing(3)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    form.setContentsMargins(0, 0, 0, 0)
    for r in rows:
        if isinstance(r, tuple):
            label, field = r
            form.addRow(label, field)
            handles.setdefault(label, _Row(form, field))
            handles[f"{title}/{label}"] = _Row(form, field)
        else:
            form.addRow(r)
    v.addLayout(form)
    for child in nested:
        v.addWidget(child)
    return box


def _preset_of(o: WalkOptions) -> str:
    """The preset these options are (the options presets leave alone aside), or Custom."""
    d = WalkOptions()
    o = dataclasses.replace(o, seed=0, other_songs=False, tempo="free", beat=0.0, momentum=0.0, anchor=0.0,
                            palette=0.0, palette_size=0, bar=d.bar, quiet=d.quiet, plan_ahead=d.plan_ahead, weights=d.weights,
                            mix=d.mix, mix_keys=d.mix_keys, mix_stretch=d.mix_stretch)
    return next((n for n, p in PRESETS.items() if p == o), CUSTOM)


def _parse_weights(text) -> tuple:
    """Weights saved as text ("harmony:1,timbre:0.5"); none (Present) if empty or unreadable."""
    try:
        pairs = [item.split(":") for item in str(text or "").split(",") if item]
        return as_weights({k: float(v) for k, v in pairs})
    except (TypeError, ValueError):
        return ()


class _Planner(QObject):
    """Starts walks, plans them on and rebuilds them (`resume`), in one background thread."""

    planned = Signal(int, object, object, str)   # generation, walk, new pieces, error
    found = Signal(int, object, object, object)  # generation, walk, a piece of it, another for its place (None: nothing fits)
    preparing = Signal(int)                      # generation: the map of joins is being built (journeys, anchor)

    def __init__(self, blocks, material, parent=None):
        super().__init__(parent)
        self._blocks = blocks                    # emb -> the blocks its walks judge jumps on (`Project.walk_blocks`)
        self._read_material = material           # emb, tracks -> what walks that mix parts choose from (`Project.parts_material`)
        self._material: tuple[object, Material] | None = None       # the space's, and the space it is of
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="walk-plan")
        self._walker: Walker | None = None
        self._key = None
        self.gen = 0

    @property
    def walker(self) -> Walker | None:
        """The last walker built (song walks keep none of their own)."""
        return self._walker

    def _walker_for(self, emb, tracks, pool, gen: int, options: WalkOptions, goals=(), ending=None) -> Walker:
        key = (id(emb), None if pool is None else frozenset(pool))
        if self._walker is None or self._key != key or self._walker.emb is not emb:
            self._walker, self._key = None, None
            self._walker, self._key = Walker(emb, tracks, self._blocks(emb), pool), key
        walker = self._walker
        if walker.needs_map(options, goals, ending) and not walker.has_map(options):
            self.preparing.emit(gen)
            walker.journey_map(options, cancelled=lambda: gen != self.gen)
        return walker

    def start(self, emb, tracks, pool, row: int, options: WalkOptions, seconds: float, goals=(),
              anchor=None, ending=None, lead_in: bool = False) -> int:
        self.gen += 1
        gen = self.gen

        def job():
            walk = self._walker_for(emb, tracks, pool, gen, options, goals, ending).start(
                row, options, goals, anchor, ending, lead_in)
            return walk, walk.more(seconds, cancelled=lambda: gen != self.gen, extend=False)

        self._pool.submit(self._run, gen, job)
        return gen

    def resume(self, emb, tracks, pool, pieces, options: WalkOptions, seconds: float,
               avoid=(), attempt: int = 0, goals=(), anchor=None, ending=None) -> int:
        """A walk rebuilt from kept pieces (`Walker.resume`), planned `seconds` on: the planned
        signal brings it with the new pieces (the kept ones are in its plan already)."""
        self.gen += 1
        gen = self.gen

        def job():
            walk = self._walker_for(emb, tracks, pool, gen, options, goals, ending).resume(
                pieces, options, avoid, attempt, goals, anchor, ending)
            new = walk.more(seconds, cancelled=lambda: gen != self.gen, extend=False) if seconds > 0 else []
            return walk, new

        self._pool.submit(self._run, gen, job)
        return gen

    def song(self, emb, tracks, pool, row: int, options: WalkOptions, form, lead_in: bool, ending, anchor) -> int:
        """A song walk planned whole (`song.song_walk`); `form` a Form, or "structure": the start's
        song's own. The planned signal brings the SongWalk (its pieces in its plan)."""
        self.gen += 1
        gen = self.gen

        def job():
            walker = self._walker_for(emb, tracks, pool, gen, options, ending=ending)
            f = form
            if f == "structure":
                from ..analysis.structure import track_structure
                f = form_from_structure(track_structure(emb, int(emb.segment_owner(np.array([row]))[0])))
            return song_walk(walker, row, f, options, lead_in, ending, cancelled=lambda: gen != self.gen,
                             anchor=anchor), []

        self._pool.submit(self._run, gen, job)
        return gen

    def mix(self, emb, tracks, pool, row: int, options: WalkOptions, seconds: float, length: float | None) -> int:
        """A walk that mixes parts from the beat at `row`, `length` s long (None: endless), its first `seconds` planned."""
        self.gen += 1
        gen = self.gen

        def job():
            if self._material is None or self._material[0] is not emb:
                self._material = None
                self._material = emb, self._read_material(emb, tracks)
            walk = PartsWalk(self._material[1], row, options, pool, length)
            return walk, walk.more(seconds, cancelled=lambda: gen != self.gen, extend=False)

        self._pool.submit(self._run, gen, job)
        return gen

    def reroll_part(self, emb, tracks, pool, song: SongWalk, label: str) -> int:
        """The song walk with a part walked anew (`song.reroll`)."""
        self.gen += 1
        gen = self.gen

        def job():
            walker = self._walker_for(emb, tracks, pool, gen, song.options, ending=song.ending)
            return reroll(walker, song, label, cancelled=lambda: gen != self.gen), []

        self._pool.submit(self._run, gen, job)
        return gen

    def another(self, walk: PartsWalk, piece, avoid) -> None:
        """Another piece for the place of one, in a walk that mixes parts (`found` follows)."""
        gen = self.gen

        def job():
            if gen == self.gen:
                try:
                    new = walk.another(piece, avoid)
                except Exception:  # noqa: BLE001 - as when nothing fits: the piece stays
                    new = None
                self.found.emit(gen, walk, piece, new)

        self._pool.submit(job)

    def more(self, walk, seconds: float) -> None:
        gen = self.gen
        self._pool.submit(self._run, gen, lambda: (walk, walk.more(seconds, cancelled=lambda: gen != self.gen,
                                                                    extend=False)))

    def _run(self, gen: int, job) -> None:
        if gen != self.gen:
            return
        try:
            walk, pieces = job()
        except Unfit as exc:
            self.planned.emit(gen, None, None, str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            self.planned.emit(gen, None, None, f"{type(exc).__name__}: {exc}")
            return
        if gen == self.gen:
            self.planned.emit(gen, walk, pieces, "")

    def cancel(self) -> None:
        self.gen += 1

    def forget(self) -> None:
        """The next walk builds its walker anew (the songs' chords have changed)."""
        self._key = None
        self._pool.submit(self._forget_material)         # (in its thread: it may be reading it)

    def _forget_material(self) -> None:
        self._material = None

    def shutdown(self) -> None:
        self.gen += 1
        self.blockSignals(True)
        self._pool.shutdown(wait=False, cancel_futures=True)


class _FitColumn(QObject):
    """A table column as wide as its longest entry, but no wider than the room the other columns leave
    (then it elides), so a wide panel keeps the columns side by side and a narrow one needs no scrolling."""

    def __init__(self, table: QTableWidget, column: int):
        super().__init__(table)
        self.table, self.column = table, column
        table.viewport().installEventFilter(self)
        table.horizontalHeader().sectionResized.connect(self._other_resized)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Resize:
            self.update()
        return False

    def _other_resized(self, index: int, _old: int, _new: int) -> None:
        if index != self.column:
            self.update()

    def update(self) -> None:
        table, header = self.table, self.table.horizontalHeader()
        others = sum(header.sectionSize(c) for c in range(table.columnCount())
                     if c != self.column and not header.isSectionHidden(c))
        room = table.viewport().width() - others
        need = max(table.sizeHintForColumn(self.column), header.sectionSizeHint(self.column))
        header.resizeSection(self.column, max(min(need, room), header.minimumSectionSize(), 60))


class WalksPanel(QWidget):
    _exported = Signal(str, str)      # path, error ("" when saved)
    _measured = Signal(object, object)   # (walk key, its recurrence or None), from a worker

    def __init__(self, state: AppState, player, parent=None):
        super().__init__(parent)
        self.state, self.player = state, player
        self.whole_stream, self.parts_stream = ShadowStream(), PartsStream()    # walks of whole songs, and of parts
        self.whole_stream.pan = 0.0   # (the shadow's default is to the right)
        self.stream = self.whole_stream                     # the one of the walk there is
        self.engine = AudioEngine(SimpleNamespace(render=lambda n: self.stream.render(n)), self, name="walk-audio")
        self.planner = _Planner(lambda emb: state.project.walk_blocks(emb, state.sel),
                                lambda emb, tracks: state.project.parts_material(emb, tracks, state.sel), self)
        self.planner.planned.connect(self._on_planned)
        self.planner.found.connect(self._on_found)
        for changed in (state.partsChanged, state.partNotesRead, state.chordsHeard):
            changed.connect(self._on_chords_changed)
        self.planner.preparing.connect(self._on_preparing)
        self.walk = None              # the walk playing (walk.Walk), planned on in the background
        self.playing = False
        self._planning = False
        self._play_when_planned = False
        self._over = False
        self._paths: dict[int, str] = {}
        self._moments: list[tuple[int, float, float]] = []   # published for the 3D views (AppState.walk)
        self._space_name = ""
        self._closed = False
        self._loading = False
        self._row_playing = -1
        self._now_piece = None
        self._made: _Made | None = None   # what the walk is made with
        self._frozen = False          # a loaded recipe: played as it is, not planned on
        self._replace: float | None = None   # a rebuilt walk is coming: where to play it from
        self._tried: dict[tuple[int, int], set[int]] = {}   # re-rolls: jumps tried after a piece
        self._note = ""               # said once after the next plan (what a loaded recipe left out)
        self._export_pool = ThreadPoolExecutor(1, thread_name_prefix="walk-export")
        self._exporting = False
        self._exported.connect(self._on_exported)
        # The walk read as a song (its recurrence measures), measured in a worker as it grows.
        self._likeness_pool = ThreadPoolExecutor(1, thread_name_prefix="walk-likeness")
        self._made_current: int | None = None  # the song the walk made the player's current one
        self._likeness: tuple = (None, "")     # (walk key, sentence) last measured
        self._likeness_wanted = None           # the walk key being measured
        self._measured.connect(self._on_measured)

        # --- widgets ---
        self.play_button = QPushButton()
        self.play_button.setToolTip("Play or pause the walk (a new one if there is none)")
        self.play_button.clicked.connect(self.toggle)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop))
        self.stop_button.setToolTip("End the walk: it stops, the views no longer draw it, and the song it was "
                                    "playing leaves the player (Play or Ctrl+click starts a new one)")
        self.stop_button.clicked.connect(self.stop)
        self.new_button = QPushButton("New walk")
        self.new_button.setToolTip("Start a new walk from the chosen start, with the options as they are")
        self.new_button.clicked.connect(lambda: self.new_walk())   # (not Qt's 'checked' as the start)
        self.keep_button = QPushButton("Keep")
        self.keep_button.setToolTip("Export the walk as audio, save or load it as a recipe, or save a "
                                    "playlist of its songs")
        self.keep_menu = QMenu(self)
        self.export_action = self.keep_menu.addAction("Export as WAV…", self._ask_export)
        self.export_action.setToolTip("The walk as planned so far, as a WAV file")
        self.keep_menu.addSeparator()
        self.save_action = self.keep_menu.addAction("Save the recipe…", self._ask_save_recipe)
        self.save_action.setToolTip("The walk's pieces and options as a file, to load it back as it is")
        self.keep_menu.addAction("Load a recipe…", self._ask_load_recipe)
        self.keep_menu.addSeparator()
        self.playlist_action = self.keep_menu.addAction("Save a playlist of its songs…", self._ask_playlist)
        self.keep_menu.setToolTipsVisible(True)
        self.keep_menu.aboutToShow.connect(self._update_keep)
        self.keep_button.setMenu(self.keep_menu)
        self.follow = QCheckBox("Follow the walk")
        self.follow.setToolTip("The Song and Portraits panels and Timelines' one song show the song the walk "
                               "plays, its playhead where the walk is in it (each piece once it has played "
                               f"{FOLLOW_AFTER:g} s, so the briefest are skipped). Clicking a song shows it "
                               "until the next piece")
        self.follow.setChecked(QSettings().value("walks/follow", True, type=bool))
        self.follow.toggled.connect(self._on_follow)
        self._followed = None                       # the piece the views were last made to follow
        self.preset = QComboBox()
        for name in PRESETS:
            self.preset.addItem(name, name)
            self.preset.setItemData(self.preset.count() - 1, PRESET_TIPS.get(name, ""), Qt.ItemDataRole.ToolTipRole)
        self.preset.addItem(CUSTOM, CUSTOM)
        self.preset.setToolTip("Useful combinations of the options; changing an option makes it Custom")
        self.chooser = SpacePool(state, "walks", "the walk", self)
        self.space, self.pool = self.chooser.space, self.chooser.pool
        self.other_songs = QCheckBox("Other songs only")
        self.other_songs.setToolTip("Never jump within the song playing (nor to another version of it)")

        self.start_from = QComboBox()
        for key, label in STARTS.items():
            self.start_from.addItem(label, key)
        self.start_from.setToolTip("Where a new walk starts: the moment playing now (in the player, on the "
                                   "decks or in a walk), the focused song's most typical moment, its very "
                                   "beginning (so the walk starts as a song does), or a long stretch of a "
                                   "sound state")
        self.state_box = PickerCombo()
        self.state_box.setToolTip("The sound state a new walk starts in (type to search its name)")
        self.length = QComboBox()
        for seconds, label in LENGTHS:
            self.length.addItem(label, seconds)
        self.length.setToolTip("How long a walk lasts; an endless one is planned on while it plays")
        self.end = QComboBox()
        for key, label in ENDS.items():
            self.end.addItem(label, key)
        self.end.setToolTip("Where the walk ends. Anywhere: where its length runs out. At the focused song: "
                            "it is routed there and ends a little after it arrives (whatever the length). "
                            "End of a song: it walks freely until about half a minute before its length "
                            "(at once if endless), then is routed to the song's last beats and plays on to "
                            "its real end, fade included. A song walk: after its last part, Anywhere fades "
                            "out; the others are routed to the song's end (the chosen song's, else the focused song's, else the "
                            "start's song's)")
        self.end_song = PickerCombo()
        self.end_song.setToolTip("The song whose end the walk ends with (type to search)")

        self.mix = QComboBox()
        for key, label in MIXES.items():
            self.mix.addItem(label, key)
            self.mix.setItemData(self.mix.count() - 1, MIX_TIPS[key], Qt.ItemDataRole.ToolTipRole)
        self.mix.setToolTip("Mix the parts of different songs: " + "; ".join(
            f"{MIXES[k]}: {MIX_TIPS[k][0].lower() + MIX_TIPS[k][1:]}" for k in ("patchwork", "handover"))
            + ". For songs separated into parts whose bars have four beats. What jumps are judged on, the form, the journey, "
            "the end and the steering do not apply")
        self.mix_keys = QSpinBox(minimum=0, maximum=3, suffix=" semitones", specialValueText="not at all")
        self.mix_keys.setToolTip("How far a piece may be moved up or down so that its chords agree with what sounds. More finds "
                                 "better matches, but changes the colour of a voice. The drums are never moved")
        self.mix_stretch = QSpinBox(minimum=1, maximum=50, suffix=" %")
        self.mix_stretch.setToolTip("How much faster or slower than in its song a piece may be played, to follow the walk's beat")
        self._other_piece = MIX_PIECE       # the pieces' length of the walks not chosen now: those that mix parts, or the others
        self._mixing = False

        self.form = QComboBox()
        for key, label in FORMS.items():
            self.form.addItem(label, key)
            if key in NAMED_FORMS:
                self.form.setItemData(self.form.count() - 1, NAMED_FORMS[key], Qt.ItemDataRole.ToolTipRole)
        self.form.setToolTip("A song walk: parts that come back, as in a song. Each part is the walk going on "
                             "the first time; after, it replays what it played, joined at the best cut. Free "
                             "walk: no form. From the start's song: the form of the song the walk starts in. "
                             "Custom: typed. The form sets the length; the Palette is turned on with it")
        self.form_text = QLineEdit()
        self.form_text.setMinimumWidth(180)
        self.form_text.setToolTip("Parts as letters (A B A C: the same letter, the same part), x for whichever "
                                  "earlier part joins best. After a letter, its length in beats (32 by default) "
                                  "and a tempo: @96 (BPM), @-10% (relative to the song's), @>80 (a gradual "
                                  "change over the part). Example: A32 B24 x x C16@>90 x")

        self.piece = QDoubleSpinBox(minimum=0.25, maximum=60.0, singleStep=0.25, decimals=2, suffix=" s")
        self.regularity = QSpinBox(minimum=0, maximum=100, singleStep=10, suffix=" %", specialValueText="off")
        self.regularity.setToolTip("How much pieces keep to the length: lengths away from it cost (at 100 %, "
                                   "half or twice the length costs as much as a typical jump)")
        self.plan_ahead = QComboBox()
        for n, label in ((0, "off"), (2, "2 pieces"), (3, "3 pieces")):
            self.plan_ahead.addItem(label, n)
        self.plan_ahead.setToolTip("Before each jump, try the best few on copies of the walk this many pieces "
                                   "on, and take the first move of the best route: smoother joins, about five "
                                   "times the planning (2 pieces), more for 3")
        self.judge = QComboBox()
        for name in NAMED_SCORES:
            self.judge.addItem(name, name)
            self.judge.setItemData(self.judge.count() - 1, SCORE_TIPS.get(name, ""), Qt.ItemDataRole.ToolTipRole)
        self.judge.addItem(CUSTOM, CUSTOM)
        self.judge.setToolTip("Which blocks of measures a jump is judged on: a starting point (Present: as "
                              "before); changing a weight makes it Custom")
        self.weight_boxes: dict[str, QSpinBox] = {}
        for b in WEIGHTED:
            box = QSpinBox(minimum=0, maximum=1000, singleStep=10, suffix=" %", specialValueText="off")
            box.setToolTip(f"How much {LABELS[b].lower()} counts in judging a jump (relative to the others; "
                           "off: not at all, nor searched)")
            self.weight_boxes[b] = box
        self.weight_boxes[CHORDS].setToolTip("How much it counts that a jump lands on the chord that was due (off: not at all). "
                                             "It needs songs whose chords have been heard (Music menu), or that are separated; "
                                             "any other counts as being on another chord")
        self.look_back = QSpinBox(minimum=0, maximum=16, suffix=" beats")
        self.look_back.setToolTip("Smoothness: the beats just played are compared with what precedes each "
                                  "candidate in its own song")
        self.look_ahead = QSpinBox(minimum=1, maximum=16, suffix=" beats")
        self.look_ahead.setToolTip("Continuation: what would have come next in the song being left is compared "
                                   "with each candidate and its following beats")
        self.variety = QSpinBox(minimum=1, maximum=20)
        self.variety.setToolTip("Pick among the best N jumps, weighted towards the best (1: always the best)")
        self.seed = QSpinBox(minimum=0, maximum=9999)
        self.seed.setToolTip("Another seed, another walk (with variety above 1); the same seed gives the "
                             "same walk")
        self.no_repeat = QSpinBox(minimum=0, maximum=50, suffix=" pieces")
        self.no_repeat.setToolTip("A song is not jumped to again within this many pieces (the song playing "
                                  "counts: with this on, the walk never jumps within it)")
        self.tempo = QComboBox()
        self.tempo.addItem("Free", "free")
        self.tempo.addItem("Stretch", "stretch")
        self.tempo.setToolTip("Free: every beat at its own length. Stretch: every piece stretched (pitch "
                              "kept) so its beats last the walk's beat (folded by factors of 2)")
        self.bpm = QSpinBox(minimum=0, maximum=300, suffix=" BPM", specialValueText="the start's")
        self.bpm.setToolTip("Stretch: the walk's tempo (beats per minute); by default the starting song's")
        self.crossfade = QDoubleSpinBox()
        self.crossfade.setToolTip("Crossfade at each jump")
        self.crossfade_unit = QComboBox()
        self.crossfade_unit.addItems(["ms", "beats"])
        self.crossfade_unit.setToolTip("In milliseconds, or in beats of the walk")

        self.momentum = QSpinBox(minimum=0, maximum=100, singleStep=10, suffix=" %", specialValueText="off")
        self.momentum.setToolTip("Prefer jumps that carry on in the direction the walk has been heading in the "
                                 "space, so it travels rather than circles")
        self.key = QSpinBox(minimum=0, maximum=100, singleStep=25, suffix=" %", specialValueText="off")
        self.key.setToolTip(KEY_TIP)
        self.bar = QSpinBox(minimum=0, maximum=100, singleStep=25, suffix=" %", specialValueText="off")
        self.bar.setToolTip(BAR_TIP)
        self.quiet = QSpinBox(minimum=0, maximum=100, singleStep=25, suffix=" %", specialValueText="off")
        self.quiet.setToolTip("Avoid landing where the music is far quieter than at the start (more than the "
                              "12 dB the walk's gain can make up); off: quiet passages come as they are")
        self.palette_box = QSpinBox(minimum=0, maximum=100, singleStep=10, suffix=" %", specialValueText="off")
        self.palette_box.setToolTip("Keep the walk to a song's few sounds: once it has played the palette's size "
                                    "in sound states, jumps into states it has not played cost more, so it sounds "
                                    "like one piece rather than a medley (it still draws on many songs)")
        self.palette_size = QSpinBox(minimum=0, maximum=256, specialValueText="auto")
        self.palette_size.setToolTip("Sound states the walk plays freely before new ones cost; auto: as many as "
                                     "this space's songs play (their median)")
        self.anchor = QSpinBox(minimum=0, maximum=100, singleStep=10, suffix=" %", specialValueText="off")
        self.anchor.setToolTip("Prefer jumps near the anchor, so the walk does not drift away for good")
        self.anchor_to = QComboBox()
        for key, label in ANCHORS.items():
            self.anchor_to.addItem(label, key)
        self.anchor_to.setToolTip("What the anchor pulls towards: the song the walk starts in, the focused "
                                  "song, a sound state, or the waypoints (Ctrl+Shift+click in a 3D view)")
        self.anchor_state = PickerCombo()
        self.anchor_state.setToolTip("The sound state the anchor pulls towards (type to search its name)")
        self.journey = QComboBox()
        for key, label in JOURNEYS.items():
            self.journey.addItem(label, key)
        self.journey.setToolTip("A journey through the waypoints (in order), jumping through other songs where "
                                "that joins better than going straight there; it ends a little after the last "
                                "(whatever the length), unless an End comes after them")
        self.waypoints_label = QLabel()
        self.waypoints_label.setToolTip("Ctrl+Shift+click in a 3D view adds a waypoint (the beat clicked, or "
                                        "the one drawn nearest); a journey passes within a few beats of each")
        self.clear_waypoints = QPushButton("Clear")
        self.clear_waypoints.setToolTip("Forget the waypoints")
        self.clear_waypoints.clicked.connect(state.clear_waypoints)

        self.now = QLabel()
        self.now.setTextFormat(Qt.TextFormat.RichText)
        self.now.setToolTip("The piece playing now; its junction: " + JUNCTION_TIP[0].lower() + JUNCTION_TIP[1:]
                            + "; its seam: " + SEAM_TIP[0].lower() + SEAM_TIP[1:])
        self.strip = QTableWidget(0, len(COLUMNS))
        self.strip.setHorizontalHeaderLabels(COLUMNS)
        self.strip.setColumnHidden(PART_COL, True)     # (song walks)
        self.strip.verticalHeader().setVisible(False)
        self.strip.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.strip.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.strip.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.strip.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.strip.customContextMenuRequested.connect(self._strip_menu)
        header = self.strip.horizontalHeader()
        self.strip.horizontalHeaderItem(COLUMNS.index("Junction")).setToolTip(JUNCTION_TIP)
        self.strip.horizontalHeaderItem(COLUMNS.index("Seam")).setToolTip(SEAM_TIP)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(SONG_COL, QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)     # spare room stays after the last column, not inside Song
        self._song_fit = _FitColumn(self.strip, SONG_COL)
        self.strip.setToolTip("The walk's pieces: where each starts in the walk, its part (a song walk: B2 is "
                              "part B's second time), its song and where in it, its length and how well it "
                              "joins the one before (lower is closer; — after a removed piece). Double-click a "
                              "piece to hear the original song from there; right-click to re-roll the walk "
                              "from it (a song walk: its part), remove it or send it to the decks")
        self.strip.cellDoubleClicked.connect(self._play_original)
        self.lanes = PartLanes(state.label, state.color)            # a walk that mixes parts
        self.lanes.clicked.connect(self._play_from)
        self.lanes.menuRequested.connect(self._lanes_menu)
        self.strips = QStackedWidget()
        self.strips.addWidget(self.strip)
        self.strips.addWidget(self.lanes)
        self.status = QLabel()
        self.status.setStyleSheet("color: gray;")
        self.status.setWordWrap(True)

        crossfade = _row_of(self.crossfade, self.crossfade_unit)
        new_seed = QPushButton("New")
        new_seed.setToolTip("A new seed: another walk")
        new_seed.clicked.connect(lambda: self.seed.setValue((self.seed.value() + 1) % 10000))
        self.seed_row = _row_of(self.seed, new_seed)
        waypoints = _row_of(self.waypoints_label, self.clear_waypoints)
        # The strip on the left; on the right the actions and the options in groups (some nested),
        # each a column of labelled controls, in one column that scrolls. The splitter is remembered.
        rows: dict[str, _Row] = {}
        cuts = _group("Cuts", [("Length:", self.piece), ("Regularity:", self.regularity)], rows)
        jumps = _group("Jumps", [("Look back:", self.look_back), ("Look ahead:", self.look_ahead),
                                 ("Variety:", self.variety), ("Seed:", self.seed_row),
                                 ("No repeats:", self.no_repeat), ("Plan ahead:", self.plan_ahead)], rows)
        palette = _group("Palette", [("Strength:", self.palette_box), ("Size:", self.palette_size)], rows)
        anchor = _group("Anchor", [("Strength:", self.anchor), ("To:", self.anchor_to),
                                   ("State:", self.anchor_state)], rows)
        self.groups = {
            "Songs": _group("Songs", [("Space:", self.space), ("Songs:", self.pool), self.other_songs], rows),
            "Walk": _group("Walk", [("Start:", self.start_from), ("State:", self.state_box),
                                    ("Length:", self.length), ("Journey:", self.journey), ("Waypoints:", waypoints),
                                    ("End:", self.end), ("Song:", self.end_song)], rows),
            "Parts": _group("Parts", [("Mix parts:", self.mix), ("Change key by:", self.mix_keys),
                                      ("Stretch by:", self.mix_stretch)], rows),
            "Form": _group("Form", [("Form:", self.form), ("Parts:", self.form_text)], rows),
            "Pieces": _group("Pieces", [("Preset:", self.preset)], rows, nested=[cuts, jumps]),
            "Judge jumps by": _group("Judge jumps by", [("Score:", self.judge)] + [
                (f"{LABELS[b]}:", box) for b, box in self.weight_boxes.items()], rows),
            "Sound": _group("Sound", [("Tempo:", self.tempo), ("Beat:", self.bpm), ("Crossfade:", crossfade)], rows),
            "Steering": _group("Steering", [("Momentum:", self.momentum), ("Key:", self.key),
                                            ("Bar:", self.bar), ("Quiet landings:", self.quiet)], rows,
                               nested=[palette, anchor]),
        }
        for name, tip in GROUP_TIPS.items():
            self.groups[name].setToolTip(tip)
        self.bpm_pair = rows["Beat:"]
        self.state_pair, self.end_song_pair = rows["Walk/State:"], rows["Song:"]
        self.anchor_state_row = rows["Anchor/State:"]
        self.form_text_row = rows["Parts:"]
        self.mix_rows = [rows["Change key by:"], rows["Stretch by:"]]
        self.crossfade_row = crossfade
        actions = QHBoxLayout()
        for w in (self.play_button, self.stop_button, self.new_button, self.keep_button):
            actions.addWidget(w)
        actions.addSpacing(8)
        actions.addWidget(self.follow)
        actions.addStretch(1)
        holder = QWidget()
        column = QVBoxLayout(holder)                  # one column, scrolled
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        for box in self.groups.values():
            column.addWidget(box)
        column.addStretch(1)
        scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        scroll.setWidget(holder)
        controls = QWidget()
        cl = QVBoxLayout(controls)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addLayout(actions)
        cl.addWidget(scroll, 1)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.now)
        self.now.setVisible(False)
        ll.addWidget(self.strips, 1)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(left)
        self.splitter.addWidget(controls)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(self.status)

        # --- timers, settings, signals ---
        self.timer = QTimer(self, interval=33)
        self.timer.timeout.connect(self._tick)
        self.prefetch_timer = QTimer(self, interval=PREFETCH_MS)
        self.prefetch_timer.timeout.connect(lambda: self.stream.prefetch())
        self._restore()

        self.preset.currentIndexChanged.connect(self._on_preset)
        self.splitter.splitterMoved.connect(self._on_layout_changed)
        self.tempo.currentIndexChanged.connect(self._on_option)
        self.plan_ahead.currentIndexChanged.connect(self._on_option)
        self.judge.currentIndexChanged.connect(self._on_judge)
        for box in self.weight_boxes.values():
            box.valueChanged.connect(self._on_weight)
        for w in (self.piece, self.regularity, self.look_back, self.look_ahead, self.quiet,
                  self.variety, self.seed, self.no_repeat, self.bpm, self.crossfade, self.momentum, self.key, self.bar,
                  self.anchor,
                  self.palette_box, self.palette_size):
            w.valueChanged.connect(self._on_option)
        self.other_songs.toggled.connect(self._on_option)
        self.crossfade_unit.currentIndexChanged.connect(self._on_crossfade_unit)
        for w in (self.start_from, self.length, self.state_box, self.anchor_to, self.anchor_state, self.journey,
                  self.end, self.end_song):
            w.currentIndexChanged.connect(self._on_option)
        self.chooser.changed.connect(self._on_space)
        self.mix.currentIndexChanged.connect(self._on_mix)
        for w in (self.mix_keys, self.mix_stretch):
            w.valueChanged.connect(self._on_option)
        self.form.currentIndexChanged.connect(self._on_form)
        self.form_text.textEdited.connect(self._on_form_text)

        player.others.append(self)
        state.soundStarted.connect(self._on_sound)
        state.walkRequested.connect(lambda tid, t: self.new_walk(start=(tid, t)))
        state.walkSeekRequested.connect(self.seek)
        state.waypointsChanged.connect(self._on_waypoints)
        self._on_waypoints()
        player.volumeChanged.connect(self.engine.set_volume)
        self.engine.set_volume(player.volume)
        self._on_space()
        self._update_enabled()
        self._update_play()
        self._show_status("Press Play for a walk from the chosen start.")

    # --- options -------------------------------------------------------------------------------

    def options(self) -> WalkOptions:
        beats = self.crossfade_unit.currentText() == "beats"
        return WalkOptions(
            piece=self.piece.value(), regularity=self.regularity.value() / 100.0,
            look_back=self.look_back.value(), look_ahead=self.look_ahead.value(),
            variety=self.variety.value(), seed=self.seed.value(),
            no_repeat=self.no_repeat.value(), other_songs=self.other_songs.isChecked(),
            crossfade=0.04 if beats else self.crossfade.value() / 1000.0,
            crossfade_beats=self.crossfade.value() if beats else 0.0,
            tempo=self.tempo.currentData(), beat=60.0 / self.bpm.value() if self.bpm.value() else 0.0,
            momentum=self.momentum.value() / 100.0, anchor=self.anchor.value() / 100.0, key=self.key.value() / 100.0,
            palette=self.palette_box.value() / 100.0, palette_size=self.palette_size.value(),
            bar=self.bar.value() / 100.0, quiet=self.quiet.value() / 100.0, plan_ahead=self.plan_ahead.currentData(), weights=self._weights(),
            mix=self.mix.currentData(), mix_keys=self.mix_keys.value(), mix_stretch=self.mix_stretch.value() / 100.0)

    def _weights(self):
        """The weights as chosen: none for Present (it follows the walk's space), else the boxes'."""
        if self.judge.currentData() == PRESENT:
            return ()
        return as_weights({b: box.value() / 100.0 for b, box in self.weight_boxes.items()})

    def _space_blocks(self) -> tuple[str, ...]:
        emb = self.chooser.embedding()
        return self.state.project.walk_space(emb, self.state.sel) if emb is not None else BLOCKS

    def _show_weights(self, weights) -> None:
        """Weights into the boxes (blocks not named: off), without signals."""
        w = dict(weights)
        for b, box in self.weight_boxes.items():
            box.blockSignals(True)
            box.setValue(int(round(100 * w.get(b, 0.0))))
            box.blockSignals(False)

    def _score_of_boxes(self) -> str:
        """The named score the boxes show, or Custom."""
        shown = {b: box.value() for b, box in self.weight_boxes.items()}
        space = self._space_blocks()
        for name in NAMED_SCORES:
            w = dict(score_weights(name, space))
            if all(shown[b] == int(round(100 * w.get(b, 0.0))) for b in WEIGHTED):
                return name
        return CUSTOM

    def _set_score(self, weights) -> None:
        """The score's list and boxes for options' weights (none: Present for the walk's space)."""
        self.judge.blockSignals(True)
        if not weights:
            self.judge.setCurrentIndex(self.judge.findData(PRESENT))
            self._show_weights(score_weights(PRESENT, self._space_blocks()))
        else:
            self._show_weights(weights)
            self.judge.setCurrentIndex(self.judge.findData(self._score_of_boxes()))
        self.judge.blockSignals(False)

    def _on_judge(self) -> None:
        name = self.judge.currentData()
        if self._loading or name == CUSTOM:
            return
        self._show_weights(score_weights(name, self._space_blocks()))
        self._on_option()

    def _on_weight(self) -> None:
        if self._loading:
            return
        self.judge.blockSignals(True)
        self.judge.setCurrentIndex(self.judge.findData(self._score_of_boxes()))
        self.judge.blockSignals(False)
        self._on_option()

    def set_options(self, o: WalkOptions) -> None:
        self._loading = True
        try:
            if (o.mix != "off") != self._mixing:
                self._other_piece, self._mixing = self.piece.value(), not self._mixing
            self.mix.setCurrentIndex(max(0, self.mix.findData(o.mix)))
            self.mix_keys.setValue(o.mix_keys)
            self.mix_stretch.setValue(int(round(o.mix_stretch * 100)))
            self.piece.setValue(o.piece)
            self.regularity.setValue(int(round(o.regularity * 100)))
            self.look_back.setValue(o.look_back)
            self.look_ahead.setValue(o.look_ahead)
            self.variety.setValue(o.variety)
            self.seed.setValue(o.seed)
            self.no_repeat.setValue(o.no_repeat)
            self.other_songs.setChecked(o.other_songs)
            self.tempo.setCurrentIndex(max(0, self.tempo.findData(o.tempo)))
            self.bpm.setValue(int(round(60.0 / o.beat)) if o.beat > 0 else 0)
            self.momentum.setValue(int(round(o.momentum * 100)))
            self.anchor.setValue(int(round(o.anchor * 100)))
            self.key.setValue(int(round(o.key * 100)))
            self.bar.setValue(int(round(o.bar * 100)))
            self.palette_box.setValue(int(round(o.palette * 100)))
            self.palette_size.setValue(o.palette_size)
            self.quiet.setValue(int(round(o.quiet * 100)))
            self.plan_ahead.setCurrentIndex(max(0, self.plan_ahead.findData(o.plan_ahead if o.plan_ahead >= 2 else 0)))
            self._set_score(o.weights)
            beats = o.crossfade_beats > 0
            self.crossfade_unit.setCurrentIndex(1 if beats else 0)
            self._crossfade_range(beats)
            self.crossfade.setValue(o.crossfade_beats if beats else o.crossfade * 1000.0)
        finally:
            self._loading = False
        self._update_enabled()

    def _crossfade_range(self, beats: bool) -> None:
        if beats:
            self.crossfade.setRange(0.05, 4.0)
            self.crossfade.setDecimals(2)
            self.crossfade.setSingleStep(0.25)
        else:
            self.crossfade.setRange(1.0, 1000.0)
            self.crossfade.setDecimals(0)
            self.crossfade.setSingleStep(5.0)

    def _on_crossfade_unit(self) -> None:
        if self._loading:
            return
        beats = self.crossfade_unit.currentText() == "beats"
        self._loading = True
        self._crossfade_range(beats)
        self.crossfade.setValue(1.0 if beats else 40.0)
        self._loading = False
        self._on_option()

    def _on_preset(self) -> None:
        name = self.preset.currentData()
        if self._loading or name not in PRESETS:
            return
        keep = self.options()
        self.set_options(dataclasses.replace(PRESETS[name], seed=keep.seed, other_songs=keep.other_songs,
                                             tempo=keep.tempo, beat=keep.beat, momentum=keep.momentum,
                                             anchor=keep.anchor, palette=keep.palette,
                                             palette_size=keep.palette_size, bar=keep.bar, quiet=keep.quiet,
                                             plan_ahead=keep.plan_ahead, weights=keep.weights, mix=keep.mix,
                                             mix_keys=keep.mix_keys, mix_stretch=keep.mix_stretch))
        self._on_option()

    def _matching_preset(self) -> str:
        return _preset_of(self.options())

    def _on_option(self, *_) -> None:
        if self._loading:
            return
        self._update_enabled()
        self._loading = True
        self.preset.setCurrentIndex(self.preset.findData(self._matching_preset()))
        self._loading = False
        self._save()
        if self.walk is not None:
            self._show_status("Options changed: New walk starts one with them.")

    def _on_mix(self) -> None:
        """Mixing parts or not: each has a length of pieces of its own."""
        if self._loading:
            return
        mixing = self.mix.currentData() != "off"
        if mixing != self._mixing:
            self._loading = True
            piece, self._other_piece, self._mixing = self._other_piece, self.piece.value(), mixing
            self.piece.setValue(piece)
            self._loading = False
        self._on_option()
        if mixing:
            songs = self.state.project.parts.ids()
            self._show_status(f"{self.mix.currentText()}: New walk starts one." if songs else NOT_SEPARATED)

    def _update_enabled(self) -> None:
        mixing = self.mix.currentData() != "off"
        for row in self.mix_rows:
            row.setVisible(mixing)
        for w in (self.groups["Form"], self.groups["Judge jumps by"], self.groups["Steering"], self.preset, self.regularity,
                  self.look_back, self.look_ahead, self.plan_ahead, self.other_songs, self.tempo, self.crossfade_row, self.end,
                  self.end_song):                       # what mixing parts does not use
            w.setEnabled(not mixing)
        self.piece.setToolTip(MIX_PIECE_TIP if mixing else PIECE_TIP)
        self.bpm_pair.setVisible(mixing or self.tempo.currentData() == "stretch")
        self.state_pair.setVisible(self.start_from.currentData() == "state")
        self.end_song_pair.setVisible(self.end.currentData() == "song_end")
        self.anchor_to.setEnabled(self.anchor.value() > 0)
        self.anchor_state_row.setVisible(self.anchor_to.currentData() == "state")
        self.anchor_state.setEnabled(self.anchor.value() > 0)
        self.seed_row.setEnabled(self.variety.value() > 1)
        form = self.form.currentData()
        free = form == "free"
        self.form_text_row.setVisible(form not in ("free", "structure"))
        self.form_text.setReadOnly(form != "custom")
        self.length.setEnabled(free or mixing)
        for w in (self.journey, self.waypoints_label):
            w.setEnabled(free and not mixing)
        self.clear_waypoints.setEnabled(free and not mixing and bool(self.state.waypoints))

    def _on_form(self) -> None:
        """Another form: its text shown (typed for Custom); a song walk turns the palette on."""
        if self._loading:
            return
        form = self.form.currentData()
        self._loading = True
        if form in NAMED_FORMS:
            self.form_text.setText(NAMED_FORMS[form])
        elif form == "custom":
            self.form_text.setText(QSettings().value("walks/custom_form", DEFAULT_CUSTOM))
        self._loading = False
        self._check_form_text()
        note = ""
        if form != "free" and self.palette_box.value() == 0:
            self.palette_box.setValue(100)             # (saves, through _on_option)
            note = " The palette is on (100 %): a song keeps to a few sounds."
        self._on_option()
        if form != "free":
            self._show_status(f"Song walk: {self.form.currentText()}. New walk starts one.{note}")

    def _on_form_text(self, _text: str = "") -> None:
        if self.form.currentData() == "custom":
            QSettings().setValue("walks/custom_form", self.form_text.text())
        self._check_form_text()

    def _check_form_text(self) -> str:
        """The typed form's error (shown in red), or ""."""
        error = ""
        if self.form.currentData() == "custom":
            try:
                parse_form(self.form_text.text())
            except ValueError as exc:
                error = str(exc)
        self.form_text.setStyleSheet("color: #c03030;" if error else "")
        if error:
            self._show_status(f"The form: {error}.")
        return error

    def _form_choice(self):
        """None (a free walk), a Form, "structure", or why the typed form cannot be read."""
        form = self.form.currentData()
        if form == "free":
            return None
        if form == "structure":
            return "structure"
        text = NAMED_FORMS.get(form, self.form_text.text())
        try:
            return parse_form(text)
        except ValueError as exc:
            return f"The form cannot be read: {exc}."

    def _set_form(self, form) -> None:
        """Show a song walk's form (a loaded recipe): a named one, or typed."""
        self._loading = True
        named = next((k for k, v in NAMED_FORMS.items() if parse_form(v) == form), None)
        self.form.setCurrentIndex(self.form.findData(named or "custom"))
        self.form_text.setText(NAMED_FORMS[named] if named else form.text)
        self._loading = False
        if not named:
            QSettings().setValue("walks/custom_form", form.text)
        self._check_form_text()
        self._update_enabled()

    def _on_chords_changed(self) -> None:
        self.state.project.forget_chords()
        self.planner.forget()

    def _on_space(self) -> None:
        """Another space or pool: list its sound states for the start; a named score's weights for the
        space's blocks."""
        emb = self.chooser.embedding()
        if self.judge.currentData() not in (CUSTOM, None):
            self._show_weights(score_weights(self.judge.currentData(), self._space_blocks()))
        current = self.state_box.currentData()
        if current is None:
            current = QSettings().value("walks/start_state", None)
        info = self.state.state_info(emb) if emb is not None else None
        self.palette_size.setSpecialValueText(f"auto ({song_states(emb)})" if emb is not None else "auto")
        keys = emb is None or getattr(emb, "pitch_classes", None) is not None
        self.key.setEnabled(keys)
        self.key.setToolTip(KEY_TIP if keys else KEY_TIP + " (this space has no pitch classes: open it again "
                            "to read them from the analysis)")
        anchor = self.anchor_state.currentData()
        if anchor is None:
            anchor = QSettings().value("walks/anchor_state", None)
        for box, keep in ((self.state_box, current), (self.anchor_state, anchor)):
            box.blockSignals(True)
            box.clear()
            if info is not None:
                for s in info.order:
                    box.add(info.name(int(s)), int(s))
            if keep is not None:
                box.setCurrentIndex(max(0, box.findData(int(keep))))
            box.blockSignals(False)
        keep = self.end_song.currentData()
        if keep is None:
            keep = QSettings().value("walks/end_song", -1)
        self.end_song.blockSignals(True)
        self.end_song.clear()
        self.end_song.add("The focused song", -1)
        if emb is not None:
            pool = self.chooser.pool_ids()
            tids = [int(t) for t in emb.track_ids if pool is None or int(t) in set(pool)]
            for tid in sorted(tids, key=lambda t: self.state.label(t).lower()):
                self.end_song.add(self.state.label(tid), tid)
        self.end_song.setCurrentIndex(max(0, self.end_song.findData(int(keep))))
        self.end_song.blockSignals(False)
        if not self._loading:
            self._on_option()

    # --- starting -------------------------------------------------------------------------------

    def _start_row(self, emb) -> tuple[int, str] | str:
        """The beat a new walk starts from, and how to name it; or why there is none."""
        how = self.start_from.currentData()
        if how == "now":
            tid, t = self.state.current_track, self.state.position
            if tid < 0:
                return "Nothing is playing: play a song, or start from the focused song or a state."
            if tid not in emb:
                return "The playing song is not in this space."
        elif how in ("focus", "beginning"):
            tid = self.state.focused_song() if self.chooser.embedding() is self.state.embedding else self.state.focus
            if tid < 0 or tid not in emb:
                return "No focused song in this space: click one in Songs."
            if how == "beginning":
                return emb.rows(tid).start, f"the beginning of {self.state.label(tid)}"
            t = typical_moment(emb, tid)
        else:
            s = self.state_box.currentData()
            info = self.state.state_info(emb)
            found = info.where_to_hear(int(s)) if info is not None and s is not None else None
            if found is None:
                return "This space has no sound states to start from."
            tid, t = found
        return emb.segment_at(tid, t), f"{self.state.label(tid)} @ {_clock(t)}"

    def new_walk(self, start: tuple[int, float] | None = None) -> None:
        """A new walk from the chosen start, or from `start` = (track, seconds) (a Ctrl+click in a
        3D view)."""
        if self._closed:
            return
        emb = self.chooser.embedding()
        if emb is None:
            self._show_status("No space loaded.")
            return
        if start is not None:
            tid, t = start
            if tid not in emb:
                self._show_status(f"{self.state.label(tid)} is not in the walk's space ({emb.name}).")
                return
            begin = emb.segment_at(tid, t), f"{self.state.label(tid)} @ {_clock(t)}"
        else:
            begin = self._start_row(emb)
        if isinstance(begin, str):
            self._show_status(begin)
            return
        row, name = begin
        if self.mix.currentData() != "off":
            self._new_mixed_walk(emb, row, name)
            return
        lead_in = start is None and self.start_from.currentData() == "beginning"
        form = self._form_choice()
        if form is not None:
            self._new_song_walk(emb, row, name, lead_in, form)
            return
        steer = self._steering(emb, row)
        if isinstance(steer, str):
            self._show_status(steer)
            return
        goals, anchor, ending, where = steer
        self._clear()
        self._planning = True
        self._play_when_planned = True
        tracks = self.state.project.tracks()
        self._paths = {t: tr.path for t, tr in tracks.items()}
        self._made = _Made(emb, self.chooser.pool_ids(), self.pool.currentData(), self.options(), goals, anchor,
                           ending)
        self._space_name = emb.name
        self.planner.start(emb, tracks, self._made.pool, row, self._made.options, self._chunk(), goals, anchor,
                           ending, lead_in)
        self._show_status(f"Planning a {'journey' if goals else 'walk'} from {name}{where} in {emb.name}…")
        self._update_play()

    def _new_mixed_walk(self, emb, row: int, name: str) -> None:
        if not self.state.project.parts.ids():
            self._show_status(NOT_SEPARATED)
            return
        self._clear()
        self._planning = True
        self._play_when_planned = True
        self._made = _Made(emb, self.chooser.pool_ids(), self.pool.currentData(), self.options())
        self._space_name = emb.name
        self.planner.mix(emb, self.state.project.tracks(), self._made.pool, row, self._made.options, self._chunk(),
                         self._limit() or None)
        self._show_status(f"Planning a walk that mixes parts from {name} in {emb.name}…")
        self._update_play()

    def _new_song_walk(self, emb, row: int, name: str, lead_in: bool, form) -> None:
        if isinstance(form, str) and form != "structure":
            self._show_status(form)
            return
        end, ending, where = self.end.currentData(), None, ""
        if end != "anywhere":
            tid = self._end_song(emb, row, chosen=end == "song_end")
            ending = song_end_rows(emb, tid)
            where = f", ending with the end of {self.state.label(tid)}"
        anchor = self._anchor_rows(emb)
        if isinstance(anchor, str):
            self._show_status(anchor)
            return
        self._clear()
        self._planning = True
        self._play_when_planned = True
        tracks = self.state.project.tracks()
        self._paths = {t: tr.path for t, tr in tracks.items()}
        self._made = _Made(emb, self.chooser.pool_ids(), self.pool.currentData(), self.options(), anchor=anchor,
                           form=form)
        self._space_name = emb.name
        self.planner.song(emb, tracks, self._made.pool, row, self._made.options, form, lead_in, ending, anchor)
        what = "its own form" if form == "structure" else form.text
        self._show_status(f"Planning a song walk ({what}) from {name}{where} in {emb.name}…")
        self._update_play()

    def _end_song(self, emb, row: int, chosen: bool = True) -> int:
        """The song whose end a walk from `row` ends with: the one chosen beside End (if `chosen`), else
        the focused song, else the song the walk starts in (so a Ctrl+click walks with nothing focused)."""
        tid = self.end_song.currentData() if chosen else -1
        if tid is None or tid < 0 or tid not in emb:
            tid = self._focused(emb)
        return tid if tid >= 0 else int(emb.segment_owner(np.array([row]))[0])

    def _focused(self, emb) -> int:
        tid = self.state.focused_song() if emb is self.state.embedding else self.state.focus
        return tid if tid >= 0 and tid in emb else -1

    def _waypoint_rows(self, emb) -> list[int]:
        return [emb.segment_at(t, s) for t, s in self.state.waypoints if t in emb]

    def _steering(self, emb, row: int):
        """(journey goals, anchor rows or None, ending or None, how to name the journey) for a walk
        from `row`; or why it cannot be."""
        how = self.journey.currentData()
        end = self.end.currentData()
        goals, where, ending = [], "", None
        if how == "waypoints":
            rows = self._waypoint_rows(emb)
            if not rows:
                return "No waypoints in this space: Ctrl+Shift+click in a 3D view to add some."
            goals += [rows_near(emb, r) for r in rows]
            where = f" through {len(rows)} waypoint{'s' * (len(rows) > 1)}"
        if end == "focus":
            tid = self._focused(emb)
            if tid < 0:
                return "No focused song in this space to go to: click one in Songs."
            if tid == int(emb.segment_owner(np.array([row]))[0]) and not goals:
                return "The walk would start in the song it goes to: focus another song."
            goals.append(song_rows(emb, tid))
            where += f" to {self.state.label(tid)}"
        elif end == "song_end":
            tid = self._end_song(emb, row)
            length = self.length.currentData()
            ending = Ending(song_end_rows(emb, tid), after=max(0.0, length - ENDING_LEAD) if length else 0.0)
            where += f", ending with the end of {self.state.label(tid)}"
        anchor = self._anchor_rows(emb)
        if isinstance(anchor, str):
            return anchor
        return goals, anchor, ending, where

    def _anchor_rows(self, emb):
        """The rows the anchor pulls to (None: the starting song), or why there are none."""
        anchor = None
        if self.anchor.value() > 0:
            to = self.anchor_to.currentData()
            if to == "focus":
                tid = self._focused(emb)
                if tid < 0:
                    return "No focused song in this space for the anchor: click one in Songs."
                anchor = song_rows(emb, tid)
            elif to == "state":
                s = self.anchor_state.currentData()
                if s is None or getattr(emb, "states", None) is None:
                    return "This space has no sound states for the anchor."
                anchor = np.flatnonzero(np.asarray(emb.states) == int(s))
            elif to == "waypoints":
                rows = self._waypoint_rows(emb)
                if not rows:
                    return "No waypoints in this space for the anchor: Ctrl+Shift+click in a 3D view."
                anchor = np.concatenate([rows_near(emb, r) for r in rows])
        return anchor

    def _on_waypoints(self) -> None:
        n = len(self.state.waypoints)
        self.waypoints_label.setText(str(n) if n else "none")
        self._update_enabled()

    # The plan the other views follow, and how far (s) the walk is planned: a walk that mixes parts has a plan a lane.

    def _mixed(self) -> bool:
        return self.walk is not None and isinstance(self.walk.plan, PartsPlan)

    def _lead(self):
        """The walk's plan; of one that mixes parts, that of the rest."""
        return self.walk.plan.lanes["rest"] if self._mixed() else self.walk.plan

    def _planned(self) -> float:
        plan = self.walk.plan
        if self._mixed():
            return plan.length
        return plan.pieces[-1].at + plan.pieces[-1].length if plan.pieces else 0.0

    def _limit(self) -> float:
        """The walk's length (0: endless, and for a journey or an ending: it ends where it arrives)."""
        if self._made is not None and (self._made.goals or self._made.ending is not None or self._made.form is not None):
            return 0
        return self.length.currentData()

    def _clear(self) -> None:
        """No walk (a new one is coming)."""
        self.pause()
        self.walk = None
        self._over = False
        self._frozen = False
        self._replace = None
        self._tried = {}
        self.stream.set_plan(None)
        self.lanes.set_plan(None)
        self.strip.setRowCount(0)
        self._song_fit.update()
        self._prefetch()
        self._row_playing = -1
        self._now_piece = None
        self.now.setText("")
        self.now.setVisible(False)                    # (no gap above the strip when nothing plays)
        self._moments = []
        self.state.set_walk(self._moments, -1)
        self.state.set_walk_pieces([])
        self.state.set_walk_time(0.0)

    def _on_preparing(self, gen: int) -> None:
        if gen == self.planner.gen and not self._closed:
            self._show_status("Preparing the map of how this space's songs join (journeys and the anchor use it; "
                              "once per space and look back / ahead, about 10 s for 300 songs)…")

    def _chunk(self, planned: float = 0.0) -> float:
        m = self._made
        if m is not None and (m.goals or (m.ending is not None and m.ending.after <= planned)):
            return JOURNEY_MAX                   # a journey is planned whole: it shows its route
        limit = self._limit()
        chunk = PLAN_CHUNK if planned > 0 else FIRST_CHUNK
        return chunk if not limit else max(0.0, min(chunk, limit - planned))

    def _on_planned(self, gen: int, walk, pieces, error: str) -> None:
        if gen != self.planner.gen or self._closed:
            return
        self._planning = False
        if walk is None:
            self._show_status(f"Could not plan the walk: {error}")
            self._update_play()
            return
        replace, self._replace = self._replace, None
        first = self.walk is None or replace is not None
        self.walk = walk
        if first:                  # a new walk, or one rebuilt (its kept pieces in its plan already)
            self.strip.setColumnHidden(PART_COL, not isinstance(walk, SongWalk))
            if self._mixed():
                self.stream = self.parts_stream
                self.stream.set_plan(walk.plan, self.state.project.parts.sound, self._made.emb.track_ids)
                self.lanes.set_plan(walk.plan)
            else:
                self.stream = self.whole_stream
                self.stream.set_plan(walk.plan, self._paths)
            self.strips.setCurrentWidget(self.lanes if self._mixed() else self.strip)
            self.stream.seek(replace or 0.0)
            self.strip.setRowCount(0)
            self._row_playing = -1
            self._now_piece = None
            self._moments = []
            self._extend_shown(walk.plan.pieces)
        walk.plan.extend(pieces)
        self._extend_shown(pieces)
        if replace is not None and self.playing:
            self._tick_now(replace)
        self.stream.prefetch()
        if not walk.plan.pieces:
            self._show_status("Nowhere to go from there (no other songs in the pool?).")
            self.walk = None
        elif first and self._play_when_planned:
            self.play()
        self._status_line()
        self._update_play()

    def _extend_shown(self, pieces) -> None:
        """Pieces added to the walk: in the strip, the moments the 3D views draw and the pieces
        Timelines shows."""
        if self._mixed():
            self.lanes.grown()
            pieces = [p for p in pieces if p.lane == "rest"]
        self._moments.extend((p.track_id, p.start, p.start + (p.source_length or p.length)) for p in pieces)
        if not self._mixed():
            self._add_rows(pieces)
        self._prefetch()
        if pieces and self.walk is not None:
            self._publish()

    def _publish(self) -> None:
        """The walk as it is now, for the other panels."""
        self.state.set_walk_pieces(self._lead().pieces, copied(self.walk.plan) if self._mixed() else None)

    def _bar_text(self, p, before=None) -> str:
        """The beat of its bar a piece starts on, and the one due after the piece `before`, when the walk's bars
        are known (a walk keeping the bar)."""
        bars = getattr(getattr(self.walk, "walker", None) or self.planner.walker, "_bars", None)
        if bars is None or not 0 <= p.row < len(bars[0]):
            return ""
        place, group, sure = bars
        if sure[p.row] < BAR_SURE:
            return "Bar: not clear"
        text = f"Starts on beat {int(place[p.row]) + 1} of {int(group[p.row])}"
        last = -1 if before is None else before.row + max(1, before.beats) - 1
        if last < 0 or sure[last] < BAR_SURE:
            return text
        if not broken(place, group, sure, last, np.array([p.row]))[0]:
            return text + ", as due"
        return text + f" (beat {int((place[last] + 1) % group[last]) + 1} of {int(group[last])} was due)"

    def _key_text(self, p) -> str:
        """The key a piece starts in, when the walk's key track is known (a walk holding its key)."""
        walker = getattr(self.walk, "walker", None) or self.planner.walker
        keys = getattr(walker, "_keys", None)
        if keys is None or not 0 <= p.row < len(keys[0]):
            return ""
        places, clarity, _ = keys
        return f"Key: {place_name(int(places[p.row]))}" if clarity[p.row] >= CLEAR else "Key: no clear key"

    def _seam(self, i: int, plan) -> float:
        """The seam into piece i of `plan` (`Blocks.seam`): from the last beat of the piece before to
        its first; NaN for the first piece, or without the walk's blocks."""
        blocks = getattr(getattr(self.walk, "walker", None) or self.planner.walker, "blocks", None)
        if blocks is None or i <= 0 or i >= len(plan.pieces):
            return float("nan")
        prev, p = plan.pieces[i - 1], plan.pieces[i]
        if prev.row < 0 or p.row < 0:
            return float("nan")
        return blocks.seam(prev.row + max(1, prev.beats) - 1, p.row)

    def _add_rows(self, pieces) -> None:
        for p in pieces:
            r = self.strip.rowCount()
            self.strip.insertRow(r)
            junction = "start" if r == 0 else "—" if math.isnan(p.distance) else f"{p.distance:.2f}"
            seam = self._seam(r, self.walk.plan) if r > 0 else float("nan")
            seam = "start" if r == 0 else "—" if math.isnan(seam) else f"{seam:.0f} %"
            beats = f"{p.beats}" + (" ↔" if p.source_length else "")
            part = getattr(p, "part", "")
            texts = [_clock(p.at), part, self.state.label(p.track_id), _clock(p.start), beats, junction, seam]
            tip = "\n".join(t for t in (self._key_text(p), self._bar_text(
                p, self.walk.plan.pieces[r - 1] if r > 0 else None)) if t)
            for c, text in enumerate(texts):
                item = QTableWidgetItem(text)
                if tip:
                    item.setToolTip(tip)
                if c == SONG_COL:
                    item.setForeground(self.state.color(p.track_id))
                if c == PART_COL and r > 0 and part == self.walk.plan.pieces[r - 1].part:
                    item.setForeground(Qt.GlobalColor.gray)     # the part goes on
                if c not in (PART_COL, SONG_COL):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.strip.setItem(r, c, item)
        self._song_fit.update()

    # --- transport -------------------------------------------------------------------------------

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def play(self) -> None:
        if self._closed or self.playing:
            return
        if self.walk is None or self._over:
            if not self._planning:
                self.new_walk()
            return
        self.playing = True
        self.state.soundStarted.emit("walk")
        self.stream.prefetch()
        self.engine.play()
        self.timer.start()
        self.prefetch_timer.start()
        self._update_play()

    def stop(self) -> None:
        """End the walk: no walk planned, played or drawn, and the song it left as the player's current
        one released (unless something else has played since), so that the views stop drawing it."""
        if self._closed:
            return
        self.planner.cancel()                       # a walk still being planned is dropped
        self._planning = False
        self._clear()                               # (pauses, and the views stop drawing the walk)
        self._made = None
        self._likeness, self._likeness_wanted = (None, ""), None
        self._update_play()
        self._update_keep()
        if self._made_current is not None and self.state.current_track == self._made_current:
            self.state.set_current_track(-1)
        self._made_current = None
        self._followed = None
        self.state.set_follow(-1)                   # the views go back to the focused song
        self._show_status("Stopped. Press Play for a walk from the chosen start.")

    def _on_sound(self, source: str) -> None:
        """Something else plays: the walk pauses, and the song it made current is no longer its own."""
        if source != "walk":
            self.pause()
            self._made_current = None
            self._followed = None
            self.state.set_follow(-1)

    def seek(self, seconds: float) -> None:
        """Play the walk from this time on its clock (playing on if it plays; a walk over plays again)."""
        if self.walk is None or not self.walk.plan.pieces or self._planning_new():
            return
        end = self._planned()
        t = float(np.clip(seconds, 0.0, max(end - 0.05, 0.0)))
        self._over = False
        self.stream.seek(t)
        self._tick_now(t)

    def pause(self) -> None:
        self._play_when_planned = False
        if not self.playing:
            self._update_play()
            return
        self.playing = False
        self.engine.pause()
        self.timer.stop()
        self.prefetch_timer.stop()
        self._update_play()

    def _update_play(self) -> None:
        icon = QStyle.StandardPixmap.SP_MediaPause if self.playing else QStyle.StandardPixmap.SP_MediaPlay
        self.play_button.setIcon(self.style().standardIcon(icon))
        self.play_button.setText("Pause" if self.playing else "Play")

    def _tick(self) -> None:
        walk = self.walk
        if walk is None:
            return
        plan = walk.plan
        t = max(0.0, self.stream.position - LATENCY)
        planned = self._planned()
        limit = self._limit()
        if t >= planned and (walk.ended or self._frozen or (limit and planned >= limit - 1e-6)):
            self.pause()
            self._over = True
            self._show_status(f"The walk is over: {len(plan.pieces)} pieces from {len(plan.songs())} songs, "
                              f"{_clock(planned)}. Play starts a new one.")
            return
        if (not self._planning and not self._frozen and not walk.ended and planned - t < PLAN_AHEAD
                and (not limit or planned < limit - 1e-6)):
            self._planning = True
            self.planner.more(walk, self._chunk(planned))
        self._tick_now(t)

    def _tick_now(self, t: float | None = None) -> None:
        """Publish the piece sounding at walk time `t` (the stream's, by default)."""
        plan = self._lead()
        if t is None:
            t = max(0.0, self.stream.position - LATENCY)
        self.state.set_walk_time(t)
        if self._mixed():
            self.lanes.set_time(t)
        piece = plan.piece_at(t)
        if piece is None:
            return
        k = piece.source_length / piece.length if piece.source_length else 1.0
        position = piece.start + (t - piece.at) * k
        if piece is not self._now_piece:
            self._prefetch(piece)                  # before the Meters hear of it (asked already, usually)
        if self.state.current_track != piece.track_id:
            self.state.set_current_track(piece.track_id, position)
        self._made_current = piece.track_id
        self.state.set_position(position)
        if piece is not self._now_piece:
            self._show_now(piece, plan)
        if self.follow.isChecked() and piece is not self._followed and t - piece.at >= FOLLOW_AFTER:
            self._followed = piece                  # once a piece: a song clicked meanwhile stays shown
            self.state.set_follow(piece.track_id)

    def _on_follow(self, on: bool) -> None:
        QSettings().setValue("walks/follow", on)
        self._followed = None
        if not on:
            self.state.set_follow(-1)
        elif self.walk is not None and self._now_piece is not None:
            self._tick_now()

    def _prefetch(self, piece=None) -> None:
        """The current and next pieces analysed frame by frame (just their spans: a fraction of a
        second each), so the Meters have them when they come in. `piece`: the one starting now."""
        if self.walk is None:
            return
        pieces = self._lead().pieces
        piece = piece or self._now_piece
        i = bisect.bisect_right(self._lead()._starts, piece.at) - 1 if piece is not None else self._row_playing
        i = max(0, i)
        spans = [(p.track_id, p.start, p.start + (p.source_length or p.length)) for p in pieces[i:i + PREFETCH]]
        self.state.frames.prefetch(spans, self.state.embedding)

    def _show_now(self, piece, plan) -> None:
        self._now_piece = piece
        i = bisect.bisect_right(plan._starts, piece.at) - 1
        if self._mixed():                                      # (what sounds is written under the lanes)
            self.state.set_walk(self._moments, i)
            return
        name = html.escape(self.state.label(piece.track_id))
        color = self.state.color(piece.track_id).name()
        junction = "" if i <= 0 or math.isnan(piece.distance) else f" · junction {piece.distance:.2f}"
        seam = self._seam(i, plan)
        junction += "" if math.isnan(seam) else f" · seam {seam:.0f} %"
        self.now.setVisible(True)
        self.now.setText(f'Now: <b style="color:{color}">{name}</b> from {_clock(piece.start)}'
                         f'<span style="color:gray"> · piece {i + 1} of {len(plan.pieces)}{junction}</span>')
        if i >= 0 and i != self._row_playing:
            self._mark_row(self._row_playing, False)
            self._row_playing = i
            self._mark_row(i, True)
            self._song_fit.update()                            # its name in bold may be wider
            self.state.set_walk(self._moments, i)
            self.strip.scrollToItem(self.strip.item(i, 0), QAbstractItemView.ScrollHint.PositionAtCenter)

    def _mark_row(self, row: int, on: bool) -> None:
        """The playing piece's row in bold on a tint (the selection is the user's: for the menu)."""
        if not 0 <= row < self.strip.rowCount():
            return
        tint = self.palette().highlight().color()
        tint.setAlpha(60)
        for c in range(self.strip.columnCount()):
            item = self.strip.item(row, c)
            if item is None:
                continue
            font = item.font()
            font.setBold(on)
            item.setFont(font)
            item.setBackground(tint if on else Qt.GlobalColor.transparent)

    # --- editing -------------------------------------------------------------------------------

    def _editable(self) -> bool:
        return self.walk is not None and self._made is not None and not self._planning_new()

    def _planning_new(self) -> bool:
        """A new walk (or a rebuilt one) is being planned: its strip is not the one shown."""
        return self._planning and (self.walk is None or self._replace is not None)

    def _selected_rows(self) -> list[int]:
        n = len(self.walk.plan.pieces) if self.walk is not None else 0
        return sorted({i.row() for i in self.strip.selectionModel().selectedRows() if i.row() < n})

    def _strip_menu(self, pos) -> None:
        if self.walk is None:
            return
        row = self.strip.rowAt(pos.y())
        if row >= 0 and row not in self._selected_rows():
            self.strip.selectRow(row)
        rows = self._selected_rows()
        if not rows:
            return
        n = len(rows)
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        first = rows[0]
        a = menu.addAction("Hear the original", lambda: self._play_original(first, 0))
        a.setToolTip("The piece's song from where the piece starts, in the player (the walk pauses)")
        song = isinstance(self.walk, SongWalk)
        if song:
            label = part_label(getattr(self.walk.plan.pieces[first], "part", ""))
            a = menu.addAction(f"Re-roll part {label}" if label not in (INTRO, OUTRO, "") else "Re-roll the part",
                               lambda: self.reroll_part(label))
            a.setToolTip("The part walked anew, and changed wherever it comes back (what comes before its "
                         "first time is kept; the intro and the outro are not parts)")
            a.setEnabled(self._editable() and label in self.walk.bodies and label != INTRO)
        a = menu.addAction("Re-roll from here", lambda: self.reroll_from(first))
        a.setToolTip("Another jump into this piece, and the walk planned on from there (the pieces "
                     "before it are kept)" + ("; not in a song walk: re-roll its part" if song else ""))
        a.setEnabled(self._editable() and first > 0 and not song)
        a = menu.addAction("Remove this piece" if n == 1 else f"Remove these {n} pieces",
                           lambda: self.remove_pieces(rows))
        a.setToolTip("The pieces after it move up (its junction is unknown then)"
                     + ("; not in a song walk" if song else ""))
        a.setEnabled(self._editable() and n < len(self.walk.plan.pieces) and not song)
        menu.addSeparator()
        a = menu.addAction("Send to the decks" if n > 1 else "Send to a deck",
                           lambda: self.send_to_decks(rows))
        a.setToolTip(f"Each piece on a deck of the Audition panel (up to {MAX_DECKS}), cued at its start")
        menu.exec(self.strip.viewport().mapToGlobal(pos))

    def _where_after(self, old: list, keep: list[int], cut: int | None = None) -> float:
        """Where to play from in a rebuilt walk keeping the pieces at indexes `keep` (in order) of
        `old`, the pieces from `cut` on planned anew: the same moment if its piece is kept, else
        the start of what replaces it."""
        t = max(0.0, self.stream.position - LATENCY)
        now = max(0, bisect.bisect_right([p.at for p in old], t) - 1)
        at, new_at = 0.0, {}
        for i in keep:
            new_at[i] = at
            at += old[i].length
        if cut is not None and now >= cut:
            return at
        if now in new_at:
            return new_at[now] + (t - old[now].at)
        later = [new_at[i] for i in keep if i > now]
        return later[0] if later else at

    def _rebuild(self, pieces: list, where: float, seconds: float, avoid=(), attempt: int = 0) -> None:
        m = self._made
        self._replace = where
        self._over = False
        self._planning = True
        self.planner.resume(m.emb, self.state.project.tracks(), m.pool, pieces, m.options, seconds, avoid, attempt,
                            m.goals, m.anchor, m.ending)

    def reroll_from(self, i: int) -> None:
        """Another jump into piece i (never one tried there before), then the walk planned on."""
        if not self._editable() or isinstance(self.walk, SongWalk) or not 0 < i < len(self.walk.plan.pieces):
            return
        old = self.walk.plan.pieces
        tried = self._tried.setdefault((i, old[i - 1].row), set())
        tried.add(old[i].row)
        where = self._where_after(old, list(range(i)), cut=i)
        self._frozen = False
        self._rebuild(old[:i], where, self._chunk(old[i].at), avoid=tried, attempt=len(tried))
        self._show_status(f"Re-rolling the walk from piece {i + 1}…")

    def remove_pieces(self, rows: list[int]) -> None:
        if not self._editable() or isinstance(self.walk, SongWalk):
            return
        old = self.walk.plan.pieces
        rows = sorted(set(r for r in rows if 0 <= r < len(old)))
        if not rows or len(rows) >= len(old):
            return
        pieces = list(old)
        for r in reversed(rows):
            pieces = remove(pieces, r)
        keep = [i for i in range(len(old)) if i not in set(rows)]
        self._rebuild(pieces, self._where_after(old, keep), 0.0)
        self._show_status(f"Removing {len(rows)} piece{'s' * (len(rows) > 1)}…")

    def _play_from(self, seconds: float) -> None:
        """Clicked in the lanes: the walk plays on from there."""
        self.seek(seconds)
        self.play()

    def _lanes_menu(self, piece, where) -> None:
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        a = menu.addAction("Hear the original", lambda: self.state.request_seek(piece.track_id, piece.start))
        a.setToolTip("The piece's song, whole, from where the piece starts, in the player (the walk pauses)")
        a = menu.addAction("Send to a deck", lambda: self.state.send_to_decks([DeckSpec(piece.track_id, piece.start)], replace=True))
        a.setToolTip("Its song on a deck of the Audition panel, cued where the piece starts")
        menu.addSeparator()
        name, why = NAMES[piece.lane].lower(), self._why_not_another(piece)
        a = menu.addAction("Another piece here", lambda: self.reroll_piece(piece))
        a.setToolTip(f"Another song's {name} in its place, as long, that fits what sounds there; the rest of the walk stays"
                     + (f" (not here: {why})" if why else ""))
        a.setEnabled(not why)
        a = menu.addAction("Remove this piece", lambda: self.remove_part(piece))
        a.setToolTip(f"No {name} while it would last; nothing else moves")
        a.setEnabled(self._editable())
        menu.exec(where)

    def _why_not_another(self, piece) -> str:
        if not self._editable():
            return "the walk is being planned"
        if not isinstance(self.walk, PartsWalk):
            return "a walk loaded from a recipe stays as it was saved"
        return self.walk.why_not(piece)

    def reroll_piece(self, piece) -> None:
        """Another piece in the place of one of a walk that mixes parts, from a song not tried there before."""
        if self._why_not_another(piece):
            return
        tried = self._tried.setdefault((piece.lane, round(piece.at, 3)), set())
        tried.add(piece.track_id)
        self.planner.another(self.walk, piece, set(tried))

    def _on_found(self, gen: int, walk, old, new) -> None:
        if gen != self.planner.gen or self._closed or walk is not self.walk:
            return
        if new is None:
            self._show_status(f"No other {NAMES[old.lane].lower()} fits there.")
        else:
            self._change(old, new)

    def remove_part(self, piece) -> None:
        """No piece in the place of one of a walk that mixes parts: its lane rests there."""
        if self._mixed() and self._editable():
            self._change(piece, None)

    def _change(self, old, new) -> None:
        if not self.walk.plan.change(old, new):
            return                                             # (asked for twice)
        self.stream.revise(old.lane)
        self.stream.prefetch()
        self.lanes.grown()
        self.lanes.set_time(self.lanes.view.time)
        if old.lane == "rest":                                 # what the other views follow
            self._moments[:] = [(p.track_id, p.start, p.start + p.source_length) for p in self._lead().pieces]
            self._now_piece = None
            self._tick_now()
        self._publish()
        self._status_line()

    def send_to_decks(self, rows: list[int]) -> None:
        if self.walk is None:
            return
        pieces = self.walk.plan.pieces
        specs = [DeckSpec(pieces[r].track_id, pieces[r].start) for r in rows[:MAX_DECKS] if r < len(pieces)]
        self.state.send_to_decks(specs, replace=True)

    def _play_original(self, row: int, _col: int) -> None:
        """Hear the piece's song from where the piece starts (in the player: the walk pauses)."""
        if self.walk is not None and 0 <= row < len(self.walk.plan.pieces):
            p = self.walk.plan.pieces[row]
            self.state.request_seek(p.track_id, p.start)

    def _status_line(self) -> None:
        walk = self.walk
        if walk is None:
            return
        if isinstance(walk, SongWalk):
            self._show_status(self._song_status(walk) + self._note + "." + self._likeness_text(walk))
            self._note = ""
            return
        if self._mixed():
            self._show_status(self._mixed_status(walk) + self._note + ".")
            self._note = ""
            return
        plan = walk.plan
        planned = self._planned()
        limit = self._limit()
        how = "endless, planned to" if not limit else f"of {_clock(limit)}, planned to"
        end = " (it ends there: nowhere left to go)" if walk.ended else ""
        if walk.ending is not None and not walk.journey:
            how = f"ending with a song's end (on its way from {_clock(walk.ending.after)}), planned to"
        if walk.journey:
            total = walk.reached + walk.missed + len(walk.goals)
            how = f"a journey ({walk.reached} of {total} goal{'s' * (total > 1)} reached"
            how += f", {walk.missed} given up: no way there)" if walk.missed else ")"
            how += ", planned to"
            end = " (it ends there)" if walk.ended else ""
        if self._frozen:
            how, end = "from a recipe, lasting", ""
        self._show_status(f"Walk in {self._space_name}, {how} {_clock(planned)}{end}: "
                          f"{len(plan.pieces)} pieces from {len(plan.songs())} songs{self._note}."
                          + self._likeness_text(walk))
        self._note = ""

    def _mixed_status(self, walk) -> str:
        """A walk that mixes parts: its form, length, songs, and how many songs there are to mix."""
        plan, limit = walk.plan, self._limit()
        how = ("from a recipe, lasting" if self._frozen else "endless, planned to" if not limit
               else f"of {_clock(limit)}, planned to")
        end = " (it ends there: nowhere left to go)" if walk.ended and not self._frozen and not limit else ""
        text = (f"{MIXES.get(walk.options.mix, 'Walk')} in {self._space_name}, {how} {_clock(self._planned())}{end}: "
                f"{len(plan.pieces)} pieces from {len(plan.songs())} songs")
        if isinstance(walk, PartsWalk):
            n = int(walk.pool.sum())
            text += f", of {n} that can be mixed"
            if n < FEW_SONGS:
                text += f" ({songs_lacking(walk.material, self._made.pool)})"
        return text

    def _likeness_text(self, walk) -> str:
        """" Read as a song: repeats …" for the walk as planned so far (`analysis.song_stats.song_likeness`
        of its beats in play order, against the space's songs if their statistics have been computed);
        measured in a worker when the walk has grown, the last reading of the same walk shown meanwhile."""
        m = self._made
        if m is None or not walk.plan.pieces:
            return ""
        key = (id(walk), len(walk.plan.pieces), id(m.emb))
        if self._likeness[0] == key:
            return self._likeness[1]
        if self._likeness_wanted != key:
            self._likeness_wanted = key
            rows, emb = np.asarray(rows_of(walk.plan.pieces), np.int64), m.emb

            def job():
                try:
                    rec = rows_rqa(emb, rows)
                except Exception:  # noqa: BLE001 - a reading is not worth an error
                    rec = None
                self._measured.emit(key, rec)

            self._likeness_pool.submit(job)
        last = self._likeness[0]
        return self._likeness[1] if last is not None and last[0] == key[0] else ""

    def _on_measured(self, key, rec) -> None:
        if key != self._likeness_wanted or self._closed or self._made is None:
            return
        stats = self.state.cached_song_stats(self._made.emb)
        text = f" Read as a song: {song_likeness(rec.measures, stats)}." if rec is not None else ""
        self._likeness = (key, text)
        if self.walk is not None and id(self.walk) == key[0] and not self._planning:
            self._status_line()

    def _song_status(self, song: SongWalk) -> str:
        """A song walk: its form as played, length, songs, worst return and each part's sounds."""
        plan = song.plan
        end = ""
        if OUTRO in song.order:
            end = f", ending with {self.state.label(plan.pieces[-1].track_id)}"
        elif plan.pieces and plan.pieces[-1].fade != (0.0, 0.0):
            end = ", fading out"
        intro = "intro, " if INTRO in song.order else ""
        sounds = song.part_sounds(self._made.emb) if self._made is not None else {}
        parts = ", ".join(f"{k} {n:.0f}" for k, (n, _) in sorted(sounds.items()))
        shared = (f" (unshared {np.median([u for _, u in sounds.values()]) * 100:.0f} %)" if sounds else "")
        worst = f"; worst return {song.worst_return:.2f}" if song.returns else ""
        return (f"Song walk in {self._space_name}: {intro}{song.form_played}{end}, {_clock(song.length)}, "
                f"{len(plan.pieces)} pieces from {len(plan.songs())} songs{worst}"
                + (f"; sounds per part {parts}{shared}" if parts else ""))

    def reroll_part(self, label: str) -> None:
        """A song walk's part walked anew (and every return after its first time planned again)."""
        song = self.walk
        if not isinstance(song, SongWalk) or not self._editable() or label not in song.bodies:
            return
        old = song.plan.pieces
        n = next((k for k, p in enumerate(old) if p.part == f"{label}1"), len(old))
        m = self._made
        self._replace = self._where_after(old, list(range(n)), cut=n)
        self._over = False
        self._planning = True
        self.planner.reroll_part(m.emb, self.state.project.tracks(), m.pool, song, label)
        self._show_status(f"Walking part {label} again…")

    # --- keeping -------------------------------------------------------------------------------

    def _update_keep(self) -> None:
        has = self.walk is not None and bool(self.walk.plan.pieces) and not self._planning_new()
        self.export_action.setEnabled(has and not self._exporting)
        self.save_action.setEnabled(has)
        self.playlist_action.setEnabled(has)

    def _suggested(self, kind: str, ext: str) -> str:
        """A file name for the walk: its first song, preset and space."""
        first = self.state.label(self.walk.plan.pieces[0].track_id).replace("/", "-")
        preset = self._made.options if self._made else None
        name = _preset_of(preset) if preset is not None else CUSTOM
        folder = QSettings().value(f"walks/{kind}_dir", str(Path.home()))
        kind_name = "Song walk" if isinstance(self.walk, SongWalk) else "Walk"
        if self._mixed():
            kind_name, name = MIXES[self.walk.options.mix], f"{self.walk.options.piece:g} s"
        return str(Path(folder) / f"{kind_name} from {first} ({name}, {self._space_name}){ext}")

    def _ask_export(self) -> None:
        if self.walk is None or self._exporting:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export the walk", self._suggested("export", ".wav"),
                                              "WAV audio (*.wav)")
        if path:
            QSettings().setValue("walks/export_dir", str(Path(path).parent))
            self.export_to(path)

    def export_to(self, path: str) -> None:
        """Render the walk as planned so far to `path` (WAV), in the background."""
        if self.walk is None or not self.walk.plan.pieces or self._exporting:
            return
        if not path.lower().endswith(".wav"):
            path += ".wav"
        mixed, end = self._mixed(), self._planned()
        plan = (copied(self.walk.plan) if mixed                # as it is now
                else dataclasses.replace(self.walk.plan, pieces=list(self.walk.plan.pieces)))
        paths, sound = dict(self._paths), self.state.project.parts.sound

        def job() -> None:
            try:
                write_wav(path, render_parts(plan, sound, fade=EXPORT_FADE) if mixed else render_alone(plan, paths))
            except Exception as exc:  # noqa: BLE001 - shown in the panel
                self._exported.emit(path, f"{type(exc).__name__}: {exc}")
                return
            self._exported.emit(path, "")

        self._exporting = True
        self._show_status(f"Exporting {_clock(end)} of the walk to {Path(path).name}…")
        self._export_pool.submit(job)

    def _on_exported(self, path: str, error: str) -> None:
        self._exporting = False
        self._show_status(f"Could not export: {error}" if error else f"Saved {path}")

    def _ask_save_recipe(self) -> None:
        if self.walk is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save the walk's recipe",
                                              self._suggested("recipe", ".walk.json"),
                                              "Walk recipes (*.walk.json *.json)")
        if path:
            QSettings().setValue("walks/recipe_dir", str(Path(path).parent))
            self.save_recipe(path)

    def save_recipe(self, path: str) -> None:
        """The walk's pieces and options (and its space and songs) as JSON."""
        if self.walk is None or not self.walk.plan.pieces or self._made is None:
            return
        if not path.lower().endswith(".json"):
            path += ".walk.json"
        tracks, pool = self.state.project.tracks(), self._made.pool_key or "all"
        if isinstance(self.walk, SongWalk):
            data = to_song_recipe(self.walk, self._made.emb, tracks, space=self._space_name, pool=pool)
        elif self._mixed():
            data = parts_to_recipe(self.walk.plan, self._made.options, tracks, space=self._space_name, pool=pool)
        else:
            data = to_recipe(self.walk.plan, self._made.options, tracks, space=self._space_name, pool=pool)
        try:
            Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            self._show_status(f"Could not save: {exc}")
            return
        self._show_status(f"Saved the recipe ({len(data['pieces'])} pieces) to {path}")

    def _ask_load_recipe(self) -> None:
        folder = QSettings().value("walks/recipe_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Load a walk's recipe", folder,
                                              "Walk recipes (*.walk.json *.json);;All files (*)")
        if path:
            QSettings().setValue("walks/recipe_dir", str(Path(path).parent))
            self.load_recipe(path)

    def load_recipe(self, path: str) -> None:
        """A saved walk, in its space if there is one of that name (else the walk's space): its
        options become the panel's, and it plays from its start as it was (not planned on)."""
        if self._closed:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            options = recipe_options(data)
        except (OSError, ValueError, TypeError) as exc:
            self._show_status(f"Not a walk recipe: {exc}")
            return
        note = "".join(f"; {n}" for n in recipe_notes(data))
        space = data.get("space", "")
        if space and space in self.state.space_names():
            self.space.setCurrentIndex(max(0, self.space.findData(space)))
        elif space:
            note = f" (its space {space} is not in this selection: in the walk's space instead)"
        i = self.pool.findData(data.get("pool", "all"))
        if i >= 0:
            self.pool.setCurrentIndex(i)
        emb = self.chooser.embedding()
        if emb is None:
            self._show_status("No space loaded.")
            return
        tracks = self.state.project.tracks()
        mixed = None
        if options.mix != "off":
            song, (mixed, missing) = None, parts_from_recipe(data, emb, tracks, self.state.project.parts)
            pieces = mixed.pieces
        else:
            song, missing = song_from_recipe(data, emb, tracks)
        if song is not None:
            pieces = song.plan.pieces
        elif mixed is not None:
            pass
        else:
            pieces, missing = from_recipe(data, emb, tracks)
        if missing:
            note += f"; left out, not {'there or not separated' if mixed is not None else 'found'}: {', '.join(missing[:3])}{' …' if len(missing) > 3 else ''}"
        if not pieces:
            self._show_status(f"Nothing of this walk is in {emb.name}{note}.")
            return
        self.set_options(options)
        if song is not None:
            self._set_form(song.form)
        self._on_option()
        self._clear()
        self._paths = {t: tr.path for t, tr in tracks.items()}
        self._made = _Made(emb, self.chooser.pool_ids(), self.pool.currentData(), options,
                           form=song.form if song is not None else None)
        self._space_name = emb.name
        if song is not None:                           # as it was: its parts can be re-rolled
            self._note = note
            self._play_when_planned = True
            self.planner.cancel()
            self._on_planned(self.planner.gen, song, [], "")
            return
        if mixed is not None:                          # as it was
            self._note, self._frozen, self._play_when_planned = note, True, True
            self.planner.cancel()
            self._on_planned(self.planner.gen, Recorded(mixed, options), [], "")
            return
        self._frozen = True
        self._play_when_planned = True
        self._rebuild(pieces, 0.0, 0.0)
        self._note = note
        self._show_status(f"Loading the walk {Path(path).name}{note}…")

    def _ask_playlist(self) -> None:
        if self.walk is None:
            return
        songs = list(dict.fromkeys(p.track_id for p in self.walk.plan.pieces))
        _save_playlist(self, self.state, self._suggested("playlist", ".m3u8"), [(t, None) for t in songs])

    # --- settings ------------------------------------------------------------------------------

    def _restore(self) -> None:
        s = QSettings()
        s.beginGroup("walks")
        if s.value("splitter") is not None:           # (first: restoring the options saves them all)
            self.splitter.restoreState(s.value("splitter"))
        values = {}
        for f in dataclasses.fields(WalkOptions):
            if f.name in UNSAVED:
                continue
            v = s.value(f.name)
            if v is None:
                continue
            try:
                values[f.name] = (v in (True, "true")) if isinstance(f.default, bool) else type(f.default)(v)
            except (TypeError, ValueError):
                pass
        values["weights"] = _parse_weights(s.value("weights"))
        try:
            self._other_piece = float(s.value("other_piece", MIX_PIECE))
        except (TypeError, ValueError):
            pass
        self._mixing = values.get("mix", "off") != "off"
        judge = s.value("judge")
        if judge in NAMED_SCORES and judge != PRESENT:                           # a named score: for the space shown
            values["weights"] = score_weights(judge, self._space_blocks())
        preset = s.value("preset", "Drift")
        base = PRESETS.get(preset, WalkOptions())
        self.set_options(dataclasses.replace(base, **values) if values else base)
        self.start_from.setCurrentIndex(max(0, self.start_from.findData(s.value("start", "now"))))
        self.length.setCurrentIndex(max(0, self.length.findData(int(s.value("length", 0)))))
        self.anchor_to.setCurrentIndex(max(0, self.anchor_to.findData(s.value("anchor_to", "start"))))
        self.journey.setCurrentIndex(max(0, self.journey.findData(s.value("journey", "off"))))
        self.end.setCurrentIndex(max(0, self.end.findData(s.value("end", "anywhere"))))
        form = s.value("form", "free")
        self.form.setCurrentIndex(max(0, self.form.findData(form)))
        self.form_text.setText(NAMED_FORMS.get(form, s.value("custom_form", DEFAULT_CUSTOM)))
        s.endGroup()
        self._loading = True
        self.preset.setCurrentIndex(self.preset.findData(self._matching_preset()))
        self._loading = False
        self._update_enabled()

    def _save(self) -> None:
        s = QSettings()
        s.beginGroup("walks")
        o = self.options()
        for f in dataclasses.fields(WalkOptions):
            if f.name not in UNSAVED:
                s.setValue(f.name, getattr(o, f.name))
        s.setValue("weights", ",".join(f"{b}:{w:g}" for b, w in o.weights))
        s.setValue("other_piece", self._other_piece)
        s.setValue("judge", self.judge.currentData())
        s.setValue("preset", self.preset.currentData())
        s.setValue("start", self.start_from.currentData())
        s.setValue("length", self.length.currentData())
        if self.state_box.currentData() is not None:
            s.setValue("start_state", self.state_box.currentData())
        if self.anchor_state.currentData() is not None:
            s.setValue("anchor_state", self.anchor_state.currentData())
        s.setValue("anchor_to", self.anchor_to.currentData())
        s.setValue("journey", self.journey.currentData())
        s.setValue("end", self.end.currentData())
        s.setValue("form", self.form.currentData())
        if self.end_song.currentData() is not None:
            s.setValue("end_song", self.end_song.currentData())
        s.setValue("splitter", self.splitter.saveState())
        s.endGroup()

    def _on_layout_changed(self, *_args) -> None:
        if not self._loading:
            self._save()

    def _show_status(self, text: str) -> None:
        self.status.setText(text)

    def shutdown(self) -> None:
        """At quit: stop the sound, the planner and the decoders."""
        self._closed = True
        self.timer.stop()
        self.prefetch_timer.stop()
        self.planner.shutdown()
        self._likeness_pool.shutdown(wait=False, cancel_futures=True)
        self._export_pool.shutdown(wait=True)       # a file half written would be worse than a wait
        self.engine.shutdown()
        self.whole_stream.close()
        self.parts_stream.close()
        self.blockSignals(True)

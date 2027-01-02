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
lanes (`part_lanes.py`), and what follows the walk follows the song whose rest sounds, or whose instrument carries the harmony
in its place (*Who plays*). The options it does not use are hidden.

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
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QLayout, QMenu,
                               QPushButton, QScrollArea, QSplitter, QStackedWidget, QStyle, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..analysis.bars import broken
from ..analysis.keys import CLEAR, place_name
from ..analysis.recurrence import rows_rqa
from ..analysis.singers import interrupts
from ..analysis.song_stats import song_likeness
from ..audition import MAX_DECKS, DeckSpec, typical_moment
from ..lanes import lane_names, others_may
from ..parts_sound import PartsStream, render_parts
from ..parts_walk import Material, PartsPlan, PartsWalk, Recorded, Unfit, copied, songs_lacking
from ..parts_walk import from_recipe as parts_from_recipe
from ..parts_walk import to_recipe as parts_to_recipe
from ..parts_wishes import older
from ..sections import unfolded
from ..shadow import ShadowStream, render_alone, write_wav
from ..song import (INTRO, OUTRO, SongWalk, form_from_structure, part_label, reroll,
                    rows_of, song_from_recipe, song_walk, to_song_recipe)
from ..walk import (ENDING_LEAD, Ending, Walker, WalkOptions, from_recipe, recipe_notes,
                    recipe_options, remove, rows_near,
                    song_end_rows, song_rows, to_recipe)
from ..wishes import Like, Wishes
from .across_panel import _save_playlist
from .audio_engine import LATENCY, AudioEngine
from .chord_examples import ChordExamples
from .controls import choose
from .lane_mixer import LaneMixer
from .like_dialog import LikeDialog
from .like_songs import LikeSongs
from .part_lanes import PartLanes
from .persist import remember
from .preview import Preview
from .state import AppState
from .walk_advice import Advice
from .walk_chords import WalkChords
from .walk_controls import CUSTOM, MIXES, NOT_SEPARATED, WalkControls, preset_of

FOLLOW_AFTER = 1.0      # s a piece sounds before the one-song views follow it (Follow the walk)
PREFETCH = 4           # pieces (the current one and the next) analysed ahead for the Meters
PLAN_AHEAD = 20.0      # s: plan more when less than this is planned ahead of the walk
PLAN_CHUNK = 30.0      # s planned at a time
BEFORE = 2.0           # s: planned again, a walk is heard from so long before the change
FIRST_CHUNK = 10.0     # s planned before a new walk starts (planning ahead takes longer: it starts as soon)
PREFETCH_MS = 250
JOURNEY_MAX = 1800.0   # s: a journey is planned at once, up to this long
FEW_SONGS = 30            # with fewer songs to mix than this, it is said why
FEW_WITH_SECTIONS = 50    # %: *Few songs*, once there are sections (New ideas §13.22): some 17 songs in three minutes, as without them
EXPORT_FADE = 3.0         # s: a walk that mixes parts and has no end of its own fades out over this in a file
BAR_SURE = 0.6            # a piece's beat of the bar is named from this sure on
COLUMNS = ["At", "Part", "Song", "From", "Beats", "Junction", "Seam"]
PART_COL, SONG_COL = 1, 2
JUNCTION_TIP = ("How well the jump into the piece joins: in units of a typical distance between two beats on "
                "the blocks jumps are judged by (0: as the song itself goes on; 1: as far as two beats at random)")
SEAM_TIP = ("How smooth the jump is on a fixed ruler, whatever the blocks judge it: the change from the last beat "
            "played to the first beat landed, on all nine blocks alike, as a percentile of the changes between "
            "consecutive beats within songs (50: as ordinary as a song's next beat; 0: smaller than any; "
            "100: larger than any)")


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


class _Planner(QObject):
    """Starts walks, plans them on and rebuilds them (`resume`), in one background thread."""

    planned = Signal(int, object, object, str)   # generation, walk, new pieces, error
    found = Signal(int, object, object, object)  # generation, walk, a piece of it, another for its place (None: nothing fits)
    replanned = Signal(int, object, object, str)     # generation, the walk by other wishes, what is decoded of it, error
    preparing = Signal(int)                      # generation: the map of joins is being built (journeys, anchor)
    answered = Signal(object, object)            # what was asked (`ask`), the answer; None: there is none

    def __init__(self, blocks, material, voice, parent=None):
        super().__init__(parent)
        self._blocks = blocks                    # emb -> the blocks its walks judge jumps on (`Project.walk_blocks`)
        self._read_material = material           # emb, tracks -> what walks that mix parts choose from (`Project.parts_material`)
        self._read_voice = voice                 # emb -> its singers, for walks that let them finish (`Project.singers`)
        self._material: tuple[object, Material] | None = None       # the space's, and the space it is of
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="walk-plan")
        self._walker: Walker | None = None
        self._key = None
        self._over = False                       # shut down
        self.gen = 0
        self.read = 0                            # how many times what is known of the songs was forgotten

    @property
    def walker(self) -> Walker | None:
        """The last walker built (song walks keep none of their own)."""
        return self._walker

    def _walker_for(self, emb, tracks, pool, gen: int, options: WalkOptions, goals=(), ending=None) -> Walker:
        key = (id(emb), None if pool is None else frozenset(pool))
        if self._walker is None or self._key != key or self._walker.emb is not emb:
            self._walker, self._key = None, None
            self._walker, self._key = Walker(emb, tracks, self._blocks(emb), pool, lambda: self._read_voice(emb)), key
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

    def _material_of(self, emb, tracks) -> Material:
        if self._material is None or self._material[0] is not emb:
            self._material = None
            self._material = emb, self._read_material(emb, tracks)
        return self._material[1]

    def mix(self, emb, tracks, pool, row: int | None, options: WalkOptions, seconds: float, length: float | None, wishes: Wishes | None = None) -> int:
        """A walk that mixes parts from the beat at `row` (None: where the wishes fit best), `length` s long (None: endless), its first `seconds`
        planned."""
        self.gen += 1
        gen = self.gen

        def job():
            m = self._material_of(emb, tracks)
            walk = PartsWalk.anywhere(m, options, pool, length, wishes) if row is None else PartsWalk(m, row, options, pool, length, wishes)
            return walk, walk.more(seconds, cancelled=lambda: gen != self.gen, extend=False)

        self._pool.submit(self._run, gen, job)
        return gen

    def ask(self, what, emb, tracks, question) -> None:
        """Something about the songs that walks which mix parts choose from: `question(material)` is answered in the planning thread, `answered`
        follows with `what`. Nothing after `shutdown`: an answer that was still on its way then may lead to another question."""
        if self._over:
            return

        def job():
            try:
                answer = question(self._material_of(emb, tracks))
            except Exception:  # noqa: BLE001 - as when nothing is known; planning a walk says what is wrong
                answer = None
            self.answered.emit(what, answer)

        self._pool.submit(job)

    def again(self, emb, tracks, pool, walk: PartsWalk | Recorded, wishes: Wishes, decoded, few: float | None = None) -> int:
        """A walk that mixes parts by other wishes, planned as far as it was (`replanned` follows). `decoded(plan)`: what is heard of it soon;
        `few`: how much it keeps to few songs from there on, if that is to change."""
        self.gen += 1
        gen = self.gen

        def job():
            if gen != self.gen:
                return
            try:
                was = walk if isinstance(walk, PartsWalk) else PartsWalk.saved(walk.plan, self._material_of(emb, tracks), walk.options, pool)
                new = was.again(wishes, few)
                new.more(max(was.time - new.time, 0.0), cancelled=lambda: gen != self.gen)
                self.replanned.emit(gen, new, decoded(new.plan), "")
            except Exception as exc:  # noqa: BLE001 - shown in the panel
                self.replanned.emit(gen, None, None, str(exc) if isinstance(exc, Unfit) else f"{type(exc).__name__}: {exc}")

        self._pool.submit(job)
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

    def more(self, walk, seconds: float, wishes: Wishes | None = None) -> None:
        """`seconds` more of a walk; by these wishes from now on, if they change nothing of what there is."""
        gen = self.gen

        def job():
            if wishes is not None and isinstance(walk, PartsWalk) and wishes != walk.plan.wishes:
                walk.wish(wishes)
            return walk, walk.more(seconds, cancelled=lambda: gen != self.gen, extend=False)

        self._pool.submit(self._run, gen, job)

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
        self.read += 1
        self._pool.submit(self._forget_material)         # (in its thread: it may be reading it)

    def _forget_material(self) -> None:
        self._material = None

    def shutdown(self) -> None:
        self.gen += 1
        self._over = True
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


class _PieceTable(QTableWidget):
    """The strip of a walk of whole songs: a row a piece."""

    def __init__(self):
        super().__init__(0, len(COLUMNS))
        self.setHorizontalHeaderLabels(COLUMNS)
        self.setColumnHidden(PART_COL, True)     # (song walks)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        header = self.horizontalHeader()
        self.horizontalHeaderItem(COLUMNS.index("Junction")).setToolTip(JUNCTION_TIP)
        self.horizontalHeaderItem(COLUMNS.index("Seam")).setToolTip(SEAM_TIP)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(SONG_COL, QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)     # spare room stays after the last column, not inside Song
        self._song_fit = _FitColumn(self, SONG_COL)
        self.setToolTip("The walk's pieces: where each starts in the walk, its part (a song walk: B2 is "
                        "part B's second time), its song and where in it, its length and how well it "
                        "joins the one before (lower is closer; — after a removed piece). Double-click a "
                        "piece to hear the original song from there; right-click to re-roll the walk "
                        "from it (a song walk: its part), remove it or send it to the decks")

    def fit_songs(self) -> None:
        self._song_fit.update()


class WalksPanel(QWidget):
    mixerAsked = Signal()             # show the lanes of the walk in the mixer
    _exported = Signal(str, str)      # path, error ("" when saved)
    _measured = Signal(object, object)   # (walk key, its recurrence or None), from a worker

    def __init__(self, state: AppState, player, parent=None):
        super().__init__(parent)
        self.state, self.player = state, player
        self.whole_stream, self.parts_stream = ShadowStream(), PartsStream()    # walks of whole songs, and of parts
        self.whole_stream.pan = 0.0   # (the shadow's default is to the right)
        self.stream = self.whole_stream                     # the one of the walk there is
        self.mixer = LaneMixer(state, self.parts_stream, self)
        self.engine = AudioEngine(SimpleNamespace(render=lambda n: self.stream.render(n)), self, name="walk-audio")
        self.planner = _Planner(lambda emb: state.project.walk_blocks(emb, state.sel),
                                lambda emb, tracks: state.project.parts_material(emb, tracks, state.sel),
                                lambda emb: state.project.singers(emb), self)
        self.planner.planned.connect(self._on_planned)
        self.planner.found.connect(self._on_found)
        self.planner.replanned.connect(self._on_replanned)
        for changed in (state.partsChanged, state.partNotesRead, state.notesHeard, state.chordsHeard):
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
        self._row_playing = -1
        self._now_piece = None
        self._followed = None         # the piece the views were last made to follow
        self._made: _Made | None = None   # what the walk is made with
        self._frozen = False          # a loaded recipe: played as it is, not planned on
        self._replace: float | None = None   # a rebuilt walk is coming: where to play it from
        self._wanted_again = False    # it is to be planned again as soon as it is planned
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

        self.controls = WalkControls(state)
        self.chooser = self.controls.songs.chooser
        self.status = QLabel()
        self.status.setStyleSheet("color: gray;")
        self.status.setWordWrap(True)
        self._lay_out(self._make_strip(), self._make_actions())
        self._connect()
        self._update_play()
        self._show_wishes()
        self._show_status("Press Play for a walk from the chosen start.")

    def _make_strip(self) -> QWidget:
        """The walk's pieces, and the one playing above them."""
        self.now = QLabel()
        self.now.setTextFormat(Qt.TextFormat.RichText)
        self.now.setToolTip("The piece playing now; its junction: " + JUNCTION_TIP[0].lower() + JUNCTION_TIP[1:]
                            + "; its seam: " + SEAM_TIP[0].lower() + SEAM_TIP[1:])
        self.strip = _PieceTable()
        self.strip.customContextMenuRequested.connect(self._strip_menu)
        self.strip.cellDoubleClicked.connect(self._play_original)
        self.lanes = PartLanes(self.state.label, self.state.color)            # a walk that mixes parts
        self.lanes.clicked.connect(self._play_from)
        self.lanes.menuRequested.connect(self._lanes_menu)
        self.wishes = self.lanes.wishes                                       # … and what one asks of it
        self.wishes.songs = lambda: self.controls.parts.songs_with
        known, self.example = WalkChords(self.planner, self._songs_to_ask, self), Preview(self.state, self.player, self, "example")
        self.wishes.card.chords.offer(known, ChordExamples(known, self.example, self._harmony_file, self))
        self.wishes.offer(Advice(self.planner, self._songs_to_ask, self._options_to_ask, self))
        self.wishes.changed.connect(self._on_wishes)
        self.wishes.sectioned.connect(self._on_sections)
        self.wishes.againRequested.connect(self.plan_again)
        self.wishes.titles = lambda tid: getattr(self.state.project.tracks().get(tid), "title", None) or f"#{tid}"
        self.wishes.likeRequested.connect(self.ask_like)
        self.wishes.keepsChanged.connect(self._on_keeps)
        self._on_keeps(self.wishes.wishes.keeps)
        self.likes = LikeSongs(self.planner, self._songs_to_mix, self.controls.parts.keys.value, self)
        self.likes.written.connect(self._on_written)
        self.mixer.changed.connect(lambda: self.lanes.view.show_silent(lane for lane, gain in self.mixer.gains.items() if not gain))
        self.strips = QStackedWidget()
        self.strips.addWidget(self.strip)
        self.strips.addWidget(self.lanes)
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.now)
        self.now.setVisible(False)
        column.addWidget(self.strips, 1)
        return left

    def _make_actions(self) -> QLayout:
        """Play, Stop, New walk, Keep and Follow, side by side."""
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
        self.export_action.setToolTip("The walk as planned so far, as a WAV file. One that mixes parts is written with its lanes as "
                                      "they are set in the Mixer")
        self.keep_menu.addSeparator()
        self.save_action = self.keep_menu.addAction("Save the recipe…", self._ask_save_recipe)
        self.save_action.setToolTip("The walk's pieces and options as a file, to load it back as it is")
        self.keep_menu.addAction("Load a recipe…", self._ask_load_recipe)
        self.keep_menu.addSeparator()
        self.playlist_action = self.keep_menu.addAction("Save a playlist of its songs…", self._ask_playlist)
        self.keep_menu.setToolTipsVisible(True)
        self.keep_menu.aboutToShow.connect(self._update_keep)
        self.keep_button.setMenu(self.keep_menu)
        self.mixer_button = QPushButton("Mixer")            # (seen with a walk that mixes parts)
        self.mixer_button.setToolTip("Hear a lane of the walk softer, louder, off or alone")
        self.mixer_button.clicked.connect(self.mixerAsked)
        self.mixer_button.hide()
        self.mixer.begun.connect(lambda: self.mixer_button.setVisible(self.mixer.plan is not None))
        self.follow = QCheckBox("Follow the walk")
        self.follow.setToolTip("The Song and Portraits panels and Timelines' one song show the song the walk "
                               "plays, its playhead where the walk is in it (each piece once it has played "
                               f"{FOLLOW_AFTER:g} s, so the briefest are skipped). Clicking a song shows it "
                               "until the next piece")
        self.follow.setChecked(QSettings().value("walks/follow", True, type=bool))
        self.follow.toggled.connect(self._on_follow)
        actions = QHBoxLayout()
        for w in (self.play_button, self.stop_button, self.new_button, self.keep_button, self.mixer_button):
            actions.addWidget(w)
        actions.addSpacing(8)
        actions.addWidget(self.follow)
        actions.addStretch(1)
        return actions

    def _lay_out(self, strip: QWidget, actions: QLayout) -> None:
        """The strip on the left; on the right the actions above the options, which scroll."""
        scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        scroll.setWidget(self.controls)
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(actions)
        column.addWidget(scroll, 1)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(strip)
        self.splitter.addWidget(right)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 2)
        remember(self.splitter, "walks/splitter")
        layout = QVBoxLayout(self)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(self.status)

    def _connect(self) -> None:
        self.timer = QTimer(self, interval=33)
        self.timer.timeout.connect(self._tick)
        self.prefetch_timer = QTimer(self, interval=PREFETCH_MS)
        self.prefetch_timer.timeout.connect(lambda: self.stream.prefetch())
        self.controls.changed.connect(self._on_options)
        self.controls.said.connect(self._show_status)
        self.player.others.append(self)
        self.state.soundStarted.connect(self._on_sound)
        self.state.walkRequested.connect(lambda tid, t: self.new_walk(start=(tid, t)))
        self.state.walkSeekRequested.connect(self.seek)
        self.player.volumeChanged.connect(self.engine.set_volume)
        self.engine.set_volume(self.player.volume)

    def _on_options(self) -> None:
        if self.walk is not None:
            self._show_status("Options changed: New walk starts one with them.")
        elif not self._planning:
            self._show_wishes()

    def _on_chords_changed(self) -> None:
        self.state.project.forget_chords()
        self.planner.forget()

    # --- starting -------------------------------------------------------------------------------

    def _start_row(self, emb) -> tuple[int | None, str] | str:
        """The beat a new walk starts from (None: where the wishes fit best), and how to name it; or why there is none."""
        how = self.controls.route.start_from.currentData()
        if how == "fits":
            return None, "where the wishes fit best"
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
            s = self.controls.route.state_box.currentData()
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
        own = self.wishes.wishes.keeps if self.controls.parts.mix.currentData() == "patchwork" else None
        if own is not None:                             # it starts with that song, wherever else one would have it start
            begin = None, f"the beginning of {self.state.label(own.track_id)}, which plays a part itself"
        elif start is not None:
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
        if row is not None and (gone := self._gone(int(emb.segment_owner(np.array([row]))[0]))):
            self._show_status(gone)
            return
        if self.controls.parts.mixing() or row is None:
            self._new_mixed_walk(emb, row, name)
            return
        lead_in = start is None and self.controls.route.start_from.currentData() == "beginning"
        form = self.controls.form.form()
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
        self._made = _Made(emb, self.chooser.playable_ids(), self.chooser.pool.currentData(), self.controls.options(), goals, anchor,
                           ending)
        self._space_name = emb.name
        self.planner.start(emb, tracks, self._made.pool, row, self._made.options, self._chunk(), goals, anchor,
                           ending, lead_in)
        self._show_status(f"Planning a {'journey' if goals else 'walk'} from {name}{where} in {emb.name}…")
        self._update_play()

    def _new_mixed_walk(self, emb, row: int | None, name: str) -> None:
        if not self.state.project.parts.ids():
            self._show_status(NOT_SEPARATED)
            return
        self._clear()
        self._planning = True
        self._play_when_planned = True
        self._made = _Made(emb, self.chooser.playable_ids(), self.chooser.pool.currentData(), self.controls.options())
        self._space_name = emb.name
        self._show_wishes()
        self.planner.mix(emb, self.state.project.tracks(), self._made.pool, row, self._made.options, self._chunk(),
                         self._limit() or None, self.wishes.wishes if self._made.options.mix == "patchwork" else None)
        self._show_status(f"Planning a walk that mixes parts, from {name}, in {emb.name}…")
        self._update_play()

    def _new_song_walk(self, emb, row: int, name: str, lead_in: bool, form) -> None:
        if isinstance(form, str) and form != "structure":
            self._show_status(form)
            return
        end, ending, where = self.controls.route.end.currentData(), None, ""
        if end != "anywhere":
            tid = self._end_song(emb, row, chosen=end == "song_end")
            if gone := self._gone(tid):
                self._show_status(gone)
                return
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
        self._made = _Made(emb, self.chooser.playable_ids(), self.chooser.pool.currentData(), self.controls.options(), anchor=anchor,
                           form=form)
        self._space_name = emb.name
        self.planner.song(emb, tracks, self._made.pool, row, self._made.options, form, lead_in, ending, anchor)
        what = "its own form" if form == "structure" else form.text
        self._show_status(f"Planning a song walk ({what}) from {name}{where} in {emb.name}…")
        self._update_play()

    def _gone(self, tid: int) -> str:
        """Why a walk can neither start nor end in this song, "" if it can. (Those it passes through are of the pool, which has
        only songs that are found.)"""
        return self.state.missing(tid)

    def _end_song(self, emb, row: int, chosen: bool = True) -> int:
        """The song whose end a walk from `row` ends with: the one chosen beside End (if `chosen`), else
        the focused song, else the song the walk starts in (so a Ctrl+click walks with nothing focused)."""
        tid = self.controls.route.end_song.currentData() if chosen else -1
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
        how = self.controls.route.journey.currentData()
        end = self.controls.route.end.currentData()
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
            if gone := self._gone(tid):
                return gone
            goals.append(song_rows(emb, tid))
            where += f" to {self.state.label(tid)}"
        elif end == "song_end":
            tid = self._end_song(emb, row)
            if gone := self._gone(tid):
                return gone
            length = self.controls.route.length.currentData()
            ending = Ending(song_end_rows(emb, tid), after=max(0.0, length - ENDING_LEAD) if length else 0.0)
            where += f", ending with the end of {self.state.label(tid)}"
        anchor = self._anchor_rows(emb)
        if isinstance(anchor, str):
            return anchor
        return goals, anchor, ending, where

    def _anchor_rows(self, emb):
        """The rows the anchor pulls to (None: the starting song), or why there are none."""
        anchor = None
        if self.controls.steering.anchor.value() > 0:
            to = self.controls.steering.anchor_to.currentData()
            if to == "focus":
                tid = self._focused(emb)
                if tid < 0:
                    return "No focused song in this space for the anchor: click one in Songs."
                anchor = song_rows(emb, tid)
            elif to == "state":
                s = self.controls.steering.anchor_state.currentData()
                if s is None or getattr(emb, "states", None) is None:
                    return "This space has no sound states for the anchor."
                anchor = np.flatnonzero(np.asarray(emb.states) == int(s))
            elif to == "waypoints":
                rows = self._waypoint_rows(emb)
                if not rows:
                    return "No waypoints in this space for the anchor: Ctrl+Shift+click in a 3D view."
                anchor = np.concatenate([rows_near(emb, r) for r in rows])
        return anchor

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
        if isinstance(self.walk, PartsWalk):
            return self.walk.seconds or 0                   # (whatever the options say meanwhile)
        if self._made is not None and (self._made.goals or self._made.ending is not None or self._made.form is not None):
            return 0
        return self.controls.route.length.currentData()

    def _clear(self) -> None:
        """No walk (a new one is coming)."""
        self.pause()
        self.walk = None
        self._over = False
        self._frozen = False
        self._replace = None
        self._wanted_again = False
        self._tried = {}
        self.stream.set_plan(None)
        self.lanes.set_plan(None)
        self.strip.setRowCount(0)
        self.strip.fit_songs()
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
            if self.walk is None:
                self.mixer.begin(None)
            self._show_status(f"Could not plan the walk: {error}")
            self._update_play()
            return
        replace, self._replace = self._replace, None
        first = self.walk is None or replace is not None
        self.walk = walk
        if first:                  # a new walk, or one rebuilt (its kept pieces in its plan already)
            self.strip.setColumnHidden(PART_COL, not isinstance(walk, SongWalk))
            self.mixer.begin(walk.plan if self._mixed() else None)      # (before its sound: that begins as loud as it says)
            if self._mixed():
                self.stream = self.parts_stream
                self.stream.set_plan(walk.plan, self.state.project.parts.sound, self._made.emb.track_ids)
                self.lanes.set_plan(walk.plan)
            else:
                self.stream = self.whole_stream
                self.stream.set_plan(walk.plan, self._paths)
            self._show_wishes()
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
            self.mixer.begin(None)
        elif first and self._play_when_planned:
            self.play()
        self._status_line()
        self._update_play()
        self._compare()
        if self._wanted_again:
            self.plan_again()

    # --- what one asks of a walk (the strip of wishes above its lanes) ---------------------------

    def _patchwork(self) -> bool:
        """Whether the walk there is, or else the one that the options would make, goes by wishes."""
        return self.controls.options().mix == "patchwork" if self.walk is None else self._mixed() and self.walk.plan.options.mix == "patchwork"

    def _show_wishes(self) -> None:
        """The strip goes with a patchwork: with the walk there is, or with the one that the options would make."""
        patchwork, options = self._patchwork(), self.controls.options() if self.walk is None else self.walk.plan.options
        self.wishes.setVisible(patchwork)
        self.strips.setCurrentWidget(self.lanes if self._mixed() or (self.walk is None and patchwork) else self.strip)
        if not patchwork:
            self.lanes.view.length = self._limit() or None          # (a handover has no wishes, but lanes on an axis)
            self.lanes.view.grown()
            return
        length = self._limit() if isinstance(self.walk, PartsWalk) or self.walk is None else self.walk.plan.wishes.length
        self.wishes.set_length(length or None)
        self.lanes.call(lane_names(options, self.wishes.wishes))
        self._compare()
        self.wishes.rows.wonder()

    def _songs_to_ask(self) -> tuple | None:
        """The songs of the walk there is, or of the one that the options would make: their space, all tracks, and which may play."""
        made = self._made
        return (made.emb, self.state.project.tracks(), made.pool) if self.walk is not None and made is not None else self._songs_to_mix()

    def _options_to_ask(self) -> WalkOptions:
        """The options of the same walk."""
        return self.controls.options() if self.walk is None else self.walk.plan.options

    def _harmony_file(self, tid: int) -> str | None:
        """Where the harmony of a song is heard alone."""
        parts = self.state.project.parts
        return str(parts.sound(tid, "rest")) if parts.has(tid, "rest") else None

    def _songs_to_mix(self) -> tuple | None:
        """The same of a new walk."""
        emb = self.chooser.embedding()
        return None if emb is None else (emb, self.state.project.tracks(), self.chooser.playable_ids())

    def ask_like(self) -> None:
        """Which song a new walk is to be like (`like_dialog`)."""
        if not self.state.project.parts.ids():
            self._show_status(NOT_SEPARATED)
            return
        now = self.wishes.wishes
        dialog = LikeDialog(self.likes, self.lanes.view.names, bool(now.rows), now.like.track_id if now.like else -1, self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.accepted.connect(lambda: self.likes.write(dialog.track_id, dialog.take, dialog.keep, now.back))
        dialog.open()

    def _on_written(self, track_id: int, wishes: Wishes | None, bars: int) -> None:
        """What a song does, as wishes: a new walk goes by them. It is as long as the song, fades over so many `bars`, and starts where they fit."""
        if self._closed:
            return
        if wishes is None:
            self._show_status(f"{self.state.label(track_id)} has no sections that a walk could go by.")
            return
        few = self.controls.parts.few
        choose(self.controls.parts.mix, "patchwork")            # (another may have been chosen since the one that there is)
        if wishes.row("section") and not few.value():
            few.setValue(FEW_WITH_SECTIONS)
        self.controls.route.be_like(wishes.length or 0.0, bars)
        self.wishes.show_wishes(wishes)
        self.new_walk()

    def _on_keeps(self, own: Like | None) -> None:
        """Another song plays a part itself, or none does."""
        self.controls.know_own(self.wishes.titles(own.track_id) if own else "")

    def _on_wishes(self, wishes: Wishes) -> None:
        """By hand. What is ahead of the plan is simply done when the walk gets there."""
        self.lanes.call(lane_names(self.controls.options() if self.walk is None else self.walk.plan.options, wishes))
        self._compare()

    def _on_sections(self) -> None:
        """The first section was put. Each that comes back brings songs of its own, unless a walk keeps to few."""
        few = self.controls.parts.few
        if not few.value():
            few.setValue(FEW_WITH_SECTIONS)
            self._show_status(f"With sections a walk goes through more songs, so Few songs is at {FEW_WITH_SECTIONS} % now. It can be changed on the right.")

    def _compare(self) -> None:
        """From when on each lane was planned by other wishes than those in the strip."""
        walk, found = self.walk, {}
        if walk is not None and self._patchwork():
            found = older(walk.plan, self.wishes.wishes, walk.ends if isinstance(walk, PartsWalk) else None)
        moments = {lane: float(walk.plan.when(beat)) for lane, beat in found.items()}
        self.lanes.view.show_older(moments)
        self.wishes.show_again(min(moments.values(), default=None))

    def plan_again(self) -> None:
        """The walk by the wishes in the strip, from where it was planned by others."""
        walk, made = self.walk, self._made
        self._wanted_again = self._planning and walk is not None        # (then as soon as that is done)
        if self._planning or walk is None or made is None or not self.lanes.view.older:
            return
        self._planning = True
        self._show_status("Planning again…")
        options = self.controls.options()
        self.planner.again(made.emb, self.state.project.tracks(), made.pool, walk, self.wishes.wishes, self.parts_stream.decoded,
                           options.mix_few if options.mix == "patchwork" else None)

    def _on_replanned(self, gen: int, walk, ready, error: str) -> None:
        if gen != self.planner.gen or self._closed or self.walk is None:
            return
        self._planning = False
        if walk is None:
            self._wanted_again = False
            self._show_status(f"Could not plan it again: {error}")
            return
        first, anew = min(self.lanes.view.older.values(), default=0.0), set(self.lanes.view.older) == set(self.lanes.names)
        t, self.walk = self.stream.position, walk
        self._tried, self._now_piece = {}, None
        self.parts_stream.go_on(walk.plan, ready)
        self.mixer.go_on(walk.plan)
        self.lanes.go_on(walk.plan)
        self._show_wishes()
        self._moments[:] = [(p.track_id, p.start, p.start + p.source_length) for p in self._lead().pieces]
        self._publish()
        if (t > first and anew) or self._over or t >= self._planned():      # there, something else would sound now
            self.seek(max(0.0, first - BEFORE))
        else:
            self._tick_now()
        self._over = self._frozen = False
        self.stream.prefetch()
        self._status_line()
        self._update_play()
        if self._wanted_again:
            self.plan_again()

    def _extend_shown(self, pieces) -> None:
        """Pieces added to the walk: in the strip, the moments the 3D views draw and the pieces
        Timelines shows."""
        grown = bool(pieces)
        if self._mixed():
            self.lanes.grown()
            pieces = [p for p in pieces if p.lane == "rest"]
        self._moments.extend((p.track_id, p.start, p.start + (p.source_length or p.length)) for p in pieces)
        if not self._mixed():
            self._add_rows(pieces)
        self._prefetch()
        if grown and self.walk is not None:                    # (also where nobody plays the harmony)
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

    def _singer_text(self, p, before=None) -> str:
        """Whether the jump from the piece `before` cuts a singer off, when the walk's singers are known (a walk letting them
        finish) and both songs are separated."""
        walker = getattr(self.walk, "walker", None) or self.planner.walker
        singers = getattr(walker, "_singers", None)
        if singers is None or before is None or min(before.row, p.row) < 0:
            return ""
        left, entered = interrupts(singers, before.row + max(1, before.beats) - 1, p.row)
        if left:
            return "Cuts a singer off in the song before" + (", and comes in while somebody sings" if entered else "")
        if entered:
            return "Comes in while somebody sings"
        return "" if None in (left, entered) else "Cuts no singer off"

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
            before = self.walk.plan.pieces[r - 1] if r > 0 else None
            tip = "\n".join(t for t in (self._key_text(p), self._bar_text(p, before), self._singer_text(p, before)) if t)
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
        self.strip.fit_songs()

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
        self.mixer.begin(None)
        self._made = None
        self._likeness, self._likeness_wanted = (None, ""), None
        self._update_play()
        self._update_keep()
        if self._made_current is not None and self.state.current_track == self._made_current:
            self.state.set_current_track(-1)
        self._made_current = None
        self._followed = None
        self.state.set_follow(-1)                   # the views go back to the focused song
        self._show_wishes()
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
            self.planner.more(walk, self._chunk(planned), self.wishes.wishes if self._patchwork() else None)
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
            self.strip.fit_songs()                            # its name in bold may be wider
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
        name, why = self.lanes.names[piece.lane].lower(), self._why_not_another(piece)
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
            self._show_status(f"No other {self.lanes.names[old.lane].lower()} fits there.")
        else:
            self._change(old, new)

    def remove_part(self, piece) -> None:
        """No piece in the place of one of a walk that mixes parts: its lane rests there."""
        if self._mixed() and self._editable():
            self._change(piece, None)

    def _change(self, old, new) -> None:
        walk = self.walk
        if walk is None or not (walk.exchange if isinstance(walk, PartsWalk) else walk.plan.change)(old, new):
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
        planned = isinstance(walk, PartsWalk)                    # (not one loaded)
        patchwork = planned and walk.options.mix == "patchwork"
        how = ("from a recipe, lasting" if self._frozen else "endless, planned to" if not limit
               else f"of {_clock(limit)}, planned to")
        why = "no other song can carry the harmony" if patchwork and not walk.able["rest"] else "nowhere left to go"
        end = f" (it ends there: {why})" if planned and walk.short else ""
        text = (f"{MIXES.get(walk.options.mix, 'Walk')} in {self._space_name}, {how} {_clock(self._planned())}{end}: "
                f"{len(plan.pieces)} pieces from {len(plan.songs())} songs")
        if planned:
            n = int(walk.pool.sum())
            text += f", of {n} that can be mixed"
            if n < FEW_SONGS:
                text += f" ({songs_lacking(walk.material, self._made.pool)})"
            if patchwork and any(others_may(lane, self.lanes.names) for lane in ("rest", "voice")):
                text += f"; {walk.able['rest']} others can carry the harmony, {walk.able['voice']} the tune"
        out = unfolded(plan.wishes)                              # (one that comes back with its section is one)
        if missed := len({(one.row, out.origin(out.wishes.rows[one.row], one.mark).mark) for one in plan.told if one.why}):
            text += f"; {missed} wish{'es' * (missed > 1)} not met (dashed: the tip says why)"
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
        """A file name for the walk: the song that it is like, or else its first; its preset and space."""
        like = self.walk.plan.wishes.like if self._mixed() else None
        if like is not None and like.track_id in self.state.project.tracks():
            song = f"like {self.state.label(like.track_id)}"
        else:
            song = f"from {self.state.label(self.walk.plan.pieces[0].track_id)}"
        preset = self._made.options if self._made else None
        name = preset_of(preset) if preset is not None else CUSTOM
        folder = QSettings().value(f"walks/{kind}_dir", str(Path.home()))
        kind_name = "Song walk" if isinstance(self.walk, SongWalk) else "Walk"
        if self._mixed():
            o = self.walk.options
            kind_name, name = MIXES[o.mix], f"{o.mix_beats} beats" if o.mix_beats else f"{o.piece:g} s"
        return str(Path(folder) / f"{kind_name} {song.replace('/', '-')} ({name}, {self._space_name}){ext}")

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
        gains = self.mixer.gains
        plan = (copied(self.walk.plan) if mixed                # as it is now
                else dataclasses.replace(self.walk.plan, pieces=list(self.walk.plan.pieces)))
        paths, sound = dict(self._paths), self.state.project.parts.sound

        def job() -> None:
            try:
                write_wav(path, render_parts(plan, sound, fade=EXPORT_FADE, gains=gains) if mixed else render_alone(plan, paths))
            except Exception as exc:  # noqa: BLE001 - shown in the panel
                self._exported.emit(path, f"{type(exc).__name__}: {exc}")
                return
            self._exported.emit(path, "")

        self._exporting = True
        as_set = ", its lanes as they are set in the Mixer" if any(gain != 1 for gain in gains.values()) else ""
        self._show_status(f"Exporting {_clock(end)} of the walk to {Path(path).name}{as_set}…")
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
            self.chooser.space.setCurrentIndex(max(0, self.chooser.space.findData(space)))
        elif space:
            note = f" (its space {space} is not in this selection: in the walk's space instead)"
        i = self.chooser.pool.findData(data.get("pool", "all"))
        if i >= 0:
            self.chooser.pool.setCurrentIndex(i)
        emb = self.chooser.embedding()
        if emb is None:
            self._show_status("No space loaded.")
            return
        tracks = {t: track for t, track in self.state.project.tracks().items() if track.found}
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
        self.controls.load(options, song.form if song is not None else None)
        self._clear()
        self._paths = {t: tr.path for t, tr in tracks.items()}
        self._made = _Made(emb, self.chooser.playable_ids(), self.chooser.pool.currentData(), options,
                           form=song.form if song is not None else None)
        self._space_name = emb.name
        if song is not None:                           # as it was: its parts can be re-rolled
            self._note = note
            self._play_when_planned = True
            self.planner.cancel()
            self._on_planned(self.planner.gen, song, [], "")
            return
        if mixed is not None:                          # as it was, and with what was asked of it
            self._note, self._frozen, self._play_when_planned = note, True, True
            if options.mix == "patchwork":
                self.wishes.show_wishes(mixed.wishes)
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
        self.example.shutdown()
        self.whole_stream.close()
        self.parts_stream.close()
        self.blockSignals(True)

"""AppState: the single source of truth shared by all panels (see docs/gui-plan/)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QColor

from ..analysis.state_colors import PALETTES
from ..analysis.state_colors import palette as state_rgb
from ..analysis.turns import Sides
from ..embedding.model import Embedding
from ..library import ALL_MUSIC
from ..project import Project

# Distinct, readable on a dark background.
TRACK_COLORS = ["#4e9cf5", "#f5a623", "#5fd068", "#f25f5c", "#b78af7", "#3dd6d0", "#f7d046",
                "#ff7eb6", "#a0c4ff", "#c0e85b", "#ff9f6e", "#8be0a4"]


UNDO_STEPS = 50             # changes of the checked songs that Undo can take back


class AppState(QObject):
    selectionChanged = Signal(int)         # the named selection of songs being explored (its id)
    embeddingChanged = Signal(object)      # Embedding
    shownChanged = Signal(list)            # [track_id, ...] checked in the song list: drawn and compared
    focusChanged = Signal(int)             # the one song being looked at (Song, Timelines…; -1 for none)
    stateColorsChanged = Signal()          # the palette of the sound states (View › State colours) changed
    followChanged = Signal(int)            # the song a walk plays that the one-song views follow (-1 for none)
    currentTrackChanged = Signal(int)      # the song loaded in the player (-1 for none)
    positionChanged = Signal(float)        # playback position in seconds
    seekRequested = Signal(int, float)     # (track_id, seconds): somebody wants to play this
    excerptsRequested = Signal(object, object)  # ([(track_id, start, end), ...], key): play them in turn
    tourChanged = Signal(object)           # (key, index, count, (track_id, start, end)) playing, or None
    axisRequested = Signal(int, str)       # (axis 0-2, AxisSource key): show this on an axis
    markersChanged = Signal(object)        # (source row, [match rows]) in the current space, or None
    deckRequested = Signal(object, bool)   # ([DeckSpec, ...], replace the board): put songs on decks
    decksChanged = Signal(object)          # [(track_id, seconds, sounding), ...]: where the decks are
    soundStarted = Signal(str)             # a sound source started ("player", "board", "walk"): the others pause
    walkChanged = Signal()                 # the walk drawn in the 3D views (walk, walk_index) changed
    walkRequested = Signal(int, float)     # (track_id, seconds): start a walk from this moment
    walkPlanChanged = Signal()             # the walk's pieces (walk_pieces) changed: grown, rebuilt or gone
    walkTimeChanged = Signal(float)        # where the walk plays, on its own clock (s)
    walkSeekRequested = Signal(float)      # play the walk from this time on its clock (Timelines)
    waypointsChanged = Signal()            # the walk's waypoints (Ctrl+Shift+click in a 3D view) changed
    shadowChanged = Signal(object)         # (track_id, seconds) the shadow voice plays now, or None
    newSelectionRequested = Signal()       # make a hand-made selection of the checked songs (asks for a name)
    partsChanged = Signal()                # songs were separated into parts, or their parts removed
    sidesChanged = Signal(int)             # who is on each side of a song's question and answer (`sides`) was chosen by hand, or no longer is
    partNotesRead = Signal()               # the notes of separated parts have been read
    chordsHeard = Signal()                 # networks have heard the chords of songs, or what they heard was removed
    notesHeard = Signal()                  # Dettato has heard the notes of separated parts
    libraryChanged = Signal()              # a job changed the library (songs, tags, analyses): reload
    mapAxesRequested = Signal(str, str)    # (x, y) Map axis keys ("songstat.bpm"): show them on its Axes layout

    def __init__(self, project: Project):
        super().__init__()
        self.project = project
        self.sel: int = ALL_MUSIC
        self.embedding: Embedding | None = None
        self.embedding_name: str | None = None
        self.shown: list[int] = []
        self._shown_undo: list[list[int]] = []      # earlier checked songs, for Undo (the last at the end)
        self._shown_redo: list[list[int]] = []
        self.focus: int = -1
        self.follow: int = -1                       # the walk's song the one-song views show instead (-1: none)
        self.current_track: int = -1
        self.position: float = 0.0
        self.markers: tuple[int, list[int]] | None = None
        self.decks: list[tuple[int, float, bool]] = []
        self.shadow: tuple[int, float] | None = None
        self.walk: list[tuple[int, float, float]] = []   # the walk's pieces: (track_id, start, end) in song time
        self.walk_index = -1                              # the piece playing (those before it have played)
        self.walk_pieces: list = []                       # the walk's pieces as planned (shadow.Piece, walk times)
        self.walk_parts = None                            # of a walk that mixes parts: its plan (parts_walk.PartsPlan);
                                                          # walk_pieces are then those of its rest
        self.walk_time: float = 0.0                       # where the walk plays, on its clock (s)
        self.sides: dict[int, Sides] = {}                 # question and answer: the songs' sides chosen by hand
        self.waypoints: list[tuple[int, float]] = []      # (track_id, seconds): journeys go through them
        self._colors: dict[int, QColor] = {}
        self._spaces: dict[str, Embedding] = {}
        self._models: dict[str, object] = {}
        from .frames import FrameCache
        from .heard import HeardWalk

        self.frames = FrameCache(project, self)   # per-frame analyses of songs, shared by panels
        self.heard = HeardWalk(project, self)     # the sound of a walk that mixes parts, analysed
        self.partsChanged.connect(self.frames.forget)       # (before any panel asks again)
        self.libraryChanged.connect(self.frames.retry)      # (files may be there again)
        from .chord_finder import ChordFinder

        self.chords = ChordFinder(self)           # the chord options and the songs' chords, shared by panels
        self._state_info: dict = {}
        saved = QSettings().value("state_colors", "sound")
        self.state_colors: str = saved if saved in PALETTES else "sound"   # "sound" or "distinct"
        self._palettes: dict = {}                    # (id(emb), name) -> (emb, (k, 4) palette)
        self._song_stats: dict = {}      # (selection, space name, id) → analysis.song_stats.SongStats
        self._song_stats_waiting: dict = {}   # key → (job title, callbacks): being computed in a job
        self._song_stats_runners: list = []   # job runners whose failures and cancels are followed
        self._lines: dict[int, dict[str, float]] = {}   # the statistics of the songs' tunes, basses and turns (the same in every space)
        self.libraryChanged.connect(self._song_stats.clear)
        self.libraryChanged.connect(self._forget_lines)
        for changed in (self.partsChanged, self.partNotesRead):     # what reads the song statistics reads them anew
            changed.connect(self.libraryChanged)

    def shutdown(self) -> None:
        """End what is read and analysed in the background."""
        for reader in (self.frames, self.heard, self.chords):
            reader.shutdown()

    def _forget_lines(self) -> None:
        self._lines = {}                # (a new one: a job that still runs fills the old)

    def set_sides(self, tid: int, sides: Sides | None) -> None:
        """Who is on each side of a song's question and answer, while the program runs; None: as the program proposes."""
        if sides != self.sides.get(tid):
            self.sides.pop(tid, None)
            if sides is not None:
                self.sides[tid] = sides
            self.sidesChanged.emit(tid)

    # --- song statistics (the Statistics panel and the Map) -----------------------------

    SONG_STATS_KEPT = 4    # spaces whose song statistics are kept
    SONG_STATS_DIRECT = 20       # songs computed at once in the GUI thread (about 1 s, mostly recurrence and tunes)
    SONG_STATS_SUMMARIES = 100   # missing song summaries computed at once; more, or more songs: a job

    def song_stats_key(self, emb) -> tuple:
        return (self.sel, emb.name, id(emb))

    def cached_song_stats(self, emb):
        """The song statistics of a space if computed, else None."""
        return self._song_stats.get(self.song_stats_key(emb))

    def keep_song_stats(self, key: tuple, stats) -> None:
        self._song_stats[key] = stats
        while len(self._song_stats) > self.SONG_STATS_KEPT:
            self._song_stats.pop(next(iter(self._song_stats)))

    def song_stats(self, emb, profiles=None):
        """The song statistics of a space (`analysis.song_stats`), computed here if not kept (about 20 ms a
        song, mostly the recurrence measures, and some 30 ms the first time for its tune and its bass); the statistics
        read from the song summaries from `profiles`, else from the project."""
        from ..analysis.song_stats import song_stats

        stats = self.cached_song_stats(emb)
        if stats is None:
            stats = song_stats(emb, _summaries(self.project, self.sel, emb, self._lines, profiles=profiles))
            self.keep_song_stats(self.song_stats_key(emb), stats)
        return stats

    def song_stats_soon(self, emb, jobs, on_done, profiles=None):
        """The song statistics of a space if kept, or computed at once when it is small
        (`SONG_STATS_DIRECT` songs, few summaries missing); else None, and they are computed in a
        background job of `jobs`, `on_done(stats)` being called when they are ready (once per space,
        whoever else waits for them)."""
        from ..analysis.song_stats import song_stats

        stats = self.cached_song_stats(emb)
        if stats is not None:
            return stats
        project, sel = self.project, self.sel
        stale = project.profile_store.stale(project.selection_ids(sel))
        if len(emb.track_ids) <= self.SONG_STATS_DIRECT and len(stale) <= self.SONG_STATS_SUMMARIES:
            return self.song_stats(emb, profiles)
        key = self.song_stats_key(emb)
        if key in self._song_stats_waiting:
            self._song_stats_waiting[key][1].append(on_done)
            return None
        title = f"Song statistics of {len(emb.track_ids)} songs ({emb.name})"
        self._song_stats_waiting[key] = (title, [on_done])
        if not any(r is jobs for r in self._song_stats_runners):  # a failed or cancelled job: ask again later
            jobs.failed.connect(lambda t, _msg: self._song_stats_dropped(t))
            jobs.cancelled.connect(self._song_stats_dropped)
            self._song_stats_runners.append(jobs)

        def job(project, progress, emb=emb, sel=sel, lines=self._lines):
            return song_stats(emb, _summaries(project, sel, emb, lines, progress), progress)

        jobs.submit(title, job, lambda result, key=key: self._song_stats_ready(key, result))
        return None

    def _song_stats_ready(self, key: tuple, stats) -> None:
        self.keep_song_stats(key, stats)
        _, callbacks = self._song_stats_waiting.pop(key, ("", []))
        for f in callbacks:
            f(stats)

    def _song_stats_dropped(self, title: str) -> None:
        for key, (t, _) in list(self._song_stats_waiting.items()):
            if t == title:
                del self._song_stats_waiting[key]

    # --- spaces -----------------------------------------------------------------------

    def set_selection(self, sel: int) -> None:
        """Explore another selection: its spaces replace the current ones (load one next)."""
        if sel != self.sel:
            self.sel = sel
            self.invalidate()
            self.embedding_name = None
            self.selectionChanged.emit(sel)

    def space_names(self) -> list[str]:
        return self.project.embeddings(self.sel)

    def get_embedding(self, name: str) -> Embedding:
        """A space, loaded once and kept (axes may borrow components from several spaces)."""
        if name not in self._spaces:
            self._spaces[name] = self.project.load_embedding(name, self.sel)
        return self._spaces[name]

    def get_model(self, name: str):
        """A space's fitted model (to place per-frame values in it), loaded once."""
        if name not in self._models:
            self._models[name] = self.project.load_model(name, self.sel)
        return self._models[name]

    def invalidate(self) -> None:
        """Forget loaded spaces (after a job refitted or deleted them, or the selection changed)."""
        self._spaces.clear()
        self._models.clear()
        self._state_info: dict = {}

    def library_changed(self) -> None:
        """Other songs may be in the library, or the same with other tags, analyses or spaces. The checked ones that have left it
        go first, so that no panel asks for them."""
        self.invalidate()
        shown, tracks = self.shown, self.project.tracks()
        self.shown = [t for t in shown if t in tracks]
        self.libraryChanged.emit()
        if self.shown != shown:
            self.shownChanged.emit(list(self.shown))

    def set_state_colors(self, name: str) -> None:
        """The palette of the sound states everywhere (`analysis.state_colors`): "sound" or "distinct"."""
        if name in PALETTES and name != self.state_colors:
            self.state_colors = name
            QSettings().setValue("state_colors", name)
            self.stateColorsChanged.emit()

    def state_palette(self, emb: Embedding | None = None) -> np.ndarray:
        """(k, 4) float32 RGBA of a space's states (default: the current space) in the chosen
        palette; at least one colour."""
        emb = emb if emb is not None else self.embedding
        k = emb.n_states if emb is not None else 0
        key = (id(emb), self.state_colors)
        hit = self._palettes.get(key)
        if hit is None or hit[0] is not emb:
            rgb = state_rgb(self.state_colors, None if emb is None else emb.state_centers, max(k, 1))
            out = np.ones((len(rgb), 4), np.float32)
            out[:, :3] = rgb
            if len(self._palettes) > 16:
                self._palettes.clear()
            hit = self._palettes[key] = (emb, out)
        return hit[1]

    def state_info(self, emb: Embedding | None = None):
        """Facts about a space's sound states (StateInfo; default: the current space), or None."""
        emb = emb if emb is not None else self.embedding
        if emb is None or emb.states is None:
            return None
        if emb.name not in self._state_info or self._state_info[emb.name].emb is not emb:
            from .state_info import StateInfo

            try:
                model = self.get_model(emb.name)        # names the states from the space's measures
            except Exception:  # noqa: BLE001 - no model file: the states are named from scalars
                model = None
            self._state_info[emb.name] = StateInfo(emb, model, self.project.cfg)
        return self._state_info[emb.name]

    # --- embedding --------------------------------------------------------------------

    def load_embedding(self, name: str) -> None:
        self.embedding = self.get_embedding(name)
        self.embedding_name = name
        self.shown = [t for t in self.shown if t in self.embedding]
        self.embeddingChanged.emit(self.embedding)
        self.shownChanged.emit(list(self.shown))
        self.set_markers(None)

    # --- tracks -----------------------------------------------------------------------

    def set_shown(self, track_ids: list[int]) -> None:
        track_ids = [int(t) for t in track_ids]
        if track_ids != self.shown:
            self._shown_undo = (self._shown_undo + [list(self.shown)])[-UNDO_STEPS:]
            self._shown_redo = []
            self.shown = track_ids
            self.shownChanged.emit(list(track_ids))

    def can_undo_shown(self) -> bool:
        return bool(self._shown_undo)

    def can_redo_shown(self) -> bool:
        return bool(self._shown_redo)

    def undo_shown(self) -> None:
        """The checked songs as they were before the last change (from any panel)."""
        self._step_shown(self._shown_undo, self._shown_redo)

    def redo_shown(self) -> None:
        self._step_shown(self._shown_redo, self._shown_undo)

    def _step_shown(self, take: list, give: list) -> None:
        if not take:
            return
        give.append(list(self.shown))
        ids = take.pop()
        if self.embedding is not None:
            ids = [t for t in ids if t in self.embedding]   # songs of the current space only
        self.shown = ids
        self.shownChanged.emit(list(ids))

    def set_focus(self, track_id: int) -> None:
        """The song the one-song panels show and Play plays (clicked in the song list, or played).
        Focusing a song (even the same one again) stops the views following a walk until its next piece."""
        track_id = int(track_id)
        followed, self.follow = self.follow, -1
        if track_id != self.focus:
            self.focus = track_id
            self.focusChanged.emit(track_id)
        if followed >= 0:
            self.followChanged.emit(-1)

    def set_follow(self, track_id: int) -> None:
        """The song a walk plays now, which the one-song views (Song, Portraits, Timelines' one song)
        show instead of the focused song while the Walks panel's *Follow the walk* is on; -1: none."""
        track_id = int(track_id)
        if track_id != self.follow:
            self.follow = track_id
            self.followChanged.emit(track_id)

    def viewed_song(self) -> int:
        """The song the one-song views show: the one a walk plays (`follow`) if it is in the current
        space, else `focused_song`."""
        emb = self.embedding
        if emb is not None and self.follow >= 0 and self.follow in emb:
            return self.follow
        return self.focused_song()

    def focused_song(self) -> int:
        """The focused song if it is in the current space, else the first checked one, else -1."""
        emb = self.embedding
        if emb is None:
            return -1
        if self.focus >= 0 and self.focus in emb:
            return self.focus
        return next((t for t in self.shown if t in emb), -1)

    def set_current_track(self, track_id: int, position: float = 0.0) -> None:
        """`position`: where in the song it plays from, already set when `currentTrackChanged` comes
        (a walk's piece starts mid-song)."""
        if track_id != self.current_track:
            self.current_track = track_id
            self.position = position
            self.currentTrackChanged.emit(track_id)

    def set_position(self, seconds: float) -> None:
        self.position = seconds
        self.positionChanged.emit(seconds)

    def request_seek(self, track_id: int, seconds: float = 0.0) -> None:
        self.seekRequested.emit(int(track_id), float(seconds))

    def request_excerpts(self, excerpts: list, key=None) -> None:
        """Play excerpts one after another (a "tour"); asking again with the same `key` while it
        plays skips to the next excerpt."""
        if excerpts:
            self.excerptsRequested.emit(list(excerpts), key)

    def send_to_decks(self, specs: list, replace: bool = False) -> None:
        """Put songs on the Audition panel's decks (`audition.DeckSpec`s); `replace` empties it first."""
        if specs:
            self.deckRequested.emit(list(specs), replace)

    def set_decks(self, decks: list[tuple[int, float, bool]]) -> None:
        self.decks = decks
        self.decksChanged.emit(decks)

    def set_shadow(self, shadow: tuple[int, float] | None) -> None:
        """Where the shadow voice is (song, seconds), or None when it is silent."""
        if shadow != self.shadow:
            self.shadow = shadow
            self.shadowChanged.emit(shadow)

    def set_walk(self, pieces: list[tuple[int, float, float]], index: int) -> None:
        """The walk to draw: its pieces (a list the Walks panel extends as it plans) and the one
        playing; the views draw the pieces up to it."""
        self.walk, self.walk_index = pieces, index
        self.walkChanged.emit()

    def set_walk_pieces(self, pieces: list, parts=None) -> None:
        """The walk's pieces as planned (a copy of the list: the Walks panel extends its own), and the plan of a walk that
        mixes parts (a copy too)."""
        self.walk_pieces, self.walk_parts = list(pieces), parts
        self.walkPlanChanged.emit()

    def set_walk_time(self, seconds: float) -> None:
        if seconds != self.walk_time:
            self.walk_time = float(seconds)
            self.walkTimeChanged.emit(self.walk_time)

    def request_walk_seek(self, seconds: float) -> None:
        self.walkSeekRequested.emit(float(seconds))

    def request_walk(self, track_id: int, seconds: float) -> None:
        self.walkRequested.emit(int(track_id), float(seconds))

    def add_waypoint(self, track_id: int, seconds: float) -> None:
        self.waypoints = self.waypoints + [(int(track_id), float(seconds))]
        self.waypointsChanged.emit()

    def clear_waypoints(self) -> None:
        if self.waypoints:
            self.waypoints = []
            self.waypointsChanged.emit()

    def set_markers(self, markers: tuple[int, list[int]] | None) -> None:
        """Passages to point out in the views: a source row and the rows that sound like it."""
        self.markers = markers
        self.markersChanged.emit(markers)

    # --- presentation -----------------------------------------------------------------

    def label(self, track_id: int) -> str:
        return self.project.label(track_id)

    def missing(self, track_id: int) -> str:
        """Why a song cannot be played: its file is not there now, whatever the last look at the folders found. "" if it is, and
        for a song that is not in the library."""
        track = self.project.tracks().get(int(track_id))
        return "" if track is None or Path(track.path).exists() else f"{track.label}: its file is not there ({track.path})"

    def color(self, track_id: int) -> QColor:
        """Stable colour per track for this session, shared by all views."""
        if track_id not in self._colors:
            self._colors[track_id] = QColor(TRACK_COLORS[len(self._colors) % len(TRACK_COLORS)])
        return self._colors[track_id]


def _summaries(project, sel: int, emb, lines: dict[int, dict[str, float]], progress=None, profiles=None) -> dict | None:
    """The song statistics read from the song summaries (`analysis.song_stats.summary_values`), computing
    missing summaries, and from the songs' separated parts; those unavailable are left missing. The pitch of the tune is that
    of who leads where it is known. `lines` keeps what the tunes and the basses tell (`analysis.comes_back.line_statistics`), and
    how much the sides of the band take turns."""
    from ..analysis.comes_back import lines_of_songs
    from ..analysis.parts import library_shares
    from ..analysis.song_stats import summary_values
    from ..analysis.turns import turns_of_songs

    ids = [int(t) for t in emb.track_ids]
    found = library_shares(project.parts, project.selection_ids(sel))
    new = set(ids) - set(lines)
    turns = turns_of_songs(project.parts, emb, new, progress)
    lines |= lines_of_songs(project.parts, project.cfg, emb, new, progress)
    for tid, value in turns.items():
        lines.setdefault(tid, {})["turns"] = value
    try:
        found |= summary_values(profiles if profiles is not None else project.song_profiles(sel, progress))
    except Exception:  # noqa: BLE001 - summaries unavailable: the statistics are left missing
        pass
    for tid in ids:
        for key, value in lines.get(tid, {}).items():
            found.setdefault(key, {})[tid] = value
    return found

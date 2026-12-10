"""Walks: new music stitched from consecutive pieces of the selection's songs, played live.

The planning is in `walk.py` (no Qt); the walk is played by the shadow's stream (`ShadowStream`,
its clock the master: there is no song to follow) through its own audio output. A walk is planned
in one background thread, a stretch ahead of where it plays (`PLAN_AHEAD`, `PLAN_CHUNK`): endless
walks go on for as long as they play; walks of a set length stop at its end.

While a walk plays, its sounding piece is the program's current song and position (as the Audition
board's sounding deck), so the 3D views, Timelines and Meters follow it. The walk, the player and
the board never play together (`AppState.soundStarted`); Space pauses whichever plays.
"""

from __future__ import annotations

import bisect
import dataclasses
import html
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout,
                               QHeaderView, QLabel, QPushButton, QSizePolicy, QSpinBox, QStyle,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..audition import SR, typical_moment
from ..shadow import ShadowStream
from ..walk import PRESETS, Walker, WalkOptions
from .audition_panel import BUFFER_FRAMES, AudioEngine
from .flow_layout import FlowLayout, pair
from .space_pool import SpacePool
from .state import AppState

LATENCY = BUFFER_FRAMES / SR
PLAN_AHEAD = 20.0      # s: plan more when less than this is planned ahead of the walk
PLAN_CHUNK = 30.0      # s planned at a time
PREFETCH_MS = 250
CUSTOM = "Custom"
LENGTHS = [(0, "Endless"), (60, "1 min"), (120, "2 min"), (300, "5 min"), (600, "10 min"), (1800, "30 min")]
STARTS = {"now": "The playing moment", "focus": "The focused song", "state": "A sound state"}
PRESET_TIPS = {
    "Collage": "A jump every beat: a collage of many songs",
    "Patchwork": "A jump every 4 beats, each a continuation of what would have come next",
    "Drift": "Pieces of 4–16 beats cut at the best jump, judged on 4 beats back and 2 ahead",
    "Wander": "Shorter pieces (2–8 beats), lightly smoothed: moves around more",
    "DJ": "Long pieces (16–64 beats) joined at the best place, crossfaded over a beat",
}


def _clock(seconds: float) -> str:
    m, s = divmod(int(max(0.0, seconds)), 60)
    return f"{m}:{s:02d}"


class _Planner(QObject):
    """Starts walks and plans them on, in one background thread."""

    planned = Signal(int, object, object, str)   # generation, walk, new pieces, error

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="walk-plan")
        self._walker: Walker | None = None
        self._key = None
        self.gen = 0

    def start(self, emb, tracks, pool, row: int, options: WalkOptions, seconds: float) -> int:
        self.gen += 1
        gen = self.gen

        def job():
            key = (id(emb), None if pool is None else frozenset(pool))
            if self._walker is None or self._key != key or self._walker.emb is not emb:
                self._walker, self._key = None, None
                self._walker, self._key = Walker(emb, tracks, pool), key
            walk = self._walker.start(row, options)
            return walk, walk.more(seconds, cancelled=lambda: gen != self.gen, extend=False)

        self._pool.submit(self._run, gen, job)
        return gen

    def more(self, walk, seconds: float) -> None:
        gen = self.gen
        self._pool.submit(self._run, gen, lambda: (walk, walk.more(seconds, cancelled=lambda: gen != self.gen,
                                                                    extend=False)))

    def _run(self, gen: int, job) -> None:
        if gen != self.gen:
            return
        try:
            walk, pieces = job()
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            self.planned.emit(gen, None, None, f"{type(exc).__name__}: {exc}")
            return
        if gen == self.gen:
            self.planned.emit(gen, walk, pieces, "")

    def cancel(self) -> None:
        self.gen += 1

    def shutdown(self) -> None:
        self.gen += 1
        self.blockSignals(True)
        self._pool.shutdown(wait=False, cancel_futures=True)


class WalksPanel(QWidget):
    def __init__(self, state: AppState, player, parent=None):
        super().__init__(parent)
        self.state, self.player = state, player
        self.stream = ShadowStream()
        self.engine = AudioEngine(self.stream, self, name="walk-audio")
        self.planner = _Planner(self)
        self.planner.planned.connect(self._on_planned)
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

        # --- widgets ---
        self.play_button = QPushButton()
        self.play_button.setToolTip("Play or pause the walk (a new one if there is none)")
        self.play_button.clicked.connect(self.toggle)
        self.new_button = QPushButton("New walk")
        self.new_button.setToolTip("Start a new walk from the chosen start, with the options as they are")
        self.new_button.clicked.connect(self.new_walk)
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
                                   "decks or in a walk), the focused song's most typical moment, or a long "
                                   "stretch of a sound state")
        self.state_box = QComboBox()
        self.state_box.setToolTip("The sound state a new walk starts in")
        self.length = QComboBox()
        for seconds, label in LENGTHS:
            self.length.addItem(label, seconds)
        self.length.setToolTip("How long a walk lasts; an endless one is planned on while it plays")

        self.pieces = QComboBox()
        self.pieces.addItem("Fixed", "fixed")
        self.pieces.addItem("Adaptive", "adaptive")
        self.pieces.setToolTip("Fixed: a jump every N beats. Adaptive: pieces between Min and Max beats, "
                               "cut where the jump joins best")
        self.every = QSpinBox(minimum=1, maximum=64, suffix=" beats")
        self.every.setToolTip("Beats per piece")
        self.min_piece = QSpinBox(minimum=1, maximum=128)
        self.min_piece.setToolTip("Shortest piece (beats)")
        self.max_piece = QSpinBox(minimum=1, maximum=256)
        self.max_piece.setToolTip("Longest piece (beats), unless the threshold lets it carry on")
        self.threshold = QSpinBox(minimum=0, maximum=90, singleStep=10, suffix=" %", specialValueText="off")
        self.threshold.setToolTip("Jump only where the join is among the best this share of the walk's own "
                                  "jumps so far; otherwise the piece carries on (as long as its song lasts)")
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

        self.now = QLabel()
        self.now.setTextFormat(Qt.TextFormat.RichText)
        self.now.setToolTip("The piece playing now")
        self.strip = QTableWidget(0, 5)
        self.strip.setHorizontalHeaderLabels(["At", "Song", "From", "Beats", "Junction"])
        self.strip.verticalHeader().setVisible(False)
        self.strip.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.strip.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.strip.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.strip.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.strip.setToolTip("The walk's pieces: where each starts in the walk, its song and where in it, "
                              "its length and how well it joins the one before (lower is closer). "
                              "Double-click a piece to hear the original song from there")
        self.strip.cellDoubleClicked.connect(self._play_original)
        self.status = QLabel()
        self.status.setStyleSheet("color: gray;")
        self.status.setWordWrap(True)

        crossfade = QWidget()
        cl = QHBoxLayout(crossfade)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(QLabel("Crossfade:"))
        cl.addWidget(self.crossfade)
        cl.addWidget(self.crossfade_unit)
        new_seed = QPushButton("New")
        new_seed.setToolTip("A new seed: another walk")
        new_seed.clicked.connect(lambda: self.seed.setValue((self.seed.value() + 1) % 10000))
        seed = QWidget()
        sl = QHBoxLayout(seed)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(QLabel("Seed:"))
        sl.addWidget(self.seed)
        sl.addWidget(new_seed)
        self.seed_row = seed

        self.every_pair = pair("Every:", self.every)
        self.min_pair, self.max_pair = pair("Min:", self.min_piece), pair("Max:", self.max_piece)
        self.threshold_pair = pair("Threshold:", self.threshold)
        self.bpm_pair = pair("Beat:", self.bpm)
        self.state_pair = pair("State:", self.state_box)
        rows = [
            [self.play_button, self.new_button, pair("Preset:", self.preset), pair("Space:", self.space),
             pair("Songs:", self.pool), self.other_songs],
            [pair("Start:", self.start_from), self.state_pair, pair("Length:", self.length),
             pair("Tempo:", self.tempo), self.bpm_pair, crossfade],
            [pair("Pieces:", self.pieces), self.every_pair, self.min_pair, self.max_pair, self.threshold_pair,
             pair("Look back:", self.look_back), pair("Look ahead:", self.look_ahead)],
            [pair("Variety:", self.variety), seed, pair("No repeats:", self.no_repeat)],
        ]
        layout = QVBoxLayout(self)
        for row in rows:
            holder = QWidget()
            flow = FlowLayout(holder)
            for w in row:
                flow.addWidget(w)
            policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            policy.setHeightForWidth(True)
            holder.setSizePolicy(policy)
            layout.addWidget(holder)
        layout.addWidget(self.now)
        layout.addWidget(self.strip, 1)
        layout.addWidget(self.status)

        # --- timers, settings, signals ---
        self.timer = QTimer(self, interval=33)
        self.timer.timeout.connect(self._tick)
        self.prefetch_timer = QTimer(self, interval=PREFETCH_MS)
        self.prefetch_timer.timeout.connect(self.stream.prefetch)
        self._restore()

        self.preset.currentIndexChanged.connect(self._on_preset)
        for w in (self.pieces, self.tempo):
            w.currentIndexChanged.connect(self._on_option)
        for w in (self.every, self.min_piece, self.max_piece, self.threshold, self.look_back, self.look_ahead,
                  self.variety, self.seed, self.no_repeat, self.bpm, self.crossfade):
            w.valueChanged.connect(self._on_option)
        self.other_songs.toggled.connect(self._on_option)
        self.crossfade_unit.currentIndexChanged.connect(self._on_crossfade_unit)
        for w in (self.start_from, self.length, self.state_box):
            w.currentIndexChanged.connect(self._on_option)
        self.chooser.changed.connect(self._on_space)

        player.others.append(self)
        state.soundStarted.connect(lambda source: source != "walk" and self.pause())
        state.walkRequested.connect(lambda tid, t: self.new_walk(start=(tid, t)))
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
            pieces=self.pieces.currentData(), every=self.every.value(), min_piece=self.min_piece.value(),
            max_piece=self.max_piece.value(), look_back=self.look_back.value(), look_ahead=self.look_ahead.value(),
            threshold=self.threshold.value() / 100.0, variety=self.variety.value(), seed=self.seed.value(),
            no_repeat=self.no_repeat.value(), other_songs=self.other_songs.isChecked(),
            crossfade=0.04 if beats else self.crossfade.value() / 1000.0,
            crossfade_beats=self.crossfade.value() if beats else 0.0,
            tempo=self.tempo.currentData(), beat=60.0 / self.bpm.value() if self.bpm.value() else 0.0)

    def set_options(self, o: WalkOptions) -> None:
        self._loading = True
        try:
            self.pieces.setCurrentIndex(max(0, self.pieces.findData(o.pieces)))
            self.every.setValue(o.every)
            self.min_piece.setValue(o.min_piece)
            self.max_piece.setValue(o.max_piece)
            self.threshold.setValue(int(round(o.threshold * 100)))
            self.look_back.setValue(o.look_back)
            self.look_ahead.setValue(o.look_ahead)
            self.variety.setValue(o.variety)
            self.seed.setValue(o.seed)
            self.no_repeat.setValue(o.no_repeat)
            self.other_songs.setChecked(o.other_songs)
            self.tempo.setCurrentIndex(max(0, self.tempo.findData(o.tempo)))
            self.bpm.setValue(int(round(60.0 / o.beat)) if o.beat > 0 else 0)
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
                                             tempo=keep.tempo, beat=keep.beat))
        self._on_option()

    def _matching_preset(self) -> str:
        o = dataclasses.replace(self.options(), seed=0, other_songs=False, tempo="free", beat=0.0)
        return next((n for n, p in PRESETS.items() if p == o), CUSTOM)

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

    def _update_enabled(self) -> None:
        fixed = self.pieces.currentData() == "fixed"
        self.every_pair.setVisible(fixed)
        for w in (self.min_pair, self.max_pair, self.threshold_pair):
            w.setVisible(not fixed)
        self.bpm_pair.setVisible(self.tempo.currentData() == "stretch")
        self.state_pair.setVisible(self.start_from.currentData() == "state")
        self.seed_row.setEnabled(self.variety.value() > 1)

    def _on_space(self) -> None:
        """Another space or pool: list its sound states for the start."""
        emb = self.chooser.embedding()
        current = self.state_box.currentData()
        if current is None:
            current = QSettings().value("walks/start_state", None)
        self.state_box.blockSignals(True)
        self.state_box.clear()
        info = self.state.state_info(emb) if emb is not None else None
        if info is not None:
            for s in info.order:
                self.state_box.addItem(f"{int(s)}: {info.name(int(s))}", int(s))
        if current is not None:
            self.state_box.setCurrentIndex(max(0, self.state_box.findData(int(current))))
        self.state_box.blockSignals(False)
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
        elif how == "focus":
            tid = self.state.focused_song() if self.chooser.embedding() is self.state.embedding else self.state.focus
            if tid < 0 or tid not in emb:
                return "No focused song in this space: click one in Songs."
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
        self.pause()
        self.walk = None
        self._over = False
        self.stream.set_plan(None)
        self.strip.setRowCount(0)
        self._row_playing = -1
        self._now_piece = None
        self.now.setText("")
        self._moments = []
        self.state.set_walk(self._moments, -1)
        self._planning = True
        self._play_when_planned = True
        tracks = self.state.project.tracks()
        self._paths = {t: tr.path for t, tr in tracks.items()}
        options = self.options()
        self._space_name = emb.name
        self.planner.start(emb, tracks, self.chooser.pool_ids(), row, options, self._chunk())
        self._show_status(f"Planning a walk from {name} in {emb.name}…")
        self._update_play()

    def _chunk(self, planned: float = 0.0) -> float:
        limit = self.length.currentData()
        return PLAN_CHUNK if not limit else max(0.0, min(PLAN_CHUNK, limit - planned))

    def _on_planned(self, gen: int, walk, pieces, error: str) -> None:
        if gen != self.planner.gen or self._closed:
            return
        self._planning = False
        if walk is None:
            self._show_status(f"Could not plan the walk: {error}")
            self._update_play()
            return
        first = self.walk is None
        self.walk = walk
        if first:
            self.stream.set_plan(walk.plan, self._paths)
            self.stream.seek(0.0)
        walk.plan.extend(pieces)
        self._moments.extend((p.track_id, p.start, p.start + (p.source_length or p.length)) for p in pieces)
        self._add_rows(pieces)
        self.stream.prefetch()
        if not walk.plan.pieces:
            self._show_status("Nowhere to go from there (no other songs in the pool?).")
            self.walk = None
        elif first and self._play_when_planned:
            self.play()
        self._status_line()
        self._update_play()

    def _add_rows(self, pieces) -> None:
        for p in pieces:
            r = self.strip.rowCount()
            self.strip.insertRow(r)
            junction = "start" if r == 0 else f"{p.distance:.2f}"
            beats = f"{p.beats}" + (" ↔" if p.source_length else "")
            for c, text in enumerate([_clock(p.at), self.state.label(p.track_id), _clock(p.start), beats, junction]):
                item = QTableWidgetItem(text)
                if c == 1:
                    item.setForeground(self.state.color(p.track_id))
                if c in (0, 2, 3, 4):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.strip.setItem(r, c, item)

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
        planned = plan.pieces[-1].at + plan.pieces[-1].length if plan.pieces else 0.0
        limit = self.length.currentData()
        if t >= planned and (walk.ended or (limit and planned >= limit - 1e-6)):
            self.pause()
            self._over = True
            self._show_status(f"The walk is over: {len(plan.pieces)} pieces from {len(plan.songs())} songs, "
                              f"{_clock(planned)}. Play starts a new one.")
            return
        if (not self._planning and not walk.ended and planned - t < PLAN_AHEAD
                and (not limit or planned < limit - 1e-6)):
            self._planning = True
            self.planner.more(walk, self._chunk(planned))
        piece = plan.piece_at(t)
        if piece is None:
            return
        k = piece.source_length / piece.length if piece.source_length else 1.0
        if self.state.current_track != piece.track_id:
            self.state.set_current_track(piece.track_id)
        self.state.set_position(piece.start + (t - piece.at) * k)
        if piece is not self._now_piece:
            self._show_now(piece, plan)

    def _show_now(self, piece, plan) -> None:
        self._now_piece = piece
        i = bisect.bisect_right(plan._starts, piece.at) - 1
        name = html.escape(self.state.label(piece.track_id))
        color = self.state.color(piece.track_id).name()
        self.now.setText(f'Now: <b style="color:{color}">{name}</b> from {_clock(piece.start)}'
                         f'<span style="color:gray"> · piece {i + 1} of {len(plan.pieces)}'
                         + ("" if i <= 0 else f" · junction {piece.distance:.2f}") + "</span>")
        if i >= 0 and i != self._row_playing:
            self._row_playing = i
            self.state.set_walk(self._moments, i)
            self.strip.blockSignals(True)
            self.strip.selectRow(i)
            self.strip.blockSignals(False)
            self.strip.scrollToItem(self.strip.item(i, 0), QAbstractItemView.ScrollHint.PositionAtCenter)

    def _play_original(self, row: int, _col: int) -> None:
        """Hear the piece's song from where the piece starts (in the player: the walk pauses)."""
        if self.walk is not None and 0 <= row < len(self.walk.plan.pieces):
            p = self.walk.plan.pieces[row]
            self.state.request_seek(p.track_id, p.start)

    def _status_line(self) -> None:
        walk = self.walk
        if walk is None:
            return
        plan = walk.plan
        planned = plan.pieces[-1].at + plan.pieces[-1].length if plan.pieces else 0.0
        limit = self.length.currentData()
        how = "endless, planned" if not limit else f"of {_clock(limit)}, planned"
        end = " (it ends there: nowhere left to go)" if walk.ended else ""
        self._show_status(f"Walk in {self._space_name}, {how} to {_clock(planned)}{end}: "
                          f"{len(plan.pieces)} pieces from {len(plan.songs())} songs.")

    # --- settings ------------------------------------------------------------------------------

    def _restore(self) -> None:
        s = QSettings()
        s.beginGroup("walks")
        values = {}
        for f in dataclasses.fields(WalkOptions):
            v = s.value(f.name)
            if v is None:
                continue
            try:
                values[f.name] = (v in (True, "true")) if isinstance(f.default, bool) else type(f.default)(v)
            except (TypeError, ValueError):
                pass
        preset = s.value("preset", "Drift")
        base = PRESETS.get(preset, WalkOptions())
        self.set_options(dataclasses.replace(base, **values) if values else base)
        self.start_from.setCurrentIndex(max(0, self.start_from.findData(s.value("start", "now"))))
        self.length.setCurrentIndex(max(0, self.length.findData(int(s.value("length", 0)))))
        s.endGroup()
        self._loading = True
        self.preset.setCurrentIndex(self.preset.findData(self._matching_preset()))
        self._loading = False

    def _save(self) -> None:
        s = QSettings()
        s.beginGroup("walks")
        o = self.options()
        for f in dataclasses.fields(WalkOptions):
            s.setValue(f.name, getattr(o, f.name))
        s.setValue("preset", self.preset.currentData())
        s.setValue("start", self.start_from.currentData())
        s.setValue("length", self.length.currentData())
        if self.state_box.currentData() is not None:
            s.setValue("start_state", self.state_box.currentData())
        s.endGroup()

    def _show_status(self, text: str) -> None:
        self.status.setText(text)

    def shutdown(self) -> None:
        """At quit: stop the sound, the planner and the decoders."""
        self._closed = True
        self.timer.stop()
        self.prefetch_timer.stop()
        self.planner.shutdown()
        self.engine.shutdown()
        self.stream.close()
        self.blockSignals(True)

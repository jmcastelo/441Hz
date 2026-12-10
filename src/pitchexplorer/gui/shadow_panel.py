"""Shadow: while a song plays, a second voice plays stretches of other songs close to it in a space.

The matching and the live stream are in `shadow.py` (no Qt); this panel holds the options and the
presets, plans the whole song in the background (one thread: when the voice is turned on, or the
song, the space, the pool or an option changes), and plays the plan in its own audio output (the
Audition board's `AudioEngine`, with the shadow's stream as its mixer).

The voice follows the main player: it plays while the player plays the planned song, pauses with
it, and is moved to the player's position when the two drift apart by more than `RESYNC` (a seek,
a new tour excerpt). The two outputs are not sample-locked. The main song cannot be panned (the
player is Qt's), so only the shadow is; the **balance** lowers one voice or the other (the song
through the player's volume).
"""

from __future__ import annotations

import dataclasses
import html
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QMenu,
                               QPushButton, QSizePolicy, QSlider, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from ..audition import SR
from ..shadow import (PRESETS, ShadowMatcher, ShadowOptions, ShadowStream, balance_gains, render, render_alone,
                      write_wav)
from .audition_panel import BUFFER_FRAMES, AudioEngine
from .flow_layout import FlowLayout, pair
from .state import AppState

LATENCY = BUFFER_FRAMES / SR   # s the stream renders ahead of what is heard
RESYNC = 0.15                  # s of drift from the main player before the voice is moved
PREFETCH_MS = 250
REPLAN_MS = 300                # options settle this long before a new plan
CUSTOM = "Custom"
BLOCK_LABELS = {"every": "Every N beats", "states": "At state changes", "adaptive": "Adaptive"}
FIT_LABELS = {"cut_fill": "Cut and fill", "free": "Free", "stretch": "Stretch"}
PRESET_TIPS = {
    "Collage": "A new song every beat, among the 3 best: a choppy collage, a sound of its own",
    "Patchwork": "A new song every 4 beats, slightly smoothed",
    "Drift": "Blocks of 4–16 beats cut where the matches are best, joined smoothly",
    "Sections": "Blocks follow the song's sound states (4–32 beats)",
    "DJ": "Long free-running passages (16–64 beats), joined smoothly, crossfaded over a beat",
}


class _Planner(QObject):
    """Plans in one background thread; the result comes back as a signal in the GUI thread."""

    planned = Signal(int, object, str)      # generation, plan (or None), error

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="shadow-plan")
        self._matcher: ShadowMatcher | None = None
        self._matcher_key = None
        self.gen = 0

    def submit(self, emb, tracks, pool, track_id: int, options: ShadowOptions) -> int:
        self.gen += 1
        gen = self.gen
        self._pool.submit(self._run, gen, emb, tracks, pool, track_id, options)
        return gen

    def cancel(self) -> None:
        self.gen += 1

    def _run(self, gen, emb, tracks, pool, track_id, options) -> None:
        if gen != self.gen:
            return
        try:
            key = (id(emb), None if pool is None else frozenset(pool))
            if self._matcher is None or self._matcher_key != key or self._matcher.emb is not emb:
                self._matcher, self._matcher_key = None, None          # free the old indexes first
                self._matcher, self._matcher_key = ShadowMatcher(emb, tracks, pool), key
            plan = self._matcher.plan(track_id, options, cancelled=lambda: gen != self.gen)
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            self.planned.emit(gen, None, f"{type(exc).__name__}: {exc}")
            return
        if gen == self.gen:
            self.planned.emit(gen, plan, "")

    def shutdown(self) -> None:
        self.gen += 1
        self.blockSignals(True)
        self._pool.shutdown(wait=False, cancel_futures=True)


def _clock(seconds: float) -> str:
    m, s = divmod(int(max(0.0, seconds)), 60)
    return f"{m}:{s:02d}"


class ShadowPanel(QWidget):
    _exported = Signal(str, str)      # path, error ("" when saved)

    def __init__(self, state: AppState, player, parent=None):
        super().__init__(parent)
        self.state, self.player = state, player
        self.stream = ShadowStream()
        self.engine = AudioEngine(self.stream, self, name="shadow-audio")
        self.planner = _Planner(self)
        self.planner.planned.connect(self._on_planned)
        self._want = None             # what the plan being made (or the one playing) is for
        self._sounding = False
        self._closed = False
        self._loading = False         # widgets being set from code: no "Custom", no replans
        self._groups: dict[str, list[int]] = {}
        self._now_piece = None        # the piece the now-playing line shows
        self._export_pool = ThreadPoolExecutor(1, thread_name_prefix="shadow-export")
        self._exporting = False
        self._exported.connect(self._on_exported)

        self.action = QAction("Shadow", self, checkable=True)
        self.action.setToolTip("Shadow voice: while a song plays, other songs close to it in a space "
                               "play along, quieter or to one side (options in the Shadow panel)")
        self.action.toggled.connect(self._on_toggled)

        # --- widgets ---
        self.on_button = QToolButton()
        self.on_button.setDefaultAction(self.action)
        self.preset = QComboBox()
        for name in PRESETS:
            self.preset.addItem(name, name)
            self.preset.setItemData(self.preset.count() - 1, PRESET_TIPS.get(name, ""), Qt.ItemDataRole.ToolTipRole)
        self.preset.addItem(CUSTOM, CUSTOM)
        self.preset.setToolTip("Useful combinations of the options; changing an option makes it Custom")
        self.space = QComboBox()
        self.space.setToolTip("The space whose closeness picks the passages: the toolbar's, or a chosen one")
        self.pool = QComboBox()
        self.pool.setToolTip("The songs the shadow may come from (never the playing song or another "
                             "version of it)")
        self.pool.setMinimumContentsLength(18)
        self.pool.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.exclude_artist = QCheckBox("Not its artist")
        self.exclude_artist.setToolTip("Leave out the playing song's artist")

        self.blocks = QComboBox()
        for key, label in BLOCK_LABELS.items():
            self.blocks.addItem(label, key)
        self.blocks.setToolTip("Where the shadow may switch to another passage. Every N beats; at changes "
                               "of the song's sound state; or adaptive, cut where the next match is best")
        self.every = QSpinBox(minimum=1, maximum=64, suffix=" beats")
        self.every.setToolTip("Beats per block")
        self.min_block = QSpinBox(minimum=1, maximum=64)
        self.min_block.setToolTip("Shortest block (beats)")
        self.max_block = QSpinBox(minimum=1, maximum=128)
        self.max_block.setToolTip("Longest block (beats)")
        self.fit = QComboBox()
        for key, label in FIT_LABELS.items():
            self.fit.addItem(label, key)
        self.fit.setToolTip("Cut and fill: a passage plays only its matched beats (cut at the block's end; "
                            "a shorter one is followed by the best match for the rest). Free: it plays "
                            "the block's length from the matched moment. Stretch: its matched beats are "
                            "stretched to the block's length (pitch kept), so the shadow keeps the song's beat")
        self.crossfade = QDoubleSpinBox()
        self.crossfade.setToolTip("Crossfade between pieces")
        self.crossfade_unit = QComboBox()
        self.crossfade_unit.addItems(["ms", "beats"])
        self.crossfade_unit.setToolTip("In milliseconds, or in beats of the playing song")
        self.look_back = QSpinBox(minimum=0, maximum=16, suffix=" beats")
        self.look_back.setToolTip("Smoothness: how many beats the shadow has just played are compared with "
                                  "what precedes each candidate in its own song (0: closeness alone)")
        self.join = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.05, decimals=2)
        self.join.setToolTip("Weight of the join against closeness to the song (0–1); the natural "
                             "continuation of a passage joins perfectly")
        self.variety = QSpinBox(minimum=1, maximum=20)
        self.variety.setToolTip("Pick among the best N matches, weighted towards the best (1: always the best)")
        self.seed = QSpinBox(minimum=0, maximum=9999)
        self.seed.setToolTip("Another seed, another shadow (with variety above 1); the same seed gives "
                             "the same shadow")
        self.no_repeat = QSpinBox(minimum=0, maximum=50, suffix=" blocks")
        self.no_repeat.setToolTip("A song is not picked again within this many blocks (continuing a "
                                  "passage excepted)")
        self.max_run = QSpinBox(minimum=0, maximum=512, suffix=" beats", specialValueText="no limit")
        self.max_run.setToolTip("Longest a passage is continued before the shadow moves on")

        self.balance = QSlider(Qt.Orientation.Horizontal, minimum=-100, maximum=100)
        self.balance.setFixedWidth(140)
        self.balance.setToolTip("Song against shadow: in the middle both at full level (the shadow as loud "
                                "as the song); towards one side the other voice goes down, off at the end")
        self.pan = QSlider(Qt.Orientation.Horizontal, minimum=-100, maximum=100)
        self.pan.setFixedWidth(100)
        self.pan.setToolTip("Where the shadow sounds (the song stays in the middle)")
        self.now = QLabel()
        self.now.setTextFormat(Qt.TextFormat.RichText)
        self.now.setToolTip("What the shadow plays now; click the song to play it from there")
        self.now.linkActivated.connect(self._play_shadow_song)
        self.export = QPushButton("Export")
        self.export.setToolTip("Render the playing song's shadow to a WAV file (with the balance, pan "
                               "and options as they are now)")
        menu = QMenu(self.export)
        menu.addAction("The song with its shadow…", lambda: self._ask_export(alone=False))
        menu.addAction("The shadow alone…", lambda: self._ask_export(alone=True))
        self.export.setMenu(menu)
        self.export.setEnabled(False)
        self.status = QLabel()
        self.status.setStyleSheet("color: gray;")
        self.status.setWordWrap(True)

        balance = QWidget()
        bl = QHBoxLayout(balance)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(QLabel("Balance: song"))
        bl.addWidget(self.balance)
        bl.addWidget(QLabel("shadow"))
        pan = QWidget()
        pl = QHBoxLayout(pan)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(QLabel("Pan: L"))
        pl.addWidget(self.pan)
        pl.addWidget(QLabel("R"))
        crossfade = QWidget()
        cl = QHBoxLayout(crossfade)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(QLabel("Crossfade:"))
        cl.addWidget(self.crossfade)
        cl.addWidget(self.crossfade_unit)
        new_seed = QPushButton("New")
        new_seed.setToolTip("A new seed: another shadow")
        new_seed.clicked.connect(lambda: self.seed.setValue((self.seed.value() + 1) % 10000))
        seed = QWidget()
        sl = QHBoxLayout(seed)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(QLabel("Seed:"))
        sl.addWidget(self.seed)
        sl.addWidget(new_seed)

        self.every_pair = pair("Every:", self.every)
        self.min_pair, self.max_pair = pair("Min:", self.min_block), pair("Max:", self.max_block)
        self.join_pair = pair("Join:", self.join)
        rows = [
            [self.on_button, pair("Preset:", self.preset), pair("Space:", self.space), pair("Songs:", self.pool),
             self.exclude_artist],
            [pair("Blocks:", self.blocks), self.every_pair, self.min_pair, self.max_pair, pair("Fit:", self.fit),
             crossfade],
            [pair("Look back:", self.look_back), self.join_pair, pair("Variety:", self.variety), seed,
             pair("No repeats:", self.no_repeat), pair("Longest run:", self.max_run)],
            [balance, pan, self.export],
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
        layout.addWidget(self.status)
        layout.addStretch(1)

        # --- settings, then signals ---
        self._replan_timer = QTimer(self, singleShot=True, interval=REPLAN_MS)
        self._replan_timer.timeout.connect(self._replan)
        self.prefetch_timer = QTimer(self, interval=PREFETCH_MS)
        self.prefetch_timer.timeout.connect(self.stream.prefetch)
        self._restore()

        self.preset.currentIndexChanged.connect(self._on_preset)
        for w in (self.blocks, self.fit, self.space, self.pool):
            w.currentIndexChanged.connect(self._on_option)
        for w in (self.every, self.min_block, self.max_block, self.look_back, self.join, self.variety,
                  self.seed, self.no_repeat, self.max_run, self.crossfade):
            w.valueChanged.connect(self._on_option)
        self.exclude_artist.toggled.connect(self._on_option)
        self.crossfade_unit.currentIndexChanged.connect(self._on_crossfade_unit)
        self.balance.valueChanged.connect(self._on_sound)
        self.pan.valueChanged.connect(self._on_sound)

        state.embeddingChanged.connect(self._on_spaces)
        state.selectionChanged.connect(lambda _s: self._on_spaces())
        state.shownChanged.connect(lambda _ids: self.pool.currentData() == "checked" and self._on_option())
        state.currentTrackChanged.connect(lambda _t: self._follow())
        state.positionChanged.connect(self._on_position)
        player.playingChanged.connect(lambda _p: self._follow())
        player.volumeChanged.connect(self.engine.set_volume)
        self.engine.set_volume(player.volume)
        self._update_enabled()
        self._on_sound()
        self._on_spaces()
        self._show_status("Off. Turn the shadow on here or in the transport bar, then play a song.")

    # --- options ---------------------------------------------------------------------------

    def options(self) -> ShadowOptions:
        beats = self.crossfade_unit.currentText() == "beats"
        return ShadowOptions(
            blocks=self.blocks.currentData(), every=self.every.value(), min_block=self.min_block.value(),
            max_block=self.max_block.value(), look_back=self.look_back.value(), join=self.join.value(),
            variety=self.variety.value(), seed=self.seed.value(), no_repeat=self.no_repeat.value(),
            max_run=self.max_run.value(), fit=self.fit.currentData(), exclude_artist=self.exclude_artist.isChecked(),
            crossfade=0.02 if beats else self.crossfade.value() / 1000.0,
            crossfade_beats=self.crossfade.value() if beats else 0.0)

    def set_options(self, o: ShadowOptions) -> None:
        self._loading = True
        try:
            self.blocks.setCurrentIndex(max(0, self.blocks.findData(o.blocks)))
            self.every.setValue(o.every)
            self.min_block.setValue(o.min_block)
            self.max_block.setValue(o.max_block)
            self.look_back.setValue(o.look_back)
            self.join.setValue(o.join)
            self.variety.setValue(o.variety)
            self.seed.setValue(o.seed)
            self.no_repeat.setValue(o.no_repeat)
            self.max_run.setValue(o.max_run)
            self.fit.setCurrentIndex(max(0, self.fit.findData(o.fit)))
            self.exclude_artist.setChecked(o.exclude_artist)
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
        self.crossfade.setValue(1.0 if beats else 20.0)
        self._loading = False
        self._on_option()

    def _on_preset(self) -> None:
        name = self.preset.currentData()
        if self._loading or name not in PRESETS:
            return
        self.set_options(dataclasses.replace(PRESETS[name], seed=self.seed.value(),
                                             exclude_artist=self.exclude_artist.isChecked()))
        self._on_option()

    def _matching_preset(self) -> str:
        o = dataclasses.replace(self.options(), seed=0, exclude_artist=False)
        return next((n for n, p in PRESETS.items() if p == o), CUSTOM)

    def _on_option(self, *_) -> None:
        if self._loading:
            return
        self._update_enabled()
        self._loading = True
        self.preset.setCurrentIndex(self.preset.findData(self._matching_preset()))
        self._loading = False
        self._save()
        if self.action.isChecked():
            self._replan_timer.start()

    def _update_enabled(self) -> None:
        kind = self.blocks.currentData()
        self.every_pair.setVisible(kind == "every")
        self.min_pair.setVisible(kind != "every")
        self.max_pair.setVisible(kind != "every")
        self.join_pair.setEnabled(self.look_back.value() > 0)
        self.seed.parentWidget().setEnabled(self.variety.value() > 1)

    # --- spaces and pools ----------------------------------------------------------------------

    def _on_spaces(self, *_) -> None:
        """The toolbar's space or the selection changed: refill the space and song choices."""
        self._loading = True
        current = self.space.currentData() or QSettings().value("shadow/space", "")
        names = self.state.space_names()
        self.space.clear()
        toolbar = self.state.embedding_name
        self.space.addItem(f"Toolbar's ({toolbar})" if toolbar else "Toolbar's", "")
        for n in names:
            self.space.addItem(n, n)
        i = self.space.findData(current) if current else 0
        self.space.setCurrentIndex(max(0, i))
        self._fill_pool()
        self._loading = False
        if self.action.isChecked():
            self._replan_timer.start()

    def _fill_pool(self) -> None:
        emb = self._embedding()
        current = self.pool.currentData() or QSettings().value("shadow/pool", "all")
        self.pool.clear()
        self.pool.addItem("All songs in the space", "all")
        self.pool.addItem("Checked songs", "checked")
        self._groups = {}
        if emb is None:
            return
        tracks = self.state.project.tracks()
        artists, albums = {}, {}
        for t in emb.track_ids:
            tr = tracks.get(int(t))
            if tr is None:
                continue
            if tr.artist:
                artists.setdefault(tr.artist, []).append(int(t))
            if tr.album:
                albums.setdefault((tr.artist or "", tr.album), []).append(int(t))
        self._groups = {"artist:" + a: ids for a, ids in artists.items()}
        self._groups.update({f"album:{ar}\x1f{al}": ids for (ar, al), ids in albums.items()})
        if artists:
            self.pool.insertSeparator(self.pool.count())
            for a in sorted(artists, key=str.lower):
                self.pool.addItem(f"Artist: {a} ({len(artists[a])})", "artist:" + a)
        if albums:
            self.pool.insertSeparator(self.pool.count())
            for ar, al in sorted(albums, key=lambda k: (k[0].lower(), k[1].lower())):
                self.pool.addItem(f"Album: {al}" + (f" – {ar}" if ar else "") + f" ({len(albums[ar, al])})",
                                  f"album:{ar}\x1f{al}")
        i = self.pool.findData(current)
        self.pool.setCurrentIndex(max(0, i))

    def _embedding(self):
        name = self.space.currentData()
        if not name:
            return self.state.embedding
        try:
            return self.state.get_embedding(name)
        except Exception:  # noqa: BLE001 - deleted or not fitted for this selection
            return self.state.embedding

    def _pool_ids(self) -> list[int] | None:
        key = self.pool.currentData()
        if key == "checked":
            return list(self.state.shown)
        if key in self._groups:
            return self._groups[key]
        return None

    # --- planning ------------------------------------------------------------------------------

    def _on_toggled(self, on: bool) -> None:
        if on:
            self._want = None
            self._replan()
        else:
            self._replan_timer.stop()
            self.planner.cancel()
            self._want = None
            self.stream.set_plan(None)
            self._show_status("Off.")
        self._on_sound()
        self._follow()

    def _target(self) -> int:
        return self.player.loaded_track

    def _replan(self) -> None:
        """Plan the loaded song's shadow, unless the plan made (or being made) already fits."""
        if not self.action.isChecked() or self._closed:
            return
        tid = self._target()
        emb = self._embedding()
        if tid < 0:
            self._show_status("On: play a song to hear its shadow.")
            return
        if emb is None or tid not in emb:
            self.planner.cancel()
            self.stream.set_plan(None)
            self._want = (tid, None)          # (set before _follow, which would replan otherwise)
            self._show_status("The playing song is not in this space.")
            self._follow()
            return
        pool = self._pool_ids()
        want = (tid, emb.name, id(emb), None if pool is None else tuple(pool), self.options())
        if want == self._want:
            return
        other_song = self._want is not None and self._want[0] != tid
        self._want = want
        if other_song:
            self.stream.set_plan(None)        # another song: its old shadow must not sound
            self._follow()
        self.planner.submit(emb, self.state.project.tracks(), pool, tid, self.options())
        self._show_status(f"Planning the shadow of {self.state.label(tid)} in {emb.name}…")

    def _on_planned(self, gen: int, plan, error: str) -> None:
        if gen != self.planner.gen or self._closed or not self.action.isChecked():
            return
        if plan is None:
            self._show_status(f"Could not plan the shadow: {error}")
            return
        if plan.track_id != self._target():
            return
        tracks = self.state.project.tracks()
        paths = {t: tracks[t].path for t in plan.songs() if t in tracks}
        self.stream.set_plan(plan, paths)
        if self._sounding:
            self.stream.seek(self.state.position + LATENCY)
            self.stream.prefetch()
        if plan.pieces:
            space = self._want[1] if self._want else ""
            self._show_status(f"{len(plan.pieces)} pieces from {len(plan.songs())} songs ({space}).")
        else:
            self._show_status("No passages to shadow this song with (no other songs in the pool?).")
        self._follow()

    # --- following the main player -----------------------------------------------------------

    def _follow(self) -> None:
        """Sound while the player plays the planned song; otherwise pause. Replan for a new song."""
        if self._closed:
            return
        if self.action.isChecked() and (self._want is None or self._want[0] != self._target()):
            self._replan()
        plan = self.stream.plan
        should = (self.action.isChecked() and self.player.playing and plan is not None
                  and plan.track_id == self._target())
        if should and not self._sounding:
            self.stream.seek(self.state.position + LATENCY)
            self.stream.prefetch()
            self.engine.play()
            self.prefetch_timer.start()
            self._sounding = True
        elif not should and self._sounding:
            self.engine.pause()
            self.prefetch_timer.stop()
            self._sounding = False
            self.state.set_shadow(None)
            self._now_piece = None
            self.now.setText("")
        plan = self.stream.plan
        self.export.setEnabled(plan is not None and bool(plan.pieces) and not self._exporting)

    def _on_position(self, seconds: float) -> None:
        if not self._sounding or not self.player.playing:     # (the board publishes positions too)
            return
        heard = self.stream.position - LATENCY
        if abs(heard - seconds) > RESYNC:
            self.stream.seek(seconds + LATENCY)
            self.stream.prefetch()
        piece = self.stream.piece_at(seconds)
        self.state.set_shadow(None if piece is None else (piece.track_id, piece.start + seconds - piece.at))
        self._show_now(piece)

    def _show_now(self, piece) -> None:
        """The now-playing line: the shadow's song and where its passage starts."""
        if piece is self._now_piece:
            return
        self._now_piece = piece
        if piece is None:
            self.now.setText("Now: —" if self._sounding else "")
            return
        name = html.escape(self.state.label(piece.track_id))
        color = self.state.color(piece.track_id).name()
        how = " · fills the rest of the block" if piece.fill else " · continues" if piece.continued else ""
        self.now.setText(f'Now: <a href="play" style="color:{color}; text-decoration:none"><b>{name}</b></a> '
                         f'from {_clock(piece.start)}<span style="color:gray"> · distance {piece.distance:.2f}'
                         f'{how}</span>')

    def _play_shadow_song(self, _link: str) -> None:
        """Play the shadow's song in the player, from the moment the shadow is at."""
        shadow = self.state.shadow
        if shadow is not None:
            self.state.request_seek(shadow[0], shadow[1])

    # --- sound -------------------------------------------------------------------------------

    def _on_sound(self, *_) -> None:
        song, shadow = balance_gains(self.balance.value() / 100.0)
        self.stream.level = shadow
        self.stream.pan = self.pan.value() / 100.0
        self.player.set_duck(song if self.action.isChecked() else 1.0)
        if not self._loading:
            self._save()

    # --- export ------------------------------------------------------------------------------

    def _ask_export(self, alone: bool) -> None:
        plan = self.stream.plan
        if plan is None or self._exporting:
            return
        song = self.state.label(plan.track_id).replace("/", "-")
        preset = self.preset.currentData()
        space = self._want[1] if self._want else ""
        name = f"{song} – {'shadow' if alone else 'with shadow'} ({preset}, {space}).wav"
        folder = QSettings().value("shadow/export_dir", str(Path.home()))
        path, _ = QFileDialog.getSaveFileName(self, "Export the shadow", str(Path(folder) / name),
                                              "WAV audio (*.wav)")
        if path:
            QSettings().setValue("shadow/export_dir", str(Path(path).parent))
            self.export_to(path, alone)

    def export_to(self, path: str, alone: bool = False) -> None:
        """Render the current plan to `path` in the background (the song with its shadow, or alone)."""
        plan = self.stream.plan
        if plan is None or self._exporting:
            return
        if not path.lower().endswith(".wav"):
            path += ".wav"
        tracks = self.state.project.tracks()
        paths = {t: tracks[t].path for t in plan.songs() | {plan.track_id} if t in tracks}
        song, shadow = balance_gains(self.balance.value() / 100.0)
        pan = self.pan.value() / 100.0

        def job() -> None:
            try:
                audio = (render_alone(plan, paths, pan, shadow) if alone
                         else render(plan, paths, pan=pan, gains=(song, shadow)))
                write_wav(path, audio)
            except Exception as exc:  # noqa: BLE001 - shown in the panel
                self._exported.emit(path, f"{type(exc).__name__}: {exc}")
                return
            self._exported.emit(path, "")

        self._exporting = True
        self.export.setEnabled(False)
        self._show_status(f"Exporting to {Path(path).name}…")
        self._export_pool.submit(job)

    def _on_exported(self, path: str, error: str) -> None:
        self._exporting = False
        plan = self.stream.plan
        self.export.setEnabled(plan is not None and bool(plan.pieces))
        self._show_status(f"Could not export: {error}" if error else f"Saved {path}")

    # --- settings ------------------------------------------------------------------------------

    def _restore(self) -> None:
        s = QSettings()
        s.beginGroup("shadow")
        base = ShadowOptions()
        values = {}
        for f in dataclasses.fields(ShadowOptions):
            v = s.value(f.name)
            if v is None:
                continue
            try:
                values[f.name] = (v in (True, "true")) if isinstance(f.default, bool) else type(f.default)(v)
            except (TypeError, ValueError):
                pass
        preset = s.value("preset", "Patchwork")
        options = dataclasses.replace(PRESETS.get(preset, base), **values) if values else PRESETS.get(preset, base)
        self._loading = True
        self.set_options(options)
        self.balance.setValue(int(s.value("balance", 0)))
        self.pan.setValue(int(s.value("pan", 100)))
        self._loading = True
        self.preset.setCurrentIndex(self.preset.findData(self._matching_preset()))
        self._loading = False
        s.endGroup()

    def _save(self) -> None:
        s = QSettings()
        s.beginGroup("shadow")
        for f in dataclasses.fields(ShadowOptions):
            s.setValue(f.name, getattr(self.options(), f.name))
        s.setValue("preset", self.preset.currentData())
        s.setValue("space", self.space.currentData() or "")
        s.setValue("pool", self.pool.currentData() or "all")
        s.setValue("balance", self.balance.value())
        s.setValue("pan", self.pan.value())
        s.endGroup()

    def _show_status(self, text: str) -> None:
        self.status.setText(text)

    def shutdown(self) -> None:
        """At quit: stop the sound, the planner and the decoders."""
        self._closed = True
        self._replan_timer.stop()
        self.prefetch_timer.stop()
        self.planner.shutdown()
        self.engine.shutdown()
        self.stream.close()
        self._export_pool.shutdown(wait=True)       # a file half written would be worse than a wait
        self.player.set_duck(1.0)
        self.blockSignals(True)

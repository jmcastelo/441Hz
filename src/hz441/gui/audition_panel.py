"""Audition: songs on decks at chosen moments, to compare them by ear.

Decks are filled from anywhere (Songs: right-click; 3D view: Shift+click; Across songs and States:
"Send to decks"; or "Add playing moment" here). Modes, loudness matching and the mixer itself are
in `audition.py`; this module runs the mixer in its own audio thread (`QAudioSink` pulling blocks,
so busy redraws in the window cannot starve the sound) and shows the decks.

While the board plays, the sounding deck is published as the program's current song and position,
so the 3D views, Timelines and Meters follow it; every deck's moment is published too
(`AppState.decksChanged`) and marked in the 3D views. The board and the main player never play
together: starting one pauses the other, and Space pauses whichever plays.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QIODevice, QObject, QThread, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPalette, QShortcut
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices, QtAudio
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QSlider, QSpinBox, QStyle, QToolButton, QVBoxLayout, QWidget)

from ..audition import MAX_DECKS, SR, Deck, DeckSpec, Mixer, beat_loop, decode_excerpt
from .flow_layout import wrap_row
from .persist import remember
from .player import SILENT
from .state import AppState

FRAME_BYTES = 8                    # stereo float32
BUFFER_FRAMES = int(0.08 * SR)     # what the device holds: also the delay of a switch
MODE_LABELS = {"switch": "Switch", "sequence": "Sequence", "mix": "Mix"}
MODE_TIPS = {
    "switch": "One deck sounds at a time. Keys 1–6 (while playing) or the numbered buttons switch "
              "instantly, at the same distance from each cue (aligned decks: at the matching moment).",
    "sequence": "Each deck in turn for the given number of seconds, from its cue, round and round.",
    "mix": "All decks together, each with its own volume, pan, mute and solo (e.g. two versions, "
           "one per ear).",
}


def _fmt(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60)
    return f"{int(m)}:{s:04.1f}"


# --- the audio thread -------------------------------------------------------------------------


class _Device(QIODevice):
    """What the audio sink reads: blocks rendered by the mixer on demand."""

    def __init__(self, mixer: Mixer):
        super().__init__()
        self.mixer = mixer

    def readData(self, maxlen: int) -> bytes:  # noqa: N802 - Qt API
        n = maxlen // FRAME_BYTES
        return self.mixer.render(n).tobytes() if n > 0 else b""

    def writeData(self, _data) -> int:  # noqa: N802
        return -1

    def bytesAvailable(self) -> int:  # noqa: N802
        return (1 << 20) + super().bytesAvailable()

    def isSequential(self) -> bool:  # noqa: N802
        return True


class _Worker(QObject):
    """Lives in the audio thread: owns the sink and the device."""

    def __init__(self, mixer: Mixer):
        super().__init__()
        self.mixer = mixer
        self.sink: QAudioSink | None = None
        self.device: _Device | None = None
        self.volume = 0.8

    @Slot()
    def play(self) -> None:
        if self.sink is None:
            fmt = QAudioFormat()
            fmt.setSampleRate(SR)
            fmt.setChannelCount(2)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Float)
            self.sink = QAudioSink(QMediaDevices.defaultAudioOutput(), fmt)
            self.sink.setBufferSize(BUFFER_FRAMES * FRAME_BYTES)
            self.set_volume(self.volume)
            self.device = _Device(self.mixer)
            self.device.open(QIODevice.OpenModeFlag.ReadOnly)
            self.sink.start(self.device)
        elif self.sink.state() == QtAudio.State.SuspendedState:
            self.sink.resume()

    @Slot()
    def pause(self) -> None:
        if self.sink is not None:
            self.sink.suspend()

    @Slot(float)
    def set_volume(self, volume: float) -> None:
        self.volume = volume
        if self.sink is not None:
            self.sink.setVolume(0.0 if SILENT else volume)

    @Slot()
    def stop(self) -> None:
        """Stop and delete the sink here, in its own thread."""
        if self.sink is not None:
            self.sink.stop()
            self.device.close()
            self.sink = self.device = None


class AudioEngine(QObject):
    _play = Signal()
    _pause = Signal()
    _volume = Signal(float)
    _stop = Signal()

    def __init__(self, mixer: Mixer, parent=None, name: str = "audition-audio"):
        """`mixer`: anything with `render(n) -> (n, 2) float32` (also the shadow's stream)."""
        super().__init__(parent)
        self.thread = QThread()
        self.thread.setObjectName(name)
        self.worker = _Worker(mixer)
        self.worker.moveToThread(self.thread)
        self._play.connect(self.worker.play)
        self._pause.connect(self.worker.pause)
        self._volume.connect(self.worker.set_volume)
        self._stop.connect(self.worker.stop, Qt.ConnectionType.BlockingQueuedConnection)
        self.thread.start()

    def play(self) -> None:
        self._play.emit()

    def pause(self) -> None:
        self._pause.emit()

    def set_volume(self, volume: float) -> None:
        self._volume.emit(float(volume))

    def shutdown(self) -> None:
        if self.thread.isRunning():
            self._stop.emit()          # blocks until the sink is stopped and deleted
            self.thread.quit()
            self.thread.wait(3000)


# --- deck rows --------------------------------------------------------------------------------


class _Level(QWidget):
    """A small level meter for one deck (what it contributes right now)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.value = 0.0
        self.setFixedSize(56, 8)
        self.setToolTip("Level of this deck now")

    def set(self, rms: float) -> None:
        db = 20 * np.log10(max(rms, 1e-6))
        v = float(np.clip((db + 60) / 60, 0, 1))
        self.value = v if v > self.value else self.value * 0.8 + v * 0.2
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        bg = QColor(self.palette().color(QPalette.ColorRole.WindowText))
        bg.setAlphaF(0.12)
        p.fillRect(self.rect(), bg)
        p.fillRect(0, 0, int(self.width() * self.value), self.height(), QColor("#5fd068"))
        p.end()


class DeckRow(QFrame):
    clicked = Signal()

    def __init__(self, deck: Deck, title: str, color: QColor, duration: float, parent=None):
        super().__init__(parent)
        self.deck = deck
        self.color = color
        self.setObjectName("deck")
        self.key = QToolButton()
        self.key.setCheckable(True)
        self.key.setFixedWidth(28)
        self.key.setStyleSheet(f"QToolButton {{ border: 2px solid {color.name()}; border-radius: 3px; "
                               f"font-weight: bold; }} QToolButton:checked {{ background: {color.name()}; "
                               "color: black; }")
        self.title = QLabel(title)
        self.title.setToolTip(title)
        self.title.setMinimumWidth(60)
        self.level = _Level()
        self.where = QLabel()
        self.where.setToolTip("Where this deck is in its song")
        self.gain = QLabel()
        self.remove = QToolButton()
        self.remove.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarCloseButton))
        self.remove.setAutoRaise(True)
        self.remove.setToolTip("Take this deck off the board")

        self.cue = QDoubleSpinBox(minimum=0.0, maximum=max(duration, 1.0), decimals=1, singleStep=0.5,
                                  suffix=" s", keyboardTracking=False)
        self.cue.setValue(deck.cue)
        self.cue.setToolTip("Cue point: where this deck starts (seconds into the song)")
        self.here = QToolButton(text="Cue here")
        self.here.setToolTip("Move the cue to where this deck is now; every deck goes back to its cue, "
                             "so the board restarts from this moment")
        self.loop = QSpinBox(minimum=0, maximum=64, specialValueText="no loop", keyboardTracking=False)
        self.loop.setToolTip("Loop length from the cue (0: no loop, play on)")
        self.unit = QComboBox()
        self.unit.addItem("beats", "beats")
        self.unit.addItem("s", "s")
        self.unit.setToolTip("Loop in beats (the cue snaps to the beat it falls in) or in seconds")
        self.volume = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=150, value=100)
        self.volume.setFixedWidth(70)
        self.volume.setToolTip("Volume (Mix)")
        self.pan = QSlider(Qt.Orientation.Horizontal, minimum=-100, maximum=100, value=0)
        self.pan.setFixedWidth(60)
        self.pan.setToolTip("Pan (Mix): left … right; double-click to centre")
        self.mute = QToolButton(text="M", checkable=True)
        self.mute.setToolTip("Mute (Mix)")
        self.solo = QToolButton(text="S", checkable=True)
        self.solo.setToolTip("Solo (Mix)")
        self.mix_widgets = [QLabel("Vol"), self.volume, QLabel("Pan"), self.pan, self.mute, self.solo]

        line1 = QHBoxLayout()
        line1.setContentsMargins(0, 0, 0, 0)
        line1.addWidget(self.key)
        line1.addWidget(self.title, 1)
        line1.addWidget(self.where)
        line1.addWidget(self.level)
        line1.addWidget(self.gain)
        line1.addWidget(self.remove)
        line2 = QHBoxLayout()
        line2.setContentsMargins(32, 0, 0, 0)
        line2.addWidget(QLabel("Cue"))
        line2.addWidget(self.cue)
        line2.addWidget(self.here)
        line2.addSpacing(8)
        line2.addWidget(QLabel("Loop"))
        line2.addWidget(self.loop)
        line2.addWidget(self.unit)
        line2.addStretch(1)
        for w in self.mix_widgets:
            line2.addWidget(w)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 3, 4, 3)
        layout.setSpacing(2)
        layout.addLayout(line1)
        layout.addLayout(line2)

    def set_number(self, n: int) -> None:
        self.key.setText(str(n))
        self.key.setToolTip(f"Listen to this deck (key {n} while playing)")

    def set_active(self, on: bool) -> None:
        self.key.setChecked(on)
        self.setStyleSheet(f"#deck {{ border: 2px solid {self.color.name()}; border-radius: 4px; "
                           "background: palette(alternate-base); }" if on else
                           "#deck { border: 1px solid palette(mid); border-radius: 4px; }")

    def show_gain(self, gain_db: float | None, matching: bool) -> None:
        d = self.deck
        if d.error:
            self.gain.setText("⚠")
            self.gain.setToolTip(f"Could not decode: {d.error}")
        elif d.audio is None:
            self.gain.setText("…")
            self.gain.setToolTip("Decoding the excerpt…")
        elif d.loudness is None:
            self.gain.setText("silent")
            self.gain.setToolTip("The excerpt is silent")
        else:
            self.gain.setText(f"{gain_db:+.1f} dB" if matching else f"{d.loudness:.0f} dB")
            self.gain.setToolTip(f"The excerpt measures {d.loudness:.1f} dB; loudness matching "
                                 f"{'adds' if gain_db >= 0 else 'takes'} {abs(gain_db):.1f} dB" if matching
                                 else f"The excerpt measures {d.loudness:.1f} dB (loudness matching is off)")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.clicked.emit()
        super().mousePressEvent(event)


# --- the panel --------------------------------------------------------------------------------


class AuditionPanel(QWidget):
    loaded = Signal(int, object, float, str)     # deck id, audio, start time, error ("" if none)
    started = Signal()

    def __init__(self, state: AppState, player, parent=None):
        super().__init__(parent)
        self.state, self.player = state, player
        self.mixer = Mixer()
        self.engine = AudioEngine(self.mixer, self)
        self.rows: dict[int, DeckRow] = {}
        self.playing = False
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="excerpts")
        self._closed = False

        self.mode = QComboBox()
        for key, label in MODE_LABELS.items():
            self.mode.addItem(label, key)
            self.mode.setItemData(self.mode.count() - 1, MODE_TIPS[key], Qt.ItemDataRole.ToolTipRole)
        self.mode.setToolTip("\n".join(f"{MODE_LABELS[k]}: {t}" for k, t in MODE_TIPS.items()))
        self.play_button = QPushButton()
        self.play_button.setToolTip("Play or pause the board (Space while it plays)")
        self.restart = QPushButton("Restart")
        self.restart.setToolTip("Every deck back to its cue")
        self.seq = QDoubleSpinBox(minimum=1.0, maximum=60.0, value=8.0, decimals=0, prefix="each ", suffix=" s")
        self.seq.setToolTip("How long each deck plays in Sequence")
        self.match = QCheckBox("Match loudness")
        self.match.setChecked(True)
        self.match.setToolTip("Play every excerpt at the same loudness: the louder of two otherwise tends "
                              "to sound better")
        self.add_now = QPushButton("Add playing moment")
        self.add_now.setToolTip("Put the song the player is playing on a deck, cued where it is")
        self.clear_button = QPushButton("Clear")
        self.clear_button.setToolTip("Take every deck off the board")
        top = wrap_row(self.mode, self.play_button, self.restart, self.seq, self.match, self.add_now,
                       self.clear_button)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.deck_box = QWidget()
        self.deck_layout = QVBoxLayout(self.deck_box)
        self.deck_layout.setContentsMargins(0, 0, 0, 0)
        self.deck_layout.setSpacing(3)
        self.deck_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(self.deck_box)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(top)
        layout.addWidget(self.status)
        layout.addWidget(scroll, 1)

        self.shortcuts = []
        for i in range(MAX_DECKS):
            sc = QShortcut(QKeySequence(str(i + 1)), self, context=Qt.ShortcutContext.ApplicationShortcut)
            sc.setEnabled(False)
            sc.activated.connect(lambda i=i: self.switch(i))
            self.shortcuts.append(sc)

        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

        self.mode.currentIndexChanged.connect(self._on_mode)
        self.play_button.clicked.connect(self.toggle)
        self.restart.clicked.connect(self._restart)
        self.seq.valueChanged.connect(self._on_seq)
        self.match.toggled.connect(self._on_match)
        for w, key in ((self.mode, "mode"), (self.seq, "each"), (self.match, "match_loudness")):
            remember(w, f"audition/{key}")     # after the handlers: restoring updates the mixer
        self.add_now.clicked.connect(self._add_playing)
        self.clear_button.clicked.connect(self.clear)
        self.loaded.connect(self._on_loaded)
        state.deckRequested.connect(self.add_specs)
        player.others.append(self)
        state.soundStarted.connect(lambda source: source != "board" and self.pause())
        player.playingChanged.connect(self._on_player)
        player.volumeChanged.connect(self.engine.set_volume)
        self.engine.set_volume(player.volume)
        self._on_mode()
        self._update()

    # --- filling the board ------------------------------------------------------------

    def add_specs(self, specs: list[DeckSpec], replace: bool = False) -> None:
        if replace:
            self.clear()
        specs = list(specs)[:MAX_DECKS]
        ids: list[int] = []
        first = None
        for spec in specs:
            while len(self.mixer.decks) >= MAX_DECKS:          # full: the oldest deck makes room
                self._remove(self.mixer.decks[0].id)
            align = None
            if spec.align is not None and 0 <= spec.align[0] < len(ids):
                align = (ids[spec.align[0]], np.asarray(spec.align[1], float), np.asarray(spec.align[2], float))
            deck = Deck(track_id=int(spec.track_id), cue=max(0.0, float(spec.cue)), align=align)
            self.mixer.add(deck)
            ids.append(deck.id)
            self._make_row(deck)
            self._load(deck)
            first = deck.id if first is None else first
        if replace:
            self.mixer.restart()
        if first is not None:
            self.mixer.switch(self.mixer.index(first))
        self._update()
        self._publish()

    def _add_playing(self) -> None:
        tid = self.state.current_track
        if tid >= 0:
            self.add_specs([DeckSpec(tid, self.state.position)])

    def _make_row(self, deck: Deck) -> None:
        track = self.state.project.tracks().get(deck.track_id)
        duration = (track.duration if track is not None and track.duration else 0.0) or 3600.0
        row = DeckRow(deck, self.state.label(deck.track_id), self.state.color(deck.track_id), duration)
        self.rows[deck.id] = row
        self.deck_layout.insertWidget(self.deck_layout.count() - 1, row)
        row.clicked.connect(lambda d=deck.id: self.mixer.switch(self.mixer.index(d)) or self._update())
        row.key.clicked.connect(lambda _c, d=deck.id: self.switch(self.mixer.index(d)))
        row.remove.clicked.connect(lambda _c, d=deck.id: self._remove(d) or self._update())
        row.cue.valueChanged.connect(lambda v, d=deck: self._set_cue(d, v))
        row.here.clicked.connect(lambda _c, d=deck: self._cue_here(d))
        row.loop.valueChanged.connect(lambda _v, d=deck: self._set_loop(d))
        row.unit.currentIndexChanged.connect(lambda _i, d=deck: self._set_loop(d))
        row.volume.valueChanged.connect(lambda v, d=deck: setattr(d, "volume", v / 100.0))
        row.pan.valueChanged.connect(lambda v, d=deck: setattr(d, "pan", v / 100.0))
        row.pan.mouseDoubleClickEvent = lambda _e, s=row.pan: s.setValue(0)
        row.mute.toggled.connect(lambda on, d=deck: setattr(d, "mute", on))
        row.solo.toggled.connect(lambda on, d=deck: setattr(d, "solo", on))
        for w in row.mix_widgets:
            w.setVisible(self.mixer.mode == "mix")
        row.show_gain(None, self.match.isChecked())

    def _load(self, deck: Deck) -> None:
        track = self.state.project.tracks().get(deck.track_id)
        with self.mixer.lock:
            deck.audio, deck.error = None, None
        if track is None:
            deck.error = "the song is no longer in the catalog"
            return
        start, length = deck.region()
        self._pool.submit(self._decode, deck.id, track.path, start, length)

    def _decode(self, deck_id: int, path: str, start: float, length: float) -> None:
        try:
            audio, error = decode_excerpt(path, start, length), ""
        except Exception as exc:  # noqa: BLE001 - shown on the deck
            audio, error = None, f"{type(exc).__name__}: {exc}"
        if not self._closed:
            self.loaded.emit(deck_id, audio, start, error)

    def _on_loaded(self, deck_id: int, audio, start: float, error: str) -> None:
        i = self.mixer.index(deck_id)
        if i < 0:
            return
        deck = self.mixer.decks[i]
        with self.mixer.lock:
            deck.audio, deck.start, deck.error = audio, start, error or None
            deck.measure()
        self._update()

    def _remove(self, deck_id: int) -> None:
        self.mixer.remove(deck_id)
        row = self.rows.pop(deck_id, None)
        if row is not None:
            row.setParent(None)
            row.deleteLater()
        if not self.mixer.decks:
            self.pause()
        self._publish()

    def clear(self) -> None:
        self.pause()
        for deck_id in list(self.rows):
            self._remove(deck_id)
        self.mixer.clear()
        self._update()

    # --- deck settings ----------------------------------------------------------------

    def _set_cue(self, deck: Deck, cue: float) -> None:
        with self.mixer.lock:
            deck.cue = float(cue)
        self._set_loop(deck)          # re-snaps a loop in beats, re-measures
        if not deck.covers(deck.cue) and deck.error is None:
            self._load(deck)

    def _cue_here(self, deck: Deck) -> None:
        """The deck's current moment becomes its cue, and the board restarts there."""
        t = self.mixer.song_time(deck, max(0, self.mixer.t - BUFFER_FRAMES))
        row = self.rows[deck.id]
        row.cue.blockSignals(True)
        row.cue.setValue(t)
        row.cue.blockSignals(False)
        self._set_cue(deck, t)
        self.mixer.restart()

    def _set_loop(self, deck: Deck) -> None:
        row = self.rows.get(deck.id)
        if row is None:
            return
        n, unit = row.loop.value(), row.unit.currentData()
        with self.mixer.lock:
            if n == 0:
                deck.loop, deck.loop_beats = None, 0
            elif unit == "s":
                deck.loop, deck.loop_beats = float(n), 0
            else:
                emb = self.state.embedding
                times = emb.track_times(deck.track_id) if emb is not None and deck.track_id in emb else \
                    np.arange(0.0, deck.cue + 3600.0, 0.5)
                cue, length = beat_loop(times, deck.cue, n)
                deck.cue, deck.loop, deck.loop_beats = cue, length, n
            deck.measure()
        if abs(row.cue.value() - deck.cue) > 0.05:
            row.cue.blockSignals(True)
            row.cue.setValue(deck.cue)
            row.cue.blockSignals(False)
        self._update()

    # --- transport --------------------------------------------------------------------

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def play(self) -> None:
        if not self.mixer.decks or self.playing:
            return
        if self.player.playing:
            self.player.media.pause()
        self.playing = True
        self.state.soundStarted.emit("board")
        self.engine.play()
        self.timer.start()
        for sc in self.shortcuts:
            sc.setEnabled(True)
        self.started.emit()
        self._update()

    def pause(self) -> None:
        if not self.playing:
            return
        self.playing = False
        self.engine.pause()
        self.timer.stop()
        for sc in self.shortcuts:
            sc.setEnabled(False)
        self._update()

    def switch(self, i: int) -> None:
        if 0 <= i < len(self.mixer.decks):
            self.mixer.switch(i)
            if not self.playing:
                self.play()
            self._update()
            self._publish()

    def _restart(self) -> None:
        self.mixer.restart()
        self._publish()

    def _on_player(self, playing: bool) -> None:
        if playing:
            self.pause()

    def _on_mode(self) -> None:
        mode = self.mode.currentData()
        self.mixer.set_mode(mode)
        self.seq.setVisible(mode == "sequence")
        for row in self.rows.values():
            for w in row.mix_widgets:
                w.setVisible(mode == "mix")
        self._update()

    def _on_seq(self, seconds: float) -> None:
        with self.mixer.lock:
            self.mixer.seq_seconds = float(seconds)

    def _on_match(self, on: bool) -> None:
        with self.mixer.lock:
            self.mixer.match = on
        self._update()

    # --- display ----------------------------------------------------------------------

    def _tick(self) -> None:
        self._publish()
        for deck in self.mixer.decks:
            row = self.rows.get(deck.id)
            if row is not None:
                row.level.set(self.mixer.levels.get(deck.id, 0.0))
        if self.mixer.mode == "sequence":
            self._mark_active()

    def _publish(self) -> None:
        """Tell the program where the decks are; the sounding one is its current song."""
        snap = self.mixer.snapshot(BUFFER_FRAMES if self.playing else 0)
        self.state.set_decks(snap)
        for deck, (_tid, t, _on) in zip(self.mixer.decks, snap):
            row = self.rows.get(deck.id)
            if row is not None:
                row.where.setText(f"at {_fmt(t)}")
        if self.playing and snap and 0 <= self.mixer.active < len(snap):
            tid, t, _ = snap[self.mixer.active]
            if self.state.current_track != tid:
                self.state.set_current_track(tid)
            self.state.set_position(t)
        self._status(snap)

    def _status(self, snap) -> None:
        if not self.mixer.decks:
            self.status.setText("No decks. Send songs here: right-click in Songs, Shift+click in a 3D view "
                                "(a moment, or a state on the State map), the <i>Send to decks</i> buttons "
                                "in Across songs and States, or <i>Add playing moment</i>.")
            return
        i = self.mixer.active
        if not 0 <= i < len(snap):
            return
        tid, t, _ = snap[i]
        deck = self.mixer.decks[i]
        off = self.mixer.offset(deck, max(0, self.mixer.t - (BUFFER_FRAMES if self.playing else 0)))
        what = {"switch": "sounding", "sequence": "sounding", "mix": "selected"}[self.mixer.mode]
        loading = sum(d.audio is None and d.error is None for d in self.mixer.decks)
        extra = f" · decoding {loading} excerpt{'s' * (loading > 1)}…" if loading else ""
        self.status.setText(f"Deck {i + 1} {what}: <b>{self.state.label(tid)}</b> at {_fmt(t)} "
                            f"({off:+.1f} s from its cue){extra}")

    def _mark_active(self) -> None:
        for i, deck in enumerate(self.mixer.decks):
            row = self.rows.get(deck.id)
            if row is not None and row.key.isChecked() != (i == self.mixer.active):
                row.set_active(i == self.mixer.active)

    def _update(self) -> None:
        icon = QStyle.StandardPixmap.SP_MediaPause if self.playing else QStyle.StandardPixmap.SP_MediaPlay
        self.play_button.setIcon(self.style().standardIcon(icon))
        self.play_button.setText("Pause" if self.playing else "Play")
        has = bool(self.mixer.decks)
        for w in (self.play_button, self.restart, self.clear_button):
            w.setEnabled(has)
        for i, deck in enumerate(self.mixer.decks):
            row = self.rows.get(deck.id)
            if row is None:
                continue
            row.set_number(i + 1)
            row.set_active(i == self.mixer.active)
            gain = 20 * np.log10(self.mixer.gain_of(deck)) if deck.loudness is not None else None
            row.show_gain(gain, self.match.isChecked())
        self._status(self.mixer.snapshot(0))

    def shutdown(self) -> None:
        """At quit: stop the sound and the decoders."""
        self._closed = True
        self.timer.stop()
        self.engine.shutdown()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.blockSignals(True)

"""The two ways in which the player can sound: a file as it is (`FileSound`), and a stream of our own (`StreamSound`).

`player.Player` knows about songs, excerpts, the one that waits and the parts. What it plays them with is one of these two, which
answer to the same calls, so that one can take the other's place under the playhead:

- `load(what, seconds, play)`: something else, from there on, playing or waiting, or with `soon` as soon as it can sound without a
  pause; and `release()`: nothing any more;
- `play()`, `pause()`, `seek(seconds)`, `set_volume(0–1)`, `shutdown()` at the end;
- `playing`; `active`, playing or about to, once it has loaded; `settled`, whether nothing is still to be waited for;
- `position`, in seconds: where it is, or while it loads where it will begin; `resume`, where it would go on;
- the signals `playingChanged(bool)`, `durationChanged(seconds)` and `ended()`, at the end of the sound.
"""

from __future__ import annotations

import threading
import time
from typing import Protocol

import numpy as np
from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

from .audio_engine import LATENCY, SILENT, AudioEngine

WATCH_MS = 33       # how often a stream is asked whether it has ended
SOON = 0.15         # s: the most that is waited for a stream's first sound, while another still plays

Status = QMediaPlayer.MediaStatus


class FileSound(QObject):
    """A file as it is, by Qt's player."""

    playingChanged = Signal(bool)
    durationChanged = Signal(float)     # seconds
    ended = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.media = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setMuted(SILENT)
        self.media.setAudioOutput(self.audio)
        self._pending_seek: float | None = None
        self._loading_seen = False          # the new file has really started loading (see _on_status)
        self._starting = False              # loading, to play as soon as it can
        self.media.playbackStateChanged.connect(self._on_state)
        self.media.mediaStatusChanged.connect(self._on_status)
        self.media.durationChanged.connect(lambda ms: self.durationChanged.emit(ms / 1000.0))

    @property
    def playing(self) -> bool:
        return self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    @property
    def active(self) -> bool:
        return self.playing or self._starting

    @property
    def settled(self) -> bool:
        return self._pending_seek is None

    @property
    def position(self) -> float:
        return self.media.position() / 1000.0 if self._pending_seek is None else self._pending_seek

    @property
    def resume(self) -> float:
        over = self._pending_seek is None and self.media.mediaStatus() == Status.EndOfMedia
        return 0.0 if over else self.position       # (at the end, `play` starts it again)

    def load(self, file: str, seconds: float, play: bool, soon: bool = False) -> None:
        """(`soon` or not: Qt loads it by itself, in some 10 ms.)"""
        url = QUrl.fromLocalFile(file)
        if url == self.media.source() and self.settled and self.media.mediaStatus() != Status.InvalidMedia:
            self.seek(seconds)              # Qt would do nothing, and never say that it has loaded
            self.play() if play else self.pause()
            return
        self._pending_seek, self._loading_seen, self._starting = seconds, False, play
        if url != self.media.source():      # (the same one again would not be connected anew)
            self._let_go()
        self.media.setSource(url)
        if self.media.mediaStatus() == Status.LoadingMedia:
            self._loading_seen = True       # not announced when another file was still loading
        if play:
            self.media.play()

    def release(self) -> None:
        self._pending_seek, self._starting = None, False
        self._let_go()
        self.media.stop()
        self.media.setSource(QUrl())

    def _let_go(self) -> None:
        """Before the sound that plays is thrown away (another file, or the end): take it off the volume.

        Qt deletes it in a thread of its own, and there, holding one of Qt's locks, tells `self.audio` that it is no longer
        connected. As that object was made in Python, this needs Python's lock, which the window may hold while it waits for
        that same lock of Qt's: both then wait for ever. Disconnected beforehand, there is nothing to tell. The next sound
        connects itself; one that only seeks stays connected, so this is not for seeking."""
        QObject.disconnect(self.audio, None, None, None)

    def play(self) -> None:
        self._starting = not self.playing and not self.settled
        self.media.play()

    def pause(self) -> None:
        """While it is still loading, it will wait once it has."""
        self._starting = False
        self.media.pause()

    def seek(self, seconds: float) -> None:
        """While it is still loading, the seek waits for it (see _on_status)."""
        if self._pending_seek is not None:
            self._pending_seek = seconds
        else:
            self.media.setPosition(int(seconds * 1000))

    def set_volume(self, volume: float) -> None:
        self.audio.setVolume(volume)

    def shutdown(self) -> None:
        self._let_go()
        self.media.stop()

    def _on_state(self, _state) -> None:
        if self.playing:
            self._starting = False
        self.playingChanged.emit(self.playing)

    def _on_status(self, status) -> None:
        if status == Status.EndOfMedia:
            self.ended.emit()
            return
        # Qt's FFmpeg backend reports a stale LoadedMedia right after setSource, before the new file
        # loads: seeking then would act on the old file and be lost (the new song would start at 0).
        # So the pending seek waits until the new source has gone through LoadingMedia.
        if status == Status.LoadingMedia:
            self._loading_seen = True
        elif status == Status.InvalidMedia and self._starting:
            self._starting = False
            self.playingChanged.emit(False)         # it was expected to
        loaded = status in (Status.LoadedMedia, Status.BufferedMedia)
        if loaded and self._pending_seek is not None and self._loading_seen:
            self.media.setPosition(int(self._pending_seek * 1000))
            self._pending_seek = None


class Source(Protocol):
    """What a `StreamSound` plays: sound made as it is asked for. None of its calls comes while another is at work."""

    length: float                                   # seconds

    @property
    def position(self) -> float: ...                # seconds: where the next block begins, also past the end

    def seek(self, seconds: float) -> None: ...

    def ready(self, wait: float = 0.0) -> bool: ...     # whether the next sound is at hand; it may wait so many seconds for it

    def render(self, n: int) -> np.ndarray:
        """The next `n` frames, (n, 2) float32: silence past the end, and, without moving on, while it is not ready."""

    def close(self) -> None: ...                    # nothing will be asked of it again


class Recipe(Protocol):
    """What a `StreamSound` is given to load. Two that are equal would sound the same."""

    def open(self) -> Source: ...


class StreamSound(QObject):
    """Sound made as it plays, in the audio thread."""

    playingChanged = Signal(bool)
    durationChanged = Signal(float)     # seconds
    ended = Signal()

    def __init__(self, parent=None, name: str = "player-audio"):
        super().__init__(parent)
        self.playing = False
        self.source: Source | None = None
        self._from = 0.0                    # where it began to play: what is heard before is still the old moment
        self._over = False                  # it has come to its end
        self._one = threading.Lock()        # the source is asked by the audio thread, and moved and changed by the window
        self.engine = AudioEngine(self, self, name=name)
        self.timer = QTimer(self)
        self.timer.setInterval(WATCH_MS)
        self.timer.timeout.connect(self._watch)

    def render(self, n: int) -> np.ndarray:
        """(In the audio thread.)"""
        with self._one:
            return np.zeros((n, 2), np.float32) if self.source is None else self.source.render(n)

    @property
    def active(self) -> bool:
        return self.playing

    @property
    def settled(self) -> bool:
        return True

    @property
    def position(self) -> float:
        """What is heard, which is a little behind what has been made."""
        if self.source is None:
            return 0.0
        return self.source.length if self._over else min(self.source.length, max(self._from, self.source.position - LATENCY))

    @property
    def resume(self) -> float:
        return 0.0 if self._over else self.position

    def load(self, recipe: Recipe, seconds: float, play: bool, soon: bool = False) -> None:
        """`soon`: another sound still plays this moment, so its first sound is waited for, and it begins where that one is by then."""
        source, since = recipe.open(), time.perf_counter()
        source.seek(seconds)
        if soon and play and source.ready(SOON):
            seconds = min(source.length, seconds + time.perf_counter() - since)
            source.seek(seconds)
        if not play:
            self.pause()
        self._change(source, seconds)
        self.durationChanged.emit(source.length)
        if play:
            self.play()

    def release(self) -> None:
        self.pause()
        self._change(None, 0.0)

    def _change(self, source: Source | None, seconds: float) -> None:
        with self._one:
            old, self.source, self._from, self._over = self.source, source, seconds, False
        if old is not None:
            old.close()
        if not self.playing:
            self.engine.drop()

    def play(self) -> None:
        if self.source is None or self.playing:
            return
        if self._over:
            self.seek(0.0)
        self.playing = True
        self.engine.play()
        self.timer.start()
        self.playingChanged.emit(True)

    def pause(self) -> None:
        if self.playing:
            self.playing = False
            self.engine.pause()
            self.timer.stop()
            self.playingChanged.emit(False)

    def seek(self, seconds: float) -> None:
        if self.source is None:
            return
        with self._one:
            self.source.seek(seconds)
            self._from, self._over = seconds, False
        if not self.playing:
            self.engine.drop()

    def set_volume(self, volume: float) -> None:
        self.engine.set_volume(volume)

    def shutdown(self) -> None:
        self.timer.stop()
        self.playing = False
        self.engine.shutdown()
        if self.source is not None:
            self.source.close()
            self.source = None

    def _watch(self) -> None:
        if self.source is not None and self.source.position - LATENCY >= self.source.length:
            self._over = True
            self.pause()
            self.ended.emit()

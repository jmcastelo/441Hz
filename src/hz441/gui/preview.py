"""Playing songs of the collection as they are, whether they are in the library or not: to hear one before it is added; or a few seconds of one, as
an example (`chord_examples`)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from ..library import Track
from .player import Player
from .sounds import FileSound
from .state import AppState

FADE = 0.3              # s: over which a stretch falls silent at its end
WATCH_MS = 33


class Preview(QObject):
    """One of the sounds that never play together (`AppState.soundStarted`). It leaves the song in the player, the focus and the
    playhead alone, for the panels know nothing of a song that has not been analysed."""

    changed = Signal()                  # another song plays, or none
    unplayable = Signal(str)            # why the song that was asked for cannot be played

    def __init__(self, state: AppState, player: Player, parent=None, name: str = "preview"):
        """`name`: what the others are told that plays, one for each of these."""
        super().__init__(parent)
        self.state, self.name = state, name
        self.song = -1                  # the one that plays
        self._sound: FileSound | None = None            # made for the first song
        self._volume = player.volume
        self._end: float | None = None                  # s: where a stretch of a song ends
        self._watch = QTimer(self)
        self._watch.setInterval(WATCH_MS)
        self._watch.timeout.connect(self._look)
        player.volumeChanged.connect(self._on_volume)
        player.others.append(self)                      # (Space in the main window pauses it)
        state.soundStarted.connect(lambda source: source != self.name and self.pause())

    @property
    def playing(self) -> bool:
        return self.song >= 0

    def toggle(self, track: Track) -> None:
        """Play a song from its start, or stop it if it plays."""
        if self.song == track.id:
            self.pause()
            return
        if not Path(track.path).exists():
            self.unplayable.emit(f"{track.label}: its file is not there ({track.path})")
            return
        self.play(track.id, track.path)

    def play(self, song: int, path: str, start: float = 0.0, end: float | None = None) -> None:
        """Play a file from a moment (s) on, to its end or to another."""
        if self._sound is None:
            self._sound = FileSound(self)
            self._sound.ended.connect(self.pause, Qt.ConnectionType.QueuedConnection)       # (not while it still says so)
        self.state.soundStarted.emit(self.name)
        self.song, self._end = song, end
        self._sound.set_volume(self._volume)
        self._sound.load(path, start, play=True)
        self._watch.start() if end is not None else self._watch.stop()
        self.changed.emit()

    def _look(self) -> None:
        """Whether the stretch is over."""
        if self._end is None or self._sound is None or not self._sound.settled:
            return
        left = self._end - self._sound.position
        self._sound.set_volume(self._volume * min(max(left / FADE, 0.0), 1.0))
        if left <= 0:
            self.pause()

    def pause(self) -> None:
        if self.song >= 0:
            self.song = -1
            self._watch.stop()
            self._sound.release()
            self.changed.emit()

    def _on_volume(self, volume: float) -> None:
        self._volume = volume
        if self._sound is not None:
            self._sound.set_volume(volume)

    def shutdown(self) -> None:
        """At quit: no sound, and nothing more is said."""
        self.blockSignals(True)
        self._watch.stop()
        self.song = -1
        if self._sound is not None:
            self._sound.shutdown()
            self._sound.blockSignals(True)


__all__ = ["Preview"]

"""Playing songs of the collection as they are, whether they are in the library or not: to hear one before it is added."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal

from ..library import Track
from .player import Player
from .sounds import FileSound
from .state import AppState


class Preview(QObject):
    """One of the sounds that never play together (`AppState.soundStarted`). It leaves the song in the player, the focus and the
    playhead alone, for the panels know nothing of a song that has not been analysed."""

    changed = Signal()                  # another song plays, or none
    unplayable = Signal(str)            # why the song that was asked for cannot be played

    def __init__(self, state: AppState, player: Player, parent=None):
        super().__init__(parent)
        self.state = state
        self.song = -1                  # the one that plays
        self._sound: FileSound | None = None            # made for the first song
        self._volume = player.volume
        player.volumeChanged.connect(self._on_volume)
        player.others.append(self)                      # (Space in the main window pauses it)
        state.soundStarted.connect(lambda source: source != "preview" and self.pause())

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
        if self._sound is None:
            self._sound = FileSound(self)
            self._sound.ended.connect(self.pause, Qt.ConnectionType.QueuedConnection)       # (not while it still says so)
        self.state.soundStarted.emit("preview")
        self.song = track.id
        self._sound.set_volume(self._volume)
        self._sound.load(track.path, 0.0, play=True)
        self.changed.emit()

    def pause(self) -> None:
        if self.song >= 0:
            self.song = -1
            self._sound.release()
            self.changed.emit()

    def _on_volume(self, volume: float) -> None:
        self._volume = volume
        if self._sound is not None:
            self._sound.set_volume(volume)

    def shutdown(self) -> None:
        """At quit: no sound, and nothing more is said."""
        self.blockSignals(True)
        self.song = -1
        if self._sound is not None:
            self._sound.shutdown()
            self._sound.blockSignals(True)


__all__ = ["Preview"]

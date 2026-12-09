"""Audio playback bound to AppState."""

from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

from .state import AppState


class Player(QObject):
    """Plays the current track and publishes the position at ~30 Hz for smooth animation.

    (QMediaPlayer.positionChanged alone is too coarse for a moving playhead.)
    """

    playingChanged = Signal(bool)
    durationChanged = Signal(float)   # seconds

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.media = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.media.setAudioOutput(self.audio)
        self._pending_seek: float | None = None
        self._loaded_track = -1
        self.other = None   # another sound source (the Audition board): Space pauses it if it plays

        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

        self.media.playbackStateChanged.connect(self._on_state)
        self.media.mediaStatusChanged.connect(self._on_status)
        self.media.durationChanged.connect(lambda ms: self.durationChanged.emit(ms / 1000.0))
        state.seekRequested.connect(self.play_at)

    @property
    def playing(self) -> bool:
        return self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def play_at(self, track_id: int, seconds: float) -> None:
        if track_id != self._loaded_track:
            track = self.state.project.tracks().get(track_id)
            if track is None:
                return
            self._loaded_track = track_id
            self._pending_seek = seconds
            self.state.set_focus(track_id)          # playing a song from anywhere focuses it
            self.state.set_current_track(track_id)
            self.media.setSource(QUrl.fromLocalFile(track.path))
            self.media.play()
        else:
            self.media.setPosition(int(seconds * 1000))
            if not self.playing:
                self.media.play()
            self.state.set_position(seconds)

    def toggle(self) -> None:
        """Pause; or play the focused song (from its start if it is not the one loaded)."""
        if self.other is not None and self.other.playing:
            self.other.pause()
            return
        if self.playing:
            self.media.pause()
            return
        focus = self.state.focus
        if focus >= 0 and focus != self._loaded_track:
            self.play_at(focus, 0.0)
        elif self._loaded_track >= 0:
            self.media.play()

    def seek(self, seconds: float) -> None:
        if self._loaded_track >= 0:
            self.media.setPosition(int(seconds * 1000))
            self.state.set_position(seconds)

    def set_volume(self, value: float) -> None:
        self.audio.setVolume(value)

    def _on_status(self, status) -> None:
        loaded = status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia)
        if loaded and self._pending_seek is not None:
            self.media.setPosition(int(self._pending_seek * 1000))
            self._pending_seek = None

    def _on_state(self, _state) -> None:
        playing = self.playing
        self.timer.start() if playing else self.timer.stop()
        self.playingChanged.emit(playing)
        self._tick()

    def _tick(self) -> None:
        if self._pending_seek is None:
            self.state.set_position(self.media.position() / 1000.0)

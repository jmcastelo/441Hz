"""Audio playback bound to AppState."""

from __future__ import annotations

import os

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

from .state import AppState

SILENT = bool(os.environ.get("HZ441_SILENT"))       # for the tests: everything plays, at its own pace, but nothing is heard


class Player(QObject):
    """Plays the current track and publishes the position at ~30 Hz for smooth animation.

    (QMediaPlayer.positionChanged alone is too coarse for a moving playhead.)

    With no song in it, it **cues** the focused song: loads it paused at its start and makes it the
    current song, so that the playhead, the seek slider and the views have a song before anything
    has played (the slider moves the playhead; Play plays from there). Until it plays, a newly
    focused song is cued in its place.

    It also plays "tours": excerpts (track, start, end) one after another, with a short pause
    between them, stopping after the last. Requesting the same tour again skips to the next excerpt;
    any other seek, or pausing, ends it.

    Of a song separated into parts it can play one (`part`, "" for the whole song) in its place: the
    part's file is loaded under the same playhead. The choice stays from song to song; one that has
    not been separated, or does not have the instrument chosen, plays whole.
    """

    playingChanged = Signal(bool)
    durationChanged = Signal(float)   # seconds
    volumeChanged = Signal(float)     # the user's volume (0–1), which other voices follow too
    partChanged = Signal()            # another part was chosen

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.media = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setMuted(SILENT)
        self.media.setAudioOutput(self.audio)
        self._pending_seek: float | None = None
        self._loading_seen = False          # the new source has really started loading (see _on_status)
        self._loaded_track = -1
        self._loaded_file = ""              # … and the file it plays: the song's own or a part's
        self._starting = False              # loading, to play as soon as it can
        self._cued = False                  # the loaded song was cued (loaded paused), not played yet
        self.part = ""                      # the part to play in place of the songs ("": the whole song)
        self.others: list = []  # other sound sources (Audition board, walks): Space pauses the one playing
        self._tour: list[tuple[int, float, float]] | None = None
        self._tour_key = None
        self._tour_i = -1
        self._gap = False                   # between two excerpts
        self.volume = 1.0                   # set by the transport bar
        self.duck = 1.0                     # lowers the song under another voice (the shadow's balance)

        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

        self.media.playbackStateChanged.connect(self._on_state)
        self.media.mediaStatusChanged.connect(self._on_status)
        self.media.durationChanged.connect(lambda ms: self.durationChanged.emit(ms / 1000.0))
        state.seekRequested.connect(self.play_at)
        state.excerptsRequested.connect(self.play_excerpts)
        state.soundStarted.connect(lambda source: source != "player" and self.playing and self.media.pause())
        state.libraryChanged.connect(self._on_parts)      # (also when parts are made or removed)
        for signal in (state.focusChanged, state.shownChanged, state.embeddingChanged):
            signal.connect(lambda *_: self.cue_focused())

    @property
    def playing(self) -> bool:
        return self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def play_at(self, track_id: int, seconds: float) -> None:
        self._end_tour()
        self._play(int(track_id), float(seconds))     # (numpy ints would leak into comparisons)

    def cue_focused(self) -> None:
        """Load the focused song (`AppState.focused_song`) paused at its start, as the current song, when
        the player has no song or only a cued one, and nothing plays."""
        if self.playing or self._tour is not None or any(o.playing for o in self.others):
            return
        if self._loaded_track >= 0 and not self._cued:
            return
        tid = self.state.focused_song()
        if tid < 0 or tid == self._loaded_track:
            return
        track = self.state.project.tracks().get(tid)
        if track is None:
            return
        self._loaded_track, self._cued = tid, True
        self._load(self._file(track), 0.0, play=False)
        self.state.set_current_track(tid, 0.0)

    def _load(self, file: str, seconds: float, play: bool) -> None:
        """Put `file` in the player at `seconds`, playing or not."""
        self._loaded_file = file
        self._pending_seek, self._loading_seen, self._starting = seconds, False, play
        url = QUrl.fromLocalFile(file)
        if url != self.media.source():      # (the same one again would change nothing, and not be connected anew)
            self._let_go()
        self.media.setSource(url)
        if self.media.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia:
            self._loading_seen = True       # not announced when another file was still loading
        if play:
            self.media.play()

    def _let_go(self) -> None:
        """Before the sound that plays is thrown away (another file, or the end): take it off the volume.

        Qt deletes it in a thread of its own, and there, holding one of Qt's locks, tells `self.audio` that it is no longer
        connected. As that object was made in Python, this needs Python's lock, which the window may hold while it waits for
        that same lock of Qt's: both then wait for ever. Disconnected beforehand, there is nothing to tell. The next sound
        connects itself; one that only seeks stays connected, so this is not for seeking."""
        QObject.disconnect(self.audio, None, None, None)

    def shutdown(self) -> None:
        """At quit: stop the sound."""
        self._let_go()
        self.media.stop()

    # --- one part in place of the song --------------------------------------------------

    def heard_part(self, track_id: int) -> str:
        """The part, or the instrument, that plays when this song does: the chosen one if the song has it, else ""."""
        return self.part if self.part and self.state.project.parts.has(track_id, self.part) else ""

    def _file(self, track) -> str:
        part = self.heard_part(track.id)
        return str(self.state.project.parts.sound(track.id, part)) if part else track.path

    def set_part(self, part: str) -> None:
        """Play `part` ("" for the whole song) in place of the songs, the loaded one from the same moment on."""
        if part != self.part:
            self.part = part
            self._reload()
            self.partChanged.emit()

    def _reload(self) -> None:
        """Change the loaded song's file for the one it should play now, under the same playhead."""
        track = self.state.project.tracks().get(self._loaded_track)
        if track is None or self._file(track) == self._loaded_file:
            return
        if self._pending_seek is not None:
            seconds = self._pending_seek
        elif self.media.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia:      # Play starts it again
            seconds = 0.0
        else:
            seconds = self.media.position() / 1000.0
        self._load(self._file(track), seconds, play=self.playing or self._starting)

    def _on_parts(self) -> None:
        """Songs may have been separated, or their parts removed: with none left, whole songs again."""
        if self.part and not self.state.project.parts.ids():
            self.set_part("")
        else:
            self._reload()

    def _set_position(self, seconds: float) -> None:
        """Seek the loaded song; while it is still loading, the seek waits for it (see _on_status)."""
        if self._pending_seek is not None:
            self._pending_seek = seconds
        else:
            self.media.setPosition(int(seconds * 1000))

    def _play(self, track_id: int, seconds: float) -> None:
        self._cued = False
        if track_id != self._loaded_track:
            track = self.state.project.tracks().get(track_id)
            if track is None:
                return
            self._loaded_track = track_id
            self._pending_seek = seconds            # (what follows the focus must not read the old song's position)
            self._loading_seen = False
            self.state.set_focus(track_id)          # playing a song from anywhere focuses it
            self.state.set_current_track(track_id)
            self._load(self._file(track), seconds, play=True)
        else:
            self._set_position(seconds)
            if not self.playing:
                self.media.play()
            self.state.set_position(seconds)

    def toggle(self) -> None:
        """Pause; or play the focused song (from its start if it is not the one loaded)."""
        for other in self.others:
            if other.playing:
                other.pause()
                return
        if self._tour is not None:              # Space stops a tour
            self._end_tour()
            self.media.pause()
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
        self._end_tour()
        if self._loaded_track >= 0:
            self._set_position(seconds)
            self.state.set_position(seconds)

    @property
    def loaded_track(self) -> int:
        """The song in the player (-1 for none); the current track may be a deck's (Audition)."""
        return self._loaded_track

    def set_volume(self, value: float) -> None:
        self.volume = float(value)
        self.audio.setVolume(self.volume * self.duck)
        self.volumeChanged.emit(self.volume)

    def set_duck(self, factor: float) -> None:
        self.duck = float(factor)
        self.audio.setVolume(self.volume * self.duck)

    # --- tours --------------------------------------------------------------------------

    def play_excerpts(self, excerpts: list, key=None) -> None:
        if self._tour is not None and key is not None and key == self._tour_key:
            self._next_excerpt()                # the same request again: skip ahead
            return
        self._end_tour()
        self._tour, self._tour_key, self._tour_i = list(excerpts), key, -1
        self._next_excerpt()

    def _next_excerpt(self) -> None:
        if self._tour is None:
            return
        self._gap = False
        self._tour_i += 1
        if self._tour_i >= len(self._tour):
            self._end_tour()
            self.media.pause()
            return
        tid, start, _end = self._tour[self._tour_i]
        self._play(tid, start)
        self.state.tourChanged.emit((self._tour_key, self._tour_i, len(self._tour), self._tour[self._tour_i]))

    def _end_tour(self) -> None:
        if self._tour is not None:
            self._tour, self._tour_key, self._gap = None, None, False
            self.state.tourChanged.emit(None)

    def _excerpt_over(self) -> None:
        """The current excerpt has played: a short pause, then the next one."""
        if self._gap:
            return
        self._gap = True
        tour = self._tour
        self.media.pause()
        QTimer.singleShot(400, lambda: self._next_excerpt() if self._tour is tour and self._gap else None)

    def _on_status(self, status) -> None:
        if status == QMediaPlayer.MediaStatus.EndOfMedia and self._tour is not None:
            self._excerpt_over()
            return
        # Qt's FFmpeg backend reports a stale LoadedMedia right after setSource, before the new file
        # loads: seeking then would act on the old file and be lost (the new song would start at 0).
        # So the pending seek waits until the new source has gone through LoadingMedia.
        if status == QMediaPlayer.MediaStatus.LoadingMedia:
            self._loading_seen = True
        elif status == QMediaPlayer.MediaStatus.InvalidMedia:
            self._starting = False
        loaded = status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia)
        if loaded and self._pending_seek is not None and self._loading_seen:
            self.media.setPosition(int(self._pending_seek * 1000))
            self._pending_seek = None

    def _on_state(self, _state) -> None:
        playing = self.playing
        if playing:
            self._cued = self._starting = False
            self.state.soundStarted.emit("player")
            if self._loaded_track >= 0:             # its song is the current one again (after a walk, Stop)
                self.state.set_current_track(self._loaded_track, self.media.position() / 1000.0)
        self.timer.start() if playing else self.timer.stop()
        self.playingChanged.emit(playing)
        self._tick()

    def _tick(self) -> None:
        if self._pending_seek is None:
            pos = self.media.position() / 1000.0
            self.state.set_position(pos)
            if self._tour is not None and not self._gap:
                tid, start, end = self._tour[self._tour_i]
                if tid == self._loaded_track and start - 0.25 <= pos and pos >= end:
                    self._excerpt_over()

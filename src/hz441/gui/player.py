"""Audio playback bound to AppState."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal

from ..parts.voices import LEAD_VOICE
from .sounds import FileSound, Recipe, StreamSound
from .state import AppState

MIX = "mix"             # the choice of `Player.part` that is no part, but the user's mix of them
MADE = (MIX, LEAD_VOICE)                # those that have no file: `Player.mixed` gives them


class Player(QObject):
    """Plays the current track and publishes the position at ~30 Hz for smooth animation.

    What it plays it hands to one of two sounds (`sounds.py`), which take each other's place under the playhead: a file, the
    song's or a part's, or a stream of our own, for a mix of its parts.

    With no song in it, it **cues** the focused song: loads it paused at its start and makes it the
    current song, so that the playhead, the seek slider and the views have a song before anything
    has played (the slider moves the playhead; Play plays from there). Until it plays, a newly
    focused song is cued in its place.

    It also plays "tours": excerpts (track, start, end) one after another, with a short pause
    between them, stopping after the last. Requesting the same tour again skips to the next excerpt;
    any other seek, or pausing, ends it.

    Of a song separated into parts it can play one (`part`, "" for the whole song) in its place: the
    part's file is loaded under the same playhead. Or, with `MIX`, all of them as its user mixes them
    (`mixed`, which the `mixer.Mixer` gives, as it does the lead voice, which is made of two files).
    The choice stays from song to song; one that has not been separated, or does not have the
    instrument chosen, plays whole.
    """

    playingChanged = Signal(bool)
    durationChanged = Signal(float)   # seconds
    volumeChanged = Signal(float)     # the user's volume (0–1), which other voices follow too
    partChanged = Signal()            # another part was chosen
    unplayable = Signal(str)          # why the song that was asked for cannot be played

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.file = FileSound(self)
        self._stream: StreamSound | None = None         # made when it is first needed: it has a thread of its own
        self.sound: FileSound | StreamSound = self.file         # the one in use
        self.mixed: Callable[[int, str], Recipe | None] = lambda _track_id, _what: None     # one of `MADE` of a song, if it can be made
        self._loaded_track = -1
        self._loaded: str | Recipe = ""     # … and what plays: the song's file, a part's, or a recipe for the stream
        self._changing = False              # another song is about to be loaded
        self._cued = False                  # the loaded song was cued (loaded paused), not played yet
        self.part = ""                      # what to play in place of the songs: a part, or `MIX` ("": the whole song)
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

        self._listen(self.file)
        state.seekRequested.connect(self.play_at)
        state.excerptsRequested.connect(self.play_excerpts)
        state.soundStarted.connect(lambda source: source != "player" and self.sound.active and self.pause())
        state.libraryChanged.connect(self._on_parts)      # (also when parts are made or removed)
        for signal in (state.focusChanged, state.shownChanged, state.embeddingChanged):
            signal.connect(lambda *_: self.cue_focused())

    def _listen(self, sound: FileSound | StreamSound) -> None:
        """Follow one of the two sounds, while it is the one in use."""
        def mine(what: Callable) -> Callable:
            return lambda *args: what(*args) if sound is self.sound else None

        sound.playingChanged.connect(mine(self._on_playing))
        sound.durationChanged.connect(mine(self.durationChanged.emit))
        sound.ended.connect(mine(self._on_ended))

    @property
    def stream(self) -> StreamSound:
        if self._stream is None:
            self._stream = StreamSound(self)
            self._stream.set_volume(self.volume * self.duck)
            self._listen(self._stream)
        return self._stream

    @property
    def playing(self) -> bool:
        return self.sound.playing

    def pause(self) -> None:
        self.sound.pause()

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
        if track is None or self._missing(track):
            return
        self._loaded_track, self._cued = tid, True
        self._load(self._what(track), 0.0, play=False)
        self.state.set_current_track(tid, 0.0)

    def _load(self, what: str | Recipe, seconds: float, play: bool, under: bool = False) -> None:
        """Put `what` in the player at `seconds`, playing or not, by the sound that can play it. `under` the same playhead, the one
        before plays on until this one can."""
        self._loaded, self._changing = what, False
        before, self.sound = self.sound, self.file if isinstance(what, str) else self.stream
        if before is self.sound:
            before = None
        if before is not None and not under:
            before.release()            # (no longer in use, so nobody is told that it stops)
        self.sound.load(what, seconds, play, soon=under)
        if before is not None and under:
            before.release()

    def shutdown(self) -> None:
        """At quit: stop the sound, and say nothing more. The panels are deleted before this object is, and whatever it told
        them in between (a position, the next excerpt of a tour) would reach widgets that are gone."""
        self._end_tour()
        for sound in filter(None, (self.file, self._stream)):
            sound.shutdown()
            sound.blockSignals(True)
        self.timer.stop()               # (a stream does not tell that it stops)

    # --- one part in place of the song, or a mix of them ---------------------------------

    def heard_part(self, track_id: int) -> str:
        """What plays when this song does: the part, or the instrument, chosen, or the `MIX`, if the song has it, else ""."""
        if self.part in MADE:
            return self.part if self.mixed(track_id, self.part) is not None else ""
        return self.part if self.part and self.state.project.parts.has(track_id, self.part) else ""

    def _what(self, track) -> str | Recipe:
        """What to play of a song: a file's path, or a recipe for the stream."""
        if self.part in MADE:
            return self.mixed(track.id, self.part) or track.path
        part = self.heard_part(track.id)
        return str(self.state.project.parts.sound(track.id, part)) if part else track.path

    def _missing(self, track) -> str:
        """Why nothing of a song can be played as things are chosen, "" if something can: its own file is not there. (A part has a
        file of its own.)"""
        return self.state.missing(track.id) if self._what(track) == track.path else ""

    def set_part(self, part: str) -> None:
        """Play `part` ("" for the whole song, or `MIX`) in place of the songs, the loaded one from the same moment on."""
        if part != self.part:
            self.part = part
            self._reload()
            self.partChanged.emit()

    def _reload(self) -> None:
        """Change what plays of the loaded song for what should play of it now, under the same playhead."""
        track = self.state.project.tracks().get(self._loaded_track)
        if track is None or self._changing:       # (another is about to load, and will be right)
            return
        what = self._what(track)
        if what != self._loaded:
            if why := self._missing(track):
                self.unplayable.emit(why)
            self._load(what, self.sound.resume, play=self.sound.active and not why, under=True)

    def _on_parts(self) -> None:
        """Songs may have been separated, or their parts removed: with none left, whole songs again."""
        if self.part and not self.state.project.parts.ids():
            self.set_part("")
        else:
            self._reload()

    def _play(self, track_id: int, seconds: float) -> None:
        if track_id != self._loaded_track:
            track = self.state.project.tracks().get(track_id)
            if track is None:
                return
            if why := self._missing(track):         # it can still be looked at, and what plays plays on
                self.state.set_focus(track_id)
                self.unplayable.emit(why)
                return
            self._cued = False
            self._loaded_track = track_id
            self._changing = True                   # (what follows the focus must not read the old song's position)
            self.state.set_focus(track_id)          # playing a song from anywhere focuses it
            self.state.set_current_track(track_id)
            self._load(self._what(track), seconds, play=True)
        else:
            self._cued = False
            self.sound.seek(seconds)
            if not self.playing:
                self.sound.play()
            self.state.set_position(seconds)

    def toggle(self) -> None:
        """Pause; or play the focused song (from its start if it is not the one loaded)."""
        for other in self.others:
            if other.playing:
                other.pause()
                return
        if self._tour is not None:              # Space stops a tour
            self._end_tour()
            self.pause()
            return
        if self.playing:
            self.pause()
            return
        focus = self.state.focus
        if focus >= 0 and focus != self._loaded_track:
            self.play_at(focus, 0.0)
        elif self._loaded_track >= 0:
            self.sound.play()

    def seek(self, seconds: float) -> None:
        self._end_tour()
        if self._loaded_track >= 0:
            self.sound.seek(seconds)
            self.state.set_position(seconds)

    @property
    def at_hand(self) -> int:
        """The song Play acts on: the playing one, else the focused one (-1: none)."""
        return self.state.current_track if self.playing or self.state.focus < 0 else self.state.focus

    @property
    def loaded_track(self) -> int:
        """The song in the player (-1 for none); the current track may be a deck's (Audition)."""
        return self._loaded_track

    def set_volume(self, value: float) -> None:
        self.volume = float(value)
        self._set_loudness()
        self.volumeChanged.emit(self.volume)

    def set_duck(self, factor: float) -> None:
        self.duck = float(factor)
        self._set_loudness()

    def _set_loudness(self) -> None:
        for sound in filter(None, (self.file, self._stream)):
            sound.set_volume(self.volume * self.duck)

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
        tracks, why = self.state.project.tracks(), ""
        while self._tour_i < len(self._tour):
            track = tracks.get(self._tour[self._tour_i][0])
            why = self._missing(track) if track is not None else ""
            if not why:
                break
            self._tour_i += 1                   # nothing to play of this one: the next
        if why:
            self.unplayable.emit(why)
        if self._tour_i >= len(self._tour):
            self._end_tour()
            self.pause()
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
        self.pause()
        QTimer.singleShot(400, lambda: self._next_excerpt() if self._tour is tour and self._gap else None)

    def _on_ended(self) -> None:
        if self._tour is not None:
            self._excerpt_over()

    def _on_playing(self, playing: bool) -> None:
        if playing:
            self._cued = False
            self.state.soundStarted.emit("player")
            if self._loaded_track >= 0:             # its song is the current one again (after a walk, Stop)
                self.state.set_current_track(self._loaded_track, self.sound.position)
        self.timer.start() if playing else self.timer.stop()
        self.playingChanged.emit(playing)
        self._tick()

    def _tick(self) -> None:
        if not self._changing and self.sound.settled:
            pos = self.sound.position
            self.state.set_position(pos)
            if self._tour is not None and not self._gap:
                tid, start, end = self._tour[self._tour_i]
                if tid == self._loaded_track and start - 0.25 <= pos and pos >= end:
                    self._excerpt_over()

"""The player: its two ways to sound, each alone, and what it does with them."""

import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from helpers import songs_in

SR = 44100


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def wait(app, until, seconds=10):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "waited too long"
        app.processEvents()
        time.sleep(0.005)


def told(sound):
    """What a sound says from now on, in order."""
    out = []
    sound.playingChanged.connect(lambda on: out.append("plays" if on else "stops"))
    sound.durationChanged.connect(lambda s: out.append(round(s, 3)))
    sound.ended.connect(lambda: out.append("ended"))
    return out


class TestAFile:
    @pytest.fixture
    def files(self, tmp_path):
        paths = [str(tmp_path / f"{name}.wav") for name in "ab"]
        for path, seconds in zip(paths, (4.0, 3.0)):
            sf.write(path, np.zeros((int(seconds * SR), 2), np.float32), SR)
        return paths

    @pytest.fixture
    def sound(self, app):
        from hz441.gui.sounds import FileSound

        sound = FileSound()
        yield sound
        sound.shutdown()

    def test_waits_where_it_was_told_to(self, app, sound, files):
        sound.load(files[0], 2.5, play=False)
        assert sound.position == sound.resume == 2.5            # even before it has loaded
        sound.seek(1.5)
        wait(app, lambda: sound.settled)
        assert abs(sound.position - 1.5) < 0.05 and not sound.active

    def test_plays_from_there(self, app, sound, files):
        said = told(sound)
        sound.load(files[0], 2.5, play=True)
        assert sound.active
        wait(app, lambda: sound.settled and sound.position > 2.6)
        assert sound.playing and sound.position < 4 and "plays" in said and 4.0 in said

    def test_paused_while_it_loads_it_does_not_begin(self, app, sound, files):
        said = told(sound)
        sound.load(files[0], 2.5, play=True)
        sound.pause()
        assert not sound.active
        wait(app, lambda: sound.settled)
        for _ in range(20):
            app.processEvents()
            time.sleep(0.005)
        assert "plays" not in said and abs(sound.position - 2.5) < 0.05
        sound.load(files[1], 1.0, play=False)
        sound.play()                                            # and the other way round
        assert sound.active
        wait(app, lambda: sound.settled and sound.position > 1.05)
        assert sound.playing

    def test_the_end_is_told_and_from_there_it_starts_again(self, app, sound, files):
        said = told(sound)
        sound.load(files[1], 2.7, play=True)
        wait(app, lambda: "ended" in said)
        assert not sound.active and sound.resume == 0.0
        sound.play()
        wait(app, lambda: 0.05 < sound.position < 1)
        assert sound.playing

    def test_the_same_file_again(self, app, sound, files):
        """Qt would take no notice, and never say that it has loaded."""
        sound.load(files[0], 1.0, play=False)
        wait(app, lambda: sound.settled)
        sound.load(files[0], 3.0, play=True)
        wait(app, lambda: sound.settled and sound.playing and sound.position > 3.0)
        sound.load(files[0], 2.0, play=False)
        assert sound.settled and not sound.active and abs(sound.position - 2.0) < 0.05

    @pytest.mark.qt_warns("Could not open media")
    def test_a_missing_file_does_not_play(self, app, sound, tmp_path):
        said = told(sound)
        sound.load(str(tmp_path / "gone.wav"), 1.0, play=True)
        wait(app, lambda: not sound.active)
        app.processEvents()
        assert said and said[-1] == "stops"                     # whoever expected it to play is told

    def test_let_go_and_loaded_again(self, app, sound, files):
        sound.load(files[0], 1.0, play=True)
        wait(app, lambda: sound.settled and sound.playing)
        sound.release()
        assert not sound.active and sound.settled and sound.media.source().isEmpty()
        sound.load(files[0], 2.0, play=False)
        wait(app, lambda: sound.settled)
        assert abs(sound.position - 2.0) < 0.05


class Places:
    """A source in which every frame says where it is, in samples."""

    def __init__(self, seconds, read=True, takes=0.0):
        """`read`: it has its sound at hand; `takes`: the seconds until it has, for whom waits."""
        self.length, self.read, self.takes, self.at, self.closed = seconds, read, takes, 0, False

    @property
    def position(self):
        return self.at / SR

    def seek(self, seconds):
        assert not self.closed
        self.at = round(seconds * SR)

    def ready(self, wait=0.0):
        time.sleep(min(wait, self.takes))
        self.read = self.read or wait >= self.takes > 0
        return self.read

    def render(self, n):
        assert not self.closed
        if not self.read:
            return np.zeros((n, 2), np.float32)
        out = np.repeat(np.arange(self.at, self.at + n, dtype=np.float32)[:, None], 2, axis=1)
        out[out >= self.length * SR] = 0
        self.at += n
        return out

    def close(self):
        self.closed = True


@dataclass(frozen=True)
class Recipe:
    name: str = "mix"
    seconds: float = 4.0
    made: list = field(default_factory=list, compare=False)
    how: dict = field(default_factory=dict, compare=False)

    def open(self):
        self.made.append(Places(self.seconds, **self.how))
        return self.made[-1]


class TestAStream:
    @pytest.fixture
    def sound(self, app, monkeypatch):
        """Without the audio thread: the test asks for the blocks, and `did` says what the thread was told."""
        from hz441.gui import sounds

        did = []

        class Engine:
            def __init__(self, mixer, parent, name):
                self.mixer, self.did = mixer, did

            def __getattr__(self, name):
                return lambda *args: did.append((name, *args) if args else name)

        monkeypatch.setattr(sounds, "AudioEngine", Engine)
        sound = sounds.StreamSound()
        yield sound
        sound.shutdown()

    @pytest.fixture
    def recipe(self):
        return Recipe()

    def test_plays_from_where_it_was_told_to(self, sound, recipe):
        said = told(sound)
        sound.load(recipe, 1.0, play=True)
        assert sound.playing and sound.active and said == [4.0, "plays"] and sound.engine.did[-1] == "play"
        block = sound.render(4410)
        assert block[0, 0] == SR and block[-1, 1] == SR + 4409

    def test_silent_with_nothing_loaded(self, sound):
        assert not sound.render(100).any() and sound.render(100).shape == (100, 2)
        sound.play()
        assert not sound.playing and sound.position == 0.0

    def test_the_position_is_what_is_heard(self, sound, recipe):
        """What has been made waits in the device for a while, and right after a jump that is still the old moment."""
        from hz441.gui.audio_engine import BUFFER_FRAMES, LATENCY

        sound.load(recipe, 1.0, play=True)
        assert sound.position == 1.0
        sound.render(BUFFER_FRAMES)
        assert sound.position == pytest.approx(1.0)
        sound.render(BUFFER_FRAMES)
        assert sound.position == pytest.approx(1.0 + LATENCY)
        sound.seek(3.0)
        assert sound.position == 3.0

    def test_waits_until_it_is_ready(self, sound, recipe):
        sound.load(recipe, 1.0, play=True)
        recipe.made[0].read = False
        for _ in range(10):
            assert not sound.render(4410).any()
        assert sound.position == 1.0 and sound.playing

    def test_soon_it_begins_where_the_other_sound_is_by_then(self, sound):
        """That one plays on while this one gets ready, so nothing is heard twice, and there is no pause."""
        slow = Recipe(how=dict(read=False, takes=0.05))
        since = time.perf_counter()
        sound.load(slow, 1.0, True, soon=True)
        took = time.perf_counter() - since
        assert sound.playing and 0.05 <= took < 0.14
        assert 1.05 <= slow.made[0].at / SR <= 1.0 + took and abs(sound.position - slow.made[0].at / SR) < 1e-4
        assert sound.render(3)[0, 0] > 0

    @pytest.mark.parametrize("play, soon, most", [(True, False, 0.05), (False, True, 0.05), (True, True, 0.5)])
    def test_nothing_is_waited_for_in_vain(self, sound, play, soon, most):
        """Nor longer than `SOON`: then it begins where it was told to."""
        never = Recipe(how=dict(read=False, takes=100.0))
        since = time.perf_counter()
        sound.load(never, 1.0, play, soon=soon)
        assert time.perf_counter() - since < most and never.made[0].at == SR and sound.playing == play

    def test_the_end(self, sound, recipe):
        said = told(sound)
        sound.load(recipe, 3.9, play=True)
        sound.render(4410)
        sound._watch()
        assert sound.playing and sound.position < 4.0           # all is made, but not yet heard
        sound.render(4410)
        sound._watch()
        assert said[2:] == ["stops", "ended"] and sound.position == 4.0 and sound.resume == 0.0
        sound.play()
        assert sound.playing and sound.render(10)[0, 0] == 0 and sound.position == 0.0

    def test_a_jump_while_it_waits_is_not_begun_with_the_old_moment(self, sound, recipe):
        """The device holds the next tenth of a second: going on, it is heard; somewhere else, it must not be."""
        sound.load(recipe, 1.0, play=True)
        sound.pause()
        did = sound.engine.did
        did.clear()
        sound.play()
        assert did == ["play"]
        sound.pause()
        sound.seek(2.0)
        sound.play()
        assert did == ["play", "pause", "drop", "play"]
        did.clear()
        sound.load(Recipe(), 3.0, play=False)                   # nor if it is paused by what comes
        assert did == ["pause", "drop"]
        did.clear()
        sound.play()
        sound.seek(1.0)                                         # playing, it just goes on from there
        assert did == ["play"]

    def test_another_takes_its_place(self, sound, recipe):
        said = told(sound)
        sound.load(recipe, 1.0, play=True)
        sound.load(Recipe(seconds=9.0), 2.0, play=True)
        assert recipe.made[0].closed and sound.playing and said == [4.0, "plays", 9.0]
        assert sound.render(1)[0, 0] == 2 * SR

    def test_let_go(self, sound, recipe):
        sound.load(recipe, 1.0, play=True)
        sound.release()
        assert recipe.made[0].closed and not sound.playing and not sound.render(10).any()
        sound.seek(1.0)                                         # (nothing to seek in)
        sound.load(recipe, 0.0, play=False)
        sound.shutdown()
        assert recipe.made[1].closed and sound.engine.did[-1] == "shutdown"


class TestTheAudioThread:
    def test_a_stream_is_heard_to_its_end(self, app):
        """For real: the device asks for the blocks, at the pace of the music."""
        from hz441.gui.sounds import StreamSound

        sound, recipe = StreamSound(), Recipe(seconds=1.0)
        said, places = told(sound), []
        began = time.monotonic()
        sound.load(recipe, 0.6, play=True)
        try:
            wait(app, lambda: places.append(sound.position) or "ended" in said)
            assert places == sorted(places) and places[0] >= 0.6 and places[-1] == 1.0
            assert 0.3 < time.monotonic() - began < 3
        finally:
            sound.shutdown()
        assert recipe.made[0].closed

    def test_qt_sets_up_its_sound_in_the_thread_of_the_window(self, app, monkeypatch):
        """Before there is another one that could ask first: at the same time as a first `QMediaPlayer`, both would wait for ever."""
        import threading

        from hz441.gui import audio_engine

        asked, begun = [], []
        real = audio_engine.QMediaDevices.defaultAudioOutput
        monkeypatch.setattr(audio_engine, "QMediaDevices", SimpleNamespace(
            defaultAudioOutput=lambda: asked.append((threading.current_thread(), len(begun))) or real()))
        start = audio_engine.QThread.start
        monkeypatch.setattr(audio_engine.QThread, "start", lambda thread: begun.append(thread) or start(thread))
        engine = audio_engine.AudioEngine(SimpleNamespace(render=lambda n: np.zeros((n, 2), np.float32)))
        engine.shutdown()
        assert asked == [(threading.main_thread(), 0)] and len(begun) == 1

    def test_only_what_waits_is_dropped(self, app):
        from PySide6.QtMultimedia import QtAudio

        from hz441.gui.audio_engine import _Worker

        def worker(state):
            w = _Worker(None)
            w.sink = SimpleNamespace(state=lambda: state, stop=lambda: did.append("stop"))
            w.device = SimpleNamespace(close=lambda: did.append("close"))
            w.drop()
            return w

        did = []
        assert worker(QtAudio.State.ActiveState).sink is not None and did == []
        assert worker(QtAudio.State.SuspendedState).sink is None and did == ["stop", "close"]
        _Worker(None).drop()                                    # nothing has played yet


class TestThePlayer:
    @pytest.fixture
    def player(self, app, stand_ins, tmp_path, monkeypatch):
        from hz441.gui.player import Player
        from hz441.gui.state import AppState

        monkeypatch.chdir(tmp_path)
        tracks = songs_in(tmp_path, 1, 2)
        parts = SimpleNamespace(ids=lambda: {1}, has=lambda tid, part: tid == 1, sound=lambda tid, part: f"{tid}-{part}.ogg")
        player = Player(AppState(SimpleNamespace(tracks=lambda: tracks, parts=parts)))
        yield player
        player.shutdown()

    @pytest.fixture
    def said(self, player):
        said = []
        player.playingChanged.connect(lambda on: said.append("plays" if on else "stops"))
        player.durationChanged.connect(said.append)
        return said

    def mix(self, player, *ids):
        """Mix these songs from now on, and play every other one whole."""
        from hz441.gui.player import MIX

        player.mixed = lambda tid, _what: Recipe(f"mix of {tid}") if tid in ids else None
        player.set_part(MIX)
        player._reload()

    def test_a_song_plays_as_its_file(self, player):
        player.play_at(1, 30.0)
        assert player.playing and player.file.what == "1.wav" and player.file.position == 30.0
        assert player.state.current_track == player.state.focus == 1 and player.state.position == 30.0
        assert player._stream is None                           # no thread for what nobody has asked for

    def test_a_mix_takes_its_place_under_the_playhead_and_back(self, player, said):
        player.play_at(1, 30.0)
        player.file.position = 42.0
        said.clear()
        self.mix(player, 1)
        assert player.sound is player.stream and player.stream.what == Recipe("mix of 1")
        assert player.playing and player.stream.position == 42.0 and player.file.what is None
        assert "stops" not in said and 0.0 not in said          # that the file stops is nobody's business
        player.stream.position = 50.0
        self.mix(player)
        assert player.sound is player.file and player.file.what == "1.wav" and player.file.position == 50.0
        assert player.playing and player.stream.what is None and "stops" not in said

    def test_what_waits_goes_on_waiting(self, player):
        player.play_at(1, 30.0)
        player.toggle()
        self.mix(player, 1)
        assert player.stream.what and not player.playing and player.stream.position == 30.0
        player.toggle()
        assert player.stream.playing and not player.file.playing

    def test_the_same_mix_is_not_begun_again(self, player):
        self.mix(player, 1)
        player.play_at(1, 30.0)
        first = player.stream.what
        self.mix(player, 1)
        assert player.stream.what is first

    def test_from_a_mixed_song_to_one_that_is_not(self, player):
        self.mix(player, 1)
        player.play_at(1, 30.0)
        player.play_at(2, 5.0)
        assert player.sound is player.file and player.file.what == "2.wav" and player.playing
        assert [player.heard_part(tid) for tid in (1, 2)] == ["mix", ""]
        player.set_part("voice")                                # one part, though the song could be mixed
        player.play_at(1, 7.0)
        assert player.file.what == "1-voice.ogg" and player.file.position == 7.0 and player.heard_part(1) == "voice"

    def test_the_one_before_plays_until_the_other_can(self, player):
        """Under the same playhead: what plays is only let go once the other sounds. Another song does not wait."""
        player.play_at(1, 30.0)
        did = []
        for name in ("file", "stream"):
            sound = getattr(player, name)
            for call in ("load", "release"):
                old = getattr(sound, call)
                setattr(sound, call, lambda *a, old=old, what=f"{name} {call}", **k: (did.append((what, k.get("soon"))), old(*a, **k)))
        self.mix(player, 1)
        assert did == [("stream load", True), ("file release", None)]
        player.set_part("")
        assert did[2:] == [("file load", True), ("stream release", None)]
        self.mix(player, 2)
        did.clear()
        player.play_at(2, 0.0)
        assert did == [("file release", None), ("stream load", False)]
        player.play_at(1, 0.0)
        assert did[2:] == [("stream release", None), ("file load", False)]

    def test_the_song_at_hand(self, player):
        """What Play acts on: the song that plays, else the one that is looked at."""
        assert player.at_hand == -1
        player.play_at(1, 0.0)
        player.state.set_focus(2)
        assert player.at_hand == 1
        player.pause()
        assert player.at_hand == 2

    def test_the_old_moment_is_not_taken_for_the_new_songs(self, player):
        """Whoever follows the focus may ask where the song is, before it has loaded."""
        player.play_at(1, 90.0)
        loads, load, seen = [], player.file.load, []
        player.file.load = lambda what, seconds, play, soon: (loads.append((what, seconds)), load(what, seconds, play))
        player.state.currentTrackChanged.connect(lambda _t: (player._tick(), player._reload(), seen.append(player.state.position)))
        player.play_at(2, 5.0)
        assert seen == [0.0] and loads == [("2.wav", 5.0)]
        player.file.position = 6.0
        player._tick()
        assert player.state.position == 6.0

    def test_both_are_as_loud(self, player):
        player.set_volume(0.5)
        player.set_duck(0.5)
        self.mix(player, 1)
        player.play_at(1, 0.0)
        assert player.file.volume == player.stream.volume == 0.25
        player.set_volume(1.0)
        assert player.file.volume == player.stream.volume == 0.5

    def test_another_sound_silences_it(self, player):
        self.mix(player, 1)
        player.play_at(1, 0.0)
        player.state.soundStarted.emit("walks")
        assert not player.playing
        player.set_part("")
        player.play_at(2, 0.0)
        player.file.playing, player.file.starting = False, True     # still loading: it must not begin over the other
        player.state.soundStarted.emit("walks")
        assert not player.file.active
        player.others.append(SimpleNamespace(playing=True, pause=lambda: player.others.clear()))
        player.toggle()                                         # Space pauses the other, and does not start this one
        assert not player.others and not player.playing

    @pytest.mark.parametrize("mixed", [False, True])
    def test_excerpts_one_after_another(self, app, player, mixed):
        if mixed:
            self.mix(player, 1, 2)
        player.play_excerpts([(1, 10.0, 12.0), (2, 20.0, 22.0), (1, 97.0, 200.0)], key="k")
        assert player.sound.position == 10.0
        player.sound.position = 12.0
        player._tick()
        assert not player.playing                               # a short pause
        wait(app, lambda: player.playing)
        assert player.loaded_track == 2 and player.sound.position == 20.0
        player.play_excerpts([], key="k")                       # asked again: on to the next
        assert player.loaded_track == 1 and player.sound.position == 97.0
        player.sound.pause()
        player.sound.ended.emit()                               # the song ends before the excerpt does
        assert player._gap
        wait(app, lambda: player._tour is None)
        assert not player.playing

    def test_both_are_shut_down(self, player):
        self.mix(player, 1)
        player.play_at(1, 0.0)
        player.shutdown()
        assert player.file.what == player.stream.what == "shut down"

    @pytest.mark.parametrize("mixed", [False, True])
    def test_shut_down_it_says_nothing_more(self, app, player, mixed):
        """The panels are deleted soon after, and must not be told anything."""
        if mixed:
            self.mix(player, 1)
        player.play_at(1, 3.0)
        assert player.timer.isActive()
        player.shutdown()
        late = []
        player.state.positionChanged.connect(late.append)
        player.playingChanged.connect(late.append)
        player.sound.position = 4.0
        player.sound.playingChanged.emit(False)                 # (a file that turns out not to be one says so late)
        end = time.monotonic() + 0.1
        wait(app, lambda: time.monotonic() > end)
        assert not late and not player.timer.isActive()

    def test_shut_down_between_two_excerpts(self, app, player):
        player.play_excerpts([(1, 10.0, 12.0), (2, 20.0, 22.0)], key="k")
        player.sound.position = 12.0
        player._tick()
        assert player._gap
        player.shutdown()
        late = []
        player.state.positionChanged.connect(late.append)
        end = time.monotonic() + 0.6                            # the pause lasts 0.4 s
        wait(app, lambda: time.monotonic() > end)
        assert not late and player.loaded_track == 1 and not player.playing

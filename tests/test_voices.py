"""The lead and the backing voices (M58, step 3): which songs have some (`parts.voices`), how they are separated, with the other parts or
later, on their own, and kept; which songs lack them, in a project and in the dialogue; their notes by Dettato; and how the player, the bar
and the Mixer hear them. How a mix is made of them: `test_mix.py`; in the painted score: `test_finer_score.py`; their notes beat by beat:
`test_fine_notes.py`."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import test_mixer
import test_notes
import test_parts
from hz441.collection import READ, SEPARATE
from hz441.mix import MIXES, Sliders
from hz441.parts import SAMPLE_RATE, engines, run
from hz441.parts.instruments import BACK, VOICE
from hz441.parts.pair import PIECE, Pair
from hz441.parts.store import PartsStore
from hz441.parts.voices import BACKING, LEAD_VOICE, SINGERS, WINDOW, has_backing, sings
from helpers import click, songs_in, wait
from kept import save_parts

app, songs, small = test_mixer.app, test_parts.songs, test_parts.small
CARD = run.Runner(engines.CARD, "A card")


# --- which songs have some ------------------------------------------------------------------------------------------------

LONG = 200              # half seconds


def levels(*stretches):
    """How loud somebody is, in dB, in so many half seconds after one another; nothing in the others."""
    out = np.zeros(LONG * WINDOW, np.float32)
    at = 0
    for db, halves in stretches:
        out[at:at + halves * WINDOW] = 0.0 if db is None else 10 ** (db / 10)
        at += halves * WINDOW
    return out


SONG = np.ones(LONG * WINDOW, np.float32)
LEAD = levels((-6, 100))                        # half of the song is sung


class TestWhichSongsHaveThem:
    @pytest.mark.parametrize("backing, there", [
        (levels(), False),                              # nothing
        (levels((-17, 11)), True),                      # 11 dB under the lead, in 11 % of the singing
        (levels((-17, 9)), False),                      # too seldom
        (levels((-19, 100)), False),                    # 13 dB under it, all along: an echo
        (levels((-6, 100)), True),                      # a duet: half of the voice
        (levels((-5, 100)), False),                     # more than half: that is the lead
        (levels((None, 100), (-20, 12)), True),         # they sing where the lead rests: more than a tenth of 112
        (levels((None, 100), (-20, 10)), False),
        (levels((None, 100), (-31, 90)), False),        # too soft beside the song for anybody to hear them sing
    ])
    def test_how_near_the_lead_and_how_often(self, backing, there):
        assert has_backing(LEAD, backing, SONG) == there
        assert has_backing(1e-3 * LEAD, 1e-3 * backing, 1e-3 * SONG) == there              # however loud the song is

    @pytest.mark.parametrize("halves, sung", [(9, False), (10, True)])
    def test_a_twentieth_of_the_song_is_sung(self, halves, sung):
        """Else what is called its voice was a few notes of an instrument."""
        few = levels((-10, halves))
        assert has_backing(few, few, SONG) == sung and sings(few, SONG).sum() == halves * sung

    def test_a_song_without_a_voice_or_without_a_sound(self):
        for n in (0, 1, WINDOW + 2):
            nothing = np.zeros(n, np.float32)
            assert not has_backing(nothing, nothing, nothing) and not has_backing(nothing, nothing, nothing + 1)

    def test_the_last_half_second_may_be_shorter(self):
        voice = np.zeros(2 * WINDOW + 1)
        voice[-1] = 2e-3                # twice as loud as it takes
        assert sings(voice, np.ones(len(voice))).tolist() == [False, False, True]


# --- separated -----------------------------------------------------------------------------------------------------------

noise = test_parts.noise


class Network:
    """Mega 53, made up: it says what it was asked for, and gives the whole voice and a third of it behind the lead."""

    def __init__(self):
        self.asked = []

    def separate(self, piece, parts):
        self.asked.append([*parts])
        return np.stack([{(VOICE,): 0.3, (BACK,): 0.1}[outputs] * piece for outputs in parts]).astype(np.float32)


class TestOnTheirOwn:
    """Of a song that was separated before."""

    def blocks(self, seconds, sung):
        """What is given for a song of so many seconds, in whose half seconds `sung` somebody sings; and the network."""
        x, many, seen = noise(seconds * SAMPLE_RATE), Network(), []
        there = np.zeros(2 * seconds, bool)
        there[sung] = True
        y = np.concatenate(list(Pair(test_parts.Shares(), many).voice_blocks(x, there, lambda *at: seen.append(at))), axis=2)
        return x, y, many.asked, seen

    def test_they_and_the_whole_voice_by_the_one_network(self):
        x, y, asked, seen = self.blocks(30, slice(None))
        assert y.shape == (2, *x.shape) and np.allclose(y[0], 0.1 * x, atol=1e-6) and np.allclose(y[1], 0.3 * x, atol=1e-6)
        assert asked == [[(BACK,), (VOICE,)]] * 2 and seen[-1] == (2, 2)

    def test_not_listened_to_where_nobody_sings(self):
        """Pieces of 20 s: at the start of the first one, and at the end of the last."""
        x, y, asked, _ = self.blocks(60, [0, 119])
        assert len(asked) == 2 and not y[:, :, 21 * SAMPLE_RATE:38 * SAMPLE_RATE].any()
        assert np.allclose(y[1][:, :13 * SAMPLE_RATE], 0.3 * x[:, :13 * SAMPLE_RATE], atol=1e-6) and y[0][:, -1000:].any()

    def test_up_to_the_last_half_second_of_a_piece(self):
        """The first of four ends after 20 s, where the second one, which begins before, has long begun. That one ends after 33⅓ s, in
        the middle of a half second, which the third has too."""
        assert [len(self.blocks(60, [k])[2]) for k in (0, 10, 39, 40, 66, 67)] == [1, 1, 2, 1, 2, 1] and PIECE == 20 * SAMPLE_RATE


# --- kept ----------------------------------------------------------------------------------------------------------------


def sounds_of(voice=0.3, behind=0.1, seconds=4, seed=0):
    """A song and its sounds: drums, bass, rest, voice, piano, what is left, and the backing voices, which are in the voice."""
    x = noise(seconds * SAMPLE_RATE, seed)
    return x, np.array([0.3, 0.2, 0.2, voice, 0.1, 0.1, behind], np.float32)[:, None, None] * x


def save(store, track_id, **how):
    x, sounds = sounds_of(**how)
    save_parts(store, track_id, sounds, x, {"made": "up"}, ["piano", "left"], backing=True)
    return x, sounds


def save_before(store, track_id, **how):
    """As songs were separated before the backing voices were looked for."""
    x, sounds = sounds_of(**how)
    save_parts(store, track_id, sounds[:-1], x, {"made": "up"}, ["piano", "left"])
    return x, sounds


@pytest.fixture
def store(tmp_path):
    return PartsStore(tmp_path / "data")


def files(store, track_id):
    return {file.name: file.read_bytes() for file in store.path(track_id).iterdir()}


OTHERS = {"drums.ogg", "bass.ogg", "rest.ogg", "voice.ogg", "piano.ogg", "left.ogg", "levels.npy", "instruments.npy", "info.json"}


class TestKept:
    def test_of_a_song_that_has_some(self, store):
        """How loud the lead is, is what the voice is without them."""
        save(store, 1)
        assert store.voices(1) == SINGERS == (LEAD_VOICE, BACKING) and store.with_voices() == {1}
        assert files(store, 1).keys() == OTHERS | {"backing voices.ogg", "voices.npy"}
        song = store.levels(1)[-1]
        assert np.sqrt(store.voice_levels(1) / song) == pytest.approx(np.array([[0.2] * 40, [0.1] * 40]), abs=1e-4)
        assert store.levels(1).shape == (5, 40) and np.sqrt(store.levels(1)[3] / song) == pytest.approx(0.3, abs=1e-4)
        assert store.instruments(1) == ("piano", "left") and store.instrument_levels(1).shape == (2, 40)

    def test_of_one_that_has_none(self, store):
        """It is known that they were looked for."""
        save(store, 1, behind=0.02)
        assert store.voices(1) == () and store.with_voices() == {1} and files(store, 1).keys() == OTHERS | {"voices.npy"}
        assert store.voice_levels(1).shape == (0, 40)

    def test_of_one_in_which_nobody_looked(self, store):
        save_before(store, 1)
        assert store.voices(1) == () and store.with_voices() == set() == store.with_voices() and files(store, 1).keys() == OTHERS

    def test_as_many_sounds_as_it_should_have(self, store):
        x, sounds = sounds_of()
        with pytest.raises(ValueError, match="7 sounds separated instead of 6"):
            store.save(1, [sounds], x, {}, ["piano", "left"])
        assert not store.exists(1)


class TestAddedLater:
    def add(self, store, sounds, blocks=3):
        store.add_voices(1, np.array_split(sounds[[6, 3]], blocks, axis=2), sounds.shape[2])

    def test_what_the_song_has_stays_as_it_was(self, store):
        _x, sounds = save_before(store, 1)
        store.save_played(1, {"voice": np.zeros((0, 4))})
        before = files(store, 1)
        self.add(store, sounds)
        after = files(store, 1)
        assert {name: after[name] for name in before} == before and after.keys() - before.keys() == {"backing voices.ogg", "voices.npy"}
        whole = PartsStore(store.folder.parent / "whole")
        save(whole, 1)
        assert store.voices(1) == SINGERS and store.voice_levels(1) == pytest.approx(whole.voice_levels(1), rel=1e-4)
        assert not list(store.root.rglob("*.part"))

    def test_none(self, store):
        _x, sounds = save_before(store, 1, behind=0.02)
        self.add(store, sounds)
        assert store.voices(1) == () and store.with_voices() == {1} and files(store, 1).keys() == OTHERS | {"voices.npy"}

    def test_a_failure_leaves_the_song_as_it_was(self, store):
        _x, sounds = save_before(store, 1)
        before = files(store, 1)

        def broken():
            yield sounds[[6, 3], :, :1000]
            raise RuntimeError("no more")

        with pytest.raises(RuntimeError, match="no more"):
            store.add_voices(1, broken(), sounds.shape[2])
        with pytest.raises(ValueError, match="1000 samples"):
            store.add_voices(1, [sounds[[6, 3], :, :1000]], sounds.shape[2])
        with pytest.raises(ValueError, match="0 samples"):
            store.add_voices(1, [], sounds.shape[2])
        assert files(store, 1) == before and not list(store.root.rglob("*.part"))

    @pytest.mark.parametrize("block", [0, 2])
    def test_a_file_that_cannot_be_written(self, store, monkeypatch, block):
        """Nor if it is the last block, which is written while nothing more is separated."""
        from hz441.parts import store as module

        _x, sounds = save_before(store, 1)
        before, blocks, write = files(store, 1), [], module._write

        def full(file, sound):
            blocks.append(sound)
            if len(blocks) == block + 1:
                raise OSError("no room")
            write(file, sound)

        monkeypatch.setattr(module, "_write", full)
        with pytest.raises(OSError, match="no room"):
            self.add(store, sounds)
        assert files(store, 1) == before and not list(store.root.rglob("*.part"))

    def test_what_a_crash_left_is_in_nobodys_way(self, store):
        _x, sounds = save_before(store, 1)
        left = store.path(1).with_name("1.part")
        left.mkdir()
        (left / "drums.ogg").write_bytes(b"half a song")
        before = files(store, 1)
        self.add(store, sounds)
        after = files(store, 1)
        assert after.keys() == before.keys() | {"backing voices.ogg", "voices.npy"} and after["drums.ogg"] == before["drums.ogg"]
        assert not left.exists()

    def test_which_songs_lack_only_them(self, store):
        """Not one without its instruments, nor one whose file has another length since: that one is separated anew."""
        x, sounds = save_before(store, 1)
        n = x.shape[1]
        assert store.lacks_voices(1, n) and not store.lacks_voices(1, n - 1) and not store.lacks_voices(1, n + 1)
        assert not store.lacks_voices(2, n)
        save(store, 2), save(store, 3, behind=0.02)
        save_parts(store, 4, sounds[:4], x)
        assert [store.lacks_voices(t, n) for t in (2, 3, 4)] == [False] * 3


@pytest.mark.slow("processes")
def test_many_songs(tmp_path, songs):
    """In the process that separates: a new song gets them with its instruments, and one separated before gets only them."""
    script, make = songs
    both, data = make("one", "two"), tmp_path / "data"
    store = PartsStore(data)
    x = test_parts.load_audio(both[0][1], SAMPLE_RATE, stereo=True)
    share = np.array([0.4, 0.2, 0.3, 0.1, 0.1, 0.2], np.float32)[:, None, None]
    save_parts(store, 1, share * x, x, {"made": "before"}, ["organ", "left"])
    before = files(store, 1)
    out = run.separate_songs(both, data, CARD, tmp_path, worker=script, instruments=True)
    assert sorted(out.done) == [1, 2] and store.with_voices() == {1, 2} and store.voices(1) == store.voices(2) == SINGERS
    assert before.items() <= files(store, 1).items() and store.info(2)["outputs"] == {"organ": ["organ"]}
    for t in (1, 2):
        assert np.sqrt(store.voice_levels(t) / store.levels(t)[-1]) == pytest.approx(np.array([[0.06], [0.04]]) * np.ones(10), abs=1e-3)


# --- which songs lack them --------------------------------------------------------------------------------------------------


class TestInAProject:
    def test_what_is_left_to_do(self, own):
        a, b, c, *_ = own.analysed_ids()
        save(own.parts, a), save_before(own.parts, b)
        assert own.to_separate([a, b, c], instruments=True) == [b, c] == own.collection().can([a, b, c])[SEPARATE]
        assert own.to_separate([a, b, c]) == [c]
        assert own.collection().voices == {a} and own.collection().instruments == {a, b}

    def test_whose_notes_are_to_be_read(self, own):
        """Of a song whose notes were read before its voices were separated, too; and not of one that has none."""
        a, b, *_ = own.analysed_ids()
        save(own.parts, a), save(own.parts, b, behind=0.02)
        none = np.zeros((0, 4))
        for t in (a, b):
            own.parts.save_played(t, {"voice": none, "piano": none})
        assert own.notes_unheard([a, b]) == [a] == own.collection().can([a, b])[READ] and own.collection().notes == {b}
        own.parts.save_played(a, {"voice": none, BACKING: none})
        assert own.notes_unheard([a]) == [a]
        own.parts.save_played(a, {"voice": none, BACKING: none, LEAD_VOICE: none})
        assert own.notes_unheard([a, b]) == [] and own.parts.with_played() == {a, b}


class TestHowLongItTakes:
    TRACKS = {k: SimpleNamespace(duration=100.0 * k) for k in (1, 2, 3)}

    def test_by_what_each_song_lacks(self):
        """New, separated into four parts, or lacking only these voices, which takes less time and little room."""
        from hz441.gui.parts_dialog import VOICES_TIME, Load
        from hz441.parts.store import BYTES_PER_SECOND, INSTRUMENTS_BYTES_PER_SECOND, VOICES_BYTES_PER_SECOND

        load = Load.of(self.TRACKS, [1, 2, 3], {2, 3}, {3})
        assert (load.new, load.again, load.voices) == (100, 200, 300) and load.work == 300 + 300 * VOICES_TIME
        assert load.room(False) == 100 * BYTES_PER_SECOND
        assert load.room(True) == 100 * BYTES_PER_SECOND + 300 * INSTRUMENTS_BYTES_PER_SECOND + 600 * VOICES_BYTES_PER_SECOND

    def test_their_notes(self):
        from hz441.gui.notes_dialog import VOICES_TIME, work

        assert work(self.TRACKS, [1, 2, 3], {3}) == 300 + 300 * VOICES_TIME and work(self.TRACKS, [1, 2], ()) == 300

    def test_what_a_run_says_of_the_next(self, small, monkeypatch):
        """Of the songs that were done, those that had their instruments count for less."""
        from PySide6.QtWidgets import QWidget

        from hz441.gui import parts_dialog, song_work

        _app, p = small
        a, b, _bad = sorted(p.analysed_ids(), key=lambda t: "bad" in p.tracks()[t].path)
        save_before(p.parts, a)
        kept, submitted = [], []
        monkeypatch.setattr(song_work, "remember_speed", lambda *args: kept.append(args))
        monkeypatch.setattr(type(p), "separate", lambda self, ids, *_: run.Outcome(done=ids))
        state = SimpleNamespace(project=p, partsChanged=SimpleNamespace(emit=lambda: None))
        jobs, window = SimpleNamespace(submit=lambda _title, job, done: submitted.append((job, done))), QWidget()
        monkeypatch.setattr(song_work.SongWork, "read_parts", lambda self: None)
        song_work.SongWork(state, jobs, window)._separate([a, b], CARD, True)
        (job, done), = submitted
        done(job(p, None))
        (runner, music, seconds, instruments), = kept
        lengths = [p.tracks()[t].duration for t in (a, b)]
        assert music == pytest.approx(lengths[0] * parts_dialog.VOICES_TIME + lengths[1]) and runner == CARD and 0 <= seconds < 60 and instruments


def test_the_dialogue_says_what_they_lack(small, monkeypatch):
    """Only the backing voices, of songs that have the rest: what they have stays."""
    from hz441.gui import runners
    from hz441.gui.parts_dialog import PartsDialog

    app, p = small
    monkeypatch.setattr(runners, "look_for_runners", lambda python, what: ([CARD], ""))
    a, b, c = sorted(p.analysed_ids(), key=lambda t: "bad" in p.tracks()[t].path)

    def says(*ids):
        d = PartsDialog(p, ids, new=True)
        wait(app, lambda: not d.runs_on.looking)
        return d.songs.text(), d.estimate.text(), d.start.isEnabled()

    save_before(p.parts, a)
    assert "(all lacking only their backing voices: what they have stays)" in says(a)[1]
    x, sounds = sounds_of()
    save_parts(p.parts, b, sounds[:4], x)
    songs, text, can = says(a, b, c)
    assert songs == "3 of 3 to separate" and can
    assert "(1 of the 3 songs separated again: they have only the four parts; 1 of the 3 songs lacking only their backing voices" in text
    save(p.parts, a)
    assert says(a)[1] == "These songs are separated already."


# --- their notes ------------------------------------------------------------------------------------------------------------


class TestTheirNotes:
    @pytest.fixture
    def reader(self, store, monkeypatch):
        from hz441.notes.song import SongReader

        monkeypatch.setattr(test_notes.dettato, "Dettato", test_notes.Network)
        return SongReader("weights", store)

    def test_read_with_the_other_parts(self, reader, store):
        save(store, 1), save(store, 2, behind=0.02)
        reader.read(1), reader.read(2)
        assert store.all_played(1, SINGERS).keys() == {*SINGERS} and store.all_played(2, SINGERS) == {}
        assert store.all_played(1, ("bass", "voice", "rest", "piano")).keys() == {"bass", "voice", "rest", "piano"}
        assert store.wholly_played() == {1, 2} and len(reader.network.given) == 6 + 4

    def test_only_what_lacks_them(self, reader, store):
        """Of a song that was read before its voices were separated; the notes it has stay."""
        _x, sounds = save_before(store, 1)
        reader.read(1)
        had = np.array([[0.5, 1.5, 47, 0.8]])
        store.save_played(1, store.all_played(1, ("voice", "rest", "piano")) | {"bass": had})
        assert store.wholly_played() == {1}
        store.add_voices(1, [sounds[[6, 3]]], sounds.shape[2])
        assert store.wholly_played() == set() and store.with_played() == {1}
        reader.network.given.clear()
        seen = []
        reader.read(1, progress=lambda *at: seen.append(at))
        assert len(reader.network.given) == 2 and seen == [(0, 2), (1, 2), (2, 2)]
        assert store.wholly_played() == {1} and store.played(1, "bass") == pytest.approx(had) and len(store.played(1, BACKING)) == 1

    def test_the_lead_is_the_voice_without_them(self, store):
        from hz441.audio import load_audio

        save(store, 1)
        voice, others = (load_audio(store.sound(1, name), test_notes.dettato.SAMPLE_RATE) for name in ("voice", BACKING))
        lead, whole = (store.signal(1, name, test_notes.dettato.SAMPLE_RATE) for name in (LEAD_VOICE, "voice"))
        assert np.array_equal(lead, voice - others) and np.array_equal(whole, voice)
        assert np.std(voice - others) == pytest.approx(2 * np.std(others), rel=0.05)


# --- heard ------------------------------------------------------------------------------------------------------------------

SONG_ROWS = ("voice", LEAD_VOICE, BACKING, "rest", "piano", "left", "bass", "drums")


@pytest.fixture(scope="module")
def separated(tmp_path_factory):
    """Song 1 has backing voices, and song 2 none."""
    store = PartsStore(tmp_path_factory.mktemp("parts"))
    save(store, 1), save(store, 2, behind=0.02)
    return store


@pytest.fixture
def state(app, separated, tmp_path, monkeypatch):
    from hz441.gui.state import AppState

    monkeypatch.chdir(tmp_path)
    tracks = songs_in(tmp_path, 1, 2, 3)
    features = SimpleNamespace(cfg=SimpleNamespace(key="test"), load=lambda *_, **__: (_ for _ in ()).throw(KeyError()))      # not analysed
    return AppState(SimpleNamespace(tracks=lambda: tracks, parts=separated, store=features, label=lambda i: f"Song {i}",
                                    library=SimpleNamespace(paths=lambda: {t.path for t in tracks.values()})))


@pytest.fixture
def player(state, stand_ins):
    from hz441.gui.player import Player

    player = Player(state)
    yield player
    player.shutdown()


@pytest.fixture
def mixer(state, player):
    from hz441.gui.mixer import Mixer

    return Mixer(state, player)


class TestThePlayer:
    def test_the_backing_voices_have_a_file(self, player, mixer, separated):
        player.set_part(BACKING)
        player.play_at(1, 1.0)
        assert player.file.what == str(separated.sound(1, BACKING)) and player.heard_part(1) == BACKING
        player.play_at(2, 0.0)
        assert player.file.what == "2.wav" and player.heard_part(2) == ""

    def test_the_lead_is_made(self, player, mixer):
        """From the same moment on; from my mix to it, and back, too, though both are made of the same files."""
        player.play_at(1, 1.0)
        player.set_part(LEAD_VOICE)
        made = player.stream.what
        assert player.sound is player.stream and player.stream.position == 1.0 and made.only == LEAD_VOICE and player.playing
        assert made.desk.sliders == Sliders(alone=frozenset({LEAD_VOICE})) and player.heard_part(1) == LEAD_VOICE
        mixer.choose("Sing along")
        assert player.part == "mix" and player.stream.what != made and player.stream.what.desk is mixer.desk
        player.set_part(LEAD_VOICE)
        assert player.stream.what == made

    def test_a_song_without_them_plays_whole(self, player, mixer):
        player.set_part(LEAD_VOICE)
        for song in (2, 3):
            player.play_at(song, 0.0)
            assert player.heard_part(song) == "" and player.sound is player.file and player.file.what == f"{song}.wav"

    def test_once_they_are_found_the_mix_is_begun_anew(self, player, mixer, store, state):
        x, sounds = save_before(store, 1)
        state.project.parts = store
        mixer.choose("Sing the lead")
        player.play_at(1, 1.0)
        before = player.stream.what
        store.add_voices(1, [sounds[[6, 3]]], x.shape[1])
        state.libraryChanged.emit()
        assert player.stream.what != before and player.stream.position == 1.0 and player.playing


class TestTheBar:
    @pytest.fixture
    def part(self, state, player, mixer):
        from hz441.gui.transport import Transport

        bar = Transport(state, player)
        yield bar.part
        bar.close()

    def listed(self, part):
        return [part.itemText(i) for i in range(part.count())]

    def test_they_stand_in_under_the_voice(self, part, state):
        state.set_focus(1)
        assert self.listed(part) == ["Whole song", "My mix", "Voice", "    Lead voice", "    Backing voices", "The rest", "    Piano",
                                     "    What is left", "Bass", "Drums"]
        assert "the lead or the backing voices" in part.toolTip()
        state.set_focus(2)
        assert self.listed(part) == ["Whole song", "My mix", "Voice", "The rest", "    Piano", "    What is left", "Bass", "Drums"]
        assert "backing" not in part.toolTip()
        state.set_focus(1)                      # the same instruments, and other voices
        assert "    Backing voices" in self.listed(part)

    def test_chosen(self, part, state, player):
        state.set_focus(1)
        for name in (BACKING, LEAD_VOICE):
            part.setCurrentIndex(part.findData(name))
            part.activated.emit(part.currentIndex())
            assert player.part == name == part.currentData()


class TestTheMixer:
    @pytest.fixture
    def panel(self, app, mixer):
        from hz441.gui.mixer_panel import MixerPanel

        panel = MixerPanel(mixer)
        panel.resize(480, 500)
        panel.show()
        app.processEvents()
        yield panel
        panel.close()

    def inset(self, panel, name):
        return panel.rows.rows[name].name.layout().contentsMargins().left()

    def test_its_rows(self, panel, state):
        state.set_focus(1)
        assert panel.rows.names == SONG_ROWS
        assert [self.inset(panel, name) > 0 for name in SONG_ROWS] == [False, True, True, False, True, True, False, False]
        rows = panel.rows.rows
        assert rows[LEAD_VOICE].text.text() == "Lead voice" and "both the lead" in rows[LEAD_VOICE].text.toolTip().replace("are ", "")
        assert "behind the lead" in rows[BACKING].text.toolTip() and "everybody who sings" in rows["voice"].fader.toolTip()
        state.set_focus(2)
        assert panel.rows.names == ("voice", "rest", "piano", "left", "bass", "drums")

    def test_sing_the_lead(self, app, panel, state, mixer, player):
        """The others go on. Where there are none, it is the voice that is off."""
        state.set_focus(1)
        panel.choice.chosen.emit("Sing the lead")
        assert player.part == "mix"

        def off():
            return [name for name in panel.rows.names if panel.rows.rows[name].value.text() == "off"]

        assert off() == [LEAD_VOICE]
        click(panel.rows.rows[BACKING].off)                     # by hand: a mix of one's own, from there
        assert off() == ["voice", LEAD_VOICE, BACKING] and mixer.own == Sliders(off=frozenset(SINGERS))
        mixer.choose("Sing the lead")
        state.set_focus(2)
        assert off() == ["voice"]

    def test_how_much_is_heard_of_each(self, mixer):
        names = ("drums", "bass", *SINGERS, "piano", "left")
        assert mixer.gains("voice", names, SONG_ROWS)[0] == [0, 0, 1, 1, 0, 0] and mixer.gains(BACKING, names, SONG_ROWS)[0] == [0, 0, 0, 1, 0, 0]
        assert mixer.gains(LEAD_VOICE, names, SONG_ROWS)[0] == [0, 0, 1, 0, 0, 0] and mixer.gains("rest", names, SONG_ROWS)[0] == [0, 0, 0, 0, 1, 1]
        assert mixer.gains("", names, SONG_ROWS)[0] == [1] * 6
        mixer.desk.sliders = replace(MIXES["Sing the lead"])
        assert mixer.gains("mix", names, SONG_ROWS)[0] == [1, 1, 0, 1, 1, 1]

    def test_a_file_that_is_gone(self, mixer, separated):
        file = separated.sound(1, "voice")
        file.rename(file.with_suffix(".away"))
        try:
            assert mixer.recipe(1) is None and mixer.recipe(1, LEAD_VOICE) is None
        finally:
            file.with_suffix(".away").rename(file)
        assert mixer.recipe(1) is not None and mixer.recipe(1, LEAD_VOICE) is not None

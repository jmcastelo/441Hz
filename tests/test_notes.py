"""The notes that Dettato hears in the separated parts (M56): from the network's answers to notes, in tune, which of them count, how they
are kept, over many songs, and the dialog that asks for them. What new songs get of it is in `test_new_songs.py`."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import wait
from hz441.collection import READ
from hz441.notes import dettato, rules
from hz441.notes.models import DETTATO
from hz441.parts import engines
from hz441.parts.pair import LEFT
from hz441.parts.run import Outcome, Runner, probe
from hz441.parts.store import PartsStore
from kept import save_parts

CARD = Runner(engines.CARD, "A card", sys.executable)
A = 69 - dettato.LOWEST         # the key of A 440


def tone(hertz=440.0, seconds=3.0, loud=0.1) -> np.ndarray:
    t = np.arange(round(seconds * dettato.SAMPLE_RATE)) / dettato.SAMPLE_RATE
    return (loud * sum(np.sin(2 * np.pi * hertz * h * t) / h for h in range(1, 5))).astype(np.float32)


def test_the_file_is_pinned():
    assert DETTATO.url.startswith("https://") and "/main/" not in DETTATO.url and len(DETTATO.sha256) == 64
    assert DETTATO.size == 61_227_952 and "Apache" in DETTATO.about


def test_it_loads_numpy_alone():
    """What runs in the other Python, which has PyTorch and little else, and what the program loads when it starts."""
    import hz441

    code = (f"import sys, types; p = types.ModuleType('hz441'); p.__path__ = {hz441.__path__!r}; sys.modules['hz441'] = p; "
            "import hz441.notes.dettato, hz441.notes.song, hz441.notes.rules, hz441.notes.run; "
            "print(*sorted({m.split('.')[0] for m in sys.modules} & {'torch', 'scipy', 'librosa', 'soxr', 'numba', 'PySide6'}))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL)
    assert out.stdout.strip() == ""


@pytest.mark.parametrize("card, soxr, runs", [("A card", True, True), (None, True, False), ("A card", False, False)])
def test_it_needs_a_card_and_soxr(card, soxr, runs, monkeypatch):
    """Without soxr every part that is out of tune would fail, one song after the other."""
    monkeypatch.setattr(dettato, "card_name", lambda: card)
    monkeypatch.setattr(dettato, "find_spec", lambda name: object() if soxr or name != "soxr" else None)
    assert [(e.kind, e.label) for e in dettato.available()] == ([("card", "A card")] if runs else [])


def test_the_worker_says_what_it_can_run():
    """The real one, in this Python: by its own look, not by that of the chords."""
    assert [r.kind for r in probe(what="notes")] == [e.kind for e in dettato.available()]


# --- from the answers to notes -----------------------------------------------------------------------

class TestDecoded:
    """Made-up answers: `note(from, to)` sounds in these frames, of 20 ms."""

    @pytest.fixture
    def chances(self):
        return np.zeros((6, 100, dettato.KEYS), np.float32)

    @staticmethod
    def note(chances, start, end, key=A, sure=0.9, ends=0.0, voice=0) -> None:
        chances[3 * voice, start, key] = sure
        chances[3 * voice + 1, start:end, key] = 0.9
        if ends:
            chances[3 * voice + 2, end, key] = ends

    @staticmethod
    def times(chances) -> list:
        """The starts and ends, in frames."""
        return (dettato.decoded(chances)[:, :2] * 50).round(2).tolist()

    def test_nothing(self, chances):
        assert dettato.decoded(chances).shape == (0, 4)

    def test_a_note(self, chances):
        self.note(chances, 10, 30, ends=0.8)
        assert dettato.decoded(chances) == pytest.approx(np.array([[0.2, 0.6, 69, 0.9]]))

    def test_it_ends_where_it_is_quiet(self, chances):
        """For two frames: one alone is no end. Half a frame before, as it still sounded in the frame before that."""
        self.note(chances, 10, 30)
        chances[1, 20, A] = 0.1
        assert self.times(chances) == [[10, 29.5]]

    def test_an_end_that_is_not_sure_is_none(self, chances):
        self.note(chances, 10, 40)
        chances[2, 30, A] = 0.29
        assert self.times(chances) == [[10, 39.5]]

    def test_an_end_after_the_quiet_is_of_no_use(self, chances):
        self.note(chances, 10, 20)
        chances[2, 50, A] = 0.9
        assert self.times(chances) == [[10, 19.5]]

    def test_an_end_right_after_the_start_is_of_another(self, chances):
        self.note(chances, 10, 40)
        chances[2, 11, A] = 0.9
        assert self.times(chances) == [[10, 39.5]]

    def test_the_same_key_again(self, chances):
        self.note(chances, 10, 30), self.note(chances, 30, 50)
        assert self.times(chances) == [[10, 30], [30, 49.5]]

    def test_the_music_ends(self, chances):
        self.note(chances, 90, 100)
        assert self.times(chances) == [[90, 99.5]]

    def test_none_is_shorter_than_a_frame(self, chances):
        self.note(chances, 10, 11)
        assert self.times(chances) == [[10, 11]]

    def test_starts_that_are_too_near(self, chances):
        """Of two within 60 ms the likelier, whichever comes first."""
        self.note(chances, 10, 20, sure=0.5), self.note(chances, 13, 20, sure=0.8)
        self.note(chances, 50, 60, sure=0.8), self.note(chances, 53, 60, sure=0.5)
        self.note(chances, 70, 90), self.note(chances, 74, 90)
        assert self.times(chances) == [[13, 19.5], [50, 59.5], [70, 74], [74, 89.5]]

    def test_a_row_of_starts_that_are_too_near(self, chances):
        """The one in the middle takes the others with it; one that has gone takes none."""
        for at, sure in ((10, 0.5), (13, 0.8), (16, 0.6), (19, 0.7)):
            chances[0, at, A] = sure
        chances[1, 10:30, A] = 0.9
        assert [a for a, _ in self.times(chances)] == [13, 19]

    def test_a_start_between_two_frames(self, chances):
        """A third of a frame later, by what its neighbours say."""
        self.note(chances, 10, 30)
        chances[0, [9, 11], A] = 0.6, 0.8
        assert self.times(chances)[0][0] == pytest.approx(10.33, abs=0.01)

    def test_an_end_between_two_frames(self, chances):
        """The same for the end, and for one where the key is struck again."""
        self.note(chances, 10, 30, ends=0.9), self.note(chances, 50, 70), self.note(chances, 70, 90)
        chances[2, [29, 31], A] = chances[0, [69, 71], A] = 0.6, 0.8
        assert [end for _, end in self.times(chances)] == pytest.approx([30.33, 70.33, 89.5], abs=0.01)

    def test_none_starts_before_the_music(self, chances):
        """What was sounding when the record began."""
        self.note(chances, 0, 30)
        assert self.times(chances) == [[0, 29.5]]

    def test_a_flat_top_is_one_start(self, chances):
        self.note(chances, 10, 30)
        chances[0, 11, A] = 0.9
        assert len(self.times(chances)) == 1

    @pytest.mark.parametrize("sure, voices", [(0.24, 0), (0.28, 1), (0.31, 2)])
    def test_how_likely_a_start_has_to_be(self, chances, sure, voices):
        """More for the second voice on a key than for the first."""
        self.note(chances, 10, 30, sure=sure), self.note(chances, 50, 70, sure=sure, voice=1)
        assert len(self.times(chances)) == voices

    def test_two_voices_on_a_key(self, chances):
        """The second is struck while the first sounds, and neither ends the other."""
        self.note(chances, 10, 60), self.note(chances, 30, 80, voice=1)
        assert self.times(chances) == [[10, 59.5], [30, 79.5]]

    def test_their_order(self, chances):
        self.note(chances, 40, 60, key=3), self.note(chances, 10, 60, key=50), self.note(chances, 10, 60, key=87)
        assert dettato.decoded(chances)[:, 2].tolist() == [71, 108, 24]


# --- in tune ---------------------------------------------------------------------------------------------

def raised(cents: float, hertz=440.0) -> np.ndarray:
    return tone(hertz * 2 ** (cents / 1200))


NOISE = np.random.default_rng(1).normal(0, 0.1, 48000).astype(np.float32)


class TestInTune:
    @pytest.mark.parametrize("cents", [-40, -12, 0, 25, 40])
    def test_how_far_off(self, cents):
        off, clearly = dettato.tuning(raised(cents, 220.0))
        assert off == pytest.approx(cents, abs=0.5) and clearly > 0.8

    @pytest.mark.parametrize("sound", [np.zeros(0, np.float32), np.zeros(5000, np.float32), np.zeros(48000, np.float32)])
    def test_no_sound(self, sound):
        assert dettato.tuning(sound) == (0, 0)

    def test_noise_has_none(self):
        assert dettato.tuning(NOISE)[1] < dettato.SURE

    @pytest.mark.parametrize("cents", [-30, 30])
    def test_it_is_brought_in_tune(self, cents):
        """A sound that is too high goes slower, and lasts longer."""
        sound = raised(cents)
        out, faster = dettato.in_tune(sound)
        assert faster == pytest.approx(2 ** (-cents / 1200), abs=1e-3) and len(out) == pytest.approx(len(sound) / faster, abs=2)
        assert abs(dettato.tuning(out)[0]) < 2 and out.dtype == np.float32

    def test_a_little_is_left(self):
        sound = raised(6)
        out, faster = dettato.in_tune(sound, 30.0)              # (and the part tells better than the song)
        assert out is sound and faster == 1

    @pytest.mark.parametrize("song, cents", [(None, -45), (52.0, 55), (-52.0, -45)])
    def test_the_song_says_which_semitone(self, song, cents):
        """55 cents sharp is 45 flat of the next note."""
        assert 1200 * np.log2(dettato.in_tune(raised(55), song)[1]) == pytest.approx(-cents, abs=2)

    def test_what_cannot_be_told_goes_by_the_song(self):
        assert dettato.in_tune(NOISE)[1] == 1 and 1200 * np.log2(dettato.in_tune(NOISE, 25.0)[1]) == pytest.approx(-25)


# --- the windows ---------------------------------------------------------------------------------------------

class TestWindows:
    SECOND = dettato.SAMPLE_RATE

    def starts(self, seconds, *there) -> list[float]:
        """In seconds, for a sound that is there in these."""
        sounds = np.zeros(10 * seconds, bool)
        for a, b in there:
            sounds[10 * a:10 * b] = True
        return [a / self.SECOND for a in dettato.windows(seconds * self.SECOND, sounds, self.SECOND // 10)]

    def test_all_of_it(self):
        assert self.starts(20, (0, 20)) == [-4, 0, 4, 8, 12, 16]

    def test_what_sounds(self):
        """8 s from every fourth second on; those that only touch it are left."""
        assert self.starts(40, (13, 14)) == [8, 12] and self.starts(40, (12, 13)) == [8, 12]
        assert self.starts(40, (0, 1), (39, 40)) == [-4, 0, 32, 36]

    def test_silence(self):
        assert self.starts(20) == []

    def test_no_sound_at_all(self):
        assert dettato.windows(0, np.zeros(0, bool), 1600) == []


class TestNotesOfAPart:
    @pytest.fixture
    def network(self):
        """Without PyTorch: a note begins at every fourth second and lasts one."""
        net = object.__new__(dettato.Dettato)

        def chances(signal, starts):
            net.asked = starts
            out = np.zeros((6, len(signal) // dettato.FRAME, dettato.KEYS))
            for at in range(0, out.shape[1], 200):
                out[0, at, A], out[1, at:at + 50, A] = 0.9, 0.9
            return out

        net.chances = chances
        return net

    def test_on_the_clock_of_the_record(self, network):
        """It hears a sound that has been made slower."""
        notes = network.notes(np.zeros(12 * dettato.SAMPLE_RATE, np.float32), 0.98)
        assert notes[:, 0] == pytest.approx([0, 3.92, 7.84]) and notes[0, 1] == pytest.approx(0.99 * 0.98) and set(notes[:, 2]) == {69}

    def test_where_the_part_is_silent(self, network):
        """It is not looked at, nor are the notes at the edges kept. A tenth of a second more counts on either side."""
        sounds = np.zeros(120, bool)
        sounds[[39, 90]] = True             # just before the second note, and just after the last
        notes = network.notes(np.zeros(12 * dettato.SAMPLE_RATE, np.float32), 1.0, sounds)
        assert notes[:, 0].tolist() == [4, 8] and network.asked == [a * dettato.SAMPLE_RATE for a in (-4, 0, 4, 8)]
        sounds[[39, 90]], sounds[[38, 91]] = False, True
        assert len(network.notes(np.zeros(12 * dettato.SAMPLE_RATE, np.float32), 1.0, sounds)) == 0

    def test_silence_in_the_time_of_what_it_hears(self, network):
        """The steps are those of the record, and the windows those of the sound that was made slower, twice as long here."""
        sounds = np.zeros(120, bool)
        sounds[100:] = True                 # from 10 s on, which is 20 s in it
        network.notes(np.zeros(24 * dettato.SAMPLE_RATE, np.float32), 0.5, sounds)
        assert network.asked == [a * dettato.SAMPLE_RATE for a in (16, 20)]


# --- the network ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("device, too_large, runs", [("cuda", False, ["float16"]), ("cuda", True, ["float16", "full"]), ("cpu", False, ["full"])])
def test_precision(device, too_large, runs):
    """Half precision only on a card, never bfloat16, and what does not fit in it is done again in full. (Needs no PyTorch.)"""
    from contextlib import contextmanager
    from types import SimpleNamespace

    now, done = ["full"], []

    @contextmanager
    def autocast(kind, dtype):
        assert kind == "cuda"
        now[0] = dtype
        yield
        now[0] = "full"

    def network(sound):
        done.append(now[0])
        return np.array([np.inf if too_large and now[0] == "float16" else 1.0])

    net = object.__new__(dettato.Dettato)
    net._torch, net._device, net._net = SimpleNamespace(autocast=autocast, float16="float16", isfinite=np.isfinite), SimpleNamespace(type=device), network
    assert net._run(None).tolist() == [1.0] and done == runs


def test_windows_agree_with_the_whole(monkeypatch):
    """Made-up weights: an answer for each frame and key, and nothing where no window was asked for."""
    torch = pytest.importorskip("torch")
    from hz441.notes import dettato_model as model

    torch.manual_seed(0)
    saved = {name: w.numpy() for name, w in model.Dettato().state_dict().items()}
    monkeypatch.setattr(dettato, "read_safetensors", lambda path: (saved, {}))
    net = dettato.Dettato("made up", "cpu")
    x = np.random.default_rng(0).normal(0, 0.1, 10 * dettato.SAMPLE_RATE + 5).astype(np.float32)
    seconds = dettato.SAMPLE_RATE
    y = net.chances(x, [-4 * seconds, 0, 4 * seconds])
    assert y.shape == (6, 501, dettato.KEYS) and 0 < y.min() and y.max() < 1
    first = net.chances(x, [-4 * seconds])
    assert (first[:, :200] > 0).all() and not first[:, 200:].any() and np.allclose(first[:, 0], y[:, 0], atol=0.2)


# --- which notes count ------------------------------------------------------------------------------------------------

def rows(*notes, later=0.0) -> np.ndarray:
    return np.array(notes, float).reshape(-1, 4) + (later, later, 0, 0)


class TestRules:
    def test_where_a_part_sounds(self):
        """Not where it lies 40 dB under the song where that is loud, whatever the song does there."""
        song = np.r_[np.ones(20), np.full(80, 1e-6)]
        part = np.full(100, 0.9e-4)
        part[[3, 90]] = 1.1e-4
        assert np.flatnonzero(rules.sounds(part, song)).tolist() == [3, 90]

    def test_silence(self):
        assert not rules.sounds(np.zeros(5), np.zeros(5)).any()

    def test_one_at_a_time(self):
        """Of those that sound together the surest; those that follow one another stay, also if they overlap a little."""
        notes = rows([0, 1, 60, 0.9], [0.1, 0.9, 72, 0.5], [0.9, 2, 62, 0.8], [2, 3, 64, 0.4], later=10)
        assert rules.one_at_a_time(notes)[:, 2].tolist() == [60, 62, 64]

    def test_a_short_one_within_a_long_one(self):
        """Half of the shorter one's time counts, whichever of the two is surer."""
        for sure in (0.4, 0.95):
            assert len(rules.one_at_a_time(rows([0, 9, 60, 0.9], [4, 5, 67, sure], later=10))) == 1

    def test_groups_that_sound_together(self):
        """In whatever order they come; notes that only touch are apart, and one inside a long one belongs to it, as what follows does."""
        notes = rows([5, 6, 60, 0.9], [0, 4, 60, 0.9], [1, 2, 64, 0.9], [3, 4.5, 67, 0.9], [4.5, 5, 60, 0.9])
        assert [g.tolist() for g in rules._overlapping(notes)] == [[1, 2, 3]] and rules._overlapping(rows()) == []

    def test_what_has_gone_takes_none_with_it(self):
        notes = rows([0, 2, 60, 0.9], [1, 4, 65, 0.8], [3, 5, 67, 0.7])
        assert rules.one_at_a_time(notes)[:, 2].tolist() == [60, 65, 67]
        assert rules.one_at_a_time(rows([0, 2, 60, 0.9], [0.5, 4, 65, 0.8], [3, 4, 67, 0.7]))[:, 2].tolist() == [60, 67]

    def test_the_lowest(self):
        """Of those that start together; and no overtone of the one that sounds."""
        notes = rows([0, 1, 40, 0.5], [0.02, 1, 47, 0.9], [0.5, 1, 59, 0.9], [1, 2, 43, 0.5], later=10)
        assert rules.lowest(notes) == pytest.approx(rows([0, 1, 40, 0.5], [1, 2, 43, 0.5], later=10))

    def test_the_next_ends_it(self):
        """A note that is no overtone, though the one before goes on."""
        line = rules.lowest(rows([0, 3, 40, 0.5], [1, 2, 45, 0.5]))
        assert line[:, :3].tolist() == [[0, 1, 40], [1, 2, 45]]

    def test_an_octave_later_is_a_note(self):
        """If the one below has all but ended."""
        assert len(rules.lowest(rows([0, 1.02, 40, 0.5], [1, 2, 52, 0.5]))) == 2

    def test_the_notes_that_came_are_as_they_were(self):
        notes = rows([0, 3, 40, 0.5], [1, 2, 45, 0.5])
        rules.lowest(notes), rules.in_octave(notes, np.full(3, 28.0), np.arange(4.0))
        assert notes[:, :3].tolist() == [[0, 3, 40], [1, 2, 45]]

    def test_the_octave_of_our_own_line(self):
        """By most of the notes around, not by each; none that it knows nothing of is moved."""
        edges = np.arange(61.0)
        line = np.full(60, np.nan)
        line[:20], line[3], line[50:] = 40, 52, 33
        notes = rows(*([t, t + 1, 52, 0.5] for t in range(20)), [35, 36, 52, 0.5], [55, 56, 21, 0.5])
        assert rules.in_octave(notes, line, edges)[:, 2].tolist() == [40] * 20 + [52, 33]

    def test_how_long_they_agree_is_what_counts(self):
        """And of as much for each, the octave in which the network heard it."""
        edges = np.array([0.0, 0.9, 1.0, 2.0])
        assert rules.in_octave(rows([0, 2, 40, 0.5]), np.array([40, 28, np.nan]), edges)[0, 2] == 40
        assert rules.in_octave(rows([0, 2, 40, 0.5]), np.array([40, 28, 28]), edges)[0, 2] == 28
        assert rules.in_octave(rows([0, 1, 40, 0.5]), np.array([40, 28]), np.array([0, 0.5, 1]))[0, 2] == 40

    def test_as_much_for_each_but_for_the_rounding(self):
        """0.3 + 0.2 + 0.1 is less than 0.1 + 0.2 + 0.3, for a computer."""
        edges = np.cumsum([0, 0.3, 0.1, 0.2, 0.2, 0.1, 0.3])
        notes = rows([edges[0], edges[2], 40, 0.5], [edges[2], edges[4], 40, 0.5], [edges[4], edges[6], 40, 0.5])
        for line in ([40, 28, 40, 28, 40, 28], [28, 40, 28, 40, 28, 40]):
            assert rules.in_octave(notes, np.array(line), edges)[:, 2].tolist() == [40] * 3

    def test_no_notes(self):
        nothing = rows()
        for out in (rules.one_at_a_time(nothing), rules.lowest(nothing), rules.in_octave(nothing, np.zeros(3), np.arange(4.0))):
            assert out.shape == (0, 4)

    def test_by_part(self):
        """A voice, a bass with and without a line of ours, and any other."""
        notes = rows([0, 1, 45, 0.5], [0, 1, 52, 0.9], [0, 1, 40, 0.29])
        assert rules.that_count("piano", notes)[:, 2].tolist() == [45, 52]
        assert rules.that_count("voice", notes)[:, 2].tolist() == rules.that_count("lead voice", notes)[:, 2].tolist() == [52]
        assert rules.that_count("backing voices", notes)[:, 2].tolist() == [45, 52]
        assert rules.that_count("bass", notes)[:, 2].tolist() == [45]
        assert rules.that_count("bass", notes, np.array([33.0]), np.array([0.0, 1.0]))[:, 2].tolist() == [33]


# --- how they are kept --------------------------------------------------------------------------------------------------

@pytest.fixture
def store(tmp_path):
    """Song 1 separated into parts, of 4 s; the voice is silent. Song 2 with two instruments and what is left."""
    s = PartsStore(tmp_path / "data")
    x = np.random.default_rng(0).normal(0, 0.1, (2, 4 * 44100)).astype(np.float32)
    parts = np.stack([x, x / 2, x / 3, np.zeros_like(x)])
    save_parts(s, 1, parts, x)
    save_parts(s, 2, np.concatenate([parts, np.stack([x / 6] * 3)]), x, instruments=("piano", "organ", LEFT))
    return s


class TestStore:
    NOTES = rows([0.5, 1.25, 60, 0.31], [0.5, 0.52, 64, 1.0], [700.13, 701, 108, 0.25])

    def test_round_trip(self, store):
        store.save_played(1, {"bass": self.NOTES, "voice": rows()})
        assert store.played(1, "bass") == pytest.approx(self.NOTES) and store.played(1, "voice").shape == (0, 4)
        assert store.played(1, "piano") is None and store.played(2, "bass") is None and store.with_played() == {1}
        several = store.all_played(1, ("bass", "piano", "voice"))
        assert list(several) == ["bass", "voice"] and several["bass"] == pytest.approx(self.NOTES) and store.all_played(2, ("bass",)) == {}

    def test_they_are_small(self, store):
        """A song of 4 minutes with ten notes a second in each of six parts."""
        rng = np.random.default_rng(0)
        start = np.sort(rng.uniform(0, 240, 2400))
        notes = np.column_stack((start, start + rng.exponential(0.3, 2400), rng.normal(60, 8, 2400).round(), rng.uniform(0.25, 1, 2400)))
        store.save_played(1, {f"part {i}": notes for i in range(6)})
        assert (store.path(1) / "played-1.npz").stat().st_size < 5.5 * 6 * 2400

    def test_a_song_that_is_not_separated(self, store):
        with pytest.raises(OSError):
            store.save_played(9, {"bass": self.NOTES})
        assert store.with_played() == set()

    def test_damaged(self, store):
        (store.path(1) / "played-1.npz").write_bytes(b"PK nothing")
        assert store.played(1, "bass") is None and store.all_played(1, ("bass",)) == {}

    def test_a_failure_leaves_what_was(self, store, monkeypatch):
        store.save_played(1, {"bass": self.NOTES})
        monkeypatch.setattr(np, "savez_compressed", lambda path, **_: (Path(path).write_bytes(b"half"), 1 / 0))
        with pytest.raises(ZeroDivisionError):
            store.save_played(1, {"bass": rows()})
        assert len(store.played(1, "bass")) == 3 and not list(store.path(1).glob("*.tmp*"))

    def test_they_go_with_the_parts(self, store):
        """Other parts have other notes."""
        x = np.zeros((2, 4000), np.float32)
        store.save_played(1, {"bass": self.NOTES}), store.save_played(2, {"bass": self.NOTES})
        store.save(1, [np.stack([x] * 4)], x, {})
        assert store.with_played() == {2} and store.exists(1)
        store.delete(2)
        assert store.with_played() == set()


# --- a song, and many ------------------------------------------------------------------------------------------------------

class Network:
    """In place of Dettato: each part has one note, as long as the part, and it is remembered what it was given."""

    name = "made up"

    def __init__(self, weights=None, device="cuda"):
        self.given = []

    def notes(self, signal, faster, sounds, step):
        self.given.append((len(signal), faster, int(sounds.sum()), len(sounds), step))
        return rows([0, len(signal) * faster / dettato.SAMPLE_RATE, 60, 0.9])


class TestSong:
    @pytest.fixture
    def songs(self, store, monkeypatch):
        from hz441.notes.song import SongReader

        monkeypatch.setattr(dettato, "Dettato", Network)
        return SongReader("weights", store)

    def test_its_parts(self, songs, store):
        """Not the drums, which have hits; a part that is silent has no notes, and is not listened to."""
        seen = []
        songs.read(1, progress=lambda *at: seen.append(at))
        assert [store.played(1, p) is None for p in ("drums", "bass", "rest", "voice")] == [True, False, False, False]
        assert len(store.played(1, "voice")) == 0 and store.played(1, "bass").tolist() == [[0, 4, 60, 0.9]]
        assert songs.network.given == [(64000, 1.0, 40, 40, 1600)] * 2 and seen == [(0, 3), (1, 3), (2, 3), (3, 3)]

    def test_its_instruments(self, songs, store):
        """Not what is left of the rest."""
        songs.read(2)
        with np.load(store.path(2) / "played-1.npz") as data:
            assert sorted(data) == ["bass", "organ", "piano", "rest", "voice"]
        assert len(songs.network.given) == 4

    def test_how_it_is_tuned(self, songs):
        """This is noise, so the song says it: 50 cents."""
        songs.read(1, 50.0)
        assert songs.network.given[0][1] == pytest.approx(2 ** (-50 / 1200))

    def test_stopped(self, songs, store):
        def stop(done, total):
            if done == 1:
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            songs.read(1, progress=stop)
        assert store.with_played() == set()


MADE_UP = """
import sys, types
import numpy as np
package = types.ModuleType("hz441"); package.__path__ = [{folder!r}]; sys.modules["hz441"] = package
from hz441.notes import dettato
from hz441.parts import models, worker

class Network:
    name = "made up"
    def __init__(self, weights, device): assert weights == {models!r} and device == "cuda"
    def notes(self, signal, faster, sounds, step): return np.array([[0, 1, 60, faster]])

dettato.Dettato, models.checked = Network, lambda file, folder: folder
worker.main()
"""


@pytest.mark.slow("two processes")
def test_many_songs(tmp_path, store):
    """In processes, which are told how each song is tuned. Song 3 has not been separated."""
    import hz441
    from hz441.notes.run import STAGE, hear_notes

    script, seen = tmp_path / "worker.py", []
    script.write_text(MADE_UP.format(folder=str(Path(hz441.__file__).parent), models=str(tmp_path)))
    out = hear_notes([(1, "a"), (3, "c"), (2, "b")], tmp_path / "data", CARD, tmp_path, {2: 40.0}, lambda *a: seen.append(a), worker=script)
    assert sorted(out.done) == [1, 2] and [t for t, _ in out.failed] == [3] and seen[-1] == (STAGE, 3, 3)
    assert store.played(1, "bass")[0, 3] == 1 and store.played(2, "piano")[0, 3] == pytest.approx(2 ** (-40 / 1200), abs=0.005)


def test_no_songs(tmp_path):
    from hz441.notes.run import hear_notes

    assert hear_notes([], tmp_path, CARD, tmp_path) == Outcome()


# --- in a project ------------------------------------------------------------------------------------------------------------

def separated(project, *songs) -> None:
    x = np.zeros((2, 4000), np.float32)
    for t in songs:
        save_parts(project.parts, t, np.stack([x] * 4), x)


def dettato_is_there(project) -> None:
    project.model_dir.mkdir(exist_ok=True)
    with open(project.model_dir / DETTATO.name, "wb") as f:
        f.truncate(DETTATO.size)


class TestProject:
    def test_a_library_from_before_the_notes(self, own, tmp_path):
        """Its songs do not wait for them; those that join it from now on do."""
        from hz441.collection import NOTES
        from hz441.library import Library

        a, *_ = own.analysed_ids()
        with own.library.db as db:
            for trigger in ("joins_new_notes", "joins_later_notes"):
                db.execute(f"DROP TRIGGER {trigger}")
            db.execute("DELETE FROM joined")
        library = Library(own.data_dir)
        assert library.joined(NOTES) == []
        library.choose([a], False), library.choose([a])
        new = library.add_song(str(tmp_path / "new.flac"), {"title": "New", "artist": None, "album": None, "genre": None, "year": None,
                                                            "duration": 9.0}, chosen=True)
        assert library.joined(NOTES) == [a, new]
        library.close()

    def test_which_lack_them(self, own):
        a, b, c, *_ = own.analysed_ids()
        assert own.notes_unheard([a, b, c]) == [] and own.collection().can([a, b, c])[READ] == []
        separated(own, a, b)
        own.parts.save_played(a, {"bass": rows()})
        assert own.notes_unheard([a, b, c]) == [b] == own.collection().can([a, b, c])[READ][0:1] and own.collection().notes == {a}
        own.choose([b], False)                          # one that is not in the library is not listened to
        assert own.collection().can([a, b, c])[READ] == []

    def test_the_file_of_the_song_is_not_needed(self, own):
        a, *_ = own.analysed_ids()
        separated(own, a)
        Path(own.tracks()[a].path).unlink()
        own.scan()
        assert own.collection().can([a])[READ] == [a] == own.notes_unheard([a])

    def test_what_is_heard(self, own, monkeypatch):
        """Dettato is fetched, and told how the songs are tuned, those that have been analysed."""
        a, b, c, *_ = own.analysed_ids()
        fetched, given = [], []
        monkeypatch.setattr(type(own), "_fetch", lambda self, file, progress: fetched.append(file))
        monkeypatch.setattr("hz441.project.hear_notes", lambda *args: (given.append(args), Outcome(done=[a, b]))[1])
        separated(own, a, b)
        own.store.path(b).unlink()
        assert own.hear_notes([a, b, c], CARD).done == [a, b] and fetched == [DETTATO]
        (songs, folder, runner, models, tunings, progress), = given
        assert [t for t, _ in songs] == [a, b] and (runner, models, progress) == (CARD, own.model_dir, None)
        assert tunings == {a: pytest.approx(100 * float(own.store.load(a).frame_song["tuning"]))}

    def test_most_of_the_library_has_them(self, own):
        from hz441.collection import NOTES

        ids = own.analysed_ids()
        own.library.seen_to(NOTES, ids)
        separated(own, *ids)
        assert NOTES not in own.usual_work()
        for t in ids[: (len(ids) + 1) // 2]:
            own.parts.save_played(t, {"bass": rows()})
        assert NOTES in own.usual_work()

    def test_the_network_goes_with_those_of_the_parts(self, own):
        dettato_is_there(own)
        assert own.networks() == {"parts": DETTATO.size}
        own.delete_networks("parts")
        assert own.networks() == {}


# --- the dialog ------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def app():
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    yield app
    QSettings().clear()


class TestDialog:
    @pytest.fixture
    def found(self, monkeypatch):
        """What it finds to run on."""
        found = [CARD]
        monkeypatch.setattr("hz441.gui.runners.look_for_runners", lambda python, what: (list(found), "") if what == "notes" else None)
        return found

    @pytest.fixture
    def ask(self, app, own, found):
        import shiboken6

        from hz441.gui.notes_dialog import NotesDialog

        ids = own.analysed_ids()
        separated(own, *ids[:2])
        opened = []

        def ask(songs=ids, **kw):
            opened.append(NotesDialog(own, songs, **kw))
            wait(app, lambda: not opened[-1].runs_on.looking)
            return opened[-1]

        ask.ids = ids
        yield ask
        for d in opened:
            shiboken6.delete(d)

    def test_accepted(self, ask, own):
        from hz441.gui import notes_dialog

        d = ask()
        assert d.songs.text() == f"2 of {len(ask.ids)} to read" and d.windowTitle() == "Read the notes" and d.message.isHidden()
        assert "61 MB from huggingface.co" in d.about.text() and "Apache" in d.about.text() and "not known yet" in d.estimate.text()
        dettato_is_there(own)
        assert notes_dialog.last_choice(own.model_dir) is None
        d.start.click()
        assert d.runner == CARD and d.track_ids == ask.ids[:2] and notes_dialog.last_choice(own.model_dir) == CARD
        (own.model_dir / DETTATO.name).unlink()
        assert notes_dialog.last_choice(own.model_dir) is None          # (it would have to be downloaded)

    def test_how_long_it_takes(self, ask, own):
        from hz441.gui import notes_dialog
        from hz441.gui.runners import music_of

        dettato_is_there(own)
        notes_dialog.remember_speed(CARD, 8000.0, 100.0)
        music = music_of(own.tracks(), ask.ids[:2])
        assert notes_dialog.cost(music, CARD) == (pytest.approx(music / 80), music * 160) and notes_dialog.cost(music, None)[0] is None
        d = ask()
        assert "listened to: about 1 s." in d.estimate.text() and "downloaded" not in d.about.text()

    def test_songs_that_lack_only_those_of_their_voices(self, ask, own, monkeypatch):
        """What has been read stays, and it does not take as long."""
        a, b = ask.ids[:2]
        monkeypatch.setattr(own.parts, "wholly_played", lambda: set())          # as if both had backing voices, found since
        own.parts.save_played(a, {})
        assert "(1 of the 2 songs lacking only the notes of the lead" in ask().estimate.text()
        own.parts.save_played(b, {})
        assert "(all lacking only the notes of the lead and of the backing voices: those read stay)" in ask().estimate.text()

    def test_no_card(self, ask, found):
        found.clear()
        d = ask()
        assert not d.start.isEnabled() and "PyTorch" in d.message.text() and not d.message.isHidden()

    def test_nothing_to_read(self, ask, own):
        for t in ask.ids[:2]:
            own.parts.save_played(t, {})
        d = ask()
        assert not d.start.isEnabled() and "already" in d.estimate.text()

    def test_no_room(self, ask, monkeypatch):
        from types import SimpleNamespace

        from hz441.gui import notes_dialog

        monkeypatch.setattr(notes_dialog.shutil, "disk_usage", lambda _: SimpleNamespace(free=1000))
        d = ask()
        assert not d.start.isEnabled() and "Not enough room" in d.estimate.text()

    def test_new_songs(self, ask):
        assert ask(new=True).windowTitle() == "Read the notes of the new songs"


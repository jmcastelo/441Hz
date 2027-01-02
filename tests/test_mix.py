"""The mix of a song (M53): the sliders, what is taken from the song and what from its parts, the limiter, the sound (no GUI)."""

import time
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from hz441 import mix as M
from hz441.audio import load_audio
from hz441.mix import AHEAD, GRID, LEAD, LONG, MIXES, RECORDED, SR, Desk, Leading, Limiter, Loudness, Sliders, SongMix
from hz441.mix import leading, players, rows, whose, write_mix
from hz441.parts.store import PartsStore
from hz441.parts.voices import BACKING, LEAD_VOICE

PLAYERS = ("drums", "bass", "voice", "piano", "trumpet", "left")
PITCH = dict(drums=4000.0, bass=80.0, voice=700.0, piano=1500.0, trumpet=2500.0, left=300.0)
SECONDS = 9.3                   # three stretches, the last not a whole one
FRAMES = round(SECONDS * SR)


def db(x):
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-20)


@pytest.fixture(scope="module")
def sounds():
    """{player: (frames, 2)}: tones far apart, so that who plays can be told, each going up and down in its own time."""
    t = np.arange(FRAMES) / SR
    out = {}
    for i, (name, f) in enumerate(PITCH.items()):
        y = 0.1 * np.sin(2 * np.pi * f * t) * (1 + 0.5 * np.sin(2 * np.pi * (0.3 + 0.1 * i) * t))
        out[name] = np.stack([y, 0.6 * y], axis=1).astype(np.float32)
    return out


@pytest.fixture(scope="module")
def store(tmp_path_factory, sounds):
    """Song 1 with its instruments, 2 with the four parts only, 3 has one channel: their parts are kept without loss, so that what
    is wrong is the mix's doing. 4 is as 1, its parts coded as they always are."""
    root = tmp_path_factory.mktemp("mix")
    store = PartsStore(root)
    rest = sum(sounds[p] for p in PLAYERS[3:])
    four = [sounds["drums"], sounds["bass"], rest, sounds["voice"]]
    song = sum(sounds.values())
    sf.write(root / "song.wav", song, SR, subtype="FLOAT")
    one = song.mean(axis=1)
    sf.write(root / "one.wav", one, SR, subtype="FLOAT")
    sf.write(root / "one.mp3", one, SR)
    sf.write(root / "hot.wav", 3 * song, SR, subtype="FLOAT")                   # over full scale, as many an MP3
    sf.write(root / "six.wav", np.repeat(song, 3, axis=1) * [1, 1, 1, 0.1, 0.5, 0.5], SR, subtype="FLOAT")
    sf.write(root / "fast.wav", song, 48000, subtype="FLOAT")                   # other samples a second: shorter, and higher
    for track_id in (1, 4):
        store.save(track_id, [np.stack([x.T for x in (*four, *(sounds[p] for p in PLAYERS[3:]))])], song.T, {}, ["piano", "trumpet", "left"])
    store.save(2, [np.stack([x.T for x in four])], song.T, {})
    store.save(3, [np.stack([np.stack([x.mean(axis=1)] * 2) for x in four])], np.stack([one, one]), {})
    for track_id, names in ((1, (*PLAYERS, "rest")), (2, ("drums", "bass", "voice", "rest")), (3, ("drums", "bass", "voice", "rest"))):
        for name in names:
            x = rest if name == "rest" else sounds[name]
            x = np.repeat(x.mean(axis=1, keepdims=True), 2, axis=1) if track_id == 3 else x
            sf.write(store.sound(track_id, name), x, SR, format="FLAC", subtype="PCM_24")
    return store, root


@pytest.fixture
def mixed(store):
    """mixed(track_id, sliders, file) → (its source, its desk)."""
    opened = []

    def of(track_id=1, sliders=None, file="song.wav"):
        desk = Desk(sliders)
        opened.append(SongMix.of(store[0], track_id, store[1] / file, desk).open())
        return opened[-1], desk

    yield of
    for source in opened:
        source.close()


def tone(x, name):
    """How loud a player is in this sound: 1 as in the song."""
    t = np.arange(len(x)) / SR
    return abs(np.mean(x[:, 0] * np.exp(-2j * np.pi * PITCH[name] * t)))


class TestTheSliders:
    @pytest.mark.parametrize("set_, heard", [
        (lambda s: s, dict(voice=1, piano=1, trumpet=1, bass=1)),
        (lambda s: s.moved("voice", 0.5).moved("piano", 9), dict(voice=0.5, piano=2, trumpet=1)),
        (lambda s: s.moved("rest", 0.5).moved("piano", 2), dict(voice=1, piano=1, trumpet=0.5)),     # the rest moves them all
        (lambda s: s.turned_off("voice"), dict(voice=0, piano=1)),
        (lambda s: s.turned_off("rest"), dict(voice=1, piano=0, trumpet=0)),
        (lambda s: s.left_alone("voice"), dict(voice=1, piano=0, bass=0)),
        (lambda s: s.left_alone("voice").left_alone("bass"), dict(voice=1, piano=0, bass=1)),
        (lambda s: s.left_alone("rest"), dict(voice=0, piano=1, trumpet=1)),
        (lambda s: s.left_alone("rest").turned_off("piano"), dict(voice=0, piano=0, trumpet=1)),
        (lambda s: s.turned_off("rest").left_alone("piano"), dict(voice=0, piano=1, trumpet=0)),
        (lambda s: s.turned_off("voice").left_alone("voice"), dict(voice=1, piano=0)),               # the last one holds
        (lambda s: s.left_alone("voice").turned_off("voice"), dict(voice=0, piano=1)),
        (lambda s: s.left_alone("voice").left_alone("voice", False), dict(voice=1, piano=1)),
        (lambda s: s.turned_off("voice").turned_off("voice", False), dict(voice=1, piano=1)),
        (lambda s: s.moved("voice", 0.5).left_alone("voice"), dict(voice=0.5, piano=0)),
    ])
    def test_what_is_heard(self, set_, heard):
        s = set_(Sliders())
        assert {name: s.gain(name) for name in heard} == heard

    def test_what_a_song_does_not_have_does_nothing_there(self):
        s = Sliders().moved("piano", 0.5).turned_off("trumpet").left_alone("organ")
        assert s.gain("voice") == 0
        assert s.among(["voice", "rest"]) == Sliders()
        assert s.among(["voice", "piano"]) == Sliders({"piano": 0.5})

    def test_whose_sound_adds_up_to_the_song(self):
        assert players(()) == ("drums", "bass", "voice", "rest")
        assert players(("left",)) == ("drums", "bass", "voice", "rest")         # nothing was found: the rest is what is left
        assert players(("piano", "left")) == ("drums", "bass", "voice", "piano", "left")

    def test_only_what_plays_has_a_slider(self):
        names = ("drums", "bass", "voice", "piano", "left")
        levels = np.ones((6, 2000))
        levels[2] = 1e-6                                                        # an instrumental: a trace of a voice
        levels[1, 40:] = 1e-6                                                   # a bass of four seconds
        assert rows(names, levels) == ("rest", "piano", "left", "bass", "drums")
        levels[1, 10:] = 1e-6                                                   # … of one: less than a hundredth of the song
        assert rows(names, levels) == ("rest", "piano", "left", "drums")
        assert rows(("drums", "bass", "voice", "rest"), np.ones((5, 100))) == ("voice", "rest", "bass", "drums")
        assert rows(names, np.zeros((6, 100))) == ()

    def test_whoever_leads_above_them_all(self):
        names, someone = ("drums", "bass", "voice", "piano", "left"), object()
        assert rows(names, np.ones((6, 100)), someone) == (LEAD, "voice", "rest", "piano", "left", "bass", "drums")
        assert rows(names, np.zeros((6, 100)), someone) == ()

    def test_whose_a_row_is(self):
        song = (LEAD, "voice", "rest", "piano", "left", "bass", "drums")
        assert whose("rest", song) == ("piano", "left") and whose("rest", ("voice", "rest")) == ("rest",)
        assert whose("piano", song) == ("piano",) and whose("voice", song) == ("voice",)
        assert whose(LEAD, song) == ("voice", "piano")                          # not what is left, nor who only has solos
        assert whose(LEAD, (LEAD, "rest", "left", "bass", "drums")) == ("bass", "drums")


class TestTheSliderOfWhoeverLeads:
    """On top of the player's own, while it leads."""

    @pytest.mark.parametrize("set_, leads, not_", [
        (lambda s: s, 1, 1),
        (lambda s: s.moved(LEAD, 2.0), 2, 1),
        (lambda s: s.moved(LEAD, 0.5).moved("rest", 0.5).moved("piano", 0.5), 0.125, 0.25),
        (lambda s: s.turned_off(LEAD), 0, 1),
        (lambda s: s.left_alone(LEAD), 1, 0),
        (lambda s: s.left_alone(LEAD).turned_off("piano"), 0, 0),
        (lambda s: s.turned_off("rest").left_alone(LEAD), 1, 0),                # alone, it is heard though the rest is off
        (lambda s: s.turned_off(LEAD).left_alone("piano"), 0, 1),
        (lambda s: s.left_alone(LEAD).left_alone("piano"), 1, 1),
        (lambda s: s.left_alone("voice").moved(LEAD, 2), 0, 0),
    ])
    def test_what_is_heard_of_the_piano(self, set_, leads, not_):
        assert (set_(Sliders()).gain("piano", True), set_(Sliders()).gain("piano")) == (leads, not_)

    def test_the_others_go_on(self):
        s = Sliders().turned_off(LEAD).moved("drums", 0.5)
        assert [s.gain(name, True) for name in ("voice", "bass", "drums")] == [0, 0, 0]         # in a solo of theirs too
        assert [s.gain(name) for name in ("voice", "bass", "drums")] == [1, 1, 0.5]


class TestTheReadyMadeMixes:
    SONG = (LEAD, "voice", "rest", "piano", "trumpet", "left", "bass", "drums")

    def heard(self, mix, rows=SONG):
        """How much of each, while it leads and while it does not."""
        here = MIXES[mix].among(rows)
        return {name: (here.gain(name, LEAD in rows), here.gain(name)) for name in ("voice", "piano", "bass", "drums")}

    def test_what_each_does(self):
        full, off = (1, 1), (0, 0)
        assert self.heard(RECORDED) == dict(voice=full, piano=full, bass=full, drums=full)
        assert self.heard("Sing along") == dict(voice=off, piano=full, bass=full, drums=full)
        assert self.heard("Sing the lead") == dict(voice=off, piano=full, bass=full, drums=full)           # (nobody sings behind the voice)
        assert self.heard("Without the drums") == dict(voice=full, piano=full, bass=full, drums=off)
        assert self.heard("Without the bass") == dict(voice=full, piano=full, bass=off, drums=full)
        assert self.heard("Take the solos") == dict.fromkeys(("voice", "piano", "bass", "drums"), (0, 1))
        assert self.heard("Bass and drums") == dict(voice=off, piano=off, bass=full, drums=full)
        for leads, not_ in self.heard("Soloist forward").values():
            assert 20 * np.log10([leads, not_]) == pytest.approx([3, -3], abs=0.03)

    def test_only_where_it_changes_something(self):
        def those(*rows):
            return {name for name, mix in MIXES.items() if mix.changes(rows)}

        assert those(*self.SONG) == set(MIXES) - {RECORDED}
        assert those("voice", "rest", "bass", "drums") == {"Sing along", "Sing the lead", "Without the drums", "Without the bass",
                                                           "Bass and drums"}
        assert those(LEAD, "rest", "piano") == {"Take the solos", "Soloist forward"}
        assert those("rest", "drums") == {"Without the drums", "Bass and drums"} and those("rest") == set()
        assert those("bass", "drums") == {"Without the drums", "Without the bass"}                              # nobody else is there

    def test_the_soloist_forward_leaves_a_song_without_one_alone(self):
        """Else it would only be softer."""
        assert self.heard("Soloist forward", ("voice", "rest", "bass", "drums"))["voice"] == (1, 1)

    def test_going_on_by_hand(self):
        s, without = MIXES["Soloist forward"], ("voice", "rest")
        assert s.by_hand(self.SONG) == Sliders(s.level) and s.by_hand(without) == Sliders()
        mine = Sliders().moved("voice", 0.5)
        assert mine.by_hand(without) is mine and MIXES["Sing along"].by_hand(without) == MIXES["Sing along"]


class TestASilentPartIsHeardAgain:
    """Its slider was moved: whatever kept it silent, it is heard, and nobody else is heard more or less than before."""

    ROWS = ("voice", "rest", "piano", "trumpet", "bass")
    HERE = ("voice", "piano", "trumpet", "bass")

    def heard(self, sliders):
        return {name for name in self.HERE if not sliders.among(self.ROWS).silent(name)}

    @pytest.mark.parametrize("part", ROWS)
    def test_whatever_was_set(self, part):
        """Each of the five rows as it is, off or alone, and an organ that is alone in another song: 486 ways."""
        for states in product(("", "off", "alone"), repeat=5):
            for organ in (set(), {"organ"}):
                off = frozenset(n for n, s in zip(self.ROWS, states) if s == "off")
                before = Sliders({"voice": 0.5}, off, frozenset({n for n, s in zip(self.ROWS, states) if s == "alone"} | organ))
                after, was = before.heard_again(part, self.ROWS), self.heard(before)
                now = self.heard(after)
                if part != "rest":
                    assert now == was | {part}, before
                elif was & {"piano", "trumpet"}:
                    assert after is before
                else:                               # those of its instruments that are not off themselves, or else both
                    assert now == was | ({"piano", "trumpet"} - off or {"piano", "trumpet"}), before
                assert after.level == before.level and organ <= after.alone
                assert now != was or after is before

    @pytest.mark.parametrize("part", (LEAD, *ROWS))
    def test_with_whoever_leads(self, part):
        """Each of the six rows as it is, off or alone, and each player while it leads and while it does not: 729 ways."""
        rows = (LEAD, *self.ROWS)

        def heard(sliders):
            return {(name, leads) for name in self.HERE for leads in (False, True) if not sliders.silent(name, leads)}

        its = {LEAD: [(name, True) for name in ("voice", "piano", "trumpet")], "rest": [("piano", False), ("trumpet", False)]}
        for states in product(("", "off", "alone"), repeat=6):
            before = Sliders(off=frozenset(n for n, s in zip(rows, states) if s == "off"),
                             alone=frozenset(n for n, s in zip(rows, states) if s == "alone"))
            after = before.heard_again(part, rows)
            was, now, mine = heard(before), heard(after), set(its.get(part, [(part, False)]))
            assert now & mine and now >= was, before                    # it is heard, and nobody less
            assert (after is before) == bool(was & mine) == (not before.quiet(part, rows))
            if part not in (LEAD, "rest"):
                assert {name for name, leads in now - was if not leads} <= {part}, before
            elif part == LEAD and any(not before.off & {name, *more} for name, *more in (["voice"], ["piano", "rest"], ["trumpet", "rest"])):
                assert all(leads for _name, leads in now - was), before     # (with none of them left, they are on again)

    def test_a_rest_without_instruments(self):
        rows = ("voice", "rest", "bass")
        assert Sliders(off=frozenset({"rest"})).heard_again("rest", rows) == Sliders()
        assert Sliders(alone=frozenset({"voice"})).heard_again("rest", rows).alone == {"voice", "rest"}


class TestKeptBetweenSessions:
    def test_what_was_written_is_read(self):
        s = Sliders().moved("voice", 0.25).moved(LEAD, 2).turned_off("bass").left_alone("low brass").left_alone("rest")
        assert Sliders.read(s.text()) == s and Sliders.read(Sliders().text()) == Sliders()

    @pytest.mark.parametrize("text", ["", "None", "[1]", "{}", '{"level": 3, "off": [], "alone": []}', '{"level": {"voice": "loud"}, "off": [], "alone": []}'])
    def test_anything_else_is_nothing(self, text):
        assert Sliders.read(text) == Sliders()

    def test_no_louder_than_can_be_set(self):
        assert Sliders.read('{"level": {"voice": 90, "bass": -1}, "off": [], "alone": []}').level == {"voice": 2.0, "bass": 0.0}


class TestHowLoudEachIsNow:
    """The voice begins after five of the ten seconds; the rest is a piano and what is left, one as loud as the other."""

    NAMES = ("drums", "bass", "voice", "piano", "left")
    FULL = [1.0] * 5

    @pytest.fixture
    def loudness(self):
        levels = np.tile([[0.1], [1e-9], [0.4], [0.2], [0.2], [1.0]], (1, 100))
        levels[2, :50] = 1e-9
        return Loudness(self.NAMES, levels)

    def test_its_rows(self, loudness):
        assert loudness.rows == ("voice", "rest", "piano", "left", "drums")     # (no bass plays)

    def test_beside_the_song(self, loudness):
        at = loudness.at(2.0, self.FULL)
        assert at == pytest.approx({"voice": -60, "rest": 10 * np.log10(0.4), "piano": 10 * np.log10(0.2), "left": 10 * np.log10(0.2), "drums": -10}, abs=1e-4)
        assert loudness.at(8.0, self.FULL)["voice"] == pytest.approx(10 * np.log10(0.4), abs=1e-4)

    def test_as_the_sliders_are(self, loudness):
        at = loudness.at(8.0, [1.0, 1.0, 0.5, 0.0, 1.0])
        assert at["voice"] == pytest.approx(10 * np.log10(0.1), abs=1e-4)       # half the gain: 6 dB less
        assert at["piano"] == -60 and at["rest"] == at["left"] == pytest.approx(10 * np.log10(0.2), abs=1e-4)

    def test_from_one_tenth_of_a_second_to_the_next(self, loudness):
        """In the middle of the last silent one, of the first loud one, and half way between the two."""
        silent, between, loud = (loudness.at(t, self.FULL)["voice"] for t in (4.95, 5.0, 5.05))
        assert silent == -60 and between == pytest.approx(10 * np.log10(0.2), abs=1e-4) and loud == pytest.approx(10 * np.log10(0.4), abs=1e-4)

    def test_before_and_past_the_song(self, loudness):
        assert loudness.at(-1.0, self.FULL) == loudness.at(0.0, self.FULL) and loudness.at(99.0, self.FULL) == loudness.at(9.95, self.FULL)
        assert Loudness(self.NAMES, np.zeros((6, 0))).at(1.0, self.FULL) == {}


BEATS = np.arange(18) * 0.5     # of song 1, two a second; and who leads in it:
TURNS = [(2, 8, "trumpet"), (8, 14, "voice")]


def who_leads():
    return Leading(PLAYERS, TURNS, BEATS, np.full(18, 0.5), FRAMES)


class TestWhoLeads:
    def share(self, name, seconds, of=None):
        return (of or who_leads()).at(round(seconds * SR / GRID))[PLAYERS.index(name)]

    def test_from_a_beat_before_its_turn_to_the_end_of_it(self):
        """The new one is there with its pick-up; the change takes a beat on either side."""
        assert [self.share("voice", s) for s in (2.9, 3.0, 3.26, 3.5, 4.0, 6.9, 7.0, 7.26, 7.52)] == pytest.approx([0, 0, 0.52, 1, 1, 1, 1, 0.48, 0], abs=0.01)
        assert [self.share("trumpet", s) for s in (0, 0.26, 0.5, 4.0, 4.26, 4.52)] == pytest.approx([0, 0.52, 1, 1, 0.48, 0], abs=0.01)
        assert not any(self.share("piano", s) for s in BEATS)

    def test_from_the_first_beat_and_to_the_last(self):
        for first in (0, 1):
            of = Leading(PLAYERS, [(first, 18, "voice")], BEATS, np.full(18, 0.5), FRAMES)
            assert [self.share("voice", s, of) for s in (0, 5, 8.99, 9.2, 99)] == [1, 1, 1, 0, 0]

    def test_two_turns_with_a_pause_between(self):
        of = Leading(PLAYERS, [(0, 4, "voice"), (5, 9, "voice"), (14, 18, "voice")], BEATS, np.full(18, 0.5), FRAMES)
        assert min(self.share("voice", s, of) for s in np.arange(0, 4.5, 0.02)) == 1 and self.share("voice", 5.5, of) == 0

    def test_who(self):
        assert [who_leads().who(s) for s in (0.9, 1.0, 3.99, 4.0, 6.99, 7.0, 99)] == [None, "trumpet", "trumpet", "voice", "voice", None, None]

    def test_as_it_is_kept(self, store):
        """Beside the song's notes, for the beats of its analysis."""
        parts, kept = store[0], np.full(18, 255, np.uint8)
        kept[2:8], kept[8:14] = 2, 0                                    # `part_notes.leaders`: the voice, piano, trumpet, bass, drums
        song = SimpleNamespace(times=BEATS, durations=np.full(18, 0.5), n_segments=18)

        def of(track_id=4, names=PLAYERS, song=song, key="test"):
            def load(_tid, groups):
                if song is None:
                    raise KeyError("not analysed")
                return song

            return leading(parts, SimpleNamespace(cfg=SimpleNamespace(key=key), load=load), track_id, names, FRAMES)

        assert of() is None                                             # the notes have not been read
        parts.save_notes(4, "test", {"song_leader1": kept})
        found = Leading(PLAYERS, [*TURNS[:1], (8, 18, "voice")], BEATS, np.full(18, 0.5), FRAMES)       # (over a short pause)
        assert np.array_equal(of()._share, found._share) and of().who(3.0) == "trumpet"
        assert of(names=("drums", "bass", "voice", "piano", "left")).who(3.0) is None                  # (its file is not there)
        assert of(song=None) is None and of(key="other") is None and of(track_id=2) is None
        assert of(song=SimpleNamespace(times=BEATS[:9], durations=np.full(9, 0.5), n_segments=9)) is None           # other beats
        parts.save_notes(4, "test", {"song_leader1": np.full(18, 255, np.uint8)})
        assert of() is None                                             # nobody does

    def test_how_loud_who_leads_is(self):
        levels = np.ones((len(PLAYERS) + 1, 93))
        levels[PLAYERS.index("trumpet")] = 0.01                         # soft: 20 dB below the others
        loud = Loudness(PLAYERS, levels, who_leads())
        full, off = np.ones(6), np.zeros(6)
        assert loud.rows[0] == LEAD
        assert loud.at(3.0, full)[LEAD] == loud.at(3.0, full)["trumpet"] == pytest.approx(loud.at(5.0, full)[LEAD] - 20)
        assert loud.at(8.0, full)[LEAD] == loud.at(0.0, full)[LEAD] == M.FLOOR                         # nobody does
        now = loud.at(5.0, full, off)
        assert now["voice"] == now[LEAD] == M.FLOOR and now["trumpet"] == loud.at(5.0, full)["trumpet"]
        assert loud.at(3.0, full, off)["trumpet"] == M.FLOOR and loud.at(3.0, full, off)["voice"] == loud.at(3.0, full)["voice"]


class TestHowMuchOfTheSong:
    POWER = np.array([4.0, 3.0, 2.0, 1.0])

    def of(self, *gains):
        return M.of_the_song(np.array(gains, float), self.POWER)

    def test_all_alike_is_the_song_itself(self):
        assert self.of(1, 1, 1, 1) == 1 and self.of(0.3, 0.3, 0.3, 0.3) == 0.3 and self.of(0, 0, 0, 0) == 0

    def test_the_mean_by_power(self):
        assert self.of(1, 1, 1, 0.5) == pytest.approx(0.95)
        assert self.of(1, 1, 0, 1) == pytest.approx(0.8)
        assert self.of(0, 1, 1, 1) == pytest.approx(0.6)                        # four tenths of it are off: still the mean

    def test_from_the_parts_alone_when_little_is_left(self):
        assert self.of(0, 0, 1, 1) == 0 and self.of(0, 0, 0, 1) == 0

    def test_gradually(self):
        assert self.of(0, 1, 0, 1) == pytest.approx(0.4 * 0.5)                  # six tenths: half of the way

    def test_a_silent_moment(self):
        assert M.of_the_song(np.array([1.0, 0.0]), np.zeros(2)) == 0


class TestTheLimiter:
    def run(self, y, sizes=(10**9,)):
        limiter, out, at, i = Limiter(), [], 0, 0
        y = np.concatenate([y, np.zeros((AHEAD, 2), np.float32)])
        while at < len(y):
            n = sizes[i % len(sizes)]
            out.append(limiter.push(y[at:at + n]))
            at, i = at + n, i + 1
        return np.concatenate(out)

    @pytest.fixture
    def loud(self):
        """Noise under full scale with two peaks over it, the second soon after the first, and one frame long."""
        y = np.random.default_rng(1).uniform(-0.5, 0.5, (SR, 2)).astype(np.float32)
        y[10000:10400, 1] *= 5
        y[12000, 0] = -1.9
        return y

    def test_what_fits_passes_as_it_is(self):
        y = np.random.default_rng(1).uniform(-1, 1, (5000, 2)).astype(np.float32)
        y[7] = 1.0
        out = self.run(y, (300, 7, 1000))
        assert np.array_equal(out, y)

    def test_nothing_goes_over(self, loud):
        out = self.run(loud)
        assert len(out) == len(loud) and 0.95 < np.abs(out).max() <= 1.0
        both = np.abs(loud).min(axis=1) > 0.01
        gain = out[both] / loud[both]
        assert np.allclose(gain[:, 0], gain[:, 1], atol=1e-4)      # lowered whole: nothing is cut off the one that is over

    def test_it_yields_beforehand_and_gradually_and_not_for_long(self, loud):
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = (self.run(loud) / loud)[:, 0]
        assert np.array_equal(gain[:10000 - AHEAD], np.ones(10000 - AHEAD))
        assert gain[9990] < 0.99 and np.abs(np.diff(gain)).max() < 1.05 / AHEAD
        assert gain[12000] < 0.55 and gain[-2000:].min() == 1.0

    def test_the_same_in_pieces_of_any_size(self, loud):
        whole = self.run(loud)
        for sizes in ((512,), (1, 3000, 50), (AHEAD, AHEAD + 1)):
            assert np.allclose(self.run(loud, sizes), whole, atol=1e-6)


class TestTheSound:
    @pytest.mark.parametrize("track_id, file", [
        (1, "song.wav"), (2, "song.wav"), (3, "one.wav"), (3, "one.mp3"), (1, "hot.wav"), (1, "six.wav"), (1, "fast.wav")])
    def test_with_all_at_full_it_is_the_file(self, mixed, store, track_id, file):
        """Sample by sample, from one stretch to the next, and in blocks of any size."""
        source, _ = mixed(track_id, file=file)
        song = np.clip(load_audio(store[1] / file, SR, stereo=True).T, -1, 1)
        out = np.concatenate([source.render(n, wait=True) for n in [1000, 7, LONG, 2048, 3 * LONG]])
        assert source.frames == FRAMES == round(source.length * SR)
        n = min(len(song), source.frames)
        assert np.array_equal(out[:n], song[:n]) and not out[source.frames:].any()

    @pytest.mark.parametrize("track_id", [1, 2])
    @pytest.mark.parametrize("sliders", [
        Sliders().moved("voice", 0.5), Sliders().turned_off("voice"), Sliders().moved("drums", 2.0).turned_off("bass"),
        Sliders().moved("rest", 0.25), Sliders().turned_off("rest"), Sliders().left_alone("voice")])
    def test_a_mix_is_what_its_parts_add_up_to(self, mixed, sounds, track_id, sliders):
        source, _ = mixed(track_id, sliders)
        out = source.render(source.frames, wait=True)
        true = sum(sliders.gain(name) * sounds[name] for name in PLAYERS)
        assert np.abs(out - true).max() < 1e-4

    def test_one_instrument(self, mixed, sounds):
        source, _ = mixed(1, Sliders().turned_off("piano").moved("trumpet", 0.5))
        out = source.render(source.frames, wait=True)
        for name, gain in dict(piano=0, trumpet=0.5, left=1, voice=1).items():
            assert tone(out, name) / tone(sounds[name], name) == pytest.approx(gain, abs=0.02)

    def test_what_changes_little_hardly_differs_from_the_song(self, mixed, sounds, store):
        """The errors of the stored parts come in only as far as the sliders are moved: adding up the parts brings them all. And
        to the end of the song, where jumping into an Ogg file is a trap (`audio.go_to`)."""
        source, _ = mixed(4, Sliders().moved("voice", 0.8))
        out = source.render(source.frames, wait=True)
        true = sum(sounds.values()) - 0.2 * sounds["voice"]
        added = sum((0.8 if name == "voice" else 1) * sf.read(store[0].sound(4, name), dtype="float32")[0] for name in PLAYERS)
        for second in range(9):
            here = slice(second * SR, (second + 1) * SR)
            assert db((out - true)[here]) < db((added - true)[here]) - 15

    def test_a_song_with_one_channel_is_as_loud_as_its_parts(self, mixed, sounds):
        """Else what is taken away would not be what is there."""
        for file in ("one.wav", "one.mp3"):
            source, _ = mixed(3, Sliders().turned_off("voice"), file)
            out = source.render(source.frames, wait=True)
            assert tone(out, "voice") < 0.02 * tone(sounds["voice"], "voice")

    def test_in_blocks_of_any_size_the_same(self, mixed):
        sliders = Sliders().turned_off("voice").moved("drums", 1.7)
        whole = mixed(1, sliders)[0].render(6 * SR, wait=True)
        source, _ = mixed(1, sliders)
        blocks = np.concatenate([source.render(n, wait=True) for n in np.random.default_rng(2).integers(1, 5000, 200)])[:6 * SR]
        assert np.allclose(blocks, whole[:len(blocks)], atol=1e-6)

    def test_from_any_moment(self, mixed):
        source, _ = mixed(1, Sliders().turned_off("voice"))
        whole = source.render(source.frames, wait=True)
        for seconds in (4.0, 3.999, 0.0, 7.5):
            source.seek(seconds)
            assert source.position == pytest.approx(seconds, abs=1e-4)
            at = round(seconds * SR)
            assert np.allclose(source.render(3000, wait=True), whole[at:at + 3000], atol=1e-3)

    def test_what_has_no_row_in_the_song_does_nothing(self, mixed, store):
        """`alone` is left from another song, which had an organ."""
        source, _ = mixed(1, Sliders().left_alone("organ"))
        assert np.array_equal(source.render(5000, wait=True), sf.read(store[1] / "song.wav", frames=5000, dtype="float32")[0])


class TestTheLeadInTheSound:
    @pytest.fixture
    def led(self, store):
        """led(sliders) → its source, with who leads known."""
        opened = []

        def of(sliders):
            names, levels = M.player_levels(store[0], 1)
            files = [store[0].sound(1, name) for name in names]
            opened.append(M.MixSource(str(store[1] / "song.wav"), names, files, levels, Desk(sliders), who_leads()))
            return opened[-1]

        yield of
        for source in opened:
            source.close()

    @pytest.mark.parametrize("sliders", [Sliders().turned_off(LEAD), Sliders().moved(LEAD, 2.0), Sliders().left_alone(LEAD),
                                         MIXES["Soloist forward"], Sliders().moved(LEAD, 0.25).turned_off("bass").moved("rest", 1.4)])
    def test_a_mix_is_what_its_parts_add_up_to(self, led, sounds, sliders):
        """Each as loud as it is while it leads by the share of the moment, which goes from one step to the next."""
        out = led(sliders).render(FRAMES, wait=True)
        shares, at = np.stack([who_leads().at(k) for k in range(FRAMES // GRID + 2)]), np.arange(FRAMES) / GRID
        true = np.zeros_like(out)
        for i, name in enumerate(PLAYERS):
            share = np.interp(at, np.arange(len(shares)), shares[:, i])
            true += ((sliders.gain(name) + (sliders.gain(name, True) - sliders.gain(name)) * share)[:, None] * sounds[name]).astype(np.float32)
        assert np.abs(true).max() < 1 and np.abs(out - true).max() < 1e-4

    def test_with_all_at_full_it_is_the_file(self, led, store):
        out = led(Sliders()).render(FRAMES, wait=True)
        assert np.array_equal(out, sf.read(store[1] / "song.wav", dtype="float32")[0])

    def test_one_goes_and_the_next_comes(self, led, sounds):
        source = led(Sliders().turned_off(LEAD))
        assert source.rows[0] == LEAD
        out = source.render(FRAMES, wait=True)
        for name, silent, heard in (("trumpet", (1, 4), (5, 9)), ("voice", (4, 7), (0, 3)), ("piano", None, (0, 9))):
            for span, gain in ((silent, 0), (heard, 1)):
                if span:
                    here = slice(span[0] * SR, span[1] * SR)
                    assert tone(out[here], name) / tone(sounds[name][here], name) == pytest.approx(gain, abs=0.02)


VOICES = ("voice", LEAD_VOICE, BACKING, "rest", "piano", "left", "bass", "drums")              # the rows of a song with backing voices
SINGERS_AND_ALL = ("drums", "bass", LEAD_VOICE, BACKING, "piano", "left")                      # and its players


class TestTheSlidersOfTheVoices:
    """The voice's is for both, as the rest's is for its instruments."""

    @pytest.mark.parametrize("set_, lead, others", [
        (lambda s: s, 1, 1),
        (lambda s: s.moved("voice", 0.5), 0.5, 0.5),
        (lambda s: s.moved("voice", 0.5).moved(BACKING, 2), 0.5, 1),
        (lambda s: s.moved("rest", 0.5), 1, 1),
        (lambda s: s.turned_off("voice"), 0, 0),
        (lambda s: s.turned_off(LEAD_VOICE), 0, 1),
        (lambda s: s.turned_off("rest"), 1, 1),
        (lambda s: s.left_alone("voice"), 1, 1),
        (lambda s: s.left_alone("rest"), 0, 0),
        (lambda s: s.left_alone(BACKING), 0, 1),
        (lambda s: s.turned_off("voice").left_alone(BACKING), 0, 1),
        (lambda s: s.left_alone("voice").turned_off(BACKING), 1, 0),
    ])
    def test_what_is_heard(self, set_, lead, others):
        s = set_(Sliders())
        assert (s.gain(LEAD_VOICE), s.gain(BACKING)) == (lead, others)

    def test_whose_a_row_is(self):
        assert whose("voice", VOICES) == (LEAD_VOICE, BACKING) and whose("rest", VOICES) == ("piano", "left") and whose(BACKING, VOICES) == (BACKING,)
        assert whose(LEAD, (LEAD, *VOICES)) == (LEAD_VOICE, "piano")            # they are not who leads
        assert whose("voice", ("voice", "rest")) == ("voice",) and whose(LEAD, (LEAD, LEAD_VOICE, BACKING, "voice")) == (LEAD_VOICE,)

    def test_whose_sound_adds_up_to_the_song(self):
        assert players(("piano", "left"), (LEAD_VOICE, BACKING)) == SINGERS_AND_ALL
        assert players(("left",), (LEAD_VOICE, BACKING)) == ("drums", "bass", LEAD_VOICE, BACKING, "rest")

    @pytest.mark.parametrize("names, found", [
        (SINGERS_AND_ALL, VOICES),
        (("drums", "bass", LEAD_VOICE, BACKING, "rest"), ("voice", LEAD_VOICE, BACKING, "rest", "bass", "drums"))])
    def test_which_have_a_slider(self, names, found):
        """These two always do, however seldom somebody sings."""
        levels = np.full((len(names) + 1, 1000), 0.1)
        levels[2:4, 5:] = 0
        assert rows(names, levels) == found

    def test_a_silent_rest_beside_them(self):
        """It has no slider: they are none of its instruments."""
        levels = np.full((7, 1000), 0.1)
        levels[4:6] = 0
        assert rows(SINGERS_AND_ALL, levels) == ("voice", LEAD_VOICE, BACKING, "bass", "drums")

    def test_sing_the_lead(self):
        """Without them, the voice is the lead."""
        s = MIXES["Sing the lead"]
        assert [s.among(VOICES).gain(name) for name in SINGERS_AND_ALL] == [1, 1, 0, 1, 1, 1] and s.changes(VOICES)
        assert s.among(("voice", "drums")).gain("voice") == 0 and s.changes(("voice", "drums")) and not s.changes(("rest", "drums"))
        assert s.by_hand(VOICES) == Sliders(off=frozenset({LEAD_VOICE})) and s.by_hand(("voice", "drums")) == Sliders(off=frozenset({"voice"}))

    @pytest.mark.parametrize("part", (LEAD, *VOICES[:5], "bass"))
    def test_a_silent_one_is_heard_again(self, part):
        """Each of seven rows as it is, off or alone: it is heard after that, nobody less, and nobody else if it is a player."""
        rows = (LEAD, *VOICES[:5], "bass")

        def heard(sliders):
            return {(name, leads) for name in (LEAD_VOICE, BACKING, "piano", "bass") for leads in (False, True) if not sliders.silent(name, leads)}

        its = {LEAD: {(LEAD_VOICE, True), ("piano", True)}, "voice": {(LEAD_VOICE, False), (BACKING, False)}, "rest": {("piano", False)}}
        for states in product(("", "off", "alone"), repeat=7):
            before = Sliders(off=frozenset(n for n, s in zip(rows, states) if s == "off"),
                             alone=frozenset(n for n, s in zip(rows, states) if s == "alone"))
            after = before.heard_again(part, rows)
            was, now, mine = heard(before), heard(after), its.get(part, {(part, False)})
            assert now & mine and now >= was and (after is before) == bool(was & mine), before
            if part in SINGERS_AND_ALL:
                assert {name for name, leads in now - was if not leads} <= {part}, before


class TestTheVoicesInTheSound:
    """The lead is made from the whole voice and the backing voices, which alone have files."""

    @pytest.fixture(scope="class")
    def sung(self, tmp_path_factory, sounds):
        """A store, its song, and the sound of each of its players; kept without loss, but for song 2."""
        root, store = (tmp := tmp_path_factory.mktemp("voices")), PartsStore(tmp)
        own = {name: sounds[name] for name in ("drums", "bass", "piano", "left")} | {LEAD_VOICE: sounds["voice"], BACKING: 0.6 * sounds["trumpet"]}
        whole = {"voice": own[LEAD_VOICE] + own[BACKING], "rest": own["piano"] + own["left"]}
        song = sum(own.values())
        sf.write(root / "song.wav", song, SR, subtype="FLOAT")
        stored = [(whole | own)[name].T for name in ("drums", "bass", "rest", "voice", "piano", "left", BACKING)]
        for track_id in (1, 2):
            store.save(track_id, [np.stack(stored)], song.T, {}, ["piano", "left"], backing=True)
        for name in ("drums", "bass", "voice", "piano", "left", BACKING):
            sf.write(store.sound(1, name), (whole | own)[name], SR, format="FLAC", subtype="PCM_24")
        return store, root / "song.wav", own

    @pytest.fixture
    def source(self, sung):
        opened = []

        def of(sliders, track_id=1, features=None):
            opened.append(SongMix.of(sung[0], track_id, str(sung[1]), Desk(sliders), features).open())
            return opened[-1]

        yield of
        for s in opened:
            s.close()

    @pytest.mark.parametrize("sliders", [
        MIXES["Sing the lead"], Sliders().turned_off(BACKING), Sliders().moved(BACKING, 2.0), Sliders().moved(LEAD_VOICE, 0.5).moved("voice", 0.7),
        Sliders().turned_off("voice"), Sliders().left_alone(LEAD_VOICE), Sliders().left_alone(BACKING), Sliders().left_alone("voice").moved(BACKING, 0.3)])
    def test_a_mix_is_what_its_players_add_up_to(self, source, sung, sliders):
        out = source(sliders).render(FRAMES, wait=True)
        here = sliders.among(VOICES)
        assert np.abs(out - sum(here.gain(name) * x for name, x in sung[2].items())).max() < 1e-4

    def test_with_all_at_full_it_is_the_file(self, source, sung):
        assert np.array_equal(source(Sliders(), 2).render(FRAMES, wait=True), sf.read(sung[1], dtype="float32")[0])

    @pytest.mark.parametrize("gone, sliders, lead, others", [
        (BACKING, Sliders().turned_off(BACKING), 1, 1),                     # they stay as recorded …
        (BACKING, Sliders().moved(LEAD_VOICE, 0.5), 0.5, 0.5),              # … in the voice, as loud as that is
        ("voice", Sliders().moved(BACKING, 0.5), 1, 0.5),
        ("voice", Sliders().moved(LEAD_VOICE, 0.8), 1, 1)])
    def test_without_one_of_the_two_files(self, source, sung, monkeypatch, gone, sliders, lead, others):
        read = M._directly
        monkeypatch.setattr(M, "_directly", lambda path, k: None if path.endswith(f"{gone}.ogg") else read(path, k))
        out = source(sliders).render(FRAMES, wait=True)
        assert tone(out, "voice") / tone(sung[2][LEAD_VOICE], "voice") == pytest.approx(lead, abs=0.08)
        assert tone(out, "trumpet") / tone(sung[2][BACKING], "trumpet") == pytest.approx(others, abs=0.02)

    def test_how_loud_each_row_is(self, sung):
        names, levels = M.player_levels(sung[0], 1)
        loudness = Loudness(names, levels)
        assert names == SINGERS_AND_ALL and loudness.rows == VOICES
        at = loudness.at(3.0, [1, 1, 0.5, 1, 1, 1])
        lead, others, both = (10 ** (at[name] / 10) for name in (LEAD_VOICE, BACKING, "voice"))
        full = loudness.at(3.0, [1] * 6)
        assert both == pytest.approx(lead + others, rel=0.01) and at[LEAD_VOICE] == pytest.approx(full[LEAD_VOICE] - 6.02, abs=0.01)
        assert at["rest"] == full["rest"] and at[BACKING] == full[BACKING] > -60

    def test_the_lead_is_who_leads_when_the_voice_does(self, sung, monkeypatch):
        features = SimpleNamespace(cfg=SimpleNamespace(key="x"), load=lambda *_, **__: SimpleNamespace(times=BEATS, durations=np.full(18, 0.5), n_segments=18))
        monkeypatch.setattr(M, "part_leader", lambda *_: np.array([0] * 9 + [1] * 9, np.uint8))
        monkeypatch.setattr(M, "leaders", lambda *_: ("voice", "piano", "bass", "drums"))
        found = leading(sung[0], features, 1, SINGERS_AND_ALL, FRAMES)
        assert [found.who(s) for s in (1.0, 6.0)] == [LEAD_VOICE, "piano"]
        monkeypatch.setattr(M, "part_leader", lambda *_: np.zeros(18, np.uint8))
        mix = SongMix.of(sung[0], 1, str(sung[1]), Desk(MIXES["Take the solos"]), SimpleNamespace(cfg=features.cfg, load=features.load))
        opened = mix.open()
        try:
            out = opened.render(FRAMES, wait=True)
            assert np.abs(out - sum(x for name, x in sung[2].items() if name != LEAD_VOICE))[:8 * SR].max() < 1e-4        # the others sing on
        finally:
            opened.close()


class TestMovingASlider:
    def test_is_heard_at_once_and_without_a_click(self, mixed, sounds):
        source, desk = mixed()
        source.seek(1.0)
        before = source.render(2 * SR, wait=True)
        desk.sliders = Sliders().turned_off("drums")
        after = source.render(2 * SR, wait=True)
        out = np.concatenate([before, after])
        song = sum(sounds.values())[SR:5 * SR]
        assert np.array_equal(before, song[:2 * SR])
        done = 2 * SR + 2 * GRID                                    # begins with the next step, and is whole at its end
        assert np.abs(out[done:] - (song - sounds["drums"][SR:5 * SR])[done:]).max() < 1e-4
        envelope = np.abs((song - out)[2 * SR:done, 0]).reshape(-1, GRID // 7).max(axis=1)      # of the drums, going away
        assert envelope[0] < 0.02 < envelope[-1] and np.diff(envelope).max() < 0.03

    def test_somewhere_else_it_begins_as_the_sliders_are(self, mixed, sounds):
        """Also a moment away, where the old sliders were on their way."""
        source, desk = mixed()
        source.render(100, wait=True)
        desk.sliders = Sliders().turned_off("drums")
        source.seek(0.0)
        out = source.render(500, wait=True)
        assert np.abs(out - (sum(sounds.values()) - sounds["drums"])[:500]).max() < 1e-4

    def test_it_waits_for_the_next_step(self, mixed):
        """Moved in the middle of a step of `GRID` frames, which goes on as it began."""
        source, desk = mixed()
        source.render(GRID // 2, wait=True)
        desk.sliders = Sliders().moved("bass", 0.0)
        source.render(GRID // 4, wait=True)
        assert source._from[0] == source._to[0] == 1.0
        source.render(GRID, wait=True)
        assert source._from[0] == 1.0 > source._to[0]


class TestWhatCannotBeRead:
    def test_not_ready_it_waits_in_silence(self, mixed, monkeypatch):
        slow = []
        read = M._directly
        monkeypatch.setattr(M, "_directly", lambda path, k: (slow and time.sleep(slow[0]), read(path, k))[1])
        slow.append(0.2)
        source, _ = mixed()
        assert not source.render(1000).any() and source.position == 0
        slow.clear()
        assert source.render(1000, wait=True).any() and source.position == 1000 / SR

    def test_the_first_sound_can_be_waited_for(self, mixed, monkeypatch):
        import threading

        go, song = threading.Event(), M._song
        monkeypatch.setattr(M, "_song", lambda *args: go.wait(10) and song(*args))
        source, _ = mixed()
        since = time.monotonic()
        assert not source.ready() and time.monotonic() - since < 0.05
        assert not source.ready(0.1) and 0.09 < time.monotonic() - since < 1
        threading.Timer(0.1, go.set).start()
        since = time.monotonic()
        assert source.ready(10) and time.monotonic() - since < 5
        assert tone(source.render(SR // 10), "voice") > 0
        source.seek(1000.0)
        assert source.ready()                       # past the end there is nothing to wait for

    def test_without_the_song_its_parts_add_up(self, mixed, store, sounds):
        source, _ = mixed(1, Sliders().moved("voice", 0.5), file="gone.wav")
        out = source.render(source.frames, wait=True)
        true = sum(sounds.values()) - 0.5 * sounds["voice"]
        assert np.abs(out - true).max() < 1e-4

    def test_a_part_that_is_gone_stays_as_recorded(self, mixed, sounds, monkeypatch):
        read = M._directly
        monkeypatch.setattr(M, "_directly", lambda path, k: None if "voice" in path else read(path, k))
        source, _ = mixed(1, Sliders().turned_off("voice").moved("bass", 0.5))
        out = source.render(source.frames, wait=True)
        assert tone(out, "bass") / tone(sounds["bass"], "bass") == pytest.approx(0.5, abs=0.02)
        assert tone(out, "voice") > 0.5 * tone(sounds["voice"], "voice")

    def test_only_what_is_near_is_kept(self, mixed):
        source, _ = mixed()
        source.render(source.frames, wait=True)
        assert set(source.files._asked) <= {1, 2}
        source.seek(0.0)
        assert set(source.files._asked) == {0, 1}


class TestASongToBeMixed:
    def test_the_same_until_it_is_separated_again(self, store):
        parts, root = store
        one, two = (SongMix.of(parts, 2, root / "song.wav", Desk()) for _ in range(2))
        assert one == two and one != SongMix.of(parts, 1, root / "song.wav", Desk())
        (parts.path(2) / "info.json").touch()
        assert SongMix.of(parts, 2, root / "song.wav", Desk()) != one

    def test_another_once_its_notes_are_read(self, store):
        """They say who leads: the player begins to play it anew."""
        parts, root = store
        features = SimpleNamespace(cfg=SimpleNamespace(key="read"))
        before = SongMix.of(parts, 4, root / "song.wav", Desk(), features)
        assert before == SongMix.of(parts, 4, root / "song.wav", Desk(), features)
        parts.save_notes(4, "read", {"song_leader1": np.zeros(18, np.uint8)})
        assert SongMix.of(parts, 4, root / "song.wav", Desk(), features) != before

    def test_with_who_leads(self, store, monkeypatch):
        parts, root = store
        monkeypatch.setattr(M, "leading", lambda store, features, track_id, names, frames: (features, track_id, names, abs(frames - FRAMES) < SR / 10))
        mix = SongMix.of(parts, 1, root / "song.wav", Desk(), SimpleNamespace(cfg=SimpleNamespace(key="test")))
        assert mix.players()[2] == (mix.features, 1, PLAYERS, True)
        source = mix.open()
        source.close()
        assert source.leading == mix.players()[2] and source.rows[0] == LEAD
        assert SongMix.of(parts, 1, root / "song.wav", Desk()).players()[2] is None

    def test_written_as_it_is_heard(self, store, tmp_path):
        parts, root = store
        desk = Desk(Sliders().turned_off("voice"))
        mix, told = SongMix.of(parts, 1, root / "song.wav", desk), []

        def go_on(share):
            told.append(share)
            desk.sliders = Sliders()                    # what is moved while it is written does not count
            return True

        assert write_mix(tmp_path / "mix.wav", mix, go_on)
        out, rate = sf.read(tmp_path / "mix.wav", dtype="float32")
        source = SongMix.of(parts, 1, root / "song.wav", Desk(Sliders().turned_off("voice"))).open()
        heard = source.render(source.frames, wait=True)
        source.close()
        assert rate == SR and out.shape == heard.shape and np.abs(out - heard).max() < 1e-4
        assert told[0] == 0 and told == sorted(told) and len(told) == 10

    def test_stopped_it_leaves_nothing(self, store, tmp_path):
        mix = SongMix.of(store[0], 1, store[1] / "song.wav", Desk())
        assert not write_mix(tmp_path / "mix.wav", mix, lambda share: share < 0.5)
        assert not list(tmp_path.iterdir())

    def test_a_file_of_that_name_is_replaced_only_by_a_whole_one(self, store, tmp_path, monkeypatch):
        path, mix = tmp_path / "mix.wav", SongMix.of(store[0], 1, store[1] / "song.wav", Desk())
        path.write_text("the last one")
        there = []
        assert not write_mix(path, mix, lambda share: (there.append(path.read_text()), share < 0.5)[1])
        assert len(there) > 3 and set(there) == {"the last one"} and list(tmp_path.iterdir()) == [path]
        with monkeypatch.context() as broken:
            broken.setattr(M.MixSource, "render", lambda *_, **__: 1 / 0)
            with pytest.raises(ZeroDivisionError):
                write_mix(path, mix)
        assert path.read_text() == "the last one" and list(tmp_path.iterdir()) == [path]
        assert write_mix(path, mix) and sf.info(path).frames == FRAMES and list(tmp_path.iterdir()) == [path]

    def test_the_player_can_play_it(self, store):
        """By the audio thread, at the pace of the music (`gui.sounds`)."""
        from PySide6.QtWidgets import QApplication

        from hz441.gui.sounds import StreamSound

        app = QApplication.instance() or QApplication([])
        sound, ended = StreamSound(), []
        sound.ended.connect(lambda: ended.append(True))
        sound.load(SongMix.of(store[0], 1, store[1] / "song.wav", Desk(Sliders().turned_off("voice"))), SECONDS - 0.5, True)
        try:
            until = time.monotonic() + 8
            while not ended and time.monotonic() < until:
                app.processEvents()
                time.sleep(0.005)
            assert ended and sound.position == pytest.approx(SECONDS)
        finally:
            sound.shutdown()

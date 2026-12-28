"""Singers finish: the voice at the edges of the beats, what a jump costs there, and walks that let singers finish (no GUI)."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from hz441.analysis import singers as V
from hz441.analysis.parts import FLOOR

from kept import save_parts

BEAT = 0.5


def levels(voice_db, beat=BEAT):
    """The levels of a song's parts, the voice this loud over each beat (dB beside the song) and the whole at 0 dB."""
    steps = np.repeat(10 ** (np.asarray(voice_db, float) / 10), int(round(beat / 0.1)))
    return np.stack([np.zeros_like(steps), np.zeros_like(steps), np.zeros_like(steps), steps, np.ones_like(steps)])


def beats(n):
    return BEAT * np.arange(n), np.full(n, BEAT)


class Store:
    """Separated parts, as `PartsStore` gives them; an exception in the place of a song's is raised."""

    def __init__(self, songs):
        self.songs, self.read = songs, 0

    def ids(self):
        return set(self.songs)

    def levels(self, tid):
        self.read += 1
        if isinstance(self.songs[tid], Exception):
            raise self.songs[tid]
        return self.songs[tid]


# --- the voice at the edges of the beats --------------------------------------------------------------


def test_a_cut_is_as_loud_as_its_quieter_side():
    times, _ = beats(8)
    cut = V.cuts(levels([-10, -10, -99, -99, -10, -20, -10, -10]), times)
    assert cut == pytest.approx([FLOOR, -10, FLOOR, FLOOR, FLOOR, -20, -20, -10], abs=0.01)      # (the first: nobody is cut off)


def test_the_first_beat_of_a_song_cuts_nobody_off():
    """Not even where somebody sings before it."""
    assert V.cuts(levels([0, 0, 0, 0]), np.array([0.5, 1.0, 1.5])) == pytest.approx([FLOOR, 0, 0], abs=0.01)


def test_a_cut_hears_a_fifth_of_a_second():
    """A singer who stops 0.1 s before the beat is still heard on that side; one who stops 0.3 s before is not."""
    song = levels([0, 0, 0, 0])
    song[3, 9] = 0                                    # silent from 0.9 to 1.0 s: half of what is heard before the third beat
    assert V.cuts(song, np.array([0.0, 0.5, 1.0]))[2] == pytest.approx(10 * np.log10(0.5), abs=0.01)
    song[3, 7:10] = 0
    assert V.cuts(song, np.array([0.0, 0.5, 1.0]))[2] == FLOOR


def test_a_silent_song_has_no_singer():
    times, durations = beats(4)
    silent = np.zeros((5, 20))
    assert (V.cuts(silent, times) == FLOOR).all() and not V.sung_ahead(silent, times, durations).any()


def test_share_of_the_next_beats_that_is_sung():
    times, durations = beats(12)
    sung = V.sung_ahead(levels([-10] * 4 + [-99] * 6 + [-31, -29]), times, durations)
    assert sung[:5] == pytest.approx([4 / 8, 3 / 8, 2 / 8, 1 / 8, 1 / 8])          # (−31 dB is not heard, −29 dB is)
    assert sung[10:] == pytest.approx([1 / 2, 1])                                  # the song ends: of the beats there are


def space(*lengths):
    """A space of songs numbered from 1 with these numbers of beats."""
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    times = np.concatenate([beats(n)[0] for n in lengths])
    return SimpleNamespace(track_ids=np.arange(1, len(lengths) + 1), offsets=offsets, times=times, durations=np.full(offsets[-1], BEAT))


def test_the_singers_of_a_space():
    """Each song in its own rows; songs that are not separated, or damaged, sing nowhere that is known."""
    got = V.read_singers(Store({1: levels([0, 0, 0]), 3: levels([-99, 0, 0, 0]), 4: OSError("damaged")}), space(3, 2, 4, 2))
    assert got.cut == pytest.approx([FLOOR, 0, 0] + [FLOOR] * 2 + [FLOOR, FLOOR, 0, 0] + [FLOOR] * 2 + [FLOOR], abs=0.01)
    assert got.known.tolist() == [True] * 3 + [False] * 2 + [True] * 4 + [False] * 2
    assert got.sung == pytest.approx([1, 1, 1, 0, 0, 0.75, 1, 1, 1, 0, 0])


@pytest.mark.parametrize("songs", [{}, {9: levels([0, 0])}, {1: ValueError("damaged")}])
def test_a_space_of_which_nothing_is_known(songs):
    assert V.read_singers(Store(songs), space(3, 2)) is None


# --- what a jump costs ---------------------------------------------------------------------------------


def singers(cut, sung, known=True):
    return V.Singers(np.append(np.asarray(cut, np.float32), FLOOR), np.asarray(sung, np.float32), np.full(len(cut), known))


def test_cost_of_a_jump():
    """Half for the song left (the edge after its last beat), half for the one entered; whole at −15 dB, nothing at −30."""
    s = singers([-60, -15, -30, -22.5, 0, -60], [1, 1, 1, 1, 1, 0.5])
    c = np.arange(1, 6)
    assert V.cost(s, 1, c, 0.0) == pytest.approx([0.5, 0, 0.25, 0.5, 0])           # left at −30 dB
    assert V.cost(s, 0, c, 0.0) == pytest.approx([1, 0.5, 0.75, 1, 0.5])           # left at −15 dB
    assert V.cost(s, 5, c, 0.0) == pytest.approx([0.5, 0, 0.25, 0.5, 0])           # after the space's last beat: free


def test_cost_of_a_landing_where_nobody_is_about_to_sing():
    """Less than cutting a singer off, and not on top of it."""
    s = singers([-60, -60, -60, -15, -27], [1, 0.5, 0, 0, 0])
    assert V.cost(s, 4, np.arange(5), 0.3) == pytest.approx([0, 0.075, 0.15, 0.5, 0.15])


def test_cost_of_songs_that_are_not_separated():
    s = V.read_singers(Store({1: levels([0, 0, 0])}), space(3, 3))
    assert V.cost(s, 4, np.array([5]), 0.2)[0] == pytest.approx(0.1)
    assert V.interrupts(s, 4, 1) == (None, True) and V.interrupts(s, 1, 4) == (True, None) and V.interrupts(s, 2, 0) == (False, False)


def test_a_landing_without_singing_costs_less_in_long_pieces():
    assert [V.unsung(x) for x in (0.25, 0.5, 2.0, 4.0, 12.0)] == pytest.approx([1, 1, 0.3, 0.2, 0.2])
    assert V.unsung(1.0) == pytest.approx(0.65) and V.unsung(8 ** 0.5) == pytest.approx(0.25)       # halfway, by the logarithm


# --- walks --------------------------------------------------------------------------------------------


@pytest.fixture
def emb(project):
    return project.load_embedding("all")


@pytest.fixture
def walker(project, emb):
    """Every song sings six beats of every eight."""
    from hz441.walk import Walker

    songs = {}
    for t in emb.track_ids:
        rows = emb.rows(int(t))
        at = emb.times[rows]
        steps = np.arange(int((at[-1] + emb.durations[rows][-1]) / 0.1) + 1) * 0.1 + 0.05
        on = np.maximum(np.searchsorted(at, steps, side="right") - 1, 0) % 8 < 6
        songs[int(t)] = np.stack([0 * on, 0 * on, 0 * on, on, np.ones(len(on))]).astype(float)
    store = Store(songs)
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb), None, lambda: V.read_singers(store, emb))
    walker.store = store
    return walker


def options(**changes):
    from hz441.walk import WalkOptions

    return dataclasses.replace(WalkOptions(piece=2.0, variety=1, no_repeat=1, plan_ahead=0, bar=0.0), **changes)


def starts(emb):
    return map(int, np.random.default_rng(8).choice(np.flatnonzero(~emb.silent)[:-50], 6))


def rows(walk):
    return [(p.row, p.beats) for p in walk.pieces]


def test_walks_let_singers_finish(emb, walker):
    known = V.read_singers(walker.store, emb)

    def cut_off(strength):
        jumps = []
        for start in starts(emb):
            ps = walker.walk(start, options(singers=strength), 40.0).pieces
            jumps += [any(V.interrupts(known, a.row + a.beats - 1, b.row)) for a, b in zip(ps, ps[1:])]
        return np.mean(jumps)

    assert cut_off(0.0) > 0.6 and cut_off(1.0) < 0.15


def test_the_option_off_changes_nothing(emb, walker, project):
    """The parts are not even read; with none separated the option on is as off."""
    from hz441.walk import Walker

    start = next(starts(emb))
    bare = Walker(emb, project.tracks(), project.walk_blocks(emb))
    plain = rows(bare.walk(start, options(), 40.0))
    assert rows(walker.walk(start, options(), 40.0)) == plain and not walker.store.read
    assert bare.singers() is None and rows(bare.walk(start, options(singers=1.0), 40.0)) == plain
    assert rows(walker.walk(start, options(singers=1.0), 40.0)) != plain and walker.store.read == len(emb.track_ids)
    walker.walk(start, options(singers=1.0), 20.0)
    assert walker.store.read == len(emb.track_ids)                                  # once


def test_walks_do_not_flee_the_singing(emb, walker, monkeypatch):
    """With songs that never sing among them, walks go there less when a landing without singing costs."""
    for t in emb.track_ids[::2]:
        walker.store.songs[int(t)][3] = 0
    quiet = np.concatenate([np.full(n, not i % 2) for i, n in enumerate(np.diff(emb.offsets))])

    def unsung():
        ps = [p for start in starts(emb) for p in walker.walk(start, options(singers=1.0), 40.0).pieces]
        return sum(p.beats for p in ps if quiet[p.row]) / sum(p.beats for p in ps)

    with_it = unsung()
    monkeypatch.setattr(V, "UNSUNG", ((2.0, 0.0), (4.0, 0.0)))
    assert with_it < unsung() - 0.1


def test_the_singers_of_a_project(project, emb, tmp_path, monkeypatch):
    """Read from the separated parts."""
    from hz441.parts import SAMPLE_RATE

    monkeypatch.setattr(project, "parts", type(project.parts)(tmp_path))        # (one of its own: the library is the other tests' too)
    tid = int(emb.track_ids[0])
    n = int((emb.times[emb.rows(tid)][-1] + 1) * SAMPLE_RATE)
    sound = np.zeros((4, 2, n), np.float32)
    sound[3] = 0.2 * np.sin(np.arange(n) * 0.05)
    assert project.singers(emb) is None
    save_parts(project.parts, tid, sound, sound.sum(axis=0))
    got = project.singers(emb)
    assert got.known.sum() == np.diff(emb.offsets)[0] and got.cut[emb.rows(tid)][1:].min() > -3 and got.sung[emb.rows(tid)].min() == 1

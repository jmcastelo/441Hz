"""Who leads in a song (`analysis/lead.py`) and what comes back (`analysis/comes_back.py`): the fast ways of the program, each beside
a slow and plain way to say the same.

With music, one case at a time: `test_parts.py`, `test_comes_back.py`.
"""

import itertools

import hypothesis.strategies as st
import numpy as np
from hypothesis import given

import rules
from hz441.analysis import comes_back as CB
from hz441.analysis import lead as L


def beats_of(what, longest: int, most: int = 9, least: int = 0):
    """Stretches of beats, each with one of these. (Beat by beat at random, hardly any would be long enough to count.)"""
    return st.lists(st.tuples(what, st.integers(1, longest)), min_size=least, max_size=most).map(lambda r: [x for x, n in r for _ in range(n)])


def runs(x) -> list[tuple]:
    """(first, end, what) of each stretch of the same."""
    out, a = [], 0
    for what, same in itertools.groupby(list(x)):
        n = len(list(same))
        out.append((a, a + n, what))
        a += n
    return out


seeds = st.integers(0, 2**32 - 1)


# --- who leads ------------------------------------------------------------------------------------

@rules.tried(100)
@given(beats_of(st.booleans(), 24))
def test_pauses_are_filled_and_what_is_short_goes(on):
    given_, want = np.array(on, bool), list(on)
    for a, b, playing in runs(on):
        if not playing and a > 0 and b < len(on) and b - a < L.SOLO_PAUSE:
            want[a:b] = [True] * (b - a)
    for a, b, playing in runs(want):
        if playing and b - a < L.SOLO_BEATS:
            want[a:b] = [False] * (b - a)
    assert L._long(given_).tolist() == want
    assert given_.tolist() == on                                    # (what was given stays as it was)


@rules.tried(100)
@given(beats_of(st.sampled_from([L.NOBODY, 0, 1, 2]), 20, least=1))
def test_turns(kept):
    who = [-1 if x == L.NOBODY else x for x in kept]
    for a, b, x in runs(who):
        if x == -1 and a > 0 and b - a < L.REST:
            who[a:b] = [who[a - 1]] * (b - a)
    assert L.turns(np.array(kept, np.uint8)) == [(a, b, x) for a, b, x in runs(who) if x >= 0 and b - a >= L.STRETCH]


@rules.tried(100)
@given(beats_of(st.tuples(st.integers(0, 3), st.booleans()), 20, least=1))
def test_stretches_of_a_song(beats):
    """The same from the lines: who leads, and whether it sounds. The drums, the last of four, have no line and always do."""
    who = np.array([w for w, _ in beats])
    lines = np.where([on for _, on in beats], 60.0, np.nan) * np.ones((4, 1))
    lines[3] = np.nan
    lead = L.Lead(("voice", "piano", "bass", "drums"), who, lines, np.zeros((4, len(who))))
    silent = [not on and w != 3 for w, on in beats]
    want = list(who)
    for a, b, rests in runs(silent):
        if rests and b - a >= L.REST:
            want[a:b] = [-1] * (b - a)
    assert lead.stretches() == [(a, b, w) for a, b, w in runs(want) if w >= 0 and b - a >= L.STRETCH]
    assert lead.who is who and (who == [w for w, _ in beats]).all()


@rules.tried(15)
@given(seeds, st.lists(st.sampled_from(["voice", "piano", "trumpet", "violins", "electric guitar"]), min_size=1, max_size=4, unique=True), st.integers(1, 40))
def test_clues(seed, names, beats):
    """One beat and one part at a time, as the head of the module says it."""
    r = np.random.default_rng(seed)
    levels = r.uniform(-50, 5, (len(names), beats))
    lines = np.where(r.random(levels.shape) < r.choice([0.1, 0.5, 1.0]), r.uniform(40, 90, levels.shape), np.nan)
    notes = r.random((*levels.shape, 84)) * r.integers(0, 2, (*levels.shape, 1))
    got = dict(zip(L.CLUES, L.clues(tuple(names), levels, lines, notes).T))
    single = notes.max(axis=2) / np.maximum(notes.sum(axis=2), 1e-9)

    for b in range(beats):
        around = np.clip(np.arange(b - L.WINDOW // 2, b + L.WINDOW // 2 + 1), 0, beats - 1)        # (the ends go on)
        level, often, height, one = [], [], [], []
        for i in range(len(names)):
            plays = [k for k in around if np.isfinite(lines[i, k])]
            level.append(10 * np.log10(np.mean([10 ** (levels[i, k] / 10) for k in around])))
            often.append(len(plays) / L.WINDOW)
            height.append(np.mean([lines[i, k] for k in plays]) if often[-1] > 0.05 else 60.0)
            one.append(np.mean([single[i, k] for k in plays]) if plays else 0.0)
        for i in range(len(names)):
            others = [j for j in range(len(names)) if j != i]
            want = {"level": np.clip(level[i], -40, 10) / 10,
                    "level beside the loudest other": np.clip(level[i] - max([level[j] for j in others], default=-60), -30, 30) / 10,
                    "how much of the time it plays": often[i],
                    "height": (height[i] - 65) / 12,
                    "height over the highest other": np.clip(height[i] - max([45, *(height[j] for j in others if often[j] > 0.3)]), -24, 24) / 12,
                    "one note at a time": one[i],
                    **{kind: float(names[i] in those) for kind, those in L.KINDS.items()}}
            assert want.keys() == got.keys()
            for clue, value in want.items():
                assert abs(got[clue][i, b] - value) < 1e-5, (clue, names[i], b)


@rules.tried(60)
@given(st.data(), st.integers(1, 6), st.integers(1, 3), st.sampled_from([0.0, 0.5, 2.0, 16.0]))
def test_the_best_leaders_of_all_there_could_be(data, beats, who, change):
    s = np.array(data.draw(st.lists(st.lists(st.integers(-3, 3), min_size=who, max_size=who), min_size=beats, max_size=beats)), float)
    p = np.log(np.exp(s) / np.exp(s).sum(axis=1, keepdims=True))

    def worth(path) -> float:
        return sum(p[b, i] for b, i in enumerate(path)) - change * sum(i != j for i, j in itertools.pairwise(path))

    found = L.leaders(s[:, :, None], np.ones(1), change)
    assert len(found) == beats and worth(found) >= max(map(worth, itertools.product(range(who), repeat=beats))) - 1e-9


NAMES = ("voice", "bass", "drums", "rest", "piano", "percussion")


@rules.tried(60)
@given(beats_of(st.tuples(*[st.sampled_from([-60.0, -12.0, 0.0])] * len(NAMES)), 40, most=5, least=1))
def test_solos(beats):
    levels = np.array(beats).T
    found = L.solos(NAMES, levels)
    assert not (found["bass"] & found["drums"]).any()
    assert all(b - a >= L.SOLO_BEATS for a, b, on in runs(found["drums"]) if on)
    # Neither has one while the voice is as loud, from four beats before to four after (what is averaged), but in a pause that is filled.
    # (Percussion counts with the drums.)
    power = dict(zip(NAMES, levels))
    for name, solo in found.items():
        softer = (power["bass"] if name == "bass" else np.maximum(power["drums"], power["percussion"])) <= power["voice"]
        beaten = np.array([softer[max(0, b - 4):b + 5].all() for b in range(len(beats))])
        assert all(b - a < L.SOLO_PAUSE for a, b, on in runs(solo & beaten) if on)
    # In the other order of the names nothing changes.
    again = L.solos(NAMES[::-1], levels[::-1])
    assert all((again[k] == found[k]).all() for k in found)


# --- what comes back ------------------------------------------------------------------------------

playing = beats_of(st.booleans(), 24).map(lambda on: np.array([True] * 40 + on + [True] * 24))


def made_up(seed: int, beats: int, kinds: int) -> np.ndarray:
    """One of a few notes in each beat, so that much comes back by chance; louder and softer."""
    r = np.random.default_rng(seed)
    return np.eye(12)[r.integers(0, kinds, beats)] * r.uniform(0.2, 1, (beats, 1))


@rules.tried(30)
@given(seeds, playing, st.integers(1, 6), st.floats(0.1, 100))
def test_returns(seed, on, kinds, louder):
    played = made_up(seed, len(on), kinds)
    got = CB.returns(played, on)
    m = len(on) - CB.BEATS + 1

    # The passages, as the head of the module says it.
    f = np.where(on[:, None], played, 0)
    size = np.sqrt((f ** 2).sum(axis=1))
    f = f / np.maximum(size, np.percentile(size[on], CB.SOFT))[:, None]
    f[on] -= f[on].mean(axis=0)
    p = np.stack([f[i:i + CB.BEATS].ravel() for i in range(m)])
    p /= np.maximum(np.sqrt((p ** 2).sum(axis=1)), 1e-9)[:, None]
    alike = p @ p.T
    assert np.abs(got.passages @ got.passages.T - alike).max() < 1e-3

    whole = [on[i:i + CB.BEATS].sum() >= CB.MOST * CB.BEATS for i in range(m)]
    assert got.whole.tolist() == whole
    best = [max([alike[i, j] for j in range(m) if whole[i] and whole[j] and abs(i - j) >= CB.BEATS], default=-1) for i in range(m)]
    assert np.abs(got.best - best).max() < 1e-3

    # How loud it is changes nothing, nor what was noted while it does not play.
    noise = np.where(on[:, None], played, np.random.default_rng(seed).random(played.shape)) * louder
    assert np.abs(CB.returns(noise, on).best - got.best).max() < 1e-3


@rules.tried(30)
@given(seeds, playing, st.integers(1, 6), st.sets(st.integers(1, 130), max_size=12), st.integers(1, 40))
def test_what_a_point_of_a_picture_shows(seed, on, kinds, cuts, rows):
    """However many passages are compared at a time."""
    got = CB.returns(made_up(seed, len(on), kinds), on)
    cuts, m = [0, *sorted(cuts)], len(got.whole)
    before, CB._ROWS = CB._ROWS, rows
    try:
        pooled = got.pooled(np.array(cuts))
        assert np.abs(CB._best_other(got.passages, got.whole) - got.best).max() < 1e-5
    finally:
        CB._ROWS = before
    alike = got.alike(np.arange(m)[:, None], np.arange(m))
    parts = [range(a, min(b, m)) for a, b in itertools.pairwise([*cuts, m + max(cuts)])]
    for (i, x), (j, y) in itertools.product(enumerate(parts), repeat=2):
        there = [alike[a, b] for a in x for b in y if np.isfinite(alike[a, b])] if i <= j else None
        if there is not None:
            assert np.isnan(pooled[i, j]) and np.isnan(pooled[j, i]) if not there else abs(pooled[i, j] - max(there)) < 1e-5 > abs(pooled[j, i] - max(there))


@rules.tried(40)
@given(st.integers(50, 80), st.integers(0, 9))
def test_too_little_to_say(beats, rest):
    on = np.array([True] * beats + [False] * rest)
    assert (CB.returns(np.ones((len(on), 12)), on) is None) == (beats < CB.LEAST)

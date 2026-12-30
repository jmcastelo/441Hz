"""How alike the notes of two passages are (`hz441.analysis.alike`)."""

import numpy as np
import pytest

from hz441.analysis.alike import alike, rolls

BEATS = np.arange(8) * 0.5
ENDS = BEATS + 0.5


def notes(*rows):
    return np.array(rows, float).reshape(-1, 3)


def names(mask):
    return {k for k in range(12) if mask >> k & 1}


def test_what_sounds_in_each_part_of_a_beat():
    """A C over the first beat, an E from its middle on, a G an octave higher in the third."""
    r = rolls(notes((0, 0.5, 60), (0.25, 0.6, 64), (1.0, 1.1, 79)), BEATS, ENDS)
    assert r.shape == (8, 4) and [names(x) for x in r[0]] == [{0}, {0}, {0, 4}, {0, 4}]
    assert [names(x) for x in r[1]] == [{4}, set(), set(), set()] and [names(x) for x in r[2]] == [{7}, set(), set(), set()] and not r[3:].any()


def test_notes_before_and_after_the_beats():
    r = rolls(notes((-3, -1, 60), (-1, 0.2, 62), (3.9, 9, 64), (20, 21, 65)), BEATS, ENDS)
    assert names(r[0, 0]) == {2} and names(r[7, 3]) == {4} and np.count_nonzero(r) == 3
    assert not rolls(notes(), BEATS, ENDS).any()


def test_beats_of_other_lengths():
    """Their parts are as long as they allow."""
    r = rolls(notes((0, 1, 60)), np.array([0.0, 2.0]), np.array([2.0, 2.4]))
    assert (r[0] > 0).tolist() == [True, True, False, False] and not r[1].any()


@pytest.fixture
def song():
    rng = np.random.default_rng(4)
    at = np.sort(rng.uniform(0, 32, 90))
    return rolls(np.column_stack([at, at + rng.uniform(0.1, 1, 90), rng.integers(40, 80, 90)]), np.arange(64) * 0.5, np.arange(64) * 0.5 + 0.5)


def test_alike(song):
    """By hand: twice what both have, over what each has."""
    def dice(a, b):
        pairs = [{(k, c) for k, mask in enumerate(x.ravel()) for c in names(mask)} for x in (a, b)]
        return 2 * len(pairs[0] & pairs[1]) / (len(pairs[0]) + len(pairs[1]))
    found = alike(song[8:16], song, np.arange(0, 57))
    assert found == pytest.approx([dice(song[8:16], song[s:s + 8]) for s in range(57)]) and found[8] == 1 and found.argmax() == 8


def test_moved(song):
    """Eleven semitones up are one down."""
    higher = ((song.astype(int) << 3 | song.astype(int) >> 9) & 4095).astype(np.uint16)
    assert alike(song[8:16], higher, [8], 3) == 1 and alike(song[8:16], higher, [8], -9) == 1 and alike(higher[8:16], song, [8], -3) == 1
    assert alike(song[8:16], higher, [8])[0] < 0.6


def test_nothing_is_like_nothing():
    silent = np.zeros((8, 4), np.uint16)
    assert alike(silent, silent, [0]).tolist() == [0]

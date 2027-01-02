"""Whether two parts start their notes together (`hz441.analysis.in_time`)."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from hz441.analysis.in_time import PLACES, in_time, strikes

from rules import tried

EIGHTHS, TRIPLETS, BEAT, OFF = 0b000001000001, 0b000100010001, 0b1, 0b1000000000


def once(a, b, beats=None) -> float:
    return float(in_time(np.array(a, np.uint16), np.array([0]), np.array(b, np.uint16), [beats or len(a)])[0, 0])


# --- where the notes start --------------------------------------------------------------------------


def test_the_places_of_a_beat():
    """Each has its bit, whatever the length of its beat; a place reaches half of one to both sides."""
    beats, ends = np.array([1.0, 2.0, 2.9]), np.array([2.0, 2.9, 4.0])
    long = ends - beats
    for b in range(3):
        for k in range(PLACES):
            for aside in (-0.3, 0, 0.3):
                found = strikes(beats[[b]] + long[b] * (k + aside) / PLACES, beats, ends)
                assert found.tolist() == [1 << k if i == b else 0 for i in range(3)] and found.dtype == np.uint16, (b, k, aside)


def test_notes_outside_the_beats_are_left_out():
    beats, ends = np.array([1.0, 2.0]), np.array([2.0, 3.0])
    assert strikes(np.array([0.0, 0.95, 2.97, 3.0, 9.0]), beats, ends).tolist() == [0, 0] and strikes(np.zeros(0), beats, ends).tolist() == [0, 0]
    assert strikes(np.array([0.97, 1.97, 2.5, 2.5, 2.25]), beats, ends).tolist() == [1, 0b1001001]


# --- together ----------------------------------------------------------------------------------------


def test_the_same_rhythm_is_1_and_nothing_0():
    assert once([EIGHTHS] * 4, [EIGHTHS] * 4) == pytest.approx(1) and once([EIGHTHS, BEAT], [EIGHTHS, BEAT]) == pytest.approx(1)
    assert once([0, 0], [BEAT, BEAT]) == once([BEAT, BEAT], [0, 0]) == once([0], [0]) == 0


def test_who_takes_turns_is_below_0():
    assert once([EIGHTHS, 0] * 4, [0, EIGHTHS] * 4) < -0.1 and once([BEAT] * 8, [OFF] * 8) < -0.05


def test_a_place_beside_it_counts_by_half():
    """Nobody plays so exactly; two places aside it is another rhythm."""
    same, near, far = (once([1 << 5] * 8, [1 << k] * 8) for k in (5, 6, 7))
    assert same == pytest.approx(1) and 0.5 < near < 0.75 and far < 0.2


def test_over_the_edge_of_a_beat():
    """The last place of a beat is beside the first of the next."""
    assert once([0, 1 << 11, 0], [0, 0, 1]) == once([1 << 5, 0, 0], [1 << 6, 0, 0]) > 0.5


@given(st.lists(st.tuples(st.integers(0, 4095), st.integers(0, 4095)), min_size=8, max_size=12), st.integers(0, 4))
@tried(60)
def test_it_is_the_correlation(beats, row):
    """Of the two rows of places, each start counted by half beside it, whatever number of beats is asked for with others."""
    a, b = np.array(beats, np.uint16).T

    def places(bits):
        x = np.array([[v >> k & 1 for k in range(PLACES)] for v in bits.tolist()], float).ravel()
        wide = np.pad(x, 1)
        return np.minimum(1, x + (wide[:-2] + wide[2:]) / 2)
    ends = [1, 2, len(a) - row]
    got = in_time(a, np.array([0, row]), b, ends)
    assert got.shape == (2, 3) and got.dtype == np.float32
    for i, start in enumerate((0, row)):
        for j, n in enumerate(ends):
            x, y = places(a)[start * PLACES:(start + n) * PLACES], places(b)[:n * PLACES]
            assert got[i, j] == pytest.approx(np.corrcoef(x, y)[0, 1] if np.ptp(x) and np.ptp(y) else 0, abs=1e-5)


def test_what_ends_with_its_song_has_no_rhythm_after_it():
    assert in_time(np.array([EIGHTHS] * 6, np.uint16), np.array([0, 4, 5]), np.array([EIGHTHS] * 4, np.uint16), [1, 2, 4])[:, [1, 2]] \
        == pytest.approx(np.array([[1, 1], [1, 0], [0, 0]]), abs=0.05)

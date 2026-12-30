"""How loud a song is from place to place, and which lanes rest there (`hz441.song_level`, M57), over songs whose levels are known."""

import numpy as np
import pytest

from hz441.analysis.parts import FLOOR
from hz441.parts import PARTS
from hz441.song_level import SongLevel
from test_song_rounds import playing

BLOCK = 16


def levels(**lanes):
    """A song of four blocks of 16 beats, whose lanes have these levels (dB), block by block (None: silent); and another, all at −10 dB."""
    m = playing(("C", 16, 0), ("C", 16, 0))
    for lane, values in lanes.items():
        m.level[lane][:4 * BLOCK] = np.repeat([FLOOR if v is None else v for v in values], BLOCK)
    return SongLevel(m, 0, 4 * BLOCK)


def even(values):
    return pytest.approx(values, abs=1e-4)


def dbs(level) -> list:
    return [level.db(k * BLOCK, BLOCK) for k in range(4)]


def test_as_loud_as_ever():
    assert dbs(levels()) == even([0, 0, 0, 0])


def test_everybody_softer():
    """Beside the mean of the song's powers."""
    found = dbs(levels(**{lane: (-20, -10, -10, -10) for lane in PARTS}))
    assert found[1] - found[0] == pytest.approx(10) and found[1] == found[2] == found[3] == pytest.approx(-10 * np.log10(3.1 / 4))


def test_who_falls_silent_makes_it_no_softer():
    """That is told by the rest itself, and would count twice."""
    level = levels(voice=(None, -10, -10, -10), drums=(None, None, -10, -10))
    assert dbs(level) == even([0, 0, 0, 0])
    assert [level.rests("voice", k * BLOCK, BLOCK) for k in range(4)] == [True, False, False, False]


def test_nobody_plays():
    level = levels(**{lane: (None, -10, -10, -10) for lane in PARTS})
    assert dbs(level)[0] is None and all(level.rests(lane, 0, BLOCK) for lane in PARTS)


def test_a_lane_that_never_plays():
    level = levels(voice=(None,) * 4)
    assert "voice" not in level.usual and level.rests("voice", 0, BLOCK) and dbs(level) == even([0] * 4)


@pytest.mark.parametrize("beats, rests", [(5, True), (6, False)])
def test_who_plays_in_few_beats_rests(beats, rests):
    """35 % of 16 beats are 5.6."""
    level = levels()
    level.m.level["bass"][beats:BLOCK] = FLOOR
    assert level.rests("bass", 0, BLOCK) == rests


@pytest.mark.parametrize("softer, rests", [(13, False), (15, True)])
def test_who_is_far_softer_than_usual_rests(softer, rests):
    """Than it is in this song: what the separation left of the others."""
    level = levels(voice=(-10 - softer, -10, -10, -10))
    level.usual["voice"] = 0.1                                  # (as if the song were long)
    assert level.rests("voice", 0, BLOCK) == rests


def test_a_quiet_guitar_before_a_loud_chorus_plays():
    """It is 20 dB softer than the chorus, but as loud as a guitar usually is in other songs."""
    m = levels(rest=(-10, 10, 10, 10)).m
    level = SongLevel(m, 0, 4 * BLOCK)
    assert m.usual_db["rest"] == -10 and not level.rests("rest", 0, BLOCK)


def test_only_that_stretch_of_the_song_counts():
    m = levels(voice=(-10, -10, -20, -20)).m
    assert SongLevel(m, 0, 2 * BLOCK).usual["voice"] == pytest.approx(0.1) and SongLevel(m, 2 * BLOCK, 4 * BLOCK).usual["voice"] == pytest.approx(0.01)

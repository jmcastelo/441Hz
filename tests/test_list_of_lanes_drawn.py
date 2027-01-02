"""What Timelines draws of a walk with one more lane than the first four (`analysis.mixed_walk`, M58): its rows come from the walk's list of lanes. The
made-up songs are those of `test_mixed_walk`."""

import numpy as np
import pytest

from hz441.analysis.parts import FLOOR
from hz441.shadow import ShadowPlan
from test_list_of_lanes import fifth  # noqa: F401 - fixture
from test_mixed_walk import BAND, OTHER, draw, emb, piece, songs, walk  # noqa: F401 - fixtures


@pytest.fixture
def together(draw, fifth):  # noqa: F811
    """`together(key)`: a picture of a walk in which the lane of the tune and the new one play."""
    made = walk(piece("voice", BAND, source="voice"), who="parts")
    made.lanes["second"] = ShadowPlan(made.track_id, made.options, [piece("second", OTHER, on=2, beats=4, source="trumpet", gain_db=3.0)])
    made.rests["second"] = made.rests["voice"]
    return lambda key: draw(key, made)


def while_it_plays(values) -> bool:
    return np.asarray(values).tolist() == [False] * 2 + [True] * 4 + [False] * 2


def test_its_song_has_a_row(together):
    s = together("walk:songs")
    assert s.rows == ["Drums", "Bass", "The rest", "Voice", "Second"] and while_it_plays(s.values[:, 4] >= 0)


def test_its_gain_has_a_row(together):
    s = together("walk:gain")
    assert s.rows[-1] == "Second" and while_it_plays(np.isfinite(s.values[:, 4])) and s.values[3, 4] == 3


def test_who_plays_there_is_among_all_who_play(together):
    s = together("parts")
    assert while_it_plays(s.values[:, s.rows.index("Trumpet")] > FLOOR)


def test_its_notes_are_in_the_chords(draw, fifth):  # noqa: F811
    """It stands beside the tune, and is heard with it: the chord of a saxophone, C E G, stays one when somebody sings an F."""
    made = walk(piece("voice", BAND, source="saxophone"))
    made.lanes["second"], made.rests["second"] = ShadowPlan(made.track_id, made.options, []), made.rests["voice"]
    alone = draw("chords", made).values
    made.lanes["second"] = ShadowPlan(made.track_id, made.options, [piece("second", OTHER, source="voice", up=5)])
    assert set(alone[:, 0]) == {0} == set(draw("chords", made).values[:, 0])
    made.lanes["voice"] = ShadowPlan(made.track_id, made.options, [])
    assert set(draw("chords", made).values[:, 0]) != {0}
